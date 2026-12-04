"""Execute final-chunk A steering with a frozen downstream scorer and learned B."""

import argparse
import copy
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch

from audit_terminal_scorer import Scorer, candidate_from_terminal, features
from chunk_critic import ChunkCritic, load_chunk_critic, score_chunks
from environment import Action, Environment
from evaluate_b_diffusion import load_b_policy
from evaluate_dual_retrieval import run_dual_b
from evaluate_transport import (execute_transport_chunk, load_policy,
                                sample_transport_chunk)
from transport_skill import handoff_to_b, setup_grasp


ROOT = Path(__file__).resolve().parent
A_CHECKPOINT = ROOT / "data/models/transport_eight_bay_diffusion.pt"
B_CHECKPOINT = ROOT / "data/models/skill_b_conveyor_orientation_prefix16_diffusion.pt"
SCORER_CHECKPOINT = ROOT / "data/models/conveyor_terminal_scorer_dev.pt"
METHODS = ("unsteered", "local_success", "same_first_target_side",
           "projected_conveyor_clearance", "learned_scorer")


def derived_seed(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def load_scorer(path: Path) -> tuple[Scorer, np.ndarray, np.ndarray, list[int]]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    mean = saved["feature_mean"].numpy()
    scale = saved["feature_scale"].numpy()
    model = Scorer(len(mean))
    model.load_state_dict(saved["model"])
    model.eval()
    return model, mean, scale, saved["training_layout_seeds"]


def choose(candidates: list[dict], method: str) -> int:
    if method == "unsteered":
        return 0
    eligible = [index for index, item in enumerate(candidates) if item["a_success"]]
    if not eligible:
        return 0
    if method == "local_success":
        return eligible[0]
    if method in ("same_first_target_side", "projected_conveyor_clearance",
                  "learned_scorer"):
        key = "scorer_probability" if method == "learned_scorer" else method
        return max(eligible, key=lambda index: candidates[index][key])
    raise ValueError(f"unknown selection method: {method}")


def execute_handoff(env: Environment) -> tuple[bool, str]:
    try:
        handoff_to_b(env)
    except ValueError as error:
        return False, f"handoff_failed: {error}"
    if not env.parking_bay_success():
        return False, "outside_parking_bay"
    env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
    return True, "success"


def run_layout(layout: int, a_model, a_saved: dict, b_model, b_saved: dict,
               scorer: Scorer, mean: np.ndarray, scale: np.ndarray,
               candidates_per_layout: int, b_trials: int, budget: int,
               capture_demo: bool = False,
               critic: tuple[ChunkCritic, np.ndarray, np.ndarray] | None = None
               ) -> tuple[dict, tuple | None]:
    device = torch.device("cpu")
    torch.manual_seed(derived_seed(layout, 0, 61021))
    prefix = Environment(layout, rollout_seed=derived_seed(layout, 0, 61021),
                         retrieval_mode=True, task_variant="oriented_box",
                         parking_layout="eight", retrieval_geometry="conveyor",
                         conveyor_speed=0.017, conveyor_mode="orientation")
    setup_grasp(prefix)
    transport_start = len(prefix.frames) - 1
    prefix_status = "success"
    for _ in range(4):
        chunk = sample_transport_chunk(a_model, a_saved, prefix, transport_start, device)
        prefix_status, applied = execute_transport_chunk(prefix, a_saved, chunk, 8)
        if prefix_status != "success" or applied != 8:
            break
    candidates = []
    chunks = []
    simulated = []
    if prefix_status == "success":
        for branch in range(candidates_per_layout):
            torch.manual_seed(derived_seed(layout, 32, branch, 7711))
            chunks.append(sample_transport_chunk(a_model, a_saved, prefix,
                                                 transport_start, device))
    else:
        chunks = [None] * candidates_per_layout
    # Score from the shared observed prefix and proposed actions before any
    # disposable candidate simulation or terminal-state feature calculation.
    critic_scores = (score_chunks(*critic, prefix, chunks, a_saved, layout)
                     if critic is not None and prefix_status == "success" else None)
    critic_choice = int(np.argmax(critic_scores)) if critic_scores is not None else 0
    geometry = Environment(layout, retrieval_mode=True, task_variant="oriented_box",
                           retrieval_geometry="conveyor")
    for branch in range(candidates_per_layout):
        trial = copy.deepcopy(prefix)
        chunk = chunks[branch]
        status = "prefix_failed" if prefix_status != "success" else "success"
        if status == "success":
            status, applied = execute_transport_chunk(trial, a_saved, chunk, 8)
            if status == "success" and applied == 8:
                valid, status = execute_handoff(trial)
            else:
                valid = False
        else:
            valid = False
        if valid:
            item = candidate_from_terminal(layout, trial, branch, geometry)
            x = np.clip((features(layout, item) - mean) / scale, -8, 8).astype(np.float32)
            with torch.no_grad():
                item["scorer_probability"] = float(torch.sigmoid(
                    scorer(torch.from_numpy(x[None]))[0]))
        else:
            item = {"a_sample": branch, "a_success": False,
                    "scorer_probability": 0.0,
                    "same_first_target_side": None,
                    "projected_conveyor_clearance": None}
        item["a_status"] = status
        candidates.append(item)
        simulated.append(trial)
    method_rows = {}
    methods = METHODS + (("chunk_critic",) if critic is not None else ())
    for method in methods:
        chosen = critic_choice if method == "chunk_critic" else choose(candidates, method)
        live = copy.deepcopy(prefix)
        status = "prefix_failed" if prefix_status != "success" else "success"
        a_success = False
        if status == "success" and chunks[chosen] is not None:
            status, applied = execute_transport_chunk(live, a_saved, chunks[chosen], 8)
            if status == "success" and applied == 8:
                a_success, status = execute_handoff(live)
        if a_success:
            assert np.allclose(live.box, simulated[chosen].box)
            assert np.allclose(live.box_velocity, simulated[chosen].box_velocity)
        outcomes = []
        for b_sample in range(b_trials):
            if a_success:
                execution = copy.deepcopy(live)
                result = run_dual_b(execution, b_model, b_saved,
                                    derived_seed(layout, b_sample, 61023),
                                    device, budget, "wall_only")
            else:
                result = {"success": False, "status": "a_failed", "steps": 0}
            outcomes.append(result)
        method_rows[method] = {"selected_a_sample": chosen,
                               "a_success": bool(a_success), "a_status": status,
                               "b_successes": [bool(item["success"]) for item in outcomes],
                               "b_statuses": [item["status"] for item in outcomes],
                               "chain_success_rate": float(np.mean([
                                   item["success"] for item in outcomes]))}
    demo_pair = None
    if capture_demo:
        winner_method = "chunk_critic" if critic is not None else "learned_scorer"
        for baseline in ("projected_conveyor_clearance", "same_first_target_side",
                         "local_success", "unsteered"):
            for sample in range(b_trials):
                winner = method_rows[winner_method]
                loser = method_rows[baseline]
                if (winner["a_success"] and loser["a_success"]
                        and winner["b_successes"][sample]
                        and not loser["b_successes"][sample]):
                    def replay(method: str) -> Environment:
                        chosen = method_rows[method]["selected_a_sample"]
                        scene = copy.deepcopy(prefix)
                        replay_status, replay_applied = execute_transport_chunk(
                            scene, a_saved, chunks[chosen], 8)
                        assert replay_status == "success" and replay_applied == 8
                        valid, _ = execute_handoff(scene)
                        assert valid
                        replay_result = run_dual_b(
                            scene, b_model, b_saved,
                            derived_seed(layout, sample, 61023),
                            device, budget, "wall_only")
                        assert replay_result["success"] == method_rows[method][
                            "b_successes"][sample]
                        return scene
                    demo_pair = (winner_method, baseline, sample,
                                 replay(winner_method), replay(baseline))
                    break
            if demo_pair is not None:
                break
    row = {"layout_seed": layout, "prefix_status": prefix_status,
           "chunk_critic_scores": (critic_scores.tolist()
                                   if critic_scores is not None else None),
           "candidates": [{"a_sample": item["a_sample"],
                           "a_success": item["a_success"],
                           "a_status": item["a_status"],
                           "scorer_probability": item["scorer_probability"],
                           "same_first_target_side": item["same_first_target_side"],
                           "projected_conveyor_clearance": item["projected_conveyor_clearance"]}
                          for item in candidates],
           "methods": method_rows}
    return row, demo_pair


def summarize(rows: list[dict]) -> dict:
    methods = tuple(rows[0]["methods"])
    rates = {method: float(np.mean([
        row["methods"][method]["chain_success_rate"] for row in rows]))
        for method in methods}
    rng = np.random.default_rng(4271)
    samples = rng.integers(0, len(rows), size=(10000, len(rows)))
    gains = {}
    for baseline in METHODS[:-1]:
        difference = np.asarray([
            row["methods"]["learned_scorer"]["chain_success_rate"]
            - row["methods"][baseline]["chain_success_rate"] for row in rows])
        gains[baseline] = {"mean": float(difference.mean()),
                           "layout_bootstrap_95_interval": np.quantile(
                               difference[samples].mean(axis=1), [0.025, 0.975]).tolist()}
    state_rules = ("same_first_target_side", "projected_conveyor_clearance")
    go = all(gains[name]["mean"] >= 0.05
             and gains[name]["layout_bootstrap_95_interval"][0] > 0
             for name in state_rules)
    critic_gains = {}
    if "chunk_critic" in methods:
        for baseline in METHODS:
            difference = np.asarray([
                row["methods"]["chunk_critic"]["chain_success_rate"]
                - row["methods"][baseline]["chain_success_rate"] for row in rows])
            critic_gains[baseline] = {"mean": float(difference.mean()),
                "layout_bootstrap_95_interval": np.quantile(
                    difference[samples].mean(axis=1), [0.025, 0.975]).tolist()}
    return {"layout_count": len(rows), "chain_success_rates": rates,
            "scorer_paired_gains": gains,
            "chunk_critic_paired_gains": critic_gains,
            "state_rule_go_criterion": "online scorer gains >=5 points with positive layout-bootstrap lower bound versus both fixed geometric rules",
            "state_rule_go_criterion_met": go,
            "a_success_rates": {method: float(np.mean([
                row["methods"][method]["a_success"] for row in rows]))
                for method in methods}}


def save_plot(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = report["summary"]["chain_success_rates"]
    labels = {"unsteered": "Unsteered",
              "local_success": "A success only",
              "same_first_target_side": "Target-side rule",
              "projected_conveyor_clearance": "Conveyor rule",
              "learned_scorer": "Terminal scorer",
              "chunk_critic": "Chunk critic"}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    methods = tuple(rates)
    bars = ax.bar([labels[name] for name in methods],
                  [rates[name] for name in methods],
                  color=["#888888", "#7a9bba", "#d58c30", "#c7ac53",
                         "#39a66b", "#9261b0"][:len(methods)])
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
                f"{value:.1%}", ha="center", va="bottom")
    ax.set(ylabel="A → learned B chain success", ylim=(0, 0.9),
           title=f"Online final-chunk steering ({report['summary']['layout_count']} new layouts)")
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-start", type=int, default=1200)
    parser.add_argument("--layout-count", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--b-trials", type=int, default=4)
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--a-checkpoint", type=Path, default=A_CHECKPOINT)
    parser.add_argument("--b-checkpoint", type=Path, default=B_CHECKPOINT)
    parser.add_argument("--scorer-checkpoint", type=Path, default=SCORER_CHECKPOINT)
    parser.add_argument("--chunk-critic-checkpoint", type=Path)
    parser.add_argument("--parts-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--demo-dir", type=Path)
    args = parser.parse_args()
    if min(args.layout_count, args.candidates, args.b_trials, args.budget) < 1:
        parser.error("layout, candidate, trial, and action budgets must be positive")
    device = torch.device("cpu")
    a_model, a_saved = load_policy(args.a_checkpoint, device)
    b_model, b_saved = load_b_policy(args.b_checkpoint, device)
    scorer, mean, scale, train_layouts = load_scorer(args.scorer_checkpoint)
    critic_saved = (load_chunk_critic(args.chunk_critic_checkpoint)
                    if args.chunk_critic_checkpoint else None)
    critic = critic_saved[:3] if critic_saved else None
    layouts = list(range(args.layout_start, args.layout_start + args.layout_count))
    if set(layouts) & set(train_layouts):
        parser.error("evaluation layouts overlap scorer training layouts")
    if critic_saved and set(layouts) & set(critic_saved[3]["all_training_layout_seeds"]):
        parser.error("evaluation layouts overlap chunk critic training layouts")
    signature = {"a_checkpoint": str(args.a_checkpoint),
                 "b_checkpoint": str(args.b_checkpoint),
                 "scorer_checkpoint": str(args.scorer_checkpoint),
                 "chunk_critic_checkpoint": str(args.chunk_critic_checkpoint),
                 "candidates": args.candidates, "b_trials": args.b_trials,
                 "budget": args.budget}
    rows = []
    demo_files = []
    for layout in layouts:
        part_path = args.parts_dir / f"layout_{layout}.json" if args.parts_dir else None
        if part_path is not None and part_path.exists():
            saved = json.loads(part_path.read_text())
            if saved["signature"] != signature:
                raise ValueError(f"stale online steering part: {part_path}")
            row = saved["row"]
        else:
            row, demo_pair = run_layout(layout, a_model, a_saved, b_model, b_saved,
                                        scorer, mean, scale, args.candidates,
                                        args.b_trials, args.budget,
                                        capture_demo=bool(args.demo_dir and not demo_files),
                                        critic=critic)
            if part_path is not None:
                part_path.parent.mkdir(parents=True, exist_ok=True)
                part_path.write_text(json.dumps({"signature": signature, "row": row}) + "\n")
            if demo_pair is not None and args.demo_dir and not demo_files:
                from visualize import save_gif, save_plot as save_trajectory_plot
                winner_method, baseline, b_sample, winning, losing = demo_pair
                args.demo_dir.mkdir(parents=True, exist_ok=True)
                stem = f"online_final_chunk_layout{layout}_b{b_sample}"
                for label, env, success in ((f"{winner_method}_success", winning, True),
                                            (f"{baseline}_failure", losing, False)):
                    png = args.demo_dir / f"{stem}_{label}.png"
                    gif = args.demo_dir / f"{stem}_{label}.gif"
                    save_trajectory_plot(env, png, True, success)
                    save_gif(env, gif, success)
                    demo_files.extend([str(png), str(gif)])
        rows.append(row)
        print(f"Completed online steering layout {layout}", flush=True)
    report = {"split": "fresh_test", "layout_seeds": layouts,
              "a_checkpoint": str(args.a_checkpoint),
              "b_checkpoint": str(args.b_checkpoint),
              "scorer_checkpoint": str(args.scorer_checkpoint),
              "chunk_critic_checkpoint": str(args.chunk_critic_checkpoint),
              "candidate_count": args.candidates, "b_trials": args.b_trials,
              "b_action_budget": args.budget,
              "summary": summarize(rows), "demo_files": demo_files,
              "layout_results": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        save_plot(report, args.plot)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
