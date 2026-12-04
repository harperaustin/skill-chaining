"""Fit a small B-success predictor on A terminal states and audit new layouts.

Inputs are existing headroom reports. Training and evaluation layouts must be
disjoint. Evaluation uses only trials that were held out from B-probe ranking.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audit_state_knn import features as state_features
from environment import Environment
from oracle_headroom_fixed_manip import (STATE_ONLY_BASELINES, dock_pose_score,
                                         projected_box, route_score)


SCORE_FEATURES = ("lane_distance", "same_first_dock_side",
                  "same_first_target_side", "closest_robot_to_target",
                  "robot_facing_target", "dock_pose_clearance",
                  "projected_conveyor_clearance", "nominal_route_score",
                  "route_score", "mean_route_score")


def features(layout_seed: int, candidate: dict) -> np.ndarray:
    return np.concatenate((state_features(layout_seed, candidate, "conveyor"),
                           np.asarray([candidate[name] for name in SCORE_FEATURES],
                                      dtype=float)))


def candidate_from_terminal(layout_seed: int, env: Environment,
                            a_sample: int, geometry: Environment | None = None) -> dict:
    """Compute the same state features used to train the scorer, without B rollouts."""
    geometry = geometry or Environment(layout_seed, retrieval_mode=True,
                                       task_variant="oriented_box",
                                       retrieval_geometry="conveyor")
    box = env.box
    robot = env.robot
    box_heading = float(env.box_heading)
    target_vector = geometry.target - robot
    first_route = route_score(layout_seed, box.tolist(), "oriented_box",
                              box_heading, retrieval_geometry="conveyor",
                              robot_position=robot.tolist())
    second_route = route_score(layout_seed, box.tolist(), "oriented_box",
                               box_heading, second_target=True,
                               retrieval_geometry="conveyor")
    nominal_first = route_score(layout_seed, box.tolist(), "oriented_box",
                                box_heading, best_route=False,
                                retrieval_geometry="conveyor",
                                robot_position=robot.tolist())
    nominal_second = route_score(layout_seed, box.tolist(), "oriented_box",
                                 box_heading, best_route=False, second_target=True,
                                 retrieval_geometry="conveyor")
    forecast_scores = []
    for time, second in ((80, False), (180, False), (300, True), (430, True)):
        forecast = projected_box(box.tolist(), env.box_velocity.tolist(),
                                 geometry.start[1], time)
        forecast_scores.append(route_score(layout_seed, forecast, "oriented_box",
                                           box_heading, second_target=second,
                                           retrieval_geometry="conveyor"))
    return {"a_sample": a_sample, "a_success": True,
            "terminal_box": box.tolist(), "terminal_box_heading": box_heading,
            "terminal_robot": robot.tolist(),
            "terminal_robot_heading": float(env.heading),
            "terminal_box_velocity": env.box_velocity.tolist(),
            "lane_distance": float(abs(box[1] - geometry.start[1])),
            "same_first_dock_side": float((box[1] - geometry.start[1])
                                          * np.sign(geometry.dropoff[1] - geometry.start[1])),
            "same_first_target_side": float((box[1] - geometry.start[1])
                                            * np.sign(geometry.target[1] - geometry.start[1])),
            "closest_robot_to_target": -float(np.linalg.norm(target_vector)),
            "robot_facing_target": float(np.dot(
                np.array([np.cos(env.heading), np.sin(env.heading)]),
                target_vector / max(np.linalg.norm(target_vector), 1e-8))),
            "dock_pose_clearance": dock_pose_score(box.tolist(), box_heading,
                                                     (geometry.dropoff,
                                                      geometry.secondary_dropoff)),
            "projected_conveyor_clearance": float(min(forecast_scores)),
            "nominal_route_score": min(nominal_first, nominal_second),
            "route_score": min(first_route, second_route),
            "mean_route_score": (first_route + second_route) / 2}


def training_examples(reports: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    examples = []
    for report in reports:
        if report["retrieval_geometry"] != "conveyor":
            raise ValueError("terminal scorer expects conveyor reports")
        probes = report["probe_b_trials_per_candidate"]
        evaluations = report["independent_b_trials_per_candidate"]
        for layout in report["layout_results"]:
            for candidate in layout["candidates"]:
                if not candidate["a_success"]:
                    continue
                label = ((candidate["probe_rate"] * probes
                          + candidate["evaluation_rate"] * evaluations)
                         / (probes + evaluations))
                examples.append((layout["layout_seed"],
                                 features(layout["layout_seed"], candidate), label))
    if not examples:
        raise ValueError("no successful A terminal states")
    seeds, x, y = zip(*examples)
    return np.asarray(seeds), np.asarray(x), np.asarray(y)


class Scorer(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 64), nn.SiLU(),
                                    nn.Linear(64, 64), nn.SiLU(),
                                    nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def fit(reports: list[dict], epochs: int = 250, seed: int = 0) -> tuple[Scorer, np.ndarray, np.ndarray, dict]:
    layout_seeds, x, y = training_examples(reports)
    unique = np.unique(layout_seeds)
    rng = np.random.default_rng(seed)
    val_layouts = set(rng.choice(unique, size=max(1, len(unique) // 5), replace=False))
    is_val = np.isin(layout_seeds, list(val_layouts))
    if not np.any(~is_val):
        raise ValueError("need at least two training layouts")
    mean = x[~is_val].mean(axis=0)
    scale = np.maximum(x[~is_val].std(axis=0), 0.1)
    normalized = np.clip((x - mean) / scale, -8, 8).astype(np.float32)
    tx = torch.from_numpy(normalized)
    ty = torch.from_numpy(y.astype(np.float32))
    train_ids = torch.from_numpy(np.flatnonzero(~is_val))
    val_ids = torch.from_numpy(np.flatnonzero(is_val))
    torch.manual_seed(seed)
    model = Scorer(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = train_ids[torch.randperm(len(train_ids))]
        for batch in permutation.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[batch]), ty[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(tx[val_ids]), ty[val_ids]))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= 35:
            break
    model.load_state_dict(best_state)
    model.eval()
    metadata = {"training_layouts": int(len(unique) - len(val_layouts)),
                "validation_layouts": len(val_layouts),
                "training_a_states": int((~is_val).sum()),
                "validation_a_states": int(is_val.sum()),
                "best_epoch": best_epoch, "validation_bce": best_loss,
                "seed": seed}
    return model, mean, scale, metadata


def evaluate(model: Scorer, mean: np.ndarray, scale: np.ndarray,
             report: dict, candidate_budget: int) -> dict:
    rates = {"scorer": []}
    rates.update({name: [] for name in STATE_ONLY_BASELINES})
    rates["b_probe_oracle"] = []
    selections = []
    for layout in report["layout_results"]:
        candidates = layout["candidates"][:candidate_budget]
        eligible = [item for item in candidates if item["a_success"]]
        if eligible:
            x = np.asarray([features(layout["layout_seed"], item)
                            for item in eligible])
            normalized = np.clip((x - mean) / scale, -8, 8).astype(np.float32)
            with torch.no_grad():
                scores = model(torch.from_numpy(normalized)).numpy()
            selected = eligible[int(np.argmax(scores))]
            rates["scorer"].append(selected["evaluation_rate"])
            selections.append({"layout_seed": layout["layout_seed"],
                               "selected_a_sample": selected["a_sample"],
                               "predicted_b_success": float(torch.sigmoid(
                                   torch.tensor(np.max(scores))).item()),
                               "held_out_b_success": selected["evaluation_rate"]})
        else:
            rates["scorer"].append(0.0)
            selections.append({"layout_seed": layout["layout_seed"],
                               "selected_a_sample": None,
                               "predicted_b_success": 0.0,
                               "held_out_b_success": 0.0})
        for name in rates:
            if name != "scorer":
                rates[name].append(
                    layout["selected"][str(candidate_budget)][name]["evaluation_rate"])
    selected = np.asarray(rates["scorer"])
    rng = np.random.default_rng(4271)
    samples = rng.integers(0, len(selected), size=(10000, len(selected)))
    baselines = {}
    for name, values in rates.items():
        if name == "scorer":
            continue
        difference = selected - np.asarray(values)
        baselines[name] = {"success": float(np.mean(values)),
                           "scorer_minus_baseline": float(difference.mean()),
                           "layout_bootstrap_95_interval": np.quantile(
                               difference[samples].mean(axis=1), [0.025, 0.975]).tolist()}
    state_only_go = all(
        baselines[name]["scorer_minus_baseline"] >= 0.05
        and baselines[name]["layout_bootstrap_95_interval"][0] > 0
        for name in STATE_ONLY_BASELINES)
    return {"evaluation_layouts": len(report["layout_results"]),
            "candidate_budget": candidate_budget,
            "scorer_success": float(selected.mean()), "baselines": baselines,
            "state_only_go_criterion": "scorer gains >=5 points with positive layout-bootstrap lower bound versus every prespecified state-only rule",
            "state_only_go_criterion_met": state_only_go,
            "layout_selections": selections}


def save_plot(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baselines = result["baselines"]
    strongest = max(STATE_ONLY_BASELINES, key=lambda name: baselines[name]["success"])
    names = ["First A success", "Best state rule\n" + strongest.replace("_", " "),
             "Four-probe oracle", "Learned state scorer"]
    values = [baselines["first_a_success"]["success"],
              baselines[strongest]["success"],
              baselines["b_probe_oracle"]["success"], result["scorer_success"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, values, color=["#888888", "#d58c30", "#5b83bd", "#39a66b"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
                f"{value:.1%}", ha="center", va="bottom")
    gain = baselines[strongest]
    low, high = gain["layout_bootstrap_95_interval"]
    ax.set(ylabel="Held-out A → learned B chain success", ylim=(0, 0.9),
           title=f"Final A chunk selection on {result['evaluation_layouts']} new layouts")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.5, 0.02,
             f"Scorer − best state rule: {gain['scorer_minus_baseline']:+.1%} "
             f"(layout-bootstrap 95%: {low:+.1%} to {high:+.1%})",
             ha="center", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+")
    parser.add_argument("--load-checkpoint", type=Path)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evaluation = json.loads(args.evaluation.read_text())
    if args.load_checkpoint:
        if args.training or args.checkpoint:
            parser.error("--load-checkpoint cannot be combined with --training or --checkpoint")
        saved = torch.load(args.load_checkpoint, map_location="cpu", weights_only=True)
        if set(saved["training_layout_seeds"]) & set(evaluation["layout_seeds"]):
            raise ValueError("training and evaluation layouts must be disjoint")
        mean = saved["feature_mean"].numpy()
        scale = saved["feature_scale"].numpy()
        metadata = saved["metadata"]
        model = Scorer(len(mean))
        model.load_state_dict(saved["model"])
        model.eval()
    else:
        if not args.training:
            parser.error("provide --training or --load-checkpoint")
        training = [json.loads(path.read_text()) for path in args.training]
        train_layouts = set().union(*(set(report["layout_seeds"]) for report in training))
        if train_layouts & set(evaluation["layout_seeds"]):
            raise ValueError("training and evaluation layouts must be disjoint")
        model, mean, scale, metadata = fit(training, seed=args.seed)
    result = evaluate(model, mean, scale, evaluation, args.candidate_budget)
    result["training"] = metadata
    result["training_reports"] = ([str(path) for path in args.training]
                                  if args.training else None)
    result["loaded_checkpoint"] = str(args.load_checkpoint) if args.load_checkpoint else None
    result["evaluation_report"] = str(args.evaluation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.plot:
        save_plot(result, args.plot)
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(),
                    "feature_mean": torch.from_numpy(mean),
                    "feature_scale": torch.from_numpy(scale), "metadata": metadata,
                    "feature_names": list(SCORE_FEATURES),
                    "training_layout_seeds": sorted(train_layouts)}, args.checkpoint)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
