"""Evaluate two sequential learned retrievals after frozen diffusion Skill A."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from environment import Action, Environment
from evaluate_b_diffusion import learned_retrieval, load_b_policy
from evaluate_transport import CHECKPOINT as A_CHECKPOINT
from evaluate_transport import load_policy as load_a_policy, transport_on_env
from retrieval_skill import retrieve_and_deliver
from skills import _move_to
from train_diffusion import choose_device
from transport_skill import handoff_to_b, setup_grasp


ROOT = Path(__file__).resolve().parent
B_CHECKPOINT = ROOT / "data" / "models" / "skill_b_oriented_box_random_goals_diffusion.pt"


def run_dual_b(env: Environment, model, saved: dict, seed: int,
               device: torch.device, budget: int = 400,
               collision_filter: bool | str = "wall_only",
               require_start: bool = True) -> dict:
    """Run B twice in one environment; the second target is present from reset."""
    first = (learned_retrieval(env, model, saved, seed, device, budget, collision_filter)
             if model is not None else retrieve_and_deliver(
                 env, seed, budget, require_start=require_start))
    if not first["success"]:
        return {"success": False, "status": f"first:{first['status']}",
                "steps": first["steps"], "first": first}
    try:
        env.step(Action((0.0, 0.0), "next_target"), "B_switch_target")
        _move_to(env, env.start, noisy=False, phase="B_return")
    except ValueError as error:
        return {"success": False, "status": f"return:{error}",
                "steps": first["steps"], "first": first}
    second_seed = int(np.random.SeedSequence([seed, 2]).generate_state(1)[0])
    second = (learned_retrieval(env, model, saved, second_seed, device, budget,
                                collision_filter) if model is not None else
              retrieve_and_deliver(env, second_seed, budget))
    success = bool(second["success"] and env.completed_deliveries == 1)
    return {"success": success,
            "status": "success" if success else f"second:{second['status']}",
            "steps": first["steps"] + second["steps"],
            "first": first, "second": second}


def evaluate(b_checkpoint: Path = B_CHECKPOINT, layout_start: int = 140,
             layout_count: int = 20, a_samples_per_layout: int = 6,
             b_samples_per_a: int = 8, budget: int = 400,
             device_name: str = "cpu", output: Path | None = None,
             parts_dir: Path | None = None,
             a_checkpoint: Path = A_CHECKPOINT,
             require_parking_bay: bool = False,
             parking_layout: str = "four",
             retrieval_geometry: str = "far",
             release_only_handoff: bool = False,
             conveyor_speed: float = 0.018,
             conveyor_mode: str = "layout") -> dict:
    if min(layout_count, a_samples_per_layout, b_samples_per_a, budget) < 1:
        raise ValueError("layout, candidate, trial, and action budgets must be positive")
    device = choose_device(device_name)
    a_model, a_saved = load_a_policy(a_checkpoint, device)
    b_model, b_saved = load_b_policy(b_checkpoint, device)
    if b_saved["config"].get("task_variant") != "oriented_box":
        raise ValueError("requires an oriented-box B checkpoint")
    layouts = list(range(layout_start, layout_start + layout_count))
    rows = []
    for layout in layouts:
        signature = {"layout_seed": layout, "b_checkpoint": str(b_checkpoint),
                     "a_checkpoint": str(a_checkpoint),
                     "require_parking_bay": require_parking_bay,
                     "parking_layout": parking_layout,
                     "retrieval_geometry": retrieval_geometry,
                     "release_only_handoff": release_only_handoff,
                     "conveyor_speed": conveyor_speed,
                     "conveyor_mode": conveyor_mode,
                     "a_samples_per_layout": a_samples_per_layout,
                     "b_samples_per_a": b_samples_per_a, "budget": budget}
        part_path = parts_dir / f"layout_{layout}.json" if parts_dir else None
        if part_path is not None and part_path.exists():
            part = json.loads(part_path.read_text())
            if part["signature"] != signature:
                raise ValueError(f"stale dual-retrieval part: {part_path}")
            rows.extend(part["rows"])
            print(f"Reused dual retrieval layout {layout}", flush=True)
            continue
        layout_rows = []
        for a_sample in range(a_samples_per_layout):
            a_seed = int(np.random.SeedSequence([layout, a_sample, 61021])
                         .generate_state(1)[0])
            torch.manual_seed(a_seed)
            env = Environment(layout, rollout_seed=a_seed, retrieval_mode=True,
                              task_variant="oriented_box", parking_layout=parking_layout,
                              retrieval_geometry=retrieval_geometry,
                              conveyor_speed=conveyor_speed,
                              conveyor_mode=conveyor_mode)
            setup_grasp(env)
            a_success, a_status = transport_on_env(a_model, a_saved, env, device)
            if a_success:
                try:
                    handoff_to_b(env, return_to_start=not release_only_handoff)
                except ValueError:
                    a_success, a_status = False, "handoff_failed"
            if a_success and require_parking_bay and not env.parking_bay_success():
                a_success, a_status = False, "outside_parking_bay"
            if a_success and retrieval_geometry == "conveyor":
                env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
            for b_sample in range(b_samples_per_a):
                row = {"layout_seed": layout, "a_sample": a_sample,
                       "b_sample": b_sample, "a_success": bool(a_success),
                       "a_status": a_status, "terminal_box": env.box.tolist(),
                       "terminal_box_heading": float(env.box_heading),
                       "terminal_robot": env.robot.tolist(),
                       "terminal_robot_heading": float(env.heading),
                       "terminal_box_velocity": env.box_velocity.tolist()}
                if a_success:
                    b_seed = int(np.random.SeedSequence([layout, b_sample, 61023])
                                 .generate_state(1)[0])
                    row["learned_b"] = run_dual_b(copy.deepcopy(env), b_model, b_saved,
                                                   b_seed, device, budget, "wall_only",
                                                   not release_only_handoff)
                    row["scripted_b"] = run_dual_b(copy.deepcopy(env), None, {},
                                                    b_seed, device, budget, False,
                                                    not release_only_handoff)
                layout_rows.append(row)
        rows.extend(layout_rows)
        if part_path is not None:
            parts_dir.mkdir(parents=True, exist_ok=True)
            part_path.write_text(json.dumps({"signature": signature,
                                             "rows": layout_rows}) + "\n")
        print(f"Completed dual retrieval layout {layout}", flush=True)
    a_successes = sum(row["a_success"] for row in rows)
    learned_successes = sum(row.get("learned_b", {}).get("success", False) for row in rows)
    scripted_successes = sum(row.get("scripted_b", {}).get("success", False) for row in rows)
    report = {"split": "test", "task_variant": "oriented_box", "dual_retrieval": True,
              "require_parking_bay": require_parking_bay,
              "parking_layout": parking_layout,
              "retrieval_geometry": retrieval_geometry,
              "release_only_handoff": release_only_handoff,
              "conveyor_speed": conveyor_speed,
              "conveyor_mode": conveyor_mode,
              "a_checkpoint": str(a_checkpoint),
              "layouts": len(layouts), "layout_seeds": layouts, "rollouts": len(rows),
              "a_samples_per_layout": a_samples_per_layout,
              "b_samples_per_a": b_samples_per_a,
              "b_action_budget": budget, "b_checkpoint": str(b_checkpoint),
              "collision_filter": "wall_only", "common_b_seeds": True,
              "a_successes": a_successes,
              "learned_chain_successes": learned_successes,
              "scripted_chain_successes": scripted_successes,
              "learned_b_given_a": learned_successes / a_successes if a_successes else None,
              "scripted_b_given_a": scripted_successes / a_successes if a_successes else None,
              "episodes": rows}
    output = output or ROOT / "data" / "models" / f"dual_retrieval_pool_{layout_start}_{layouts[-1]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-checkpoint", type=Path, default=B_CHECKPOINT)
    parser.add_argument("--a-checkpoint", type=Path, default=A_CHECKPOINT)
    parser.add_argument("--require-parking-bay", action="store_true")
    parser.add_argument("--parking-layout", choices=("four", "eight"), default="four")
    parser.add_argument("--retrieval-geometry", choices=("far", "near", "dock_near", "conveyor"),
                        default="far")
    parser.add_argument("--release-only-handoff", action="store_true")
    parser.add_argument("--conveyor-speed", type=float, default=0.018)
    parser.add_argument("--conveyor-mode", choices=("layout", "orientation"),
                        default="layout")
    parser.add_argument("--layout-start", type=int, default=140)
    parser.add_argument("--layout-count", type=int, default=20)
    parser.add_argument("--a-samples-per-layout", type=int, default=6)
    parser.add_argument("--b-samples-per-a", type=int, default=8)
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--parts-dir", type=Path,
                        help="save completed layouts for safe resume")
    args = parser.parse_args()
    result = evaluate(args.b_checkpoint, args.layout_start, args.layout_count,
                      args.a_samples_per_layout, args.b_samples_per_a,
                      args.budget, args.device, args.output, args.parts_dir,
                      args.a_checkpoint, args.require_parking_bay,
                      args.parking_layout, args.retrieval_geometry,
                      args.release_only_handoff, args.conveyor_speed,
                      args.conveyor_mode)
    print(f"Skill A success: {result['a_successes']}/{result['rollouts']}")
    print(f"A to two learned B retrievals: {result['learned_chain_successes']}/{result['rollouts']}")
    print(f"A to two scripted B retrievals: {result['scripted_chain_successes']}/{result['rollouts']}")


if __name__ == "__main__":
    main()
