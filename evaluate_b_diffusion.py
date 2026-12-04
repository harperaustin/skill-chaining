"""Roll out a learned full retrieval Skill B after frozen diffusion Skill A."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from diffusion_policy import SkillADiffusion
from environment import Action, Environment
from evaluate_diffusion import legal_delta
from evaluate_transport import CHECKPOINT as A_CHECKPOINT
from evaluate_transport import load_policy as load_a_policy, transport_on_env
from generate_b_demonstrations import FEATURE_NAMES, MANIP_FEATURE_NAMES, ORIENTED_FEATURE_NAMES, observation, split_layouts
from retrieval_skill import DEFAULT_BUDGET, retrieve_and_deliver
from train_diffusion import choose_device
from transport_skill import handoff_to_b, setup_grasp


ROOT = Path(__file__).resolve().parent
SPARSE_RELEASE_CHECKPOINT = ROOT / "data" / "models" / "skill_b_waypoint_diffusion.pt"
B_CHECKPOINT = ROOT / "data" / "models" / "skill_b_waypoint_release_diffusion.pt"


def load_b_policy(checkpoint: Path, device: torch.device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = saved["config"]
    expected_features = (ORIENTED_FEATURE_NAMES if config.get("task_variant") == "oriented_box" else
                         MANIP_FEATURE_NAMES if config.get("task_variant") == "fixed_manipulation"
                         else FEATURE_NAMES)
    if config["action_dim"] != 3 or config["observation_dim"] != len(expected_features):
        raise ValueError("checkpoint is not a retrieval policy")
    model = SkillADiffusion(config["observation_horizon"], config["prediction_horizon"],
                           config["hidden"], config["diffusion_steps"],
                           config["action_dim"], config["observation_dim"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved


def learned_retrieval(env: Environment, model, saved: dict, seed: int,
                      device: torch.device, budget: int = DEFAULT_BUDGET,
                      collision_filter: bool | str = False) -> dict:
    """Learned movement and gripper desire; geometric checks only validate events."""
    if not env.retrieval_mode or env.grasped or env.target_grasped:
        raise ValueError("B requires a free gripper in retrieval mode")
    if saved["config"].get("task_variant", "route") != env.task_variant:
        raise ValueError("B checkpoint and environment task variants differ")
    torch.manual_seed(seed)
    norm = saved["normalizer"]
    obs_mean = np.asarray(norm["observation_mean"])
    obs_std = np.asarray(norm["observation_std"])
    action_mean = np.asarray(norm["action_mean"])
    action_std = np.asarray(norm["action_std"])
    horizon = saved["config"]["execution_horizon"]
    b_start = len(env.frames) - 1
    steps = 0
    grasp_events = 0
    while steps < budget:
        recent = env.frames[b_start:][-model.observation_horizon:]
        history = [recent[0]] * (model.observation_horizon - len(recent)) + recent
        obs = np.stack([observation(frame, env.task_variant) for frame in history])
        normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
        chunk = model.sample(torch.from_numpy(normalized).to(device))[0].cpu().numpy()
        for predicted in chunk[:min(horizon, budget - steps)]:
            desired_grasp = bool(predicted[2] >= 0)
            try:
                if (desired_grasp and not env.target_grasped
                        and np.linalg.norm(env.robot - env.target) <= 0.06
                        and (env.task_variant not in ("fixed_manipulation", "oriented_box")
                             or env._heading_aligned(env.heading))):
                    env.step(Action((0.0, 0.0), "grasp_target"), "B_learned_grasp")
                    grasp_events += 1
                elif (not desired_grasp and env.target_grasped
                      and np.linalg.norm(env.target - env.dropoff) <= 0.12
                      and (env.task_variant not in ("fixed_manipulation", "oriented_box")
                           or env._heading_aligned(env.target_heading))):
                    env.step(Action((0.0, 0.0), "release_target"), "B_learned_release")
                else:
                    proposed = np.clip(predicted[:2], -4.0, 4.0) * action_std + action_mean
                    if saved["config"].get("action_kind", "movement") == "waypoint":
                        error = proposed - env.robot
                        distance = np.linalg.norm(error)
                        movement = error / distance * min(0.075, distance) if distance > 1e-8 else np.zeros(2)
                    else:
                        movement = proposed
                    phase = "B_learned_carry" if env.target_grasped else "B_learned_approach"
                    movement = legal_delta(env, movement)
                    try:
                        env.step(Action(tuple(movement)), phase)
                    except ValueError as collision:
                        if (not collision_filter or np.linalg.norm(movement) < 1e-8
                                or collision_filter == "wall_only" and "wall" not in str(collision)):
                            raise
                        # A one-step collision filter may rotate a commanded
                        # movement; it does not choose a route or destination.
                        applied = False
                        for angle in (np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2,
                                      3 * np.pi / 4, -3 * np.pi / 4, np.pi):
                            rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                                 [np.sin(angle), np.cos(angle)]])
                            candidate = legal_delta(env, rotation @ movement)
                            try:
                                env.step(Action(tuple(candidate)), phase)
                                applied = True
                                break
                            except ValueError:
                                pass
                        if not applied:
                            raise
            except ValueError as error:
                return {"success": False, "status": f"collision_or_invalid: {error}",
                        "steps": steps, "grasp_events": grasp_events}
            steps += 1
            if grasp_events and not env.target_grasped:
                success = env.retrieval_success()
                return {"success": success, "status": "success" if success else "bad_release",
                        "steps": steps, "grasp_events": grasp_events}
    return {"success": False, "status": "timeout", "steps": steps,
            "grasp_events": grasp_events}


def evaluate(split: str = "val", a_checkpoint: Path = A_CHECKPOINT,
             b_checkpoint: Path = B_CHECKPOINT, a_samples_per_layout: int = 3,
             b_samples_per_a: int = 1, device_name: str = "cpu",
             budget: int = DEFAULT_BUDGET, save_demo: bool = False,
             collision_filter: bool | str = True, output: Path | None = None,
             task_variant: str = "route",
             layout_seeds: list[int] | None = None,
             save_gif_demo: bool = False,
             common_b_seeds: bool = False) -> dict:
    if split not in ("val", "test") or min(a_samples_per_layout, b_samples_per_a, budget) < 1:
        raise ValueError("invalid split or sample counts")
    device = choose_device(device_name)
    a_model, a_saved = load_a_policy(a_checkpoint, device)
    b_model, b_saved = load_b_policy(b_checkpoint, device)
    if b_saved["config"].get("task_variant", "route") != task_variant:
        raise ValueError("B checkpoint and requested task variant differ")
    layouts = split_layouts(split) if layout_seeds is None else np.asarray(layout_seeds, dtype=int)
    if not len(layouts) or len(set(layouts.tolist())) != len(layouts):
        raise ValueError("layout seeds must be nonempty and unique")
    rows = []
    saved_outcomes = set()
    for layout in layouts:
        for a_sample in range(a_samples_per_layout):
            a_seed = int(np.random.SeedSequence([int(layout), a_sample, 61021])
                         .generate_state(1)[0])
            torch.manual_seed(a_seed)
            env = Environment(int(layout), rollout_seed=a_seed, retrieval_mode=True,
                              task_variant=task_variant)
            setup_grasp(env)
            a_success, a_status = transport_on_env(a_model, a_saved, env, device)
            if a_success:
                try:
                    handoff_to_b(env)
                except ValueError:
                    a_success, a_status = False, "handoff_failed"
            for b_sample in range(b_samples_per_a):
                row = {"layout_seed": int(layout), "a_sample": a_sample,
                       "b_sample": b_sample, "a_success": bool(a_success),
                       "a_status": a_status, "terminal_box": env.box.tolist(),
                       "terminal_box_heading": float(env.box_heading),
                       "dropoff_work_area_clear": (env.dropoff_work_area_clear()
                                                   if a_success else None)}
                if a_success:
                    seed_parts = ([int(layout), b_sample, 61023] if common_b_seeds else
                                  [int(layout), a_sample, b_sample, 61022])
                    b_seed = int(np.random.SeedSequence(seed_parts)
                                 .generate_state(1)[0])
                    trial = copy.deepcopy(env)
                    learned = learned_retrieval(trial, b_model, b_saved, b_seed, device,
                                                budget, collision_filter)
                    scripted = retrieve_and_deliver(copy.deepcopy(env), b_seed, budget)
                    row.update({"learned_b": learned, "scripted_b": scripted})
                    demo_key = ((learned["success"], row["dropoff_work_area_clear"])
                                if task_variant == "service_bay" else learned["success"])
                    if (save_demo or save_gif_demo) and demo_key not in saved_outcomes:
                        import matplotlib
                        matplotlib.use("Agg")
                        from visualize import save_gif, save_plot
                        name = ("clear_success" if learned["success"] else
                                "clear_failure" if row["dropoff_work_area_clear"] else
                                "blocked_failure") if task_variant == "service_bay" else (
                                    "success" if learned["success"] else "failure")
                        prefix = {"route": "learned_b", "service_bay": "learned_b_service",
                                  "delivery_route": "learned_b_delivery",
                                  "mobile_dock": "learned_b_dock",
                                  "fixed_manipulation": "learned_b_fixed_manip",
                                  "oriented_box": "learned_b_oriented_box"}[task_variant]
                        if save_demo:
                            save_plot(trial, ROOT / "demo" / f"{prefix}_{split}_{name}.png",
                                      True, learned["success"])
                        if save_gif_demo:
                            save_gif(trial, ROOT / "demo" / f"{prefix}_{split}_{name}.gif",
                                     learned["success"])
                        saved_outcomes.add(demo_key)
                rows.append(row)
        print(f"Completed {task_variant} layout {int(layout)}", flush=True)
    a_successes = sum(row["a_success"] for row in rows)
    learned_successes = sum(row.get("learned_b", {}).get("success", False) for row in rows)
    scripted_successes = sum(row.get("scripted_b", {}).get("success", False) for row in rows)
    clear_rows = [row for row in rows if row["a_success"] and row["dropoff_work_area_clear"]]
    blocked_rows = [row for row in rows if row["a_success"] and not row["dropoff_work_area_clear"]]
    statuses = {}
    for row in rows:
        status = row.get("learned_b", {}).get("status", "a_failed")
        statuses[status] = statuses.get(status, 0) + 1
    state_rates = []
    mixed_layouts = 0
    for layout in layouts:
        rates = []
        for a_sample in range(a_samples_per_layout):
            matches = [row for row in rows if row["layout_seed"] == int(layout)
                       and row["a_sample"] == a_sample and row["a_success"]]
            if matches:
                rate = float(np.mean([row["learned_b"]["success"] for row in matches]))
                rates.append(rate)
                state_rates.append({"layout_seed": int(layout), "a_sample": a_sample,
                                    "terminal_box": matches[0]["terminal_box"],
                                    "terminal_box_heading": matches[0]["terminal_box_heading"],
                                    "learned_b_success_rate": rate})
        mixed_layouts += bool(rates and min(rates) < max(rates))
    report = {"split": split, "task_variant": task_variant,
              "layouts": len(layouts), "layout_seeds": layouts.tolist(), "rollouts": len(rows),
              "b_action_budget": budget,
              "b_checkpoint": str(b_checkpoint), "collision_filter": collision_filter,
              "common_b_seeds": common_b_seeds,
              "a_successes": a_successes, "learned_chain_successes": learned_successes,
              "scripted_chain_successes": scripted_successes,
              "learned_b_given_a": learned_successes / a_successes if a_successes else None,
              "scripted_b_given_a": scripted_successes / a_successes if a_successes else None,
              "clear_state_attempts": len(clear_rows),
              "blocked_state_attempts": len(blocked_rows),
              "learned_b_given_clear_state": (sum(row["learned_b"]["success"] for row in clear_rows)
                                               / len(clear_rows) if clear_rows else None),
              "learned_b_given_blocked_state": (sum(row["learned_b"]["success"] for row in blocked_rows)
                                                 / len(blocked_rows) if blocked_rows else None),
              "learned_statuses": statuses, "episodes": rows}
    report["mixed_learned_b_layouts"] = mixed_layouts
    report["a_terminal_state_rates"] = state_rates
    stem = {"route": "skill_b_diffusion_evaluation", "service_bay": "skill_b_service_evaluation",
            "delivery_route": "skill_b_delivery_evaluation",
            "mobile_dock": "skill_b_dock_evaluation",
            "fixed_manipulation": "skill_b_fixed_manip_evaluation",
            "oriented_box": "skill_b_oriented_box_evaluation"}[task_variant]
    output = output or ROOT / "data" / "models" / f"{stem}_{split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--task-variant", choices=("route", "service_bay", "delivery_route", "mobile_dock", "fixed_manipulation", "oriented_box"), default="route")
    parser.add_argument("--a-checkpoint", type=Path, default=A_CHECKPOINT)
    parser.add_argument("--b-checkpoint", type=Path, default=B_CHECKPOINT)
    parser.add_argument("--a-samples-per-layout", type=int, default=3)
    parser.add_argument("--b-samples-per-a", type=int, default=1)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-demo", action="store_true")
    parser.add_argument("--gif", action="store_true", help="animate one learned-B success and failure")
    parser.add_argument("--common-b-seeds", action="store_true",
                        help="share B randomness across A candidates on each layout")
    parser.add_argument("--collision-filter", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--wall-only-filter", action="store_true",
                        help="rotate wall collisions but leave parked-box collisions to the policy")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layout-start", type=int,
                        help="first seed in a disjoint layout audit range")
    parser.add_argument("--layout-count", type=int,
                        help="number of consecutive audit layout seeds")
    args = parser.parse_args()
    if (args.layout_start is None) != (args.layout_count is None):
        parser.error("--layout-start and --layout-count must be given together")
    if args.layout_count is not None and args.layout_count < 1:
        parser.error("--layout-count must be positive")
    layouts = (list(range(args.layout_start, args.layout_start + args.layout_count))
               if args.layout_start is not None else None)
    report = evaluate(args.split, args.a_checkpoint, args.b_checkpoint,
                      args.a_samples_per_layout, args.b_samples_per_a,
                      args.device, args.budget, args.save_demo,
                      "wall_only" if args.wall_only_filter else args.collision_filter,
                      args.output, args.task_variant, layouts,
                      args.gif, args.common_b_seeds)
    print(f"Skill A success: {report['a_successes']}/{report['rollouts']}")
    print(f"Learned B chain: {report['learned_chain_successes']}/{report['rollouts']}")
    print(f"Scripted B chain on the same A states: {report['scripted_chain_successes']}/{report['rollouts']}")
    print(f"Learned B statuses: {report['learned_statuses']}")
    print(f"Layouts with different learned-B rates across A states: {report['mixed_learned_b_layouts']}/{report['layouts']}")


if __name__ == "__main__":
    main()
