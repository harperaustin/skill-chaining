"""Collect successful retrieval demonstrations after frozen Skill A rollouts.

The scripted retrieval controller is an offline teacher only. Its actions and
gripper events are recorded from actual Environment.step transitions.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from environment import Action, Environment
from evaluate_transport import CHECKPOINT as A_CHECKPOINT, PREPARED as A_PREPARED
from evaluate_transport import (execute_transport_chunk, load_policy,
                                sample_transport_chunk, transport_on_env)
from retrieval_skill import DEFAULT_BUDGET, retrieve_and_deliver
from skills import _move_to
from train_diffusion import choose_device
from transport_skill import TRANSPORT_STEPS, handoff_to_b, setup_grasp


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "b_demonstrations"
PREPARED = ROOT / "data" / "b_prepared"
SERVICE_RAW = ROOT / "data" / "b_service_demonstrations"
SERVICE_PREPARED = ROOT / "data" / "b_service_prepared"
DELIVERY_RAW = ROOT / "data" / "b_delivery_demonstrations"
DELIVERY_PREPARED = ROOT / "data" / "b_delivery_prepared"
DOCK_RAW = ROOT / "data" / "b_dock_demonstrations"
DOCK_PREPARED = ROOT / "data" / "b_dock_prepared"
MANIP_RAW = ROOT / "data" / "b_fixed_manip_demonstrations"
MANIP_PREPARED = ROOT / "data" / "b_fixed_manip_prepared"
ORIENTED_RAW = ROOT / "data" / "b_oriented_box_demonstrations"
ORIENTED_PREPARED = ROOT / "data" / "b_oriented_box_prepared"
FEATURE_NAMES = ("robot_x", "robot_y", "box_x", "box_y", "target_x", "target_y",
                 "start_x", "start_y", "dropoff_x", "dropoff_y",
                 "initial_box_x", "initial_box_y", "target_grasped")
MANIP_FEATURE_NAMES = FEATURE_NAMES + ("heading_cos", "heading_sin")
ORIENTED_FEATURE_NAMES = MANIP_FEATURE_NAMES + ("box_heading_cos", "box_heading_sin")


def observation(frame, task_variant: str = "route") -> np.ndarray:
    values = [*frame.robot, *frame.box, *frame.target, *frame.start,
              *frame.dropoff, *frame.initial_box, float(frame.target_grasped)]
    if task_variant in ("fixed_manipulation", "oriented_box"):
        values.extend((np.cos(frame.heading), np.sin(frame.heading)))
    if task_variant == "oriented_box":
        values.extend((np.cos(frame.box_heading), np.sin(frame.box_heading)))
    return np.asarray(values, dtype=np.float32)


def split_layouts(split: str) -> np.ndarray:
    with np.load(A_PREPARED / f"{split}.npz") as data:
        return np.unique(data["layout_seed"])


def collect_split(split: str, model, saved: dict, device: torch.device,
                  a_samples_per_layout: int, b_routes_per_a: int,
                  output_dir: Path = RAW, task_variant: str = "route",
                  b_budget: int = DEFAULT_BUDGET,
                  require_parking_bay: bool = False,
                  parking_layout: str = "four",
                  diverse_routes: bool = False,
                  retrieval_geometry: str = "far",
                  release_only_handoff: bool = False,
                  include_second_target: bool = False,
                  conveyor_speed: float = 0.018,
                  conveyor_mode: str = "layout",
                  a_shared_prefix_steps: int = 0) -> dict:
    if split not in ("train", "val"):
        raise ValueError("only train/val demonstrations may be collected")
    if not 0 <= a_shared_prefix_steps < TRANSPORT_STEPS or a_shared_prefix_steps % 8:
        raise ValueError("shared A prefix must be a multiple of eight below 40")
    trajectories = []
    attempted_a = successful_a = attempted_b = successful_b = 0
    for layout_seed in split_layouts(split):
        prefix_env = None
        prefix_start = None
        prefix_ok = True
        if a_shared_prefix_steps:
            prefix_seed = int(np.random.SeedSequence([int(layout_seed), 0, 61021])
                              .generate_state(1)[0])
            torch.manual_seed(prefix_seed)
            prefix_env = Environment(int(layout_seed), rollout_seed=prefix_seed,
                                     retrieval_mode=True, task_variant=task_variant,
                                     parking_layout=parking_layout,
                                     retrieval_geometry=retrieval_geometry,
                                     conveyor_speed=conveyor_speed,
                                     conveyor_mode=conveyor_mode)
            setup_grasp(prefix_env)
            prefix_start = len(prefix_env.frames) - 1
            for _ in range(a_shared_prefix_steps // 8):
                chunk = sample_transport_chunk(model, saved, prefix_env,
                                               prefix_start, device)
                status, applied = execute_transport_chunk(prefix_env, saved, chunk, 8)
                if status != "success" or applied != 8:
                    prefix_ok = False
                    break
        for sample in range(a_samples_per_layout):
            attempted_a += 1
            if a_shared_prefix_steps:
                if not prefix_ok:
                    continue
                import copy
                env = copy.deepcopy(prefix_env)
                branch_seed = int(np.random.SeedSequence([
                    int(layout_seed), a_shared_prefix_steps, sample, 7711])
                    .generate_state(1)[0])
                torch.manual_seed(branch_seed)
                a_success = True
                for _ in range((TRANSPORT_STEPS - a_shared_prefix_steps) // 8):
                    chunk = sample_transport_chunk(model, saved, env,
                                                   prefix_start, device)
                    status, applied = execute_transport_chunk(env, saved, chunk, 8)
                    if status != "success" or applied != 8:
                        a_success = False
                        break
            else:
                seed = int(np.random.SeedSequence([int(layout_seed), sample, 51021])
                           .generate_state(1)[0])
                torch.manual_seed(seed)
                env = Environment(int(layout_seed), rollout_seed=seed, retrieval_mode=True,
                                  task_variant=task_variant, parking_layout=parking_layout,
                                  retrieval_geometry=retrieval_geometry,
                                  conveyor_speed=conveyor_speed,
                                  conveyor_mode=conveyor_mode)
                setup_grasp(env)
                a_success, _ = transport_on_env(model, saved, env, device)
            if not a_success:
                continue
            try:
                handoff_to_b(env, return_to_start=not release_only_handoff)
            except ValueError:
                continue
            if require_parking_bay and not env.parking_bay_success():
                continue
            if retrieval_geometry == "conveyor":
                env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
            successful_a += 1
            for route in range(b_routes_per_a):
                b_seed = int(np.random.SeedSequence([int(layout_seed), sample, route, 51022])
                             .generate_state(1)[0])
                import copy
                b_env = copy.deepcopy(env)
                b_env.expert_waypoint_trace = []
                first = len(b_env.transitions)
                attempted_b += 1
                noise_std = ((0.003, 0.006, 0.010) if task_variant == "oriented_box"
                             else (0.004, 0.012, 0.022))[route % 3]
                route_override = None
                if diverse_routes:
                    if task_variant != "oriented_box":
                        raise ValueError("diverse routes require oriented_box")
                    sides = ((1, 1), (1, -1), (-1, 1), (-1, -1))[route % 4]
                    magnitude = float(np.clip(np.random.default_rng(b_seed).normal(1.8, 0.08),
                                              1.65, 1.95))
                    route_override = tuple(side * magnitude for side in sides)
                result = retrieve_and_deliver(b_env, b_seed, budget=b_budget,
                                              noise_std=noise_std,
                                              route_offsets_override=route_override,
                                              require_start=not release_only_handoff)
                if not result["success"]:
                    continue
                successful_b += 1
                transitions = b_env.transitions[first:]
                if len(b_env.expert_waypoint_trace) != len(transitions):
                    raise RuntimeError("waypoint trace is not aligned with B transitions")
                trajectories.append((int(layout_seed), sample, route,
                                     np.stack([observation(t.observation, task_variant) for t in transitions]),
                                     np.asarray([t.action.delta for t in transitions], dtype=np.float32),
                                     np.asarray([1.0 if t.next_observation.target_grasped else -1.0
                                                 for t in transitions], dtype=np.float32),
                                     np.asarray(b_env.expert_waypoint_trace, dtype=np.float32)))
                if include_second_target:
                    try:
                        b_env.step(Action((0.0, 0.0), "next_target"), "B_switch_target")
                        _move_to(b_env, b_env.start, noisy=False, phase="B_return")
                    except ValueError:
                        continue
                    b_env.expert_waypoint_trace = []
                    second_start = len(b_env.transitions)
                    second_seed = int(np.random.SeedSequence([b_seed, 2]).generate_state(1)[0])
                    attempted_b += 1
                    second = retrieve_and_deliver(b_env, second_seed, budget=b_budget,
                                                  noise_std=noise_std)
                    if not second["success"]:
                        continue
                    successful_b += 1
                    second_transitions = b_env.transitions[second_start:]
                    if len(b_env.expert_waypoint_trace) != len(second_transitions):
                        raise RuntimeError("second waypoint trace is not aligned")
                    trajectories.append((
                        int(layout_seed), sample, route + 1000,
                        np.stack([observation(t.observation, task_variant)
                                  for t in second_transitions]),
                        np.asarray([t.action.delta for t in second_transitions],
                                   dtype=np.float32),
                        np.asarray([1.0 if t.next_observation.target_grasped else -1.0
                                    for t in second_transitions], dtype=np.float32),
                        np.asarray(b_env.expert_waypoint_trace, dtype=np.float32)))
    if not trajectories:
        raise RuntimeError(f"no successful Skill B trajectories in {split}")
    starts = np.cumsum([0] + [len(item[3]) for item in trajectories]).astype(np.int32)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / f"{split}.npz",
                        observations=np.concatenate([item[3] for item in trajectories]),
                        actions=np.concatenate([item[4] for item in trajectories]),
                        waypoints=np.concatenate([item[6] for item in trajectories]),
                        target_grasp_after=np.concatenate([item[5] for item in trajectories]),
                        episode_starts=starts,
                        task_variant=np.asarray(task_variant),
                        b_budget=np.asarray(b_budget),
                        layout_seed=np.asarray([item[0] for item in trajectories], dtype=np.int32),
                        a_sample=np.asarray([item[1] for item in trajectories], dtype=np.int16),
                        b_route=np.asarray([item[2] for item in trajectories], dtype=np.int16))
    return {"split": split, "task_variant": task_variant, "b_budget": b_budget,
            "require_parking_bay": require_parking_bay,
            "parking_layout": parking_layout, "diverse_routes": diverse_routes,
            "retrieval_geometry": retrieval_geometry,
            "release_only_handoff": release_only_handoff,
            "include_second_target": include_second_target,
            "conveyor_speed": conveyor_speed,
            "conveyor_mode": conveyor_mode,
            "a_shared_prefix_steps": a_shared_prefix_steps,
            "layouts": len(split_layouts(split)),
            "attempted_a": attempted_a, "successful_a": successful_a,
            "attempted_b": attempted_b, "successful_b": successful_b,
            "b_transitions": int(starts[-1])}


def prepare(raw_dir: Path = RAW, output_dir: Path = PREPARED,
            observation_horizon: int = 2, prediction_horizon: int = 16,
            execution_horizon: int = 8, action_kind: str = "movement",
            release_anticipation_radius: float = 0.0) -> dict:
    if not 1 <= execution_horizon <= prediction_horizon or observation_horizon < 1:
        raise ValueError("invalid horizons")
    if action_kind not in ("movement", "waypoint"):
        raise ValueError("action_kind must be movement or waypoint")
    if release_anticipation_radius < 0:
        raise ValueError("release anticipation radius must be nonnegative")
    with np.load(raw_dir / "train.npz") as train:
        task_variant = str(train["task_variant"].item()) if "task_variant" in train else "route"
        b_budget = int(train["b_budget"].item()) if "b_budget" in train else DEFAULT_BUDGET
        observations = train["observations"]
        actions = train["actions" if action_kind == "movement" else "waypoints"]
        mean = observations.mean(axis=0).astype(np.float64)
        std = np.maximum(observations.std(axis=0), 0.05).astype(np.float64)
        mean[12], std[12] = 0.0, 1.0
        action_mean = actions.mean(axis=0).astype(np.float64)
        action_std = np.maximum(actions.std(axis=0), 0.005).astype(np.float64)
    feature_names = (ORIENTED_FEATURE_NAMES if task_variant == "oriented_box" else
                     MANIP_FEATURE_NAMES if task_variant == "fixed_manipulation" else FEATURE_NAMES)
    normalizer = {"feature_names": list(feature_names),
                  "observation_mean": mean.tolist(), "observation_std": std.tolist(),
                  "action_mean": action_mean.tolist(), "action_std": action_std.tolist()}
    counts = {}
    for split in ("train", "val"):
        with np.load(raw_dir / f"{split}.npz") as data:
            split_variant = str(data["task_variant"].item()) if "task_variant" in data else "route"
            if split_variant != task_variant:
                raise ValueError("train and validation B task variants differ")
            if "b_budget" in data and int(data["b_budget"].item()) != b_budget:
                raise ValueError("train and validation B budgets differ")
            states = data["observations"]
            movements = data["actions" if action_kind == "movement" else "waypoints"]
            target_grasp = data["target_grasp_after"].copy()
            if release_anticipation_radius:
                # The execution gate still requires the true 0.12 release
                # tolerance. This denser intent label teaches the policy to
                # request release as it approaches, instead of seeing only
                # one negative example after a long carry trajectory.
                carrying = states[:, FEATURE_NAMES.index("target_grasped")] > 0.5
                near_dropoff = np.linalg.norm(states[:, 4:6] - states[:, 8:10],
                                               axis=1) <= release_anticipation_radius
                if task_variant in ("fixed_manipulation", "oriented_box"):
                    heading_sin = states[:, feature_names.index("heading_sin")]
                    near_dropoff &= np.abs(heading_sin) <= np.sin(Environment.pose_heading_tolerance)
                target_grasp[carrying & near_dropoff] = -1.0
            starts = data["episode_starts"]
            layout_seeds = data["layout_seed"]
            count = len(states)
            obs_windows = np.empty((count, observation_horizon, len(normalizer["feature_names"])), np.float32)
            action_windows = np.zeros((count, prediction_horizon, 2), np.float32)
            grasp_windows = np.zeros((count, prediction_horizon), np.float32)
            masks = np.zeros((count, prediction_horizon), bool)
            per_step_layout = np.empty(count, np.int32)
            for episode, (first, end) in enumerate(zip(starts[:-1], starts[1:])):
                per_step_layout[first:end] = layout_seeds[episode]
                for step in range(first, end):
                    history = states[max(first, step - observation_horizon + 1):step + 1]
                    if len(history) < observation_horizon:
                        history = np.concatenate((np.repeat(states[first:first + 1],
                                                         observation_horizon - len(history), axis=0),
                                                  history))
                    obs_windows[step] = (history - mean) / std
                    stop = min(end, step + prediction_horizon)
                    valid = stop - step
                    action_windows[step, :valid] = (movements[step:stop] - action_mean) / action_std
                    grasp_windows[step, :valid] = target_grasp[step:stop]
                    masks[step, :valid] = True
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output_dir / f"{split}.npz", observations=obs_windows,
                                actions=action_windows, grasp_target=grasp_windows,
                                action_mask=masks, layout_seed=per_step_layout)
            counts[split] = {"episodes": len(starts) - 1, "windows": count,
                             "layouts": len(np.unique(layout_seeds))}
    (output_dir / "normalization.json").write_text(json.dumps(normalizer, indent=2) + "\n")
    manifest = {"observation_horizon": observation_horizon,
                "prediction_horizon": prediction_horizon,
                "execution_horizon": execution_horizon,
                "action_kind": action_kind,
                "task_variant": task_variant,
                "teacher_b_budget": b_budget,
                "release_anticipation_radius": release_anticipation_radius,
                "counts": counts, "teacher": "scripted retrieval successful trajectories after frozen A"}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-checkpoint", type=Path, default=A_CHECKPOINT)
    parser.add_argument("--a-samples-per-layout", type=int, default=8)
    parser.add_argument("--b-routes-per-a", type=int, default=3)
    parser.add_argument("--task-variant", choices=("route", "service_bay", "delivery_route", "mobile_dock", "fixed_manipulation", "oriented_box"), default="route")
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--b-budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--require-parking-bay", action="store_true")
    parser.add_argument("--parking-layout", choices=("four", "eight"), default="four")
    parser.add_argument("--diverse-routes", action="store_true")
    parser.add_argument("--retrieval-geometry", choices=("far", "near", "dock_near", "conveyor"),
                        default="far")
    parser.add_argument("--release-only-handoff", action="store_true")
    parser.add_argument("--include-second-target", action="store_true")
    parser.add_argument("--conveyor-speed", type=float, default=0.018)
    parser.add_argument("--conveyor-mode", choices=("layout", "orientation"),
                        default="layout")
    parser.add_argument("--a-shared-prefix-steps", type=int, default=0)
    args = parser.parse_args()
    if min(args.a_samples_per_layout, args.b_routes_per_a, args.b_budget) < 1:
        parser.error("sample counts must be positive")
    device = choose_device(args.device)
    model, saved = load_policy(args.a_checkpoint, device)
    raw_dir = args.raw_dir or ({"route": RAW, "service_bay": SERVICE_RAW,
                               "delivery_route": DELIVERY_RAW, "mobile_dock": DOCK_RAW,
                               "fixed_manipulation": MANIP_RAW,
                               "oriented_box": ORIENTED_RAW}[args.task_variant])
    prepared_dir = args.prepared_dir or ({"route": PREPARED, "service_bay": SERVICE_PREPARED,
                                         "delivery_route": DELIVERY_PREPARED,
                                         "mobile_dock": DOCK_PREPARED,
                                         "fixed_manipulation": MANIP_PREPARED,
                                         "oriented_box": ORIENTED_PREPARED}[args.task_variant])
    reports = [collect_split(split, model, saved, device, args.a_samples_per_layout,
                             args.b_routes_per_a, raw_dir, args.task_variant, args.b_budget,
                             args.require_parking_bay, args.parking_layout,
                             args.diverse_routes, args.retrieval_geometry,
                             args.release_only_handoff, args.include_second_target,
                             args.conveyor_speed, args.conveyor_mode,
                             args.a_shared_prefix_steps)
               for split in ("train", "val")]
    manifest = prepare(raw_dir, prepared_dir)
    print(json.dumps({"collection": reports, "prepared": manifest}, indent=2))


if __name__ == "__main__":
    main()
