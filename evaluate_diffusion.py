"""Roll out the complete unsteered Skill A diffusion policy on held-out layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffusion_policy import SkillADiffusion
from environment import Action, Environment
from prepare_training_data import state_vector
from skills import retrieve_target
from train_diffusion import CHECKPOINT, PREPARED, choose_device


ROOT = Path(__file__).resolve().parent


def load_policy(checkpoint: Path, device: torch.device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = SkillADiffusion(saved["config"]["observation_horizon"],
                           saved["config"]["prediction_horizon"],
                           saved["config"]["hidden"],
                           saved["config"]["diffusion_steps"])
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    return model, saved


def legal_delta(env: Environment, proposed: np.ndarray) -> np.ndarray:
    delta = np.asarray(proposed, dtype=float)
    distance = np.linalg.norm(delta)
    if distance > env.max_action_distance:
        delta *= (env.max_action_distance - 1e-6) / distance
    lower = -env.robot + env.robot_radius
    upper = np.array([env.width, env.height]) - env.robot_radius - env.robot
    if env.grasped:
        lower = np.maximum(lower, -env.box + env.box_half_size)
        upper = np.minimum(upper, np.array([env.width, env.height]) - env.box_half_size - env.box)
    return np.clip(delta, lower, upper)


def rollout(model: SkillADiffusion, saved: dict, layout_seed: int,
            sample_index: int, device: torch.device, max_steps: int = 180):
    seed = int(np.random.SeedSequence([layout_seed, sample_index, 9999]).generate_state(1)[0])
    torch.manual_seed(seed)
    env = Environment(layout_seed, rollout_seed=seed)
    obs_mean = np.asarray(saved["normalizer"]["observation_mean"])
    obs_std = np.asarray(saved["normalizer"]["observation_std"])
    action_mean = np.asarray(saved["normalizer"]["action_mean"])
    action_std = np.asarray(saved["normalizer"]["action_std"])
    status = "timeout"
    steps = 0
    while steps < max_steps:
        recent = env.frames[-model.observation_horizon:]
        history = [recent[0]] * (model.observation_horizon - len(recent)) + recent
        observations = np.stack([state_vector(frame.__dict__) for frame in history])
        normalized = ((observations - obs_mean) / obs_std).astype(np.float32)
        chunk = model.sample(torch.from_numpy(normalized).to(device))[0].cpu().numpy()
        count = min(int(saved["config"]["execution_horizon"]), max_steps - steps)
        for predicted in chunk[:count]:
            desired_grasped = bool(predicted[2] >= 0)
            if desired_grasped != env.grasped:
                command = "grasp" if desired_grasped else "release"
                action = Action((0.0, 0.0), command)
            else:
                movement = np.clip(predicted[:2], -4.0, 4.0) * action_std + action_mean
                action = Action(tuple(legal_delta(env, movement)))
            try:
                env.step(action, "A")
            except ValueError as error:
                status = f"invalid_action: {error}"
                break
            steps += 1
            if (not env.grasped and np.linalg.norm(env.box - env.initial_box) >= 1.0
                    and np.linalg.norm(env.robot - env.start) <= 0.05):
                status = "success"
                break
        if status != "timeout":
            break
    box_after_a = env.box.copy()
    a_success = status == "success"
    b_success = retrieve_target(env) if a_success else None
    result = {"layout_seed": layout_seed, "sample_index": sample_index,
              "a_steps": steps, "a_status": status, "box": box_after_a.tolist(),
              "a_success": a_success, "b_success": b_success}
    return result, env


def evaluate(checkpoint: Path = CHECKPOINT, prepared_dir: Path = PREPARED,
             split: str = "test", samples_per_layout: int = 5,
             max_layouts: int | None = None, device_name: str = "auto",
             save_demo: bool = False, max_steps: int = 180,
             execution_horizon: int | None = None) -> dict:
    device = choose_device(device_name)
    model, saved = load_policy(checkpoint, device)
    if execution_horizon is not None:
        if not 1 <= execution_horizon <= model.prediction_horizon:
            raise ValueError("execution horizon must be within prediction horizon")
        saved["config"]["execution_horizon"] = execution_horizon
    with np.load(prepared_dir / f"{split}.npz") as data:
        layout_seeds = np.unique(data["layout_seed"])
    if max_layouts is not None:
        layout_seeds = layout_seeds[:max_layouts]
    results = []
    mixed_layouts = 0
    for layout_seed in layout_seeds:
        outcomes = []
        for sample_index in range(samples_per_layout):
            result, env = rollout(model, saved, int(layout_seed), sample_index,
                                  device, max_steps)
            results.append(result)
            if result["a_success"]:
                outcomes.append(result["b_success"])
            if save_demo and len(results) == 1:
                import matplotlib
                matplotlib.use("Agg")
                from visualize import save_gif, save_plot
                demo_dir = ROOT / "demo"
                demo_dir.mkdir(exist_ok=True)
                save_plot(env, demo_dir / "learned_unsteered.png",
                          result["a_success"], bool(result["b_success"]))
                save_gif(env, demo_dir / "learned_unsteered.gif")
        mixed_layouts += len(set(outcomes)) == 2
    a_successes = sum(item["a_success"] for item in results)
    chains = sum(item["a_success"] and item["b_success"] is True for item in results)
    successful_boxes = np.asarray([item["box"] for item in results if item["a_success"]])
    report = {"split": split, "layouts": len(layout_seeds),
              "execution_horizon": int(saved["config"]["execution_horizon"]),
              "samples_per_layout": samples_per_layout, "rollouts": len(results),
              "a_successes": a_successes, "chain_successes": chains,
              "b_success_given_a": chains / a_successes if a_successes else None,
              "mixed_downstream_outcome_layouts": mixed_layouts,
              "successful_terminal_box_std": (successful_boxes.std(axis=0).tolist()
                                              if len(successful_boxes) else None),
              "rollout_results": results}
    output = checkpoint.parent / f"evaluation_{split}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--samples-per-layout", type=int, default=5)
    parser.add_argument("--max-layouts", type=int)
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--execution-horizon", type=int,
                        help="actions to execute per sampled chunk (default: checkpoint value)")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--save-demo", action="store_true")
    args = parser.parse_args()
    if (args.samples_per_layout < 1 or args.max_steps < 1
            or (args.max_layouts is not None and args.max_layouts < 1)):
        parser.error("sample and layout counts must be positive")
    report = evaluate(args.checkpoint, args.prepared_dir, args.split,
                      args.samples_per_layout, args.max_layouts, args.device,
                      args.save_demo, args.max_steps, args.execution_horizon)
    print(f"Skill A success: {report['a_successes']}/{report['rollouts']}")
    print(f"Chain success: {report['chain_successes']}/{report['rollouts']}")
    print(f"Layouts with both B outcomes: {report['mixed_downstream_outcome_layouts']}/{report['layouts']}")


if __name__ == "__main__":
    main()
