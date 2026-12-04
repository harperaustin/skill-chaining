"""Evaluate unsteered grasped-box diffusion transport on held-out layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffusion_policy import SkillADiffusion
from environment import Action, Environment
from evaluate_diffusion import legal_delta
from prepare_training_data import state_vector
from train_diffusion import choose_device
from transport_skill import TRANSPORT_STEPS, finish_transport, setup_grasp


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "data" / "models" / "transport_diffusion.pt"
PREPARED = ROOT / "data" / "transport_prepared"


def load_policy(checkpoint: Path, device: torch.device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = saved["config"]
    if config.get("action_dim") != 2:
        raise ValueError("checkpoint must be a 2D transport policy")
    model = SkillADiffusion(config["observation_horizon"], config["prediction_horizon"],
                           config["hidden"], config["diffusion_steps"], action_dim=2)
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved


def rollout(model: SkillADiffusion, saved: dict, layout_seed: int,
            sample_index: int, device: torch.device, execution_horizon: int | None = None):
    seed = int(np.random.SeedSequence([layout_seed, sample_index, 9137]).generate_state(1)[0])
    torch.manual_seed(seed)
    env = Environment(layout_seed, rollout_seed=seed)
    setup_grasp(env)
    a_success, status = transport_on_env(model, saved, env, device, execution_horizon)
    terminal_box = env.box.copy()
    b_success = finish_transport(env) if a_success else None
    result = {"layout_seed": layout_seed, "sample_index": sample_index,
              "terminal_box": terminal_box.tolist(), "a_success": a_success,
              "a_status": status, "b_success": b_success}
    return result, env


def transport_on_env(model: SkillADiffusion, saved: dict, env: Environment,
                     device: torch.device, execution_horizon: int | None = None) -> tuple[bool, str]:
    """Execute the frozen 40-step transport policy on an already-grasped env."""
    if not env.grasped:
        raise ValueError("transport option requires a grasped box")
    transport_start = len(env.frames) - 1
    horizon = execution_horizon or saved["config"]["execution_horizon"]
    if not 1 <= horizon <= model.prediction_horizon:
        raise ValueError("invalid execution horizon")
    steps = 0
    while steps < TRANSPORT_STEPS:
        chunk = sample_transport_chunk(model, saved, env, transport_start, device)
        status, applied = execute_transport_chunk(env, saved, chunk,
                                                   min(horizon, TRANSPORT_STEPS - steps))
        steps += applied
        if status != "success":
            return False, status
    a_success = bool(np.linalg.norm(env.box - env.initial_box) >= 1.0)
    return a_success, "success" if a_success else "insufficient_box_motion"


def sample_transport_chunk(model: SkillADiffusion, saved: dict, env: Environment,
                           transport_start: int, device: torch.device) -> np.ndarray:
    """Sample 16 normalized actions from the same history used in training."""
    norm = saved["normalizer"]
    obs_mean = np.asarray(norm["observation_mean"])
    obs_std = np.asarray(norm["observation_std"])
    recent = env.frames[transport_start:][-model.observation_horizon:]
    history = [recent[0]] * (model.observation_horizon - len(recent)) + recent
    observations = np.stack([state_vector(frame.__dict__) for frame in history])
    normalized = ((observations - obs_mean) / obs_std).astype(np.float32)
    return model.sample(torch.from_numpy(normalized).to(device))[0].cpu().numpy()


def execute_transport_chunk(env: Environment, saved: dict, chunk: np.ndarray,
                            count: int) -> tuple[str, int]:
    """Apply up to count sampled actions; report invalid physical transitions."""
    if count < 1 or count > len(chunk):
        raise ValueError("count must be within sampled chunk")
    action_mean = np.asarray(saved["normalizer"]["action_mean"])
    action_std = np.asarray(saved["normalizer"]["action_std"])
    applied = 0
    for predicted in chunk[:count]:
        movement = np.clip(predicted, -4.0, 4.0) * action_std + action_mean
        try:
            env.step(Action(tuple(legal_delta(env, movement))), "transport")
        except ValueError as error:
            return f"invalid_action: {error}", applied
        applied += 1
    return "success", applied


def evaluate(checkpoint: Path = CHECKPOINT, prepared_dir: Path = PREPARED,
             split: str = "val", samples_per_layout: int = 5,
             max_layouts: int | None = None, device_name: str = "auto",
             execution_horizon: int | None = None, save_demo: bool = False) -> dict:
    device = choose_device(device_name)
    model, saved = load_policy(checkpoint, device)
    with np.load(prepared_dir / f"{split}.npz") as data:
        layout_seeds = np.unique(data["layout_seed"])
    if max_layouts is not None:
        layout_seeds = layout_seeds[:max_layouts]
    results = []
    mixed = 0
    saved_outcomes = set()
    for layout_seed in layout_seeds:
        outcomes = []
        for sample_index in range(samples_per_layout):
            result, env = rollout(model, saved, int(layout_seed), sample_index,
                                  device, execution_horizon)
            results.append(result)
            if result["a_success"]:
                outcomes.append(result["b_success"])
            if save_demo and result["a_success"] and result["b_success"] not in saved_outcomes:
                import matplotlib
                matplotlib.use("Agg")
                from visualize import save_plot
                destination = ROOT / "demo"
                destination.mkdir(exist_ok=True)
                name = "success" if result["b_success"] else "failure"
                save_plot(env, destination / f"transport_unsteered_{name}.png", True,
                          bool(result["b_success"]))
                saved_outcomes.add(result["b_success"])
        mixed += len(set(outcomes)) == 2
    a_successes = sum(item["a_success"] for item in results)
    chain_successes = sum(item["b_success"] is True for item in results)
    successful_boxes = np.asarray([item["terminal_box"] for item in results
                                   if item["a_success"]])
    report = {"split": split, "layouts": len(layout_seeds),
              "samples_per_layout": samples_per_layout, "rollouts": len(results),
              "execution_horizon": execution_horizon or saved["config"]["execution_horizon"],
              "a_successes": a_successes, "chain_successes": chain_successes,
              "b_success_given_a": chain_successes / a_successes if a_successes else None,
              "mixed_downstream_outcome_layouts": mixed,
              "successful_terminal_box_std": (successful_boxes.std(axis=0).tolist()
                                              if len(successful_boxes) else None),
              "rollout_results": results}
    output = checkpoint.parent / f"transport_evaluation_{split}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--samples-per-layout", type=int, default=5)
    parser.add_argument("--max-layouts", type=int)
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--save-demo", action="store_true")
    args = parser.parse_args()
    if args.samples_per_layout < 1 or (args.max_layouts is not None and args.max_layouts < 1):
        parser.error("sample and layout counts must be positive")
    report = evaluate(args.checkpoint, args.prepared_dir, args.split,
                      args.samples_per_layout, args.max_layouts, args.device,
                      args.execution_horizon, args.save_demo)
    print(f"Skill A success: {report['a_successes']}/{report['rollouts']}")
    print(f"Chain success: {report['chain_successes']}/{report['rollouts']}")
    print(f"B success given A: {report['b_success_given_a']}")
    print(f"Layouts with both B outcomes: {report['mixed_downstream_outcome_layouts']}/{report['layouts']}")


if __name__ == "__main__":
    main()
