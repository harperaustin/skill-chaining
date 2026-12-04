"""Small downstream predictor trained on A terminal states, tested on new layouts."""

import argparse
import json
from pathlib import Path

import numpy as np

from environment import Environment
from oracle_headroom_fixed_manip import analyze


def features(layout_seed: int, candidate: dict, geometry: str) -> np.ndarray:
    env = Environment(layout_seed, retrieval_mode=True, task_variant="oriented_box",
                      retrieval_geometry=geometry)
    box = np.asarray(candidate["terminal_box"])
    robot = np.asarray(candidate["terminal_robot"])
    heading = candidate["terminal_box_heading"]
    robot_heading = candidate["terminal_robot_heading"]
    velocity = candidate.get("terminal_box_velocity", [0.0, 0.0])
    values = [*(box - env.initial_box), *(robot - env.start),
              *(env.target - env.start), *(env.dropoff - env.start),
              *(env.secondary_target - env.start),
              *(env.secondary_dropoff - env.start),
              *(env.target - box), *(env.target - robot),
              np.cos(heading), np.sin(heading),
              np.cos(robot_heading), np.sin(robot_heading), *velocity]
    return np.asarray(values, dtype=float)


def audit(training: dict, evaluation: dict, neighbors: int = 15) -> dict:
    if set(training["layout_seeds"]) & set(evaluation["layout_seeds"]):
        raise ValueError("training and evaluation layouts must be disjoint")
    if training.get("retrieval_geometry", "far") != evaluation.get("retrieval_geometry", "far"):
        raise ValueError("geometry mismatch")
    if training.get("release_only_handoff") != evaluation.get("release_only_handoff"):
        raise ValueError("handoff mismatch")
    geometry = training.get("retrieval_geometry", "far")
    train = analyze(training, budgets=(1, 2, 4, training["a_samples_per_layout"]))
    test = analyze(evaluation, budgets=(1, 2, 4, evaluation["a_samples_per_layout"]))
    x, y = [], []
    for layout in train["layout_results"]:
        for item in layout["candidates"]:
            if item["a_success"]:
                x.append(features(layout["layout_seed"], item, geometry))
                y.append((item["probe_rate"] + item["evaluation_rate"]) / 2)
    x, y = np.asarray(x), np.asarray(y)
    scale = np.maximum(x.std(axis=0), 0.15)
    selected_rates = []
    baseline_rates = {name: [] for name in (
        "first_a_success", "upper_box", "rightmost_box", "same_first_dock_side",
        "best_route_clearance", "closest_robot_to_target", "robot_facing_target",
        "dock_pose_clearance",
        "b_probe_oracle")}
    budget = str(evaluation["a_samples_per_layout"])
    for layout in test["layout_results"]:
        eligible = [item for item in layout["candidates"] if item["a_success"]]
        if eligible:
            test_x = np.asarray([features(layout["layout_seed"], item, geometry)
                                 for item in eligible])
            distances = np.linalg.norm((test_x[:, None] - x[None]) / scale, axis=-1)
            indices = np.argsort(distances, axis=1)[:, :min(neighbors, len(x))]
            weights = 1 / np.maximum(np.take_along_axis(distances, indices, axis=1), 0.1)
            estimates = (y[indices] * weights).sum(axis=1) / weights.sum(axis=1)
            selected_rates.append(eligible[int(np.argmax(estimates))]["evaluation_rate"])
        else:
            selected_rates.append(0.0)
        for name in baseline_rates:
            baseline_rates[name].append(
                layout["selected"][budget][name]["evaluation_rate"])
    selected = np.asarray(selected_rates)
    rng = np.random.default_rng(2417)
    samples = rng.integers(0, len(selected), size=(10000, len(selected)))
    baselines = {}
    for name, values in baseline_rates.items():
        values = np.asarray(values)
        difference = selected - values
        baselines[name] = {
            "success": float(values.mean()), "predictor_minus_baseline": float(difference.mean()),
            "layout_bootstrap_95_interval": np.quantile(
                difference[samples].mean(axis=1), [0.025, 0.975]).tolist()}
    return {"training_layouts": len(train["layout_results"]),
            "evaluation_layouts": len(test["layout_results"]),
            "training_a_states": len(x), "neighbors": neighbors,
            "predictor_success": float(selected.mean()),
            "baselines": baselines}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.training.read_text()),
                   json.loads(args.evaluation.read_text()), args.neighbors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
