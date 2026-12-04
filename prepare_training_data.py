"""Convert Skill A JSONL episodes into normalized action-chunk arrays."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "demonstrations.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "prepared"
SPLITS = ("train", "val", "test")
GRIPPER_CODES = {"keep": 0, "grasp": 1, "release": 2}
FEATURE_NAMES = (
    "robot_x", "robot_y", "box_x", "box_y", "target_x", "target_y",
    "start_x", "start_y", "initial_box_x", "initial_box_y", "grasped",
)


def state_vector(state: dict) -> np.ndarray:
    """Only observable state; no parking goal, downstream label, or phase."""
    values = [*state["robot"], *state["box"], *state["target"],
              *state["start"], *state["initial_box"], float(state["grasped"])]
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(vector)):
        raise ValueError("invalid observation state")
    return vector


def read_episodes(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            episode = json.loads(line)
            if episode.get("schema_version") != 2:
                raise ValueError(f"line {line_number}: expected demonstration schema version 2")
            if episode.get("split") not in SPLITS or not episode.get("transitions"):
                raise ValueError(f"line {line_number}: missing split or Skill A transitions")
            yield episode


def episode_arrays(episode: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transitions = episode["transitions"]
    if transitions[0]["observation"] != episode["initial_state"]:
        raise ValueError("initial state does not match first transition")
    if transitions[-1]["next_observation"] != episode["terminal_state"]:
        raise ValueError("terminal state does not match last transition")
    states = np.stack([state_vector(item["observation"]) for item in transitions])
    actions = np.asarray([item["action"]["delta"] for item in transitions], dtype=np.float64)
    if actions.shape != (len(transitions), 2) or not np.all(np.isfinite(actions)):
        raise ValueError("invalid action sequence")
    try:
        gripper = np.asarray([GRIPPER_CODES[item["action"]["gripper"]]
                              for item in transitions], dtype=np.int8)
    except KeyError as error:
        raise ValueError("unknown gripper command") from error
    return states, actions, gripper


def scan(path: Path) -> tuple[dict, dict]:
    """Count samples and fit coordinate/action statistics on train episodes only."""
    counts = {split: 0 for split in SPLITS}
    episodes = Counter()
    b_outcomes = {split: Counter() for split in SPLITS}
    gripper_counts = {split: Counter() for split in SPLITS}
    layout_splits = {}
    obs_sum = np.zeros(10)
    obs_square_sum = np.zeros(10)
    action_sum = np.zeros(2)
    action_square_sum = np.zeros(2)
    train_steps = 0
    for episode in read_episodes(path):
        split = episode["split"]
        layout_seed = episode["layout_seed"]
        if layout_seed in layout_splits and layout_splits[layout_seed] != split:
            raise ValueError(f"layout {layout_seed} appears in multiple splits")
        layout_splits[layout_seed] = split
        states, actions, gripper = episode_arrays(episode)
        counts[split] += len(actions)
        episodes[split] += 1
        b_outcomes[split][str(episode["b_success"])] += 1
        gripper_counts[split].update(int(code) for code in gripper)
        if split == "train":
            obs_sum += states[:, :10].sum(axis=0)
            obs_square_sum += np.square(states[:, :10]).sum(axis=0)
            action_sum += actions.sum(axis=0)
            action_square_sum += np.square(actions).sum(axis=0)
            train_steps += len(actions)
    if train_steps == 0:
        raise ValueError("no training episodes")
    obs_mean = obs_sum / train_steps
    action_mean = action_sum / train_steps
    obs_std = np.sqrt(np.maximum(obs_square_sum / train_steps - obs_mean**2, 1e-12))
    action_std = np.sqrt(np.maximum(action_square_sum / train_steps - action_mean**2, 1e-12))
    norm = {
        "feature_names": list(FEATURE_NAMES),
        "observation_mean": obs_mean.tolist() + [0.0],
        "observation_std": obs_std.tolist() + [1.0],
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
    }
    summary = {
        "windows": counts,
        "episodes": dict(episodes),
        "layouts": dict(Counter(layout_splits.values())),
        "b_outcomes": {split: dict(b_outcomes[split]) for split in SPLITS},
        "gripper_counts": {split: {name: gripper_counts[split][code]
                                   for name, code in GRIPPER_CODES.items()} for split in SPLITS},
        "train_steps_for_normalization": train_steps,
    }
    return norm, summary


def make_buffers(count: int, observation_horizon: int, prediction_horizon: int) -> dict:
    return {
        "observations": np.empty((count, observation_horizon, len(FEATURE_NAMES)), dtype=np.float32),
        "observation_mask": np.empty((count, observation_horizon), dtype=bool),
        "actions": np.zeros((count, prediction_horizon, 2), dtype=np.float32),
        "action_mask": np.zeros((count, prediction_horizon), dtype=bool),
        "gripper": np.full((count, prediction_horizon), -1, dtype=np.int8),
        "grasp_target": np.zeros((count, prediction_horizon), dtype=np.float32),
        "layout_seed": np.empty(count, dtype=np.int32),
        "rollout_index": np.empty(count, dtype=np.int16),
        "step_index": np.empty(count, dtype=np.int16),
    }


def prepare(input_path: Path, output_dir: Path, observation_horizon: int = 2,
            prediction_horizon: int = 16, execution_horizon: int = 8) -> dict:
    if not (1 <= execution_horizon <= prediction_horizon and observation_horizon >= 1):
        raise ValueError("horizons must be positive and execution <= prediction")
    norm, summary = scan(input_path)
    obs_mean = np.asarray(norm["observation_mean"])
    obs_std = np.asarray(norm["observation_std"])
    action_mean = np.asarray(norm["action_mean"])
    action_std = np.asarray(norm["action_std"])
    buffers = {split: make_buffers(summary["windows"][split], observation_horizon,
                                   prediction_horizon) for split in SPLITS}
    offsets = {split: 0 for split in SPLITS}

    for episode in read_episodes(input_path):
        split = episode["split"]
        buffer = buffers[split]
        states, actions, gripper = episode_arrays(episode)
        # Desired grasp state after each action: -1=open, +1=closed. This is
        # dense across the trajectory, unlike the sparse grasp/release events.
        grasp_target = np.asarray([1.0 if item["next_observation"]["grasped"] else -1.0
                                   for item in episode["transitions"]], dtype=np.float32)
        length = len(actions)
        for step in range(length):
            index = offsets[split]
            offsets[split] += 1
            # Left padding repeats the initial state; mask marks synthetic history.
            first = max(0, step - observation_horizon + 1)
            history = states[first:step + 1]
            padding = observation_horizon - len(history)
            if padding:
                history = np.concatenate([np.repeat(states[:1], padding, axis=0), history])
            buffer["observations"][index] = ((history - obs_mean) / obs_std).astype(np.float32)
            buffer["observation_mask"][index] = np.arange(observation_horizon) >= padding

            # Right padding has zero normalized values and is excluded by mask.
            end = min(length, step + prediction_horizon)
            valid = end - step
            buffer["actions"][index, :valid] = ((actions[step:end] - action_mean)
                                                    / action_std).astype(np.float32)
            buffer["action_mask"][index, :valid] = True
            buffer["gripper"][index, :valid] = gripper[step:end]
            buffer["grasp_target"][index, :valid] = grasp_target[step:end]
            buffer["layout_seed"][index] = episode["layout_seed"]
            buffer["rollout_index"][index] = episode["rollout_index"]
            buffer["step_index"][index] = step

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, buffer in buffers.items():
        np.savez_compressed(output_dir / f"{split}.npz", **buffer)
    (output_dir / "normalization.json").write_text(json.dumps(norm, indent=2) + "\n")
    summary.update({
        "observation_horizon": observation_horizon,
        "prediction_horizon": prediction_horizon,
        "execution_horizon": execution_horizon,
        "gripper_codes": GRIPPER_CODES,
        "padding_gripper_code": -1,
        "input": str(input_path),
    })
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--observation-horizon", type=int, default=2)
    parser.add_argument("--prediction-horizon", type=int, default=16)
    parser.add_argument("--execution-horizon", type=int, default=8)
    args = parser.parse_args()
    summary = prepare(args.input, args.output_dir, args.observation_horizon,
                      args.prediction_horizon, args.execution_horizon)
    print(f"Prepared action chunks in {args.output_dir}")
    print(f"Episodes: {summary['episodes']}")
    print(f"Windows: {summary['windows']}")


if __name__ == "__main__":
    main()
