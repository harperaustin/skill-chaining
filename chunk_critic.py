"""A downstream critic for a proposed eight-action Skill A chunk.

Feature construction uses the current observed state and the proposed eight
actions. Its analytic projection describes the state just after that chunk;
this is A's terminal state only when the chunk is A's last one. It never
executes the candidate or reads future A/B outcomes.
"""

import copy

import numpy as np
import torch
from torch import nn

from audit_terminal_scorer import candidate_from_terminal, features as terminal_features
from environment import Environment


EXECUTED_ACTIONS = 8
FEATURE_DIM = 66


def chunk_features(env: Environment, normalized_chunk: np.ndarray,
                   a_saved: dict, layout_seed: int,
                   geometry: Environment | None = None) -> np.ndarray:
    if not env.grasped or len(normalized_chunk) < EXECUTED_ACTIONS:
        raise ValueError("critic needs a grasped box and eight proposed actions")
    normalizer = a_saved["normalizer"]
    action_mean = np.asarray(normalizer["action_mean"], dtype=float)
    action_std = np.asarray(normalizer["action_std"], dtype=float)
    movements = (np.clip(normalized_chunk[:EXECUTED_ACTIONS], -4.0, 4.0)
                 * action_std + action_mean)
    # This is an analytic kinematic estimate from the proposed deltas. It
    # does not call Environment.step, check collisions, or run Skill B.
    terminal_box = env.box + movements.sum(axis=0)
    terminal_robot_before_return = env.robot + movements.sum(axis=0)
    final_move = next((delta for delta in movements[::-1]
                       if np.linalg.norm(delta) > 1e-8), np.zeros(2))
    box_heading = (float(np.arctan2(final_move[1], final_move[0]))
                   if np.linalg.norm(final_move) > 1e-8 else float(env.box_heading))
    return_direction = env.start - terminal_robot_before_return
    robot_heading = (float(np.arctan2(return_direction[1], return_direction[0]))
                     if np.linalg.norm(return_direction) > 1e-8 else float(env.heading))
    estimated = copy.copy(env)
    estimated.box = terminal_box
    estimated.robot = env.start.copy()
    estimated.box_heading = box_heading
    estimated.heading = robot_heading
    estimated.box_velocity = np.array([
        0.0, env.conveyor_speed * (1 if np.sin(box_heading) >= 0 else -1)])
    candidate = candidate_from_terminal(layout_seed, estimated, 0, geometry)
    values = [*(env.robot - env.start), *(env.box - env.initial_box),
              *(env.target - env.start), *(env.dropoff - env.start),
              *(env.secondary_target - env.start),
              *(env.secondary_dropoff - env.start),
              *(env.box - env.start),
              np.cos(env.heading), np.sin(env.heading),
              np.cos(env.box_heading), np.sin(env.box_heading),
              *movements.reshape(-1),
              *terminal_features(layout_seed, candidate)]
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (FEATURE_DIM,) or not np.all(np.isfinite(result)):
        raise ValueError("invalid chunk critic features")
    return result


class ChunkCritic(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 128), nn.SiLU(),
                                    nn.Linear(128, 128), nn.SiLU(),
                                    nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


class LinearChunkCritic(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def score_chunks(model: ChunkCritic, mean: np.ndarray, scale: np.ndarray,
                 env: Environment, chunks: list[np.ndarray],
                 a_saved: dict, layout_seed: int) -> np.ndarray:
    geometry = Environment(layout_seed, retrieval_mode=True,
                           task_variant="oriented_box", retrieval_geometry="conveyor")
    inputs = np.stack([chunk_features(env, chunk, a_saved, layout_seed, geometry)
                       for chunk in chunks])
    inputs = inputs[:, :len(mean)]
    normalized = np.clip((inputs - mean) / scale, -8, 8).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(normalized))
        return torch.sigmoid(logits).cpu().numpy()


def load_chunk_critic(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    mean = saved["feature_mean"].numpy()
    scale = saved["feature_scale"].numpy()
    model = (LinearChunkCritic(len(mean)) if saved.get("model_type") == "linear"
             else ChunkCritic(len(mean)))
    model.load_state_dict(saved["model"])
    model.eval()
    return model, mean, scale, saved
