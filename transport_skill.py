"""The narrow option: move an already grasped box for a fixed 40 steps."""

import numpy as np

from environment import Action, Environment
from skills import _move_to, parking_bounds


TRANSPORT_STEPS = 40


def setup_grasp(env: Environment) -> None:
    """Shared scripted setup outside the learned transport option."""
    _move_to(env, env.box + env.grasp_offset, noisy=False, phase="setup")
    env.step(Action((0.0, 0.0), "grasp"), "setup")


def handoff_to_b(env: Environment, return_to_start: bool = True) -> None:
    """Release the box, optionally returning to the legacy common start pose."""
    env.step(Action((0.0, 0.0), "release"), "handoff")
    if return_to_start:
        _move_to(env, env.start, noisy=False, phase="handoff")


def finish_transport(env: Environment) -> bool:
    """Legacy straight-line B used by the first transport experiment."""
    from skills import retrieve_target

    handoff_to_b(env)
    return retrieve_target(env)


def sample_transport_goal(env: Environment) -> np.ndarray:
    """Continuous local parking goals, including obstructing and clear outcomes."""
    lower, upper = parking_bounds(env)
    for _ in range(1000):
        goal = env.rng.uniform(lower, upper)
        distance = np.linalg.norm(goal - env.initial_box)
        if 1.25 <= distance <= 2.35:
            return goal
    raise RuntimeError("could not sample a reachable transport goal")


def expert_transport(env: Environment, goal: np.ndarray) -> bool:
    """Waypoint expert: every box movement results from a grasped robot action."""
    if not env.grasped:
        raise ValueError("transport requires a grasped box")
    goal = np.asarray(goal, dtype=float)
    for _ in range(TRANSPORT_STEPS):
        error = goal - env.box
        distance = float(np.linalg.norm(error))
        movement = error / distance * min(0.08, distance) if distance > 1e-9 else np.zeros(2)
        if distance > 0.015:
            movement += env.rng.normal(0, 0.004, size=2)
        env.step(Action(tuple(movement)), "transport")
    return bool(np.linalg.norm(env.box - env.initial_box) >= 1.0)
