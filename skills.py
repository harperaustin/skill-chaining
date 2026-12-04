"""Two sequential controllers sharing one Environment instance."""

import numpy as np

from environment import Action, Environment


def parking_bounds(env: Environment) -> tuple[np.ndarray, np.ndarray]:
    """Continuous parking region relative to the randomized layout."""
    lower = np.array([env.initial_box[0] - 0.25, env.initial_box[1] - 2.2])
    upper = np.array([env.target[0] - 1.0, env.initial_box[1] + 2.2])
    return lower, upper


def sample_parking_goal(env: Environment) -> np.ndarray:
    """Draw an A-successful goal without considering Skill B."""
    lower, upper = parking_bounds(env)
    for _ in range(1000):
        goal = env.rng.uniform(lower, upper)
        if np.linalg.norm(goal - env.initial_box) >= 1.1:
            return goal
    raise RuntimeError("could not sample a valid parking goal")


def _move_to(env: Environment, destination: np.ndarray, *, noisy: bool,
             phase: str = "A") -> None:
    """Take bounded increments, with small seeded execution noise in A."""
    for _ in range(500):
        error = destination - env.robot
        distance = float(np.linalg.norm(error))
        if distance <= 0.015:
            return
        step = error / distance * min(0.08, distance)
        if noisy:
            step += env.rng.normal(0.0, 0.004, size=2)
        env.step(Action(tuple(step)), phase)
    raise RuntimeError("Skill A could not reach its waypoint")


def move_box(env: Environment, goal: np.ndarray | None = None) -> bool:
    """Approach, grasp at the box's left edge, carry, release, and return."""
    if goal is None:
        goal = sample_parking_goal(env)
    else:
        goal = np.asarray(goal, dtype=float)
        lower, upper = parking_bounds(env)
        if goal.shape != (2,) or not np.all(np.isfinite(goal)) or not np.all((lower <= goal) & (goal <= upper)):
            raise ValueError(f"parking goal must be a finite (x, y) point in {lower} to {upper}")

    # The robot stays 0.55 units left of the box center while carrying it.
    # This is just outside the 0.4 half-width plus 0.12 robot radius.
    _move_to(env, env.box + env.grasp_offset, noisy=True)
    env.step(Action((0.0, 0.0), "grasp"), "A")
    offset = env.robot - env.box
    _move_to(env, goal + offset, noisy=True)
    # Release the box and move the robot back to the common Skill B start.
    env.step(Action((0.0, 0.0), "release"), "A")
    _move_to(env, env.start, noisy=False)
    return bool(np.linalg.norm(env.box - env.initial_box) >= 1.0)


def retrieve_target(env: Environment) -> bool:
    """Move straight toward the target; stop before entering the box."""
    for _ in range(500):
        error = env.target - env.robot
        distance = float(np.linalg.norm(error))
        if distance <= env.target_radius + env.robot_radius:
            return True
        next_robot = env.robot + error / distance * min(0.05, distance)
        if env.robot_collides_with_box(next_robot):
            return False
        env.step(Action(tuple(next_robot - env.robot)), "B")
    raise RuntimeError("Skill B exceeded its step limit")
