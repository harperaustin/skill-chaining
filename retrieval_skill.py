"""A pickup-and-return option with distinct outbound and inbound routes."""

import numpy as np

from environment import Action, Environment


EXECUTION_STEP = 0.075
NOISE_STD = 0.004
DEFAULT_BUDGET = 245


def retrieval_waypoints(env: Environment, target_position: np.ndarray | None = None,
                        route_offsets: tuple[float, float] = (1.0, 1.0)) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Waypoints for the chosen outbound and inbound wall detours."""
    lane = env.start[1]
    turn_x = env.start[0] + 0.8
    target = env.target if target_position is None else np.asarray(target_position, dtype=float)
    far_x = (target[0] + 0.35 if env.task_variant == "oriented_box"
             and env.retrieval_geometry == "near" else max(target[0], 7.75))
    above, below = lane + route_offsets[0], lane - route_offsets[1]
    outbound = [np.array([turn_x, above]), np.array([far_x, above]),
                target.copy()]
    inbound = [np.array([far_x, below]), np.array([turn_x, below]),
               env.dropoff.copy()]
    if env.task_variant in ("fixed_manipulation", "oriented_box"):
        outbound.insert(-1, target + np.array([-0.35, 0.0]))
        inbound.insert(-1, env.dropoff + np.array([-0.35, 0.0]))
    return outbound, inbound


def _box_route_clearance(env: Environment, points: list[np.ndarray], radius: float) -> float:
    """Minimum geometric clearance for a planned leg against A's parked box."""
    clearance = float("inf")
    for first, second in zip(points, points[1:]):
        distance = float(np.linalg.norm(second - first))
        for fraction in np.linspace(0, 1, max(2, int(np.ceil(distance / 0.05)) + 1)):
            point = first + fraction * (second - first)
            if env.task_variant == "oriented_box":
                along = np.array([np.cos(env.box_heading), np.sin(env.box_heading)])
                across = np.array([-along[1], along[0]])
                displacement = point - env.box
                local = np.array([np.dot(displacement, along), np.dot(displacement, across)])
                closest = np.clip(local,
                                  [-env.oriented_box_half_length, -env.oriented_box_half_width],
                                  [env.oriented_box_half_length, env.oriented_box_half_width])
                distance_to_box = np.linalg.norm(local - closest)
            else:
                closest = np.clip(point, env.box - env.box_half_size,
                                  env.box + env.box_half_size)
                distance_to_box = np.linalg.norm(point - closest)
            clearance = min(clearance, float(distance_to_box - radius))
    return clearance


def delivery_route_offsets(env: Environment, rng: np.random.Generator) -> tuple[float, float]:
    """Choose independent wall detours for pickup and delivery.

    This is an offline demonstration controller. It prefers the familiar
    upper-outbound/lower-inbound route when safe and switches sides when A's
    parked box obstructs a leg. The policy is later evaluated on its own.
    """
    magnitude = (float(np.clip(rng.normal(1.8, 0.10), 1.65, 1.95))
                 if env.task_variant == "oriented_box" else
                 float(np.clip(rng.normal(1.0, 0.075), 0.9, 1.15)))
    choices = {}
    for outbound_side in (1, -1):
        for inbound_side in (-1, 1):
            offsets = outbound_side * magnitude, -inbound_side * magnitude
            outbound, inbound = retrieval_waypoints(env, route_offsets=offsets)
            carry_radius = (env.payload_half_length if env.task_variant in ("fixed_manipulation", "oriented_box")
                            else env.target_radius)
            clearance = min(_box_route_clearance(env, [env.robot, *outbound], env.robot_radius),
                            _box_route_clearance(env, [env.target, *inbound], carry_radius))
            # Once a route has useful clearance, prefer the shorter familiar
            # return. Smooth tie-breaking preserves stochastic demonstrations.
            distance = sum(float(np.linalg.norm(b - a)) for path in
                           ([env.robot, *outbound], [env.target, *inbound])
                           for a, b in zip(path, path[1:]))
            preference = (0.04 if outbound_side == 1 else 0.0) + (0.04 if inbound_side == -1 else 0.0)
            choices[offsets] = min(clearance, 0.4) + preference - 0.005 * distance
    return max(choices, key=choices.get)


def _follow(env: Environment, waypoints: list[np.ndarray], rng: np.random.Generator,
            phase: str, steps_left: int, noise_std: float = NOISE_STD) -> tuple[str, int]:
    used = 0
    for waypoint in waypoints:
        while np.linalg.norm(waypoint - env.robot) > 0.035:
            if used >= steps_left:
                return "timeout", used
            error = waypoint - env.robot
            distance = float(np.linalg.norm(error))
            movement = error / distance * min(EXECUTION_STEP, distance)
            movement += rng.normal(0.0, noise_std, size=2)
            length = float(np.linalg.norm(movement))
            if length > env.max_action_distance:
                movement *= env.max_action_distance / length
            try:
                env.step(Action(tuple(movement)), phase)
            except ValueError:
                return "collision", used
            if hasattr(env, "expert_waypoint_trace"):
                env.expert_waypoint_trace.append(waypoint.copy())
            used += 1
    return "reached", used


def retrieve_and_deliver(env: Environment, seed: int, budget: int = DEFAULT_BUDGET,
                         noise_std: float = NOISE_STD,
                         route_offsets_override: tuple[float, float] | None = None,
                         require_start: bool = True) -> dict:
    """Approach target, grasp it, carry to drop-off, and release in one env."""
    if (not env.retrieval_mode or env.grasped or env.target_grasped
            or require_start and np.linalg.norm(env.robot - env.start) > 0.05):
        raise ValueError("B requires retrieval mode, an open gripper, and the start pose")
    if budget < 1:
        raise ValueError("budget must be positive")
    rng = np.random.default_rng(seed)
    used = 0
    # Small seeded variation in route clearance models imperfect waypoint
    # tracking/selection; all B trials still use the same controller.
    env.b_route_offsets = (route_offsets_override if route_offsets_override is not None else
                           delivery_route_offsets(env, rng) if env.task_variant in (
                               "delivery_route", "mobile_dock", "fixed_manipulation", "oriented_box")
                           else tuple(np.clip(rng.normal(1.0, 0.075, size=2), 0.9, 1.15)))
    approach, home = retrieval_waypoints(env, route_offsets=env.b_route_offsets)
    status, count = _follow(env, approach, rng, "B_approach", budget - used, noise_std)
    used += count
    if status != "reached":
        return {"success": False, "status": status, "steps": used}
    try:
        env.step(Action((0.0, 0.0), "grasp_target"), "B_grasp")
    except ValueError:
        return {"success": False, "status": "missed_grasp", "steps": used}
    if hasattr(env, "expert_waypoint_trace"):
        env.expert_waypoint_trace.append(env.target.copy())
    status, count = _follow(env, home, rng, "B_carry", budget - used, noise_std)
    used += count
    if status != "reached":
        return {"success": False, "status": status, "steps": used}
    try:
        env.step(Action((0.0, 0.0), "release_target"), "B_release")
    except ValueError:
        return {"success": False, "status": "release_failed", "steps": used}
    if hasattr(env, "expert_waypoint_trace"):
        env.expert_waypoint_trace.append(env.dropoff.copy())
    success = env.retrieval_success()
    return {"success": success, "status": "success" if success else "missed_dropoff",
            "steps": used}
