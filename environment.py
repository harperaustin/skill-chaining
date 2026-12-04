"""Small 2D state machine for a robot, a carried box, and a target."""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Frame:
    phase: str
    robot: tuple[float, float]
    box: tuple[float, float]
    target: tuple[float, float]
    start: tuple[float, float]
    initial_box: tuple[float, float]
    grasped: bool
    target_grasped: bool = False
    dropoff: tuple[float, float] = (0.0, 0.0)
    heading: float = 0.0
    target_heading: float = 0.0
    box_heading: float = 0.0
    secondary_target: tuple[float, float] | None = None
    secondary_dropoff: tuple[float, float] | None = None
    delivered_target: tuple[float, float] | None = None
    completed_deliveries: int = 0
    box_velocity: tuple[float, float] = (0.0, 0.0)
    conveyor_enabled: bool = False


@dataclass(frozen=True)
class Action:
    delta: tuple[float, float]
    gripper: Literal["keep", "grasp", "release", "grasp_target", "release_target",
                     "next_target", "start_conveyor"] = "keep"


@dataclass(frozen=True)
class Transition:
    phase: str
    observation: Frame
    action: Action
    next_observation: Frame


class Environment:
    width = 10.0
    height = 10.0
    robot_radius = 0.12
    box_half_size = 0.4
    target_radius = 0.2
    grasp_offset = (-0.55, 0.0)
    max_action_distance = 0.12
    service_pad_radius = 0.6
    payload_half_length = 0.45
    payload_half_width = 0.20
    oriented_box_half_length = 0.75
    oriented_box_half_width = 0.25
    pose_heading_tolerance = 0.32

    def __init__(self, seed: int = 0, randomize_layout: bool = True,
                 rollout_seed: int | None = None, retrieval_mode: bool = False,
                 task_variant: Literal["route", "service_bay", "delivery_route", "mobile_dock",
                                       "fixed_manipulation", "oriented_box"] = "route",
                 parking_layout: Literal["four", "eight"] = "four",
                 retrieval_geometry: Literal["far", "near", "dock_near", "conveyor"] = "far",
                 conveyor_speed: float = 0.018,
                 conveyor_mode: Literal["layout", "orientation"] = "layout"):
        if task_variant not in ("route", "service_bay", "delivery_route", "mobile_dock",
                                "fixed_manipulation", "oriented_box"):
            raise ValueError("unknown task variant")
        if task_variant != "route" and not retrieval_mode:
            raise ValueError("delivery variants require retrieval mode")
        if parking_layout not in ("four", "eight"):
            raise ValueError("unknown parking layout")
        if retrieval_geometry not in ("far", "near", "dock_near", "conveyor"):
            raise ValueError("unknown retrieval geometry")
        if conveyor_speed <= 0:
            raise ValueError("conveyor speed must be positive")
        if conveyor_mode not in ("layout", "orientation"):
            raise ValueError("unknown conveyor mode")
        self.randomize_layout = randomize_layout
        self.rollout_seed = rollout_seed
        self.retrieval_mode = retrieval_mode
        self.task_variant = task_variant
        self.parking_layout = parking_layout
        self.retrieval_geometry = retrieval_geometry
        self.conveyor_speed = float(conveyor_speed)
        self.conveyor_mode = conveyor_mode
        self.grasp_offset = (-1.0, 0.0) if task_variant == "oriented_box" else (-0.55, 0.0)
        if task_variant == "oriented_box":
            self.payload_half_length = 0.75
            self.payload_half_width = 0.25
        self.reset(seed)

    def reset(self, seed: int = 0) -> Frame:
        """Restore the same initial state and random stream for a given seed."""
        self.rng = np.random.default_rng(seed)
        dock_rng = np.random.default_rng(np.random.SeedSequence([seed, 7021]))
        dock_side = 1.0 if dock_rng.integers(0, 2) == 0 else -1.0
        self.mobile_dock_offset = np.array([dock_rng.uniform(-0.45, -0.30),
                                            dock_side * dock_rng.uniform(0.68, 0.82)])
        if self.randomize_layout:
            lane_y = self.rng.uniform(4.2, 5.8)
            self.start = np.array([self.rng.uniform(1.5, 2.1), lane_y])
            self.initial_box = np.array([self.rng.uniform(3.7, 4.3), lane_y])
            self.target = np.array([self.rng.uniform(8.0, 8.6), lane_y])
        else:
            self.start = np.array([2.0, 5.0])
            self.initial_box = np.array([4.0, 5.0])
            self.target = np.array([8.0, 5.0])
        if self.task_variant == "oriented_box":
            self.target[0] = (self.initial_box[0] + 3.0
                              if self.retrieval_geometry == "near" else
                              self.target[0] + 0.25)
            task_rng = np.random.default_rng(np.random.SeedSequence([seed, 811]))
            target_side = 1.0 if task_rng.integers(0, 2) else -1.0
            dock_side = 1.0 if task_rng.integers(0, 2) else -1.0
            self.target[1] += target_side * task_rng.uniform(0.65, 1.1)
        lane_y = self.start[1]
        if self.task_variant == "mobile_dock":
            self.dropoff = self.initial_box + self.mobile_dock_offset
        elif self.task_variant in ("service_bay", "delivery_route"):
            self.dropoff = self.start + np.array([3.5, -0.5])
        elif self.task_variant == "oriented_box":
            if self.retrieval_geometry == "dock_near":
                self.dropoff = self.initial_box + np.array(
                    [1.25, dock_side * task_rng.uniform(0.8, 1.0)])
            else:
                self.dropoff = self.start + np.array(
                    [0.35, dock_side * task_rng.uniform(0.4, 0.9)])
        else:
            self.dropoff = self.start + np.array([0.35, 0.65]) if self.retrieval_mode else self.start.copy()
        self.secondary_target = None
        self.secondary_dropoff = None
        self.delivered_target = None
        self.completed_deliveries = 0
        if self.task_variant == "oriented_box":
            self.secondary_target = np.array(
                [self.target[0], lane_y - target_side * task_rng.uniform(0.65, 1.1)])
            if self.retrieval_geometry == "dock_near":
                self.secondary_dropoff = self.initial_box + np.array(
                    [1.75, -dock_side * task_rng.uniform(0.8, 1.0)])
            else:
                self.secondary_dropoff = self.start + np.array(
                    [0.35, -dock_side * task_rng.uniform(0.4, 0.9)])
        lane_y = self.start[1]
        # A single wall forces B to choose a detour; its location is fixed
        # relative to the lane and generally lies beyond A's parking region.
        wall_half_height = 1.1 if self.task_variant == "oriented_box" else 0.6
        self.obstacles = ([((7.1, lane_y - wall_half_height),
                            (7.35, lane_y + wall_half_height))]
                          if self.retrieval_mode and self.retrieval_geometry in (
                              "far", "dock_near") else [])
        # With a separate rollout seed, changing the goal/noise never changes
        # the initial layout. The default keeps earlier seeded behavior.
        if self.rollout_seed is not None:
            self.rng = np.random.default_rng(self.rollout_seed)
        self.robot = self.start.copy()
        self.box = self.initial_box.copy()
        self.grasped = False
        self.target_grasped = False
        self.heading = 0.0
        self.target_heading = 0.0
        self.box_heading = 0.0
        self.box_velocity = np.zeros(2)
        self.conveyor_enabled = False
        self.conveyor_center_y = None
        conveyor_rng = np.random.default_rng(np.random.SeedSequence([seed, 9317]))
        self.conveyor_layout_sign = 1 if conveyor_rng.integers(0, 2) else -1
        self.frames: list[Frame] = []
        self.transitions: list[Transition] = []
        return self.record("initial")

    def record(self, phase: str) -> Frame:
        frame = Frame(phase, tuple(self.robot), tuple(self.box), tuple(self.target),
                      tuple(self.start), tuple(self.initial_box), self.grasped,
                      self.target_grasped, tuple(self.dropoff), self.heading,
                      self.target_heading, self.box_heading,
                      tuple(self.secondary_target) if self.secondary_target is not None else None,
                      tuple(self.secondary_dropoff) if self.secondary_dropoff is not None else None,
                      tuple(self.delivered_target) if self.delivered_target is not None else None,
                      self.completed_deliveries, tuple(self.box_velocity),
                      self.conveyor_enabled)
        self.frames.append(frame)
        return frame

    def _inside(self, point: np.ndarray, margin: float) -> bool:
        return bool(np.all(point >= margin) and np.all(point <= np.array([self.width, self.height]) - margin))

    def step(self, action: Action, phase: str) -> Frame:
        """Apply one commanded movement or gripper event and log the transition."""
        delta = np.asarray(action.delta, dtype=float)
        if delta.shape != (2,) or not np.all(np.isfinite(delta)):
            raise ValueError("action delta must be a finite 2D vector")
        if np.linalg.norm(delta) > self.max_action_distance:
            raise ValueError("action exceeds the per-step movement limit")
        if action.gripper not in ("keep", "grasp", "release", "grasp_target",
                                  "release_target", "next_target", "start_conveyor"):
            raise ValueError("unknown gripper command")
        if action.gripper != "keep" and np.any(delta != 0):
            raise ValueError("grasp and release are stationary actions")
        if action.gripper == "start_conveyor":
            if (self.retrieval_geometry != "conveyor" or self.conveyor_enabled
                    or self.grasped):
                raise ValueError("conveyor can start only after A releases the box")
            before = self.frames[-1]
            self.conveyor_enabled = True
            self.conveyor_center_y = float(self.start[1])
            direction = (self.conveyor_layout_sign if self.conveyor_mode == "layout"
                         else 1 if np.sin(self.box_heading) >= 0 else -1)
            self.box_velocity = np.array([0.0, self.conveyor_speed * direction])
            after = self.record(phase)
            self.transitions.append(Transition(phase, before, action, after))
            return after
        if action.gripper == "next_target":
            if (self.secondary_target is None or self.target_grasped
                    or not self.retrieval_success()):
                raise ValueError("first target must be delivered before the next target")
            before = self.frames[-1]
            self.delivered_target = self.target.copy()
            self.target = self.secondary_target.copy()
            self.dropoff = self.secondary_dropoff.copy()
            self.secondary_target = None
            self.secondary_dropoff = None
            self.completed_deliveries += 1
            after = self.record(phase)
            self.transitions.append(Transition(phase, before, action, after))
            return after

        next_grasped = self.grasped
        next_target_grasped = self.target_grasped
        next_heading = (float(np.arctan2(delta[1], delta[0]))
                        if self.task_variant in ("fixed_manipulation", "oriented_box")
                        and np.linalg.norm(delta) > 1e-5 else self.heading)
        next_target_heading = self.target_heading
        next_box_heading = (next_heading if self.task_variant == "oriented_box"
                            and self.grasped and np.linalg.norm(delta) > 1e-5
                            else self.box_heading)
        if action.gripper == "grasp":
            grasp_pose = self.box + np.asarray(self.grasp_offset)
            if self.grasped or self.target_grasped or np.linalg.norm(self.robot - grasp_pose) > 0.08:
                raise ValueError("robot must be at the box grasp pose")
            next_grasped = True
        elif action.gripper == "release":
            if not self.grasped:
                raise ValueError("cannot release an ungrasped box")
            next_grasped = False
        elif action.gripper == "grasp_target":
            if (not self.retrieval_mode or self.grasped or self.target_grasped
                    or np.linalg.norm(self.robot - self.target) > 0.06):
                raise ValueError("robot must be at the target grasp pose")
            if self.task_variant in ("fixed_manipulation", "oriented_box") and not self._heading_aligned(next_heading):
                raise ValueError("gripper is not aligned for target pickup")
            next_target_grasped = True
            next_target_heading = next_heading
        elif action.gripper == "release_target":
            if not self.target_grasped:
                raise ValueError("cannot release an ungrasped target")
            if (self.task_variant == "service_bay"
                    and np.linalg.norm(self.target - self.dropoff) <= 0.12
                    and not self.dropoff_work_area_clear()):
                raise ValueError("box obstructs the drop-off work area")
            next_target_grasped = False

        next_robot = self.robot + delta
        next_box = self.box + delta if next_grasped else self.box.copy()
        next_box_velocity = self.box_velocity.copy()
        if self.conveyor_enabled and not next_grasped:
            proposed = next_box + next_box_velocity
            if abs(proposed[1] - self.conveyor_center_y) > 2.4:
                next_box_velocity[1] *= -1
                proposed = next_box + next_box_velocity
            next_box = proposed
        if self.task_variant == "oriented_box" and next_grasped and np.linalg.norm(delta) > 1e-5:
            next_box_heading = next_heading
        next_target = self.target + delta if next_target_grasped else self.target.copy()
        if next_target_grasped and self.task_variant in ("fixed_manipulation", "oriented_box"):
            next_target_heading = next_heading
        if not self._inside(next_robot, self.robot_radius):
            raise ValueError("robot left the workspace")
        if next_grasped and self.task_variant == "oriented_box" and not self._oriented_inside(
                next_box, next_box_heading, self.oriented_box_half_length,
                self.oriented_box_half_width):
            raise ValueError("carried box left the workspace")
        if next_grasped and self.task_variant == "oriented_box" and self.retrieval_geometry == "near":
            targets = [self.target]
            if self.secondary_target is not None:
                targets.append(self.secondary_target)
            if any(self._oriented_rectangles_overlap(
                    next_box, next_box_heading, self.oriented_box_half_length,
                    self.oriented_box_half_width, point, 0.0,
                    self.payload_half_length, self.payload_half_width)
                   for point in targets):
                raise ValueError("carried box collided with target")
        if next_grasped and self.task_variant != "oriented_box" and not self._inside(next_box, self.box_half_size):
            raise ValueError("carried box left the workspace")
        if next_target_grasped and self.task_variant not in ("fixed_manipulation", "oriented_box") and not self._inside(next_target, self.target_radius):
            raise ValueError("carried target left the workspace")
        if next_target_grasped and self.task_variant in ("fixed_manipulation", "oriented_box"):
            if not self._oriented_payload_inside(next_target, next_target_heading):
                raise ValueError("carried target left the workspace")
            box_contact = (self._oriented_rectangles_overlap(
                next_target, next_target_heading, self.payload_half_length,
                self.payload_half_width, next_box, next_box_heading,
                self.oriented_box_half_length, self.oriented_box_half_width)
                if self.task_variant == "oriented_box" else self._payload_collides_aabb(
                    next_target, next_target_heading, self.box,
                    np.array([self.box_half_size] * 2)))
            if box_contact:
                raise ValueError("carried target collided with box")
            for lower, upper in self.obstacles:
                center = (np.asarray(lower) + np.asarray(upper)) / 2
                half = (np.asarray(upper) - np.asarray(lower)) / 2
                if self._payload_collides_aabb(next_target, next_target_heading, center, half):
                    raise ValueError("carried target collided with wall")
        if not next_grasped and (np.any(delta != 0) or self.conveyor_enabled):
            if self._robot_collides_with_box_at(next_robot, next_box,
                                                next_box_heading, self.robot_radius):
                raise ValueError("robot collided with box")
            if next_target_grasped and self.task_variant not in ("fixed_manipulation", "oriented_box") and self.robot_collides_with_box(next_target, self.target_radius):
                raise ValueError("carried target collided with box")
        if self.retrieval_mode:
            if self.collides_with_obstacle(next_robot, self.robot_radius):
                raise ValueError("robot collided with wall")
            if next_target_grasped and self.task_variant not in ("fixed_manipulation", "oriented_box") and self.collides_with_obstacle(next_target, self.target_radius):
                raise ValueError("carried target collided with wall")
            if next_grasped and self.box_collides_with_obstacle(next_box, next_box_heading):
                raise ValueError("carried box collided with wall")

        before = self.frames[-1]
        self.robot, self.box, self.target = next_robot, next_box, next_target
        self.box_velocity = next_box_velocity
        self.grasped, self.target_grasped = next_grasped, next_target_grasped
        self.heading, self.target_heading = next_heading, next_target_heading
        self.box_heading = next_box_heading
        if self.task_variant == "mobile_dock" and action.gripper == "release":
            self.dropoff = self.box + self.mobile_dock_offset
        after = self.record(phase)
        self.transitions.append(Transition(phase, before, action, after))
        return after

    def _heading_aligned(self, heading: float) -> bool:
        return bool(abs(np.sin(heading)) <= np.sin(self.pose_heading_tolerance))

    def retrieval_success(self) -> bool:
        delivered = bool(not self.target_grasped
                         and np.linalg.norm(self.target - self.dropoff) <= 0.12)
        return delivered and (self.task_variant not in ("fixed_manipulation", "oriented_box")
                              or self._heading_aligned(self.target_heading))

    def parking_bay_centers(self) -> tuple[np.ndarray, ...]:
        """Locally valid destinations for the constrained A option."""
        lane = self.start[1]
        if self.parking_layout == "four":
            return tuple(np.array([self.initial_box[0] + dx, lane + side * 1.8])
                         for side in (-1, 1) for dx in (1.1, 1.8))
        return tuple(np.array([self.initial_box[0] + dx, lane + side * offset])
                     for side in (-1, 1) for offset in (1.25, 2.2)
                     for dx in (1.1, 1.8))

    def parking_bay_success(self) -> bool:
        radius = 0.55 if self.parking_layout == "eight" else 0.4
        return bool(not self.grasped and np.linalg.norm(self.box - self.initial_box) >= 1.0
                    and any(np.linalg.norm(self.box - center) <= radius
                            for center in self.parking_bay_centers()))

    def _oriented_payload_inside(self, center: np.ndarray, heading: float) -> bool:
        return self._oriented_inside(center, heading, self.payload_half_length,
                                     self.payload_half_width)

    def _oriented_inside(self, center: np.ndarray, heading: float,
                         half_length: float, half_width: float) -> bool:
        along = np.array([np.cos(heading), np.sin(heading)])
        across = np.array([-along[1], along[0]])
        corners = [center + sx * half_length * along
                   + sy * half_width * across
                   for sx in (-1, 1) for sy in (-1, 1)]
        return all(self._inside(corner, 0.0) for corner in corners)

    @staticmethod
    def _oriented_rectangles_overlap(first_center: np.ndarray, first_heading: float,
                                     first_length: float, first_width: float,
                                     second_center: np.ndarray, second_heading: float,
                                     second_length: float, second_width: float) -> bool:
        first_along = np.array([np.cos(first_heading), np.sin(first_heading)])
        first_across = np.array([-first_along[1], first_along[0]])
        second_along = np.array([np.cos(second_heading), np.sin(second_heading)])
        second_across = np.array([-second_along[1], second_along[0]])
        displacement = first_center - second_center
        for axis in (first_along, first_across, second_along, second_across):
            first_extent = first_length * abs(np.dot(axis, first_along)) + first_width * abs(np.dot(axis, first_across))
            second_extent = second_length * abs(np.dot(axis, second_along)) + second_width * abs(np.dot(axis, second_across))
            if abs(np.dot(displacement, axis)) > first_extent + second_extent:
                return False
        return True

    def _payload_collides_aabb(self, center: np.ndarray, heading: float,
                               other_center: np.ndarray, other_half: np.ndarray) -> bool:
        """Separating-axis collision for a carried oriented rectangle and AABB."""
        along = np.array([np.cos(heading), np.sin(heading)])
        across = np.array([-along[1], along[0]])
        displacement = center - other_center
        for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), along, across):
            payload_extent = (self.payload_half_length * abs(np.dot(axis, along))
                              + self.payload_half_width * abs(np.dot(axis, across)))
            other_extent = other_half[0] * abs(axis[0]) + other_half[1] * abs(axis[1])
            if abs(np.dot(displacement, axis)) > payload_extent + other_extent:
                return False
        return True

    def robot_collides_with_box(self, point: np.ndarray, radius: float | None = None) -> bool:
        """Robot-circle collision against the current box pose."""
        return self._robot_collides_with_box_at(point, self.box, self.box_heading,
                                                 self.robot_radius if radius is None else radius)

    def _robot_collides_with_box_at(self, point: np.ndarray, box: np.ndarray,
                                    heading: float, radius: float) -> bool:
        if self.task_variant == "oriented_box":
            along = np.array([np.cos(heading), np.sin(heading)])
            across = np.array([-along[1], along[0]])
            displacement = point - box
            local = np.array([np.dot(displacement, along), np.dot(displacement, across)])
            closest = np.clip(local, [-self.oriented_box_half_length, -self.oriented_box_half_width],
                              [self.oriented_box_half_length, self.oriented_box_half_width])
            return bool(np.linalg.norm(local - closest) <= radius)
        closest = np.clip(point, box - self.box_half_size, box + self.box_half_size)
        return bool(np.linalg.norm(point - closest) <= radius)

    def collides_with_obstacle(self, point: np.ndarray, radius: float) -> bool:
        for lower, upper in self.obstacles:
            closest = np.clip(point, lower, upper)
            if np.linalg.norm(point - closest) <= radius:
                return True
        return False

    def box_collides_with_obstacle(self, center: np.ndarray,
                                   heading: float | None = None) -> bool:
        for lower, upper in self.obstacles:
            if self.task_variant == "oriented_box":
                obstacle_center = (np.asarray(lower) + np.asarray(upper)) / 2
                obstacle_half = (np.asarray(upper) - np.asarray(lower)) / 2
                if self._oriented_rectangles_overlap(
                        center, self.box_heading if heading is None else heading,
                        self.oriented_box_half_length, self.oriented_box_half_width,
                        obstacle_center, 0.0, obstacle_half[0], obstacle_half[1]):
                    return True
                continue
            if np.all(center + self.box_half_size >= lower) and np.all(center - self.box_half_size <= upper):
                return True
        return False

    def dropoff_work_area_clear(self) -> bool:
        """The whole service pad must be clear of the parked square box."""
        if self.task_variant != "service_bay":
            return True
        closest = np.clip(self.dropoff, self.box - self.box_half_size,
                          self.box + self.box_half_size)
        return bool(np.linalg.norm(self.dropoff - closest) > self.service_pad_radius)
