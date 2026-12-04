"""Persistent blocker orientation and oriented collision dynamics."""

import unittest

import numpy as np

from environment import Action, Environment
from generate_b_demonstrations import ORIENTED_FEATURE_NAMES, observation
from oracle_headroom_fixed_manip import dock_pose_score, route_score


class OrientedBoxTests(unittest.TestCase):
    def test_a_motion_sets_box_heading_and_release_preserves_it(self):
        env = Environment(0, randomize_layout=False, retrieval_mode=True,
                          task_variant="oriented_box")
        env.robot = env.box + np.asarray(env.grasp_offset)
        env.record("grasp_pose")
        env.step(Action((0.0, 0.0), "grasp"), "A_grasp")
        env.step(Action((0.0, 0.08)), "transport")
        self.assertAlmostEqual(env.box_heading, np.pi / 2)
        env.step(Action((0.0, 0.0), "release"), "handoff")
        self.assertAlmostEqual(env.box_heading, np.pi / 2)
        self.assertEqual(env.frames[-1].box_heading, env.box_heading)

    def test_parked_bar_collision_depends_on_orientation(self):
        env = Environment(0, randomize_layout=False, retrieval_mode=True,
                          task_variant="oriented_box")
        env.box = np.array([5.0, 5.0])
        point = np.array([5.6, 5.0])
        env.box_heading = 0.0
        self.assertTrue(env.robot_collides_with_box(point))
        env.box_heading = np.pi / 2
        self.assertFalse(env.robot_collides_with_box(point))

    def test_b_observation_contains_both_headings(self):
        env = Environment(0, retrieval_mode=True, task_variant="oriented_box")
        features = observation(env.frames[-1], "oriented_box")
        self.assertEqual(len(features), len(ORIENTED_FEATURE_NAMES))
        np.testing.assert_allclose(features[-4:], [1.0, 0.0, 1.0, 0.0])

    def test_pickup_and_dock_are_layout_fixed_across_a_samples(self):
        first = Environment(17, rollout_seed=1, retrieval_mode=True,
                            task_variant="oriented_box")
        second = Environment(17, rollout_seed=2, retrieval_mode=True,
                             task_variant="oriented_box")
        np.testing.assert_array_equal(first.target, second.target)
        np.testing.assert_array_equal(first.dropoff, second.dropoff)
        np.testing.assert_array_equal(first.secondary_target, second.secondary_target)
        np.testing.assert_array_equal(first.secondary_dropoff, second.secondary_dropoff)

    def test_second_target_is_activated_without_moving_it(self):
        env = Environment(17, retrieval_mode=True, task_variant="oriented_box")
        second = env.secondary_target.copy()
        second_dock = env.secondary_dropoff.copy()
        env.target = env.dropoff.copy()
        env.target_heading = 0.0
        env.record("first_delivered")
        env.step(Action((0.0, 0.0), "next_target"), "B_switch_target")
        np.testing.assert_array_equal(env.target, second)
        np.testing.assert_array_equal(env.dropoff, second_dock)
        self.assertEqual(env.completed_deliveries, 1)
        self.assertIsNone(env.secondary_target)

    def test_valid_parking_bay_is_a_separate_local_a_goal(self):
        env = Environment(17, retrieval_mode=True, task_variant="oriented_box")
        env.box = env.parking_bay_centers()[0].copy()
        self.assertTrue(env.parking_bay_success())
        env.box = env.initial_box + np.array([1.2, 0.0])
        self.assertFalse(env.parking_bay_success())

    def test_eight_bay_goal_adds_distinct_near_and_far_routes(self):
        env = Environment(17, retrieval_mode=True, task_variant="oriented_box",
                          parking_layout="eight")
        centers = env.parking_bay_centers()
        self.assertEqual(len(centers), 8)
        offsets = {round(abs(center[1] - env.start[1]), 2) for center in centers}
        self.assertEqual(offsets, {1.25, 2.2})
        env.box = centers[0] + np.array([0.5, 0.0])
        self.assertTrue(env.parking_bay_success())

    def test_near_retrieval_requires_a_to_avoid_the_target(self):
        env = Environment(17, retrieval_mode=True, task_variant="oriented_box",
                          parking_layout="eight", retrieval_geometry="near")
        self.assertLess(env.target[0] - env.initial_box[0], 3.1)
        self.assertFalse(env.obstacles)
        env.box = env.target - np.array([1.54, 0.0])
        env.robot = env.box + np.asarray(env.grasp_offset)
        env.record("grasp_pose")
        env.step(Action((0.0, 0.0), "grasp"), "A_grasp")
        with self.assertRaisesRegex(ValueError, "carried box collided with target"):
            env.step(Action((0.12, 0.0)), "transport")

    def test_geometric_baseline_uses_parked_bar_orientation(self):
        horizontal = route_score(0, [5.0, 5.0], "oriented_box", 0.0)
        vertical = route_score(0, [5.0, 5.0], "oriented_box", np.pi / 2)
        self.assertGreater(horizontal, vertical)

    def test_dock_pose_baseline_detects_object_overlap(self):
        dock = np.array([5.0, 5.0])
        self.assertLess(dock_pose_score([5.0, 5.0], 0.0, (dock,)), 0.0)
        self.assertGreater(dock_pose_score([7.0, 5.0], 0.0, (dock,)), 0.0)


if __name__ == "__main__":
    unittest.main()
