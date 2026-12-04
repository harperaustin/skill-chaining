import unittest

import numpy as np

from environment import Action, Environment


class ConveyorTests(unittest.TestCase):
    def test_box_moves_only_after_b_starts_and_replays_with_seed(self):
        trajectories = []
        for _ in range(2):
            env = Environment(14, retrieval_mode=True, task_variant="oriented_box",
                              parking_layout="eight", retrieval_geometry="conveyor")
            env.box = env.parking_bay_centers()[3].copy()
            before = env.box.copy()
            env.step(Action((0.0, 0.0), "keep"), "idle")
            np.testing.assert_array_equal(env.box, before)
            env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
            positions = []
            for _ in range(10):
                env.step(Action((0.0, 0.0), "keep"), "B_wait")
                positions.append(tuple(env.box))
            trajectories.append(positions)
            self.assertNotEqual(positions[0], tuple(before))
        self.assertEqual(trajectories[0], trajectories[1])

    def test_conveyor_cannot_start_while_a_grasps_box(self):
        env = Environment(14, retrieval_mode=True, task_variant="oriented_box",
                          retrieval_geometry="conveyor")
        env.grasped = True
        with self.assertRaisesRegex(ValueError, "after A releases"):
            env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")

    def test_release_orientation_sets_conveyor_direction(self):
        velocities = []
        for heading in (np.pi / 2, -np.pi / 2):
            env = Environment(14, retrieval_mode=True, task_variant="oriented_box",
                              retrieval_geometry="conveyor", conveyor_speed=0.017,
                              conveyor_mode="orientation")
            env.box = env.parking_bay_centers()[0].copy()
            env.box_heading = heading
            env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
            velocities.append(env.box_velocity[1])
        self.assertAlmostEqual(velocities[0], 0.017)
        self.assertAlmostEqual(velocities[1], -0.017)

    def test_moving_box_can_hit_a_stationary_robot(self):
        env = Environment(14, retrieval_mode=True, task_variant="oriented_box",
                          retrieval_geometry="conveyor", conveyor_speed=0.017,
                          conveyor_mode="orientation")
        env.box = np.array([5.0, env.start[1] + 1.0])
        env.box_heading = np.pi / 2
        env.robot = env.box + np.array([0.0, 0.75 + env.robot_radius + 0.01])
        env.record("collision_setup")
        env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
        with self.assertRaisesRegex(ValueError, "robot collided with box"):
            env.step(Action((0.0, 0.0), "keep"), "B_wait")


if __name__ == "__main__":
    unittest.main()
