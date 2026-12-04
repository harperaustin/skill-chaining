"""The proposed-chunk critic reads actions without executing candidates."""

import unittest
from unittest.mock import patch

import numpy as np

from chunk_critic import FEATURE_DIM, chunk_features
from environment import Environment
from transport_skill import setup_grasp


class ChunkCriticTests(unittest.TestCase):
    def test_features_do_not_step_or_mutate_candidate(self):
        env = Environment(1321, retrieval_mode=True, task_variant="oriented_box",
                          parking_layout="eight", retrieval_geometry="conveyor",
                          conveyor_speed=0.017, conveyor_mode="orientation")
        setup_grasp(env)
        before = (env.robot.copy(), env.box.copy(), len(env.transitions))
        saved = {"normalizer": {"action_mean": [0.0, 0.0],
                                "action_std": [1.0, 1.0]}}
        chunk = np.tile(np.array([[0.02, 0.01]]), (8, 1))
        with patch.object(Environment, "step", side_effect=AssertionError(
                "candidate simulation called")):
            x = chunk_features(env, chunk, saved, 1321)
        self.assertEqual(x.shape, (FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(x)))
        np.testing.assert_array_equal(env.robot, before[0])
        np.testing.assert_array_equal(env.box, before[1])
        self.assertEqual(len(env.transitions), before[2])


if __name__ == "__main__":
    unittest.main()
