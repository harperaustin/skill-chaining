"""Selection rules for live final-chunk steering."""

import unittest

from evaluate_online_final_chunk import choose, summarize


class OnlineFinalChunkTests(unittest.TestCase):
    def test_unsteered_executes_first_chunk_even_if_it_fails_a(self):
        items = [{"a_success": False}, {"a_success": True}]
        self.assertEqual(choose(items, "unsteered"), 0)
        self.assertEqual(choose(items, "local_success"), 1)

    def test_scorer_ranks_only_locally_successful_chunks(self):
        items = [
            {"a_success": False, "scorer_probability": 1.0},
            {"a_success": True, "scorer_probability": 0.3,
             "projected_conveyor_clearance": 0.8,
             "same_first_target_side": 0.0},
            {"a_success": True, "scorer_probability": 0.7,
             "projected_conveyor_clearance": 0.2,
             "same_first_target_side": 1.0},
        ]
        self.assertEqual(choose(items, "learned_scorer"), 2)
        self.assertEqual(choose(items, "projected_conveyor_clearance"), 1)

    def test_summary_uses_paired_layout_rates(self):
        def row(scorer: float, projected: float) -> dict:
            values = {"unsteered": 0.0, "local_success": 0.0,
                      "same_first_target_side": 0.0,
                      "projected_conveyor_clearance": projected,
                      "learned_scorer": scorer}
            return {"methods": {name: {"chain_success_rate": rate,
                                       "a_success": True}
                                for name, rate in values.items()}}
        result = summarize([row(1.0, 0.0), row(0.0, 1.0)])
        self.assertEqual(result["scorer_paired_gains"][
            "projected_conveyor_clearance"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
