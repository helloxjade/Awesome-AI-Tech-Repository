"""Worked logical-memory budgets and infeasible/invalid inputs."""

import unittest

from scripts.estimate_memory import GIB, estimate


class MemoryBudgetTests(unittest.TestCase):
    def test_exact_budget_and_gqa_cache(self):
        report = estimate(3 * GIB, 2, 32, 4096, 8, 128, 2, 10, 1)
        self.assertEqual(report["weights_gib"], 6)
        self.assertEqual(report["kv_per_sequence_gib"], 0.5)
        self.assertEqual(report["logical_sequence_upper_bound"], 6)

    def test_budget_too_small_is_zero_not_negative_capacity(self):
        report = estimate(3 * GIB, 2, 32, 4096, 8, 128, 2, 4, 1)
        self.assertLess(report["remaining_for_kv_gib"], 0)
        self.assertEqual(report["logical_sequence_upper_bound"], 0)

    def test_fractional_weight_storage_is_only_a_logical_estimate(self):
        report = estimate(4 * GIB, 0.5, 32, 4096, 8, 128, 2, 4, 1)
        self.assertEqual(report["weights_gib"], 2)
        self.assertEqual(report["logical_sequence_upper_bound"], 2)

    def test_invalid_budget_or_length(self):
        for length, reserve, available in ((0, 1, 10), (4096, -1, 10), (4096, 1, float("nan"))):
            with self.subTest(length=length, reserve=reserve, available=available), self.assertRaises(ValueError):
                estimate(3 * GIB, 2, 32, length, 8, 128, 2, available, reserve)


if __name__ == "__main__":
    unittest.main()
