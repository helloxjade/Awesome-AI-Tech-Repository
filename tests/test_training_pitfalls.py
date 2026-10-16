"""Validate the intended failure demonstrations and their corrected calculations."""

import unittest

import numpy as np

from examples.training_pitfalls import demo


class TrainingPitfallTests(unittest.TestCase):
    def test_row_split_memorization_does_not_transfer_to_unseen_entities(self):
        result = demo.entity_split_experiment()
        self.assertEqual(result["row_split"]["accuracy"], 1)
        self.assertGreater(result["row_split"]["shared_entities"], 0)
        self.assertEqual(result["entity_split"]["shared_entities"], 0)
        self.assertLess(result["entity_split"]["accuracy"], 0.7)

    def test_padding_does_not_change_valid_token_loss(self):
        result = demo.padding_experiment()
        self.assertAlmostEqual(result["valid_mean_without_padding"], np.log1p(np.exp(-2)))
        self.assertEqual(result["valid_mean_without_padding"], result["valid_mean_with_padding"])
        self.assertAlmostEqual(result["wrong_mean_with_padding"], result["valid_mean_with_padding"] / 4)

    def test_all_ignored_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            demo.masked_cross_entropy(np.zeros((2, 2)), np.array([-100, -100]))

    def test_accumulation_uses_element_count_not_number_of_batches(self):
        result = demo.accumulation_experiment()
        self.assertEqual(result["full_batch_gradient"], -5)
        self.assertEqual(result["correct_element_weighted_mean"], -5)
        self.assertEqual(result["wrong_equal_microbatch_mean"], -10)


if __name__ == "__main__":
    unittest.main()
