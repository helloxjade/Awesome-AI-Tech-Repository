"""Regression tests for RoPE positions, chunk masks and actual cached decoding."""

import unittest
from unittest.mock import patch

import numpy as np

from examples.llm_from_scratch import cache_decode as decoder
from examples.llm_from_scratch.core import rotary_position_embedding


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.weights = decoder.make_weights()
        self.sequence = [1, 4, 2, 7, 3, 8]

    def test_every_prefix_split_matches_full_causal_logits(self):
        expected, _ = decoder.forward(self.sequence, self.weights)
        for split in range(1, len(self.sequence)):
            with self.subTest(split=split):
                left, cache = decoder.forward(self.sequence[:split], self.weights)
                right, _ = decoder.forward(self.sequence[split:], self.weights, cache)
                np.testing.assert_allclose(np.concatenate((left, right)), expected, atol=1e-12)

    def test_one_token_steps_preserve_cache_and_logits(self):
        expected, _ = decoder.forward(self.sequence, self.weights)
        cache = None
        for index, token in enumerate(self.sequence):
            old = None if cache is None else tuple(array.copy() for array in cache)
            actual, cache = decoder.forward([token], self.weights, cache)
            np.testing.assert_allclose(actual[0], expected[index], atol=1e-12)
            self.assertEqual(cache[0].shape, (2, index + 1, 8))
            if old is not None:
                for previous, updated in zip(old, cache):
                    np.testing.assert_array_equal(previous, updated[:, :-1])

    def test_generation_and_score_counts(self):
        full, full_count = decoder.generate_full(self.sequence[:4], self.weights, 8)
        cached, cached_count = decoder.generate_cached(self.sequence[:4], self.weights, 8)
        self.assertEqual(full, cached)
        self.assertEqual(full_count, 984)
        self.assertEqual(cached_count, 144)

    def test_resetting_rope_positions_breaks_cached_result(self):
        _, cache = decoder.forward(self.sequence[:4], self.weights)
        correct, _ = decoder.forward(self.sequence[4:], self.weights, cache)
        def reset_positions(x, positions):
            return rotary_position_embedding(x, np.arange(x.shape[-2]))
        with patch.object(decoder, "rotary_position_embedding", side_effect=reset_positions):
            wrong, _ = decoder.forward(self.sequence[4:], self.weights, cache)
        self.assertGreater(np.max(np.abs(correct - wrong)), 1e-3)

    def test_invalid_token_id_and_empty_prompt(self):
        for tokens in ([], [-1], [12]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                decoder.forward(tokens, self.weights)


if __name__ == "__main__":
    unittest.main()
