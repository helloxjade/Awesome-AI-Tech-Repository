"""Mathematical invariants and independent scalar references for the CPU examples."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("llm_core", ROOT / "examples/llm_from_scratch/core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_attention_matches_scalar_reference(self):
        q, k, v = self.rng.normal(size=(3, 2)), self.rng.normal(size=(4, 2)), self.rng.normal(size=(4, 5))
        output, weights = core.scaled_dot_product_attention(q, k, v)
        expected = []
        for query in q:
            scores = [sum(query[d] * key[d] for d in range(2)) / np.sqrt(2) for key in k]
            exps = [np.exp(score - max(scores)) for score in scores]
            expected.append([sum(exps[j] * v[j, d] for j in range(4)) / sum(exps) for d in range(5)])
        np.testing.assert_allclose(output, expected, atol=1e-12)
        np.testing.assert_allclose(weights.sum(axis=-1), 1)

    def test_causal_mask_prevents_future_influence(self):
        x = self.rng.normal(size=(2, 4, 6))
        mask = np.tril(np.ones((4, 4), dtype=bool))
        before, weights = core.scaled_dot_product_attention(x, x, x, mask)
        modified = x.copy()
        modified[:, 3] += 100
        after, _ = core.scaled_dot_product_attention(modified, modified, modified, mask)
        np.testing.assert_allclose(before[:, :3], after[:, :3])
        np.testing.assert_array_equal(weights[..., ~mask], 0)

    def test_incremental_attention_agrees_with_full_causal_attention(self):
        q, k, v = self.rng.normal(size=(3, 1, 5, 4))
        full, _ = core.scaled_dot_product_attention(q, k, v, np.tril(np.ones((5, 5), dtype=bool)))
        incremental = [core.scaled_dot_product_attention(q[:, i:i + 1], k[:, :i + 1], v[:, :i + 1])[0]
                       for i in range(5)]
        np.testing.assert_allclose(full, np.concatenate(incremental, axis=1), atol=1e-12)

    def test_all_masked_row_is_rejected(self):
        x = np.ones((2, 4))
        with self.assertRaises(ValueError):
            core.scaled_dot_product_attention(x, x, x, np.zeros((2, 2), dtype=bool))

    def test_softmax_large_logits_remains_finite(self):
        q = np.array([[1000.0, 1000.0]])
        output, weights = core.scaled_dot_product_attention(q, q, np.array([[3.0, 5.0]]))
        np.testing.assert_array_equal(weights, [[1.0]])
        np.testing.assert_allclose(output, [[3.0, 5.0]])

    def test_multi_head_matches_separate_heads_and_projection(self):
        x = self.rng.normal(size=(2, 3, 8))
        wq, wk, wv, wo = self.rng.normal(size=(4, 8, 8))
        mask = np.tril(np.ones((3, 3), dtype=bool))
        actual, weights = core.multi_head_attention(x, wq, wk, wv, wo, 2, mask)
        expected = np.empty_like(x)
        for batch in range(2):
            parts = []
            for head in range(2):
                section = slice(head * 4, (head + 1) * 4)
                q, k, v = [(x[batch] @ w)[:, section] for w in (wq, wk, wv)]
                parts.append(core.scaled_dot_product_attention(q, k, v, mask)[0])
            expected[batch] = np.concatenate(parts, axis=-1) @ wo
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(weights.shape, (2, 2, 3, 3))

    def test_multi_head_invalid_partition(self):
        with self.assertRaises(ValueError):
            core.multi_head_attention(np.ones((1, 2, 5)), *[np.eye(5)] * 4, num_heads=2)

    def test_rope_rotation_and_norm(self):
        x = np.array([[[1.0, 0.0], [1.0, 0.0]]])
        actual = core.rotary_position_embedding(x, [0, np.pi / 2])
        np.testing.assert_allclose(actual, [[[1, 0], [0, 1]]], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(actual, axis=-1), 1)

    def test_rope_dot_product_invariant_under_common_position_shift(self):
        q, k = self.rng.normal(size=(2, 1, 8))
        def score(offset):
            return np.sum(core.rotary_position_embedding(q, [2 + offset]) *
                          core.rotary_position_embedding(k, [5 + offset]))
        self.assertAlmostEqual(score(0), score(20), places=12)
        with self.assertRaises(ValueError):
            core.rotary_position_embedding(np.ones((2, 3)), [0, 1])

    def test_rms_norm_known_values_and_zero(self):
        actual = core.rms_norm([[3, 4]], [2, 1], eps=1e-6)
        np.testing.assert_allclose(actual, [[6 / np.sqrt(12.500001), 4 / np.sqrt(12.500001)]])
        np.testing.assert_array_equal(core.rms_norm(np.zeros((2, 3)), np.ones(3)), 0)

    def test_lora_zero_initialization_and_merge(self):
        x = self.rng.normal(size=(2, 3, 4))
        weight, a, b = self.rng.normal(size=(5, 4)), self.rng.normal(size=(2, 4)), self.rng.normal(size=(5, 2))
        np.testing.assert_allclose(core.lora_linear(x, weight, a, np.zeros_like(b), 6), x @ weight.T)
        np.testing.assert_allclose(core.lora_linear(x, weight, a, b, 6), x @ (weight + 3 * b @ a).T, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
