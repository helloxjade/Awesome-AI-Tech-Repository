"""Validate manual derivatives and learning on held-out synthetic inputs."""

import unittest

import numpy as np

from examples.llm_from_scratch import lora_training as training


class LoRATrainingTests(unittest.TestCase):
    def setUp(self):
        self.weight, self.a, self.b, self.x, self.y, self.test_x, self.test_y = training.make_problem()

    def test_both_gradients_match_finite_differences(self):
        b = np.random.default_rng(3).normal(scale=0.1, size=self.b.shape)
        error = training.gradient_check(self.x[:5], self.y[:5], self.weight, self.a, b, alpha=3)
        self.assertLess(error, 1e-8)

    def test_initial_gradient_paths(self):
        _, grad_a, grad_b = training.loss_and_gradients(self.x, self.y, self.weight, self.a, self.b, 2)
        np.testing.assert_array_equal(grad_a, 0)
        self.assertGreater(np.linalg.norm(grad_b), 1e-6)
        _, zero_a, zero_b = training.loss_and_gradients(self.x, self.y, self.weight,
                                                       np.zeros_like(self.a), self.b, 2)
        np.testing.assert_array_equal(zero_a, 0)
        np.testing.assert_array_equal(zero_b, 0)

    def test_learning_reduces_held_out_error_without_mutating_base_or_inputs(self):
        original_weight, original_a, original_b = self.weight.copy(), self.a.copy(), self.b.copy()
        initial = training.loss_and_gradients(self.test_x, self.test_y, self.weight, self.a, self.b, 2)[0]
        a, b = training.train(self.x, self.y, self.weight, self.a, self.b, 2)
        final = training.loss_and_gradients(self.test_x, self.test_y, self.weight, a, b, 2)[0]
        self.assertLess(final, initial / 100)
        np.testing.assert_array_equal(self.weight, original_weight)
        np.testing.assert_array_equal(self.a, original_a)
        np.testing.assert_array_equal(self.b, original_b)


if __name__ == "__main__":
    unittest.main()
