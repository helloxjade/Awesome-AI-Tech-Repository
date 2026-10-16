"""Manual LoRA gradients and SGD on a synthetic linear regression task."""

import numpy as np

from examples.llm_from_scratch.core import lora_linear


def loss_and_gradients(x, target, weight, a, b, alpha):
    """Mean squared error over all N * Dout elements; W stays frozen."""
    prediction = lora_linear(x, weight, a, b, alpha)
    error = prediction - target
    loss = np.mean(error * error)
    derivative = 2 * error / error.size
    scale = alpha / a.shape[0]
    hidden = x @ a.T
    grad_b = scale * derivative.T @ hidden
    grad_a = scale * (derivative @ b).T @ x
    return float(loss), grad_a, grad_b


def gradient_check(x, target, weight, a, b, alpha, step=1e-6):
    """Check each adapter parameter using a centered finite difference."""
    _, grad_a, grad_b = loss_and_gradients(x, target, weight, a, b, alpha)
    errors = []
    for matrix, gradient in ((a, grad_a), (b, grad_b)):
        for index in np.ndindex(matrix.shape):
            plus_a, plus_b = a.copy(), b.copy()
            minus_a, minus_b = a.copy(), b.copy()
            plus = plus_a if matrix is a else plus_b
            minus = minus_a if matrix is a else minus_b
            plus[index] += step
            minus[index] -= step
            upper = loss_and_gradients(x, target, weight, plus_a, plus_b, alpha)[0]
            lower = loss_and_gradients(x, target, weight, minus_a, minus_b, alpha)[0]
            errors.append(abs((upper - lower) / (2 * step) - gradient[index]))
    return float(max(errors))


def make_problem(seed=42):
    rng = np.random.default_rng(seed)
    weight = rng.normal(scale=0.3, size=(6, 8))
    target_a = rng.normal(scale=0.3, size=(2, 8))
    target_b = rng.normal(scale=0.3, size=(6, 2))
    target_weight = weight + target_b @ target_a
    train_x, test_x = rng.normal(size=(128, 8)), rng.normal(size=(64, 8))
    a, b = rng.normal(scale=0.1, size=(2, 8)), np.zeros((6, 2))
    return weight, a, b, train_x, train_x @ target_weight.T, test_x, test_x @ target_weight.T


def train(x, target, weight, a, b, alpha, steps=500, learning_rate=0.3):
    """Full-batch SGD; copy adapter inputs and leave the base weight unchanged."""
    a, b = a.copy(), b.copy()
    for _ in range(steps):
        _, grad_a, grad_b = loss_and_gradients(x, target, weight, a, b, alpha)
        a -= learning_rate * grad_a
        b -= learning_rate * grad_b
    return a, b


def main():
    weight, a, b, train_x, train_y, test_x, test_y = make_problem()
    alpha = 2
    initial_train, initial_grad_a, initial_grad_b = loss_and_gradients(train_x, train_y, weight, a, b, alpha)
    initial_test = loss_and_gradients(test_x, test_y, weight, a, b, alpha)[0]
    # Use nonzero B for checking both gradient paths, not only the zero-initialized branch.
    check_b = np.random.default_rng(1).normal(scale=0.1, size=b.shape)
    error = gradient_check(train_x[:4], train_y[:4], weight, a, check_b, alpha)
    fitted_a, fitted_b = train(train_x, train_y, weight, a, b, alpha)
    final_train = loss_and_gradients(train_x, train_y, weight, fitted_a, fitted_b, alpha)[0]
    final_test = loss_and_gradients(test_x, test_y, weight, fitted_a, fitted_b, alpha)[0]
    merged = weight + (alpha / a.shape[0]) * fitted_b @ fitted_a
    merge_error = np.max(np.abs(lora_linear(test_x, weight, fitted_a, fitted_b, alpha) - test_x @ merged.T))
    print(f"Gradient check max absolute error: {error:.3e}")
    print(f"First step: ||grad A||={np.linalg.norm(initial_grad_a):.3e}, ||grad B||={np.linalg.norm(initial_grad_b):.3e}")
    print(f"Train MSE: {initial_train:.6e} -> {final_train:.6e}")
    print(f"Held-out MSE: {initial_test:.6e} -> {final_test:.6e}")
    print(f"Adapter parameters: {a.size + b.size}; base parameters: {weight.size}")
    print(f"Merge max absolute error: {merge_error:.3e}")
    rank_one_a, rank_one_b = train(train_x, train_y, weight, a[:1], b[:, :1], alpha=1)
    rank_one_test = loss_and_gradients(test_x, test_y, weight, rank_one_a, rank_one_b, 1)[0]
    zero_a, zero_b = train(train_x, train_y, weight, np.zeros_like(a), b, alpha)
    zero_test = loss_and_gradients(test_x, test_y, weight, zero_a, zero_b, alpha)[0]
    print(f"Rank-1 held-out MSE (same 500 steps): {rank_one_test:.6e}")
    print(f"Both-zero initialization held-out MSE: {zero_test:.6e}")
    print("Synthetic low-rank linear task; these are not language-model fine-tuning results.")


if __name__ == "__main__":
    main()
