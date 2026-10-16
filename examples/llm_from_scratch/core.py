"""Five forward-only LLM primitives in NumPy; float64 for small CPU experiments."""

import numpy as np


def scaled_dot_product_attention(q, k, v, mask=None):
    """Q (..., Tq, Dk), K (..., Tk, Dk), V (..., Tk, Dv); True means allowed."""
    q, k, v = (np.asarray(array, dtype=np.float64) for array in (q, k, v))
    if min(q.ndim, k.ndim, v.ndim) < 2:
        raise ValueError("Q, K and V must have sequence and feature dimensions")
    if q.shape[-1] == 0 or q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Q/K feature dimensions and K/V sequence lengths must agree")
    if k.shape[-2] == 0:
        raise ValueError("at least one key is required")
    scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(q.shape[-1])
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_:
            raise ValueError("mask must be boolean: True means allowed")
        allowed = np.broadcast_to(mask, scores.shape)
        if not np.all(allowed.any(axis=-1)):
            raise ValueError("every query must have at least one allowed key")
        scores = np.where(allowed, scores, -np.inf)
    # Subtract the row maximum before exponentiation to avoid softmax overflow.
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v, weights


def multi_head_attention(x, wq, wk, wv, wo, num_heads, mask=None):
    """Self-attention: X (B,T,D), projections (D,D); row-vector convention X @ W."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or num_heads < 1 or x.shape[-1] % num_heads:
        raise ValueError("X must be (B,T,D), with positive heads dividing D")
    batch, length, width = x.shape
    matrices = [np.asarray(w, dtype=np.float64) for w in (wq, wk, wv, wo)]
    if any(w.shape != (width, width) for w in matrices):
        raise ValueError("all projection matrices must be (D,D)")
    head_dim = width // num_heads
    q, k, v = [(x @ w).reshape(batch, length, num_heads, head_dim).transpose(0, 2, 1, 3)
               for w in matrices[:3]]
    heads, weights = scaled_dot_product_attention(q, k, v, mask)
    joined = heads.transpose(0, 2, 1, 3).reshape(batch, length, width)
    return joined @ matrices[3], weights


def rotary_position_embedding(x, positions, base=10000.0):
    """Rotate adjacent feature pairs in X (...,T,D); positions is a length-T vector."""
    x = np.asarray(x, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    if x.ndim < 2 or x.shape[-1] == 0 or x.shape[-1] % 2:
        raise ValueError("RoPE requires a positive even feature dimension")
    if positions.shape != (x.shape[-2],) or base <= 0:
        raise ValueError("positions must have length T and base must be positive")
    frequencies = base ** (-np.arange(0, x.shape[-1], 2) / x.shape[-1])
    angles = positions[:, None] * frequencies
    cosine, sine = np.cos(angles), np.sin(angles)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = np.empty_like(x)
    rotated[..., 0::2] = even * cosine - odd * sine
    rotated[..., 1::2] = even * sine + odd * cosine
    return rotated


def rms_norm(x, gain, eps=1e-6):
    """Normalize the final dimension; gain (D,), no centering or bias."""
    x = np.asarray(x, dtype=np.float64)
    gain = np.asarray(gain, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] == 0 or gain.shape != (x.shape[-1],) or eps <= 0:
        raise ValueError("gain must match a nonempty final dimension and eps must be positive")
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gain


def lora_linear(x, weight, a, b, alpha):
    """W (Dout,Din), A (r,Din), B (Dout,r): X W^T + (alpha/r) X A^T B^T."""
    x, weight, a, b = (np.asarray(array, dtype=np.float64) for array in (x, weight, a, b))
    if x.ndim < 1 or any(array.ndim != 2 for array in (weight, a, b)):
        raise ValueError("W, A and B must be matrices")
    rank = a.shape[0]
    if rank == 0 or a.shape[1] != weight.shape[1] or b.shape != (weight.shape[0], rank):
        raise ValueError("A and B must form a rank-r update with the same shape as W")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError("X final dimension must match W input dimension")
    return x @ weight.T + (alpha / rank) * ((x @ a.T) @ b.T)
