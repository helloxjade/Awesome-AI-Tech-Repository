"""Single-sequence toy attention decoder: full-prefix vs RoPE-aware KV caching."""

import numpy as np

from examples.llm_from_scratch.core import (rms_norm, rotary_position_embedding,
                                          scaled_dot_product_attention)


def make_weights(seed=42):
    rng = np.random.default_rng(seed)
    width, vocabulary = 16, 12
    weights = {name: rng.normal(scale=1 / np.sqrt(width), size=(width, width))
               for name in ("q", "k", "v", "o")}
    weights["embedding"] = rng.normal(scale=0.3, size=(vocabulary, width))
    weights["lm_head"] = rng.normal(scale=1 / np.sqrt(width), size=(width, vocabulary))
    weights["heads"] = 2
    return weights


def forward(token_ids, weights, cache=None):
    """Return logits (T,V) and rotated K / unrotated V caches (H,total_T,Dh)."""
    token_ids = np.asarray(token_ids, dtype=int)
    if token_ids.ndim != 1 or token_ids.size == 0:
        raise ValueError("provide a nonempty one-dimensional token sequence")
    vocabulary, width = weights["embedding"].shape
    if np.any(token_ids < 0) or np.any(token_ids >= vocabulary):
        raise ValueError("token IDs must be within the toy vocabulary")
    x = weights["embedding"][token_ids]
    normalized = rms_norm(x, np.ones(width))
    heads, length = weights["heads"], len(token_ids)
    q, k, v = [(normalized @ weights[name]).reshape(length, heads, width // heads).transpose(1, 0, 2)
               for name in ("q", "k", "v")]
    offset = 0 if cache is None else cache[0].shape[-2]
    positions = offset + np.arange(length)
    q = rotary_position_embedding(q, positions)
    k = rotary_position_embedding(k, positions)
    if cache is not None:
        k = np.concatenate((cache[0], k), axis=-2)
        v = np.concatenate((cache[1], v), axis=-2)
    allowed = positions[:, None] >= np.arange(k.shape[-2])[None, :]
    attended, _ = scaled_dot_product_attention(q, k, v, allowed)
    joined = attended.transpose(1, 0, 2).reshape(length, width)
    residual = x + joined @ weights["o"]
    logits = rms_norm(residual, np.ones(width)) @ weights["lm_head"]
    return logits, (k, v)


def generate_full(prompt, weights, new_tokens):
    if new_tokens < 1:
        raise ValueError("generate at least one token")
    tokens = list(prompt)
    scores_computed = 0
    for _ in range(new_tokens):
        logits, _ = forward(tokens, weights)
        scores_computed += weights["heads"] * len(tokens) ** 2
        tokens.append(int(np.argmax(logits[-1])))
    return tokens, scores_computed


def generate_cached(prompt, weights, new_tokens):
    if new_tokens < 1:
        raise ValueError("generate at least one token")
    tokens = list(prompt)
    logits, cache = forward(tokens, weights)
    scores_computed = weights["heads"] * len(tokens) ** 2
    for step in range(new_tokens):
        token = int(np.argmax(logits[-1]))
        tokens.append(token)
        if step + 1 < new_tokens:
            logits, cache = forward([token], weights, cache)
            scores_computed += weights["heads"] * cache[0].shape[-2]
    return tokens, scores_computed


def main():
    weights = make_weights()
    sequence = [1, 4, 2, 7, 3, 8]
    full_logits, _ = forward(sequence, weights)
    prefix_logits, cache = forward(sequence[:3], weights)
    suffix_logits, cache = forward(sequence[3:], weights, cache)
    chunk_logits = np.concatenate((prefix_logits, suffix_logits))
    error = np.max(np.abs(full_logits - chunk_logits))
    full_tokens, full_scores = generate_full(sequence[:4], weights, new_tokens=8)
    cached_tokens, cached_scores = generate_cached(sequence[:4], weights, new_tokens=8)
    print(f"Full/chunk logits max absolute error: {error:.3e}")
    print(f"Full-prefix token IDs: {full_tokens}")
    print(f"Cached token IDs:      {cached_tokens}")
    print(f"Generated sequences identical: {full_tokens == cached_tokens}")
    print(f"Attention score elements evaluated: full={full_scores}, cached={cached_scores}")
    print(f"Teacher-forced cache shape: K={cache[0].shape}, V={cache[1].shape}")
    print("Untrained toy decoder; operation counts are not latency measurements.")


if __name__ == "__main__":
    main()
