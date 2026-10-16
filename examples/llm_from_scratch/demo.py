"""Run five small forward experiments without a model download."""

import numpy as np

from core import (lora_linear, multi_head_attention, rms_norm,
                  rotary_position_embedding, scaled_dot_product_attention)


def main():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 4, 8))
    mask = np.tril(np.ones((4, 4), dtype=bool))
    output, weights = scaled_dot_product_attention(x, x, x, mask)
    print(f"Attention: output={output.shape}, weights={weights.shape}")
    print(f"  future weight max={np.max(weights[..., ~mask]):.1f}")

    projections = [rng.normal(size=(8, 8)) / np.sqrt(8) for _ in range(4)]
    output, weights = multi_head_attention(x, *projections, num_heads=2, mask=mask)
    print(f"Multi-head: output={output.shape}, weights={weights.shape}")

    rotated = rotary_position_embedding(x, np.arange(4))
    error = np.max(np.abs(np.linalg.norm(rotated, axis=-1) - np.linalg.norm(x, axis=-1)))
    print(f"RoPE: output={rotated.shape}, norm error={error:.2e}")

    normalized = rms_norm(x, np.ones(8))
    print(f"RMSNorm: output={normalized.shape}, first row RMS={np.sqrt(np.mean(normalized[0, 0] ** 2)):.6f}")

    weight = rng.normal(size=(6, 8))
    a, b = rng.normal(size=(2, 8)), rng.normal(size=(6, 2))
    output = lora_linear(x, weight, a, b, alpha=4)
    merged = weight + 2 * b @ a
    print(f"LoRA: output={output.shape}, adapter params={a.size + b.size}")
    print(f"  merge error={np.max(np.abs(output - x @ merged.T)):.2e}")


if __name__ == "__main__":
    main()
