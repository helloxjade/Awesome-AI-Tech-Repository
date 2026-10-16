"""Logical inference-memory budget for one unsharded, full-attention model replica."""

import argparse
import math


GIB = 2**30


def estimate(parameters, weight_bytes, layers, length, kv_heads, head_dim,
             cache_bytes, available_gib, runtime_gib):
    """Equal-length sequences; runtime reserve is supplied by the user, not predicted."""
    if not all(math.isfinite(value) for value in (weight_bytes, cache_bytes, available_gib, runtime_gib)):
        raise ValueError("byte sizes and memory budgets must be finite")
    if any(value <= 0 for value in (parameters, weight_bytes, layers, length, kv_heads,
                                    head_dim, cache_bytes, available_gib)) or runtime_gib < 0:
        raise ValueError("dimensions/budget must be positive and runtime reserve nonnegative")
    weights_gib = parameters * weight_bytes / GIB
    per_sequence_gib = 2 * layers * length * kv_heads * head_dim * cache_bytes / GIB
    remainder = available_gib - runtime_gib - weights_gib
    return {
        "weights_gib": weights_gib,
        "kv_per_sequence_gib": per_sequence_gib,
        "runtime_reserve_gib": runtime_gib,
        "remaining_for_kv_gib": remainder,
        "logical_sequence_upper_bound": max(0, math.floor(remainder / per_sequence_gib)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("parameters", 7_000_000_000), ("layers", 32), ("length", 4096),
                          ("kv-heads", 8), ("head-dim", 128)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("weight-bytes", 2), ("cache-bytes", 2),
                          ("available-gib", 24), ("runtime-gib", 2)):
        parser.add_argument("--" + name, type=float, default=default)
    args = parser.parse_args()
    try:
        report = estimate(args.parameters, args.weight_bytes, args.layers, args.length,
                          args.kv_heads, args.head_dim, args.cache_bytes,
                          args.available_gib, args.runtime_gib)
    except ValueError as error:
        parser.error(str(error))
    print(f"Weights: {report['weights_gib']:.4f} GiB")
    print(f"KV per equal-length sequence: {report['kv_per_sequence_gib']:.4f} GiB")
    print(f"User-supplied runtime reserve: {report['runtime_reserve_gib']:.4f} GiB")
    print(f"Remaining logical KV budget: {report['remaining_for_kv_gib']:.4f} GiB")
    print(f"Logical sequence upper bound: {report['logical_sequence_upper_bound']}")
    print("Not measured serving capacity. Account separately for allocator blocks, metadata and actual peaks.")


if __name__ == "__main__":
    main()
