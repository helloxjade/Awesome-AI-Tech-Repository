"""Logical full-attention KV cache estimate; excludes weights and runtime overhead."""

import argparse


def kv_cache_bytes(batch, layers, length, kv_heads, head_dim, element_bytes):
    dimensions = (batch, layers, length, kv_heads, head_dim, element_bytes)
    if any(value < 1 for value in dimensions):
        raise ValueError("all dimensions must be positive")
    return 2 * batch * layers * length * kv_heads * head_dim * element_bytes


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("batch", 4), ("layers", 32), ("length", 4096),
                          ("kv-heads", 8), ("head-dim", 128), ("element-bytes", 2)):
        parser.add_argument("--" + name, type=positive_int, default=default)
    args = parser.parse_args()
    size = kv_cache_bytes(args.batch, args.layers, args.length, args.kv_heads,
                          args.head_dim, args.element_bytes)
    print(f"Logical KV cache: {size:,} bytes = {size / 2**30:.4f} GiB")
    print("Excludes weights, workspaces, allocator overhead and per-device sharding.")


if __name__ == "__main__":
    main()
