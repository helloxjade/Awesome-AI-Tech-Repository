"""Check memory estimates against worked examples, including GQA head sharing."""

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kv_cache", ROOT / "examples/llm_from_scratch/kv_cache.py")
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


class CacheTests(unittest.TestCase):
    def test_documented_gqa_and_mha_examples(self):
        self.assertEqual(cache.kv_cache_bytes(4, 32, 4096, 8, 128, 2), 2 * 2**30)
        self.assertEqual(cache.kv_cache_bytes(4, 32, 4096, 32, 128, 2), 8 * 2**30)

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            cache.kv_cache_bytes(0, 32, 4096, 8, 128, 2)


if __name__ == "__main__":
    unittest.main()
