"""Reuse the repository's mathematical checks to grade starter or reference answers."""

import argparse
import importlib.util
from pathlib import Path
import unittest

from examples.llm_from_scratch import core
from exercises import starter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="check the completed reference implementation")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("answer_checks", root / "tests/test_llm_core.py")
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    checks.core = core if args.reference else starter
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(checks.CoreTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
