from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from build_lodo_splits import validation_ids
from paper_bdtf.metrics import hierarchical_bootstrap


class ProtocolTests(unittest.TestCase):
    def test_validation_is_deterministic(self):
        names = [f"b{i:02d}" for i in range(20)]
        self.assertEqual(validation_ids(names, "D", 20260908), validation_ids(list(reversed(names)), "D", 20260908))
        self.assertEqual(len(validation_ids(names, "D", 20260908)), 2)

    def test_small_dataset_has_no_validation(self):
        self.assertEqual(validation_ids(["a", "b"], "small", 20260908), [])

    def test_hierarchical_macro_is_dataset_equal_weight(self):
        rows = [{"dataset": "large", "v": 1.0} for _ in range(10)] + [{"dataset": "small", "v": 3.0}]
        result = hierarchical_bootstrap(rows, "v", repeats=100, seed=1)
        self.assertAlmostEqual(result["estimate"], 2.0)


if __name__ == "__main__":
    unittest.main()

