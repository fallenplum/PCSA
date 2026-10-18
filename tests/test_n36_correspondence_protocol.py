"""Preregistered donor rules use prefix conditions and real mask support."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_n36_mechanism_correspondence import donor_map, prefix_features


class DonorProtocolTests(unittest.TestCase):
    def test_requires_donor_support_and_preserves_undiagnosable_case(self):
        masks = np.zeros((3, 100), dtype=bool)
        masks[:, [0, 99]] = True
        masks[2, 50] = True
        features = np.array([[.9, 0., 2], [.901, 0., 2], [.8, 0., 3]])
        donors, _ = donor_map(features, masks, ["TOY_A", "TOY_B", "TOY_C"],
                              np.zeros(3), np.ones(3))
        self.assertEqual(donors.tolist(), [1, 0, -1])

    def test_future_length_is_rejected_and_slope_uses_valid_prefix(self):
        x = np.linspace(1., .5, 100)[None]
        mask = np.ones((1, 100), dtype=bool)
        result = prefix_features(x, mask)
        self.assertAlmostEqual(result[0, 0], .9)
        self.assertAlmostEqual(result[0, 1], -.1 / 99)
        self.assertEqual(result[0, 2], 100)
        with self.assertRaises(ValueError):
            prefix_features(np.zeros((1, 5000)), np.ones((1, 5000), dtype=bool))


if __name__ == "__main__":
    unittest.main()
