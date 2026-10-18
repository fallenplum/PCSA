"""Safety regression checks for the blocked, synthetic-only audit delivery."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "n36_mechanism_preflight", ROOT / "scripts/audit_n36_mechanism_preflight.py")
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class PreflightGuardTests(unittest.TestCase):
    def test_blocked_missing_or_forged_receipt_cannot_authorize_training(self):
        for receipt in ({}, {"training_eligible": False}, {"training_eligible": True}):
            with self.subTest(receipt=receipt), self.assertRaises(RuntimeError):
                AUDIT.require_training_eligibility(receipt)

    def test_changed_external_processor_is_rejected_before_execution(self):
        # A real source path with the wrong identity is enough; nothing is
        # executed and no synthetic/report output is written by audit().
        with self.assertRaisesRegex(RuntimeError, "UPSTREAM_SOURCE_HASH_MISMATCH"):
            AUDIT.audit(Path(__file__))

    def test_synthetic_upstream_and_terminal_boundaries_are_distinct(self):
        upstream = ROOT.parent / "third_party/BatteryMFormer/process_scripts/preprocess_Tongji.py"
        if not upstream.exists():
            self.skipTest("Hash-bound external source must be supplied locally")
        result = AUDIT.audit(upstream)
        self.assertEqual(result["training_status"], AUDIT.STATUS)
        self.assertEqual(result["upstream_perturbation"]["processed_prefix_changed_indices_0based"],
                         [95, 96, 97, 98, 99])
        self.assertEqual(result["cached_target_suffix_control"]["terminal_interface_invariance"], "PASS")
        self.assertTrue(result["training_guard_failed_closed"])
        self.assertEqual(result["environment"]["optimizer_updates"], 0)
        self.assertEqual(result["scope"]["models_built"], 0)


if __name__ == "__main__":
    unittest.main()
