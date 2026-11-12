"""Check schema adaptation with the unchanged real metric verifier."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import run_visualization_extension as extension


SCORING_ROOT = None


class SchemaChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = extension.load_upstream(SCORING_ROOT)

    def setUp(self):
        parent = Path(__file__).resolve().parent / "_test_tmp"
        parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="schema_", dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "receipt.json"
        self.rows, scores = [], {}
        for window in self.module.WINDOWS:
            rows = [dict(window=window, points=index + 2, MAPE=3.0 + index,
                         MAE=0.03 + 0.01 * index, RMSE=0.05 + 0.01 * index)
                    for index in range(2)]
            self.rows.extend(rows)
            scores[window] = dict(cells=2, points=5, MAPE=3.5, MAE=0.035, RMSE=0.055)
        self.receipt = dict(status="COMPLETE", unit=dict(arm="Mamba3-Direct"),
                            lock_sha256=extension.LOCK_SHA, target_used_for_selection=False,
                            outputs=dict(target=dict(scaler_sha256="frozen", metrics=scores)))
        self.unit = dict(receipt_path=str(self.path), output_role="target",
                         receipt_risk_schema="direct_native_metrics_v1")
        self.data = dict(scaler_sha256="frozen")
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.receipt), encoding="utf-8")

    def verify(self):
        with extension.direct_receipt_schema(self.module):
            return self.module.verify_receipt_risks(self.unit, self.rows, self.data)

    def test_direct_mapping_keeps_raw_receipt_and_restores_functions(self):
        before = self.path.read_bytes()
        verifier, reader = self.module.verify_receipt_risks, self.module.read_json
        self.assertLessEqual(self.verify(), 1e-15)
        self.assertEqual(before, self.path.read_bytes())
        self.assertIs(self.module.verify_receipt_risks, verifier)
        self.assertIs(self.module.read_json, reader)

    def test_legacy_scoring_field_unchanged(self):
        self.unit.pop("receipt_risk_schema")
        output = self.receipt["outputs"]["target"]
        output["scoring"] = output.pop("metrics")
        self.write()
        self.assertLessEqual(self.verify(), 1e-15)

    def test_metric_error_still_rejected_and_reader_restored(self):
        self.receipt["outputs"]["target"]["metrics"]["full"]["MAE"] += 0.1
        self.write()
        reader = self.module.read_json
        with self.assertRaisesRegex(RuntimeError, "INDEPENDENT_NATIVE_RISK_REPLAY_FAILED"):
            self.verify()
        self.assertIs(self.module.read_json, reader)

    def test_point_support_still_rejected(self):
        self.receipt["outputs"]["target"]["metrics"]["full"]["points"] += 1
        self.write()
        with self.assertRaisesRegex(RuntimeError, "CERTIFIED_WINDOW_POINT_SUPPORT_CHANGED"):
            self.verify()

    def test_scaler_still_rejected(self):
        self.data["scaler_sha256"] = "different"
        with self.assertRaisesRegex(RuntimeError, "RECEIPT_SCALER_IDENTITY_CHANGED"):
            self.verify()

    def test_other_arm_is_not_mapped(self):
        self.receipt["unit"]["arm"] = "Other"
        self.write()
        with self.assertRaisesRegex(ValueError, "ONLY_FROZEN_DIRECT_NATIVE_METRICS"):
            self.verify()

    def test_conflicting_score_fields_rejected(self):
        output = self.receipt["outputs"]["target"]
        output["scoring"] = deepcopy(output["metrics"])
        output["scoring"]["full"]["cells"] = 1
        self.write()
        with self.assertRaisesRegex(ValueError, "DIRECT_NATIVE_METRICS_MISSING_OR_CONFLICTING"):
            self.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--scoring-root", type=Path, required=True)
    arguments, remaining = parser.parse_known_args()
    SCORING_ROOT = arguments.scoring_root
    unittest.main(argv=[__file__] + remaining)
