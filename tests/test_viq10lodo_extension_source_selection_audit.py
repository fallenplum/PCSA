"""Synthetic source-decision replay checks. No arrays, model or optimizer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.viq10lodo_extension import source_selection_audit as audit


def config(*, patience=2, least_epochs=0, train_epochs=5):
    return dict(patience=patience, least_epochs=least_epochs, train_epochs=train_epochs,
                checkpoint_tie_tolerance=1e-12, initial_state_eligible_for_selection=False)


def metric_row(epoch, update, score):
    return dict(epoch=epoch, update=update, source_validation={"full": {"point_MAPE": score}})


class SelectionReplayTest(unittest.TestCase):
    def test_transient_zero_candidate_preserves_final_selection_and_stop(self):
        history = [metric_row(1, 0, 100.), metric_row(2, 1, 20.), metric_row(3, 2, 10.),
                   metric_row(4, 3, 11.), metric_row(5, 4, 12.)]
        original = audit.replay_selection(history, config())
        corrected = audit.replay_selection(history, config(), exclude_update0=True)
        self.assertTrue(original["trace"][0]["selected"])
        self.assertFalse(corrected["trace"][0]["selected"])
        self.assertEqual({key: original[key] for key in audit.FINAL_FIELDS},
                         {key: corrected[key] for key in audit.FINAL_FIELDS})
        self.assertEqual(original["trace"][1:], corrected["trace"][1:])
        self.assertEqual((corrected["selected_epoch"], corrected["selected_update"], corrected["stop_epoch"]), (3, 2, 5))

    def test_substantive_counterexample_changes_selection_and_stop(self):
        history = [metric_row(1, 0, .1), metric_row(2, 1, .3), metric_row(3, 2, .4)]
        original = audit.replay_selection(history, config())
        corrected = audit.replay_selection(history, config(), exclude_update0=True)
        self.assertEqual(original["selected_update"], 0)
        self.assertEqual(original["stop_epoch"], 3)
        self.assertEqual(corrected["selected_update"], 1)
        self.assertIsNone(corrected["stop_epoch"])

    def test_least_five_and_original_tie_tolerance(self):
        history = [metric_row(epoch, epoch, 1. if epoch == 1 else 1. - 5e-13)
                   for epoch in range(1, 6)]
        result = audit.replay_selection(history, config(least_epochs=5))
        self.assertEqual(result["selected_epoch"], 1)
        self.assertEqual(result["stop_epoch"], 5)
        self.assertEqual(result["stop_reason"], "PATIENCE")

    def _fixture(self, root, complete):
        settings = config(train_epochs=3)
        units = [dict(name="synthetic_" + str(index), arm=audit.NATIVE_ARMS[index % 3],
                      fold="synthetic", seed=index, action="new_train", reuse=False)
                 for index in range(60)]
        spec_path = root / "configs" / audit.BASE_STAGE / "SPEC.json"
        spec_path.parent.mkdir(parents=True)
        spec_path.write_text(json.dumps(dict(units=units, configurations={arm: settings for arm in audit.NATIVE_ARMS})))
        source = root / "scripts" / "viq10lodo" / "train_native.py"
        source.parent.mkdir(parents=True)
        source.write_text("synthetic source identity fixture")
        if not complete:
            return
        history = [metric_row(1, 0, 10.), metric_row(2, 1, 1.), metric_row(3, 2, 2.)]
        traced = audit.replay_selection(history, settings)
        for actual, expected in zip(history, traced["trace"]):
            actual.update({key: expected[key] for key in ("selected", "best_epoch", "stale")})
        history_bytes = json.dumps(history).encode()
        for unit in units:
            history_path = root / ".cache" / audit.BASE_STAGE / "fits" / unit["name"] / "history.json"
            history_path.parent.mkdir(parents=True)
            history_path.write_bytes(history_bytes)
            receipt = dict(status="COMPLETE", unit=unit, configuration=settings,
                           selected_epoch=2, selected_update=1, epochs_completed=3, stop_reason="EPOCH_CAP",
                           source_validation={"full": {"point_MAPE": 1.}},
                           history_sha256=hashlib.sha256(history_bytes).hexdigest())
            receipt_path = root / "results" / audit.BASE_STAGE / "fits" / (unit["name"] + ".json")
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt))

    def test_partial_run_writes_product_and_strict_run_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fixture(root, complete=False)
            with patch.object(audit, "ROOT", root):
                result = audit.run()
                self.assertFalse(result["complete"])
                self.assertEqual(len(result["summary"]["missing_history_units"]), 60)
                with self.assertRaisesRegex(RuntimeError, "ALL_60"):
                    audit.run(require_complete=True)
            output = root / "results" / audit.EXTENSION_STAGE / "OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json"
            self.assertTrue(output.exists())
            self.assertTrue(json.loads(output.read_text())["output_is_mutable_run_product"])

    def test_complete_run_retains_candidate_deviation_and_verifies_sixty(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._fixture(root, complete=True)
            with patch.object(audit, "ROOT", root):
                result = audit.run(require_complete=True)
            self.assertTrue(result["complete"])
            self.assertTrue(result["candidate_identity_implementation_deviation"])
            self.assertEqual(result["summary"]["selected_update0_epoch_rows"], 60)
            self.assertEqual(result["summary"]["exact_final_selection_and_earlystop_equivalence"], 60)
            self.assertEqual(result["summary"]["review_required_units"], [])


if __name__ == "__main__":
    unittest.main()
