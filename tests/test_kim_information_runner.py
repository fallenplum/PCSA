"""Artificial products/mock fit only; no real data, sklearn fit or optimization.

The old nine HO units are metadata stand-ins. verified_reuse is patched and
does not open the real OLD_PRIVATE, models, scalers or prediction arrays.
The new execution identity is stable mock metadata so concurrent implementation
does not turn a failure/claim test into an unrelated source-identity failure.
Actual identity generation and real old-checkpoint lineage need separate review.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_kim_information_controls as runner
import test_kim_operation_source_runner as legacy_fixture


ACTUAL_SHARED_FITS = 0
ACTUAL_SKLEARN_FITS = 0
ACTUAL_OPTIMIZER_UPDATES = 0
MOCK_COMPLETED_FIT_CALLS = 0
MOCK_FAILED_FIT_CALLS = 0


def mock_fit(**kwargs):
    global MOCK_COMPLETED_FIT_CALLS
    MOCK_COMPLETED_FIT_CALLS += 1
    return legacy_fixture.mock_fit(**kwargs)


class InformationRunnerTests(unittest.TestCase):
    def setUp(self):
        fixture_root = REPO / ".cache/autonomous_research_20261020/synthetic_kim_information_runner_tests"
        fixture_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=fixture_root)
        if not Path(self.tmp.name).resolve().is_relative_to(fixture_root.resolve()):
            raise AssertionError("SYNTHETIC_TEMP_ESCAPES_WORKSPACE")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.products = self.base / "products"
        self.private, self.public = self.base / "private", self.base / "public"
        self.legacy_private = self.base / "legacy_private"
        self.legacy_public = self.base / "legacy_public"
        self.stable_identity = {"synthetic_runner_identity": "a" * 64}
        for attribute, value in (("OLD_PRIVATE", self.legacy_private),
                                 ("OLD_PUBLIC", self.legacy_public)):
            guard = patch.object(runner, attribute, value)
            guard.start()
            self.addCleanup(guard.stop)
        identity = patch.object(runner, "identity", side_effect=lambda: dict(self.stable_identity))
        identity.start()
        self.addCleanup(identity.stop)
        reuse = patch.object(runner, "verified_reuse", side_effect=self.synthetic_verified_reuse)
        reuse.start()
        self.addCleanup(reuse.stop)

    def create_legacy_metadata(self):
        # The legacy preparation performs no scaler/model fit or target decode.
        self.cases = legacy_fixture.products(self.products)
        runner.old.prepare(self.products, self.legacy_private, self.legacy_public)
        self.previous = runner.read_json(self.legacy_private / "LOCK.json")
        runner.new_json(self.legacy_public / "BASELINE_RESULTS.json", {"mock_only": True})
        runner.new_json(self.legacy_public / "PREDICTION_FREEZE.json", {"mock_only": True})
        runner.new_json(self.legacy_public / "SCORING_DONE.json", {"mock_only": True})
        runner.new_json(self.legacy_public / "FUNCTION_PREDICTION_FREEZE.json", {"mock_only": True})
        for unit in runner.reused_specs(self.previous):
            runner.new_json(self.legacy_public / "units" / f"{unit['unit']}.json",
                            {"mock_only": True, "unit_spec": unit,
                             "predictions_sha256": hashlib.sha256(unit["unit"].encode()).hexdigest()})

    def synthetic_verified_reuse(self):
        # Real role/product hash checking is retained, exclusively on fixture files.
        previous = runner.old.verified_lock(self.legacy_private, self.legacy_public)
        reused = []
        for unit in runner.reused_specs(previous):
            path = self.legacy_public / "units" / f"{unit['unit']}.json"
            receipt = runner.read_json(path)
            reused.append({"unit_spec": unit, "receipt_sha256": runner.sha(path),
                           "prediction_sha256": receipt["predictions_sha256"]})
        return previous, reused

    def prepare(self):
        self.create_legacy_metadata()
        receipt = runner.prepare(self.private, self.public)
        self.lock_sha = runner.sha(self.public / "EXECUTION_LOCK.json")
        return receipt

    def unit(self, unit_id):
        return runner.run_unit(unit_id, self.private, self.public,
                               published_lock_sha256=self.lock_sha)

    def test_registered_27_units_and_99_fits_without_ho_training(self):
        units = runner.make_units()
        self.assertEqual(len(units), 27)
        self.assertEqual(sum(unit["expected_fits"] for unit in units), 99)
        self.assertEqual(Counter(unit["family"] for unit in units), {"ET": 9, "MLP": 18})
        self.assertEqual(Counter(unit["information"] for unit in units), {"HF": 9, "HP": 9, "HC": 9})
        self.assertEqual(Counter(unit["fold"] for unit in units), {0: 9, 1: 9, 2: 9})
        self.assertTrue(all(unit["expected_fits"] == (5 if unit["family"] == "ET" else 3)
                            for unit in units))

    def test_prepare_no_target_decode_no_scaler_fit_and_same_complete_initialization(self):
        self.create_legacy_metadata()
        load = np.load
        opened = []
        def guarded_load(path, *args, **kwargs):
            opened.append(Path(path).name)
            if Path(path).name == "TARGETS.npz":
                raise AssertionError("PREPARE_FUTURE_TARGET_DECODE")
            return load(path, *args, **kwargs)
        with patch.object(runner.np, "load", side_effect=guarded_load), \
                patch.object(runner.training, "fit_job") as fit, \
                patch.object(runner.core.PrefixScaler, "fit") as scaler_fit:
            receipt = runner.prepare(self.private, self.public)
        fit.assert_not_called()
        scaler_fit.assert_not_called()
        self.assertEqual(opened, ["INPUTS.npz"] * 72)
        self.assertEqual(receipt["target_decodes_during_prepare"], 0)
        self.assertEqual(receipt["shared_fit_budget"], 99)
        self.assertEqual(receipt["inner_fit_budget"], 72)
        self.assertEqual(receipt["final_fit_budget"], 27)
        self.assertEqual(receipt["scaler_fit_budget"], 99)
        self.assertEqual(receipt["neural_training_budget"], 54)
        self.assertEqual(receipt["sklearn_fit_budget"], 45)
        self.assertEqual(len(receipt["reused_ho"]), 9)
        self.assertEqual(receipt["real_debug_optimizer_updates"], 0)
        self.assertTrue(receipt["source_development_labels_previously_exposed"])
        self.assertEqual(receipt["initializations"], {key: value for key, value in
                         self.previous["initializations"].items() if key.startswith("MLP_")})
        self.assertTrue(all(row["parameter_count"] == 53458
                            for row in receipt["initializations"].values()))
        public_text = json.dumps(receipt)
        self.assertNotIn(str(self.base), public_text)
        self.assertNotIn("K001", public_text)

    def test_prepare_refuses_changed_neural_initialization(self):
        self.create_legacy_metadata()
        with patch.object(runner.core, "state_dict_sha256", return_value="b" * 64), \
                patch.object(runner.training, "fit_job") as fit:
            with self.assertRaisesRegex(ValueError, "INITIALIZATION_NOT_IDENTICAL"):
                runner.prepare(self.private, self.public)
        fit.assert_not_called()
        self.assertFalse((self.public / "EXECUTION_LOCK.json").exists())
        self.assertTrue((self.private / "PREPARE_FAILURE.json").is_file())

    def test_held_role_guard_runs_before_target_open(self):
        cases = legacy_fixture.products(self.products)
        with patch.object(runner.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "REFUSED_BEFORE_OPEN"):
                runner.load_targets([cases[0]], self.products, allowed_ids={cases[1]["uid"]})
        load.assert_not_called()

    def test_et_five_jobs_no_held_target_decode_completed_skip_and_artifact_drift(self):
        self.prepare()
        lock = runner.read_json(self.private / "LOCK.json")
        fitting_ids = {case["uid"] for case in lock["cases"] if case["fold"] != 0}
        opened = []
        load = np.load
        def guarded_load(path, *args, **kwargs):
            path = Path(path)
            if path.name == "TARGETS.npz":
                self.assertIn(path.parent.name, fitting_ids)
                opened.append(path.parent.name)
            return load(path, *args, **kwargs)
        with patch.object(runner.training, "fit_job", side_effect=mock_fit) as fit, \
                patch.object(runner.np, "load", side_effect=guarded_load):
            receipt = self.unit("U001")
        self.assertEqual(fit.call_count, 5)
        self.assertEqual(receipt["completed_shared_fits"], 5)
        self.assertEqual(receipt["scaler_fits"], 5)
        self.assertEqual(receipt["selected_candidate"], 10)
        self.assertEqual(receipt["heldout_target_decodes"], 0)
        self.assertEqual(set(opened), fitting_ids)
        self.assertEqual(len(opened), 48)
        for call in fit.call_args_list:
            self.assertEqual(call.kwargs["information"], "HF")
            self.assertTrue(set(call.kwargs["train_ids"]).issubset(fitting_ids))
            self.assertEqual(len(set(call.kwargs["train_ids"])), len(call.kwargs["train_ids"]))
            self.assertNotIn("validation_target", call.kwargs)
        with patch.object(runner.training, "fit_job") as fit:
            skipped = self.unit("U001")
        fit.assert_not_called()
        self.assertEqual(skipped["new_fit_attempts"], 0)
        artifact = self.private / "units/U001/fits/FINAL/MODEL.mock.json"
        artifact.write_text("tampered", encoding="utf-8")
        with patch.object(runner.training, "fit_job") as fit:
            with self.assertRaisesRegex(ValueError, "ARTIFACT_DRIFT"):
                self.unit("U001")
        fit.assert_not_called()

    def test_mlp_two_inner_and_one_fixed_epoch_final(self):
        self.prepare()
        with patch.object(runner.training, "fit_job", side_effect=mock_fit) as fit:
            receipt = self.unit("U002")
        self.assertEqual(fit.call_count, 3)
        calls = fit.call_args_list
        self.assertIn("validation_target", calls[0].kwargs)
        self.assertIn("validation_target", calls[1].kwargs)
        self.assertNotIn("validation_target", calls[2].kwargs)
        self.assertEqual(calls[2].kwargs["fixed_epochs"], 4)
        self.assertEqual(receipt["selected_epochs"], 4)
        self.assertAlmostEqual(receipt["selected_source_validation_mae_Ah"], .015)
        self.assertEqual(receipt["final_model_parameter_count"], 53458)
        for call in calls:
            self.assertEqual(call.kwargs["information"], "HF")
            self.assertEqual(call.kwargs["seed"], 42)
            train_groups = set(call.kwargs["train_groups"])
            if "validation_groups" in call.kwargs:
                self.assertFalse(train_groups.intersection(call.kwargs["validation_groups"]))

    def test_failed_claim_stops_retry_and_keeps_private_error(self):
        self.prepare()
        def failing_fit(**kwargs):
            global MOCK_FAILED_FIT_CALLS
            MOCK_FAILED_FIT_CALLS += 1
            raise RuntimeError("PRIVATE_SYNTHETIC_FAILURE_DETAIL")
        with patch.object(runner.training, "fit_job", side_effect=failing_fit) as fit:
            with self.assertRaises(RuntimeError):
                self.unit("U003")
            with self.assertRaises(FileExistsError):
                self.unit("U003")
        self.assertEqual(fit.call_count, 1)
        failure = runner.read_json(self.private / "units/U003/FAILURE.json")
        self.assertEqual(failure["status"], "HALT_NO_AUTOMATIC_RETRY")
        self.assertEqual(failure["attempted_fit_jobs"], 1)
        self.assertEqual(failure["completed_fit_jobs"], 0)
        self.assertEqual(failure["error"], "PRIVATE_SYNTHETIC_FAILURE_DETAIL")
        public = (self.public / "failures/U003.json").read_text(encoding="utf-8")
        self.assertNotIn("PRIVATE_SYNTHETIC_FAILURE_DETAIL", public)
        self.assertNotIn(str(self.base), public)

    def test_product_drift_halts_before_np_load_or_fit(self):
        self.prepare()
        target = self.products / self.cases[0]["prefix_input_path"]
        target.write_bytes(b"changed_fixture_input")
        with patch.object(runner.training, "fit_job") as fit, patch.object(runner.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "PRODUCT_SHA"):
                self.unit("U001")
        fit.assert_not_called()
        load.assert_not_called()

    def test_published_lock_hash_required_before_open_or_fit(self):
        self.prepare()
        with patch.object(runner.training, "fit_job") as fit, patch.object(runner.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "PUBLISHED_EXECUTION_LOCK"):
                runner.run_unit("U001", self.private, self.public,
                                published_lock_sha256="0" * 64)
        fit.assert_not_called()
        load.assert_not_called()

    def test_changed_new_identity_and_old_reuse_receipt_halt(self):
        self.prepare()
        with patch.object(runner, "identity", return_value={"different_mock_identity": "c" * 64}), \
                patch.object(runner.training, "fit_job") as fit:
            with self.assertRaisesRegex(ValueError, "IDENTITY_DRIFT"):
                self.unit("U001")
        fit.assert_not_called()
        selected = runner.reused_specs(self.previous)[0]
        path = self.legacy_public / "units" / f"{selected['unit']}.json"
        receipt = runner.read_json(path)
        receipt["predictions_sha256"] = "f" * 64
        runner.replace_json(path, receipt)
        with patch.object(runner.training, "fit_job") as fit:
            with self.assertRaisesRegex(ValueError, "IDENTITY_DRIFT"):
                self.unit("U001")
        fit.assert_not_called()

    def test_old_scoring_and_function_freeze_metadata_drift_halts(self):
        self.prepare()
        for name in ("SCORING_DONE.json", "FUNCTION_PREDICTION_FREEZE.json"):
            path = self.legacy_public / name
            original = path.read_bytes()
            path.write_text('{"mock_only": "changed"}\n', encoding="utf-8")
            with patch.object(runner.training, "fit_job") as fit, patch.object(runner.np, "load") as load:
                with self.assertRaisesRegex(ValueError, "IDENTITY_DRIFT"):
                    self.unit("U001")
            fit.assert_not_called()
            load.assert_not_called()
            path.write_bytes(original)

    def test_no_barrier_with_missing_units_or_unregistered_unit(self):
        self.prepare()
        with patch.object(runner.np, "load") as load, patch.object(runner.training, "fit_job") as fit:
            with self.assertRaises(FileNotFoundError):
                runner.verify_complete(self.private, self.public)
            with self.assertRaisesRegex(ValueError, "UNREGISTERED_UNIT"):
                self.unit("U028")
        load.assert_not_called()
        fit.assert_not_called()
        self.assertFalse((self.public / "PREDICTION_FREEZE.json").exists())

    def test_complete_99_mock_jobs_then_hash_bound_barrier_without_score(self):
        self.prepare()
        with patch.object(runner.training, "fit_job", side_effect=mock_fit) as fit:
            receipts = [self.unit(unit["unit"]) for unit in runner.make_units()]
        self.assertEqual(fit.call_count, 99)
        self.assertEqual(sum(receipt["completed_shared_fits"] for receipt in receipts), 99)
        self.assertEqual(sum(receipt["scaler_fits"] for receipt in receipts), 99)
        with patch.object(runner.np, "load") as load, patch.object(runner.training, "fit_job") as fit:
            freeze = runner.verify_complete(self.private, self.public)
            self.assertEqual(freeze, runner.verify_complete(self.private, self.public))
        load.assert_not_called()
        fit.assert_not_called()
        self.assertEqual(freeze["completed_shared_fits"], 99)
        self.assertEqual(freeze["completed_final_units"], 27)
        self.assertEqual(freeze["reused_final_units"], 9)
        self.assertEqual(len(freeze["grid_sha256"]), 27)
        self.assertEqual(len(freeze["reused_ho"]), 9)
        self.assertEqual(freeze["heldout_target_decodes_for_scoring"], 0)
        self.assertTrue(freeze["development_labels_previously_exposed"])
        self.assertFalse((self.public / "BASELINE_RESULTS.json").exists())
        prediction = self.private / "units/U027/PREDICTIONS.npz"
        prediction.write_bytes(b"tampered_fixture_grid")
        with patch.object(runner.training, "fit_job") as fit:
            with self.assertRaisesRegex(ValueError, "ARTIFACT_DRIFT"):
                runner.verify_complete(self.private, self.public)
        fit.assert_not_called()


if __name__ == "__main__":
    result = unittest.main(exit=False)
    print(f"ACTUAL_SHARED_FITS={ACTUAL_SHARED_FITS}; ACTUAL_SKLEARN_FITS={ACTUAL_SKLEARN_FITS}; "
          f"ACTUAL_OPTIMIZER_UPDATES={ACTUAL_OPTIMIZER_UPDATES}; "
          f"MOCK_COMPLETED_FIT_CALLS={MOCK_COMPLETED_FIT_CALLS}; MOCK_FAILED_FIT_CALLS={MOCK_FAILED_FIT_CALLS}")
    sys.exit(0 if result.result.wasSuccessful() else 1)
