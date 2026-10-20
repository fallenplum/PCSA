"""Artificial products + mocked fit_job only; no real fits/optimizer updates."""
from __future__ import annotations

from collections import Counter
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_kim_operation_source_baselines as runner

ACTUAL_SHARED_FITS = 0
ACTUAL_OPTIMIZER_UPDATES = 0
MOCK_FIT_CALLS = 0
MOCK_FAILED_CALLS = 0


def products(root: Path):
    cases = []
    mapping = {letter: index for index, letter in enumerate("LMFH")}
    for gi, letters in enumerate(itertools.permutations("LMFH")):
        order = "".join(letters)
        for rep in range(1, 4):
            uid = f"K{len(cases)+1:03d}"
            d = root / "cases" / uid
            d.mkdir(parents=True)
            plan = np.array([[mapping[x] for x in order for _ in range(6)]], np.int64)
            q = (3.2 - np.arange(5)[None, :] * .01 - gi * .0001).astype(np.float64)
            di = np.arange(10, dtype=np.float64)[None, :] + rep
            ip, tp = d / "INPUTS.npz", d / "TARGETS.npz"
            np.savez_compressed(ip, q_history=q, q_mask=np.ones((1, 5), bool),
                                di=di, di_mask=np.ones((1, 10), bool),
                                past_plan=plan[:, :4], future_plan=plan[:, 4:])
            future = q[:, -1:] - .005 * np.arange(1, 21)[None, :]
            np.savez_compressed(tp, capacity_Ah=future, mask=np.ones((1, 20), bool))
            cases.append(dict(uid=uid, group=f"G{gi:02d}", order=order, rep=rep,
                              first_category=order[0], prefix_input_path=str(ip.relative_to(root)),
                              target_path=str(tp.relative_to(root)), input_sha256=runner.sha(ip),
                              target_sha256=runner.sha(tp)))
    runner.new_json(root / "CASES.json", cases)
    runner.new_json(root / "PRODUCTS_COMPLETION.json", dict(status="PASS", source_cells=72,
                    source_groups=24, cases_sha256=runner.sha(root / "CASES.json"), source_scope_sha256="a" * 64))
    return cases


def mock_fit(**kw):
    global MOCK_FIT_CALLS
    MOCK_FIT_CALLS += 1
    d = Path(kw["directory"])
    d.mkdir(parents=True, exist_ok=False)
    n = kw["predict_inputs"].n_cells
    prediction = kw["predict_inputs"].q_history[:, -1:] - .005 * np.arange(1, 21)[None, :]
    family = kw["family"]
    candidate = kw["candidate"]
    if family == "RIDGE":
        prediction = prediction + {0.01: .03, 1.0: .01, 100.0: .02}[float(candidate)]
    elif family == "ET":
        prediction = prediction + {3: .03, 10: .01}[int(candidate)]
    if "validation_inputs" in kw:
        best_epoch = 3 if d.name.endswith("0") else 4
        history = [{"epoch": best_epoch, "source_validation_mae_Ah": .01 if best_epoch == 3 else .02}]
    else:
        best_epoch = kw.get("fixed_epochs")
        history = {"optimizer_updates": 0, "fit_calls": 0, "mock_only": True}
    runner.new_json(d / "HISTORY.json", history)
    runner.new_json(d / "MODEL.mock.json", {"mock_only": True})
    np.savez_compressed(d / "PREDICTIONS.npz", prediction_Ah=prediction)
    result = dict(shared_predictor_fit_attempts=1, completed_shared_predictor_fits=1,
                  scaler_fits=1, exact_checkpoint_replay=True, maximum_replay_difference=0.,
                  optimizer_updates=0, completed_epochs=0, best_epoch=best_epoch,
                  parameter_count=None, initial_state_sha256=None, mock_only=True)
    if family in ("MLP", "GRU"):
        model = runner.core.build_model(family, kw["seed"])
        result.update(parameter_count=runner.core.parameter_count(model),
                      initial_state_sha256=runner.core.state_dict_sha256(model))
    runner.new_json(d / "FIT_DONE.json", result)
    return result, prediction


class RunnerTests(unittest.TestCase):
    def setUp(self):
        fixture_root = runner.REPO / ".cache/autonomous_research_20261020/synthetic_kim_runner_tests"
        fixture_root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=fixture_root)
        if not Path(self.tmp.name).resolve().is_relative_to(fixture_root.resolve()):
            raise AssertionError("SYNTHETIC_TEMP_PATH_ESCAPES_WORKSPACE")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.products = self.base / "products"
        self.private = self.base / "private"
        self.public = self.base / "public"

    def prepare(self):
        self.cases = products(self.products)
        result = runner.prepare(self.products, self.private, self.public)
        self.lock_sha = runner.sha(self.public / "EXECUTION_LOCK.json")
        return result

    def unit(self, unit_id):
        return runner.run_unit(unit_id, self.private, self.public, published_lock_sha256=self.lock_sha)

    def test_registered_budget_and_full_metadata_splits(self):
        units = runner.make_units()
        self.assertEqual(len(units), 36)
        self.assertEqual(sum(u["expected_fits"] for u in units), 144)
        self.assertEqual(Counter(u["family"] for u in units), {"RIDGE": 6, "ET": 6, "MLP": 12, "GRU": 12})
        cases = products(self.products)
        outer, inner = runner.split_groups(runner.checked_cases(cases))
        self.assertEqual(Counter(outer.values()), {0: 8, 1: 8, 2: 8})
        for fold, mapping in inner.items():
            self.assertEqual(Counter(mapping.values()), {0: 8, 1: 8})
            self.assertTrue(all(outer[g] != int(fold) for g in mapping))
        # Group assignments depend on complete registered orders, not row order or labels.
        self.assertEqual((outer, inner), runner.split_groups(list(reversed(cases))))

    def test_prepare_never_decodes_targets_or_fits(self):
        self.cases = products(self.products)
        load = np.load
        opened = []
        def guard(path, *a, **kw):
            opened.append(Path(path).name)
            if Path(path).name == "TARGETS.npz":
                raise AssertionError("PREPARE_TARGET_DECODE")
            return load(path, *a, **kw)
        with patch.object(runner.np, "load", side_effect=guard), patch.object(runner.training, "fit_job") as fit:
            receipt = runner.prepare(self.products, self.private, self.public)
        fit.assert_not_called()
        self.assertEqual(opened, ["INPUTS.npz"] * 72)
        self.assertEqual(receipt["target_decodes_during_prepare"], 0)
        self.assertEqual(receipt["shared_fit_budget"], 144)
        self.assertEqual(receipt["real_debug_optimizer_updates"], 0)
        self.assertEqual(receipt["execution_environment"]["registered_training_cpu_threads"], 1)
        for key in ("python", "torch", "numpy", "sklearn"):
            self.assertTrue(receipt["execution_environment"][key])
        public_text = json.dumps(receipt)
        self.assertNotIn(str(self.base), public_text)
        self.assertNotIn("K001", public_text)

    def test_held_target_guard_precedes_np_load(self):
        cases = products(self.products)
        with patch.object(runner.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "REFUSED_BEFORE_OPEN"):
                runner.load_targets([cases[0]], self.products, allowed_ids={cases[1]["uid"]})
        load.assert_not_called()

    def test_ridge_seven_jobs_no_held_target_decodes_skip_and_replay_drift(self):
        self.prepare()
        lock = runner.read_json(self.private / "LOCK.json")
        fitting_ids = {c["uid"] for c in lock["cases"] if c["fold"] != 0}
        opened = []
        load = np.load
        def guard(path, *a, **kw):
            path = Path(path)
            if path.name == "TARGETS.npz":
                self.assertIn(path.parent.name, fitting_ids)
                opened.append(path.parent.name)
            return load(path, *a, **kw)
        with patch.object(runner.training, "fit_job", side_effect=mock_fit) as fit, patch.object(runner.np, "load", side_effect=guard):
            receipt = self.unit("U001")
        self.assertEqual(fit.call_count, 7)
        self.assertEqual(set(opened), fitting_ids)
        self.assertEqual(len(opened), 48)
        self.assertEqual(receipt["selected_candidate"], 1.0)
        self.assertEqual(receipt["completed_shared_fits"], 7)
        self.assertEqual(receipt["heldout_target_decodes"], 0)
        for call in fit.call_args_list:
            self.assertTrue(set(call.kwargs["train_ids"]).issubset(fitting_ids))
            self.assertEqual(len(set(call.kwargs["train_ids"])), len(call.kwargs["train_ids"]))
        with patch.object(runner.training, "fit_job") as fit:
            result = self.unit("U001")
        fit.assert_not_called()
        self.assertEqual(result["new_fit_attempts"], 0)
        path = self.private / "units/U001/fits/FINAL/MODEL.mock.json"
        path.write_text("tampered", encoding="utf-8")
        with patch.object(runner.training, "fit_job") as fit:
            with self.assertRaisesRegex(ValueError, "ARTIFACT_DRIFT"):
                self.unit("U001")
        fit.assert_not_called()

    def test_nn_two_inner_and_one_fixed_epoch_final(self):
        self.prepare()
        with patch.object(runner.training, "fit_job", side_effect=mock_fit) as fit:
            receipt = self.unit("U005")
        self.assertEqual(fit.call_count, 3)
        calls = fit.call_args_list
        self.assertIn("validation_target", calls[0].kwargs)
        self.assertIn("validation_target", calls[1].kwargs)
        self.assertNotIn("validation_target", calls[2].kwargs)
        self.assertEqual(calls[2].kwargs["fixed_epochs"], 4)
        self.assertEqual(receipt["selected_epochs"], 4)
        self.assertAlmostEqual(receipt["selected_source_validation_mae_Ah"], .015)

    def test_failure_claim_prevents_retry_and_public_error_is_sanitized(self):
        self.prepare()
        def failure(**kw):
            global MOCK_FAILED_CALLS
            MOCK_FAILED_CALLS += 1
            raise RuntimeError("PRIVATE_TEST_DETAIL")
        with patch.object(runner.training, "fit_job", side_effect=failure) as fit:
            with self.assertRaises(RuntimeError):
                self.unit("U002")
            with self.assertRaises(FileExistsError):
                self.unit("U002")
        self.assertEqual(fit.call_count, 1)
        failure = runner.read_json(self.private / "units/U002/FAILURE.json")
        self.assertEqual(failure["error"], "PRIVATE_TEST_DETAIL")
        text = (self.public / "failures/U002.json").read_text(encoding="utf-8")
        self.assertNotIn("PRIVATE_TEST_DETAIL", text)
        self.assertNotIn(str(self.base), text)

    def test_changed_source_product_halts_before_fit(self):
        self.prepare()
        p = self.products / self.cases[0]["prefix_input_path"]
        p.write_bytes(b"changed")
        with patch.object(runner.training, "fit_job") as fit, patch.object(runner.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "PRODUCT_SHA"):
                self.unit("U001")
        fit.assert_not_called()
        load.assert_not_called()

    def test_explicit_published_lock_hash_is_required(self):
        self.prepare()
        with patch.object(runner.training, "fit_job") as fit, patch.object(runner.np, "load") as load:
            with self.assertRaisesRegex(ValueError, "PUBLISHED_EXECUTION_LOCK"):
                runner.run_unit("U001", self.private, self.public, published_lock_sha256="0" * 64)
        fit.assert_not_called()
        load.assert_not_called()

    def test_no_barrier_before_all_thirty_six_units(self):
        self.prepare()
        with patch.object(runner.np, "load") as load:
            with self.assertRaises(FileNotFoundError):
                runner.verify_complete(self.private, self.public)
        load.assert_not_called()
        self.assertFalse((self.public / "PREDICTION_FREEZE.json").exists())

    def test_duplicate_case_and_path_escape_rejected(self):
        cases = products(self.products)
        broken = [dict(c) for c in cases]
        broken[1]["uid"] = broken[0]["uid"]
        with self.assertRaisesRegex(ValueError, "DUPLICATE_CASE"):
            runner.checked_cases(broken)
        for relative in ("../outside.npz", str(self.base / "absolute.npz")):
            with self.assertRaisesRegex(ValueError, "SAFE_RELATIVE"):
                runner.safe_product_path(self.products, relative)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    print(f"ACTUAL_SHARED_FITS={ACTUAL_SHARED_FITS}; ACTUAL_OPTIMIZER_UPDATES={ACTUAL_OPTIMIZER_UPDATES}; MOCK_COMPLETED_CALLS={MOCK_FIT_CALLS}; MOCK_FAILED_CALLS={MOCK_FAILED_CALLS}")
    sys.exit(0 if result.result.wasSuccessful() else 1)
