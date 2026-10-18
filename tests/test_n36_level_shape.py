"""Artificial errors only: no battery data, network, inference or optimizer."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_n36_level_shape as audit


def toy(errors, positions=None):
    prediction = np.zeros(5000, dtype=np.float64)
    target = np.zeros_like(prediction)
    mask = np.zeros_like(prediction, dtype=bool)
    if positions is None:
        positions = list(range(100, 100 + len(errors)))
    prediction[positions] = np.asarray(errors) / 0.2
    mask[positions] = True
    return prediction, target, mask


def meta(arm, seed=42, bid="TOY_A", domain="TOY_DOMAIN"):
    return {"phase": "inner", "task": "TOY_TASK", "outer_fold": "TOY_OUTER", "inner_holdout": domain,
            "evaluated_domain": domain, "arm": arm, "seed": seed, "battery_id": bid}


def rows_for(errors, arm, seed=42, bid="TOY_A"):
    return [{**meta(arm, seed, bid), **r} for r in audit.decompose_one(*toy(errors))]


class LevelShapeTests(unittest.TestCase):
    def test_01_pure_translation(self):
        full = audit.decompose_one(*toy([0.1, 0.1, 0.1]))[0]
        self.assertAlmostEqual(full["signed_bias"], 0.1)
        self.assertAlmostEqual(full["abs_bias"], 0.1)
        self.assertAlmostEqual(full["level_mse"], 0.01)
        self.assertAlmostEqual(full["shape_mse"], 0)
        self.assertAlmostEqual(full["oracle_debiased_mape_percent"], 0)
        self.assertAlmostEqual(full["mse"], full["level_mse"] + full["shape_mse"])

    def test_02_pure_shape(self):
        full = audit.decompose_one(*toy([-0.1, 0.1]))[0]
        self.assertAlmostEqual(full["signed_bias"], 0)
        self.assertAlmostEqual(full["level_mse"], 0)
        self.assertAlmostEqual(full["shape_mse"], 0.01)
        self.assertAlmostEqual(full["oracle_debiased_rmse"], full["rmse"])

    def test_03_window_uses_full_bias_and_retains_cross_term(self):
        rows = audit.decompose_one(*toy([-0.1, 0.3], [100, 600]))
        full = rows[0]
        window = next(r for r in rows if r["slice"] == "window_100_150")
        self.assertAlmostEqual(full["signed_bias"], 0.1)
        self.assertAlmostEqual(window["signed_bias"], 0.1)
        self.assertAlmostEqual(window["local_mean_error"], -0.1)
        self.assertAlmostEqual(window["shape_mse"], 0.04)
        self.assertAlmostEqual(window["cross_mse"], -0.04)
        self.assertAlmostEqual(window["mse"], 0.01)
        self.assertAlmostEqual(window["mse"], window["level_mse"] + window["shape_mse"] + window["cross_mse"])
        self.assertGreater(window["oracle_debiased_rmse"], window["rmse"])

    def test_04_oracle_mean_shift_is_not_mae_or_mape_optimum(self):
        full = audit.decompose_one(*toy([0, 0, 0.3]))[0]
        self.assertLess(full["oracle_debiased_rmse"], full["rmse"])
        self.assertGreater(full["oracle_debiased_mae"], full["mae"])
        self.assertGreater(full["oracle_debiased_mape_percent"], full["mape_percent"])

    def test_05_missing_nan_and_nonfinite_support(self):
        p, y, mask = toy([0.1])
        p[20], y[20] = np.nan, np.nan
        self.assertEqual(audit.decompose_one(p, y, mask)[0]["valid_points"], 1)
        y[100] = np.nan
        with self.assertRaisesRegex(RuntimeError, "SUPPORTED_LABEL"):
            audit.decompose_one(p, y, mask)
        p, y, mask = toy([0.1])
        p[100] = np.nan
        with self.assertRaisesRegex(RuntimeError, "SUPPORTED_PREDICTION"):
            audit.decompose_one(p, y, mask)
        mask[:] = False
        rows = audit.decompose_one(p, y, mask)
        self.assertTrue(all(r["valid_points"] == 0 and np.isnan(r["mse"]) for r in rows))

    def test_06_tau_is_99_plus_tau_and_prefix_excluded(self):
        p, y, mask = toy([0.1, 0.3], [149, 150])
        row = next(r for r in audit.decompose_one(p, y, mask) if r["slice"] == "tau50")
        self.assertAlmostEqual(row["local_mean_error"], 0.1)
        self.assertEqual(row["valid_points"], 1)
        mask[99] = True
        with self.assertRaisesRegex(RuntimeError, "HISTORY_INCLUDED"):
            audit.decompose_one(p, y, mask)

    def test_07_negative_shape_contribution_is_not_clipped(self):
        rows = []
        for arm in audit.ARMS:
            rows.extend(rows_for([-0.1, 0.1] if arm == "R3" else [0.2, 0.2], arm))
        pair = next(r for r in audit.paired_rows(rows) if r["slice"] == "full_future" and r["candidate"] == "R3" and r["control"] == "R2")
        self.assertAlmostEqual(pair["gain_level_mse"], 0.04)
        self.assertAlmostEqual(pair["gain_shape_mse"], -0.01)
        self.assertAlmostEqual(pair["gain_mse"], 0.03)
        self.assertEqual(pair["negative_shape_contribution"], 1)
        self.assertEqual(pair["level_shape_offset"], 1)

    def test_08_negative_level_contribution_is_not_clipped(self):
        rows = []
        for arm in audit.ARMS:
            rows.extend(rows_for([0.2, 0.2] if arm == "R3" else [-0.1, 0.1], arm))
        pair = next(r for r in audit.paired_rows(rows) if r["slice"] == "full_future" and r["candidate"] == "R3" and r["control"] == "R2")
        self.assertAlmostEqual(pair["gain_level_mse"], -0.04)
        self.assertAlmostEqual(pair["gain_shape_mse"], 0.01)
        self.assertAlmostEqual(pair["gain_mse"], -0.03)
        self.assertEqual(pair["negative_level_contribution"], 1)
        self.assertEqual(pair["level_shape_offset"], 1)

    def test_09_opposite_seed_bias_does_not_erase_level_mse(self):
        rows = []
        for arm in audit.ARMS:
            for seed, direction in ((42, 1), (3407, -1)):
                rows.extend(rows_for([direction * (0.1 if arm == "R3" else 0.2)] * 2, arm, seed))
        averaged = audit.mean_seed(rows)
        r2 = next(r for r in averaged if r["arm"] == "R2" and r["slice"] == "full_future")
        self.assertAlmostEqual(r2["signed_bias"], 0)
        self.assertAlmostEqual(r2["abs_bias"], 0.2)
        self.assertAlmostEqual(r2["level_mse"], 0.04)
        summary = audit.summarize([r2], ("arm",))[0]
        self.assertAlmostEqual(summary["rms_bias"], 0.2)
        pairs = audit.mean_seed(audit.paired_rows(rows), paired=True)
        pair = next(r for r in pairs if r["slice"] == "full_future" and r["candidate"] == "R3" and r["control"] == "R2")
        self.assertAlmostEqual(pair["gain_level_mse"], 0.03)

    def test_10_cross_seed_win_fraction_is_battery_unit(self):
        rows = []
        errors = {(42, "TOY_A"): (0.2, 0.1), (3407, "TOY_A"): (0.1, 0.3),
                  (42, "TOY_B"): (0.1, 0.2), (3407, "TOY_B"): (0.3, 0.1)}
        for (seed, bid), (control, candidate) in errors.items():
            for arm in audit.ARMS:
                rows.extend(rows_for([candidate if arm == "R3" else control] * 2, arm, seed, bid))
        pairs = audit.mean_seed(audit.paired_rows(rows), paired=True)
        wins = audit.win_fractions(pairs)
        selected = next(r for r in wins if r["slice"] == "full_future" and r["candidate"] == "R3" and r["control"] == "R2" and
                        r["metric"] == "mse" and r["task"] == "TOY_TASK")
        self.assertEqual(selected["paired_battery_units"], 2)
        self.assertEqual(selected["improved_batteries"], 1)
        self.assertEqual(selected["improved_fraction"], 0.5)

    def test_11_complete_artificial_receipts_and_outputs(self):
        parent = ROOT / ".cache/n36_mechanism_attribution/test_tmp"
        parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(parent.resolve().is_relative_to(ROOT.resolve()))
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            root = Path(temp)
            self.assertTrue(root.resolve().is_relative_to(parent.resolve()))
            sourcefile = root / "FROZEN_TOY_CODE.py"
            sourcefile.write_text("# frozen toy only\n", encoding="utf-8")
            method = root / "METHOD.md"
            method.write_text("Artificial pipeline test, not scientific results.\n", encoding="utf-8")
            units = [{"arm": arm, "seed": seed, "task": {"outer_fold": outer, "inner_holdout": inner},
                      "unit_id": f"{outer}_{inner}_{arm}_{seed}"} for outer, inner in audit.TASKS for arm in audit.ARMS for seed in audit.SEEDS]
            lock_path = root / "LOCK.json"
            audit.jwrite(lock_path, {"status": "FROZEN_READY_RETROSPECTIVE", "scope": "RETROSPECTIVE_EXISTING_L_ONLY", "units": units,
                                    "source_code_sha256": {sourcefile.name: audit.sha(sourcefile)}})
            lock_sha = audit.sha(lock_path)
            public = root / "results/n36_mechanism_attribution"
            source_hashes = {}
            for unit in units:
                task = unit["task"]
                suffix = Path(unit["arm"]) / f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}" / f"seed{unit['seed']}"
                common = {"status": "COMPLETE", "unit_id": unit["unit_id"], "lock_sha256": lock_sha,
                          "selected_state_hash": "TOY_STATE", "independent_replay": {"passed": True}}
                source_sha = None
                for phase, receipt_name in (("source_validation", "source"), ("inner", "inner")):
                    e = 0.01 * (4 - audit.ARMS.index(unit["arm"]))
                    p, y, mask = toy([e, -e], [100, 149])
                    domain = task["inner_holdout"] if phase == "inner" else "TOY_SOURCE"
                    artifact = root / ".cache/n36_mechanism_attribution" / suffix / phase / "predictions_labels_masks.npz"
                    artifact.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(artifact, prediction=p[None], target=y[None], mask=mask[None],
                                        battery_id=np.asarray(["TOY_PRIVATE_BATTERY"]), dataset=np.asarray([domain]))
                    raw = audit.decompose_one(p, y, mask)[0]
                    receipt = {**common, phase: {"by_domain": {domain: {"battery_count": 1, "dataset_macro_mape_percent": raw["mape_percent"],
                                                                                  "mae": raw["mae"], "rmse": raw["rmse"]}}},
                               "private_artifact_sha256": {f"{phase}/predictions_labels_masks.npz": audit.sha(artifact)}}
                    if phase == "inner":
                        receipt["source_receipt_sha256"] = source_sha
                    path = public / suffix / f"{receipt_name}_receipt.json"
                    audit.jwrite(path, receipt)
                    if phase == "source_validation":
                        source_sha = audit.sha(path)
                        source_hashes[unit["unit_id"]] = source_sha
            audit.jwrite(public / "SOURCE_COMPLETION_BARRIER.json", {"status": "ALL_32_SOURCE_SELECTIONS_COMPLETE", "lock_sha256": lock_sha,
                         "source_units_complete": 32, "source_receipt_sha256": source_hashes})
            audit.jwrite(public / "RECOMPUTATION.json", {"status": "PASS_COMPLETE_32_RETROSPECTIVE", "lock_sha256": lock_sha,
                         "counts": {"formal_complete": 32, "inner_assessments_complete": 32}})
            result = audit.analyze(root, lock_path, method)
            self.assertEqual(result["source_units"], 32)
            self.assertEqual(result["new_optimizer_updates"], 0)
            self.assertEqual(result["new_inference_calls"], 0)
            self.assertLess(result["full_mse_identity_max_abs_error"], 1e-12)
            for file in (public / "level_shape").glob("*"):
                self.assertNotIn("TOY_PRIVATE_BATTERY", file.read_text(encoding="utf-8"))
                self.assertNotIn(str(root), file.read_text(encoding="utf-8"))
            self.assertEqual(result["identity"], audit.analyze(root, lock_path, method)["identity"])
            private_table = root / ".cache/n36_mechanism_attribution/level_shape/BATTERY_LEVEL_SHAPE.csv"
            original_bytes = private_table.read_bytes()
            private_table.write_bytes(original_bytes + b"CHANGED")
            with self.assertRaisesRegex(RuntimeError, "PRIVATE_ANALYSIS_OUTPUT_CHANGED"):
                audit.analyze(root, lock_path, method)
            private_table.write_bytes(original_bytes)
            target = next((root / ".cache/n36_mechanism_attribution").glob("R0/*/seed42/inner/predictions_labels_masks.npz"))
            target.write_bytes(target.read_bytes() + b"CHANGED")
            with self.assertRaisesRegex(RuntimeError, "ARTIFACT_CHANGED"):
                audit.verify_inputs(root, lock_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
