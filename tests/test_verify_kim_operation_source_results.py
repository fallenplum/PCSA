"""Independent verifier artificial acceptance. No production metric imports."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_kim_operation_source_results as verify


def metadata(n):
    return [dict(uid=f"synthetic{i}", group=f"g{i}", fold=i % 3, first_category="LMFH"[i % 4]) for i in range(n)]


def all_grids(target):
    grids = {}
    for f in ("RIDGE", "ET", "MLP", "GRU"):
        for info in ("H", "HDI"):
            for seed in ((42, 3407) if f in ("MLP", "GRU") else (2024,)):
                suffix = "_SEED" + str(seed) if f in ("MLP", "GRU") else ""
                error = .1 if info == "H" else .05
                if f == "GRU" and info == "HDI":
                    error = .04 if seed == 42 else .06
                if f == "MLP" and info == "H" and seed == 3407:
                    error = -.1
                grids[f + "_" + info + suffix] = target + error
    for name in verify.FUNCTIONS:
        grids[name] = target + .2
    return grids


class VerifierTests(unittest.TestCase):
    def test_independent_imports_and_budget_registry(self):
        tree = ast.parse(Path(verify.__file__).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module)
        for name in imported:
            self.assertFalse(any(x in str(name) for x in ("metrics", "training", "score_kim", "torch", "sklearn", "joblib")))
        units = verify.registered_units()
        self.assertEqual(len(units), 36)
        self.assertEqual(sum(u["expected_fits"] for u in units), 144)

    def test_group_equal_mean_and_rmse_definition(self):
        y = np.full((3, 20), 3.)
        p = y + np.array([1., 1., 4.])[:, None]
        c = metadata(3)
        c[1]["group"] = c[0]["group"]
        risk = verify.error_risks(p, y, np.ones_like(y, bool))
        out = verify.aggregate(risk, c, "full")
        self.assertEqual(out["mae"], 2.5)
        self.assertEqual(out["mse"], 8.5)
        self.assertAlmostEqual(out["rmse"], np.sqrt(8.5))
        self.assertEqual(out["shape"]["level_mse"], 8.5)
        self.assertEqual(out["shape"]["residual_mse"], 0)
        self.assertEqual(out["scored_points"], 60)

    def test_every_window_has_own_centering_and_shape_support(self):
        y = np.full((2, 20), 3.)
        errors = np.tile(np.r_[-1., 1., np.full(18, 4.)], (2, 1))
        mask = np.ones_like(y, bool)
        mask[1] = False
        mask[1, 0] = True
        risks = verify.error_risks(y + errors, y, mask)
        self.assertEqual(risks["near"]["level_mse"][0], 0)
        self.assertEqual(risks["near"]["residual_mse"][0], 1)
        self.assertAlmostEqual(risks["full"]["bias"][0], 3.6)
        self.assertAlmostEqual(risks["full"]["mse"][0], 14.5)
        self.assertEqual(risks["full"]["support"][1], 1)
        self.assertEqual(risks["full"]["shape_support"][1], 0)
        self.assertTrue(np.isnan(risks["full"]["level_mse"][1]))
        summary = verify.aggregate(risks, metadata(2), "full")
        self.assertEqual(summary["supported_cells"], 2)
        self.assertEqual(summary["shape"]["supported_cells"], 1)

    def test_seed_risk_average_is_not_ensemble_or_mean_bias_squared(self):
        y = np.full((2, 20), 3.)
        mask = np.ones_like(y, bool)
        a = verify.error_risks(y + .1, y, mask)
        b = verify.error_risks(y - .1, y, mask)
        risk = verify.mean_seed_risks(a, b)
        self.assertAlmostEqual(risk["full"]["bias"][0], 0)
        self.assertAlmostEqual(risk["full"]["mae"][0], .1)
        self.assertAlmostEqual(risk["full"]["mse"][0], .01)
        self.assertAlmostEqual(risk["full"]["level_mse"][0], .01)
        self.assertAlmostEqual(verify.aggregate(risk, metadata(2), "full")["rmse"], .1)

    def test_mask_and_positive_target_fail_closed(self):
        y = np.full((1, 20), 3.)
        p, mask = y.copy(), np.ones_like(y, bool)
        y[0, 19] = np.nan
        mask[0, 19] = False
        p[0, 19] = np.nan
        out = verify.error_risks(p, y, mask)
        self.assertEqual(out["full"]["support"][0], 19)
        mask[0, 19] = True
        with self.assertRaisesRegex(ValueError, "SUPPORTED_VALUE_INVALID"):
            verify.error_risks(p, y, mask)
        with self.assertRaisesRegex(ValueError, "ARRAY_SHAPE"):
            verify.error_risks(np.ones((1, 20)), np.ones((1, 20)), np.ones((1, 20), int))

    def test_bootstrap_group_gains_have_manual_answer(self):
        y = np.full((3, 20), 3.)
        mask = np.ones_like(y, bool)
        base = verify.error_risks(y + np.array([2., 3., 4.])[:, None], y, mask)
        new = verify.error_risks(y + 1., y, mask)
        pair = verify.paired(new, base, metadata(3), "full", nboot=2000)
        self.assertEqual(pair["absolute_gain"], 2.)
        self.assertEqual(pair["absolute_gain_ci95"], [1., 3.])
        self.assertEqual(pair["improved_cell_fraction"], 1.)
        self.assertEqual(pair["paired_groups"], 3)

    def test_all_models_primary_gate_and_detected_aggregate_tamper(self):
        y = np.full((6, 20), 3.)
        result, risks = verify.calculate_expected(all_grids(y), y, np.ones_like(y, bool), metadata(6), nboot=100)
        self.assertEqual(len(result["models"]), 19)
        self.assertEqual(result["gate"]["strongest_H_reference"], "RIDGE_H")
        self.assertEqual(result["gate"]["decision"], "PASS_GRU_HDI_MECHANISM_CANDIDATE_ONLY")
        self.assertAlmostEqual(result["models"]["GRU_HDI"]["windows"]["full"]["shape"]["level_mse"], .0026)
        public = json.loads(json.dumps(result))
        public["models"]["GRU_HDI"]["windows"]["near"]["mae"] += .001
        audit = verify.ComparisonAudit()
        audit.compare(result, public)
        self.assertEqual(len(audit.failures), 1)
        self.assertEqual(audit.failures[0]["path"], "public/models/GRU_HDI/windows/near/mae")
        self.assertNotIn("expected", audit.failures[0])
        self.assertNotIn("actual", audit.failures[0])

    def test_zero_reference_risk_is_inconclusive(self):
        y = np.full((3, 20), 3.)
        grids = all_grids(y)
        grids["HOLD"] = y.copy()
        result, _ = verify.calculate_expected(grids, y, np.ones_like(y, bool), metadata(3), nboot=50)
        self.assertEqual(result["gate"]["strongest_H_reference"], "HOLD")
        self.assertEqual(result["gate"]["decision"], "INCONCLUSIVE_ZERO_REFERENCE_RISK")

    def test_saved_unit_mapping_uses_original_artifacts_not_scored_pack(self):
        fixture_root = Path(verify.__file__).resolve().parents[1] / ".cache/autonomous_research_20261020/synthetic_kim_verifier_tests"
        fixture_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=fixture_root) as temp:
            root = Path(temp)
            self.assertTrue(root.resolve().is_relative_to(fixture_root.resolve()))
            cases, units = [], []
            for i in range(2):
                c = dict(uid=f"fake{i}", group=f"g{i}", first_category="LM"[i], fold=i, rep=1,
                         order=("LMFH", "MLFH")[i], target_path=f"case{i}/TARGETS.npz")
                cases.append(c)
                td = root / f"case{i}"
                td.mkdir()
                np.savez_compressed(td / "TARGETS.npz", capacity_Ah=np.full((1, 20), 3. + i), mask=np.ones((1, 20), bool))
                unit = dict(unit=f"U{i:03d}", family="RIDGE", information="H", seed=2024, fold=i)
                units.append(unit)
                d = root / "units" / unit["unit"]
                d.mkdir(parents=True)
                (d / "HELDOUT_CASES.json").write_text(json.dumps([{k: c[k] for k in
                    ("uid", "group", "first_category", "fold", "rep", "order")}]), encoding="utf-8")
                np.savez_compressed(d / "PREDICTIONS.npz", prediction_Ah=np.full((1, 20), 3.1 + i))
            sd = root / "scoring"
            sd.mkdir()
            np.savez_compressed(sd / "FUNCTION_GRIDS.npz", **{k: np.full((2, 20), 3.2) for k in verify.FUNCTIONS})
            (sd / "SCORED_PREDICTIONS_LABELS_MASKS.npz").write_bytes(b"MUST_NOT_DECODE")
            grids, target, mask = verify.saved_arrays(dict(cases=cases, units=list(reversed(units)), product_root=str(root)), root)
            np.testing.assert_array_equal(target[:, 0], [3., 4.])
            np.testing.assert_array_equal(grids["RIDGE_H"][:, 0], [3.1, 4.1])
            self.assertTrue(mask.all())

    def test_failed_provenance_opens_no_numerical_array(self):
        fixture_root = Path(verify.__file__).resolve().parents[1] / ".cache/autonomous_research_20261020/synthetic_kim_verifier_tests"
        fixture_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=fixture_root) as temp:
            root = Path(temp)
            self.assertTrue(root.resolve().is_relative_to(fixture_root.resolve()))
            (root / "SCORING_DONE.json").write_text(json.dumps({"status": "NOT_COMPLETE"}), encoding="utf-8")
            (root / "BASELINE_RESULTS.json").write_text("{}", encoding="utf-8")
            with patch.object(verify.np, "load") as load:
                with self.assertRaisesRegex(ValueError, "COMPLETED_SCORING_RESULTS_BINDING"):
                    verify.verify(root, root, scoring_done_sha256=verify.sha(root / "SCORING_DONE.json"))
            load.assert_not_called()


if __name__ == "__main__":
    result = unittest.main(exit=False)
    print("ACTUAL_FITS=0; ACTUAL_MODEL_FORWARDS=0; ACTUAL_OPTIMIZER_UPDATES=0; ARTIFICIAL_ARRAYS_ONLY")
    sys.exit(0 if result.result.wasSuccessful() else 1)
