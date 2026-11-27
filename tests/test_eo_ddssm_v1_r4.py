"""R4 execution lock, seal/target gate, atomic resume consistency, aggregation, and postfit tests."""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared_degradation_state_v1.data import read, sha, write
from scripts.eo_ddssm_v1 import evaluate_r4 as eval_r4
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import run_r4 as r4_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3


class TestEODDSSMV1R4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.lineage = r4_mod.verify_r1_r2_r3_lineage()
        cls.lock = r4_mod.build_execution_lock_payload(cls.lineage)
        cls.cal_isu = obs_r2.load_fold_calibration("ISU_ILCC")
        cls.r1_man = read(r4_mod.RESEARCH_DIR / "R1_CACHE_MANIFEST.json")

    def test_01_lineage_lock_tamper_and_role_guard(self) -> None:
        self.assertEqual(len(self.lock["units"]), 16)
        r4_mod.verify_lock_integrity(self.lock, require_all_caches=True)

        bad_lock = copy.deepcopy(self.lock)
        bad_lock["code_sha256"]["scripts/eo_ddssm_v1/model_r3.py"] = "0" * 64
        with self.assertRaises(ValueError):
            r4_mod.verify_lock_integrity(bad_lock, require_all_caches=False)

        with self.assertRaises(PermissionError):
            r4_mod.load_authenticated_source_role("ISU_ILCC", "test", self.lock)
        with self.assertRaises(PermissionError):
            r4_mod.load_authenticated_source_role("MATR", "target", self.lock)

    def test_02_seal_gate_rejection_and_patience_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with mock.patch.object(r4_mod, "LOCK_PATH", tmp_dir / "missing_lock.json"), mock.patch.object(
                r4_mod, "SEAL_PATH", tmp_dir / "missing_seal.json"
            ):
                with self.assertRaises(PermissionError):
                    r4_mod.cmd_target(device_str="cpu")
                with self.assertRaises(PermissionError):
                    eval_r4.evaluate_all(device_str="cpu")

        # Verify 1500 patience boundary, tie_tol=1e-12, and earliest stop at 2500.
        best_s, best_u, pat = float("inf"), 0, 0
        # Improve at 100, stay flat 200..1500
        _, best_s, best_u, pat, stop = r4_mod.compute_patience_state(
            update=100, mape=5.0, best_score=best_s, best_update=best_u, no_improve_count=pat
        )
        self.assertEqual((best_u, pat, stop), (100, 0, False))
        for u in range(200, 1501, 100):
            _, best_s, best_u, pat, stop = r4_mod.compute_patience_state(
                update=u, mape=5.5, best_score=best_s, best_update=best_u, no_improve_count=pat
            )
        self.assertEqual((best_u, pat, stop), (100, 0, False))  # reset/init at 1500!

        for u in range(1600, 2401, 100):
            _, best_s, best_u, pat, stop = r4_mod.compute_patience_state(
                update=u, mape=5.0 - 1e-13, best_score=best_s, best_update=best_u, no_improve_count=pat
            )
            self.assertFalse(stop)
        self.assertEqual(pat, 9)
        _, best_s, best_u, pat, stop = r4_mod.compute_patience_state(
            update=2500, mape=5.0, best_score=best_s, best_update=best_u, no_improve_count=pat
        )
        self.assertEqual((pat, stop), (10, True))

        # Improvement at 1500 still wins best and starts patience at 0.
        _, bs2, bu2, p2, s2 = r4_mod.compute_patience_state(
            update=1500, mape=4.0, best_score=5.0, best_update=100, no_improve_count=7
        )
        self.assertEqual((bs2, bu2, p2, s2), (4.0, 1500, 0, False))

    def test_03_atomic_resume_equivalence_and_corruption_rejection(self) -> None:
        # Check FAIR cursor + shorter tail batch equivalence across interruption.
        it_full = t_r3.fair_batch_iterator(427, 2024, start_update=0, effective_batch=32)
        seq_full = [next(it_full) for _ in range(20)]
        self.assertEqual(len(seq_full[13]), 427 - 13 * 32)  # exact shorter tail batch at epoch end!
        it_res = t_r3.fair_batch_iterator(427, 2024, start_update=13, effective_batch=32)
        seq_res = [next(it_res) for _ in range(7)]
        for a, b in zip(seq_full[13:], seq_res):
            self.assertTrue(np.array_equal(a, b))

        # Minimal 2-step continuous vs 1-step-save-resume-1-step equivalence on real ISU_ILCC subset (max_steps=2).
        train_pack_full = r4_mod.load_authenticated_source_role("ISU_ILCC", "train", self.lock)
        val_pack = r4_mod.load_authenticated_source_role("ISU_ILCC", "val", self.lock)
        train_masked = r1_mod.load_cache(ROOT / self.r1_man["caches"]["ISU_ILCC__train__masked"]["relative_cache_path"])
        val_clean = r1_mod.load_cache(ROOT / self.r1_man["caches"]["ISU_ILCC__val__clean"]["relative_cache_path"])
        val_masked = r1_mod.load_cache(ROOT / self.r1_man["caches"]["ISU_ILCC__val__masked"]["relative_cache_path"])

        unit = {"fold": "ISU_ILCC", "seed": 2024, "arm": "M00", "name": "ISU_ILCC__M00__2024"}
        dev = torch.device("cpu")

        # Slice fair iterator to 16 cells for fast CPU unit test
        sub_n = 16
        n_full = len(train_pack_full["ids"])
        sub_pack = {
            k: (v[:sub_n] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == n_full else v)
            for k, v in train_pack_full.items()
        }
        sub_cache = {
            k: (v[:sub_n] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == n_full else v)
            for k, v in train_masked.items()
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fits_cont = tmp_dir / "cont_fits"
            fits_res = tmp_dir / "res_fits"
            lock_sha = "synthetic_test_lock"

            # Run 2 steps continuously with VALIDATE_EVERY=1, MAX_STEPS=2
            with mock.patch.object(r4_mod, "FITS_DIR", fits_cont), mock.patch.object(
                t_r3, "MAX_STEPS", 2
            ), mock.patch.object(t_r3, "VALIDATE_EVERY", 1), mock.patch.object(
                t_r3, "EFFECTIVE_BATCH", 8
            ), mock.patch.object(t_r3, "MICROBATCH", 4):
                rec_cont = r4_mod.train_unit(
                    unit,
                    lock=self.lock,
                    lock_sha256=lock_sha,
                    cal=self.cal_isu,
                    train_pack=sub_pack,
                    val_pack=val_pack,
                    train_masked=sub_cache,
                    val_clean=val_clean,
                    val_masked=val_masked,
                    device=dev,
                )

            # Run 1 step, pause at boundary (max_seconds=0), then resume for step 2
            with mock.patch.object(r4_mod, "FITS_DIR", fits_res), mock.patch.object(
                t_r3, "MAX_STEPS", 2
            ), mock.patch.object(t_r3, "VALIDATE_EVERY", 1), mock.patch.object(
                t_r3, "EFFECTIVE_BATCH", 8
            ), mock.patch.object(t_r3, "MICROBATCH", 4):
                with self.assertRaises(SystemExit) as cm:
                    r4_mod.train_unit(
                        unit,
                        lock=self.lock,
                        lock_sha256=lock_sha,
                        cal=self.cal_isu,
                        train_pack=sub_pack,
                        val_pack=val_pack,
                        train_masked=sub_cache,
                        val_clean=val_clean,
                        val_masked=val_masked,
                        device=dev,
                        max_seconds=0.0,
                    )
                self.assertIn("PAUSED_BOUNDARY", str(cm.exception))

                # Tamper check: wrong lock rejects resume
                with self.assertRaises(RuntimeError):
                    r4_mod.train_unit(
                        unit,
                        lock=self.lock,
                        lock_sha256="wrong_lock_sha",
                        cal=self.cal_isu,
                        train_pack=sub_pack,
                        val_pack=val_pack,
                        train_masked=sub_cache,
                        val_clean=val_clean,
                        val_masked=val_masked,
                        device=dev,
                    )

                rec_res = r4_mod.train_unit(
                    unit,
                    lock=self.lock,
                    lock_sha256=lock_sha,
                    cal=self.cal_isu,
                    train_pack=sub_pack,
                    val_pack=val_pack,
                    train_masked=sub_cache,
                    val_clean=val_clean,
                    val_masked=val_masked,
                    device=dev,
                )

            self.assertEqual(rec_res["resume_count"], 1)
            self.assertEqual(rec_cont["best_update"], rec_res["best_update"])
            self.assertEqual(rec_cont["selected_checkpoint_sha256"], rec_res["selected_checkpoint_sha256"])
            self.assertEqual(rec_cont["last_checkpoint_sha256"], rec_res["last_checkpoint_sha256"])
            self.assertEqual(rec_cont["source_predictions_sha256"], rec_res["source_predictions_sha256"])

    def test_04_aggregation_factorial_and_decision_math(self) -> None:
        # Synthetic 16-unit cell risk rows verifying:
        # cell 2-seed mean -> fold equal -> equal_domain, factorial identities, and 4-gate decision.
        rows = []
        # Create 2 cells in ISU_ILCC (both have tail), 2 cells in MATR (only 1 has tail)
        cell_specs = [
            ("ISU_ILCC", "c1", 100, True),
            ("ISU_ILCC", "c2", 120, True),
            ("MATR", "m1", 80, True),
            ("MATR", "m2", 90, False),
        ]
        base_mapes = {"M00": 8.0, "M10": 7.6, "M01": 7.8, "M11": 7.2}
        for arm in t_r3.ARMS:
            for seed in t_r3.SEEDS:
                shift = 0.1 if seed == 2024 else -0.1
                for fold, cid, pts, has_tail in cell_specs:
                    for win in eval_r4.WINDOWS_ORDER:
                        if win == "tail" and not has_tail:
                            continue
                        val = base_mapes[arm] + shift + (0.05 if win == "tail" else 0.0)
                        rows.append(
                            {
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "window": win,
                                "domain": fold,
                                "battery_id": cid,
                                "points": pts,
                                "MAPE": val,
                                "MAE": val / 100.0,
                                "RMSE": val / 100.0 + 0.01,
                                "signed_bias": 0.0,
                                "level_MSE": 0.0,
                                "centered_MSE": 0.01,
                            }
                        )
        hier = eval_r4._aggregate_hierarchy(rows)
        comp, fact, nt = eval_r4._build_comparisons_and_factorial(rows, hier["paired_cells"])
        dec = eval_r4._compute_decision(comp)
        self.assertEqual(dec["decision"], "PASS_DEV_SCREEN")
        self.assertAlmostEqual(dec["gates"]["gate1_equal_domain_full_MAPE_gain_ge_0p10pp"]["value"], 0.80, places=8)
        self.assertAlmostEqual(dec["gates"]["gate4_equal_domain_tail_MAPE_gain_ge_neg0p20pp"]["value"], 0.80, places=8)

        # Verify factorial identity: total_gain == phys_diss + dual_phys + 0 (or exact M00-M11 decomposition)
        f_eq = {
            r["effect"]: r["MAPE"]
            for r in fact
            if r["scope"] == "paired_seed_mean" and r["fold"] == "equal_domain" and r["window"] == "full"
        }
        lhs = f_eq["total_gain_M00_minus_M11"]
        rhs = f_eq["phys_cond_diss_M00_minus_M10"] + f_eq["dual_cond_ord_M00_minus_M01"] + f_eq["synergy_interaction_M10pM01_mM11_mM00"]
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_05_postfit_zero_feedback_and_d_mape_convention(self) -> None:
        val_clean = r1_mod.load_cache(ROOT / self.r1_man["caches"]["ISU_ILCC__val__clean"]["relative_cache_path"])
        sub_cache = {k: v[:4] for k, v in val_clean.items()}
        model = m_r3.EODDSSMModel("M11", self.cal_isu, seed=2024)
        st_before = eval_r4._state_dict_sha(model)
        pair = eval_r4._run_paired_postfit_view(model, sub_cache, torch.device("cpu"))
        st_after = eval_r4._state_dict_sha(model)
        self.assertEqual(st_before, st_after)
        self.assertEqual(pair["invariance"]["shared_20d_max_abs_diff"], 0.0)
        self.assertEqual(pair["invariance"]["z_open_max_abs_diff"], 0.0)
        self.assertEqual(pair["invariance"]["v_prior_max_abs_diff"], 0.0)
        self.assertGreater(len(pair["scale_rows"]), 0)


if __name__ == "__main__":
    unittest.main()
