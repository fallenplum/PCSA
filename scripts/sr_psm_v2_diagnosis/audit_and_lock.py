"""Stage 1 & 2: Complete Input Identity Audit and Pre-Diagnostic Protocol Lock."""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict

import numpy as np

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read
from scripts.signal_only_4lodo_epo import metrics as cert_metrics
from scripts.sr_psm_v2 import common as v2_c
from . import common as dc


def run_input_audit() -> Dict[str, Any]:
    """Authenticate all 12 sealed units, source/target data packs, static caches, and alignment invariants."""
    seal = read(v2_c.SEAL_PATH)
    gate = read(v2_c.TARGET_GATE_PATH)
    lock = read(v2_c.LOCK_PATH)

    scorer_path = ROOT / "scripts" / "signal_only_4lodo_epo" / "metrics.py"
    scorer_sha = v2_c.sha256_file(scorer_path)
    if scorer_sha != v2_c.EXPECTED_SCORER_SHA256:
        raise RuntimeError(f"Scorer SHA mismatch: {scorer_sha} != {v2_c.EXPECTED_SCORER_SHA256}")

    ckpt_checks: Dict[str, Any] = {}
    pred_checks: Dict[str, Any] = {}
    data_checks: Dict[str, Any] = {}
    alignment_checks: Dict[str, Any] = {}

    for uname, meta in sorted(seal["units"].items()):
        ckpt_path = ROOT / meta["checkpoint_path"]
        ckpt_sha = v2_c.sha256_file(ckpt_path)
        if ckpt_sha != meta["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint SHA mismatch for {uname}: {ckpt_sha} != {meta['checkpoint_sha256']}")

        sp_path = (
            (v2_c.P1B1_FITS_DIR / meta["p1b1_unit_name"] / "source_predictions.npz")
            if meta["arm"] == "V2-C0"
            else (v2_c.FITS_DIR / uname / "source_predictions.npz")
        )
        sp_sha = v2_c.sha256_file(sp_path)
        if sp_sha != meta["source_predictions_sha256"]:
            raise RuntimeError(f"Source prediction SHA mismatch for {uname}")

        tp_meta = gate["predictions"][uname]
        tp_path = ROOT / tp_meta["prediction_npz"]
        tp_sha = v2_c.sha256_file(tp_path)
        if tp_sha != tp_meta["prediction_sha256"]:
            raise RuntimeError(f"Target prediction SHA mismatch for {uname}")

        ckpt_checks[uname] = {
            "arm": meta["arm"],
            "fold": meta["fold"],
            "seed": int(meta["seed"]),
            "checkpoint_path": meta["checkpoint_path"],
            "checkpoint_sha256": ckpt_sha,
            "verified": True,
        }
        pred_checks[uname] = {
            "source_predictions_path": str(sp_path.relative_to(ROOT)).replace("\\", "/"),
            "source_predictions_sha256": sp_sha,
            "target_prediction_path": tp_meta["prediction_npz"],
            "target_prediction_sha256": tp_sha,
            "verified": True,
        }

    # Verify data packs, clean caches (including building clean source-train caches), & domain distributions
    for fold in dc.FOLDS:
        fold_info: Dict[str, Any] = {}
        for role in ("train", "val", "test"):
            pack = v2_c.load_fold_data(fold, role, allow_target=(role == "test"))
            clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=(role == "test"))
            a_nat = dc.to_native_f64(pack["anchor_label_encoded"])
            a_ok = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_nat) & (a_nat > 0.01)
            dom_counts = dict(sorted(Counter(str(d) for d in pack["domains"]).items()))
            info = {
                "data_npz_sha256": v2_c.sha256_file(v2_c.DATA_DIR / fold / f"{role}.npz"),
                "cells": int(len(pack["ids"])),
                "valid_anchor_cells": int(a_ok.sum()),
                "domains": dom_counts,
                "qref_fallback_count": int(clean_cache["Qref_fallback"].sum()),
                "query_records_exact_match": bool(
                    np.array_equal(pack["query_records"].astype(np.int64), m_r3.QUERY_RECORDS_NP.astype(np.int64))
                ),
            }
            if fold == "ISU_ILCC" and role == "test":
                cycles = np.arange(1, 5001, dtype=np.int64)
                y_nat = dc.to_native_f64(pack["target_encoded"])
                m_base = np.array(pack["score_mask"], dtype=bool, copy=True) & np.isfinite(y_nat) & (y_nat > 0.01)
                m_3187 = m_base & (cycles[None, :] > v2_c.ISU_SPARSE_SUPPORT_MAX)
                m_3197 = m_base & (cycles[None, :] > v2_c.ISU_DENSE_SUPPORT_MAX)
                q_nat = dc.to_native_f64(pack["query_targets"])
                q_coords = m_r3.QUERY_RECORDS_NP.astype(np.int64)
                m_q3187 = (
                    np.array(pack["query_loss_mask"], dtype=bool, copy=True)
                    & (q_coords[None, :] > v2_c.ISU_SPARSE_SUPPORT_MAX)
                    & np.isfinite(q_nat)
                    & (q_nat > 0.01)
                )
                info["outside_support_counts"] = {
                    "dense_past_sparse_gt3187": {"cells": int(m_3187.any(axis=1).sum()), "points": int(m_3187.sum())},
                    "dense_past_dense_gt3197": {"cells": int(m_3197.any(axis=1).sum()), "points": int(m_3197.sum())},
                    "true_sparse_query_gt3187": {"cells": int(m_q3187.any(axis=1).sum()), "points": int(m_q3187.sum())},
                }
            elif role == "val":
                missing_in_val = sorted(set(fold_info["train"]["domains"].keys()) - set(dom_counts.keys()))
                info["domains_absent_from_val"] = missing_in_val
            fold_info[role] = info
        data_checks[fold] = fold_info

    # Verify C0 vs C1 ID alignment across both source_val and target predictions
    for fold in dc.FOLDS:
        val_pack = v2_c.load_fold_data(fold, "val", allow_target=False)
        test_pack = v2_c.load_fold_data(fold, "test", allow_target=True)
        for seed in dc.SEEDS:
            u0 = f"{fold}__V2-C0__{seed}"
            u1 = f"{fold}__V2-C1__{seed}"
            # source_val
            with np.load(ROOT / pred_checks[u0]["source_predictions_path"], allow_pickle=True) as z0, np.load(
                ROOT / pred_checks[u1]["source_predictions_path"], allow_pickle=True
            ) as z1:
                p0_v = dc.align_indices_by_id(val_pack["ids"], z0["ids"], label=f"{u0}/val")
                p1_v = dc.align_indices_by_id(val_pack["ids"], z1["ids"], label=f"{u1}/val")
                sv_exact_order = bool(np.array_equal(p0_v, np.arange(len(val_pack["ids"]))) and np.array_equal(p1_v, np.arange(len(val_pack["ids"]))))
            # target
            with np.load(ROOT / pred_checks[u0]["target_prediction_path"], allow_pickle=True) as z0, np.load(
                ROOT / pred_checks[u1]["target_prediction_path"], allow_pickle=True
            ) as z1:
                p0_t = dc.align_indices_by_id(test_pack["ids"], z0["ids"], label=f"{u0}/test")
                p1_t = dc.align_indices_by_id(test_pack["ids"], z1["ids"], label=f"{u1}/test")
                tg_exact_order = bool(np.array_equal(p0_t, np.arange(len(test_pack["ids"]))) and np.array_equal(p1_t, np.arange(len(test_pack["ids"]))))
                dom_match = bool(
                    np.array_equal(test_pack["domains"].astype(str), z0["domains"][p0_t].astype(str))
                    and np.array_equal(test_pack["domains"].astype(str), z1["domains"][p1_t].astype(str))
                )
            alignment_checks[f"{fold}__{seed}"] = {
                "source_val_ids_exact_match": sv_exact_order,
                "target_ids_exact_match": tg_exact_order,
                "target_domains_exact_match": dom_match,
            }

    audit_doc = {
        "spec_version": dc.DIAG_SPEC_VERSION,
        "upstream_branch_spec": lock["spec_version"],
        "upstream_v2_lock_sha256": v2_c.sha256_file(v2_c.LOCK_PATH),
        "scorer_sha256": scorer_sha,
        "checkpoints_verified_count": len(ckpt_checks),
        "checkpoints": ckpt_checks,
        "predictions": pred_checks,
        "data_packs": data_checks,
        "c0_c1_alignment": alignment_checks,
        "history_logs_have_gamma_rb_evolution": False,
        "status": "PASS",
    }
    audit_sha = v2_c.write_json_atomic(dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json", audit_doc)
    audit_doc["_audit_sha256"] = audit_sha
    return audit_doc


def write_diagnostic_lock(input_audit_sha: str) -> Dict[str, Any]:
    """Write pre-registered DIAGNOSTIC_LOCK.json locking all metrics, windows, probes, and interventions."""
    head, branch = v2_c.git_head_and_branch()
    lock_doc = {
        "spec_version": dc.DIAG_SPEC_VERSION,
        "git_head": head,
        "git_branch": branch,
        "input_audit_sha256": input_audit_sha,
        "execution_guardrails": {
            "new_deep_model_training_units": 0,
            "optimizer_steps_on_existing_models": 0,
            "checkpoints_modified": False,
            "historical_score_masks_modified": False,
            "rwth_or_extended_domains_touched": False,
            "target_driven_probe_tuning": False,
            "all_target_diagnostics_post_hoc": True,
        },
        "d1_cross_replacement": {
            "source_arms": ["V2-C0", "V2-C1"],
            "folds": list(dc.FOLDS),
            "seeds": list(dc.SEEDS),
            "additive_arms": {
                "D1-00": "a0 + (H0 - a0)",
                "D1-11": "a1 + (H1 - a1)",
                "D1-01": "a0 + (H1 - a1)",
                "D1-10": "a1 + (H0 - a0)",
            },
            "multiplicative_sensitivity_arm": {
                "D1-01-Mul": "a0 * (H1 / a1) on legal a1 > 1e-4, cross-checked against a0 * exp(-D1)",
            },
            "cohorts": ["full_cohort", "valid_anchor_intersection"],
            "windows": dict(cert_metrics.WINDOWS),
            "isu_outside_support_definitions": [
                "dense_past_sparse_gt3187",
                "dense_past_dense_gt3197",
                "true_sparse_query_gt3187",
            ],
            "regimes": [
                "significant_early_decay",
                "plateau_or_weak",
                "activation_or_incomparable",
                "recovery_gt_0005",
            ],
            "paired_bootstrap": {
                "seed": dc.BOOTSTRAP_SEED,
                "resamples": dc.BOOTSTRAP_RESAMPLES,
                "unit_of_resampling": "cell within single (fold, seed); never pool seeds",
            },
        },
        "d2_probes": {
            "clean_view_for_train_val_test": True,
            "target_used_during_fit": False,
            "anchor_ridge": {
                "alpha": dc.RIDGE_ALPHA,
                "fit_intercept": True,
                "scaler": "StandardScaler fit strictly on probe-fit split",
                "features": ["P0-H1", "P1-Summary", "P1-State", "P1-AnchorInput"],
                "evaluations": ["B1_source_train_to_source_val", "B2_inner_leave_one_source_dataset_out"],
            },
            "domain_logreg": {
                "C": dc.LOGREG_C,
                "penalty": "l2",
                "solver": "lbfgs",
                "max_iter": 2000,
                "random_state": 2024,
                "features": ["P0-H1", "P0-H0", "P1-Summary", "P1-State", "P1-AnchorInput", "P1-DynamicsInput"],
                "eval_metric_disclosure": "Report balanced_accuracy and macro_f1 explicitly on the 7 classes present in source_val (CALCE & UL_PUR have n_val=0)",
            },
        },
        "d2_rates_and_sensitivity": {
            "windows_for_true_log_rate": ["full", "near", "mid", "far800", "far1000", "tail"],
            "sensitivity_horizons_cycles": list(dc.SENSITIVITY_HORIZONS_CYCLES),
            "relative_perturbation_pct": 10.0,
        },
        "d2_frozen_interventions": {
            "pathway_modes": [
                "original",
                "anchor_state_mean",
                "anchor_summary_mean",
                "dyn_all_state_mean",
                "dyn_all_summary_mean",
                "dyn_rb_only_state_mean",
                "dyn_rb_only_summary_mean",
            ],
            "scale_factors": list(dc.SCALE_FACTORS),
            "counterfactual_only_no_orig_label_accuracy": True,
        },
        "code_sha256": {
            "scripts/sr_psm_v2_diagnosis/__init__.py": v2_c.sha256_file(ROOT / "scripts/sr_psm_v2_diagnosis/__init__.py"),
            "scripts/sr_psm_v2_diagnosis/common.py": v2_c.sha256_file(ROOT / "scripts/sr_psm_v2_diagnosis/common.py"),
            "scripts/sr_psm_v2_diagnosis/audit_and_lock.py": v2_c.sha256_file(ROOT / "scripts/sr_psm_v2_diagnosis/audit_and_lock.py"),
        },
    }
    lock_sha = v2_c.write_json_atomic(dc.DIAG_RESEARCH_DIR / "DIAGNOSTIC_LOCK.json", lock_doc)
    lock_doc["_lock_sha256"] = lock_sha
    return lock_doc


def main() -> None:
    dc.DIAG_RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    dc.DIAG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    audit = run_input_audit()
    lock = write_diagnostic_lock(audit["_audit_sha256"])
    print(
        json.dumps(
            {
                "status": "AUDIT_AND_LOCK_COMPLETE",
                "checkpoints_verified": audit["checkpoints_verified_count"],
                "audit_sha256": audit["_audit_sha256"],
                "lock_sha256": lock["_lock_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
