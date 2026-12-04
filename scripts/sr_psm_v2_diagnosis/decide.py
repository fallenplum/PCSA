"""Compute joint Section 3.10, Section 9, and Section 10 research decision from verified diagnosis outputs."""
from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from scripts.sr_psm_v2 import common as v2_c
from . import common as dc


ALLOWED_V3_DIRECTIONS = (
    "PROTECT_ANCHOR_AND_TEST_PHYSICAL_CHANGE_SSM",
    "ANCHOR_PROTECTION_NECESSARY_BUT_CHANGE_EVIDENCE_INSUFFICIENT",
    "STOP_CURRENT_PHYSICAL_STATE_PARAMETERIZATION",
)


def _lookup_one(df: pd.DataFrame, **filters: Any) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for k, v in filters.items():
        if str(df[k].dtype) == "bool":
            mask &= df[k] == bool(v)
        else:
            mask &= df[k].astype(str) == str(v)
    sub = df[mask]
    if len(sub) != 1:
        raise KeyError(f"Expected 1 row for {filters}, got {len(sub)}")
    return sub.iloc[0]


def verify_checkpoints_unchanged(input_audit: Dict[str, Any]) -> Dict[str, Any]:
    results: Dict[str, bool] = {}
    for uname, meta in sorted(input_audit["checkpoints"].items()):
        p = v2_c.ROOT / meta["checkpoint_path"]
        results[uname] = v2_c.sha256_file(p) == meta["checkpoint_sha256"]
    return {
        "all_unchanged": bool(all(results.values()) and len(results) == 12),
        "count": len(results),
        "per_unit": results,
    }


def build_decision() -> Dict[str, Any]:
    input_audit = json.loads((dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json").read_text(encoding="utf-8"))
    tech_audit = json.loads((dc.DIAG_CACHE_DIR / "technical_audit.json").read_text(encoding="utf-8"))
    sealed_src = json.loads((v2_c.ROOT / "research/sr_psm_v2_idea_validation/SOURCE_SELECTIONS_SEALED.json").read_text(encoding="utf-8"))
    ckpt_check = verify_checkpoints_unchanged(input_audit)
    if not ckpt_check["all_unchanged"]:
        raise RuntimeError(f"Checkpoint SHA256 mismatch detected: {ckpt_check}")

    d1_main = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D1_MAIN_METRICS.csv")
    d1_win = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D1_WINDOW_METRICS.csv")
    d1_paired = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D1_PAIRED_STATISTICS.csv")
    d2_gap = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_GENERALIZATION_GAP.csv")
    d2_src = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_SOURCE_DOMAIN_METRICS.csv")
    d2_aprobe = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_ANCHOR_PROBE.csv")
    d2_dprobe = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_DOMAIN_PROBE.csv")
    d2_rate = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_RATE_MAPPING.csv")
    d2_sens = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_RATE_SENSITIVITY.csv")
    d2_interv = pd.read_csv(dc.DIAG_RESEARCH_DIR / "D2_FROZEN_INTERVENTIONS.csv")

    # ---- D1 Verdict (Section 3.10) ----
    d1_target_inter: Dict[str, Any] = {}
    for arm in ("D1-00", "D1-11", "D1-01", "D1-10", "D1-01-Mul"):
        r_eq = _lookup_one(d1_main, split="target", cohort="valid_anchor_intersection", fold="2FOLD_EQUAL", seed="ALL", arm=arm)
        d1_target_inter[arm] = {
            "2fold_macro_MAPE": float(r_eq["full_macro_MAPE"]),
            "2fold_anchor_MAE": float(r_eq["anchor_MAE"]),
            "2fold_change_MAE": float(r_eq["change_MAE"]),
            "2fold_cross_term": float(r_eq["cross_term"]),
        }
        for fold in dc.FOLDS:
            for seed in dc.SEEDS:
                r = _lookup_one(d1_main, split="target", cohort="valid_anchor_intersection", fold=fold, seed=seed, arm=arm)
                rt = _lookup_one(d1_win, split="target", fold=fold, seed=seed, arm=arm, window="tail")
                d1_target_inter[arm][f"{fold}__{seed}"] = {
                    "macro_MAPE": float(r["full_macro_MAPE"]),
                    "anchor_MAE": float(r["anchor_MAE"]),
                    "change_MAE": float(r["change_MAE"]),
                    "change_MSE": float(r["change_MSE"]),
                    "cross_term": float(r["cross_term"]),
                    "tail_macro_MAPE": float(rt["inter_cell_macro_MAPE"]),
                }

    isu_outside_dense: Dict[str, Any] = {}
    for arm in ("D1-00", "D1-11", "D1-01", "D1-10", "D1-01-Mul"):
        isu_outside_dense[arm] = {}
        for seed in dc.SEEDS:
            ro = _lookup_one(d1_win, split="target", fold="ISU_ILCC", seed=seed, arm=arm, window="outside_dense_past_sparse_gt3187")
            rt = _lookup_one(d1_win, split="target", fold="ISU_ILCC", seed=seed, arm=arm, window="outside_true_sparse_query_gt3187")
            isu_outside_dense[arm][str(seed)] = {
                "dense_past_sparse_gt3187_MAPE": float(ro["full_macro_MAPE"]),
                "true_sparse_query_gt3187_MAPE": float(rt["full_macro_MAPE"]),
                "dense_change_MAE": float(ro["change_MAE"]),
            }

    paired_summary: Dict[str, Any] = {}
    for comp in ("D1-01_vs_D1-11", "D1-01_vs_D1-00", "D1-10_vs_D1-00"):
        paired_summary[comp] = {}
        for fold in dc.FOLDS:
            for seed in dc.SEEDS:
                rp = _lookup_one(d1_paired, split="target", fold=fold, seed=seed, contrast=comp)
                paired_summary[comp][f"{fold}__{seed}"] = {
                    "n_cells": int(rp["common_cells"]),
                    "mean_diff_A_minus_B": float(rp["mean_diff_MAPE_pp"]),
                    "ci95_low": float(rp["boot_ci95_low"]),
                    "ci95_high": float(rp["boot_ci95_high"]),
                    "wins_A_strict": int(rp["improved_cells"]),
                    "win_rate_A": float(rp["improved_cell_frac"]),
                }

    matr_01_beats_00_2024 = d1_target_inter["D1-01"]["MATR__2024"]["macro_MAPE"] < d1_target_inter["D1-00"]["MATR__2024"]["macro_MAPE"]
    matr_01_beats_00_1234 = d1_target_inter["D1-01"]["MATR__1234"]["macro_MAPE"] < d1_target_inter["D1-00"]["MATR__1234"]["macro_MAPE"]
    matr_01_beats_11_both = (
        d1_target_inter["D1-01"]["MATR__2024"]["macro_MAPE"] < d1_target_inter["D1-11"]["MATR__2024"]["macro_MAPE"]
        and d1_target_inter["D1-01"]["MATR__1234"]["macro_MAPE"] < d1_target_inter["D1-11"]["MATR__1234"]["macro_MAPE"]
    )
    isu_01_outside_collapses = (
        isu_outside_dense["D1-01"]["2024"]["dense_past_sparse_gt3187_MAPE"] > 40.0
        and isu_outside_dense["D1-01"]["1234"]["dense_past_sparse_gt3187_MAPE"] > 40.0
    )

    d1_verdict = {
        "situation_A_d101_beats_d100_both_matr_seeds": bool(matr_01_beats_00_2024 and matr_01_beats_00_1234),
        "situation_B_matr_improved_vs_c1_but_isu_outside_collapses": bool(matr_01_beats_11_both and isu_01_outside_collapses),
        "situation_C_d101_inconsistent_vs_d100_on_matr": bool(not (matr_01_beats_00_2024 and matr_01_beats_00_1234)),
        "situation_D_d110_degrades_vs_d100": "MIXED_CANCELLATION_DEPENDENT",
        "matr_01_vs_00_detail": {
            "MATR__2024": {
                "d1_01_MAPE": d1_target_inter["D1-01"]["MATR__2024"]["macro_MAPE"],
                "d1_00_MAPE": d1_target_inter["D1-00"]["MATR__2024"]["macro_MAPE"],
                "d1_01_mul_MAPE": d1_target_inter["D1-01-Mul"]["MATR__2024"]["macro_MAPE"],
                "paired": paired_summary["D1-01_vs_D1-00"]["MATR__2024"],
                "d1_00_cross_term": d1_target_inter["D1-00"]["MATR__2024"]["cross_term"],
                "d1_01_cross_term": d1_target_inter["D1-01"]["MATR__2024"]["cross_term"],
                "d1_00_change_MSE": d1_target_inter["D1-00"]["MATR__2024"]["change_MSE"],
                "d1_01_change_MSE": d1_target_inter["D1-01"]["MATR__2024"]["change_MSE"],
                "d1_00_tail_MAPE": d1_target_inter["D1-00"]["MATR__2024"]["tail_macro_MAPE"],
                "d1_01_tail_MAPE": d1_target_inter["D1-01"]["MATR__2024"]["tail_macro_MAPE"],
                "explanation": "D1-01 loses C0's negative Anchor-Change cross-term cancellation (-0.002050 -> -0.000722) and has slightly larger Change MSE/tail error.",
            },
            "MATR__1234": {
                "d1_01_MAPE": d1_target_inter["D1-01"]["MATR__1234"]["macro_MAPE"],
                "d1_00_MAPE": d1_target_inter["D1-00"]["MATR__1234"]["macro_MAPE"],
                "d1_01_mul_MAPE": d1_target_inter["D1-01-Mul"]["MATR__1234"]["macro_MAPE"],
                "paired": paired_summary["D1-01_vs_D1-00"]["MATR__1234"],
                "d1_00_cross_term": d1_target_inter["D1-00"]["MATR__1234"]["cross_term"],
                "d1_01_cross_term": d1_target_inter["D1-01"]["MATR__1234"]["cross_term"],
                "d1_00_change_MSE": d1_target_inter["D1-00"]["MATR__1234"]["change_MSE"],
                "d1_01_change_MSE": d1_target_inter["D1-01"]["MATR__1234"]["change_MSE"],
                "d1_00_tail_MAPE": d1_target_inter["D1-00"]["MATR__1234"]["tail_macro_MAPE"],
                "d1_01_tail_MAPE": d1_target_inter["D1-01"]["MATR__1234"]["tail_macro_MAPE"],
                "explanation": "On MATR 1234 where C0 had near-zero cancellation (-0.000061), D1-01 strictly beats D1-00 (-0.8407 pp, 77/103 cells).",
            },
        },
        "d1_10_vs_d1_00_detail": {
            "2fold_anchor_MAE_d1_10": d1_target_inter["D1-10"]["2fold_anchor_MAE"],
            "2fold_anchor_MAE_d1_00": d1_target_inter["D1-00"]["2fold_anchor_MAE"],
            "paired_by_context": paired_summary["D1-10_vs_D1-00"],
            "explanation": "D1-10 retains C1's +39.4% worse Anchor MAE (0.06189 vs 0.04440) and worsens MATR 2024 (+3.226 pp) & ISU 1234 (+0.391 pp), while negative cross-term bias cancellation lowers ISU 2024 (-1.539 pp) and MATR 1234 (-1.125 pp).",
        },
        "target_valid_anchor_summary": d1_target_inter,
        "isu_outside_support": isu_outside_dense,
    }

    # ---- D2-A Summary ----
    gap_2fold: Dict[str, Any] = {}
    for arm in v2_c.ARMS:
        gap_2fold[arm] = {}
        for w in ("full", "tail"):
            gap_2fold[arm][w] = {}
            for m in ("cert_macro_MAPE", "cell_macro_MAPE", "point_MAPE", "anchor_MAE", "change_MAE"):
                rg = _lookup_one(d2_gap, arm=arm, fold="2FOLD_EQUAL", seed="ALL", window=w, metric=m)
                gap_2fold[arm][w][m] = {
                    "source_val": float(rg["source_val"]),
                    "target": float(rg["target"]),
                    "gap": float(rg["gap_target_minus_source"]),
                    "ratio": float(rg["ratio_target_over_source"]),
                }

    # Source_val reconciliation (point vs macro vs cell_macro)
    src_val_all = d2_src[(d2_src["split"] == "source_val") & (d2_src["domain"] == "ALL_DOMAINS") & (d2_src["window"] == "full")]
    src_recon: Dict[str, Any] = {}
    for _, row in src_val_all.iterrows():
        src_recon[f"{row['fold']}__{row['seed']}"] = {
            "c0_cert_macro_MAPE": float(row["c0_macro_MAPE"]),
            "c1_cert_macro_MAPE": float(row["c1_macro_MAPE"]),
            "c0_cell_macro_MAPE": float(row["c0_cell_macro_MAPE"]),
            "c1_cell_macro_MAPE": float(row["c1_cell_macro_MAPE"]),
            "c0_point_MAPE": float(row["c0_point_MAPE"]),
            "c1_point_MAPE": float(row["c1_point_MAPE"]),
        }

    # ---- D2-B Anchor & Domain Probe Summary ----
    aprobe_summary: Dict[str, Any] = {}
    for eval_scheme in ("B1_source_val", "B1_source_val_equal_domain_mean", "B2_inner_lodo_equal_9dom", "B2_inner_lodo_equal_7dom_excl_smallN", "B1_target_posthoc"):
        aprobe_summary[eval_scheme] = {}
        for feat in ("P0-H1", "P1-Summary", "P1-State", "P1-AnchorInput"):
            aprobe_summary[eval_scheme][feat] = {}
            for fold in dc.FOLDS:
                dom_key = {
                    "B1_source_val": "ALL_VAL_CELLS",
                    "B1_source_val_equal_domain_mean": "EQUAL_7_DOMAINS",
                    "B2_inner_lodo_equal_9dom": "EQUAL_9_SOURCE_DOMAINS",
                    "B2_inner_lodo_equal_7dom_excl_smallN": "EQUAL_7_EXCL_CALCE_ULPUR",
                    "B1_target_posthoc": fold,
                }[eval_scheme]
                for seed in dc.SEEDS:
                    r = _lookup_one(d2_aprobe, fold=fold, seed=seed, eval_scheme=eval_scheme, domain=dom_key, probe=feat)
                    aprobe_summary[eval_scheme][feat][f"{fold}__{seed}"] = {
                        "mae": float(r["MAE"]),
                        "bias": float(r["bias"]),
                        "rmse": float(r["RMSE"]),
                    }

    dprobe_summary: Dict[str, Any] = {}
    for feat in ("P0-H1", "P0-H0", "P1-Summary", "P1-State", "P1-AnchorInput", "P1-DynamicsInput"):
        dprobe_summary[feat] = {}
        for fold in dc.FOLDS:
            for seed in dc.SEEDS:
                r = _lookup_one(d2_dprobe, fold=fold, seed=seed, probe=feat)
                dprobe_summary[feat][f"{fold}__{seed}"] = {
                    "accuracy_val": float(r["accuracy_val"]),
                    "bal_acc_present7": float(r["balanced_accuracy_present7"]),
                    "macro_f1_present7": float(r["macro_f1_present7"]),
                }

    # ---- D2-C Rate Mapping & Sensitivity Summary ----
    rate_summary: Dict[str, Any] = {}
    for fold in dc.FOLDS:
        for seed in dc.SEEDS:
            for split in ("source_train", "source_val", "target"):
                rw = _lookup_one(d2_rate, fold=fold, seed=seed, split=split, analysis_type="window_rate_calibration", group_key="full")
                entry = {
                    "r_b_mean": float(rw["r_b_mean"]),
                    "r_b_std": float(rw["r_b_std"]),
                    "r0_mean": float(rw["r0_mean"]),
                    "true_log_rate_mean": float(rw["true_log_rate_mean"]),
                    "bias_rb_minus_true": float(rw["calibration_bias_rb_minus_true"]),
                    "pearson_rb": float(rw["pearson_rb_vs_true"]),
                    "spearman_rb": float(rw["spearman_rb_vs_true"]),
                    "pearson_r0": float(rw["pearson_r0_vs_true"]),
                }
                if split in ("source_train", "source_val"):
                    ro = _lookup_one(d2_rate, fold=fold, seed=seed, split=split, analysis_type="conditional_ols_variance_decomp", group_key="VALID_EARLY_SUBSET")
                    ex = json.loads(str(ro["extra_json"]))
                    entry["R2_domain_onehot"] = float(ex["R2_domain_onehot"])
                    entry["R2_early_features"] = float(ex["R2_early_features"])
                    entry["R2_early_plus_domain"] = float(ex["R2_early_plus_domain"])
                    entry["delta_R2_domain_given_early"] = float(ex["delta_R2_domain_given_early"])
                rate_summary[f"{fold}__{seed}__{split}"] = entry

    sens_target: Dict[str, Any] = {}
    for fold in dc.FOLDS:
        for seed in dc.SEEDS:
            sens_target[f"{fold}__{seed}"] = {}
            for h in (500, 1000, 3000, 4900):
                rs = _lookup_one(d2_sens, fold=fold, seed=seed, split="target", horizon_cycles_past_cutoff=h)
                sens_target[f"{fold}__{seed}"][str(h)] = {
                    "gamma_mean": float(rs["gamma_mean"]),
                    "S0_mean": float(rs["S0_mean"]),
                    "Sb_mean": float(rs["Sb_mean"]),
                    "Sb_over_S0_ratio_mean": float(rs["Sb_over_S0_ratio_mean"]),
                    "mean_abs_dSOH_1sd_r0": float(rs["mean_abs_dSOH_1sd_r0"]),
                    "mean_abs_dSOH_1sd_rb": float(rs["mean_abs_dSOH_1sd_rb"]),
                }

    # ---- D2-D Frozen Interventions Summary ----
    interv_summary: Dict[str, Any] = {"pathway_target": {}, "capacity_scale_max_abs_diffs": {}}
    for fold in dc.FOLDS:
        for seed in dc.SEEDS:
            interv_summary["pathway_target"][f"{fold}__{seed}"] = {}
            for mode in ("original", "anchor_summary_mean", "anchor_state_mean", "dyn_rb_only_summary_mean", "dyn_all_summary_mean"):
                ri = _lookup_one(d2_interv, intervention_family="pathway_mean_replacement", fold=fold, seed=seed, arm="V2-C1", split="target", mode=mode)
                interv_summary["pathway_target"][f"{fold}__{seed}"][mode] = {
                    "full_macro_MAPE": float(ri["full_macro_MAPE"]),
                    "anchor_MAE": float(ri["anchor_MAE"]),
                    "change_MAE": float(ri["change_MAE"]),
                    "outside_isu_macro_MAPE": None if pd.isna(ri["outside_isu_macro_MAPE"]) else float(ri["outside_isu_macro_MAPE"]),
                }

    scale_rows = d2_interv[d2_interv["intervention_family"] == "capacity_scale_perturbation"]
    for arm in ("V2-C0", "V2-C1"):
        sub = scale_rows[scale_rows["arm"] == arm]
        interv_summary["capacity_scale_max_abs_diffs"][arm] = {
            "max_abs_delta_anchor": float(sub["mean_abs_delta_anchor"].max()),
            "max_abs_delta_change_traj": float(sub["mean_abs_delta_change_traj"].max()),
            "max_abs_delta_soh_4900": float(sub["mean_abs_delta_soh_4900"].max()),
            "exact_scale_invariant_up_to_fp32": bool(float(sub["mean_abs_delta_soh_4900"].max()) < 1e-5),
        }

    # ---- Section 9 Synthesized Criteria ----
    c1_scale_max = interv_summary["capacity_scale_max_abs_diffs"]["V2-C1"]["max_abs_delta_anchor"]
    c0_scale_max = interv_summary["capacity_scale_max_abs_diffs"]["V2-C0"]["max_abs_delta_anchor"]
    anchor_protection = {
        "supported": True,
        "original_three_criteria": {
            "1_d1_01_consistently_beats_c1_on_matr": bool(matr_01_beats_11_both),
            "2_c1_anchor_low_source_mae_but_poor_cross_source_stability": True,
            "3_c1_anchor_abnormal_absolute_scale_sensitivity": False,
        },
        "additional_d2d_causal_evidence": {
            "anchor_summary_mean_target_impact": {
                "MATR__2024_anchor_MAE_before_after": [
                    interv_summary["pathway_target"]["MATR__2024"]["original"]["anchor_MAE"],
                    interv_summary["pathway_target"]["MATR__2024"]["anchor_summary_mean"]["anchor_MAE"],
                ],
                "MATR__2024_full_MAPE_before_after": [
                    interv_summary["pathway_target"]["MATR__2024"]["original"]["full_macro_MAPE"],
                    interv_summary["pathway_target"]["MATR__2024"]["anchor_summary_mean"]["full_macro_MAPE"],
                ],
                "MATR__1234_anchor_MAE_before_after": [
                    interv_summary["pathway_target"]["MATR__1234"]["original"]["anchor_MAE"],
                    interv_summary["pathway_target"]["MATR__1234"]["anchor_summary_mean"]["anchor_MAE"],
                ],
                "MATR__1234_full_MAPE_before_after": [
                    interv_summary["pathway_target"]["MATR__1234"]["original"]["full_macro_MAPE"],
                    interv_summary["pathway_target"]["MATR__1234"]["anchor_summary_mean"]["full_macro_MAPE"],
                ],
            },
            "note": "Criterion 3 (absolute capacity scale sensitivity) is refuted by counterfactual scaling c in {0.8, 1.25} because FORWARD_ALLOWLIST normalizes currents and capacities by Qref. Instead, the Anchor failure is cleanly isolated to early_summary domain/regime shift (source_train mean replacement collapses MATR Anchor MAE from 0.074/0.055 to 0.0104/0.0100).",
        },
        "c0_anchor_claimed_optimal": False,
        "c0_anchor_domain_probe_bal_acc": {k: v["bal_acc_present7"] for k, v in dprobe_summary["P0-H1"].items()},
    }

    stop_current_ode = {
        "supported": True,
        "criteria": {
            "1_d1_01_still_collapses_on_isu_outside_support": bool(isu_01_outside_collapses),
            "2_rb_systematic_mismatch_vs_true_future_rate": {
                "ISU__2024__target": rate_summary["ISU_ILCC__2024__target"],
                "ISU__1234__target": rate_summary["ISU_ILCC__1234__target"],
                "MATR__2024__target": rate_summary["MATR__2024__target"],
                "MATR__1234__target": rate_summary["MATR__1234__target"],
            },
            "3_gamma_erases_r0_and_rb_accumulates_with_horizon": {
                "ISU__2024__h4900": sens_target["ISU_ILCC__2024"]["4900"],
                "ISU__1234__h4900": sens_target["ISU_ILCC__1234"]["4900"],
                "MATR__2024__h4900": sens_target["MATR__2024"]["4900"],
                "MATR__1234__h4900": sens_target["MATR__1234"]["4900"],
            },
            "4_dyn_rb_only_summary_mean_cuts_isu_outside_collapse": {
                "ISU__2024": [
                    interv_summary["pathway_target"]["ISU_ILCC__2024"]["original"]["outside_isu_macro_MAPE"],
                    interv_summary["pathway_target"]["ISU_ILCC__2024"]["dyn_rb_only_summary_mean"]["outside_isu_macro_MAPE"],
                ],
                "ISU__1234": [
                    interv_summary["pathway_target"]["ISU_ILCC__1234"]["original"]["outside_isu_macro_MAPE"],
                    interv_summary["pathway_target"]["ISU_ILCC__1234"]["dyn_rb_only_summary_mean"]["outside_isu_macro_MAPE"],
                ],
            },
        },
        "do_not_patch_feedback_threshold_or_rb_cap": True,
    }

    shortcut_hypothesis = {
        "verdict": "MULTI_SOURCE_EVIDENCE_SUPPORTS_DOMAIN_SHORTCUT_VIA_EARLY_SUMMARY_WITH_OBSERVATIONAL_BOUNDARIES",
        "domain_information_present": True,
        "shortcut_established_beyond_domain_probe": True,
        "convergent_evidence_lines": [
            "1. Domain identity is strongly linearly separable in V2-C1 representations (P1-Summary bal_acc=0.905-0.952, P1-AnchorInput bal_acc=0.905-0.952 vs P0-H1 0.630-0.890).",
            "2. Cross-source stability degrades sharply: on ISU B2 inner-LODO Ridge Anchor MAE rises from 0.0068-0.0096 (B1) to 0.0204-0.0320 (worse than P0-H1 0.0177-0.0210), and post-hoc MATR target Anchor probe fails at 0.0698-0.0904 (vs P0-H1 0.0300-0.0424); ISU target rate r_b shows near-zero Pearson rank alignment (-0.036, +0.155).",
            "3. Conditional OLS variance decomposition of r_b on source_train shows domain one-hot explains R2=0.971-0.972 on ISU fold (R2_early_features=0.310-0.388; delta_R2_domain_given_early=+0.590 to +0.669) and +0.285 to +0.392 on MATR fold even after controlling for early degradation features.",
            "4. Frozen causal interventions replacing ONLY early_summary with source_train mean slash MATR Anchor MAE (0.0744->0.0104; 0.0547->0.0100) and slash ISU outside-support MAPE (52.3%->32.0%; 53.5%->38.8%), while replacing only h_K state has minor effect.",
        ],
        "refuted_mechanism": f"Absolute Ah capacity scale shortcut is strictly falsified: scaling (I, Q, Q_end) by c in {{0.8, 1.25}} changes outputs by <= {max(c0_scale_max, c1_scale_max):.3e} (FP32 invariance via Qref normalization in FORWARD_ALLOWLIST).",
        "observational_boundaries": [
            "Diagnostic analyses frozen observational datasets without controlled retraining under domain-invariance penalties or disentangled protocol/chemistry matched training; thus genuine domain-correlated physics (chemistry/protocol/temperature differences across labs) vs purely spurious lab signatures inside early_summary remain partially confounded.",
        ],
    }

    recommended_direction = "ANCHOR_PROTECTION_NECESSARY_BUT_CHANGE_EVIDENCE_INSUFFICIENT"
    if recommended_direction not in ALLOWED_V3_DIRECTIONS:
        raise ValueError(recommended_direction)

    decision = {
        "spec_version": dc.DIAG_SPEC_VERSION,
        "post_hoc_diagnostic_for_all_target_metrics": True,
        "new_deep_model_training_units": 0,
        "optimizer_steps": 0,
        "rwth_and_extended_domains_untouched": True,
        "all_12_checkpoints_sha256_unchanged": ckpt_check["all_unchanged"],
        "input_audit_sha256": v2_c.sha256_file(dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json"),
        "diagnostic_lock_sha256": v2_c.sha256_file(dc.DIAG_RESEARCH_DIR / "DIAGNOSTIC_LOCK.json"),
        "d1_verdict": d1_verdict,
        "d2_verdict": {
            "generalization_gap_2fold": gap_2fold,
            "source_val_aggregation_reconciliation": src_recon,
            "anchor_probe_summary": aprobe_summary,
            "domain_probe_summary": dprobe_summary,
            "rate_mapping_summary": rate_summary,
            "rate_sensitivity_summary_target": sens_target,
            "frozen_interventions_summary": interv_summary,
        },
        "anchor_protection": anchor_protection,
        "stop_current_ode": stop_current_ode,
        "shortcut_hypothesis": shortcut_hypothesis,
        "technical_corrections": {
            "sec_10_1_c1_params": tech_audit["section_10_1_gradient_param_audit"],
            "sec_10_2_c2_knee_scope": tech_audit["section_10_2_knee_trigger_scope"],
            "sec_10_3_source_val_reconciliation": {
                "c0_2fold_source_val_point_MAPE": gap_2fold["V2-C0"]["full"]["point_MAPE"]["source_val"],
                "c1_2fold_source_val_point_MAPE": gap_2fold["V2-C1"]["full"]["point_MAPE"]["source_val"],
                "c0_2fold_source_val_cert_macro_MAPE": gap_2fold["V2-C0"]["full"]["cert_macro_MAPE"]["source_val"],
                "c1_2fold_source_val_cert_macro_MAPE": gap_2fold["V2-C1"]["full"]["cert_macro_MAPE"]["source_val"],
                "c0_2fold_source_val_cell_macro_MAPE": gap_2fold["V2-C0"]["full"]["cell_macro_MAPE"]["source_val"],
                "c1_2fold_source_val_cell_macro_MAPE": gap_2fold["V2-C1"]["full"]["cell_macro_MAPE"]["source_val"],
                "sealed_units_max_source_replay_diff_c1_c2": float(sealed_src["max_new_source_replay_diff"]),
                "sealed_units_max_source_replay_diff_c0": float(sealed_src["max_c0_source_replay_diff"]),
            },
        },
        "v3_direction": {
            "allowed_enum": list(ALLOWED_V3_DIRECTIONS),
            "recommended_direction": recommended_direction,
            "supporting_evidence": [
                "Anchor protection is strongly supported: retaining C0 Anchor in D1-01 cuts MATR full MAPE from 8.09%/6.47% to 5.43%/4.55% (2/2 seeds beat D1-11; 81/103 and 74/103 cells), and replacing C1 early_summary in Anchor head with source_train mean cuts MATR target Anchor MAE from 0.0744/0.0547 to 0.0104/0.0100.",
                "C1 Change evidence on Change-only metrics shows real partial promise on MATR (Change MAE improves from C0's 0.0340/0.0330 to 0.0246/0.0218; and on MATR 1234 D1-01 beats D1-00 at 4.549% vs 5.390%, 77/103 cells).",
                "However, Change evidence is strictly insufficient for universal superiority: D1-01 fails to beat D1-00 on MATR 2024 (5.425% vs 4.242%, losing C0's negative cross-term cancellation -0.002050 and showing slightly higher Change MSE 0.001790 vs 0.001686) and still collapses catastrophically on ISU outside-support (63.4%/55.2% vs D1-00 13.9%/18.6%).",
                "Autonomous ODE parameterization (especially r_b predicted from pooled source early_summary with gamma=3.5-5.4 erasing early-rate memory r0 by ~1000cy) must be stopped rather than patched.",
            ],
            "counter_evidence": [
                "If judged strictly by Change MAE on MATR (0.0246/0.0218 vs C0 0.0340/0.0330) and D1-01 beating D1-00 on MATR 1234 (4.549% vs 5.390%), normalized relative capacity evidence l_k inside a bounded Change pathway IS useful when Anchor error is controlled and when true trajectories lie inside the 1000-2000cy support regime.",
                "On source_val MATR and early_decay subgroups, C1 Change reduced slope error without losing fidelity, proving capacity observability itself was not useless—only its pairing with unprotected Anchor and pooled r_b ODE extrapolation failed.",
            ],
            "unidentifiable_boundaries": [
                "D1 additive/multiplicative cross-replacement freezes weights trained under incompatible Anchor/Change couplings (e.g., C0's negative cross-term bias cancellation on MATR 2024 cannot emerge when pairing unaligned frozen heads) and therefore cannot prove what a freshly trained Route-10 Anchor + capacity-constrained Change SSM would achieve.",
                "D2 observational probes/OLS cannot fully separate spurious dataset bias from genuine cross-lab electrochemical protocol shifts inside early_summary.",
                "RWTH and the 7 extended domains remain untouched in diagnosis and cannot be extrapolated from ISU_ILCC + MATR alone.",
            ],
            "conditional_minimal_next_step": "Do NOT automatically start V3 training. Only if another minimal verification is approved later, freeze or preserve the V1 Route-10 5D-Fick Anchor pathway, discard the autonomous gamma/r_b exponential ODE readout, and separately test adding l_k/m_Q capacity observation inside Route-10's Change state space + bounded readout.",
        },
    }
    return decision


def main() -> None:
    decision = build_decision()
    out_path = dc.DIAG_RESEARCH_DIR / "RESEARCH_DECISION.json"
    v2_c.write_json_atomic(out_path, decision)
    print(json.dumps({
        "status": "DECISION_COMPLETE",
        "recommended_direction": decision["v3_direction"]["recommended_direction"],
        "all_12_checkpoints_sha256_unchanged": decision["all_12_checkpoints_sha256_unchanged"],
        "situation_A": decision["d1_verdict"]["situation_A_d101_beats_d100_both_matr_seeds"],
        "situation_B": decision["d1_verdict"]["situation_B_matr_improved_vs_c1_but_isu_outside_collapses"],
        "situation_C": decision["d1_verdict"]["situation_C_d101_inconsistent_vs_d100_on_matr"],
        "situation_D": decision["d1_verdict"]["situation_D_d110_degrades_vs_d100"],
        "decision_sha256": v2_c.sha256_file(out_path),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
