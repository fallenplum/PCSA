"""D1: Anchor-Change Cross-Replacement Diagnosis (post-hoc offline composition + multiplicative sensitivity)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read
from scripts.signal_only_4lodo_epo import metrics as cert_metrics
from scripts.sr_psm_v2 import common as v2_c
from scripts.sr_psm_v2.diagnostics import classify_early_regime
from . import common as dc

D1_ARMS: Tuple[str, ...] = ("D1-00", "D1-11", "D1-01", "D1-10", "D1-01-Mul")


def _paired_bootstrap_ci(diffs: np.ndarray, *, seed: int = dc.BOOTSTRAP_SEED, n_boot: int = dc.BOOTSTRAP_RESAMPLES) -> Tuple[float, float]:
    vals = diffs[np.isfinite(diffs)]
    if vals.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, vals.size, size=(int(n_boot), vals.size))
    means = np.mean(vals[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


@torch.no_grad()
def _extract_c1_D_queries(
    uname: str,
    fold: str,
    seed: int,
    ckpt_path: Any,
    clean_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    model = dc.load_v2_model("V2-C1", fold, seed, ckpt_path, device)
    n = int(clean_cache["q"].shape[0])
    parts: List[np.ndarray] = []
    for s in range(0, n, v2_c.MICROBATCH):
        e = min(s + v2_c.MICROBATCH, n)
        fwd = obs_r2.extract_forward_inputs(clean_cache, slice(s, e), cutoff=100, device=device)
        out = model(fwd, cutoff=100)
        parts.append(out["dyn_out"]["D_queries"].detach().cpu().numpy().astype(np.float64))
    return np.concatenate(parts, axis=0)


def _window_masks(fold: str) -> List[Tuple[str, np.ndarray]]:
    cycles = np.arange(1, 5001, dtype=np.int64)
    masks: List[Tuple[str, np.ndarray]] = []
    for wname, (left, right) in cert_metrics.WINDOWS.items():
        wm = np.zeros((1, 5000), dtype=bool)
        wm[:, left - 1 : right] = True
        masks.append((wname, wm))
    max_sup = dc.SOURCE_SUPPORT_MAX_BY_FOLD[fold]
    wm_in = np.zeros((1, 5000), dtype=bool)
    wm_in[:, 100:max_sup] = True
    masks.append(("inside_source_support", wm_in))
    if fold == "ISU_ILCC":
        wm_o1 = np.zeros((1, 5000), dtype=bool)
        wm_o1[:, v2_c.ISU_SPARSE_SUPPORT_MAX :] = True
        masks.append(("outside_dense_past_sparse_gt3187", wm_o1))
        wm_o2 = np.zeros((1, 5000), dtype=bool)
        wm_o2[:, v2_c.ISU_DENSE_SUPPORT_MAX :] = True
        masks.append(("outside_dense_past_dense_gt3197", wm_o2))
    return masks


def run_d1() -> Dict[str, Any]:
    dc.DIAG_RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    input_audit = read(dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json")
    if input_audit.get("status") != "PASS":
        raise RuntimeError("INPUT_AUDIT must pass before running D1")

    scorer = t_r3.load_certified_scorer()
    device = v2_c.get_device()

    main_rows: List[Dict[str, Any]] = []
    win_rows: List[Dict[str, Any]] = []
    regime_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    q_coords = m_r3.QUERY_RECORDS_NP.astype(np.int64)
    # Run strictly source_val FIRST, then target (post-hoc)
    for split_name in ("source_val", "target"):
        role = "val" if split_name == "source_val" else "test"
        allow_target = split_name == "target"
        is_post_hoc = split_name == "target"

        # Cache per (fold, seed, arm) decompositions for summary & paired stats
        decomp_store: Dict[Tuple[str, int, str], Dict[str, Any]] = {}

        for fold in dc.FOLDS:
            pack = v2_c.load_fold_data(fold, role, allow_target=allow_target)
            clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=allow_target)
            regimes, _ = classify_early_regime(clean_cache)
            win_list = _window_masks(fold)

            a_true_nat = dc.to_native_f64(pack["anchor_label_encoded"])
            a_valid_mask = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true_nat) & (a_true_nat > 0.01)

            for seed in dc.SEEDS:
                u0 = f"{fold}__V2-C0__{seed}"
                u1 = f"{fold}__V2-C1__{seed}"

                if split_name == "source_val":
                    p0_path = ROOT / input_audit["predictions"][u0]["source_predictions_path"]
                    p1_path = ROOT / input_audit["predictions"][u1]["source_predictions_path"]
                else:
                    p0_path = ROOT / input_audit["predictions"][u0]["target_prediction_path"]
                    p1_path = ROOT / input_audit["predictions"][u1]["target_prediction_path"]

                with np.load(p0_path, allow_pickle=True) as z0:
                    perm0 = dc.align_indices_by_id(pack["ids"], z0["ids"], label=f"{u0}/{split_name}")
                    q0_enc = z0["queries"][perm0].astype(np.float32)
                    a0_enc = z0["anchor"][perm0].astype(np.float32)
                with np.load(p1_path, allow_pickle=True) as z1:
                    perm1 = dc.align_indices_by_id(pack["ids"], z1["ids"], label=f"{u1}/{split_name}")
                    q1_enc = z1["queries"][perm1].astype(np.float32)
                    a1_enc = z1["anchor"][perm1].astype(np.float32)

                # Native SOH [N, 128] & [N]
                H0_nat = dc.to_native_f64(q0_enc)
                H1_nat = dc.to_native_f64(q1_enc)
                a0_nat = dc.to_native_f64(a0_enc)
                a1_nat = dc.to_native_f64(a1_enc)

                delta0_nat = H0_nat - a0_nat[:, None]
                delta1_nat = H1_nat - a1_nat[:, None]

                # Legal positive a1 check for multiplicative re-anchoring
                legal_a1 = np.isfinite(a1_nat) & (a1_nat > 1e-4)
                invalid_a1_cnt = int((~legal_a1).sum())
                if invalid_a1_cnt > 0:
                    raise RuntimeError(f"Detected {invalid_a1_cnt} non-positive/near-zero a1 predictions on {u1}/{split_name}")

                D1_q_model = _extract_c1_D_queries(
                    u1,
                    fold,
                    seed,
                    ROOT / input_audit["checkpoints"][u1]["checkpoint_path"],
                    clean_cache,
                    device,
                )
                H1_mul_ratio = a0_nat[:, None] * (H1_nat / a1_nat[:, None])
                H1_mul_exp = a0_nat[:, None] * np.exp(-D1_q_model)
                mul_vs_exp_diff = float(np.max(np.abs(H1_mul_ratio - H1_mul_exp)))

                arm_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                    "D1-00": (H0_nat.copy(), a0_nat.copy()),
                    "D1-11": (H1_nat.copy(), a1_nat.copy()),
                    "D1-01": (a0_nat[:, None] + delta1_nat, a0_nat.copy()),
                    "D1-10": (a1_nat[:, None] + delta0_nat, a1_nat.copy()),
                    "D1-01-Mul": (H1_mul_ratio, a0_nat.copy()),
                }

                # Verify all 6 identity invariants explicitly
                id_checks = {
                    "max|D1-00 - H0|": float(np.max(np.abs(arm_arrays["D1-00"][0] - H0_nat))),
                    "max|D1-11 - H1|": float(np.max(np.abs(arm_arrays["D1-11"][0] - H1_nat))),
                    "max|anchor(D1-01) - a0|": float(np.max(np.abs(arm_arrays["D1-01"][1] - a0_nat))),
                    "max|change(D1-01) - delta1|": float(np.max(np.abs((arm_arrays["D1-01"][0] - arm_arrays["D1-01"][1][:, None]) - delta1_nat))),
                    "max|anchor(D1-10) - a1|": float(np.max(np.abs(arm_arrays["D1-10"][1] - a1_nat))),
                    "max|change(D1-10) - delta0|": float(np.max(np.abs((arm_arrays["D1-10"][0] - arm_arrays["D1-10"][1][:, None]) - delta0_nat))),
                }
                id_max_err = max(id_checks.values())
                if id_max_err > 1e-10:
                    raise RuntimeError(f"D1 identity check failed on {fold}/{seed}/{split_name}: {id_checks}")

                arm_dense_enc: Dict[str, np.ndarray] = {}
                arm_anc_enc: Dict[str, np.ndarray] = {}
                arm_q_nat: Dict[str, np.ndarray] = {}

                for arm in D1_ARMS:
                    q_nat, anc_nat = arm_arrays[arm]
                    q_enc = dc.to_encoded_f32(q_nat)
                    a_enc = dc.to_encoded_f32(anc_nat)
                    dense_enc = scorer.dense_from_queries(q_enc).astype(np.float32)
                    arm_dense_enc[arm] = dense_enc
                    arm_anc_enc[arm] = a_enc
                    arm_q_nat[arm] = q_nat

                    dec_full = dc.compute_decomposition(dense_enc, a_enc, pack)
                    if dec_full["max_identity_err"] > 1e-10:
                        raise RuntimeError(f"MSE identity error > 1e-10 for {arm} {fold}/{seed}/{split_name}")
                    decomp_store[(fold, seed, arm)] = dec_full

                    # Report full_cohort and valid_anchor_intersection separately
                    main_rows.append(
                        {
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "fold": fold,
                            "seed": seed,
                            "arm": arm,
                            "cohort": "full_cohort",
                            "cells": dec_full["full_cells"],
                            "points": dec_full["full_points"],
                            "full_macro_MAPE": dec_full["full_domain_macro_MAPE"],
                            "full_cell_macro_MAPE": dec_full["full_cell_macro_MAPE"],
                            "full_point_MAPE": dec_full["full_point_MAPE"],
                            "full_MAE": dec_full["full_domain_macro_MAE"],
                            "full_RMSE": dec_full["full_domain_macro_rmse"] if "full_domain_macro_rmse" in dec_full else dec_full["full_domain_macro_RMSE"],
                            "anchor_MAE": "NA (use valid_anchor_intersection)",
                            "anchor_bias": "NA",
                            "change_MAE": "NA",
                            "change_bias": "NA",
                            "slope_bias": "NA",
                            "anchor_MSE": "NA",
                            "change_MSE": "NA",
                            "cross_term": "NA",
                            "mse_identity_max_err": dec_full["max_identity_err"],
                            "identity_check_max_err": id_max_err,
                            "mul_vs_expD_max_diff": mul_vs_exp_diff if arm == "D1-01-Mul" else 0.0,
                            "invalid_a1_count": invalid_a1_cnt,
                        }
                    )
                    main_rows.append(
                        {
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "fold": fold,
                            "seed": seed,
                            "arm": arm,
                            "cohort": "valid_anchor_intersection",
                            "cells": dec_full["inter_cells"],
                            "points": dec_full["inter_points"],
                            "full_macro_MAPE": dec_full["inter_domain_macro_MAPE"],
                            "full_cell_macro_MAPE": dec_full["inter_cell_macro_MAPE"],
                            "full_point_MAPE": dec_full["inter_point_MAPE"],
                            "full_MAE": dec_full["inter_traj_MAE"],
                            "full_RMSE": dec_full["inter_traj_RMSE"],
                            "anchor_MAE": dec_full["anchor_MAE"],
                            "anchor_bias": dec_full["anchor_bias"],
                            "change_MAE": dec_full["change_MAE"],
                            "change_bias": dec_full["change_bias"],
                            "slope_bias": dec_full["slope_bias"],
                            "anchor_MSE": dec_full["anchor_MSE"],
                            "change_MSE": dec_full["change_MSE"],
                            "cross_term": dec_full["cross_term"],
                            "mse_identity_max_err": dec_full["max_identity_err"],
                            "identity_check_max_err": id_max_err,
                            "mul_vs_expD_max_diff": mul_vs_exp_diff if arm == "D1-01-Mul" else 0.0,
                            "invalid_a1_count": invalid_a1_cnt,
                        }
                    )

                    # Window rows (certified dense + inside + ISU outside)
                    for wname, wm in win_list:
                        dw = dc.compute_decomposition(dense_enc, a_enc, pack, window_mask_extra=wm)
                        win_rows.append(
                            {
                                "split": split_name,
                                "post_hoc_diagnostic": is_post_hoc,
                                "fold": fold,
                                "seed": seed,
                                "arm": arm,
                                "window": wname,
                                "full_cells": dw["full_cells"],
                                "full_points": dw["full_points"],
                                "full_macro_MAPE": dw["full_domain_macro_MAPE"],
                                "full_point_MAPE": dw["full_point_MAPE"],
                                "inter_cells": dw["inter_cells"],
                                "inter_points": dw["inter_points"],
                                "inter_cell_macro_MAPE": dw["inter_cell_macro_MAPE"],
                                "inter_point_MAPE": dw["inter_point_MAPE"],
                                "anchor_MAE": dw["anchor_MAE"],
                                "change_MAE": dw["change_MAE"],
                                "change_bias": dw["change_bias"],
                                "slope_bias": dw["slope_bias"],
                                "cross_term": dw["cross_term"],
                            }
                        )
                    if fold == "ISU_ILCC":
                        # 3rd outside-support definition: true sparse QUERY_RECORDS > 3187
                        q_nat_true = dc.to_native_f64(pack["query_targets"])
                        q_msk = (
                            np.array(pack["query_loss_mask"], dtype=bool, copy=True)
                            & (q_coords[None, :] > v2_c.ISU_SPARSE_SUPPORT_MAX)
                            & np.isfinite(q_nat_true)
                            & (q_nat_true > 0.01)
                        )
                        p_sp = dc.to_native_f64(q_enc)
                        a_sp = dc.to_native_f64(a_enc)
                        sp_full_mapes: List[float] = []
                        sp_inter_mapes, sp_amaes, sp_cmaes, sp_cbias, sp_cross = [], [], [], [], []
                        all_pts = int(q_msk.sum())
                        inter_pts = 0
                        m_inter_sp = np.zeros_like(q_msk, dtype=bool)
                        for ci in range(len(pack["ids"])):
                            mi = q_msk[ci]
                            if not mi.any():
                                continue
                            pe = p_sp[ci, mi] - q_nat_true[ci, mi]
                            sp_full_mapes.append(float(100.0 * np.mean(np.abs(pe) / q_nat_true[ci, mi])))
                            if a_valid_mask[ci]:
                                inter_pts += int(mi.sum())
                                m_inter_sp[ci] = mi
                                ea = float(a_sp[ci] - a_true_nat[ci])
                                ed = (p_sp[ci, mi] - a_sp[ci]) - (q_nat_true[ci, mi] - a_true_nat[ci])
                                sp_inter_mapes.append(sp_full_mapes[-1])
                                sp_amaes.append(abs(ea))
                                sp_cmaes.append(float(np.mean(np.abs(ed))))
                                sp_cbias.append(float(np.mean(ed)))
                                sp_cross.append(float(2.0 * ea * np.mean(ed)))
                        pt_sp_all = float(100.0 * np.mean(np.abs(p_sp[q_msk] - q_nat_true[q_msk]) / q_nat_true[q_msk])) if all_pts else float("nan")
                        pt_sp_int = float(100.0 * np.mean(np.abs(p_sp[m_inter_sp] - q_nat_true[m_inter_sp]) / q_nat_true[m_inter_sp])) if inter_pts else float("nan")
                        win_rows.append(
                            {
                                "split": split_name,
                                "post_hoc_diagnostic": is_post_hoc,
                                "fold": fold,
                                "seed": seed,
                                "arm": arm,
                                "window": "outside_true_sparse_query_gt3187",
                                "full_cells": len(sp_full_mapes),
                                "full_points": all_pts,
                                "full_macro_MAPE": float(np.mean(sp_full_mapes)) if sp_full_mapes else float("nan"),
                                "full_point_MAPE": pt_sp_all,
                                "inter_cells": len(sp_inter_mapes),
                                "inter_points": inter_pts,
                                "inter_cell_macro_MAPE": float(np.mean(sp_inter_mapes)) if sp_inter_mapes else float("nan"),
                                "inter_point_MAPE": pt_sp_int,
                                "anchor_MAE": float(np.mean(sp_amaes)) if sp_amaes else float("nan"),
                                "change_MAE": float(np.mean(sp_cmaes)) if sp_cmaes else float("nan"),
                                "change_bias": float(np.mean(sp_cbias)) if sp_cbias else float("nan"),
                                "slope_bias": "NA",
                                "cross_term": float(np.mean(sp_cross)) if sp_cross else float("nan"),
                            }
                        )
                    else:
                        for wname in ("outside_dense_past_sparse_gt3187", "outside_dense_past_dense_gt3197", "outside_true_sparse_query_gt3187"):
                            win_rows.append(
                                {
                                    "split": split_name,
                                    "post_hoc_diagnostic": is_post_hoc,
                                    "fold": fold,
                                    "seed": seed,
                                    "arm": arm,
                                    "window": wname,
                                    "full_cells": 0,
                                    "full_points": 0,
                                    "full_macro_MAPE": "NA",
                                    "full_point_MAPE": "NA",
                                    "inter_cells": 0,
                                    "inter_points": 0,
                                    "inter_cell_macro_MAPE": "NA",
                                    "inter_point_MAPE": "NA",
                                    "anchor_MAE": "NA",
                                    "change_MAE": "NA",
                                    "change_bias": "NA",
                                    "slope_bias": "NA",
                                    "cross_term": "NA",
                                }
                            )

                    # Regime rows (early regime + recovery_gt_0005 + ISU outside gt3187)
                    by_idx = {r["cell_idx"]: r for r in dec_full["inter_cell_rows"]}
                    for rname in ("significant_early_decay", "plateau_or_weak", "activation_or_incomparable", "recovery_gt_0005"):
                        if rname == "recovery_gt_0005":
                            idxs = [i for i, row in by_idx.items() if row["has_recovery"]]
                        else:
                            idxs = [i for i, rg in enumerate(regimes) if rg == rname and i in by_idx]
                        regime_rows.append(
                            {
                                "split": split_name,
                                "post_hoc_diagnostic": is_post_hoc,
                                "fold": fold,
                                "seed": seed,
                                "arm": arm,
                                "regime": rname,
                                "cells": len(idxs),
                                "points": int(sum(by_idx[i]["points"] for i in idxs)) if idxs else 0,
                                "traj_MAPE": float(np.mean([by_idx[i]["traj_MAPE"] for i in idxs])) if idxs else "NA",
                                "anchor_MAE": float(np.mean([by_idx[i]["anchor_MAE"] for i in idxs])) if idxs else "NA",
                                "change_MAE": float(np.mean([by_idx[i]["change_MAE"] for i in idxs])) if idxs else "NA",
                                "change_bias": float(np.mean([by_idx[i]["change_bias"] for i in idxs])) if idxs else "NA",
                                "slope_bias": float(np.mean([by_idx[i]["slope_bias"] for i in idxs])) if idxs else "NA",
                                "cross_term": float(np.mean([by_idx[i]["cross_term"] for i in idxs])) if idxs else "NA",
                            }
                        )

                # Paired common-cell comparisons within (split, fold, seed)
                contrasts = (
                    ("D1-01_vs_D1-00", "D1-01", "D1-00"),
                    ("D1-01_vs_D1-11", "D1-01", "D1-11"),
                    ("D1-01-Mul_vs_D1-00", "D1-01-Mul", "D1-00"),
                    ("D1-01-Mul_vs_D1-11", "D1-01-Mul", "D1-11"),
                    ("D1-10_vs_D1-00", "D1-10", "D1-00"),
                    ("D1-10_vs_D1-11", "D1-10", "D1-11"),
                )
                for cname, a_new, a_ref in contrasts:
                    rn = {r["cell_idx"]: r for r in decomp_store[(fold, seed, a_new)]["inter_cell_rows"]}
                    rr = {r["cell_idx"]: r for r in decomp_store[(fold, seed, a_ref)]["inter_cell_rows"]}
                    common_i = sorted(set(rn) & set(rr))
                    d_mape = np.asarray([rn[i]["traj_MAPE"] - rr[i]["traj_MAPE"] for i in common_i], dtype=np.float64)
                    d_cmae = np.asarray([rn[i]["change_MAE"] - rr[i]["change_MAE"] for i in common_i], dtype=np.float64)
                    d_amae = np.asarray([rn[i]["anchor_MAE"] - rr[i]["anchor_MAE"] for i in common_i], dtype=np.float64)
                    lo, hi = _paired_bootstrap_ci(d_mape)
                    paired_rows.append(
                        {
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "fold": fold,
                            "seed": seed,
                            "contrast": cname,
                            "arm_new": a_new,
                            "arm_ref": a_ref,
                            "common_cells": len(common_i),
                            "mean_diff_MAPE_pp": float(np.mean(d_mape)),
                            "median_diff_MAPE_pp": float(np.median(d_mape)),
                            "boot_ci95_low": lo,
                            "boot_ci95_high": hi,
                            "improved_cells": int(np.sum(d_mape < 0.0)),
                            "improved_cell_frac": float(np.mean(d_mape < 0.0)),
                            "mean_diff_change_MAE": float(np.mean(d_cmae)),
                            "mean_diff_anchor_MAE": float(np.mean(d_amae)),
                            "new_wins_context": bool(float(np.mean(d_mape)) < 0.0),
                        }
                    )

        # Equal-domain 2-fold summary rows per arm & cohort
        for arm in D1_ARMS:
            for cohort_lbl in ("full_cohort", "valid_anchor_intersection"):
                sub = [r for r in main_rows if r["split"] == split_name and r["arm"] == arm and r["cohort"] == cohort_lbl]
                isu_s = [r for r in sub if r["fold"] == "ISU_ILCC"]
                matr_s = [r for r in sub if r["fold"] == "MATR"]
                num_keys = ["full_macro_MAPE", "full_cell_macro_MAPE", "full_point_MAPE", "full_MAE", "full_RMSE"]
                if cohort_lbl == "valid_anchor_intersection":
                    num_keys += ["anchor_MAE", "anchor_bias", "change_MAE", "change_bias", "slope_bias", "anchor_MSE", "change_MSE", "cross_term"]
                sum_row: Dict[str, Any] = {
                    "split": split_name,
                    "post_hoc_diagnostic": is_post_hoc,
                    "fold": "2FOLD_EQUAL",
                    "seed": "ALL",
                    "arm": arm,
                    "cohort": cohort_lbl,
                    "cells": int(isu_s[0]["cells"]) + int(matr_s[0]["cells"]),
                    "points": int(isu_s[0]["points"]) + int(matr_s[0]["points"]),
                }
                for k in num_keys:
                    sum_row[k] = 0.5 * (float(np.mean([r[k] for r in isu_s])) + float(np.mean([r[k] for r in matr_s])))
                for k in ("anchor_MAE", "anchor_bias", "change_MAE", "change_bias", "slope_bias", "anchor_MSE", "change_MSE", "cross_term"):
                    if k not in sum_row:
                        sum_row[k] = "NA"
                sum_row["mse_identity_max_err"] = max(float(r["mse_identity_max_err"]) for r in sub)
                sum_row["identity_check_max_err"] = max(float(r["identity_check_max_err"]) for r in sub)
                sum_row["invalid_a1_count"] = max(int(r["invalid_a1_count"]) for r in sub)
                sum_row["mul_vs_expD_max_diff"] = max(float(r["mul_vs_expD_max_diff"]) for r in sub)
                main_rows.append(sum_row)

        # 2-fold equal-domain summary for paired contrasts (seed means -> fold equal average)
        for cname, a_new, a_ref in contrasts:
            sub = [r for r in paired_rows if r["split"] == split_name and r["contrast"] == cname]
            isu_s = [r for r in sub if r["fold"] == "ISU_ILCC"]
            matr_s = [r for r in sub if r["fold"] == "MATR"]
            paired_rows.append(
                {
                    "split": split_name,
                    "post_hoc_diagnostic": is_post_hoc,
                    "fold": "2FOLD_EQUAL",
                    "seed": "ALL",
                    "contrast": cname,
                    "arm_new": a_new,
                    "arm_ref": a_ref,
                    "common_cells": int(isu_s[0]["common_cells"]) + int(matr_s[0]["common_cells"]),
                    "mean_diff_MAPE_pp": 0.5 * (float(np.mean([r["mean_diff_MAPE_pp"] for r in isu_s])) + float(np.mean([r["mean_diff_MAPE_pp"] for r in matr_s]))),
                    "median_diff_MAPE_pp": "NA (use single fold*seed)",
                    "boot_ci95_low": "NA (never pool seeds)",
                    "boot_ci95_high": "NA (never pool seeds)",
                    "improved_cells": f"ISU:{int(isu_s[0]['improved_cells'])}/{int(isu_s[1]['improved_cells'])};MATR:{int(matr_s[0]['improved_cells'])}/{int(matr_s[1]['improved_cells'])}",
                    "improved_cell_frac": 0.5 * (float(np.mean([r["improved_cell_frac"] for r in isu_s])) + float(np.mean([r["improved_cell_frac"] for r in matr_s]))),
                    "mean_diff_change_MAE": 0.5 * (float(np.mean([r["mean_diff_change_MAE"] for r in isu_s])) + float(np.mean([r["mean_diff_change_MAE"] for r in matr_s]))),
                    "mean_diff_anchor_MAE": 0.5 * (float(np.mean([r["mean_diff_anchor_MAE"] for r in isu_s])) + float(np.mean([r["mean_diff_anchor_MAE"] for r in matr_s]))),
                    "new_wins_context": f"{sum(1 for r in sub if r['new_wins_context'])}/4",
                }
            )

    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D1_MAIN_METRICS.csv", list(main_rows[0].keys()), main_rows)
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D1_WINDOW_METRICS.csv", list(win_rows[0].keys()), win_rows)
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D1_REGIME_METRICS.csv", list(regime_rows[0].keys()), regime_rows)
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D1_PAIRED_STATISTICS.csv", list(paired_rows[0].keys()), paired_rows)

    return {
        "status": "D1_COMPLETE",
        "main_rows": len(main_rows),
        "window_rows": len(win_rows),
        "regime_rows": len(regime_rows),
        "paired_rows": len(paired_rows),
    }


def main() -> None:
    print(json.dumps(run_d1(), indent=2))


if __name__ == "__main__":
    main()
