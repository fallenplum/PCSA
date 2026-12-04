"""D2-A (Same-Aggregation Generalization Gap & Source Breakdown) + D2-B (Frozen Features, Anchor Probes, Domain Identity Probes)."""
from __future__ import annotations

import json
import pickle
from collections import Counter
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read
from scripts.signal_only_4lodo_epo import metrics as cert_metrics
from scripts.sr_psm_v2 import common as v2_c
from scripts.sr_psm_v2.ssm import compute_capacity_and_voltage_obs
from . import common as dc


def _window_masks_simple() -> List[Tuple[str, np.ndarray]]:
    out: List[Tuple[str, np.ndarray]] = []
    for wname, (left, right) in cert_metrics.WINDOWS.items():
        wm = np.zeros((1, 5000), dtype=bool)
        wm[:, left - 1 : right] = True
        out.append((wname, wm))
    return out


def _compute_cell_true_rates(pack: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute true native slope, true log-damage rate (/1000cy), and valid score length on K101..5000."""
    n = len(pack["ids"])
    y_nat = dc.to_native_f64(pack["target_encoded"])
    a_true = dc.to_native_f64(pack["anchor_label_encoded"])
    a_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
    cycles = np.arange(1, 5001, dtype=np.float64)
    s_grid = (cycles - 100.0) / 1000.0
    m_base = np.array(pack["score_mask"], dtype=bool, copy=True) & (cycles[None, :] >= 101) & np.isfinite(y_nat) & (y_nat > 0.01)

    slope_nat = np.full((n,), np.nan, dtype=np.float64)
    rate_log = np.full((n,), np.nan, dtype=np.float64)
    valid_len = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        m = m_base[i]
        valid_len[i] = int(m.sum())
        if valid_len[i] >= 2:
            slope_nat[i] = dc._safe_ols_slope(s_grid[m], y_nat[i, m])
            if a_valid[i]:
                d_true = -np.log(y_nat[i, m] / a_true[i])
                rate_log[i] = dc._safe_ols_slope(s_grid[m], d_true)
    return slope_nat, rate_log, valid_len


def _compute_early_viq_stats(clean_cache: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Compute deterministic early capacity change (dl), comparability/voltage coverage, and legal VIQ summaries."""
    n = int(clean_cache["q"].shape[0])
    fwd = obs_r2.extract_forward_inputs(clean_cache, cutoff=100, device=torch.device("cpu"))
    rv = fwd["iq_valid"].any(dim=(-1, -2))
    obs = compute_capacity_and_voltage_obs(fwd, rv, torch.zeros((n, 100, 12)))
    m_Q = obs["m_Q"].numpy()
    l_k = obs["l_k"].numpy()
    m_V = obs["m_V"].numpy()

    early_dl = np.full((n,), np.nan, dtype=np.float64)
    early_cov = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        e1 = m_Q[i, :20]
        e2 = m_Q[i, 80:100]
        early_cov[i] = float(0.5 * (e1.mean() + e2.mean()))
        if e1.mean() >= v2_c.REGIME_MIN_VALID_COVERAGE and e2.mean() >= v2_c.REGIME_MIN_VALID_COVERAGE:
            early_dl[i] = float(np.median(l_k[i, 80:100][e2]) - np.median(l_k[i, :20][e1]))

    vv_dis = clean_cache["V_visible"][:, :, 1, :]
    vm_dis = clean_cache["visible_v_mask"][:, :, 1, :]
    u_arr = clean_cache["u"]
    iq = clean_cache["iq_valid"]
    v_mean = np.zeros((n,), dtype=np.float64)
    v_span = np.zeros((n,), dtype=np.float64)
    u_p90 = np.zeros((n,), dtype=np.float64)
    for i in range(n):
        vm = vm_dis[i]
        if vm.any():
            vals = vv_dis[i][vm].astype(np.float64)
            v_mean[i] = float(np.mean(vals))
            v_span[i] = float(np.percentile(vals, 95) - np.percentile(vals, 5))
        if iq[i].any():
            u_p90[i] = float(np.percentile(np.abs(u_arr[i][iq[i]].astype(np.float64)), 90))
    return {
        "early_dl": early_dl,
        "early_mq_cov": early_cov,
        "m_Q_mean": np.mean(m_Q.astype(np.float64), axis=1),
        "m_V_mean": np.mean(m_V.astype(np.float64), axis=1),
        "Qref": np.asarray(clean_cache["Qref"], dtype=np.float64),
        "V_mean": v_mean,
        "V_span": v_span,
        "u_abs_p90": u_p90,
    }


def run_d2a_audits(input_audit: Mapping[str, Any]) -> Dict[str, Any]:
    """D2-A: Same-aggregation Generalization Gap + Source-Val / Source-Train per-domain/window breakdown."""
    scorer = t_r3.load_certified_scorer()
    win_masks = _window_masks_simple()

    gap_rows: List[Dict[str, Any]] = []
    src_rows: List[Dict[str, Any]] = []

    # Descriptive stats for source_train & source_val per domain
    for fold in dc.FOLDS:
        for role, split_lbl in (("train", "source_train"), ("val", "source_val")):
            pack = v2_c.load_fold_data(fold, role, allow_target=False)
            clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=False)
            estats = _compute_early_viq_stats(clean_cache)
            sl_nat, r_log, vlen = _compute_cell_true_rates(pack)
            doms = np.asarray(pack["domains"]).astype(str)
            for dom in sorted(set(doms)):
                dm = doms == dom
                dl_v = estats["early_dl"][dm]
                rl_v = r_log[dm]
                sn_v = sl_nat[dm]
                src_rows.append(
                    {
                        "fold": fold,
                        "split": split_lbl,
                        "seed": "ALL",
                        "domain": dom,
                        "window": "full",
                        "aggregation": "descriptive_stats",
                        "cells": int(dm.sum()),
                        "points": int(vlen[dm].sum()),
                        "c0_macro_MAPE": "NA",
                        "c1_macro_MAPE": "NA",
                        "diff_c1_minus_c0_macro_MAPE": "NA",
                        "c0_cell_macro_MAPE": "NA",
                        "c1_cell_macro_MAPE": "NA",
                        "diff_c1_minus_c0_cell_macro_MAPE": "NA",
                        "c0_point_MAPE": "NA",
                        "c1_point_MAPE": "NA",
                        "diff_c1_minus_c0_point_MAPE": "NA",
                        "c0_anchor_MAE": "NA",
                        "c1_anchor_MAE": "NA",
                        "c0_change_MAE": "NA",
                        "c1_change_MAE": "NA",
                        "early_dl_mean": float(np.nanmean(dl_v)) if np.isfinite(dl_v).any() else "NA",
                        "true_future_log_rate_mean": float(np.nanmean(rl_v)) if np.isfinite(rl_v).any() else "NA",
                        "true_future_slope_native_mean": float(np.nanmean(sn_v)) if np.isfinite(sn_v).any() else "NA",
                        "mean_valid_score_len": float(np.mean(vlen[dm])),
                    }
                )

    # Gap rows for V2-C0, V2-C1, V2-C2 across all windows
    for arm in v2_c.ARMS:
        arm_win_cache: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
        for fold in dc.FOLDS:
            vpack = v2_c.load_fold_data(fold, "val", allow_target=False)
            tpack = v2_c.load_fold_data(fold, "test", allow_target=True)
            for seed in dc.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                sp_path = ROOT / input_audit["predictions"][uname]["source_predictions_path"]
                tp_path = ROOT / input_audit["predictions"][uname]["target_prediction_path"]
                with np.load(sp_path, allow_pickle=True) as zv:
                    pv = dc.align_indices_by_id(vpack["ids"], zv["ids"], label=f"{uname}/val")
                    vq = zv["queries"][pv].astype(np.float32)
                    va = zv["anchor"][pv].astype(np.float32)
                vd = scorer.dense_from_queries(vq).astype(np.float32)
                with np.load(tp_path, allow_pickle=True) as zt:
                    pt = dc.align_indices_by_id(tpack["ids"], zt["ids"], label=f"{uname}/test")
                    td = zt["dense"][pt].astype(np.float32)
                    ta = zt["anchor"][pt].astype(np.float32)

                for wname, wm in win_masks:
                    dv = dc.compute_decomposition(vd, va, vpack, window_mask_extra=wm)
                    dt = dc.compute_decomposition(td, ta, tpack, window_mask_extra=wm)
                    arm_win_cache[(fold, seed, wname)] = {"val": dv, "test": dt}

                    metrics_pairs = (
                        ("cert_macro_MAPE", dv["full_domain_macro_MAPE"], dt["full_domain_macro_MAPE"]),
                        ("cell_macro_MAPE", dv["full_cell_macro_MAPE"], dt["full_cell_macro_MAPE"]),
                        ("point_MAPE", dv["full_point_MAPE"], dt["full_point_MAPE"]),
                        ("anchor_MAE", dv["anchor_MAE"], dt["anchor_MAE"]),
                        ("change_MAE", dv["change_MAE"], dt["change_MAE"]),
                    )
                    for mname, v_val, t_val in metrics_pairs:
                        gap_rows.append(
                            {
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "window": wname,
                                "metric": mname,
                                "source_val": float(v_val),
                                "target": float(t_val),
                                "gap_target_minus_source": float(t_val - v_val),
                                "ratio_target_over_source": float(t_val / v_val) if abs(v_val) > 1e-12 else float("nan"),
                            }
                        )

        # Fold seed means and 2-fold equal-domain averages per window & metric
        for wname, _ in win_masks:
            for mname in ("cert_macro_MAPE", "cell_macro_MAPE", "point_MAPE", "anchor_MAE", "change_MAE"):
                fold_means: Dict[str, Tuple[float, float]] = {}
                for fold in dc.FOLDS:
                    sub = [r for r in gap_rows if r["arm"] == arm and r["fold"] == fold and r["window"] == wname and r["metric"] == mname and r["seed"] != "ALL"]
                    sv_m = float(np.mean([r["source_val"] for r in sub]))
                    tg_m = float(np.mean([r["target"] for r in sub]))
                    fold_means[fold] = (sv_m, tg_m)
                    gap_rows.append(
                        {
                            "arm": arm,
                            "fold": fold,
                            "seed": "ALL",
                            "window": wname,
                            "metric": mname,
                            "source_val": sv_m,
                            "target": tg_m,
                            "gap_target_minus_source": tg_m - sv_m,
                            "ratio_target_over_source": (tg_m / sv_m) if abs(sv_m) > 1e-12 else float("nan"),
                        }
                    )
                eq_sv = 0.5 * (fold_means["ISU_ILCC"][0] + fold_means["MATR"][0])
                eq_tg = 0.5 * (fold_means["ISU_ILCC"][1] + fold_means["MATR"][1])
                gap_rows.append(
                    {
                        "arm": arm,
                        "fold": "2FOLD_EQUAL",
                        "seed": "ALL",
                        "window": wname,
                        "metric": mname,
                        "source_val": eq_sv,
                        "target": eq_tg,
                        "gap_target_minus_source": eq_tg - eq_sv,
                        "ratio_target_over_source": (eq_tg / eq_sv) if abs(eq_sv) > 1e-12 else float("nan"),
                    }
                )

    # Source-val C0 vs C1 detailed domain and window breakdown
    for fold in dc.FOLDS:
        vpack = v2_c.load_fold_data(fold, "val", allow_target=False)
        doms = np.asarray(vpack["domains"]).astype(str)
        uniq_doms = sorted(set(doms))
        for seed in dc.SEEDS:
            u0 = f"{fold}__V2-C0__{seed}"
            u1 = f"{fold}__V2-C1__{seed}"
            with np.load(ROOT / input_audit["predictions"][u0]["source_predictions_path"], allow_pickle=True) as z0:
                p0 = dc.align_indices_by_id(vpack["ids"], z0["ids"], label=f"{u0}/val")
                d0 = scorer.dense_from_queries(z0["queries"][p0].astype(np.float32)).astype(np.float32)
                a0 = z0["anchor"][p0].astype(np.float32)
            with np.load(ROOT / input_audit["predictions"][u1]["source_predictions_path"], allow_pickle=True) as z1:
                p1 = dc.align_indices_by_id(vpack["ids"], z1["ids"], label=f"{u1}/val")
                d1 = scorer.dense_from_queries(z1["queries"][p1].astype(np.float32)).astype(np.float32)
                a1 = z1["anchor"][p1].astype(np.float32)

            # By source domain (full + windows)
            for wname, wm in win_masks:
                dec0_w = dc.compute_decomposition(d0, a0, vpack, window_mask_extra=wm)
                dec1_w = dc.compute_decomposition(d1, a1, vpack, window_mask_extra=wm)
                # Overall summary rows for this window (domain_equal, cell_equal, point_weighted)
                src_rows.append(
                    {
                        "fold": fold,
                        "split": "source_val",
                        "seed": seed,
                        "domain": "ALL_DOMAINS",
                        "window": wname,
                        "aggregation": "domain_equal_vs_cell_vs_point",
                        "cells": dec0_w["full_cells"],
                        "points": dec0_w["full_points"],
                        "c0_macro_MAPE": dec0_w["full_domain_macro_MAPE"],
                        "c1_macro_MAPE": dec1_w["full_domain_macro_MAPE"],
                        "diff_c1_minus_c0_macro_MAPE": dec1_w["full_domain_macro_MAPE"] - dec0_w["full_domain_macro_MAPE"],
                        "c0_cell_macro_MAPE": dec0_w["full_cell_macro_MAPE"],
                        "c1_cell_macro_MAPE": dec1_w["full_cell_macro_MAPE"],
                        "diff_c1_minus_c0_cell_macro_MAPE": dec1_w["full_cell_macro_MAPE"] - dec0_w["full_cell_macro_MAPE"],
                        "c0_point_MAPE": dec0_w["full_point_MAPE"],
                        "c1_point_MAPE": dec1_w["full_point_MAPE"],
                        "diff_c1_minus_c0_point_MAPE": dec1_w["full_point_MAPE"] - dec0_w["full_point_MAPE"],
                        "c0_anchor_MAE": dec0_w["anchor_MAE"],
                        "c1_anchor_MAE": dec1_w["anchor_MAE"],
                        "c0_change_MAE": dec0_w["change_MAE"],
                        "c1_change_MAE": dec1_w["change_MAE"],
                        "early_dl_mean": "NA",
                        "true_future_log_rate_mean": "NA",
                        "true_future_slope_native_mean": "NA",
                        "mean_valid_score_len": float(dec0_w["full_points"]) / max(dec0_w["full_cells"], 1),
                    }
                )
                for dom in uniq_doms:
                    dm = (doms == dom)[:, None] & wm
                    dc0 = dc.compute_decomposition(d0, a0, vpack, window_mask_extra=dm)
                    dc1 = dc.compute_decomposition(d1, a1, vpack, window_mask_extra=dm)
                    if dc0["full_cells"] == 0:
                        continue
                    src_rows.append(
                        {
                            "fold": fold,
                            "split": "source_val",
                            "seed": seed,
                            "domain": dom,
                            "window": wname,
                            "aggregation": "within_domain",
                            "cells": dc0["full_cells"],
                            "points": dc0["full_points"],
                            "c0_macro_MAPE": dc0["full_cell_macro_MAPE"],
                            "c1_macro_MAPE": dc1["full_cell_macro_MAPE"],
                            "diff_c1_minus_c0_macro_MAPE": dc1["full_cell_macro_MAPE"] - dc0["full_cell_macro_MAPE"],
                            "c0_cell_macro_MAPE": dc0["full_cell_macro_MAPE"],
                            "c1_cell_macro_MAPE": dc1["full_cell_macro_MAPE"],
                            "diff_c1_minus_c0_cell_macro_MAPE": dc1["full_cell_macro_MAPE"] - dc0["full_cell_macro_MAPE"],
                            "c0_point_MAPE": dc0["full_point_MAPE"],
                            "c1_point_MAPE": dc1["full_point_MAPE"],
                            "diff_c1_minus_c0_point_MAPE": dc1["full_point_MAPE"] - dc0["full_point_MAPE"],
                            "c0_anchor_MAE": dc0["anchor_MAE"],
                            "c1_anchor_MAE": dc1["anchor_MAE"],
                            "c0_change_MAE": dc0["change_MAE"],
                            "c1_change_MAE": dc1["change_MAE"],
                            "early_dl_mean": "NA",
                            "true_future_log_rate_mean": "NA",
                            "true_future_slope_native_mean": "NA",
                            "mean_valid_score_len": float(dc0["full_points"]) / max(dc0["full_cells"], 1),
                        }
                    )

    # Verify exact Section 5.1 point_MAPE checks
    def _lookup_gap(arm: str, fold: str, window: str, metric: str) -> float:
        hits = [r["source_val"] for r in gap_rows if r["arm"] == arm and r["fold"] == fold and r["seed"] == "ALL" and r["window"] == window and r["metric"] == metric]
        return float(hits[0])

    v51 = {
        "ISU_C0_src_point_MAPE": _lookup_gap("V2-C0", "ISU_ILCC", "full", "point_MAPE"),
        "ISU_C1_src_point_MAPE": _lookup_gap("V2-C1", "ISU_ILCC", "full", "point_MAPE"),
        "MATR_C0_src_point_MAPE": _lookup_gap("V2-C0", "MATR", "full", "point_MAPE"),
        "MATR_C1_src_point_MAPE": _lookup_gap("V2-C1", "MATR", "full", "point_MAPE"),
    }
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_GENERALIZATION_GAP.csv", list(gap_rows[0].keys()), gap_rows)
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_SOURCE_DOMAIN_METRICS.csv", list(src_rows[0].keys()), src_rows)
    return {"v51_check": v51, "gap_rows": len(gap_rows), "source_rows": len(src_rows)}


@torch.no_grad()
def extract_and_save_frozen_features(
    input_audit: Mapping[str, Any],
    roles_to_run: Sequence[str],
) -> Dict[str, str]:
    """Extract frozen C0 and C1 representations in eval mode strictly on clean caches."""
    dc.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    device = v2_c.get_device()
    t_r3.configure_fp32_precision(device)
    saved_paths: Dict[str, str] = {}

    for fold in dc.FOLDS:
        for role in roles_to_run:
            split_name = {"train": "source_train", "val": "source_val", "test": "target"}[role]
            allow_t = role == "test"
            pack = v2_c.load_fold_data(fold, role, allow_target=allow_t)
            clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=allow_t)
            estats = _compute_early_viq_stats(clean_cache)
            a_true_nat = dc.to_native_f64(pack["anchor_label_encoded"])
            a_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true_nat) & (a_true_nat > 0.01)
            n = int(clean_cache["q"].shape[0])

            for seed in dc.SEEDS:
                u0 = f"{fold}__V2-C0__{seed}"
                u1 = f"{fold}__V2-C1__{seed}"
                c0_model = dc.load_c0_model(fold, seed, ROOT / input_audit["checkpoints"][u0]["checkpoint_path"], device)
                c1_model = dc.load_v2_model("V2-C1", fold, seed, ROOT / input_audit["checkpoints"][u1]["checkpoint_path"], device)

                c0_H1, c0_H0, c0_a1, c0_a0 = [], [], [], []
                c1_summary, c1_hK, c1_anc_in, c1_dyn_in, c1_anc_nat = [], [], [], [], []
                c1_r0, c1_rb, c1_gam, c1_lam = [], [], [], []
                max_anc_mlp_err = 0.0

                for s in range(0, n, v2_c.MICROBATCH):
                    e = min(s + v2_c.MICROBATCH, n)
                    fwd = obs_r2.extract_forward_inputs(clean_cache, slice(s, e), cutoff=100, device=device)

                    enc0 = c0_model.encode_views(fwd)
                    out0 = c0_model.forecast_from_views(enc0, cutoff=100, return_diagnostics=True)
                    c0_H1.append(out0["H1"].detach().cpu().numpy().astype(np.float64))
                    c0_H0.append(out0["H0"].detach().cpu().numpy().astype(np.float64))
                    c0_a1.append(dc.to_native_f64(out0["a1"].detach().cpu().numpy()))
                    c0_a0.append(dc.to_native_f64(out0["a0"].detach().cpu().numpy()))

                    out1 = c1_model(fwd, cutoff=100)
                    sm1 = out1["summary_tokens"]
                    hK = out1["ssm_out"]["h_last"]
                    anc_in = sm1 + c1_model.state_to_anchor(hK)
                    anc_chk = c1_model.anchor_mlp(anc_in).squeeze(-1)
                    max_anc_mlp_err = max(max_anc_mlp_err, float(torch.max(torch.abs(anc_chk - out1["anchor"])).item()))
                    dyn_in = torch.cat((hK, sm1), dim=-1)

                    c1_summary.append(sm1.detach().cpu().numpy().astype(np.float64))
                    c1_hK.append(hK.detach().cpu().numpy().astype(np.float64))
                    c1_anc_in.append(anc_in.detach().cpu().numpy().astype(np.float64))
                    c1_dyn_in.append(dyn_in.detach().cpu().numpy().astype(np.float64))
                    c1_anc_nat.append(out1["anchor_native"].detach().cpu().numpy().astype(np.float64))
                    c1_r0.append(out1["dyn_out"]["r0"].detach().cpu().numpy().astype(np.float64))
                    c1_rb.append(out1["dyn_out"]["ode_params"]["r_b"].detach().cpu().numpy().astype(np.float64))
                    c1_gam.append(out1["dyn_out"]["ode_params"]["gamma"].detach().cpu().numpy().astype(np.float64))
                    c1_lam.append(out1["dyn_out"]["ode_params"]["Lambda"].detach().cpu().numpy().astype(np.float64))

                if max_anc_mlp_err > 1e-6:
                    raise RuntimeError(f"AnchorInput verification error {max_anc_mlp_err} on {fold}/{seed}/{split_name}")

                hK_arr = np.concatenate(c1_hK, axis=0)
                fpath = dc.FEATURES_DIR / f"{fold}__{seed}__{split_name}.npz"
                sha_f = v2_c.atomic_npz_save(
                    fpath,
                    ids=pack["ids"],
                    domains=pack["domains"],
                    anchor_true_native=a_true_nat,
                    anchor_valid=a_valid,
                    c0_H1=np.concatenate(c0_H1, axis=0),
                    c0_H0=np.concatenate(c0_H0, axis=0),
                    c0_a1_nat=np.concatenate(c0_a1, axis=0),
                    c0_a0_nat=np.concatenate(c0_a0, axis=0),
                    c1_Summary=np.concatenate(c1_summary, axis=0),
                    c1_hK=hK_arr,
                    c1_dK=hK_arr[:, 0],
                    c1_rK=hK_arr[:, 1],
                    c1_zK=hK_arr[:, 2:],
                    c1_AnchorInput=np.concatenate(c1_anc_in, axis=0),
                    c1_DynamicsInput=np.concatenate(c1_dyn_in, axis=0),
                    c1_anchor_nat=np.concatenate(c1_anc_nat, axis=0),
                    c1_r0=np.concatenate(c1_r0, axis=0),
                    c1_r_b=np.concatenate(c1_rb, axis=0),
                    c1_gamma=np.concatenate(c1_gam, axis=0),
                    c1_Lambda=np.concatenate(c1_lam, axis=0),
                    early_dl=estats["early_dl"],
                    early_mq_cov=estats["early_mq_cov"],
                    m_Q_mean=estats["m_Q_mean"],
                    m_V_mean=estats["m_V_mean"],
                    Qref=estats["Qref"],
                    V_mean=estats["V_mean"],
                    V_span=estats["V_span"],
                    u_abs_p90=estats["u_abs_p90"],
                )
                saved_paths[f"{fold}__{seed}__{split_name}"] = sha_f
    return saved_paths


def _eval_anchor_stats(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "RMSE": float(np.sqrt(np.mean(err**2))),
    }


def run_d2b_probes(input_audit: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract source features -> fit & seal B1/B2 & Domain probes strictly on source -> post-hoc eval target probes."""
    # Step 1: Extract features STRICTLY on source_train and source_val first
    feat_hashes_src = extract_and_save_frozen_features(input_audit, ("train", "val"))

    anchor_specs = (
        ("P0-H1", "V2-C0", "c0_H1"),
        ("P1-Summary", "V2-C1", "c1_Summary"),
        ("P1-State", "V2-C1", "c1_hK"),
        ("P1-AnchorInput", "V2-C1", "c1_AnchorInput"),
    )
    domain_specs = (
        ("P0-H1", "V2-C0", "c0_H1"),
        ("P0-H0", "V2-C0", "c0_H0"),
        ("P1-Summary", "V2-C1", "c1_Summary"),
        ("P1-State", "V2-C1", "c1_hK"),
        ("P1-AnchorInput", "V2-C1", "c1_AnchorInput"),
        ("P1-DynamicsInput", "V2-C1", "c1_DynamicsInput"),
    )

    anchor_rows: List[Dict[str, Any]] = []
    domain_rows: List[Dict[str, Any]] = []
    sealed_probes: Dict[Tuple[str, int, str], Any] = {}

    for fold in dc.FOLDS:
        for seed in dc.SEEDS:
            with np.load(dc.FEATURES_DIR / f"{fold}__{seed}__source_train.npz", allow_pickle=True) as ztr, np.load(
                dc.FEATURES_DIR / f"{fold}__{seed}__source_val.npz", allow_pickle=True
            ) as zva:
                ftr = {k: ztr[k] for k in ztr.files}
                fva = {k: zva[k] for k in zva.files}

            mtr = np.asarray(ftr["anchor_valid"], dtype=bool)
            mva = np.asarray(fva["anchor_valid"], dtype=bool)
            ytr = ftr["anchor_true_native"][mtr]
            yva = fva["anchor_true_native"][mva]
            dtr_anc = ftr["domains"][mtr].astype(str)
            dva_anc = fva["domains"][mva].astype(str)
            dtr_all = ftr["domains"].astype(str)
            dva_all = fva["domains"].astype(str)

            # Original frozen model anchor head baselines on source_val
            for head_name, head_arm, pred_key in (("C0_Head_Original", "V2-C0", "c0_a1_nat"), ("C1_Head_Original", "V2-C1", "c1_anchor_nat")):
                st = _eval_anchor_stats(fva[pred_key][mva], yva)
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": head_name,
                        "source_arm": head_arm,
                        "eval_scheme": "B1_source_val",
                        "domain": "ALL_VAL_CELLS",
                        "post_hoc_diagnostic": False,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(mva.sum()),
                        "MAE": st["MAE"],
                        "bias": st["bias"],
                        "RMSE": st["RMSE"],
                        "note": "Original frozen model Anchor head on clean val",
                    }
                )

            # Ridge Anchor Probes (B1 & B2)
            for pname, sarm, fkey in anchor_specs:
                Xtr = ftr[fkey][mtr]
                Xva = fva[fkey][mva]
                scaler = StandardScaler()
                Xtr_s = scaler.fit_transform(Xtr)
                Xva_s = scaler.transform(Xva)
                reg = Ridge(alpha=dc.RIDGE_ALPHA, fit_intercept=True)
                reg.fit(Xtr_s, ytr)
                sealed_probes[(fold, seed, pname)] = (scaler, reg)

                pva = reg.predict(Xva_s)
                st_all = _eval_anchor_stats(pva, yva)
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": pname,
                        "source_arm": sarm,
                        "eval_scheme": "B1_source_val",
                        "domain": "ALL_VAL_CELLS",
                        "post_hoc_diagnostic": False,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(mva.sum()),
                        "MAE": st_all["MAE"],
                        "bias": st_all["bias"],
                        "RMSE": st_all["RMSE"],
                        "note": f"Ridge(alpha={dc.RIDGE_ALPHA}) fit on source_train",
                    }
                )
                dom_maes_b1 = []
                for dom in sorted(set(dva_anc)):
                    dm = dva_anc == dom
                    st_d = _eval_anchor_stats(pva[dm], yva[dm])
                    dom_maes_b1.append(st_d["MAE"])
                    anchor_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "probe": pname,
                            "source_arm": sarm,
                            "eval_scheme": "B1_source_val_by_domain",
                            "domain": dom,
                            "post_hoc_diagnostic": False,
                            "backbone_exposed_to_source_train": True,
                            "cells": int(dm.sum()),
                            "MAE": st_d["MAE"],
                            "bias": st_d["bias"],
                            "RMSE": st_d["RMSE"],
                            "note": "Per-domain source_val Ridge evaluation",
                        }
                    )
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": pname,
                        "source_arm": sarm,
                        "eval_scheme": "B1_source_val_equal_domain_mean",
                        "domain": "EQUAL_7_DOMAINS",
                        "post_hoc_diagnostic": False,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(mva.sum()),
                        "MAE": float(np.mean(dom_maes_b1)),
                        "bias": st_all["bias"],
                        "RMSE": st_all["RMSE"],
                        "note": "Equal-weighted mean across 7 source_val domains",
                    }
                )

                # B2: Inner leave-one-source-dataset-out within source_train
                uniq_tr_doms = sorted(set(dtr_anc))
                b2_dom_maes: Dict[str, float] = {}
                b2_preds_all = np.zeros_like(ytr)
                for held_dom in uniq_tr_doms:
                    m_ho = dtr_anc == held_dom
                    m_fit = ~m_ho
                    sc_i = StandardScaler()
                    X_fit = sc_i.fit_transform(Xtr[m_fit])
                    X_ho = sc_i.transform(Xtr[m_ho])
                    rg_i = Ridge(alpha=dc.RIDGE_ALPHA, fit_intercept=True)
                    rg_i.fit(X_fit, ytr[m_fit])
                    p_ho = rg_i.predict(X_ho)
                    b2_preds_all[m_ho] = p_ho
                    st_ho = _eval_anchor_stats(p_ho, ytr[m_ho])
                    b2_dom_maes[held_dom] = st_ho["MAE"]
                    anchor_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "probe": pname,
                            "source_arm": sarm,
                            "eval_scheme": "B2_inner_lodo_by_domain",
                            "domain": held_dom,
                            "post_hoc_diagnostic": False,
                            "backbone_exposed_to_source_train": True,
                            "cells": int(m_ho.sum()),
                            "MAE": st_ho["MAE"],
                            "bias": st_ho["bias"],
                            "RMSE": st_ho["RMSE"],
                            "note": "Inner leave-one-source-out Ridge readout stability (frozen backbone already trained on all 9 source domains)",
                        }
                    )
                st_b2_all = _eval_anchor_stats(b2_preds_all, ytr)
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": pname,
                        "source_arm": sarm,
                        "eval_scheme": "B2_inner_lodo_equal_9dom",
                        "domain": "EQUAL_9_SOURCE_DOMAINS",
                        "post_hoc_diagnostic": False,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(mtr.sum()),
                        "MAE": float(np.mean(list(b2_dom_maes.values()))),
                        "bias": st_b2_all["bias"],
                        "RMSE": st_b2_all["RMSE"],
                        "note": "Equal-domain mean across all 9 source_train domains (backbone exposed to source_train)",
                    }
                )
                excl_small = [v for k, v in b2_dom_maes.items() if k not in ("CALCE", "UL_PUR")]
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": pname,
                        "source_arm": sarm,
                        "eval_scheme": "B2_inner_lodo_equal_7dom_excl_smallN",
                        "domain": "EQUAL_7_EXCL_CALCE_ULPUR",
                        "post_hoc_diagnostic": False,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(sum((dtr_anc == k).sum() for k in b2_dom_maes if k not in ("CALCE", "UL_PUR"))),
                        "MAE": float(np.mean(excl_small)),
                        "bias": "NA",
                        "RMSE": "NA",
                        "note": "Equal-domain mean across 7 source domains excluding CALCE (n=5) and UL_PUR (n=2)",
                    }
                )

            # Domain Identity Probes (fit on source_train 9 classes -> eval on source_val 7 present classes)
            tr_counts = dict(sorted(Counter(dtr_all.tolist()).items()))
            va_counts = dict(sorted(Counter(dva_all.tolist()).items()))
            present_va_classes = sorted(va_counts.keys())
            all_classes = sorted(tr_counts.keys())
            absent_va_classes = sorted(set(all_classes) - set(present_va_classes))

            for pname, sarm, fkey in domain_specs:
                sc_d = StandardScaler()
                Xtr_d = sc_d.fit_transform(ftr[fkey])
                Xva_d = sc_d.transform(fva[fkey])
                clf = LogisticRegression(C=dc.LOGREG_C, solver="lbfgs", max_iter=2000, random_state=2024)
                clf.fit(Xtr_d, dtr_all)
                pred_va = clf.predict(Xva_d)

                # Evaluate strictly on the 7 classes actually present in source_val
                bal_acc = float(balanced_accuracy_score(dva_all, pred_va))
                macro_f1_present7 = float(f1_score(dva_all, pred_va, labels=present_va_classes, average="macro", zero_division=0))
                acc = float(np.mean(pred_va == dva_all))
                mispred_absent = int(sum(1 for p in pred_va if str(p) in absent_va_classes))
                cm = confusion_matrix(dva_all, pred_va, labels=all_classes)

                domain_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": pname,
                        "source_arm": sarm,
                        "feature_dim": int(ftr[fkey].shape[1]),
                        "train_cells": int(len(dtr_all)),
                        "val_cells": int(len(dva_all)),
                        "train_classes": len(all_classes),
                        "val_present_classes": len(present_va_classes),
                        "absent_val_classes": ",".join(absent_va_classes),
                        "accuracy_val": acc,
                        "balanced_accuracy_present7": bal_acc,
                        "macro_f1_present7": macro_f1_present7,
                        "mispredicted_into_absent_classes": mispred_absent,
                        "train_class_counts_json": json.dumps(tr_counts, sort_keys=True),
                        "val_class_counts_json": json.dumps(va_counts, sort_keys=True),
                        "confusion_matrix_labels": ",".join(all_classes),
                        "confusion_matrix_json": json.dumps(cm.tolist()),
                        "limitation_note": "CALCE (n_tr=5) & UL_PUR (n_tr=2) have 0 validation cells; macro_f1 & balanced_accuracy evaluated over the 7 present val domains only; high classification accuracy alone does not prove shortcut learning.",
                    }
                )

    # Probe Seal before touching target features
    probe_pkl_path = dc.DIAG_CACHE_DIR / "sealed_ridge_probes.pkl"
    with probe_pkl_path.open("wb") as f:
        pickle.dump(sealed_probes, f)
    probe_seal_doc = {
        "spec_version": dc.DIAG_SPEC_VERSION,
        "status": "PROBES_SEALED_SOURCE_ONLY",
        "ridge_alpha": dc.RIDGE_ALPHA,
        "probes_pickle_sha256": v2_c.sha256_file(probe_pkl_path),
        "source_feature_hashes": feat_hashes_src,
    }
    v2_c.write_json_atomic(dc.DIAG_CACHE_DIR / "PROBE_SEAL.json", probe_seal_doc)

    # Step 2: ONLY after Probe Seal, extract target clean features & evaluate sealed B1 probes (post-hoc)
    extract_and_save_frozen_features(input_audit, ("test",))
    for fold in dc.FOLDS:
        for seed in dc.SEEDS:
            with np.load(dc.FEATURES_DIR / f"{fold}__{seed}__target.npz", allow_pickle=True) as zt:
                ft = {k: zt[k] for k in zt.files}
            mt = np.asarray(ft["anchor_valid"], dtype=bool)
            yt = ft["anchor_true_native"][mt]
            for head_name, head_arm, pred_key in (("C0_Head_Original", "V2-C0", "c0_a1_nat"), ("C1_Head_Original", "V2-C1", "c1_anchor_nat")):
                st = _eval_anchor_stats(ft[pred_key][mt], yt)
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": head_name,
                        "source_arm": head_arm,
                        "eval_scheme": "B1_target_posthoc",
                        "domain": fold,
                        "post_hoc_diagnostic": True,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(mt.sum()),
                        "MAE": st["MAE"],
                        "bias": st["bias"],
                        "RMSE": st["RMSE"],
                        "note": "Original frozen model Anchor head on clean target (post-hoc)",
                    }
                )
            for pname, sarm, fkey in anchor_specs:
                scaler, reg = sealed_probes[(fold, seed, pname)]
                pt = reg.predict(scaler.transform(ft[fkey][mt]))
                st_t = _eval_anchor_stats(pt, yt)
                anchor_rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "probe": pname,
                        "source_arm": sarm,
                        "eval_scheme": "B1_target_posthoc",
                        "domain": fold,
                        "post_hoc_diagnostic": True,
                        "backbone_exposed_to_source_train": True,
                        "cells": int(mt.sum()),
                        "MAE": st_t["MAE"],
                        "bias": st_t["bias"],
                        "RMSE": st_t["RMSE"],
                        "note": "Sealed source-train Ridge probe evaluated post-hoc on clean target",
                    }
                )

    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_ANCHOR_PROBE.csv", list(anchor_rows[0].keys()), anchor_rows)
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_DOMAIN_PROBE.csv", list(domain_rows[0].keys()), domain_rows)
    return {
        "status": "D2_PROBES_COMPLETE",
        "anchor_probe_rows": len(anchor_rows),
        "domain_probe_rows": len(domain_rows),
        "probe_seal_sha256": probe_seal_doc["probes_pickle_sha256"],
    }


def main() -> None:
    audit = read(dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json")
    d2a_res = run_d2a_audits(audit)
    d2b_res = run_d2b_probes(audit)
    print(json.dumps({"d2a": d2a_res, "d2b": d2b_res}, indent=2))


if __name__ == "__main__":
    main()
