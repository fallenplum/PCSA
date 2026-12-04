"""D2-C (Rate Mapping & Long-Horizon Sensitivity), D2-D (Frozen Interventions), and Section 10 Audits."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read
from scripts.signal_only_4lodo_epo import metrics as cert_metrics
from scripts.sr_psm_v2 import common as v2_c
from scripts.sr_psm_v2.diagnostics import classify_early_regime, _detect_piecewise_knee
from scripts.sr_psm_v2.dynamics import integrate_autonomous_ode_script
from scripts.sr_psm_v2.model import SRPSMModel
from scripts.sr_psm_v2.ssm import compute_capacity_and_voltage_obs
from . import common as dc


def _corr_pair(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 3 or np.std(x[m]) <= 1e-12 or np.std(y[m]) <= 1e-12:
        return float("nan"), float("nan"), n
    pr = float(stats.pearsonr(x[m], y[m]).statistic)
    sr = float(stats.spearmanr(x[m], y[m]).statistic)
    return pr, sr, n


def _ols_r2(X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """Fit OLS with intercept and return (R^2, residuals)."""
    A = np.column_stack([np.ones((len(y), 1), dtype=np.float64), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ beta
    res = y - pred
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(res**2) / sst) if sst > 1e-12 else 0.0
    return r2, res


def _compute_window_log_rates(pack: Mapping[str, np.ndarray], left: int, right: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute true log-damage OLS slope D_true(s) = -log(H_true(s)/H_anchor) in [left, right] (per 1000 cycles)."""
    n = len(pack["ids"])
    y_nat = dc.to_native_f64(pack["target_encoded"])
    a_true = dc.to_native_f64(pack["anchor_label_encoded"])
    a_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
    cycles = np.arange(1, 5001, dtype=np.float64)
    s_grid = (cycles - 100.0) / 1000.0
    wm = (cycles[None, :] >= left) & (cycles[None, :] <= right)
    m_base = np.array(pack["score_mask"], dtype=bool, copy=True) & wm & np.isfinite(y_nat) & (y_nat > 0.01)

    rates = np.full((n,), np.nan, dtype=np.float64)
    has_win = np.zeros((n,), dtype=bool)
    for i in range(n):
        m = m_base[i]
        if a_valid[i] and int(m.sum()) >= 2:
            d_true = -np.log(y_nat[i, m] / a_true[i])
            rates[i] = dc._safe_ols_slope(s_grid[m], d_true)
            has_win[i] = np.isfinite(rates[i])
    return rates, has_win


def run_d2c_rates_and_sensitivity() -> Dict[str, Any]:
    """D2-C: Rate calibration across windows/domains/regimes, conditional OLS variance decomposition, and ODE sensitivity."""
    rate_rows: List[Dict[str, Any]] = []
    sens_rows: List[Dict[str, Any]] = []

    for fold in dc.FOLDS:
        for role, split_name in (("train", "source_train"), ("val", "source_val"), ("test", "target")):
            allow_t = role == "test"
            is_post_hoc = role == "test"
            pack = v2_c.load_fold_data(fold, role, allow_target=allow_t)
            clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=allow_t)
            regimes, _ = classify_early_regime(clean_cache)
            reg_arr = np.asarray(regimes)

            win_rates: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for wname, (left, right) in cert_metrics.WINDOWS.items():
                win_rates[wname] = _compute_window_log_rates(pack, left, right)

            for seed in dc.SEEDS:
                with np.load(dc.FEATURES_DIR / f"{fold}__{seed}__{split_name}.npz", allow_pickle=True) as zf:
                    ft = {k: zf[k] for k in zf.files}
                rb = ft["c1_r_b"].astype(np.float64)
                r0 = ft["c1_r0"].astype(np.float64)
                rK = ft["c1_rK"].astype(np.float64)
                dK = ft["c1_dK"].astype(np.float64)
                gam = ft["c1_gamma"].astype(np.float64)
                anc_nat = ft["c1_anchor_nat"].astype(np.float64)
                doms = ft["domains"].astype(str)
                early_dl = ft["early_dl"].astype(np.float64)
                mq_m = ft["m_Q_mean"].astype(np.float64)
                mv_m = ft["m_V_mean"].astype(np.float64)
                log_qref = np.log(np.maximum(ft["Qref"].astype(np.float64), 1e-8))

                # 1. Across fixed windows
                for wname, (rt_w, hw_w) in win_rates.items():
                    pr_rb, sr_rb, cnt = _corr_pair(rb[hw_w], rt_w[hw_w])
                    pr_r0, sr_r0, _ = _corr_pair(r0[hw_w], rt_w[hw_w])
                    pr_rk, sr_rk, _ = _corr_pair(rK[hw_w], rt_w[hw_w])
                    cal_bias = float(np.mean(rb[hw_w] - rt_w[hw_w])) if cnt > 0 else float("nan")
                    cal_mae = float(np.mean(np.abs(rb[hw_w] - rt_w[hw_w]))) if cnt > 0 else float("nan")
                    rate_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "analysis_type": "window_rate_calibration",
                            "group_key": wname,
                            "cells_total": int(len(rb)),
                            "cells_valid_window": cnt,
                            "window_coverage": float(cnt / max(len(rb), 1)),
                            "r_b_mean": float(np.mean(rb)),
                            "r_b_std": float(np.std(rb)),
                            "r0_mean": float(np.mean(r0)),
                            "true_log_rate_mean": float(np.mean(rt_w[hw_w])) if cnt > 0 else "NA",
                            "calibration_bias_rb_minus_true": cal_bias,
                            "calibration_mae_rb_vs_true": cal_mae,
                            "pearson_rb_vs_true": pr_rb,
                            "spearman_rb_vs_true": sr_rb,
                            "pearson_r0_vs_true": pr_r0,
                            "spearman_r0_vs_true": sr_r0,
                            "pearson_rK_vs_true": pr_rk,
                            "spearman_rK_vs_true": sr_rk,
                            "extra_json": "{}",
                            "note": "Rate calibration diagnostic on fixed window; r_b is log-damage rate (/1000cy)",
                        }
                    )

                # 2. Full-window breakdown by regime & by domain
                rt_full, hw_full = win_rates["full"]
                for rname in ("significant_early_decay", "plateau_or_weak", "activation_or_incomparable"):
                    rm = hw_full & (reg_arr == rname)
                    pr_rb, sr_rb, cnt = _corr_pair(rb[rm], rt_full[rm])
                    pr_r0, sr_r0, _ = _corr_pair(r0[rm], rt_full[rm])
                    rate_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "analysis_type": "regime_rate_calibration_full",
                            "group_key": rname,
                            "cells_total": int((reg_arr == rname).sum()),
                            "cells_valid_window": cnt,
                            "window_coverage": float(cnt / max(int((reg_arr == rname).sum()), 1)),
                            "r_b_mean": float(np.mean(rb[reg_arr == rname])) if (reg_arr == rname).any() else "NA",
                            "r_b_std": float(np.std(rb[reg_arr == rname])) if (reg_arr == rname).any() else "NA",
                            "r0_mean": float(np.mean(r0[reg_arr == rname])) if (reg_arr == rname).any() else "NA",
                            "true_log_rate_mean": float(np.mean(rt_full[rm])) if cnt > 0 else "NA",
                            "calibration_bias_rb_minus_true": float(np.mean(rb[rm] - rt_full[rm])) if cnt > 0 else "NA",
                            "calibration_mae_rb_vs_true": float(np.mean(np.abs(rb[rm] - rt_full[rm]))) if cnt > 0 else "NA",
                            "pearson_rb_vs_true": pr_rb,
                            "spearman_rb_vs_true": sr_rb,
                            "pearson_r0_vs_true": pr_r0,
                            "spearman_r0_vs_true": sr_r0,
                            "pearson_rK_vs_true": "NA",
                            "spearman_rK_vs_true": "NA",
                            "extra_json": "{}",
                            "note": "Full-window rate calibration stratified by early regime",
                        }
                    )

                for dom in sorted(set(doms)):
                    dm_all = doms == dom
                    dm = dm_all & hw_full
                    pr_rt, sr_rt, cnt = _corr_pair(rb[dm], rt_full[dm])
                    pr_dl, sr_dl, cnt_dl = _corr_pair(rb[dm_all], early_dl[dm_all])
                    pr_qr, sr_qr, _ = _corr_pair(rb[dm_all], log_qref[dm_all])
                    rate_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "analysis_type": "domain_within_corr_full",
                            "group_key": dom,
                            "cells_total": int(dm_all.sum()),
                            "cells_valid_window": cnt,
                            "window_coverage": float(cnt / max(int(dm_all.sum()), 1)),
                            "r_b_mean": float(np.mean(rb[dm_all])),
                            "r_b_std": float(np.std(rb[dm_all])),
                            "r0_mean": float(np.mean(r0[dm_all])),
                            "true_log_rate_mean": float(np.mean(rt_full[dm])) if cnt > 0 else "NA",
                            "calibration_bias_rb_minus_true": float(np.mean(rb[dm] - rt_full[dm])) if cnt > 0 else "NA",
                            "calibration_mae_rb_vs_true": float(np.mean(np.abs(rb[dm] - rt_full[dm]))) if cnt > 0 else "NA",
                            "pearson_rb_vs_true": pr_rt,
                            "spearman_rb_vs_true": sr_rt,
                            "pearson_r0_vs_true": pr_dl,
                            "spearman_r0_vs_true": sr_dl,
                            "pearson_rK_vs_true": pr_qr,
                            "spearman_rK_vs_true": sr_qr,
                            "extra_json": json.dumps({"cols_reused": "r0=rb_vs_early_dl, rK=rb_vs_log_Qref", "cnt_dl": cnt_dl}),
                            "note": "Within-domain correlations (r0 cols store rb vs early_dl; rK cols store rb vs log_Qref)",
                        }
                    )

                # 3. Fixed OLS conditional variance decomposition on source_train (and source_val)
                if split_name in ("source_train", "source_val"):
                    valid_e = np.isfinite(early_dl)
                    X_early = np.column_stack([early_dl[valid_e], mq_m[valid_e], mv_m[valid_e], dK[valid_e], rK[valid_e]])
                    y_rb = rb[valid_e]
                    d_sub = doms[valid_e]
                    uniq_d = sorted(set(d_sub))
                    X_dom = np.column_stack([(d_sub == d).astype(np.float64) for d in uniq_d[:-1]])
                    X_qref = log_qref[valid_e, None]

                    r2_early, res_early = _ols_r2(X_early, y_rb)
                    r2_qref, _ = _ols_r2(X_qref, y_rb)
                    r2_dom, _ = _ols_r2(X_dom, y_rb)
                    r2_both, _ = _ols_r2(np.hstack([X_early, X_dom]), y_rb)
                    dom_res_means = {d: float(np.mean(res_early[d_sub == d])) for d in uniq_d}

                    # Also correlation with mid window (high coverage) and full
                    pr_e_full, sr_e_full, _ = _corr_pair(y_rb, rt_full[valid_e])
                    rate_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "post_hoc_diagnostic": False,
                            "analysis_type": "conditional_ols_variance_decomp",
                            "group_key": "VALID_EARLY_SUBSET",
                            "cells_total": int(len(rb)),
                            "cells_valid_window": int(valid_e.sum()),
                            "window_coverage": float(valid_e.mean()),
                            "r_b_mean": float(np.mean(y_rb)),
                            "r_b_std": float(np.std(y_rb)),
                            "r0_mean": float(np.mean(r0[valid_e])),
                            "true_log_rate_mean": float(np.nanmean(rt_full[valid_e])),
                            "calibration_bias_rb_minus_true": r2_early,
                            "calibration_mae_rb_vs_true": r2_dom,
                            "pearson_rb_vs_true": pr_e_full,
                            "spearman_rb_vs_true": sr_e_full,
                            "pearson_r0_vs_true": r2_qref,
                            "spearman_r0_vs_true": r2_both,
                            "pearson_rK_vs_true": r2_both - r2_early,
                            "spearman_rK_vs_true": float("nan"),
                            "extra_json": json.dumps(
                                {
                                    "R2_early_features": r2_early,
                                    "R2_log_Qref": r2_qref,
                                    "R2_domain_onehot": r2_dom,
                                    "R2_early_plus_domain": r2_both,
                                    "delta_R2_domain_given_early": r2_both - r2_early,
                                    "mean_rb_residual_after_early_ols_by_domain": dom_res_means,
                                },
                                sort_keys=True,
                            ),
                            "note": "Fixed OLS R2 decomp of r_b; extra_json holds exact R2s & per-domain residuals",
                        }
                    )

                # 4. Long-horizon sensitivity at s in {0.5, 1.0, 3.0, 4.9}
                sd_r0 = float(np.std(r0))
                sd_rb = float(np.std(rb))
                for cyc in dc.SENSITIVITY_HORIZONS_CYCLES:
                    s_val = float(cyc) / 1000.0
                    S0 = (1.0 - np.exp(-gam * s_val)) / gam
                    Sb = s_val - S0
                    D_orig = rb * Sb + r0 * S0
                    soh_orig = anc_nat * np.exp(-D_orig)

                    dD_rel_r0 = 0.10 * r0 * S0
                    dD_rel_rb = 0.10 * rb * Sb
                    dS_rel_r0 = np.abs(anc_nat * np.exp(-(D_orig + dD_rel_r0)) - soh_orig)
                    dS_rel_rb = np.abs(anc_nat * np.exp(-(D_orig + dD_rel_rb)) - soh_orig)

                    dD_sd_r0 = sd_r0 * S0
                    dD_sd_rb = sd_rb * Sb
                    dS_sd_r0 = np.abs(anc_nat * np.exp(-(D_orig + dD_sd_r0)) - soh_orig)
                    dS_sd_rb = np.abs(anc_nat * np.exp(-(D_orig + dD_sd_rb)) - soh_orig)

                    sens_rows.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "horizon_cycles_past_cutoff": cyc,
                            "s_horizon": s_val,
                            "cells": int(len(rb)),
                            "gamma_mean": float(np.mean(gam)),
                            "r0_mean": float(np.mean(r0)),
                            "r0_std": sd_r0,
                            "r_b_mean": float(np.mean(rb)),
                            "r_b_std": sd_rb,
                            "S0_mean": float(np.mean(S0)),
                            "S0_median": float(np.median(S0)),
                            "S0_p95": float(np.percentile(S0, 95)),
                            "Sb_mean": float(np.mean(Sb)),
                            "Sb_median": float(np.median(Sb)),
                            "Sb_p95": float(np.percentile(Sb, 95)),
                            "Sb_over_S0_ratio_mean": float(np.mean(Sb / np.maximum(S0, 1e-12))),
                            "mean_abs_dD_rel10_r0": float(np.mean(dD_rel_r0)),
                            "mean_abs_dD_rel10_rb": float(np.mean(dD_rel_rb)),
                            "mean_abs_dSOH_rel10_r0": float(np.mean(dS_rel_r0)),
                            "mean_abs_dSOH_rel10_rb": float(np.mean(dS_rel_rb)),
                            "mean_abs_dSOH_1sd_r0": float(np.mean(dS_sd_r0)),
                            "mean_abs_dSOH_1sd_rb": float(np.mean(dS_sd_rb)),
                            "history_gamma_rb_evolution_available": False,
                        }
                    )

    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_RATE_MAPPING.csv", list(rate_rows[0].keys()), rate_rows)
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_RATE_SENSITIVITY.csv", list(sens_rows[0].keys()), sens_rows)
    return {"rate_rows": len(rate_rows), "sens_rows": len(sens_rows)}


@torch.no_grad()
def _eval_c1_pathway_interventions(
    input_audit: Mapping[str, Any],
    scorer: Any,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run 7 isolated frozen representation pathway interventions strictly using source_train means."""
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    modes = (
        "original",
        "anchor_state_mean",
        "anchor_summary_mean",
        "dyn_all_state_mean",
        "dyn_all_summary_mean",
        "dyn_rb_only_state_mean",
        "dyn_rb_only_summary_mean",
    )

    for fold in dc.FOLDS:
        for seed in dc.SEEDS:
            u1 = f"{fold}__V2-C1__{seed}"
            model = dc.load_v2_model("V2-C1", fold, seed, ROOT / input_audit["checkpoints"][u1]["checkpoint_path"], device)
            with np.load(dc.FEATURES_DIR / f"{fold}__{seed}__source_train.npz", allow_pickle=True) as ztr:
                hK_mean_t = torch.tensor(np.mean(ztr["c1_hK"], axis=0), device=device, dtype=torch.float32).unsqueeze(0)
                sm_mean_t = torch.tensor(np.mean(ztr["c1_Summary"], axis=0), device=device, dtype=torch.float32).unsqueeze(0)

            ds = model.dynamics.ds_k100
            qidx = model.dynamics._cpu_meshes[100][1]

            for role, split_name in (("val", "source_val"), ("test", "target")):
                allow_t = role == "test"
                is_post_hoc = role == "test"
                pack = v2_c.load_fold_data(fold, role, allow_target=allow_t)
                clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=allow_t)
                n = int(clean_cache["q"].shape[0])

                # Precompute original outputs across microbatches
                orig_parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("anchor_nat", "rb", "gam", "soh_q", "hK", "sm", "r0", "lam")}
                for s in range(0, n, v2_c.MICROBATCH):
                    e = min(s + v2_c.MICROBATCH, n)
                    fwd = obs_r2.extract_forward_inputs(clean_cache, slice(s, e), cutoff=100, device=device)
                    out = model(fwd, cutoff=100)
                    orig_parts["anchor_nat"].append(out["anchor_native"].detach().cpu().numpy())
                    orig_parts["rb"].append(out["dyn_out"]["ode_params"]["r_b"].detach().cpu().numpy())
                    orig_parts["gam"].append(out["dyn_out"]["ode_params"]["gamma"].detach().cpu().numpy())
                    orig_parts["soh_q"].append(out["soh_native_queries"].detach().cpu().numpy())
                    orig_parts["hK"].append(out["ssm_out"]["h_last"].detach().cpu().numpy())
                    orig_parts["sm"].append(out["summary_tokens"].detach().cpu().numpy())
                    orig_parts["r0"].append(out["dyn_out"]["r0"].detach().cpu().numpy())
                    orig_parts["lam"].append(out["dyn_out"]["ode_params"]["Lambda"].detach().cpu().numpy())

                hK_orig_all = torch.tensor(np.concatenate(orig_parts["hK"], axis=0), device=device, dtype=torch.float32)
                sm_orig_all = torch.tensor(np.concatenate(orig_parts["sm"], axis=0), device=device, dtype=torch.float32)
                anc_orig_nat = np.concatenate(orig_parts["anchor_nat"], axis=0).astype(np.float64)
                rb_orig = np.concatenate(orig_parts["rb"], axis=0).astype(np.float64)
                gam_orig = np.concatenate(orig_parts["gam"], axis=0).astype(np.float64)
                soh_orig_q = np.concatenate(orig_parts["soh_q"], axis=0).astype(np.float64)
                r0_orig_t = torch.tensor(np.concatenate(orig_parts["r0"], axis=0), device=device, dtype=torch.float32)
                lam_orig_t = torch.tensor(np.concatenate(orig_parts["lam"], axis=0), device=device, dtype=torch.float32)
                rb_orig_t = torch.tensor(rb_orig, device=device, dtype=torch.float32)
                gam_orig_t = torch.tensor(gam_orig, device=device, dtype=torch.float32)

                hK_mean_b = hK_mean_t.expand(n, -1)
                sm_mean_b = sm_mean_t.expand(n, -1)

                for mode in modes:
                    if mode == "original":
                        hK_anc, sm_anc = hK_orig_all, sm_orig_all
                        hK_dyn, sm_dyn = hK_orig_all, sm_orig_all
                        rb_only_mode = False
                    elif mode == "anchor_state_mean":
                        hK_anc, sm_anc = hK_mean_b, sm_orig_all
                        hK_dyn, sm_dyn = hK_orig_all, sm_orig_all
                        rb_only_mode = False
                    elif mode == "anchor_summary_mean":
                        hK_anc, sm_anc = hK_orig_all, sm_mean_b
                        hK_dyn, sm_dyn = hK_orig_all, sm_orig_all
                        rb_only_mode = False
                    elif mode == "dyn_all_state_mean":
                        hK_anc, sm_anc = hK_orig_all, sm_orig_all
                        hK_dyn, sm_dyn = hK_mean_b, sm_orig_all
                        rb_only_mode = False
                    elif mode == "dyn_all_summary_mean":
                        hK_anc, sm_anc = hK_orig_all, sm_orig_all
                        hK_dyn, sm_dyn = hK_orig_all, sm_mean_b
                        rb_only_mode = False
                    elif mode == "dyn_rb_only_state_mean":
                        hK_anc, sm_anc = hK_orig_all, sm_orig_all
                        hK_dyn, sm_dyn = hK_mean_b, sm_orig_all
                        rb_only_mode = True
                    elif mode == "dyn_rb_only_summary_mean":
                        hK_anc, sm_anc = hK_orig_all, sm_orig_all
                        hK_dyn, sm_dyn = hK_orig_all, sm_mean_b
                        rb_only_mode = True
                    else:
                        raise ValueError(mode)

                    anc_in = sm_anc + model.state_to_anchor(hK_anc)
                    anc_enc_t = model.anchor_mlp(anc_in).squeeze(-1)
                    anc_nat_t = v2_c.NATIVE_SOH_OFFSET + v2_c.NATIVE_SOH_SCALE * anc_enc_t

                    ode_p = model.dynamics.predict_ode_parameters(hK_dyn, sm_dyn)
                    if rb_only_mode:
                        rb_use = ode_p["r_b"]
                        gam_use = gam_orig_t
                        lam_use = lam_orig_t
                    else:
                        rb_use = ode_p["r_b"]
                        gam_use = ode_p["gamma"]
                        lam_use = ode_p["Lambda"]

                    D0_t = torch.zeros_like(r0_orig_t)
                    z0_t = hK_orig_all[:, 2:]
                    a_zero = torch.zeros_like(rb_use)
                    Dc_def = torch.full_like(rb_use, 0.5 * (v2_c.DC_MIN + v2_c.DC_MAX))
                    w_def = torch.full_like(rb_use, 0.5 * (v2_c.W_MIN + v2_c.W_MAX))
                    beta_zero = torch.zeros((n, v2_c.STATE_Z_DIM), device=device, dtype=torch.float32)

                    D_q, _, _ = integrate_autonomous_ode_script(
                        D0_t, r0_orig_t, z0_t, rb_use, a_zero, Dc_def, w_def, gam_use, lam_use, beta_zero, ds, qidx
                    )
                    soh_q_t = anc_nat_t.unsqueeze(-1) * torch.exp(-D_q)
                    q_enc = dc.to_encoded_f32(soh_q_t.detach().cpu().numpy())
                    a_enc = anc_enc_t.detach().cpu().numpy().astype(np.float32)
                    dense_enc = scorer.dense_from_queries(q_enc).astype(np.float32)

                    dec = dc.compute_decomposition(dense_enc, a_enc, pack)
                    wm_tail = np.zeros((1, 5000), dtype=bool)
                    wm_tail[:, 1000:5000] = True
                    dec_tail = dc.compute_decomposition(dense_enc, a_enc, pack, window_mask_extra=wm_tail)
                    out_mape: Any = "NA"
                    if role == "test" and fold == "ISU_ILCC":
                        wm_out = np.zeros((1, 5000), dtype=bool)
                        wm_out[:, v2_c.ISU_SPARSE_SUPPORT_MAX :] = True
                        dec_out = dc.compute_decomposition(dense_enc, a_enc, pack, window_mask_extra=wm_out)
                        out_mape = dec_out["full_domain_macro_MAPE"]

                    anc_m_nat = anc_nat_t.detach().cpu().numpy().astype(np.float64)
                    rb_m = rb_use.detach().cpu().numpy().astype(np.float64)
                    gam_m = gam_use.detach().cpu().numpy().astype(np.float64)
                    soh_m_q = soh_q_t.detach().cpu().numpy().astype(np.float64)

                    if mode == "original":
                        orig_anc_bias = dec["anchor_bias"]

                    rows.append(
                        {
                            "intervention_family": "pathway_mean_replacement",
                            "fold": fold,
                            "seed": seed,
                            "arm": "V2-C1",
                            "split": split_name,
                            "post_hoc_diagnostic": is_post_hoc,
                            "mode": mode,
                            "scale_factor": 1.0,
                            "mean_abs_delta_anchor": float(np.mean(np.abs(anc_m_nat - anc_orig_nat))),
                            "delta_anchor_bias": float(dec["anchor_bias"] - orig_anc_bias),
                            "mean_abs_delta_rb": float(np.mean(np.abs(rb_m - rb_orig))),
                            "mean_abs_delta_gamma": float(np.mean(np.abs(gam_m - gam_orig))),
                            "mean_abs_delta_change_traj": float(np.mean(np.abs((soh_m_q - anc_m_nat[:, None]) - (soh_orig_q - anc_orig_nat[:, None])))),
                            "mean_abs_delta_soh_4900": float(np.mean(np.abs(soh_m_q[:, -1] - soh_orig_q[:, -1]))),
                            "full_macro_MAPE": dec["full_domain_macro_MAPE"],
                            "anchor_MAE": dec["anchor_MAE"],
                            "change_MAE": dec["change_MAE"],
                            "tail_macro_MAPE": dec_tail["full_domain_macro_MAPE"],
                            "outside_isu_macro_MAPE": out_mape,
                            "engineering_check_json": "{}",
                            "note": "Isolated frozen sensitivity using source_train means (never mixes path changes)",
                        }
                    )
    return rows


@torch.no_grad()
def _eval_scale_perturbations(
    input_audit: Mapping[str, Any],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """D2-D Part 2: Counterfactual physical scale perturbation (I'=c*I, Q'=c*Q) on C0 and C1."""
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []

    for fold in dc.FOLDS:
        cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
        for role, split_name in (("val", "source_val"), ("test", "target")):
            allow_t = role == "test"
            is_post_hoc = role == "test"
            pack = v2_c.load_fold_data(fold, role, allow_target=allow_t)
            orig_cache = dc.get_or_build_clean_cache(fold, role, allow_target=allow_t)
            n = int(orig_cache["q"].shape[0])

            # Check engineering consistency against clean caches for each c in {0.8, 1.25}
            scaled_caches: Dict[float, Tuple[Dict[str, np.ndarray], Dict[str, Any]]] = {}
            for cf in dc.SCALE_FACTORS:
                phys_sc = np.array(pack["physical"], dtype=np.float32, copy=True)
                phys_sc[..., 1] *= np.float32(cf)
                phys_sc[..., 2] *= np.float32(cf)
                sc_cache, _ = dc.build_clean_cache_from_viq(phys_sc, pack["point_mask"], cal, role=role)

                fwd_o = obs_r2.extract_forward_inputs(orig_cache, cutoff=100, device=torch.device("cpu"))
                fwd_s = obs_r2.extract_forward_inputs(sc_cache, cutoff=100, device=torch.device("cpu"))
                obs_o = compute_capacity_and_voltage_obs(fwd_o, fwd_o["iq_valid"].any(dim=(-1, -2)), torch.zeros((n, 100, 12)))
                obs_s = compute_capacity_and_voltage_obs(fwd_s, fwd_s["iq_valid"].any(dim=(-1, -2)), torch.zeros((n, 100, 12)))

                chk = {
                    "qref_fallback_count": int(sc_cache["Qref_fallback"].sum()),
                    "qref_ratio_max_err": float(np.max(np.abs(sc_cache["Qref"] / orig_cache["Qref"] - cf))),
                    "u_max_abs_diff": float(np.max(np.abs(sc_cache["u"] - orig_cache["u"]))),
                    "q_max_abs_diff": float(np.max(np.abs(sc_cache["q"] - orig_cache["q"]))),
                    "dt_h_max_abs_diff": float(np.max(np.abs(sc_cache["dt_h"] - orig_cache["dt_h"]))),
                    "S_dis_max_abs_diff": float(np.max(np.abs(sc_cache["S_dis"] - orig_cache["S_dis"]))),
                    "l_k_max_abs_diff": float(torch.max(torch.abs(obs_s["l_k"] - obs_o["l_k"])).item()),
                    "m_Q_exact_match": bool(torch.equal(obs_s["m_Q"], obs_o["m_Q"])),
                }
                if chk["qref_fallback_count"] != 0 or chk["u_max_abs_diff"] > 1e-4 or (not chk["m_Q_exact_match"]):
                    raise RuntimeError(f"Scale perturbation engineering check failed on {fold}/{split_name}/c={cf}: {chk}")
                scaled_caches[cf] = (sc_cache, chk)

            for seed in dc.SEEDS:
                for arm, loader in (("V2-C0", "c0"), ("V2-C1", "c1")):
                    uname = f"{fold}__{arm}__{seed}"
                    cpath = ROOT / input_audit["checkpoints"][uname]["checkpoint_path"]
                    model = dc.load_c0_model(fold, seed, cpath, device) if loader == "c0" else dc.load_v2_model("V2-C1", fold, seed, cpath, device)

                    def _infer_all(scache: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                        a_parts, q_parts, rb_parts = [], [], []
                        for s in range(0, n, v2_c.MICROBATCH):
                            e = min(s + v2_c.MICROBATCH, n)
                            fwd = obs_r2.extract_forward_inputs(scache, slice(s, e), cutoff=100, device=device)
                            out = model(fwd, cutoff=100)
                            a_parts.append(dc.to_native_f64(out["anchor"].detach().cpu().numpy()))
                            q_parts.append(dc.to_native_f64(out["queries"].detach().cpu().numpy()))
                            if loader == "c1":
                                rb_parts.append(out["dyn_out"]["ode_params"]["r_b"].detach().cpu().numpy())
                            else:
                                rb_parts.append(np.full((e - s,), np.nan))
                        return np.concatenate(a_parts), np.concatenate(q_parts), np.concatenate(rb_parts)

                    a_o, q_o, rb_o = _infer_all(orig_cache)
                    d_o = q_o - a_o[:, None]
                    for cf in dc.SCALE_FACTORS:
                        sc_cache, chk = scaled_caches[cf]
                        a_s, q_s, rb_s = _infer_all(sc_cache)
                        d_s = q_s - a_s[:, None]
                        rows.append(
                            {
                                "intervention_family": "capacity_scale_perturbation",
                                "fold": fold,
                                "seed": seed,
                                "arm": arm,
                                "split": split_name,
                                "post_hoc_diagnostic": is_post_hoc,
                                "mode": f"scale_c_{cf}",
                                "scale_factor": cf,
                                "mean_abs_delta_anchor": float(np.mean(np.abs(a_s - a_o))),
                                "delta_anchor_bias": float(np.mean(a_s - a_o)),
                                "mean_abs_delta_rb": float(np.mean(np.abs(rb_s - rb_o))) if loader == "c1" else "NA",
                                "mean_abs_delta_gamma": "NA",
                                "mean_abs_delta_change_traj": float(np.mean(np.abs(d_s - d_o))),
                                "mean_abs_delta_soh_4900": float(np.mean(np.abs(q_s[:, -1] - q_o[:, -1]))),
                                "full_macro_MAPE": "NA (counterfactual_no_label_eval)",
                                "anchor_MAE": "NA (counterfactual_no_label_eval)",
                                "change_MAE": "NA (counterfactual_no_label_eval)",
                                "tail_macro_MAPE": "NA (counterfactual_no_label_eval)",
                                "outside_isu_macro_MAPE": "NA (counterfactual_no_label_eval)",
                                "engineering_check_json": json.dumps(chk, sort_keys=True),
                                "note": f"Counterfactual I'=c*I, Q'=c*Q (c={cf}); FORWARD_ALLOWLIST normalizes by Qref so exact scale invariance up to FP32 is verified cleanly",
                            }
                        )
    return rows


def run_section10_audits(input_audit: Mapping[str, Any]) -> Dict[str, Any]:
    """Section 10 technical audits: C1 gradient-active params, C2 knee trigger scopes, and replay reconciliation."""
    device = v2_c.get_device()
    t_r3.configure_fp32_precision(device)

    # 10.1 C1 vs C2 Frozen Gradient Audit (zero optimizer steps, verify SHA identical before/after)
    grad_audit: Dict[str, Any] = {}
    fold = "ISU_ILCC"
    seed = 2024
    cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
    train_pack = v2_c.load_fold_data(fold, "train", allow_target=False)
    train_masked = v2_c.load_fold_static_cache(fold, "train", allow_target=False)
    mb_idx = np.arange(8, dtype=np.int64)
    denoms = t_r3.compute_effective_batch_denominators(train_pack, train_masked, np.arange(32, dtype=np.int64), 40)
    fwd = obs_r2.extract_forward_inputs(train_masked, mb_idx, cutoff=100, device=device)
    targets = t_r3.extract_microbatch_targets(train_pack, train_masked, mb_idx, 40, device)

    for arm in ("V2-C1", "V2-C2"):
        uname = f"{fold}__{arm}__{seed}"
        ckpt = torch.load(ROOT / input_audit["checkpoints"][uname]["checkpoint_path"], map_location=device, weights_only=False)
        model = SRPSMModel(arm, cal, seed=seed, max_substep_cycles=dc.MAX_SUBSTEP_CYCLES).to(device=device, dtype=torch.float32)
        model.load_state_dict(ckpt["model"], strict=True)
        pre_sha = v2_c.model_state_sha256(model)

        model.train()
        model.zero_grad(set_to_none=True)
        enc = model.encode_records(fwd)
        main_out = model.forecast_from_encoded(enc, fwd, cutoff=100)
        aux_out = model.forecast_from_encoded(enc, fwd, cutoff=40)
        l_q100 = t_r3._masked_sq_sum_diff(main_out["queries"], targets["q_target"], targets["q_mask"], denoms["q_den"])
        l_a100 = t_r3._masked_sq_sum_diff(main_out["anchor"], targets["a100_target"], targets["a100_mask"], denoms["a_den100"])
        l_qk = t_r3._masked_sq_sum_diff(aux_out["queries"], targets["q_target"], targets["q_mask"], denoms["q_den"])
        l_ak = t_r3._masked_sq_sum_diff(aux_out["anchor"], targets["aK_target"], targets["aK_mask"], denoms["a_denK"])
        loss = l_q100 + l_a100 + v2_c.AUX_WEIGHT * (l_qk + l_ak)
        loss.backward()

        post_sha = v2_c.model_state_sha256(model)
        if pre_sha != post_sha:
            raise RuntimeError(f"Weight SHA changed during gradient audit on {uname}")

        tot_params = 0
        req_grad_params = 0
        nonzero_scalar_params = 0
        exact_zero_connected_params = 0
        structurally_none_params = 0
        row_details: Dict[str, Any] = {}

        for pname, p in model.named_parameters():
            cnt = int(p.numel())
            tot_params += cnt
            if p.requires_grad:
                req_grad_params += cnt
            g = p.grad
            if g is None:
                structurally_none_params += cnt
            else:
                nz = int((g != 0).sum().item())
                ez = int((g == 0).sum().item())
                nonzero_scalar_params += nz
                exact_zero_connected_params += ez

            if pname.startswith("dynamics.param_mlp.2."):
                # Inspect semantic slices: [0]=r_b, [1..3]=a/D_c/w, [4]=gamma, [5..20]=Lambda, [21..36]=beta
                slices = {
                    "r_b_row0": slice(0, 1),
                    "feedback_a_Dc_w_rows1_3": slice(1, 4),
                    "gamma_row4": slice(4, 5),
                    "Lambda_rows5_20": slice(5, 21),
                    "beta_rows21_36": slice(21, 37),
                }
                for sl_name, sl in slices.items():
                    sub_g = g[sl]
                    row_details[f"{pname}__{sl_name}"] = {
                        "numel": int(p[sl].numel()),
                        "max_abs_grad": float(torch.max(torch.abs(sub_g)).item()),
                        "nonzero_count": int((sub_g != 0).sum().item()),
                    }

        grad_audit[arm] = {
            "pre_post_state_sha_match": True,
            "optimizer_steps": 0,
            "total_params": tot_params,
            "requires_grad_params": req_grad_params,
            "weight_decay_affected_params": req_grad_params,
            "task_gradient_nonzero_params": nonzero_scalar_params,
            "connected_exact_zero_params": exact_zero_connected_params,
            "structurally_none_params": structurally_none_params,
            "param_mlp_final_slices": row_details,
        }

    # 10.2 C2 Knee Trigger Scope Reconciliation (full 5000 query grid vs valid observed score_mask vs piecewise knee)
    knee_audit: List[Dict[str, Any]] = []
    q_coords = m_r3.QUERY_RECORDS_NP.astype(np.float64)
    cycs_all = np.arange(1, 5001, dtype=np.float64)
    for fold in dc.FOLDS:
        for role, split_name in (("val", "source_val"), ("test", "target")):
            allow_t = role == "test"
            pack = v2_c.load_fold_data(fold, role, allow_target=allow_t)
            clean_cache = dc.get_or_build_clean_cache(fold, role, allow_target=allow_t)
            nat_y = dc.to_native_f64(pack["target_encoded"])
            n = len(pack["ids"])
            for seed in dc.SEEDS:
                uname = f"{fold}__V2-C2__{seed}"
                model = dc.load_v2_model("V2-C2", fold, seed, ROOT / input_audit["checkpoints"][uname]["checkpoint_path"], device)
                D_parts, Dc_parts, soh_parts = [], [], []
                with torch.no_grad():
                    for s in range(0, n, v2_c.MICROBATCH):
                        e = min(s + v2_c.MICROBATCH, n)
                        fwd = obs_r2.extract_forward_inputs(clean_cache, slice(s, e), cutoff=100, device=device)
                        out = model(fwd, cutoff=100)
                        D_parts.append(out["dyn_out"]["D_queries"].detach().cpu().numpy())
                        Dc_parts.append(out["dyn_out"]["ode_params"]["D_c"].detach().cpu().numpy())
                        soh_parts.append(out["soh_native_queries"].detach().cpu().numpy())
                D_q = np.concatenate(D_parts, axis=0)
                Dc_m = np.concatenate(Dc_parts, axis=0)
                soh_q = np.concatenate(soh_parts, axis=0)
                dense_pred = np.stack([np.interp(cycs_all, q_coords, row) for row in soh_q])

                full_reach_cycs = []
                obs_reach_cycs = []
                true_knees = 0
                pred_knees = 0
                for ci in range(n):
                    mk = np.array(pack["score_mask"][ci], dtype=bool, copy=True) & (cycs_all >= 101) & np.isfinite(nat_y[ci]) & (nat_y[ci] > 0.01)
                    max_obs_cyc = float(cycs_all[mk][-1]) if mk.any() else 100.0
                    hit_full = np.flatnonzero(D_q[ci] >= Dc_m[ci])
                    if hit_full.size > 0:
                        tc = float(q_coords[hit_full[0]])
                        full_reach_cycs.append(tc)
                        if tc <= max_obs_cyc:
                            obs_reach_cycs.append(tc)
                    if int(mk.sum()) >= 40:
                        k11 = np.ones(11) / 11.0
                        yi_s = np.convolve(np.pad(nat_y[ci, mk], 5, mode="edge"), k11, mode="valid")
                        pi_s = np.convolve(np.pad(dense_pred[ci, mk], 5, mode="edge"), k11, mode="valid")
                        tk, _ = _detect_piecewise_knee(yi_s, cycs_all[mk])
                        pk, _ = _detect_piecewise_knee(pi_s, cycs_all[mk])
                        if tk:
                            true_knees += 1
                        if pk:
                            pred_knees += 1

                knee_audit.append(
                    {
                        "unit": uname,
                        "split": split_name,
                        "cells": n,
                        "cells_reaching_Dc_full_5000_query_horizon": len(full_reach_cycs),
                        "mean_cycle_Dc_full_horizon": float(np.mean(full_reach_cycs)) if full_reach_cycs else None,
                        "cells_reaching_Dc_within_observed_label_horizon": len(obs_reach_cycs),
                        "mean_cycle_Dc_observed_horizon": float(np.mean(obs_reach_cycs)) if obs_reach_cycs else None,
                        "true_piecewise_knees_observed_horizon": true_knees,
                        "pred_piecewise_knees_observed_horizon": pred_knees,
                    }
                )

    # 10.3 Post-diagnosis 12/12 checkpoint hash check
    post_ckpt_all_match = True
    for uname, meta in input_audit["checkpoints"].items():
        if v2_c.sha256_file(ROOT / meta["checkpoint_path"]) != meta["checkpoint_sha256"]:
            post_ckpt_all_match = False

    audit_out = {
        "spec_version": dc.DIAG_SPEC_VERSION,
        "section_10_1_gradient_param_audit": grad_audit,
        "section_10_2_knee_trigger_scope": knee_audit,
        "post_diagnosis_12_checkpoints_sha256_unchanged": post_ckpt_all_match,
    }
    v2_c.write_json_atomic(dc.DIAG_CACHE_DIR / "technical_audit.json", audit_out)
    return audit_out


def main() -> None:
    input_audit = read(dc.DIAG_RESEARCH_DIR / "INPUT_AUDIT.json")
    scorer = t_r3.load_certified_scorer()
    device = v2_c.get_device()

    d2c = run_d2c_rates_and_sensitivity()
    p_rows = _eval_c1_pathway_interventions(input_audit, scorer, device)
    s_rows = _eval_scale_perturbations(input_audit, device)
    all_int = p_rows + s_rows
    v2_c.write_csv_atomic(dc.DIAG_RESEARCH_DIR / "D2_FROZEN_INTERVENTIONS.csv", list(all_int[0].keys()), all_int)
    s10 = run_section10_audits(input_audit)

    print(
        json.dumps(
            {
                "status": "D2C_D2D_SEC10_COMPLETE",
                "d2c": d2c,
                "interventions_rows": len(all_int),
                "c1_task_grad_nonzero": s10["section_10_1_gradient_param_audit"]["V2-C1"]["task_gradient_nonzero_params"],
                "c2_task_grad_nonzero": s10["section_10_1_gradient_param_audit"]["V2-C2"]["task_gradient_nonzero_params"],
                "post_ckpts_match": s10["post_diagnosis_12_checkpoints_sha256_unchanged"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
