"""Post-seal mechanism diagnostics, 9 CSV tables, and Section 10.4 RESEARCH_DECISION.json for OC-Mamba V3."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1b import router as p1b_router
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import read
from scripts.signal_only_4lodo_epo import metrics as cert_metrics
from scripts.sr_psm_v2 import common as v2_c
from scripts.sr_psm_v2.diagnostics import classify_early_regime
from scripts.sr_psm_v2_diagnosis import common as diag_c
from scripts.sr_psm_v2_diagnosis.run_d2_probes import _compute_cell_true_rates
from . import common as c
from .evaluate import verify_execution_lock
from .model import OCMambaV3Model


REGIME_NAMES = ("activation_or_incomparable", "plateau_or_weak", "significant_early_decay")


def _finite_mean(vals: Sequence[float]) -> float:
    arr = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(arr)) if arr else float("nan")


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    xv = x[m].astype(np.float64) - float(np.mean(x[m]))
    yv = y[m].astype(np.float64) - float(np.mean(y[m]))
    denom = float(np.sqrt(np.dot(xv, xv) * np.dot(yv, yv)))
    return float(np.dot(xv, yv) / denom) if denom > 1e-12 else float("nan")


def _rankdata_avg_ties(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s = a[order]
    n = len(s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    return _safe_pearson(_rankdata_avg_ties(x[m]), _rankdata_avg_ties(y[m]))


def _paired_bootstrap_stats(diff: np.ndarray, seed: int = c.BOOTSTRAP_SEED, n_resamples: int = c.BOOTSTRAP_RESAMPLES) -> Dict[str, Any]:
    """Bootstrap CI and Wilcoxon/sign test on paired array (diff = new - ref, negative = improvement)."""
    m = np.isfinite(diff)
    d = diff[m].astype(np.float64)
    n = len(d)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": float("nan"),
            "median_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "win_frac": float("nan"),
            "wilcoxon_p": float("nan"),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = d[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_val = float("nan")
    try:
        from scipy.stats import wilcoxon  # type: ignore

        nz = d[np.abs(d) > 1e-15]
        if len(nz) >= 5:
            p_val = float(wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        pass
    return {
        "n": int(n),
        "mean_diff": float(np.mean(d)),
        "median_diff": float(np.median(d)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "win_frac": float(np.mean(d < 0.0)),
        "wilcoxon_p": p_val,
    }


def _window_masks() -> List[Tuple[str, np.ndarray]]:
    out: List[Tuple[str, np.ndarray]] = []
    for wname, (left, right) in cert_metrics.WINDOWS.items():
        wm = np.zeros((1, 5000), dtype=bool)
        wm[:, left - 1 : right] = True
        out.append((wname, wm))
    return out


def _compute_isu_outside_metrics(
    q_pred: np.ndarray,
    dense_pred: np.ndarray,
    a_pred: np.ndarray,
    isu_pack: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Compute exact P3_PROTOCOL_CORRECTION 3 ISU_ILCC outside-support slices."""
    q_coords = m_r3.QUERY_RECORDS_NP.astype(np.int64)
    dense_past_sparse = np.zeros((1, 5000), dtype=bool)
    dense_past_sparse[:, c.ISU_SPARSE_SUPPORT_MAX :] = True
    dense_past_dense = np.zeros((1, 5000), dtype=bool)
    dense_past_dense[:, c.ISU_DENSE_SUPPORT_MAX :] = True

    isu_y_nat = diag_c.to_native_f64(isu_pack["target_encoded"])
    isu_a_true = diag_c.to_native_f64(isu_pack["anchor_label_encoded"])
    isu_a_valid = (isu_pack["anchor_capacity_state"] == 1) & np.isfinite(isu_a_true) & (isu_a_true > 0.01)

    res: Dict[str, Dict[str, Any]] = {}
    for sname, wmask in (
        ("isu_gt3187_dense", dense_past_sparse),
        ("isu_gt3197_dense", dense_past_dense),
    ):
        dec = diag_c.compute_decomposition(dense_pred, a_pred, isu_pack, window_mask_extra=wmask)
        res[sname] = {
            "full_cells": dec["full_cells"],
            "full_points": dec["full_points"],
            "full_macro_MAPE": dec["full_domain_macro_MAPE"],
            "full_point_MAPE": dec["full_point_MAPE"],
            "full_MAE": dec["full_domain_macro_MAE"],
            "inter_cells": dec["inter_cells"],
            "inter_points": dec["inter_points"],
            "anchor_MAE": dec["anchor_MAE"],
            "change_MAE": dec["change_MAE"],
            "change_MSE": dec["change_MSE"],
            "cross_term": dec["cross_term"],
            "slope_bias": dec["slope_bias"],
        }

    # Exact sparse QUERY_RECORDS > 3187
    q_nat = diag_c.to_native_f64(q_pred)
    q_true = diag_c.to_native_f64(isu_pack["query_targets"])
    a_nat = diag_c.to_native_f64(a_pred)
    q_mask_sp = np.asarray(isu_pack["query_loss_mask"], dtype=bool) & (q_coords[None, :] > c.ISU_SPARSE_SUPPORT_MAX) & np.isfinite(q_true) & (q_true > 0.01)
    sp_mapes, sp_maes = [], []
    sp_inter_cmaes, sp_inter_amaes, sp_inter_cmse, sp_inter_cross = [], [], [], []
    pts_full = 0
    pts_inter = 0
    for i in range(len(q_nat)):
        mi = q_mask_sp[i]
        if not mi.any():
            continue
        pts_full += int(mi.sum())
        err = q_nat[i, mi] - q_true[i, mi]
        sp_mapes.append(float(100.0 * np.mean(np.abs(err) / q_true[i, mi])))
        sp_maes.append(float(np.mean(np.abs(err))))
        if isu_a_valid[i]:
            pts_inter += int(mi.sum())
            ea = float(a_nat[i] - isu_a_true[i])
            ed = (q_nat[i, mi] - a_nat[i]) - (q_true[i, mi] - isu_a_true[i])
            sp_inter_amaes.append(abs(ea))
            sp_inter_cmaes.append(float(np.mean(np.abs(ed))))
            sp_inter_cmse.append(float(np.mean(ed ** 2)))
            sp_inter_cross.append(float(2.0 * ea * np.mean(ed)))
    pt_sp = float(100.0 * np.mean(np.abs(q_nat[q_mask_sp] - q_true[q_mask_sp]) / q_true[q_mask_sp])) if q_mask_sp.any() else float("nan")
    res["isu_gt3187_sparse"] = {
        "full_cells": len(sp_mapes),
        "full_points": pts_full,
        "full_macro_MAPE": float(np.mean(sp_mapes)) if sp_mapes else float("nan"),
        "full_point_MAPE": pt_sp,
        "full_MAE": float(np.mean(sp_maes)) if sp_maes else float("nan"),
        "inter_cells": len(sp_inter_cmaes),
        "inter_points": pts_inter,
        "anchor_MAE": float(np.mean(sp_inter_amaes)) if sp_inter_amaes else float("nan"),
        "change_MAE": float(np.mean(sp_inter_cmaes)) if sp_inter_cmaes else float("nan"),
        "change_MSE": float(np.mean(sp_inter_cmse)) if sp_inter_cmse else float("nan"),
        "cross_term": float(np.mean(sp_inter_cross)) if sp_inter_cross else float("nan"),
        "slope_bias": float("nan"),
    }
    return res


@torch.no_grad()
def _collect_ssm_diagnostics_and_interventions(
    model: OCMambaV3Model,
    static_cache: Mapping[str, np.ndarray],
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Run live unmasked forward, held-out masked m_Q forwards, and causal S_x/e_Q interventions."""
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(static_cache["q"].shape[0])

    # First pass: collect unmasked SSM trajectories and S_x components
    all_keys = (
        "d_seq", "d_prior_seq", "r_seq", "r_prior_seq", "z_seq",
        "d_last", "r_last", "l_k", "u_Q", "e_Q", "m_Q", "m_Q_eff", "m_V",
        "K_d", "K_r", "a_k", "gamma_k", "record_valid",
    )
    buf: Dict[str, List[np.ndarray]] = {k: [] for k in all_keys}
    sx_parts: List[np.ndarray] = []
    xseq_parts: List[np.ndarray] = []
    a0_parts: List[np.ndarray] = []
    a1_parts: List[np.ndarray] = []
    orig_q_parts: List[np.ndarray] = []
    rv_parts: List[np.ndarray] = []

    # Held-out masked m_Q predictions: (a) hide cycles 61..100, (b) alternating subset >=20 (even idx)
    holdout_61_100_d_seq: List[np.ndarray] = []
    holdout_61_100_d_prior: List[np.ndarray] = []
    holdout_alt_d_seq: List[np.ndarray] = []
    holdout_alt_d_prior: List[np.ndarray] = []

    # Causal intervention query predictions
    interv_q: Dict[str, List[np.ndarray]] = {
        "zero_innov_all": [],
        "zero_innov_61_100": [],
        "zero_obs_61_100": [],
    }

    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = obs_r2.extract_forward_inputs(static_cache, slice(s, e), cutoff=100, device=device)
        b_len = e - s
        out = model(fwd, cutoff=100)
        so = out["ssm_out"]
        rv = fwd["iq_valid"].any(dim=(-1, -2))
        buf["record_valid"].append(rv.cpu().numpy())
        for k in all_keys:
            if k == "record_valid":
                continue
            buf[k].append(so[k].detach().cpu().numpy())
        sx_parts.append(out["S_x"].detach().cpu().numpy())
        xseq_parts.append(so["x_seq"].detach().cpu().numpy())
        a0_parts.append(out["a0"].detach().cpu().numpy())
        a1_parts.append(out["a1"].detach().cpu().numpy())
        orig_q_parts.append(out["queries"].detach().cpu().numpy())
        rv_parts.append(rv.detach().cpu().numpy())

        # Held-out masking (hide observations 61..100, and hide alternating even >=20)
        obs_61_100 = torch.ones((b_len, 100), dtype=torch.bool, device=device)
        obs_61_100[:, 60:] = False
        o_h61 = model(fwd, cutoff=100, override_obs_mask=obs_61_100)
        holdout_61_100_d_seq.append(o_h61["ssm_out"]["d_seq"].detach().cpu().numpy())
        holdout_61_100_d_prior.append(o_h61["ssm_out"]["d_prior_seq"].detach().cpu().numpy())
        interv_q["zero_obs_61_100"].append(o_h61["queries"].detach().cpu().numpy())

        alt_mask = torch.ones((b_len, 100), dtype=torch.bool, device=device)
        alt_mask[:, 20::2] = False
        o_halt = model(fwd, cutoff=100, override_obs_mask=alt_mask)
        holdout_alt_d_seq.append(o_halt["ssm_out"]["d_seq"].detach().cpu().numpy())
        holdout_alt_d_prior.append(o_halt["ssm_out"]["d_prior_seq"].detach().cpu().numpy())

        # Innovation shutoffs (keeping dyn_net/gain_net input u_Q intact cleanly)
        inn_zero = torch.zeros((b_len, 100), dtype=torch.bool, device=device)
        interv_q["zero_innov_all"].append(model(fwd, cutoff=100, override_innov_mask=inn_zero)["queries"].detach().cpu().numpy())

        inn_61 = torch.ones((b_len, 100), dtype=torch.bool, device=device)
        inn_61[:, 60:] = False
        interv_q["zero_innov_61_100"].append(model(fwd, cutoff=100, override_innov_mask=inn_61)["queries"].detach().cpu().numpy())

    arrays = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
    arrays["hold61_d_seq"] = np.concatenate(holdout_61_100_d_seq, axis=0)
    arrays["hold61_d_prior"] = np.concatenate(holdout_61_100_d_prior, axis=0)
    arrays["holdalt_d_seq"] = np.concatenate(holdout_alt_d_seq, axis=0)
    arrays["holdalt_d_prior"] = np.concatenate(holdout_alt_d_prior, axis=0)

    sx_all = torch.from_numpy(np.concatenate(sx_parts, axis=0)).to(device=device, dtype=torch.float32)
    xseq_all = torch.from_numpy(np.concatenate(xseq_parts, axis=0)).to(device=device, dtype=torch.float32)
    rv_all = torch.from_numpy(np.concatenate(rv_parts, axis=0)).to(device=device, dtype=torch.bool)
    a0_all = torch.from_numpy(np.concatenate(a0_parts, axis=0)).to(device=device, dtype=torch.float32)
    a1_all = torch.from_numpy(np.concatenate(a1_parts, axis=0)).to(device=device, dtype=torch.float32)
    orig_q = np.concatenate(orig_q_parts, axis=0).astype(np.float32)

    # S_x head-level causal interventions (exact cohort means on d/r vs z channels)
    dr_indices = [0, 1, 18, 19]
    z_indices = list(range(2, 18)) + list(range(20, 36))
    dr_mean = sx_all[:, dr_indices].mean(dim=0)
    z_mean = sx_all[:, z_indices].mean(dim=0)
    dr_zero = torch.zeros((4,), dtype=torch.float32, device=device)
    z_zero = torch.zeros((32,), dtype=torch.float32, device=device)

    def _query_from_head(*, r_dr: torch.Tensor | None = None, r_z: torch.Tensor | None = None) -> np.ndarray:
        delta = model.change_head(xseq_all, rv_all, a0_all, 100, replace_dr_mean=r_dr, replace_z_mean=r_z)["delta"]
        return (a1_all.unsqueeze(-1) + delta).detach().cpu().numpy().astype(np.float32)

    interv_dense: Dict[str, np.ndarray] = {"original": scorer.dense_from_queries(orig_q).astype(np.float32)}
    interv_queries: Dict[str, np.ndarray] = {"original": orig_q}
    for name, q_arr in (
        ("zero_dr", _query_from_head(r_dr=dr_zero)),
        ("mean_replace_dr", _query_from_head(r_dr=dr_mean)),
        ("zero_z", _query_from_head(r_z=z_zero)),
        ("mean_replace_z", _query_from_head(r_z=z_mean)),
        ("zero_innov_all", np.concatenate(interv_q["zero_innov_all"], axis=0).astype(np.float32)),
        ("zero_innov_61_100", np.concatenate(interv_q["zero_innov_61_100"], axis=0).astype(np.float32)),
        ("zero_obs_61_100", np.concatenate(interv_q["zero_obs_61_100"], axis=0).astype(np.float32)),
    ):
        interv_queries[name] = q_arr
        interv_dense[name] = scorer.dense_from_queries(q_arr).astype(np.float32)

    return {
        "ssm": arrays,
        "a0": a0_all.detach().cpu().numpy().astype(np.float32),
        "a1": a1_all.detach().cpu().numpy().astype(np.float32),
        "interv_queries": interv_queries,
        "interv_dense": interv_dense,
    }


def _summarize_fidelity_slice(ssm: Mapping[str, np.ndarray], cell_mask: np.ndarray) -> Dict[str, Any]:
    """Compute pre-update d^-, post-update d, and held-out masked m_Q fidelity stats on cell_mask."""
    rv = ssm["record_valid"][cell_mask]
    mq = ssm["m_Q"][cell_mask]
    lk = ssm["l_k"][cell_mask]
    d_pre = ssm["d_prior_seq"][cell_mask]
    d_post = ssm["d_seq"][cell_mask]

    def _pair_stats(pred: np.ndarray, targ: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float, float, int]:
        cnt = int(mask.sum())
        if cnt < 3:
            return float("nan"), float("nan"), float("nan"), float("nan"), cnt
        p = pred[mask].astype(np.float64)
        y = targ[mask].astype(np.float64)
        mae = float(np.mean(np.abs(p - y)))
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        corr = _safe_pearson(p, y)
        # Sign agreement on non-trivial changes (|y| > 0.002)
        sig_m = np.abs(y) > 0.002
        sign_agree = float(np.mean(np.sign(p[sig_m]) == np.sign(y[sig_m]))) if sig_m.any() else float("nan")
        return mae, rmse, corr, sign_agree, cnt

    pre_mae, pre_rmse, pre_r, pre_sign, n_mq = _pair_stats(d_pre, lk, mq)
    post_mae, post_rmse, post_r, post_sign, _ = _pair_stats(d_post, lk, mq)

    # Held-out cycles 61..100 where original m_Q == True
    m_h61 = np.zeros_like(mq, dtype=bool)
    m_h61[:, 60:] = mq[:, 60:]
    h61_mae, h61_rmse, h61_r, h61_sign, n_h61 = _pair_stats(ssm["hold61_d_seq"][cell_mask], lk, m_h61)

    # Held-out alternating cycles >= 20 (even idx) where original m_Q == True
    m_halt = np.zeros_like(mq, dtype=bool)
    m_halt[:, 20::2] = mq[:, 20::2]
    halt_mae, halt_rmse, halt_r, halt_sign, n_halt = _pair_stats(ssm["holdalt_d_seq"][cell_mask], lk, m_halt)

    # End-of-prefix d_last vs last valid l_k
    lk_last = np.array([lk[i, mq[i]][-1] if mq[i].any() else np.nan for i in range(len(lk))], dtype=np.float64)
    dl = ssm["d_last"][cell_mask].astype(np.float64)
    z_norm = float(np.mean(np.linalg.norm(ssm["z_seq"][cell_mask][rv], axis=-1))) if rv.any() else float("nan")
    return {
        "cells": int(cell_mask.sum()),
        "mq_valid_points": n_mq,
        "pre_d_vs_lk_MAE": pre_mae,
        "pre_d_vs_lk_RMSE": pre_rmse,
        "pre_d_vs_lk_pearson": pre_r,
        "pre_d_sign_agree": pre_sign,
        "post_d_vs_lk_MAE": post_mae,
        "post_d_vs_lk_RMSE": post_rmse,
        "post_d_vs_lk_pearson": post_r,
        "post_d_sign_agree": post_sign,
        "holdout_61_100_points": n_h61,
        "holdout_61_100_d_vs_lk_MAE": h61_mae,
        "holdout_61_100_d_vs_lk_RMSE": h61_rmse,
        "holdout_61_100_d_vs_lk_pearson": h61_r,
        "holdout_alt_points": n_halt,
        "holdout_alt_d_vs_lk_MAE": halt_mae,
        "holdout_alt_d_vs_lk_RMSE": halt_rmse,
        "holdout_alt_d_vs_lk_pearson": halt_r,
        "d_last_mean": float(np.mean(dl)),
        "d_last_min": float(np.min(dl)),
        "d_last_max": float(np.max(dl)),
        "d_last_neg_frac": float(np.mean(dl < 0.0)),
        "d_last_vs_lk_last_pearson": _safe_pearson(dl, lk_last),
        "r_last_mean": float(np.mean(ssm["r_last"][cell_mask])),
        "r_last_p95": float(np.percentile(ssm["r_last"][cell_mask], 95)),
        "z_norm_mean": z_norm,
    }


def _summarize_gain_slice(ssm: Mapping[str, np.ndarray], cell_mask: np.ndarray) -> Dict[str, Any]:
    rv = ssm["record_valid"][cell_mask]
    mq = ssm["m_Q"][cell_mask] & rv
    nmq = (~ssm["m_Q"][cell_mask]) & rv
    kd = ssm["K_d"][cell_mask]
    kr = ssm["K_r"][cell_mask]
    gam = ssm["gamma_k"][cell_mask]
    ak = ssm["a_k"][cell_mask]
    sig = ssm["e_Q"][cell_mask]

    def _stats(arr: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        if not mask.any():
            return {"mean": float("nan"), "std": float("nan"), "p05": float("nan"), "p50": float("nan"), "p95": float("nan")}
        v = arr[mask].astype(np.float64)
        return {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "p05": float(np.percentile(v, 5)),
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
        }

    kd_s = _stats(kd, mq)
    kr_s = _stats(kr, mq)
    g_s = _stats(gam, rv)
    a_s = _stats(ak, rv)
    sig_s = _stats(np.abs(sig), mq)
    kd_low_sat = float(np.mean(kd[mq] <= (c.KD_MIN + 0.02))) if mq.any() else float("nan")
    kd_high_sat = float(np.mean(kd[mq] >= (c.KD_MAX - 0.02))) if mq.any() else float("nan")
    kr_high_sat = float(np.mean(kr[mq] >= (c.KR_MAX - 2.0))) if mq.any() else float("nan")
    kd_mq0_max = float(np.max(np.abs(kd[nmq]))) if nmq.any() else 0.0
    kr_mq0_max = float(np.max(np.abs(kr[nmq]))) if nmq.any() else 0.0
    return {
        "cells": int(cell_mask.sum()),
        "mq1_points": int(mq.sum()),
        "mq0_rv1_points": int(nmq.sum()),
        "K_d_mq1_mean": kd_s["mean"],
        "K_d_mq1_std": kd_s["std"],
        "K_d_mq1_p05": kd_s["p05"],
        "K_d_mq1_p50": kd_s["p50"],
        "K_d_mq1_p95": kd_s["p95"],
        "K_d_low_sat_frac": kd_low_sat,
        "K_d_high_sat_frac": kd_high_sat,
        "K_r_mq1_mean": kr_s["mean"],
        "K_r_mq1_std": kr_s["std"],
        "K_r_mq1_p05": kr_s["p05"],
        "K_r_mq1_p50": kr_s["p50"],
        "K_r_mq1_p95": kr_s["p95"],
        "K_r_high_sat_frac": kr_high_sat,
        "K_d_mq0_max_abs": kd_mq0_max,
        "K_r_mq0_max_abs": kr_mq0_max,
        "gamma_k_mean": g_s["mean"],
        "gamma_k_std": g_s["std"],
        "a_k_mean": a_s["mean"],
        "abs_eQ_mq1_mean": sig_s["mean"],
        "abs_eQ_mq1_p95": sig_s["p95"],
    }


def run_all_diagnostics() -> None:
    lock, lock_sha = verify_execution_lock()
    seal = read(c.SEAL_PATH)
    gate = read(c.TARGET_GATE_PATH)
    replay = read(c.RESEARCH_DIR / "INDEPENDENT_SCORE_REPLAY.json")
    scorer = t_r3.load_certified_scorer()
    device = v2_c.get_device()

    val_packs = {f: v2_c.load_fold_data(f, "val", allow_target=False) for f in c.FOLDS}
    val_caches = {f: v2_c.load_fold_static_cache(f, "val", allow_target=False) for f in c.FOLDS}
    target_packs = {f: v2_c.load_fold_data(f, "test", allow_target=True) for f in c.FOLDS}
    target_caches = {f: v2_c.load_fold_static_cache(f, "test", allow_target=True) for f in c.FOLDS}

    val_regimes = {f: classify_early_regime(val_caches[f]) for f in c.FOLDS}
    test_regimes = {f: classify_early_regime(target_caches[f]) for f in c.FOLDS}
    val_true_rates = {f: _compute_cell_true_rates(val_packs[f]) for f in c.FOLDS}
    target_true_rates = {f: _compute_cell_true_rates(target_packs[f]) for f in c.FOLDS}
    w_masks = _window_masks()

    main_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []
    win_reg_rows: List[Dict[str, Any]] = []
    fidelity_rows: List[Dict[str, Any]] = []
    gain_rows: List[Dict[str, Any]] = []
    interv_rows: List[Dict[str, Any]] = []
    rate_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []

    unit_cache: Dict[str, Dict[str, Any]] = {}
    anchor_cache: Dict[Tuple[str, str, int], np.ndarray] = {}

    for arm in c.ARMS:
        for fold in c.FOLDS:
            cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
            vpack, tpack = val_packs[fold], target_packs[fold]
            vcache, tcache = val_caches[fold], target_caches[fold]
            v_reg_list, _ = val_regimes[fold]
            t_reg_list, _ = test_regimes[fold]

            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                umeta = seal["units"][uname]
                r10_meta = c.get_r10_checkpoint_meta(fold, seed)

                # Load certified target predictions
                with np.load(v2_c.ROOT / gate["predictions"][uname]["prediction_path"], allow_pickle=True) as zf:
                    t_q = zf["queries"].astype(np.float32)
                    t_dense = zf["dense"].astype(np.float32)
                    t_anc = zf["anchor"].astype(np.float32)
                anchor_cache[(arm, fold, seed)] = t_anc

                # Load sealed source predictions
                sp_path = r10_meta["source_predictions_path"] if arm == "V3-A0" else (c.FITS_DIR / uname / "source_predictions.npz")
                with np.load(sp_path, allow_pickle=True) as zf:
                    v_q = zf["queries"].astype(np.float32)
                    v_anc = zf["anchor"].astype(np.float32)
                v_dense = scorer.dense_from_queries(v_q).astype(np.float32)

                dec_v = diag_c.compute_decomposition(v_dense, v_anc, vpack)
                dec_t = diag_c.compute_decomposition(t_dense, t_anc, tpack)
                if max(dec_v["max_identity_err"], dec_t["max_identity_err"]) > 1e-12:
                    raise RuntimeError(f"MSE decomposition identity err > 1e-12 on {uname}")

                # Verify Anchor == A0 strictly
                max_anc_diff_vs_a0 = 0.0
                if arm != "V3-A0":
                    a0_anc = anchor_cache[("V3-A0", fold, seed)]
                    max_anc_diff_vs_a0 = float(np.max(np.abs(t_anc - a0_anc)))
                    if max_anc_diff_vs_a0 > 1e-6:
                        raise RuntimeError(f"Anchor mismatch {uname} vs V3-A0: {max_anc_diff_vs_a0}")

                for sname, dec_s, sc_pt, sc_mac in (
                    ("source_val", dec_v, umeta["source_val_point_MAPE"], umeta["source_val_macro_MAPE"]),
                    ("target", dec_t, replay["units"][uname]["point_MAPE"], replay["units"][uname]["macro_MAPE"]),
                ):
                    decomp_rows.append(
                        {
                            "unit": uname,
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "split": sname,
                            "summary_type": "unit",
                            "full_cells": dec_s["full_cells"],
                            "full_points": dec_s["full_points"],
                            "cert_point_MAPE": float(sc_pt),
                            "cert_macro_MAPE": float(sc_mac),
                            "full_MAE": dec_s["full_domain_macro_MAE"],
                            "full_RMSE": dec_s["full_domain_macro_RMSE"],
                            "inter_cells": dec_s["inter_cells"],
                            "inter_points": dec_s["inter_points"],
                            "inter_macro_MAPE": dec_s["inter_domain_macro_MAPE"],
                            "traj_MAE": dec_s["inter_traj_MAE"],
                            "traj_RMSE": dec_s["inter_traj_RMSE"],
                            "traj_MSE": dec_s["inter_traj_MSE"],
                            "anchor_MAE": dec_s["anchor_MAE"],
                            "anchor_bias": dec_s["anchor_bias"],
                            "anchor_MSE": dec_s["anchor_MSE"],
                            "change_MAE": dec_s["change_MAE"],
                            "change_bias": dec_s["change_bias"],
                            "change_MSE": dec_s["change_MSE"],
                            "cross_term": dec_s["cross_term"],
                            "slope_bias": dec_s["slope_bias"],
                            "max_identity_err": dec_s["max_identity_err"],
                            "max_anchor_diff_vs_A0": max_anc_diff_vs_a0 if sname == "target" else 0.0,
                        }
                    )

                # Window metrics on target (and full/windows on source_val)
                win_map: Dict[str, Dict[str, Any]] = {}
                for sname, p_dense, p_anc, pack_s in (
                    ("source_val", v_dense, v_anc, vpack),
                    ("target", t_dense, t_anc, tpack),
                ):
                    for wname, wmask in w_masks:
                        wdec = diag_c.compute_decomposition(p_dense, p_anc, pack_s, window_mask_extra=wmask)
                        if sname == "target":
                            win_map[wname] = wdec
                        win_reg_rows.append(
                            {
                                "unit": uname,
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "split": sname,
                                "slice_type": "window",
                                "slice_name": wname,
                                "full_cells": wdec["full_cells"],
                                "full_points": wdec["full_points"],
                                "full_macro_MAPE": wdec["full_domain_macro_MAPE"],
                                "full_point_MAPE": wdec["full_point_MAPE"],
                                "full_MAE": wdec["full_domain_macro_MAE"],
                                "inter_cells": wdec["inter_cells"],
                                "inter_points": wdec["inter_points"],
                                "anchor_MAE": wdec["anchor_MAE"],
                                "change_MAE": wdec["change_MAE"],
                                "change_MSE": wdec["change_MSE"],
                                "cross_term": wdec["cross_term"],
                                "slope_bias": wdec["slope_bias"],
                            }
                        )

                # Outside-support metrics on ISU_ILCC target (NA on MATR)
                if fold == "ISU_ILCC":
                    out_isu = _compute_isu_outside_metrics(t_q, t_dense, t_anc, tpack)
                else:
                    out_isu = {
                        k: {
                            "full_cells": 0, "full_points": 0, "full_macro_MAPE": float("nan"),
                            "full_point_MAPE": float("nan"), "full_MAE": float("nan"),
                            "inter_cells": 0, "inter_points": 0, "anchor_MAE": float("nan"),
                            "change_MAE": float("nan"), "change_MSE": float("nan"),
                            "cross_term": float("nan"), "slope_bias": float("nan"),
                        }
                        for k in ("isu_gt3187_sparse", "isu_gt3187_dense", "isu_gt3197_dense")
                    }
                for out_name, od in out_isu.items():
                    win_reg_rows.append(
                        {
                            "unit": uname,
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "split": "target",
                            "slice_type": "outside_support",
                            "slice_name": out_name,
                            **od,
                        }
                    )

                # Early-regime metrics on source_val and target
                for sname, p_dense, p_anc, pack_s, reg_list in (
                    ("source_val", v_dense, v_anc, vpack, v_reg_list),
                    ("target", t_dense, t_anc, tpack, t_reg_list),
                ):
                    reg_arr = np.asarray(reg_list, dtype=object)
                    for rname in REGIME_NAMES:
                        cmask = reg_arr == rname
                        # compute_decomposition filters valid_cell_mask on inter; build full cell slice cleanly via mask
                        w_full_m = cmask[:, None].repeat(5000, axis=1)
                        rdec = diag_c.compute_decomposition(p_dense, p_anc, pack_s, window_mask_extra=w_full_m, valid_cell_mask=cmask)
                        win_reg_rows.append(
                            {
                                "unit": uname,
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "split": sname,
                                "slice_type": "early_regime",
                                "slice_name": rname,
                                "full_cells": rdec["full_cells"],
                                "full_points": rdec["full_points"],
                                "full_macro_MAPE": rdec["full_domain_macro_MAPE"],
                                "full_point_MAPE": rdec["full_point_MAPE"],
                                "full_MAE": rdec["full_domain_macro_MAE"],
                                "inter_cells": rdec["inter_cells"],
                                "inter_points": rdec["inter_points"],
                                "anchor_MAE": rdec["anchor_MAE"],
                                "change_MAE": rdec["change_MAE"],
                                "change_MSE": rdec["change_MSE"],
                                "cross_term": rdec["cross_term"],
                                "slope_bias": rdec["slope_bias"],
                            }
                        )

                # Training cost
                if arm == "V3-A0":
                    best_upd = int(umeta["best_update"])
                    steps = best_upd
                    stop_r = "REUSED_P1B1"
                    tr_sec = 0.0
                    peak_mb = 0.0
                    trainable_p = 0
                    frozen_p = c.FROZEN_ANCHOR_PARAM_COUNT
                    best_pt_val = float(umeta["source_val_point_MAPE"])
                    best_mac_val = float(umeta["source_val_macro_MAPE"])
                    dev_str = "REUSED_P1B1_HISTORICAL"
                else:
                    fit_doc = read(c.FITS_DIR / uname / "fit.json")
                    best_upd = int(fit_doc["best_update"])
                    steps = int(fit_doc["steps"])
                    stop_r = str(fit_doc["stop_reason"])
                    tr_sec = float(fit_doc["timing_sec"]["total"])
                    peak_mb = float(fit_doc["peak_vram_mb"]["allocated"])
                    trainable_p = c.TRAINABLE_PARAM_COUNT
                    frozen_p = c.FROZEN_ANCHOR_PARAM_COUNT
                    best_pt_val = float(fit_doc["source_native_point_MAPE"])
                    best_mac_val = float(fit_doc["source_macro_MAPE"])
                    dev_str = str(fit_doc.get("gpu_name", fit_doc.get("device", str(device))))

                cost_rows.append(
                    {
                        "unit": uname,
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "best_update": best_upd,
                        "steps": steps,
                        "stop_reason": stop_r,
                        "best_val_point_MAPE": best_pt_val,
                        "best_val_macro_MAPE": best_mac_val,
                        "train_seconds": tr_sec,
                        "sec_per_update": tr_sec / max(steps, 1),
                        "peak_vram_mb": peak_mb,
                        "trainable_params": trainable_p,
                        "frozen_params": frozen_p,
                        "device": dev_str,
                    }
                )

                main_rows.append(
                    {
                        "unit": uname,
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "record_type": "unit",
                        "source_val_macro_MAPE": float(umeta["source_val_macro_MAPE"]),
                        "source_val_point_MAPE": float(umeta["source_val_point_MAPE"]),
                        "target_full_macro_MAPE": float(replay["units"][uname]["macro_MAPE"]),
                        "target_full_point_MAPE": float(replay["units"][uname]["point_MAPE"]),
                        "target_MAE": dec_t["full_domain_macro_MAE"],
                        "target_RMSE": dec_t["full_domain_macro_RMSE"],
                        "near_MAPE": win_map["near"]["full_domain_macro_MAPE"],
                        "mid_MAPE": win_map["mid"]["full_domain_macro_MAPE"],
                        "far800_MAPE": win_map["far800"]["full_domain_macro_MAPE"],
                        "far1000_MAPE": win_map["far1000"]["full_domain_macro_MAPE"],
                        "tail_MAPE": win_map["tail"]["full_domain_macro_MAPE"],
                        "target_anchor_MAE": dec_t["anchor_MAE"],
                        "target_change_MAE": dec_t["change_MAE"],
                        "target_change_MSE": dec_t["change_MSE"],
                        "target_cross_term": dec_t["cross_term"],
                        "target_slope_bias": dec_t["slope_bias"],
                        "outside_gt3187_sparse_MAPE": out_isu["isu_gt3187_sparse"]["full_macro_MAPE"],
                        "outside_gt3187_dense_MAPE": out_isu["isu_gt3187_dense"]["full_macro_MAPE"],
                        "outside_gt3197_dense_MAPE": out_isu["isu_gt3197_dense"]["full_macro_MAPE"],
                        "trainable_params": trainable_p,
                        "frozen_params": frozen_p,
                        "best_update": best_upd,
                        "train_seconds": tr_sec,
                        "peak_vram_mb": peak_mb,
                    }
                )

                # Rate correlation for ALL 3 arms (A0, A1, A2) on target & source_val
                unit_ssm_t: Optional[Dict[str, Any]] = None
                if arm != "V3-A0":
                    ckpt = torch.load(v2_c.ROOT / umeta["checkpoint_path"], map_location=device, weights_only=False)
                    mod = OCMambaV3Model(arm, cal, r10_meta["checkpoint_path"], seed=seed).to(device=device, dtype=torch.float32)
                    mod.load_trainable_state_dict(ckpt["trainable_model"])

                    for sname, scache_s, pack_s, reg_list in (
                        ("source_val", vcache, vpack, v_reg_list),
                        ("target", tcache, tpack, t_reg_list),
                    ):
                        diag_s = _collect_ssm_diagnostics_and_interventions(mod, scache_s, scorer, device)
                        if sname == "target":
                            unit_ssm_t = diag_s["ssm"]
                        ssm_arr = diag_s["ssm"]
                        reg_arr = np.asarray(reg_list, dtype=object)

                        # Fidelity & gain: overall + 3 regimes
                        slice_defs = [("overall", np.ones((len(pack_s["ids"]),), dtype=bool))] + [
                            (rn, reg_arr == rn) for rn in REGIME_NAMES
                        ]
                        for r_label, cmask in slice_defs:
                            if int(cmask.sum()) == 0:
                                continue
                            fidelity_rows.append(
                                {
                                    "unit": uname,
                                    "arm": arm,
                                    "fold": fold,
                                    "seed": seed,
                                    "split": sname,
                                    "regime": r_label,
                                    **_summarize_fidelity_slice(ssm_arr, cmask),
                                }
                            )
                            gain_rows.append(
                                {
                                    "unit": uname,
                                    "arm": arm,
                                    "fold": fold,
                                    "seed": seed,
                                    "split": sname,
                                    "regime": r_label,
                                    **_summarize_gain_slice(ssm_arr, cmask),
                                }
                            )

                        # Frozen state interventions
                        orig_dec = diag_c.compute_decomposition(diag_s["interv_dense"]["original"], diag_s["a1"], pack_s)
                        orig_q = diag_s["interv_queries"]["original"]
                        for int_name, int_dense in diag_s["interv_dense"].items():
                            dec_i = diag_c.compute_decomposition(int_dense, diag_s["a1"], pack_s)
                            dq = diag_c.to_native_f64(diag_s["interv_queries"][int_name]) - diag_c.to_native_f64(orig_q)
                            interv_rows.append(
                                {
                                    "unit": uname,
                                    "arm": arm,
                                    "fold": fold,
                                    "seed": seed,
                                    "split": sname,
                                    "intervention": int_name,
                                    "full_macro_MAPE": dec_i["full_domain_macro_MAPE"],
                                    "full_point_MAPE": dec_i["full_point_MAPE"],
                                    "change_MAE": dec_i["change_MAE"],
                                    "change_MSE": dec_i["change_MSE"],
                                    "slope_bias": dec_i["slope_bias"],
                                    "delta_full_macro_MAPE": dec_i["full_domain_macro_MAPE"] - orig_dec["full_domain_macro_MAPE"],
                                    "delta_change_MAE": dec_i["change_MAE"] - orig_dec["change_MAE"],
                                    "delta_change_MSE": dec_i["change_MSE"] - orig_dec["change_MSE"],
                                    "abs_delta_H_mean": float(np.mean(np.abs(dq))),
                                    "abs_delta_H_max": float(np.max(np.abs(dq))),
                                }
                            )

                # Rate correlation (pred trajectory slope vs true log/native rate on full + subwindows)
                for sname, p_dense, p_anc, pack_s, trates, reg_list in (
                    ("source_val", v_dense, v_anc, vpack, val_true_rates[fold], v_reg_list),
                    ("target", t_dense, t_anc, tpack, target_true_rates[fold], t_reg_list),
                ):
                    slope_true_nat, rate_true_log, _ = trates
                    dec_full = diag_c.compute_decomposition(p_dense, p_anc, pack_s)
                    icells = dec_full["inter_cell_rows"]
                    if not icells:
                        continue
                    c_idx = np.array([r["cell_idx"] for r in icells], dtype=np.int64)
                    pred_sl = np.array([r["slope_hat"] for r in icells], dtype=np.float64)
                    true_nat = slope_true_nat[c_idx]
                    true_log = rate_true_log[c_idx]
                    # Check r_last correlation with true_log when sname=='target' and arm!='V3-A0'
                    r_last_vals = unit_ssm_t["r_last"][c_idx].astype(np.float64) if (sname == "target" and unit_ssm_t is not None) else np.full_like(pred_sl, np.nan)
                    rate_rows.append(
                        {
                            "unit": uname,
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "split": sname,
                            "cells": len(c_idx),
                            "pearson_pred_slope_vs_true_nat": _safe_pearson(pred_sl, true_nat),
                            "spearman_pred_slope_vs_true_nat": _safe_spearman(pred_sl, true_nat),
                            "pearson_pred_slope_vs_neg_log_rate": _safe_pearson(pred_sl, -true_log),
                            "spearman_pred_slope_vs_neg_log_rate": _safe_spearman(pred_sl, -true_log),
                            "pearson_r_last_vs_true_log_rate": _safe_pearson(r_last_vals, true_log),
                            "spearman_r_last_vs_true_log_rate": _safe_spearman(r_last_vals, true_log),
                            "pred_slope_mean": float(np.nanmean(pred_sl)),
                            "true_slope_nat_mean": float(np.nanmean(true_nat)),
                            "true_log_rate_mean": float(np.nanmean(true_log)),
                        }
                    )

                unit_cache[uname] = {
                    "dec_v": dec_v,
                    "dec_t": dec_t,
                    "out_isu": out_isu,
                }

    # Add fold_mean and two_domain_equal_mean summary rows to MAIN_METRICS.csv & ANCHOR_CHANGE_DECOMPOSITION.csv
    num_main_keys = [
        k for k in main_rows[0]
        if k not in ("unit", "arm", "fold", "seed", "record_type", "trainable_params", "frozen_params")
    ]
    summary_main: List[Dict[str, Any]] = []
    for arm in c.ARMS:
        fold_means: Dict[str, Dict[str, Any]] = {}
        for fold in c.FOLDS:
            sub = [r for r in main_rows if r["arm"] == arm and r["fold"] == fold]
            f_row: Dict[str, Any] = {
                "unit": f"{fold}__{arm}__mean",
                "arm": arm,
                "fold": fold,
                "seed": 0,
                "record_type": "fold_mean",
                "trainable_params": sub[0]["trainable_params"],
                "frozen_params": sub[0]["frozen_params"],
            }
            for k in num_main_keys:
                f_row[k] = _finite_mean([r[k] for r in sub])
            summary_main.append(f_row)
            fold_means[fold] = f_row

        eq_row: Dict[str, Any] = {
            "unit": f"TWO_DOMAIN_EQUAL__{arm}",
            "arm": arm,
            "fold": "TWO_DOMAIN_EQUAL",
            "seed": 0,
            "record_type": "two_domain_equal_mean",
            "trainable_params": fold_means["ISU_ILCC"]["trainable_params"],
            "frozen_params": fold_means["ISU_ILCC"]["frozen_params"],
        }
        for k in num_main_keys:
            if k.startswith("outside_gt"):
                eq_row[k] = fold_means["ISU_ILCC"][k]
            else:
                eq_row[k] = _finite_mean([fold_means[f][k] for f in c.FOLDS])
        summary_main.append(eq_row)

    # Summary decomposition rows
    decomp_num_keys = [k for k in decomp_rows[0] if k not in ("unit", "arm", "fold", "seed", "split", "summary_type")]
    decomp_sum: List[Dict[str, Any]] = []
    for arm in c.ARMS:
        for sname in ("source_val", "target"):
            fmap: Dict[str, Dict[str, Any]] = {}
            for fold in c.FOLDS:
                sub = [r for r in decomp_rows if r["arm"] == arm and r["fold"] == fold and r["split"] == sname]
                fr: Dict[str, Any] = {
                    "unit": f"{fold}__{arm}__{sname}__mean",
                    "arm": arm, "fold": fold, "seed": 0, "split": sname, "summary_type": "fold_mean",
                }
                for k in decomp_num_keys:
                    fr[k] = _finite_mean([r[k] for r in sub])
                decomp_sum.append(fr)
                fmap[fold] = fr
            eqr: Dict[str, Any] = {
                "unit": f"TWO_DOMAIN_EQUAL__{arm}__{sname}",
                "arm": arm, "fold": "TWO_DOMAIN_EQUAL", "seed": 0, "split": sname, "summary_type": "two_domain_equal_mean",
            }
            for k in decomp_num_keys:
                eqr[k] = _finite_mean([fmap[f][k] for f in c.FOLDS])
            decomp_sum.append(eqr)

    # Paired bootstrap statistics on target
    for pair_name, a_new, a_ref in (
        ("A2_vs_A1", "V3-A2", "V3-A1"),
        ("A2_vs_A0", "V3-A2", "V3-A0"),
        ("A1_vs_A0", "V3-A1", "V3-A0"),
    ):
        for fold in c.FOLDS:
            full_diffs_all: List[np.ndarray] = []
            cmae_diffs_all: List[np.ndarray] = []
            cmse_diffs_all: List[np.ndarray] = []
            for seed in c.SEEDS:
                un_n = f"{fold}__{a_new}__{seed}"
                un_r = f"{fold}__{a_ref}__{seed}"
                # Full cohort paired by cell_idx
                fn = {r["cell_idx"]: r for r in unit_cache[un_n]["dec_t"]["full_cell_rows"]}
                fr = {r["cell_idx"]: r for r in unit_cache[un_r]["dec_t"]["full_cell_rows"]}
                cf = sorted(set(fn) & set(fr))
                df_mape = np.array([fn[i]["traj_MAPE"] - fr[i]["traj_MAPE"] for i in cf], dtype=np.float64)
                full_diffs_all.append(df_mape)

                # Valid-anchor intersection paired by cell_idx
                vn = {r["cell_idx"]: r for r in unit_cache[un_n]["dec_t"]["inter_cell_rows"]}
                vr = {r["cell_idx"]: r for r in unit_cache[un_r]["dec_t"]["inter_cell_rows"]}
                cv = sorted(set(vn) & set(vr))
                dc_mae = np.array([vn[i]["change_MAE"] - vr[i]["change_MAE"] for i in cv], dtype=np.float64)
                dc_mse = np.array([vn[i]["change_MSE"] - vr[i]["change_MSE"] for i in cv], dtype=np.float64)
                cmae_diffs_all.append(dc_mae)
                cmse_diffs_all.append(dc_mse)

                for m_name, d_arr in (
                    ("full_cell_MAPE_pp", df_mape),
                    ("inter_change_MAE", dc_mae),
                    ("inter_change_MSE", dc_mse),
                ):
                    st = _paired_bootstrap_stats(d_arr)
                    paired_rows.append(
                        {"comparison": pair_name, "scope": "unit", "fold": fold, "seed": seed, "metric": m_name, **st}
                    )
            for m_name, d_cat in (
                ("full_cell_MAPE_pp", np.concatenate(full_diffs_all)),
                ("inter_change_MAE", np.concatenate(cmae_diffs_all)),
                ("inter_change_MSE", np.concatenate(cmse_diffs_all)),
            ):
                st = _paired_bootstrap_stats(d_cat)
                paired_rows.append(
                    {"comparison": pair_name, "scope": "fold_pooled_seeds", "fold": fold, "seed": 0, "metric": m_name, **st}
                )

    # Save all 9 CSVs atomically
    csv_specs = [
        ("MAIN_METRICS.csv", main_rows + summary_main),
        ("ANCHOR_CHANGE_DECOMPOSITION.csv", decomp_rows + decomp_sum),
        ("WINDOW_REGIME_METRICS.csv", win_reg_rows),
        ("PHYSICAL_STATE_FIDELITY.csv", fidelity_rows),
        ("INNOVATION_GAIN_DISTRIBUTION.csv", gain_rows),
        ("FROZEN_STATE_INTERVENTIONS.csv", interv_rows),
        ("RATE_CORRELATION.csv", rate_rows),
        ("PAIRED_STATISTICS.csv", paired_rows),
        ("TRAINING_COST.csv", cost_rows),
    ]
    for fname, rows in csv_specs:
        v2_c.write_csv_atomic(c.RESEARCH_DIR / fname, list(rows[0].keys()), rows)

    # ── Decision Matrix (Sec 5 & Sec 10.4 + Physical-State Bypass Check) ──
    eq_by_arm = {r["arm"]: r for r in summary_main if r["record_type"] == "two_domain_equal_mean"}
    a0_eq, a1_eq, a2_eq = eq_by_arm["V3-A0"], eq_by_arm["V3-A1"], eq_by_arm["V3-A2"]

    # Check 4/4 or 3/4 context wins of A2 over A1 on target Change MAE
    a2_vs_a1_cmae_wins = sum(
        1 for r in paired_rows
        if r["comparison"] == "A2_vs_A1" and r["scope"] == "unit" and r["metric"] == "inter_change_MAE" and r["mean_diff"] < 0.0
    )
    a2_vs_a1_full_wins = sum(
        1 for r in paired_rows
        if r["comparison"] == "A2_vs_A1" and r["scope"] == "unit" and r["metric"] == "full_cell_MAPE_pp" and r["mean_diff"] < 0.0
    )

    # Source-val significant_early_decay |slope_bias| check
    sv_sig_a1 = _finite_mean([
        abs(r["slope_bias"]) for r in win_reg_rows
        if r["arm"] == "V3-A1" and r["split"] == "source_val" and r["slice_type"] == "early_regime" and r["slice_name"] == "significant_early_decay"
    ])
    sv_sig_a2 = _finite_mean([
        abs(r["slope_bias"]) for r in win_reg_rows
        if r["arm"] == "V3-A2" and r["split"] == "source_val" and r["slice_type"] == "early_regime" and r["slice_name"] == "significant_early_decay"
    ])

    # Physical state fidelity & anti-bypass check on V3-A2 target
    a2_fid_t = [r for r in fidelity_rows if r["arm"] == "V3-A2" and r["split"] == "target" and r["regime"] == "overall"]
    a2_gain_t = [r for r in gain_rows if r["arm"] == "V3-A2" and r["split"] == "target" and r["regime"] == "overall"]
    a2_int_zero_dr = [r for r in interv_rows if r["arm"] == "V3-A2" and r["split"] == "target" and r["intervention"] == "zero_dr"]
    a2_int_mean_dr = [r for r in interv_rows if r["arm"] == "V3-A2" and r["split"] == "target" and r["intervention"] == "mean_replace_dr"]
    a2_int_zero_inn = [r for r in interv_rows if r["arm"] == "V3-A2" and r["split"] == "target" and r["intervention"] == "zero_innov_all"]
    a2_int_zero_z = [r for r in interv_rows if r["arm"] == "V3-A2" and r["split"] == "target" and r["intervention"] == "zero_z"]

    dr_sens_mean = _finite_mean([r["abs_delta_H_mean"] for r in a2_int_zero_dr])
    dr_mean_rep_d_cmae = _finite_mean([r["delta_change_MAE"] for r in a2_int_mean_dr])
    inn_sens_mean = _finite_mean([r["abs_delta_H_mean"] for r in a2_int_zero_inn])
    inn_d_cmae = _finite_mean([r["delta_change_MAE"] for r in a2_int_zero_inn])
    kd_mean_a2 = _finite_mean([r["K_d_mq1_mean"] for r in a2_gain_t])
    kd_sat_total = _finite_mean([r["K_d_low_sat_frac"] + r["K_d_high_sat_frac"] for r in a2_gain_t])
    post_r_a2 = _finite_mean([r["post_d_vs_lk_pearson"] for r in a2_fid_t])
    holdout_61_r_a2 = _finite_mean([r["holdout_61_100_d_vs_lk_pearson"] for r in a2_fid_t])

    physical_state_bypass_check = {
        "pass": bool(
            (dr_sens_mean > 1e-4 or inn_sens_mean > 1e-4)
            and (dr_mean_rep_d_cmae > 0.0 or inn_d_cmae > 0.0)
            and (kd_mean_a2 > c.KD_MIN + 0.01)
        ),
        "a2_zero_dr_abs_delta_H_mean": dr_sens_mean,
        "a2_mean_replace_dr_delta_change_MAE": dr_mean_rep_d_cmae,
        "a2_zero_innov_abs_delta_H_mean": inn_sens_mean,
        "a2_zero_innov_delta_change_MAE": inn_d_cmae,
        "a2_zero_z_delta_change_MAE": _finite_mean([r["delta_change_MAE"] for r in a2_int_zero_z]),
        "a2_K_d_mq1_mean": kd_mean_a2,
        "a2_K_d_boundary_sat_frac": kd_sat_total,
        "a2_post_d_vs_lk_pearson": post_r_a2,
        "a2_holdout_61_100_d_vs_lk_pearson": holdout_61_r_a2,
    }

    # Check no catastrophic ISU outside-support collapse (within <= +2.0 pp or improved vs A1)
    isu_no_collapse = bool(
        (a2_eq["outside_gt3187_sparse_MAPE"] <= a1_eq["outside_gt3187_sparse_MAPE"] + 2.0)
        and (a2_eq["outside_gt3187_dense_MAPE"] <= a1_eq["outside_gt3187_dense_MAPE"] + 2.0)
        and (a2_eq["outside_gt3197_dense_MAPE"] <= a1_eq["outside_gt3197_dense_MAPE"] + 2.0)
    )

    mechanism_checks = {
        "1_two_domain_change_MAE_decreased": bool(a2_eq["target_change_MAE"] < a1_eq["target_change_MAE"]),
        "2_two_domain_change_MSE_decreased": bool(a2_eq["target_change_MSE"] < a1_eq["target_change_MSE"]),
        "3_at_least_3_of_4_units_change_MAE_improved": bool(a2_vs_a1_cmae_wins >= 3),
        "4_source_val_sig_early_decay_abs_slope_bias_improved": bool(sv_sig_a2 < sv_sig_a1),
        "5_physical_fidelity_and_non_bypass_pass": bool(physical_state_bypass_check["pass"] and np.isfinite(post_r_a2) and post_r_a2 > 0.3),
        "6_isu_outside_support_no_catastrophic_collapse": isu_no_collapse,
    }
    mechanism_supported = bool(all(mechanism_checks.values()))

    a2_beats_a0_full_mape = bool(a2_eq["target_full_macro_MAPE"] < a0_eq["target_full_macro_MAPE"])
    a2_beats_a0_point_mape = bool(a2_eq["target_full_point_MAPE"] < a0_eq["target_full_point_MAPE"])
    a2_beats_a0_change_mae = bool(a2_eq["target_change_MAE"] < a0_eq["target_change_MAE"])
    a2_beats_a0_change_mse = bool(a2_eq["target_change_MSE"] < a0_eq["target_change_MSE"])
    overall_model_competitive = bool(
        a2_beats_a0_full_mape and a2_beats_a0_change_mae and a2_beats_a0_change_mse and physical_state_bypass_check["pass"]
    )

    if not physical_state_bypass_check["pass"]:
        joint_verdict = "PHYSICAL_STATE_BYPASS_NOT_SUPPORTED"
    elif mechanism_supported and overall_model_competitive:
        joint_verdict = "STRONG_POSITIVE_BOTH_MECHANISM_AND_MODEL_COMPETITIVE"
    elif mechanism_supported and not overall_model_competitive:
        joint_verdict = "MECHANISM_SUPPORTED_OVERALL_PARITY_OR_ANCHOR_LIMITED"
    elif (not mechanism_supported) and (a2_eq["target_full_macro_MAPE"] < a1_eq["target_full_macro_MAPE"] and a2_beats_a0_full_mape):
        joint_verdict = "MODEL_IMPROVED_BY_NON_MECHANISM_FACTORS_BYPASS_WARNING"
    elif (
        a2_eq["target_change_MAE"] >= a1_eq["target_change_MAE"]
        and a2_eq["target_change_MSE"] >= a1_eq["target_change_MSE"]
        and a2_vs_a1_cmae_wins <= 1
    ):
        joint_verdict = "MECHANISM_NOT_SUPPORTED_NEGATIVE"
    else:
        joint_verdict = "INCONCLUSIVE_MIXED_EVIDENCE"

    decision_doc = {
        "spec_version": c.SPEC_VERSION,
        "lock_sha256": lock_sha,
        "two_domain_equal_summary": {
            arm: {
                "target_full_macro_MAPE": float(row["target_full_macro_MAPE"]),
                "target_full_point_MAPE": float(row["target_full_point_MAPE"]),
                "target_MAE": float(row["target_MAE"]),
                "target_RMSE": float(row["target_RMSE"]),
                "target_anchor_MAE": float(row["target_anchor_MAE"]),
                "target_change_MAE": float(row["target_change_MAE"]),
                "target_change_MSE": float(row["target_change_MSE"]),
                "target_cross_term": float(row["target_cross_term"]),
                "target_slope_bias": float(row["target_slope_bias"]),
                "outside_gt3187_sparse_MAPE": float(row["outside_gt3187_sparse_MAPE"]),
                "outside_gt3187_dense_MAPE": float(row["outside_gt3187_dense_MAPE"]),
                "outside_gt3197_dense_MAPE": float(row["outside_gt3197_dense_MAPE"]),
                "source_val_macro_MAPE": float(row["source_val_macro_MAPE"]),
                "source_val_point_MAPE": float(row["source_val_point_MAPE"]),
            }
            for arm, row in eq_by_arm.items()
        },
        "pairwise_summary": {
            "A2_minus_A1_full_macro_MAPE_pp": float(a2_eq["target_full_macro_MAPE"] - a1_eq["target_full_macro_MAPE"]),
            "A2_minus_A1_change_MAE": float(a2_eq["target_change_MAE"] - a1_eq["target_change_MAE"]),
            "A2_minus_A1_change_MSE": float(a2_eq["target_change_MSE"] - a1_eq["target_change_MSE"]),
            "A2_vs_A1_unit_change_MAE_wins_of_4": int(a2_vs_a1_cmae_wins),
            "A2_vs_A1_unit_full_MAPE_wins_of_4": int(a2_vs_a1_full_wins),
            "A2_minus_A0_full_macro_MAPE_pp": float(a2_eq["target_full_macro_MAPE"] - a0_eq["target_full_macro_MAPE"]),
            "A2_minus_A0_full_point_MAPE_pp": float(a2_eq["target_full_point_MAPE"] - a0_eq["target_full_point_MAPE"]),
            "A2_minus_A0_change_MAE": float(a2_eq["target_change_MAE"] - a0_eq["target_change_MAE"]),
            "A2_minus_A0_change_MSE": float(a2_eq["target_change_MSE"] - a0_eq["target_change_MSE"]),
            "source_val_sig_early_decay_abs_slope_bias_A1": sv_sig_a1,
            "source_val_sig_early_decay_abs_slope_bias_A2": sv_sig_a2,
        },
        "physical_state_bypass_check": physical_state_bypass_check,
        "layer1_mechanism_checks": mechanism_checks,
        "MECHANISM_SUPPORTED": mechanism_supported,
        "layer2_model_competitiveness_checks": {
            "a2_beats_a0_full_macro_MAPE": a2_beats_a0_full_mape,
            "a2_beats_a0_full_point_MAPE": a2_beats_a0_point_mape,
            "a2_beats_a0_change_MAE": a2_beats_a0_change_mae,
            "a2_beats_a0_change_MSE": a2_beats_a0_change_mse,
        },
        "OVERALL_MODEL_COMPETITIVE": overall_model_competitive,
        "joint_decision": joint_verdict,
        "rwth_or_extended_domains_touched": False,
        "note": (
            "Two-fold ISU_ILCC / MATR mechanism validation with frozen Route-10 Anchor. "
            "Extended 8 domains (including RWTH) were strictly untouched."
        ),
    }
    c.write_strict_json_atomic(c.RESEARCH_DIR / "RESEARCH_DECISION.json", decision_doc)
    print(json.dumps({
        "status": "DIAGNOSTICS_COMPLETE",
        "joint_decision": joint_verdict,
        "MECHANISM_SUPPORTED": mechanism_supported,
        "OVERALL_MODEL_COMPETITIVE": overall_model_competitive,
        "csv_count": len(csv_specs),
    }, indent=2, ensure_ascii=False))


def main() -> None:
    run_all_diagnostics()


if __name__ == "__main__":
    main()
