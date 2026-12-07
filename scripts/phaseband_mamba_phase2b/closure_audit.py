"""PhaseBand-Mamba Phase 2B Closure Audit — Zero Training, Frozen Checkpoints Only.

Strictly preserves A2-NO-GO and A3-NO-GO, leaves pre-registered gates and original
reports/phaseband_mamba_phase2b/* files untouched, and keeps the 171 test cells sealed.

Outputs written to reports/phaseband_mamba_phase2b_closure/:
  1. strict_gate_readjudication.csv
  2. a3_param_distribution_and_oracle_gap.csv
  3. paired_per_cell_metrics.csv
  4. paired_bootstrap_summary.csv
  5. a3_horizon_residual_audit.csv
  6. a3_oracle_vs_pred_gap.csv
  7. interface_config_audit.csv
  8. phase2b_closure_audit.md
"""
from __future__ import annotations

import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phaseband_mamba_phase2a.analytic import (
    ANALYTIC_W,
    PARAM_BOUNDS,
    PARAM_NAMES,
    np_degradation_integral,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data, slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.models import (
    RESIDUAL_BUDGET_HORIZONS,
    build_phase2b_arm,
)
from scripts.phaseband_mamba_phase2b.run_phase2b import CKPT_DIR, EVAL_BATCH_SIZE, FULL_CUTOFFS, SEEDS

AUDIT_ARMS: Tuple[str, ...] = ("A1", "A2", "A3")
ORIG_DIR = REPO_ROOT / "reports" / "phaseband_mamba_phase2b"
OUT_DIR = REPO_ROOT / "reports" / "phaseband_mamba_phase2b_closure"
MANIFEST_PATH = REPO_ROOT / "reports" / "birole_pr_mamba_phase0r_audit" / "split_manifest.csv"
ORACLE_CSV_PATH = REPO_ROOT / "reports" / "phaseband_mamba_phase2a" / "s3p0_oracle_results.csv"

NORM_BOUND_TOLS: Tuple[float, ...] = (1e-4, 1e-3, 1e-2)
HORIZON_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("H1_short_[1,100]", 1, 100),
    ("H2_medium_[101,500]", 101, 500),
    ("H3_long_[501,1000]", 501, 1000),
    ("H4_ultralong_[1001,5000]", 1001, 5000),
    ("H34_long_all_[501,5000]", 501, 5000),
    ("ALL_[1,5000]", 1, 5000),
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Pure Audit Helpers (Directly Unit-Tested)
# ---------------------------------------------------------------------------

def adjudicate_strict_fixed100(
    a1_f100: Dict[int, float],
    arm_f100: Dict[int, float],
    seeds: Sequence[int] = SEEDS,
) -> Dict[str, Any]:
    """Strict non-degradation on Fixed-100 Macro MAPE: mean >= 0 AND all seeds >= 0."""
    deltas = [float(a1_f100[s] - arm_f100[s]) for s in seeds]
    mean_delta = float(np.mean(deltas))
    strict_mean_pass = mean_delta >= 0.0
    strict_all_seeds_pass = all(d >= 0.0 for d in deltas)
    return {
        "deltas": deltas,
        "mean_delta_pp": mean_delta,
        "strict_mean_pass": strict_mean_pass,
        "strict_all_seeds_pass": strict_all_seeds_pass,
        "strict_non_degrading": bool(strict_mean_pass and strict_all_seeds_pass),
    }


def compute_normalized_bound_stats(vals: np.ndarray, lo: float, hi: float) -> Dict[str, float]:
    """Compute physical quantiles & exact normalized bound-hit rates using true span = hi - lo."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("vals must be a non-empty 1D array")
    span = float(hi - lo)
    if span <= 0.0:
        raise ValueError(f"Invalid bounds ({lo}, {hi})")

    u = (arr - float(lo)) / span
    d_edge = np.minimum(u, 1.0 - u)
    p05, p10, p25, p50, p75, p90, p95 = np.quantile(arr, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]).tolist()
    up10, up50, up90 = np.quantile(u, [0.10, 0.50, 0.90]).tolist()
    dp05, dp50 = np.quantile(d_edge, [0.05, 0.50]).tolist()

    out: Dict[str, float] = {
        "n": float(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p05": float(p05),
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "p95": float(p95),
        "max": float(np.max(arr)),
        "iqr": float(p75 - p25),
        "u_min": float(np.min(u)),
        "u_p10": float(up10),
        "u_p50": float(up50),
        "u_p90": float(up90),
        "u_max": float(np.max(u)),
        "d_edge_p05": float(dp05),
        "d_edge_p50": float(dp50),
    }
    for tol in NORM_BOUND_TOLS:
        tag = f"{tol:.0e}".replace("e-0", "e-")
        hit_lo = u <= tol
        hit_hi = (1.0 - u) <= tol
        out[f"hit_lo_{tag}_pct"] = float(np.mean(hit_lo) * 100.0)
        out[f"hit_hi_{tag}_pct"] = float(np.mean(hit_hi) * 100.0)
        out[f"hit_any_{tag}_pct"] = float(np.mean(hit_lo | hit_hi) * 100.0)
    return out


def paired_cluster_bootstrap(
    a1_vals: np.ndarray,
    arm_vals: np.ndarray,
    cluster_ids: Sequence[Any],
    weights: Optional[np.ndarray] = None,
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Cluster-bootstrap paired comparison (positive diff means arm improves over A1).

    When ``weights`` is provided, computes weighted ratio (sum(w * v) / sum(w)) inside each
    resampled aging-condition cluster draw. If ``n_clusters < 2`` (e.g., CALCE with 1 cluster),
    CI fields are set to ``NaN`` with ``ci_status = 'degenerate_single_cluster'``.
    """
    v1 = np.asarray(a1_vals, dtype=np.float64)
    v2 = np.asarray(arm_vals, dtype=np.float64)
    cids = np.asarray(list(cluster_ids))
    if not (len(v1) == len(v2) == len(cids)) or len(v1) == 0:
        raise ValueError("Mismatched or empty paired arrays")

    w = np.ones_like(v1, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if np.any(w <= 0):
        raise ValueError("All weights must be strictly positive")

    w_sum = float(np.sum(w))
    if weights is None:
        m1 = float(np.mean(v1))
        m2 = float(np.mean(v2))
    else:
        m1 = float(np.sum(w * v1) / w_sum)
        m2 = float(np.sum(w * v2) / w_sum)

    diff_cell = v1 - v2
    delta_mean = float(m1 - m2)
    rel_imp_pct = float(100.0 * delta_mean / max(m1, 1e-12))

    # Cluster inventory
    cl_to_idx: Dict[Any, np.ndarray] = {}
    for cid in dict.fromkeys(cids.tolist()):
        cl_to_idx[cid] = np.nonzero(cids == cid)[0]
    clusters = list(cl_to_idx.values())
    n_clusters = len(clusters)
    cl_sizes = np.array([len(ix) for ix in clusters], dtype=np.int64)

    # Pre-aggregate per-cluster sufficient statistics (O(n_clusters) per bootstrap draw!)
    cl_w = np.array([float(np.sum(w[ix])) for ix in clusters], dtype=np.float64)
    cl_wv1 = np.array([float(np.sum(w[ix] * v1[ix])) for ix in clusters], dtype=np.float64)
    cl_wv2 = np.array([float(np.sum(w[ix] * v2[ix])) for ix in clusters], dtype=np.float64)

    n_imp = int(np.sum(diff_cell > 0.0))
    n_worse = int(np.sum(diff_cell < 0.0))
    n_tie = int(len(diff_cell) - n_imp - n_worse)

    a1_p50, a1_p90, a1_p95 = np.quantile(v1, [0.50, 0.90, 0.95]).tolist()
    arm_p50, arm_p90, arm_p95 = np.quantile(v2, [0.50, 0.90, 0.95]).tolist()
    dp10, dp50, dp90 = np.quantile(diff_cell, [0.10, 0.50, 0.90]).tolist()

    if n_clusters < 2:
        ci_status = "degenerate_single_cluster"
        ci_lo = ci_hi = rel_ci_lo = rel_ci_hi = prob_pos = float("nan")
    else:
        ci_status = "small_cluster_warning" if n_clusters < 10 else "ok"
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        bw = cl_w[draws].sum(axis=1)
        bm1 = cl_wv1[draws].sum(axis=1) / bw
        bm2 = cl_wv2[draws].sum(axis=1) / bw
        bdiff = bm1 - bm2
        brel = 100.0 * bdiff / np.maximum(bm1, 1e-12)
        ci_lo, ci_hi = np.quantile(bdiff, [0.025, 0.975]).tolist()
        rel_ci_lo, rel_ci_hi = np.quantile(brel, [0.025, 0.975]).tolist()
        prob_pos = float(np.mean(bdiff > 0.0) * 100.0)

    return {
        "n_cells": int(len(v1)),
        "n_clusters": int(n_clusters),
        "min_cells_per_cluster": int(cl_sizes.min()),
        "median_cells_per_cluster": float(np.median(cl_sizes)),
        "max_cells_per_cluster": int(cl_sizes.max()),
        "small_cluster_warning": bool(n_clusters < 10),
        "ci_status": ci_status,
        "a1_mean": m1,
        "a1_p50": float(a1_p50),
        "a1_p90": float(a1_p90),
        "a1_p95": float(a1_p95),
        "arm_mean": m2,
        "arm_p50": float(arm_p50),
        "arm_p90": float(arm_p90),
        "arm_p95": float(arm_p95),
        "paired_diff_mean": delta_mean,
        "rel_imp_pct": rel_imp_pct,
        "paired_diff_p10": float(dp10),
        "paired_diff_p50": float(dp50),
        "paired_diff_p90": float(dp90),
        "improved_cells": n_imp,
        "worse_cells": n_worse,
        "tied_cells": n_tie,
        "improved_cell_pct": float(100.0 * n_imp / len(v1)),
        "ci_95_lo": float(ci_lo),
        "ci_95_hi": float(ci_hi),
        "rel_ci_95_lo_pct": float(rel_ci_lo),
        "rel_ci_95_hi_pct": float(rel_ci_hi),
        "prob_positive_pct": float(prob_pos),
    }


# ---------------------------------------------------------------------------
# Frozen-Model Inference Collector (Val Multi-prefix, Val S=100, Train S=100)
# ---------------------------------------------------------------------------

def _empty_horizon_stats() -> Dict[str, Any]:
    return {
        "n_m": 0,
        "n_mdec": 0,
        "sq_m": 0.0,
        "abs_m": 0.0,
        "ape_m": 0.0,
        "ape_m_pts": 0,
        "chg_sq": 0.0,
        "sq_mdec": 0.0,
        "anc_sq": 0.0,
        # Active-point A3 degradation & residual diagnostics (present when arm is A3_full/A3_nores)
        "n_active_pts": 0,
        "d_sq_sum": 0.0,
        "eps_full_sq_sum": 0.0,
        "eps_raw_sq_sum": 0.0,
        "eps_full_sum": 0.0,
        "eps_full_abs_sum": 0.0,
        "raw_sat90_cnt": 0,
        "raw_sat95_cnt": 0,
        "full_sat90_cnt": 0,
    }


@torch.inference_mode()
def run_frozen_eval(
    model: torch.nn.Module,
    arm: str,
    split_data: Dict[str, Any],
    scalers: Dict[str, torch.Tensor],
    cutoffs: Tuple[int, ...],
    device: torch.device,
    *,
    disable_residual: bool = False,
    collect_a3_details: bool = False,
) -> Dict[str, Any]:
    """Single frozen-weight evaluation collecting per-cell totals, horizon buckets, and optional A3 internals."""
    model.eval()
    n_cells = len(split_data["file_name"])
    cell_list = torch.arange(n_cells, dtype=torch.long).repeat_interleave(len(cutoffs))
    s_list = torch.tensor(cutoffs, dtype=torch.long).repeat(n_cells)
    total_samples = int(len(cell_list))

    # Per-cell accumulators
    c_nm = np.zeros(n_cells, dtype=np.int64)
    c_ape = np.zeros(n_cells, dtype=np.float64)
    c_ape_pts = np.zeros(n_cells, dtype=np.int64)
    c_sqm = np.zeros(n_cells, dtype=np.float64)
    c_nmdec = np.zeros(n_cells, dtype=np.int64)
    c_sqmdec = np.zeros(n_cells, dtype=np.float64)
    c_ancsq = np.zeros(n_cells, dtype=np.float64)
    c_chgsq = np.zeros(n_cells, dtype=np.float64)
    c_cross = np.zeros(n_cells, dtype=np.float64)

    # Horizon accumulators
    h_stats: Dict[str, Dict[str, Any]] = {name: _empty_horizon_stats() for name, _, _ in HORIZON_BUCKETS}

    # Optional A3 per-sample parameter & budget diagnostics
    p_collect: Optional[Dict[str, List[np.ndarray]]] = defaultdict(list) if collect_a3_details else None
    scale_lt1_cnt = 0
    scale_tot_cnt = 0
    bind_cnt = {h: 0 for h in RESIDUAL_BUDGET_HORIZONS}
    sub_scale_lt1_cnt = {h: 0 for h in RESIDUAL_BUDGET_HORIZONS}

    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=device)[None, :]

    for start in range(0, total_samples, EVAL_BATCH_SIZE):
        end = min(start + EVAL_BATCH_SIZE, total_samples)
        b_idx = cell_list[start:end]
        b_s = s_list[start:end].to(device)
        batch = slice_phase2b_prefix_batch(split_data, b_idx, b_s, scalers, include_b0=False)

        if arm == "A3" and collect_a3_details:
            comp = model.forward_components(batch, disable_residual=disable_residual)
            pred = comp["pred"]
            for pn in PARAM_NAMES:
                p_collect[pn].append(comp[pn].detach().cpu().numpy().astype(np.float64))

            D_full = comp["D_full"]
            eps_raw = comp["eps_raw"]
            eps_full = comp["eps_full"]
            scale_t = comp["scale"].squeeze(-1)  # [B]

            # Recompute exact per-horizon scales to identify binding bottleneck horizons
            sc_h_list = []
            for h in RESIDUAL_BUDGET_HORIZONS:
                nd_h = D_full[:, :h].square().sum(dim=-1, keepdim=True).sqrt().detach()
                budget_h = 0.20 * nd_h + 1e-6
                ne_h = eps_raw[:, :h].square().sum(dim=-1, keepdim=True).sqrt() + 1e-8
                sc_h_list.append(torch.clamp(budget_h / ne_h, max=1.0))
            sc_stack = torch.cat(sc_h_list, dim=-1)  # [B, 4]
            min_sc = sc_stack.min(dim=-1, keepdim=True).values
            is_scaled = scale_t < 0.9999
            scale_lt1_cnt += int(is_scaled.sum().item())
            scale_tot_cnt += int(scale_t.numel())
            for hi_idx, h in enumerate(RESIDUAL_BUDGET_HORIZONS):
                h_lt1 = sc_stack[:, hi_idx] < 0.9999
                sub_scale_lt1_cnt[h] += int(h_lt1.sum().item())
                is_bind = is_scaled & ((sc_stack[:, hi_idx] - min_sc[:, 0]).abs() <= 1e-6)
                bind_cnt[h] += int(is_bind.sum().item())

            t_idx = (c_grid - batch["origin_cn"][:, None] - 1).clamp(min=0, max=MAX_TARGET_LEN - 1)
            d_shift = D_full.gather(1, t_idx).double()
            e_full_shift = eps_full.gather(1, t_idx).double()
            e_raw_shift = eps_raw.gather(1, t_idx).double()
        elif arm == "A3":
            pred = model(batch, disable_residual=disable_residual)
            d_shift = e_full_shift = e_raw_shift = None
        else:
            pred = model(batch)
            d_shift = e_full_shift = e_raw_shift = None

        p = pred.detach().double()
        y = batch["soh_target"].detach().double()
        m = batch["pred_mask"].detach() > 0
        origin_slot = (batch["origin_cn"] - 1).clamp_min(0)
        e_anc = p.gather(1, origin_slot[:, None]).squeeze(1) - batch["true_anchor_y"].double()
        tv = batch["true_anchor_valid"].detach() > 0
        m_dec = m & tv[:, None]

        err = p - y
        e_chg = err - e_anc[:, None]
        ea_exp = e_anc[:, None].expand_as(err)
        m_ape = m & (y > 0.01)

        # Accumulate per-cell
        cnt_m_b = m.sum(dim=1).cpu().numpy()
        sq_m_b = torch.where(m, err * err, 0.0).sum(dim=1).cpu().numpy()
        ape_b = torch.where(m_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy()
        cnt_ape_b = m_ape.sum(dim=1).cpu().numpy()
        cnt_dec_b = m_dec.sum(dim=1).cpu().numpy()
        sq_dec_b = torch.where(m_dec, err * err, 0.0).sum(dim=1).cpu().numpy()
        anc_b = torch.where(m_dec, ea_exp * ea_exp, 0.0).sum(dim=1).cpu().numpy()
        chg_b = torch.where(m_dec, e_chg * e_chg, 0.0).sum(dim=1).cpu().numpy()
        crs_b = torch.where(m_dec, 2.0 * ea_exp * e_chg, 0.0).sum(dim=1).cpu().numpy()

        idx_np = b_idx.cpu().numpy()
        np.add.at(c_nm, idx_np, cnt_m_b)
        np.add.at(c_sqm, idx_np, sq_m_b)
        np.add.at(c_ape, idx_np, ape_b)
        np.add.at(c_ape_pts, idx_np, cnt_ape_b)
        np.add.at(c_nmdec, idx_np, cnt_dec_b)
        np.add.at(c_sqmdec, idx_np, sq_dec_b)
        np.add.at(c_ancsq, idx_np, anc_b)
        np.add.at(c_chgsq, idx_np, chg_b)
        np.add.at(c_cross, idx_np, crs_b)

        # Accumulate horizon buckets via exact elapsed cycle delta_c = c - cutoff_s
        delta_c = c_grid - batch["cutoff_s"][:, None]
        for hname, lo_h, hi_h in HORIZON_BUCKETS:
            hsel = (delta_c >= lo_h) & (delta_c <= hi_h)
            hm = m & hsel
            if not bool(hm.any()):
                continue
            hm_dec = m_dec & hsel
            hm_ape = m_ape & hsel
            st = h_stats[hname]
            st["n_m"] += int(hm.sum().item())
            st["n_mdec"] += int(hm_dec.sum().item())
            st["sq_m"] += float(torch.where(hm, err * err, 0.0).sum().item())
            st["abs_m"] += float(torch.where(hm, err.abs(), 0.0).sum().item())
            st["ape_m"] += float(torch.where(hm_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum().item())
            st["ape_m_pts"] += int(hm_ape.sum().item())
            st["sq_mdec"] += float(torch.where(hm_dec, err * err, 0.0).sum().item())
            st["anc_sq"] += float(torch.where(hm_dec, ea_exp * ea_exp, 0.0).sum().item())
            st["chg_sq"] += float(torch.where(hm_dec, e_chg * e_chg, 0.0).sum().item())

            if d_shift is not None:
                st["n_active_pts"] += int(hm.sum().item())
                st["d_sq_sum"] += float(torch.where(hm, d_shift * d_shift, 0.0).sum().item())
                st["eps_full_sq_sum"] += float(torch.where(hm, e_full_shift * e_full_shift, 0.0).sum().item())
                st["eps_raw_sq_sum"] += float(torch.where(hm, e_raw_shift * e_raw_shift, 0.0).sum().item())
                st["eps_full_sum"] += float(torch.where(hm, e_full_shift, 0.0).sum().item())
                st["eps_full_abs_sum"] += float(torch.where(hm, e_full_shift.abs(), 0.0).sum().item())
                st["raw_sat90_cnt"] += int((hm & (e_raw_shift.abs() >= 0.009)).sum().item())
                st["raw_sat95_cnt"] += int((hm & (e_raw_shift.abs() >= 0.0095)).sum().item())
                st["full_sat90_cnt"] += int((hm & (e_full_shift.abs() >= 0.009)).sum().item())

    # Aggregate overall & per-cell arrays
    assert np.all(c_ape_pts > 0) and np.all(c_nmdec > 0), "Unexpected zero valid points on evaluated split"
    cell_mape = 100.0 * c_ape / c_ape_pts
    cell_chg = c_chgsq / c_nmdec
    cell_tot_dec = c_sqmdec / c_nmdec
    cell_anc = c_ancsq / c_nmdec

    overall_mape = float(100.0 * np.sum(c_ape) / np.sum(c_ape_pts))
    overall_macro_mape = float(np.mean(cell_mape))
    overall_point_chg = float(np.sum(c_chgsq) / np.sum(c_nmdec))
    overall_cell_chg = float(np.mean(cell_chg))

    # Summarize horizons
    h_summary: Dict[str, Dict[str, float]] = {}
    for hname, _, _ in HORIZON_BUCKETS:
        st = h_stats[hname]
        nm = max(st["n_m"], 1)
        nd = max(st["n_mdec"], 1)
        nap = max(st["n_active_pts"], 1)
        d_rms = math.sqrt(st["d_sq_sum"] / nap) if st["n_active_pts"] > 0 else float("nan")
        ef_rms = math.sqrt(st["eps_full_sq_sum"] / nap) if st["n_active_pts"] > 0 else float("nan")
        er_rms = math.sqrt(st["eps_raw_sq_sum"] / nap) if st["n_active_pts"] > 0 else float("nan")
        l2_pct = (100.0 * math.sqrt(st["eps_full_sq_sum"]) / max(math.sqrt(st["d_sq_sum"]), 1e-12)) if st["n_active_pts"] > 0 else float("nan")
        h_summary[hname] = {
            "n_m": int(st["n_m"]),
            "n_mdec": int(st["n_mdec"]),
            "mape_m_pct": float(100.0 * st["ape_m"] / max(st["ape_m_pts"], 1)),
            "mae_m": float(st["abs_m"] / nm),
            "rmse_m": float(math.sqrt(st["sq_m"] / nm)),
            "total_mse_m": float(st["sq_m"] / nm),
            "total_mse_mdec": float(st["sq_mdec"] / nd),
            "anchor_mse_mdec": float(st["anc_sq"] / nd),
            "change_mse_mdec": float(st["chg_sq"] / nd),
            "rms_D": d_rms,
            "rms_eps_full": ef_rms,
            "rms_eps_raw": er_rms,
            "l2_ratio_eps_over_D_pct": l2_pct,
            "mean_eps_full": float(st["eps_full_sum"] / nap) if st["n_active_pts"] > 0 else float("nan"),
            "mean_abs_eps_full": float(st["eps_full_abs_sum"] / nap) if st["n_active_pts"] > 0 else float("nan"),
            "raw_amp_sat90_pct": float(100.0 * st["raw_sat90_cnt"] / nap) if st["n_active_pts"] > 0 else float("nan"),
            "raw_amp_sat95_pct": float(100.0 * st["raw_sat95_cnt"] / nap) if st["n_active_pts"] > 0 else float("nan"),
            "full_amp_sat90_pct": float(100.0 * st["full_sat90_cnt"] / nap) if st["n_active_pts"] > 0 else float("nan"),
        }

    params_out = {pn: np.concatenate(p_collect[pn]) for pn in PARAM_NAMES} if p_collect is not None else None
    budget_out = None
    if collect_a3_details and scale_tot_cnt > 0:
        budget_out = {
            "n_samples": scale_tot_cnt,
            "scale_lt1_pct": 100.0 * scale_lt1_cnt / scale_tot_cnt,
            **{f"h{h}_lt1_pct": 100.0 * sub_scale_lt1_cnt[h] / scale_tot_cnt for h in RESIDUAL_BUDGET_HORIZONS},
            **{f"h{h}_bind_pct": 100.0 * bind_cnt[h] / scale_tot_cnt for h in RESIDUAL_BUDGET_HORIZONS},
        }

    return {
        "overall": {
            "official_mape_m_pct": overall_mape,
            "macro_mape_pct": overall_macro_mape,
            "point_change_mse_mdec": overall_point_chg,
            "cell_change_mse_mdec": overall_cell_chg,
        },
        "cell": {
            "n_m": c_nm,
            "ape_sum": c_ape,
            "ape_pts": c_ape_pts,
            "n_mdec": c_nmdec,
            "chg_sq": c_chgsq,
            "sq_mdec": c_sqmdec,
            "anc_sq": c_ancsq,
            "cell_mape_m_pct": cell_mape,
            "cell_change_mse_mdec": cell_chg,
            "cell_total_mse_mdec": cell_tot_dec,
            "cell_anchor_mse_mdec": cell_anc,
        },
        "horizons": h_summary,
        "params": params_out,
        "budget": budget_out,
    }


# ---------------------------------------------------------------------------
# S3-P0 Oracle Horizon & Parameter Extractor
# ---------------------------------------------------------------------------

def evaluate_oracle_horizons(
    p2b_cpu: Dict[str, Any],
    oracle_rows: List[Dict[str, str]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Reconstruct exact S3-P0 Oracle S=100 curves on train (578) & val (183) across horizon buckets."""
    by_split_file = {(r["split"], r["file_name"]): r for r in oracle_rows}
    out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for split_name in ("train", "val"):
        sp = p2b_cpu[split_name]
        n = len(sp["file_name"])
        idx = torch.arange(n, dtype=torch.long)
        s_100 = torch.full((n,), PREFIX_LEN, dtype=torch.long)
        batch = slice_phase2b_prefix_batch(p2b_cpu[split_name], idx, s_100, p2b_cpu["scalers"], include_b0=False)

        hb = {name: {"n_m": 0, "sq": 0.0, "abs": 0.0, "ape": 0.0, "ape_pts": 0} for name, _, _ in HORIZON_BUCKETS}

        for i in range(n):
            fname = sp["file_name"][i]
            orow = by_split_file[(split_name, fname)]
            anc_cn = int(orow["anchor_cn"])
            y_anc = float(orow["true_anchor_y"])
            r0, re, rk, lam, kappa = (
                float(orow["r0"]), float(orow["re"]), float(orow["rk"]), float(orow["lam"]), float(orow["kappa"])
            )
            pm = batch["pred_mask"][i].numpy()
            valid_c = np.nonzero(pm)[0] + 1
            t = (valid_c - anc_cn).astype(np.float64)
            y_fut = sp["soh_target"][i].numpy()[pm].astype(np.float64)
            y_hat = y_anc - np_degradation_integral(t, r0, re, rk, lam, kappa, w=ANALYTIC_W)
            err = y_hat - y_fut
            delta_c = valid_c - PREFIX_LEN

            for hname, lo_h, hi_h in HORIZON_BUCKETS:
                sel = (delta_c >= lo_h) & (delta_c <= hi_h)
                if not np.any(sel):
                    continue
                st = hb[hname]
                st["n_m"] += int(np.sum(sel))
                st["sq"] += float(np.sum(err[sel] ** 2))
                st["abs"] += float(np.sum(np.abs(err[sel])))
                apem = sel & (y_fut > 0.01)
                if np.any(apem):
                    st["ape"] += float(np.sum(np.abs(err[apem]) / y_fut[apem]))
                    st["ape_pts"] += int(np.sum(apem))

        split_sum: Dict[str, Dict[str, float]] = {}
        for hname, _, _ in HORIZON_BUCKETS:
            st = hb[hname]
            nm = max(st["n_m"], 1)
            split_sum[hname] = {
                "n_m": int(st["n_m"]),
                "mape_m_pct": float(100.0 * st["ape"] / max(st["ape_pts"], 1)),
                "mae_m": float(st["abs"] / nm),
                "rmse_m": float(math.sqrt(st["sq"] / nm)),
                "change_mse": float(st["sq"] / nm),
            }
        out[split_name] = split_sum
    return out


# ---------------------------------------------------------------------------
# Audit Section Builders
# ---------------------------------------------------------------------------

def _build_strict_gate_rows(evals: Dict[Tuple[str, str, int], Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, Any]] = {}

    for arm in ("A2", "A3"):
        a1_mp = {s: evals[("val_mp", "A1", s)]["overall"] for s in SEEDS}
        arm_mp = {s: evals[("val_mp", arm, s)]["overall"] for s in SEEDS}
        a1_f100 = {s: evals[("val_f100", "A1", s)]["overall"] for s in SEEDS}
        arm_f100 = {s: evals[("val_f100", arm, s)]["overall"] for s in SEEDS}

        mape_imps = [a1_mp[s]["official_mape_m_pct"] - arm_mp[s]["official_mape_m_pct"] for s in SEEDS]
        cmse_imps_pct = [100.0 * (a1_mp[s]["point_change_mse_mdec"] - arm_mp[s]["point_change_mse_mdec"]) / a1_mp[s]["point_change_mse_mdec"] for s in SEEDS]
        cell_cmse_imps_pct = [100.0 * (a1_mp[s]["cell_change_mse_mdec"] - arm_mp[s]["cell_change_mse_mdec"]) / a1_mp[s]["cell_change_mse_mdec"] for s in SEEDS]
        cell_mape_imps = [a1_mp[s]["macro_mape_pct"] - arm_mp[s]["macro_mape_pct"] for s in SEEDS]

        strict_f100 = adjudicate_strict_fixed100(
            {s: a1_f100[s]["macro_mape_pct"] for s in SEEDS},
            {s: arm_f100[s]["macro_mape_pct"] for s in SEEDS},
        )
        # Reconstruct both sign flags: old mean_mape > 0 check vs strict per-metric sign consistency
        mape_same_sign = all(x > 0.0 for x in mape_imps)
        cmse_same_sign = all(x > 0.0 for x in cmse_imps_pct)
        f100_same_sign = all(x >= 0.0 for x in strict_f100["deltas"])
        both_same_sign = mape_same_sign and cmse_same_sign

        mean_mape_pass = float(np.mean(mape_imps)) >= 0.10
        mean_cmse_pass = float(np.mean(cmse_imps_pct)) >= 5.0

        a3_nores_ok = True
        a3_nores_ratios: List[float] = []
        if arm == "A3":
            for s in SEEDS:
                r = 100.0 * evals[("val_mp", "A3_nores", s)]["overall"]["point_change_mse_mdec"] / a1_mp[s]["point_change_mse_mdec"]
                a3_nores_ratios.append(r)
            a3_nores_ok = all(rt <= 105.0 for rt in a3_nores_ratios)

        # Keep exact preserved verdict: A2-NO-GO, A3-NO-GO
        strict_go = mean_mape_pass and mean_cmse_pass and strict_f100["strict_non_degrading"] and both_same_sign and a3_nores_ok
        verdict = f"{arm}-GO" if strict_go else f"{arm}-NO-GO"

        rec = {
            "comparison": f"{arm}_vs_A1",
            "preserved_verdict": verdict,
            "strict_readjudicated_verdict": verdict,
            "orig_f100_non_deg_reported": True,
            "strict_f100_mean_delta_pp": round(strict_f100["mean_delta_pp"], 5),
            "strict_f100_s42_delta_pp": round(strict_f100["deltas"][0], 5),
            "strict_f100_s2024_delta_pp": round(strict_f100["deltas"][1], 5),
            "strict_f100_mean_pass": strict_f100["strict_mean_pass"],
            "strict_f100_all_seeds_pass": strict_f100["strict_all_seeds_pass"],
            "strict_f100_non_degrading": strict_f100["strict_non_degrading"],
            "mp_mape_mean_imp_pp": round(float(np.mean(mape_imps)), 5),
            "mp_mape_s42_imp_pp": round(mape_imps[0], 5),
            "mp_mape_s2024_imp_pp": round(mape_imps[1], 5),
            "mp_mape_same_sign": mape_same_sign,
            "mp_mape_threshold_010_pass": mean_mape_pass,
            "mp_point_chg_mse_mean_imp_pct": round(float(np.mean(cmse_imps_pct)), 3),
            "mp_point_chg_mse_s42_imp_pct": round(cmse_imps_pct[0], 3),
            "mp_point_chg_mse_s2024_imp_pct": round(cmse_imps_pct[1], 3),
            "mp_point_chg_mse_same_sign": cmse_same_sign,
            "mp_point_chg_mse_threshold_5pct_pass": mean_cmse_pass,
            "mp_cell_mape_s42_imp_pp": round(cell_mape_imps[0], 5),
            "mp_cell_mape_s2024_imp_pp": round(cell_mape_imps[1], 5),
            "mp_cell_chg_mse_mean_imp_pct": round(float(np.mean(cell_cmse_imps_pct)), 3),
            "mp_cell_chg_mse_s42_imp_pct": round(cell_cmse_imps_pct[0], 3),
            "mp_cell_chg_mse_s2024_imp_pct": round(cell_cmse_imps_pct[1], 3),
            "a3_nores_vs_a1_s42_pct": round(a3_nores_ratios[0], 3) if arm == "A3" else "",
            "a3_nores_vs_a1_s2024_pct": round(a3_nores_ratios[1], 3) if arm == "A3" else "",
            "a3_nores_pass": a3_nores_ok if arm == "A3" else "",
            "f100_same_sign": f100_same_sign,
            "overall_same_sign_mape_and_cmse": both_same_sign,
        }
        rows.append(rec)
        summary[arm] = rec
    return rows, summary


def _build_param_distribution_rows(
    oracle_rows: List[Dict[str, str]],
    evals: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    tr_or = [r for r in oracle_rows if r["split"] == "train"]
    va_or = [r for r in oracle_rows if r["split"] == "val"]
    assert len(tr_or) == 578 and len(va_or) == 183

    rows: List[Dict[str, Any]] = []
    for pn in PARAM_NAMES:
        lo, hi = PARAM_BOUNDS[pn]
        span = float(hi - lo)
        or_tr_vals = np.array([float(r[pn]) for r in tr_or], dtype=np.float64)
        or_va_vals = np.array([float(r[pn]) for r in va_or], dtype=np.float64)
        or_tr_u = (or_tr_vals - lo) / span
        or_tr_st = compute_normalized_bound_stats(or_tr_vals, lo, hi)
        or_va_st = compute_normalized_bound_stats(or_va_vals, lo, hi)

        sources = [
            ("oracle_train_s100", "train", 0, or_tr_vals, or_tr_vals, False),
            ("oracle_val_s100", "val", 0, or_va_vals, or_va_vals, True),
        ]
        for s in SEEDS:
            sources.append(("A3_train_s100", "train", s, evals[("tr_s100", "A3", s)]["params"][pn], or_tr_vals, True))
            sources.append(("A3_val_s100", "val", s, evals[("val_f100", "A3", s)]["params"][pn], or_va_vals, True))
            sources.append(("A3_val_multiprefix", "val", s, evals[("val_mp", "A3", s)]["params"][pn], None, False))

        for src_name, sp_name, seed, vals, paired_ref, do_paired in sources:
            st = compute_normalized_bound_stats(vals, lo, hi)
            u_vals = (vals - lo) / span
            w_dist = float(stats.wasserstein_distance(u_vals, or_tr_u))
            ks_stat = float(stats.ks_2samp(u_vals, or_tr_u).statistic) if src_name != "oracle_train_s100" else 0.0
            iqr_ratio = float(st["iqr"] / or_tr_st["iqr"]) if or_tr_st["iqr"] > 1e-15 else float("nan")

            spearman_r = pearson_r = float("nan")
            if do_paired and paired_ref is not None and len(vals) == len(paired_ref):
                spearman_r = float(stats.spearmanr(vals, paired_ref).statistic)
                pearson_r = float(stats.pearsonr(vals, paired_ref).statistic)

            # Buggy span denominator (Phase 2B L281) shown strictly for transparency on A3_val_multiprefix
            old_span = max(abs(span), 1.0)
            old_hit = float(np.mean(((np.abs(vals - lo) <= 1e-4 * old_span) | (np.abs(vals - hi) <= 1e-4 * old_span))) * 100.0)

            rows.append({
                "param": pn,
                "lo": lo,
                "hi": hi,
                "span": span,
                "source": src_name,
                "split": sp_name,
                "seed": seed,
                "n": int(st["n"]),
                "mean": round(st["mean"], 8),
                "std": round(st["std"], 8),
                "p05": round(st["p05"], 8),
                "p10": round(st["p10"], 8),
                "p25": round(st["p25"], 8),
                "p50": round(st["p50"], 8),
                "p75": round(st["p75"], 8),
                "p90": round(st["p90"], 8),
                "p95": round(st["p95"], 8),
                "iqr": round(st["iqr"], 8),
                "u_p10": round(st["u_p10"], 6),
                "u_p50": round(st["u_p50"], 6),
                "u_p90": round(st["u_p90"], 6),
                "d_edge_p05": round(st["d_edge_p05"], 6),
                "d_edge_p50": round(st["d_edge_p50"], 6),
                "hit_lo_1e-4_pct": round(st["hit_lo_1e-4_pct"], 2),
                "hit_hi_1e-4_pct": round(st["hit_hi_1e-4_pct"], 2),
                "hit_any_1e-4_pct": round(st["hit_any_1e-4_pct"], 2),
                "hit_lo_1e-3_pct": round(st["hit_lo_1e-3_pct"], 2),
                "hit_hi_1e-3_pct": round(st["hit_hi_1e-3_pct"], 2),
                "hit_any_1e-3_pct": round(st["hit_any_1e-3_pct"], 2),
                "hit_lo_1e-2_pct": round(st["hit_lo_1e-2_pct"], 2),
                "hit_hi_1e-2_pct": round(st["hit_hi_1e-2_pct"], 2),
                "hit_any_1e-2_pct": round(st["hit_any_1e-2_pct"], 2),
                "old_buggy_hit_1e-4_pct": round(old_hit, 2),
                "mean_diff_vs_train_oracle": round(st["mean"] - or_tr_st["mean"], 8),
                "median_diff_vs_train_oracle": round(st["p50"] - or_tr_st["p50"], 8),
                "iqr_ratio_vs_train_oracle": round(iqr_ratio, 4) if not math.isnan(iqr_ratio) else "",
                "wasserstein_norm_vs_train_oracle": round(w_dist, 6),
                "ks_stat_vs_train_oracle": round(ks_stat, 4),
                "paired_spearman_vs_split_oracle": round(spearman_r, 4) if not math.isnan(spearman_r) else "",
                "paired_pearson_vs_split_oracle": round(pearson_r, 4) if not math.isnan(pearson_r) else "",
            })
    return rows


def _build_paired_cell_and_bootstrap(
    val_data: Dict[str, Any],
    cell_clusters: List[int],
    evals: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    fnames = val_data["file_name"]
    datasets = val_data["dataset"]
    eols = val_data["eol_cycle_number"].cpu().numpy()
    n_val = len(fnames)
    cl_arr = np.asarray(cell_clusters, dtype=np.int64)
    ds_arr = np.asarray(datasets)

    per_cell_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []

    for regime_key, regime_label in (("val_mp", "multiprefix"), ("val_f100", "fixed100")):
        for arm in ("A1", "A2", "A3"):
            for s in SEEDS:
                c = evals[(regime_key, arm, s)]["cell"]
                for i in range(n_val):
                    per_cell_rows.append({
                        "file_name": fnames[i],
                        "dataset": datasets[i],
                        "aging_condition_id": int(cl_arr[i]),
                        "eol_cycle_number": int(eols[i]),
                        "regime": regime_label,
                        "arm": arm,
                        "seed": s,
                        "n_m": int(c["n_m"][i]),
                        "n_mdec": int(c["n_mdec"][i]),
                        "cell_mape_m_pct": round(float(c["cell_mape_m_pct"][i]), 6),
                        "cell_change_mse_mdec": round(float(c["cell_change_mse_mdec"][i]), 8),
                        "cell_total_mse_mdec": round(float(c["cell_total_mse_mdec"][i]), 8),
                        "cell_anchor_mse_mdec": round(float(c["cell_anchor_mse_mdec"][i]), 8),
                    })

        # Groups: ALL + each dataset
        groups: List[Tuple[str, np.ndarray]] = [("ALL", np.arange(n_val))]
        for ds in sorted(set(datasets)):
            groups.append((ds, np.nonzero(ds_arr == ds)[0]))

        seed_modes: List[Tuple[str, Any]] = [
            ("42", lambda a, k: evals[(regime_key, a, 42)]["cell"][k]),
            ("2024", lambda a, k: evals[(regime_key, a, 2024)]["cell"][k]),
            ("2seed_mean", lambda a, k: 0.5 * (evals[(regime_key, a, 42)]["cell"][k] + evals[(regime_key, a, 2024)]["cell"][k])),
        ]

        metrics_spec = (
            ("cell_change_mse", "cell_change_mse_mdec", None),
            ("point_change_mse", "cell_change_mse_mdec", "n_mdec"),
            ("cell_mape_pct", "cell_mape_m_pct", None),
            ("point_mape_pct", "cell_mape_m_pct", "ape_pts"),
        )

        for arm in ("A2", "A3"):
            for seed_lbl, getter in seed_modes:
                for metric_name, val_key, wt_key in metrics_spec:
                    v1_all = getter("A1", val_key)
                    v2_all = getter(arm, val_key)
                    w_all = None if wt_key is None else evals[(regime_key, "A1", 42)]["cell"][wt_key]
                    for gname, gidx in groups:
                        res = paired_cluster_bootstrap(
                            v1_all[gidx],
                            v2_all[gidx],
                            cl_arr[gidx],
                            weights=None if w_all is None else w_all[gidx],
                            n_boot=10000,
                            seed=2026,
                        )
                        boot_rows.append({
                            "regime": regime_label,
                            "comparison": f"{arm}_vs_A1",
                            "seed": seed_lbl,
                            "group": gname,
                            "metric": metric_name,
                            "n_cells": res["n_cells"],
                            "n_clusters": res["n_clusters"],
                            "min_cells_per_cluster": res["min_cells_per_cluster"],
                            "median_cells_per_cluster": round(res["median_cells_per_cluster"], 2),
                            "max_cells_per_cluster": res["max_cells_per_cluster"],
                            "small_cluster_warning": res["small_cluster_warning"],
                            "ci_status": res["ci_status"],
                            "a1_mean": round(res["a1_mean"], 7),
                            "a1_p50": round(res["a1_p50"], 7),
                            "a1_p90": round(res["a1_p90"], 7),
                            "a1_p95": round(res["a1_p95"], 7),
                            "arm_mean": round(res["arm_mean"], 7),
                            "arm_p50": round(res["arm_p50"], 7),
                            "arm_p90": round(res["arm_p90"], 7),
                            "arm_p95": round(res["arm_p95"], 7),
                            "paired_diff_mean": round(res["paired_diff_mean"], 7),
                            "rel_imp_pct": round(res["rel_imp_pct"], 3),
                            "paired_diff_p10": round(res["paired_diff_p10"], 7),
                            "paired_diff_p50": round(res["paired_diff_p50"], 7),
                            "paired_diff_p90": round(res["paired_diff_p90"], 7),
                            "improved_cells": res["improved_cells"],
                            "worse_cells": res["worse_cells"],
                            "tied_cells": res["tied_cells"],
                            "improved_cell_pct": round(res["improved_cell_pct"], 2),
                            "ci_95_lo": round(res["ci_95_lo"], 7) if not math.isnan(res["ci_95_lo"]) else "NaN",
                            "ci_95_hi": round(res["ci_95_hi"], 7) if not math.isnan(res["ci_95_hi"]) else "NaN",
                            "rel_ci_95_lo_pct": round(res["rel_ci_95_lo_pct"], 3) if not math.isnan(res["rel_ci_95_lo_pct"]) else "NaN",
                            "rel_ci_95_hi_pct": round(res["rel_ci_95_hi_pct"], 3) if not math.isnan(res["rel_ci_95_hi_pct"]) else "NaN",
                            "prob_positive_pct": round(res["prob_positive_pct"], 2) if not math.isnan(res["prob_positive_pct"]) else "NaN",
                        })
    return per_cell_rows, boot_rows


def _build_horizon_and_oracle_rows(
    evals: Dict[Tuple[str, str, int], Dict[str, Any]],
    oracle_h: Dict[str, Dict[str, Dict[str, float]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    h_rows: List[Dict[str, Any]] = []
    gap_rows: List[Dict[str, Any]] = []

    for regime_key, regime_label in (("val_mp", "val_multiprefix"), ("val_f100", "val_fixed100"), ("tr_s100", "train_fixed100")):
        for seed_lbl in ("42", "2024", "2seed_mean"):
            seeds_used = (42, 2024) if seed_lbl == "2seed_mean" else (int(seed_lbl),)
            for hname, _, _ in HORIZON_BUCKETS:
                a1_mape = float(np.mean([evals[(regime_key, "A1", s)]["horizons"][hname]["mape_m_pct"] for s in seeds_used]))
                a1_cmse = float(np.mean([evals[(regime_key, "A1", s)]["horizons"][hname]["change_mse_mdec"] for s in seeds_used]))
                nr_mape = float(np.mean([evals[(regime_key, "A3_nores", s)]["horizons"][hname]["mape_m_pct"] for s in seeds_used]))
                nr_cmse = float(np.mean([evals[(regime_key, "A3_nores", s)]["horizons"][hname]["change_mse_mdec"] for s in seeds_used]))
                f_mape = float(np.mean([evals[(regime_key, "A3", s)]["horizons"][hname]["mape_m_pct"] for s in seeds_used]))
                f_cmse = float(np.mean([evals[(regime_key, "A3", s)]["horizons"][hname]["change_mse_mdec"] for s in seeds_used]))

                fh = [evals[(regime_key, "A3", s)]["horizons"][hname] for s in seeds_used]
                n_m = fh[0]["n_m"]
                n_mdec = fh[0]["n_mdec"]

                a3_nr_vs_a1 = 100.0 * nr_cmse / max(a1_cmse, 1e-12)
                a3_full_vs_a1 = 100.0 * f_cmse / max(a1_cmse, 1e-12)
                res_inc_imp_cmse = 100.0 * (nr_cmse - f_cmse) / max(nr_cmse, 1e-12)
                res_inc_imp_mape = nr_mape - f_mape

                bgs = [evals[(regime_key, "A3", s)]["budget"] for s in seeds_used]
                h_rows.append({
                    "regime": regime_label,
                    "seed": seed_lbl,
                    "horizon": hname,
                    "n_m": n_m,
                    "n_mdec": n_mdec,
                    "a1_mape_pct": round(a1_mape, 5),
                    "a3_nores_mape_pct": round(nr_mape, 5),
                    "a3_full_mape_pct": round(f_mape, 5),
                    "a1_change_mse": round(a1_cmse, 8),
                    "a3_nores_change_mse": round(nr_cmse, 8),
                    "a3_full_change_mse": round(f_cmse, 8),
                    "analytic_only_vs_a1_cmse_pct": round(a3_nr_vs_a1, 2),
                    "full_vs_a1_cmse_pct": round(a3_full_vs_a1, 2),
                    "res_incremental_cmse_imp_pct": round(res_inc_imp_cmse, 2),
                    "res_incremental_mape_imp_pp": round(res_inc_imp_mape, 5),
                    "rms_D": round(float(np.mean([x["rms_D"] for x in fh])), 6),
                    "rms_eps_full": round(float(np.mean([x["rms_eps_full"] for x in fh])), 6),
                    "rms_eps_raw": round(float(np.mean([x["rms_eps_raw"] for x in fh])), 6),
                    "l2_ratio_eps_over_D_pct": round(float(np.mean([x["l2_ratio_eps_over_D_pct"] for x in fh])), 2),
                    "mean_eps_full": round(float(np.mean([x["mean_eps_full"] for x in fh])), 6),
                    "raw_amp_sat90_pct": round(float(np.mean([x["raw_amp_sat90_pct"] for x in fh])), 3),
                    "raw_amp_sat95_pct": round(float(np.mean([x["raw_amp_sat95_pct"] for x in fh])), 3),
                    "full_amp_sat90_pct": round(float(np.mean([x["full_amp_sat90_pct"] for x in fh])), 3),
                    "sample_scale_lt1_pct": round(float(np.mean([x["scale_lt1_pct"] for x in bgs])), 2),
                    "h100_bind_pct": round(float(np.mean([x["h100_bind_pct"] for x in bgs])), 2),
                    "h500_bind_pct": round(float(np.mean([x["h500_bind_pct"] for x in bgs])), 2),
                    "h1000_bind_pct": round(float(np.mean([x["h1000_bind_pct"] for x in bgs])), 2),
                    "h5000_bind_pct": round(float(np.mean([x["h5000_bind_pct"] for x in bgs])), 2),
                })

    # Oracle vs Prediction gap on Train S=100 (578) & Val S=100 (183)
    for sp_name, reg_key in (("train", "tr_s100"), ("val", "val_f100")):
        for hname, _, _ in HORIZON_BUCKETS:
            oh = oracle_h[sp_name][hname]
            a1_m = float(np.mean([evals[(reg_key, "A1", s)]["horizons"][hname]["mape_m_pct"] for s in SEEDS]))
            a1_c = float(np.mean([evals[(reg_key, "A1", s)]["horizons"][hname]["change_mse_mdec"] for s in SEEDS]))
            nr_m = float(np.mean([evals[(reg_key, "A3_nores", s)]["horizons"][hname]["mape_m_pct"] for s in SEEDS]))
            nr_c = float(np.mean([evals[(reg_key, "A3_nores", s)]["horizons"][hname]["change_mse_mdec"] for s in SEEDS]))
            fl_m = float(np.mean([evals[(reg_key, "A3", s)]["horizons"][hname]["mape_m_pct"] for s in SEEDS]))
            fl_c = float(np.mean([evals[(reg_key, "A3", s)]["horizons"][hname]["change_mse_mdec"] for s in SEEDS]))

            gap_rows.append({
                "split_s100": sp_name,
                "horizon": hname,
                "n_m": oh["n_m"],
                "oracle_mape_pct": round(oh["mape_m_pct"], 5),
                "a3_nores_mape_pct": round(nr_m, 5),
                "a3_full_mape_pct": round(fl_m, 5),
                "a1_mape_pct": round(a1_m, 5),
                "oracle_change_mse": round(oh["change_mse"], 8),
                "a3_nores_change_mse": round(nr_c, 8),
                "a3_full_change_mse": round(fl_c, 8),
                "a1_change_mse": round(a1_c, 8),
                "a3_nores_over_oracle_cmse_x": round(nr_c / max(oh["change_mse"], 1e-12), 2),
                "a3_full_over_oracle_cmse_x": round(fl_c / max(oh["change_mse"], 1e-12), 2),
                "excess_mape_a3_full_minus_oracle_pp": round(fl_m - oh["mape_m_pct"], 4),
            })
    return h_rows, gap_rows


def _build_interface_config_rows() -> List[Dict[str, Any]]:
    return [
        {
            "category": "A3_vs_A1_A2_interface",
            "factor": "Explicit predicted anchor hat_a_S fed to decoder",
            "baseline_or_official": "UnifiedDirectTrajectoryHead: NO hat_a_S input (in_dim=130: z_prefix 64 + meta 64 + anchor_age 1 + cutoff_s 1; models.py L60-65)",
            "phase2b_actual": "Phase2BAnalyticResidualHead: YES hat_a_S[:, None] explicitly concatenated into BOTH analytic_mlp and res_mlp (in_dim=131; models.py L136-142)",
            "confound_impact": "A3 receives direct anchor level conditioning inside trajectory shape/rate & residual generation whereas A1/A2 only add hat_a_S outside MLP; therefore A3 vs A1 is NOT a strict single-factor proof of the analytic prior alone.",
        },
        {
            "category": "A3_vs_A1_A2_interface",
            "factor": "Trajectory head architecture & parameter count",
            "baseline_or_official": "A1/A2 DirectHead: Linear(130->128)->GELU->Linear(128->5000) = 658,696 params (total model 842,670)",
            "phase2b_actual": "A3 Compact Head: 5-param analytic MLP + 64-knot residual MLP = 19,333 params (total model 202,283; 4.17x smaller)",
            "confound_impact": "Decoder capacity/inductive bias and explicit hat_a_S conditioning change simultaneously.",
        },
        {
            "category": "B0_Full_vs_Official",
            "factor": "Training prefixes per cell per epoch",
            "baseline_or_official": "Official BatteryMFormer (data_loader_soh_optimized.py L858): ALL usable cutoffs S in 1..100 (~57,800 samples/ep, ~452 steps/ep at bs=128)",
            "phase2b_actual": "A0 B0-Full (run_phase2b.py L399-400): 8 random prefixes per cell per epoch (4,624 samples/ep, 37 optimizer steps/ep at eff_bs=128) — 12.5x fewer updates/epoch",
            "confound_impact": "300 epochs under A0 = ~11k optimizer steps vs Official 40 epochs (~18k steps) to 126 epochs (~57k steps).",
        },
        {
            "category": "B0_Full_vs_Official",
            "factor": "Learning rate schedule (lradj)",
            "baseline_or_official": "Official per_fold_hyperparameters.md L86 & run_main.py: lradj='constant' (lr=1.5e-4 for Li_ion seed2024)",
            "phase2b_actual": "A0 B0-Full (run_phase2b.py L374): CosineAnnealingLR(T_max=300, eta_min=1e-8)",
            "confound_impact": "LR decays gradually over 300 epochs instead of remaining constant.",
        },
        {
            "category": "B0_Full_vs_Official",
            "factor": "Gradient clipping",
            "baseline_or_official": "Official run_main.py L987-990: use_grad_clip=False (disabled)",
            "phase2b_actual": "A0 B0-Full (run_phase2b.py L423): clip_grad_norm_(1.0) applied on every optimizer step",
            "confound_impact": "Stabilizes larger gradients but alters optimization dynamics vs official.",
        },
        {
            "category": "B0_Full_vs_Official",
            "factor": "Mixed precision & effective batch size",
            "baseline_or_official": "Official run_main.py L1248: native batch_size=128 with fp16 (--use_amp) or fp32",
            "phase2b_actual": "A0 B0-Full (run_phase2b.py L47-48, L414): micro-batch 64 x 2 grad accum (eff_bs=128) with bfloat16 autocast",
            "confound_impact": "Same effective batch 128, but BatchNorm/ReVIN statistics inside BMF use bs=64 microbatches and bfloat16 rounding.",
        },
        {
            "category": "B0_Full_vs_Official",
            "factor": "Validation & early-stopping cutoff set",
            "baseline_or_official": "Official run_main.py vali_model(): evaluates ALL valid S in 1..100 prefixes each epoch",
            "phase2b_actual": "A0 B0-Full (run_phase2b.py L50, L428): early stopping & best checkpoint monitored on 12-cutoff subset FAST_VAL_CUTOFFS=(1,5,10,20..100)",
            "confound_impact": "Checkpoint selection uses a 12-point grid approximation before final full 100-cutoff evaluation.",
        },
        {
            "category": "B0_Full_vs_Official",
            "factor": "Fold hyperparameters & data/label base",
            "baseline_or_official": "Official BatteryMFormer: V11 963 cells, PCHIP soh_input, extrapolated SOH labels, per-fold Optuna-tuned config (seed42!=seed2024)",
            "phase2b_actual": "A0 B0-Full: V10 causal 932 cells (578/183/171), causal b0_soh_causal, right-censored real labels (no extrap), Optuna seed2024 arch/lr reused on seeds 42 & 2024",
            "confound_impact": "Clean causal evaluation on V10 cohort; seed2024 config reused across both training seeds.",
        },
    ]


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

def _write_closure_report(
    *,
    strict_rows: List[Dict[str, Any]],
    param_rows: List[Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    h_rows: List[Dict[str, Any]],
    gap_rows: List[Dict[str, Any]],
    cfg_rows: List[Dict[str, Any]],
    evals: Dict[Tuple[str, str, int], Dict[str, Any]],
    oracle_h: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    def _find_boot(reg: str, comp: str, seed: str, grp: str, met: str) -> Dict[str, Any]:
        for r in boot_rows:
            if r["regime"] == reg and r["comparison"] == comp and r["seed"] == seed and r["group"] == grp and r["metric"] == met:
                return r
        raise KeyError((reg, comp, seed, grp, met))

    def _find_h(reg: str, seed: str, hn: str) -> Dict[str, Any]:
        for r in h_rows:
            if r["regime"] == reg and r["seed"] == seed and r["horizon"] == hn:
                return r
        raise KeyError((reg, seed, hn))

    md: List[str] = [
        "# PhaseBand-Mamba Phase 2B — Closure Audit Report (Zero Training)",
        "",
        "- **Original Verdicts Preserved**: **`A2-NO-GO`** | **`A3-NO-GO`** (未修改任何原预登记门禁).",
        "- **Zero-Training & Sealed-Test Stamp**: 仅加载 `.cache/phase2b_ckpts/{A1,A2,A3}_seed{42,2024}.pt` 冻结权重推理；**`test_accessed = False`**（171 颗测试电池完全未触碰）；无新臂、无组合、无超参数搜索。",
        "- **Validation Cohort Structure**: `578` train / `183` val Li-ion cells across **`N_cluster = 93`** unique aging-condition clusters (`CALCE=1`, `HUST=18`, `ISU_ILCC=38`, `MATR=15`, `SNL=3`, `Stanford_2=14`, `Tongji=4`).",
        "",
        "---",
        "",
        "## 1. 严格固定 100 圈不恶化门禁重裁决与逐种子方向拆解",
        "",
        "- **代码核查定位**：原 [run_phase2b.py](file:///D:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phaseband_mamba_phase2b/run_phase2b.py#L655) 将 Fixed-100 非恶化门禁写成未经预登记授权的宽松容差：`mean >= -0.02` 且 `all(x >= -0.05)`，导致 `A3` 在两种子均值为负时仍显示 `non_degrading=True`。",
        "- **恢复严格不恶化标准**（`mean(A1 - arm) >= 0.0` 且两种子 `>= 0.0`，不改原其它预登记阈值）：",
        "",
        "| Comparison | Preserved / Strict Verdict | Fixed-100 Delta (`42 / 2024`, mean) | Strict F100 Pass | Multi-prefix Official MAPE (`42 / 2024`, mean) | Multi-prefix Point ChgMSE (`42 / 2024`, mean) | Multi-prefix Cell ChgMSE (`42 / 2024`, mean) |",
        "|---|---|---|---:|---|---|---|",
    ]
    for r in strict_rows:
        md.append(
            f"| `{r['comparison']}` | **`{r['strict_readjudicated_verdict']}`** | "
            f"`{r['strict_f100_s42_delta_pp']:+.4f} / {r['strict_f100_s2024_delta_pp']:+.4f}` (`{r['strict_f100_mean_delta_pp']:+.4f} pp`) | "
            f"**{r['strict_f100_non_degrading']}** | "
            f"`{r['mp_mape_s42_imp_pp']:+.4f} / {r['mp_mape_s2024_imp_pp']:+.4f}` (`{r['mp_mape_mean_imp_pp']:+.4f} pp`, same={r['mp_mape_same_sign']}) | "
            f"`{r['mp_point_chg_mse_s42_imp_pct']:+.2f}% / {r['mp_point_chg_mse_s2024_imp_pct']:+.2f}%` (`{r['mp_point_chg_mse_mean_imp_pct']:+.2f}%`, same={r['mp_point_chg_mse_same_sign']}) | "
            f"`{r['mp_cell_chg_mse_s42_imp_pct']:+.2f}% / {r['mp_cell_chg_mse_s2024_imp_pct']:+.2f}%` (`{r['mp_cell_chg_mse_mean_imp_pct']:+.2f}%`) |"
        )

    sr_a3 = [r for r in strict_rows if r["comparison"] == "A3_vs_A1"][0]
    md.extend([
        "",
        "- **厘清 `A3` 方向不一致的具体指标**：",
        f"  - **Change MSE 方向完全一致改善**：多前缀点等权 Change MSE 在 `seed 42` 改善 `{sr_a3['mp_point_chg_mse_s42_imp_pct']:+.2f}%`、`seed 2024` 改善 `{sr_a3['mp_point_chg_mse_s2024_imp_pct']:+.2f}%`（均值 `{sr_a3['mp_point_chg_mse_mean_imp_pct']:+.2f}%`）；电池等权 Change MSE 在两粒种子分别为 `{sr_a3['mp_cell_chg_mse_s42_imp_pct']:+.2f}%` 与 `{sr_a3['mp_cell_chg_mse_s2024_imp_pct']:+.2f}%`（均值 `{sr_a3['mp_cell_chg_mse_mean_imp_pct']:+.2f}%`），方向均一致为正。",
        f"  - **不一致完全源自 MAPE 指标**：多前缀 Official MAPE 上 `A3` 在 `seed 42` 为 `{sr_a3['mp_mape_s42_imp_pp']:+.5f} pp`（恶化）、在 `seed 2024` 为 `{sr_a3['mp_mape_s2024_imp_pp']:+.5f} pp`（改善），多前缀电池等权 MAPE 两粒种子甚至均为负（`{sr_a3['mp_cell_mape_s42_imp_pp']:+.5f} / {sr_a3['mp_cell_mape_s2024_imp_pp']:+.5f} pp`）；Fixed-100 Macro MAPE 正好反号，`seed 42` 为 `{sr_a3['strict_f100_s42_delta_pp']:+.5f} pp`、`seed 2024` 为 `{sr_a3['strict_f100_s2024_delta_pp']:+.5f} pp`（均值 `{sr_a3['strict_f100_mean_delta_pp']:+.5f} pp`，严格不恶化 **FAIL**）。",
        "",
        "---",
        "",
        "## 2. 修正后的归一化参数触边率与 Train Oracle 分布差异",
        "",
        "- **触边 Bug 修正**：原 [run_phase2b.py](file:///D:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phaseband_mamba_phase2b/run_phase2b.py#L281) 使用 `span = max(hi - lo, 1.0)`，把 `r0 (0..0.01)`、`re (-0.02..0.02)`、`rk (0..0.02)` 的区间跨度放大了 `100x / 25x / 50x`，使 `1e-4 * span` 误等于物理量 `1e-4`（恰落在 `A3` 物理初始化 `r0=1e-4, rk=1e-4` 附近！），将靠近初值的样本误判为 `~30–78%` 触下界。修正为真实 `span = hi - lo` 并报告三级归一化容差 `1e-4 / 1e-3 / 1e-2`：",
        "",
        "| Param (`[lo, hi]`) | Source (Split / Seed) | Mean (P10 / P50 / P90) | IQR (`A3/OrTr`) | Norm `u` P10 / P50 / P90 | Hit `<=1e-4` (BuggyOld) | Hit `<=1e-3` | Hit `<=1e-2` | Wasserstein (norm) | Paired Spearman $\\rho$ |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in param_rows:
        if r["source"] in ("oracle_train_s100", "A3_train_s100", "A3_val_multiprefix"):
            if r["source"] == "A3_train_s100" and r["seed"] != 42:
                continue
            src_lbl = r["source"] if r["seed"] == 0 else f"{r['source']}_s{r['seed']}"
            md.append(
                f"| `{r['param']}` `[{r['lo']},{r['hi']}]` | `{src_lbl}` | "
                f"`{r['mean']:.5f}` (`{r['p10']:.5f}/{r['p50']:.5f}/{r['p90']:.5f}`) | "
                f"`{r['iqr']:.5f}` ({r['iqr_ratio_vs_train_oracle']}) | "
                f"`{r['u_p10']:.4f}/{r['u_p50']:.4f}/{r['u_p90']:.4f}` | "
                f"`{r['hit_any_1e-4_pct']:.2f}%` ({r['old_buggy_hit_1e-4_pct']:.1f}%) | "
                f"`{r['hit_any_1e-3_pct']:.2f}%` | `{r['hit_any_1e-2_pct']:.2f}%` | "
                f"`{r['wasserstein_norm_vs_train_oracle']:.4f}` | `{r['paired_spearman_vs_split_oracle']}` |"
            )

    md.extend([
        "",
        "> 详细全部参数行（含 `oracle_val_s100`、`A3_train_s100` 双种子及 `A3_val_s100` 逐细胞配对相关性）见 [a3_param_distribution_and_oracle_gap.csv](file:///D:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phaseband_mamba_phase2b_closure/a3_param_distribution_and_oracle_gap.csv)。核心发现：真实 `hit<=1e-4` 触边率**几乎全部为 `0.00%`**；真正问题不是“压死在零界”，而是**跨电池分散度塌缩（IQR Ratio 偏低）与逐电池秩相关极弱/中弱（`A3` 将不同寿命/加速膝点电池平滑压缩在窄先验均值附近）**。",
        "",
        "---",
        "",
        "## 3. 逐电池配对误差分析与按老化条件聚类 Bootstrap 95% 置信区间",
        "",
        "> 下表重点对比 **电池等权 Change MSE（`cell_change_mse`）** 与 **多前缀点等权 Change MSE / MAPE**；每个组明确标注真实 **`N_cluster`**，并对 **`N_cluster < 10`** 的域标注小聚类警告（其中 **`CALCE` 仅 1 个老化条件聚类，无法进行有效聚类自助重抽样，记为 `degenerate_single_cluster`**）。",
        "",
        "### 3.1 总体配对检验（`ALL`, `N_cells = 183`, `N_cluster = 93`）",
        "",
        "| Regime | Comparison | Seed | Metric | A1 Mean (P50 / P90 / P95) | Arm Mean (P50 / P90 / P95) | Paired Diff (Rel Imp%) | Win Rate (%) | Cluster 95% CI (Diff / Rel%) | `P(>0)` |",
        "|---|---|---|---|---|---|---|---|---|---:|",
    ])
    for reg in ("multiprefix", "fixed100"):
        for comp in ("A2_vs_A1", "A3_vs_A1"):
            for seed_lbl in ("42", "2024", "2seed_mean"):
                for met in ("cell_change_mse", "point_change_mse", "cell_mape_pct", "point_mape_pct"):
                    if seed_lbl != "2seed_mean" and met != "cell_change_mse":
                        continue
                    r = _find_boot(reg, comp, seed_lbl, "ALL", met)
                    md.append(
                        f"| `{reg}` | `{comp}` | `{seed_lbl}` | `{met}` | "
                        f"`{r['a1_mean']:.5f}` (`{r['a1_p50']:.5f}/{r['a1_p90']:.5f}/{r['a1_p95']:.5f}`) | "
                        f"`{r['arm_mean']:.5f}` (`{r['arm_p50']:.5f}/{r['arm_p90']:.5f}/{r['arm_p95']:.5f}`) | "
                        f"`{r['paired_diff_mean']:+.5f}` (`{r['rel_imp_pct']:+.2f}%`) | "
                        f"`{r['improved_cell_pct']:.1f}%` ({r['improved_cells']}/{r['n_cells']}) | "
                        f"`[{r['ci_95_lo']:+.5f}, {r['ci_95_hi']:+.5f}]` (`[{r['rel_ci_95_lo_pct']:+.1f}%, {r['rel_ci_95_hi_pct']:+.1f}%]`) | "
                        f"{r['prob_positive_pct']:.1f}% |"
                    )

    md.extend([
        "",
        "### 3.2 分数据集配对 `cell_change_mse` 与有效聚类数 `N_cluster`（`multiprefix`, `2seed_mean`）",
        "",
        "| Dataset | `N_cells` | `N_cluster` | Cluster Size (min/med/max) | `A2 vs A1` Rel Imp% (Win%) | `A2 vs A1` 95% CI (Rel%) | `A3 vs A1` Rel Imp% (Win%) | `A3 vs A1` 95% CI (Rel%) | Status / Warning |",
        "|---|---:|---:|---|---|---|---|---|---|",
    ])
    for ds in ("CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Stanford_2", "Tongji", "ALL"):
        r2 = _find_boot("multiprefix", "A2_vs_A1", "2seed_mean", ds, "cell_change_mse")
        r3 = _find_boot("multiprefix", "A3_vs_A1", "2seed_mean", ds, "cell_change_mse")
        ci2 = "NaN (1 cluster)" if r2["ci_status"] == "degenerate_single_cluster" else f"`[{r2['rel_ci_95_lo_pct']:+.1f}%, {r2['rel_ci_95_hi_pct']:+.1f}%]`"
        ci3 = "NaN (1 cluster)" if r3["ci_status"] == "degenerate_single_cluster" else f"`[{r3['rel_ci_95_lo_pct']:+.1f}%, {r3['rel_ci_95_hi_pct']:+.1f}%]`"
        md.append(
            f"| `{ds}` | {r2['n_cells']} | **{r2['n_clusters']}** | `{r2['min_cells_per_cluster']}/{r2['median_cells_per_cluster']:.1f}/{r2['max_cells_per_cluster']}` | "
            f"`{r2['rel_imp_pct']:+.2f}%` ({r2['improved_cell_pct']:.1f}%) | {ci2} | "
            f"`{r3['rel_imp_pct']:+.2f}%` ({r3['improved_cell_pct']:.1f}%) | {ci3} | `{r2['ci_status']}` |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 4. A3 分视距解析与残差诊断、饱和率与 Train/Val Oracle 差距",
        "",
        "### 4.1 Val 多前缀分视距误差（$\\Delta c = c - S$，`2seed_mean`）",
        "",
        "| Horizon ($\\Delta c$) | Points (`n_m`) | `A1` MAPE / ChgMSE | `A3-NoRes` MAPE / ChgMSE | `A3-Full` MAPE / ChgMSE | Analytic/A1 ChgMSE | Res Inc ChgMSE Imp% | `l2(eps)/l2(D)` | Raw Sat>=90% / >=95% | Full Sat>=90% |",
        "|---|---:|---|---|---|---:|---:|---:|---|---:|",
    ])
    for hn, _, _ in HORIZON_BUCKETS:
        r = _find_h("val_multiprefix", "2seed_mean", hn)
        md.append(
            f"| `{hn}` | {r['n_m']:,} | `{r['a1_mape_pct']:.3f}% / {r['a1_change_mse']:.6f}` | "
            f"`{r['a3_nores_mape_pct']:.3f}% / {r['a3_nores_change_mse']:.6f}` | "
            f"`{r['a3_full_mape_pct']:.3f}% / {r['a3_full_change_mse']:.6f}` | "
            f"`{r['analytic_only_vs_a1_cmse_pct']:.2f}%` | `{r['res_incremental_cmse_imp_pct']:+.2f}%` | "
            f"`{r['l2_ratio_eps_over_D_pct']:.2f}%` | `{r['raw_amp_sat90_pct']:.2f}% / {r['raw_amp_sat95_pct']:.2f}%` | "
            f"`{r['full_amp_sat90_pct']:.2f}%` |"
        )

    bg_mp = _find_h("val_multiprefix", "2seed_mean", "ALL_[1,5000]")
    bg_f1 = _find_h("val_fixed100", "2seed_mean", "ALL_[1,5000]")
    md.extend([
        "",
        f"- **预算收缩与约束视距命中统计**：Val 多前缀样本中触发 L2 预算收缩（`scale < 1`）占比 **`{bg_mp['sample_scale_lt1_pct']:.2f}%`**；各固定预算视距成为最紧瓶颈（binding constraint）占比分别为：`H=100` **{bg_mp['h100_bind_pct']:.2f}%**、`H=500` **{bg_mp['h500_bind_pct']:.2f}%**、`H=1000` **{bg_mp['h1000_bind_pct']:.2f}%**、`H=5000` **{bg_mp['h5000_bind_pct']:.2f}%**（`val_fixed100`：`scale < 1` = `{bg_f1['sample_scale_lt1_pct']:.2f}%`，`H100/500/1k/5k` binding = `{bg_f1['h100_bind_pct']:.2f}% / {bg_f1['h500_bind_pct']:.2f}% / {bg_f1['h1000_bind_pct']:.2f}% / {bg_f1['h5000_bind_pct']:.2f}%`）。",
        "",
        "### 4.2 训练集（578 cells）与验证集（183 cells）固定 $S=100$ Oracle vs 预测差距",
        "",
        "| Split ($S=100$) | Horizon ($\\Delta c$) | Oracle MAPE / ChgMSE | `A3-NoRes` MAPE / ChgMSE | `A3-Full` MAPE / ChgMSE | `A1` MAPE / ChgMSE | `A3-Full / Oracle` ChgMSE |",
        "|---|---|---|---|---|---|---:|",
    ])
    for r in gap_rows:
        md.append(
            f"| `{r['split_s100']}` | `{r['horizon']}` | "
            f"`{r['oracle_mape_pct']:.4f}% / {r['oracle_change_mse']:.6f}` | "
            f"`{r['a3_nores_mape_pct']:.4f}% / {r['a3_nores_change_mse']:.6f}` | "
            f"`{r['a3_full_mape_pct']:.4f}% / {r['a3_full_change_mse']:.6f}` | "
            f"`{r['a1_mape_pct']:.4f}% / {r['a1_change_mse']:.6f}` | "
            f"**`{r['a3_full_over_oracle_cmse_x']:.1f}x`** |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 5. 接口差异与训练配置差异审计（禁止过度声称）",
        "",
        "| Category | Factor | Official / A1 Baseline | Phase 2B Actual (`A3` / `A0 B0-Full`) | Methodological Consequence |",
        "|---|---|---|---|---|",
    ])
    for r in cfg_rows:
        md.append(f"| `{r['category']}` | {r['factor']} | {r['baseline_or_official']} | {r['phase2b_actual']} | {r['confound_impact']} |")

    md.extend([
        "",
        "> **方法学限制声明（强制）**：由于 `A3` 解码器在 `Phase2BAnalyticResidualHead` 中显式拼接了预测锚点 `hat_a_S`（`in_dim = 131`）且同时改变了解码器容量与结构（`19,333` vs `658,696` 头参数），而 `A1/A2` 的 `UnifiedDirectTrajectoryHead` 仅在输出相加锚点未将其作为特征输入（`in_dim = 130`），**不得将当前结果表述为严格的单因素解析先验证明**。",
    ])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "phase2b_closure_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Zero-Training Frozen Audit Runner
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[ClosureAudit] Device={device}, ZERO-TRAINING frozen checkpoint audit...")

    p2b_dev = prepare_phase2b_data(device=device, include_b0=False)
    p2b_cpu = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b_dev["test_accessed"] is False and p2b_cpu["test_accessed"] is False
    assert len(p2b_dev["train"]["file_name"]) == 578 and len(p2b_dev["val"]["file_name"]) == 183

    # Map aging condition clusters from Phase 0R manifest
    manifest_rows = _read_csv(MANIFEST_PATH)
    cl_map = {
        r["file_name"]: int(r["aging_condition_id"])
        for r in manifest_rows
        if r["eligible_for_phase1"] == "True" and r["split"] == "val"
    }
    val_clusters = [cl_map[fn] for fn in p2b_dev["val"]["file_name"]]
    assert len(val_clusters) == 183 and len(set(val_clusters)) == 93

    oracle_rows = _read_csv(ORACLE_CSV_PATH)
    oracle_h = evaluate_oracle_horizons(p2b_cpu, oracle_rows)
    assert abs(oracle_h["val"]["ALL_[1,5000]"]["change_mse"] - 0.00004726) < 1e-6

    orig_summary = _read_csv(ORIG_DIR / "phase2b_val_summary.csv")
    orig_by_as = {(r["arm"], int(r["seed"])): r for r in orig_summary}

    evals: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for arm in AUDIT_ARMS:
        for seed in SEEDS:
            ckpt = CKPT_DIR / f"{arm}_seed{seed}.pt"
            assert ckpt.is_file(), f"Missing frozen checkpoint: {ckpt}"
            model = build_phase2b_arm(arm, seed=seed).to(device)
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()

            ev_mp = run_frozen_eval(
                model, arm, p2b_dev["val"], p2b_dev["scalers"], FULL_CUTOFFS, device,
                collect_a3_details=(arm == "A3"),
            )
            ev_f100 = run_frozen_eval(
                model, arm, p2b_dev["val"], p2b_dev["scalers"], (PREFIX_LEN,), device,
                collect_a3_details=(arm == "A3"),
            )
            evals[("val_mp", arm, seed)] = ev_mp
            evals[("val_f100", arm, seed)] = ev_f100

            # Verify exact checkpoint replay parity against phase2b_val_summary.csv
            ref = orig_by_as[(arm, seed)]
            assert abs(ev_mp["overall"]["official_mape_m_pct"] - float(ref["val_official_mape_m_pct"])) < 1e-4
            assert abs(ev_mp["overall"]["point_change_mse_mdec"] - float(ref["val_change_mse_mdec"])) < 1e-7
            assert abs(ev_f100["overall"]["macro_mape_pct"] - float(ref["val_fixed100_macro_mape_pct"])) < 1e-4

            if arm in ("A1", "A3"):
                evals[("tr_s100", arm, seed)] = run_frozen_eval(
                    model, arm, p2b_dev["train"], p2b_dev["scalers"], (PREFIX_LEN,), device,
                    collect_a3_details=(arm == "A3"),
                )
            if arm == "A3":
                evals[("val_mp", "A3_nores", seed)] = run_frozen_eval(
                    model, "A3", p2b_dev["val"], p2b_dev["scalers"], FULL_CUTOFFS, device,
                    disable_residual=True, collect_a3_details=True,
                )
                evals[("val_f100", "A3_nores", seed)] = run_frozen_eval(
                    model, "A3", p2b_dev["val"], p2b_dev["scalers"], (PREFIX_LEN,), device,
                    disable_residual=True, collect_a3_details=True,
                )
                evals[("tr_s100", "A3_nores", seed)] = run_frozen_eval(
                    model, "A3", p2b_dev["train"], p2b_dev["scalers"], (PREFIX_LEN,), device,
                    disable_residual=True, collect_a3_details=True,
                )

            print(
                f"  [Replay OK] {arm} seed={seed} | val_mp MAPE={ev_mp['overall']['official_mape_m_pct']:.4f}% | "
                f"pointChg={ev_mp['overall']['point_change_mse_mdec']:.6f} | cellChg={ev_mp['overall']['cell_change_mse_mdec']:.6f}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    strict_rows, _ = _build_strict_gate_rows(evals)
    param_rows = _build_param_distribution_rows(oracle_rows, evals)
    per_cell_rows, boot_rows = _build_paired_cell_and_bootstrap(p2b_dev["val"], val_clusters, evals)
    h_rows, gap_rows = _build_horizon_and_oracle_rows(evals, oracle_h)
    cfg_rows = _build_interface_config_rows()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "strict_gate_readjudication.csv", strict_rows)
    _write_csv(OUT_DIR / "a3_param_distribution_and_oracle_gap.csv", param_rows)
    _write_csv(OUT_DIR / "paired_per_cell_metrics.csv", per_cell_rows)
    _write_csv(OUT_DIR / "paired_bootstrap_summary.csv", boot_rows)
    _write_csv(OUT_DIR / "a3_horizon_residual_audit.csv", h_rows)
    _write_csv(OUT_DIR / "a3_oracle_vs_pred_gap.csv", gap_rows)
    _write_csv(OUT_DIR / "interface_config_audit.csv", cfg_rows)
    _write_closure_report(
        strict_rows=strict_rows,
        param_rows=param_rows,
        boot_rows=boot_rows,
        h_rows=h_rows,
        gap_rows=gap_rows,
        cfg_rows=cfg_rows,
        evals=evals,
        oracle_h=oracle_h,
    )
    print(f"[ClosureAudit DONE] {time.perf_counter() - t0:.1f}s | test_accessed=False | Outputs -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
