#!/usr/bin/env python3
"""Phase D3-Closure: Zero-Training Physical Constraint Utility Diagnosis.

Strict Protocol:
  - Freeze ALL models; ZERO retraining, ZERO GPU training (pure CPU post-processing).
  - Strictly reuse certified Phase D3-Bridge B00 & B01 prediction/parameter caches (hash 90900fd11987).
  - Compare 3 arms across 10 LODO folds + VAL_183 x 4 prefixes x 2 seeds (42, 2024):
      1. B00      : Raw historical CE0 predictions from certified B00 caches.
      2. B00-Mono : Deterministic Euclidean projection of B00 delta_raw onto {0 >= delta_1 >= ... >= delta_5000 >= -a_S}
                    over the full 5000-cycle grid (NO true EOL, NO valid mask, NO target labels/errors used).
      3. B01      : Existing E0 + TW closed-form physics decoder predictions from certified B01 caches.
  - Strictly enforce test_accessed == False (578 train + 183 val only).
  - Output ONLY closure_summary.csv inside --out-csv (diagnostic JSON goes to --diag-json in scratch).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Stub optional lightgbm so historical Phase 4/6 evaluators import cleanly on BARRE env
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types

    _lgbm_stub = _types.ModuleType("lightgbm")

    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed in this environment")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase4_1.part1_feature_attribution import (
    average_seed_evals_exact,
    evaluate_delta_at_S_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_2.initial_vs_latest import EXCL_STANFORD2_RWTH, summarize_subset_eval
from scripts.phase5_0_stage2.temporal_models import EXCL_HUST_ISU_ILCC
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_fixed_horizon_metrics,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d2_final.run_tw_pgdm_d2_final import build_810_early_similar_pairs
from scripts.phase_d3.run_tw_pgdm_d3 import (
    BASIS_POWERS,
    DATASET_ORDER,
    EPS_BASIS,
    T0_REF,
    V_MAX,
    V_MIN,
    compute_implied_eol_batch,
    eval_810_pairs_rate_vs_eol,
    extract_z_and_echem_for_split,
    resolve_default_paths,
)
from scripts.phase_d3_bridge.run_d3_bridge import compute_physical_legality
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

CLOSURE_ARMS: Tuple[str, ...] = ("B00", "B00-Mono", "B01")
SEEDS: Tuple[int, ...] = (42, 2024)
CACHE_HASH = "90900fd11987"

# Certified D3-Bridge expected 2-seed CellChg MSE for cache integrity verification
EXPECTED_2SEED_CELL_CHG = {
    ("LODO_578", "B00"): 0.0018456,
    ("LODO_578", "B01"): 0.0060173,
    ("VAL_183", "B00"): 0.0008253,
    ("VAL_183", "B01"): 0.0008994,
}


# =============================================================================
# Exact Full-5000 Deterministic Non-Increasing + Bounded Euclidean Projection
# =============================================================================

def pava_nonincreasing_clip(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Exact unweighted Euclidean projection onto {lo <= z_H <= ... <= z_1 <= hi} in float64."""
    arr = np.asarray(y, dtype=np.float64)
    sums: List[float] = []
    cnts: List[int] = []
    for val in arr.tolist():
        sums.append(val)
        cnts.append(1)
        # Pool adjacent violators whenever prev_mean < curr_mean (since non-increasing requires prev >= curr)
        while len(sums) >= 2:
            if (sums[-2] / cnts[-2]) < (sums[-1] / cnts[-1]):
                s_last = sums.pop()
                c_last = cnts.pop()
                sums[-1] += s_last
                cnts[-1] += c_last
            else:
                break
    out = np.empty(arr.size, dtype=np.float64)
    idx = 0
    for s, c in zip(sums, cnts):
        v = min(max(s / c, lo), hi)
        out[idx : idx + c] = v
        idx += c
    return out


def verify_pava_unit_test(sample_curves: np.ndarray, sample_a_s: np.ndarray) -> Dict[str, Any]:
    """Self-test PAVA + clip against sklearn IsotonicRegression(increasing=False, y_min=-a_S, y_max=0)."""
    rng = np.random.default_rng(2026)
    x_idx = np.arange(sample_curves.shape[1], dtype=np.float64)
    max_diff_rand = 0.0
    max_diff_real = 0.0
    for i in range(20):
        a_r = float(rng.uniform(0.75, 1.05))
        yr = rng.normal(loc=-0.1, scale=0.35, size=sample_curves.shape[1])
        p_our = pava_nonincreasing_clip(yr, -a_r, 0.0)
        p_sk = IsotonicRegression(y_min=-a_r, y_max=0.0, increasing=False).fit_transform(x_idx, yr)
        max_diff_rand = max(max_diff_rand, float(np.max(np.abs(p_our - p_sk))))
        assert float(np.max(np.diff(p_our))) <= 1e-12
        assert float(np.min(p_our)) >= -a_r - 1e-12 and float(np.max(p_our)) <= 1e-12

    for i in range(min(20, sample_curves.shape[0])):
        a_r = float(sample_a_s[i])
        yr = sample_curves[i].astype(np.float64)
        p_our = pava_nonincreasing_clip(yr, -a_r, 0.0)
        p_sk = IsotonicRegression(y_min=-a_r, y_max=0.0, increasing=False).fit_transform(x_idx, yr)
        max_diff_real = max(max_diff_real, float(np.max(np.abs(p_our - p_sk))))
        assert float(np.max(np.diff(p_our))) <= 1e-12
        assert float(np.min(p_our)) >= -a_r - 1e-12 and float(np.max(p_our)) <= 1e-12

    assert max_diff_rand < 1e-7 and max_diff_real < 1e-7, f"PAVA mismatch: rand={max_diff_rand}, real={max_diff_real}"
    return {"max_diff_random20": max_diff_rand, "max_diff_real20": max_diff_real, "status": "PASS"}


# =============================================================================
# TW Basis Matrix Inversion for Curve-Shape Diagnostics (Zero Retraining)
# =============================================================================

def eval_tw_basis_diff(v: float, t_s: float, h_grid: np.ndarray) -> np.ndarray:
    """Compute [H, 4] dB_k(v, t_S, h) = B_k(v*(t_S+h)/1000) - B_k(v*t_S/1000) identically to D3/D3-Bridge."""
    powers = np.asarray(BASIS_POWERS, dtype=np.float64)[None, :]
    eps_p = np.asarray([EPS_BASIS ** p for p in BASIS_POWERS], dtype=np.float64)[None, :]

    def _B(u: np.ndarray) -> np.ndarray:
        arg = np.clip((np.maximum(u, 0.0) + EPS_BASIS) ** powers - eps_p, 0.0, 80.0)
        return 1.0 - np.exp(-arg)

    u_s = np.full((1, 1), v * (t_s / T0_REF), dtype=np.float64)
    u_f = (v * ((t_s + h_grid) / T0_REF))[:, None]
    return _B(u_f) - _B(u_s)


def invert_tw_weights_from_cached_curve(soh_raw: np.ndarray, a_s: float, v: float, t_s: float, h_grid: np.ndarray) -> Tuple[np.ndarray, float]:
    """Recover TemplateNet convex weights w=(w_0.5,w_1,w_2,w_3) algebraically from cached (soh_raw, v)."""
    delta_raw = soh_raw.astype(np.float64) - float(a_s)
    dB = eval_tw_basis_diff(float(v), float(t_s), h_grid)
    w, _, _, _ = np.linalg.lstsq(dB, -delta_raw, rcond=None)
    recon_err = float(np.max(np.abs((-dB @ w) - delta_raw)))
    return w, recon_err


# =============================================================================
# Helper Evaluation & Capacity-Recovery Stratification
# =============================================================================

def compute_recovery_stats_for_split(sp_data: Dict[str, Any], a_S_map: Dict[int, np.ndarray]) -> Dict[str, np.ndarray]:
    """Offline stratification ONLY: compute true capacity rebound & overshoot above causal anchor on valid cycles <= eol."""
    y = sp_data["soh_target"].numpy().astype(np.float64)
    lv = sp_data["soh_label_valid"].numpy().astype(bool)
    eol = sp_data["eol_cycle_number"].numpy().astype(int)
    n = y.shape[0]
    max_rebound = np.zeros(n, dtype=np.float64)
    max_above_anchor = np.full(n, -1.0, dtype=np.float64)

    for i in range(n):
        e_i = eol[i]
        vc = np.flatnonzero(lv[i, :e_i])
        # All valid future cycles >= 10 (index >= 9)
        vc_fut = vc[vc >= 9]
        if vc_fut.size >= 2:
            vals = y[i, vc_fut]
            run_min = np.minimum.accumulate(vals)
            max_rebound[i] = float(np.max(vals - run_min))
        best_ab = -1.0
        for S in PREFIX_GRID:
            v_s = vc[vc >= S]
            if v_s.size > 0:
                ab = float(np.max(y[i, v_s]) - a_S_map[S][i])
                if ab > best_ab:
                    best_ab = ab
        max_above_anchor[i] = best_ab

    return {
        "max_rebound": max_rebound,
        "max_above_anchor": max_above_anchor,
    }


def _subset_metrics(pooled: Dict[str, Any], mask: np.ndarray) -> Dict[str, Any]:
    cell = pooled["cell"]
    vc = mask & cell["valid_chg"]
    va = mask & (cell["ape_pts"] > 0)
    pts = int(np.sum(cell["ape_pts"][mask]))
    pt_mape = 100.0 * float(np.sum(cell["ape_sum"][mask])) / max(pts, 1)
    cell_mape = float(np.mean(100.0 * cell["ape_sum"][va] / cell["ape_pts"][va])) if np.any(va) else float("nan")
    cell_chg = float(np.nanmean(cell["eq_cell_chg_mse"][vc])) if np.any(vc) else float("nan")
    return {
        "n_cells": int(np.sum(mask)),
        "pt_mape_pct": pt_mape,
        "cell_mape_pct": cell_mape,
        "cell_chg_mse": cell_chg,
    }


def _tail_quantiles(vals: np.ndarray) -> Dict[str, float]:
    fin = vals[np.isfinite(vals)]
    if fin.size == 0:
        return {}
    s = np.sort(fin)[::-1]
    n = fin.size
    k5 = max(1, int(math.ceil(0.05 * n)))
    k10 = max(1, int(math.ceil(0.10 * n)))
    tot = float(np.sum(fin))
    return {
        "n": int(n),
        "mean": float(np.mean(fin)),
        "p50": float(np.percentile(fin, 50)),
        "p75": float(np.percentile(fin, 75)),
        "p90": float(np.percentile(fin, 90)),
        "p95": float(np.percentile(fin, 95)),
        "p99": float(np.percentile(fin, 99)),
        "max": float(np.max(fin)),
        "top5pct_k": int(k5),
        "top5pct_mse_share_pct": 100.0 * float(np.sum(s[:k5])) / max(tot, 1e-12),
        "trim_top5pct_mean": float(np.mean(s[k5:])) if n > k5 else float("nan"),
        "top10pct_k": int(k10),
        "top10pct_mse_share_pct": 100.0 * float(np.sum(s[:k10])) / max(tot, 1e-12),
        "trim_top10pct_mean": float(np.mean(s[k10:])) if n > k10 else float("nan"),
    }


def _add_row(rows: List[Dict[str, Any]], **kw: Any) -> None:
    base = {
        "section": "",
        "scope": "",
        "subset": "",
        "arm_or_comp": "",
        "seed": "",
        "S": "",
        "horizon": "",
        "n_cells": "",
        "pt_mape_pct": "",
        "cell_mape_pct": "",
        "pt_chg_mse": "",
        "cell_chg_mse": "",
        "ds_macro_cell_chg_mse": "",
        "metric_1": "",
        "metric_2": "",
        "metric_3": "",
        "metric_4": "",
        "notes": "",
    }
    base.update(kw)
    rows.append(base)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase D3-Closure: Zero-Training Physical Constraint Utility Diagnosis")
    parser.add_argument("--bundle", type=str, default=None)
    parser.add_argument("--meta", type=str, default=None)
    parser.add_argument("--temp", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/tw_pgdm_d3_bridge/runs")
    parser.add_argument("--out-csv", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/tw_pgdm_d3_closure/closure_summary.csv")
    parser.add_argument("--diag-json", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/tw_pgdm_d3_closure/d3_closure_diag.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    bp, mp, tp = resolve_default_paths(args.bundle, args.meta, args.temp)
    runs_dir = Path(args.runs_dir)
    out_csv = Path(args.out_csv)
    diag_json = Path(args.diag_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    diag_json.parent.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(bp, map_location="cpu", weights_only=False)
    meta = torch.load(mp, map_location="cpu", weights_only=False)
    temp_npz = np.load(tp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))

    tr_sp = bundle["train"]
    va_sp = bundle["val"]
    n_tr = len(tr_sp["file_name"])
    n_va = len(va_sp["file_name"])
    assert n_tr == 578 and n_va == 183

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    a_tr_S = ext_tr["a_S_by_S"]
    a_va_S = ext_va["a_S_by_S"]

    dset_tr = np.asarray(tr_sp["dataset"])
    contexts: List[Tuple[str, np.ndarray, str]] = [
        (f"lodo_{ds}", np.where(dset_tr == ds)[0], "lodo") for ds in DATASET_ORDER
    ]
    contexts.append(("full578_val", np.arange(n_va, dtype=np.int64), "val"))

    # =========================================================================
    # 1. Load Certified B00 & B01 Caches (ZERO retraining)
    # =========================================================================
    preds_delta = {(sp, arm, sd): {S: np.zeros((n_tr if sp == "lodo" else n_va, MAX_TARGET_LEN), dtype=np.float32) for S in PREFIX_GRID}
                   for sp in ("lodo", "val") for arm in CLOSURE_ARMS for sd in SEEDS}
    preds_raw = {(sp, arm, sd): {S: np.zeros((n_tr if sp == "lodo" else n_va, MAX_TARGET_LEN), dtype=np.float32) for S in PREFIX_GRID}
                 for sp in ("lodo", "val") for arm in CLOSURE_ARMS for sd in SEEDS}
    b01_lat = {(sp, sd): {k: np.full((n_tr if sp == "lodo" else n_va, 4), np.nan, dtype=np.float32) for k in ("v", "log_v")}
               for sp in ("lodo", "val") for sd in SEEDS}

    loaded_files: List[str] = []
    for ctx_name, ev_idx, eval_sp in contexts:
        p_b00 = runs_dir / f"B00_{ctx_name}_{CACHE_HASH}.npz"
        p_rest = runs_dir / f"REST_{ctx_name}_{CACHE_HASH}.npz"
        assert p_b00.is_file(), f"Missing certified B00 cache: {p_b00}"
        assert p_rest.is_file(), f"Missing certified REST cache: {p_rest}"
        loaded_files.extend([p_b00.name, p_rest.name])

        ck0 = np.load(p_b00, allow_pickle=False)
        ck1 = np.load(p_rest, allow_pickle=False)
        for sd in SEEDS:
            dp0 = ck0[f"s{sd}_delta"]
            sr0 = ck0[f"s{sd}_soh_raw"]
            dp1 = ck1[f"B01_s{sd}_delta"]
            sr1 = ck1[f"B01_s{sd}_soh_raw"]
            for si, S in enumerate(PREFIX_GRID):
                preds_delta[(eval_sp, "B00", sd)][S][ev_idx] = dp0[:, si, :]
                preds_raw[(eval_sp, "B00", sd)][S][ev_idx] = sr0[:, si, :]
                preds_delta[(eval_sp, "B01", sd)][S][ev_idx] = dp1[:, si, :]
                preds_raw[(eval_sp, "B01", sd)][S][ev_idx] = sr1[:, si, :]
            b01_lat[(eval_sp, sd)]["v"][ev_idx] = ck1[f"B01_s{sd}_v"]
            b01_lat[(eval_sp, sd)]["log_v"][ev_idx] = ck1[f"B01_s{sd}_log_v"]

    print(f"[CACHE LOADED] {len(loaded_files)} certified .npz files (ZERO retraining)")

    # =========================================================================
    # 2. PAVA Unit Self-Test & Deterministic Full-5000 B00-Mono Projection
    # =========================================================================
    pava_test_receipt = verify_pava_unit_test(
        preds_delta[("lodo", "B00", 42)][10][:20],
        a_tr_S[10][:20],
    )
    print(f"[UNIT TEST PASS] PAVA vs sklearn IsotonicRegression: {pava_test_receipt}")

    proj_stats: Dict[str, Any] = {}
    t_proj = time.perf_counter()
    for sp_lbl, sp_data, a_S_map in (("lodo", tr_sp, a_tr_S), ("val", va_sp, a_va_S)):
        lv = sp_data["soh_label_valid"].numpy().astype(bool)
        eol = sp_data["eol_cycle_number"].numpy().astype(int)
        n = lv.shape[0]
        total_curves = n * len(PREFIX_GRID) * len(SEEDS)
        mod_curves = 0
        sq_shift_5k = 0.0
        pts_5k = 0
        sq_shift_val = 0.0
        pts_val = 0
        pts_val_mod = 0

        for sd in SEEDS:
            for S in PREFIX_GRID:
                d_b00 = preds_delta[(sp_lbl, "B00", sd)][S]
                a_vec = a_S_map[S]
                d_mono = np.empty_like(d_b00, dtype=np.float32)
                H_len = MAX_TARGET_LEN - S

                for i in range(n):
                    a_i = float(a_vec[i])
                    raw_i = d_b00[i]
                    p_i = pava_nonincreasing_clip(raw_i, -a_i, 0.0).astype(np.float32)
                    d_mono[i] = p_i
                    diff = p_i.astype(np.float64) - raw_i.astype(np.float64)
                    if float(np.max(np.abs(diff))) > 1e-6:
                        mod_curves += 1
                    sq_shift_5k += float(np.sum(diff * diff))
                    pts_5k += MAX_TARGET_LEN

                    hi = min(H_len, max(0, int(eol[i]) - S))
                    if hi > 0:
                        vm = lv[i, S : S + hi]
                        if np.any(vm):
                            dv = diff[:hi][vm]
                            sq_shift_val += float(np.sum(dv * dv))
                            pts_val += int(np.sum(vm))
                            pts_val_mod += int(np.sum(np.abs(dv) > 1e-6))

                preds_delta[(sp_lbl, "B00-Mono", sd)][S] = d_mono
                preds_raw[(sp_lbl, "B00-Mono", sd)][S] = d_mono + a_vec[:, None].astype(np.float32)

        proj_stats[sp_lbl] = {
            "total_curves": total_curves,
            "pct_curves_modified": round(100.0 * mod_curves / total_curves, 3),
            "rms_shift_full5000": round(math.sqrt(sq_shift_5k / max(pts_5k, 1)), 6),
            "rms_shift_valid_fut": round(math.sqrt(sq_shift_val / max(pts_val, 1)), 6),
            "pct_valid_pts_modified": round(100.0 * pts_val_mod / max(pts_val, 1), 3),
        }
    print(f"[B00-Mono PROJECTION] done in {time.perf_counter() - t_proj:.2f}s | {proj_stats}")

    # =========================================================================
    # 3. Unified Evaluation, Cache Parity Check & Physical Constraint Satisfaction
    # =========================================================================
    rows: List[Dict[str, Any]] = []
    eval_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_sp, a_tr_S), ("VAL_183", va_sp, a_va_S)):
        sp_key = "lodo" if sp_lbl == "LODO_578" else "val"
        ds_list = list(sp_data["dataset"])
        ds_arr = np.asarray(ds_list)
        rc_arr = sp_data["right_censored"].numpy().astype(bool)

        for arm in CLOSURE_ARMS:
            seed_pooled = {}
            seed_leg = {}
            for sd in SEEDS:
                by_S_ev = {
                    S: evaluate_delta_at_S_exact(preds_delta[(sp_key, arm, sd)][S], sp_data, a_S_map[S], S)
                    for S in PREFIX_GRID
                }
                pooled = pool_multiprefix_exact(by_S_ev, sp_data)
                seed_pooled[sd] = pooled
                eval_cache[(sp_lbl, arm, sd)] = pooled

                v_dummy = b01_lat[(sp_key, sd)]["v"] if arm == "B01" else np.full((len(ds_list), 4), np.nan, dtype=np.float32)
                leg = compute_physical_legality(
                    sp_data, preds_delta[(sp_key, arm, sd)], preds_raw[(sp_key, arm, sd)], a_S_map, v_dummy
                )
                seed_leg[sd] = leg

                for S in PREFIX_GRID:
                    ov_s = by_S_ev[S]["overall"]
                    ds_s = summarize_dataset_equal(by_S_ev[S])
                    _add_row(
                        rows,
                        section="by_S",
                        scope=sp_lbl,
                        subset="ALL",
                        arm_or_comp=arm,
                        seed=str(sd),
                        S=str(S),
                        horizon="ALL_FUTURE",
                        n_cells=int(ov_s["n_valid_cells"]),
                        pt_mape_pct=round(ov_s["point_mape_pct"], 5),
                        cell_mape_pct=round(ov_s["cell_mape_pct"], 5),
                        pt_chg_mse=round(ov_s["point_change_mse"], 7),
                        cell_chg_mse=round(ov_s["cell_change_mse"], 7),
                        ds_macro_cell_chg_mse=round(ds_s["macro_ds_cell_chg_mse"], 7),
                    )

                for sub_lbl, excl in (("ALL", ()), ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                    sub = summarize_subset_eval(pooled, ds_list, excl)
                    _add_row(
                        rows,
                        section="overall",
                        scope=sp_lbl,
                        subset=sub_lbl,
                        arm_or_comp=arm,
                        seed=str(sd),
                        S="ALL_S",
                        horizon="ALL_FUTURE",
                        n_cells=int(np.sum(~np.isin(ds_arr, list(excl)))),
                        pt_mape_pct=round(sub["point_mape_pct"], 5),
                        cell_mape_pct=round(sub["cell_mape_pct"], 5),
                        pt_chg_mse=round(sub["point_change_mse"], 7),
                        cell_chg_mse=round(sub["cell_change_mse"], 7),
                        ds_macro_cell_chg_mse=round(sub["macro_cell_change_mse"], 7),
                    )

            mean_pooled = average_seed_evals_exact(seed_pooled[42], seed_pooled[2024])
            eval_cache[(sp_lbl, arm, -1)] = mean_pooled
            mean_leg = {k: 0.5 * (seed_leg[42][k] + seed_leg[2024][k]) for k in seed_leg[42]}

            # Per-S 2-seed mean
            for S in PREFIX_GRID:
                m42_s = seed_pooled[42]["by_S"] if "by_S" in seed_pooled[42] else None
                _ = m42_s
                # Average directly over the two by_S rows just added for sd=42 and sd=2024
                ev42_s = evaluate_delta_at_S_exact(preds_delta[(sp_key, arm, 42)][S], sp_data, a_S_map[S], S)
                ev24_s = evaluate_delta_at_S_exact(preds_delta[(sp_key, arm, 2024)][S], sp_data, a_S_map[S], S)
                ov42, ov24 = ev42_s["overall"], ev24_s["overall"]
                ds42, ds24 = summarize_dataset_equal(ev42_s), summarize_dataset_equal(ev24_s)
                _add_row(
                    rows,
                    section="by_S",
                    scope=sp_lbl,
                    subset="ALL",
                    arm_or_comp=arm,
                    seed="mean",
                    S=str(S),
                    horizon="ALL_FUTURE",
                    n_cells=int(ov42["n_valid_cells"]),
                    pt_mape_pct=round(0.5 * (ov42["point_mape_pct"] + ov24["point_mape_pct"]), 5),
                    cell_mape_pct=round(0.5 * (ov42["cell_mape_pct"] + ov24["cell_mape_pct"]), 5),
                    pt_chg_mse=round(0.5 * (ov42["point_change_mse"] + ov24["point_change_mse"]), 7),
                    cell_chg_mse=round(0.5 * (ov42["cell_change_mse"] + ov24["cell_change_mse"]), 7),
                    ds_macro_cell_chg_mse=round(0.5 * (ds42["macro_ds_cell_chg_mse"] + ds24["macro_ds_cell_chg_mse"]), 7),
                )

            for sub_lbl, excl in (("ALL", ()), ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                sub = summarize_subset_eval(mean_pooled, ds_list, excl)
                if sub_lbl == "ALL" and (sp_lbl, arm) in EXPECTED_2SEED_CELL_CHG:
                    exp_v = EXPECTED_2SEED_CELL_CHG[(sp_lbl, arm)]
                    assert abs(sub["cell_change_mse"] - exp_v) < 1e-6, (
                        f"Cache integrity mismatch for {(sp_lbl, arm)}: {sub['cell_change_mse']} vs {exp_v}"
                    )
                _add_row(
                    rows,
                    section="overall",
                    scope=sp_lbl,
                    subset=sub_lbl,
                    arm_or_comp=arm,
                    seed="mean",
                    S="ALL_S",
                    horizon="ALL_FUTURE",
                    n_cells=int(np.sum(~np.isin(ds_arr, list(excl)))),
                    pt_mape_pct=round(sub["point_mape_pct"], 5),
                    cell_mape_pct=round(sub["cell_mape_pct"], 5),
                    pt_chg_mse=round(sub["point_change_mse"], 7),
                    cell_chg_mse=round(sub["cell_change_mse"], 7),
                    ds_macro_cell_chg_mse=round(sub["macro_cell_change_mse"], 7),
                    metric_1=round(100.0 - mean_leg["mono_viol_pct"], 4) if sub_lbl == "ALL" else "",
                    metric_2=round(100.0 - mean_leg["raw_overshoot_pct"], 4) if sub_lbl == "ALL" else "",
                    metric_3=round(100.0 - mean_leg["raw_neg_pct"], 4) if sub_lbl == "ALL" else "",
                    metric_4=round(100.0 - mean_leg["h5000_oob_pct"], 3) if sub_lbl == "ALL" else "",
                    notes="metric_1..4 = mono_sat / no_overshoot_sat / nonneg_sat / h5000_legal_sat (%)" if sub_lbl == "ALL" else "",
                )

            # Physical constraint satisfaction & violation rows
            _add_row(
                rows,
                section="legality",
                scope=sp_lbl,
                subset="ALL",
                arm_or_comp=arm,
                seed="mean",
                S="ALL_S",
                horizon="ALL_FUTURE",
                n_cells=len(ds_list),
                metric_1=round(100.0 - mean_leg["mono_viol_pct"], 4),
                metric_2=round(100.0 - mean_leg["raw_overshoot_pct"], 4),
                metric_3=round(100.0 - mean_leg["raw_neg_pct"], 4),
                metric_4=round(100.0 - mean_leg["h5000_oob_pct"], 3),
                notes=(
                    f"viol(mono={mean_leg['mono_viol_pct']:.4f}%, over={mean_leg['raw_overshoot_pct']:.4f}%, "
                    f"neg={mean_leg['raw_neg_pct']:.4f}%, h5k_oob={mean_leg['h5000_oob_pct']:.3f}%)"
                ),
            )

            if np.any(rc_arr):
                rc_m = _subset_metrics(mean_pooled, rc_arr)
                _add_row(
                    rows,
                    section="overall",
                    scope=sp_lbl,
                    subset="RIGHT_CENSORED_ONLY",
                    arm_or_comp=arm,
                    seed="mean",
                    S="ALL_S",
                    horizon="ALL_FUTURE",
                    n_cells=rc_m["n_cells"],
                    pt_mape_pct=round(rc_m["pt_mape_pct"], 5),
                    cell_mape_pct=round(rc_m["cell_mape_pct"], 5),
                    cell_chg_mse=round(rc_m["cell_chg_mse"], 7),
                )

            # By-dataset rows
            for ds in sorted(mean_pooled["by_dataset"].keys()):
                bd = mean_pooled["by_dataset"][ds]
                b00_ref = eval_cache[(sp_lbl, "B00", -1)]["by_dataset"][ds]
                _add_row(
                    rows,
                    section="by_dataset",
                    scope=sp_lbl,
                    subset=ds,
                    arm_or_comp=arm,
                    seed="mean",
                    S="ALL_S",
                    horizon="ALL_FUTURE",
                    n_cells=bd["n_cells"],
                    pt_mape_pct=round(bd["point_mape_pct"], 5),
                    cell_mape_pct=round(bd["cell_mape_pct"], 5),
                    pt_chg_mse=round(bd["point_change_mse"], 7),
                    cell_chg_mse=round(bd["cell_change_mse"], 7),
                    metric_1=round(bd["cell_change_mse"] - b00_ref["cell_change_mse"], 7),
                    notes="metric_1 = delta_vs_B00_cell_chg_mse",
                )

    print("[CACHE INTEGRITY PASS] Reloaded B00 & B01 exactly match certified D3-Bridge results.")

    # =========================================================================
    # 4. Fixed Horizon Decomposition (LODO_578)
    # =========================================================================
    for arm in CLOSURE_ARMS:
        h42 = compute_fixed_horizon_metrics(tr_sp, preds_delta[("lodo", arm, 42)], a_tr_S, arm=arm)
        h24 = compute_fixed_horizon_metrics(tr_sp, preds_delta[("lodo", arm, 2024)], a_tr_S, arm=arm)
        m24 = {(r["subset"], r["S"], r["horizon"]): r for r in h24}
        for r42 in h42:
            r24 = m24[(r42["subset"], r42["S"], r42["horizon"])]
            sp_mac = (
                round(0.5 * (r42["within_spearman_macro"] + r24["within_spearman_macro"]), 4)
                if (math.isfinite(r42["within_spearman_macro"]) and math.isfinite(r24["within_spearman_macro"])) else ""
            )
            sp_pool = (
                round(0.5 * (r42["within_spearman_pooled"] + r24["within_spearman_pooled"]), 4)
                if (math.isfinite(r42["within_spearman_pooled"]) and math.isfinite(r24["within_spearman_pooled"])) else ""
            )
            _add_row(
                rows,
                section="horizon",
                scope="LODO_578",
                subset=r42["subset"],
                arm_or_comp=arm,
                seed="mean",
                S=str(r42["S"]),
                horizon=str(r42["horizon"]),
                n_cells=int(r42["n_valid_cells"]),
                metric_1=round(0.5 * (r42["total_mse"] + r24["total_mse"]), 7),
                metric_2=round(0.5 * (r42["between_bias_mse"] + r24["between_bias_mse"]), 7),
                metric_3=round(0.5 * (r42["within_demeaned_mse"] + r24["within_demeaned_mse"]), 7),
                metric_4=sp_mac,
                notes=f"within_spearman_pooled={sp_pool}, max_abs_bias={0.5 * (r42['max_abs_domain_bias'] + r24['max_abs_domain_bias']):.6f}",
            )

    # =========================================================================
    # 5. Paired Cluster Bootstrap & 810-Pair Implied EOL Ordering
    # =========================================================================
    comparisons = (("B00", "B00-Mono"), ("B00", "B01"), ("B00-Mono", "B01"))
    for sp_lbl, sp_data in (("LODO_578", tr_sp), ("VAL_183", va_sp)):
        cids = [f"{d}_{int(c)}" for d, c in zip(sp_data["dataset"], sp_data["aging_condition_id"].numpy())]
        for base_arm, tgt_arm in comparisons:
            bc = eval_cache[(sp_lbl, base_arm, -1)]["cell"]
            tc = eval_cache[(sp_lbl, tgt_arm, -1)]["cell"]
            vc = bc["valid_chg"] & tc["valid_chg"]
            bt = paired_cluster_bootstrap(
                bc["eq_cell_chg_mse"][vc],
                tc["eq_cell_chg_mse"][vc],
                [cids[i] for i in np.where(vc)[0]],
                n_boot=10000,
                seed=2026,
            )
            _add_row(
                rows,
                section="bootstrap",
                scope=sp_lbl,
                subset="ALL",
                arm_or_comp=f"{tgt_arm} vs {base_arm}",
                seed="mean",
                S="ALL_S",
                horizon="ALL_FUTURE",
                n_cells=int(bt["n_cells"]),
                cell_chg_mse=round(bt["arm_mean"], 7),
                metric_1=round(bt["paired_diff_mean"], 7),
                metric_2=round(bt["ci_95_lo"], 7),
                metric_3=round(bt["ci_95_hi"], 7),
                metric_4=round(bt["prob_positive_pct"], 2),
                notes=f"base={bt['a1_mean']:.7f}, rel_imp={bt['rel_imp_pct']:+.2f}%, improved_cells={bt['improved_cells']}/{bt['n_cells']}",
            )

    pairs_810 = build_810_early_similar_pairs(tr_sp)
    eol_tr = tr_sp["eol_cycle_number"].numpy()
    for S in PREFIX_GRID:
        for base_arm, tgt_arm in comparisons:
            dp_b = 0.5 * (preds_delta[("lodo", base_arm, 42)][S] + preds_delta[("lodo", base_arm, 2024)][S])
            dp_t = 0.5 * (preds_delta[("lodo", tgt_arm, 42)][S] + preds_delta[("lodo", tgt_arm, 2024)][S])
            eol_b = compute_implied_eol_batch(dp_b, a_tr_S[S], S)
            eol_t = compute_implied_eol_batch(dp_t, a_tr_S[S], S)
            r_eol = eval_810_pairs_rate_vs_eol(pairs_810, eol_tr, eol_b, eol_t, higher_is_longer=True, n_boot=2000, seed=42)
            _add_row(
                rows,
                section="pair810",
                scope="LODO_810_PAIRS",
                subset="ALL",
                arm_or_comp=f"{tgt_arm} vs {base_arm}",
                seed="mean",
                S=str(S),
                horizon="IMPLIED_EOL",
                n_cells=810,
                metric_1=round(r_eol["acc_base"], 4),
                metric_2=round(r_eol["acc_echem"], 4),
                metric_3=round(r_eol["delta_acc"], 4),
                metric_4=round(r_eol["macro7_acc_echem"], 4),
                notes=f"delta_CI=[{r_eol['delta_ci_lo']:.4f},{r_eol['delta_ci_hi']:.4f}], target_CI=[{r_eol['acc_echem_ci_lo']:.4f},{r_eol['acc_echem_ci_hi']:.4f}], macro7_base={r_eol['macro7_acc_base']:.4f}",
            )

    # =========================================================================
    # 6. Capacity-Recovery Stratified Subset Analysis (LODO_578 & VAL_183)
    # =========================================================================
    rec_diag: Dict[str, Any] = {}
    for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_sp, a_tr_S), ("VAL_183", va_sp, a_va_S)):
        rec = compute_recovery_stats_for_split(sp_data, a_S_map)
        ds_arr = np.asarray(sp_data["dataset"])
        cids = [f"{d}_{int(c)}" for d, c in zip(sp_data["dataset"], sp_data["aging_condition_id"].numpy())]
        sub_defs = [
            ("RECOVERY_GE_1PCT", rec["max_rebound"] >= 0.01),
            ("RECOVERY_GE_2PCT", rec["max_rebound"] >= 0.02),
            ("RECOVERY_LT_1PCT", rec["max_rebound"] < 0.01),
            ("ABOVE_ANCHOR_GE_1PCT", rec["max_above_anchor"] >= 0.01),
            ("ABOVE_ANCHOR_LT_1PCT", rec["max_above_anchor"] < 0.01),
        ]
        rec_diag[sp_lbl] = {}
        for sub_name, sub_mask in sub_defs:
            ds_counts = {str(d): int(np.sum(sub_mask & (ds_arr == d))) for d in sorted(set(ds_arr.tolist())) if np.any(sub_mask & (ds_arr == d))}
            rec_diag[sp_lbl][sub_name] = {"n_cells": int(np.sum(sub_mask)), "by_dataset": ds_counts}
            for arm in CLOSURE_ARMS:
                sm = _subset_metrics(eval_cache[(sp_lbl, arm, -1)], sub_mask)
                _add_row(
                    rows,
                    section="recovery_subset",
                    scope=sp_lbl,
                    subset=sub_name,
                    arm_or_comp=arm,
                    seed="mean",
                    S="ALL_S",
                    horizon="ALL_FUTURE",
                    n_cells=sm["n_cells"],
                    pt_mape_pct=round(sm["pt_mape_pct"], 5),
                    cell_mape_pct=round(sm["cell_mape_pct"], 5),
                    cell_chg_mse=round(sm["cell_chg_mse"], 7),
                    notes=f"by_ds={ds_counts}",
                )
            # Bootstrap B00-Mono vs B00 inside each recovery stratum (if >= 5 valid cells)
            bc = eval_cache[(sp_lbl, "B00", -1)]["cell"]
            tc = eval_cache[(sp_lbl, "B00-Mono", -1)]["cell"]
            vc = sub_mask & bc["valid_chg"] & tc["valid_chg"]
            if int(np.sum(vc)) >= 5:
                bt = paired_cluster_bootstrap(
                    bc["eq_cell_chg_mse"][vc],
                    tc["eq_cell_chg_mse"][vc],
                    [cids[i] for i in np.where(vc)[0]],
                    n_boot=5000,
                    seed=2026,
                )
                _add_row(
                    rows,
                    section="recovery_subset",
                    scope=sp_lbl,
                    subset=sub_name,
                    arm_or_comp="B00-Mono vs B00",
                    seed="mean",
                    S="ALL_S",
                    horizon="ALL_FUTURE",
                    n_cells=int(bt["n_cells"]),
                    cell_chg_mse=round(bt["arm_mean"], 7),
                    metric_1=round(bt["paired_diff_mean"], 7),
                    metric_2=round(bt["ci_95_lo"], 7),
                    metric_3=round(bt["ci_95_hi"], 7),
                    metric_4=round(bt["prob_positive_pct"], 2),
                    notes=f"base={bt['a1_mean']:.7f}, rel_imp={bt['rel_imp_pct']:+.2f}%, improved={bt['improved_cells']}/{bt['n_cells']}",
                )

    # =========================================================================
    # 7. Deep SNL (34) & ISU_ILCC (142) B01 Cached Parameter / Shape / Tail Audit
    # =========================================================================
    h_grid_5k = np.arange(1, MAX_TARGET_LEN + 1, dtype=np.float64)
    eol_tr = tr_sp["eol_cycle_number"].numpy().astype(int)
    rc_tr = tr_sp["right_censored"].numpy().astype(bool)
    fn_tr = list(tr_sp["file_name"])
    cath_tr = list(meta["train"]["cathode_canon"])
    nomq_tr = np.asarray(meta["train"]["nom_q_ah"], dtype=np.float64)
    dod_tr = np.asarray(meta["train"]["dod"], dtype=np.float64)
    temp_tr = np.asarray(temp_npz["train_temp"], dtype=np.float64)

    domain_diag: Dict[str, Any] = {
        "saved_cache_keys_b01": ["B01_s{sd}_delta", "B01_s{sd}_soh_raw", "B01_s{sd}_v", "B01_s{sd}_log_v"],
        "missing_unsaved_params": [
            "TemplateNet convex basis weights w_k(z_i) (not stored verbatim in REST_*.npz; algebraically inverted from cached (soh_raw, v) with max reconstruction error reported below)",
            "Prior rate log_v0(z_i) vs E0 encoder residual dlog_v(E0) split (NOT saved in REST_*.npz and NOT retrained)",
            "E0 sequence hidden state h_hid and per-fold TemplateNet weights (NOT saved in REST_*.npz and NOT retrained)",
        ],
    }

    for ds_target in ("SNL", "ISU_ILCC"):
        m_ds = dset_tr == ds_target
        idx_ds = np.where(m_ds)[0]
        n_ds = idx_ds.size

        # Per-cell 2-seed MSE from pooled eval
        mse_b00 = eval_cache[("LODO_578", "B00", -1)]["cell"]["eq_cell_chg_mse"][idx_ds]
        mse_mono = eval_cache[("LODO_578", "B00-Mono", -1)]["cell"]["eq_cell_chg_mse"][idx_ds]
        mse_b01_mean = eval_cache[("LODO_578", "B01", -1)]["cell"]["eq_cell_chg_mse"][idx_ds]
        mse_b01_42 = eval_cache[("LODO_578", "B01", 42)]["cell"]["eq_cell_chg_mse"][idx_ds]
        mse_b01_24 = eval_cache[("LODO_578", "B01", 2024)]["cell"]["eq_cell_chg_mse"][idx_ds]

        v42 = b01_lat[("lodo", 42)]["v"][idx_ds]      # [n_ds, 4]
        v24 = b01_lat[("lodo", 2024)]["v"][idx_ds]    # [n_ds, 4]
        lv42 = b01_lat[("lodo", 42)]["log_v"][idx_ds]
        lv24 = b01_lat[("lodo", 2024)]["log_v"][idx_ds]
        v_ratio_all = v24 / np.maximum(v42, 1e-12)

        # Invert w_k from cached (soh_raw, v) at S=100 & compute curve shape stats across S & seeds
        max_recon_err = 0.0
        w_inv_24 = np.zeros((n_ds, 4, 4), dtype=np.float64)
        w_inv_42 = np.zeros((n_ds, 4, 4), dtype=np.float64)
        shape_stats: Dict[int, Dict[str, Any]] = {}

        for sd_k, w_arr, v_mat in ((42, w_inv_42, v42), (2024, w_inv_24, v24)):
            for si, S in enumerate(PREFIX_GRID):
                H_len = MAX_TARGET_LEN - S
                for row_i, ci in enumerate(idx_ds):
                    sr_i = preds_raw[("lodo", "B01", sd_k)][S][ci]
                    t_s_i = float(S - ext_tr["c_init"][ci])
                    w_i, rec_e = invert_tw_weights_from_cached_curve(sr_i, a_tr_S[S][ci], v_mat[row_i, si], t_s_i, h_grid_5k)
                    w_arr[row_i, si] = w_i
                    max_recon_err = max(max_recon_err, rec_e)

        for sd_k in SEEDS:
            d100 = preds_delta[("lodo", "B01", sd_k)][10][idx_ds, 99]
            d500 = preds_delta[("lodo", "B01", sd_k)][10][idx_ds, 499]
            d1000 = preds_delta[("lodo", "B01", sd_k)][10][idx_ds, 999]
            end_sr = preds_raw[("lodo", "B01", sd_k)][100][idx_ds, MAX_TARGET_LEN - 101]
            dp100_s100 = preds_delta[("lodo", "B01", sd_k)][100][idx_ds]
            imp_eol_100 = compute_implied_eol_batch(dp100_s100, a_tr_S[100][idx_ds], 100)
            v_s = b01_lat[("lodo", sd_k)]["v"][idx_ds]
            w_s = w_inv_42 if sd_k == 42 else w_inv_24

            rho_v_mse = spearmanr(np.mean(v_s, axis=1), mse_b01_42 if sd_k == 42 else mse_b01_24).statistic
            rho_v_eol = spearmanr(np.mean(v_s, axis=1), eol_tr[idx_ds]).statistic
            shape_stats[sd_k] = {
                "v_quantiles": {k: round(float(val), 4) for k, val in zip(("min", "p10", "p50", "p90", "p95", "max"), np.percentile(v_s, [0, 10, 50, 90, 95, 100]))},
                "log_v_quantiles": {k: round(float(val), 4) for k, val in zip(("min", "p10", "p50", "p90", "p95", "max"), np.percentile(b01_lat[("lodo", sd_k)]["log_v"][idx_ds], [0, 10, 50, 90, 95, 100]))},
                "w_mean_S100": [round(float(x), 4) for x in np.mean(w_s[:, 3, :], axis=0)],
                "w_p95_power3_S100": round(float(np.percentile(w_s[:, 3, 3], 95)), 4),
                "delta_S10_h100_med": round(float(np.median(d100)), 5),
                "delta_S10_h500_med": round(float(np.median(d500)), 5),
                "delta_S10_h1000_med": round(float(np.median(d1000)), 5),
                "h5000_S100_raw_neg_cnt": int(np.sum(end_sr < 0.0)),
                "implied_eol_S100_med": round(float(np.median(imp_eol_100)), 1),
                "true_eol_med": round(float(np.median(eol_tr[idx_ds])), 1),
                "spearman_mean_v_vs_mse": round(float(rho_v_mse), 4) if np.isfinite(rho_v_mse) else None,
                "spearman_mean_v_vs_true_eol": round(float(rho_v_eol), 4) if np.isfinite(rho_v_eol) else None,
            }

        # Error tails for all 3 arms + seed split for B01
        tails = {
            "B00_2seed": _tail_quantiles(mse_b00),
            "B00_Mono_2seed": _tail_quantiles(mse_mono),
            "B01_2seed": _tail_quantiles(mse_b01_mean),
            "B01_seed42": _tail_quantiles(mse_b01_42),
            "B01_seed2024": _tail_quantiles(mse_b01_24),
        }
        for label, td in tails.items():
            _add_row(
                rows,
                section="tail_diag",
                scope="LODO_578",
                subset=ds_target,
                arm_or_comp=label,
                seed="mean" if "2seed" in label else ("42" if "42" in label else "2024"),
                S="ALL_S",
                horizon="ALL_FUTURE",
                n_cells=td["n"],
                cell_chg_mse=round(td["mean"], 7),
                metric_1=round(td["p50"], 7),
                metric_2=round(td["p90"], 7),
                metric_3=round(td["p95"], 7),
                metric_4=round(td["max"], 7),
                notes=f"top5%_share={td['top5pct_mse_share_pct']:.2f}% (k={td['top5pct_k']}), trim5%_mean={td['trim_top5pct_mean']:.7f}, top10%_share={td['top10pct_mse_share_pct']:.2f}%, trim10%_mean={td['trim_top10pct_mean']:.7f}",
            )

        # Top-10 worst B01 (2-seed) cells
        top_order = np.argsort(-mse_b01_mean)[:10]
        top_cells = []
        for r_idx in top_order.tolist():
            ci = int(idx_ds[r_idx])
            imp42 = float(compute_implied_eol_batch(preds_delta[("lodo", "B01", 42)][100][ci : ci + 1], a_tr_S[100][ci : ci + 1], 100)[0])
            imp24 = float(compute_implied_eol_batch(preds_delta[("lodo", "B01", 2024)][100][ci : ci + 1], a_tr_S[100][ci : ci + 1], 100)[0])
            top_cells.append(
                {
                    "file_name": fn_tr[ci],
                    "cathode": str(cath_tr[ci]),
                    "nom_q_ah": round(float(nomq_tr[ci]), 3),
                    "dod": round(float(dod_tr[ci]), 3),
                    "temp_c_le100": round(float(temp_tr[ci, 3]), 2) if np.isfinite(temp_tr[ci, 3]) else None,
                    "true_eol": int(eol_tr[ci]),
                    "right_censored": bool(rc_tr[ci]),
                    "b00_mse": round(float(mse_b00[r_idx]), 6),
                    "b00_mono_mse": round(float(mse_mono[r_idx]), 6),
                    "b01_mean_mse": round(float(mse_b01_mean[r_idx]), 6),
                    "b01_s42_mse": round(float(mse_b01_42[r_idx]), 6),
                    "b01_s2024_mse": round(float(mse_b01_24[r_idx]), 6),
                    "v_s42_S100": round(float(v42[r_idx, 3]), 4),
                    "v_s2024_S100": round(float(v24[r_idx, 3]), 4),
                    "implied_eol_s42_S100": round(imp42, 1),
                    "implied_eol_s2024_S100": round(imp24, 1),
                    "w_inv_s42_S100": [round(float(x), 3) for x in w_inv_42[r_idx, 3]],
                    "w_inv_s2024_S100": [round(float(x), 3) for x in w_inv_24[r_idx, 3]],
                }
            )

        # Chemistry breakdown inside SNL / ISU_ILCC
        chem_sub = {}
        for ch in sorted(set(str(cath_tr[ci]) for ci in idx_ds)):
            cm = np.asarray([str(cath_tr[ci]) == ch for ci in idx_ds])
            chem_sub[ch] = {
                "n": int(np.sum(cm)),
                "b00_mse": round(float(np.mean(mse_b00[cm])), 6),
                "b01_42_mse": round(float(np.mean(mse_b01_42[cm])), 6),
                "b01_24_mse": round(float(np.mean(mse_b01_24[cm])), 6),
                "v_42_med": round(float(np.median(v42[cm])), 4),
                "v_24_med": round(float(np.median(v24[cm])), 4),
            }

        domain_diag[ds_target] = {
            "n_cells": int(n_ds),
            "n_right_censored": int(np.sum(rc_tr[idx_ds])),
            "max_basis_inversion_recon_err": max_recon_err,
            "v_ratio_2024_over_42_quantiles": {k: round(float(val), 4) for k, val in zip(("min", "p10", "p50", "p90", "p95", "max"), np.percentile(v_ratio_all, [0, 10, 50, 90, 95, 100]))},
            "by_seed_rate_and_shape": shape_stats,
            "by_cathode": chem_sub,
            "error_tails": tails,
            "top10_worst_cells": top_cells,
        }

    # Write SINGLE consolidated CSV
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    write_strict_json(
        diag_json,
        {
            "phase": "D3-Closure",
            "source_commit": "09cd691f",
            "zero_retraining": True,
            "test_accessed": False,
            "cache_hash": CACHE_HASH,
            "loaded_cache_files_count": len(loaded_files),
            "pava_unit_test": pava_test_receipt,
            "b00_mono_projection_stats": proj_stats,
            "recovery_strata_counts": rec_diag,
            "domain_diagnostics": domain_diag,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
    )

    print("\n=== Phase D3-Closure Summary (2-seed mean, ALL_S) ===")
    for r in rows:
        if r["section"] == "overall" and r["seed"] == "mean" and r["subset"] == "ALL":
            print(
                f"  {r['scope']:8s} {r['arm_or_comp']:9s} | CellChg={r['cell_chg_mse']:.7f} "
                f"PtChg={r['pt_chg_mse']:.7f} PtMAPE={r['pt_mape_pct']:.4f}% | "
                f"mono_sat={r['metric_1']}% over_sat={r['metric_2']}% nonneg_sat={r['metric_3']}% h5k_sat={r['metric_4']}%"
            )
    print(f"\n[DONE] Phase D3-Closure finished in {time.perf_counter() - t_start:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
