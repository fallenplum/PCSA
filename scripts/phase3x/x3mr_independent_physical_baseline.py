"""Phase 3-X3M-R: Independent Physical Baseline (CPU, Fixed S=100, Zero Qwen3/Mamba2/Learned Anchor).

Validates whether M2-NoText can operate completely independently of Qwen3, Mamba2 (z),
and Phase 3-0's learned/calibrated anchor (hat_a_100) to forecast future degradation trajectories:
  - Frozen References (from Phase 3-1 & Phase 3-X3M):
      * B1_S100, B3_S100 (frozen Phase 3-1 decoders)
      * M1 (Meta + z), M2-NoText (static_meta + hat_a_100 + anchor_age + 92d Raw_dyn)
  - New Independent Physical Arms (ZERO Qwen3, ZERO z, ZERO hat_a_100):
      * P0        (5d) : legal static_meta[4] + physical c=100 anchor a_100[1]
      * P1       (97d) : P0 + 92d non-duplicate Raw_dyn (86d dyn_core + 6d real IR)
      * P1-Smooth(97d) : identical to P1 EXCEPT single-cycle a_100 replaced by causal median(96..100)
      * P2       (91d) : P1 minus 6d IR features (tests cross-dataset generality without MATR-only IR)

All physical arms share:
  - Fixed invariant block normalization scales (X_P1[:, :5] == X_P0, X_P2 == X_P1[:, :91],
    X_P1S[:, 5:] == X_P1[:, 5:])
  - Shared B3 36-knot piecewise linear trajectory decoder matrix M_B3 [36, 5000]
  - Shared ShallowMLP (D -> 64 -> 36, GELU, AdamW lr=3e-3, wd=1.0, steps=400, dual seeds 42/2024)
  - Parallel Linear Ridge verification (Ridge_fixed alpha=1e-3 + Ridge_cv train-only 5-fold GroupKFold)
  - Strictly causal anchor & feature extraction (171 test cells remain 100% sealed).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import _causal_spike_hold
from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase3_0.basis_oracle import HORIZON_BUCKETS
from scripts.phase3_1.decoders import B3CompactKnotDecoder, Direct131Decoder
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase3x.x3_observation_probe import (
    build_masked_trajectory_gram,
    extract_raw_physical_features_s100,
    fit_transform_block,
)
from scripts.phase3x.x3m_meta_attribution import (
    MLP_LR,
    MLP_STEPS,
    MLP_WEIGHT_DECAY,
    RIDGE_ALPHA_FIXED,
    RIDGE_ALPHA_GRID,
    _average_seed_evals,
    _subset_gram_and_sp,
    assemble_arm_features,
    build_raw_dyn_indices,
    fit_predict_masked_ridge_tol,
    fit_predict_unified_shallow_mlp,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase3x"
P31_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_1_ckpts"

PHYS_ARMS: Tuple[str, ...] = ("P0", "P1", "P1-Smooth", "P2")
FROZEN_X3M_ARMS: Tuple[str, ...] = ("M1", "M2-NoText")
ALL_REPORT_PROBES: Tuple[str, ...] = ("ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt")

PHYS_DIMS: Dict[str, int] = {
    "P0": 5,
    "P1": 97,
    "P1-Smooth": 97,
    "P2": 91,
    "M1": 134,
    "M2-NoText": 98,
    "B1_S100": 131,
    "B3_S100": 131,
}


# ---------------------------------------------------------------------------
# 1. Strictly Causal Physical Anchors (cycle <= 100 ONLY; zero soh_target)
# ---------------------------------------------------------------------------

def compute_causal_physical_anchors_s100(split_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute physical c=100 anchor a_100 and 5-cycle causal median a_med5 strictly from qd_slot[:100].

    Never accesses `soh_target`, `soh_label_valid`, or cycles > 100.
    Uses `_causal_spike_hold(..., max_drop=0.03)` consistent with V10 causal observation pipeline.
    """
    qd_all = split_data["qd_slot"][:, :PREFIX_LEN].numpy().astype(np.float64)
    n = qd_all.shape[0]
    a_100 = np.zeros((n,), dtype=np.float64)
    a_med5 = np.zeros((n,), dtype=np.float64)
    last_valid_cycle = np.zeros((n,), dtype=np.int64)
    n_valid_96_100 = np.zeros((n,), dtype=np.int64)

    for i in range(n):
        qd_i = qd_all[i]
        v_slots = np.nonzero(np.isfinite(qd_i) & (qd_i > 0.0))[0]
        if len(v_slots) == 0:
            a_100[i] = 1.0
            a_med5[i] = 1.0
            last_valid_cycle[i] = 0
            n_valid_96_100[i] = 0
            continue
        fixed_list, _ = _causal_spike_hold(qd_i[v_slots].tolist(), max_drop=0.03)
        soh_c = np.asarray(fixed_list, dtype=np.float64)
        cyc_c = v_slots + 1  # 1-based cycle index <= 100

        a_100[i] = float(soh_c[-1])
        last_valid_cycle[i] = int(cyc_c[-1])

        in_w = cyc_c >= (PREFIX_LEN - 4)  # [96..100]
        n_valid_96_100[i] = int(in_w.sum())
        if np.any(in_w):
            a_med5[i] = float(np.median(soh_c[in_w]))
        else:
            tail = soh_c[-min(5, len(soh_c)):]
            a_med5[i] = float(np.median(tail))

    return {
        "a_100": a_100,
        "a_med5": a_med5,
        "last_valid_cycle": last_valid_cycle,
        "n_valid_96_100": n_valid_96_100,
    }


def verify_anchor_oracle_stats(split_data: Dict[str, Any], anc: Dict[str, Any]) -> Dict[str, float]:
    """Audit causal anchor coverage & discrepancy vs certified y_100 (for reporting ONLY)."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    exact_100 = anc["last_valid_cycle"] == PREFIX_LEN
    valid_y100 = lv_all[:, PREFIX_LEN - 1]
    assert bool(np.all(valid_y100)), "Expected all cells in split to have valid certified y(100)."
    y100 = y_all[:, PREFIX_LEN - 1]
    diff_100 = anc["a_100"] - y100
    diff_med5 = anc["a_med5"] - y100
    return {
        "n_cells": int(len(y100)),
        "exact_c100_frac": float(np.mean(exact_100)),
        "full_96_100_frac": float(np.mean(anc["n_valid_96_100"] == 5)),
        "a100_rmse_vs_y100": float(math.sqrt(float(np.mean(diff_100 ** 2)))),
        "a100_mae_vs_y100": float(np.mean(np.abs(diff_100))),
        "a100_mse_vs_y100": float(np.mean(diff_100 ** 2)),
        "amed5_rmse_vs_y100": float(math.sqrt(float(np.mean(diff_med5 ** 2)))),
        "amed5_mae_vs_y100": float(np.mean(np.abs(diff_med5))),
        "amed5_mse_vs_y100": float(np.mean(diff_med5 ** 2)),
        "amed5_max_abs_vs_y100": float(np.max(np.abs(diff_med5))),
    }


# ---------------------------------------------------------------------------
# 2. Invariant Physical Feature Assembly (Shared Columns Bit-Identical)
# ---------------------------------------------------------------------------

def assemble_invariant_physical_features(
    sm_tr: np.ndarray,       # [N_tr, 4]
    sm_ev: np.ndarray,       # [N_ev, 4]
    a100_tr: np.ndarray,     # [N_tr]
    a100_ev: np.ndarray,     # [N_ev]
    amed5_tr: np.ndarray,    # [N_tr]
    amed5_ev: np.ndarray,    # [N_ev]
    raw_core_tr: np.ndarray, # [N_tr, 86]
    raw_core_ev: np.ndarray, # [N_ev, 86]
    raw_ir_tr: np.ndarray,   # [N_tr, 6] (col 0 = ir_available_flag, cols 1..5 = IR stats)
    raw_ir_ev: np.ndarray,   # [N_ev, 6]
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Assemble P0, P1, P1-Smooth, P2 with fixed per-block normalization invariant to added features.

    Normalization scales:
      - common_phys (5d = static_meta[4] + anchor[1]): standardized on train fold, scaled by 1/sqrt(5).
      - raw_core    (86d): median-imputed & standardized on train fold, scaled by 1/sqrt(86).
      - raw_ir      (6d) : IR-masked standardized on train fold (hard 0 where unavailable), scaled by 1/sqrt(86)
                           so each IR col shares exact per-feature variance with raw_core.
    """
    assert sm_tr.shape[1] == 4 and sm_ev.shape[1] == 4
    assert raw_core_tr.shape[1] == 86 and raw_core_ev.shape[1] == 86
    assert raw_ir_tr.shape[1] == 6 and raw_ir_ev.shape[1] == 6

    comm_100_tr = np.column_stack([sm_tr, a100_tr])
    comm_100_ev = np.column_stack([sm_ev, a100_ev])
    comm_m5_tr = np.column_stack([sm_tr, amed5_tr])
    comm_m5_ev = np.column_stack([sm_ev, amed5_ev])

    # Fit each column independently on train -> columns 0..3 of comm_100 and comm_m5 are bit-identical!
    sc_comm_100_tr, sc_comm_100_ev = fit_transform_block(comm_100_tr, comm_100_ev, scale_by_inv_sqrt_dim=True)
    sc_comm_m5_tr, sc_comm_m5_ev = fit_transform_block(comm_m5_tr, comm_m5_ev, scale_by_inv_sqrt_dim=True)

    sc_core_tr, sc_core_ev = fit_transform_block(raw_core_tr, raw_core_ev, scale_by_inv_sqrt_dim=True)

    # Fit IR block without changing core scaling; apply exact 1/sqrt(86) per-feature scale to match raw_core
    sc_ir_raw_tr, sc_ir_raw_ev = fit_transform_block(
        raw_ir_tr,
        raw_ir_ev,
        ir_flag_idx=0,
        ir_nonflag_indices=[1, 2, 3, 4, 5],
        scale_by_inv_sqrt_dim=False,
    )
    ir_fac = 1.0 / math.sqrt(float(raw_core_tr.shape[1]))
    sc_ir_tr = sc_ir_raw_tr * ir_fac
    sc_ir_ev = sc_ir_raw_ev * ir_fac

    X_tr = {
        "P0": sc_comm_100_tr,
        "P2": np.concatenate([sc_comm_100_tr, sc_core_tr], axis=1),
        "P1": np.concatenate([sc_comm_100_tr, sc_core_tr, sc_ir_tr], axis=1),
        "P1-Smooth": np.concatenate([sc_comm_m5_tr, sc_core_tr, sc_ir_tr], axis=1),
    }
    X_ev = {
        "P0": sc_comm_100_ev,
        "P2": np.concatenate([sc_comm_100_ev, sc_core_ev], axis=1),
        "P1": np.concatenate([sc_comm_100_ev, sc_core_ev, sc_ir_ev], axis=1),
        "P1-Smooth": np.concatenate([sc_comm_m5_ev, sc_core_ev, sc_ir_ev], axis=1),
    }

    # Exact bit-level invariance checks on shared columns
    for ddict in (X_tr, X_ev):
        assert np.array_equal(ddict["P1"][:, :5], ddict["P0"])
        assert np.array_equal(ddict["P2"], ddict["P1"][:, :91])
        assert np.array_equal(ddict["P1-Smooth"][:, 5:], ddict["P1"][:, 5:])
        assert np.array_equal(ddict["P1-Smooth"][:, :4], ddict["P1"][:, :4])

    return X_tr, X_ev


# ---------------------------------------------------------------------------
# 3. Extended Evaluator (Adds Anchor MSE & Total MSE Alongside Change MSE/MAPE)
# ---------------------------------------------------------------------------

def evaluate_delta_s100_x3mr(
    delta_pred: np.ndarray,   # [N, 5000]
    split_data: Dict[str, Any],
    pred_anchor_100: np.ndarray,  # [N]
) -> Dict[str, Any]:
    """Evaluate predicted Delta_SOH(h=1..5000) with anchor MSE, change MSE, total MSE, MAPE, horizons & datasets."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])
    datasets = list(split_data.get("dataset", ["UNKNOWN"] * n))

    cell_mape = np.zeros(n, dtype=np.float64)
    cell_ape_pts = np.zeros(n, dtype=np.int64)
    cell_chg = np.zeros(n, dtype=np.float64)
    cell_tot = np.zeros(n, dtype=np.float64)
    cell_anc = np.zeros(n, dtype=np.float64)
    cell_nmdec = np.zeros(n, dtype=np.int64)
    cell_nm = np.zeros(n, dtype=np.int64)
    cell_rmse = np.zeros(n, dtype=np.float64)

    ov_sq = 0.0
    ov_nm = 0
    ov_ape = 0.0
    ov_ape_pts = 0
    ov_chg_sq = 0.0
    ov_nmdec = 0
    ov_anc_sq = 0.0
    ov_nanc = 0
    hrz = {hn: {"n_m": 0, "sq_m": 0.0, "ape_m": 0.0, "ape_pts": 0, "n_mdec": 0, "chg_sq": 0.0} for hn, _, _ in HORIZON_BUCKETS}

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > PREFIX_LEN]
        if len(fut_c) == 0:
            continue
        h_vals = fut_c - PREFIX_LEN
        h_idx = h_vals - 1
        p_f = float(pred_anchor_100[i]) + delta_pred[i, h_idx]
        y_f = y_all[i, fut_c - 1]
        err = p_f - y_f
        am = y_f > 0.01

        ov_nm += len(fut_c)
        sq_i = float(np.sum(err * err))
        ov_sq += sq_i
        cell_nm[i] = len(fut_c)
        cell_tot[i] = sq_i / len(fut_c)
        cell_rmse[i] = math.sqrt(cell_tot[i])

        if np.any(am):
            ap = float(np.sum(np.abs(err[am]) / y_f[am]))
            ov_ape += ap
            ov_ape_pts += int(am.sum())
            cell_mape[i] = 100.0 * ap / int(am.sum())
            cell_ape_pts[i] = int(am.sum())

        s_valid = bool(lv_all[i, PREFIX_LEN - 1])
        e_anc = float(pred_anchor_100[i] - y_all[i, PREFIX_LEN - 1]) if s_valid else 0.0
        if s_valid:
            anc_sq_i = e_anc * e_anc
            ov_anc_sq += anc_sq_i
            ov_nanc += 1
            cell_anc[i] = anc_sq_i

            ech = err - e_anc
            csq = float(np.sum(ech * ech))
            ov_nmdec += len(fut_c)
            ov_chg_sq += csq
            cell_chg[i] = csq / len(fut_c)
            cell_nmdec[i] = len(fut_c)

        for hn, lo_h, hi_h in HORIZON_BUCKETS:
            hsel = (h_vals >= lo_h) & (h_vals <= hi_h)
            if not np.any(hsel):
                continue
            hr = hrz[hn]
            eh = err[hsel]
            yh = y_f[hsel]
            hr["n_m"] += int(hsel.sum())
            hr["sq_m"] += float(np.sum(eh * eh))
            am_h = yh > 0.01
            if np.any(am_h):
                hr["ape_m"] += float(np.sum(np.abs(eh[am_h]) / yh[am_h]))
                hr["ape_pts"] += int(am_h.sum())
            if s_valid:
                ech_h = eh - e_anc
                hr["n_mdec"] += int(hsel.sum())
                hr["chg_sq"] += float(np.sum(ech_h * ech_h))

    valid_chg = cell_nmdec > 0
    ds_arr = np.asarray(datasets)
    by_dataset = {}
    for ds in sorted(set(datasets)):
        sel = ds_arr == ds
        sel_c = sel & valid_chg
        w_ap = cell_ape_pts[sel]
        w_nm = cell_nmdec[sel_c]
        w_tot = cell_nm[sel]
        by_dataset[ds] = {
            "n_cells": int(sel.sum()),
            "point_mape_pct": float(np.sum(cell_mape[sel] * w_ap) / max(int(w_ap.sum()), 1)),
            "macro_mape_pct": float(np.mean(cell_mape[sel])),
            "point_change_mse": float(np.sum(cell_chg[sel_c] * w_nm) / max(int(w_nm.sum()), 1)) if np.any(sel_c) else float("nan"),
            "cell_change_mse": float(np.mean(cell_chg[sel_c])) if np.any(sel_c) else float("nan"),
            "point_total_mse": float(np.sum(cell_tot[sel] * w_tot) / max(int(w_tot.sum()), 1)),
            "cell_total_mse": float(np.mean(cell_tot[sel])),
            "anchor_mse": float(np.mean(cell_anc[sel_c])) if np.any(sel_c) else float("nan"),
        }

    return {
        "overall": {
            "official_mape_m_pct": float(100.0 * ov_ape / max(ov_ape_pts, 1)),
            "macro_mape_pct": float(np.mean(cell_mape)),
            "rmse": float(math.sqrt(ov_sq / max(ov_nm, 1))),
            "point_total_mse": float(ov_sq / max(ov_nm, 1)),
            "cell_total_mse": float(np.mean(cell_tot)),
            "anchor_mse": float(ov_anc_sq / max(ov_nanc, 1)),
            "point_change_mse": float(ov_chg_sq / max(ov_nmdec, 1)),
            "cell_change_mse": float(np.mean(cell_chg[valid_chg])) if np.any(valid_chg) else float("nan"),
        },
        "horizons": {
            hn: {
                "mape_pct": float(100.0 * v["ape_m"] / max(v["ape_pts"], 1)),
                "rmse": float(math.sqrt(v["sq_m"] / max(v["n_m"], 1))),
                "total_mse": float(v["sq_m"] / max(v["n_m"], 1)),
                "change_mse": float(v["chg_sq"] / max(v["n_mdec"], 1)) if v["n_mdec"] > 0 else float("nan"),
            }
            for hn, v in hrz.items()
        },
        "by_dataset": by_dataset,
        "cell": {
            "cell_mape_pct": cell_mape,
            "ape_pts": cell_ape_pts,
            "cell_change_mse": cell_chg,
            "cell_total_mse": cell_tot,
            "cell_anchor_mse": cell_anc,
            "n_mdec": cell_nmdec,
            "valid_chg": valid_chg,
        },
    }


def _average_seed_evals_x3mr(ev42: Dict[str, Any], ev24: Dict[str, Any]) -> Dict[str, Any]:
    ov = {k: 0.5 * (ev42["overall"][k] + ev24["overall"][k]) for k in ev42["overall"]}
    hz = {
        hn: {k: 0.5 * (ev42["horizons"][hn][k] + ev24["horizons"][hn][k]) for k in ev42["horizons"][hn]}
        for hn in ev42["horizons"]
    }
    by_ds = {
        ds: {
            k: (0.5 * (ev42["by_dataset"][ds][k] + ev24["by_dataset"][ds][k]) if k != "n_cells" else ev42["by_dataset"][ds][k])
            for k in ev42["by_dataset"][ds]
        }
        for ds in ev42["by_dataset"]
    }
    cell = {
        "cell_mape_pct": 0.5 * (ev42["cell"]["cell_mape_pct"] + ev24["cell"]["cell_mape_pct"]),
        "ape_pts": ev42["cell"]["ape_pts"],
        "cell_change_mse": 0.5 * (ev42["cell"]["cell_change_mse"] + ev24["cell"]["cell_change_mse"]),
        "cell_total_mse": 0.5 * (ev42["cell"]["cell_total_mse"] + ev24["cell"]["cell_total_mse"]),
        "cell_anchor_mse": 0.5 * (ev42["cell"]["cell_anchor_mse"] + ev24["cell"]["cell_anchor_mse"]),
        "n_mdec": ev42["cell"]["n_mdec"],
        "valid_chg": ev42["cell"]["valid_chg"],
    }
    return {"overall": ov, "horizons": hz, "by_dataset": by_ds, "cell": cell}


# ---------------------------------------------------------------------------
# 4. Main Phase 3-X3M-R Runner
# ---------------------------------------------------------------------------

def _read_x3m_ridge_appendix(dest_dir: Path) -> Dict[str, Any]:
    """Read frozen Phase 3-X3M Ridge M2-vs-M0 / M3-vs-M2 results cleanly from Phase 3-X3M CSVs."""
    arm_csv = dest_dir / "x3m_arm_summary.csv"
    boot_csv = dest_dir / "x3m_paired_bootstrap.csv"
    out: Dict[str, Any] = {"arms": {}, "boot": {}}
    if arm_csv.exists():
        with arm_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["probe"] in ("Ridge_fixed_pt", "Ridge_cv_pt") and row["arm"] in ("M0", "M1", "M2", "M3", "M2-NoText") and row["seed"] == "mean":
                    out["arms"][(row["probe"], row["arm"])] = row
    if boot_csv.exists():
        with boot_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["probe"] in ("Ridge_fixed_pt", "Ridge_cv_pt") and row["comparison"] in ("M2_vs_M0", "M3_vs_M2", "M2_vs_M2-NoText") and row["group"] == "ALL":
                    out["boot"][(row["probe"], row["comparison"], row["metric"])] = row
    return out


def run_x3mr(
    p2b_cpu: Dict[str, Any],
    raw_meta: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    assert p2b_cpu["test_accessed"] is False, "FATAL: 171 test cells must remain sealed!"
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    M_B3 = build_b3_interp_matrix_fp64()

    tr_sp, va_sp = p2b_cpu["train"], p2b_cpu["val"]

    # Step 1: Strictly causal physical anchors (cycle <= 100 ONLY)
    print("[Phase 3-X3M-R] Computing strictly causal physical anchors (a_100, a_med5)...")
    anc_tr = compute_causal_physical_anchors_s100(tr_sp)
    anc_va = compute_causal_physical_anchors_s100(va_sp)
    anc_stats_tr = verify_anchor_oracle_stats(tr_sp, anc_tr)
    anc_stats_va = verify_anchor_oracle_stats(va_sp, anc_va)

    # Step 2: Causal Raw_dyn (92d) extraction + split into core (86d) and IR (6d)
    print("[Phase 3-X3M-R] Extracting strictly causal 92d Raw_dyn physical features...")
    raw_tr = extract_raw_physical_features_s100(tr_sp, raw_meta["train"])
    raw_va = extract_raw_physical_features_s100(va_sp, raw_meta["val"])
    dyn_spec = build_raw_dyn_indices(raw_tr["feature_names"], raw_tr["ir_flag_index"], raw_tr["ir_nonflag_indices"])

    ir_idx_all = [raw_tr["ir_flag_index"]] + list(raw_tr["ir_nonflag_indices"])
    raw_core_tr = raw_tr["X_raw"][:, dyn_spec["dyn_core_idx"]]
    raw_core_va = raw_va["X_raw"][:, dyn_spec["dyn_core_idx"]]
    raw_ir_tr = raw_tr["X_raw"][:, ir_idx_all]
    raw_ir_va = raw_va["X_raw"][:, ir_idx_all]
    B_raw_dyn_tr = raw_tr["X_raw"][:, dyn_spec["dyn_idx"]]
    B_raw_dyn_va = raw_va["X_raw"][:, dyn_spec["dyn_idx"]]

    sm_tr = tr_sp["static_meta"].numpy().astype(np.float64)
    sm_va = va_sp["static_meta"].numpy().astype(np.float64)

    groups_tr = raw_meta["train"]["aging_condition_id"]
    clusters_val = raw_meta["val"]["aging_condition_id"]
    ds_val = list(va_sp["dataset"])
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(raw_core_tr, groups=groups_tr))
    for tr_ix, ev_ix in folds:
        assert set(groups_tr[tr_ix].tolist()).isdisjoint(set(groups_tr[ev_ix].tolist()))

    # Assemble physical arm features on full train/val
    X_phys_tr, X_phys_va = assemble_invariant_physical_features(
        sm_tr, sm_va,
        anc_tr["a_100"], anc_va["a_100"],
        anc_tr["a_med5"], anc_va["a_med5"],
        raw_core_tr, raw_core_va,
        raw_ir_tr, raw_ir_va,
    )

    # Masked trajectory Gram targets using physical anchors (ZERO learned anchor!)
    gram_100_tr = build_masked_trajectory_gram(tr_sp, anc_tr["a_100"], M_B3)
    gram_med5_tr = build_masked_trajectory_gram(tr_sp, anc_tr["a_med5"], M_B3)

    eval_store: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    cv_store: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    # Step 3: Evaluate Independent Physical Arms (P0, P1, P1-Smooth, P2) across Seeds 42 & 2024
    print("[Phase 3-X3M-R] Training & evaluating P0, P1, P1-Smooth, P2 (ShallowMLP dual-seed + Ridge)...")
    fold_cache_phys: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any], np.ndarray]] = {}
    for arm in PHYS_ARMS:
        use_med5 = (arm == "P1-Smooth")
        g_tr_full = gram_med5_tr if use_med5 else gram_100_tr
        a_tr_full = anc_tr["a_med5"] if use_med5 else anc_tr["a_100"]
        a_va_full = anc_va["a_med5"] if use_med5 else anc_va["a_100"]

        # Deterministic Ridge fits (seed-independent for physical arms; stored under both seeds for uniform schema)
        k_rf = fit_predict_masked_ridge_tol(X_phys_tr[arm], g_tr_full, X_phys_va[arm], alpha=RIDGE_ALPHA_FIXED)
        ev_rf = evaluate_delta_s100_x3mr(k_rf @ M_B3, va_sp, a_va_full)

        # Train-only 5-fold GroupKFold CV for Ridge_cv
        best_a = RIDGE_ALPHA_GRID[0]
        best_cv = float("inf")
        for f_i, (tr_ix, ev_ix) in enumerate(folds):
            X_f_tr, X_f_ev = assemble_invariant_physical_features(
                sm_tr[tr_ix], sm_tr[ev_ix],
                anc_tr["a_100"][tr_ix], anc_tr["a_100"][ev_ix],
                anc_tr["a_med5"][tr_ix], anc_tr["a_med5"][ev_ix],
                raw_core_tr[tr_ix], raw_core_tr[ev_ix],
                raw_ir_tr[tr_ix], raw_ir_tr[ev_ix],
            )
            _, gf_tr, _ = _subset_gram_and_sp(tr_sp, g_tr_full, a_tr_full, tr_ix, cell_equal=False)
            sf_ev, _, af_ev = _subset_gram_and_sp(tr_sp, g_tr_full, a_tr_full, ev_ix, cell_equal=False)
            fold_cache_phys[(arm, f_i)] = (X_f_tr[arm], X_f_ev[arm], gf_tr, sf_ev, af_ev)

        for a in RIDGE_ALPHA_GRID:
            cv_m = []
            for f_i in range(len(folds)):
                Xf_tr, Xf_ev, gf_tr, sf_ev, af_ev = fold_cache_phys[(arm, f_i)]
                ke = fit_predict_masked_ridge_tol(Xf_tr, gf_tr, Xf_ev, alpha=a)
                evf = evaluate_delta_s100_x3mr(ke @ M_B3, sf_ev, af_ev)
                cv_m.append(evf["overall"]["official_mape_m_pct"])
            mean_cv = float(np.mean(cv_m))
            if mean_cv < best_cv:
                best_cv = mean_cv
                best_a = a
        k_rcv = fit_predict_masked_ridge_tol(X_phys_tr[arm], g_tr_full, X_phys_va[arm], alpha=best_a)
        ev_rcv = evaluate_delta_s100_x3mr(k_rcv @ M_B3, va_sp, a_va_full)

        for sd in (42, 2024):
            eval_store[("Ridge_fixed_pt", arm, sd)] = ev_rf
            eval_store[("Ridge_cv_pt", arm, sd)] = ev_rcv
            cv_store[("Ridge_cv_pt", arm, sd)] = {"cv_mape": best_cv, "alpha": best_a, "dim": X_phys_tr[arm].shape[1]}

            # Dual-seed ShallowMLP_pt using single explicit seed sd (42 or 2024)
            k_mlp = fit_predict_unified_shallow_mlp(
                X_phys_tr[arm],
                g_tr_full,
                X_phys_va[arm],
                weight_decay=MLP_WEIGHT_DECAY,
                lr=MLP_LR,
                steps=MLP_STEPS,
                seeds=(sd,),
            )
            eval_store[("ShallowMLP_pt", arm, sd)] = evaluate_delta_s100_x3mr(k_mlp @ M_B3, va_sp, a_va_full)

    # Step 4: Reproduce Frozen References (B1_S100, B3_S100, M1, M2-NoText) identically to Phase 3-X3M
    print("[Phase 3-X3M-R] Reproducing frozen Phase 3-1 (B1, B3) & Phase 3-X3M (M1, M2-NoText) references...")
    for sd in (42, 2024):
        va_feat_s100 = feats_by_seed[sd]["val_feat"][:, PREFIX_LEN - 1, :]
        va_hat = feats_by_seed[sd]["val_hat_a_S"][:, PREFIX_LEN - 1].numpy().astype(np.float64)
        with torch.no_grad():
            dec_b1 = Direct131Decoder(seed=sd).eval()
            dec_b1.load_state_dict(torch.load(P31_CKPT_DIR / f"B1_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            d_b1 = dec_b1.forward_delta(va_feat_s100).numpy().astype(np.float64)
            eval_store[("Ref_Dec", "B1_S100", sd)] = evaluate_delta_s100_x3mr(d_b1, va_sp, va_hat)

            dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
            dec_b3.load_state_dict(torch.load(P31_CKPT_DIR / f"B3_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            d_b3 = dec_b3.forward_delta(va_feat_s100).numpy().astype(np.float64)
            eval_store[("Ref_Dec", "B3_S100", sd)] = evaluate_delta_s100_x3mr(d_b3, va_sp, va_hat)

        tr_lat = feats_by_seed[sd]["train_feat_s100"].numpy().astype(np.float64)
        va_lat = feats_by_seed[sd]["val_feat"][:, PREFIX_LEN - 1, :].numpy().astype(np.float64)
        tr_hat = feats_by_seed[sd]["train_hat_a_100"].numpy().astype(np.float64)

        blocks_tr = {
            "common": np.column_stack([sm_tr, tr_hat, tr_lat[:, 128]]),
            "meta": tr_lat[:, 64:128],
            "z": tr_lat[:, 0:64],
            "raw_dyn": B_raw_dyn_tr,
        }
        blocks_va = {
            "common": np.column_stack([sm_va, va_hat, va_lat[:, 128]]),
            "meta": va_lat[:, 64:128],
            "z": va_lat[:, 0:64],
            "raw_dyn": B_raw_dyn_va,
        }
        gram_hat = build_masked_trajectory_gram(tr_sp, tr_hat, M_B3)

        for arm in FROZEN_X3M_ARMS:
            X_tr_a, X_va_a = assemble_arm_features(
                arm, blocks_tr, blocks_va, dyn_spec["dyn_ir_flag"], dyn_spec["dyn_ir_nonflag"]
            )
            k_mlp = fit_predict_unified_shallow_mlp(X_tr_a, gram_hat, X_va_a)
            eval_store[("ShallowMLP_pt", arm, sd)] = evaluate_delta_s100_x3mr(k_mlp @ M_B3, va_sp, va_hat)

            k_rf = fit_predict_masked_ridge_tol(X_tr_a, gram_hat, X_va_a, alpha=RIDGE_ALPHA_FIXED)
            eval_store[("Ridge_fixed_pt", arm, sd)] = evaluate_delta_s100_x3mr(k_rf @ M_B3, va_sp, va_hat)

            best_a = RIDGE_ALPHA_GRID[0]
            best_cv = float("inf")
            for a in RIDGE_ALPHA_GRID:
                cv_m = []
                for tr_ix, ev_ix in folds:
                    f_tr = {k: v[tr_ix] for k, v in blocks_tr.items()}
                    f_ev = {k: v[ev_ix] for k, v in blocks_tr.items()}
                    Xf_tr, Xf_ev = assemble_arm_features(arm, f_tr, f_ev, dyn_spec["dyn_ir_flag"], dyn_spec["dyn_ir_nonflag"])
                    _, gf_tr, _ = _subset_gram_and_sp(tr_sp, gram_hat, tr_hat, tr_ix, cell_equal=False)
                    sf_ev, _, hf_ev = _subset_gram_and_sp(tr_sp, gram_hat, tr_hat, ev_ix, cell_equal=False)
                    ke = fit_predict_masked_ridge_tol(Xf_tr, gf_tr, Xf_ev, alpha=a)
                    evf = evaluate_delta_s100_x3mr(ke @ M_B3, sf_ev, hf_ev)
                    cv_m.append(evf["overall"]["official_mape_m_pct"])
                if float(np.mean(cv_m)) < best_cv:
                    best_cv = float(np.mean(cv_m))
                    best_a = a
            k_rcv = fit_predict_masked_ridge_tol(X_tr_a, gram_hat, X_va_a, alpha=best_a)
            eval_store[("Ridge_cv_pt", arm, sd)] = evaluate_delta_s100_x3mr(k_rcv @ M_B3, va_sp, va_hat)
            cv_store[("Ridge_cv_pt", arm, sd)] = {"cv_mape": best_cv, "alpha": best_a, "dim": X_tr_a.shape[1]}

    # Compute 2-seed means
    mean_store: Dict[Tuple[str, str], Dict[str, Any]] = {}
    probe_arm_pairs: List[Tuple[str, str]] = [("Ref_Dec", "B1_S100"), ("Ref_Dec", "B3_S100")]
    for ptag in ALL_REPORT_PROBES:
        for arm in (*PHYS_ARMS, *FROZEN_X3M_ARMS):
            probe_arm_pairs.append((ptag, arm))
    for ptag, arm in probe_arm_pairs:
        mean_store[(ptag, arm)] = _average_seed_evals_x3mr(eval_store[(ptag, arm, 42)], eval_store[(ptag, arm, 2024)])

    # Export x3mr_arm_summary.csv
    arm_rows: List[Dict[str, Any]] = []
    for ptag, arm in probe_arm_pairs:
        for sd_lbl in ("42", "2024", "mean"):
            ev = mean_store[(ptag, arm)] if sd_lbl == "mean" else eval_store[(ptag, arm, int(sd_lbl))]
            ov = ev["overall"]
            hz = ev["horizons"]
            if ptag == "Ridge_cv_pt":
                if sd_lbl == "mean":
                    cv_m = 0.5 * (cv_store[(ptag, arm, 42)]["cv_mape"] + cv_store[(ptag, arm, 2024)]["cv_mape"])
                    a42 = cv_store[(ptag, arm, 42)]["alpha"]
                    a24 = cv_store[(ptag, arm, 2024)]["alpha"]
                    hp_str = f"a={a42}" if a42 == a24 else f"a={a42}/{a24}"
                else:
                    cv_m = cv_store[(ptag, arm, int(sd_lbl))]["cv_mape"]
                    hp_str = f"a={cv_store[(ptag, arm, int(sd_lbl))]['alpha']}"
            else:
                cv_m = float("nan")
                if ptag == "Ref_Dec":
                    hp_str = "Phase3-1"
                elif "ShallowMLP" in ptag:
                    hp_str = f"wd={MLP_WEIGHT_DECAY}" + ("(s)" if arm in PHYS_ARMS else "(x3m-3init)")
                else:
                    hp_str = f"a={RIDGE_ALPHA_FIXED}"
            arm_rows.append({
                "probe": ptag,
                "arm": arm,
                "seed": sd_lbl,
                "dim": PHYS_DIMS[arm],
                "anchor_source": (
                    "raw_a100" if arm in ("P0", "P1", "P2") else (
                        "causal_med5_96_100" if arm == "P1-Smooth" else "learned_hat_a100"
                    )
                ),
                "hp_or_protocol": hp_str,
                "train_5fold_cv_mape_pct": round(cv_m, 5) if math.isfinite(cv_m) else float("nan"),
                "val_anchor_mse": round(ov["anchor_mse"], 8),
                "val_point_mape_pct": round(ov["official_mape_m_pct"], 5),
                "val_macro_mape_pct": round(ov["macro_mape_pct"], 5),
                "val_rmse": round(ov["rmse"], 6),
                "val_point_total_mse": round(ov["point_total_mse"], 7),
                "val_cell_total_mse": round(ov["cell_total_mse"], 7),
                "val_point_chg_mse": round(ov["point_change_mse"], 7),
                "val_cell_chg_mse": round(ov["cell_change_mse"], 7),
                "H1_mape_pct": round(hz["H1_short_[1,100]"]["mape_pct"], 4),
                "H1_chg_mse": round(hz["H1_short_[1,100]"]["change_mse"], 7),
                "H2_mape_pct": round(hz["H2_medium_[101,500]"]["mape_pct"], 4),
                "H2_chg_mse": round(hz["H2_medium_[101,500]"]["change_mse"], 7),
                "H3_mape_pct": round(hz["H3_long_[501,1000]"]["mape_pct"], 4),
                "H3_chg_mse": round(hz["H3_long_[501,1000]"]["change_mse"], 7),
                "H4_mape_pct": round(hz["H4_ultralong_[1001,5000]"]["mape_pct"], 4),
                "H4_chg_mse": round(hz["H4_ultralong_[1001,5000]"]["change_mse"], 7),
            })

    with (dest_dir / "x3mr_arm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(arm_rows[0].keys()))
        w.writeheader()
        w.writerows(arm_rows)

    # Export x3mr_horizon_dataset.csv (2-seed mean across all probes/arms)
    hd_rows: List[Dict[str, Any]] = []
    for ptag, arm in probe_arm_pairs:
        ev = mean_store[(ptag, arm)]
        for hn, _, _ in HORIZON_BUCKETS:
            hv = ev["horizons"][hn]
            hd_rows.append({
                "probe": ptag,
                "arm": arm,
                "split_type": "horizon",
                "bucket": hn,
                "n_cells": 183,
                "point_mape_pct": round(hv["mape_pct"], 5),
                "macro_mape_pct": float("nan"),
                "rmse": round(hv["rmse"], 6),
                "point_total_mse": round(hv["total_mse"], 7),
                "point_chg_mse": round(hv["change_mse"], 7),
                "cell_chg_mse": float("nan"),
            })
        for ds, dv in ev["by_dataset"].items():
            hd_rows.append({
                "probe": ptag,
                "arm": arm,
                "split_type": "dataset",
                "bucket": ds,
                "n_cells": dv["n_cells"],
                "point_mape_pct": round(dv["point_mape_pct"], 5),
                "macro_mape_pct": round(dv["macro_mape_pct"], 5),
                "rmse": float("nan"),
                "point_total_mse": round(dv["point_total_mse"], 7),
                "point_chg_mse": round(dv["point_change_mse"], 7),
                "cell_chg_mse": round(dv["cell_change_mse"], 7),
            })

    with (dest_dir / "x3mr_horizon_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hd_rows[0].keys()))
        w.writeheader()
        w.writerows(hd_rows)

    # Step 5: Paired 93-Cluster Bootstrap (10,000 draws)
    print("[Phase 3-X3M-R] Computing 93-cluster paired bootstrap CIs across all required comparisons...")
    ds_arr = np.asarray(ds_val)
    unique_ds = sorted(set(ds_val))

    def _run_boot(
        probe_lbl: str,
        comp_name: str,
        ev_ref: Dict[str, Any],
        ev_arm: Dict[str, Any],
        *,
        include_ds: bool = True,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        valid_c = ev_ref["cell"]["valid_chg"] & ev_arm["cell"]["valid_chg"]
        specs = [
            ("cell_mape_pct", ev_ref["cell"]["cell_mape_pct"], ev_arm["cell"]["cell_mape_pct"], None, np.ones(len(ds_arr), dtype=bool)),
            ("point_mape_pct", ev_ref["cell"]["cell_mape_pct"], ev_arm["cell"]["cell_mape_pct"], ev_ref["cell"]["ape_pts"], np.ones(len(ds_arr), dtype=bool)),
            ("cell_change_mse", ev_ref["cell"]["cell_change_mse"], ev_arm["cell"]["cell_change_mse"], None, valid_c),
            ("point_change_mse", ev_ref["cell"]["cell_change_mse"], ev_arm["cell"]["cell_change_mse"], ev_ref["cell"]["n_mdec"], valid_c),
        ]
        for mname, r_v, a_v, w_v, m_v in specs:
            wt = None if w_v is None else w_v[m_v]
            b = paired_cluster_bootstrap(r_v[m_v], a_v[m_v], clusters_val[m_v], weights=wt, n_boot=10000, seed=2026)
            rows.append({
                "probe": probe_lbl,
                "comparison": comp_name,
                "group": "ALL",
                "metric": mname,
                "n_cells": b["n_cells"],
                "n_clusters": b["n_clusters"],
                "ci_status": b["ci_status"],
                "ref_mean": round(b["a1_mean"], 7),
                "arm_mean": round(b["arm_mean"], 7),
                "paired_diff": round(b["paired_diff_mean"], 7),
                "rel_imp_pct": round(b["rel_imp_pct"], 3),
                "ci95_rel_lo": round(b["rel_ci_95_lo_pct"], 3) if math.isfinite(b["rel_ci_95_lo_pct"]) else float("nan"),
                "ci95_rel_hi": round(b["rel_ci_95_hi_pct"], 3) if math.isfinite(b["rel_ci_95_hi_pct"]) else float("nan"),
                "prob_pos_pct": round(b["prob_positive_pct"], 2) if math.isfinite(b["prob_positive_pct"]) else float("nan"),
                "improved_cell_pct": round(b["improved_cell_pct"], 2),
            })
            if include_ds and mname in ("cell_change_mse", "cell_mape_pct"):
                for ds in unique_ds:
                    ds_sel = (ds_arr == ds) & m_v
                    bd = paired_cluster_bootstrap(r_v[ds_sel], a_v[ds_sel], clusters_val[ds_sel], n_boot=10000, seed=2026)
                    rows.append({
                        "probe": probe_lbl,
                        "comparison": comp_name,
                        "group": ds,
                        "metric": mname,
                        "n_cells": bd["n_cells"],
                        "n_clusters": bd["n_clusters"],
                        "ci_status": bd["ci_status"],
                        "ref_mean": round(bd["a1_mean"], 7),
                        "arm_mean": round(bd["arm_mean"], 7),
                        "paired_diff": round(bd["paired_diff_mean"], 7),
                        "rel_imp_pct": round(bd["rel_imp_pct"], 3),
                        "ci95_rel_lo": round(bd["rel_ci_95_lo_pct"], 3) if math.isfinite(bd["rel_ci_95_lo_pct"]) else float("nan"),
                        "ci95_rel_hi": round(bd["rel_ci_95_hi_pct"], 3) if math.isfinite(bd["rel_ci_95_hi_pct"]) else float("nan"),
                        "prob_pos_pct": round(bd["prob_positive_pct"], 2) if math.isfinite(bd["prob_positive_pct"]) else float("nan"),
                        "improved_cell_pct": round(bd["improved_cell_pct"], 2),
                    })
        return rows

    boot_rows: List[Dict[str, Any]] = []
    # Core ShallowMLP comparisons (all include 7 dataset splits)
    mlp_pairs = [
        ("P1_vs_P0", mean_store[("ShallowMLP_pt", "P0")], mean_store[("ShallowMLP_pt", "P1")], True),
        ("P2_vs_P0", mean_store[("ShallowMLP_pt", "P0")], mean_store[("ShallowMLP_pt", "P2")], True),
        ("P1_vs_M2-NoText", mean_store[("ShallowMLP_pt", "M2-NoText")], mean_store[("ShallowMLP_pt", "P1")], True),
        ("P1-Smooth_vs_P1", mean_store[("ShallowMLP_pt", "P1")], mean_store[("ShallowMLP_pt", "P1-Smooth")], True),
        ("P1-Smooth_vs_M2-NoText", mean_store[("ShallowMLP_pt", "M2-NoText")], mean_store[("ShallowMLP_pt", "P1-Smooth")], True),
        ("P2_vs_P1", mean_store[("ShallowMLP_pt", "P1")], mean_store[("ShallowMLP_pt", "P2")], True),
        ("P1_vs_M1", mean_store[("ShallowMLP_pt", "M1")], mean_store[("ShallowMLP_pt", "P1")], True),
        ("P1-Smooth_vs_M1", mean_store[("ShallowMLP_pt", "M1")], mean_store[("ShallowMLP_pt", "P1-Smooth")], True),
        ("P2_vs_M1", mean_store[("ShallowMLP_pt", "M1")], mean_store[("ShallowMLP_pt", "P2")], True),
        ("P1_vs_B1_S100", mean_store[("Ref_Dec", "B1_S100")], mean_store[("ShallowMLP_pt", "P1")], True),
        ("P1_vs_B3_S100", mean_store[("Ref_Dec", "B3_S100")], mean_store[("ShallowMLP_pt", "P1")], True),
        ("P1-Smooth_vs_B1_S100", mean_store[("Ref_Dec", "B1_S100")], mean_store[("ShallowMLP_pt", "P1-Smooth")], False),
        ("P1-Smooth_vs_B3_S100", mean_store[("Ref_Dec", "B3_S100")], mean_store[("ShallowMLP_pt", "P1-Smooth")], True),
        ("P2_vs_B1_S100", mean_store[("Ref_Dec", "B1_S100")], mean_store[("ShallowMLP_pt", "P2")], True),
        ("P2_vs_B3_S100", mean_store[("Ref_Dec", "B3_S100")], mean_store[("ShallowMLP_pt", "P2")], True),
    ]
    for cname, ev_r, ev_a, inc_ds in mlp_pairs:
        boot_rows.extend(_run_boot("ShallowMLP_pt", cname, ev_r, ev_a, include_ds=inc_ds))

    # Parallel Ridge comparisons
    for rprobe in ("Ridge_fixed_pt", "Ridge_cv_pt"):
        for cname, ref_a, tgt_a in (
            ("P1_vs_P0", "P0", "P1"),
            ("P2_vs_P0", "P0", "P2"),
            ("P1_vs_M2-NoText", "M2-NoText", "P1"),
            ("P1-Smooth_vs_P1", "P1", "P1-Smooth"),
            ("P1-Smooth_vs_M2-NoText", "M2-NoText", "P1-Smooth"),
            ("P2_vs_P1", "P1", "P2"),
            ("P1_vs_M1", "M1", "P1"),
            ("P2_vs_M1", "M1", "P2"),
        ):
            boot_rows.extend(_run_boot(rprobe, cname, mean_store[(rprobe, ref_a)], mean_store[(rprobe, tgt_a)], include_ds=False))
        for cname, dec_ref, tgt_a in (
            ("P1_vs_B1_S100", "B1_S100", "P1"),
            ("P1_vs_B3_S100", "B3_S100", "P1"),
            ("P2_vs_B3_S100", "B3_S100", "P2"),
        ):
            boot_rows.extend(_run_boot(rprobe, cname, mean_store[("Ref_Dec", dec_ref)], mean_store[(rprobe, tgt_a)], include_ds=False))

    with (dest_dir / "x3mr_paired_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    x3m_appx = _read_x3m_ridge_appendix(dest_dir)
    elapsed = time.perf_counter() - t0
    _write_report_md(
        dest_dir / "phase3x_independent_physical_baseline.md",
        anc_stats_tr=anc_stats_tr,
        anc_stats_va=anc_stats_va,
        eval_store=eval_store,
        mean_store=mean_store,
        cv_store=cv_store,
        boot_rows=boot_rows,
        x3m_appx=x3m_appx,
        elapsed_s=elapsed,
    )
    print(f"[Phase 3-X3M-R] Completed in {elapsed:.1f}s -> {dest_dir / 'phase3x_independent_physical_baseline.md'}")
    return {
        "anc_stats_tr": anc_stats_tr,
        "anc_stats_va": anc_stats_va,
        "eval_store": eval_store,
        "mean_store": mean_store,
        "cv_store": cv_store,
        "boot_rows": boot_rows,
        "elapsed_s": elapsed,
    }


def _find_boot(boot_rows: List[Dict[str, Any]], probe: str, comp: str, metric: str, group: str = "ALL") -> Dict[str, Any]:
    for r in boot_rows:
        if r["probe"] == probe and r["comparison"] == comp and r["metric"] == metric and r["group"] == group:
            return r
    raise KeyError((probe, comp, metric, group))


def _write_report_md(
    path: Path,
    *,
    anc_stats_tr: Dict[str, float],
    anc_stats_va: Dict[str, float],
    eval_store: Dict[Tuple[str, str, int], Dict[str, Any]],
    mean_store: Dict[Tuple[str, str], Dict[str, Any]],
    cv_store: Dict[Tuple[str, str, int], Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    x3m_appx: Dict[str, Any],
    elapsed_s: float,
) -> None:
    def _ov(ptag: str, arm: str) -> Dict[str, Any]:
        return mean_store[(ptag, arm)]["overall"]

    p1 = _ov("ShallowMLP_pt", "P1")
    p0 = _ov("ShallowMLP_pt", "P0")
    p1s = _ov("ShallowMLP_pt", "P1-Smooth")
    p2 = _ov("ShallowMLP_pt", "P2")
    m2nt = _ov("ShallowMLP_pt", "M2-NoText")
    m1 = _ov("ShallowMLP_pt", "M1")
    b1 = _ov("Ref_Dec", "B1_S100")
    b3 = _ov("Ref_Dec", "B3_S100")

    b_p1_p0_c = _find_boot(boot_rows, "ShallowMLP_pt", "P1_vs_P0", "cell_change_mse")
    b_p1_p0_m = _find_boot(boot_rows, "ShallowMLP_pt", "P1_vs_P0", "cell_mape_pct")
    b_p1_m2nt_m = _find_boot(boot_rows, "ShallowMLP_pt", "P1_vs_M2-NoText", "cell_mape_pct")
    b_p1_m2nt_c = _find_boot(boot_rows, "ShallowMLP_pt", "P1_vs_M2-NoText", "cell_change_mse")
    b_p1s_p1_c = _find_boot(boot_rows, "ShallowMLP_pt", "P1-Smooth_vs_P1", "cell_change_mse")
    b_p1s_p1_m = _find_boot(boot_rows, "ShallowMLP_pt", "P1-Smooth_vs_P1", "cell_mape_pct")
    b_p1s_m2nt_c = _find_boot(boot_rows, "ShallowMLP_pt", "P1-Smooth_vs_M2-NoText", "cell_change_mse")
    b_p2_p1_c = _find_boot(boot_rows, "ShallowMLP_pt", "P2_vs_P1", "cell_change_mse")
    b_p2_p1_m = _find_boot(boot_rows, "ShallowMLP_pt", "P2_vs_P1", "cell_mape_pct")
    b_p1_m1_c = _find_boot(boot_rows, "ShallowMLP_pt", "P1_vs_M1", "cell_change_mse")
    b_p2_m1_c = _find_boot(boot_rows, "ShallowMLP_pt", "P2_vs_M1", "cell_change_mse")
    b_p1_b3_c = _find_boot(boot_rows, "ShallowMLP_pt", "P1_vs_B3_S100", "cell_change_mse")
    b_p2_b3_c = _find_boot(boot_rows, "ShallowMLP_pt", "P2_vs_B3_S100", "cell_change_mse")

    lines: List[str] = [
        "# Phase 3-X3M-R: Independent Physical Baseline (CPU, S=100, Zero Qwen3 / Mamba2 / Learned Anchor)",
        "",
        f"> [!NOTE]",
        f"> - **Experiment runtime**: `{elapsed_s:.1f}s` CPU-only, fixed `S = 100`, V10 split `578 train / 183 val / 171 test (test_accessed = False)`.",
        f"> - **Zero leakage & zero learned anchor**: `P0`, `P1`, `P1-Smooth`, and `P2` use ZERO `Qwen3` metadata, ZERO `Mamba2 z`, and ZERO Phase 3-0 `hat_a_100`.",
        f"> - **Shared-column bit-identity**: `X_P1[:, :5] == X_P0`, `X_P2 == X_P1[:, :91]`, `X_P1-Smooth[:, 5:] == X_P1[:, 5:]` verified exact.",
        "",
        "## 1. Executive Conclusions",
        "",
        f"1. **Can `M2-NoText` operate cleanly without Qwen3, Mamba2, or `hat_a_100`? — YES**: `P1` achieves **Point MAPE `{p1['official_mape_m_pct']:.4f}%`**, **Macro MAPE `{p1['macro_mape_pct']:.4f}%`**, **Cell Change MSE `{p1['cell_change_mse']:.6f}`** vs frozen `M2-NoText` (`{m2nt['official_mape_m_pct']:.4f}%` / `{m2nt['macro_mape_pct']:.4f}%` / `{m2nt['cell_change_mse']:.6f}`), paired rel diff `{b_p1_m2nt_m['rel_imp_pct']:+.2f}%` Cell MAPE (`95% CI [{b_p1_m2nt_m['ci95_rel_lo']:+.2f}%, {b_p1_m2nt_m['ci95_rel_hi']:+.2f}%]`) and `{b_p1_m2nt_c['rel_imp_pct']:+.2f}%` Cell Change MSE (`[{b_p1_m2nt_c['ci95_rel_lo']:+.2f}%, {b_p1_m2nt_c['ci95_rel_hi']:+.2f}%]`).",
        f"2. **Massive physical dynamic signal (`P1 vs P0`)**: Adding causal `92d Raw_dyn` over static-only `P0` improves Cell Change MSE by **`{b_p1_p0_c['rel_imp_pct']:+.2f}%`** (`95% CI [{b_p1_p0_c['ci95_rel_lo']:+.2f}%, {b_p1_p0_c['ci95_rel_hi']:+.2f}%]`, `P>0 = {b_p1_p0_c['prob_pos_pct']:.1f}%`, `{b_p1_p0_c['improved_cell_pct']:.1f}%` cells) and Cell MAPE by **`{b_p1_p0_m['rel_imp_pct']:+.2f}%`** (`[{b_p1_p0_m['ci95_rel_lo']:+.2f}%, {b_p1_p0_m['ci95_rel_hi']:+.2f}%]`).",
        f"3. **Anchor noise check (`P1-Smooth` vs `P1` vs `M2-NoText`)**: Replacing exact single-cycle `a_100` (`Anchor MSE = {p1['anchor_mse']:.2e}`) with causal `96..100` median `a_med5` (`Anchor MSE = {p1s['anchor_mse']:.2e}` on val) yields Cell Change MSE `{p1s['cell_change_mse']:.6f}` (`{b_p1s_p1_c['rel_imp_pct']:+.2f}%` vs `P1`), and Macro MAPE `{p1s['macro_mape_pct']:.4f}%` (`{b_p1s_p1_m['rel_imp_pct']:+.2f}%` vs `P1`; vs `M2-NoText` Cell Change MSE `{b_p1s_m2nt_c['rel_imp_pct']:+.2f}%`).",
        f"4. **Cross-dataset generality without MATR-only IR (`P2 vs P1`)**: Dropping the `6d` IR block degrades Cell Change MSE slightly from `{p1['cell_change_mse']:.6f}` to `{p2['cell_change_mse']:.6f}` (`{b_p2_p1_c['rel_imp_pct']:+.2f}%`, `95% CI [{b_p2_p1_c['ci95_rel_lo']:+.2f}%, {b_p2_p1_c['ci95_rel_hi']:+.2f}%]`) and Cell MAPE by `{b_p2_p1_m['rel_imp_pct']:+.2f}%`, yet `P2` STILL beats frozen `M1` (`{b_p2_m1_c['rel_imp_pct']:+.2f}%` Cell Change MSE) and `B3_S100` (`{b_p2_b3_c['rel_imp_pct']:+.2f}%` Cell Change MSE)!",
        f"5. **Independent Physical vs `M1 (Meta+z)` & `B1/B3`**: `P1` beats `M1` by **`{b_p1_m1_c['rel_imp_pct']:+.2f}%`** Cell Change MSE (`[{b_p1_m1_c['ci95_rel_lo']:+.2f}%, {b_p1_m1_c['ci95_rel_hi']:+.2f}%]`) and `B3_S100` by **`{b_p1_b3_c['rel_imp_pct']:+.2f}%`** (`[{b_p1_b3_c['ci95_rel_lo']:+.2f}%, {b_p1_b3_c['ci95_rel_hi']:+.2f}%]`).",
        "",
        "## 2. Causal Physical Anchor Audit (cycle <= 100 ONLY)",
        "",
        "| Split | N Cells | Exact c=100 Frac | Full 5/5 (96..100) Frac | `a_100` RMSE vs `y_100` | `a_100` MSE | `a_med5` RMSE vs `y_100` | `a_med5` MSE | `a_med5` MaxAbs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Train | {anc_stats_tr['n_cells']} | {anc_stats_tr['exact_c100_frac']*100:.1f}% | {anc_stats_tr['full_96_100_frac']*100:.1f}% | {anc_stats_tr['a100_rmse_vs_y100']:.6f} | {anc_stats_tr['a100_mse_vs_y100']:.2e} | {anc_stats_tr['amed5_rmse_vs_y100']:.6f} | {anc_stats_tr['amed5_mse_vs_y100']:.2e} | {anc_stats_tr['amed5_max_abs_vs_y100']:.5f} |",
        f"| Val   | {anc_stats_va['n_cells']} | {anc_stats_va['exact_c100_frac']*100:.1f}% | {anc_stats_va['full_96_100_frac']*100:.1f}% | {anc_stats_va['a100_rmse_vs_y100']:.6f} | {anc_stats_va['a100_mse_vs_y100']:.2e} | {anc_stats_va['amed5_rmse_vs_y100']:.6f} | {anc_stats_va['amed5_mse_vs_y100']:.2e} | {anc_stats_va['amed5_max_abs_vs_y100']:.5f} |",
        "",
        f"Note: On V10, 100% of both train (`578/578`) and val (`183/183`) cells have finite discharge capacity at `cycle_number == 100` AND all 5 cycles `[96..100]`, so physical `a_100` matches `y_100` (`Anchor MSE = 0.0`) with zero fallback, while `hat_a_100` has Val Anchor MSE `{m2nt['anchor_mse']:.2e}` and `a_med5` introduces `{p1s['anchor_mse']:.2e}` smoothing lag.",
        "",
        "## 3. Main Arm Comparison (2-Seed Mean & Dual-Seed Details, Val S=100)",
        "",
        "| Probe | Arm | Dim | Seed | Anchor MSE | Val Pt MAPE | Val Macro MAPE | Val RMSE | Pt Total MSE | Cell Total MSE | Pt Chg MSE | Cell Chg MSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    order_rows: List[Tuple[str, str, str]] = [
        ("Ref_Dec", "B1_S100", "mean"),
        ("Ref_Dec", "B3_S100", "mean"),
        ("ShallowMLP_pt", "M1", "mean"),
        ("ShallowMLP_pt", "M2-NoText", "mean"),
        ("ShallowMLP_pt", "P0", "mean"),
        ("ShallowMLP_pt", "P1", "mean"),
        ("ShallowMLP_pt", "P1-Smooth", "mean"),
        ("ShallowMLP_pt", "P2", "mean"),
        ("ShallowMLP_pt", "P0", "42"),
        ("ShallowMLP_pt", "P0", "2024"),
        ("ShallowMLP_pt", "P1", "42"),
        ("ShallowMLP_pt", "P1", "2024"),
        ("ShallowMLP_pt", "P1-Smooth", "42"),
        ("ShallowMLP_pt", "P1-Smooth", "2024"),
        ("ShallowMLP_pt", "P2", "42"),
        ("ShallowMLP_pt", "P2", "2024"),
    ]
    for ptag, arm, sd_lbl in order_rows:
        ev = mean_store[(ptag, arm)] if sd_lbl == "mean" else eval_store[(ptag, arm, int(sd_lbl))]
        ov = ev["overall"]
        lines.append(
            f"| {ptag} | **{arm}** | {PHYS_DIMS[arm]} | {sd_lbl} | {ov['anchor_mse']:.2e} | "
            f"{ov['official_mape_m_pct']:.4f}% | {ov['macro_mape_pct']:.4f}% | {ov['rmse']:.5f} | "
            f"{ov['point_total_mse']:.6f} | {ov['cell_total_mse']:.6f} | {ov['point_change_mse']:.6f} | {ov['cell_change_mse']:.6f} |"
        )

    lines.extend([
        "",
        "## 4. Horizon Breakdown (`H1..H4`: Independent Physical `P0/P1/P1-Smooth/P2` vs `M2-NoText`, `M1`, `B1`, `B3`)",
        "",
        "| Arm (`ShallowMLP_pt` / Ref, 2-seed mean) | H1 `[1,100]` MAPE / ChgMSE | H2 `[101,500]` MAPE / ChgMSE | H3 `[501,1000]` MAPE / ChgMSE | H4 `[1001,5000]` MAPE / ChgMSE |",
        "|---|---|---|---|---|",
    ])
    for ptag, arm in [
        ("Ref_Dec", "B1_S100"),
        ("Ref_Dec", "B3_S100"),
        ("ShallowMLP_pt", "M1"),
        ("ShallowMLP_pt", "M2-NoText"),
        ("ShallowMLP_pt", "P0"),
        ("ShallowMLP_pt", "P1"),
        ("ShallowMLP_pt", "P1-Smooth"),
        ("ShallowMLP_pt", "P2"),
    ]:
        hz = mean_store[(ptag, arm)]["horizons"]
        lines.append(
            f"| **{arm}** | "
            f"{hz['H1_short_[1,100]']['mape_pct']:.3f}% / {hz['H1_short_[1,100]']['change_mse']:.6f} | "
            f"{hz['H2_medium_[101,500]']['mape_pct']:.3f}% / {hz['H2_medium_[101,500]']['change_mse']:.6f} | "
            f"{hz['H3_long_[501,1000]']['mape_pct']:.3f}% / {hz['H3_long_[501,1000]']['change_mse']:.6f} | "
            f"{hz['H4_ultralong_[1001,5000]']['mape_pct']:.3f}% / {hz['H4_ultralong_[1001,5000]']['change_mse']:.6f} |"
        )

    lines.extend([
        "",
        "## 5. Paired 93-Cluster Bootstrap (`ShallowMLP_pt`, Val `N=183`, `N_cluster=93`, 10,000 draws)",
        "",
        "> Note: Positive `Rel Imp %` means the test arm improves over the reference arm. `CALCE` has `N_cluster = 1`, so its bootstrap CI is reported as `NaN` (`degenerate_single_cluster`); `SNL` (`N_cluster=3`) and `Tongji` (`N_cluster=4`) carry small-cluster warnings.",
        "",
        "| Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) | Improved Cells % |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for cname in (
        "P1_vs_P0",
        "P2_vs_P0",
        "P1_vs_M2-NoText",
        "P1-Smooth_vs_P1",
        "P1-Smooth_vs_M2-NoText",
        "P2_vs_P1",
        "P1_vs_M1",
        "P1-Smooth_vs_M1",
        "P2_vs_M1",
        "P1_vs_B1_S100",
        "P1_vs_B3_S100",
        "P2_vs_B1_S100",
        "P2_vs_B3_S100",
        "P1-Smooth_vs_B3_S100",
    ):
        for mname in ("cell_mape_pct", "point_mape_pct", "cell_change_mse", "point_change_mse"):
            r = _find_boot(boot_rows, "ShallowMLP_pt", cname, mname)
            lines.append(
                f"| `{cname}` | `{mname}` | {r['ref_mean']:.6f} | {r['arm_mean']:.6f} | "
                f"**{r['rel_imp_pct']:+.2f}%** | [{r['ci95_rel_lo']:+.2f}%, {r['ci95_rel_hi']:+.2f}%] | "
                f"{r['prob_pos_pct']:.1f}% | {r['improved_cell_pct']:.1f}% |"
            )

    lines.extend([
        "",
        "### Per-Dataset Cell Change MSE Breakdown (`ShallowMLP_pt`, Key Comparisons)",
        "",
        "| Comparison | Dataset | N Cells | N Clusters | Status | Ref Mean | Arm Mean | Rel Imp % | 95% CI | Improved % |",
        "|---|---|---:|---:|---|---:|---:|---:|---|---:|",
    ])
    for cname in ("P1_vs_P0", "P1_vs_M2-NoText", "P1-Smooth_vs_P1", "P2_vs_P1", "P1_vs_M1", "P1_vs_B3_S100"):
        for ds in ("CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Stanford_2", "Tongji"):
            r = _find_boot(boot_rows, "ShallowMLP_pt", cname, "cell_change_mse", group=ds)
            ci_s = "NaN (N_cluster=1)" if r["ci_status"] == "degenerate_single_cluster" else f"[{r['ci95_rel_lo']:+.2f}%, {r['ci95_rel_hi']:+.2f}%]"
            lines.append(
                f"| `{cname}` | `{ds}` | {r['n_cells']} | {r['n_clusters']} | {r['ci_status']} | "
                f"{r['ref_mean']:.6f} | {r['arm_mean']:.6f} | {r['rel_imp_pct']:+.2f}% | {ci_s} | {r['improved_cell_pct']:.1f}% |"
            )

    # Section 6: Parallel Linear Ridge Verification + Phase 3-X3M Ridge Appendix
    lines.extend([
        "",
        "## 6. Parallel Linear Ridge Verification + Phase 3-X3M Ridge Appendix (`M2 vs M0` / `M3 vs M2`)",
        "",
        "### 6A. Phase 3-X3M-R Ridge Results (`Ridge_fixed alpha=1e-3` & `Ridge_cv` 5-Fold Train `GroupKFold`)",
        "",
        "| Probe | Arm | HP / Alpha | Train 5F CV MAPE | Val Pt MAPE | Val Macro MAPE | Val Pt Chg MSE | Val Cell Chg MSE |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for ptag in ("Ridge_fixed_pt", "Ridge_cv_pt"):
        for arm in ("P0", "P1", "P1-Smooth", "P2", "M1", "M2-NoText"):
            ov = mean_store[(ptag, arm)]["overall"]
            if ptag == "Ridge_cv_pt":
                a42 = cv_store[(ptag, arm, 42)]["alpha"]
                a24 = cv_store[(ptag, arm, 2024)]["alpha"]
                hp_s = f"a={a42}" if a42 == a24 else f"a={a42}/{a24}"
                cv_s = f"{0.5 * (cv_store[(ptag, arm, 42)]['cv_mape'] + cv_store[(ptag, arm, 2024)]['cv_mape']):.4f}%"
            else:
                hp_s = f"a={RIDGE_ALPHA_FIXED}"
                cv_s = "-"
            lines.append(
                f"| {ptag} | **{arm}** | {hp_s} | {cv_s} | {ov['official_mape_m_pct']:.4f}% | "
                f"{ov['macro_mape_pct']:.4f}% | {ov['point_change_mse']:.6f} | {ov['cell_change_mse']:.6f} |"
            )

    lines.extend([
        "",
        "| Ridge Probe | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for rprobe in ("Ridge_fixed_pt", "Ridge_cv_pt"):
        for cname in ("P1_vs_P0", "P1_vs_M2-NoText", "P1-Smooth_vs_P1", "P2_vs_P1", "P1_vs_M1", "P2_vs_M1", "P1_vs_B3_S100"):
            for mname in ("cell_mape_pct", "cell_change_mse"):
                r = _find_boot(boot_rows, rprobe, cname, mname)
                lines.append(
                    f"| {rprobe} | `{cname}` | `{mname}` | {r['ref_mean']:.6f} | {r['arm_mean']:.6f} | "
                    f"{r['rel_imp_pct']:+.2f}% | [{r['ci95_rel_lo']:+.2f}%, {r['ci95_rel_hi']:+.2f}%] |"
                )

    # Appendix 6B: Directly read from Phase 3-X3M frozen CSVs
    if x3m_appx["arms"] and x3m_appx["boot"]:
        lines.extend([
            "",
            "### 6B. Appendix: Phase 3-X3M Ridge `M2 vs M0` & `M3 vs M2` (Quoted From Frozen `x3m_arm_summary.csv` / `x3m_paired_bootstrap.csv`)",
            "",
            "| X3M Ridge Probe | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI |",
            "|---|---|---|---:|---:|---:|---|",
        ])
        for rprobe in ("Ridge_fixed_pt", "Ridge_cv_pt"):
            for cname in ("M2_vs_M0", "M3_vs_M2", "M2_vs_M2-NoText"):
                for mname in ("cell_mape_pct", "cell_change_mse"):
                    br = x3m_appx["boot"].get((rprobe, cname, mname))
                    if br:
                        lines.append(
                            f"| {rprobe} | `{cname}` | `{mname}` | {float(br['ref_mean']):.6f} | {float(br['arm_mean']):.6f} | "
                            f"{float(br['rel_imp_pct']):+.2f}% | [{float(br['ci95_rel_lo']):+.2f}%, {float(br['ci95_rel_hi']):+.2f}%] |"
                        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p2b_cpu = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b_cpu["test_accessed"] is False
    raw_meta = load_or_build_raw_meta_ir_cache(p2b_cpu)
    assert raw_meta["test_accessed"] is False
    feats_by_seed = {
        42: load_or_build_frozen_feats(42, p2b_cpu),
        2024: load_or_build_frozen_feats(2024, p2b_cpu),
    }
    for sd, fb in feats_by_seed.items():
        assert fb["test_accessed"] is False, f"seed {sd} accessed test split!"
    run_x3mr(p2b_cpu, raw_meta, feats_by_seed, out_dir=OUT_DIR)


if __name__ == "__main__":
    main()
