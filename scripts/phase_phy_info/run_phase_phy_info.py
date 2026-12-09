#!/usr/bin/env python3
"""Phase PHY-Info: Incremental Information Verification of Analytical Physical Resistance State & Ordered Evolution Path.

Strict Protocol & Redlines:
  - Pure CPU ONLY (zero GPU training, zero deep models, zero dt modulation, zero HP/model search).
  - Train_578 ONLY: VAL_183 and sealed Test_171 are NEVER accessed (val_accessed=False, test_accessed=False).
  - Analytical R* ONLY (recomputed from raw physical voltage/current/U_init strictly inside each fold).
  - Fixed 5-fold Group CV strictly grouped by aging_condition_id (zero shared condition between train/eval).
  - All thresholds (R_max p99.5) and robust feature standardizers fitted strictly inside each fold's training split.
  - Three probes with identical fixed-regularization exact B3 Trajectory Ridge solver:
      P0: Historical legal SOH + Voltage/ICA + aging-condition static features (Train_578)
      P1: P0 + analytical R* initial/current state & order-invariant distribution stats (common-support)
      P2: P1 + fixed 3-relative-window ([0,1/3), [1/3,2/3), [2/3,1]) R* evolution path (no c=25 hardcode, no raw slopes)
  - Permutation control P2_perm_mid (5 seeds): keep first & last valid cycle fixed, jointly permute middle cycles
    and rebind to fixed time slots; evaluate metrics SEPARATELY per permutation before averaging (zero Jensen bias).
  - Within-condition EOL ranking uses DQ-Corrected labels (train_rc_dq, train_eol_dq, train_eol_post_gap_dq);
    right-censored cells retain valid observed trajectory supervision.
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Stub optional lightgbm so historical exact evaluators import cleanly on any CPU env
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
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase4_1.part1_feature_attribution import (
    evaluate_delta_at_S_exact,
    pool_multiprefix_exact,
)
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d2_final.run_tw_pgdm_d2_final import build_810_early_similar_pairs
from scripts.phase_d3.run_tw_pgdm_d3 import (
    compute_implied_eol_batch,
    extract_z_and_echem_for_split,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

SCRATCH_DIR = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch"
)
OUT_DIR = REPO_ROOT / "reports" / "phase_phy_info"

EXPECTED_TRAIN_SHA256 = "56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1"
N_FOLDS = 5
R_MIN_OHM_PER_C = 0.002
LAMBDA_RIDGE = 0.005  # Fixed identical regularization across P0, P1, P2 (no HP search)
PERM_SEEDS: Tuple[int, ...] = (101, 102, 103, 104, 105)
ARMS: Tuple[str, ...] = ("P0", "P1", "P2")

DATASET_ORDER: Tuple[str, ...] = (
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _npz_scalar_str(npz_obj: Any, key: str) -> str:
    return str(np.asarray(npz_obj[key]).reshape(-1)[0])


def _npz_scalar_bool(npz_obj: Any, key: str) -> bool:
    return bool(np.asarray(npz_obj[key]).reshape(-1)[0])


def load_train578_strictly() -> Dict[str, Any]:
    """Load ONLY Train_578 objects from certified caches. Zero VAL_183 or Test_171 reads."""
    bundle_path = SCRATCH_DIR / "phase6_bundle_notest.pt"
    meta_path = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
    temp_path = SCRATCH_DIR / "d3_causal_temp_notest.npz"
    phys_path = SCRATCH_DIR / "phy_mamba_phys_notest.npz"
    csgel_path = SCRATCH_DIR / "csgel_stage1_notest.npz"

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_sp = bundle["train"]
    raw_tr = bundle["raw_r3_tr"]
    del bundle  # VAL_183 never accessed

    meta = torch.load(meta_path, map_location="cpu", weights_only=False)
    assert meta.get("test_accessed") is False and "test" not in meta
    meta_tr = meta["train"]
    del meta  # VAL_183 never accessed

    temp_npz = np.load(temp_path, allow_pickle=False)
    assert _npz_scalar_bool(temp_npz, "test_accessed") is False
    train_temp = np.array(temp_npz["train_temp"], dtype=np.float64, copy=True)
    temp_files = list(temp_npz["train_files"].astype(str))
    temp_npz.close()

    phys_npz = np.load(phys_path, allow_pickle=True)
    assert _npz_scalar_bool(phys_npz, "test_accessed") is False
    phys_sha = _npz_scalar_str(phys_npz, "train_ordered_id_sha256")
    v_obs = np.array(phys_npz["train_v_obs"], dtype=np.float64, copy=True)
    i_c = np.array(phys_npz["train_i_c"], dtype=np.float64, copy=True)
    u_init = np.array(phys_npz["train_u_init"], dtype=np.float64, copy=True)
    pt_mask = np.array(phys_npz["train_phys_pt_mask"], dtype=bool, copy=True)
    reg_mask = np.array(phys_npz["train_phys_reg_mask"], dtype=bool, copy=True)
    phys_npz.close()

    cs_npz = np.load(csgel_path, allow_pickle=True)
    assert _npz_scalar_bool(cs_npz, "test_accessed") is False
    cs_sha = _npz_scalar_str(cs_npz, "train_ordered_id_sha256")
    rc_dq = np.array(cs_npz["train_rc_dq"], dtype=bool, copy=True)
    eol_dq = np.array(cs_npz["train_eol_dq"], dtype=np.int64, copy=True)
    eol_post_gap_dq = np.array(cs_npz["train_eol_post_gap_dq"], dtype=np.int64, copy=True)
    cs_npz.close()

    train_files = list(tr_sp["file_name"])
    n_train = len(train_files)
    assert n_train == 578, f"Expected 578 train cells, got {n_train}"
    assert train_files == list(meta_tr["file_name"]) == temp_files

    sha = compute_ordered_id_sha256(train_files)
    assert sha == EXPECTED_TRAIN_SHA256, f"Train SHA256 mismatch: {sha}"
    assert phys_sha == EXPECTED_TRAIN_SHA256 and cs_sha == EXPECTED_TRAIN_SHA256

    return {
        "tr_sp": tr_sp,
        "raw_tr": raw_tr,
        "meta_tr": meta_tr,
        "train_temp": train_temp,
        "v_obs": v_obs,
        "i_c": i_c,
        "u_init": u_init,
        "pt_mask": pt_mask,
        "reg_mask": reg_mask,
        "rc_dq": rc_dq,
        "eol_dq": eol_dq,
        "eol_post_gap_dq": eol_post_gap_dq,
        "train_sha256": sha,
    }


def make_fixed_5fold_group_cv(
    aging_cond_ids: np.ndarray,
    datasets: Sequence[str],
    n_folds: int = N_FOLDS,
) -> List[Dict[str, Any]]:
    """Deterministic balanced 5-fold Group CV strictly grouped by aging_condition_id."""
    n = len(aging_cond_ids)
    ds_arr = np.asarray(datasets)
    groups_map: Dict[int, List[int]] = defaultdict(list)
    for i, cid in enumerate(aging_cond_ids.tolist()):
        groups_map[int(cid)].append(i)

    # Sort deterministically: largest groups first, then dataset, then cond_id
    group_items = []
    for cid, idxs in groups_map.items():
        ds_primary = str(ds_arr[idxs[0]])
        group_items.append((-len(idxs), ds_primary, cid, np.array(idxs, dtype=np.int64)))
    group_items.sort(key=lambda x: (x[0], x[1], x[2]))

    fold_lists: List[List[int]] = [[] for _ in range(n_folds)]
    fold_ds_cnt: List[Dict[str, int]] = [defaultdict(int) for _ in range(n_folds)]
    fold_tot_cnt: List[int] = [0 for _ in range(n_folds)]

    for neg_sz, ds_primary, _cid, idxs in group_items:
        sz = -neg_sz
        best_f = min(
            range(n_folds),
            key=lambda f: (fold_ds_cnt[f][ds_primary], fold_tot_cnt[f], f),
        )
        fold_lists[best_f].extend(idxs.tolist())
        fold_tot_cnt[best_f] += sz
        for idx in idxs.tolist():
            fold_ds_cnt[best_f][str(ds_arr[idx])] += 1

    folds: List[Dict[str, Any]] = []
    all_va: List[int] = []
    ac_set_check = []
    for f in range(n_folds):
        va_idx = np.array(sorted(fold_lists[f]), dtype=np.int64)
        va_mask = np.zeros(n, dtype=bool)
        va_mask[va_idx] = True
        tr_idx = np.flatnonzero(~va_mask)
        tr_ac = set(int(aging_cond_ids[i]) for i in tr_idx)
        va_ac = set(int(aging_cond_ids[i]) for i in va_idx)
        assert tr_ac.isdisjoint(va_ac), f"Group leakage in fold {f}!"
        all_va.extend(va_idx.tolist())
        ac_set_check.append((len(tr_idx), len(va_idx), len(va_ac)))
        folds.append({
            "fold": f,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "n_tr": int(len(tr_idx)),
            "n_va": int(len(va_idx)),
            "n_va_conds": int(len(va_ac)),
        })

    assert sorted(all_va) == list(range(n)), "5-fold OOF does not cover all 578 cells exactly!"
    return folds


def compute_raw_analytical_r(
    v_obs: np.ndarray,
    i_c: np.ndarray,
    u_init: np.ndarray,
    pt_mask: np.ndarray,
    reg_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact unclipped analytical OLS R_raw [N, 100, 16] and valid mask rm_eff."""
    num = np.sum(np.where(pt_mask, (v_obs - u_init) * i_c, 0.0), axis=-1)
    den = np.sum(np.where(pt_mask, i_c * i_c, 0.0), axis=-1)
    rm_eff = reg_mask & (den > 1e-8)
    r_raw = np.where(rm_eff, num / np.maximum(den, 1e-12), np.nan)
    rm_eff = rm_eff & np.isfinite(r_raw)
    r_raw = np.where(rm_eff, r_raw, np.nan)
    return r_raw, rm_eff


def build_p0_features_by_S(data: Dict[str, Any]) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Build strictly causal 107d P0 feature matrix per prefix S plus binary column mask."""
    ext = extract_z_and_echem_for_split(
        data["tr_sp"], data["meta_tr"], data["train_temp"], data["raw_tr"]
    )
    raw_tr = data["raw_tr"]
    n = len(data["tr_sp"]["file_name"])
    # Binary columns:
    # common_anchor(4): cont, static(4): cont, soh_dyn(22): cont, init_3cyc(24): cont, latest_3cyc(24): cont => 78 cont
    # z(13): [0..4]=chem one-hot binary, [5..11]=cont, [12]=t_fin binary
    # echem(12): cont
    # S_onehot(4): binary
    is_bin = np.zeros(107, dtype=bool)
    is_bin[78:83] = True
    is_bin[90] = True
    is_bin[103:107] = True

    p0_by_S: Dict[int, np.ndarray] = {}
    for s_idx, S in enumerate(PREFIX_GRID):
        rS = raw_tr[S]
        s_oh = np.zeros((n, 4), dtype=np.float64)
        s_oh[:, s_idx] = 1.0
        X_S = np.concatenate(
            [
                np.asarray(rS["common_anchor"], dtype=np.float64),
                np.asarray(rS["static"], dtype=np.float64),
                np.asarray(rS["soh_dyn"], dtype=np.float64),
                np.asarray(rS["init_3cyc"], dtype=np.float64),
                np.asarray(rS["latest_3cyc"], dtype=np.float64),
                np.asarray(ext["z_by_S"][S], dtype=np.float64),
                np.asarray(ext["echem_by_S"][S], dtype=np.float64),
                s_oh,
            ],
            axis=1,
        )
        assert X_S.shape == (n, 107), f"Unexpected P0 shape: {X_S.shape}"
        p0_by_S[S] = X_S
    return p0_by_S, is_bin


def _safe_stat(vals: np.ndarray, fn: Any) -> float:
    return float(fn(vals)) if vals.size > 0 else np.nan


def _common_diff(a: np.ndarray, ma: np.ndarray, b: np.ndarray, mb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cm = ma & mb & np.isfinite(a) & np.isfinite(b)
    diff = np.where(cm, a - b, np.nan)
    return diff, cm


def extract_rstar_p1_p2_features(
    r_star: np.ndarray,
    rm_eff: np.ndarray,
    S: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly causal (<= S) P1 (124d) and P2-extra (72d) features from analytical R* [N, 100, 16].

    All comparisons between two cycles or two windows are evaluated STRICTLY on the same cell,
    same charge/discharge branch, and same common valid voltage region support to prevent
    composition-shift artifacts. No hardcoded cycle numbers (e.g., c=25) and no raw slopes.
    """
    n = r_star.shape[0]
    p1_dim = 124  # 16*6 (=96) + 2*14 (=28)
    p2_dim = 72   # 16*3 (=48) + 2*12 (=24)

    X_p1 = np.full((n, p1_dim), np.nan, dtype=np.float64)
    X_p2 = np.full((n, p2_dim), np.nan, dtype=np.float64)

    p1_bin = np.zeros(p1_dim, dtype=bool)
    p1_bin[80:96] = True  # per-region m_com_cur
    p1_bin[96 + 12 : 96 + 14] = True  # br=0 coverage ratios
    p1_bin[96 + 14 + 12 : 96 + 28] = True  # br=1 coverage ratios

    p2_bin = np.zeros(p2_dim, dtype=bool)
    p2_bin[48 + 10 : 48 + 12] = True  # br=0 window coverage ratios
    p2_bin[48 + 12 + 10 : 48 + 24] = True  # br=1 window coverage ratios

    for i in range(n):
        r_i = r_star[i, :S, :]
        m_i = rm_eff[i, :S, :]
        any_c = np.any(m_i, axis=-1)
        vc = np.flatnonzero(any_c)
        if vc.size == 0:
            X_p1[i, p1_bin] = 0.0
            X_p2[i, p2_bin] = 0.0
            continue

        c_first = int(vc[0])
        c_last = int(vc[-1])

        # Reference R_init[m] strictly from the initial valid cycle c_first (= vc[0]),
        # so P1 is mathematically invariant when permuting intermediate cycles vc[1:-1]
        # while keeping initial (c_first) and final (c_last) observations fixed.
        ref_valid = m_i[c_first, :]
        r_init = np.where(ref_valid, r_i[c_first, :], np.nan)

        r_cur = np.where(m_i[c_last, :], r_i[c_last, :], np.nan)
        m_cur = m_i[c_last, :]
        dR_cur, m_com_cur = _common_diff(r_cur, m_cur, r_init, ref_valid)

        log_r_init = np.where(ref_valid, np.log(np.maximum(r_init, 1e-6)), np.nan)
        log_r_cur = np.where(m_cur, np.log(np.maximum(r_cur, 1e-6)), np.nan)
        dlogR_cur, _ = _common_diff(log_r_cur, m_cur, log_r_init, ref_valid)

        # Full-prefix order-invariant common-support ΔR per region [len(vc), 16]
        r_vc = r_i[vc, :]
        m_vc = m_i[vc, :]
        m_vc_com = m_vc & ref_valid[None, :]
        dR_vc = np.where(m_vc_com, r_vc - r_init[None, :], np.nan)

        cnt_reg_vc = np.sum(m_vc_com, axis=0)
        dR_reg_mean = np.where(
            cnt_reg_vc > 0,
            np.sum(np.where(m_vc_com, dR_vc, 0.0), axis=0) / np.maximum(cnt_reg_vc, 1),
            np.nan,
        )
        dR_reg_std = np.full(16, np.nan, dtype=np.float64)
        for m in range(16):
            if cnt_reg_vc[m] >= 2:
                dR_reg_std[m] = float(np.std(dR_vc[m_vc_com[:, m], m]))
            elif cnt_reg_vc[m] == 1:
                dR_reg_std[m] = 0.0

        # Assemble per-region 96 dims
        X_p1[i, 0:16] = log_r_init
        X_p1[i, 16:32] = log_r_cur
        X_p1[i, 32:48] = dR_cur
        X_p1[i, 48:64] = dR_reg_mean
        X_p1[i, 64:80] = dR_reg_std
        X_p1[i, 80:96] = m_com_cur.astype(np.float64)

        # Branch-level summaries (chg=0..7, dis=8..15)
        for br, sl in ((0, slice(0, 8)), (1, slice(8, 16))):
            off = 96 + br * 14
            mc_b = m_com_cur[sl]
            mi_b = ref_valid[sl]
            ml_b = m_cur[sl]

            r_init_b_on_com = r_init[sl][mc_b]
            r_cur_b_on_com = r_cur[sl][mc_b]
            dR_b_on_com = dR_cur[sl][mc_b]
            dlogR_b_on_com = dlogR_cur[sl][mc_b]

            # Fall back to own branch valid medians for R_init / R_cur only if common empty,
            # while strictly keeping dR / dlogR on common support ONLY!
            ri_vals = r_init_b_on_com if r_init_b_on_com.size > 0 else r_init[sl][mi_b]
            rc_vals = r_cur_b_on_com if r_cur_b_on_com.size > 0 else r_cur[sl][ml_b]

            ri_med = _safe_stat(ri_vals, np.median)
            rc_med = _safe_stat(rc_vals, np.median)
            X_p1[i, off + 0] = ri_med
            X_p1[i, off + 1] = rc_med
            X_p1[i, off + 2] = math.log(max(ri_med, 1e-6)) if np.isfinite(ri_med) else np.nan
            X_p1[i, off + 3] = math.log(max(rc_med, 1e-6)) if np.isfinite(rc_med) else np.nan
            X_p1[i, off + 4] = _safe_stat(dR_b_on_com, np.mean)
            X_p1[i, off + 5] = _safe_stat(dR_b_on_com, np.median)
            X_p1[i, off + 6] = _safe_stat(dlogR_b_on_com, np.mean)

            # Order-invariant full-prefix cycle-level common-support branch delta distribution
            mc_vc_b = m_vc_com[:, sl]
            cnt_c_b = np.sum(mc_vc_b, axis=1)
            ok_c_b = cnt_c_b > 0
            if np.any(ok_c_b):
                s_c = np.sum(np.where(mc_vc_b[ok_c_b], dR_vc[ok_c_b, sl], 0.0), axis=1) / cnt_c_b[ok_c_b]
                X_p1[i, off + 7] = float(np.mean(s_c))
                X_p1[i, off + 8] = float(np.std(s_c)) if s_c.size >= 2 else 0.0
                q25, q50, q75 = np.percentile(s_c, [25.0, 50.0, 75.0])
                X_p1[i, off + 9] = float(q25)
                X_p1[i, off + 10] = float(q50)
                X_p1[i, off + 11] = float(q75)

            X_p1[i, off + 12] = float(np.mean(mc_b))
            X_p1[i, off + 13] = float(np.mean(np.any(m_vc[:, sl], axis=1)))

        # ---- P2: Fixed 3-relative-window ordered evolution path ([0,1/3), [1/3,2/3), [2/3,1]) ----
        wins = np.array_split(vc, 3)
        R_w = np.full((3, 16), np.nan, dtype=np.float64)
        m_w = np.zeros((3, 16), dtype=bool)
        for wi, w_idx in enumerate(wins):
            if w_idx.size == 0:
                continue
            mw_sub = m_i[w_idx, :]
            rw_sub = r_i[w_idx, :]
            cnt_w = np.sum(mw_sub, axis=0)
            m_w[wi] = cnt_w > 0
            R_w[wi] = np.where(
                m_w[wi],
                np.sum(np.where(mw_sub, rw_sub, 0.0), axis=0) / np.maximum(cnt_w, 1),
                np.nan,
            )

        logR_w = np.where(m_w, np.log(np.maximum(R_w, 1e-6)), np.nan)
        d12, m12 = _common_diff(R_w[1], m_w[1], R_w[0], m_w[0])
        d23, m23 = _common_diff(R_w[2], m_w[2], R_w[1], m_w[1])
        d13, m13 = _common_diff(R_w[2], m_w[2], R_w[0], m_w[0])
        m123 = m_w[0] & m_w[1] & m_w[2]
        acc = np.where(m123, (R_w[2] - R_w[1]) - (R_w[1] - R_w[0]), np.nan)

        dlog12, _ = _common_diff(logR_w[1], m_w[1], logR_w[0], m_w[0])
        dlog23, _ = _common_diff(logR_w[2], m_w[2], logR_w[1], m_w[1])
        acc_log = np.where(m123, (logR_w[2] - logR_w[1]) - (logR_w[1] - logR_w[0]), np.nan)

        X_p2[i, 0:16] = d12
        X_p2[i, 16:32] = d23
        X_p2[i, 32:48] = acc

        for br, sl in ((0, slice(0, 8)), (1, slice(8, 16))):
            off = 48 + br * 12
            m12_b = m12[sl]
            m23_b = m23[sl]
            m13_b = m13[sl]
            m123_b = m123[sl]

            X_p2[i, off + 0] = _safe_stat(d12[sl][m12_b], np.mean)
            X_p2[i, off + 1] = _safe_stat(d23[sl][m23_b], np.mean)
            X_p2[i, off + 2] = _safe_stat(d13[sl][m13_b], np.mean)
            X_p2[i, off + 3] = _safe_stat(acc[sl][m123_b], np.mean)
            X_p2[i, off + 4] = _safe_stat(dlog12[sl][m12_b], np.mean)
            X_p2[i, off + 5] = _safe_stat(dlog23[sl][m23_b], np.mean)
            X_p2[i, off + 6] = _safe_stat(acc_log[sl][m123_b], np.mean)
            X_p2[i, off + 7] = _safe_stat((d12[sl][m12_b] > 0.0).astype(np.float64), np.mean)
            X_p2[i, off + 8] = _safe_stat((d23[sl][m23_b] > 0.0).astype(np.float64), np.mean)
            X_p2[i, off + 9] = _safe_stat(
                ((d12[sl][m123_b] < 0.0) & (d23[sl][m123_b] > 0.0)).astype(np.float64),
                np.mean,
            )
            X_p2[i, off + 10] = float(np.mean(m12_b))
            X_p2[i, off + 11] = float(np.mean(m123_b))

    return X_p1, X_p2, p1_bin, p2_bin


def permute_middle_cycles_prefix(
    r_star: np.ndarray,
    rm_eff: np.ndarray,
    S: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep first & last valid cycle (<= S) fixed; jointly permute middle cycles & rebind to fixed slots."""
    rng = np.random.default_rng(seed)
    r_out = np.array(r_star[:, :S, :], dtype=np.float64, copy=True)
    m_out = np.array(rm_eff[:, :S, :], dtype=bool, copy=True)
    for i in range(r_star.shape[0]):
        vc = np.flatnonzero(np.any(m_out[i], axis=-1))
        if vc.size > 2:
            mid = vc[1:-1]
            perm = rng.permutation(mid)
            r_out[i, mid, :] = r_out[i, perm, :]
            m_out[i, mid, :] = m_out[i, perm, :]
    return r_out, m_out


def fit_apply_robust_standardizer(
    X_tr_stack: np.ndarray,
    X_ev_list: Sequence[np.ndarray],
    is_binary: np.ndarray,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Inside-fold median imputation + robust scaling + 5*tanh(z/5) bounded clip (binary kept in [0,1])."""
    n_cols = X_tr_stack.shape[1]
    assert is_binary.shape == (n_cols,)
    cont = ~is_binary

    med = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        fin = np.isfinite(X_tr_stack[:, j])
        med[j] = float(np.median(X_tr_stack[fin, j])) if np.any(fin) else 0.0

    def _imp(A: np.ndarray) -> np.ndarray:
        out = np.array(A, dtype=np.float64, copy=True)
        for j in range(n_cols):
            bad = ~np.isfinite(out[:, j])
            if np.any(bad):
                out[bad, j] = med[j]
        return out

    tr_imp = _imp(X_tr_stack)
    mu = np.zeros(n_cols, dtype=np.float64)
    sd = np.ones(n_cols, dtype=np.float64)
    const_zero = np.zeros(n_cols, dtype=bool)
    for j in np.flatnonzero(cont).tolist():
        col = tr_imp[:, j]
        mu_j = float(np.mean(col))
        sd_j = float(np.std(col))
        mu[j] = mu_j
        if sd_j < 1e-6:
            const_zero[j] = True
            sd[j] = 1.0
        else:
            sd[j] = sd_j

    def _tx(A_imp: np.ndarray) -> np.ndarray:
        out = np.array(A_imp, dtype=np.float64, copy=True)
        for j in np.flatnonzero(cont).tolist():
            if const_zero[j]:
                out[:, j] = 0.0
            else:
                z = (out[:, j] - mu[j]) / sd[j]
                out[:, j] = 5.0 * np.tanh(z / 5.0)
        return out

    return _tx(tr_imp), [_tx(_imp(E)) for E in X_ev_list]


def precompute_cell_prefix_b3_grams(
    tr_sp: Dict[str, Any],
    raw_tr: Dict[int, Dict[str, Any]],
    M_B3: np.ndarray,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute exact per-cell B3 Gram matrices (G, r, c, valid) for exact cell-equal, prefix-equal MSE."""
    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy().astype(bool)
    eol_all = tr_sp["eol_cycle_number"].numpy().astype(np.int64)
    n = y_all.shape[0]
    k_knots = M_B3.shape[0]

    grams: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for S in PREFIX_GRID:
        a_S = np.asarray(raw_tr[S]["a_S"], dtype=np.float64)
        G_S = np.zeros((n, k_knots, k_knots), dtype=np.float64)
        r_S = np.zeros((n, k_knots), dtype=np.float64)
        c_S = np.zeros(n, dtype=np.float64)
        val_S = np.zeros(n, dtype=bool)
        for i in range(n):
            eol_i = int(eol_all[i])
            vc = np.flatnonzero(lv_all[i, :eol_i]) + 1
            fut_c = vc[vc > S]
            if fut_c.size == 0:
                continue
            h_idx = fut_c - S - 1
            M_sub = M_B3[:, h_idx]  # (36, n_pts)
            y_sub = y_all[i, fut_c - 1] - a_S[i]
            inv_n = 1.0 / float(fut_c.size)
            G_S[i] = (M_sub @ M_sub.T) * inv_n
            r_S[i] = (M_sub @ y_sub) * inv_n
            c_S[i] = float(np.dot(y_sub, y_sub)) * inv_n
            val_S[i] = True
        grams[S] = (G_S, r_S, c_S, val_S)
    return grams


def solve_b3_ridge_lbfgs(
    X_tr: np.ndarray,
    G_tr: np.ndarray,
    r_tr: np.ndarray,
    c_tr: np.ndarray,
    *,
    lambda_ridge: float = LAMBDA_RIDGE,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve convex B3 Multi-Output Trajectory Ridge exactly in float64 via L-BFGS-B.

    Objective:
        (1/M) * sum_m [ k_m^T G_m k_m - 2 r_m^T k_m + c_m ] + 0.5 * lambda_ridge * ||W||_F^2
    where k_m = X_m W + b  (bias b is unpenalized).
    """
    m_rows, d = X_tr.shape
    k_knots = r_tr.shape[1]
    inv_m = 1.0 / float(m_rows)
    c_mean = float(np.mean(c_tr))

    def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        W = theta[: d * k_knots].reshape(d, k_knots)
        b = theta[d * k_knots :]
        K_pred = X_tr @ W + b[None, :]  # (M, 36)
        GK = np.einsum("mij,mj->mi", G_tr, K_pred)
        data_loss = (float(np.sum(K_pred * GK)) - 2.0 * float(np.sum(K_pred * r_tr))) * inv_m + c_mean
        reg_loss = 0.5 * lambda_ridge * float(np.sum(W * W))
        g_K = 2.0 * inv_m * (GK - r_tr)  # (M, 36)
        g_W = X_tr.T @ g_K + lambda_ridge * W
        g_b = np.sum(g_K, axis=0)
        return data_loss + reg_loss, np.concatenate([g_W.ravel(), g_b])

    theta0 = np.zeros(d * k_knots + k_knots, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 0.0, "gtol": 1e-9, "maxiter": 2000},
    )
    _, grad_final = _loss_and_grad(res.x)
    grad_inf = float(np.max(np.abs(grad_final)))
    assert grad_inf < 1e-7, f"L-BFGS-B did not converge to tight tolerance: grad_inf={grad_inf}"
    W_opt = res.x[: d * k_knots].reshape(d, k_knots)
    b_opt = res.x[d * k_knots :]
    return W_opt, b_opt, grad_inf


def run_hard_unit_tests(data: Dict[str, Any], r_raw: np.ndarray, rm_eff: np.ndarray) -> Dict[str, Any]:
    """Verify causal future-perturbation invariance (P1/P2) and exact P1 perm-mid invariance."""
    tr_sp = data["tr_sp"]
    n_test = 24
    sub_slice = slice(0, n_test)
    r_max_dummy = float(np.percentile(r_raw[rm_eff & (r_raw > 0)], 99.5))
    r_orig = np.where(rm_eff[sub_slice], np.clip(r_raw[sub_slice], R_MIN_OHM_PER_C, r_max_dummy), np.nan)
    m_orig = rm_eff[sub_slice]

    rng = np.random.default_rng(777)
    max_fut_diff_p1 = 0.0
    max_fut_diff_p2 = 0.0
    max_p1_perm_diff = 0.0
    min_p2_perm_diff = float("inf")

    for S in PREFIX_GRID:
        p1_o, p2_o, _, _ = extract_rstar_p1_p2_features(r_orig, m_orig, S)

        # Future-perturbation test on raw inputs c >= S (1-indexed cycles > S)
        v_p = np.array(data["v_obs"][sub_slice], copy=True)
        i_p = np.array(data["i_c"][sub_slice], copy=True)
        u_p = np.array(data["u_init"][sub_slice], copy=True)
        pt_p = np.array(data["pt_mask"][sub_slice], copy=True)
        rg_p = np.array(data["reg_mask"][sub_slice], copy=True)
        if S < 100:
            v_p[:, S:, :, :] += rng.normal(0.0, 0.5, size=v_p[:, S:, :, :].shape)
            i_p[:, S:, :, :] += rng.normal(0.0, 1.0, size=i_p[:, S:, :, :].shape)
            u_p[:, S:, :, :] += rng.normal(0.0, 0.3, size=u_p[:, S:, :, :].shape)
            pt_p[:, S:, :, :] = rng.random(size=pt_p[:, S:, :, :].shape) > 0.5
            rg_p[:, S:, :] = rng.random(size=rg_p[:, S:, :].shape) > 0.5

        rr_p, rm_p = compute_raw_analytical_r(v_p, i_p, u_p, pt_p, rg_p)
        rs_p = np.where(rm_p, np.clip(rr_p, R_MIN_OHM_PER_C, r_max_dummy), np.nan)
        p1_fut, p2_fut, _, _ = extract_rstar_p1_p2_features(rs_p, rm_p, S)

        d1 = float(np.nanmax(np.abs(np.nan_to_num(p1_o - p1_fut, nan=0.0))))
        d2 = float(np.nanmax(np.abs(np.nan_to_num(p2_o - p2_fut, nan=0.0))))
        assert np.array_equal(np.isnan(p1_o), np.isnan(p1_fut))
        assert np.array_equal(np.isnan(p2_o), np.isnan(p2_fut))
        max_fut_diff_p1 = max(max_fut_diff_p1, d1)
        max_fut_diff_p2 = max(max_fut_diff_p2, d2)

        # Middle-cycle permutation check: P1 must be invariant, P2 must change
        r_perm, m_perm = permute_middle_cycles_prefix(r_orig, m_orig, S, seed=101)
        p1_pm, p2_pm, _, _ = extract_rstar_p1_p2_features(r_perm, m_perm, S)
        # Note: nan equality must hold too
        assert np.array_equal(np.isnan(p1_o), np.isnan(p1_pm)), f"P1 NaN pattern changed under middle perm at S={S}"
        dp1 = float(np.nanmax(np.abs(np.where(np.isfinite(p1_o), p1_o - p1_pm, 0.0))))
        dp2 = float(np.nanmax(np.abs(np.where(np.isfinite(p2_o) & np.isfinite(p2_pm), p2_o - p2_pm, 0.0))))
        max_p1_perm_diff = max(max_p1_perm_diff, dp1)
        min_p2_perm_diff = min(min_p2_perm_diff, dp2)

    assert max_fut_diff_p1 <= 1e-6 and max_fut_diff_p2 <= 1e-6, (
        f"Future leakage detected! P1={max_fut_diff_p1}, P2={max_fut_diff_p2}"
    )
    assert max_p1_perm_diff < 1e-12, f"P1 is not order-invariant under middle-cycle perm! diff={max_p1_perm_diff}"
    assert min_p2_perm_diff > 1e-3, f"P2 did not respond to middle-cycle permutation! min_diff={min_p2_perm_diff}"
    return {
        "max_future_perturbation_diff_P1": max_fut_diff_p1,
        "max_future_perturbation_diff_P2": max_fut_diff_p2,
        "max_P1_middle_perm_diff": max_p1_perm_diff,
        "min_P2_middle_perm_diff": min_p2_perm_diff,
    }


def evaluate_predictions(
    preds_by_S: Dict[int, np.ndarray],
    data: Dict[str, Any],
    *,
    arm_name: str,
) -> Dict[str, Any]:
    """Run exact Phase 4/6 multi-prefix evaluation + RC subset + 810 pairs + DQ-Corrected EOL ranking."""
    tr_sp = data["tr_sp"]
    raw_tr = data["raw_tr"]
    evals_by_S = {
        S: evaluate_delta_at_S_exact(preds_by_S[S], tr_sp, np.asarray(raw_tr[S]["a_S"], dtype=np.float64), S)
        for S in PREFIX_GRID
    }
    pooled = pool_multiprefix_exact(evals_by_S, tr_sp)
    macro_ds = summarize_dataset_equal(pooled)

    # Compute additional MAE metrics across valid points
    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy().astype(bool)
    eol_all = tr_sp["eol_cycle_number"].numpy().astype(np.int64)
    n = len(y_all)
    rc_dq = data["rc_dq"]

    cell_maes = []
    tot_abs_err = 0.0
    tot_pts = 0
    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.flatnonzero(lv_all[i, :eol_i]) + 1
        errs_i = []
        for S in PREFIX_GRID:
            fut_c = vc[vc > S]
            if fut_c.size == 0:
                continue
            aS_i = float(raw_tr[S]["a_S"][i])
            p_f = aS_i + preds_by_S[S][i, fut_c - S - 1]
            y_f = y_all[i, fut_c - 1]
            ae = np.abs(p_f - y_f)
            tot_abs_err += float(np.sum(ae))
            tot_pts += int(ae.size)
            errs_i.append(float(np.mean(ae)))
        cell_maes.append(float(np.mean(errs_i)) if errs_i else np.nan)
    cell_mae_arr = np.array(cell_maes, dtype=np.float64)
    pt_mae = tot_abs_err / max(tot_pts, 1)
    cell_mae = float(np.nanmean(cell_mae_arr))

    # Right-censored subset (DQ-Corrected rc_dq == True)
    eq_cell_chg = pooled["cell"]["eq_cell_chg_mse"]
    eq_cell_mape = pooled["cell"]["eq_cell_mape_pct"]
    rc_m = rc_dq & pooled["cell"]["valid_chg"]
    rc_cell_chg = float(np.mean(eq_cell_chg[rc_m]))
    rc_cell_mape = float(np.mean(eq_cell_mape[rc_m]))

    # Fixed-horizon breakdown
    anchor_by_S = {S: np.asarray(raw_tr[S]["a_S"], dtype=np.float64) for S in PREFIX_GRID}
    hrz_rows = compute_fixed_horizon_metrics(tr_sp, preds_by_S, anchor_by_S, arm=arm_name)

    return {
        "evals_by_S": evals_by_S,
        "pooled": pooled,
        "macro_ds": macro_ds,
        "pt_mae": pt_mae,
        "cell_mae": cell_mae,
        "rc_cell_chg_mse": rc_cell_chg,
        "rc_cell_mape_pct": rc_cell_mape,
        "n_rc_cells": int(np.sum(rc_m)),
        "horizon_rows": hrz_rows,
    }


def evaluate_eol_ranking_dq(
    preds_by_S: Dict[int, np.ndarray],
    data: Dict[str, Any],
    pairs_810: List[Tuple[int, int, str]],
    *,
    arm_name: str,
) -> List[Dict[str, Any]]:
    """Evaluate within-aging-condition & within-dataset EOL Spearman and 810-pair accuracy using DQ-Corrected labels."""
    tr_sp = data["tr_sp"]
    raw_tr = data["raw_tr"]
    ac = tr_sp["aging_condition_id"].numpy()
    ds = np.asarray(tr_sp["dataset"])
    rc_dq = data["rc_dq"]
    eol_dq = data["eol_dq"].astype(np.float64)
    eol_pg = data["eol_post_gap_dq"].astype(np.float64)

    # Strict DQ True-EOL mask (475 cells) and DQ Post-Gap mask (477 cells)
    strict_m = ~rc_dq
    # Eligible aging_condition_id groups with >= 5 True-EOL cells and non-zero spread
    cond_groups = []
    for cid in sorted(set(ac[strict_m].tolist())):
        cm = strict_m & (ac == cid)
        if np.sum(cm) >= 5 and np.std(eol_dq[cm]) > 1e-9:
            cond_groups.append((int(cid), str(ds[cm][0]), cm))

    ds_groups = []
    for d in sorted(set(ds[strict_m].tolist())):
        dm = strict_m & (ds == d)
        if np.sum(dm) >= 5 and np.std(eol_dq[dm]) > 1e-9:
            ds_groups.append((d, dm))

    # Filter D1 810 pairs to strictly True-EOL under DQ-Corrected labels
    dq_pairs = [(i, j, d) for (i, j, d) in pairs_810 if (not rc_dq[i]) and (not rc_dq[j]) and eol_dq[i] != eol_dq[j]]

    rows: List[Dict[str, Any]] = []
    for S in PREFIX_GRID:
        a_S = np.asarray(raw_tr[S]["a_S"], dtype=np.float64)
        imp_eol = compute_implied_eol_batch(preds_by_S[S], a_S, S)

        # Within-aging-condition Spearman (primary metric)
        ac_rhos = []
        for _cid, _d, cm in cond_groups:
            if np.std(imp_eol[cm]) > 1e-12:
                rho = float(spearmanr(imp_eol[cm], eol_dq[cm]).statistic)
                if math.isfinite(rho):
                    ac_rhos.append(rho)

        # Within-dataset Spearman (DQ-Corrected & Post-Gap)
        ds_rhos = []
        ds_pg_rhos = []
        for _d, dm in ds_groups:
            if np.std(imp_eol[dm]) > 1e-12:
                r1 = float(spearmanr(imp_eol[dm], eol_dq[dm]).statistic)
                r2 = float(spearmanr(imp_eol[dm], eol_pg[dm]).statistic)
                if math.isfinite(r1):
                    ds_rhos.append(r1)
                if math.isfinite(r2):
                    ds_pg_rhos.append(r2)

        # Early-similar pairs accuracy (DQ-Corrected)
        p_ok = 0
        for i, j, _d in dq_pairs:
            if (imp_eol[i] - imp_eol[j]) * (eol_dq[i] - eol_dq[j]) > 0.0:
                p_ok += 1
        pair_acc = 100.0 * p_ok / max(len(dq_pairs), 1)

        rows.append({
            "arm": arm_name,
            "S": int(S),
            "n_cond_groups_ge5": len(ac_rhos),
            "within_cond_eol_spearman_dq": round(float(np.mean(ac_rhos)), 4) if ac_rhos else float("nan"),
            "n_ds_groups_ge5": len(ds_rhos),
            "within_ds_eol_spearman_dq": round(float(np.mean(ds_rhos)), 4) if ds_rhos else float("nan"),
            "within_ds_eol_spearman_postgap_dq": round(float(np.mean(ds_pg_rhos)), 4) if ds_pg_rhos else float("nan"),
            "n_dq_early_similar_pairs": len(dq_pairs),
            "early_similar_pair_acc_pct_dq": round(pair_acc, 2),
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase PHY-Info: Analytical Physical State & Evolution Path Probe (Pure CPU, Train_578 Only) ===")

    data = load_train578_strictly()
    tr_sp = data["tr_sp"]
    raw_tr = data["raw_tr"]
    ac_ids = tr_sp["aging_condition_id"].numpy()
    datasets = list(tr_sp["dataset"])
    n = len(datasets)

    # 1. Fixed 5-fold Group CV strictly by aging_condition_id
    folds = make_fixed_5fold_group_cv(ac_ids, datasets, N_FOLDS)
    print(f"[CV] 5-fold Group CV on Train_578 (271 aging_condition_id groups): fold val sizes = {[f['n_va'] for f in folds]}")

    # 2. Precompute raw unclipped OLS R* and exact B3 Grams
    r_raw, rm_eff = compute_raw_analytical_r(
        data["v_obs"], data["i_c"], data["u_init"], data["pt_mask"], data["reg_mask"]
    )
    print("[UnitTest] Running causal future-perturbation & middle-cycle permutation checks...")
    unit_receipt = run_hard_unit_tests(data, r_raw, rm_eff)
    print(f"  PASS: {unit_receipt}")

    p0_by_S, p0_bin = build_p0_features_by_S(data)
    M_B3 = build_b3_interp_matrix_fp64()
    grams_by_S = precompute_cell_prefix_b3_grams(tr_sp, raw_tr, M_B3)
    pairs_810 = build_810_early_similar_pairs(tr_sp)

    # 3. Allocate OOF predictions for P0, P1, P2 and P2_perm_mid (5 seeds)
    oof_preds: Dict[str, Dict[int, np.ndarray]] = {
        arm: {S: np.zeros((n, MAX_TARGET_LEN), dtype=np.float64) for S in PREFIX_GRID}
        for arm in ARMS
    }
    oof_perm_preds: Dict[int, Dict[int, np.ndarray]] = {
        sd: {S: np.zeros((n, MAX_TARGET_LEN), dtype=np.float64) for S in PREFIX_GRID}
        for sd in PERM_SEEDS
    }

    fold_audit: List[Dict[str, Any]] = []
    # Stack helper for B3 Gram regression across S in {10,25,50,100}
    def _stack_grams(idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Gs, rs, cs = [], [], []
        for S in PREFIX_GRID:
            G_S, r_S, c_S, val_S = grams_by_S[S]
            sel = idx[val_S[idx]]
            Gs.append(G_S[sel])
            rs.append(r_S[sel])
            cs.append(c_S[sel])
        return np.concatenate(Gs, axis=0), np.concatenate(rs, axis=0), np.concatenate(cs, axis=0)

    for f_info in folds:
        f_id = f_info["fold"]
        tr_idx = f_info["tr_idx"]
        va_idx = f_info["va_idx"]

        # Fit R_max strictly inside fold training split (99.5th percentile of positive R_raw)
        tr_pos = rm_eff[tr_idx] & (r_raw[tr_idx] > 0.0)
        r_max_fold = float(np.percentile(r_raw[tr_idx][tr_pos], 99.5))
        R_star_fold = np.where(rm_eff, np.clip(r_raw, R_MIN_OHM_PER_C, r_max_fold), np.nan)

        # Extract P1 & P2 raw features for each S on fold-bounded R_star_fold
        p1_by_S: Dict[int, np.ndarray] = {}
        p2_by_S: Dict[int, np.ndarray] = {}
        p1_bin = p2_bin = None
        for S in PREFIX_GRID:
            x1, x2, p1_bin, p2_bin = extract_rstar_p1_p2_features(R_star_fold, rm_eff, S)
            p1_by_S[S] = x1
            p2_by_S[S] = x2

        assert p1_bin is not None and p2_bin is not None
        bin_map = {
            "P0": p0_bin,
            "P1": np.concatenate([p0_bin, p1_bin]),
            "P2": np.concatenate([p0_bin, p1_bin, p2_bin]),
        }

        def _assemble_arm(arm_name: str, S: int, idx: np.ndarray) -> np.ndarray:
            if arm_name == "P0":
                return p0_by_S[S][idx]
            if arm_name == "P1":
                return np.concatenate([p0_by_S[S][idx], p1_by_S[S][idx]], axis=1)
            return np.concatenate([p0_by_S[S][idx], p1_by_S[S][idx], p2_by_S[S][idx]], axis=1)

        G_tr, r_tr, c_tr = _stack_grams(tr_idx)

        # Also extract held-out va_idx P2 permutation features for each perm seed
        R_va_fold = R_star_fold[va_idx]
        m_va_fold = rm_eff[va_idx]
        perm_p2_va: Dict[int, Dict[int, np.ndarray]] = {sd: {} for sd in PERM_SEEDS}
        for sd in PERM_SEEDS:
            for S in PREFIX_GRID:
                rp_S, mp_S = permute_middle_cycles_prefix(R_va_fold, m_va_fold, S, seed=sd * 100 + f_id)
                x1_pm, x2_pm, _, _ = extract_rstar_p1_p2_features(rp_S, mp_S, S)
                perm_p2_va[sd][S] = np.concatenate([p0_by_S[S][va_idx], x1_pm, x2_pm], axis=1)

        f_grads = {}
        for arm_name in ARMS:
            # Build training rows aligned with _stack_grams valid mask
            tr_rows_list = []
            for S in PREFIX_GRID:
                val_S = grams_by_S[S][3]
                sel = tr_idx[val_S[tr_idx]]
                tr_rows_list.append(_assemble_arm(arm_name, S, sel))
            X_tr_raw = np.concatenate(tr_rows_list, axis=0)

            ev_raw_list = [_assemble_arm(arm_name, S, va_idx) for S in PREFIX_GRID]
            if arm_name == "P2":
                for sd in PERM_SEEDS:
                    for S in PREFIX_GRID:
                        ev_raw_list.append(perm_p2_va[sd][S])

            X_tr_st, ev_st_list = fit_apply_robust_standardizer(X_tr_raw, ev_raw_list, bin_map[arm_name])
            assert np.all(np.isfinite(X_tr_st))
            for E_st in ev_st_list:
                assert np.all(np.isfinite(E_st))

            W, b, g_inf = solve_b3_ridge_lbfgs(X_tr_st, G_tr, r_tr, c_tr, lambda_ridge=LAMBDA_RIDGE)
            f_grads[arm_name] = g_inf

            for s_idx, S in enumerate(PREFIX_GRID):
                delta_va = (ev_st_list[s_idx] @ W + b[None, :]) @ M_B3
                assert np.all(np.isfinite(delta_va))
                oof_preds[arm_name][S][va_idx] = delta_va

            if arm_name == "P2":
                ptr = len(PREFIX_GRID)
                for sd in PERM_SEEDS:
                    for s_idx, S in enumerate(PREFIX_GRID):
                        delta_pm = (ev_st_list[ptr + s_idx] @ W + b[None, :]) @ M_B3
                        oof_perm_preds[sd][S][va_idx] = delta_pm
                    ptr += len(PREFIX_GRID)

        fold_audit.append({
            "fold": f_id,
            "n_tr": f_info["n_tr"],
            "n_va": f_info["n_va"],
            "n_va_conds": f_info["n_va_conds"],
            "r_max_fold_v_per_c": round(r_max_fold, 6),
            "grad_inf": {k: round(v, 11) for k, v in f_grads.items()},
        })
        print(f"  [Fold {f_id}] n_tr={f_info['n_tr']} n_va={f_info['n_va']} R_max={r_max_fold:.4f} grad_inf={f_grads}")

    # 4. Evaluate P0, P1, P2 and EACH P2_perm_mid seed independently (ZERO Jensen prediction averaging!)
    evals_main = {arm: evaluate_predictions(oof_preds[arm], data, arm_name=arm) for arm in ARMS}
    evals_perm = {sd: evaluate_predictions(oof_perm_preds[sd], data, arm_name=f"P2_perm_{sd}") for sd in PERM_SEEDS}

    # Build phy_info_summary.csv
    summary_rows: List[Dict[str, Any]] = []
    dims_map = {"P0": 107, "P1": 231, "P2": 303, "P2_perm_mid": 303}

    def _add_summary_row(arm_lbl: str, S_lbl: str, ov: Dict[str, Any], macro_ds: Optional[Dict[str, float]],
                         pt_mae: float, cell_mae: float, rc_chg: float, rc_mape: float,
                         cell_chg_std: float = float("nan"), pt_mape_std: float = float("nan")) -> None:
        summary_rows.append({
            "arm": arm_lbl,
            "n_features": dims_map[arm_lbl],
            "S": S_lbl,
            "cell_change_mse": round(ov["cell_change_mse"], 7),
            "cell_change_mse_std": round(cell_chg_std, 7) if math.isfinite(cell_chg_std) else "",
            "point_change_mse": round(ov["point_change_mse"], 7),
            "point_mape_pct": round(ov["point_mape_pct"], 4),
            "point_mape_std": round(pt_mape_std, 4) if math.isfinite(pt_mape_std) else "",
            "cell_mape_pct": round(ov["cell_mape_pct"], 4),
            "point_mae": round(pt_mae, 5) if math.isfinite(pt_mae) else "",
            "cell_mae": round(cell_mae, 5) if math.isfinite(cell_mae) else "",
            "macro_ds_cell_change_mse": round(macro_ds["macro_ds_cell_chg_mse"], 7) if macro_ds else "",
            "macro_ds_point_mape_pct": round(macro_ds["macro_ds_point_mape_pct"], 4) if macro_ds else "",
            "rc_dq_cell_change_mse": round(rc_chg, 7) if math.isfinite(rc_chg) else "",
            "rc_dq_cell_mape_pct": round(rc_mape, 4) if math.isfinite(rc_mape) else "",
        })

    for arm in ARMS:
        ev = evals_main[arm]
        _add_summary_row(
            arm, "ALL_S", ev["pooled"]["overall"], ev["macro_ds"],
            ev["pt_mae"], ev["cell_mae"], ev["rc_cell_chg_mse"], ev["rc_cell_mape_pct"],
        )
        for S in PREFIX_GRID:
            evS = ev["evals_by_S"][S]
            rc_m = data["rc_dq"] & evS["cell"]["valid_chg"]
            _add_summary_row(
                arm, f"S={S}", evS["overall"],
                {"macro_ds_cell_chg_mse": float(np.nanmean([v["cell_change_mse"] for v in evS["by_dataset"].values()])),
                 "macro_ds_point_mape_pct": float(np.nanmean([v["point_mape_pct"] for v in evS["by_dataset"].values()]))},
                float("nan"), float("nan"),
                float(np.mean(evS["cell"]["eq_cell_chg_mse"][rc_m])),
                float(np.mean(evS["cell"]["eq_cell_mape_pct"][rc_m])),
            )

    # Aggregate P2_perm_mid metrics SEPARATELY per permutation seed, then mean +- std
    perm_cell_chg = [evals_perm[sd]["pooled"]["overall"]["cell_change_mse"] for sd in PERM_SEEDS]
    perm_pt_chg = [evals_perm[sd]["pooled"]["overall"]["point_change_mse"] for sd in PERM_SEEDS]
    perm_pt_mape = [evals_perm[sd]["pooled"]["overall"]["point_mape_pct"] for sd in PERM_SEEDS]
    perm_cell_mape = [evals_perm[sd]["pooled"]["overall"]["cell_mape_pct"] for sd in PERM_SEEDS]
    perm_pt_mae = [evals_perm[sd]["pt_mae"] for sd in PERM_SEEDS]
    perm_cell_mae = [evals_perm[sd]["cell_mae"] for sd in PERM_SEEDS]
    perm_mds_chg = [evals_perm[sd]["macro_ds"]["macro_ds_cell_chg_mse"] for sd in PERM_SEEDS]
    perm_mds_mape = [evals_perm[sd]["macro_ds"]["macro_ds_point_mape_pct"] for sd in PERM_SEEDS]
    perm_rc_chg = [evals_perm[sd]["rc_cell_chg_mse"] for sd in PERM_SEEDS]
    perm_rc_mape = [evals_perm[sd]["rc_cell_mape_pct"] for sd in PERM_SEEDS]

    _add_summary_row(
        "P2_perm_mid", "ALL_S",
        {
            "cell_change_mse": float(np.mean(perm_cell_chg)),
            "point_change_mse": float(np.mean(perm_pt_chg)),
            "point_mape_pct": float(np.mean(perm_pt_mape)),
            "cell_mape_pct": float(np.mean(perm_cell_mape)),
        },
        {
            "macro_ds_cell_chg_mse": float(np.mean(perm_mds_chg)),
            "macro_ds_point_mape_pct": float(np.mean(perm_mds_mape)),
        },
        float(np.mean(perm_pt_mae)), float(np.mean(perm_cell_mae)),
        float(np.mean(perm_rc_chg)), float(np.mean(perm_rc_mape)),
        cell_chg_std=float(np.std(perm_cell_chg)),
        pt_mape_std=float(np.std(perm_pt_mape)),
    )
    for S in PREFIX_GRID:
        s_cc = [evals_perm[sd]["evals_by_S"][S]["overall"]["cell_change_mse"] for sd in PERM_SEEDS]
        s_pc = [evals_perm[sd]["evals_by_S"][S]["overall"]["point_change_mse"] for sd in PERM_SEEDS]
        s_pm = [evals_perm[sd]["evals_by_S"][S]["overall"]["point_mape_pct"] for sd in PERM_SEEDS]
        s_cm = [evals_perm[sd]["evals_by_S"][S]["overall"]["cell_mape_pct"] for sd in PERM_SEEDS]
        s_mds_cc = [float(np.nanmean([v["cell_change_mse"] for v in evals_perm[sd]["evals_by_S"][S]["by_dataset"].values()])) for sd in PERM_SEEDS]
        s_mds_pm = [float(np.nanmean([v["point_mape_pct"] for v in evals_perm[sd]["evals_by_S"][S]["by_dataset"].values()])) for sd in PERM_SEEDS]
        s_rc_cc = [float(np.mean(evals_perm[sd]["evals_by_S"][S]["cell"]["eq_cell_chg_mse"][data["rc_dq"] & evals_perm[sd]["evals_by_S"][S]["cell"]["valid_chg"]])) for sd in PERM_SEEDS]
        s_rc_cm = [float(np.mean(evals_perm[sd]["evals_by_S"][S]["cell"]["eq_cell_mape_pct"][data["rc_dq"] & evals_perm[sd]["evals_by_S"][S]["cell"]["valid_chg"]])) for sd in PERM_SEEDS]
        _add_summary_row(
            "P2_perm_mid", f"S={S}",
            {
                "cell_change_mse": float(np.mean(s_cc)),
                "point_change_mse": float(np.mean(s_pc)),
                "point_mape_pct": float(np.mean(s_pm)),
                "cell_mape_pct": float(np.mean(s_cm)),
            },
            {"macro_ds_cell_chg_mse": float(np.mean(s_mds_cc)), "macro_ds_point_mape_pct": float(np.mean(s_mds_pm))},
            float("nan"), float("nan"),
            float(np.mean(s_rc_cc)), float(np.mean(s_rc_cm)),
            cell_chg_std=float(np.std(s_cc)), pt_mape_std=float(np.std(s_pm)),
        )

    _write_csv(OUT_DIR / "phy_info_summary.csv", summary_rows)

    # 5. By-dataset CSV
    by_ds_rows: List[Dict[str, Any]] = []
    for ds in DATASET_ORDER:
        row: Dict[str, Any] = {"dataset": ds, "n_cells": evals_main["P0"]["pooled"]["by_dataset"][ds]["n_cells"]}
        for arm in ARMS:
            bd = evals_main[arm]["pooled"]["by_dataset"][ds]
            row[f"{arm}_cell_chg_mse"] = round(bd["cell_change_mse"], 7)
            row[f"{arm}_pt_mape_pct"] = round(bd["point_mape_pct"], 4)
        pm_cc = [evals_perm[sd]["pooled"]["by_dataset"][ds]["cell_change_mse"] for sd in PERM_SEEDS]
        pm_pm = [evals_perm[sd]["pooled"]["by_dataset"][ds]["point_mape_pct"] for sd in PERM_SEEDS]
        row["P2_perm_mid_cell_chg_mse"] = round(float(np.mean(pm_cc)), 7)
        row["P2_perm_mid_pt_mape_pct"] = round(float(np.mean(pm_pm)), 4)
        row["P1_vs_P0_rel_pct"] = round(
            100.0 * (row["P0_cell_chg_mse"] - row["P1_cell_chg_mse"]) / max(row["P0_cell_chg_mse"], 1e-12), 2
        )
        row["P2_vs_P1_rel_pct"] = round(
            100.0 * (row["P1_cell_chg_mse"] - row["P2_cell_chg_mse"]) / max(row["P1_cell_chg_mse"], 1e-12), 2
        )
        by_ds_rows.append(row)
    _write_csv(OUT_DIR / "phy_info_by_dataset.csv", by_ds_rows)

    # 6. Horizons CSV (P0, P1, P2, plus mean of P2_perm_mid per-seed metrics)
    hrz_rows_all: List[Dict[str, Any]] = []
    for arm in ARMS:
        hrz_rows_all.extend(evals_main[arm]["horizon_rows"])
    # Aggregate permutation horizon rows
    perm_hrz_list = [evals_perm[sd]["horizon_rows"] for sd in PERM_SEEDS]
    for r_idx in range(len(perm_hrz_list[0])):
        tmpl = dict(perm_hrz_list[0][r_idx])
        tmpl["arm"] = "P2_perm_mid"
        for k in ("total_mse", "between_bias_mse", "within_demeaned_mse", "between_share_pct",
                  "max_abs_domain_bias", "within_spearman_macro", "within_spearman_pooled"):
            vals = [float(ph[r_idx][k]) for ph in perm_hrz_list]
            if all(math.isfinite(v) for v in vals):
                tmpl[k] = round(float(np.mean(vals)), 7 if "mse" in k else 4)
        hrz_rows_all.append(tmpl)
    _write_csv(OUT_DIR / "phy_info_horizons.csv", hrz_rows_all)

    # 7. Within-condition & within-dataset DQ-Corrected EOL ranking CSV
    eol_rows: List[Dict[str, Any]] = []
    for arm in ARMS:
        eol_rows.extend(evaluate_eol_ranking_dq(oof_preds[arm], data, pairs_810, arm_name=arm))
    perm_eol_list = [evaluate_eol_ranking_dq(oof_perm_preds[sd], data, pairs_810, arm_name="P2_perm_mid") for sd in PERM_SEEDS]
    for r_idx in range(len(perm_eol_list[0])):
        tmpl = dict(perm_eol_list[0][r_idx])
        for k in ("within_cond_eol_spearman_dq", "within_ds_eol_spearman_dq",
                  "within_ds_eol_spearman_postgap_dq", "early_similar_pair_acc_pct_dq"):
            vals = [float(pe[r_idx][k]) for pe in perm_eol_list]
            if all(math.isfinite(v) for v in vals):
                tmpl[k] = round(float(np.mean(vals)), 4 if "spearman" in k else 2)
        eol_rows.append(tmpl)
    _write_csv(OUT_DIR / "phy_info_eol_ranking.csv", eol_rows)

    # 8. Paired Cluster Bootstrap (10,000 resamples over aging_condition_id clusters)
    boot_rows: List[Dict[str, Any]] = []

    def _run_boot(comp_name: str, S_lbl: str, c_ref: Dict[str, Any], c_arm: Dict[str, Any]) -> None:
        m_v = c_ref["valid_chg"] & c_arm["valid_chg"]
        m_a = (c_ref["ape_pts"] > 0) & (c_arm["ape_pts"] > 0)
        specs = [
            ("cell_change_mse", c_ref["eq_cell_chg_mse"], c_arm["eq_cell_chg_mse"], None, m_v),
            ("point_change_mse", c_ref["pt_cell_chg_mse"], c_arm["pt_cell_chg_mse"], c_ref["n_mdec"], m_v),
            ("point_mape_pct", c_ref["pt_cell_mape_pct"], c_arm["pt_cell_mape_pct"], c_ref["ape_pts"], m_a),
        ]
        for mname, r_v, a_v, w_v, m_sel in specs:
            wt = None if w_v is None else w_v[m_sel]
            b = paired_cluster_bootstrap(r_v[m_sel], a_v[m_sel], ac_ids[m_sel], weights=wt, n_boot=10000, seed=2026)
            boot_rows.append({
                "comparison": comp_name,
                "S": S_lbl,
                "metric": mname,
                "n_cells": b["n_cells"],
                "n_clusters": b["n_clusters"],
                "ref_mean": round(b["a1_mean"], 7),
                "arm_mean": round(b["arm_mean"], 7),
                "paired_diff": round(b["paired_diff_mean"], 7),
                "rel_imp_pct": round(b["rel_imp_pct"], 3),
                "ci95_diff_lo": round(b["ci_95_lo"], 7),
                "ci95_diff_hi": round(b["ci_95_hi"], 7),
                "ci95_rel_lo_pct": round(b["rel_ci_95_lo_pct"], 3),
                "ci95_rel_hi_pct": round(b["rel_ci_95_hi_pct"], 3),
                "prob_positive_pct": round(b["prob_positive_pct"], 2),
                "improved_cell_pct": round(b["improved_cell_pct"], 2),
            })

    for comp, ref_arm, tgt_arm in (("P1_vs_P0", "P0", "P1"), ("P2_vs_P1", "P1", "P2"), ("P2_vs_P0", "P0", "P2")):
        _run_boot(comp, "ALL_S", evals_main[ref_arm]["pooled"]["cell"], evals_main[tgt_arm]["pooled"]["cell"])
        for S in PREFIX_GRID:
            _run_boot(comp, f"S={S}", evals_main[ref_arm]["evals_by_S"][S]["cell"], evals_main[tgt_arm]["evals_by_S"][S]["cell"])

    # For P2_vs_P2_perm_mid: run bootstrap PER permutation seed (no Jensen pred-averaging!), then summarize mean +- std
    for S_lbl, getter in [("ALL_S", lambda ev: ev["pooled"]["cell"])] + [
        (f"S={S}", lambda ev, s=S: ev["evals_by_S"][s]["cell"]) for S in PREFIX_GRID
    ]:
        c_p2 = getter(evals_main["P2"])
        for mname, key_arr, key_wt, use_a in (
            ("cell_change_mse", "eq_cell_chg_mse", None, False),
            ("point_change_mse", "pt_cell_chg_mse", "n_mdec", False),
            ("point_mape_pct", "pt_cell_mape_pct", "ape_pts", True),
        ):
            per_seed_b = []
            for sd in PERM_SEEDS:
                c_pm = getter(evals_perm[sd])
                m_sel = ((c_pm["ape_pts"] > 0) & (c_p2["ape_pts"] > 0)) if use_a else (c_pm["valid_chg"] & c_p2["valid_chg"])
                wt = None if key_wt is None else c_pm[key_wt][m_sel]
                per_seed_b.append(
                    paired_cluster_bootstrap(c_pm[key_arr][m_sel], c_p2[key_arr][m_sel], ac_ids[m_sel], weights=wt, n_boot=10000, seed=2026)
                )
            boot_rows.append({
                "comparison": "P2_vs_P2_perm_mid",
                "S": S_lbl,
                "metric": mname,
                "n_cells": per_seed_b[0]["n_cells"],
                "n_clusters": per_seed_b[0]["n_clusters"],
                "ref_mean": round(float(np.mean([b["a1_mean"] for b in per_seed_b])), 7),
                "arm_mean": round(per_seed_b[0]["arm_mean"], 7),
                "paired_diff": round(float(np.mean([b["paired_diff_mean"] for b in per_seed_b])), 7),
                "rel_imp_pct": round(float(np.mean([b["rel_imp_pct"] for b in per_seed_b])), 3),
                "ci95_diff_lo": round(float(np.mean([b["ci_95_lo"] for b in per_seed_b])), 7),
                "ci95_diff_hi": round(float(np.mean([b["ci_95_hi"] for b in per_seed_b])), 7),
                "ci95_rel_lo_pct": round(float(np.mean([b["rel_ci_95_lo_pct"] for b in per_seed_b])), 3),
                "ci95_rel_hi_pct": round(float(np.mean([b["rel_ci_95_hi_pct"] for b in per_seed_b])), 3),
                "prob_positive_pct": round(float(np.mean([b["prob_positive_pct"] for b in per_seed_b])), 2),
                "improved_cell_pct": round(float(np.mean([b["improved_cell_pct"] for b in per_seed_b])), 2),
            })

    _write_csv(OUT_DIR / "phy_info_paired_bootstrap.csv", boot_rows)

    elapsed_s = time.perf_counter() - t0
    audit_obj = {
        "phase": "PHY-Info",
        "device": "cpu_only",
        "train_n_cells": n,
        "train_ordered_id_sha256": data["train_sha256"],
        "val_accessed": False,
        "test_accessed": False,
        "n_folds": N_FOLDS,
        "group_key": "aging_condition_id",
        "n_unique_aging_conditions": int(len(set(ac_ids.tolist()))),
        "r_min_ohm_per_c": R_MIN_OHM_PER_C,
        "lambda_ridge": LAMBDA_RIDGE,
        "perm_seeds": list(PERM_SEEDS),
        "feature_dims": dims_map,
        "unit_tests": unit_receipt,
        "folds": fold_audit,
        "elapsed_sec": round(elapsed_s, 2),
    }
    write_strict_json(OUT_DIR / "phy_info_audit.json", audit_obj)

    print("\n=== Phase PHY-Info Overall Summary (5-Fold Group CV on Train_578) ===")
    for r in summary_rows:
        if r["S"] == "ALL_S":
            print(
                f"  {r['arm']:11s} (d={r['n_features']:3d}): CellChg={r['cell_change_mse']:.7f}"
                f" PtChg={r['point_change_mse']:.7f} PtMAPE={r['point_mape_pct']:.4f}%"
                f" MacroDS={r['macro_ds_cell_change_mse']:.7f} RC_DQ={r['rc_dq_cell_change_mse']:.7f}"
            )
    print("\n=== Paired Cluster Bootstrap (ALL_S, cell_change_mse) ===")
    for r in boot_rows:
        if r["S"] == "ALL_S" and r["metric"] == "cell_change_mse":
            print(
                f"  {r['comparison']:18s}: ref={r['ref_mean']:.7f} arm={r['arm_mean']:.7f}"
                f" diff={r['paired_diff']:+.7f} ({r['rel_imp_pct']:+.2f}%)"
                f" CI=[{r['ci95_rel_lo_pct']:+.2f}%, {r['ci95_rel_hi_pct']:+.2f}%] P(>0)={r['prob_positive_pct']:.1f}%"
            )
    print(f"\nCompleted cleanly in {elapsed_s:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
