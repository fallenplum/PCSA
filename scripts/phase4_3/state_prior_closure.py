"""Phase 4-3 Core Module:
1. Unified strictly causal 3-cycle window operator (cycles 1..3 vs S-2..S, zero initial-window coupling in Latest).
2. 78-Dim R0..R4 input matrix with duplicate-information negative control (R4 = Initial + Initial).
3. Fixed-horizon (h=100, 500, 1000) & ALL_FUTURE between/within-domain decomposition + survivor selection bias audit.
4. Strictly leak-free LOSO-9 cross-source prior divergence diagnostic (0 new architectures) for CALCE/Tongji negative transfer.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase4_0.causal_multiprefix_features import (
    COMMON_ANCHOR_NAMES,
    PREFIX_GRID,
    SOH_DYN_NAMES,
    STATIC_NAMES,
)
from scripts.phase4_0.run_phase4_0 import stack_multiprefix_grams
from scripts.phase4_1.part1_feature_attribution import (
    A_VOLT_ICA_NAMES,
    PROTOCOLS,
    fit_predict_shallow_mlp_bmm,
)
from scripts.phase4_2.initial_vs_latest import (
    EXCL_STANFORD2_RWTH,
    INIT_VOLT_ICA_NAMES,
    _extract_single_curve_volt_ica_12d,
)

# ---------------------------------------------------------------------------
# 1. Exact 78-Dim Schema, R0..R4 Negative Control Matrix & Dual-Scaling
# ---------------------------------------------------------------------------

LATEST_3CYC_NAMES: Tuple[str, ...] = tuple(
    f"latest3cyc_{nm.replace('_late', '')}" for nm in A_VOLT_ICA_NAMES
)
BASE_30D_NAMES: Tuple[str, ...] = tuple(COMMON_ANCHOR_NAMES) + tuple(STATIC_NAMES) + tuple(SOH_DYN_NAMES)
ALL_78D_NAMES: Tuple[str, ...] = BASE_30D_NAMES + INIT_VOLT_ICA_NAMES + LATEST_3CYC_NAMES
assert len(BASE_30D_NAMES) == 30 and len(ALL_78D_NAMES) == 78

# Prohibited: no B-group features, no unstable diffs/ratios
_FORBIDDEN_SUBSTRINGS = ("_dpk_", "l2_shift", "_delta", "_rel_change", "dv_mean", "dv_rms", "dv_std", "v_slope")
for _nm in INIT_VOLT_ICA_NAMES + LATEST_3CYC_NAMES:
    assert not any(fs in _nm for fs in _FORBIDDEN_SUBSTRINGS), f"Forbidden feature leaked: {_nm}"

ARM_NAMES: Tuple[str, ...] = ("R0", "R1", "R2", "R3", "R4")
ARM_DESC: Dict[str, str] = {
    "R0": "P-SOH",
    "R1": "Initial (1..3)",
    "R2": "Latest (S-2..S)",
    "R3": "Initial + Latest",
    "R4": "Initial + Initial (NegCtrl)",
}
ARM_ACTIVE_DIMS: Dict[str, int] = {"R0": 0, "R1": 24, "R2": 24, "R3": 48, "R4": 48}

# 7 unique training configs (R0, R3, R4 have d_active=0 or 48, identical under Fixed-Column & Equal-Energy)
UNIQUE_CONFIGS: Tuple[Tuple[str, str], ...] = (
    ("Shared", "R0"),
    ("Shared", "R3"),
    ("Shared", "R4"),
    ("Fixed-Column", "R1"),
    ("Equal-Energy", "R1"),
    ("Fixed-Column", "R2"),
    ("Equal-Energy", "R2"),
)

KEY_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("R1 vs R0", "R0", "R1"),
    ("R2 vs R0", "R0", "R2"),
    ("R2 vs R1", "R1", "R2"),
    ("R3 vs R4", "R4", "R3"),
    ("R4 vs R1", "R1", "R4"),
    ("R3 vs R1", "R1", "R3"),
    ("R3 vs R2", "R2", "R3"),
    ("R3 vs R0", "R0", "R3"),
)


def config_key_for(protocol: str, arm: str) -> Tuple[str, str]:
    if arm in ("R0", "R3", "R4"):
        return ("Shared", arm)
    return (protocol, arm)


# ---------------------------------------------------------------------------
# 2. Unified Strictly Causal 3-Cycle Window Extractor
# ---------------------------------------------------------------------------

def extract_window_volt_ica_24d(
    split_data: Dict[str, Any],
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Unified 24d Voltage/relative-SOC ICA extractor over cycle slice [start_idx:end_idx].

    Strictly accesses ONLY R[:, start_idx:end_idx] and R_mask[:, start_idx:end_idx].
    Zero indirect initial-window coupling, zero access to future cycles or labels.
    """
    assert 0 <= start_idx < end_idx
    R_win = split_data["R"][:, start_idx:end_idx, :, 0, :].numpy().astype(np.float64)
    Rm_win = split_data["R_mask"][:, start_idx:end_idx].numpy()
    n = R_win.shape[0]
    out = np.full((n, 24), np.nan, dtype=np.float64)

    for i in range(n):
        vals: List[float] = []
        for br in (0, 1):
            sub = R_win[i, :, br, :]
            sub_m = Rm_win[i, :, br, :]
            cnt = sub_m.sum(axis=0)
            v_med = np.full((101,), np.nan, dtype=np.float64)
            ok = cnt >= 1
            if np.any(ok):
                arr = np.where(sub_m[:, ok], sub[:, ok], np.nan)
                v_med[ok] = np.nanmedian(arr, axis=0)
            vals.extend(_extract_single_curve_volt_ica_12d(v_med))
        out[i] = np.asarray(vals, dtype=np.float64)
    return out


def extract_initial_3cyc_24d(split_data: Dict[str, Any]) -> np.ndarray:
    """Cycles 1..3 (0-indexed slice 0:3)."""
    return extract_window_volt_ica_24d(split_data, 0, 3)


def extract_latest_3cyc_24d(split_data: Dict[str, Any], S: int) -> np.ndarray:
    """Cycles S-2..S (0-indexed slice S-3:S) with zero access to cycles < S-2 or > S."""
    assert S >= 3
    return extract_window_volt_ica_24d(split_data, S - 3, S)


def attach_unified_3cyc_blocks(
    split_data: Dict[str, Any],
    raw_by_S: Dict[int, Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Attach `init_3cyc` (cycles 1..3) and `latest_3cyc` (cycles S-2..S) onto raw_by_S."""
    init_24d = extract_initial_3cyc_24d(split_data)
    out: Dict[int, Dict[str, Any]] = {}
    for S, d in raw_by_S.items():
        d_new = dict(d)
        d_new["init_3cyc"] = init_24d
        d_new["latest_3cyc"] = extract_latest_3cyc_24d(split_data, S)
        out[S] = d_new
    return out


# ---------------------------------------------------------------------------
# 3. Train-Only Standardization, R0..R4 Assembly & Energy Verification
# ---------------------------------------------------------------------------

def fit_transform_r_base(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit prefix medians & pooled train std strictly on tr_idx; return unscaled z-scores for R0..R4 assembly."""
    n_tr = raw_tr_by_S[PREFIX_GRID[0]]["static"].shape[0]
    n_ev = raw_ev_by_S[PREFIX_GRID[0]]["static"].shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    def _fit_std(bname: str, scale_inv_sqrt: bool) -> Tuple[np.ndarray, Dict[int, np.ndarray], np.ndarray, np.ndarray]:
        d = raw_tr_by_S[PREFIX_GRID[0]][bname].shape[1]
        raw_stack = np.concatenate([raw_tr_by_S[S][bname][tr_sel] for S in PREFIX_GRID], axis=0)
        g_med = np.array(
            [
                float(np.median(raw_stack[np.isfinite(raw_stack[:, j]), j]))
                if np.any(np.isfinite(raw_stack[:, j]))
                else 0.0
                for j in range(d)
            ],
            dtype=np.float64,
        )
        tr_imp_S: Dict[int, np.ndarray] = {}
        ev_imp_S: Dict[int, np.ndarray] = {}
        for S in PREFIX_GRID:
            at = np.array(raw_tr_by_S[S][bname][tr_sel], dtype=np.float64, copy=True)
            ae = np.array(raw_ev_by_S[S][bname][ev_sel], dtype=np.float64, copy=True)
            for j in range(d):
                fin = np.isfinite(at[:, j])
                ms = float(np.median(at[fin, j])) if np.any(fin) else g_med[j]
                at[:, j] = np.where(fin, at[:, j], ms)
                ae[:, j] = np.where(np.isfinite(ae[:, j]), ae[:, j], ms)
            tr_imp_S[S] = at
            ev_imp_S[S] = ae

        st = np.concatenate([tr_imp_S[S] for S in PREFIX_GRID], axis=0)
        mu = np.mean(st, axis=0)
        sd = np.std(st, axis=0)
        fac = (1.0 / math.sqrt(float(d))) if (scale_inv_sqrt and d > 0) else 1.0

        def _tx(arr: np.ndarray) -> np.ndarray:
            out = np.zeros_like(arr)
            for j in range(d):
                if sd[j] > 1e-8:
                    out[:, j] = ((arr[:, j] - mu[j]) / sd[j]) * fac
            return out

        return _tx(st), {S: _tx(ev_imp_S[S]) for S in PREFIX_GRID}, mu, sd

    comm_tr, comm_ev, _, _ = _fit_std("common_anchor", True)
    stat_tr, stat_ev, _, _ = _fit_std("static", True)
    soh_tr, soh_ev, _, _ = _fit_std("soh_dyn", True)
    init_tr, init_ev, mu_init, sd_init = _fit_std("init_3cyc", False)
    late_tr, late_ev, mu_late, sd_late = _fit_std("latest_3cyc", False)

    base30_tr = np.concatenate([comm_tr, stat_tr, soh_tr], axis=1)
    base30_ev = {S: np.concatenate([comm_ev[S], stat_ev[S], soh_ev[S]], axis=1) for S in PREFIX_GRID}
    return {
        "base30_tr": base30_tr,
        "base30_ev": base30_ev,
        "init_z_tr": init_tr,
        "init_z_ev": init_ev,
        "late_z_tr": late_tr,
        "late_z_ev": late_ev,
        "mu_init": mu_init,
        "sd_init": sd_init,
        "mu_late": mu_late,
        "sd_late": sd_late,
    }


def assemble_78d_arm(
    base_bundle: Dict[str, Any],
    protocol: str,
    arm: str,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Assemble exact 78d matrix for R0..R4 under Fixed-Column (1/sqrt(48)) or Equal-Energy (1/sqrt(d_active))."""
    d_act = ARM_ACTIVE_DIMS[arm]
    if d_act == 0:
        scale = 0.0
    elif protocol in ("Fixed-Column", "Shared") and (protocol == "Fixed-Column" or arm in ("R0", "R3", "R4")):
        scale = 1.0 / math.sqrt(48.0)
    elif protocol == "Equal-Energy":
        scale = 1.0 / math.sqrt(float(d_act))
    else:
        raise ValueError((protocol, arm))

    def _build_slots(init_z: np.ndarray, late_z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z0 = np.zeros_like(init_z)
        if arm == "R0":
            return z0, z0
        if arm == "R1":
            return init_z * scale, z0
        if arm == "R2":
            return z0, late_z * scale
        if arm == "R3":
            return init_z * scale, late_z * scale
        if arm == "R4":
            return init_z * scale, init_z * scale
        raise ValueError(arm)

    sA_tr, sB_tr = _build_slots(base_bundle["init_z_tr"], base_bundle["late_z_tr"])
    X_tr = np.concatenate([base_bundle["base30_tr"], sA_tr, sB_tr], axis=1)

    X_ev: Dict[int, np.ndarray] = {}
    for S in PREFIX_GRID:
        sA_e, sB_e = _build_slots(base_bundle["init_z_ev"][S], base_bundle["late_z_ev"][S])
        X_ev[S] = np.concatenate([base_bundle["base30_ev"][S], sA_e, sB_e], axis=1)
    return X_tr, X_ev


def measure_r_block_energies(
    X_stack: np.ndarray,
    protocol: str,
    arm: str,
    *,
    scope: str,
    split_or_fold: str,
    S_lbl: str = "ALL_S",
) -> Dict[str, Any]:
    """Measure empirical E[||x_block||_2^2] across all 5 sub-blocks of the 78d slot."""
    d_act = ARM_ACTIVE_DIMS[arm]
    e_comm = float(np.mean(np.sum(X_stack[:, 0:4] ** 2, axis=1)))
    e_stat = float(np.mean(np.sum(X_stack[:, 4:8] ** 2, axis=1)))
    e_soh = float(np.mean(np.sum(X_stack[:, 8:30] ** 2, axis=1)))
    e_slotA = float(np.mean(np.sum(X_stack[:, 30:54] ** 2, axis=1)))
    e_slotB = float(np.mean(np.sum(X_stack[:, 54:78] ** 2, axis=1)))

    if arm == "R0":
        e_act, e_inact = 0.0, e_slotA + e_slotB
    elif arm == "R1":
        e_act, e_inact = e_slotA, e_slotB
    elif arm == "R2":
        e_act, e_inact = e_slotB, e_slotA
    else:
        e_act, e_inact = e_slotA + e_slotB, 0.0

    assert e_inact == 0.0, f"Inactive masked cols non-zero energy for {arm}: {e_inact}"
    e_tot = float(np.mean(np.sum(X_stack * X_stack, axis=1)))

    if d_act == 0:
        theo = 0.0
    elif protocol == "Fixed-Column":
        theo = float(d_act) / 48.0
    else:
        theo = 1.0

    return {
        "scope": scope,
        "split_or_fold": split_or_fold,
        "protocol": protocol,
        "arm": arm,
        "d_active_curve": d_act,
        "S": S_lbl,
        "common_anchor_4d_energy": round(e_comm, 5),
        "static_4d_energy": round(e_stat, 5),
        "soh_dyn_22d_energy": round(e_soh, 5),
        "slotA_24d_energy": round(e_slotA, 5),
        "slotB_24d_energy": round(e_slotB, 5),
        "curve_active_energy": round(e_act, 5),
        "curve_inactive_energy": round(e_inact, 5),
        "total_78d_energy": round(e_tot, 5),
        "curve_theoretical_energy": round(theo, 5),
        "empirical_over_theoretical_ratio": round(e_act / theo, 4) if theo > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# 4. Fixed-Horizon (h = 100, 500, 1000) & ALL_FUTURE Decomposition + Selection Bias
# ---------------------------------------------------------------------------

def run_fixed_horizon_decomposition(
    tr_sp: Dict[str, Any],
    clusters_tr: np.ndarray,
    lodo_oof_delta: Dict[Tuple[Tuple[str, str], int, int], np.ndarray],
    unique_tr_ds: List[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute fixed-horizon (h=100, 500, 1000) + ALL_FUTURE between/within-domain decomposition & selection bias audit."""
    decomp_rows: List[Dict[str, Any]] = []
    ds_horizon_rows: List[Dict[str, Any]] = []

    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy()
    eol_all = tr_sp["eol_cycle_number"].numpy()
    ds_arr = np.asarray(tr_sp["dataset"])
    n_tr = len(ds_arr)
    excl_set = set(EXCL_STANFORD2_RWTH)

    for S in PREFIX_GRID:
        # Prepare both fixed horizons h=100, 500, 1000 AND ALL_FUTURE
        targets: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for h in (100, 500, 1000):
            c = S + h
            if c <= y_all.shape[1]:
                valid_h = (c <= eol_all) & lv_all[:, S - 1] & lv_all[:, c - 1]
                y_true_h = np.where(valid_h, y_all[:, c - 1] - y_all[:, S - 1], np.nan)
            else:
                valid_h = np.zeros(n_tr, dtype=bool)
                y_true_h = np.full(n_tr, np.nan, dtype=np.float64)
            targets.append((f"h={h}", valid_h, y_true_h))

        # Historical mean future delta_SOH at S
        valid_all = np.zeros(n_tr, dtype=bool)
        y_true_all = np.full(n_tr, np.nan, dtype=np.float64)
        fut_c_by_i: List[Optional[np.ndarray]] = [None] * n_tr
        for i in range(n_tr):
            eol_i = int(eol_all[i])
            vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
            fut_c = vc[vc > S]
            if len(fut_c) > 0 and bool(lv_all[i, S - 1]):
                valid_all[i] = True
                y_true_all[i] = float(np.mean(y_all[i, fut_c - 1] - y_all[i, S - 1]))
                fut_c_by_i[i] = fut_c
        targets.append(("ALL_FUTURE", valid_all, y_true_all))

        for h_lbl, valid_m, y_true in targets:
            # Record sample selection bias string per (S, h_lbl)
            ds_surv = []
            for d in unique_tr_ds:
                n_d_tot = int(np.sum(ds_arr == d))
                n_d_val = int(np.sum(valid_m & (ds_arr == d)))
                if n_d_val > 0:
                    ds_surv.append(f"{d}:{n_d_val}/{n_d_tot}")
            surv_summary = ", ".join(ds_surv)

            for proto_log in PROTOCOLS:
                for arm in ARM_NAMES:
                    ck = config_key_for(proto_log, arm)
                    d_mean = 0.5 * (lodo_oof_delta[(ck, 42, S)] + lodo_oof_delta[(ck, 2024, S)])
                    if h_lbl.startswith("h="):
                        h_val = int(h_lbl.split("=")[1])
                        y_pred = np.where(valid_m, d_mean[:, h_val - 1], np.nan)
                    else:
                        y_pred = np.full(n_tr, np.nan, dtype=np.float64)
                        for i in range(n_tr):
                            if valid_m[i]:
                                fut_c = fut_c_by_i[i]
                                y_pred[i] = float(np.mean(d_mean[i, fut_c - S - 1]))

                    for sub_lbl, excl in (("ALL_VALID_DS", ()), ("EXCL_STANFORD2_RWTH", excl_set)):
                        sub_mask = valid_m & (~np.isin(ds_arr, list(excl)))
                        n_val = int(np.sum(sub_mask))
                        if n_val == 0:
                            continue
                        n_clust = int(len(set(clusters_tr[sub_mask].tolist())))
                        val_ds_list = sorted(set(ds_arr[sub_mask].tolist()))

                        yp_s = y_pred[sub_mask]
                        yt_s = y_true[sub_mask]
                        tot_mse = float(np.mean((yp_s - yt_s) ** 2))

                        between_sq = 0.0
                        within_sq = 0.0
                        abs_biases: List[float] = []
                        rhos: List[float] = []
                        rho_wts: List[int] = []

                        for d in val_ds_list:
                            m_d = sub_mask & (ds_arr == d)
                            n_d = int(np.sum(m_d))
                            pd_arr = y_pred[m_d]
                            td_arr = y_true[m_d]
                            b_d = float(np.mean(pd_arr) - np.mean(td_arr))
                            w_d = (pd_arr - np.mean(pd_arr)) - (td_arr - np.mean(td_arr))
                            between_sq += n_d * (b_d * b_d)
                            within_sq += float(np.sum(w_d * w_d))
                            abs_biases.append(abs(b_d))

                            if n_d >= 5 and np.std(pd_arr) > 1e-12 and np.std(td_arr) > 1e-12:
                                rho_d = float(spearmanr(pd_arr, td_arr).statistic)
                                if math.isfinite(rho_d):
                                    rhos.append(rho_d)
                                    rho_wts.append(n_d)

                            if (
                                sub_lbl == "ALL_VALID_DS"
                                and proto_log == "Equal-Energy"
                                and S in (10, 100)
                                and h_lbl in ("h=100", "h=500", "h=1000")
                            ):
                                ds_horizon_rows.append({
                                    "row_type": "DS_HORIZON",
                                    "subset": "ALL_VALID_DS",
                                    "S": S,
                                    "horizon": h_lbl,
                                    "protocol": proto_log,
                                    "arm": arm,
                                    "target_dataset": d,
                                    "n_valid_cells": n_d,
                                    "n_valid_clusters": int(len(set(clusters_tr[m_d].tolist()))),
                                    "n_valid_datasets": 1,
                                    "n_rho_datasets": 1 if (n_d >= 5) else 0,
                                    "total_chg_mse": round(float(np.mean((pd_arr - td_arr) ** 2)), 7),
                                    "between_bias_mse": round(b_d * b_d, 7),
                                    "within_demeaned_mse": round(float(np.mean(w_d * w_d)), 7),
                                    "between_share_pct": round(100.0 * (b_d * b_d) / max(float(np.mean((pd_arr - td_arr) ** 2)), 1e-12), 2),
                                    "macro_between_abs_bias": round(b_d, 6),  # signed bias for DS_HORIZON!
                                    "within_spearman_macro": round(float(spearmanr(pd_arr, td_arr).statistic), 4) if (n_d >= 5 and np.std(pd_arr) > 1e-12 and np.std(td_arr) > 1e-12) else float("nan"),
                                    "within_spearman_cell_wt": float("nan"),
                                    "survivors_by_dataset": f"true_mean={np.mean(td_arr):.5f};pred_mean={np.mean(pd_arr):.5f}",
                                })

                        between_mse = between_sq / float(n_val)
                        within_mse = within_sq / float(n_val)
                        # Exact algebraic identity check
                        assert abs((between_mse + within_mse) - tot_mse) < 1e-10, (between_mse, within_mse, tot_mse)

                        rho_macro = float(np.mean(rhos)) if rhos else float("nan")
                        rho_wt = float(np.average(rhos, weights=rho_wts)) if rhos else float("nan")
                        decomp_rows.append({
                            "row_type": "AGG_HORIZON",
                            "subset": sub_lbl,
                            "S": S,
                            "horizon": h_lbl,
                            "protocol": proto_log,
                            "arm": arm,
                            "target_dataset": sub_lbl,
                            "n_valid_cells": n_val,
                            "n_valid_clusters": n_clust,
                            "n_valid_datasets": len(val_ds_list),
                            "n_rho_datasets": len(rhos),
                            "total_chg_mse": round(tot_mse, 7),
                            "between_bias_mse": round(between_mse, 7),
                            "within_demeaned_mse": round(within_mse, 7),
                            "between_share_pct": round(100.0 * between_mse / max(tot_mse, 1e-12), 2),
                            "macro_between_abs_bias": round(float(np.mean(abs_biases)), 6),
                            "within_spearman_macro": round(rho_macro, 4) if math.isfinite(rho_macro) else float("nan"),
                            "within_spearman_cell_wt": round(rho_wt, 4) if math.isfinite(rho_wt) else float("nan"),
                            "survivors_by_dataset": surv_summary if (proto_log == "Equal-Energy" and arm == "R0" and sub_lbl == "ALL_VALID_DS") else "",
                        })

    return decomp_rows, ds_horizon_rows


# ---------------------------------------------------------------------------
# 5. Strictly Leak-Free Cross-Source Prior Divergence Diagnostic (LOSO-9 R1)
# ---------------------------------------------------------------------------

def _cell_chg_mse_at_S(
    delta_pred: np.ndarray,
    split_data: Dict[str, Any],
    S: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-cell Change MSE and n_mdec strictly for valid future cycles > S."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = y_all.shape[0]
    chg_mse = np.full(n, np.nan, dtype=np.float64)
    n_mdec = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if not bool(lv_all[i, S - 1]):
            continue
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > S]
        if len(fut_c) == 0:
            continue
        yt_chg = y_all[i, fut_c - 1] - y_all[i, S - 1]
        yp_chg = delta_pred[i, fut_c - S - 1]
        chg_mse[i] = float(np.mean((yp_chg - yt_chg) ** 2))
        n_mdec[i] = len(fut_c)
    return chg_mse, n_mdec


def run_cross_source_prior_divergence(
    tr_sp: Dict[str, Any],
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    grams_tr_by_S: Dict[int, Dict[str, Any]],
    M_B3: np.ndarray,
    lodo_unique_mean: Dict[Tuple[Tuple[str, str], Any], Dict[str, Any]],
    lodo_oof_delta: Dict[Tuple[Tuple[str, str], int, int], np.ndarray],
    unique_tr_ds: List[str],
) -> List[Dict[str, Any]]:
    """Evaluate 9 strictly leak-free LOSO-9 R1 source-combination models on every held-out target domain.

    Uses the 45 unordered pairs {ds_a, ds_b} so EVERY sub-model evaluated on target domain T
    was trained on 8 domains excluding BOTH T and one left-out source s_m (100% blind to T).
    Computes strictly pre-test observable divergence / prior-distance scores (0 target labels used!)
    and tests early-warning correlation/AUROC against actual LODO negative transfer (R1 - R0).
    """
    ds_arr = np.asarray(tr_sp["dataset"])
    fnames = list(tr_sp["file_name"])
    n_tr = len(ds_arr)
    n_ds = len(unique_tr_ds)

    # sub_preds[s_leave_idx, cell_i, S_idx, h_idx(0..1000)] stores 2-seed mean Delta_SOH predictions
    sub_preds = np.full((n_ds, n_tr, len(PREFIX_GRID), 1000), np.nan, dtype=np.float64)
    pairs = list(itertools.combinations(range(n_ds), 2))
    assert len(pairs) == 45

    print(f"[Phase 4-3 Cross-Source] Training {len(pairs)} unordered leave-2-out pairs (90 EE-R1 MLPs)...")
    for idx_a, idx_b in pairs:
        ds_a, ds_b = unique_tr_ds[idx_a], unique_tr_ds[idx_b]
        tr_idx = np.where((ds_arr != ds_a) & (ds_arr != ds_b))[0]
        ev_idx = np.where((ds_arr == ds_a) | (ds_arr == ds_b))[0]
        n_ev = len(ev_idx)

        base_b = fit_transform_r_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)
        X_ft, X_fe = assemble_78d_arm(base_b, "Equal-Energy", "R1")
        g_ft = stack_multiprefix_grams(grams_tr_by_S, idx=tr_idx)
        X_ev_st = np.concatenate([X_fe[S] for S in PREFIX_GRID], axis=0)

        k_42 = fit_predict_shallow_mlp_bmm(X_ft, g_ft, X_ev_st, seed=42)
        k_24 = fit_predict_shallow_mlp_bmm(X_ft, g_ft, X_ev_st, seed=2024)
        k_mean = 0.5 * (k_42 + k_24)
        M_1000 = M_B3[:, :1000]

        for idx_s, _S in enumerate(PREFIX_GRID):
            d_1000 = k_mean[idx_s * n_ev : (idx_s + 1) * n_ev] @ M_1000
            loc_a = ds_arr[ev_idx] == ds_a
            loc_b = ds_arr[ev_idx] == ds_b
            # For ds_a, this is the sub-model that left out source ds_b (and is blind to ds_a!)
            sub_preds[idx_b, ev_idx[loc_a], idx_s, :] = d_1000[loc_a]
            # For ds_b, this is the sub-model that left out source ds_a (and is blind to ds_b!)
            sub_preds[idx_a, ev_idx[loc_b], idx_s, :] = d_1000[loc_b]

    # Precompute pre-test R1 - R0 prediction shift + standardized feature distances per LODO fold
    r1_minus_r0_shift = np.zeros(n_tr, dtype=np.float64)
    min_cent_l2 = np.zeros(n_tr, dtype=np.float64)
    mahal_dist = np.zeros(n_tr, dtype=np.float64)
    logreg_entropy = np.zeros(n_tr, dtype=np.float64)

    for S_idx, S in enumerate(PREFIX_GRID):
        d_r0 = 0.5 * (lodo_oof_delta[(("Shared", "R0"), 42, S)][:, :1000] + lodo_oof_delta[(("Shared", "R0"), 2024, S)][:, :1000])
        d_r1 = 0.5 * (lodo_oof_delta[(("Equal-Energy", "R1"), 42, S)][:, :1000] + lodo_oof_delta[(("Equal-Energy", "R1"), 2024, S)][:, :1000])
        r1_minus_r0_shift += np.mean((d_r1 - d_r0) ** 2, axis=1) / float(len(PREFIX_GRID))
    r1_minus_r0_shift = np.sqrt(r1_minus_r0_shift)

    for ds_tgt in unique_tr_ds:
        tr_idx = np.where(ds_arr != ds_tgt)[0]
        ev_idx = np.where(ds_arr == ds_tgt)[0]
        base_f = fit_transform_r_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)
        # Standardized 24d R1 vector (constant across S)
        z_tr_100 = base_f["init_z_tr"][: len(tr_idx)]
        z_ev_100 = base_f["init_z_ev"][100]
        y_src = ds_arr[tr_idx]

        # Regularized Mahalanobis distance to 9-source pooled R1 distribution
        cov = np.cov(z_tr_100, rowvar=False) + 0.1 * np.eye(24)
        inv_cov = np.linalg.inv(cov)
        mu_src = np.mean(z_tr_100, axis=0)
        diff_ev = z_ev_100 - mu_src[None, :]
        mahal_dist[ev_idx] = np.sqrt(np.maximum(np.sum((diff_ev @ inv_cov) * diff_ev, axis=1), 0.0))

        # Nearest source-domain centroid distance in 24d z-space
        src_classes = sorted(set(y_src.tolist()))
        cents = np.stack([np.mean(z_tr_100[y_src == c], axis=0) for c in src_classes], axis=0)
        dists = np.linalg.norm(z_ev_100[:, None, :] - cents[None, :, :], axis=2)
        min_cent_l2[ev_idx] = np.min(dists, axis=1)

        # 9-class source-domain classifier entropy
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
        clf.fit(z_tr_100, y_src)
        probs = np.clip(clf.predict_proba(z_ev_100), 1e-12, 1.0)
        logreg_entropy[ev_idx] = -np.sum(probs * np.log(probs), axis=1)

    # Assemble cross-source prediction std for each cell (using strictly the 9 valid sub-models s != ds(i))
    pred_std_all = np.zeros(n_tr, dtype=np.float64)
    pred_std_h500 = np.zeros(n_tr, dtype=np.float64)
    pred_range_h500 = np.zeros(n_tr, dtype=np.float64)

    for t_idx, ds_tgt in enumerate(unique_tr_ds):
        ev_idx = np.where(ds_arr == ds_tgt)[0]
        keep_src = [m for m in range(n_ds) if m != t_idx]
        # [9, N_ev, 4, 1000]
        arr_t = sub_preds[keep_src][:, ev_idx, :, :]
        assert np.all(np.isfinite(arr_t)), f"Missing sub-model pred for {ds_tgt}"
        std_sh = np.std(arr_t, axis=0)  # [N_ev, 4, 1000]
        pred_std_all[ev_idx] = np.sqrt(np.mean(std_sh * std_sh, axis=(1, 2)))
        # S=100 (idx 3), h=500 (idx 499)
        pred_std_h500[ev_idx] = std_sh[:, 3, 499]
        pred_range_h500[ev_idx] = np.max(arr_t[:, :, 3, 499], axis=0) - np.min(arr_t[:, :, 3, 499], axis=0)

    # Ground-truth LODO outcome (used ONLY post-hoc to evaluate the pre-test early-warning signals!)
    r0_chg = lodo_unique_mean[(("Shared", "R0"), "ALL_S")]["cell"]["eq_cell_chg_mse"]
    r1_chg = lodo_unique_mean[(("Equal-Energy", "R1"), "ALL_S")]["cell"]["eq_cell_chg_mse"]
    neg_delta = r1_chg - r0_chg
    neg_ratio = r1_chg / np.maximum(r0_chg, 1e-9)

    out_rows: List[Dict[str, Any]] = []
    # Section 1: Per-Dataset Summary (ranked by cross_source_r1_pred_std_all descending)
    ds_stats: List[Dict[str, Any]] = []
    for ds_tgt in unique_tr_ds:
        sel = ds_arr == ds_tgt
        r0_m = float(np.mean(r0_chg[sel]))
        r1_m = float(np.mean(r1_chg[sel]))
        rel_imp = 100.0 * (r0_m - r1_m) / max(r0_m, 1e-12)
        ds_stats.append({
            "section": "domain_summary",
            "target_dataset": ds_tgt,
            "item": f"N={int(sel.sum())}",
            "cross_source_std_all": round(float(np.mean(pred_std_all[sel])), 6),
            "cross_source_std_s100_h500": round(float(np.mean(pred_std_h500[sel])), 6),
            "r1_minus_r0_shift": round(float(np.mean(r1_minus_r0_shift[sel])), 6),
            "min_centroid_l2": round(float(np.mean(min_cent_l2[sel])), 4),
            "mahalanobis_dist": round(float(np.mean(mahal_dist[sel])), 4),
            "source_logreg_entropy": round(float(np.mean(logreg_entropy[sel])), 4),
            "r0_cell_chg_mse": round(r0_m, 6),
            "r1_cell_chg_mse": round(r1_m, 6),
            "r1_vs_r0_rel_imp_pct": round(rel_imp, 2),
        })
    ds_stats.sort(key=lambda r: float(r["cross_source_std_all"]), reverse=True)
    out_rows.extend(ds_stats)

    # Section 2: Early-Warning Validation Metrics (Cell N=578 & Domain N=10)
    signals = [
        ("cross_source_std_all", pred_std_all),
        ("cross_source_std_s100_h500", pred_std_h500),
        ("cross_source_range_s100_h500", pred_range_h500),
        ("r1_minus_r0_shift", r1_minus_r0_shift),
        ("min_centroid_l2", min_cent_l2),
        ("mahalanobis_dist", mahal_dist),
        ("source_logreg_entropy", logreg_entropy),
    ]
    y_bin_worse = (neg_delta > 0.0).astype(np.int64)
    y_bin_severe = (neg_ratio > 1.5).astype(np.int64)

    for sig_name, sig_vec in signals:
        rho_c = float(spearmanr(sig_vec, neg_delta).statistic)
        auc_w = float(roc_auc_score(y_bin_worse, sig_vec))
        auc_sev = float(roc_auc_score(y_bin_severe, sig_vec))

        # Domain-level (N=10) Spearman against domain R1-R0 relative deterioration (r1_m - r0_m)/r0_m
        ds_sig = [float(np.mean(sig_vec[ds_arr == d])) for d in unique_tr_ds]
        ds_deg = [float(np.mean(r1_chg[ds_arr == d]) - np.mean(r0_chg[ds_arr == d])) / max(float(np.mean(r0_chg[ds_arr == d])), 1e-12) for d in unique_tr_ds]
        ds_worse = [1 if x > 0.0 else 0 for x in ds_deg]
        rho_d = float(spearmanr(ds_sig, ds_deg).statistic)
        auc_d = float(roc_auc_score(ds_worse, ds_sig))

        out_rows.append({
            "section": "early_warning_metrics",
            "target_dataset": "ALL_578_AND_10DS",
            "item": sig_name,
            "cross_source_std_all": round(rho_c, 4),        # cell Spearman rho(signal, R1-R0 MSE)
            "cross_source_std_s100_h500": round(auc_w, 4),  # cell AUROC(R1 > R0)
            "r1_minus_r0_shift": round(auc_sev, 4),         # cell AUROC(R1 > 1.5*R0)
            "min_centroid_l2": round(rho_d, 4),             # domain (N=10) Spearman rho
            "mahalanobis_dist": round(auc_d, 4),            # domain (N=10) AUROC(neg_transfer)
            "source_logreg_entropy": int(np.sum(y_bin_worse)),
            "r0_cell_chg_mse": int(np.sum(y_bin_severe)),
            "r1_cell_chg_mse": int(sum(ds_worse)),
            "r1_vs_r0_rel_imp_pct": float("nan"),
        })

    # Section 3: Top-5 cells in CALCE and Tongji by cross-source std
    for ds_tgt in ("CALCE", "Tongji"):
        ev_idx = np.where(ds_arr == ds_tgt)[0]
        order = np.argsort(-pred_std_all[ev_idx])[:5]
        for rk, loc_i in enumerate(order, start=1):
            gi = int(ev_idx[loc_i])
            r0_v, r1_v = float(r0_chg[gi]), float(r1_chg[gi])
            out_rows.append({
                "section": "calce_tongji_cells",
                "target_dataset": ds_tgt,
                "item": f"#{rk}:{fnames[gi]}",
                "cross_source_std_all": round(float(pred_std_all[gi]), 6),
                "cross_source_std_s100_h500": round(float(pred_std_h500[gi]), 6),
                "r1_minus_r0_shift": round(float(r1_minus_r0_shift[gi]), 6),
                "min_centroid_l2": round(float(min_cent_l2[gi]), 4),
                "mahalanobis_dist": round(float(mahal_dist[gi]), 4),
                "source_logreg_entropy": round(float(logreg_entropy[gi]), 4),
                "r0_cell_chg_mse": round(r0_v, 6),
                "r1_cell_chg_mse": round(r1_v, 6),
                "r1_vs_r0_rel_imp_pct": round(100.0 * (r0_v - r1_v) / max(r0_v, 1e-12), 2),
            })

    return out_rows
