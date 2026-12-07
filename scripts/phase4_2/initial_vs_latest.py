"""Phase 4-2 Core Module: Strictly Causal Cycles 1..3 Extraction, 78-Dim Dual-Scaling Matrix,
Dataset-ID Classification Probe, Between/Within-Domain Decomposition, and CALCE/Tongji Negative-Transfer Audit.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneOut, StratifiedKFold
from sklearn.svm import SVC

from scripts.phase3x.x3_observation_probe import _extract_dqv_and_ica
from scripts.phase4_0.causal_multiprefix_features import (
    COMMON_ANCHOR_NAMES,
    CURVE_EFF_NAMES,
    PREFIX_GRID,
    SOH_DYN_NAMES,
    STATIC_NAMES,
)
from scripts.phase4_1.part1_feature_attribution import (
    A_VOLT_ICA_NAMES,
    CURVE_MASK_IDX,
    PROTOCOLS,
    average_seed_evals_exact,
    evaluate_delta_at_S_exact,
    fit_predict_shallow_mlp_bmm,
    paired_bootstrap_exact,
    pool_multiprefix_exact,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

# ---------------------------------------------------------------------------
# 1. Exact 78-Dim Input Slot Schema & Dual-Scaling Masks
# ---------------------------------------------------------------------------

VOLT_ICA_IN_CURVE_IDX: Tuple[int, ...] = CURVE_MASK_IDX["A-Voltage/ICA"]
assert len(VOLT_ICA_IN_CURVE_IDX) == 24

# Names for cycles 1..3 Initial Voltage/ICA (24d) matching exact A_VOLT_ICA_NAMES ordering
INIT_VOLT_ICA_NAMES: Tuple[str, ...] = tuple(
    f"init_{nm.replace('_late', '')}" for nm in A_VOLT_ICA_NAMES
)
LATEST_VOLT_ICA_NAMES: Tuple[str, ...] = tuple(
    f"latest_{nm}" for nm in A_VOLT_ICA_NAMES
)

BASE_30D_NAMES: Tuple[str, ...] = tuple(COMMON_ANCHOR_NAMES) + tuple(STATIC_NAMES) + tuple(SOH_DYN_NAMES)
ALL_78D_NAMES: Tuple[str, ...] = BASE_30D_NAMES + INIT_VOLT_ICA_NAMES + LATEST_VOLT_ICA_NAMES
assert len(BASE_30D_NAMES) == 30
assert len(ALL_78D_NAMES) == 78

# Prohibited: no B-group features, no unstable diffs/ratios
_FORBIDDEN_SUBSTRINGS = ("_dpk_", "l2_shift", "_delta", "_rel_change", "dv_mean", "dv_rms", "dv_std", "v_slope")
for _nm in INIT_VOLT_ICA_NAMES + LATEST_VOLT_ICA_NAMES:
    assert not any(fs in _nm for fs in _FORBIDDEN_SUBSTRINGS), f"Forbidden feature leaked: {_nm}"

ARM_NAMES: Tuple[str, ...] = ("V0", "V1-Initial", "V2-Latest", "V3-Initial+Latest")
ARM_CURVE_MASK_IDX: Dict[str, Tuple[int, ...]] = {
    "V0": (),
    "V1-Initial": tuple(range(0, 24)),
    "V2-Latest": tuple(range(24, 48)),
    "V3-Initial+Latest": tuple(range(0, 48)),
}

# 6 unique training configs (V0 & V3 have d_active=0 and d_active=48, identical under Fixed-Column & Equal-Energy)
UNIQUE_CONFIGS: Tuple[Tuple[str, str], ...] = (
    ("Shared", "V0"),
    ("Shared", "V3-Initial+Latest"),
    ("Fixed-Column", "V1-Initial"),
    ("Equal-Energy", "V1-Initial"),
    ("Fixed-Column", "V2-Latest"),
    ("Equal-Energy", "V2-Latest"),
)

KEY_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("V1-Initial vs V0", "V0", "V1-Initial"),
    ("V2-Latest vs V1-Initial", "V1-Initial", "V2-Latest"),
    ("V3-Initial+Latest vs V1-Initial", "V1-Initial", "V3-Initial+Latest"),
    ("V3-Initial+Latest vs V2-Latest", "V2-Latest", "V3-Initial+Latest"),
    ("V2-Latest vs V0", "V0", "V2-Latest"),
    ("V3-Initial+Latest vs V0", "V0", "V3-Initial+Latest"),
)

EXCL_STANFORD2_RWTH: Tuple[str, ...] = ("Stanford_2", "RWTH")


def config_key_for(protocol: str, arm: str) -> Tuple[str, str]:
    if arm in ("V0", "V3-Initial+Latest"):
        return ("Shared", arm)
    return (protocol, arm)


# ---------------------------------------------------------------------------
# 2. Strictly Causal Cycles 1..3 Initial-State Extraction (Zero Future Access)
# ---------------------------------------------------------------------------

def _extract_single_curve_volt_ica_12d(v_curve: np.ndarray) -> List[float]:
    """Extract 12 Voltage + relative-SOC ICA proxy features from one [101] median V(SOC) curve.

    NOTE: The ICA proxy uses normalized relative SOC (0..1), NOT absolute capacity Ah,
    so it is NOT strict physical ICA or an independent degradation mechanism.
    """
    fin = np.isfinite(v_curve)
    if int(fin.sum()) < 10:
        return [float("nan")] * 12

    v_q = [float(v_curve[idx]) if np.isfinite(v_curve[idx]) else float("nan") for idx in (10, 30, 50, 70, 90)]
    v_mean = float(np.mean(v_curve[fin]))
    v_iqr = float(np.quantile(v_curve[fin], 0.75) - np.quantile(v_curve[fin], 0.25))

    mid_fin = np.isfinite(v_curve[20:81])
    if int(mid_fin.sum()) >= 10:
        dv_dq = np.abs(np.diff(v_curve[20:81])) / 0.01
        dv_dq = dv_dq[np.isfinite(dv_dq)]
        if dv_dq.size > 0:
            dvdq_mean = float(np.mean(dv_dq))
            dvdq_iqr = float(np.quantile(dv_dq, 0.75) - np.quantile(dv_dq, 0.25))
        else:
            dvdq_mean, dvdq_iqr = float("nan"), float("nan")
    else:
        dvdq_mean, dvdq_iqr = float("nan"), float("nan")

    # Compute relative-SOC uniform-voltage-bin ICA proxy via identical _extract_dqv_and_ica kernel
    dqv_ica = _extract_dqv_and_ica(v_curve, v_curve)
    # _extract_dqv_and_ica returns 5 dQ(V) + 6 ICA [pk_h_l, pk_v_l, dpk_h, dpk_v, l2_shift, entropy_l]
    ica_pk_h = float(dqv_ica[5])
    ica_pk_v = float(dqv_ica[6])
    ica_entropy = float(dqv_ica[10])

    return v_q + [v_mean, v_iqr, dvdq_mean, dvdq_iqr, ica_pk_h, ica_pk_v, ica_entropy]


def extract_initial_volt_ica_24d(split_data: Dict[str, Any]) -> np.ndarray:
    """Extract 24d Voltage/ICA features strictly from cycles 1..3 (indices :3).

    Zero access to cycles > 3, soh_target, soh_label_valid, or eol_cycle_number.
    """
    R_init = split_data["R"][:, :3, :, 0, :].numpy().astype(np.float64)
    Rm_init = split_data["R_mask"][:, :3].numpy()
    n = R_init.shape[0]
    out = np.full((n, 24), np.nan, dtype=np.float64)

    for i in range(n):
        vals: List[float] = []
        for br in (0, 1):
            sub = R_init[i, :, br, :]
            sub_m = Rm_init[i, :, br, :]
            cnt = sub_m.sum(axis=0)
            v_med = np.full((101,), np.nan, dtype=np.float64)
            ok = cnt >= 1
            if np.any(ok):
                arr = np.where(sub_m[:, ok], sub[:, ok], np.nan)
                v_med[ok] = np.nanmedian(arr, axis=0)
            vals.extend(_extract_single_curve_volt_ica_12d(v_med))
        out[i] = np.asarray(vals, dtype=np.float64)
    return out


def attach_initial_and_latest_blocks(
    raw_by_S: Dict[int, Dict[str, Any]],
    init_24d: np.ndarray,
) -> Dict[int, Dict[str, Any]]:
    """Return enriched raw_by_S dicts containing `init_volt_ica` (24d) and `latest_volt_ica` (24d)."""
    out: Dict[int, Dict[str, Any]] = {}
    for S, d in raw_by_S.items():
        d_new = dict(d)
        d_new["init_volt_ica"] = init_24d
        d_new["latest_volt_ica"] = d["curve_eff"][:, VOLT_ICA_IN_CURVE_IDX]
        out[S] = d_new
    return out


# ---------------------------------------------------------------------------
# 3. Train-Fold-Only 78-Dim Standardization, Dual Scaling & Energy Audit
# ---------------------------------------------------------------------------

def fit_transform_78d_base(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[str, np.ndarray]]:
    """Fit prefix medians & pooled train std strictly on tr_idx; return [30d scaled base, 24d init_z, 24d latest_z]."""
    n_tr = raw_tr_by_S[PREFIX_GRID[0]]["static"].shape[0]
    n_ev = raw_ev_by_S[PREFIX_GRID[0]]["static"].shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    def _fit_std(bname: str, scale_inv_sqrt: bool) -> Tuple[np.ndarray, Dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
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

        return _tx(st), {S: _tx(ev_imp_S[S]) for S in PREFIX_GRID}, mu, sd, g_med

    comm_tr, comm_ev, _, _, _ = _fit_std("common_anchor", True)
    stat_tr, stat_ev, mu_stat, sd_stat, _ = _fit_std("static", True)
    soh_tr, soh_ev, mu_soh, sd_soh, _ = _fit_std("soh_dyn", True)
    init_tr, init_ev, mu_init, sd_init, med_init = _fit_std("init_volt_ica", False)
    late_tr, late_ev, mu_late, sd_late, med_late = _fit_std("latest_volt_ica", False)

    base_z_tr = np.concatenate([comm_tr, stat_tr, soh_tr, init_tr, late_tr], axis=1)
    base_z_ev = {
        S: np.concatenate([comm_ev[S], stat_ev[S], soh_ev[S], init_ev[S], late_ev[S]], axis=1)
        for S in PREFIX_GRID
    }
    stats = {
        "mu_stat": mu_stat, "sd_stat": sd_stat,
        "mu_soh": mu_soh, "sd_soh": sd_soh,
        "mu_init": mu_init, "sd_init": sd_init, "med_init": med_init,
        "mu_late": mu_late, "sd_late": sd_late, "med_late": med_late,
    }
    return base_z_tr, base_z_ev, stats


def apply_78d_mask_protocol(
    base_z_tr: np.ndarray,
    base_z_ev: Dict[int, np.ndarray],
    protocol: str,
    arm: str,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Apply zero-mask & dual scaling (Fixed-Column 1/sqrt(48) vs Equal-Energy 1/sqrt(d_active)) after standardization."""
    active = ARM_CURVE_MASK_IDX[arm]
    d_act = len(active)
    if d_act == 0:
        curve_mask_vec = np.zeros((48,), dtype=np.float64)
    else:
        if protocol in ("Fixed-Column", "Shared") and (protocol == "Fixed-Column" or arm in ("V0", "V3-Initial+Latest")):
            scale = 1.0 / math.sqrt(48.0)
        elif protocol == "Equal-Energy":
            scale = 1.0 / math.sqrt(float(d_act))
        else:
            raise ValueError((protocol, arm))
        curve_mask_vec = np.zeros((48,), dtype=np.float64)
        curve_mask_vec[list(active)] = scale

    full_mult = np.concatenate([np.ones((30,), dtype=np.float64), curve_mask_vec], axis=0)[None, :]
    X_tr = base_z_tr * full_mult
    X_ev = {S: base_z_ev[S] * full_mult for S in PREFIX_GRID}
    return X_tr, X_ev


def measure_78d_block_energies(
    X_stack: np.ndarray,
    protocol: str,
    arm: str,
    *,
    scope: str,
    split_or_fold: str,
    S_lbl: str = "ALL_S",
) -> Dict[str, Any]:
    """Compute actual empirical E[||x_block||_2^2] across all blocks of the 78d vector."""
    active = list(ARM_CURVE_MASK_IDX[arm])
    inactive = [j for j in range(48) if j not in set(active)]
    d_act = len(active)

    def _e(sl_cols: Sequence[int]) -> float:
        if not sl_cols:
            return 0.0
        sub = X_stack[:, sl_cols]
        return float(np.mean(np.sum(sub * sub, axis=1)))

    e_comm = _e(list(range(0, 4)))
    e_stat = _e(list(range(4, 8)))
    e_soh = _e(list(range(8, 30)))
    e_init = _e(list(range(30, 54)))
    e_late = _e(list(range(54, 78)))
    e_act = _e([30 + j for j in active])
    e_inact = _e([30 + j for j in inactive])
    assert e_inact == 0.0, f"Inactive masked cols non-zero energy: {e_inact}"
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
        "S": S_lbl,
        "d_active_curve": d_act,
        "common_anchor_4d_energy": round(e_comm, 5),
        "static_4d_energy": round(e_stat, 5),
        "soh_dyn_22d_energy": round(e_soh, 5),
        "init_24d_energy": round(e_init, 5),
        "latest_24d_energy": round(e_late, 5),
        "curve_active_energy": round(e_act, 5),
        "curve_inactive_energy": round(e_inact, 5),
        "total_78d_energy": round(e_tot, 5),
        "curve_theoretical_energy": round(theo, 5),
        "empirical_over_theoretical_ratio": round(e_act / theo, 4) if theo > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# 4. Subset & Dataset-Equal Aggregations + Paired Bootstrap
# ---------------------------------------------------------------------------

def summarize_subset_eval(
    ev: Dict[str, Any],
    datasets: Sequence[str],
    exclude_datasets: Sequence[str] = (),
) -> Dict[str, float]:
    """Compute exact cell-equal, exact cumulative point-equal, and dataset-equal (macro) metrics on kept datasets."""
    ds_arr = np.asarray(datasets)
    excl = set(exclude_datasets)
    keep = ~np.isin(ds_arr, list(excl))
    c = ev["cell"]

    sa = keep & (c["ape_pts"] > 0)
    sc = keep & c["valid_chg"]

    cell_mape = float(np.nanmean(c["eq_cell_mape_pct"][sa])) if np.any(sa) else float("nan")
    tot_ap = int(np.sum(c["ape_pts"][sa]))
    point_mape = 100.0 * float(np.sum(c["ape_sum"][sa])) / max(tot_ap, 1) if tot_ap > 0 else float("nan")

    cell_chg = float(np.nanmean(c["eq_cell_chg_mse"][sc])) if np.any(sc) else float("nan")
    tot_nm = int(np.sum(c["n_mdec"][sc]))
    point_chg = float(np.sum(c["chg_sq"][sc])) / max(tot_nm, 1) if tot_nm > 0 else float("nan")

    kept_ds = sorted(d for d in ev["by_dataset"] if d not in excl)
    macro_pt_mape = float(np.mean([ev["by_dataset"][d]["point_mape_pct"] for d in kept_ds]))
    macro_ce_mape = float(np.mean([ev["by_dataset"][d]["cell_mape_pct"] for d in kept_ds]))
    macro_pt_chg = float(np.mean([ev["by_dataset"][d]["point_change_mse"] for d in kept_ds]))
    macro_ce_chg = float(np.mean([ev["by_dataset"][d]["cell_change_mse"] for d in kept_ds]))

    return {
        "n_cells": int(keep.sum()),
        "n_datasets": len(kept_ds),
        "point_mape_pct": point_mape,
        "cell_mape_pct": cell_mape,
        "point_change_mse": point_chg,
        "cell_change_mse": cell_chg,
        "macro_point_mape_pct": macro_pt_mape,
        "macro_cell_mape_pct": macro_ce_mape,
        "macro_point_change_mse": macro_pt_chg,
        "macro_cell_change_mse": macro_ce_chg,
    }


def paired_bootstrap_subset(
    eval_scope: str,
    S_lbl: str,
    comp_name: str,
    ev_ref: Dict[str, Any],
    ev_arm: Dict[str, Any],
    clusters: np.ndarray,
    datasets: Sequence[str],
    *,
    protocol: str,
    exclude_datasets: Sequence[str],
    group_label: str,
) -> List[Dict[str, Any]]:
    """Run exact paired cluster bootstrap restricted to datasets NOT in exclude_datasets."""
    ds_arr = np.asarray(datasets)
    keep = ~np.isin(ds_arr, list(exclude_datasets))
    cr, ca = ev_ref["cell"], ev_arm["cell"]
    valid_a = keep & (cr["ape_pts"] > 0) & (ca["ape_pts"] > 0)
    valid_c = keep & cr["valid_chg"] & ca["valid_chg"]

    rows: List[Dict[str, Any]] = []
    specs = [
        ("cell_mape_pct", cr["eq_cell_mape_pct"], ca["eq_cell_mape_pct"], None, valid_a),
        ("point_mape_pct", cr["pt_cell_mape_pct"], ca["pt_cell_mape_pct"], cr["ape_pts"], valid_a),
        ("cell_change_mse", cr["eq_cell_chg_mse"], ca["eq_cell_chg_mse"], None, valid_c),
        ("point_change_mse", cr["pt_cell_chg_mse"], ca["pt_cell_chg_mse"], cr["n_mdec"], valid_c),
    ]
    for mname, r_v, a_v, w_v, m_v in specs:
        wt = None if w_v is None else w_v[m_v]
        b = paired_cluster_bootstrap(r_v[m_v], a_v[m_v], clusters[m_v], weights=wt, n_boot=10000, seed=2026)
        rows.append({
            "eval_scope": eval_scope,
            "protocol": protocol,
            "S": S_lbl,
            "comparison": comp_name,
            "group": group_label,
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
    return rows


# ---------------------------------------------------------------------------
# 5. Dataset-ID Classification Probe & Between/Within-Domain Decomposition
# ---------------------------------------------------------------------------

def _impute_standardize_fold(X_tr: np.ndarray, X_ev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = X_tr.shape[1]
    at = np.array(X_tr, dtype=np.float64, copy=True)
    ae = np.array(X_ev, dtype=np.float64, copy=True)
    for j in range(d):
        fin = np.isfinite(at[:, j])
        med = float(np.median(at[fin, j])) if np.any(fin) else 0.0
        at[:, j] = np.where(fin, at[:, j], med)
        ae[:, j] = np.where(np.isfinite(ae[:, j]), ae[:, j], med)
    mu = np.mean(at, axis=0)
    sd = np.std(at, axis=0)
    for j in range(d):
        if sd[j] > 1e-8:
            at[:, j] = (at[:, j] - mu[j]) / sd[j]
            ae[:, j] = (ae[:, j] - mu[j]) / sd[j]
        else:
            at[:, j] = 0.0
            ae[:, j] = 0.0
    return at, ae


def run_dataset_id_and_within_ds_probe(
    tr_sp: Dict[str, Any],
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    clusters_tr: np.ndarray,
    lodo_oof_delta: Dict[Tuple[Tuple[str, str], int, int], np.ndarray],
) -> List[Dict[str, Any]]:
    """Run causal Dataset-ID classification probe + LODO between/within-domain decomposition."""
    rows: List[Dict[str, Any]] = []
    ds_list = list(tr_sp["dataset"])
    ds_arr = np.asarray(ds_list)
    unique_ds = sorted(set(ds_list))
    n_tr = len(ds_list)

    # Indices for V1-VoltageOnly (18d) and V1-ICAOnly (6d) within 24d block
    volt_only_idx = [i for i, nm in enumerate(A_VOLT_ICA_NAMES) if "_ica_" not in nm]
    ica_only_idx = [i for i, nm in enumerate(A_VOLT_ICA_NAMES) if "_ica_" in nm]
    assert len(volt_only_idx) == 18 and len(ica_only_idx) == 6

    p_soh_100 = np.concatenate([
        raw_tr_by_S[100]["common_anchor"],
        raw_tr_by_S[100]["static"],
        raw_tr_by_S[100]["soh_dyn"],
    ], axis=1)
    init_24 = raw_tr_by_S[100]["init_volt_ica"]
    late_10 = raw_tr_by_S[10]["latest_volt_ica"]
    late_50 = raw_tr_by_S[50]["latest_volt_ica"]
    late_100 = raw_tr_by_S[100]["latest_volt_ica"]

    feature_sets: List[Tuple[str, np.ndarray]] = [
        ("Static_4d", raw_tr_by_S[100]["static"]),
        ("SOH_Dyn_22d_S100", raw_tr_by_S[100]["soh_dyn"]),
        ("P_SOH_30d_S100", p_soh_100),
        ("V1_Initial_24d", init_24),
        ("V1_VoltOnly_18d", init_24[:, volt_only_idx]),
        ("V1_ICAOnly_6d", init_24[:, ica_only_idx]),
        ("V2_Latest_24d_S10", late_10),
        ("V2_Latest_24d_S50", late_50),
        ("V2_Latest_24d_S100", late_100),
        ("V3_InitLatest_48d_S100", np.concatenate([init_24, late_100], axis=1)),
    ]

    # CV Protocol 1: Cell-Stratified 5-Fold on 9 datasets with N>=5 (excludes UL_PUR N=2)
    mask_9ds = ds_arr != "UL_PUR"
    idx_9ds = np.where(mask_9ds)[0]
    y_9ds = ds_arr[idx_9ds]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits_strat9 = list(skf.split(idx_9ds, y_9ds))

    # CV Protocol 2: Leave-One-Cell-Out across all 10 datasets (578 cells)
    loo = LeaveOneOut()
    splits_loo10 = list(loo.split(np.arange(n_tr)))

    # CV Protocol 3: Aging-Condition Group 5-Fold on 8 multi-cluster datasets (excludes RWTH C=1 & UL_PUR C=1)
    mask_8ds = ~np.isin(ds_arr, ["RWTH", "UL_PUR"])
    idx_8ds = np.where(mask_8ds)[0]
    y_8ds = ds_arr[idx_8ds]
    grp_8ds = clusters_tr[idx_8ds]
    gkf = GroupKFold(n_splits=5)
    splits_grp8 = list(gkf.split(idx_8ds, y_8ds, grp_8ds))

    for fs_name, X_raw in feature_sets:
        # 1a/1b: Stratified 5-Fold 9DS (LogReg + RBF-SVC)
        for clf_name in ("LogReg", "SVC_RBF"):
            preds = np.empty(len(idx_9ds), dtype=object)
            for tr_i, ev_i in splits_strat9:
                Xt, Xe = _impute_standardize_fold(X_raw[idx_9ds[tr_i]], X_raw[idx_9ds[ev_i]])
                clf = (
                    LogisticRegression(C=1.0, max_iter=2000, random_state=42)
                    if clf_name == "LogReg"
                    else SVC(kernel="rbf", C=1.0, random_state=42)
                )
                clf.fit(Xt, y_9ds[tr_i])
                preds[ev_i] = clf.predict(Xe)
            rows.append({
                "probe_type": "DatasetID_CV",
                "cv_scheme": "Cell_Stratified_5Fold_9DS",
                "classifier": clf_name,
                "feature_set": fs_name,
                "d_features": int(X_raw.shape[1]),
                "n_cells": int(len(idx_9ds)),
                "n_classes": 9,
                "accuracy_pct": round(100.0 * float(accuracy_score(y_9ds, preds)), 3),
                "macro_f1_pct": round(100.0 * float(f1_score(y_9ds, preds, average="macro")), 3),
                "balanced_acc_pct": round(100.0 * float(balanced_accuracy_score(y_9ds, preds)), 3),
                "extra_info": "excludes_UL_PUR(N=2)",
            })

            # Group 5-Fold 8DS (tests unseen aging protocols!)
            preds_g = np.empty(len(idx_8ds), dtype=object)
            for tr_i, ev_i in splits_grp8:
                Xt, Xe = _impute_standardize_fold(X_raw[idx_8ds[tr_i]], X_raw[idx_8ds[ev_i]])
                clf = (
                    LogisticRegression(C=1.0, max_iter=2000, random_state=42)
                    if clf_name == "LogReg"
                    else SVC(kernel="rbf", C=1.0, random_state=42)
                )
                clf.fit(Xt, y_8ds[tr_i])
                preds_g[ev_i] = clf.predict(Xe)
            rows.append({
                "probe_type": "DatasetID_CV",
                "cv_scheme": "Cluster_Group_5Fold_8DS",
                "classifier": clf_name,
                "feature_set": fs_name,
                "d_features": int(X_raw.shape[1]),
                "n_cells": int(len(idx_8ds)),
                "n_classes": 8,
                "accuracy_pct": round(100.0 * float(accuracy_score(y_8ds, preds_g)), 3),
                "macro_f1_pct": round(100.0 * float(f1_score(y_8ds, preds_g, average="macro")), 3),
                "balanced_acc_pct": round(100.0 * float(balanced_accuracy_score(y_8ds, preds_g)), 3),
                "extra_info": "excludes_RWTH_UL_PUR(C=1)",
            })

        # 2: Leave-One-Out 10DS (LogReg across all 578 cells)
        preds_loo = np.empty(n_tr, dtype=object)
        for tr_i, ev_i in splits_loo10:
            Xt, Xe = _impute_standardize_fold(X_raw[tr_i], X_raw[ev_i])
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
            clf.fit(Xt, ds_arr[tr_i])
            preds_loo[ev_i] = clf.predict(Xe)
        rows.append({
            "probe_type": "DatasetID_CV",
            "cv_scheme": "Cell_LOO_10DS",
            "classifier": "LogReg",
            "feature_set": fs_name,
            "d_features": int(X_raw.shape[1]),
            "n_cells": n_tr,
            "n_classes": 10,
            "accuracy_pct": round(100.0 * float(accuracy_score(ds_arr, preds_loo)), 3),
            "macro_f1_pct": round(100.0 * float(f1_score(ds_arr, preds_loo, average="macro")), 3),
            "balanced_acc_pct": round(100.0 * float(balanced_accuracy_score(ds_arr, preds_loo)), 3),
            "extra_info": "all_10_datasets",
        })

    # Part B: Between-Dataset Bias vs Within-Dataset Tracking Decomposition on LODO OOF (ALL_S & S=100)
    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy()
    eol_all = tr_sp["eol_cycle_number"].numpy()

    for S in (100, 10):
        # Compute cell true mean future delta SOH from causal anchor a_S
        a_S = raw_tr_by_S[S]["a_S"]
        true_mean_delta = np.full(n_tr, np.nan, dtype=np.float64)
        s_valid_arr = np.zeros(n_tr, dtype=bool)
        for i in range(n_tr):
            eol_i = int(eol_all[i])
            vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
            fut_c = vc[vc > S]
            if len(fut_c) > 0 and bool(lv_all[i, S - 1]):
                true_mean_delta[i] = float(np.mean(y_all[i, fut_c - 1] - y_all[i, S - 1]))
                s_valid_arr[i] = True

        for proto_log in PROTOCOLS:
            for arm in ARM_NAMES:
                ck = config_key_for(proto_log, arm)
                # 2-seed average of predicted trajectory Delta_SOH
                d42 = lodo_oof_delta[(ck, 42, S)]
                d24 = lodo_oof_delta[(ck, 2024, S)]
                d_mean = 0.5 * (d42 + d24)

                pred_mean_delta = np.full(n_tr, np.nan, dtype=np.float64)
                for i in range(n_tr):
                    if not s_valid_arr[i]:
                        continue
                    eol_i = int(eol_all[i])
                    vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
                    fut_c = vc[vc > S]
                    h_idx = fut_c - S - 1
                    pred_mean_delta[i] = float(a_S[i] - y_all[i, S - 1] + np.mean(d_mean[i, h_idx]))

                valid = s_valid_arr & np.isfinite(pred_mean_delta) & np.isfinite(true_mean_delta)
                tot_mse_mean_delta = float(np.mean((pred_mean_delta[valid] - true_mean_delta[valid]) ** 2))

                between_sq_sum = 0.0
                within_sq_sum = 0.0
                within_rhos: List[float] = []
                for ds in unique_ds:
                    sel = valid & (ds_arr == ds)
                    if not np.any(sel):
                        continue
                    pm = pred_mean_delta[sel]
                    tm = true_mean_delta[sel]
                    b_err = float(np.mean(pm) - np.mean(tm))
                    w_err = (pm - np.mean(pm)) - (tm - np.mean(tm))
                    n_d = int(sel.sum())
                    between_sq_sum += n_d * (b_err * b_err)
                    within_sq_sum += float(np.sum(w_err * w_err))
                    if n_d >= 5 and np.std(pm) > 1e-12 and np.std(tm) > 1e-12:
                        rho = float(spearmanr(pm, tm).statistic)
                        if math.isfinite(rho):
                            within_rhos.append(rho)

                n_val = int(valid.sum())
                between_mse = between_sq_sum / max(n_val, 1)
                within_mse = within_sq_sum / max(n_val, 1)
                rows.append({
                    "probe_type": "LODO_Between_Within_Decomp",
                    "cv_scheme": f"LODO_S{S}",
                    "classifier": proto_log,
                    "feature_set": arm,
                    "d_features": len(ARM_CURVE_MASK_IDX[arm]),
                    "n_cells": n_val,
                    "n_classes": 10,
                    "accuracy_pct": round(float(np.mean(within_rhos)) if within_rhos else float("nan"), 4),  # mean within-ds Spearman rho
                    "macro_f1_pct": round(between_mse, 7),   # between-dataset bias MSE
                    "balanced_acc_pct": round(within_mse, 7),  # within-dataset demeaned MSE
                    "extra_info": f"total_mean_delta_mse={tot_mse_mean_delta:.7f};between_share_pct={100.0*between_mse/max(tot_mse_mean_delta,1e-12):.1f}",
                })

    return rows


# ---------------------------------------------------------------------------
# 6. CALCE (-261.61%) & Tongji (-40.06%) Negative-Transfer Physical Audit
# ---------------------------------------------------------------------------

def run_calce_tongji_negative_transfer_audit(
    tr_sp: Dict[str, Any],
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    clusters_tr: np.ndarray,
    lodo_unique_mean: Dict[Tuple[Tuple[str, str], Any], Dict[str, Any]],
    lodo_oof_delta: Dict[Tuple[Tuple[str, str], int, int], np.ndarray],
) -> List[Dict[str, Any]]:
    """Audit feature z-scores, empirical fold energies, top-5 extreme/worst cells, and nearest-domain mapping for CALCE & Tongji."""
    rows: List[Dict[str, Any]] = []
    ds_arr = np.asarray(tr_sp["dataset"])
    fnames = list(tr_sp["file_name"])
    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy()
    eol_all = tr_sp["eol_cycle_number"].numpy()
    n_tr = len(fnames)

    # Precompute per-cell true & pred mean delta at S=100 for diagnostic context
    true_md_100 = np.full(n_tr, np.nan, dtype=np.float64)
    for i in range(n_tr):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > 100]
        if len(fut_c) > 0 and bool(lv_all[i, 99]):
            true_md_100[i] = float(np.mean(y_all[i, fut_c - 1] - y_all[i, 99]))

    def _pred_md_100(arm: str, proto: str) -> np.ndarray:
        ck = config_key_for(proto, arm)
        d_m = 0.5 * (lodo_oof_delta[(ck, 42, 100)] + lodo_oof_delta[(ck, 2024, 100)])
        a_100 = raw_tr_by_S[100]["a_S"]
        out = np.full(n_tr, np.nan, dtype=np.float64)
        for i in range(n_tr):
            eol_i = int(eol_all[i])
            vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
            fut_c = vc[vc > 100]
            if len(fut_c) > 0 and bool(lv_all[i, 99]):
                out[i] = float(a_100[i] - y_all[i, 99] + np.mean(d_m[i, fut_c - 101]))
        return out

    pmd_v0 = _pred_md_100("V0", "Fixed-Column")
    pmd_v1 = _pred_md_100("V1-Initial", "Equal-Energy")
    pmd_v2 = _pred_md_100("V2-Latest", "Equal-Energy")

    ev_v0_all = lodo_unique_mean[(config_key_for("Equal-Energy", "V0"), "ALL_S")]["cell"]["eq_cell_chg_mse"]
    ev_v1_all = lodo_unique_mean[(config_key_for("Equal-Energy", "V1-Initial"), "ALL_S")]["cell"]["eq_cell_chg_mse"]
    ev_v2_all = lodo_unique_mean[(config_key_for("Equal-Energy", "V2-Latest"), "ALL_S")]["cell"]["eq_cell_chg_mse"]
    ev_v3_all = lodo_unique_mean[(config_key_for("Equal-Energy", "V3-Initial+Latest"), "ALL_S")]["cell"]["eq_cell_chg_mse"]

    for ds_tgt in ("CALCE", "Tongji"):
        tr_idx = np.where(ds_arr != ds_tgt)[0]
        ev_idx = np.where(ds_arr == ds_tgt)[0]
        n_ev = len(ev_idx)

        base_f_tr, base_f_ev, f_stats = fit_transform_78d_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)

        # 1. Per-feature Z-score across all 24 Voltage/ICA features (V1-Initial & V2-Latest at S=100 & ALL_S)
        # Note: base_f_ev[S][:, 30:54] is unit-std z-score of V1-Initial; [54:78] is unit-std z-score of V2-Latest
        for view_lbl, col_off, bname, feat_names, mu_arr, sd_arr in (
            ("V1-Initial_Cyc1_3", 30, "init_volt_ica", INIT_VOLT_ICA_NAMES, f_stats["mu_init"], f_stats["sd_init"]),
            ("V2-Latest_S100", 54, "latest_volt_ica", LATEST_VOLT_ICA_NAMES, f_stats["mu_late"], f_stats["sd_late"]),
        ):
            raw_ev = raw_tr_by_S[100][bname][ev_idx]
            z_ev = base_f_ev[100][:, col_off : col_off + 24]
            for j, fnm in enumerate(feat_names):
                fin_r = np.isfinite(raw_ev[:, j])
                r_mean = float(np.mean(raw_ev[fin_r, j])) if np.any(fin_r) else float("nan")
                r_std = float(np.std(raw_ev[fin_r, j])) if np.any(fin_r) else float("nan")
                zj = z_ev[:, j]
                rows.append({
                    "section": "feature_zscore",
                    "target_dataset": ds_tgt,
                    "sub_label": view_lbl,
                    "item_name": fnm,
                    "metric_1": round(r_mean, 6),          # target_raw_mean
                    "metric_2": round(r_std, 6),           # target_raw_std
                    "metric_3": round(float(mu_arr[j]), 6), # train_fold_mean
                    "metric_4": round(float(sd_arr[j]), 6), # train_fold_std
                    "metric_5": round(float(np.mean(zj)), 4),        # mean_z
                    "metric_6": round(float(np.std(zj)), 4),         # std_z
                    "metric_7": round(float(np.mean(np.abs(zj))), 4), # mean_abs_z
                    "metric_8": round(float(np.max(np.abs(zj))), 4),  # max_abs_z
                    "detail": f"n_finite={int(fin_r.sum())}/{n_ev};frac_abs_z_gt2={float(np.mean(np.abs(zj)>2.0)):.3f}",
                })

        # Also pooled ALL_S V2-Latest feature z-score
        z_v2_allS = np.concatenate([base_f_ev[S][:, 54:78] for S in PREFIX_GRID], axis=0)
        for j, fnm in enumerate(LATEST_VOLT_ICA_NAMES):
            zj = z_v2_allS[:, j]
            rows.append({
                "section": "feature_zscore",
                "target_dataset": ds_tgt,
                "sub_label": "V2-Latest_ALL_S",
                "item_name": fnm,
                "metric_1": round(float(np.mean(np.concatenate([raw_tr_by_S[S]["latest_volt_ica"][ev_idx, j] for S in PREFIX_GRID]))), 6),
                "metric_2": round(float(np.std(np.concatenate([raw_tr_by_S[S]["latest_volt_ica"][ev_idx, j] for S in PREFIX_GRID]))), 6),
                "metric_3": round(float(f_stats["mu_late"][j]), 6),
                "metric_4": round(float(f_stats["sd_late"][j]), 6),
                "metric_5": round(float(np.mean(zj)), 4),
                "metric_6": round(float(np.std(zj)), 4),
                "metric_7": round(float(np.mean(np.abs(zj))), 4),
                "metric_8": round(float(np.max(np.abs(zj))), 4),
                "detail": f"pooled_4_prefixes;frac_abs_z_gt2={float(np.mean(np.abs(zj)>2.0)):.3f}",
            })

        # 2. Fold Empirical Energy Summary (Train Fold vs Target Fold across arms/protocols)
        for proto in PROTOCOLS:
            for arm in ARM_NAMES:
                X_ft, X_fe = apply_78d_mask_protocol(base_f_tr, base_f_ev, proto, arm)
                X_fe_allS = np.concatenate([X_fe[S] for S in PREFIX_GRID], axis=0)
                em_tr = measure_78d_block_energies(X_ft, proto, arm, scope="TrainFold", split_or_fold=ds_tgt)
                em_ev = measure_78d_block_energies(X_fe_allS, proto, arm, scope="TargetFold", split_or_fold=ds_tgt)
                rows.append({
                    "section": "fold_energy",
                    "target_dataset": ds_tgt,
                    "sub_label": proto,
                    "item_name": arm,
                    "metric_1": em_tr["curve_active_energy"],
                    "metric_2": em_ev["curve_active_energy"],
                    "metric_3": em_ev["init_24d_energy"],
                    "metric_4": em_ev["latest_24d_energy"],
                    "metric_5": em_ev["static_4d_energy"],
                    "metric_6": em_ev["soh_dyn_22d_energy"],
                    "metric_7": em_tr["total_78d_energy"],
                    "metric_8": em_ev["total_78d_energy"],
                    "detail": f"theo_curve_E={em_ev['curve_theoretical_energy']};ratio_target={em_ev['empirical_over_theoretical_ratio']}",
                })

        # 3. Top-5 Extreme / Worst Negative-Transfer Cells
        # Per-cell mean Equal-Energy L2 energy across S in {10,25,50,100}
        cell_v1_E = np.zeros(n_ev, dtype=np.float64)
        cell_v2_E = np.zeros(n_ev, dtype=np.float64)
        cell_v2_maxz = np.zeros(n_ev, dtype=np.float64)
        cell_top3_str: List[str] = []
        for loc_i in range(n_ev):
            v1_zs = np.stack([base_f_ev[S][loc_i, 30:54] for S in PREFIX_GRID], axis=0)
            v2_zs = np.stack([base_f_ev[S][loc_i, 54:78] for S in PREFIX_GRID], axis=0)
            cell_v1_E[loc_i] = float(np.mean(np.sum(v1_zs * v1_zs, axis=1)) / 24.0)
            cell_v2_E[loc_i] = float(np.mean(np.sum(v2_zs * v2_zs, axis=1)) / 24.0)
            abs_m = np.mean(np.abs(v2_zs), axis=0)
            signed_m = np.mean(v2_zs, axis=0)
            cell_v2_maxz[loc_i] = float(np.max(np.abs(v2_zs)))
            top3 = np.argsort(-abs_m)[:3]
            cell_top3_str.append(
                " | ".join(f"{A_VOLT_ICA_NAMES[k]}:z={signed_m[k]:+.2f}" for k in top3)
            )

        diff_v2_v0 = np.array([float(ev_v2_all[gi] - ev_v0_all[gi]) for gi in ev_idx], dtype=np.float64)
        # Rank top 5 by Equal-Energy V2 feature norm, AND top 5 worst V2-V0 MSE deterioration
        idx_by_E = np.argsort(-cell_v2_E)[:5]
        idx_by_mse = np.argsort(-diff_v2_v0)[:5]
        picked: List[Tuple[int, str]] = []
        seen_e = set(idx_by_E.tolist())
        for loc_i in idx_by_E:
            crit = "TOP5_ENERGY_AND_WORST_MSE" if loc_i in set(idx_by_mse.tolist()) else "TOP5_FEATURE_ENERGY"
            picked.append((int(loc_i), crit))
        for loc_i in idx_by_mse:
            if loc_i not in seen_e:
                picked.append((int(loc_i), "TOP5_WORST_NEG_TRANSFER"))

        for rank_k, (loc_i, crit) in enumerate(picked, start=1):
            gi = int(ev_idx[loc_i])
            rows.append({
                "section": "top5_cells",
                "target_dataset": ds_tgt,
                "sub_label": f"{crit}#{rank_k}",
                "item_name": str(fnames[gi]),
                "metric_1": round(float(cell_v1_E[loc_i]), 4),
                "metric_2": round(float(cell_v2_E[loc_i]), 4),
                "metric_3": round(float(cell_v2_maxz[loc_i]), 4),
                "metric_4": round(float(ev_v0_all[gi]), 6),
                "metric_5": round(float(ev_v1_all[gi]), 6),
                "metric_6": round(float(ev_v2_all[gi]), 6),
                "metric_7": round(float(ev_v3_all[gi]), 6),
                "metric_8": round(float(diff_v2_v0[loc_i]), 6),
                "detail": (
                    f"cluster={int(clusters_tr[gi])};"
                    f"S100_delta_true={true_md_100[gi]:.4f},v0={pmd_v0[gi]:.4f},v1={pmd_v1[gi]:.4f},v2={pmd_v2[gi]:.4f};"
                    f"top3={cell_top3_str[loc_i]}"
                ),
            })

        # 4. Nearest-Training-Dataset Mapping Diagnosis (Why does the LODO model map CALCE/Tongji to a wrong regime?)
        # Train 9-class LogReg on standardized 24d V2-Latest (S=100) on non-target datasets and predict target fold
        z_tr_100 = base_f_tr[3 * len(tr_idx) : 4 * len(tr_idx), 54:78]  # S=100 slice in base_f_tr
        z_ev_100 = base_f_ev[100][:, 54:78]
        y_tr_ds = ds_arr[tr_idx]
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
        clf.fit(z_tr_100, y_tr_ds)
        probs = clf.predict_proba(z_ev_100)
        mean_probs = np.mean(probs, axis=0)
        pred_cls = clf.predict(z_ev_100)
        cls_names = list(clf.classes_)

        tgt_true_md = float(np.nanmean(true_md_100[ev_idx]))
        tgt_v0_md = float(np.nanmean(pmd_v0[ev_idx]))
        tgt_v1_md = float(np.nanmean(pmd_v1[ev_idx]))
        tgt_v2_md = float(np.nanmean(pmd_v2[ev_idx]))

        ev_centroid = np.mean(z_ev_100, axis=0)
        for ci, c_ds in enumerate(cls_names):
            c_idx = tr_idx[y_tr_ds == c_ds]
            c_loc = np.where(y_tr_ds == c_ds)[0]
            tr_centroid = np.mean(z_tr_100[c_loc], axis=0)
            dist = float(np.linalg.norm(ev_centroid - tr_centroid))
            c_true_md = float(np.nanmean(true_md_100[c_idx]))
            rows.append({
                "section": "nearest_train_domain",
                "target_dataset": ds_tgt,
                "sub_label": "V2-Latest_S100_9Class_Map",
                "item_name": c_ds,
                "metric_1": round(100.0 * float(mean_probs[ci]), 2),  # mean softmax prob %
                "metric_2": int(np.sum(pred_cls == c_ds)),          # count argmax cells
                "metric_3": round(dist, 4),                         # centroid L2 dist in 24d z-space
                "metric_4": round(c_true_md, 5),                    # train domain true S100 mean delta_SOH
                "metric_5": round(tgt_true_md, 5),                  # target true S100 mean delta_SOH
                "metric_6": round(tgt_v0_md, 5),                    # target V0 pred mean delta_SOH
                "metric_7": round(tgt_v1_md, 5),                    # target V1 pred mean delta_SOH
                "metric_8": round(tgt_v2_md, 5),                    # target V2 pred mean delta_SOH
                "detail": f"n_train_cells_in_class={len(c_idx)};slope_gap_target_minus_mapped={tgt_true_md - c_true_md:+.5f}",
            })

    return rows
