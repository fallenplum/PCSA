"""Phase 4-1 Part 1: Dual-Scaling 94-Dim Physical Feature Attribution, Energy Audit, SNL Audit & Exact Multi-Prefix Evaluator."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from scripts.phase3_0.basis_oracle import HORIZON_BUCKETS
from scripts.phase3x.x3m_meta_attribution import MLP_LR, MLP_STEPS, MLP_WEIGHT_DECAY
from scripts.phase4_0.causal_multiprefix_features import (
    COMMON_ANCHOR_NAMES,
    CURVE_EFF_NAMES,
    PREFIX_GRID,
    SOH_DYN_NAMES,
    STATIC_NAMES,
)
from scripts.phase4_0.run_diagnostics_c1_c2 import A_NAMES, B_RAW_NAMES
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

# ---------------------------------------------------------------------------
# 1. Exact 94-Dim Input Slot & Curve Masks
# ---------------------------------------------------------------------------

def _branch_volt_ica_names(br: str) -> List[str]:
    return [
        f"{br}_v_q10", f"{br}_v_q30", f"{br}_v_q50", f"{br}_v_q70", f"{br}_v_q90",
        f"{br}_v_mean", f"{br}_v_iqr",
        f"{br}_dvdq_mid_mean", f"{br}_dvdq_mid_iqr",
        f"{br}_ica_pk_h_late", f"{br}_ica_pk_v_late", f"{br}_ica_entropy_late",
    ]


A_VOLT_ICA_NAMES: Tuple[str, ...] = tuple(_branch_volt_ica_names("chg") + _branch_volt_ica_names("dis"))
A_CE_EE_NAMES: Tuple[str, ...] = ("ce_early", "ce_late", "ee_early", "ee_late")

assert len(A_VOLT_ICA_NAMES) == 24 and len(A_CE_EE_NAMES) == 4
assert set(A_VOLT_ICA_NAMES).isdisjoint(set(A_CE_EE_NAMES))
assert set(A_VOLT_ICA_NAMES) | set(A_CE_EE_NAMES) == set(A_NAMES)

CURVE_MASK_IDX: Dict[str, Tuple[int, ...]] = {
    "Base": (),
    "A-only": tuple(CURVE_EFF_NAMES.index(nm) for nm in A_NAMES),
    "B-only": tuple(CURVE_EFF_NAMES.index(nm) for nm in B_RAW_NAMES),
    "A+B": tuple(range(len(CURVE_EFF_NAMES))),
    "A-Voltage/ICA": tuple(CURVE_EFF_NAMES.index(nm) for nm in A_VOLT_ICA_NAMES),
    "A-CE/EE": tuple(CURVE_EFF_NAMES.index(nm) for nm in A_CE_EE_NAMES),
}
MASK_NAMES: Tuple[str, ...] = ("Base", "A-only", "B-only", "A+B", "A-Voltage/ICA", "A-CE/EE")
PROTOCOLS: Tuple[str, ...] = ("Fixed-Column", "Equal-Energy")

# 10 unique training configs (Base & A+B are identical across both protocols -> train ONCE!)
UNIQUE_CONFIGS: Tuple[Tuple[str, str], ...] = (
    ("Shared", "Base"),
    ("Shared", "A+B"),
    ("Fixed-Column", "A-only"),
    ("Equal-Energy", "A-only"),
    ("Fixed-Column", "B-only"),
    ("Equal-Energy", "B-only"),
    ("Fixed-Column", "A-Voltage/ICA"),
    ("Equal-Energy", "A-Voltage/ICA"),
    ("Fixed-Column", "A-CE/EE"),
    ("Equal-Energy", "A-CE/EE"),
)


def config_key_for(protocol: str, mask_name: str) -> Tuple[str, str]:
    if mask_name in ("Base", "A+B"):
        return ("Shared", mask_name)
    return (protocol, mask_name)


# ---------------------------------------------------------------------------
# 2. Strictly Causal Train-Only 94-Dim Assembly + Empirical Energy Audit
# ---------------------------------------------------------------------------

def fit_transform_94d_base(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[str, np.ndarray]]:
    """Fit prefix medians & pooled train std strictly on tr_idx; return unmasked standardized 94d (scaled base, unscaled curve_z).

    Base 30d are already scaled by 1/sqrt(d_b); curve cols [30:94] are unit-std z-scores before mask scaling.
    Also returns curve raw imputation stats (mu_curve, sd_curve) for SNL outlier audits.
    """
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
    soh_tr, soh_ev, mu_soh, sd_soh = _fit_std("soh_dyn", True)
    curv_z_tr, curv_z_ev, mu_curv, sd_curv = _fit_std("curve_eff", False)

    base_z_tr = np.concatenate([comm_tr, stat_tr, soh_tr, curv_z_tr], axis=1)
    base_z_ev = {
        S: np.concatenate([comm_ev[S], stat_ev[S], soh_ev[S], curv_z_ev[S]], axis=1)
        for S in PREFIX_GRID
    }
    stats = {"mu_soh": mu_soh, "sd_soh": sd_soh, "mu_curv": mu_curv, "sd_curv": sd_curv}
    return base_z_tr, base_z_ev, stats


def apply_curve_mask_protocol(
    base_z_tr: np.ndarray,
    base_z_ev: Dict[int, np.ndarray],
    protocol: str,
    mask_name: str,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Apply zero-mask & scaling (Fixed-Column 1/sqrt(64) vs Equal-Energy 1/sqrt(d_active)) after standardization."""
    active = CURVE_MASK_IDX[mask_name]
    d_act = len(active)
    if d_act == 0:
        curve_mask_vec = np.zeros((64,), dtype=np.float64)
    else:
        if protocol in ("Fixed-Column", "Shared") and (protocol == "Fixed-Column" or mask_name in ("Base", "A+B")):
            scale = 1.0 / math.sqrt(64.0)
        elif protocol == "Equal-Energy":
            scale = 1.0 / math.sqrt(float(d_act))
        else:
            raise ValueError((protocol, mask_name))
        curve_mask_vec = np.zeros((64,), dtype=np.float64)
        curve_mask_vec[list(active)] = scale

    full_mult = np.concatenate([np.ones((30,), dtype=np.float64), curve_mask_vec], axis=0)[None, :]
    X_tr = base_z_tr * full_mult
    X_ev = {S: base_z_ev[S] * full_mult for S in PREFIX_GRID}
    return X_tr, X_ev


def measure_block_energies(
    X_stack: np.ndarray,
    protocol: str,
    mask_name: str,
    *,
    scope: str,
    split_or_fold: str,
    S_lbl: str = "ALL_S",
) -> Dict[str, Any]:
    """Compute actual empirical E[||x_block||_2^2] for each block in the 94d vector."""
    active = list(CURVE_MASK_IDX[mask_name])
    inactive = [j for j in range(64) if j not in set(active)]
    d_act = len(active)

    def _e(sl_cols: Sequence[int]) -> float:
        if not sl_cols:
            return 0.0
        sub = X_stack[:, sl_cols]
        return float(np.mean(np.sum(sub * sub, axis=1)))

    e_comm = _e(list(range(0, 4)))
    e_stat = _e(list(range(4, 8)))
    e_soh = _e(list(range(8, 30)))
    e_act = _e([30 + j for j in active])
    e_inact = _e([30 + j for j in inactive])
    assert e_inact == 0.0, f"Inactive masked cols non-zero energy: {e_inact}"
    e_tot = float(np.mean(np.sum(X_stack * X_stack, axis=1)))

    if d_act == 0:
        theo = 0.0
    elif protocol == "Fixed-Column":
        theo = float(d_act) / 64.0
    else:
        theo = 1.0

    return {
        "scope": scope,
        "split_or_fold": split_or_fold,
        "protocol": protocol,
        "mask": mask_name,
        "S": S_lbl,
        "d_active_curve": d_act,
        "common_anchor_4d_energy": round(e_comm, 5),
        "static_4d_energy": round(e_stat, 5),
        "soh_dyn_22d_energy": round(e_soh, 5),
        "curve_active_energy": round(e_act, 5),
        "curve_inactive_energy": round(e_inact, 5),
        "total_94d_energy": round(e_tot, 5),
        "curve_theoretical_energy": round(theo, 5),
        "empirical_over_theoretical_ratio": round(e_act / theo, 4) if theo > 0 else float("nan"),
    }


def build_snl_outlier_audit(
    tr_sp: Dict[str, Any],
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    *,
    z_thresh: float = 10.0,
) -> List[Dict[str, Any]]:
    """Extract cell ID, S, feature, raw value, non-SNL train mean/std, and z-score for extreme SNL outliers."""
    ds_tr = np.asarray(tr_sp["dataset"])
    fnames = tr_sp["file_name"]
    tr_idx = np.where(ds_tr != "SNL")[0]
    snl_idx = np.where(ds_tr == "SNL")[0]

    _, _, stats = fit_transform_94d_base(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=snl_idx)
    rows: List[Dict[str, Any]] = []

    a_set = set(A_NAMES)
    for bname, names, mu, sd in (
        ("curve_eff", CURVE_EFF_NAMES, stats["mu_curv"], stats["sd_curv"]),
        ("soh_dyn", SOH_DYN_NAMES, stats["mu_soh"], stats["sd_soh"]),
    ):
        for S in PREFIX_GRID:
            at = raw_tr_by_S[S][bname][tr_idx]
            for ci in snl_idx:
                ae_row = raw_tr_by_S[S][bname][ci]
                for j, fnm in enumerate(names):
                    raw_val = float(ae_row[j])
                    # Use raw value directly when finite; record imputed z if non-finite (skip nan)
                    if not math.isfinite(raw_val) or sd[j] <= 1e-12:
                        continue
                    z_val = (raw_val - float(mu[j])) / float(sd[j])
                    if abs(z_val) >= z_thresh:
                        grp = "soh_dyn" if bname == "soh_dyn" else ("A" if fnm in a_set else "B")
                        rows.append({
                            "cell_id": str(fnames[ci]),
                            "S": int(S),
                            "block": bname,
                            "group_AB": grp,
                            "feature_name": fnm,
                            "raw_value": round(raw_val, 6),
                            "train_fold_mean": round(float(mu[j]), 6),
                            "train_fold_std": round(float(sd[j]), 6),
                            "z_score": round(z_val, 3),
                            "abs_z": round(abs(z_val), 3),
                        })

    rows.sort(key=lambda r: float(r["abs_z"]), reverse=True)
    return rows


# ---------------------------------------------------------------------------
# 3. Exact Point-Equal & Cell-Equal Multi-Prefix Evaluator & Paired Bootstrap
# ---------------------------------------------------------------------------

def evaluate_delta_at_S_exact(
    delta_pred: np.ndarray,      # [N, 5000]
    split_data: Dict[str, Any],
    pred_anchor_S: np.ndarray,   # [N]
    S: int,
) -> Dict[str, Any]:
    """Evaluate Delta_SOH(h=1..5000) from cutoff S storing raw per-cell error numerators & counts."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])
    datasets = list(split_data.get("dataset", ["UNKNOWN"] * n))

    cell_ape_sum = np.zeros(n, dtype=np.float64)
    cell_ape_pts = np.zeros(n, dtype=np.int64)
    cell_mape = np.full(n, np.nan, dtype=np.float64)

    cell_chg_sq = np.zeros(n, dtype=np.float64)
    cell_nmdec = np.zeros(n, dtype=np.int64)
    cell_chg = np.full(n, np.nan, dtype=np.float64)
    valid_chg = np.zeros(n, dtype=bool)

    cell_tot_sq = np.zeros(n, dtype=np.float64)
    cell_nm = np.zeros(n, dtype=np.int64)
    cell_anc_sq = np.full(n, np.nan, dtype=np.float64)

    ov_sq = 0.0
    ov_nm = 0
    ov_ape = 0.0
    ov_ape_pts = 0
    ov_chg_sq = 0.0
    ov_nmdec = 0
    ov_anc_sq = 0.0
    ov_nanc = 0

    hrz = {
        hn: {"n_m": 0, "sq_m": 0.0, "ape_m": 0.0, "ape_pts": 0, "n_mdec": 0, "chg_sq": 0.0, "c_chg": []}
        for hn, _, _ in HORIZON_BUCKETS
    }

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > S]
        if len(fut_c) == 0:
            continue
        h_vals = fut_c - S
        h_idx = h_vals - 1
        p_f = float(pred_anchor_S[i]) + delta_pred[i, h_idx]
        y_f = y_all[i, fut_c - 1]
        err = p_f - y_f
        am = y_f > 0.01

        sq_i = float(np.sum(err * err))
        ov_nm += len(fut_c)
        ov_sq += sq_i
        cell_tot_sq[i] = sq_i
        cell_nm[i] = len(fut_c)

        if np.any(am):
            ap = float(np.sum(np.abs(err[am]) / y_f[am]))
            ov_ape += ap
            ov_ape_pts += int(am.sum())
            cell_ape_sum[i] = ap
            cell_ape_pts[i] = int(am.sum())
            cell_mape[i] = 100.0 * ap / int(am.sum())

        s_valid = bool(lv_all[i, S - 1])
        e_anc = float(pred_anchor_S[i] - y_all[i, S - 1]) if s_valid else 0.0
        if s_valid:
            anc_sq_i = e_anc * e_anc
            ov_anc_sq += anc_sq_i
            ov_nanc += 1
            cell_anc_sq[i] = anc_sq_i

            ech = err - e_anc
            csq = float(np.sum(ech * ech))
            ov_nmdec += len(fut_c)
            ov_chg_sq += csq
            cell_chg_sq[i] = csq
            cell_nmdec[i] = len(fut_c)
            cell_chg[i] = csq / len(fut_c)
            valid_chg[i] = True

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
                c_sq_h = float(np.sum(ech_h * ech_h))
                hr["n_mdec"] += int(hsel.sum())
                hr["chg_sq"] += c_sq_h
                hr["c_chg"].append(c_sq_h / int(hsel.sum()))

    ds_arr = np.asarray(datasets)
    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in sorted(set(datasets)):
        sel = ds_arr == ds
        sel_a = sel & (cell_ape_pts > 0)
        sel_c = sel & valid_chg
        tot_ap = int(cell_ape_pts[sel_a].sum())
        tot_mc = int(cell_nmdec[sel_c].sum())
        by_dataset[ds] = {
            "n_cells": int(sel.sum()),
            "n_chg_cells": int(sel_c.sum()),
            "point_mape_pct": 100.0 * float(cell_ape_sum[sel_a].sum()) / max(tot_ap, 1) if tot_ap > 0 else float("nan"),
            "cell_mape_pct": float(np.nanmean(cell_mape[sel_a])) if np.any(sel_a) else float("nan"),
            "point_change_mse": float(cell_chg_sq[sel_c].sum()) / max(tot_mc, 1) if tot_mc > 0 else float("nan"),
            "cell_change_mse": float(np.nanmean(cell_chg[sel_c])) if np.any(sel_c) else float("nan"),
        }

    return {
        "S": int(S),
        "overall": {
            "point_mape_pct": 100.0 * ov_ape / max(ov_ape_pts, 1) if ov_ape_pts > 0 else float("nan"),
            "cell_mape_pct": float(np.nanmean(cell_mape)) if np.any(np.isfinite(cell_mape)) else float("nan"),
            "point_total_mse": ov_sq / max(ov_nm, 1) if ov_nm > 0 else float("nan"),
            "rmse": math.sqrt(ov_sq / max(ov_nm, 1)) if ov_nm > 0 else float("nan"),
            "point_change_mse": ov_chg_sq / max(ov_nmdec, 1) if ov_nmdec > 0 else float("nan"),
            "cell_change_mse": float(np.mean(cell_chg[valid_chg])) if np.any(valid_chg) else float("nan"),
            "anchor_mse": ov_anc_sq / max(ov_nanc, 1) if ov_nanc > 0 else float("nan"),
            "n_valid_cells": int((cell_nm > 0).sum()),
            "n_chg_cells": int(valid_chg.sum()),
            "n_pts": int(ov_nm),
            "n_ape_pts": int(ov_ape_pts),
            "n_mdec": int(ov_nmdec),
        },
        "horizons": {
            hn: {
                "point_mape_pct": 100.0 * v["ape_m"] / max(v["ape_pts"], 1) if v["ape_pts"] > 0 else float("nan"),
                "point_change_mse": v["chg_sq"] / max(v["n_mdec"], 1) if v["n_mdec"] > 0 else float("nan"),
                "cell_change_mse": float(np.mean(v["c_chg"])) if v["c_chg"] else float("nan"),
                "n_pts": int(v["n_m"]),
            }
            for hn, v in hrz.items()
        },
        "by_dataset": by_dataset,
        "cell": {
            "ape_sum": cell_ape_sum,
            "ape_pts": cell_ape_pts,
            "pt_cell_mape_pct": cell_mape,   # at single S, pt & eq per-cell MAPE are identical
            "eq_cell_mape_pct": cell_mape,
            "chg_sq": cell_chg_sq,
            "n_mdec": cell_nmdec,
            "pt_cell_chg_mse": cell_chg,
            "eq_cell_chg_mse": cell_chg,
            "valid_chg": valid_chg,
        },
    }


def average_seed_evals_exact(ev42: Dict[str, Any], ev24: Dict[str, Any]) -> Dict[str, Any]:
    """2-seed mean preserving cumulative numerators and exact point-equal weighted invariants."""
    ov = {
        k: (ev42["overall"][k] if k.startswith("n_") else 0.5 * (ev42["overall"][k] + ev24["overall"][k]))
        for k in ev42["overall"]
    }
    hz = (
        {
            hn: {
                k: (ev42["horizons"][hn][k] if k == "n_pts" else 0.5 * (ev42["horizons"][hn][k] + ev24["horizons"][hn][k]))
                for k in ev42["horizons"][hn]
            }
            for hn in ev42["horizons"]
        }
        if "horizons" in ev42
        else {}
    )
    by_ds = {
        ds: {
            k: (ev42["by_dataset"][ds][k] if k.startswith("n_") else 0.5 * (ev42["by_dataset"][ds][k] + ev24["by_dataset"][ds][k]))
            for k in ev42["by_dataset"][ds]
        }
        for ds in ev42["by_dataset"]
    }
    c42, c24 = ev42["cell"], ev24["cell"]
    cell = {
        "ape_sum": 0.5 * (c42["ape_sum"] + c24["ape_sum"]),
        "ape_pts": c42["ape_pts"],
        "pt_cell_mape_pct": 0.5 * (c42["pt_cell_mape_pct"] + c24["pt_cell_mape_pct"]),
        "eq_cell_mape_pct": 0.5 * (c42["eq_cell_mape_pct"] + c24["eq_cell_mape_pct"]),
        "chg_sq": 0.5 * (c42["chg_sq"] + c24["chg_sq"]),
        "n_mdec": c42["n_mdec"],
        "pt_cell_chg_mse": 0.5 * (c42["pt_cell_chg_mse"] + c24["pt_cell_chg_mse"]),
        "eq_cell_chg_mse": 0.5 * (c42["eq_cell_chg_mse"] + c24["eq_cell_chg_mse"]),
        "valid_chg": c42["valid_chg"],
    }
    return {"S": ev42["S"], "overall": ov, "horizons": hz, "by_dataset": by_ds, "cell": cell}


def pool_multiprefix_exact(
    evals_by_S: Dict[int, Dict[str, Any]],
    split_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Pool S in {10,25,50,100} with exact per-cell cumulative point-equal numerators & equal-prefix cell-equal means."""
    n = len(split_data["file_name"])
    datasets = list(split_data.get("dataset", ["UNKNOWN"] * n))

    # Cumulative point-equal cell vectors: sum_S(num) / sum_S(denom)
    tot_ape_sum = sum(evals_by_S[S]["cell"]["ape_sum"] for S in PREFIX_GRID)
    tot_ape_pts = sum(evals_by_S[S]["cell"]["ape_pts"] for S in PREFIX_GRID)
    pt_cell_mape = np.where(tot_ape_pts > 0, 100.0 * tot_ape_sum / np.maximum(tot_ape_pts, 1), np.nan)

    tot_chg_sq = sum(evals_by_S[S]["cell"]["chg_sq"] for S in PREFIX_GRID)
    tot_nmdec = sum(evals_by_S[S]["cell"]["n_mdec"] for S in PREFIX_GRID)
    valid_chg = tot_nmdec > 0
    pt_cell_chg = np.where(valid_chg, tot_chg_sq / np.maximum(tot_nmdec, 1), np.nan)

    # Equal-prefix cell-equal (macro) cell vectors
    eq_cell_mape = np.nanmean(np.stack([evals_by_S[S]["cell"]["eq_cell_mape_pct"] for S in PREFIX_GRID], axis=0), axis=0)
    eq_chg_st = np.stack([evals_by_S[S]["cell"]["eq_cell_chg_mse"] for S in PREFIX_GRID], axis=0)
    eq_cell_chg = np.where(np.sum(np.isfinite(eq_chg_st), axis=0) > 0, np.nanmean(eq_chg_st, axis=0), np.nan)

    # Global point-equal & cell-equal metrics
    g_pt_mape = 100.0 * float(np.sum(tot_ape_sum)) / max(int(np.sum(tot_ape_pts)), 1)
    g_pt_chg = float(np.sum(tot_chg_sq[valid_chg])) / max(int(np.sum(tot_nmdec[valid_chg])), 1)
    g_eq_mape = float(np.nanmean(eq_cell_mape))
    g_eq_chg = float(np.nanmean(eq_cell_chg[valid_chg]))

    # Verify exact algebraic identity down to machine precision!
    sel_a = tot_ape_pts > 0
    assert abs(float(np.sum(pt_cell_mape[sel_a] * tot_ape_pts[sel_a]) / np.sum(tot_ape_pts[sel_a])) - g_pt_mape) < 1e-9
    assert abs(float(np.sum(pt_cell_chg[valid_chg] * tot_nmdec[valid_chg]) / np.sum(tot_nmdec[valid_chg])) - g_pt_chg) < 1e-12

    g_pt_tot_mse = sum(
        evals_by_S[S]["overall"]["point_total_mse"] * evals_by_S[S]["overall"]["n_pts"] for S in PREFIX_GRID
    ) / max(sum(evals_by_S[S]["overall"]["n_pts"] for S in PREFIX_GRID), 1)

    ds_arr = np.asarray(datasets)
    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in sorted(set(datasets)):
        sel = ds_arr == ds
        sa = sel & sel_a
        sc = sel & valid_chg
        by_dataset[ds] = {
            "n_cells": int(sel.sum()),
            "n_chg_cells": int(sc.sum()),
            "point_mape_pct": 100.0 * float(tot_ape_sum[sa].sum()) / max(int(tot_ape_pts[sa].sum()), 1),
            "cell_mape_pct": float(np.nanmean(eq_cell_mape[sa])),
            "point_change_mse": float(tot_chg_sq[sc].sum()) / max(int(tot_nmdec[sc].sum()), 1),
            "cell_change_mse": float(np.nanmean(eq_cell_chg[sc])),
        }

    return {
        "S": "ALL_S",
        "overall": {
            "point_mape_pct": g_pt_mape,
            "cell_mape_pct": g_eq_mape,
            "eq_prefix_point_mape_pct": float(np.mean([evals_by_S[S]["overall"]["point_mape_pct"] for S in PREFIX_GRID])),
            "eq_prefix_cell_mape_pct": float(np.mean([evals_by_S[S]["overall"]["cell_mape_pct"] for S in PREFIX_GRID])),
            "point_change_mse": g_pt_chg,
            "cell_change_mse": g_eq_chg,
            "eq_prefix_cell_change_mse": float(np.mean([evals_by_S[S]["overall"]["cell_change_mse"] for S in PREFIX_GRID])),
            "point_total_mse": g_pt_tot_mse,
            "anchor_mse": float(np.mean([evals_by_S[S]["overall"]["anchor_mse"] for S in PREFIX_GRID])),
            "n_valid_cells": int(n),
            "n_chg_cells": int(valid_chg.sum()),
            "n_pts": int(sum(evals_by_S[S]["overall"]["n_pts"] for S in PREFIX_GRID)),
            "n_ape_pts": int(np.sum(tot_ape_pts)),
            "n_mdec": int(np.sum(tot_nmdec)),
        },
        "by_dataset": by_dataset,
        "cell": {
            "ape_sum": tot_ape_sum,
            "ape_pts": tot_ape_pts,
            "pt_cell_mape_pct": pt_cell_mape,
            "eq_cell_mape_pct": eq_cell_mape,
            "chg_sq": tot_chg_sq,
            "n_mdec": tot_nmdec,
            "pt_cell_chg_mse": pt_cell_chg,
            "eq_cell_chg_mse": eq_cell_chg,
            "valid_chg": valid_chg,
        },
    }


def paired_bootstrap_exact(
    eval_scope: str,
    S_lbl: str,
    comp_name: str,
    ev_ref: Dict[str, Any],
    ev_arm: Dict[str, Any],
    clusters: np.ndarray,
    datasets: Sequence[str],
    *,
    protocol: str = "NA",
    include_ds: bool = False,
) -> List[Dict[str, Any]]:
    """Exact paired cluster bootstrap using cumulative numerator/point weights for point-equal metrics."""
    rows: List[Dict[str, Any]] = []
    ds_arr = np.asarray(datasets)
    unique_ds = sorted(set(datasets))
    cr, ca = ev_ref["cell"], ev_arm["cell"]
    valid_a = (cr["ape_pts"] > 0) & (ca["ape_pts"] > 0)
    valid_c = cr["valid_chg"] & ca["valid_chg"]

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
        if include_ds and mname in ("cell_mape_pct", "cell_change_mse"):
            for ds in unique_ds:
                ds_sel = (ds_arr == ds) & m_v
                if not np.any(ds_sel):
                    continue
                bd = paired_cluster_bootstrap(r_v[ds_sel], a_v[ds_sel], clusters[ds_sel], n_boot=10000, seed=2026)
                rows.append({
                    "eval_scope": eval_scope,
                    "protocol": protocol,
                    "S": S_lbl,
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


# ---------------------------------------------------------------------------
# 4. Fast Exact BMM ShallowMLP Trainer
# ---------------------------------------------------------------------------

def fit_predict_shallow_mlp_bmm(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    *,
    hidden_dim: int = 64,
    weight_decay: float = MLP_WEIGHT_DECAY,
    lr: float = MLP_LR,
    steps: int = MLP_STEPS,
    seed: int = 42,
) -> np.ndarray:
    """Identical ShallowMLP architecture & Gram loss using batched bmm contraction for ~3x faster CPU throughput."""
    D = X_tr.shape[1]
    K = gram_tr["r"].shape[1]
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    X_ev_t = torch.from_numpy(X_ev.astype(np.float32))
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    with isolated_cpu_seed(seed):
        net = nn.Sequential(
            nn.Linear(D, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, K),
        )
        with torch.no_grad():
            nn.init.normal_(net[-1].weight, std=1e-3)
            net[-1].bias.zero_()

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    net.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        kn = net(X_tr_t)
        quad = (kn.unsqueeze(1) @ G_t @ kn.unsqueeze(2)).sum() * scale
        lin = -2.0 * (kn * r_t).sum() * scale
        loss = quad + lin + c_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        return net(X_ev_t).numpy().astype(np.float64)
