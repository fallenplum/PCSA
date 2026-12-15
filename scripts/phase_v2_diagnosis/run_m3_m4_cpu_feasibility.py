#!/usr/bin/env python3
"""Phase V2-Diagnosis — Modules 3 & 4 (Pure CPU, Train_578 Primary + VAL_183 Dist Check ONLY).

Redlines:
  - ZERO retraining, ZERO model changes, ZERO Test_171 access (test_accessed = False).
  - Module 3 (192-pt grid timescale resolution): STRICTLY Train_578 ONLY.
  - Module 4 (Delta-V_aging feasibility & predictive partial Spearman):
      * Main statistics & ALL aging predictive correlations STRICTLY on Train_578 ONLY!
      * Separate VAL_183 distribution-consistency table ONLY (no fitting, no threshold selection).
  - Bonus: raw .pkl dt_raw quantiles for Module 1 (Cond 151 vs Stanford_2 other vs Other 6 domains).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import concurrent.futures
import csv
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr, rankdata, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase6.common import DEFAULT_BUNDLE_PATH, PREFIX_GRID, compute_ordered_id_sha256, write_strict_json
from scripts.phase6.vrcss_preflight import load_train_val_whitelist
from scripts.phase_intramamba.extract_intramamba_cache import (
    DEFAULT_INTRAMAMBA_NPZ,
    DT_CLIP_MAX_S,
    REST_THRESH_C,
    _monotone_inc_from_cap,
)
from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH

OUT_DIR = REPO_ROOT / "reports" / "phase_v2_diagnosis"
CANDIDATE_TAUS: Tuple[float, ...] = (10.0, 30.0, 45.0, 90.0, 180.0, 360.0, 900.0, 1800.0, 3600.0)
Z_GRID = np.linspace(0.0, 1.0, 101, dtype=np.float64)
MID_MASK = (Z_GRID >= 0.15 - 1e-9) & (Z_GRID <= 0.85 + 1e-9)
COND_151_ID = 151


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Exact rank partial Spearman correlation corr(x, y | z) via OLS residuals on ranks."""
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rz = rankdata(z).astype(np.float64)
    rz_c = rz - rz.mean()
    denom = float(np.dot(rz_c, rz_c))
    if denom < 1e-12:
        r, p = spearmanr(x, y)
        return float(r), float(p)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    res_x = rx_c - (float(np.dot(rx_c, rz_c)) / denom) * rz_c
    res_y = ry_c - (float(np.dot(ry_c, rz_c)) / denom) * rz_c
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return float("nan"), float("nan")
    r, p = pearsonr(res_x, res_y)
    return float(r), float(p)


# =============================================================================
# MODULE 3: 192-Point Resampled Grid Physical Timescale Resolution (Train_578)
# =============================================================================
def run_module3(bundle: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== MODULE 3: 192-Point Resampled Grid Timescale Resolution (Train_578 ONLY) ===", flush=True)
    z = np.load(DEFAULT_INTRAMAMBA_NPZ, allow_pickle=False)
    assert bool(np.asarray(z["test_accessed"]).reshape(-1)[0]) is False

    x9 = z["train_x9"].astype(np.float32)       # [578, 100, 192, 9]
    dt_sec = z["train_dt_sec"].astype(np.float32)  # [578, 100, 192]
    step_id = z["train_step_id"]                # [578, 100, 192]
    cyc_v = z["train_cyc_valid"].astype(bool)   # [578, 100]
    ds_arr = np.array(list(bundle["train"]["dataset"]))

    # Classify each valid token into CC_charge (0), CV_charge (1), Rest (2), CC_discharge (3)
    i_c = x9[:, :, :, 0]
    v_obs = x9[:, :, :, 4] + x9[:, :, :, 1]  # u_init + eta
    valid_tok = cyc_v[:, :, None] & (step_id < 3)
    chg_m = valid_tok & (step_id == 0)

    # Per-cycle charge max current & max voltage for clean CV-taper identification
    i_chg_only = np.where(chg_m, i_c, -1e9)
    i_chg_max = np.max(i_chg_only, axis=-1, keepdims=True)  # [578, 100, 1]
    v_chg_only = np.where(chg_m & (v_obs > 0.5) & (v_obs < 6.0), v_obs, -1e9)
    v_chg_max = np.max(v_chg_only, axis=-1, keepdims=True)

    is_cv = chg_m & (i_chg_max > 0.05) & (i_c < 0.85 * i_chg_max) & (
        (v_chg_max <= 0.0) | (v_obs >= v_chg_max - 0.025)
    )
    stage = np.full(step_id.shape, 255, dtype=np.uint8)
    stage[chg_m & (~is_cv)] = 0   # CC_charge
    stage[is_cv] = 1              # CV_charge
    stage[valid_tok & (step_id == 1)] = 2  # Rest
    stage[valid_tok & (step_id == 2)] = 3  # CC_discharge

    # Adjacent valid transition steps (j >= 1, both j-1 and j valid, dt > 0 or >= 0)
    adj_v = cyc_v[:, :, None] & (step_id[:, :, :-1] < 3) & (step_id[:, :, 1:] < 3)
    dt_adj = dt_sec[:, :, 1:]
    st_adj = stage[:, :, 1:]

    stage_names = [(0, "CC_charge"), (1, "CV_charge"), (2, "Rest"), (3, "CC_discharge"), (-1, "ALL_STAGE")]
    ds_list = sorted(set(ds_arr.tolist())) + ["ALL_TRAIN_578"]

    rows: List[Dict[str, Any]] = []
    tau_min_summary: Dict[str, Any] = {}

    for ds in ds_list:
        dm = np.ones(len(ds_arr), dtype=bool) if ds == "ALL_TRAIN_578" else (ds_arr == ds)
        dt_d = dt_adj[dm]
        st_d = st_adj[dm]
        av_d = adj_v[dm]

        for sid, sname in stage_names:
            sm = av_d if sid < 0 else (av_d & (st_d == sid))
            dts = dt_d[sm]
            if dts.size == 0:
                continue
            p10, p50, p90, p99 = [float(np.percentile(dts, q)) for q in (10, 50, 90, 99)]
            # Analytical tau_min bounds for retention >= 0.20 (exp(-dt/tau) >= 0.20 <=> tau >= dt / ln(5))
            tau_min_p50 = p50 / math.log(5.0)
            tau_min_p90 = p90 / math.log(5.0)

            for tau in CANDIDATE_TAUS:
                ret = np.exp(-dts / tau)
                r_p50 = float(np.median(ret))
                eff_pct = 100.0 * float(np.mean((ret >= 0.20) & (ret <= 0.98)))
                fast_pct = 100.0 * float(np.mean(ret < 0.20))
                slow_pct = 100.0 * float(np.mean(ret > 0.98))
                rows.append({
                    "dataset": ds, "stage": sname, "n_steps": int(dts.size),
                    "dt_p10_s": round(p10, 2), "dt_p50_s": round(p50, 2),
                    "dt_p90_s": round(p90, 2), "dt_p99_s": round(p99, 2),
                    "tau_min_p50_ret0p2_s": round(tau_min_p50, 1),
                    "tau_min_p90_ret0p2_s": round(tau_min_p90, 1),
                    "tau_s": tau,
                    "ret_p50": round(r_p50, 4),
                    "eff_band_0p2_0p98_pct": round(eff_pct, 2),
                    "too_fast_lt_0p2_pct": round(fast_pct, 2),
                    "too_slow_gt_0p98_pct": round(slow_pct, 2),
                })

            if sname == "ALL_STAGE":
                # Pick smallest tau achieving eff_band >= 50% and ret_p50 >= 0.20
                cand_eff = []
                for tau in CANDIDATE_TAUS:
                    ret = np.exp(-dts / tau)
                    ep = 100.0 * float(np.mean((ret >= 0.20) & (ret <= 0.98)))
                    rp = float(np.median(ret))
                    cand_eff.append((tau, rp, ep))
                tau_min_emp = next((t for t, rp, ep in cand_eff if rp >= 0.20 and ep >= 50.0), None)
                tau_min_summary[ds] = {
                    "dt_p50_s": round(p50, 2), "dt_p90_s": round(p90, 2),
                    "tau_min_analytic_p50_s": round(tau_min_p50, 1),
                    "tau_min_analytic_p90_s": round(tau_min_p90, 1),
                    "tau_min_emp_eff50_s": tau_min_emp,
                }
                print(
                    f"  [M3 {ds:13s}] dt p50={p50:6.2f}s p90={p90:6.2f}s | "
                    f"tau_min(p50/p90)={tau_min_p50:5.1f}/{tau_min_p90:5.1f}s | emp_tau_min={tau_min_emp}s",
                    flush=True,
                )

    print("  [MODULE 3 DONE]", flush=True)
    return rows, tau_min_summary


# =============================================================================
# MODULE 4: Cross-Cycle Voltage Shift Delta-V_aging Feasibility (Raw PKLs)
# =============================================================================
def _extract_cell_zgrid(task: Tuple[str, str, str, int, int, float, str]) -> Dict[str, Any]:
    split_name, fn, ds, cell_idx, ac_id, nom_q_meta, pkl_path = task
    with open(pkl_path, "rb") as f:
        pdata = pickle.load(f)

    nom_q = float(pdata.get("nominal_capacity_in_Ah") or nom_q_meta or 1.0)
    if not (math.isfinite(nom_q) and nom_q > 1e-4):
        nom_q = float(nom_q_meta) if math.isfinite(nom_q_meta) and nom_q_meta > 1e-4 else 1.0

    cyc_map: Dict[int, Dict[str, Any]] = {}
    for cyc in pdata.get("cycle_data", []):
        cn = int(cyc.get("cycle_number", 0) or 0)
        if 1 <= cn <= PREFIX_LEN:
            cyc_map[cn] = cyc

    # Store [2, 100, 101]: br=0 charge, br=1 discharge
    v_grid = np.full((2, PREFIX_LEN, 101), np.nan, dtype=np.float32)
    i_grid = np.full((2, PREFIX_LEN, 101), np.nan, dtype=np.float32)
    cc_grid = np.zeros((2, PREFIX_LEN, 101), dtype=bool)
    br_valid = np.zeros((2, PREFIX_LEN), dtype=bool)

    raw_dts_cell: List[float] = []

    for cn in range(1, PREFIX_LEN + 1):
        c_idx = cn - 1
        cyc = cyc_map.get(cn)
        if cyc is None:
            continue
        v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        qch = np.asarray(cyc.get("charge_capacity_in_Ah", []), dtype=np.float64)
        qdis = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        t_raw = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
        n_raw = int(v.size)
        if n_raw < 4 or cur.size != n_raw:
            continue

        fin = np.isfinite(v) & (v >= 0.5) & (v <= 6.0) & np.isfinite(cur) & (np.abs(cur) <= 500.0)
        idx = np.flatnonzero(fin)
        if idx.size < 4:
            continue

        v_a = v[idx]
        i_a = cur[idx] / nom_q
        has_t = (t_raw.size == n_raw) and np.isfinite(t_raw[idx]).all()
        if has_t:
            dt_d = np.diff(t_raw[idx])
            dt_pos = dt_d[(dt_d >= 0.0) & (dt_d <= DT_CLIP_MAX_S)]
            if split_name == "val" and dt_pos.size > 0:
                step = max(1, dt_pos.size // 20)
                raw_dts_cell.extend(dt_pos[::step].tolist())

        for br in (0, 1):
            mask_b = (i_a >= REST_THRESH_C) if br == 0 else (i_a <= -REST_THRESH_C)
            b_idx = np.flatnonzero(mask_b)
            if b_idx.size < 5:
                continue
            vb = v_a[b_idx]
            ib = i_a[b_idx]
            q_arr = qch[idx[b_idx]] if (br == 0 and qch.size == n_raw) else (
                qdis[idx[b_idx]] if (br == 1 and qdis.size == n_raw) else np.zeros(b_idx.size)
            )
            inc = _monotone_inc_from_cap(q_arr, nom_q)
            q_cum = np.cumsum(inc)
            q_tot = float(q_cum[-1])
            if q_tot <= max(1e-4 * nom_q, 1e-6):
                continue
            z_b = np.clip(q_cum / q_tot, 0.0, 1.0)
            # Keep strictly increasing unique z for clean linear interpolation onto 101-pt grid
            _, uniq_i = np.unique(z_b, return_index=True)
            if uniq_i.size < 4:
                continue
            z_u, v_u, i_u = z_b[uniq_i], vb[uniq_i], ib[uniq_i]
            v_int = np.interp(Z_GRID, z_u, v_u)
            i_int = np.interp(Z_GRID, z_u, i_u)
            # Mask outside observed [z_u[0], z_u[-1]]
            in_supp = (Z_GRID >= z_u[0] - 1e-6) & (Z_GRID <= z_u[-1] + 1e-6)
            v_int[~in_supp] = np.nan
            i_int[~in_supp] = np.nan

            # CC mask: for charge, exclude CV taper (V >= V_max - 0.025V & I < 0.85 * I_max); for discharge, all valid active
            if br == 0:
                i_max = float(np.nanmax(i_int))
                v_max = float(np.nanmax(v_int))
                is_cv = in_supp & (i_int < 0.85 * i_max) & (v_int >= v_max - 0.025)
                cc_m = in_supp & (~is_cv)
            else:
                cc_m = in_supp.copy()

            v_grid[br, c_idx] = v_int.astype(np.float32)
            i_grid[br, c_idx] = i_int.astype(np.float32)
            cc_grid[br, c_idx] = cc_m
            br_valid[br, c_idx] = True

    return {
        "split": split_name, "cell_idx": cell_idx, "dataset": ds, "file_name": fn,
        "aging_condition_id": ac_id,
        "v_grid": v_grid, "i_grid": i_grid, "cc_grid": cc_grid, "br_valid": br_valid,
        "raw_dts_val": raw_dts_cell,
    }


def run_module4(bundle: Dict[str, Any], meta: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("\n=== MODULE 4: Cross-Cycle Delta-V_aging Feasibility (Train_578 Primary + VAL_183 Dist Check) ===", flush=True)
    wl = load_train_val_whitelist()
    tasks = []
    for sp_name, sp_data, meta_sp in (("train", bundle["train"], meta["train"]), ("val", bundle["val"], meta["val"])):
        fns = list(sp_data["file_name"])
        dss = list(sp_data["dataset"])
        acs = sp_data["aging_condition_id"].numpy().astype(int).tolist()
        nom_qs = np.asarray(meta_sp["nom_q_ah"], dtype=np.float64)
        for i in range(len(fns)):
            info = wl[(sp_name, fns[i])]
            tasks.append((sp_name, fns[i], dss[i], i, acs[i], float(nom_qs[i]), info["pkl_path"]))

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        res_all = list(ex.map(_extract_cell_zgrid, tasks, chunksize=8))

    tr_res = sorted([r for r in res_all if r["split"] == "train"], key=lambda r: r["cell_idx"])
    va_res = sorted([r for r in res_all if r["split"] == "val"], key=lambda r: r["cell_idx"])
    assert len(tr_res) == 578 and len(va_res) == 183

    # Raw dt_raw supplement for Module 1 (VAL_183 Cond 151 vs Stanford_2 other vs Other 6 domains)
    m1_raw_rows = []
    for lbl, filt in (
        ("Stanford_2_Cond151_ALL3", lambda r: r["dataset"] == "Stanford_2" and r["aging_condition_id"] == COND_151_ID),
        ("Stanford_2_Other38", lambda r: r["dataset"] == "Stanford_2" and r["aging_condition_id"] != COND_151_ID),
        ("Other_6_Domains_142", lambda r: r["dataset"] != "Stanford_2"),
    ):
        dts = np.array([v for r in va_res if filt(r) for v in r["raw_dts_val"]], dtype=np.float64)
        m1_raw_rows.append({
            "subgroup": lbl,
            "n_raw_dt_samples": int(dts.size),
            "raw_dt_p50_s": round(float(np.percentile(dts, 50)), 2) if dts.size else 0.0,
            "raw_dt_p90_s": round(float(np.percentile(dts, 90)), 2) if dts.size else 0.0,
            "raw_dt_p99_s": round(float(np.percentile(dts, 99)), 2) if dts.size else 0.0,
            "raw_dt_max_s": round(float(np.max(dts)), 2) if dts.size else 0.0,
        })

    # Module 4.1 & 4.2: Matching rates, jitter/SNR, and S=10 early activation check
    feas_rows: List[Dict[str, Any]] = []
    # Also cache Train_578 per-cell features for Module 4.3 correlations
    # feats_tr[(br, S)][cell_idx] = dict(dv_mean, dv_abs_mean, dv_std, dv_slope, c_ref_idx)
    feats_tr: Dict[Tuple[int, int], List[Optional[Dict[str, float]]]] = {
        (br, S): [None] * 578 for br in (0, 1) for S in PREFIX_GRID
    }

    for sp_tag, sp_list in (("Train_578_PRIMARY", tr_res), ("VAL_183_DIST_CHECK", va_res)):
        by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in sp_list:
            by_ds[r["dataset"]].append(r)

        for br, br_name in ((0, "Charge"), (1, "Discharge")):
            # Compute per-cell reference cycle & per-cycle matched stats once
            cell_stats = []
            for r in sp_list:
                bv = r["br_valid"][br]  # [100]
                vg = r["v_grid"][br]    # [100, 101]
                ig = r["i_grid"][br]    # [100, 101]
                cg = r["cc_grid"][br]   # [100, 101]

                # Earliest valid non-first cycle in {2,3,4,5} (0-based 1..4), fallback 0
                c_ref = next((ci for ci in (1, 2, 3, 4) if bv[ci]), None)
                if c_ref is None:
                    c_ref = 0 if bv[0] else None
                if c_ref is None:
                    cell_stats.append({"r": r, "c_ref": None})
                    continue

                v_ref = vg[c_ref]
                i_ref = ig[c_ref]
                cc_ref = cg[c_ref]
                tol_i = np.maximum(0.05, 0.05 * np.abs(i_ref))

                # Per-cycle arrays
                full_dv_abs_list = {}
                mid_dv_abs_list = {}
                mid_dv_signed_mean = np.full(PREFIX_LEN, np.nan, dtype=np.float64)
                mid_dv_abs_mean = np.full(PREFIX_LEN, np.nan, dtype=np.float64)
                mid_dv_std = np.full(PREFIX_LEN, np.nan, dtype=np.float64)
                strict_cyc_ok = np.zeros(PREFIX_LEN, dtype=bool)
                strict_pt_frac = np.full(PREFIX_LEN, np.nan, dtype=np.float64)
                mid_cyc_ok = np.zeros(PREFIX_LEN, dtype=bool)
                mid_pt_frac = np.full(PREFIX_LEN, np.nan, dtype=np.float64)

                for c_i in range(c_ref + 1, PREFIX_LEN):
                    if not bv[c_i]:
                        continue
                    vc, ic, ccc = vg[c_i], ig[c_i], cg[c_i]
                    both_fin = np.isfinite(vc) & np.isfinite(v_ref) & np.isfinite(ic) & np.isfinite(i_ref)
                    if not both_fin.any():
                        continue
                    strict_m = both_fin & (np.abs(ic - i_ref) <= tol_i)
                    mid_m = strict_m & MID_MASK & ccc & cc_ref
                    strict_pt_frac[c_i] = float(strict_m.sum()) / 101.0
                    mid_pt_frac[c_i] = float(mid_m.sum()) / float(MID_MASK.sum())
                    strict_cyc_ok[c_i] = strict_m.sum() >= 10
                    mid_cyc_ok[c_i] = mid_m.sum() >= 10

                    if strict_m.any():
                        full_dv_abs_list[c_i] = np.abs(vc[strict_m] - v_ref[strict_m]) * 1000.0
                    if mid_m.any():
                        dv_m = (vc[mid_m] - v_ref[mid_m]) * 1000.0  # mV
                        mid_dv_abs_list[c_i] = np.abs(dv_m)
                        mid_dv_signed_mean[c_i] = float(np.mean(dv_m))
                        mid_dv_abs_mean[c_i] = float(np.mean(np.abs(dv_m)))
                        mid_dv_std[c_i] = float(np.std(dv_m))

                # Extract summary features for Train_578 correlations at each S
                if sp_tag == "Train_578_PRIMARY":
                    ci_cell = r["cell_idx"]
                    for S in PREFIX_GRID:
                        valid_cs = [c for c in range(c_ref + 1, S) if mid_cyc_ok[c] and np.isfinite(mid_dv_signed_mean[c])]
                        if len(valid_cs) >= 1:
                            last_c = valid_cs[-1]
                            if len(valid_cs) >= 2:
                                xs = np.array(valid_cs, dtype=np.float64)
                                ys = mid_dv_signed_mean[valid_cs]
                                sl = float(np.polyfit(xs, ys, 1)[0])
                            else:
                                sl = float(mid_dv_signed_mean[last_c] / max(last_c - c_ref, 1))
                            feats_tr[(br, S)][ci_cell] = {
                                "c_ref": float(c_ref),
                                "dv_mean": float(mid_dv_signed_mean[last_c]),
                                "dv_abs_mean": float(mid_dv_abs_mean[last_c]),
                                "dv_std": float(mid_dv_std[last_c]),
                                "dv_slope": sl,
                            }

                cell_stats.append({
                    "r": r, "c_ref": c_ref, "bv": bv,
                    "strict_cyc_ok": strict_cyc_ok, "strict_pt_frac": strict_pt_frac,
                    "mid_cyc_ok": mid_cyc_ok, "mid_pt_frac": mid_pt_frac,
                    "full_dv_abs": full_dv_abs_list, "mid_dv_abs": mid_dv_abs_list,
                    "mid_dv_signed_mean": mid_dv_signed_mean,
                })

            # Aggregate by dataset & ALL for each S
            for ds in sorted(by_ds.keys()) + ["ALL"]:
                sub_cs = cell_stats if ds == "ALL" else [x for x in cell_stats if x["r"]["dataset"] == ds]
                for S in PREFIX_GRID:
                    tot_cycs = 0
                    s_ok_cycs = 0
                    m_ok_cycs = 0
                    s_pt_f, m_pt_f = [], []
                    full_abs_vals, mid_abs_vals = [], []
                    # S=10 early activation / sign-reversal counters
                    s10_valid_cells = 0
                    s10_near0_2mv = 0
                    s10_near0_5mv = 0
                    s10_rev_vs_s100 = 0
                    s10_rev_phys = 0

                    for cs in sub_cs:
                        c_ref = cs["c_ref"]
                        if c_ref is None or c_ref >= S - 1:
                            continue
                        for c_i in range(c_ref + 1, S):
                            if not cs["bv"][c_i]:
                                continue
                            tot_cycs += 1
                            if cs["strict_cyc_ok"][c_i]:
                                s_ok_cycs += 1
                            if cs["mid_cyc_ok"][c_i]:
                                m_ok_cycs += 1
                            if np.isfinite(cs["strict_pt_frac"][c_i]):
                                s_pt_f.append(cs["strict_pt_frac"][c_i])
                            if np.isfinite(cs["mid_pt_frac"][c_i]):
                                m_pt_f.append(cs["mid_pt_frac"][c_i])
                            if c_i in cs["full_dv_abs"]:
                                full_abs_vals.append(cs["full_dv_abs"][c_i])
                            if c_i in cs["mid_dv_abs"]:
                                mid_abs_vals.append(cs["mid_dv_abs"][c_i])

                        if S == 10:
                            # Compare endpoint <= 10 vs endpoint <= 100
                            v10 = [cs["mid_dv_signed_mean"][c] for c in range(c_ref + 1, 10) if np.isfinite(cs["mid_dv_signed_mean"][c])]
                            v100 = [cs["mid_dv_signed_mean"][c] for c in range(80, 100) if np.isfinite(cs["mid_dv_signed_mean"][c])]
                            if v10:
                                val10 = float(v10[-1])
                                s10_valid_cells += 1
                                if abs(val10) < 2.0:
                                    s10_near0_2mv += 1
                                if abs(val10) < 5.0:
                                    s10_near0_5mv += 1
                                # Physical expectation with aging impedance rise: Charge dV > 0, Discharge dV < 0
                                if (br == 0 and val10 < -1.0) or (br == 1 and val10 > 1.0):
                                    s10_rev_phys += 1
                                if v100 and (val10 * float(np.median(v100)) < 0.0):
                                    s10_rev_vs_s100 += 1

                    fa = np.concatenate(full_abs_vals) if full_abs_vals else np.array([])
                    ma = np.concatenate(mid_abs_vals) if mid_abs_vals else np.array([])
                    feas_rows.append({
                        "split": sp_tag, "branch": br_name, "dataset": ds, "S": S,
                        "n_cells": len(sub_cs), "n_eval_cycles": tot_cycs,
                        "strict_cyc_match_pct": round(100.0 * s_ok_cycs / max(tot_cycs, 1), 2),
                        "strict_pt_match_pct": round(100.0 * float(np.mean(s_pt_f)), 2) if s_pt_f else 0.0,
                        "mid_cc_cyc_match_pct": round(100.0 * m_ok_cycs / max(tot_cycs, 1), 2),
                        "mid_cc_pt_match_pct": round(100.0 * float(np.mean(m_pt_f)), 2) if m_pt_f else 0.0,
                        "full_abs_dv_p50_mv": round(float(np.percentile(fa, 50)), 2) if fa.size else "",
                        "full_abs_dv_p95_mv": round(float(np.percentile(fa, 95)), 2) if fa.size else "",
                        "full_abs_dv_p99_mv": round(float(np.percentile(fa, 99)), 2) if fa.size else "",
                        "full_spike_gt100mv_pct": round(100.0 * float(np.mean(fa > 100.0)), 3) if fa.size else "",
                        "mid_abs_dv_p50_mv": round(float(np.percentile(ma, 50)), 2) if ma.size else "",
                        "mid_abs_dv_p95_mv": round(float(np.percentile(ma, 95)), 2) if ma.size else "",
                        "mid_abs_dv_p99_mv": round(float(np.percentile(ma, 99)), 2) if ma.size else "",
                        "mid_spike_gt100mv_pct": round(100.0 * float(np.mean(ma > 100.0)), 3) if ma.size else "",
                        "s10_near0_lt2mv_pct": round(100.0 * s10_near0_2mv / max(s10_valid_cells, 1), 1) if S == 10 else "",
                        "s10_near0_lt5mv_pct": round(100.0 * s10_near0_5mv / max(s10_valid_cells, 1), 1) if S == 10 else "",
                        "s10_rev_vs_s100_pct": round(100.0 * s10_rev_vs_s100 / max(s10_valid_cells, 1), 1) if S == 10 else "",
                        "s10_rev_phys_pct": round(100.0 * s10_rev_phys / max(s10_valid_cells, 1), 1) if S == 10 else "",
                    })
                    if ds == "ALL" and sp_tag == "Train_578_PRIMARY":
                        print(
                            f"  [M4 Train {br_name:9s} S={S:3d}] strict_cyc={feas_rows[-1]['strict_cyc_match_pct']:5.1f}% "
                            f"mid_cyc={feas_rows[-1]['mid_cc_cyc_match_pct']:5.1f}% | "
                            f"full_p50/p95/sp100={feas_rows[-1]['full_abs_dv_p50_mv']}/{feas_rows[-1]['full_abs_dv_p95_mv']}mV/{feas_rows[-1]['full_spike_gt100mv_pct']}% | "
                            f"mid_p50/p95/sp100={feas_rows[-1]['mid_abs_dv_p50_mv']}/{feas_rows[-1]['mid_abs_dv_p95_mv']}mV/{feas_rows[-1]['mid_spike_gt100mv_pct']}%",
                            flush=True,
                        )

    # Module 4.3: Predictive Spearman & Partial Spearman (controlling for early dSOH) STRICTLY on Train_578!
    tr_sp = bundle["train"]
    y_soh_tr = tr_sp["soh_target"].numpy().astype(np.float64)    # [578, 5000]
    y_val_tr = tr_sp["soh_label_valid"].numpy().astype(bool)
    ds_tr = np.array(list(tr_sp["dataset"]))
    anchor_tr = {S: bundle["raw_r3_tr"][S]["a_S"].astype(np.float64) for S in PREFIX_GRID}

    corr_rows: List[Dict[str, Any]] = []
    for S in PREFIX_GRID:
        # Compute future degradation targets & early dSOH baseline strictly on Train_578
        deg_h200 = np.full(578, np.nan, dtype=np.float64)
        deg_h500 = np.full(578, np.nan, dtype=np.float64)
        deg_rate = np.full(578, np.nan, dtype=np.float64)
        dsoh_early = np.full(578, np.nan, dtype=np.float64)

        for ci in range(578):
            a_s = float(anchor_tr[S][ci])
            # Early reference SOH from earliest valid cycle in 2..5 (indices 1..4), fallback 0
            v_early = [k for k in (1, 2, 3, 4) if y_val_tr[ci, k]]
            c0 = v_early[0] if v_early else (0 if y_val_tr[ci, 0] else None)
            if c0 is not None and math.isfinite(a_s):
                dsoh_early[ci] = float(y_soh_tr[ci, c0]) - a_s

            # Future +200 and +500 cycle SOH drops (index S-1+h, allow nearest valid within +/-5 cycles if exact missing)
            for h_step, arr_tgt in ((200, deg_h200), (500, deg_h500)):
                t_idx = S - 1 + h_step
                if t_idx < y_soh_tr.shape[1] and y_val_tr[ci, t_idx]:
                    arr_tgt[ci] = a_s - float(y_soh_tr[ci, t_idx])
                else:
                    # Fallback within +/-3 cycles
                    for off in (1, -1, 2, -2, 3, -3):
                        j = t_idx + off
                        if S <= j < y_soh_tr.shape[1] and y_val_tr[ci, j]:
                            arr_tgt[ci] = a_s - float(y_soh_tr[ci, j])
                            break
            # Full future trajectory mean degradation rate per 1000 cycles
            fut_pos = np.nonzero(y_val_tr[ci, S:])[0] + S
            if fut_pos.size >= 5:
                t_last = int(fut_pos[-1])
                deg_rate[ci] = 1000.0 * (a_s - float(y_soh_tr[ci, t_last])) / float(t_last - (S - 1))

        targets = [("deg_h200", deg_h200), ("deg_h500", deg_h500), ("deg_rate_per1k", deg_rate)]
        for br, br_name in ((0, "Charge"), (1, "Discharge")):
            f_list = feats_tr[(br, S)]
            feat_arrays = {
                fn_k: np.array([f[fn_k] if f is not None else np.nan for f in f_list], dtype=np.float64)
                for fn_k in ("dv_mean", "dv_abs_mean", "dv_std", "dv_slope")
            }
            for ds in ["ALL_TRAIN_578"] + sorted(set(ds_tr.tolist())):
                dm = np.ones(578, dtype=bool) if ds == "ALL_TRAIN_578" else (ds_tr == ds)
                for tgt_name, y_tgt in targets:
                    for fn_k, x_arr in feat_arrays.items():
                        ok = dm & np.isfinite(x_arr) & np.isfinite(y_tgt) & np.isfinite(dsoh_early)
                        n_ok = int(ok.sum())
                        if n_ok < 10:
                            continue
                        xv, yv, zv = x_arr[ok], y_tgt[ok], dsoh_early[ok]
                        if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
                            continue
                        r_dv, p_dv = spearmanr(xv, yv)
                        r_soh, p_soh = spearmanr(zv, yv)
                        r_part, p_part = _partial_spearman(xv, yv, zv)
                        corr_rows.append({
                            "split": "Train_578_ONLY", "S": S, "branch": br_name, "dataset": ds,
                            "target": tgt_name, "feature": fn_k, "n_cells": n_ok,
                            "spearman_dv": round(float(r_dv), 4),
                            "p_dv": round(float(p_dv), 6),
                            "spearman_dsoh_baseline": round(float(r_soh), 4),
                            "partial_spearman_dv_given_dsoh": round(float(r_part), 4) if math.isfinite(r_part) else "",
                            "p_partial": round(float(p_part), 6) if math.isfinite(p_part) else "",
                        })
                        if ds == "ALL_TRAIN_578" and tgt_name in ("deg_h500", "deg_rate_per1k") and fn_k in ("dv_mean", "dv_abs_mean", "dv_slope"):
                            print(
                                f"  [M4 CORR S={S:3d} {br_name:9s} {tgt_name:14s} {fn_k:11s}] n={n_ok:3d} | "
                                f"rho(dV)={r_dv:+.3f} vs rho(dSOH)={r_soh:+.3f} | partial(dV|dSOH)={r_part:+.3f} (p={p_part:.1e})",
                                flush=True,
                            )

    print("  [MODULE 4 DONE]", flush=True)
    return m1_raw_rows, feas_rows, corr_rows


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = torch.load(DEFAULT_BUNDLE_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    meta = torch.load(DEFAULT_META_PATH, map_location="cpu", weights_only=False)
    assert meta.get("test_accessed") is False and "test" not in meta

    m3_rows, tau_min_sum = run_module3(bundle)
    m1_raw_rows, m4_feas_rows, m4_corr_rows = run_module4(bundle, meta)

    _write_csv(OUT_DIR / "m3_timescale_resolution.csv", m3_rows)
    _write_csv(OUT_DIR / "m1_raw_dt_supplement.csv", m1_raw_rows)
    _write_csv(OUT_DIR / "m4_delta_v_feasibility.csv", m4_feas_rows)
    _write_csv(OUT_DIR / "m4_delta_v_correlations.csv", m4_corr_rows)

    write_strict_json(OUT_DIR / "m3_m4_cpu_receipt.json", {
        "phase": "Phase V2-Diagnosis (Modules 3 & 4 CPU Feasibility Audit)",
        "test_accessed": False,
        "train_ordered_id_sha256": compute_ordered_id_sha256(bundle["train"]["file_name"]),
        "val_ordered_id_sha256": compute_ordered_id_sha256(bundle["val"]["file_name"]),
        "m3_tau_min_summary_train578": tau_min_sum,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    print(f"\n[M3_M4_DONE] Saved 5 files to {OUT_DIR} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
