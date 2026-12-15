#!/usr/bin/env python3
"""ElectroSSM v2 Stage 1A: Pure-CPU Raw Waveform & Aux Dynamics Window Audit (Train_578 ONLY).

Audits strictly on Train_578 (c=1..100, ZERO VAL/Test usage for protocol decisions):
  1. Raw time continuity, discontinuities (dt<=0, dt>3600s, missing t), sampling resolution (p10/p50/p90).
  2. Resampled intramamba_cache_notest.npz audit (Section 3): large token dt gaps, cross-step transitions,
     and intra-interval current variation collapsed by capacity resampling.
  3. Aux short-term voltage-change prediction windows at target horizons {30s, 120s, 600s} (tol=+20%,
     first real measured point at or after t+h inside the same contiguous time segment, NO interpolation):
     per-dataset valid cells, valid cycles, candidate cutoffs, per-horizon coverage, actual elapsed-time
     distribution, and pure-rest vs loaded vs mixed window fractions.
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
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase6.common import DEFAULT_BUNDLE_PATH, compute_ordered_id_sha256, write_strict_json
from scripts.phase6.vrcss_preflight import load_train_val_whitelist
from scripts.phase_intramamba.extract_intramamba_cache import (
    DEFAULT_INTRAMAMBA_NPZ,
    DT_CLIP_MAX_S,
    REST_THRESH_C,
)
from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH

HORIZONS_SEC: Tuple[float, ...] = (30.0, 120.0, 600.0)
TOL_FRAC = 0.20  # [h, 1.2 * h]
MIN_PREFIX_PTS = 8  # require at least 8 raw points in segment up to cutoff
OUT_DIR = REPO_ROOT / "reports" / "phase_electrossm_v2"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _audit_one_cell(task: Tuple[str, str, int, float, str]) -> Dict[str, Any]:
    fn, ds, cell_idx, nom_q_meta, pkl_path = task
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

    n_cyc_present = 0
    n_cyc_c4plus = 0
    n_cyc_with_any_win = 0
    n_cyc_with_rest_win = 0
    n_segs_tot = 0
    n_disc_breaks = 0
    raw_dt_samples: List[float] = []

    # Candidate cutoffs evaluated on a fixed grid (up to 16 candidate cutoffs per cycle for fast unbiased audit)
    cand_cutoffs_tot = 0
    cand_with_any_h = 0
    h_hit_cnt = [0, 0, 0]
    h_actual_dt: List[List[float]] = [[], [], []]
    h_rest_win = [0, 0, 0]   # pure rest over (t_cut, idx_h]: max|i| < 0.02C
    h_load_win = [0, 0, 0]   # pure loaded over (t_cut, idx_h]: min|i| >= 0.02C
    h_mix_win = [0, 0, 0]    # mixed transition (e.g. load->rest or rest->load)
    h_abs_dv: List[List[float]] = [[], [], []]
    n_cyc_h_avail = [0, 0, 0]

    for cn in range(1, PREFIX_LEN + 1):
        cyc = cyc_map.get(cn)
        if cyc is None:
            continue
        v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        t_raw = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
        n_raw = int(v.size)
        if n_raw < 2 or cur.size != n_raw or t_raw.size != n_raw:
            continue

        fin = (
            np.isfinite(v) & (v >= 0.5) & (v <= 6.0)
            & np.isfinite(cur) & (np.abs(cur) <= 500.0)
            & np.isfinite(t_raw)
        )
        idx = np.flatnonzero(fin)
        if idx.size < 2:
            continue
        n_cyc_present += 1
        if cn >= 4:
            n_cyc_c4plus += 1

        v_a = v[idx]
        i_a = cur[idx] / nom_q
        t_a = t_raw[idx]
        m = int(idx.size)

        dt_raw = np.diff(t_a)
        pos_dt = dt_raw[(dt_raw > 0.0) & (dt_raw <= DT_CLIP_MAX_S)]
        if pos_dt.size > 0:
            if pos_dt.size > 20:
                step = max(1, pos_dt.size // 20)
                raw_dt_samples.extend(pos_dt[::step].tolist())
            else:
                raw_dt_samples.extend(pos_dt.tolist())

        # Contiguous segments: break strictly on dt_raw < -1e-6 or dt_raw > DT_CLIP_MAX_S
        breaks = np.flatnonzero((dt_raw < -1e-6) | (dt_raw > DT_CLIP_MAX_S))
        n_disc_breaks += int(breaks.size)
        seg_starts = np.concatenate([[0], breaks + 1])
        seg_ends = np.concatenate([breaks + 1, [m]])
        n_segs_tot += int(seg_starts.size)

        if cn < 4:
            continue

        # Check aux window availability across all contiguous segments in cycle cn >= 4
        cyc_has_any = False
        cyc_has_rest = False
        cyc_h_ok = [False, False, False]

        for s_i, e_i in zip(seg_starts, seg_ends):
            s_i, e_i = int(s_i), int(e_i)
            seg_len = e_i - s_i
            if seg_len <= MIN_PREFIX_PTS + 1:
                continue
            t_seg = t_a[s_i:e_i]
            v_seg = v_a[s_i:e_i]
            i_seg = i_a[s_i:e_i]

            # Sample up to 16 candidate cutoffs evenly across [MIN_PREFIX_PTS-1, seg_len-2]
            lo_c = MIN_PREFIX_PTS - 1
            hi_c = seg_len - 2
            if hi_c < lo_c:
                continue
            n_cand = min(16, hi_c - lo_c + 1)
            cands = np.unique(np.round(np.linspace(lo_c, hi_c, n_cand)).astype(np.int64))

            for c_pos in cands:
                cand_cutoffs_tot += 1
                t0 = float(t_seg[c_pos])
                v0 = float(v_seg[c_pos])
                any_h = False
                for hi_idx, h_sec in enumerate(HORIZONS_SEC):
                    # First real measured point at or after t0 + h_sec within [h_sec, 1.2 * h_sec]
                    t_tgt = t0 + h_sec
                    j = int(np.searchsorted(t_seg, t_tgt, side="left"))
                    if j <= c_pos:
                        j = c_pos + 1
                    if j < seg_len:
                        dt_act = float(t_seg[j] - t0)
                        if h_sec - 1e-6 <= dt_act <= (1.0 + TOL_FRAC) * h_sec + 1e-6:
                            any_h = True
                            cyc_h_ok[hi_idx] = True
                            h_hit_cnt[hi_idx] += 1
                            if len(h_actual_dt[hi_idx]) < 500:
                                h_actual_dt[hi_idx].append(dt_act)
                                h_abs_dv[hi_idx].append(abs(float(v_seg[j] - v0)) * 1000.0)
                            # Check rest/loaded over driving window (c_pos, j]
                            abs_i_drv = np.abs(i_seg[c_pos + 1 : j + 1])
                            if float(abs_i_drv.max()) < REST_THRESH_C:
                                h_rest_win[hi_idx] += 1
                                cyc_has_rest = True
                            elif float(abs_i_drv.min()) >= REST_THRESH_C:
                                h_load_win[hi_idx] += 1
                            else:
                                h_mix_win[hi_idx] += 1
                if any_h:
                    cand_with_any_h += 1
                    cyc_has_any = True

        if cyc_has_any:
            n_cyc_with_any_win += 1
        if cyc_has_rest:
            n_cyc_with_rest_win += 1
        for hi_idx in range(3):
            if cyc_h_ok[hi_idx]:
                n_cyc_h_avail[hi_idx] += 1

    return {
        "cell_idx": cell_idx,
        "dataset": ds,
        "file_name": fn,
        "n_cyc_present": n_cyc_present,
        "n_cyc_c4plus": n_cyc_c4plus,
        "n_cyc_with_any_win": n_cyc_with_any_win,
        "n_cyc_with_rest_win": n_cyc_with_rest_win,
        "n_cyc_h_avail": n_cyc_h_avail,
        "n_segs_tot": n_segs_tot,
        "n_disc_breaks": n_disc_breaks,
        "raw_dt_samples": raw_dt_samples,
        "cand_cutoffs_tot": cand_cutoffs_tot,
        "cand_with_any_h": cand_with_any_h,
        "h_hit_cnt": h_hit_cnt,
        "h_actual_dt": h_actual_dt,
        "h_abs_dv": h_abs_dv,
        "h_rest_win": h_rest_win,
        "h_load_win": h_load_win,
        "h_mix_win": h_mix_win,
    }


def _audit_resampled_cache(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Audit existing intramamba_cache_notest.npz on Train_578 (Section 3 resampling diagnostics)."""
    z = np.load(DEFAULT_INTRAMAMBA_NPZ, allow_pickle=False)
    assert bool(np.asarray(z["test_accessed"]).reshape(-1)[0]) is False
    dt_sec = z["train_dt_sec"]      # [578, 100, 192]
    step_id = z["train_step_id"]    # [578, 100, 192]
    x9 = z["train_x9"]              # [578, 100, 192, 9]
    cyc_v = z["train_cyc_valid"]    # [578, 100]
    ds_list = list(bundle["train"]["dataset"])
    ds_arr = np.array(ds_list)

    rows = []
    for ds in sorted(set(ds_list)) + ["ALL_TRAIN_578"]:
        c_mask = np.ones(len(ds_list), dtype=bool) if ds == "ALL_TRAIN_578" else (ds_arr == ds)
        dt_s = dt_sec[c_mask]
        st_s = step_id[c_mask]
        i_s = x9[c_mask, :, :, 0].astype(np.float32)
        cv_s = cyc_v[c_mask]

        # Adjacent valid token pairs (j-1, j) with j >= 1
        pair_v = cv_s[:, :, None] & (st_s[:, :, :-1] < 3) & (st_s[:, :, 1:] < 3)
        dt_p = dt_s[:, :, 1:][pair_v]
        cross_step = (st_s[:, :, 1:] != st_s[:, :, :-1])[pair_v]
        di_p = np.abs(i_s[:, :, 1:] - i_s[:, :, :-1])[pair_v]
        dt_pos = dt_p[dt_p > 0.0]

        rows.append({
            "dataset": ds,
            "n_cells": int(c_mask.sum()),
            "n_adj_token_pairs": int(dt_p.size),
            "dt_zero_pct": round(100.0 * float(np.mean(dt_p <= 0.0)), 3),
            "dt_p50_s": round(float(np.median(dt_pos)) if dt_pos.size else 0.0, 2),
            "dt_p90_s": round(float(np.percentile(dt_pos, 90)) if dt_pos.size else 0.0, 2),
            "dt_p99_s": round(float(np.percentile(dt_pos, 99)) if dt_pos.size else 0.0, 2),
            "dt_gt_120s_pct": round(100.0 * float(np.mean(dt_p > 120.0)), 2),
            "dt_gt_600s_pct": round(100.0 * float(np.mean(dt_p > 600.0)), 2),
            "cross_step_pair_pct": round(100.0 * float(np.mean(cross_step)), 3),
            "di_gt_0p1C_pair_pct": round(100.0 * float(np.mean(di_p > 0.10)), 2),
            "di_p90_C": round(float(np.percentile(di_p, 90)), 4),
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = torch.load(DEFAULT_BUNDLE_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    meta = torch.load(DEFAULT_META_PATH, map_location="cpu", weights_only=False)
    assert meta.get("test_accessed") is False and "test" not in meta
    wl = load_train_val_whitelist()

    tr_sp = bundle["train"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])

    tasks = []
    fns = list(tr_sp["file_name"])
    dss = list(tr_sp["dataset"])
    nom_qs = np.asarray(meta["train"]["nom_q_ah"], dtype=np.float64)
    for i in range(len(fns)):
        info = wl[("train", fns[i])]
        tasks.append((fns[i], dss[i], i, float(nom_qs[i]), info["pkl_path"]))

    print(f"=== ElectroSSM v2 Raw Audit (Train_578 ONLY, {len(tasks)} cells, horizons={HORIZONS_SEC}, tol=+{int(TOL_FRAC*100)}%) ===")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        results = list(ex.map(_audit_one_cell, tasks, chunksize=8))

    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_ds[r["dataset"]].append(r)

    audit_rows = []
    for ds in sorted(by_ds.keys()) + ["ALL_TRAIN_578"]:
        recs = results if ds == "ALL_TRAIN_578" else by_ds[ds]
        n_cells = len(recs)
        n_cells_win = sum(1 for r in recs if r["n_cyc_with_any_win"] > 0)
        n_cyc_c4 = sum(r["n_cyc_c4plus"] for r in recs)
        n_cyc_win = sum(r["n_cyc_with_any_win"] for r in recs)
        n_cyc_rest = sum(r["n_cyc_with_rest_win"] for r in recs)
        n_disc = sum(r["n_disc_breaks"] for r in recs)
        n_segs = sum(r["n_segs_tot"] for r in recs)
        cand_tot = sum(r["cand_cutoffs_tot"] for r in recs)
        cand_any = sum(r["cand_with_any_h"] for r in recs)

        dts = np.array([v for r in recs for v in r["raw_dt_samples"]], dtype=np.float64)
        row: Dict[str, Any] = {
            "dataset": ds,
            "n_cells": n_cells,
            "n_cells_with_win": n_cells_win,
            "n_cyc_c4plus": n_cyc_c4,
            "cyc_any_win_pct": round(100.0 * n_cyc_win / max(n_cyc_c4, 1), 2),
            "cyc_rest_win_pct": round(100.0 * n_cyc_rest / max(n_cyc_c4, 1), 2),
            "disc_breaks": n_disc,
            "segs_per_cyc": round(n_segs / max(sum(r["n_cyc_present"] for r in recs), 1), 4),
            "raw_dt_p10_s": round(float(np.percentile(dts, 10)) if dts.size else 0.0, 2),
            "raw_dt_p50_s": round(float(np.median(dts)) if dts.size else 0.0, 2),
            "raw_dt_p90_s": round(float(np.percentile(dts, 90)) if dts.size else 0.0, 2),
            "cand_any_h_pct": round(100.0 * cand_any / max(cand_tot, 1), 2),
        }
        for hi_idx, h_sec in enumerate(HORIZONS_SEC):
            tag = f"h{int(h_sec)}"
            hits = sum(r["h_hit_cnt"][hi_idx] for r in recs)
            cyc_h = sum(r["n_cyc_h_avail"][hi_idx] for r in recs)
            r_cnt = sum(r["h_rest_win"][hi_idx] for r in recs)
            l_cnt = sum(r["h_load_win"][hi_idx] for r in recs)
            m_cnt = sum(r["h_mix_win"][hi_idx] for r in recs)
            adt = np.array([v for r in recs for v in r["h_actual_dt"][hi_idx]], dtype=np.float64)
            adv = np.array([v for r in recs for v in r["h_abs_dv"][hi_idx]], dtype=np.float64)
            row[f"{tag}_cyc_cov_pct"] = round(100.0 * cyc_h / max(n_cyc_c4, 1), 2)
            row[f"{tag}_cand_cov_pct"] = round(100.0 * hits / max(cand_tot, 1), 2)
            row[f"{tag}_dt_p50_s"] = round(float(np.median(adt)) if adt.size else 0.0, 2)
            row[f"{tag}_rest_pct"] = round(100.0 * r_cnt / max(hits, 1), 2)
            row[f"{tag}_load_pct"] = round(100.0 * l_cnt / max(hits, 1), 2)
            row[f"{tag}_mix_pct"] = round(100.0 * m_cnt / max(hits, 1), 2)
            row[f"{tag}_abs_dv_p50_mv"] = round(float(np.median(adv)) if adv.size else 0.0, 2)
        audit_rows.append(row)

    resamp_rows = _audit_resampled_cache(bundle)
    _write_csv(OUT_DIR / "raw_data_aux_audit.csv", audit_rows)
    _write_csv(OUT_DIR / "main_cache_resampling_audit.csv", resamp_rows)
    write_strict_json(OUT_DIR / "raw_data_audit_summary.json", {
        "test_accessed": False,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "horizons_sec": list(HORIZONS_SEC),
        "tol_frac": TOL_FRAC,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_train_578": audit_rows[-1],
        "resampling_all_train_578": resamp_rows[-1],
    })

    print("\n=== RAW AUX WINDOW COVERAGE (Train_578) ===")
    for r in audit_rows:
        print(
            f"  {r['dataset']:13s} | cells={r['n_cells_with_win']:3d}/{r['n_cells']:3d} | "
            f"raw_dt={r['raw_dt_p50_s']:5.1f}s (p90={r['raw_dt_p90_s']:5.1f}s) | disc={r['disc_breaks']:4d} | "
            f"cyc_any={r['cyc_any_win_pct']:5.1f}% (rest={r['cyc_rest_win_pct']:5.1f}%) | "
            f"h30={r['h30_cyc_cov_pct']:5.1f}% h120={r['h120_cyc_cov_pct']:5.1f}% h600={r['h600_cyc_cov_pct']:5.1f}%"
        )
    print("\n=== MAIN CACHE RESAMPLING AUDIT (Train_578) ===")
    for r in resamp_rows:
        print(
            f"  {r['dataset']:13s} | dt_p50={r['dt_p50_s']:6.2f}s p90={r['dt_p90_s']:6.2f}s p99={r['dt_p99_s']:6.2f}s | "
            f">120s={r['dt_gt_120s_pct']:5.2f}% >600s={r['dt_gt_600s_pct']:5.2f}% | "
            f"cross_step={r['cross_step_pair_pct']:5.2f}% | dI>0.1C={r['di_gt_0p1C_pair_pct']:5.2f}%"
        )
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
