#!/usr/bin/env python3
"""Stage 0: Extract strictly causal caches for PINN4SOH-Traj and LiPM (Train_578 & VAL_183 ONLY).

Redlines enforced:
  - STRICT Train_578 / VAL_183 whitelist ONLY (Test_171 never loaded or indexed; test_accessed=False).
  - PINN4SOH-Traj: extracts official 16-d per-cycle statistical health features (V/I mean, std,
    kurtosis, skewness, slope, entropy; CC/CV Q/Q_nom and charge durations) for c=1..100,
    and constructs strictly causal e_S (18-d: 16-d robust cutoff stats + [a_S, S/100]) normalized
    STRICTLY using Train_578 statistics (fixing official per-cell full-life normalization leakage).
  - LiPM: preserves official irregular-time patching (make_ipatch, patch_num=16, patch_len=64)
    using raw V, I/Q_nom, real timestamps t, and CIR labels (Qd/Q_nom, Qc/Q_nom) for c=1..100.
    Produces reports/phase_baseline_pinn_lipm/lipm_packing_audit.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase6.common import (
    DEFAULT_BUNDLE_PATH,
    PREFIX_GRID,
    compute_ordered_id_sha256,
    write_strict_json,
)
from scripts.phase6.vrcss_preflight import load_train_val_whitelist
from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH

PATCH_NUM = 16
PATCH_LEN = 64
D_PINN_FEAT = 16


def _safe_moments(x: np.ndarray) -> Tuple[float, float, float, float]:
    if x.size < 2:
        m = float(x[0]) if x.size == 1 else 0.0
        return m, 0.0, 0.0, 0.0
    m = float(np.mean(x))
    s = float(np.std(x))
    if s < 1e-8:
        return m, 0.0, 0.0, 0.0
    z = (x - m) / s
    skew = float(np.clip(np.mean(z ** 3), -20.0, 20.0))
    kurt = float(np.clip(np.mean(z ** 4) - 3.0, -20.0, 50.0))
    return m, s, kurt, skew


def _safe_entropy(x: np.ndarray, bins: int = 16) -> float:
    if x.size < 4:
        return 0.0
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-8:
        return 0.0
    hist, _ = np.histogram(x, bins=bins, range=(lo, hi))
    p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _safe_slope(x: np.ndarray, t: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    dt = float(t[-1] - t[0])
    if dt > 1e-6:
        return float(np.clip((x[-1] - x[0]) / dt, -10.0, 10.0))
    return float(np.clip((x[-1] - x[0]) / max(x.size - 1, 1), -10.0, 10.0))


def _monotone_inc(q_arr: np.ndarray, nom_q: float) -> np.ndarray:
    if q_arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    q_clean = np.nan_to_num(q_arr, nan=0.0, posinf=0.0, neginf=0.0)
    dq = np.diff(q_clean, prepend=q_clean[0])
    dq = np.where((dq > 0.0) & (dq < 0.25 * max(nom_q, 0.1)), dq, 0.0)
    return dq


def _extract_pinn16_from_cycle(
    v: np.ndarray, i_c: np.ndarray, qch: np.ndarray, t: np.ndarray, nom_q: float
) -> np.ndarray:
    """Official PINN4SOH 16-d statistical health features (C-rate & Q_nom normalized)."""
    feat = np.zeros(D_PINN_FEAT, dtype=np.float32)
    chg_mask = i_c > 0.02
    if int(chg_mask.sum()) >= 4:
        v_seg = v[chg_mask]
        i_seg = i_c[chg_mask]
        t_seg = t[chg_mask]
        q_seg = qch[chg_mask] if qch.size == v.size else np.zeros_like(v_seg)
    else:
        v_seg, i_seg, t_seg = v, i_c, t
        q_seg = qch if qch.size == v.size else np.zeros_like(v)

    vm, vs, vk, vsk = _safe_moments(v_seg)
    v_slp = _safe_slope(v_seg, t_seg)
    v_ent = _safe_entropy(v_seg)

    im, ist, ik, isk = _safe_moments(i_seg)
    i_slp = _safe_slope(i_seg, t_seg)
    i_ent = _safe_entropy(i_seg)

    # CC vs CV partition within charging segment (near max voltage or tapering current)
    if int(chg_mask.sum()) >= 4:
        v_max = float(np.max(v_seg))
        i_peak = float(np.percentile(i_seg, 90))
        cv_m = (v_seg >= v_max - 0.015) & (i_seg < 0.90 * max(i_peak, 1e-4))
        cc_m = ~cv_m
        dq_seg = _monotone_inc(q_seg, nom_q)
        if float(dq_seg.sum()) <= 1e-8 and t_seg.size >= 2:
            dt_s = np.clip(np.diff(t_seg, prepend=t_seg[0]), 0.0, 3600.0)
            dq_seg = np.abs(i_seg * nom_q) * dt_s / 3600.0
        cc_q = float(dq_seg[cc_m].sum()) / max(nom_q, 1e-4)
        cv_q = float(dq_seg[cv_m].sum()) / max(nom_q, 1e-4)
        dt_s = np.clip(np.diff(t_seg, prepend=t_seg[0]), 0.0, 3600.0)
        cc_t = float(dt_s[cc_m].sum()) / 3600.0  # hours (bounded, smooth scale)
        cv_t = float(dt_s[cv_m].sum()) / 3600.0
    else:
        cc_q = cv_q = cc_t = cv_t = 0.0

    feat[:] = [
        vm, vs, vk, vsk, cc_q, cc_t, v_slp, v_ent,
        im, ist, ik, isk, cv_q, cv_t, i_slp, i_ent,
    ]
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _pack_lipm_cycle(
    v: np.ndarray,
    i_c: np.ndarray,
    qd_norm: np.ndarray,
    qc_norm: np.ndarray,
    t_sec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Pack one cycle into official LiPM irregular-time patches [16, 64, 2] + CIR QdQc [16, 64, 2]."""
    n_raw = int(v.size)
    t_rel = t_sec - t_sec[0]
    dur = float(max(t_rel[-1], 0.0))
    if dur <= 1e-3:
        # Fallback synthetic monotonic seconds if timestamps collapsed
        t_rel = np.arange(n_raw, dtype=np.float64) * 10.0
        dur = float(max(t_rel[-1], 1.0))

    # Strictly causal per-cycle window width so 16 patches span 100% of this cycle
    t_span = max(dur / float(PATCH_NUM), 1e-3)
    # Assign each raw point to patch index 0..PATCH_NUM-1
    p_idx = np.clip(np.floor(t_rel / t_span).astype(np.int64), 0, PATCH_NUM - 1)

    vc_out = np.zeros((PATCH_NUM, PATCH_LEN, 2), dtype=np.float32)
    q_out = np.zeros((PATCH_NUM, PATCH_LEN, 2), dtype=np.float32)
    t_out = np.zeros((PATCH_NUM, PATCH_LEN), dtype=np.float32)
    tm_out = np.zeros((PATCH_NUM, PATCH_LEN), dtype=np.uint8)
    pm_out = np.zeros((PATCH_NUM,), dtype=np.uint8)

    n_nonempty = 0
    n_overflow = 0
    n_kept = 0
    for p in range(PATCH_NUM):
        idx = np.nonzero(p_idx == p)[0]
        cnt = int(idx.size)
        if cnt == 0:
            continue
        n_nonempty += 1
        pm_out[p] = 1
        if cnt > PATCH_LEN:
            n_overflow += 1
            # Deterministic uniform subsampling preserving exact endpoints & real timestamps
            sel = idx[np.linspace(0, cnt - 1, PATCH_LEN).round().astype(np.int64)]
        else:
            sel = idx
        L = int(sel.size)
        n_kept += L
        vc_out[p, :L, 0] = v[sel]
        vc_out[p, :L, 1] = i_c[sel]
        q_out[p, :L, 0] = qd_norm[sel]
        q_out[p, :L, 1] = qc_norm[sel]
        # Relative time inside patch in minutes (preserves exact irregular spacing for IrregularRoPE)
        t0 = p * t_span
        t_out[p, :L] = np.clip((t_rel[sel] - t0) / 60.0, 0.0, 1e4)
        tm_out[p, :L] = 1

    # Relative capacity integral from first valid point of cycle (matches official Basic_ir)
    first_p = int(np.argmax(pm_out)) if pm_out.any() else 0
    init_q = q_out[first_p, 0, :].copy()
    q_out = (q_out - init_q[None, None, :]) * tm_out[:, :, None].astype(np.float32)

    stats = {
        "n_raw": n_raw,
        "dur_s": dur,
        "n_nonempty": n_nonempty,
        "n_empty": PATCH_NUM - n_nonempty,
        "n_overflow": n_overflow,
        "n_kept": n_kept,
    }
    return vc_out, q_out, t_out, tm_out, pm_out, stats


def _process_one_cell(task: Tuple[str, str, str, int, float, str]) -> Dict[str, Any]:
    split_name, fn, ds, cell_idx, nom_q_meta, pkl_path = task
    with open(pkl_path, "rb") as f:
        pdata = pickle.load(f)
    nom_q = float(pdata.get("nominal_capacity_in_Ah") or nom_q_meta or 1.0)
    if not np.isfinite(nom_q) or nom_q <= 1e-4:
        nom_q = max(float(nom_q_meta), 1.0)

    pinn16 = np.zeros((PREFIX_LEN, D_PINN_FEAT), dtype=np.float32)
    pinn_valid = np.zeros((PREFIX_LEN,), dtype=bool)

    vc = np.zeros((PREFIX_LEN, PATCH_NUM, PATCH_LEN, 2), dtype=np.float16)
    qdqc = np.zeros((PREFIX_LEN, PATCH_NUM, PATCH_LEN, 2), dtype=np.float16)
    t_arr = np.zeros((PREFIX_LEN, PATCH_NUM, PATCH_LEN), dtype=np.float16)
    t_mask = np.zeros((PREFIX_LEN, PATCH_NUM, PATCH_LEN), dtype=np.uint8)
    p_mask = np.zeros((PREFIX_LEN, PATCH_NUM), dtype=np.uint8)
    cyc_valid = np.zeros((PREFIX_LEN,), dtype=bool)

    cyc_stats: List[Dict[str, Any]] = []

    for cyc in pdata.get("cycle_data", []):
        c_num = int(cyc.get("cycle_number", 0))
        if c_num < 1 or c_num > PREFIX_LEN:
            continue
        c_idx = c_num - 1
        v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        t_raw = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
        qch = np.asarray(cyc.get("charge_capacity_in_Ah", []), dtype=np.float64)
        qdis = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=np.float64)

        n = int(v.size)
        if n < 2 or cur.size != n:
            continue
        ok = np.isfinite(v) & np.isfinite(cur)
        if t_raw.size == n:
            ok &= np.isfinite(t_raw)
        if int(ok.sum()) < 2:
            continue
        v = v[ok]
        cur = cur[ok]
        if t_raw.size == n:
            t_raw = t_raw[ok]
        else:
            t_raw = np.arange(v.size, dtype=np.float64) * 10.0

        # Ensure chronological non-decreasing time
        dt = np.diff(t_raw, prepend=t_raw[0])
        if np.any(dt < 0):
            dt = np.clip(dt, 0.0, 3600.0)
            t_raw = np.cumsum(dt)

        i_c = np.clip(cur / nom_q, -30.0, 30.0)

        if qch.size == n:
            qc_a = np.nan_to_num(qch[ok], nan=0.0)
        else:
            dt_s = np.clip(np.diff(t_raw, prepend=t_raw[0]), 0.0, 3600.0)
            qc_a = np.cumsum(np.maximum(cur, 0.0) * dt_s / 3600.0)
        if qdis.size == n:
            qd_a = np.nan_to_num(qdis[ok], nan=0.0)
        else:
            dt_s = np.clip(np.diff(t_raw, prepend=t_raw[0]), 0.0, 3600.0)
            qd_a = np.cumsum(np.maximum(-cur, 0.0) * dt_s / 3600.0)

        pinn16[c_idx] = _extract_pinn16_from_cycle(v, i_c, qc_a, t_raw, nom_q)
        pinn_valid[c_idx] = True

        vc_c, q_c, t_c, tm_c, pm_c, st = _pack_lipm_cycle(
            v, i_c, np.clip(qd_a / nom_q, -5.0, 5.0), np.clip(qc_a / nom_q, -5.0, 5.0), t_raw
        )
        vc[c_idx] = vc_c.astype(np.float16)
        qdqc[c_idx] = q_c.astype(np.float16)
        t_arr[c_idx] = t_c.astype(np.float16)
        t_mask[c_idx] = tm_c
        p_mask[c_idx] = pm_c
        cyc_valid[c_idx] = bool(pm_c.any())
        cyc_stats.append(st)

    return {
        "split": split_name,
        "dataset": ds,
        "cell_idx": cell_idx,
        "pinn16": pinn16,
        "pinn_valid": pinn_valid,
        "vc": vc,
        "qdqc": qdqc,
        "t": t_arr,
        "t_mask": t_mask,
        "p_mask": p_mask,
        "cyc_valid": cyc_valid,
        "cyc_stats": cyc_stats,
    }


def _aggregate_pinn_prefix(pinn16: np.ndarray, pinn_valid: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Strictly causal 18-d e_S for each S in {10, 25, 50, 100}: robust last-3 valid cycles <= S + [a_S, S/100]."""
    N = pinn16.shape[0]
    out = np.zeros((N, len(PREFIX_GRID), D_PINN_FEAT + 2), dtype=np.float32)
    for i in range(N):
        for si, S in enumerate(PREFIX_GRID):
            val_idx = np.nonzero(pinn_valid[i, :S])[0]
            if val_idx.size > 0:
                tail = val_idx[-min(3, val_idx.size):]
                f16 = np.mean(pinn16[i, tail, :], axis=0)
            else:
                f16 = np.zeros(D_PINN_FEAT, dtype=np.float32)
            out[i, si, :D_PINN_FEAT] = f16
            out[i, si, D_PINN_FEAT] = float(anchor[i, si])
            out[i, si, D_PINN_FEAT + 1] = float(S) / 100.0
    return out


def _summarize_lipm_packing(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_ds.setdefault(r["dataset"], []).append(r)

    summary = {}
    for ds in sorted(by_ds.keys()) + ["ALL"]:
        recs = results if ds == "ALL" else by_ds[ds]
        all_st = [s for r in recs for s in r["cyc_stats"]]
        n_cyc = len(all_st)
        if n_cyc == 0:
            continue
        tot_patches = n_cyc * PATCH_NUM
        tot_nonempty = sum(s["n_nonempty"] for s in all_st)
        tot_empty = sum(s["n_empty"] for s in all_st)
        tot_overflow = sum(s["n_overflow"] for s in all_st)
        tot_raw = sum(s["n_raw"] for s in all_st)
        tot_kept = sum(s["n_kept"] for s in all_st)
        durs = [s["dur_s"] for s in all_st]
        raws = [s["n_raw"] for s in all_st]
        summary[ds] = {
            "n_cells": len(recs),
            "n_valid_cycles": n_cyc,
            "avg_valid_cycles_per_cell": round(n_cyc / max(len(recs), 1), 2),
            "median_cycle_duration_s": round(float(np.median(durs)), 1),
            "median_raw_pts_per_cycle": round(float(np.median(raws)), 1),
            "avg_nonempty_patches_out_of_16": round(tot_nonempty / max(n_cyc, 1), 2),
            "empty_patch_rate_pct": round(100.0 * tot_empty / max(tot_patches, 1), 2),
            "patch_overflow_gt64_rate_pct": round(100.0 * tot_overflow / max(tot_nonempty, 1), 2),
            "raw_point_retention_pct": round(100.0 * tot_kept / max(tot_raw, 1), 2),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0: Prepare PINN4SOH-Traj & LiPM caches + packing audit")
    ap.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    ap.add_argument("--out-cache-dir", type=str, default=str(REPO_ROOT / "cache"))
    ap.add_argument("--out-report-dir", type=str, default=str(REPO_ROOT / "reports/phase_baseline_pinn_lipm"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    cache_dir = Path(args.out_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.out_report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(DEFAULT_BUNDLE_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    meta = torch.load(DEFAULT_META_PATH, map_location="cpu", weights_only=False)
    assert meta.get("test_accessed") is False and "test" not in meta
    wl = load_train_val_whitelist()

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)

    tasks: List[Tuple[str, str, str, int, float, str]] = []
    for sp_name, sp, sp_meta in (("train", tr_sp, meta["train"]), ("val", va_sp, meta["val"])):
        nom_qs = np.asarray(sp_meta["nom_q_ah"], dtype=np.float64)
        for i, (ds, fn) in enumerate(zip(sp["dataset"], sp["file_name"])):
            info = wl[(sp_name, fn)]
            assert info["dataset"] == ds
            p = Path(info["pkl_path"])
            assert p.exists(), f"Missing whitelist pkl: {ds}/{fn}"
            tasks.append((sp_name, fn, ds, i, float(nom_qs[i]), str(p)))

    print(f"Extracting PINN4SOH-16d & LiPM irregular patches for {len(tasks)} Train+Val cells ({args.workers} workers)...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        all_res = list(ex.map(_process_one_cell, tasks, chunksize=8))

    tr_res = sorted([r for r in all_res if r["split"] == "train"], key=lambda x: x["cell_idx"])
    va_res = sorted([r for r in all_res if r["split"] == "val"], key=lambda x: x["cell_idx"])
    assert len(tr_res) == 578 and len(va_res) == 183

    # 1. Assemble PINN4SOH-Traj cache (Train_578-only standardization!)
    tr_pinn16 = np.stack([r["pinn16"] for r in tr_res], axis=0)
    va_pinn16 = np.stack([r["pinn16"] for r in va_res], axis=0)
    tr_pinn_v = np.stack([r["pinn_valid"] for r in tr_res], axis=0)
    va_pinn_v = np.stack([r["pinn_valid"] for r in va_res], axis=0)

    tr_eS_raw = _aggregate_pinn_prefix(tr_pinn16, tr_pinn_v, anchor_tr)  # [578, 4, 18]
    va_eS_raw = _aggregate_pinn_prefix(va_pinn16, va_pinn_v, anchor_va)  # [183, 4, 18]

    flat_tr = tr_eS_raw.reshape(-1, D_PINN_FEAT + 2).astype(np.float64)
    pinn_mean = np.mean(flat_tr, axis=0)
    pinn_std = np.std(flat_tr, axis=0)
    pinn_std = np.where(pinn_std < 1e-6, 1.0, pinn_std)

    pinn_npz = cache_dir / "pinn4soh_traj_cache_notest.npz"
    np.savez_compressed(
        pinn_npz,
        test_accessed=np.array([False]),
        train_ordered_id_sha256=np.array([tr_sha]),
        val_ordered_id_sha256=np.array([va_sha]),
        train_pinn16_cyc=tr_pinn16,
        train_pinn_valid=tr_pinn_v,
        val_pinn16_cyc=va_pinn16,
        val_pinn_valid=va_pinn_v,
        train_eS_raw=tr_eS_raw,
        val_eS_raw=va_eS_raw,
        pinn_mean=pinn_mean.astype(np.float32),
        pinn_std=pinn_std.astype(np.float32),
    )

    # 2. Assemble LiPM irregular-patch cache (Train_578-only V/I standardization!)
    tr_vc = np.stack([r["vc"] for r in tr_res], axis=0)
    va_vc = np.stack([r["vc"] for r in va_res], axis=0)
    tr_qdqc = np.stack([r["qdqc"] for r in tr_res], axis=0)
    va_qdqc = np.stack([r["qdqc"] for r in va_res], axis=0)
    tr_t = np.stack([r["t"] for r in tr_res], axis=0)
    va_t = np.stack([r["t"] for r in va_res], axis=0)
    tr_tm = np.stack([r["t_mask"] for r in tr_res], axis=0)
    va_tm = np.stack([r["t_mask"] for r in va_res], axis=0)
    tr_pm = np.stack([r["p_mask"] for r in tr_res], axis=0)
    va_pm = np.stack([r["p_mask"] for r in va_res], axis=0)
    tr_cv = np.stack([r["cyc_valid"] for r in tr_res], axis=0)
    va_cv = np.stack([r["cyc_valid"] for r in va_res], axis=0)

    # Fit V, I/Q_nom mean/std strictly on valid Train_578 points
    vm_tr = tr_tm.astype(bool)
    v_vals = tr_vc[..., 0][vm_tr].astype(np.float64)
    i_vals = tr_vc[..., 1][vm_tr].astype(np.float64)
    vc_mean = np.array([float(np.mean(v_vals)), float(np.mean(i_vals))], dtype=np.float32)
    vc_std = np.array([max(float(np.std(v_vals)), 1e-4), max(float(np.std(i_vals)), 1e-4)], dtype=np.float32)

    lipm_npz = cache_dir / "lipm_ir_cache_notest.npz"
    np.savez_compressed(
        lipm_npz,
        test_accessed=np.array([False]),
        train_ordered_id_sha256=np.array([tr_sha]),
        val_ordered_id_sha256=np.array([va_sha]),
        patch_num=np.array([PATCH_NUM], dtype=np.int32),
        patch_len=np.array([PATCH_LEN], dtype=np.int32),
        vc_mean=vc_mean,
        vc_std=vc_std,
        train_vc=tr_vc,
        train_qdqc=tr_qdqc,
        train_t=tr_t,
        train_t_mask=tr_tm,
        train_p_mask=tr_pm,
        train_cyc_valid=tr_cv,
        val_vc=va_vc,
        val_qdqc=va_qdqc,
        val_t=va_t,
        val_t_mask=va_tm,
        val_p_mask=va_pm,
        val_cyc_valid=va_cv,
    )

    # 3. Write Stage 0 LiPM Packing Audit JSON
    audit = {
        "phase": "Phase_Baseline_PINN_LiPM_Stage0_Packing_Audit",
        "test_accessed": False,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "lipm_patch_num": PATCH_NUM,
        "lipm_patch_len": PATCH_LEN,
        "lipm_time_unit": "minutes_relative_to_patch_start (strictly causal per-cycle t_span = dur_cycle / 16)",
        "lipm_vc_train_mean": [round(float(x), 5) for x in vc_mean],
        "lipm_vc_train_std": [round(float(x), 5) for x in vc_std],
        "pinn_cache_mb": round(pinn_npz.stat().st_size / (1024 * 1024), 2),
        "lipm_cache_mb": round(lipm_npz.stat().st_size / (1024 * 1024), 2),
        "extract_elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_578_by_domain": _summarize_lipm_packing(tr_res),
        "val_183_by_domain": _summarize_lipm_packing(va_res),
    }
    write_strict_json(report_dir / "lipm_packing_audit.json", audit)

    print(f"\n[DONE] PINN cache: {pinn_npz.name} ({audit['pinn_cache_mb']} MB), LiPM cache: {lipm_npz.name} ({audit['lipm_cache_mb']} MB) in {audit['extract_elapsed_sec']}s")
    print("Train_578 LiPM Packing ALL:", audit["train_578_by_domain"]["ALL"])
    print("VAL_183   LiPM Packing ALL:", audit["val_183_by_domain"]["ALL"])


if __name__ == "__main__":
    main()
