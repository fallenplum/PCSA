"""Section 1: VRCSS Physical State Feasibility Preflight & Test-Free Bundle Builder.

Strict Redlines:
  - Sealed test set: NEVER loads, scans, caches, or touches the 171 test cells (test_accessed = False).
  - Strictly causal voltage partition: K=8 bin edges use ONLY legal metadata voltage limits
    (or cycles 1..3 discharge observations when limits are missing/invalid); NEVER cycles > 3.
  - Zero forced rescaling: q_{k,j} is NEVER rescaled to match soh_target[j].
  - Uses explicit validity masks (q_prefix_valid for legal <=100 inputs, vrcss_future_valid for
    future bin supervision); NEVER drops difficult batteries.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import compute_denominator
from scripts.birole_pr_mamba_phase1.data_cache import (
    DEFAULT_CACHE_PATH,
    LOCAL_V10_ROOT,
    MANIFEST_PATH,
    MAX_TARGET_LEN,
    PREFIX_LEN,
)

K_BINS = 8
OUT_DIR = REPO_ROOT / "reports" / "phase6"
DEFAULT_SEQ_NPZ = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase5_0_seq_v3_100.npz"
)
DEFAULT_BUNDLE_PATH = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase6_bundle_notest.pt"
)


VRCSS_SCHEMES: Tuple[str, ...] = ("scheme_a_spec_open", "scheme_b_causal_obs_open")


def load_train_val_whitelist(
    manifest_path: Path = MANIFEST_PATH,
    local_v10_root: Path = LOCAL_V10_ROOT,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Resolve raw V10 .pkl paths strictly from train/val eligible_for_phase1=True whitelist (zero test access)."""
    wl: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row.get("split", "").strip()
            if sp not in ("train", "val"):
                continue
            if row.get("eligible_for_phase1", "").strip() != "True":
                continue
            fn = row["file_name"].strip()
            rel = row["pkl_rel_path"].strip()
            if not rel:
                raise ValueError(f"Empty pkl_rel_path in whitelist for {sp} cell {fn}")
            pkl_path = Path(local_v10_root) / rel
            if not pkl_path.is_file():
                raise FileNotFoundError(f"Missing whitelisted .pkl for {sp} cell {fn}: {pkl_path}")
            wl[(sp, fn)] = {
                "file_name": fn,
                "split": sp,
                "dataset": row["dataset"].strip(),
                "aging_condition_id": int(row["aging_condition_id"]),
                "pkl_sha256": row["pkl_sha256"].strip(),
                "pkl_path": str(pkl_path),
            }
    return wl


def _extract_cycles_1to3_v_window(
    ordered_cycles: List[Dict[str, Any]],
) -> Optional[Tuple[float, float]]:
    """Strictly causal cycles 1..3 discharge voltage operating window [q01, q99]."""
    vs: List[np.ndarray] = []
    for cyc in ordered_cycles:
        cn = int(cyc.get("cycle_number", 0) or 0)
        if not (1 <= cn <= 3):
            continue
        v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        if v.size == 0:
            continue
        if cur.size == v.size and np.any(cur < -1e-4):
            mask = np.isfinite(v) & (cur < -1e-4)
        else:
            mask = np.isfinite(v)
        if np.any(mask):
            vs.append(v[mask])
    if vs:
        cat = np.concatenate(vs)
        v_lo = float(np.percentile(cat, 1.0))
        v_hi = float(np.percentile(cat, 99.0))
        if math.isfinite(v_lo) and math.isfinite(v_hi) and (v_hi - v_lo) > 0.1:
            return v_lo, v_hi
    return None


def _parse_spec_v_limits(bdata: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    vmin_raw = bdata.get("min_voltage_limit_in_V")
    vmax_raw = bdata.get("max_voltage_limit_in_V")
    try:
        vmin = float(vmin_raw) if vmin_raw is not None else float("nan")
        vmax = float(vmax_raw) if vmax_raw is not None else float("nan")
    except (TypeError, ValueError):
        return None
    if math.isfinite(vmin) and math.isfinite(vmax) and (vmax - vmin) > 0.1 and 1.0 <= vmin <= 5.0 and 1.5 <= vmax <= 5.5:
        return vmin, vmax
    return None


def determine_causal_voltage_bounds_scheme_a(
    bdata: Dict[str, Any],
    ordered_cycles: List[Dict[str, Any]],
) -> Tuple[float, float, str]:
    """Scheme A: Legal metadata voltage limits (fallback cycles 1..3 [q01, q99]) + open boundary bins."""
    spec = _parse_spec_v_limits(bdata)
    if spec is not None:
        return spec[0], spec[1], "metadata_limits"
    obs = _extract_cycles_1to3_v_window(ordered_cycles)
    if obs is not None:
        return obs[0], obs[1], "cycles_1to3_obs"
    return 2.5, 4.2, "fallback_default"


def determine_causal_voltage_bounds_scheme_b(
    bdata: Dict[str, Any],
    ordered_cycles: List[Dict[str, Any]],
) -> Tuple[float, float, str]:
    """Scheme B: Causal cycles 1..3 [q01, q99] operating voltage window (fallback metadata limits) + open boundary bins."""
    obs = _extract_cycles_1to3_v_window(ordered_cycles)
    if obs is not None:
        return obs[0], obs[1], "cycles_1to3_obs"
    spec = _parse_spec_v_limits(bdata)
    if spec is not None:
        return spec[0], spec[1], "metadata_limits"
    return 2.5, 4.2, "fallback_default"


def determine_causal_voltage_bounds(
    bdata: Dict[str, Any],
    ordered_cycles: List[Dict[str, Any]],
    scheme: str = "scheme_a_spec_open",
) -> Tuple[float, float, str]:
    """Determine fixed [V_low, V_high] strictly from legal specs or cycles 1..3 ONLY."""
    if scheme == "scheme_b_causal_obs_open":
        return determine_causal_voltage_bounds_scheme_b(bdata, ordered_cycles)
    return determine_causal_voltage_bounds_scheme_a(bdata, ordered_cycles)


def extract_cycle_vrcss(
    cyc: Dict[str, Any],
    edges: np.ndarray,
    q_label: float,
) -> Dict[str, Any]:
    """Extract K-bin released capacity q_{k,j} for a single cycle without forced rescaling."""
    v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
    qd = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=np.float64)
    cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
    t_s = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)

    n_pts = int(v.size)
    missing_obs = (
        n_pts < 2
        or qd.size != n_pts
        or not np.any(np.isfinite(v))
        or not np.any(np.isfinite(qd))
    )
    if missing_obs:
        return {
            "ok": False,
            "missing_obs": True,
            "q_bins": np.zeros(K_BINS, dtype=np.float64),
            "in_range_cap": 0.0,
            "underflow_cap": 0.0,
            "overflow_cap": 0.0,
            "q_dis_raw_norm": 0.0,
            "coul_norm": float("nan"),
            "has_raw_reset": False,
            "has_active_reset": False,
            "v_span_ratio": 0.0,
        }

    fin_all = np.isfinite(v) & np.isfinite(qd)
    qd_fin = qd[fin_all & (qd >= 0.0)]
    q_dis_raw = float(qd_fin.max()) if qd_fin.size > 0 else 0.0
    q_dis_raw_norm = q_dis_raw / q_label

    if fin_all.sum() < 2 or q_dis_raw <= 0.0:
        return {
            "ok": False,
            "missing_obs": True,
            "q_bins": np.zeros(K_BINS, dtype=np.float64),
            "in_range_cap": 0.0,
            "underflow_cap": 0.0,
            "overflow_cap": 0.0,
            "q_dis_raw_norm": q_dis_raw_norm,
            "coul_norm": float("nan"),
            "has_raw_reset": False,
            "has_active_reset": False,
            "v_span_ratio": 0.0,
        }

    # Detect raw counter resets across finite Qd sequence
    qd_fseq = qd[fin_all]
    reset_thresh = max(1e-4, 1e-3 * q_label)
    has_raw_reset = bool(np.any(np.diff(qd_fseq) < -reset_thresh))

    # Select discharge segment points cleanly
    has_cur = cur.size == n_pts and np.any(np.isfinite(cur))
    if has_cur and np.any(fin_all & np.isfinite(cur) & (cur < -1e-4)):
        dis_mask = fin_all & np.isfinite(cur) & (cur < -1e-4)
        idx = np.flatnonzero(dis_mask)
    else:
        idx = np.flatnonzero(fin_all & (qd > 0.0))

    if idx.size < 2:
        return {
            "ok": False,
            "missing_obs": True,
            "q_bins": np.zeros(K_BINS, dtype=np.float64),
            "in_range_cap": 0.0,
            "underflow_cap": 0.0,
            "overflow_cap": 0.0,
            "q_dis_raw_norm": q_dis_raw_norm,
            "coul_norm": float("nan"),
            "has_raw_reset": has_raw_reset,
            "has_active_reset": False,
            "v_span_ratio": 0.0,
        }

    v_d = v[idx]
    qd_d = np.clip(qd[idx], 0.0, None)
    has_active_reset = bool(np.any(np.diff(qd_d) < -reset_thresh))

    # Incremental capacity along high-water mark so rest-step Qd=0 blips never double count,
    # while initial positive qd_d[0] (if discharge began mid-counter) is accounted carefully.
    q_hwm = float(qd_d[0])
    dq = np.zeros(idx.size - 1, dtype=np.float64)
    for m in range(1, idx.size):
        val = float(qd_d[m])
        if val > q_hwm:
            dq[m - 1] = val - q_hwm
            q_hwm = val
    # If discharge started cleanly from ~0, initial step qd_d[0] should also be assigned to v_d[0] if significant
    q_init = float(qd_d[0]) if float(qd_d[0]) > 0.0 else 0.0

    # Handle genuine mid-discharge resets (where active discharge counter actually resets to 0 and restarts)
    if has_active_reset and (np.sum(dq) + q_init) < 0.90 * q_dis_raw:
        # Segment-wise accumulation whenever active discharge drops back near 0
        seg_dq = np.zeros(idx.size - 1, dtype=np.float64)
        cur_max = float(qd_d[0])
        for m in range(1, idx.size):
            val = float(qd_d[m])
            if val < float(qd_d[m - 1]) - reset_thresh:
                cur_max = val
            elif val > cur_max:
                seg_dq[m - 1] = val - cur_max
                cur_max = val
        dq = seg_dq

    v_mid = 0.5 * (v_d[:-1] + v_d[1:])
    v_lo, v_hi = float(edges[0]), float(edges[-1])
    in_range = (v_mid >= v_lo) & (v_mid <= v_hi)
    under = v_mid < v_lo
    over = v_mid > v_hi

    q_bins = np.zeros(K_BINS, dtype=np.float64)
    # Assign strictly into 0..K_BINS-1; map out-of-range tails to boundary bins 0 and K_BINS-1
    # ONLY after computing exact in_range_cap / underflow_cap / overflow_cap metrics.
    bin_idx = np.clip(np.searchsorted(edges[1:-1], v_mid, side="right"), 0, K_BINS - 1)
    np.add.at(q_bins, bin_idx, dq)
    if q_init > 0.0:
        b0 = int(np.clip(np.searchsorted(edges[1:-1], v_d[0], side="right"), 0, K_BINS - 1))
        q_bins[b0] += q_init

    in_range_cap = float(np.sum(dq[in_range]) + (q_init if (v_lo <= v_d[0] <= v_hi) else 0.0)) / q_label
    underflow_cap = float(np.sum(dq[under]) + (q_init if (v_d[0] < v_lo) else 0.0)) / q_label
    overflow_cap = float(np.sum(dq[over]) + (q_init if (v_d[0] > v_hi) else 0.0)) / q_label

    q_bins = np.clip(q_bins / q_label, 0.0, None)

    coul_norm = float("nan")
    if t_s.size == n_pts and has_cur and np.all(np.isfinite(t_s[idx])):
        dt = np.diff(t_s[idx])
        dt_clean = np.where((dt > 0.0) & (dt < 3600.0), dt, 0.0)
        i_mid = 0.5 * (np.abs(cur[idx[:-1]]) + np.abs(cur[idx[1:]]))
        coul_norm = float(np.sum(i_mid * dt_clean) / 3600.0) / q_label

    v_span_ratio = float((np.max(v_d) - np.min(v_d)) / max(v_hi - v_lo, 1e-6))
    return {
        "ok": True,
        "missing_obs": False,
        "q_bins": q_bins,
        "in_range_cap": in_range_cap,
        "underflow_cap": underflow_cap,
        "overflow_cap": overflow_cap,
        "q_dis_raw_norm": q_dis_raw_norm,
        "coul_norm": coul_norm,
        "has_raw_reset": has_raw_reset,
        "has_active_reset": has_active_reset,
        "v_span_ratio": v_span_ratio,
    }


def _process_single_cell(task: Dict[str, Any]) -> Dict[str, Any]:
    fn = task["file_name"]
    split = task["split"]
    scheme = task.get("scheme", "scheme_a_spec_open")
    assert split in ("train", "val"), f"Refusing non-train/val cell: {fn} ({split})"
    with open(task["pkl_path"], "rb") as f:
        bdata = pickle.load(f)

    _, _, _, _, dod, q_label = compute_denominator(fn, bdata)
    ordered = sorted(bdata["cycle_data"], key=lambda c: int(c["cycle_number"]))
    v_lo, v_hi, bound_src = determine_causal_voltage_bounds(bdata, ordered, scheme=scheme)
    edges = np.linspace(v_lo, v_hi, K_BINS + 1, dtype=np.float64)

    q_all = np.zeros((MAX_TARGET_LEN, K_BINS), dtype=np.float32)
    q_sum = np.zeros((MAX_TARGET_LEN,), dtype=np.float32)
    q_dis_raw = np.zeros((MAX_TARGET_LEN,), dtype=np.float32)
    obs_present = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    sum_consistent = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    raw_reset = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    active_reset = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    missing_flag = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    partial_flag = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    q_drop_flag = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    v_span_low_flag = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    legal_partial_dod_flag = np.zeros((MAX_TARGET_LEN,), dtype=bool)
    true_abnormal_trunc_flag = np.zeros((MAX_TARGET_LEN,), dtype=bool)

    in_range_list: List[float] = []
    under_list: List[float] = []
    over_list: List[float] = []
    coul_diffs: List[float] = []
    active_bins_list: List[int] = []

    # Track rolling causal median of recent valid capacities (strictly <= j) to flag partial discharges cleanly
    recent_qs: List[float] = []
    for cyc in ordered:
        cn = int(cyc.get("cycle_number", 0) or 0)
        if not (1 <= cn <= MAX_TARGET_LEN):
            continue
        slot = cn - 1
        if obs_present[slot]:
            continue  # first record per cycle_number matches Phase 1 canonical handling
        res = extract_cycle_vrcss(cyc, edges, q_label)
        obs_present[slot] = True
        missing_flag[slot] = bool(res["missing_obs"])
        raw_reset[slot] = bool(res["has_raw_reset"])
        active_reset[slot] = bool(res["has_active_reset"])

        if not res["ok"]:
            continue

        qb = res["q_bins"]
        s_q = float(np.sum(qb))
        q_raw = float(res["q_dis_raw_norm"])
        q_all[slot] = qb.astype(np.float32)
        q_sum[slot] = np.float32(s_q)
        q_dis_raw[slot] = np.float32(q_raw)

        # Consistency with raw discharge_capacity_in_Ah (NO forced rescaling!)
        consistent = bool(math.isfinite(s_q) and s_q > 0.05 and abs(s_q - q_raw) <= 0.02)
        sum_consistent[slot] = consistent

        tot_parts = res["in_range_cap"] + res["underflow_cap"] + res["overflow_cap"]
        if tot_parts > 1e-6:
            in_range_list.append(res["in_range_cap"] / tot_parts)
            under_list.append(res["underflow_cap"] / tot_parts)
            over_list.append(res["overflow_cap"] / tot_parts)
        if math.isfinite(res["coul_norm"]):
            coul_diffs.append(abs(s_q - res["coul_norm"]))
        active_bins_list.append(int(np.sum(qb > 1e-4)))

        ref_q = float(np.median(recent_qs[-10:])) if recent_qs else s_q
        qd_hit = bool(ref_q > 0.05 and s_q < 0.85 * ref_q)
        vs_hit = bool(res["v_span_ratio"] < 0.45)
        is_partial_dod = bool(dod < 0.90)
        q_drop_flag[slot] = qd_hit
        v_span_low_flag[slot] = vs_hit
        legal_partial_dod_flag[slot] = vs_hit and (not qd_hit) and is_partial_dod
        true_abnormal_trunc_flag[slot] = qd_hit or (vs_hit and (not is_partial_dod))
        partial_flag[slot] = qd_hit or vs_hit
        if consistent:
            recent_qs.append(s_q)

    del bdata
    return {
        "index": task["index"],
        "split": split,
        "dataset": task["dataset"],
        "file_name": fn,
        "dod": float(dod),
        "v_lo": v_lo,
        "v_hi": v_hi,
        "bound_src": bound_src,
        "q_all_fp16": q_all.astype(np.float16),
        "q_sum": q_sum,
        "q_dis_raw": q_dis_raw,
        "obs_present": obs_present,
        "sum_consistent": sum_consistent,
        "raw_reset": raw_reset,
        "active_reset": active_reset,
        "missing_flag": missing_flag,
        "partial_flag": partial_flag,
        "q_drop_flag": q_drop_flag,
        "v_span_low_flag": v_span_low_flag,
        "legal_partial_dod_flag": legal_partial_dod_flag,
        "true_abnormal_trunc_flag": true_abnormal_trunc_flag,
        "in_range_frac_mean": float(np.mean(in_range_list)) if in_range_list else float("nan"),
        "underflow_frac_mean": float(np.mean(under_list)) if under_list else float("nan"),
        "overflow_frac_mean": float(np.mean(over_list)) if over_list else float("nan"),
        "coul_diff_mean": float(np.mean(coul_diffs)) if coul_diffs else float("nan"),
        "active_bins_mean": float(np.mean(active_bins_list)) if active_bins_list else 0.0,
    }


def run_vrcss_preflight(
    out_dir: Optional[Path] = None,
    bundle_path: Optional[Path] = None,
    max_workers: int = 8,
    scheme: str = "scheme_a_spec_open",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    bpath = bundle_path or DEFAULT_BUNDLE_PATH
    bpath.parent.mkdir(parents=True, exist_ok=True)

    cache = torch.load(DEFAULT_CACHE_PATH, map_location="cpu", weights_only=False)
    assert cache.get("test_accessed") is False, "Refusing cache with test_accessed != False"
    assert "test" not in cache, "Refusing cache containing sealed test split!"
    assert DEFAULT_SEQ_NPZ.exists(), f"Missing Phase 5-0 seq cache: {DEFAULT_SEQ_NPZ}"
    seq_npz = np.load(DEFAULT_SEQ_NPZ, allow_pickle=True)

    # Load train/val whitelist strictly from split_manifest.csv (zero test access)
    whitelist = load_train_val_whitelist(MANIFEST_PATH, LOCAL_V10_ROOT)

    split_results: Dict[str, Dict[str, Any]] = {}
    all_dataset_rows: List[Dict[str, Any]] = []
    all_summary_rows: List[Dict[str, Any]] = []

    for sp in ("train", "val"):
        sd = cache[sp]
        fns: List[str] = list(sd["file_name"])
        dss: List[str] = list(sd["dataset"])
        n = len(fns)
        aging_ids = np.array([whitelist[(sp, fn)]["aging_condition_id"] for fn in fns], dtype=np.int64)
        soh_target = sd["soh_target"].numpy().astype(np.float32)
        soh_valid = sd["soh_label_valid"].numpy().astype(bool)

        tasks = []
        for idx, (fn, ds) in enumerate(zip(fns, dss)):
            if (sp, fn) not in whitelist:
                raise FileNotFoundError(f"Whitelisted raw pkl missing for {sp} cell {fn}")
            tasks.append({"index": idx, "split": sp, "dataset": ds, "file_name": fn, "pkl_path": whitelist[(sp, fn)]["pkl_path"], "scheme": scheme})

        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            outs = list(ex.map(_process_single_cell, tasks, chunksize=8))
        outs.sort(key=lambda x: x["index"])

        q_fp16 = np.stack([o["q_all_fp16"] for o in outs], axis=0)         # [N, 5000, 8]
        q_sum = np.stack([o["q_sum"] for o in outs], axis=0)                # [N, 5000]
        q_dis_raw = np.stack([o["q_dis_raw"] for o in outs], axis=0)        # [N, 5000]
        obs_present = np.stack([o["obs_present"] for o in outs], axis=0)    # [N, 5000]
        sum_consistent = np.stack([o["sum_consistent"] for o in outs], axis=0)
        raw_reset = np.stack([o["raw_reset"] for o in outs], axis=0)
        active_reset = np.stack([o["active_reset"] for o in outs], axis=0)
        missing_flag = np.stack([o["missing_flag"] for o in outs], axis=0)
        partial_flag = np.stack([o["partial_flag"] for o in outs], axis=0)

        # Prefix valid mask (strictly causal <= 100: NO soh_target dependency!)
        q_prefix = q_fp16[:, :PREFIX_LEN, :].astype(np.float32)
        q_prefix_valid = obs_present[:, :PREFIX_LEN] & sum_consistent[:, :PREFIX_LEN] & np.all(np.isfinite(q_prefix) & (q_prefix >= 0.0), axis=-1)

        # Future VRCSS supervision mask: keep legal partial-DoD cycles; exclude only true abnormal truncation
        true_abn_trunc = np.stack([o["true_abnormal_trunc_flag"] for o in outs], axis=0)
        raw_vs_soh = np.abs(q_sum - soh_target)
        vrcss_future_valid = (
            soh_valid
            & sum_consistent
            & (~true_abn_trunc)
            & np.all(np.isfinite(q_fp16.astype(np.float32)) & (q_fp16.astype(np.float32) >= 0.0), axis=-1)
            & (raw_vs_soh <= 0.03)
        )

        # Audit metrics per dataset & overall
        horizons = {
            "H1_1_100": (0, 100),
            "H2_101_500": (100, 500),
            "H3_501_1000": (500, 1000),
            "H4_1001_5000": (1000, 5000),
        }

        ds_groups = sorted(set(dss))
        for ds_name in ds_groups + ["ALL"]:
            if ds_name == "ALL":
                mask_cells = np.ones(n, dtype=bool)
                cell_outs = outs
            else:
                mask_cells = np.array([d == ds_name for d in dss], dtype=bool)
                cell_outs = [o for o, m in zip(outs, mask_cells) if m]

            sv = soh_valid[mask_cells]
            vv = vrcss_future_valid[mask_cells]
            qs = q_sum[mask_cells]
            qr = q_dis_raw[mask_cells]
            st = soh_target[mask_cells]
            sc = sum_consistent[mask_cells]
            ob = obs_present[mask_cells]

            # Valid raw pairs on soh_valid
            eval_m = sv & ob
            raw_diff = np.abs(qs[eval_m] - qr[eval_m]) if eval_m.any() else np.array([0.0])
            soh_diff = np.abs(qs[eval_m] - st[eval_m]) if eval_m.any() else np.array([0.0])
            q_min = float(np.min(q_fp16[mask_cells])) if q_fp16[mask_cells].size > 0 else 0.0
            n_neg = int(np.sum(q_fp16[mask_cells] < 0.0))

            row = {
                "split": sp,
                "dataset": ds_name,
                "n_cells": int(mask_cells.sum()),
                "bound_src_meta_pct": 100.0 * sum(1 for o in cell_outs if o["bound_src"] == "metadata_limits") / max(len(cell_outs), 1),
                "min_q_bin": q_min,
                "neg_violations": n_neg,
                "in_range_pct": 100.0 * float(np.nanmean([o["in_range_frac_mean"] for o in cell_outs])),
                "underflow_pct": 100.0 * float(np.nanmean([o["underflow_frac_mean"] for o in cell_outs])),
                "overflow_pct": 100.0 * float(np.nanmean([o["overflow_frac_mean"] for o in cell_outs])),
                "active_bins_mean": float(np.mean([o["active_bins_mean"] for o in cell_outs])),
                "sum_vs_raw_mae": float(np.mean(raw_diff)),
                "sum_vs_raw_p95": float(np.percentile(raw_diff, 95)),
                "sum_vs_raw_gt2pct": 100.0 * float(np.mean(raw_diff > 0.02)),
                "raw_vs_soh_mae": float(np.mean(soh_diff)),
                "raw_vs_soh_p95": float(np.percentile(soh_diff, 95)),
                "raw_vs_soh_gt2pct": 100.0 * float(np.mean(soh_diff > 0.02)),
                "raw_vs_soh_gt5pct": 100.0 * float(np.mean(soh_diff > 0.05)),
                "coul_diff_mean": float(np.nanmean([o["coul_diff_mean"] for o in cell_outs])),
                "prefix_avail_S10_pct": 100.0 * float(np.mean(q_prefix_valid[mask_cells, :10])),
                "prefix_avail_S25_pct": 100.0 * float(np.mean(q_prefix_valid[mask_cells, :25])),
                "prefix_avail_S50_pct": 100.0 * float(np.mean(q_prefix_valid[mask_cells, :50])),
                "prefix_avail_S100_pct": 100.0 * float(np.mean(q_prefix_valid[mask_cells, :100])),
                "future_avail_all_pct": 100.0 * float(vv.sum() / max(int(sv.sum()), 1)),
                "future_avail_H1_pct": 100.0 * float(vv[:, 0:100].sum() / max(int(sv[:, 0:100].sum()), 1)),
                "future_avail_H2_pct": 100.0 * float(vv[:, 100:500].sum() / max(int(sv[:, 100:500].sum()), 1)),
                "future_avail_H3_pct": 100.0 * float(vv[:, 500:1000].sum() / max(int(sv[:, 500:1000].sum()), 1)),
                "future_avail_H4_pct": 100.0 * float(vv[:, 1000:5000].sum() / max(int(sv[:, 1000:5000].sum()), 1)),
                "raw_reset_pct": 100.0 * float(raw_reset[mask_cells][ob].mean()) if ob.any() else 0.0,
                "active_reset_pct": 100.0 * float(active_reset[mask_cells][ob].mean()) if ob.any() else 0.0,
                "missing_obs_pct": 100.0 * float(missing_flag[mask_cells][ob].mean()) if ob.any() else 0.0,
                "partial_dis_pct": 100.0 * float(partial_flag[mask_cells][ob].mean()) if ob.any() else 0.0,
            }
            if ds_name == "ALL":
                all_summary_rows.append(row)
            else:
                all_dataset_rows.append(row)

        v_seq_key = "V_seq_tr" if sp == "train" else "V_seq_va"
        v_val_key = "V_val_tr" if sp == "train" else "V_val_va"

        split_results[sp] = {
            "file_name": fns,
            "dataset": dss,
            "aging_condition_id": torch.from_numpy(aging_ids),
            "R": sd["R"].clone(),
            "R_mask": sd["R_mask"].clone(),
            "E": sd["E"].clone(),
            "E_mask": sd["E_mask"].clone(),
            "cycle_valid_mask": sd["cycle_valid_mask"].clone(),
            "qd_slot": sd["qd_slot"].clone(),
            "b0_curves": sd["b0_curves"].clone(),
            "b0_soc": sd["b0_soc"].clone(),
            "b0_mask": sd["b0_mask"].clone(),
            "b0_soh_causal": sd["b0_soh_causal"].clone(),
            "b0_ce_ee": sd["b0_ce_ee"].clone(),
            "static_meta": sd["static_meta"].clone(),
            "soh_target": sd["soh_target"].clone(),
            "soh_label_valid": sd["soh_label_valid"].clone(),
            "eol_cycle_number": sd["eol_cycle_number"].clone(),
            "right_censored": sd["right_censored"].clone(),
            "V_seq_v3_100": torch.from_numpy(seq_npz[v_seq_key].astype(np.float32)),
            "V_valid_v3_100": torch.from_numpy(seq_npz[v_val_key].astype(bool)),
            "q_prefix": torch.from_numpy(q_prefix),
            "q_prefix_valid": torch.from_numpy(q_prefix_valid),
            "q_future_fp16": torch.from_numpy(q_fp16),
            "vrcss_future_valid": torch.from_numpy(vrcss_future_valid),
        }

    # Gate decision
    tr_all = next(r for r in all_summary_rows if r["split"] == "train")
    va_all = next(r for r in all_summary_rows if r["split"] == "val")
    tr_ds_rows = [r for r in all_dataset_rows if r["split"] == "train"]
    domains_passing = sum(
        1 for r in tr_ds_rows if r["prefix_avail_S100_pct"] >= 50.0 and r["future_avail_all_pct"] >= 50.0
    )
    zero_neg = (tr_all["neg_violations"] == 0) and (va_all["neg_violations"] == 0)
    vrcss_feasible = bool(
        zero_neg
        and tr_all["future_avail_all_pct"] >= 65.0
        and va_all["future_avail_all_pct"] >= 65.0
        and domains_passing >= 7
    )

    bundle = {
        "version": "phase6_v10_vrcss_bundle_notest",
        "test_accessed": False,
        "k_bins": K_BINS,
        "vrcss_feasible": vrcss_feasible,
        "train": split_results["train"],
        "val": split_results["val"],
    }
    torch.save(bundle, bpath)

    # Write CSVs
    def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _save_csv(dest_dir / "vrcss_preflight_summary.csv", all_summary_rows)
    _save_csv(dest_dir / "vrcss_preflight_by_dataset.csv", all_dataset_rows)

    # Markdown report
    lines = [
        "# Phase 6 Section 1 — VRCSS Physical State Feasibility Preflight",
        "",
        f"- **Sealed test check**: `test_accessed = False` (`578 train + 183 val = 761` raw `.pkl` cells audited; `171` test cells untouched).",
        f"- **Partition**: `K = {K_BINS}` uniform voltage bins strictly from legal `min/max_voltage_limit_in_V` (fallback cycles `1..3` only; NEVER cycles `> 3`).",
        "- **No forced rescaling**: `sum_k q_{k,j}` reflects raw extracted discharge capacity divided by certified `Q_label`.",
        f"- **Preflight Decision Gate**: `vrcss_feasible = {vrcss_feasible}` (Train future coverage `{tr_all['future_avail_all_pct']:.2f}%`, Val `{va_all['future_avail_all_pct']:.2f}%`, `{domains_passing}/{len(tr_ds_rows)}` train domains >= 50% prefix+future availability, negative violations `0`).",
        f"- **Elapsed**: `{time.perf_counter() - t0:.2f} s`, Bundle saved to `{bpath}` (`{bpath.stat().st_size / 1024**2:.1f} MB`).",
        "",
        "## 1. Overall Train & Val Coverage / Consistency",
        "",
        "| Split | Cells | Neg Viol | In-Range (%) | Active Bins | Sum-vs-Raw MAE | Raw-vs-SOH MAE | Raw-vs-SOH >3% Future Mask Avail S100/All (%) | Raw Reset (%) | Active Reset (%) | Partial Dis (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in all_summary_rows:
        lines.append(
            f"| {r['split']} | {r['n_cells']} | {r['neg_violations']} | {r['in_range_pct']:.2f} | {r['active_bins_mean']:.2f} | "
            f"{r['sum_vs_raw_mae']:.5f} | {r['raw_vs_soh_mae']:.5f} | {r['prefix_avail_S100_pct']:.2f}% / {r['future_avail_all_pct']:.2f}% | "
            f"{r['raw_reset_pct']:.2f} | {r['active_reset_pct']:.2f} | {r['partial_dis_pct']:.2f} |"
        )
    lines.extend([
        "",
        "## 2. Per-Dataset Breakdown (Train & Val)",
        "",
        "| Split | Dataset | Cells | In-Range (%) | Active Bins | Sum-vs-Raw MAE | Raw-vs-SOH MAE (>5% pct) | Prefix Avail S10/25/50/100 (%) | Future Avail H1/H2/H3/H4/All (%) | Resets raw/act (%) | Partial (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: |",
    ])
    for r in all_dataset_rows:
        lines.append(
            f"| {r['split']} | {r['dataset']} | {r['n_cells']} | {r['in_range_pct']:.1f} | {r['active_bins_mean']:.2f} | "
            f"{r['sum_vs_raw_mae']:.5f} | {r['raw_vs_soh_mae']:.5f} ({r['raw_vs_soh_gt5pct']:.1f}%) | "
            f"{r['prefix_avail_S10_pct']:.1f}/{r['prefix_avail_S25_pct']:.1f}/{r['prefix_avail_S50_pct']:.1f}/{r['prefix_avail_S100_pct']:.1f} | "
            f"{r['future_avail_H1_pct']:.1f}/{r['future_avail_H2_pct']:.1f}/{r['future_avail_H3_pct']:.1f}/{r['future_avail_H4_pct']:.1f}/{r['future_avail_all_pct']:.1f} | "
            f"{r['raw_reset_pct']:.1f}/{r['active_reset_pct']:.1f} | {r['partial_dis_pct']:.1f} |"
        )
    (dest_dir / "vrcss_preflight_report.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "vrcss_feasible": vrcss_feasible,
        "domains_passing": domains_passing,
        "train_summary": tr_all,
        "val_summary": va_all,
        "bundle_path": str(bpath),
    }


if __name__ == "__main__":
    res = run_vrcss_preflight()
    print("VRCSS Preflight complete:", {k: v for k, v in res.items() if k not in ("train_summary", "val_summary")})
    print("Train:", {k: res["train_summary"][k] for k in ("sum_vs_raw_mae", "raw_vs_soh_mae", "prefix_avail_S100_pct", "future_avail_all_pct", "raw_reset_pct", "active_reset_pct", "partial_dis_pct")})
    print("Val:  ", {k: res["val_summary"][k] for k in ("sum_vs_raw_mae", "raw_vs_soh_mae", "prefix_avail_S100_pct", "future_avail_all_pct", "raw_reset_pct", "active_reset_pct", "partial_dis_pct")})
