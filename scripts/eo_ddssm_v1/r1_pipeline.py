"""EO-DDSSM V1 R1 pipeline: artifact verification, static cache build, calibration, and acceptance."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.voltage_state_mamba import source_data
from .geometry import (
    CACHE_SCHEMA_VERSION,
    CALIB_KNOTS,
    CURRENT_EPS_H_INV,
    MAX_REF_CURVES,
    MIN_REF_CURVES,
    MIN_REF_UNIQUE_Q,
    MIN_REF_VISIBLE_POINTS,
    PHASES,
    POINTS,
    RECORDS,
    REF_KNOTS,
    REFERENCE_RECORDS,
    VALID_CUTOFFS,
    VALID_VIEWS,
    apply_calib_v_norm,
    build_geometry,
    build_static_cache_batch,
    build_static_reference,
    calibrate_source_train,
    compute_qref_first20,
    fit_source_train_qref_fallback,
)
from .median_ops import supported_median, supported_median_curve_axis

REPAIR_TAG = "eo_ddssm_v1_repair"
RESEARCH_DIR = ROOT / "research" / REPAIR_TAG
CACHE_DIR = ROOT / ".cache" / REPAIR_TAG / "static_cache"
DEFAULT_BINDING_SOURCE = (
    ROOT.parent / "_shared_degradation_state_v1/.cache/shared_degradation_state_v1/BINDING_PRIVATE.json"
)
BINDING_DEST = ROOT / ".cache/shared_degradation_state_v1/BINDING_PRIVATE.json"

EXPECTED_BASE_COMMIT = "ace9a9c347e97582a80e6ca711d655251bff2579"
EXPECTED_HISTORICAL_COMMIT = "9796f7ebe6a6d315e845884c0b7b5257a6fee36f"
EXPECTED_BINDING_SHA256 = "c13b136859bcb2211c13f62d43e2044dd70887fd5c658f01a561851bcaa88fa9"
EXPECTED_DEPENDENCY_SHA256 = {
    "scripts/voltage_state_mamba/source_data.py": "da6609a532b20c3da0ac0fa2147aa0016519104a9a8521c15ec47d0097af1552",
    "scripts/voltage_state_mamba/voltage.py": "fb63e46774e03cd955cc7e21de28bddfb2c08e369c6435820ca9812e01d4b7f1",
    "scripts/voltage_state_mamba/train.py": "6255ce48d2841724ca079a3cc6b823ea54196904148d36d134d3eef7bf756fed",
    "scripts/voltage_state_mamba/replay_benchmark_scoring.py": "f92304b0916e63456a2a5c368647e0e74832f5bffdd49754f6f27e33f973459d",
    "scripts/shared_degradation_state_v1/data.py": "5bc9aff9bd8bd5e3bedee6da6debd07ea1170a04bca17f28ab06184fb1f65c76",
}
EXPECTED_SCORER_SHA256 = "1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc"
R1_FOLDS = ("ISU_ILCC", "MATR")
R1_ROLES = ("train", "val")
EXPECTED_ROLE_CELLS = {
    ("ISU_ILCC", "train"): 392,
    ("ISU_ILCC", "val"): 42,
    ("MATR", "train"): 427,
    ("MATR", "val"): 46,
}

CACHE_FIELD_SPECS: List[Dict[str, Any]] = [
    {"name": "ref_record_idx", "shape": ["B", 2, 5], "dtype": "int64", "unit": "index", "group": "static_reference", "meaning": "Selected reference record indices in 0..19; invalid slots filled with safe index 0"},
    {"name": "ref_record_valid", "shape": ["B", 2, 5], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "Whether each reference slot holds a qualified early record"},
    {"name": "ref_grid_q", "shape": ["B", 2, 64], "dtype": "float32", "unit": "dimensionless", "group": "static_reference", "meaning": "Fixed 64-knot q grid spanning >=3-curve common support; 0 if phase unavailable"},
    {"name": "ref_interp_idx", "shape": ["B", 2, 5, 64, 2], "dtype": "int64", "unit": "index", "group": "static_reference", "meaning": "Left/right original storage positions (0..149) for each curve and 64-knot node; 0 if invalid"},
    {"name": "ref_interp_weight", "shape": ["B", 2, 5, 64, 2], "dtype": "float32", "unit": "dimensionless", "group": "static_reference", "meaning": "Linear weights in [0,1] summing to 1 within one continuous visible segment; 0 if invalid"},
    {"name": "ref_curve_V", "shape": ["B", 2, 5, 64], "dtype": "float32", "unit": "V", "group": "static_reference", "meaning": "Per-curve interpolated visible voltage at 64 knots; 0 if unsupported"},
    {"name": "ref_curve_u", "shape": ["B", 2, 5, 64], "dtype": "float32", "unit": "h^-1", "group": "static_reference", "meaning": "Per-curve interpolated normalized current u=I/Qref at 64 knots; 0 if unsupported"},
    {"name": "ref_curve_mask", "shape": ["B", 2, 5, 64], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "Per-slot per-knot valid support (includes ref_record_valid)"},
    {"name": "ref_curve_interval_mask", "shape": ["B", 2, 5, 63], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "Adjacent 64-knot pair covered by the same continuous visible segment of that curve"},
    {"name": "ref_support_count", "shape": ["B", 2, 64], "dtype": "int64", "unit": "count", "group": "static_reference", "meaning": "Number of valid supporting curves per knot (0..5)"},
    {"name": "ref_common_mask", "shape": ["B", 2, 64], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "ref_support_count >= 3"},
    {"name": "ref_common_interval_mask", "shape": ["B", 2, 63], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "At least 3 curves individually cover the full interval within one continuous segment"},
    {"name": "V_ref_raw", "shape": ["B", 2, 64], "dtype": "float32", "unit": "V", "group": "static_reference", "meaning": "Static raw visible-voltage median over supported curves; 0 if unsupported"},
    {"name": "u_ref_raw", "shape": ["B", 2, 64], "dtype": "float32", "unit": "h^-1", "group": "static_reference", "meaning": "Static raw normalized-current median over supported curves; 0 if unsupported"},
    {"name": "calib_grid_q", "shape": ["B", 2, 16], "dtype": "float32", "unit": "dimensionless", "group": "static_reference", "meaning": "16-knot q grid for 5-parameter generator input; 0 if phase unavailable"},
    {"name": "calib_V", "shape": ["B", 2, 16], "dtype": "float32", "unit": "V", "group": "static_reference", "meaning": "Physical raw reference voltage median on 16-knot calibration grid; 0 if unsupported"},
    {"name": "calib_V_norm", "shape": ["B", 2, 16], "dtype": "float32", "unit": "normalized", "group": "static_reference", "meaning": "16-knot calibration voltage standardized by fold source-train clean stats; 0 if unsupported"},
    {"name": "calib_u", "shape": ["B", 2, 16], "dtype": "float32", "unit": "h^-1", "group": "static_reference", "meaning": "16-knot normalized current median; 0 if unsupported"},
    {"name": "calib_mask", "shape": ["B", 2, 16], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "16-knot common support (>=3 curves)"},
    {"name": "ref_available", "shape": ["B", 2], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "Whether the phase has at least one >=3-curve supported 64-knot node"},
    {"name": "lookup_idx", "shape": ["B", 100, 2, 150, 2], "dtype": "int64", "unit": "index", "group": "static_reference", "meaning": "64-knot grid indices (0..63) for querying reference at each point; 0 if unsupported"},
    {"name": "lookup_weight", "shape": ["B", 100, 2, 150, 2], "dtype": "float32", "unit": "dimensionless", "group": "static_reference", "meaning": "Linear lookup weights in [0,1] summing to 1; 0 if unsupported"},
    {"name": "lookup_mask", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "I/Q geometry + common reference lookup support (independent of current V visibility)"},
    {"name": "feedback_mask", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "lookup_mask & visible_v_mask; closed-loop innovation correction gate"},
    {"name": "voltage_loss_mask", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "static_reference", "meaning": "Masked view: orig_v_valid & held_v_mask & lookup_mask; clean view: all False"},
    {"name": "q", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "dimensionless", "group": "geometry", "meaning": "(Q - Q_first_valid_in_phase) / Qref; 0 where ~iq_valid"},
    {"name": "u", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "h^-1", "group": "geometry", "meaning": "I / Qref; 0 where ~iq_valid"},
    {"name": "w", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "dimensionless", "group": "geometry", "meaning": "u / (1 h^-1); 0 where ~iq_valid"},
    {"name": "u_bar", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "h^-1", "group": "geometry", "meaning": "0.5*(u[j]+u[j-1]) on legal edges; 0 otherwise"},
    {"name": "dq", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "dimensionless", "group": "geometry", "meaning": "q[j]-q[j-1] on legal edges; 0 otherwise"},
    {"name": "dt_h", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "h", "group": "geometry", "meaning": "dq / abs(u_bar) on legal edges; 0 otherwise"},
    {"name": "edge_valid", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Legal time-integration edge mask"},
    {"name": "segment_start", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "iq_valid & ~edge_valid"},
    {"name": "point_mask", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Original point_mask (after cutoff if applied)"},
    {"name": "iq_valid", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "point_mask & isfinite(I) & isfinite(Q)"},
    {"name": "orig_v_valid", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "iq_valid & isfinite(V)"},
    {"name": "held_v_mask", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Actively held continuous V-block mask (all False for clean view)"},
    {"name": "visible_v_mask", "shape": ["B", 100, 2, 150], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "orig_v_valid & ~held_v_mask"},
    {"name": "V_visible", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "V", "group": "geometry", "meaning": "Visible physical voltage; 0 where ~visible_v_mask"},
    {"name": "V_target", "shape": ["B", 100, 2, 150], "dtype": "float32", "unit": "V", "group": "supervision_only", "meaning": "Original physical voltage for masked loss supervision only; 0 where ~orig_v_valid"},
    {"name": "Qref", "shape": ["B"], "dtype": "float32", "unit": "Ah", "group": "geometry", "meaning": "Fixed per-battery discharge-span reference scale (with source-train fallback)"},
    {"name": "Qref_fallback", "shape": ["B"], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Whether Qref used fold source-train fallback"},
    {"name": "S_chg", "shape": ["B", 100], "dtype": "float32", "unit": "dimensionless", "group": "geometry", "meaning": "Charge relative span max(q)-min(q); 0 where ~S_chg_valid"},
    {"name": "S_dis", "shape": ["B", 100], "dtype": "float32", "unit": "dimensionless", "group": "geometry", "meaning": "Discharge relative span max(q)-min(q); 0 where ~S_dis_valid"},
    {"name": "S_chg_valid", "shape": ["B", 100], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Charge span validity (>=2 points and positive span)"},
    {"name": "S_dis_valid", "shape": ["B", 100], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Discharge span validity (>=2 points and positive span)"},
    {"name": "integrated_dq", "shape": ["B", 100, 2], "dtype": "float32", "unit": "dimensionless", "group": "geometry", "meaning": "Sum of legal-edge dq per record/phase; 0 where ~integrated_dq_valid"},
    {"name": "integrated_dq_valid", "shape": ["B", 100, 2], "dtype": "bool", "unit": "bool", "group": "geometry", "meaning": "Whether any legal edge exists in that record/phase"},
]


def stage_binding_private(binding_source: Path = DEFAULT_BINDING_SOURCE) -> str:
    """Explicitly locate, verify SHA256, and stage BINDING_PRIVATE.json into private cache."""
    src = Path(binding_source)
    if not src.is_file():
        raise FileNotFoundError(f"Missing BINDING_PRIVATE.json source: {src}")
    src_sha = sha(src)
    if src_sha != EXPECTED_BINDING_SHA256:
        raise ValueError(f"BINDING_PRIVATE.json sha256 mismatch: {src_sha} != {EXPECTED_BINDING_SHA256}")
    BINDING_DEST.parent.mkdir(parents=True, exist_ok=True)
    if not BINDING_DEST.exists() or sha(BINDING_DEST) != src_sha:
        tmp = BINDING_DEST.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(BINDING_DEST)
    dest_sha = sha(BINDING_DEST)
    if dest_sha != EXPECTED_BINDING_SHA256:
        raise ValueError(f"Staged BINDING_PRIVATE.json sha256 mismatch: {dest_sha}")
    return dest_sha


def verify_historical_identity() -> Dict[str, Any]:
    """Authenticate git lineage, dependencies, and historical scorer without touching target data."""
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    base_is_ancestor = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", EXPECTED_BASE_COMMIT, "HEAD"],
        check=False,
    ).returncode == 0
    hist_is_ancestor = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", EXPECTED_HISTORICAL_COMMIT, "HEAD"],
        check=False,
    ).returncode == 0
    if not base_is_ancestor or not hist_is_ancestor:
        raise RuntimeError(f"Git lineage verification failed: base={base_is_ancestor}, hist={hist_is_ancestor}")

    dep_hashes: Dict[str, str] = {}
    for rel, expected in EXPECTED_DEPENDENCY_SHA256.items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Dependency SHA256 mismatch for {rel}: {actual} != {expected}")
        dep_hashes[rel] = actual

    local_scorer_path = ROOT / "scripts/signal_only_4lodo_epo/metrics.py"
    sibling_scorer_path = ROOT.parent / "_signal_only_4lodo_epo_worktree/scripts/signal_only_4lodo_epo/metrics.py"
    if not local_scorer_path.is_file():
        raise FileNotFoundError("Missing historical benchmark scorer in scripts/signal_only_4lodo_epo/metrics.py")
    scorer_sha = sha(local_scorer_path)
    if scorer_sha != EXPECTED_SCORER_SHA256:
        raise ValueError(f"Scorer SHA256 mismatch: {scorer_sha} != {EXPECTED_SCORER_SHA256}")
    if sibling_scorer_path.is_file() and sha(sibling_scorer_path) != EXPECTED_SCORER_SHA256:
        raise ValueError("Sibling worktree scorer SHA256 mismatch")

    scorer_mod = importlib.import_module("scripts.signal_only_4lodo_epo.metrics")
    if Path(scorer_mod.__file__).resolve() != local_scorer_path.resolve():
        raise ValueError(f"Scorer resolved from unexpected path: {scorer_mod.__file__}")
    if not (hasattr(scorer_mod, "dense_from_queries") and hasattr(scorer_mod, "score")):
        raise ValueError("Historical scorer missing required functions")

    return {
        "branch": branch,
        "head_commit": head,
        "expected_prototype_commit": EXPECTED_BASE_COMMIT,
        "expected_historical_commit": EXPECTED_HISTORICAL_COMMIT,
        "prototype_commit_is_ancestor": base_is_ancestor,
        "historical_commit_is_ancestor": hist_is_ancestor,
        "binding_private_sha256": EXPECTED_BINDING_SHA256,
        "dependencies_sha256": dep_hashes,
        "scorer_relative_ref": "scripts/signal_only_4lodo_epo/metrics.py",
        "scorer_sha256": scorer_sha,
        "scorer_importable": True,
        "target_reads": 0,
        "target_scoring": 0,
    }


def _concat_batch_dicts(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def _merge_diag_counts(parts: List[Dict[str, int]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for d in parts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + int(v)
    return out


def build_cache_batched(
    physical: np.ndarray,
    point_mask: np.ndarray,
    qref: np.ndarray,
    qref_fallback: np.ndarray,
    *,
    role: str,
    view_mode: str,
    batch_size: int = 32,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], float, float]:
    """Build static cache in batches on CPU, measuring wall time and peak memory."""
    n = physical.shape[0]
    parts: List[Dict[str, np.ndarray]] = []
    diags: List[Dict[str, int]] = []
    tracemalloc.start()
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        part, diag = build_static_cache_batch(
            physical[sl],
            point_mask[sl],
            qref[sl],
            qref_fallback[sl],
            role=role,
            view_mode=view_mode,
            cutoff=100,
        )
        parts.append(part)
        diags.append(diag)
    wall = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return _concat_batch_dicts(parts), _merge_diag_counts(diags), wall, peak_bytes / (1024.0 * 1024.0)


def validate_cache_contract(cache: Dict[str, np.ndarray], *, view_mode: str, expected_cells: int | None = None) -> Dict[str, Any]:
    """Verify every Section 3.1 hard-contract invariant on a cache dictionary."""
    b = int(cache["Qref"].shape[0])
    if expected_cells is not None and b != expected_cells:
        raise ValueError(f"Expected {expected_cells} cells, got {b}")

    for spec in CACHE_FIELD_SPECS:
        name = spec["name"]
        if name not in cache:
            raise KeyError(f"Missing cache field: {name}")
        arr = cache[name]
        exp_shape = tuple(b if dim == "B" else int(dim) for dim in spec["shape"])
        if tuple(arr.shape) != exp_shape:
            raise ValueError(f"Field {name} shape {arr.shape} != expected {exp_shape}")
        if str(arr.dtype) != spec["dtype"]:
            raise ValueError(f"Field {name} dtype {arr.dtype} != expected {spec['dtype']}")
        if spec["dtype"] == "float32" and not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite values in float field {name}")

    # Safe index ranges and invalid zeroing.
    r_idx = cache["ref_record_idx"]
    r_val = cache["ref_record_valid"]
    if (r_idx < 0).any() or (r_idx >= REFERENCE_RECORDS).any():
        raise ValueError("ref_record_idx out of 0..19")
    if (r_idx[~r_val] != 0).any():
        raise ValueError("Invalid ref_record_idx slot is nonzero")

    i_idx = cache["ref_interp_idx"]
    i_w = cache["ref_interp_weight"]
    cm = cache["ref_curve_mask"]
    if (i_idx < 0).any() or (i_idx >= POINTS).any():
        raise ValueError("ref_interp_idx out of 0..149")
    if (i_idx[~cm] != 0).any() or (i_w[~cm] != 0.0).any():
        raise ValueError("Unsupported ref_curve_mask slot has nonzero interp idx/weight")
    if (cache["ref_curve_V"][~cm] != 0.0).any() or (cache["ref_curve_u"][~cm] != 0.0).any():
        raise ValueError("Unsupported ref_curve_mask slot has nonzero V/u")
    if cm.any():
        w_cm = i_w[cm]
        if (w_cm < 0.0).any() or np.abs(w_cm.sum(-1) - 1.0).max() > 1e-6:
            raise ValueError("ref_interp_weight invalid on supported knots")

    # Support count & common mask consistency.
    exp_cnt = cm.sum(axis=2, dtype=np.int64)
    if not np.array_equal(cache["ref_support_count"], exp_cnt):
        raise ValueError("ref_support_count mismatch")
    exp_common = exp_cnt >= MIN_REF_CURVES
    if not np.array_equal(cache["ref_common_mask"], exp_common):
        raise ValueError("ref_common_mask mismatch")
    if not np.array_equal(cache["ref_common_interval_mask"], cache["ref_curve_interval_mask"].sum(axis=2) >= MIN_REF_CURVES):
        raise ValueError("ref_common_interval_mask mismatch")
    if (cache["V_ref_raw"][~exp_common] != 0.0).any() or (cache["u_ref_raw"][~exp_common] != 0.0).any():
        raise ValueError("Unsupported V_ref_raw / u_ref_raw nonzero")

    # 16-knot calibration grid checks.
    c_mask = cache["calib_mask"]
    if (cache["calib_V"][~c_mask] != 0.0).any() or (cache["calib_V_norm"][~c_mask] != 0.0).any() or (cache["calib_u"][~c_mask] != 0.0).any():
        raise ValueError("Unsupported calib_* nonzero")

    # ref_available checks.
    ref_avail = cache["ref_available"]
    if not np.array_equal(ref_avail, exp_common.any(axis=-1)):
        raise ValueError("ref_available mismatch")
    if (~ref_avail).any():
        if (cache["ref_grid_q"][~ref_avail] != 0.0).any() or (cache["calib_grid_q"][~ref_avail] != 0.0).any():
            raise ValueError("Unavailable phase grid_q nonzero")

    # Per-curve interval mask must never bridge across invisible points, sign flips, or Q resets.
    cim = cache["ref_curve_interval_mask"]
    if not np.all((~cim) | (cm[..., :-1] & cm[..., 1:])):
        raise ValueError("ref_curve_interval_mask true where endpoint knot mask is false")
    for bi in range(b):
        for s in range(PHASES):
            for a in range(MAX_REF_CURVES):
                if not r_val[bi, s, a]:
                    if cim[bi, s, a].any():
                        raise ValueError("Interval mask true on invalid slot")
                    continue
                rk = int(r_idx[bi, s, a])
                vis_seg = cache["visible_v_mask"][bi, rk, s]
                q_seg = cache["q"][bi, rk, s]
                u_seg = cache["u"][bi, rk, s]
                for g in np.flatnonzero(cim[bi, s, a]):
                    j_lo = int(min(i_idx[bi, s, a, g, 0], i_idx[bi, s, a, g + 1, 0]))
                    j_hi = int(max(i_idx[bi, s, a, g, 1], i_idx[bi, s, a, g + 1, 1]))
                    if not vis_seg[j_lo : j_hi + 1].all():
                        raise ValueError("ref_curve_interval_mask bridged an invisible point")
                    if j_hi > j_lo:
                        dq_seg = np.diff(q_seg[j_lo : j_hi + 1])
                        if (dq_seg < 0.0).any():
                            raise ValueError("ref_curve_interval_mask bridged a Q reset")
                        same_s = ((u_seg[j_lo + 1 : j_hi + 1] > 0.0) & (u_seg[j_lo:j_hi] > 0.0)) | (
                            (u_seg[j_lo + 1 : j_hi + 1] < 0.0) & (u_seg[j_lo:j_hi] < 0.0)
                        )
                        if not same_s.all():
                            raise ValueError("ref_curve_interval_mask bridged a current sign break")

    # Lookup indices, weights, feedback & voltage loss masks.
    l_idx = cache["lookup_idx"]
    l_w = cache["lookup_weight"]
    l_m = cache["lookup_mask"]
    if (l_idx < 0).any() or (l_idx >= REF_KNOTS).any():
        raise ValueError("lookup_idx out of 0..63")
    if (l_idx[~l_m] != 0).any() or (l_w[~l_m] != 0.0).any():
        raise ValueError("Unsupported lookup idx/weight nonzero")
    if l_m.any():
        w_l = l_w[l_m]
        if (w_l < 0.0).any() or np.abs(w_l.sum(-1) - 1.0).max() > 1e-6:
            raise ValueError("lookup_weight invalid on supported points")
    if not np.array_equal(cache["feedback_mask"], l_m & cache["visible_v_mask"]):
        raise ValueError("feedback_mask != lookup_mask & visible_v_mask")
    if view_mode == "clean":
        if cache["held_v_mask"].any() or cache["voltage_loss_mask"].any():
            raise ValueError("clean view must have zero held_v_mask and zero voltage_loss_mask")
    elif view_mode == "masked":
        exp_vloss = cache["orig_v_valid"] & cache["held_v_mask"] & l_m
        if not np.array_equal(cache["voltage_loss_mask"], exp_vloss):
            raise ValueError("masked voltage_loss_mask mismatch")
    else:
        raise ValueError(f"Unknown view_mode {view_mode}")

    return {
        "cells": b,
        "ref_available_phases": int(ref_avail.sum()),
        "ref_available_rate": float(ref_avail.mean()),
        "lookup_points": int(l_m.sum()),
        "feedback_points": int(cache["feedback_mask"].sum()),
        "voltage_loss_points": int(cache["voltage_loss_mask"].sum()),
    }


def save_cache_atomic(path: Path, arrays: Dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)
    return sha(path)


def load_cache(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def replay_cache_from_physical(
    cache: Dict[str, np.ndarray],
    physical: np.ndarray,
    point_mask: np.ndarray,
) -> Dict[str, float]:
    """Independently reconstruct per-curve V/u and static medians from raw physical VIQ."""
    b, _, _, _ = cache["visible_v_mask"].shape
    vis_mask = cache["visible_v_mask"]
    qref = cache["Qref"].astype(np.float64)
    r_idx = cache["ref_record_idx"]
    r_val = cache["ref_record_valid"]
    i_idx = cache["ref_interp_idx"]
    i_w = cache["ref_interp_weight"]
    cm = cache["ref_curve_mask"]

    # Clean raw physical inputs using visibility mask before any arithmetic.
    v_clean = np.where(vis_mask, physical[..., 0], 0.0).astype(np.float64)
    iq_ok = point_mask.astype(bool) & np.isfinite(physical[..., 1]) & np.isfinite(physical[..., 2])
    i_clean = np.where(iq_ok, physical[..., 1], 0.0).astype(np.float64)
    u_phys = np.where(iq_ok, i_clean / qref[:, None, None, None], 0.0)

    recon_v = np.zeros_like(cache["ref_curve_V"], dtype=np.float32)
    recon_u = np.zeros_like(cache["ref_curve_u"], dtype=np.float32)

    for bi in range(b):
        for s in range(PHASES):
            for a in range(MAX_REF_CURVES):
                if not r_val[bi, s, a]:
                    continue
                rk = int(r_idx[bi, s, a])
                for g in range(REF_KNOTS):
                    if not cm[bi, s, a, g]:
                        continue
                    jl = int(i_idx[bi, s, a, g, 0])
                    jr = int(i_idx[bi, s, a, g, 1])
                    if not (vis_mask[bi, rk, s, jl] and vis_mask[bi, rk, s, jr]):
                        raise ValueError("Replay hit non-visible endpoint in physical VIQ")
                    wl = float(i_w[bi, s, a, g, 0])
                    wr = float(i_w[bi, s, a, g, 1])
                    recon_v[bi, s, a, g] = np.float32(wl * v_clean[bi, rk, s, jl] + wr * v_clean[bi, rk, s, jr])
                    recon_u[bi, s, a, g] = np.float32(wl * u_phys[bi, rk, s, jl] + wr * u_phys[bi, rk, s, jr])

    with torch.no_grad():
        v_med, v_sup = supported_median_curve_axis(torch.from_numpy(recon_v), torch.from_numpy(cm))
        u_med, u_sup = supported_median_curve_axis(torch.from_numpy(recon_u), torch.from_numpy(cm))

    if not np.array_equal(v_sup.numpy(), cache["ref_common_mask"]) or not np.array_equal(u_sup.numpy(), cache["ref_common_mask"]):
        raise ValueError("Replay median support mismatch")

    return {
        "max_abs_curve_V": float(np.abs(recon_v - cache["ref_curve_V"]).max()),
        "max_abs_curve_u": float(np.abs(recon_u - cache["ref_curve_u"]).max()),
        "max_abs_V_ref_raw": float(np.abs(v_med.numpy() - cache["V_ref_raw"]).max()),
        "max_abs_u_ref_raw": float(np.abs(u_med.numpy() - cache["u_ref_raw"]).max()),
    }


def replay_synthetic_5d_r2_gather(
    cache: Dict[str, np.ndarray],
    cell_indices: np.ndarray | None = None,
) -> Dict[str, float]:
    """Simulate R2 gather/interpolate/deduct/supported_median/lookup on synthetic 5D state."""
    if cell_indices is None:
        sub = cache
    else:
        sub = {k: v[cell_indices] for k, v in cache.items()}
    b = int(sub["Qref"].shape[0])
    # Smooth position-dependent synthetic 5D state z_open [B, 100, 2, 150, 5]
    b_t = torch.arange(b, dtype=torch.float32)[:, None, None, None, None] * 0.05
    rec_t = torch.linspace(0.0, 1.0, RECORDS, dtype=torch.float32)[None, :, None, None, None]
    ph_t = torch.tensor([0.1, -0.15], dtype=torch.float32)[None, None, :, None, None]
    pt_t = torch.linspace(0.0, 1.0, POINTS, dtype=torch.float32)[None, None, None, :, None]
    mod_t = torch.tensor([1.0, 0.5, 0.25, 0.125, 0.0625], dtype=torch.float32)[None, None, None, None, :]
    z_open = torch.sin(2.5 * pt_t * mod_t + 0.7 * rec_t + ph_t + b_t) * 0.25

    r_idx = torch.from_numpy(sub["ref_record_idx"]).long()        # [B,2,5]
    r_val = torch.from_numpy(sub["ref_record_valid"])             # [B,2,5]
    i_idx = torch.from_numpy(sub["ref_interp_idx"]).long()        # [B,2,5,64,2]
    i_w = torch.from_numpy(sub["ref_interp_weight"]).float()      # [B,2,5,64,2]
    cm = torch.from_numpy(sub["ref_curve_mask"])                  # [B,2,5,64]

    b_ix = torch.arange(b)[:, None, None]
    s_ix = torch.arange(PHASES)[None, :, None]
    z_ref_records = z_open[b_ix, r_idx, s_ix]                     # [B,2,5,150,5]
    jl = i_idx[..., 0].unsqueeze(-1).expand(-1, -1, -1, -1, 5)
    jr = i_idx[..., 1].unsqueeze(-1).expand(-1, -1, -1, -1, 5)
    zl = z_ref_records.gather(3, jl)
    zr = z_ref_records.gather(3, jr)
    z_curve = zl * i_w[..., 0:1] + zr * i_w[..., 1:2]             # [B,2,5,64,5]
    z_curve = torch.where(cm.unsqueeze(-1), z_curve, torch.zeros_like(z_curve))

    R_syn = torch.tensor([0.08, 0.11], dtype=torch.float32)[None, :, None, None]
    C_syn = torch.tensor(
        [[0.12, 0.06, 0.03, 0.015, 0.008], [0.10, 0.05, 0.025, 0.012, 0.006]],
        dtype=torch.float32,
    )[None, :, None, None, :]
    v_curve = torch.from_numpy(sub["ref_curve_V"])
    u_curve = torch.from_numpy(sub["ref_curve_u"])
    deducted = v_curve - R_syn * u_curve - (z_curve * C_syn).sum(dim=-1)
    deducted = torch.where(cm, deducted, torch.zeros_like(deducted))

    u_ref_dyn, sup_dyn = supported_median_curve_axis(deducted, cm)
    l_idx = torch.from_numpy(sub["lookup_idx"]).long()            # [B,100,2,150,2]
    l_w = torch.from_numpy(sub["lookup_weight"]).float()
    l_m = torch.from_numpy(sub["lookup_mask"])

    u_ref_exp = u_ref_dyn[:, None, :, :].expand(-1, RECORDS, -1, -1)
    u_l = u_ref_exp.gather(3, l_idx[..., 0])
    u_r = u_ref_exp.gather(3, l_idx[..., 1])
    u_lookup_vec = torch.where(l_m, u_l * l_w[..., 0] + u_r * l_w[..., 1], torch.zeros_like(u_l))

    # Independent scalar CPU reference loop for exact cross-check.
    z_np = z_open.numpy()
    R_np = [0.08, 0.11]
    C_np = [[0.12, 0.06, 0.03, 0.015, 0.008], [0.10, 0.05, 0.025, 0.012, 0.006]]
    max_z_err = 0.0
    max_uref_err = 0.0
    max_lookup_err = 0.0
    r_idx_np = sub["ref_record_idx"]
    r_val_np = sub["ref_record_valid"]
    i_idx_np = sub["ref_interp_idx"]
    i_w_np = sub["ref_interp_weight"]
    cm_np = sub["ref_curve_mask"]
    v_curve_np = sub["ref_curve_V"]
    u_curve_np = sub["ref_curve_u"]
    l_idx_np = sub["lookup_idx"]
    l_w_np = sub["lookup_weight"]
    l_m_np = sub["lookup_mask"]

    for bi in range(b):
        for s in range(PHASES):
            u_grid_cpu = np.zeros((REF_KNOTS,), dtype=np.float32)
            for g in range(REF_KNOTS):
                vals = []
                for a in range(MAX_REF_CURVES):
                    if not (r_val_np[bi, s, a] and cm_np[bi, s, a, g]):
                        continue
                    rk = int(r_idx_np[bi, s, a])
                    jl_i = int(i_idx_np[bi, s, a, g, 0])
                    jr_i = int(i_idx_np[bi, s, a, g, 1])
                    wl_f = float(i_w_np[bi, s, a, g, 0])
                    wr_f = float(i_w_np[bi, s, a, g, 1])
                    z_cpu = wl_f * z_np[bi, rk, s, jl_i] + wr_f * z_np[bi, rk, s, jr_i]
                    max_z_err = max(max_z_err, float(np.abs(z_cpu - z_curve[bi, s, a, g].numpy()).max()))
                    ded = float(v_curve_np[bi, s, a, g]) - R_np[s] * float(u_curve_np[bi, s, a, g]) - float(np.dot(C_np[s], z_cpu))
                    vals.append(ded)
                if len(vals) >= MIN_REF_CURVES:
                    u_grid_cpu[g] = float(np.median(np.asarray(vals, dtype=np.float64)))
            max_uref_err = max(max_uref_err, float(np.abs(u_grid_cpu - u_ref_dyn[bi, s].numpy()).max()))
            # Check lookup across all points of this battery/phase
            pts = np.argwhere(l_m_np[bi, :, s, :])
            for rec_k, pt_j in pts:
                g0 = int(l_idx_np[bi, rec_k, s, pt_j, 0])
                g1 = int(l_idx_np[bi, rec_k, s, pt_j, 1])
                w0 = float(l_w_np[bi, rec_k, s, pt_j, 0])
                w1 = float(l_w_np[bi, rec_k, s, pt_j, 1])
                pred = w0 * float(u_grid_cpu[g0]) + w1 * float(u_grid_cpu[g1])
                max_lookup_err = max(max_lookup_err, abs(pred - float(u_lookup_vec[bi, rec_k, s, pt_j])))

    return {
        "max_abs_z_interp": max_z_err,
        "max_abs_U_ref_dynamic": max_uref_err,
        "max_abs_U_lookup": max_lookup_err,
        "support_match": bool(np.array_equal(sup_dyn.numpy(), sub["ref_common_mask"])),
    }


def _relative_cache_ref(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def run_r1_pipeline(
    *,
    binding_source: Path = DEFAULT_BINDING_SOURCE,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Execute full R1 workflow and emit all sanitized research artifacts."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    staged_binding_sha = stage_binding_private(binding_source)
    identity_audit = verify_historical_identity()

    calibration_doc: Dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "status": "COMPLETE",
        "training_updates": 0,
        "target_reads": 0,
        "source_train_only": True,
        "folds": {},
    }
    manifest_entries: Dict[str, Any] = {}
    replay_summary: Dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "status": "PASS",
        "tolerance": 1e-5,
        "target_reads": 0,
        "training_updates": 0,
        "cohort_cache_replay": {},
        "synthetic_5d_r2_gather_replay": {},
    }

    for fold in R1_FOLDS:
        train_pack = source_data.load_role(fold, "train", include_physical=True)
        val_pack = source_data.load_role(fold, "val", include_physical=True)
        packs = {"train": train_pack, "val": val_pack}
        for role_name, pack in packs.items():
            exp_n = EXPECTED_ROLE_CELLS[(fold, role_name)]
            if len(pack["ids"]) != exp_n:
                raise ValueError(f"{fold}/{role_name} cell count {len(pack['ids'])} != {exp_n}")

        # Qref fallback strictly from source train.
        qref_fallback_val = fit_source_train_qref_fallback(train_pack["physical"], train_pack["point_mask"])
        qref_info = {
            role_name: compute_qref_first20(
                packs[role_name]["physical"],
                packs[role_name]["point_mask"],
                fallback_qref=qref_fallback_val,
                cutoff=100,
            )
            for role_name in R1_ROLES
        }

        # Build train_clean first to freeze fold calibration before touching masked/val views.
        train_clean, tc_diag, tc_sec, tc_mb = build_cache_batched(
            train_pack["physical"],
            train_pack["point_mask"],
            qref_info["train"]["Qref"],
            qref_info["train"]["Qref_fallback"],
            role="train",
            view_mode="clean",
            batch_size=batch_size,
        )
        fold_cal = calibrate_source_train(train_clean)
        fold_cal["qref_fallback_Ah"] = qref_fallback_val
        fold_cal["qref_train_valid_cells"] = int((~qref_info["train"]["Qref_fallback"]).sum())
        fold_cal["qref_train_fallback_cells"] = int(qref_info["train"]["Qref_fallback"].sum())
        apply_calib_v_norm(train_clean, fold_cal)
        calibration_doc["folds"][fold] = fold_cal

        built = {
            ("train", "clean"): (train_clean, tc_diag, tc_sec, tc_mb),
        }
        for role_name, view_mode in (("train", "masked"), ("val", "clean"), ("val", "masked")):
            arrs, diag, sec, mb = build_cache_batched(
                packs[role_name]["physical"],
                packs[role_name]["point_mask"],
                qref_info[role_name]["Qref"],
                qref_info[role_name]["Qref_fallback"],
                role=role_name,
                view_mode=view_mode,
                batch_size=batch_size,
            )
            apply_calib_v_norm(arrs, fold_cal)
            built[(role_name, view_mode)] = (arrs, diag, sec, mb)

        for (role_name, view_mode), (arrs, diag, sec, mb) in built.items():
            key = f"{fold}__{role_name}__{view_mode}"
            cache_path = CACHE_DIR / f"{fold}_{role_name}_{view_mode}.npz"
            cache_sha = save_cache_atomic(cache_path, arrs)
            reloaded = load_cache(cache_path)
            val_stats = validate_cache_contract(
                reloaded, view_mode=view_mode, expected_cells=EXPECTED_ROLE_CELLS[(fold, role_name)]
            )
            replay_stats = replay_cache_from_physical(
                reloaded, packs[role_name]["physical"], packs[role_name]["point_mask"]
            )
            if max(replay_stats.values()) > 1e-5:
                raise AssertionError(f"Cache replay error exceeded tolerance for {key}: {replay_stats}")

            # Run 5D synthetic R2 gather/interpolate check on up to 8 deterministic cells per role/view.
            sample_idx = np.arange(min(8, len(packs[role_name]["ids"])), dtype=np.int64)
            r2_syn = replay_synthetic_5d_r2_gather(reloaded, sample_idx)
            if not r2_syn["support_match"] or max(
                r2_syn["max_abs_z_interp"], r2_syn["max_abs_U_ref_dynamic"], r2_syn["max_abs_U_lookup"]
            ) > 1e-5:
                raise AssertionError(f"Synthetic 5D R2 gather replay failed for {key}: {r2_syn}")

            replay_summary["cohort_cache_replay"][key] = {
                "cells": EXPECTED_ROLE_CELLS[(fold, role_name)],
                **replay_stats,
            }
            replay_summary["synthetic_5d_r2_gather_replay"][key] = {
                "sample_cells": int(sample_idx.size),
                **r2_syn,
            }

            manifest_entries[key] = {
                "fold": fold,
                "role": role_name,
                "view_mode": view_mode,
                "relative_cache_path": _relative_cache_ref(cache_path),
                "cache_sha256": cache_sha,
                "source_role_archive_sha256": packs[role_name]["identity"]["archive_sha256"],
                "point_mask_sha256": packs[role_name]["identity"]["point_mask_sha256"],
                "cells": EXPECTED_ROLE_CELLS[(fold, role_name)],
                "qref_fallback_cells": int(qref_info[role_name]["Qref_fallback"].sum()),
                "build_wall_seconds": round(sec, 4),
                "build_peak_memory_mb": round(mb, 3),
                "validation": val_stats,
                "diagnostics": diag,
            }

    code_hashes = {
        "scripts/eo_ddssm_v1/geometry.py": sha(ROOT / "scripts/eo_ddssm_v1/geometry.py"),
        "scripts/eo_ddssm_v1/median_ops.py": sha(ROOT / "scripts/eo_ddssm_v1/median_ops.py"),
        "scripts/eo_ddssm_v1/r1_pipeline.py": sha(ROOT / "scripts/eo_ddssm_v1/r1_pipeline.py"),
        "scripts/eo_ddssm_v1/run.py": sha(ROOT / "scripts/eo_ddssm_v1/run.py"),
        "tests/test_eo_ddssm_v1_r1.py": sha(ROOT / "tests/test_eo_ddssm_v1_r1.py") if (ROOT / "tests/test_eo_ddssm_v1_r1.py").exists() else None,
    }
    calibration_doc["code_sha256"] = code_hashes

    schema_doc = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "generated_by": "scripts/eo_ddssm_v1/r1_pipeline.py",
        "batch_axis": "leading B axis per fold/role/view file",
        "phase_convention": {"0": "charge (positive A)", "1": "discharge (negative A)"},
        "views": {
            "clean": "block_mode='full', no V holdout, voltage_loss_mask=all False",
            "masked": "train uses block_mode='train_blocks' (0.19 base), val uses block_mode='evaluation_blocks' (0.32 base)",
        },
        "constants": {
            "RECORDS": RECORDS,
            "PHASES": PHASES,
            "POINTS": POINTS,
            "REFERENCE_RECORDS": REFERENCE_RECORDS,
            "MAX_REF_CURVES": MAX_REF_CURVES,
            "MIN_REF_CURVES": MIN_REF_CURVES,
            "REF_KNOTS": REF_KNOTS,
            "CALIB_KNOTS": CALIB_KNOTS,
            "MIN_REF_VISIBLE_POINTS": MIN_REF_VISIBLE_POINTS,
            "MIN_REF_UNIQUE_Q": MIN_REF_UNIQUE_Q,
            "CURRENT_EPS_H_INV": CURRENT_EPS_H_INV,
        },
        "deterministic_tie_and_segment_rules": {
            "candidate_selection": "Earliest up to 5 records in 0..19 per phase with >=16 visible V points, >=4 unique q values, and positive q span.",
            "segment_partition": "Contiguous storage positions with visible V, same nonzero current sign, and non-decreasing q (breaks at mask gaps, hidden V, sign flips, and Q resets).",
            "overlapping_segments_at_knot": "Earliest continuous segment covering q_g (smallest start storage index).",
            "exact_hit_and_repeated_q": "Earliest storage index j0 in chosen segment where q == q_g; stored as idx=(j0, j0), weight=(1.0, 0.0).",
            "interval_support": "Adjacent knots form a valid per-curve interval only when both knots belong to the same continuous segment; >=3 curves must support an interval for ref_common_interval_mask.",
        },
        "fields": CACHE_FIELD_SPECS,
        "dynamic_quantities_excluded": [
            "U_ref",
            "z_open",
            "z_closed",
            "delta_z",
            "tau_i",
            "R_i_chg",
            "R_i_dis",
            "G_i_chg",
            "G_i_dis",
            "record_tokens",
        ],
        "cache_bindings": {
            k: {
                "relative_cache_path": v["relative_cache_path"],
                "cache_sha256": v["cache_sha256"],
                "source_role_archive_sha256": v["source_role_archive_sha256"],
            }
            for k, v in manifest_entries.items()
        },
    }

    manifest_doc = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "status": "COMPLETE",
        "batch_size": batch_size,
        "target_reads": 0,
        "training_updates": 0,
        "binding_private_sha256": staged_binding_sha,
        "code_sha256": code_hashes,
        "caches": manifest_entries,
    }

    write(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json", calibration_doc)
    write(RESEARCH_DIR / "R1_CACHE_SCHEMA.json", schema_doc)
    write(RESEARCH_DIR / "R1_CACHE_MANIFEST.json", manifest_doc)

    # Run independent CPU cross-check and finite-masked median forward/backward suite.
    from tests.test_eo_ddssm_v1_r1 import (
        check_independent_cpu_cross_check,
        check_median_primitive_suite,
    )

    cpu_cross_check = check_independent_cpu_cross_check()
    median_suite = check_median_primitive_suite()
    replay_summary["independent_cpu_cross_check"] = cpu_cross_check
    write(RESEARCH_DIR / "R1_REFERENCE_REPLAY.json", replay_summary)

    acceptance_doc: Dict[str, Any] = {
        "status": "PASS",
        "stage": "R1_rev3",
        "schema_version": CACHE_SCHEMA_VERSION,
        "training_updates": 0,
        "target_reads": 0,
        "target_scoring": 0,
        "source_selection_sealed": False,
        "identity_audit": identity_audit,
        "code_sha256": code_hashes,
        "masking_rule_sha256": identity_audit["dependencies_sha256"]["scripts/voltage_state_mamba/voltage.py"],
        "artifact_sha256": {
            "R1_SOURCE_CALIBRATION.json": sha(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json"),
            "R1_CACHE_SCHEMA.json": sha(RESEARCH_DIR / "R1_CACHE_SCHEMA.json"),
            "R1_CACHE_MANIFEST.json": sha(RESEARCH_DIR / "R1_CACHE_MANIFEST.json"),
            "R1_REFERENCE_REPLAY.json": sha(RESEARCH_DIR / "R1_REFERENCE_REPLAY.json"),
        },
        "cache_bindings": {
            key: {
                "relative_cache_path": val["relative_cache_path"],
                "cache_sha256": val["cache_sha256"],
                "source_role_archive_sha256": val["source_role_archive_sha256"],
            }
            for key, val in manifest_entries.items()
        },
        "independent_cpu_cross_check": cpu_cross_check,
        "finite_masked_median_checks": median_suite,
        "replay_max_errors": {
            key: {
                "max_abs_curve_V": vals["max_abs_curve_V"],
                "max_abs_curve_u": vals["max_abs_curve_u"],
                "max_abs_V_ref_raw": vals["max_abs_V_ref_raw"],
                "max_abs_u_ref_raw": vals["max_abs_u_ref_raw"],
            }
            for key, vals in replay_summary["cohort_cache_replay"].items()
        },
        "synthetic_5d_r2_gather_max_errors": {
            key: {
                "max_abs_z_interp": vals["max_abs_z_interp"],
                "max_abs_U_ref_dynamic": vals["max_abs_U_ref_dynamic"],
                "max_abs_U_lookup": vals["max_abs_U_lookup"],
                "support_match": vals["support_match"],
            }
            for key, vals in replay_summary["synthetic_5d_r2_gather_replay"].items()
        },
        "verification_commands": [
            "python -m scripts.eo_ddssm_v1.r1_pipeline --batch-size 32",
            "python -m unittest tests/test_eo_ddssm_v1_r1.py -v",
        ],
        "unimplemented_modules": [
            "R2: five-parameter generator MLP, dynamic U_ref subtraction, vectorized rank-1 closed-loop observer",
            "R3: four-arm M00/M10/M01/M11 integration, matched losses, effective batch=32 acceptance",
            "R4: 16 formal source-to-target end-to-end runs and sealed target evaluation",
        ],
    }
    write(RESEARCH_DIR / "R1_ACCEPTANCE.json", acceptance_doc)
    return acceptance_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding-source", type=Path, default=DEFAULT_BINDING_SOURCE)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    result = run_r1_pipeline(binding_source=args.binding_source, batch_size=args.batch_size)
    print(
        json.dumps(
            {
                "status": result["status"],
                "training_updates": result["training_updates"],
                "target_reads": result["target_reads"],
                "target_scoring": result["target_scoring"],
                "replay_keys": len(result["replay_max_errors"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
