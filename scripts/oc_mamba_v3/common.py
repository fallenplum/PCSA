"""Shared constants, locked bounds, strict JSON writers, and data/checkpoint loaders for OC-Mamba V3."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.sr_psm_v2 import common as v2_c

SPEC_VERSION = "oc_mamba_v3_mechanism_validation_v1"

RESEARCH_DIR = v2_c.ROOT / "research" / "oc_mamba_v3_mechanism_validation"
CACHE_DIR = v2_c.ROOT / ".cache" / "oc_mamba_v3"
FITS_DIR = CACHE_DIR / "fits"
PRED_DIR = CACHE_DIR / "predictions"
PREFLIGHT_CACHE_DIR = CACHE_DIR / "preflight"

LOCK_PATH = RESEARCH_DIR / "EXECUTION_LOCK.json"
SEAL_PATH = RESEARCH_DIR / "SOURCE_SELECTIONS_SEALED.json"
TARGET_GATE_PATH = RESEARCH_DIR / "TARGET_ACCESS_GATE.json"

FOLDS: Tuple[str, ...] = ("ISU_ILCC", "MATR")
SEEDS: Tuple[int, ...] = (2024, 1234)
ARMS: Tuple[str, ...] = ("V3-A0", "V3-A1", "V3-A2")
NEW_ARMS: Tuple[str, ...] = ("V3-A1", "V3-A2")

# Strictly match historical P1-B1 / V2 supervision contract
EFFECTIVE_BATCH = v2_c.EFFECTIVE_BATCH
MICROBATCH = v2_c.MICROBATCH
AUX_WEIGHT = v2_c.AUX_WEIGHT
LAMBDA_V = 0.0
GRAD_CLIP = v2_c.GRAD_CLIP
ADAMW_KWARGS: Dict[str, Any] = dict(v2_c.ADAMW_KWARGS)
MAX_STEPS = v2_c.MAX_STEPS
VALIDATE_EVERY = v2_c.VALIDATE_EVERY
EARLY_STOP_START = v2_c.EARLY_STOP_START
EARLY_STOP_MIN_STEP = v2_c.EARLY_STOP_MIN_STEP
EARLY_STOP_PATIENCE = v2_c.EARLY_STOP_PATIENCE
SOURCE_TIE_TOL = v2_c.SOURCE_TIE_TOL
FAIR_SEED_SALT = v2_c.FAIR_SEED_SALT
CUTOFFS = v2_c.CUTOFFS
AUX_CUTOFFS = v2_c.AUX_CUTOFFS
EXPECTED_SCORER_SHA256 = v2_c.EXPECTED_SCORER_SHA256

NATIVE_SOH_OFFSET = v2_c.NATIVE_SOH_OFFSET
NATIVE_SOH_SCALE = v2_c.NATIVE_SOH_SCALE

# State & transition bounds (shared identically across V3-A1 and V3-A2)
STATE_Z_DIM = 16
STATE_TOTAL_DIM = 2 + STATE_Z_DIM  # 18: [d_k, r_k, z_k]
CYCLE_STEP_DELTA = 1.0 / 1000.0
EARLY_REF_RECORDS = 20

SSM_GAMMA_MIN = 0.2
SSM_GAMMA_MAX = 8.0
SSM_LAM_MIN = 0.5
SSM_LAM_MAX = 20.0
SSM_W_MAX = 1.0
SSM_BR_MAX = 1.0
SSM_BZ_MAX = 4.0

KD_MIN = 0.05
KD_MAX = 0.95
KR_MIN = 0.0
KR_MAX = 50.0  # Inherited V2 scale, verified finite on source batches during Preflight G3/G5

TRAINABLE_PARAM_COUNT = 25780
FROZEN_ANCHOR_PARAM_COUNT = 101459

BOOTSTRAP_SEED = 20261205
BOOTSTRAP_RESAMPLES = 2000

WINDOWS_ORDER = v2_c.WINDOWS_ORDER
ISU_SPARSE_SUPPORT_MAX = v2_c.ISU_SPARSE_SUPPORT_MAX
ISU_DENSE_SUPPORT_MAX = v2_c.ISU_DENSE_SUPPORT_MAX


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf floats with None for strict RFC-8259 JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return obj


def write_strict_json_atomic(path: Path, obj: Any) -> str:
    """Write strictly valid JSON (allow_nan=False, indent=2, sort_keys=True) atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(obj)
    payload = json.dumps(clean, allow_nan=False, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return v2_c.sha256_file(path)


def scheduled_units(*, include_a0: bool = True) -> List[Dict[str, Any]]:
    arms = ARMS if include_a0 else NEW_ARMS
    units: List[Dict[str, Any]] = []
    for arm in arms:
        for fold in FOLDS:
            for seed in SEEDS:
                units.append(
                    {
                        "name": f"{fold}__{arm}__{seed}",
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm,
                        "reused_from_p1b1": arm == "V3-A0",
                        "p1b1_unit_name": f"{fold}__Route-10__{seed}",
                    }
                )
    return units


def get_r10_checkpoint_meta(fold: str, seed: int) -> Dict[str, Any]:
    """Load and verify historical P1-B1 Route-10 sealed checkpoint path & SHA256."""
    seal = v2_c.read(v2_c.P1B1_SEAL_PATH)
    p1b1_name = f"{fold}__Route-10__{int(seed)}"
    meta = seal["units"][p1b1_name]
    ckpt_path = v2_c.P1B1_FITS_DIR / p1b1_name / "selected.pt"
    sp_path = v2_c.P1B1_FITS_DIR / p1b1_name / "source_predictions.npz"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing Route-10 checkpoint: {ckpt_path}")
    actual_ckpt_sha = v2_c.sha256_file(ckpt_path)
    if actual_ckpt_sha != meta["checkpoint_sha256"]:
        raise RuntimeError(f"Route-10 checkpoint SHA mismatch for {p1b1_name}")
    actual_sp_sha = v2_c.sha256_file(sp_path)
    if actual_sp_sha != meta["source_predictions_sha256"]:
        raise RuntimeError(f"Route-10 source_predictions SHA mismatch for {p1b1_name}")
    return {
        "p1b1_unit_name": p1b1_name,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": actual_ckpt_sha,
        "source_predictions_path": sp_path,
        "source_predictions_sha256": actual_sp_sha,
        "meta": meta,
    }
