"""Shared constants, locked bounds, hashes, and strict target-access guards for SR-PSM V2."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write

SPEC_VERSION = "sr_psm_v2_idea_validation_v1"

RESEARCH_DIR = ROOT / "research" / "sr_psm_v2_idea_validation"
CACHE_DIR = ROOT / ".cache" / "sr_psm_v2"
FITS_DIR = CACHE_DIR / "fits"
PRED_DIR = CACHE_DIR / "predictions"
PREFLIGHT_CACHE_DIR = CACHE_DIR / "preflight"

DATA_DIR = ROOT / ".cache" / "eo_ddssm_final_validation" / "p3_data"
STATIC_CACHE_DIR = ROOT / ".cache" / "eo_ddssm_final_validation" / "p3_static_cache"
CALIBRATION_PATH = ROOT / "research" / "eo_ddssm_v1_repair" / "R1_SOURCE_CALIBRATION.json"

P1B1_SEAL_PATH = ROOT / "research" / "eo_ddssm_p1b" / "P1B1_SOURCE_SELECTIONS_SEALED.json"
P1B1_FITS_DIR = ROOT / ".cache" / "eo_ddssm_p1b" / "p1b1_fits"
P1B1_PRED_DIR = ROOT / ".cache" / "eo_ddssm_p1b" / "p1b1_predictions"

LOCK_PATH = RESEARCH_DIR / "EXECUTION_LOCK.json"
SEAL_PATH = RESEARCH_DIR / "SOURCE_SELECTIONS_SEALED.json"
TARGET_GATE_PATH = RESEARCH_DIR / "TARGET_ACCESS_GATE.json"

FOLDS: Tuple[str, ...] = ("ISU_ILCC", "MATR")
SEEDS: Tuple[int, ...] = (2024, 1234)
ARMS: Tuple[str, ...] = ("V2-C0", "V2-C1", "V2-C2")
NEW_ARMS: Tuple[str, ...] = ("V2-C1", "V2-C2")

# Historical P1-B1 supervision contract (strictly locked)
EFFECTIVE_BATCH = t_r3.EFFECTIVE_BATCH
MICROBATCH = t_r3.MICROBATCH
AUX_WEIGHT = t_r3.AUX_WEIGHT
LAMBDA_V = 0.0
GRAD_CLIP = t_r3.GRAD_CLIP
ADAMW_KWARGS: Dict[str, Any] = dict(t_r3.ADAMW_KWARGS)
MAX_STEPS = t_r3.MAX_STEPS
VALIDATE_EVERY = t_r3.VALIDATE_EVERY
EARLY_STOP_START = t_r3.EARLY_STOP_START
EARLY_STOP_MIN_STEP = t_r3.EARLY_STOP_MIN_STEP
EARLY_STOP_PATIENCE = t_r3.EARLY_STOP_PATIENCE
SOURCE_TIE_TOL = t_r3.SOURCE_TIE_TOL
FAIR_SEED_SALT = t_r3.FAIR_SEED_SALT
CUTOFFS = t_r3.CUTOFFS
AUX_CUTOFFS = t_r3.AUX_CUTOFFS
EXPECTED_SCORER_SHA256 = t_r3.EXPECTED_SCORER_SHA256

# SOH encoding contract
NATIVE_SOH_OFFSET = 0.8
NATIVE_SOH_SCALE = 0.2

# Fixed V2 architecture & locked physical/dynamical bounds (source-train justified, pre-registered)
STATE_Z_DIM = 16
STATE_TOTAL_DIM = 2 + STATE_Z_DIM  # [d_k, r_k, z_k] -> 18
CYCLE_STEP_DELTA = 1.0 / 1000.0

# Module 2 selective SSM bounds
SSM_GAMMA_MIN = 0.2
SSM_GAMMA_MAX = 8.0
SSM_LAM_MIN = 0.5
SSM_LAM_MAX = 20.0
SSM_W_MAX = 1.0
SSM_BR_MAX = 1.0
SSM_BZ_MAX = 4.0
SSM_KR_MAX = 50.0
SSM_KZ_MAX = 5.0

# Module 3 autonomous degradation dynamics bounds (justified from source-train D_max & rate distributions)
R0_MAX = 1.20
R0_SOFTPLUS_BETA = 20.0
RB_MAX = 0.80
A_MAX = 1.20
DC_MIN = 0.02
DC_MAX = 0.45
W_MIN = 0.02
W_MAX = 0.25
DYN_GAMMA_MIN = 0.2
DYN_GAMMA_MAX = 8.0
DYN_LAM_MIN = 0.1
DYN_LAM_MAX = 5.0
DYN_BETA_MAX = 2.0

# Numerical integration step size (verified in G3 preflight and locked into EXECUTION_LOCK.json)
DEFAULT_MAX_SUBSTEP_CYCLES = 10

# Early capacity regime stratification thresholds (dataset-agnostic, locked before target access)
REGIME_MIN_VALID_COVERAGE = 0.50
REGIME_ACTIVATION_THRESHOLD = 0.0
REGIME_SIGNIFICANT_DECAY_THRESHOLD = 0.02

# ISU_ILCC certified outside-support boundaries (per P3_PROTOCOL_CORRECTION.md)
ISU_SPARSE_SUPPORT_MAX = 3187
ISU_DENSE_SUPPORT_MAX = 3197

WINDOWS_ORDER: Tuple[str, ...] = ("full", "near", "mid", "far800", "far1000", "tail")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha(path)


def model_state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, val in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        arr = val.detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def git_head_and_branch() -> Tuple[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    return head, branch


def write_json_atomic(path: Path, obj: Any) -> str:
    write(path, obj)
    return sha(path)


def write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha(path)


def atomic_torch_save(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return sha(path)


def atomic_npz_save(path: Path, **arrays: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return sha(path)


def load_fold_data(fold: str, role: str, *, allow_target: bool = False) -> Dict[str, np.ndarray]:
    if fold not in FOLDS:
        raise ValueError(f"Unsupported fold {fold!r}; only {FOLDS} allowed in SR-PSM V2")
    if role == "test":
        if not allow_target:
            raise PermissionError(f"TARGET ACCESS DENIED: role='test' blocked for {fold} before seal gate.")
    elif role not in ("train", "val"):
        raise ValueError(f"Unknown role {role!r}")
    path = DATA_DIR / fold / f"{role}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing fold data pack: {path}")
    with np.load(path, allow_pickle=True) as zf:
        return {k: zf[k] for k in zf.files}


def load_fold_static_cache(fold: str, role: str, *, allow_target: bool = False) -> Dict[str, np.ndarray]:
    if fold not in FOLDS:
        raise ValueError(f"Unsupported fold {fold!r}; only {FOLDS} allowed in SR-PSM V2")
    suffix_map = {"train": "train_masked", "val": "val_clean", "test": "test_clean"}
    if role == "test":
        if not allow_target:
            raise PermissionError(f"TARGET ACCESS DENIED: static cache for {fold}/test blocked before seal gate.")
    elif role not in ("train", "val"):
        raise ValueError(f"Unknown role {role!r}")
    path = STATIC_CACHE_DIR / f"{fold}_{suffix_map[role]}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing fold static cache: {path}")
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def scheduled_units(*, include_c0: bool = True) -> List[Dict[str, Any]]:
    arms = ARMS if include_c0 else NEW_ARMS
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
                        "reused_from_p1b1": arm == "V2-C0",
                        "p1b1_unit_name": f"{fold}__Route-10__{seed}" if arm == "V2-C0" else None,
                    }
                )
    return units


def encode_to_native_soh(enc: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return NATIVE_SOH_OFFSET + NATIVE_SOH_SCALE * enc


def native_to_encoded_soh(nat: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return (nat - NATIVE_SOH_OFFSET) / NATIVE_SOH_SCALE


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
