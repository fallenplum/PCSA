"""Shared constants, locked configuration, strict JSON/CSV IO, and guarded data loaders for PSC-Mamba2 V4."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha

SPEC_VERSION = "psc_mamba2_v4_decisive_validation_v1"

REPORTS_DIR = ROOT / "reports"
RESEARCH_DIR = ROOT / "research" / "psc_mamba2_v4"
CACHE_DIR = ROOT / ".cache" / "psc_mamba2_v4"
FITS_DIR = CACHE_DIR / "fits"
PRED_DIR = CACHE_DIR / "predictions"
OBS_CACHE_DIR = CACHE_DIR / "observations"
PREFLIGHT_CACHE_DIR = CACHE_DIR / "preflight"
DATA_DIR = ROOT / ".cache" / "eo_ddssm_final_validation" / "p3_data"

LOCK_PATH = RESEARCH_DIR / "EXECUTION_LOCK.json"
SEAL_PATH = RESEARCH_DIR / "SOURCE_SELECTIONS_SEALED.json"
TARGET_GATE_PATH = RESEARCH_DIR / "TARGET_ACCESS_GATE.json"

FOLDS: Tuple[str, ...] = ("ISU_ILCC", "MATR")
SEEDS: Tuple[int, ...] = (2024, 1234)
ARMS: Tuple[str, ...] = ("M0", "M1-G", "M2-Const", "M2-Learned", "M2-Physics")
M2_ARMS: Tuple[str, ...] = ("M2-Const", "M2-Learned", "M2-Physics")
HALF_LIVES: Tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
FAST_HEADS: Tuple[int, ...] = (0, 1, 2, 3)
SLOW_HEADS: Tuple[int, ...] = (4, 5, 6, 7)

OBS_DIM = 16
OBS_CHANNELS: Tuple[str, ...] = (
    "ell_chg_masked",
    "ell_dis_masked",
    "ell_bal_masked",
    "R_tilde_chg",
    "R_tilde_dis",
    "D_tilde_chg",
    "D_tilde_dis",
    "m_rec",
    "m_chg",
    "m_dis",
    "m_I_chg",
    "m_I_dis",
    "m_V_chg",
    "m_V_dis",
    "m_qref_valid",
    "fallback_flag",
)

# Locked training contract matching Vanilla-Mamba2-Flow / SPEC.json
CUTOFFS: Tuple[int, ...] = (40, 60, 80, 100)
AUX_CUTOFFS: Tuple[int, ...] = (40, 60, 80)
AUX_WEIGHT = 0.25
EFFECTIVE_BATCH = 32
MICROBATCH = 8
MAX_UPDATES = 4000
VALIDATE_EVERY = 100
EARLY_STOP_MIN_STEP = 1500
EARLY_STOP_PATIENCE = 10
SOURCE_TIE_TOL = 1e-12
GRAD_CLIP = 1.0
LR = 3e-4
WEIGHT_DECAY = 0.01
BETAS: Tuple[float, float] = (0.9, 0.999)
ADAM_EPS = 1e-8
SHUFFLE_TAG = 20261030

NATIVE_SOH_OFFSET = 0.8
NATIVE_SOH_SCALE = 0.2
ISU_SPARSE_SUPPORT_MAX = 3187
ISU_DENSE_SUPPORT_MAX = 3197

EXPECTED_SCORER_SHA256 = "1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc"
WINDOWS_ORDER: Tuple[str, ...] = ("full", "near", "mid", "far800", "far1000", "tail")
REGIME_MIN_VALID_COVERAGE = 0.50
REGIME_SIGNIFICANT_DECAY_THRESHOLD = 0.02


def configure_fp32_determinism(device: torch.device | str | None = None) -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device is not None and torch.cuda.is_available():
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is not None:
            torch.cuda.set_device(dev)


def sanitize_json(obj: Any) -> Any:
    """Recursively sanitize numpy scalars/arrays and convert NaN/Inf floats to None for strict RFC-8259 JSON."""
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
    return sha(path)


def write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    """Write CSV atomically with UTF-8 encoding and normalized formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            clean_row = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, (np.floating, float)) and (math.isnan(float(v)) or math.isinf(float(v))):
                    clean_row[k] = ""
                elif isinstance(v, (np.integer, np.bool_)):
                    clean_row[k] = v.item()
                else:
                    clean_row[k] = v
            w.writerow(clean_row)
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


def load_fold_pack(
    fold: str,
    role: str,
    *,
    allow_target: bool = False,
    require_seal: bool = True,
) -> Dict[str, np.ndarray]:
    """Load source or gated target pack; hard-blocks test access without explicit seal & permission."""
    if fold not in FOLDS:
        raise ValueError(f"Unsupported fold {fold!r}; expected {FOLDS}")
    if role == "test":
        if not allow_target:
            raise PermissionError(f"TARGET_ACCESS_DENIED: {fold}/test blocked when allow_target=False.")
        if require_seal and not SEAL_PATH.is_file():
            raise PermissionError(f"TARGET_ACCESS_DENIED: missing source seal at {SEAL_PATH}.")
    elif role not in ("train", "val"):
        raise ValueError(f"Invalid role {role!r}")
    path = DATA_DIR / fold / f"{role}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing data pack: {path}")
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def encode_to_native_soh(enc: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return NATIVE_SOH_OFFSET + NATIVE_SOH_SCALE * enc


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


def scheduled_units() -> List[Dict[str, Any]]:
    units: List[Dict[str, Any]] = []
    for arm in ARMS:
        for fold in FOLDS:
            for seed in SEEDS:
                units.append(
                    {
                        "name": f"{fold}__{arm}__{seed}",
                        "fold": fold,
                        "arm": arm,
                        "seed": int(seed),
                    }
                )
    return units


def get_device() -> torch.device:
    return torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
