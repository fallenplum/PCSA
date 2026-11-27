"""Shared constants, immutable P1 (D, V) arm definitions, role guards, and lock/provenance helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from scripts.voltage_state_mamba import source_data

SPEC_VERSION = "eo_ddssm_p1a_p2a_rev2"
RESEARCH_DIR = ROOT / "research" / "eo_ddssm_p1a_p2a"
CACHE_DIR = ROOT / ".cache" / "eo_ddssm_p1a_p2a"
P1_FITS_DIR = CACHE_DIR / "p1_fits"
P1_PRED_DIR = CACHE_DIR / "p1_predictions"
P2_CACHE_DIR = CACHE_DIR / "p2_source_only"

R4_RESEARCH_DIR = ROOT / "research" / "eo_ddssm_v1_repair"
P0_RESEARCH_DIR = ROOT / "research" / "eo_ddssm_p0_baseline_audit"

FOLDS: Tuple[str, ...] = ("ISU_ILCC", "MATR")
SEEDS: Tuple[int, ...] = (2024, 1234)
MLP_SEEDS: Tuple[int, ...] = (2024, 1234)

P1_ARMS: Tuple[Dict[str, Any], ...] = (
    {
        "arm": "M10-Control",
        "D": 1,
        "V": 1,
        "zero_feedback_channels": False,
        "use_voltage_loss": True,
        "base_r3_arm": "M10",
        "reuse_eligible_from_r4": True,
        "description": "Original R4 M10 full implementation (D=1, V=1).",
    },
    {
        "arm": "M10-NoFeedbackReadout",
        "D": 0,
        "V": 1,
        "zero_feedback_channels": True,
        "use_voltage_loss": True,
        "base_r3_arm": "M10",
        "reuse_eligible_from_r4": False,
        "description": "Feedback readout zeroed in SOH path (delta_z_read[5], innovation_dynamic/sV[1], log1p(E_total)[10]); closed-loop V_prior and 0.1*L_V preserved (D=0, V=1).",
    },
    {
        "arm": "M10-NoVoltageLoss",
        "D": 1,
        "V": 0,
        "zero_feedback_channels": False,
        "use_voltage_loss": False,
        "base_r3_arm": "M10",
        "reuse_eligible_from_r4": False,
        "description": "Full closed-loop feedback readout retained; weighted L_V strictly zero / excluded from backward (D=1, V=0).",
    },
    {
        "arm": "M10-DoubleOff",
        "D": 0,
        "V": 0,
        "zero_feedback_channels": True,
        "use_voltage_loss": False,
        "base_r3_arm": "M10",
        "reuse_eligible_from_r4": False,
        "description": "Joint ablation: feedback readout zeroed and L_V excluded from backward; z_open and shared fields preserved (D=0, V=0).",
    },
)
P1_ARM_BY_NAME: Dict[str, Dict[str, Any]] = {a["arm"]: a for a in P1_ARMS}
P1_ARM_NAMES: Tuple[str, ...] = tuple(a["arm"] for a in P1_ARMS)
P1_NEW_ARM_NAMES: Tuple[str, ...] = ("M10-NoFeedbackReadout", "M10-NoVoltageLoss", "M10-DoubleOff")

R4_BASE_COMMIT = "588552d7546384c6edc05df6ec38b87cc15bd9b8"
P0_BASE_COMMIT = "ce464090950406da22fc5d7ef0cec59c0b463d1e"
P2_PRACTICAL_MAE_THRESHOLD = 0.002
P2_RIDGE_ALPHA = 0.01
P2_MLP_HIDDEN = 32
P2_MLP_UPDATES = 300
P2_MLP_LR = 3e-4
P2_MLP_WD = 0.01
P2_BOOTSTRAP_RESAMPLES = 2000
P2_BOOTSTRAP_SEED = 20261128


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_strings(values: Sequence[str]) -> str:
    return sha256_bytes("\n".join(str(v) for v in values).encode("utf-8"))


def model_state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, val in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        arr = val.detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> str:
    write(path, obj)
    return sha(path)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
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


def atomic_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return sha(dst)


def scheduled_p1_units(*, include_control: bool = True) -> List[Dict[str, Any]]:
    arms = P1_ARM_NAMES if include_control else P1_NEW_ARM_NAMES
    units: List[Dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in arms:
                spec = P1_ARM_BY_NAME[arm]
                units.append(
                    {
                        "name": f"{fold}__{arm}__{seed}",
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm,
                        "D": int(spec["D"]),
                        "V": int(spec["V"]),
                        "zero_feedback_channels": bool(spec["zero_feedback_channels"]),
                        "use_voltage_loss": bool(spec["use_voltage_loss"]),
                        "reuse_from_r4": bool(spec["reuse_eligible_from_r4"]),
                    }
                )
    return units


def verify_source_only_role(role: str, *, caller: str = "P1/P2") -> None:
    if role not in ("train", "val"):
        raise PermissionError(f"{caller} strictly forbids role {role!r}; only 'train' and 'val' are allowed.")


def load_authenticated_source_role(
    fold: str,
    role: str,
    r4_lock: Mapping[str, Any],
    *,
    source_archive_root: Path | None = None,
    include_physical: bool = False,
) -> Dict[str, np.ndarray]:
    """Load source train/val role and verify archive/query/point-mask hashes against R4 lock."""
    verify_source_only_role(role, caller="load_authenticated_source_role")
    key = f"{fold}__{role}"
    expected = r4_lock["source_role_identities"][key]

    if source_archive_root is None:
        pack = source_data.load_role(fold, role, include_physical=include_physical)
        ident = pack["identity"]
    else:
        arch_path = Path(source_archive_root) / fold / f"{role}.npz"
        rec_path = Path(source_archive_root) / fold / f"{role}.json"
        if not arch_path.is_file():
            raise FileNotFoundError(f"Missing source archive: {arch_path}")
        if sha(arch_path) != expected["archive_sha256"]:
            raise ValueError(f"Source archive SHA mismatch for {key}")
        if rec_path.is_file() and sha(rec_path) != expected["receipt_sha256"]:
            raise ValueError(f"Source receipt SHA mismatch for {key}")
        with np.load(arch_path, allow_pickle=False) as z:
            raw_pack = {k: z[k] for k in z.files}
        # Replicate source_data.load_role aux anchor and query extraction
        target_enc = np.asarray(raw_pack["target_encoded"], dtype=np.float32)
        cap_state = np.asarray(raw_pack["capacity_state"], dtype=np.uint8)
        loss_mask = np.asarray(raw_pack["loss_mask"], dtype=bool)
        q_rec = np.asarray(raw_pack["query_records"], dtype=np.int64)
        q_idx = q_rec - 1
        cutoffs = (40, 60, 80, 100)
        a_targets = np.stack([target_enc[:, c - 1] for c in cutoffs], axis=1).astype(np.float32)
        a_mask = np.stack([(cap_state[:, c - 1] == 1) & np.isfinite(target_enc[:, c - 1]) for c in cutoffs], axis=1)
        pack = dict(raw_pack)
        pack["query_targets"] = target_enc[:, q_idx].astype(np.float32)
        pack["query_loss_mask"] = loss_mask[:, q_idx] & np.isfinite(pack["query_targets"])
        pack["anchor_targets"] = a_targets
        pack["anchor_mask"] = a_mask
        ident = {
            "archive_sha256": sha(arch_path),
            "receipt_sha256": sha(rec_path) if rec_path.is_file() else expected["receipt_sha256"],
            "cells": int(len(raw_pack["ids"])),
            "ordered_id_sha256": sha256_strings(raw_pack["ids"].tolist()),
            "scaler_sha256": str(raw_pack["scaler_sha256"].item()),
        }

    if ident["archive_sha256"] != expected["archive_sha256"]:
        raise ValueError(f"Archive SHA mismatch for {key}")
    if ident["cells"] != expected["cells"]:
        raise ValueError(f"Cell count mismatch for {key}")
    if ident["scaler_sha256"] != expected["scaler_sha256"]:
        raise ValueError(f"Scaler SHA mismatch for {key}")
    return pack


def resolve_r1_static_cache_path(
    fold: str,
    role: str,
    view: str,
    r4_lock: Mapping[str, Any],
    *,
    static_cache_root: Path | None = None,
) -> Path:
    key = f"{fold}__{role}__{view}"
    entry = r4_lock["static_caches"][key]
    if static_cache_root is not None:
        p = Path(static_cache_root) / Path(entry["relative_cache_path"]).name
    else:
        p = ROOT / entry["relative_cache_path"]
        if not p.is_file():
            # Read-only fallback to sibling R4 worktree static cache when running inside a fresh git worktree
            alt = ROOT.parent / "_eo_ddssm_v1_repair" / entry["relative_cache_path"]
            if alt.is_file():
                p = alt
    if not p.is_file():
        raise FileNotFoundError(f"Missing R1 static cache {key}: {p}")
    actual = sha(p)
    if actual != entry["cache_sha256"]:
        raise ValueError(f"R1 static cache SHA mismatch for {key}: {actual} != {entry['cache_sha256']}")
    return p


def resolve_r4_m10_dir(fold: str, seed: int, *, r4_cache_root: Path | None = None) -> Tuple[Path, Path]:
    """Return (fit_dir, target_pred_npz) for certified R4 M10 control unit."""
    base = Path(r4_cache_root) if r4_cache_root is not None else (ROOT.parent / "_eo_ddssm_v1_repair" / ".cache" / "eo_ddssm_v1_repair" / "r4")
    uname = f"{fold}__M10__{seed}"
    return base / "fits" / uname, base / "predictions" / f"{uname}.npz"


class P1AblationModel(torch.nn.Module):
    """Immutable (D, V) wrapper around frozen R3 EODDSSMModel('M10', calibration, seed)."""

    def __init__(self, arm_name: str, calibration: Mapping[str, Any], *, seed: int = 2024) -> None:
        super().__init__()
        if arm_name not in P1_ARM_BY_NAME:
            raise ValueError(f"Unknown P1 arm {arm_name!r}")
        spec = P1_ARM_BY_NAME[arm_name]
        self.p1_arm = str(arm_name)
        self.D = int(spec["D"])
        self.V = int(spec["V"])
        self.zero_feedback_channels = bool(spec["zero_feedback_channels"])
        self.use_voltage_loss = bool(spec["use_voltage_loss"])
        self.seed = int(seed)
        self.core = m_r3.EODDSSMModel("M10", calibration, seed=self.seed)

    @property
    def arm(self) -> str:
        return self.core.arm

    def encode_records(self, forward_inputs: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        return self.core.encode_records(forward_inputs, zero_feedback_channels=self.zero_feedback_channels)

    def forecast_from_tokens(self, tokens: torch.Tensor, record_valid: torch.Tensor, cutoff: int) -> Dict[str, Any]:
        return self.core.forecast_from_tokens(tokens, record_valid, cutoff=cutoff)

    def forward(self, forward_inputs: Mapping[str, torch.Tensor], cutoff: int | None = None) -> Dict[str, Any]:
        return self.core(forward_inputs, cutoff=cutoff, zero_feedback_channels=self.zero_feedback_channels)

    def reset_call_counters(self) -> None:
        self.core.reset_call_counters()

    def get_call_counters(self) -> Dict[str, int]:
        return self.core.get_call_counters()

    def parameter_breakdown(self) -> Dict[str, Any]:
        bd = self.core.parameter_breakdown()
        bd["p1_arm"] = self.p1_arm
        bd["D"] = self.D
        bd["V"] = self.V
        return bd


def compute_p1_microbatch_losses(
    main_out: Mapping[str, torch.Tensor],
    aux_out: Mapping[str, torch.Tensor],
    v_prior: torch.Tensor,
    targets_mb: Mapping[str, torch.Tensor],
    denoms: Mapping[str, int],
    *,
    use_voltage_loss: bool,
) -> Dict[str, torch.Tensor]:
    """Compute exact P1 microbatch loss terms; when V=0, weighted L_V is strictly excluded from backward."""
    l_q100 = t_r3._masked_sq_sum_diff(main_out["queries"], targets_mb["q_target"], targets_mb["q_mask"], denoms["q_den"])
    l_a100 = t_r3._masked_sq_sum_diff(main_out["anchor"], targets_mb["a100_target"], targets_mb["a100_mask"], denoms["a_den100"])
    l_qk = t_r3._masked_sq_sum_diff(aux_out["queries"], targets_mb["q_target"], targets_mb["q_mask"], denoms["q_den"])
    l_ak = t_r3._masked_sq_sum_diff(aux_out["anchor"], targets_mb["aK_target"], targets_mb["aK_mask"], denoms["a_denK"])
    l_soh = l_q100 + l_a100 + t_r3.AUX_WEIGHT * (l_qk + l_ak)

    if use_voltage_loss:
        l_v = t_r3._masked_sq_sum_diff(
            v_prior, targets_mb["v_target"], targets_mb["v_mask"], denoms["v_den"], scale=t_r3.VOLTAGE_SCALE
        )
        l_aux_v = t_r3.VOLTAGE_WEIGHT * l_v
        l_total = l_soh + l_aux_v
    else:
        with torch.no_grad():
            l_v = t_r3._masked_sq_sum_diff(
                v_prior.detach(), targets_mb["v_target"], targets_mb["v_mask"], denoms["v_den"], scale=t_r3.VOLTAGE_SCALE
            )
        l_aux_v = torch.zeros((), device=l_soh.device, dtype=l_soh.dtype)
        l_total = l_soh

    for name, val in (("L_Q100", l_q100), ("L_A100", l_a100), ("L_QK", l_qk), ("L_AK", l_ak), ("L_V", l_v), ("L_total", l_total)):
        if not torch.isfinite(val):
            raise FloatingPointError(f"Nonfinite loss term {name}: {val.item()}")

    return {
        "L_Q100": l_q100,
        "L_A100": l_a100,
        "L_QK": l_qk,
        "L_AK": l_ak,
        "L_SOH": l_soh,
        "L_V_unweighted": l_v,
        "L_aux_V": l_aux_v,
        "L_total": l_total,
    }


def git_head_and_branch() -> Tuple[str, str]:
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    return head, branch
