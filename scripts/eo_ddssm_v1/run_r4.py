"""EO-DDSSM V1 R4 formal LODO runner: preflight lock, atomic-resume source training, seal, and target inference."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, array_sha, read, sha, write
from scripts.voltage_state_mamba import source_data
from . import geometry as geom_mod
from . import model_r3 as m_r3
from . import observer_r2 as obs_r2
from . import r1_pipeline as r1_mod
from . import run as legacy_run_mod
from . import training_r3 as t_r3

R4_SPEC_VERSION = "eo_ddssm_v1_r4_rev2"
RESEARCH_DIR = ROOT / "research" / r1_mod.REPAIR_TAG
RESULTS_DIR = ROOT / "results" / r1_mod.REPAIR_TAG / "r4"
PRIVATE_DIR = ROOT / ".cache" / r1_mod.REPAIR_TAG / "r4"
FITS_DIR = PRIVATE_DIR / "fits"
TARGET_CACHE_DIR = PRIVATE_DIR / "target_cache"
PREDICTIONS_DIR = PRIVATE_DIR / "predictions"
LOCK_PATH = RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json"
SEAL_PATH = PRIVATE_DIR / "SOURCE_SELECTIONS_SEALED.json"

EXPECTED_ANCESTORS: Tuple[Tuple[str, str], ...] = (
    ("historical_9796", "9796f7ebe6a6d315e845884c0b7b5257a6fee36f"),
    ("prototype_ace9", "ace9a9c347e97582a80e6ca711d655251bff2579"),
    ("r1_rev3", "b64690b4f06121dd66861060cddd336db4287341"),
    ("r2_rev3", "cbf839f172a8313332ba41e96f8fa337044be46d"),
    ("r3_rev2", "451beed0e9bd606bfa332e1db31c7090ab7e46fc"),
)
EXPECTED_R3_FIXED_SHA256: Dict[str, str] = {
    "scripts/eo_ddssm_v1/observer_r2.py": "201287155c18856b8ca4aa33391f0bdf49ce31f8f20ba757f6bdf090a3faeb16",
    "scripts/eo_ddssm_v1/model_r3.py": "58abe3c96bf11306b5f86c70ed1afa7012afeb040616d852111cf52be0046edd",
    "scripts/eo_ddssm_v1/training_r3.py": "3a008eb9e4d41f9484351a823977e6b427ec4caae2c4e4a3dcab4d832a0718f9",
}
EXPECTED_SCORER_COMMON_SHA256_REL = "scripts/signal_only_4lodo_epo/common.py"


def _atomic_torch_save(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return sha(path)


def _atomic_npz_save(path: Path, **arrays: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)
    return sha(path)


def _atomic_copy_file(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return sha(dst)


def verify_r1_r2_r3_lineage() -> Dict[str, Any]:
    """Verify full R1/R2/R3 git lineage, receipts, fixed SHAs, and blocked legacy run.py."""
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    ancestors: Dict[str, Any] = {}
    for label, commit in EXPECTED_ANCESTORS:
        ok = (
            subprocess.run(
                ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, head],
                check=False,
            ).returncode
            == 0
        )
        if not ok:
            raise RuntimeError(f"Expected ancestor commit {label}={commit} is not an ancestor of {head}")
        ancestors[label] = {"commit": commit, "is_ancestor": True}

    # Verify legacy run.py remains explicitly BLOCKED.
    legacy_blocked = False
    try:
        legacy_run_mod.main()
    except RuntimeError as exc:
        legacy_blocked = "BLOCKED" in str(exc)
    if not legacy_blocked:
        raise RuntimeError("Legacy scripts/eo_ddssm_v1/run.py must remain BLOCKED")
    if t_r3.FORMAL_TRAINING_ALLOWED:
        raise RuntimeError("training_r3.FORMAL_TRAINING_ALLOWED must remain False")

    r1_acc = read(RESEARCH_DIR / "R1_ACCEPTANCE.json")
    r1_man = read(RESEARCH_DIR / "R1_CACHE_MANIFEST.json")
    r1_cal = read(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json")
    r2_acc = read(RESEARCH_DIR / "R2_ACCEPTANCE.json")
    r3_acc = read(RESEARCH_DIR / "R3_ACCEPTANCE.json")

    for tag, doc in (("R1", r1_acc), ("R2", r2_acc), ("R3", r3_acc)):
        if doc.get("status") != "PASS":
            raise RuntimeError(f"{tag} acceptance status is not PASS: {doc.get('status')}")
        if doc.get("target_reads", 0) != 0:
            raise RuntimeError(f"{tag} acceptance has nonzero target_reads")
    if (
        r3_acc.get("formal_training_units") != 0
        or r3_acc.get("engineering_updates_succeeded") != 8
        or r3_acc.get("ephemeral_weights_retained") is not False
        or r3_acc.get("R4") != "NOT_RUN"
    ):
        raise RuntimeError("R3 acceptance boundary fields mismatch")

    code_hashes: Dict[str, str] = {}
    for rel, expected in {
        **r1_acc["code_sha256"],
        **r2_acc["r2_code_sha256"],
        **r3_acc["r3_code_sha256"],
        **EXPECTED_R3_FIXED_SHA256,
    }.items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Certified code sha256 mismatch for {rel}: {actual} != {expected}")
        code_hashes[rel] = actual

    for rel in ("scripts/eo_ddssm_v1/run_r4.py", "scripts/eo_ddssm_v1/evaluate_r4.py"):
        if (ROOT / rel).is_file():
            code_hashes[rel] = sha(ROOT / rel)

    dep_hashes: Dict[str, str] = {}
    for rel, expected in r1_acc["identity_audit"]["dependencies_sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Dependency sha256 mismatch for {rel}: {actual} != {expected}")
        dep_hashes[rel] = actual

    scorer = t_r3.load_certified_scorer()
    scorer_sha = sha(Path(scorer.__file__))
    common_sha = sha(ROOT / EXPECTED_SCORER_COMMON_SHA256_REL)
    dep_hashes[r1_acc["identity_audit"]["scorer_relative_ref"]] = scorer_sha
    dep_hashes[EXPECTED_SCORER_COMMON_SHA256_REL] = common_sha

    receipt_hashes: Dict[str, str] = {}
    for fname in (
        "R1_ACCEPTANCE.json",
        "R1_CACHE_MANIFEST.json",
        "R1_CACHE_SCHEMA.json",
        "R1_SOURCE_CALIBRATION.json",
        "R1_REFERENCE_REPLAY.json",
        "R2_ACCEPTANCE.json",
        "R2_MODEL_SPEC.json",
        "R2_REFERENCE_REPLAY.json",
        "R2_RUNTIME_PROFILE.json",
        "R3_ACCEPTANCE.json",
        "R3_MODEL_SPEC.json",
        "R3_TRAINING_CONTRACT.json",
        "R3_RUNTIME_PROFILE.json",
        "R3_GRADIENT_AUDIT.csv",
        "R3_SUPERVISION_COVERAGE.csv",
        "R3_SUPERVISION_BLOCKS.csv",
        "R3_REPORT_ZH.md",
    ):
        receipt_hashes[fname] = sha(RESEARCH_DIR / fname)

    for fname, digest in r1_acc["artifact_sha256"].items():
        if receipt_hashes[fname] != digest:
            raise ValueError(f"R1 artifact sha256 mismatch: {fname}")
    for fname, digest in r2_acc["artifact_sha256"].items():
        if receipt_hashes[fname] != digest:
            raise ValueError(f"R2 artifact sha256 mismatch: {fname}")
    for fname, digest in r3_acc["artifact_sha256"].items():
        if receipt_hashes[fname] != digest:
            raise ValueError(f"R3 artifact sha256 mismatch: {fname}")

    static_cache_hashes: Dict[str, Any] = {}
    for key, entry in r1_man["caches"].items():
        cpath = ROOT / entry["relative_cache_path"]
        actual = sha(cpath)
        if actual != entry["cache_sha256"]:
            raise ValueError(f"Static cache sha256 mismatch for {key}: {actual} != {entry['cache_sha256']}")
        static_cache_hashes[key] = {
            "relative_cache_path": entry["relative_cache_path"],
            "cache_sha256": actual,
            "source_role_archive_sha256": entry["source_role_archive_sha256"],
            "point_mask_sha256": entry["point_mask_sha256"],
            "cells": int(entry["cells"]),
        }

    source_role_identities: Dict[str, Any] = {}
    for fold in t_r3.FOLDS:
        for role in ("train", "val"):
            t_r3.verify_source_role_only(role)
            pack = source_data.load_role(fold, role, include_physical=False)
            ident = pack["identity"]
            man_entry = r1_man["caches"][f"{fold}__{role}__masked"]
            if ident["archive_sha256"] != man_entry["source_role_archive_sha256"]:
                raise ValueError(f"Source archive sha256 mismatch for {fold}/{role}")
            if ident["point_mask_sha256"] != man_entry["point_mask_sha256"]:
                raise ValueError(f"Point mask sha256 mismatch for {fold}/{role}")
            source_role_identities[f"{fold}__{role}"] = ident

    return {
        "branch": branch,
        "head_commit": head,
        "ancestors": ancestors,
        "legacy_run_blocked": True,
        "code_sha256": code_hashes,
        "dependencies_sha256": dep_hashes,
        "receipt_sha256": receipt_hashes,
        "static_caches": static_cache_hashes,
        "source_role_identities": source_role_identities,
        "calibration_folds": r1_cal["folds"],
    }


def build_execution_lock_payload(lineage: Mapping[str, Any]) -> Dict[str, Any]:
    """Construct immutable R4_SOURCE_EXECUTION_LOCK.json schema."""
    return {
        "spec_version": R4_SPEC_VERSION,
        "branch": lineage["branch"],
        "head_commit": lineage["head_commit"],
        "ancestors": lineage["ancestors"],
        "legacy_run_blocked": True,
        "units": t_r3.scheduled_units(),
        "folds": list(t_r3.FOLDS),
        "seeds": list(t_r3.SEEDS),
        "arms": list(t_r3.ARMS),
        "effective_batch": t_r3.EFFECTIVE_BATCH,
        "microbatch": t_r3.MICROBATCH,
        "max_steps": t_r3.MAX_STEPS,
        "validate_every": t_r3.VALIDATE_EVERY,
        "early_stopping": {
            "patience_start_update": t_r3.EARLY_STOP_START,
            "min_stop_update": t_r3.EARLY_STOP_MIN_STEP,
            "patience": t_r3.EARLY_STOP_PATIENCE,
            "rule": "update 1500 participates in best and initializes no_improve_count=0; increments only for non-improving validations with update > 1500; stop when update >= 2500 and no_improve_count >= 10 or at max_steps=4000",
        },
        "selection": {
            "view": "clean_K100",
            "metric": "full.point_MAPE",
            "tie_tol": t_r3.SOURCE_TIE_TOL,
            "exclude_update_0": True,
        },
        "optimizer": {"name": "AdamW", **t_r3.ADAMW_KWARGS},
        "grad_clip_norm": t_r3.GRAD_CLIP,
        "error_if_nonfinite": True,
        "precision": {"dtype": "float32", "tf32_enabled": False},
        "fair_seed_salt": t_r3.FAIR_SEED_SALT,
        "aux_cutoffs": list(t_r3.AUX_CUTOFFS),
        "query_records": m_r3.QUERY_RECORDS_NP.tolist(),
        "aux_weight": t_r3.AUX_WEIGHT,
        "voltage_weight": t_r3.VOLTAGE_WEIGHT,
        "voltage_scale": t_r3.VOLTAGE_SCALE,
        "postfit_diagnostic_contract": {
            "version": R4_SPEC_VERSION,
            "physical_arms": list(m_r3.PHYSICAL_ARMS),
            "source_views": ["source_val_clean", "source_val_masked"],
            "target_view": "target_clean",
            "zeroed_channels": ["delta_z_read[5]", "innovation_dynamic/sV[1]", "log1p(E_total)[10]"],
            "zero_updates": True,
        },
        "code_sha256": lineage["code_sha256"],
        "dependencies_sha256": lineage["dependencies_sha256"],
        "receipt_sha256": lineage["receipt_sha256"],
        "static_caches": lineage["static_caches"],
        "source_role_identities": lineage["source_role_identities"],
    }


def verify_lock_integrity(lock: Mapping[str, Any], *, require_all_caches: bool = True) -> None:
    """Verify code, dependency, calibration, receipt, and required static cache hashes against LOCK."""
    if lock.get("spec_version") != R4_SPEC_VERSION:
        raise ValueError(f"Lock spec_version mismatch: {lock.get('spec_version')}")
    if lock.get("units") != t_r3.scheduled_units():
        raise ValueError("Lock units mismatch scheduled_units()")
    if not lock.get("legacy_run_blocked"):
        raise ValueError("Lock requires legacy_run_blocked=True")

    for rel, expected in lock["code_sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Locked code sha256 changed for {rel}: {actual} != {expected}")
    for rel, expected in lock["dependencies_sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Locked dependency sha256 changed for {rel}: {actual} != {expected}")
    for fname, expected in lock["receipt_sha256"].items():
        actual = sha(RESEARCH_DIR / fname)
        if actual != expected:
            raise ValueError(f"Locked receipt sha256 changed for {fname}: {actual} != {expected}")

    needed_views = set(lock["static_caches"].keys()) if require_all_caches else {
        f"{f}__{r}__{v}"
        for f in t_r3.FOLDS
        for r, v in (("train", "masked"), ("val", "clean"), ("val", "masked"))
    }
    for key in sorted(needed_views):
        entry = lock["static_caches"][key]
        cpath = ROOT / entry["relative_cache_path"]
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing locked static cache: {cpath}")
        actual = sha(cpath)
        if actual != entry["cache_sha256"]:
            raise ValueError(f"Locked static cache sha256 changed for {key}: {actual} != {entry['cache_sha256']}")


def load_authenticated_source_role(
    fold: str,
    role: str,
    lock: Mapping[str, Any],
    *,
    source_archive_root: Path | None = None,
) -> Dict[str, Any]:
    """Load train/val role labels and strictly verify identity against R4_SOURCE_EXECUTION_LOCK.json."""
    t_r3.verify_source_role_only(role)
    if fold not in t_r3.FOLDS:
        raise ValueError(f"Unknown fold {fold!r}")
    expected_ident = lock["source_role_identities"][f"{fold}__{role}"]

    if source_archive_root is None:
        pack = source_data.load_role(fold, role, include_physical=False)
        ident = pack["identity"]
        for k, v in expected_ident.items():
            if ident.get(k) != v:
                raise ValueError(f"Source role identity mismatch for {fold}/{role}/{k}: {ident.get(k)} != {v}")
        return pack

    archive_path = Path(source_archive_root) / fold / f"{role}.npz"
    receipt_path = archive_path.with_suffix(".json")
    if not archive_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError(f"Missing source archive or receipt on worker: {archive_path}")

    archive_digest = sha(archive_path)
    receipt_digest = sha(receipt_path)
    receipt = read(receipt_path)
    if archive_digest != expected_ident["archive_sha256"] or receipt_digest != expected_ident["receipt_sha256"]:
        raise ValueError(f"Worker source archive/receipt SHA mismatch for {fold}/{role}")
    if (
        receipt.get("status") != "AUTHENTICATED_ROLE_READY"
        or int(receipt.get("cells", -1)) != int(expected_ident["cells"])
        or receipt.get("ordered_ID_sha256") != expected_ident["ordered_id_sha256"]
        or receipt.get("archive_sha256") != archive_digest
    ):
        raise ValueError(f"Worker source receipt metadata mismatch for {fold}/{role}")

    with np.load(archive_path, allow_pickle=False) as stored:
        pack = {name: stored[name] for name in source_data.ROLE_FIELDS}

    raw, point_mask = pack["raw"], pack["point_mask"]
    n_cells = int(expected_ident["cells"])
    if (
        len(pack["ids"]) != n_cells
        or str(pack["scaler_sha256"]) != expected_ident["scaler_sha256"]
        or not np.array_equal(pack["query_records"], m_r3.QUERY_RECORDS_NP)
        or raw.shape != (n_cells, 100, 2, 150, 3)
        or point_mask.shape != raw.shape[:-1]
        or not np.isfinite(raw).all()
    ):
        raise ValueError(f"Worker source archive geometry mismatch for {fold}/{role}")

    source_data._verify_label_support(pack)

    if array_sha(point_mask) != expected_ident["point_mask_sha256"]:
        raise ValueError(f"point_mask_sha256 mismatch for {fold}/{role}")
    if array_sha(pack["loss_mask"]) != expected_ident["loss_mask_sha256"]:
        raise ValueError(f"loss_mask_sha256 mismatch for {fold}/{role}")
    if array_sha(pack["score_mask"]) != expected_ident["score_mask_sha256"]:
        raise ValueError(f"score_mask_sha256 mismatch for {fold}/{role}")
    if array_sha(pack["query_records"]) != expected_ident["query_sha256"]:
        raise ValueError(f"query_sha256 mismatch for {fold}/{role}")
    pack["identity"] = dict(expected_ident)
    return pack


def compute_patience_state(
    *,
    update: int,
    mape: float,
    best_score: float,
    best_update: int,
    no_improve_count: int,
    tie_tol: float = t_r3.SOURCE_TIE_TOL,
    patience_start: int = t_r3.EARLY_STOP_START,
    min_stop_update: int = t_r3.EARLY_STOP_MIN_STEP,
    patience: int = t_r3.EARLY_STOP_PATIENCE,
) -> Tuple[bool, float, int, int, bool]:
    """Apply locked 1500-boundary patience + best selection rule deterministically."""
    improved = bool(mape < best_score - tie_tol)
    if improved:
        best_score = float(mape)
        best_update = int(update)
        no_improve_count = 0
    elif update > patience_start:
        no_improve_count += 1
    if update == patience_start:
        no_improve_count = 0
    should_stop = bool(update >= min_stop_update and no_improve_count >= patience)
    return improved, best_score, best_update, no_improve_count, should_stop


def _verify_single_module1_calls(step_res: Mapping[str, Any], is_physical: bool) -> None:
    n_mb = int(step_res["microbatch_count"])
    expected_per_mb = [1] * n_mb
    if step_res["module1_calls_per_microbatch"] != expected_per_mb:
        raise RuntimeError(f"Module 1 call violation: {step_res['module1_calls_per_microbatch']} != {expected_per_mb}")
    cc = step_res["call_counters"]
    if cc["module1_calls"] != n_mb or cc["module2_calls"] != 2 * n_mb or cc["head_calls"] != 2 * n_mb:
        raise RuntimeError(f"Unexpected call counters: {cc}")
    if is_physical and (cc["observer_calls"] != n_mb or cc["param_gen_calls"] != n_mb):
        raise RuntimeError(f"Unexpected physical observer call counters: {cc}")


@torch.no_grad()
def evaluate_masked_voltage_diagnostic(
    model: m_r3.EODDSSMModel,
    masked_cache: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    microbatch: int = t_r3.MICROBATCH,
) -> Dict[str, Any]:
    """One-pass no-update masked K100 voltage reconstruction diagnostic on validation masked view."""
    t_r3.configure_fp32_precision(device)
    model.eval()
    n_cells = int(masked_cache["Qref"].shape[0])
    abs_err = 0.0
    sq_err = 0.0
    pts = 0
    for start in range(0, n_cells, microbatch):
        sl = slice(start, min(start + microbatch, n_cells))
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, model.arm, sl, cutoff=100, device=device)
        enc = model.encode_records(fwd_in)
        vm = torch.from_numpy(np.ascontiguousarray(masked_cache["voltage_loss_mask"][sl])).to(device=device, dtype=torch.bool)
        vt = torch.from_numpy(np.ascontiguousarray(masked_cache["V_target"][sl])).to(device=device, dtype=torch.float32)
        n_vm = int(vm.sum().item())
        if n_vm > 0:
            diff = (enc["V_prior"][vm] - vt[vm]).double()
            abs_err += float(diff.abs().sum().item())
            sq_err += float(diff.square().sum().item())
            pts += n_vm
    return {
        "valid_points": pts,
        "MAE_V": abs_err / pts if pts > 0 else None,
        "RMSE_V": float(math.sqrt(sq_err / pts)) if pts > 0 else None,
    }


def _verify_completed_unit(
    unit: Mapping[str, Any],
    lock_sha256: str,
    val_pack: Mapping[str, Any],
    val_clean: Mapping[str, Any],
    cal: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any] | None:
    """Verify existing completed unit receipt + artifacts; return receipt if valid else raise RuntimeError."""
    fit_dir = FITS_DIR / unit["name"]
    fit_path = fit_dir / "fit.json"
    if not fit_path.is_file():
        return None
    fit = read(fit_path)
    if fit.get("status") != "COMPLETE" or fit.get("lock_sha256") != lock_sha256 or fit.get("unit") != dict(unit):
        raise RuntimeError(f"BLOCKED: existing fit.json identity mismatch for {unit['name']}")
    sel_path = fit_dir / "selected.pt"
    pred_path = fit_dir / "source_predictions.npz"
    hist_path = fit_dir / "history.json"
    for p in (sel_path, pred_path, hist_path):
        if not p.is_file():
            raise RuntimeError(f"BLOCKED: completed unit {unit['name']} missing {p.name}")
    if sha(sel_path) != fit.get("selected_checkpoint_sha256"):
        raise RuntimeError(f"BLOCKED: selected.pt sha mismatch for {unit['name']}")
    if sha(pred_path) != fit.get("source_predictions_sha256"):
        raise RuntimeError(f"BLOCKED: source_predictions.npz sha mismatch for {unit['name']}")
    if sha(hist_path) != fit.get("history_sha256"):
        raise RuntimeError(f"BLOCKED: history.json sha mismatch for {unit['name']}")
    with np.load(pred_path, allow_pickle=False) as stored:
        q = stored["queries"]
        ids = stored["ids"]
    if not np.array_equal(ids, val_pack["ids"]):
        raise RuntimeError(f"BLOCKED: source prediction IDs mismatch for {unit['name']}")
    replay = t_r3.evaluate_val_clean_point_mape(q, val_pack)
    if abs(replay["certified_point_MAPE"] - fit["source_native_point_MAPE"]) > 1e-10:
        raise RuntimeError(f"BLOCKED: source prediction replay mismatch for {unit['name']}")
    return fit


def train_unit(
    unit: Mapping[str, Any],
    *,
    lock: Mapping[str, Any],
    lock_sha256: str,
    cal: Mapping[str, Any],
    train_pack: Mapping[str, Any],
    val_pack: Mapping[str, Any],
    train_masked: Mapping[str, np.ndarray],
    val_clean: Mapping[str, np.ndarray],
    val_masked: Mapping[str, np.ndarray],
    device: torch.device,
    max_seconds: float | None = None,
) -> Dict[str, Any]:
    """Train or atomically resume one formal R4 unit up to 4000 updates or early stop."""
    existing = _verify_completed_unit(unit, lock_sha256, val_pack, val_clean, cal, device)
    if existing is not None:
        print(f"SKIP_COMPLETE {unit['name']} best_u={existing['best_update']} MAPE={existing['source_native_point_MAPE']:.6f}", flush=True)
        return existing

    t_r3.configure_fp32_precision(device)
    fold, seed, arm, unit_name = unit["fold"], int(unit["seed"]), unit["arm"], unit["name"]
    fit_dir = FITS_DIR / unit_name
    fit_dir.mkdir(parents=True, exist_ok=True)
    resume_path = fit_dir / "resume.pt"
    hist_path = fit_dir / "history.json"
    selected_path = fit_dir / "selected.pt"
    last_path = fit_dir / "last.pt"
    preds_path = fit_dir / "source_predictions.npz"
    fit_path = fit_dir / "fit.json"

    model = m_r3.EODDSSMModel(arm, cal, seed=seed).to(device)
    optimizer = t_r3.build_optimizer(model)

    start_update = 0
    samples_seen = 0
    v_targets_seen = 0
    best_score = float("inf")
    best_update = 0
    best_ckpt_name: str | None = None
    best_ckpt_sha: str | None = None
    no_improve_count = 0
    intervals: List[Dict[str, Any]] = []
    train_sec_accum = 0.0
    val_sec_accum = 0.0
    io_sec_accum = 0.0
    resume_count = 0
    recomputed_steps = 0
    call_totals = {"module1_calls": 0, "module2_calls": 0, "head_calls": 0, "observer_calls": 0, "param_gen_calls": 0}
    step_ms_samples: List[float] = []

    if resume_path.is_file():
        saved = torch.load(resume_path, map_location=device, weights_only=False)
        if saved.get("lock_sha256") != lock_sha256 or saved.get("unit") != dict(unit):
            raise RuntimeError(f"BLOCKED: resume.pt lock/unit mismatch for {unit_name}")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for k_s, v_s in state.items():
                if isinstance(v_s, torch.Tensor):
                    state[k_s] = v_s.to(device=device)
        torch.set_rng_state(saved["cpu_rng"].cpu())
        if device.type == "cuda" and saved.get("gpu_rng") is not None:
            torch.cuda.set_rng_state(saved["gpu_rng"].cpu(), device)
        start_update = int(saved["successful_update"])
        samples_seen = int(saved["samples_seen"])
        v_targets_seen = int(saved["voltage_targets_seen"])
        best_score = float(saved["best_score"])
        best_update = int(saved["best_update"])
        best_ckpt_name = saved["best_ckpt_name"]
        best_ckpt_sha = saved["best_ckpt_sha256"]
        no_improve_count = int(saved["no_improve_count"])
        intervals = list(saved["intervals"])
        train_sec_accum = float(saved["train_seconds"])
        val_sec_accum = float(saved.get("val_seconds", 0.0))
        io_sec_accum = float(saved.get("io_seconds", 0.0))
        resume_count = int(saved.get("resume_count", 0)) + 1
        call_totals = dict(saved.get("call_totals", call_totals))
        step_ms_samples = list(saved.get("step_ms_samples", []))
        if best_ckpt_name is not None:
            bpath = fit_dir / best_ckpt_name
            if not bpath.is_file() or sha(bpath) != best_ckpt_sha:
                raise RuntimeError(f"BLOCKED: missing/corrupt best checkpoint {best_ckpt_name} on resume for {unit_name}")
        # Re-sync history.json strictly to committed resume intervals.
        write(hist_path, intervals)
        print(f"RESUME {unit_name} from_update={start_update} best_u={best_update} best_MAPE={best_score:.6f}", flush=True)

    stop_requested = {"flag": False, "reason": ""}

    def _handle_sig(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
    prev_sigint = signal.signal(signal.SIGINT, _handle_sig)

    try:
        n_train = len(train_pack["ids"])
        order = t_r3.fair_batch_iterator(n_train, seed, start_update=start_update)
        loss_window_accum = np.zeros(5, dtype=np.float64)
        loss_window_steps = 0
        stop_reason = "max_steps_4000"
        session_t0 = time.perf_counter()

        def _commit_boundary(update: int) -> None:
            nonlocal io_sec_accum
            t_io0 = time.perf_counter()
            write(hist_path, intervals)
            payload = t_r3.make_resume_payload(
                lock_sha256=lock_sha256,
                model=model,
                optimizer=optimizer,
                successful_update=update,
                samples_seen=samples_seen,
                voltage_targets_seen=v_targets_seen,
                best_score=best_score,
                best_update=best_update,
                no_improve_count=no_improve_count,
                intervals=intervals,
                train_seconds=train_sec_accum,
                device=device,
            )
            payload.update(
                {
                    "unit": dict(unit),
                    "fold": fold,
                    "best_ckpt_name": best_ckpt_name,
                    "best_ckpt_sha256": best_ckpt_sha,
                    "val_seconds": val_sec_accum,
                    "io_seconds": io_sec_accum,
                    "resume_count": resume_count,
                    "call_totals": call_totals,
                    "step_ms_samples": step_ms_samples,
                }
            )
            _atomic_torch_save(resume_path, payload)
            io_sec_accum += time.perf_counter() - t_io0

        update = start_update
        for step_idx in range(start_update + 1, t_r3.MAX_STEPS + 1):
            batch_idx = next(order)
            aux_cutoff = t_r3.aux_cutoff_for_update(step_idx)

            t_tr0 = time.perf_counter()
            step_res = t_r3.run_single_engineering_update(
                model,
                optimizer,
                train_pack,
                train_masked,
                batch_idx,
                aux_cutoff,
                device,
                microbatch=t_r3.MICROBATCH,
            )
            _verify_single_module1_calls(step_res, model.is_physical)
            step_wall = time.perf_counter() - t_tr0
            train_sec_accum += step_wall
            step_ms_samples.append(round(step_wall * 1000.0, 3))

            update = step_idx
            samples_seen += len(batch_idx)
            v_targets_seen += int(step_res["denoms"]["v_den"])
            for ck in call_totals:
                call_totals[ck] += int(step_res["call_counters"].get(ck, 0))
            losses = step_res["losses"]
            loss_window_accum += np.array(
                [losses["L_Q100"], losses["L_A100"], losses["L_QK"], losses["L_AK"], losses["L_V"]],
                dtype=np.float64,
            )
            loss_window_steps += 1

            if update % t_r3.VALIDATE_EVERY == 0 or update == t_r3.MAX_STEPS:
                t_val0 = time.perf_counter()
                val_pred = t_r3.predict_val_clean(model, val_clean, device, microbatch=t_r3.MICROBATCH)
                score_res = t_r3.evaluate_val_clean_point_mape(val_pred["queries"], val_pack)
                val_wall = time.perf_counter() - t_val0
                val_sec_accum += val_wall
                mape = score_res["certified_point_MAPE"]
                if not score_res["finite"] or score_res["abs_diff"] > 1e-10:
                    raise RuntimeError(f"Validation replay error on {unit_name} step {update}: {score_res}")

                improved, best_score, best_update, no_improve_count, should_stop = compute_patience_state(
                    update=update,
                    mape=mape,
                    best_score=best_score,
                    best_update=best_update,
                    no_improve_count=no_improve_count,
                )
                if improved:
                    t_io0 = time.perf_counter()
                    cand_name = f"best_u{update:04d}.pt"
                    cand_sha = _atomic_torch_save(
                        fit_dir / cand_name,
                        {
                            "lock_sha256": lock_sha256,
                            "unit": dict(unit),
                            "update": update,
                            "source_native_point_MAPE": best_score,
                            "model": model.state_dict(),
                        },
                    )
                    best_ckpt_name = cand_name
                    best_ckpt_sha = cand_sha
                    io_sec_accum += time.perf_counter() - t_io0

                mean_terms = (loss_window_accum / max(loss_window_steps, 1)).tolist()
                loss_window_accum.fill(0.0)
                loss_window_steps = 0
                alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
                intervals.append(
                    {
                        "update": int(update),
                        "source_native_point_MAPE": float(mape),
                        "best_update": int(best_update),
                        "best_source_native_point_MAPE": float(best_score),
                        "no_improve_count": int(no_improve_count),
                        "improved": bool(improved),
                        "samples": int(samples_seen),
                        "voltage_targets_seen": int(v_targets_seen),
                        "last_grad_norm_pre_clip": float(step_res["grad_norm_pre_clip"]),
                        "mean_loss_terms_q100_a100_qk_ak_v": [float(x) for x in mean_terms],
                        "train_seconds": round(train_sec_accum, 3),
                        "val_seconds": round(val_sec_accum, 3),
                        "peak_alloc_mb": round(alloc_mb, 2),
                    }
                )
                _commit_boundary(update)
                print(
                    f"UNIT {unit_name} u={update} val_MAPE={mape:.6f} best_u={best_update} best_MAPE={best_score:.6f} "
                    f"pat={no_improve_count} t_tr={train_sec_accum:.1f}s mem={alloc_mb:.0f}MB",
                    flush=True,
                )
                if should_stop:
                    stop_reason = "early_stop_patience_10_after_1500_min_2500"
                    break

            if stop_requested["flag"] or (max_seconds is not None and (time.perf_counter() - session_t0) >= max_seconds):
                _commit_boundary(update)
                reason = stop_requested["reason"] or f"max_seconds_{max_seconds}"
                raise SystemExit(f"PAUSED_BOUNDARY:{unit_name}:update={update}:{reason}")

        if best_ckpt_name is None or best_update <= 0:
            raise RuntimeError(f"No valid best checkpoint selected for {unit_name}")

        t_io0 = time.perf_counter()
        last_sha = _atomic_torch_save(
            last_path,
            {"lock_sha256": lock_sha256, "unit": dict(unit), "update": int(update), "model": model.state_dict()},
        )
        sel_sha = _atomic_copy_file(fit_dir / best_ckpt_name, selected_path)
        if sel_sha != best_ckpt_sha:
            raise RuntimeError(f"Selected checkpoint copy sha mismatch for {unit_name}")
        io_sec_accum += time.perf_counter() - t_io0

        # Replay selected checkpoint on clean validation + once on masked validation for V diagnostic.
        selected_obj = torch.load(selected_path, map_location=device, weights_only=False)
        if selected_obj.get("lock_sha256") != lock_sha256 or int(selected_obj["update"]) != int(best_update):
            raise RuntimeError(f"Selected checkpoint metadata mismatch for {unit_name}")
        model.load_state_dict(selected_obj["model"], strict=True)

        t_val0 = time.perf_counter()
        sel_pred = t_r3.predict_val_clean(model, val_clean, device, microbatch=t_r3.MICROBATCH)
        sel_score = t_r3.evaluate_val_clean_point_mape(sel_pred["queries"], val_pack)
        val_masked_v_diag = evaluate_masked_voltage_diagnostic(model, val_masked, device, microbatch=t_r3.MICROBATCH)
        val_sec_accum += time.perf_counter() - t_val0

        replay_diff = abs(sel_score["certified_point_MAPE"] - best_score)
        if replay_diff > 1e-10:
            raise RuntimeError(f"Selected replay diff {replay_diff} > 1e-10 for {unit_name}")

        t_io0 = time.perf_counter()
        preds_sha = _atomic_npz_save(
            preds_path,
            queries=sel_pred["queries"],
            anchor=sel_pred["anchor"],
            ids=val_pack["ids"],
        )
        write(hist_path, intervals)
        hist_sha = sha(hist_path)
        io_sec_accum += time.perf_counter() - t_io0

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

        fit_receipt = {
            "status": "COMPLETE",
            "spec_version": R4_SPEC_VERSION,
            "unit": dict(unit),
            "lock_sha256": lock_sha256,
            "steps": int(update),
            "stop_reason": stop_reason,
            "samples": int(samples_seen),
            "voltage_targets_seen": int(v_targets_seen),
            "parameters_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "best_update": int(best_update),
            "best_ckpt_name": best_ckpt_name,
            "selected_checkpoint_sha256": sel_sha,
            "last_checkpoint_sha256": last_sha,
            "source_native_point_MAPE": float(sel_score["certified_point_MAPE"]),
            "source_replay_abs_diff": float(replay_diff),
            "source_predictions_sha256": preds_sha,
            "history_sha256": hist_sha,
            "source_val_masked_voltage_diagnostic": val_masked_v_diag,
            "call_totals": call_totals,
            "resume_count": int(resume_count),
            "recomputed_steps": int(recomputed_steps),
            "timing": {
                "train_seconds": round(train_sec_accum, 4),
                "val_seconds": round(val_sec_accum, 4),
                "io_seconds": round(io_sec_accum, 4),
                "total_seconds": round(train_sec_accum + val_sec_accum + io_sec_accum, 4),
                "mean_step_ms": round(float(np.mean(step_ms_samples)), 3) if step_ms_samples else 0.0,
                "median_step_ms": round(float(np.median(step_ms_samples)), 3) if step_ms_samples else 0.0,
                "p90_step_ms": round(float(np.quantile(step_ms_samples, 0.90)), 3) if step_ms_samples else 0.0,
            },
            "gpu_memory": {
                "peak_allocated_mb": round(peak_alloc, 3),
                "peak_reserved_mb": round(peak_res, 3),
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            },
        }
        write(fit_path, fit_receipt)
        print(
            f"COMPLETE {unit_name} steps={update} ({stop_reason}) best_u={best_update} "
            f"val_MAPE={fit_receipt['source_native_point_MAPE']:.6f} total_s={fit_receipt['timing']['total_seconds']:.1f}",
            flush=True,
        )
        return fit_receipt
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def cmd_preflight() -> Dict[str, Any]:
    lineage = verify_r1_r2_r3_lineage()
    payload = build_execution_lock_payload(lineage)
    if LOCK_PATH.exists():
        existing = read(LOCK_PATH)
        if existing != payload:
            raise RuntimeError(f"BLOCKED: existing {LOCK_PATH.name} differs from verified lineage/code/data")
    else:
        write(LOCK_PATH, payload)
    lock_sha = sha(LOCK_PATH)
    print(json.dumps({"phase": "preflight", "status": "LOCKED", "lock_sha256": lock_sha, "units": len(payload["units"])}), flush=True)
    return {"lock_sha256": lock_sha}


def cmd_source(
    *,
    unit_names: Sequence[str] | None,
    device_str: str,
    source_archive_root: Path | None,
    max_seconds: float | None,
) -> None:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}; run preflight first.")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    verify_lock_integrity(lock, require_all_caches=False)

    all_units = lock["units"]
    by_name = {u["name"]: u for u in all_units}
    if unit_names is None:
        selected_units = all_units
    else:
        missing = [n for n in unit_names if n not in by_name]
        if missing:
            raise ValueError(f"Unknown R4 unit names: {missing}")
        selected_units = [by_name[n] for n in unit_names]

    device = torch.device(device_str)
    t_r3.configure_fp32_precision(device)
    t0 = time.perf_counter()

    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    for u in selected_units:
        by_fold.setdefault(u["fold"], []).append(u)

    for fold, fold_units in by_fold.items():
        cal = obs_r2.load_fold_calibration(fold)
        train_pack = load_authenticated_source_role(fold, "train", lock, source_archive_root=source_archive_root)
        val_pack = load_authenticated_source_role(fold, "val", lock, source_archive_root=source_archive_root)
        train_masked = r1_mod.load_cache(ROOT / lock["static_caches"][f"{fold}__train__masked"]["relative_cache_path"])
        val_clean = r1_mod.load_cache(ROOT / lock["static_caches"][f"{fold}__val__clean"]["relative_cache_path"])
        val_masked = r1_mod.load_cache(ROOT / lock["static_caches"][f"{fold}__val__masked"]["relative_cache_path"])

        for u in fold_units:
            rem_sec = None if max_seconds is None else max(0.0, max_seconds - (time.perf_counter() - t0))
            train_unit(
                u,
                lock=lock,
                lock_sha256=lock_sha,
                cal=cal,
                train_pack=train_pack,
                val_pack=val_pack,
                train_masked=train_masked,
                val_clean=val_clean,
                val_masked=val_masked,
                device=device,
                max_seconds=rem_sec,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del train_pack, val_pack, train_masked, val_clean, val_masked
        gc.collect()


def cmd_seal() -> Dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    verify_lock_integrity(lock, require_all_caches=True)

    val_packs = {f: load_authenticated_source_role(f, "val", lock) for f in t_r3.FOLDS}
    audit_units: List[Dict[str, Any]] = []
    selected: Dict[str, Any] = {}
    all_complete = True

    for u in lock["units"]:
        name = u["name"]
        fit_dir = FITS_DIR / name
        fit_path = fit_dir / "fit.json"
        if not fit_path.is_file():
            all_complete = False
            audit_units.append({"name": name, "status": "MISSING"})
            continue
        fit = read(fit_path)
        if fit.get("status") != "COMPLETE" or fit.get("lock_sha256") != lock_sha:
            raise RuntimeError(f"BLOCKED: invalid fit status/lock for {name}")
        sel_path = fit_dir / "selected.pt"
        pred_path = fit_dir / "source_predictions.npz"
        hist_path = fit_dir / "history.json"
        if (
            sha(sel_path) != fit["selected_checkpoint_sha256"]
            or sha(pred_path) != fit["source_predictions_sha256"]
            or sha(hist_path) != fit["history_sha256"]
        ):
            raise RuntimeError(f"BLOCKED: artifact SHA mismatch for {name}")

        history = read(hist_path)
        expected_updates = list(range(100, (fit["steps"] // 100) * 100 + 1, 100))
        if fit["steps"] % 100 != 0 and fit["steps"] not in expected_updates:
            expected_updates.append(fit["steps"])
        if [int(h["update"]) for h in history] != expected_updates:
            raise RuntimeError(f"BLOCKED: validation history schedule mismatch for {name}")

        # Verify early-stopping / selection decision independently from history.
        best_h = float("inf")
        best_u_h = 0
        pat_h = 0
        stopped_u = None
        for row in history:
            _, best_h, best_u_h, pat_h, stop_h = compute_patience_state(
                update=int(row["update"]),
                mape=float(row["source_native_point_MAPE"]),
                best_score=best_h,
                best_update=best_u_h,
                no_improve_count=pat_h,
            )
            if stop_h and stopped_u is None:
                stopped_u = int(row["update"])
        if best_u_h != fit["best_update"] or abs(best_h - fit["source_native_point_MAPE"]) > 1e-10:
            raise RuntimeError(f"BLOCKED: history selection mismatch for {name}")
        if stopped_u is not None and stopped_u != fit["steps"]:
            raise RuntimeError(f"BLOCKED: stopped step mismatch for {name}")

        with np.load(pred_path, allow_pickle=False) as stored:
            q = stored["queries"]
            ids = stored["ids"]
        vpack = val_packs[u["fold"]]
        if not np.array_equal(ids, vpack["ids"]):
            raise RuntimeError(f"BLOCKED: validation IDs mismatch for {name}")
        replay = t_r3.evaluate_val_clean_point_mape(q, vpack)
        if abs(replay["certified_point_MAPE"] - fit["source_native_point_MAPE"]) > 1e-10:
            raise RuntimeError(f"BLOCKED: certified source replay mismatch for {name}")

        selected[name] = {
            "checkpoint_sha256": fit["selected_checkpoint_sha256"],
            "fit_receipt_sha256": sha(fit_path),
        }
        audit_units.append(
            {
                "name": name,
                "fold": u["fold"],
                "arm": u["arm"],
                "seed": u["seed"],
                "status": "COMPLETE",
                "steps": fit["steps"],
                "stop_reason": fit["stop_reason"],
                "best_update": fit["best_update"],
                "source_native_point_MAPE": fit["source_native_point_MAPE"],
                "independent_replay_abs_diff": float(abs(replay["certified_point_MAPE"] - fit["source_native_point_MAPE"])),
                "samples": fit["samples"],
                "voltage_targets_seen": fit["voltage_targets_seen"],
                "resume_count": fit.get("resume_count", 0),
                "checkpoint_sha256": fit["selected_checkpoint_sha256"],
                "fit_receipt_sha256": sha(fit_path),
                "source_predictions_sha256": fit["source_predictions_sha256"],
                "history_sha256": fit["history_sha256"],
                "source_val_masked_voltage_diagnostic": fit["source_val_masked_voltage_diagnostic"],
                "timing": fit["timing"],
                "gpu_memory": fit["gpu_memory"],
            }
        )

    audit_doc = {
        "spec_version": R4_SPEC_VERSION,
        "status": "COMPLETE" if all_complete else "PARTIAL",
        "lock_sha256": lock_sha,
        "completed_units": sum(1 for r in audit_units if r["status"] == "COMPLETE"),
        "expected_units": len(lock["units"]),
        "target_reads": 0,
        "units": audit_units,
    }
    write(RESEARCH_DIR / "R4_SOURCE_EXECUTION_AUDIT.json", audit_doc)
    if not all_complete:
        raise RuntimeError(f"BLOCKED: cannot seal; only {audit_doc['completed_units']}/16 units complete.")

    seal_doc = {
        "status": "ALL_SOURCE_SELECTED",
        "lock_sha256": lock_sha,
        "selected": selected,
    }
    if SEAL_PATH.exists():
        existing_seal = read(SEAL_PATH)
        if existing_seal != seal_doc:
            raise RuntimeError("BLOCKED: existing SOURCE_SELECTIONS_SEALED.json differs")
    else:
        write(SEAL_PATH, seal_doc)
    source_data.verify_source_seal(SEAL_PATH, LOCK_PATH, FITS_DIR)

    public_seal = {
        "status": "ALL_SOURCE_SELECTED",
        "spec_version": R4_SPEC_VERSION,
        "lock_sha256": lock_sha,
        "private_seal_sha256": sha(SEAL_PATH),
        "units": len(selected),
        "selected": selected,
    }
    write(RESEARCH_DIR / "R4_SOURCE_SELECTIONS_SEALED.json", public_seal)
    print(json.dumps({"phase": "seal", "status": "ALL_SOURCE_SELECTED", "units": len(selected), "seal_sha256": public_seal["private_seal_sha256"]}), flush=True)
    return public_seal


def build_sealed_target_clean_cache(
    fold: str,
    target_pack: Mapping[str, Any],
    fold_cal: Mapping[str, Any],
    *,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Thin sealed-only wrapper reusing frozen R1 pure functions to build target clean K100 cache."""
    qref_info = geom_mod.compute_qref_first20(
        target_pack["physical"],
        target_pack["point_mask"],
        fallback_qref=float(fold_cal["qref_fallback_Ah"]),
        cutoff=100,
    )
    arrs, _, _, _ = r1_mod.build_cache_batched(
        target_pack["physical"],
        target_pack["point_mask"],
        qref_info["Qref"],
        qref_info["Qref_fallback"],
        role="val",  # block_mode only depends on view_mode=='clean' -> 'full'
        view_mode="clean",
        batch_size=batch_size,
    )
    geom_mod.apply_calib_v_norm(arrs, fold_cal)
    r1_mod.validate_cache_contract(arrs, view_mode="clean", expected_cells=len(target_pack["ids"]))
    return arrs


def cmd_target(*, device_str: str) -> Dict[str, Any]:
    if not LOCK_PATH.is_file() or not SEAL_PATH.is_file():
        raise PermissionError("Both R4_SOURCE_EXECUTION_LOCK.json and SOURCE_SELECTIONS_SEALED.json are required before target evaluation.")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    verify_lock_integrity(lock, require_all_caches=True)
    seal_lock_sha = source_data.verify_source_seal(SEAL_PATH, LOCK_PATH, FITS_DIR)
    if seal_lock_sha != lock_sha:
        raise PermissionError("Seal lock sha mismatch")
    seal_sha = sha(SEAL_PATH)

    device = torch.device(device_str)
    t_r3.configure_fp32_precision(device)
    r1_cal = read(RESEARCH_DIR / "R1_SOURCE_CALIBRATION.json")

    TARGET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    target_cache_receipts: Dict[str, Any] = {}
    prediction_receipts: Dict[str, Any] = {}

    for fold in t_r3.FOLDS:
        target_pack = source_data.load_role(
            fold,
            "test",
            include_physical=True,
            source_seal=SEAL_PATH,
            lock_path=LOCK_PATH,
            fits_dir=FITS_DIR,
        )
        fold_cal = r1_cal["folds"][fold]
        t_cache_path = TARGET_CACHE_DIR / f"{fold}_test_clean.npz"
        t_cache_meta = TARGET_CACHE_DIR / f"{fold}_test_clean.json"

        if t_cache_path.is_file() and t_cache_meta.is_file():
            meta = read(t_cache_meta)
            if meta.get("cache_sha256") != sha(t_cache_path) or meta.get("lock_sha256") != lock_sha or meta.get("seal_sha256") != seal_sha:
                raise RuntimeError(f"Existing target cache identity mismatch for {fold}")
            t_cache = r1_mod.load_cache(t_cache_path)
            t_cache_sha = meta["cache_sha256"]
        else:
            t_cache = build_sealed_target_clean_cache(fold, target_pack, fold_cal, batch_size=32)
            t_cache_sha = _atomic_npz_save(t_cache_path, **t_cache)
            write(
                t_cache_meta,
                {
                    "fold": fold,
                    "role": "test",
                    "view_mode": "clean",
                    "cells": int(len(target_pack["ids"])),
                    "cache_sha256": t_cache_sha,
                    "archive_sha256": target_pack["identity"]["archive_sha256"],
                    "point_mask_sha256": target_pack["identity"]["point_mask_sha256"],
                    "lock_sha256": lock_sha,
                    "seal_sha256": seal_sha,
                },
            )
        target_cache_receipts[fold] = {
            "cells": int(len(target_pack["ids"])),
            "target_role_archive_sha256": target_pack["identity"]["archive_sha256"],
            "point_mask_sha256": target_pack["identity"]["point_mask_sha256"],
            "score_mask_sha256": target_pack["identity"]["score_mask_sha256"],
            "cache_sha256": t_cache_sha,
            "qref_fallback_cells": int(t_cache["Qref_fallback"].sum()),
        }

        for u in (x for x in lock["units"] if x["fold"] == fold):
            name = u["name"]
            ckpt_path = FITS_DIR / name / "selected.pt"
            ckpt_sha = sha(ckpt_path)
            pred_path = PREDICTIONS_DIR / f"{name}.npz"
            pred_meta = PREDICTIONS_DIR / f"{name}.json"

            if pred_path.is_file() and pred_meta.is_file():
                pm = read(pred_meta)
                if (
                    pm.get("archive_sha256") == sha(pred_path)
                    and pm.get("lock_sha256") == lock_sha
                    and pm.get("seal_sha256") == seal_sha
                    and pm.get("selected_checkpoint_sha256") == ckpt_sha
                ):
                    prediction_receipts[name] = pm
                    continue

            model = m_r3.EODDSSMModel(u["arm"], fold_cal, seed=int(u["seed"])).to(device)
            ckpt_obj = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_obj["model"], strict=True)
            out = t_r3.predict_val_clean(model, t_cache, device, microbatch=t_r3.MICROBATCH)

            fields = ("ids", "domains", "query_records", "target_encoded", "score_mask", "anchor_label_encoded", "anchor_capacity_state")
            pred_sha = _atomic_npz_save(
                pred_path,
                **{k: target_pack[k] for k in fields},
                prediction_encoded=out["queries"],
                anchor_encoded=out["anchor"],
            )
            pm = {
                "unit": name,
                "fold": fold,
                "arm": u["arm"],
                "seed": int(u["seed"]),
                "cells": int(len(target_pack["ids"])),
                "archive_sha256": pred_sha,
                "lock_sha256": lock_sha,
                "seal_sha256": seal_sha,
                "selected_checkpoint_sha256": ckpt_sha,
                "inference_wall_sec": round(float(out["wall_sec"]), 4),
                "optimizer_updates": 0,
            }
            write(pred_meta, pm)
            prediction_receipts[name] = pm
            print(f"TARGET_PRED {name} cells={pm['cells']} wall_s={pm['inference_wall_sec']:.3f}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del target_pack, t_cache
        gc.collect()

    gate_doc = {
        "status": "OPENED_AFTER_ALL_16_SOURCE_SEALED",
        "spec_version": R4_SPEC_VERSION,
        "lock_sha256": lock_sha,
        "source_seal_sha256": seal_sha,
        "pre_seal_target_reads": 0,
        "post_seal_target_roles_opened": 2,
        "target_optimizer_updates": 0,
        "target_caches": target_cache_receipts,
        "predictions_count": len(prediction_receipts),
        "prediction_archives_sha256": {k: v["archive_sha256"] for k, v in prediction_receipts.items()},
    }
    write(RESEARCH_DIR / "R4_TARGET_ACCESS_GATE.json", gate_doc)
    print(json.dumps({"phase": "target", "status": "COMPLETE", "predictions": len(prediction_receipts)}), flush=True)
    return gate_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "source", "seal", "target", "all"))
    parser.add_argument("--units", type=str, default=None, help="Comma-separated list of unit names for source phase")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()

    unit_list = [u.strip() for u in args.units.split(",") if u.strip()] if args.units else None

    if args.phase == "preflight":
        cmd_preflight()
    elif args.phase == "source":
        cmd_source(
            unit_names=unit_list,
            device_str=args.device,
            source_archive_root=args.source_archive_root,
            max_seconds=args.max_seconds,
        )
    elif args.phase == "seal":
        cmd_seal()
    elif args.phase == "target":
        cmd_target(device_str=args.device)
    elif args.phase == "all":
        cmd_preflight()
        cmd_source(
            unit_names=unit_list,
            device_str=args.device,
            source_archive_root=args.source_archive_root,
            max_seconds=args.max_seconds,
        )
        cmd_seal()
        cmd_target(device_str=args.device)


if __name__ == "__main__":
    main()
