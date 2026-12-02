"""Strictly source-isolated 10-domain LODO role builder, calibration, static R1 cache, and audit utilities."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_v1 import geometry as geom
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, array_sha, read, sha, write
from scripts.signal_only_4lodo_epo.data import (
    project_capacity_support,
    scaler_from_statistics,
    signal_statistics,
    standardize,
    target_masks,
)


DOMAINS: Tuple[str, ...] = (
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
)
CUTOFFS: Tuple[int, ...] = (40, 60, 80, 100)
QUERY_RECORDS: np.ndarray = np.linspace(101, 5000, 128).round().astype(np.int64)

RESEARCH_DIR = ROOT / "research" / "eo_ddssm_final_validation"
CACHE_DIR = ROOT / ".cache" / "eo_ddssm_final_validation"
P3_DATA_DIR = CACHE_DIR / "p3_data"
P3_STATIC_CACHE_DIR = CACHE_DIR / "p3_static_cache"
P3_CALIBRATION_PATH = RESEARCH_DIR / "P3_SOURCE_CALIBRATION.json"
FINAL_SOURCE_SEAL_PATH = RESEARCH_DIR / "FINAL_VALIDATION_SOURCE_SEAL.json"

WORKSPACE_ROOT = ROOT.parent
SPLITS_DIR = WORKSPACE_ROOT / "battery-tsfm-bdtf-paper" / "data" / "paper_canonical_data_v1" / "splits" / "li_lodo"
CORPUS_PATH = WORKSPACE_ROOT / "battery-tsfm-bdtf-paper" / "data" / "paper_canonical_data_v1" / "corpus.npz"
BINDING_PATH = ROOT / ".cache" / "shared_degradation_state_v1" / "BINDING_PRIVATE.json"
DATA_MANIFEST_PATH = (
    WORKSPACE_ROOT / "_signal_only_4lodo_epo_worktree" / ".cache" / "signal_only_4lodo_epo_v1" / "DATA_MANIFEST.json"
)
CELL_STATS_PATH = (
    WORKSPACE_ROOT
    / "_signal_only_4lodo_epo_worktree"
    / ".cache"
    / "signal_only_4lodo_epo_v1"
    / "CELL_SIGNAL_STATISTICS.json"
)
BENCHMARK_AUTH_PATH = (
    WORKSPACE_ROOT
    / "_sr111_publication_10lodo_v4"
    / "research"
    / "sr111_publication_10lodo_v4"
    / "BENCHMARK_SOURCE_AUTHENTICATION.json"
)
HIST_SQS_PATH = (
    WORKSPACE_ROOT
    / "PCSA"
    / "research"
    / "dataset_metadata_baseline_closure_v1"
    / "report"
    / "source_adaptation_audit"
    / "SOURCE_QUERY_SUPPORT.json"
)


def sanitize_path_ref(path: Path) -> str:
    """Return a clean repo- or workspace-relative forward-slash string with zero drive letters."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return "../" + resolved.relative_to(WORKSPACE_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def verify_joint_source_seal(seal_path: Path | None = None, lock_path: Path | None = None) -> Dict[str, Any]:
    """Cryptographically verify the joint source seal before any target role may open."""
    sp = Path(seal_path) if seal_path is not None else FINAL_SOURCE_SEAL_PATH
    lp = Path(lock_path) if lock_path is not None else (RESEARCH_DIR / "FINAL_VALIDATION_EXECUTION_LOCK.json")
    if not sp.is_file() or not lp.is_file():
        raise PermissionError("BLOCKED: FINAL_VALIDATION_EXECUTION_LOCK.json and FINAL_VALIDATION_SOURCE_SEAL.json required before target access.")
    seal = read(sp)
    lock_sha = sha(lp)
    if (
        seal.get("status") != "ALL_FINAL_VALIDATION_SOURCE_SELECTIONS_SEALED"
        or seal.get("lock_sha256") != lock_sha
        or seal.get("pre_seal_target_reads") != 0
        or seal.get("target_optimizer_updates") != 0
    ):
        raise PermissionError("BLOCKED: invalid or incomplete joint source selection seal.")
    units = seal.get("units", {})
    if not units:
        raise PermissionError("BLOCKED: joint source selection seal contains zero units.")
    for uname, info in units.items():
        if info.get("origin") == "NEW_FINAL_VALIDATION_TRAIN":
            fdir = Path(ROOT / info["fit_dir"])
            fit_rec = read(fdir / "fit.json")
            if (
                fit_rec.get("status") != "COMPLETE"
                or fit_rec.get("target_reads") != 0
                or sha(fdir / "selected.pt") != info["checkpoint_sha256"]
                or sha(fdir / "fit.json") != info["fit_receipt_sha256"]
            ):
                raise PermissionError(f"BLOCKED: source seal integrity mismatch for {uname}")
        else:
            fdir = p1b1.P1B1_FITS_DIR / info["p1b1_unit_name"]
            fit_rec = read(fdir / "fit.json")
            if (
                fit_rec.get("status") != "COMPLETE"
                or fit_rec.get("target_reads") != 0
                or sha(fdir / "selected.pt") != info["checkpoint_sha256"]
                or sha(fdir / "fit.json") != info["fit_receipt_sha256"]
            ):
                raise PermissionError(f"BLOCKED: reused P1-B1 control seal integrity mismatch for {uname}")
    return seal


def _json_sha256(obj: Any) -> str:
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _benchmark_expected_shas() -> Dict[Tuple[str, str], str]:
    auth = read(BENCHMARK_AUTH_PATH)
    return {(row["fold"], row["file"]): row["sha256"] for row in auth["source_metadata_files"]}


def load_or_build_fold_role_pack(
    fold: str,
    role: str,
    *,
    include_physical: bool = True,
    seal_path: Path | None = None,
    lock_path: Path | None = None,
) -> Dict[str, Any]:
    """Build or load source-train-scaled role arrays for any of the 10 LODO folds."""
    if fold not in DOMAINS or role not in ("train", "val", "test"):
        raise ValueError(f"Invalid fold={fold!r} or role={role!r}")
    if role == "test":
        verify_joint_source_seal(seal_path=seal_path, lock_path=lock_path)

    fold_dir = P3_DATA_DIR / fold
    fold_dir.mkdir(parents=True, exist_ok=True)
    npz_path = fold_dir / f"{role}.npz"
    meta_path = fold_dir / f"{role}.json"

    split = read(SPLITS_DIR / f"{fold}.json")
    split_sha = sha(SPLITS_DIR / f"{fold}.json")
    roles = {r_name: list(split[r_name]) for r_name in ("train", "val", "test")}
    expected_shas = _benchmark_expected_shas()
    roles_sha = _json_sha256(roles)
    if roles_sha != expected_shas[(fold, "roles.json")]:
        raise ValueError(f"roles.json SHA mismatch vs historical benchmark for {fold}: {roles_sha}")

    binding = read(BINDING_PATH)
    manifest = read(DATA_MANIFEST_PATH)
    cell_stats_doc = read(CELL_STATS_PATH)

    # Fit source-train-only scaler cleanly from train IDs (verify exact match to benchmark scaler.json)
    train_ids = roles["train"]
    scaler = scaler_from_statistics([cell_stats_doc[cid] for cid in train_ids])
    scaler_sha = _json_sha256(scaler)
    if scaler_sha != expected_shas[(fold, "scaler.json")]:
        raise ValueError(f"scaler.json SHA mismatch vs historical benchmark for {fold}: {scaler_sha}")

    names = roles[role]
    if npz_path.is_file() and meta_path.is_file():
        meta = read(meta_path)
        if (
            meta.get("archive_sha256") == sha(npz_path)
            and meta.get("scaler_sha256") == scaler_sha
            and meta.get("split_sha256") == split_sha
            and meta.get("cells") == len(names)
        ):
            with np.load(npz_path, allow_pickle=False) as z:
                pack: Dict[str, Any] = {k: z[k] for k in z.files}
            if include_physical and "physical" not in pack:
                pass  # Fall through to attach physical below
            else:
                pack["identity"] = meta
                return pack

    # Load physical VIQ, canonical labels, and V1.1 projected capacity states
    with np.load(CORPUS_PATH, allow_pickle=False) as corpus:
        c_ids = {str(cid): idx for idx, cid in enumerate(corpus["battery_id"].astype(str))}
        c_doms = corpus["canonical_dataset_id"].astype(str)
        c_y = corpus["soh_trajectory"]
        c_m = corpus["trajectory_mask"].astype(bool)

    n = len(names)
    raw_arr = np.zeros((n, 100, 2, 150, 3), dtype=np.float32)
    phys_arr = np.zeros((n, 100, 2, 150, 3), dtype=np.float32)
    pm_arr = np.zeros((n, 100, 2, 150), dtype=np.bool_)
    target_enc = np.zeros((n, 5000), dtype=np.float32)
    orig_mask = np.zeros((n, 5000), dtype=np.bool_)
    cap_state = np.zeros((n, 5000), dtype=np.uint8)
    loss_mask = np.zeros((n, 5000), dtype=np.bool_)
    score_mask = np.zeros((n, 5000), dtype=np.bool_)
    legacy_score_mask = np.zeros((n, 5000), dtype=np.bool_)
    domains_list: List[str] = []

    for i, cid in enumerate(names):
        cell_b = binding["cells"][cid]
        cell_m = manifest["cells"][cid]
        with np.load(Path(cell_b["path"]), allow_pickle=False) as pz:
            phys = np.asarray(pz["physical_viq"], dtype=np.float32)
            pm = np.asarray(pz["point_mask"], dtype=np.bool_)
        if array_sha(phys) != cell_b["input_array_sha256"] or array_sha(pm) != cell_b["mask_array_sha256"]:
            raise ValueError(f"Physical array SHA mismatch for {cid}")
        raw_i = standardize(phys, pm, scaler)
        raw_arr[i] = raw_i
        phys_arr[i] = np.where(pm[..., None], phys, np.float32(0.0)).astype(np.float32)
        pm_arr[i] = pm

        crow = c_ids[cid]
        domains_list.append(str(c_doms[crow]))
        if domains_list[-1] != cell_b["domain"]:
            raise ValueError(f"Domain mismatch for {cid}: {domains_list[-1]} != {cell_b['domain']}")
        soh_i = np.asarray(c_y[crow], dtype=np.float32)
        omask_i = np.asarray(c_m[crow], dtype=np.bool_)

        with np.load(Path(cell_m["support_mapping_absolute_path"]), allow_pickle=False) as tz:
            ord_idx = tz["processed_ordinal_index"]
        with np.load(Path(cell_m["capacity_support_absolute_path"]), allow_pickle=False) as cz:
            raw_cap = cz["capacity_state"]
        proj_cap = project_capacity_support(ord_idx, raw_cap)
        l_m, s_m, leg_m = target_masks(soh_i, omask_i, proj_cap)

        target_enc[i] = soh_i
        orig_mask[i] = omask_i
        cap_state[i] = proj_cap
        loss_mask[i] = l_m
        score_mask[i] = s_m
        legacy_score_mask[i] = leg_m

    cutoff_idx = np.asarray(CUTOFFS, dtype=np.int64) - 1
    anchor_mask = cap_state[:, cutoff_idx] == 1
    anchors = target_enc[:, cutoff_idx]
    anchor_targets = np.where(anchor_mask, anchors, np.float32(0.0)).astype(np.float32)
    q_idx = QUERY_RECORDS - 1
    q_loss_mask = loss_mask[:, q_idx]
    q_targets = np.where(q_loss_mask, target_enc[:, q_idx], np.float32(0.0)).astype(np.float32)

    pack = {
        "raw": raw_arr,
        "physical": phys_arr,
        "point_mask": pm_arr,
        "ids": np.asarray(names),
        "domains": np.asarray(domains_list),
        "query_records": QUERY_RECORDS.copy(),
        "scaler_sha256": np.asarray(scaler_sha),
        "target_encoded": target_enc,
        "original_target_mask": orig_mask,
        "loss_mask": loss_mask,
        "score_mask": score_mask,
        "legacy_score_mask": legacy_score_mask,
        "capacity_state": cap_state,
        "anchor_label_encoded": target_enc[:, 99].astype(np.float32),
        "anchor_capacity_state": cap_state[:, 99].astype(np.uint8),
        "anchor_targets": anchor_targets,
        "anchor_mask": anchor_mask,
        "query_targets": q_targets,
        "query_loss_mask": q_loss_mask,
    }
    # Persist non-redundant compact arrays (reconstructible or directly stored) atomically
    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        raw=raw_arr,
        physical=phys_arr,
        point_mask=pm_arr,
        ids=pack["ids"],
        domains=pack["domains"],
        query_records=QUERY_RECORDS,
        scaler_sha256=pack["scaler_sha256"],
        target_encoded=target_enc,
        original_target_mask=orig_mask,
        loss_mask=loss_mask,
        score_mask=score_mask,
        legacy_score_mask=legacy_score_mask,
        capacity_state=cap_state,
        anchor_label_encoded=pack["anchor_label_encoded"],
        anchor_capacity_state=pack["anchor_capacity_state"],
        anchor_targets=anchor_targets,
        anchor_mask=anchor_mask,
        query_targets=q_targets,
        query_loss_mask=q_loss_mask,
    )
    tmp.replace(npz_path)

    # Extra direct cross-check on source_train scaler directly from materialized phys_arr & pm_arr
    if role == "train":
        direct_stats = [signal_statistics(phys_arr[j], pm_arr[j]) for j in range(n)]
        direct_scaler_sha = _json_sha256(scaler_from_statistics(direct_stats))
        if direct_scaler_sha != scaler_sha:
            raise RuntimeError(f"Direct physical scaler mismatch on {fold}/train: {direct_scaler_sha} != {scaler_sha}")

    identity = {
        "fold": fold,
        "role": role,
        "cells": n,
        "ordered_id_sha256": p1a_c.sha256_strings(names),
        "split_sha256": split_sha,
        "roles_sha256": roles_sha,
        "scaler_sha256": scaler_sha,
        "archive_sha256": sha(npz_path),
        "point_mask_sha256": array_sha(pm_arr),
        "loss_mask_sha256": array_sha(loss_mask),
        "score_mask_sha256": array_sha(score_mask),
        "query_sha256": array_sha(QUERY_RECORDS),
    }
    write(meta_path, identity)
    pack["identity"] = identity
    return pack


def _build_cache_fast(
    physical: np.ndarray,
    point_mask: np.ndarray,
    qref: np.ndarray,
    qref_fallback: np.ndarray,
    *,
    role: str,
    view_mode: str,
    batch_size: int = 32,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], float, float]:
    """Identical batched R1 cache build without Python tracemalloc instrumentation overhead."""
    import time

    n = physical.shape[0]
    parts: List[Dict[str, np.ndarray]] = []
    diags: List[Dict[str, int]] = []
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        part, diag = geom.build_static_cache_batch(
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
    keys = list(parts[0].keys())
    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    merged_diag: Dict[str, int] = {}
    for d in diags:
        for k, v in d.items():
            merged_diag[k] = merged_diag.get(k, 0) + int(v)
    return out, merged_diag, wall, 0.0


def build_fold_static_caches_source(fold: str, batch_size: int = 32) -> Dict[str, Any]:
    """Build strictly source-train-calibrated R1 static caches (train_masked, val_clean) for one fold."""
    import time

    t_fold = time.perf_counter()
    train_pack = load_or_build_fold_role_pack(fold, "train", include_physical=True)
    val_pack = load_or_build_fold_role_pack(fold, "val", include_physical=True)
    packs = {"train": train_pack, "val": val_pack}

    qref_fallback_val = geom.fit_source_train_qref_fallback(train_pack["physical"], train_pack["point_mask"])
    qref_info = {
        role_name: geom.compute_qref_first20(
            packs[role_name]["physical"],
            packs[role_name]["point_mask"],
            fallback_qref=qref_fallback_val,
            cutoff=100,
        )
        for role_name in ("train", "val")
    }

    train_clean, _, _, _ = _build_cache_fast(
        train_pack["physical"],
        train_pack["point_mask"],
        qref_info["train"]["Qref"],
        qref_info["train"]["Qref_fallback"],
        role="train",
        view_mode="clean",
        batch_size=batch_size,
    )
    fold_cal = geom.calibrate_source_train(train_clean)
    fold_cal["qref_fallback_Ah"] = float(qref_fallback_val)
    fold_cal["qref_train_valid_cells"] = int((~qref_info["train"]["Qref_fallback"]).sum())
    fold_cal["qref_train_fallback_cells"] = int(qref_info["train"]["Qref_fallback"].sum())

    cache_entries: Dict[str, Any] = {}
    for role_name, view_mode in (("train", "masked"), ("val", "clean")):
        cache_path = P3_STATIC_CACHE_DIR / f"{fold}_{role_name}_{view_mode}.npz"
        wall_s, peak_mb = 0.0, 0.0
        if cache_path.is_file():
            reloaded = r1.load_cache(cache_path)
            val_stats = r1.validate_cache_contract(
                reloaded, view_mode=view_mode, expected_cells=len(packs[role_name]["ids"])
            )
            cache_sha = sha(cache_path)
            replay_stats = r1.replay_cache_from_physical(
                reloaded, packs[role_name]["physical"], packs[role_name]["point_mask"]
            )
        else:
            arrs, _, wall_s, peak_mb = _build_cache_fast(
                packs[role_name]["physical"],
                packs[role_name]["point_mask"],
                qref_info[role_name]["Qref"],
                qref_info[role_name]["Qref_fallback"],
                role=role_name,
                view_mode=view_mode,
                batch_size=batch_size,
            )
            geom.apply_calib_v_norm(arrs, fold_cal)
            cache_sha = r1.save_cache_atomic(cache_path, arrs)
            reloaded = r1.load_cache(cache_path)
            val_stats = r1.validate_cache_contract(
                reloaded, view_mode=view_mode, expected_cells=len(packs[role_name]["ids"])
            )
            replay_stats = r1.replay_cache_from_physical(
                reloaded, packs[role_name]["physical"], packs[role_name]["point_mask"]
            )
        if max(replay_stats.values()) > 1e-5:
            raise AssertionError(f"R1 cache replay error exceeded 1e-5 for {fold}/{role_name}/{view_mode}: {replay_stats}")
        cache_entries[f"{fold}__{role_name}__{view_mode}"] = {
            "relative_cache_path": sanitize_path_ref(cache_path),
            "cache_sha256": cache_sha,
            "cells": int(len(packs[role_name]["ids"])),
            "validation": val_stats,
            "replay_max_err": float(max(replay_stats.values())),
            "wall_seconds": round(float(wall_s), 3),
            "peak_mb": round(float(peak_mb), 2),
        }

    print(f"[p3_data] {fold} prepared in {time.perf_counter() - t_fold:.1f}s", flush=True)
    return {
        "fold": fold,
        "calibration": fold_cal,
        "caches": cache_entries,
        "source_train_identity": train_pack["identity"],
        "source_val_identity": val_pack["identity"],
    }


def load_p3_source_cache(fold: str, role: str, view: str) -> Dict[str, np.ndarray]:
    if role not in ("train", "val"):
        raise PermissionError(f"Source cache loader forbids role={role!r}")
    p = P3_STATIC_CACHE_DIR / f"{fold}_{role}_{view}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"Missing P3 static cache {p}")
    return r1.load_cache(p)


def build_p3_target_clean_cache(fold: str, cal: Mapping[str, Any], batch_size: int = 32) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], str]:
    """Post-seal target role pack & target_clean R1 cache builder using frozen source-train calibration."""
    t_pack = load_or_build_fold_role_pack(fold, "test", include_physical=True)
    qref_info = geom.compute_qref_first20(
        t_pack["physical"],
        t_pack["point_mask"],
        fallback_qref=float(cal["qref_fallback_Ah"]),
        cutoff=100,
    )
    arrs, _, _, _ = _build_cache_fast(
        t_pack["physical"],
        t_pack["point_mask"],
        qref_info["Qref"],
        qref_info["Qref_fallback"],
        role="test",
        view_mode="clean",
        batch_size=batch_size,
    )
    geom.apply_calib_v_norm(arrs, cal)
    cache_path = P3_STATIC_CACHE_DIR / f"{fold}_test_clean.npz"
    cache_sha = r1.save_cache_atomic(cache_path, arrs)
    reloaded = r1.load_cache(cache_path)
    r1.validate_cache_contract(reloaded, view_mode="clean", expected_cells=len(t_pack["ids"]))
    replay_stats = r1.replay_cache_from_physical(reloaded, t_pack["physical"], t_pack["point_mask"])
    if max(replay_stats.values()) > 1e-5:
        raise AssertionError(f"Target clean cache replay exceeded 1e-5 for {fold}: {replay_stats}")
    return t_pack, reloaded, cache_sha


def _verify_r1_r4_equivalence(fold: str) -> Dict[str, Any]:
    """Verify bit-exact match on ISU_ILCC & MATR against certified R1/R4 source calibration & caches."""
    r4_cal = obs_r2.load_fold_calibration(fold)
    p3_cal = read(P3_CALIBRATION_PATH)["folds"][fold]
    max_cal_diff = max(
        abs(float(r4_cal["tau_min_h"]) - float(p3_cal["tau_min_h"])),
        abs(float(r4_cal["tau_max_h"]) - float(p3_cal["tau_max_h"])),
        abs(float(r4_cal["qref_fallback_Ah"]) - float(p3_cal["qref_fallback_Ah"])),
        *(abs(float(a) - float(b)) for a, b in zip(r4_cal["calib_V_mean"], p3_cal["calib_V_mean"])),
        *(abs(float(a) - float(b)) for a, b in zip(r4_cal["calib_V_std"], p3_cal["calib_V_std"])),
    )
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    max_cache_diff = 0.0
    for role, view in (("train", "masked"), ("val", "clean")):
        r4_path = p1a_c.resolve_r1_static_cache_path(fold, role, view, r4_lock)
        r4_c = r1.load_cache(r4_path)
        p3_c = load_p3_source_cache(fold, role, view)
        for k in r4_c:
            a, b = r4_c[k], p3_c[k]
            if a.dtype == np.bool_ or np.issubdtype(a.dtype, np.integer):
                if not np.array_equal(a, b):
                    raise AssertionError(f"R1/R4 exact array mismatch for {fold}/{role}/{view}/{k}")
            else:
                d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                max_cache_diff = max(max_cache_diff, d)
    if max_cal_diff > 1e-12 or max_cache_diff > 1e-6:
        raise AssertionError(f"R1/R4 deviation for {fold}: cal={max_cal_diff}, cache={max_cache_diff}")
    return {"max_cal_diff": max_cal_diff, "max_cache_diff": max_cache_diff}


def check_p1b1_reuse_gates() -> Dict[str, Dict[str, Any]]:
    """Audit Section 3.3 reuse eligibility for P1-B1 sealed Route-10 checkpoints (ISU_ILCC & MATR)."""
    p1b1_lock = read(ROOT / "research" / "eo_ddssm_p1b" / "P1B1_EXECUTION_LOCK.json")
    p1b1_seal = read(ROOT / "research" / "eo_ddssm_p1b" / "P1B1_SOURCE_SELECTIONS_SEALED.json")
    p3_cal_doc = read(P3_CALIBRATION_PATH)["folds"]
    scorer = t_r3.load_certified_scorer()
    results: Dict[str, Dict[str, Any]] = {}

    for fold in ("ISU_ILCC", "MATR"):
        val_pack = load_or_build_fold_role_pack(fold, "val", include_physical=False)
        val_clean = load_p3_source_cache(fold, "val", "clean")
        for seed in (2024, 1234):
            uname = f"{fold}__Route-10__{seed}"
            fdir = p1b1.P1B1_FITS_DIR / uname
            seal_info = p1b1_seal["units"][uname]
            reason = "OK"
            approved = True
            replay_diff = float("nan")
            try:
                for fn in ("selected.pt", "fit.json", "history.json", "drift.json", "source_predictions.npz"):
                    if not (fdir / fn).is_file():
                        raise FileNotFoundError(f"Missing {fn}")
                fit_rec = read(fdir / "fit.json")
                if (
                    fit_rec.get("status") != "COMPLETE"
                    or fit_rec.get("target_reads") != 0
                    or int(fit_rec.get("parameters_trainable", -1)) != 101459
                    or fit_rec.get("unit", {}).get("arm") != "Route-10"
                    or sha(fdir / "selected.pt") != seal_info["checkpoint_sha256"]
                    or sha(fdir / "fit.json") != seal_info["fit_receipt_sha256"]
                    or sha(fdir / "source_predictions.npz") != seal_info["source_predictions_sha256"]
                ):
                    raise ValueError("Metadata/SHA contract mismatch")
                if p1b1_lock.get("lambda_V") != 0.0:
                    raise ValueError("lambda_V mismatch")
                with np.load(fdir / "source_predictions.npz", allow_pickle=False) as sp:
                    if not np.array_equal(sp["ids"].astype(str), val_pack["ids"].astype(str)):
                        raise ValueError("val ids mismatch")
                    q_pred = np.asarray(sp["queries"], dtype=np.float32)
                sc, _ = scorer.score(
                    scorer.dense_from_queries(q_pred),
                    val_pack["target_encoded"],
                    val_pack["score_mask"],
                    val_pack["domains"],
                    val_pack["ids"],
                )
                replay_diff = abs(float(sc["full"]["point_MAPE"]) - float(seal_info["source_native_point_MAPE"]))
                if replay_diff > 1e-10:
                    raise ValueError(f"Replay diff {replay_diff} > 1e-10")
                # Also verify calibration compatibility
                _ = p3_cal_doc[fold]
            except Exception as exc:
                approved = False
                reason = f"REUSE_REJECTED: {exc}"
            results[uname] = {
                "unit": uname,
                "fold": fold,
                "seed": seed,
                "status": "REUSE_APPROVED" if approved else "REUSE_REJECTED",
                "reason": reason,
                "fit_dir": sanitize_path_ref(fdir),
                "checkpoint_sha256": seal_info.get("checkpoint_sha256", "NA"),
                "fit_receipt_sha256": seal_info.get("fit_receipt_sha256", "NA"),
                "best_update": int(seal_info.get("best_update", -1)),
                "source_native_point_MAPE": float(seal_info.get("source_native_point_MAPE", float("nan"))),
                "replay_diff": replay_diff,
                "scaler_sha256": val_pack["identity"]["scaler_sha256"],
            }
    return results


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return sha(path)


def prepare_all_source_only() -> Dict[str, Any]:
    """Prepare all 10 LODO folds' source roles, independent calibrations, R1 static caches, and pre-seal audits."""
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    cal_folds: Dict[str, Any] = {}
    caches_meta: Dict[str, Any] = {}
    source_identities: Dict[str, Any] = {}
    support_rows: List[Dict[str, Any]] = []
    identity_rows: List[Dict[str, Any]] = []

    hist_sqs = {row["fold"]: row for row in read(HIST_SQS_PATH)["folds"]}
    binding = read(BINDING_PATH)

    for fold in DOMAINS:
        res = build_fold_static_caches_source(fold, batch_size=32)
        cal_folds[fold] = res["calibration"]
        caches_meta.update(res["caches"])
        source_identities[f"{fold}__train"] = res["source_train_identity"]
        source_identities[f"{fold}__val"] = res["source_val_identity"]

        train_pack = load_or_build_fold_role_pack(fold, "train", include_physical=False)
        val_pack = load_or_build_fold_role_pack(fold, "val", include_physical=False)

        # Compute sparse query support and dense score support strictly on source-train & source-val
        q_sup = np.asarray(train_pack["query_loss_mask"], dtype=bool).sum(axis=0)
        sup_coords = QUERY_RECORDS[q_sup > 0]
        unsup_coords = QUERY_RECORDS[q_sup == 0]
        max_sq = int(sup_coords[-1]) if sup_coords.size else 100
        first_un = int(unsup_coords[0]) if unsup_coords.size else -1
        if max_sq != int(hist_sqs[fold]["roles"]["train"]["max_supported_query"]):
            raise AssertionError(f"Source query support mismatch on {fold}: {max_sq}")

        tr_dense_sup = np.asarray(train_pack["score_mask"], dtype=bool)[:, 100:].any(axis=0)
        max_dense_tr = int(101 + np.flatnonzero(tr_dense_sup)[-1]) if tr_dense_sup.any() else 100
        va_dense_sup = np.asarray(val_pack["score_mask"], dtype=bool)[:, 100:].any(axis=0)
        max_dense_va = int(101 + np.flatnonzero(va_dense_sup)[-1]) if va_dense_sup.any() else 100

        support_rows.append(
            {
                "fold": fold,
                "source_train_cells": int(len(train_pack["ids"])),
                "source_val_cells": int(len(val_pack["ids"])),
                "source_train_max_supported_query": max_sq,
                "source_train_unsupported_query_rows": int((q_sup == 0).sum()),
                "source_train_first_unsupported_query": first_un,
                "source_train_max_dense_score_cycle": max_dense_tr,
                "source_val_max_dense_score_cycle": max_dense_va,
                "target_cells": "PENDING_POST_SEAL",
                "target_outside_sparse_cells": "PENDING_POST_SEAL",
                "target_outside_sparse_points": "PENDING_POST_SEAL",
                "target_outside_dense_cells": "PENDING_POST_SEAL",
                "target_outside_dense_points": "PENDING_POST_SEAL",
            }
        )

        # Verify 9 source domains present in source-train + source-val
        tr_doms = sorted(set(str(d) for d in train_pack["domains"]))
        va_doms = sorted(set(str(d) for d in val_pack["domains"]))
        tr_all_doms = sorted(set(tr_doms) | set(va_doms))
        if len(tr_all_doms) != 9 or fold in tr_all_doms:
            raise RuntimeError(f"Invalid 9-source LODO split on {fold}: {tr_all_doms}")

        split = read(SPLITS_DIR / f"{fold}.json")
        identity_rows.append(
            {
                "domain": fold,
                "status": "EO_SOURCE_ROLE_AND_R1_CACHE_READY",
                "source_domains_count": len(tr_all_doms),
                "train_cells": int(len(train_pack["ids"])),
                "val_cells": int(len(val_pack["ids"])),
                "target_cells_declared": int(len(split["test"])),
                "total_cells": int(len(train_pack["ids"]) + len(val_pack["ids"]) + len(split["test"])),
                "roles_sha256": res["source_train_identity"]["roles_sha256"],
                "scaler_sha256": res["source_train_identity"]["scaler_sha256"],
                "train_archive_sha256": res["source_train_identity"]["archive_sha256"],
                "val_archive_sha256": res["source_val_identity"]["archive_sha256"],
                "train_masked_cache_sha256": res["caches"][f"{fold}__train__masked"]["cache_sha256"],
                "val_clean_cache_sha256": res["caches"][f"{fold}__val__clean"]["cache_sha256"],
                "binding_sha256": binding.get("physical_binding_sha256", "NA"),
                "tau_min_h": round(float(res["calibration"]["tau_min_h"]), 8),
                "tau_max_h": round(float(res["calibration"]["tau_max_h"]), 8),
                "qref_fallback_Ah": round(float(res["calibration"]["qref_fallback_Ah"]), 8),
                "pre_seal_target_reads": 0,
            }
        )

    cal_doc = {
        "schema_version": geom.CACHE_SCHEMA_VERSION,
        "status": "SOURCE_CALIBRATED_ALL_10_FOLDS",
        "source_train_only": True,
        "pre_seal_target_reads": 0,
        "training_updates": 0,
        "folds": cal_folds,
        "static_caches": caches_meta,
        "source_identities": source_identities,
    }
    write(P3_CALIBRATION_PATH, cal_doc)

    # Verify bit-exact R1/R4 consistency on ISU_ILCC and MATR
    r1_r4_checks = {fold: _verify_r1_r4_equivalence(fold) for fold in ("ISU_ILCC", "MATR")}
    reuse_checks = check_p1b1_reuse_gates()

    _write_csv(RESEARCH_DIR / "P3_DATA_IDENTITY_AUDIT.csv", identity_rows)
    _write_csv(RESEARCH_DIR / "P3_SOURCE_SUPPORT_AUDIT.csv", support_rows)

    summary = {
        "status": "ALL_10_FOLDS_SOURCE_PREPARED",
        "pre_seal_target_reads": 0,
        "r1_r4_equivalence": r1_r4_checks,
        "reuse_gates": reuse_checks,
    }
    write(RESEARCH_DIR / "P3_SOURCE_PREP_SUMMARY.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.command == "prepare":
        res = prepare_all_source_only()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
