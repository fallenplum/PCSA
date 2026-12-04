"""Source Selection Seal -> Target Access Gate -> Independent Score Replay for OC-Mamba V3."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Mapping

import numpy as np
import torch

from scripts.eo_ddssm_p1b import router as p1b_router
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import read
from scripts.sr_psm_v2 import common as v2_c
from . import common as c
from .model import OCMambaV3Model
from .trainer import verify_execution_lock


@torch.no_grad()
def _infer_v3_model(
    model: OCMambaV3Model,
    static_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(static_cache["q"].shape[0])
    q_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    a0_parts: List[np.ndarray] = []
    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = obs_r2.extract_forward_inputs(static_cache, slice(s, e), cutoff=100, device=device)
        out = model(fwd, cutoff=100)
        q_parts.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_parts.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        a0_parts.append(out["a0"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(q_parts, axis=0),
        "anchor": np.concatenate(a_parts, axis=0),
        "a0": np.concatenate(a0_parts, axis=0),
    }


@torch.no_grad()
def _infer_a0_model(
    model: p1b_router.P1BAsymmetricModel,
    static_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(static_cache["q"].shape[0])
    q_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    a0_parts: List[np.ndarray] = []
    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = m_r3.extract_arm_forward_inputs(static_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd, cutoff=100)
        q_parts.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_parts.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
        a0_parts.append(out["a0"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(q_parts, axis=0),
        "anchor": np.concatenate(a_parts, axis=0),
        "a0": np.concatenate(a0_parts, axis=0),
    }


def seal_source_selections(lock: Mapping[str, Any], lock_sha: str, device: torch.device) -> tuple[Dict[str, Any], str]:
    """Independently authenticate and seal all 12 units using ONLY source-val (target_reads = 0)."""
    scorer = t_r3.load_certified_scorer()
    sealed_units: Dict[str, Any] = {}
    max_new_diff = 0.0
    max_a0_diff = 0.0

    for fold in c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
        val_pack = v2_c.load_fold_data(fold, "val", allow_target=False)
        val_clean = v2_c.load_fold_static_cache(fold, "val", allow_target=False)
        for arm in c.ARMS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                r10_meta = c.get_r10_checkpoint_meta(fold, seed)
                if arm == "V3-A0":
                    meta = r10_meta["meta"]
                    sel_pt = r10_meta["checkpoint_path"]
                    sp_npz = r10_meta["source_predictions_path"]
                    ckpt = torch.load(sel_pt, map_location=device, weights_only=False)
                    model = p1b_router.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
                    model.core.load_state_dict(ckpt["model"], strict=True)
                    inf = _infer_a0_model(model, val_clean, device)
                    with np.load(sp_npz) as zf:
                        saved_q = zf["queries"].astype(np.float32)
                    replay_diff = float(np.max(np.abs(inf["queries"] - saved_q)))
                    max_a0_diff = max(max_a0_diff, replay_diff)
                    if replay_diff > 5e-5:
                        raise RuntimeError(f"V3-A0 source replay diff {replay_diff} > 5e-5 for {uname}")
                    dense = scorer.dense_from_queries(saved_q)
                    aggs, _ = scorer.score(dense, val_pack["target_encoded"], val_pack["score_mask"], val_pack["domains"], val_pack["ids"])
                    sealed_units[uname] = {
                        "arm": arm,
                        "fold": fold,
                        "seed": int(seed),
                        "origin": "REUSED_P1B1_Route-10",
                        "p1b1_unit_name": r10_meta["p1b1_unit_name"],
                        "checkpoint_path": str(sel_pt.relative_to(v2_c.ROOT)).replace("\\", "/"),
                        "checkpoint_sha256": r10_meta["checkpoint_sha256"],
                        "source_predictions_sha256": r10_meta["source_predictions_sha256"],
                        "best_update": int(meta["best_update"]),
                        "steps": int(meta["steps"]),
                        "stop_reason": str(meta["stop_reason"]),
                        "selection_metric": "full_K100_native_point_weighted_MAPE",
                        "independent_source_replay_diff": replay_diff,
                        "source_val_point_MAPE": float(aggs["full"]["point_MAPE"]),
                        "source_val_macro_MAPE": float(aggs["full"]["MAPE"]),
                    }
                else:
                    fdir = c.FITS_DIR / uname
                    fit_path = fdir / "fit.json"
                    sel_pt = fdir / "selected.pt"
                    sp_npz = fdir / "source_predictions.npz"
                    hist_json = fdir / "history.json"
                    if not fit_path.is_file():
                        raise FileNotFoundError(f"Missing fit.json for {uname}")
                    fit = read(fit_path)
                    if fit.get("status") != "COMPLETE" or fit.get("lock_sha256") != lock_sha:
                        raise RuntimeError(f"Invalid fit status/lock for {uname}")
                    if int(fit.get("target_reads", -1)) != 0:
                        raise RuntimeError(f"Target leakage detected in fit receipt for {uname}")
                    if not fit.get("frozen_anchor_unchanged", False):
                        raise RuntimeError(f"Frozen anchor check failed for {uname}")
                    if v2_c.sha256_file(sel_pt) != fit["selected_checkpoint_sha256"]:
                        raise RuntimeError(f"Checkpoint SHA mismatch for {uname}")
                    if v2_c.sha256_file(sp_npz) != fit["source_predictions_sha256"]:
                        raise RuntimeError(f"Source predictions SHA mismatch for {uname}")

                    ckpt = torch.load(sel_pt, map_location=device, weights_only=False)
                    if ckpt.get("r10_checkpoint_sha256") != r10_meta["checkpoint_sha256"]:
                        raise RuntimeError(f"Route-10 hash mismatch in {uname}")
                    model = OCMambaV3Model(arm, cal, r10_meta["checkpoint_path"], seed=seed).to(device=device, dtype=torch.float32)
                    model.load_trainable_state_dict(ckpt["trainable_model"])
                    inf = _infer_v3_model(model, val_clean, device)
                    with np.load(sp_npz) as zf:
                        saved_q = zf["queries"].astype(np.float32)
                    replay_diff = float(np.max(np.abs(inf["queries"] - saved_q)))
                    max_new_diff = max(max_new_diff, replay_diff)
                    if replay_diff > 5e-5:
                        raise RuntimeError(f"New unit source replay diff {replay_diff} > 5e-5 for {uname}")
                    dense = scorer.dense_from_queries(inf["queries"])
                    aggs, _ = scorer.score(dense, val_pack["target_encoded"], val_pack["score_mask"], val_pack["domains"], val_pack["ids"])
                    sealed_units[uname] = {
                        "arm": arm,
                        "fold": fold,
                        "seed": int(seed),
                        "origin": "NEW_OC_MAMBA_V3_TRAIN",
                        "r10_checkpoint_sha256": r10_meta["checkpoint_sha256"],
                        "checkpoint_path": str(sel_pt.relative_to(v2_c.ROOT)).replace("\\", "/"),
                        "checkpoint_sha256": v2_c.sha256_file(sel_pt),
                        "fit_receipt_sha256": v2_c.sha256_file(fit_path),
                        "history_sha256": v2_c.sha256_file(hist_json),
                        "source_predictions_sha256": v2_c.sha256_file(sp_npz),
                        "best_update": int(fit["best_update"]),
                        "steps": int(fit["steps"]),
                        "stop_reason": str(fit["stop_reason"]),
                        "selection_metric": "full_K100_native_point_weighted_MAPE",
                        "independent_source_replay_diff": replay_diff,
                        "source_val_point_MAPE": float(aggs["full"]["point_MAPE"]),
                        "source_val_macro_MAPE": float(aggs["full"]["MAPE"]),
                    }

    seal_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "ALL_12_SOURCE_SELECTED",
        "lock_sha256": lock_sha,
        "scorer_sha256": c.EXPECTED_SCORER_SHA256,
        "target_reads": 0,
        "new_trained_units": 8,
        "reused_a0_units": 4,
        "units_total": len(sealed_units),
        "max_new_source_replay_diff": max_new_diff,
        "max_a0_source_replay_diff": max_a0_diff,
        "units": sealed_units,
    }
    seal_sha = c.write_strict_json_atomic(c.SEAL_PATH, seal_doc)
    return seal_doc, seal_sha


def open_target_and_predict(
    lock: Mapping[str, Any],
    lock_sha: str,
    seal: Mapping[str, Any],
    seal_sha: str,
    device: torch.device,
) -> tuple[Dict[str, Any], str]:
    """Open dev target roles ONCE strictly after ALL_12_SOURCE_SELECTED, zero optimizer updates."""
    if seal.get("status") != "ALL_12_SOURCE_SELECTED" or int(seal.get("target_reads", -1)) != 0:
        raise RuntimeError("TARGET ACCESS GATE BLOCKED: source seal incomplete.")

    scorer = t_r3.load_certified_scorer()
    c.PRED_DIR.mkdir(parents=True, exist_ok=True)
    target_data_sha: Dict[str, Any] = {}
    pred_records: Dict[str, Any] = {}

    for fold in c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold, v2_c.CALIBRATION_PATH)
        test_pack = v2_c.load_fold_data(fold, "test", allow_target=True)
        test_clean = v2_c.load_fold_static_cache(fold, "test", allow_target=True)
        target_data_sha[fold] = {
            "test_data_sha256": v2_c.sha256_file(v2_c.DATA_DIR / fold / "test.npz"),
            "test_cache_sha256": v2_c.sha256_file(v2_c.STATIC_CACHE_DIR / f"{fold}_test_clean.npz"),
            "cells": int(len(test_pack["ids"])),
        }
        for arm in c.ARMS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                umeta = seal["units"][uname]
                r10_meta = c.get_r10_checkpoint_meta(fold, seed)
                ckpt_path = v2_c.ROOT / umeta["checkpoint_path"]
                if v2_c.sha256_file(ckpt_path) != umeta["checkpoint_sha256"]:
                    raise RuntimeError(f"Checkpoint SHA changed before target eval on {uname}")

                t0 = time.perf_counter()
                if arm == "V3-A0":
                    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                    model = p1b_router.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
                    model.core.load_state_dict(ckpt["model"], strict=True)
                    inf = _infer_a0_model(model, test_clean, device)
                else:
                    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                    model = OCMambaV3Model(arm, cal, r10_meta["checkpoint_path"], seed=seed).to(device=device, dtype=torch.float32)
                    model.load_trainable_state_dict(ckpt["trainable_model"])
                    inf = _infer_v3_model(model, test_clean, device)
                eval_sec = time.perf_counter() - t0

                dense = scorer.dense_from_queries(inf["queries"]).astype(np.float32)
                if not (np.isfinite(dense).all() and np.isfinite(inf["anchor"]).all()):
                    raise FloatingPointError(f"Nonfinite target predictions for {uname}")

                out_npz = c.PRED_DIR / f"{uname}.npz"
                out_sha = v2_c.atomic_npz_save(
                    out_npz,
                    queries=inf["queries"],
                    dense=dense,
                    anchor=inf["anchor"],
                    a0=inf["a0"],
                    ids=test_pack["ids"],
                )
                aggs, _ = scorer.score(dense, test_pack["target_encoded"], test_pack["score_mask"], test_pack["domains"], test_pack["ids"])
                pred_records[uname] = {
                    "arm": arm,
                    "fold": fold,
                    "seed": int(seed),
                    "prediction_path": str(out_npz.relative_to(v2_c.ROOT)).replace("\\", "/"),
                    "prediction_sha256": out_sha,
                    "eval_seconds": round(eval_sec, 3),
                    "target_full_macro_MAPE": float(aggs["full"]["MAPE"]),
                    "target_full_point_MAPE": float(aggs["full"]["point_MAPE"]),
                }

    gate_doc = {
        "spec_version": c.SPEC_VERSION,
        "gate_status": "OPENED_ONCE_AFTER_SOURCE_SELECTION_SEAL",
        "lock_sha256": lock_sha,
        "source_selections_sealed_sha256": seal_sha,
        "target_optimizer_updates": 0,
        "rwth_or_extended_domains_accessed": False,
        "allowed_target_folds": list(c.FOLDS),
        "target_data_sha": target_data_sha,
        "predictions": pred_records,
    }
    gate_sha = c.write_strict_json_atomic(c.TARGET_GATE_PATH, gate_doc)

    # Independent replay verification
    replay_units: Dict[str, Any] = {}
    max_replay_diff = 0.0
    for fold in c.FOLDS:
        tpack = v2_c.load_fold_data(fold, "test", allow_target=True)
        for arm in c.ARMS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                pmeta = pred_records[uname]
                with np.load(v2_c.ROOT / pmeta["prediction_path"], allow_pickle=True) as zf:
                    dense = zf["dense"].astype(np.float32)
                aggs, _ = scorer.score(dense, tpack["target_encoded"], tpack["score_mask"], tpack["domains"], tpack["ids"])
                diff = abs(float(aggs["full"]["MAPE"]) - pmeta["target_full_macro_MAPE"])
                max_replay_diff = max(max_replay_diff, diff)
                replay_units[uname] = {
                    "macro_MAPE": float(aggs["full"]["MAPE"]),
                    "point_MAPE": float(aggs["full"]["point_MAPE"]),
                    "replay_diff": diff,
                }
    c.write_strict_json_atomic(
        c.RESEARCH_DIR / "INDEPENDENT_SCORE_REPLAY.json",
        {
            "spec_version": c.SPEC_VERSION,
            "scorer_sha256": c.EXPECTED_SCORER_SHA256,
            "target_access_gate_sha256": gate_sha,
            "max_replay_diff": max_replay_diff,
            "units": replay_units,
        },
    )
    return gate_doc, gate_sha


def main() -> None:
    lock, lock_sha = verify_execution_lock()
    device = v2_c.get_device()
    seal, seal_sha = seal_source_selections(lock, lock_sha, device)
    gate, _ = open_target_and_predict(lock, lock_sha, seal, seal_sha, device)
    print(json.dumps({
        "status": "SEAL_AND_TARGET_REPLAY_COMPLETE",
        "max_new_source_replay_diff": seal["max_new_source_replay_diff"],
        "max_a0_source_replay_diff": seal["max_a0_source_replay_diff"],
        "target_summary": {k: v["target_full_macro_MAPE"] for k, v in gate["predictions"].items()},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
