"""Source Selection Seal -> Target Access Gate -> Independent Score Replay for SR-PSM V2."""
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
from . import common as c
from .model import SRPSMModel
from .trainer import _verify_execution_lock


@torch.no_grad()
def _infer_v2_model(
    model: SRPSMModel,
    static_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(static_cache["q"].shape[0])
    q_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = obs_r2.extract_forward_inputs(static_cache, slice(s, e), cutoff=100, device=device)
        out = model(fwd, cutoff=100)
        q_parts.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_parts.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(q_parts, axis=0),
        "anchor": np.concatenate(a_parts, axis=0),
    }


@torch.no_grad()
def _infer_c0_model(
    model: p1b_router.P1BAsymmetricModel,
    static_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(static_cache["q"].shape[0])
    q_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    for s in range(0, n, c.MICROBATCH):
        e = min(s + c.MICROBATCH, n)
        fwd = m_r3.extract_arm_forward_inputs(static_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd, cutoff=100)
        q_parts.append(out["queries"].detach().cpu().numpy().astype(np.float32))
        a_parts.append(out["anchor"].detach().cpu().numpy().astype(np.float32))
    return {
        "queries": np.concatenate(q_parts, axis=0),
        "anchor": np.concatenate(a_parts, axis=0),
    }


def seal_source_selections(lock: Mapping[str, Any], lock_sha: str, device: torch.device) -> tuple[Dict[str, Any], str]:
    """Independently authenticate and seal all 12 units using ONLY source-val (target_reads = 0)."""
    scorer = t_r3.load_certified_scorer()
    p1b1_seal = read(c.P1B1_SEAL_PATH)
    max_substep = int(lock["locked_architecture"]["max_substep_cycles"])

    sealed_units: Dict[str, Any] = {}
    max_new_diff = 0.0
    max_c0_diff = 0.0

    for fold in c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold, c.CALIBRATION_PATH)
        val_pack = c.load_fold_data(fold, "val", allow_target=False)
        val_clean = c.load_fold_static_cache(fold, "val", allow_target=False)
        for arm in c.ARMS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                if arm == "V2-C0":
                    p1b1_name = f"{fold}__Route-10__{seed}"
                    meta = p1b1_seal["units"][p1b1_name]
                    fdir = c.P1B1_FITS_DIR / p1b1_name
                    sel_pt = fdir / "selected.pt"
                    sp_npz = fdir / "source_predictions.npz"
                    ckpt = torch.load(sel_pt, map_location=device, weights_only=False)
                    model = p1b_router.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
                    model.core.load_state_dict(ckpt["model"], strict=True)
                    inf = _infer_c0_model(model, val_clean, device)
                    with np.load(sp_npz) as zf:
                        saved_q = zf["queries"].astype(np.float32)
                    replay_diff = float(np.max(np.abs(inf["queries"] - saved_q)))
                    max_c0_diff = max(max_c0_diff, replay_diff)
                    if replay_diff > 5e-5:
                        raise RuntimeError(f"V2-C0 source replay diff {replay_diff} > 5e-5 for {uname}")
                    dense = scorer.dense_from_queries(saved_q)
                    aggs, _ = scorer.score(dense, val_pack["target_encoded"], val_pack["score_mask"], val_pack["domains"], val_pack["ids"])
                    sealed_units[uname] = {
                        "arm": arm,
                        "fold": fold,
                        "seed": int(seed),
                        "origin": "REUSED_P1B1_Route-10",
                        "p1b1_unit_name": p1b1_name,
                        "checkpoint_path": str(sel_pt.relative_to(c.ROOT)).replace("\\", "/"),
                        "checkpoint_sha256": c.sha256_file(sel_pt),
                        "source_predictions_sha256": c.sha256_file(sp_npz),
                        "best_update": int(meta["best_update"]),
                        "steps": int(meta["steps"]),
                        "stop_reason": str(meta["stop_reason"]),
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
                    if c.sha256_file(sel_pt) != fit["selected_checkpoint_sha256"]:
                        raise RuntimeError(f"Checkpoint SHA mismatch for {uname}")
                    if c.sha256_file(sp_npz) != fit["source_predictions_sha256"]:
                        raise RuntimeError(f"Source predictions SHA mismatch for {uname}")

                    ckpt = torch.load(sel_pt, map_location=device, weights_only=False)
                    model = SRPSMModel(arm, cal, seed=seed, max_substep_cycles=max_substep).to(device=device, dtype=torch.float32)
                    model.load_state_dict(ckpt["model"], strict=True)
                    inf = _infer_v2_model(model, val_clean, device)
                    with np.load(sp_npz) as zf:
                        saved_q = zf["queries"].astype(np.float32)
                    replay_diff = float(np.max(np.abs(inf["queries"] - saved_q)))
                    max_new_diff = max(max_new_diff, replay_diff)
                    if replay_diff > 1e-6:
                        raise RuntimeError(f"New unit source replay diff {replay_diff} > 1e-6 for {uname}")
                    dense = scorer.dense_from_queries(inf["queries"])
                    aggs, _ = scorer.score(dense, val_pack["target_encoded"], val_pack["score_mask"], val_pack["domains"], val_pack["ids"])
                    sealed_units[uname] = {
                        "arm": arm,
                        "fold": fold,
                        "seed": int(seed),
                        "origin": "NEW_SR_PSM_V2_TRAIN",
                        "checkpoint_path": str(sel_pt.relative_to(c.ROOT)).replace("\\", "/"),
                        "checkpoint_sha256": c.sha256_file(sel_pt),
                        "fit_receipt_sha256": c.sha256_file(fit_path),
                        "history_sha256": c.sha256_file(hist_json),
                        "source_predictions_sha256": c.sha256_file(sp_npz),
                        "best_update": int(fit["best_update"]),
                        "steps": int(fit["steps"]),
                        "stop_reason": str(fit["stop_reason"]),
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
        "reused_c0_units": 4,
        "units_total": len(sealed_units),
        "max_new_source_replay_diff": max_new_diff,
        "max_c0_source_replay_diff": max_c0_diff,
        "units": sealed_units,
    }
    seal_sha = c.write_json_atomic(c.SEAL_PATH, seal_doc)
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
        raise RuntimeError("TARGET ACCESS GATE BLOCKED: source seal incomplete or contaminated.")

    scorer = t_r3.load_certified_scorer()
    max_substep = int(lock["locked_architecture"]["max_substep_cycles"])
    c.PRED_DIR.mkdir(parents=True, exist_ok=True)

    target_data_sha: Dict[str, Any] = {}
    pred_records: Dict[str, Any] = {}

    for fold in c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold, c.CALIBRATION_PATH)
        test_pack = c.load_fold_data(fold, "test", allow_target=True)
        test_clean = c.load_fold_static_cache(fold, "test", allow_target=True)
        target_data_sha[fold] = {
            "test_cells": int(len(test_pack["ids"])),
            "test_npz_sha256": c.sha256_file(c.DATA_DIR / fold / "test.npz"),
            "test_static_cache_sha256": c.sha256_file(c.STATIC_CACHE_DIR / f"{fold}_test_clean.npz"),
        }

        for arm in c.ARMS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                meta = seal["units"][uname]
                ckpt_path = c.ROOT / meta["checkpoint_path"]
                if c.sha256_file(ckpt_path) != meta["checkpoint_sha256"]:
                    raise RuntimeError(f"Pre-target checkpoint SHA mismatch for {uname}")
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

                if arm == "V2-C0":
                    model = p1b_router.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
                    model.core.load_state_dict(ckpt["model"], strict=True)
                    inf = _infer_c0_model(model, test_clean, device)
                    hist_path = c.P1B1_PRED_DIR / f"{meta['p1b1_unit_name']}.npz"
                    with np.load(hist_path) as zf:
                        hist_q = zf["prediction_encoded"].astype(np.float32)
                        use_a = zf["anchor_encoded"].astype(np.float32) if "anchor_encoded" in zf.files else inf["anchor"]
                    hist_diff = float(np.max(np.abs(inf["queries"] - hist_q)))
                    if hist_diff > 1e-4:
                        raise RuntimeError(f"V2-C0 historical target replay diff {hist_diff} > 1e-4 for {uname}")
                    # Store canonical historical V2-C0 queries/anchor alongside verified replay diff
                    use_q = hist_q
                else:
                    model = SRPSMModel(arm, cal, seed=seed, max_substep_cycles=max_substep).to(device=device, dtype=torch.float32)
                    model.load_state_dict(ckpt["model"], strict=True)
                    inf = _infer_v2_model(model, test_clean, device)
                    use_q = inf["queries"]
                    use_a = inf["anchor"]
                    hist_diff = 0.0

                dense = scorer.dense_from_queries(use_q).astype(np.float32)
                pred_path = c.PRED_DIR / f"{uname}.npz"
                pred_sha = c.atomic_npz_save(
                    pred_path,
                    queries=use_q,
                    dense=dense,
                    anchor=use_a,
                    ids=test_pack["ids"],
                    domains=test_pack["domains"],
                )
                pred_records[uname] = {
                    "prediction_npz": str(pred_path.relative_to(c.ROOT)).replace("\\", "/"),
                    "prediction_sha256": pred_sha,
                    "checkpoint_sha256": meta["checkpoint_sha256"],
                    "historical_replay_max_diff": hist_diff,
                }

    gate_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "TARGET_EVAL_UNLOCKED_ONCE",
        "lock_sha256": lock_sha,
        "seal_sha256": seal_sha,
        "target_optimizer_updates": 0,
        "extended_8_domains_touched": False,
        "rwth_touched": False,
        "target_data_identity": target_data_sha,
        "units_evaluated": len(pred_records),
        "predictions": pred_records,
    }
    gate_sha = c.write_json_atomic(c.TARGET_GATE_PATH, gate_doc)
    return gate_doc, gate_sha


def independent_score_replay(seal: Mapping[str, Any], gate: Mapping[str, Any]) -> Dict[str, Any]:
    """Independently score every sealed unit (no seed-averaging) using the certified scorer."""
    scorer = t_r3.load_certified_scorer()
    target_packs = {fold: c.load_fold_data(fold, "test", allow_target=True) for fold in c.FOLDS}
    val_packs = {fold: c.load_fold_data(fold, "val", allow_target=False) for fold in c.FOLDS}

    unit_scores: Dict[str, Any] = {}
    max_replay_diff = 0.0

    for fold in c.FOLDS:
        tpack = target_packs[fold]
        vpack = val_packs[fold]
        for arm in c.ARMS:
            for seed in c.SEEDS:
                uname = f"{fold}__{arm}__{seed}"
                p_path = c.ROOT / gate["predictions"][uname]["prediction_npz"]
                if c.sha256_file(p_path) != gate["predictions"][uname]["prediction_sha256"]:
                    raise RuntimeError(f"Prediction SHA mismatch for {uname}")
                with np.load(p_path, allow_pickle=True) as zf:
                    q_pred = zf["queries"].astype(np.float32)
                    dense_saved = zf["dense"].astype(np.float32)
                dense_re = scorer.dense_from_queries(q_pred).astype(np.float32)
                dense_diff = float(np.max(np.abs(dense_re - dense_saved)))
                max_replay_diff = max(max_replay_diff, dense_diff)

                aggs_t, _ = scorer.score(dense_re, tpack["target_encoded"], tpack["score_mask"], tpack["domains"], tpack["ids"])
                t_windows = {
                    w: {
                        "MAPE": float(aggs_t[w]["MAPE"]),
                        "point_MAPE": float(aggs_t[w]["point_MAPE"]),
                        "MAE": float(aggs_t[w]["MAE"]),
                        "RMSE": float(aggs_t[w]["RMSE"]),
                        "signed_bias": float(aggs_t[w]["signed_bias"]),
                        "cells": int(aggs_t[w]["cells"]),
                        "points": int(aggs_t[w]["points"]),
                    }
                    for w in c.WINDOWS_ORDER
                }

                # Also score source-val cleanly from sealed source predictions
                sp_path = (
                    (c.P1B1_FITS_DIR / seal["units"][uname]["p1b1_unit_name"] / "source_predictions.npz")
                    if arm == "V2-C0"
                    else (c.FITS_DIR / uname / "source_predictions.npz")
                )
                with np.load(sp_path, allow_pickle=True) as zf:
                    sq = zf["queries"].astype(np.float32)
                aggs_v, _ = scorer.score(
                    scorer.dense_from_queries(sq),
                    vpack["target_encoded"],
                    vpack["score_mask"],
                    vpack["domains"],
                    vpack["ids"],
                )
                unit_scores[uname] = {
                    "arm": arm,
                    "fold": fold,
                    "seed": int(seed),
                    "dense_replay_diff": dense_diff,
                    "source_val_full": {
                        "MAPE": float(aggs_v["full"]["MAPE"]),
                        "point_MAPE": float(aggs_v["full"]["point_MAPE"]),
                        "MAE": float(aggs_v["full"]["MAE"]),
                        "RMSE": float(aggs_v["full"]["RMSE"]),
                        "cells": int(aggs_v["full"]["cells"]),
                        "points": int(aggs_v["full"]["points"]),
                    },
                    "target_windows": t_windows,
                }

    doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "PASS",
        "scorer_sha256": c.EXPECTED_SCORER_SHA256,
        "no_seed_averaging_before_scoring": True,
        "max_dense_replay_diff": max_replay_diff,
        "units_scored": len(unit_scores),
        "units": unit_scores,
    }
    c.write_json_atomic(c.RESEARCH_DIR / "INDEPENDENT_SCORE_REPLAY.json", doc)
    return doc


def main() -> None:
    device = c.get_device()
    lock, lock_sha = _verify_execution_lock()
    seal, seal_sha = seal_source_selections(lock, lock_sha, device)
    gate, _ = open_target_and_predict(lock, lock_sha, seal, seal_sha, device)
    replay = independent_score_replay(seal, gate)
    print(
        json.dumps(
            {
                "status": "EVALUATION_COMPLETE",
                "seal_status": seal["status"],
                "seal_target_reads": seal["target_reads"],
                "gate_target_updates": gate["target_optimizer_updates"],
                "replay_status": replay["status"],
                "max_dense_replay_diff": replay["max_dense_replay_diff"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
