"""Selected-checkpoint restoration and source-sealed uniform dense evaluation."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from scripts.viq10lodo_official_mamba import common as c
from scripts.viq10lodo_official_mamba.io import archive_prediction, predict
from scripts.common_flow_state_encoder_factorial.evaluate import (
    check_cohort, copy_authenticated, load_archive, score_archive,
)
from scripts.mamba_flow_fair_confirmation.replay import Checks


RESTORE_ATOL = 2e-6
RESTORE_RTOL = 1e-5


def math_flags():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _initialized_model(unit):
    from scripts.viq10lodo_official_mamba.model import initialized_model
    return initialized_model(unit)


def _reuse_binding(unit):
    binding = dict(c.read(c.PRIVATE / "REUSE_BINDINGS.json")[unit["name"]])
    for key in ("selected_path", "source_archive", "target_archive", "fit_receipt_path"):
        binding[key] = c.resolve(binding[key])
    for path_key, hash_key in (
        ("selected_path", "selected_checkpoint_sha256"),
        ("source_archive", "source_archive_sha256"),
        ("target_archive", "target_archive_sha256"),
        ("fit_receipt_path", "fit_receipt_sha256"),
    ):
        if path_key == "target_archive":
            # Its bytes are first inspected in the sealed target phase.
            if not isinstance(binding[hash_key], str):
                raise ValueError("MISSING_REUSE_TARGET_IDENTITY")
            continue
        if c.sha(binding[path_key]) != binding[hash_key]:
            raise ValueError("REUSE_IDENTITY_MISMATCH_" + path_key)
    return binding


def load_selected(unit, device="cuda"):
    if unit not in c.units():
        raise ValueError("UNREGISTERED_EVALUATION_UNIT")
    math_flags()
    binding = None
    if unit["action"] == "new_train":
        fit = c.read(c.PUBLIC / "fits" / (unit["name"] + ".json"))
        checkpoint_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
        if fit["lock_sha256"] != c.sha(c.REPORT / "EXPERIMENT_LOCK.json"):
            raise ValueError("NEW_FIT_LOCK_IDENTITY_MISMATCH")
        if "configuration" not in fit:
            raise ValueError("NEW_FIT_CONFIGURATION_MISSING")
    elif unit["action"] == "reuse":
        binding = _reuse_binding(unit)
        checkpoint_path = binding["selected_path"]
        fit = c.read(binding["fit_receipt_path"])
    else:
        raise ValueError("UNREGISTERED_UNIT_ACTION")
    if fit["status"] != "COMPLETE":
        raise ValueError("SELECTED_FIT_NOT_COMPLETE")
    if c.sha(checkpoint_path) != fit["selected_checkpoint_sha256"]:
        raise ValueError("SELECTED_CHECKPOINT_IDENTITY_MISMATCH")
    if binding is not None and fit["selected_checkpoint_sha256"] != binding["selected_checkpoint_sha256"]:
        raise ValueError("REUSED_CHECKPOINT_RECEIPT_MISMATCH")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if unit["action"] == "new_train":
        if checkpoint["unit"] != unit or checkpoint["lock_sha256"] != fit["lock_sha256"]:
            raise ValueError("NEW_CHECKPOINT_EXECUTION_IDENTITY_MISMATCH")
    else:
        expected_unit = binding.get("old_unit")
        if expected_unit is not None:
            if checkpoint["unit"] != expected_unit:
                raise ValueError("REUSED_CHECKPOINT_OLD_UNIT_MISMATCH")
        else:
            expected_arm = "SR-111" if unit["arm"] == "SR-111" else "PM16"
            identity = checkpoint["unit"]
            if (identity["fold"], identity["seed"], identity["arm"]) != (unit["fold"], unit["seed"], expected_arm):
                raise ValueError("REUSED_CHECKPOINT_TASK_IDENTITY_MISMATCH")
    if int(checkpoint["state"]["update"]) != int(fit["selected_update"]):
        raise ValueError("SELECTED_UPDATE_IDENTITY_MISMATCH")
    network, metadata = _initialized_model(unit)
    network.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    return network.to(device).eval(), fit, metadata, binding


def output_receipt(path, pack, label, checks):
    archive = load_archive(path)
    check_cohort(archive, pack)
    if "original_target_mask" in archive:
        np.testing.assert_array_equal(archive["original_target_mask"], pack["original_target_mask"])
    scores, cells = score_archive(archive, checks, label)
    c.write(path.with_name(path.stem + "_cells.json"), cells)
    return {
        "scoring": scores,
        "cells": len(pack["ids"]),
        "archive_sha256": c.sha(path),
        "scaler_sha256": str(pack["scaler_sha256"]),
        "query_records_sha256": hashlib.sha256(np.ascontiguousarray(pack["query_records"]).tobytes()).hexdigest(),
    }


def _prediction_differences(actual, reference):
    differences = {}
    for field in ("queries", "learned_anchor", "prediction"):
        np.testing.assert_allclose(actual[field], reference[field], atol=RESTORE_ATOL,
                                   rtol=RESTORE_RTOL, err_msg="SELECTED_RESTORE_" + field)
        differences[field + "_maximum_encoded_difference"] = float(np.max(np.abs(actual[field] - reference[field])))
    return differences


def source_prediction(unit, network, fit, binding, checks, *, device="cuda", microbatch=8):
    pack = c.load_data(unit["fold"], "val", include_reference=unit["arm"] == "SR-111")
    path = c.PRIVATE / "evaluations" / unit["name"] / "source.npz"
    if unit["action"] == "new_train":
        original = c.PRIVATE / "fits" / unit["name"] / "source_validation.npz"
        digest = fit["validation_archive_sha256"]
    else:
        original, digest = binding["source_archive"], binding["source_archive_sha256"]
    if c.sha(original) != digest:
        raise ValueError("SELECTED_SOURCE_ARCHIVE_IDENTITY_MISMATCH")
    reference = load_archive(original)
    check_cohort(reference, pack)
    output = predict(network, pack, device=device, microbatch=microbatch)
    differences = _prediction_differences(output, reference)
    copy_authenticated(original, path, digest)
    block = output_receipt(path, pack, unit["name"] + "/source", checks)
    if "source_validation" in fit:
        checks.compare(block["scoring"], fit["source_validation"], unit["name"] + "/selected_source_receipt")
    return block, differences, dict(network.last_inference_cost)


def eval_one(unit, *, device="cuda", microbatch=8):
    c.verify_lock()
    c.verify_source_seal()
    if unit not in c.units():
        raise ValueError("UNREGISTERED_EVALUATION_UNIT")
    lock_sha = c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
    seal_sha = c.sha(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json")
    receipt_path = c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
    if receipt_path.exists():
        prior = c.read(receipt_path)
        if (prior["status"] != "COMPLETE" or prior["unit"] != unit
                or prior["lock_sha256"] != lock_sha or prior["source_selection_seal_sha256"] != seal_sha):
            raise ValueError("CACHED_EVALUATION_IDENTITY_MISMATCH")
        selected_path = (c.PRIVATE / "fits" / unit["name"] / "selected.pt"
                         if unit["action"] == "new_train" else _reuse_binding(unit)["selected_path"])
        if c.sha(selected_path) != prior["selected_checkpoint_sha256"]:
            raise ValueError("CACHED_SELECTED_CHECKPOINT_IDENTITY_MISMATCH")
        for role in ("source", "target"):
            if c.sha(c.PRIVATE / "evaluations" / unit["name"] / (role + ".npz")) != prior["outputs"][role]["archive_sha256"]:
                raise ValueError("CACHED_EVALUATION_ARCHIVE_IDENTITY_MISMATCH")
        return prior
    started = time.perf_counter()
    checks = Checks()
    network, fit, metadata, binding = load_selected(unit, device=device)
    source, source_replay, source_cost = source_prediction(
        unit, network, fit, binding, checks, device=device, microbatch=int(c.configurations()[unit["arm"]]["microbatch"]))
    # No target pack, target arrays or target weight interventions precede this.
    # Authenticate the already frozen portable target pack via c.load_data.
    pack = c.load_data(unit["fold"], "test", include_reference=unit["arm"] == "SR-111")
    target_path = c.PRIVATE / "evaluations" / unit["name"] / "target.npz"
    output = predict(network, pack, device=device, microbatch=microbatch)
    target_cost = dict(network.last_inference_cost)
    target_replay = None
    if unit["action"] == "reuse":
        digest = binding["target_archive_sha256"]
        if c.sha(binding["target_archive"]) != digest:
            raise ValueError("REUSED_TARGET_ARCHIVE_IDENTITY_MISMATCH")
        reference = load_archive(binding["target_archive"])
        check_cohort(reference, pack)
        target_replay = _prediction_differences(output, reference)
        copy_authenticated(binding["target_archive"], target_path, digest)
    else:
        archive_prediction(target_path, output, pack)
    target = output_receipt(target_path, pack, unit["name"] + "/target", checks)
    result = {
        "status": "COMPLETE",
        "unit": unit,
        "lock_sha256": lock_sha,
        "source_selection_seal_sha256": seal_sha,
        "selected_checkpoint_sha256": fit["selected_checkpoint_sha256"],
        "selected_update": fit["selected_update"],
        "reused_selected_checkpoint": unit["action"] == "reuse",
        "canonical_archives_reused": unit["action"] == "reuse",
        "source_validation_archive_preserved": True,
        "target_used_for_selection": False,
        "new_optimizer_updates": 0,
        "outputs": {"source": source, "target": target},
        "source_restore_replay": source_replay,
        "target_restore_replay": target_replay,
        "restore_tolerance": {"absolute_encoded": RESTORE_ATOL, "relative": RESTORE_RTOL},
        "source_inference_cost": source_cost,
        "target_inference_cost": target_cost,
        "independent_checks": checks.count,
        "maximum_scoring_difference": checks.maximum_absolute_difference,
        "parameters": metadata.get("parameters", sum(p.numel() for p in network.parameters())),
        "seconds": time.perf_counter() - started,
    }
    c.write(receipt_path, result)
    return result
