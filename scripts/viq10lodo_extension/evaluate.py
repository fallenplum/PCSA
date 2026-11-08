"""Strict selected-checkpoint recovery and jointly sealed extension scoring."""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch

from . import common as c
from .io import archive_prediction, predict
from scripts.common_flow_state_encoder_factorial.evaluate import (
    check_cohort, copy_authenticated, load_archive, score_archive,
)
from scripts.mamba_flow_fair_confirmation.replay import Checks
from scripts.signal_only_4lodo_epo.train import state_hash


RESTORE_ATOL = 2e-6
RESTORE_RTOL = 1e-5


def math_flags():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _initialized_model(unit):
    from .model import initialized_model
    return initialized_model(unit)


def load_selected(unit, device="cuda"):
    if unit not in c.units() or unit["action"] != "new_train" or unit["arm"] not in c.NATIVE_ARMS:
        raise ValueError("UNREGISTERED_EXTENSION_EVALUATION_UNIT")
    math_flags()
    fit = c.read(c.PUBLIC / "fits" / (unit["name"] + ".json"))
    checkpoint_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    if fit["status"] != "COMPLETE" or fit["unit"] != unit or fit["new_fit"] is not True:
        raise ValueError("SELECTED_EXTENSION_FIT_NOT_COMPLETE")
    if fit["lock_sha256"] != c.sha(c.REPORT / "EXPERIMENT_LOCK.json"):
        raise ValueError("NEW_FIT_LOCK_IDENTITY_MISMATCH")
    if fit.get("configuration") != c.configurations()[unit["arm"]]:
        raise ValueError("NEW_FIT_CONFIGURATION_IDENTITY_MISMATCH")
    if c.sha(checkpoint_path) != fit["selected_checkpoint_sha256"]:
        raise ValueError("SELECTED_CHECKPOINT_IDENTITY_MISMATCH")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["unit"] != unit or checkpoint["lock_sha256"] != fit["lock_sha256"]:
        raise ValueError("NEW_CHECKPOINT_EXECUTION_IDENTITY_MISMATCH")
    if checkpoint["configuration"] != fit["configuration"]:
        raise ValueError("SELECTED_CHECKPOINT_CONFIGURATION_MISMATCH")
    if int(checkpoint["state"]["update"]) != int(fit["selected_update"]):
        raise ValueError("SELECTED_UPDATE_IDENTITY_MISMATCH")
    if int(fit["selected_update"]) <= 0:
        raise ValueError("UPDATE_ZERO_CHECKPOINT_INELIGIBLE")
    network, metadata = _initialized_model(unit)
    if not bool(getattr(network, "native_output", False)):
        raise ValueError("EXTENSION_NATIVE_OUTPUT_UNIT_REQUIRED")
    initial_sha = state_hash(network.state_dict())
    if (checkpoint["initial_state_sha256"] != initial_sha
            or fit["initial_state_sha256"] != initial_sha):
        raise ValueError("SELECTED_INITIALIZER_IDENTITY_MISMATCH")
    network.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    return network.to(device).eval(), fit, metadata, None


def output_receipt(path, pack, label, checks):
    archive = load_archive(path)
    check_cohort(archive, pack)
    if "original_target_mask" in archive:
        np.testing.assert_array_equal(archive["original_target_mask"], pack["original_target_mask"])
    scores, cells = score_archive(archive, checks, label)
    c.write(path.with_name(path.stem + "_cells.json"), cells)
    return dict(scoring=scores, cells=len(pack["ids"]), archive_sha256=c.sha(path),
        scaler_sha256=str(pack["scaler_sha256"]), query_records_sha256=hashlib.sha256(
            np.ascontiguousarray(pack["query_records"]).tobytes()).hexdigest())


def _prediction_differences(actual, reference):
    differences = {}
    for field in ("queries", "learned_anchor", "prediction"):
        np.testing.assert_allclose(actual[field], reference[field], atol=RESTORE_ATOL,
                                   rtol=RESTORE_RTOL, err_msg="SELECTED_RESTORE_" + field)
        differences[field + "_maximum_encoded_difference"] = float(np.max(np.abs(actual[field] - reference[field])))
    return differences


def source_prediction(unit, network, fit, binding, checks, *, device="cuda", microbatch=8):
    if binding is not None:
        raise ValueError("EXTENSION_REUSE_BINDING_FORBIDDEN")
    pack = c.load_data(unit["fold"], "val", include_reference=False)
    path = c.PRIVATE / "evaluations" / unit["name"] / "source.npz"
    original = c.PRIVATE / "fits" / unit["name"] / "source_validation.npz"
    digest = fit["validation_archive_sha256"]
    if c.sha(original) != digest:
        raise ValueError("SELECTED_SOURCE_ARCHIVE_IDENTITY_MISMATCH")
    reference = load_archive(original)
    check_cohort(reference, pack)
    output = predict(network, pack, device=device, microbatch=microbatch)
    differences = _prediction_differences(output, reference)
    copy_authenticated(original, path, digest)
    block = output_receipt(path, pack, unit["name"] + "/source", checks)
    checks.compare(block["scoring"], fit["source_validation"], unit["name"] + "/selected_source_receipt")
    return block, differences, dict(network.last_inference_cost)


def eval_one(unit, *, device="cuda", microbatch=8):
    c.verify_lock()
    c.verify_source_seal()
    if unit not in c.units() or unit["action"] != "new_train":
        raise ValueError("UNREGISTERED_EXTENSION_EVALUATION_UNIT")
    lock_sha = c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
    seal_sha = c.sha(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json")
    receipt_path = c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
    selected_path = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    if receipt_path.exists():
        prior = c.read(receipt_path)
        if (prior["status"] != "COMPLETE" or prior["unit"] != unit
                or prior["lock_sha256"] != lock_sha or prior["source_selection_seal_sha256"] != seal_sha):
            raise ValueError("CACHED_EVALUATION_IDENTITY_MISMATCH")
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
        unit, network, fit, binding, checks, device=device, microbatch=microbatch)
    # The common wrapper verifies the combined source seal before base loads test.
    pack = c.load_data(unit["fold"], "test", include_reference=False)
    target_path = c.PRIVATE / "evaluations" / unit["name"] / "target.npz"
    output = predict(network, pack, device=device, microbatch=microbatch)
    target_cost = dict(network.last_inference_cost)
    archive_prediction(target_path, output, pack)
    target = output_receipt(target_path, pack, unit["name"] + "/target", checks)
    result = dict(status="COMPLETE", unit=unit, lock_sha256=lock_sha,
        source_selection_seal_sha256=seal_sha, base_lock_sha256=c.BASE_LOCK_SHA256,
        selected_checkpoint_sha256=fit["selected_checkpoint_sha256"], selected_update=fit["selected_update"],
        reused_selected_checkpoint=False, canonical_archives_reused=False,
        source_validation_archive_preserved=True, target_used_for_selection=False,
        new_optimizer_updates=0, outputs={"source": source, "target": target},
        source_restore_replay=source_replay, target_restore_replay=None,
        restore_tolerance={"absolute_encoded": RESTORE_ATOL, "relative": RESTORE_RTOL},
        source_inference_cost=source_cost, target_inference_cost=target_cost,
        independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
        parameters=metadata.get("parameters", sum(p.numel() for p in network.parameters())),
        seconds=time.perf_counter() - started)
    c.write(receipt_path, result)
    return result
