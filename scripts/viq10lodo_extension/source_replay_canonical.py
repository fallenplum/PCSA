"""Canonical source-only restore batching for the sealed 180-unit evaluation.

The original selected-checkpoint restore, source assertions, target prediction
and tolerance remain the frozen implementations. A process-local wrapper only
replays native source validation with its sealed training-validation microbatch.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import shutil
import time

from . import common as e

REPAIR_LOCK = e.REPORT / "EVALUATION_REPLAY_REPAIR_LOCK.json"
TARGET_MICROBATCH = 8
FLOW_SOURCE_MICROBATCH = 8
NATIVE_SOURCE_RULE = "sealed_fit.configuration.microbatch"
RESTORE_ATOL = 2e-6
RESTORE_RTOL = 1e-5
CODE_RELATIVE = "scripts/viq10lodo_extension/source_replay_canonical.py"


def require(condition, code):
    if not condition:
        raise RuntimeError(code)


def verify_repair_lock():
    lock = e.read(REPAIR_LOCK)
    require(lock["status"] == "SOURCE_CANONICAL_REPLAY_REPAIR_LOCKED", "REPLAY_REPAIR_LOCK_REQUIRED")
    require(lock["base_execution_lock_sha256"] == e.sha(e.base.REPORT / "EXPERIMENT_LOCK.json")
            and lock["extension_execution_lock_sha256"] == e.sha(e.REPORT / "EXPERIMENT_LOCK.json")
            and lock["code_sha256"][CODE_RELATIVE] == e.sha(Path(__file__)), "REPLAY_REPAIR_CODE_OR_BASE_LOCK_CHANGED")
    require(lock["base_source_selection_seal_sha256"] == e.sha(e.base.PUBLIC / "SOURCE_SELECTIONS_SEALED.json")
            and lock["extension_source_selection_seal_sha256"] == e.sha(e.PUBLIC / "SOURCE_SELECTIONS_SEALED.json"),
            "REPLAY_REPAIR_SOURCE_SEAL_CHANGED")
    require(lock["native_source_microbatch_rule"] == NATIVE_SOURCE_RULE
            and lock["flow_source_microbatch"] == FLOW_SOURCE_MICROBATCH
            and lock["target_microbatch"] == TARGET_MICROBATCH
            and lock["restore_tolerance"] == dict(absolute_encoded=RESTORE_ATOL, relative=RESTORE_RTOL)
            and lock["new_training_fits"] == 0, "REPLAY_REPAIR_PROTOCOL_CHANGED")
    return lock


def origin_modules(origin):
    require(origin in ("base", "extension"), "REGISTERED_REPLAY_ORIGIN_REQUIRED")
    package = "scripts.viq10lodo" if origin == "base" else "scripts.viq10lodo_extension"
    return (e.base if origin == "base" else e,
            importlib.import_module(package + ".evaluate"),
            importlib.import_module(package + ".run_unit"))


def canonical_source_microbatch(common, unit, fit):
    if unit["arm"] in common.FLOW_ARMS:
        return FLOW_SOURCE_MICROBATCH
    require(unit["arm"] in common.NATIVE_ARMS, "REGISTERED_NATIVE_REPLAY_ARM_REQUIRED")
    value = fit["configuration"]["microbatch"]
    require(type(value) is int and value > 0
            and value == common.configurations()[unit["arm"]]["microbatch"],
            "SEALED_NATIVE_VALIDATION_MICROBATCH_REQUIRED")
    return value


def preserve_prior_attempt(common, origin, unit):
    """Retain prior public failure/runtime bytes before normal run_unit writes."""
    directory = e.PRIVATE / "evaluation_replay_repair_v1" / "attempts" / origin / unit["name"] / str(time.time_ns())
    rows = {}
    for label, path in (
        ("public_failure", common.PUBLIC / "failures" / (unit["name"] + "_evaluate.json")),
        ("public_runtime", common.PUBLIC / "runtime_actual" / (unit["name"] + "_evaluate.json")),
        ("private_runtime", common.PRIVATE / "runtime_actual" / (unit["name"] + "_evaluate.json")),
    ):
        if not path.is_file():
            continue
        destination = directory / (label + ".json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        rows[label] = dict(sha256=e.sha(destination), bytes=destination.stat().st_size)
    log = common.PRIVATE / "logs" / (unit["name"] + "_evaluate.log")
    e.write(directory / "PRIOR_ATTEMPT.json", dict(origin=origin, unit=unit, retained=rows,
        original_log_offset=log.stat().st_size if log.is_file() else None,
        new_optimizer_updates=0, source_seals_rewritten=False))


def run(origin, name):
    # This combined gate precedes model restore and every dataset entry point.
    e.verify_source_seal()
    verify_repair_lock()
    common, evaluation, run_unit = origin_modules(origin)
    matches = [unit for unit in common.units() if unit["name"] == name]
    require(len(matches) == 1, "REGISTERED_EVALUATION_UNIT_REQUIRED")
    unit = matches[0]
    require(evaluation.RESTORE_ATOL == RESTORE_ATOL and evaluation.RESTORE_RTOL == RESTORE_RTOL,
            "FROZEN_SOURCE_RESTORE_TOLERANCE_REQUIRED")
    original = evaluation.source_prediction
    records = []
    preserve_prior_attempt(common, origin, unit)
    def source_prediction(current, network, fit, binding, checks, *, device="cuda", microbatch=8):
        require(current == unit, "REPLAY_UNIT_IDENTITY_CHANGED")
        canonical = canonical_source_microbatch(common, current, fit)
        result = original(current, network, fit, binding, checks, device=device, microbatch=canonical)
        records.append(dict(status="SOURCE_CANONICAL_RESTORE_VERIFIED", origin=origin, unit=unit,
            canonical_source_microbatch=canonical, original_requested_source_microbatch=microbatch,
            target_microbatch=TARGET_MICROBATCH, native_source_microbatch_rule=NATIVE_SOURCE_RULE,
            selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
            source_restore_differences=result[1], source_inference_cost=result[2],
            restore_tolerance=dict(absolute_encoded=RESTORE_ATOL, relative=RESTORE_RTOL),
            repair_lock_sha256=e.sha(REPAIR_LOCK), source_selection_changed=False,
            selected_weights_changed=False, new_optimizer_updates=0))
        return result
    evaluation.source_prediction = source_prediction
    try:
        # The original eval_one keeps its default8 for target and cached receipts.
        result = run_unit.run(unit, "evaluate")
    finally:
        evaluation.source_prediction = original
        if records:
            e.write(e.PUBLIC / "canonical_source_verification" / origin / (name + ".json"), records[-1])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", choices=("base", "extension"), required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    result = run(args.origin, args.name)
    print("CANONICAL_EVALUATION_COMPLETE", args.origin, args.name, result["status"], flush=True)


if __name__ == "__main__":
    main()
