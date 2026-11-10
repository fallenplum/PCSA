"""Full source-candidate replay and gated unified target evaluation.

Every saved candidate array is independently rescored. Selected weights are
freshly restored and source predictions must agree before target inputs are
loaded. Target access requires all210 completed, sealed source selections.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from . import common as c
from . import io
from . import train_native as training
from .model import initialized_model
from .numerical_compat_execution import initialize_for_evaluation, verify_fit_numerical_compatibility
from scripts.mamba_flow_fair_confirmation.replay import Checks, independent_scores, interpolate
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import state_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_archive(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def cohort_checks(archive, pack):
    for key in io.ARCHIVE_FIELDS:
        np.testing.assert_array_equal(archive[key], pack[key])
    require(archive["queries"].shape == (len(pack["ids"]), 128), "ARCHIVE_QUERY_GEOMETRY")
    require(archive["learned_anchor"].shape == (len(pack["ids"]),), "ARCHIVE_ANCHOR_GEOMETRY")
    require(np.isfinite(archive["queries"]).all() and np.isfinite(archive["learned_anchor"]).all(),
            "NONFINITE_ARCHIVED_PREDICTION")
    np.testing.assert_array_equal(archive["prediction"], interpolate(archive["queries"]))


def independent_score(archive, checks, label):
    scores, cells = independent_scores(archive, return_cells=True)
    actual, actual_cells = metrics.score(archive["prediction"], archive["target_encoded"],
                                         archive["score_mask"], archive["domains"], archive["ids"])
    checks.compare(actual, scores, label + "/independent_scores")
    checks.compare(actual_cells, cells, label + "/independent_cells")
    return scores, cells


def canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def authenticated_reuse(unit, receipt):
    """Authenticate source evidence only, without opening any target archive."""
    require(receipt["status"] == "AUTHENTICATED_REUSE", "EXPECTED_AUTHENTICATED_REUSE_STATUS")
    require(unit["arm"] in ("CPMLP-VIQ", "iTransformer-VIQ", "PatchTST-VIQ", "TimeMixerPP-VIQ")
            and unit["seed"] == 2024, "ONLY_THE_40_REGISTERED_2024_VALID_NATIVE_UNITS_MAY_REUSE")
    name = unit["name"]
    authentication = c.read(c.PUBLIC / "SOURCE_REUSE_AUTHENTICATION.json")
    entry = authentication["entries"][name]
    binding = c.read(c.PRIVATE / "REUSE_BINDINGS.json")[name]
    require(entry["status"] == "PASS"
            and entry["all_saved_candidates_independently_replayed"] is True
            and entry["historical_selected_source_restore_certified"] is True
            and int(entry["validation_snapshots_replayed"]) > 0,
            "REUSE_SOURCE_CERTIFICATION_INCOMPLETE")
    entry_sha = canonical_json_sha256(entry)
    require(receipt["source_authentication_entry_sha256"] == entry_sha,
            "REUSE_SOURCE_AUTHENTICATION_ENTRY_CHANGED")
    if "source_authentication_file_sha256" in receipt:
        require(receipt["source_authentication_file_sha256"] ==
                c.sha(c.PUBLIC / "SOURCE_REUSE_AUTHENTICATION.json"), "REUSE_AGGREGATE_AUTHENTICATION_CHANGED")
    fit_path = Path(binding["original_fit_receipt_path"])
    require(c.sha(fit_path) == entry["original_fit_receipt_sha256"], "REUSE_ORIGINAL_FIT_RECEIPT_CHANGED")
    original = c.read(fit_path)
    require(original["status"] == "COMPLETE"
            and original["selected_checkpoint_sha256"] == entry["selected_checkpoint_sha256"]
            and original["history_sha256"] == entry["history_sha256"]
            and receipt["selected_checkpoint_sha256"] == entry["selected_checkpoint_sha256"],
            "REUSE_ORIGINAL_SELECTED_OR_HISTORY_IDENTITY_CHANGED")
    if "original_validation_archive_sha256" in entry:
        require(original["validation_archive_sha256"] == entry["original_validation_archive_sha256"],
                "REUSE_ORIGINAL_VALIDATION_ARCHIVE_IDENTITY_CHANGED")
    if "old_unit" in binding:
        require(original["unit"] == binding["old_unit"], "REUSE_ORIGINAL_UNIT_CHANGED")
    require(original["unit"]["arm"] == unit["arm"]
            and original["unit"]["fold"] == unit["fold"]
            and original["unit"]["seed"] == unit["seed"], "REUSE_TASK_COORDINATES_CHANGED")
    if "original_evaluation_receipt_path" in binding:
        require(c.sha(Path(binding["original_evaluation_receipt_path"])) ==
                entry["original_evaluation_receipt_sha256"], "REUSE_ORIGINAL_RESTORE_RECEIPT_CHANGED")
    source_path = Path(binding["source_archive_path"])
    require(c.sha(source_path) == entry["source_archive_sha256"], "REUSE_SOURCE_ARCHIVE_CHANGED")
    # The selected/history files may be retained on the authorized local disk.
    # Their identities are bound to the completed full-source audit entry.
    # No duplicate server transfer or new selected-weight forward is asserted.
    return entry, binding, original, entry_sha


def verified_source_replay(unit, fit_receipt):
    """Require the complete source-only evaluator receipt before target release."""
    path = c.PUBLIC / "source_replay_receipts" / (unit["name"] + ".json")
    replay = c.read(path)
    require(replay["status"] == "COMPLETE_SOURCE_ONLY"
            and replay["unit"] == unit
            and replay["target_scored"] is False
            and replay["target_used_for_selection"] is False
            and replay["new_optimizer_updates"] == 0
            and set(replay["outputs"]) == {"source"},
            "COMPLETE_SOURCE_ONLY_REPLAY_REQUIRED_" + unit["name"])
    fit_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    require(replay["fit_receipt_sha256"] == c.sha(fit_path)
            and replay["lock_sha256"] == fit_receipt["lock_sha256"]
            and replay["lock_sha256"] == c.sha(c.arm_lock_path(unit["arm"]))
            and replay["selected_checkpoint_sha256"] == fit_receipt["selected_checkpoint_sha256"]
            and replay["evaluator_sha256"] == c.sha(Path(__file__)),
            "SOURCE_REPLAY_EXECUTION_IDENTITY_CHANGED_" + unit["name"])
    require(replay["independent_checks"] > 0
            and math.isfinite(replay["maximum_scoring_difference"]),
            "SOURCE_REPLAY_INDEPENDENT_CHECKS_MISSING_" + unit["name"])
    compatibility, _ = verify_fit_numerical_compatibility(unit, fit_receipt)
    require(replay.get("metadata", {}).get("numcompat") == compatibility,
            "SOURCE_REPLAY_FULL_NUMERICAL_COMPATIBILITY_CHANGED_" + unit["name"])
    if fit_receipt["status"] == "AUTHENTICATED_REUSE":
        entry, binding, _, entry_sha = authenticated_reuse(unit, fit_receipt)
        require(replay.get("execution_kind") == "AUTHENTICATED_REUSE"
                and replay["source_authentication_entry_sha256"] == entry_sha
                and replay["validation_snapshots_replayed"] == entry["validation_snapshots_replayed"],
                "REUSED_SOURCE_REPLAY_CERTIFICATION_CHANGED_" + unit["name"])
        archive_path = Path(binding["source_archive_path"])
    else:
        require(replay["validation_snapshots_replayed"] == fit_receipt["epochs_completed"]
                and replay["maximum_restored_all_prediction_encoded_difference"] <= 1e-10,
                "NEW_SOURCE_REPLAY_CANDIDATES_OR_RESTORE_INCOMPLETE_" + unit["name"])
        archive_path = c.PRIVATE / "evaluations" / unit["name"] / "source.npz"
    require(c.sha(archive_path) == replay["outputs"]["source"]["archive_sha256"],
            "SOURCE_REPLAY_ARCHIVE_CHANGED_" + unit["name"])
    return replay, c.sha(path)


def eval_reused(unit, receipt, device, source_only, seal_sha):
    """Score certified historical arrays in place, without claiming a new restore."""
    began = time.perf_counter()
    checks = Checks()
    entry, binding, original, entry_sha = authenticated_reuse(unit, receipt)
    source = c.load_data(unit["fold"], "val", include_reference=False)
    source_archive = load_archive(Path(binding["source_archive_path"]))
    cohort_checks(source_archive, source)
    source_scores, source_cells = independent_score(source_archive, checks, unit["name"] + "/reused_source")
    checks.compare(source_scores, original["source_validation"], "historical_source_scores_after_native_fix")
    outputs = {"source": dict(scoring=source_scores, cells=len(source["ids"]),
                               archive_sha256=entry["source_archive_sha256"], archive_reused_in_place=True,
                               archive_binding_key="source_archive_path", scaler_sha256=str(source["scaler_sha256"]))}
    c.write(c.PRIVATE / "evaluations" / unit["name"] / "source_cells.json", source_cells)
    if not source_only:
        verify_all_source_gate()
        # This is the first target-archive access in the reuse path. The target
        # digest was carried as opaque metadata until every source fit sealed.
        target_path = Path(binding["target_archive_path"])
        require(c.sha(target_path) == binding["target_archive_sha256"], "REUSED_TARGET_ARCHIVE_CHANGED")
        if "target_archive_sha256" in entry:
            require(entry["target_archive_sha256"] == binding["target_archive_sha256"],
                    "REUSED_TARGET_BINDING_IDENTITY_CHANGED")
        else:
            require("original_evaluation_receipt_path" in binding,
                    "REUSED_TARGET_REQUIRES_AUTHENTICATED_HASH_OR_ORIGINAL_EVALUATION_RECEIPT")
            historical_evaluation = c.read(Path(binding["original_evaluation_receipt_path"]))
            require(historical_evaluation["outputs"]["target"]["archive_sha256"] ==
                    binding["target_archive_sha256"], "REUSED_TARGET_ORIGINAL_RECEIPT_IDENTITY_CHANGED")
        target = c.load_data(unit["fold"], "test", include_reference=False)
        archive = load_archive(target_path)
        cohort_checks(archive, target)
        scores, cells = independent_score(archive, checks, unit["name"] + "/reused_target")
        c.write(c.PRIVATE / "evaluations" / unit["name"] / "target_cells.json", cells)
        outputs["target"] = dict(scoring=scores, cells=len(target["ids"]),
                                  archive_sha256=binding["target_archive_sha256"], archive_reused_in_place=True,
                                  archive_binding_key="target_archive_path", scaler_sha256=str(target["scaler_sha256"]))
    result = dict(status="COMPLETE_SOURCE_ONLY" if source_only else "COMPLETE", unit=unit,
                  execution_kind="AUTHENTICATED_REUSE", lock_sha256=receipt["lock_sha256"],
                  source_selection_seal_sha256=seal_sha,
                  fit_receipt_sha256=c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")),
                  source_authentication_entry_sha256=entry_sha,
                  source_authentication_file_sha256=c.sha(c.PUBLIC / "SOURCE_REUSE_AUTHENTICATION.json"),
                  original_fit_receipt_sha256=entry["original_fit_receipt_sha256"],
                  selected_checkpoint_sha256=entry["selected_checkpoint_sha256"],
                  history_sha256=entry["history_sha256"],
                  original_validation_archive_sha256=original["validation_archive_sha256"],
                  evaluator_sha256=c.sha(Path(__file__)), outputs=outputs,
                  metadata={"numcompat": None},
                  validation_snapshots_replayed=entry["validation_snapshots_replayed"],
                  validation_snapshot_model_forward_calls=0, fresh_selected_forward_calls_this_process=0,
                  candidate_replay_scope="all historical saved source arrays independently audited this round in authentication entry",
                  restored_prediction_check=("historical selected source fresh restore certified by original canonical receipt "
                                             "+ full source history independently audited this round"),
                  selected_checkpoint_local_retained=True, selected_checkpoint_copied_to_server_for_this_eval=False,
                  independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
                  target_used_for_selection=False, target_scored=not source_only, new_optimizer_updates=0,
                  seconds=time.perf_counter() - began)
    folder = "source_replay_receipts" if source_only else "evaluation_receipts"
    destination = c.PUBLIC / folder / (unit["name"] + ".json")
    if destination.exists():
        previous = c.read(destination)
        for role in outputs:
            require(previous["outputs"][role]["archive_sha256"] == outputs[role]["archive_sha256"],
                    "REUSED_REPEATED_EVALUATION_ARCHIVE_CHANGED")
        result["prior_evaluation_receipt_sha256"] = c.sha(destination)
        c.write(c.PRIVATE / "evaluations" / unit["name"] / ("previous_receipt_" + str(time.time_ns()) + ".json"), previous)
    c.write(destination, result)
    return result


def verify_all_source_gate():
    seal = c.verify_source_seal()
    require(len(c.units()) == len(seal["units"]) == 210, "ALL_210_SOURCE_SELECTIONS_REQUIRED")
    for unit in c.units():
        receipt = c.read(c.PUBLIC / "fits" / (unit["name"] + ".json"))
        require(receipt["status"] in ("COMPLETE", "AUTHENTICATED_REUSE") and receipt["unit"] == unit
                and receipt["target_scored"] is False and receipt["selected_update"] > 0,
                "SEALED_SOURCE_FIT_NOT_COMPLETE_" + unit["name"])
        if receipt["status"] == "AUTHENTICATED_REUSE":
            authenticated_reuse(unit, receipt)
        replay, replay_sha = verified_source_replay(unit, receipt)
        require(seal["units"][unit["name"]]["source_replay_receipt_sha256"] == replay_sha
                and seal["units"][unit["name"]]["source_archive_sha256"] ==
                replay["outputs"]["source"]["archive_sha256"],
                "SEALED_SOURCE_REPLAY_RECEIPT_CHANGED_" + unit["name"])
    return c.sha(c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json")


def seal_all_source():
    rows = {}
    require(len(c.units()) == 210, "EXPECTED_210_REGISTERED_SOURCE_UNITS")
    for unit in c.units():
        c.verify_lock(unit["arm"])
        path = c.PUBLIC / "fits" / (unit["name"] + ".json")
        receipt = c.read(path)
        root = c.PRIVATE / "fits" / unit["name"]
        require(receipt["status"] in ("COMPLETE", "AUTHENTICATED_REUSE") and receipt["unit"] == unit
                and receipt["target_scored"] is False and receipt["selected_update"] > 0,
                "INCOMPLETE_SOURCE_UNIT_" + unit["name"])
        require(receipt["lock_sha256"] == c.sha(c.arm_lock_path(unit["arm"])), "FIT_LOCK_MISMATCH")
        reuse_entry_sha = None
        if receipt["status"] == "AUTHENTICATED_REUSE":
            entry, _, _, reuse_entry_sha = authenticated_reuse(unit, receipt)
            source_archive_sha = entry["source_archive_sha256"]
        else:
            for relative, field in (("selected.pt", "selected_checkpoint_sha256"),
                                    ("source_validation.npz", "validation_archive_sha256"),
                                    ("history.json", "history_sha256")):
                require(c.sha(root / relative) == receipt[field], "SOURCE_ARTIFACT_CHANGED_" + relative)
            source_archive_sha = receipt["validation_archive_sha256"]
        replay, replay_sha = verified_source_replay(unit, receipt)
        rows[unit["name"]] = {"receipt_sha256": c.sha(path),
                               "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"],
                               "selected_fit_source_archive_sha256": source_archive_sha,
                               "source_archive_sha256": replay["outputs"]["source"]["archive_sha256"],
                               "source_replay_receipt_sha256": replay_sha,
                               "source_authentication_entry_sha256": reuse_entry_sha,
                               "execution_kind": receipt["status"],
                               "lock_sha256": receipt["lock_sha256"]}
    seal = {"status": "ALL_210_SOURCE_SELECTED", "target_scored": False, "units": rows,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "seal_scope": "all210 source fits and complete source-only replay receipts authenticated before target release"}
    destination = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
    if destination.exists():
        prior = c.read(destination)
        require(prior["units"] == rows and prior["target_scored"] is False, "EXISTING_SOURCE_SEAL_CHANGED")
        return prior
    c.write(destination, seal)
    return seal


def replay_steps(root, unit, receipt, pack, checks):
    files = sorted((root / "steps").glob("attempt_*.json"))
    require(len(files) == receipt["attempts"], "SOURCE_STEP_RECEIPT_COUNT_CHANGED")
    arrays = training.source_arrays(pack, unit["arm"])
    config = receipt["configuration"]
    effective = int(config["effective_batch"])
    microbatch = int(config["microbatch"])
    count = len(pack["raw"])
    epoch = cursor = 0
    order = None
    updates = samples = successful_samples = skips = 0
    for attempt, path in enumerate(files, 1):
        require(path.name == f"attempt_{attempt:07d}.json", "SOURCE_STEP_SEQUENCE_GAP")
        row = c.read(path)
        current_epoch = int(row["epoch"])
        if current_epoch != epoch:
            require(current_epoch == epoch + 1, "SOURCE_STEP_EPOCH_GAP")
            if epoch:
                remaining = count - cursor
                require(remaining == 0 or (config.get("drop_last", False) and remaining < effective),
                        "SOURCE_EPOCH_ENDED_WITH_UNEXPECTED_UNVISITED_INPUTS")
            epoch, cursor = current_epoch, 0
            order = np.random.default_rng(np.random.SeedSequence(
                [int(unit["seed"]), epoch, 20261108])).permutation(count)
        batch = order[cursor:cursor + effective]
        require(len(batch) > 0 and (not config.get("drop_last", False) or len(batch) == effective),
                "SOURCE_UNREGISTERED_PARTIAL_BATCH")
        denominators = training.batch_denominators(arrays, batch)
        finite = bool(row["gradient_finite"])
        updates += int(finite)
        skips += int(not finite)
        samples += len(batch)
        successful_samples += len(batch) * int(finite)
        cursor += len(batch)
        expected = dict(unit_name=unit["name"], epoch=epoch, attempt=attempt, update=updates,
                        cursor_after=cursor, samples=len(batch), denominators=denominators,
                        loss_counts=denominators,
                        forward_microbatches=math.ceil(len(batch) / microbatch), target_scored=False)
        checks.compare({key: row[key] for key in expected}, expected, unit["name"] + "/step")
        if "batch_indices_sha256" in row:
            require(row["batch_indices_sha256"] == hashlib.sha256(np.ascontiguousarray(batch).tobytes()).hexdigest(),
                    "SOURCE_BATCH_COORDINATE_HASH_CHANGED")
    checks.compare(updates, receipt["successful_updates"], "source_total_updates")
    checks.compare(skips, receipt["amp_skips"], "source_total_skips")
    checks.compare(samples, receipt["sample_presentations"], "source_total_samples")
    checks.compare(successful_samples, receipt["successful_sample_presentations"], "source_total_successful_samples")
    checks.compare(epoch, receipt["epochs_completed"], "source_total_epochs")
    return {"attempts_verified": len(files), "successful_updates_verified": updates,
            "sample_presentations_verified": samples,
            "shuffle_scope": "frozen algorithm and full-batch support replay; coordinate hashes checked when recorded",
            "drop_last": bool(config.get("drop_last", False))}


def replay_history(root, unit, receipt, pack, checks):
    require(c.sha(root / "history.json") == receipt["history_sha256"], "SOURCE_HISTORY_HASH_CHANGED")
    history = c.read(root / "history.json")
    require(bool(history) and len(history) == receipt["epochs_completed"], "SOURCE_HISTORY_COUNT_CHANGED")
    config = receipt["configuration"]
    best, selected_epoch, selected_update, stale = math.inf, None, None, 0
    stopped = False
    plateau = None
    if config.get("scheduler") == "ReduceLROnPlateau":
        from .official_models.rul_mamba import build_scheduler
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([parameter], lr=float(config["learning_rate"]))
        plateau = build_scheduler(optimizer)
    previous_update = previous_attempt = 0
    maximum_epoch = int(config["train_epochs"])
    for number, row in enumerate(history, 1):
        require(not stopped and row["epoch"] == number and number <= maximum_epoch,
                "SOURCE_CONTINUED_AFTER_REGISTERED_STOP")
        require(previous_update <= row["update"] and previous_attempt < row["attempt"],
                "SOURCE_VALIDATION_UPDATE_OR_ATTEMPT_REVERSED")
        relative = Path(row["compact_validation_path"])
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()), "SOURCE_CANDIDATE_PATH_OUTSIDE_FIT")
        require(c.sha(path) == row["compact_validation_sha256"], "SOURCE_CANDIDATE_HASH_CHANGED")
        archive = load_archive(path)
        archive["prediction"] = interpolate(archive["queries"])
        archive.update({key: pack[key] for key in io.ARCHIVE_FIELDS})
        cohort_checks(archive, pack)
        scores, _ = independent_score(archive, checks, unit["name"] + "/candidate" + str(number))
        checks.compare(scores, row["source_validation"], "saved_source_candidate_score")
        value = float(scores["full"]["point_MAPE"])
        improved = value < best - 1e-12
        if improved:
            best, selected_epoch, selected_update, stale = value, number, row["update"], 0
        else:
            stale += 1
        checks.compare(row["selected"], improved, "source_selection_decision")
        checks.compare(row["stale"], stale, "source_selection_stale")
        checks.compare(row["best_epoch"], selected_epoch, "source_selection_best_epoch")
        scheduler = config.get("scheduler", "constant")
        base_lr = float(config["learning_rate"])
        if scheduler == "type1":
            next_lr = base_lr * 0.5 ** max(number - 1, 0)
        elif scheduler == "StepLR":
            next_lr = base_lr * 0.5 ** (number // 20)
        elif plateau is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                plateau.step(value)
            next_lr = float(optimizer.param_groups[0]["lr"])
        else:
            next_lr = base_lr
        checks.compare(row["learning_rate_next_epoch"], [next_lr], "source_scheduler")
        stopped = ((stale >= int(config["patience"]) and number >= int(config.get("least_epochs", 0)))
                   or number >= maximum_epoch)
        previous_update, previous_attempt = row["update"], row["attempt"]
    require(stopped and selected_update > 0, "SOURCE_HISTORY_HAS_NO_REGISTERED_STOP_OR_POSITIVE_SELECTED_UPDATE")
    checks.compare(selected_epoch, receipt["selected_epoch"], "receipt_selected_epoch")
    checks.compare(selected_update, receipt["selected_update"], "receipt_selected_update")
    checks.compare(previous_update, receipt["successful_updates"], "receipt_final_updates")
    checks.compare(previous_attempt, receipt["attempts"], "receipt_final_attempts")
    checks.compare(best, receipt["source_validation"]["full"]["point_MAPE"], "receipt_selected_value")
    return len(history)


def eval_one(unit, device="cuda", source_only=False):
    c.verify_lock(unit["arm"])
    seal_sha = None if source_only else verify_all_source_gate()
    lock_sha = c.sha(c.arm_lock_path(unit["arm"]))
    name = unit["name"]
    root = c.PRIVATE / "fits" / name
    fit_path = c.PUBLIC / "fits" / (name + ".json")
    receipt = c.read(fit_path)
    if receipt.get("status") == "AUTHENTICATED_REUSE":
        require(receipt["unit"] == unit and receipt["lock_sha256"] == lock_sha
                and receipt["target_scored"] is False, "REUSED_FIT_IDENTITY_CHANGED")
        return eval_reused(unit, receipt, device, source_only, seal_sha)
    require(receipt["status"] == "COMPLETE" and receipt["unit"] == unit
            and receipt["lock_sha256"] == lock_sha and receipt["target_scored"] is False,
            "FIT_IDENTITY_OR_COMPLETION_CHANGED")
    require(c.sha(root / "selected.pt") == receipt["selected_checkpoint_sha256"], "SELECTED_CHECKPOINT_HASH_CHANGED")
    require(c.sha(root / "source_validation.npz") == receipt["validation_archive_sha256"], "SELECTED_SOURCE_ARRAY_HASH_CHANGED")
    checks = Checks()
    started = time.perf_counter()
    source = c.load_data(unit["fold"], "val", include_reference=False)
    candidates = replay_history(root, unit, receipt, source, checks)
    train = c.load_data(unit["fold"], "train", include_reference=False)
    steps = replay_steps(root, unit, receipt, train, checks)
    del train
    network, metadata = initialize_for_evaluation(unit, receipt, initialized_model)
    compatibility = metadata.get("numerical_compatibility")
    require(compatibility == receipt.get("build", {}).get("numerical_compatibility"),
            "EVALUATION_FULL_NUMERICAL_COMPATIBILITY_CHANGED")
    selected = torch.load(root / "selected.pt", map_location="cpu", weights_only=False)
    require(selected["unit"] == unit and selected["lock_sha256"] == lock_sha
            and selected["initial_state_sha256"] == receipt["initial_state_sha256"]
            and selected["configuration"] == receipt["configuration"], "SELECTED_PAYLOAD_IDENTITY_CHANGED")
    require(selected["state"]["epoch"] == receipt["selected_epoch"]
            and selected["state"]["update"] == receipt["selected_update"], "SELECTED_PAYLOAD_COORDINATE_CHANGED")
    network.load_state_dict(selected["model"], strict=True)
    selected_state_hash = state_hash(network.state_dict())
    del selected
    network.to(device).eval()
    expected = load_archive(root / "source_validation.npz")
    cohort_checks(expected, source)
    restored = io.predict(network, source, device, int(receipt["configuration"]["microbatch"]))
    maximum_restore = 0.0
    for key in ("queries", "learned_anchor", "prediction"):
        difference = float(np.max(np.abs(expected[key] - restored[key])))
        maximum_restore = max(maximum_restore, difference)
        require(difference <= 1e-10, "FRESH_SELECTED_SOURCE_RESTORE_FAILED_" + key)
    require(state_hash(network.state_dict()) == selected_state_hash, "SOURCE_EVAL_MUTATED_SELECTED_STATE")
    source_recheck = dict(restored, **{key: source[key] for key in io.ARCHIVE_FIELDS})
    source_scores, _ = independent_score(source_recheck, checks, name + "/fresh_source_before_target")
    checks.compare(source_scores, receipt["source_validation"], "fresh_source_score_before_target")
    del source_recheck
    outputs = {}
    roles = [("source", source, restored)]
    if not source_only:
        # Target arrays and their legal future support are first opened only
        # after the complete source seal, candidate replay and fresh restore.
        verify_all_source_gate()
        target = c.load_data(unit["fold"], "test", include_reference=False)
        target_output = io.predict(network, target, device, int(receipt["configuration"]["microbatch"]))
        roles.append(("target", target, target_output))
    for role, pack, output in roles:
        path = c.PRIVATE / "evaluations" / name / (role + ".npz")
        if path.exists():
            # Preserve previous archives until the fresh prediction has been
            # checked. A failed repeated evaluation must not replace evidence.
            existing = load_archive(path)
            cohort_checks(existing, pack)
            for key in ("queries", "learned_anchor", "prediction"):
                np.testing.assert_array_equal(existing[key], output[key])
            del existing
        else:
            io.archive_prediction(path, output, pack)
        archive = load_archive(path)
        cohort_checks(archive, pack)
        scores, cells = independent_score(archive, checks, name + "/" + role)
        if role == "source":
            checks.compare(scores, receipt["source_validation"], "selected_source_score_restored")
        c.write(c.PRIVATE / "evaluations" / name / (role + "_cells.json"), cells)
        outputs[role] = dict(scoring=scores, cells=len(pack["ids"]), archive_sha256=c.sha(path),
                             scaler_sha256=str(pack["scaler_sha256"]),
                             query_records_sha256=hashlib.sha256(np.ascontiguousarray(pack["query_records"]).tobytes()).hexdigest())
    require(state_hash(network.state_dict()) == selected_state_hash, "EVALUATION_MUTATED_SELECTED_STATE")
    result = dict(status="COMPLETE_SOURCE_ONLY" if source_only else "COMPLETE", unit=unit,
                  lock_sha256=lock_sha, source_selection_seal_sha256=seal_sha,
                  fit_receipt_sha256=c.sha(fit_path), selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"],
                  selected_model_state_sha256=selected_state_hash, initialization_state_sha256=metadata["initial_state_sha256"],
                  evaluator_sha256=c.sha(Path(__file__)), outputs=outputs,
                  metadata={"numcompat": compatibility},
                  validation_snapshots_replayed=candidates, validation_snapshot_model_forward_calls=0,
                  candidate_replay_scope="all saved arrays independently rescored; no early return for compact histories",
                  source_step_ledger=steps, maximum_restored_all_prediction_encoded_difference=maximum_restore,
                  restored_prediction_check="fresh selected model all source outputs abs<=1e-10",
                  independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
                  target_used_for_selection=False, target_scored=not source_only, new_optimizer_updates=0,
                  seconds=time.perf_counter() - started)
    folder = "source_replay_receipts" if source_only else "evaluation_receipts"
    destination = c.PUBLIC / folder / (name + ".json")
    if destination.exists():
        previous = c.read(destination)
        for role in outputs:
            require(previous["outputs"][role]["archive_sha256"] == outputs[role]["archive_sha256"],
                    "REPEATED_EVALUATION_ARRAY_BYTES_CHANGED")
        result["prior_evaluation_receipt_sha256"] = c.sha(destination)
        c.write(c.PRIVATE / "evaluations" / name / ("previous_receipt_" + str(time.time_ns()) + ".json"), previous)
    c.write(destination, result)
    del network, source, expected, restored, roles
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=c.ARMS)
    parser.add_argument("--fold", choices=c.FOLDS)
    parser.add_argument("--seed", type=int, choices=c.SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--seal-source", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.seal_source:
        seal = seal_all_source()
        print("ALL_SOURCE_SEALED", len(seal["units"]), flush=True)
        return
    selected = [unit for unit in c.units() if (not args.arm or unit["arm"] == args.arm)
                and (not args.fold or unit["fold"] == args.fold)
                and (args.seed is None or unit["seed"] == args.seed)]
    for unit in selected:
        result = eval_one(unit, args.device, source_only=args.source_only)
        print("INDEPENDENT_EVALUATION", unit["name"], result["status"], flush=True)


if __name__ == "__main__":
    main()
