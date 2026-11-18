"""Audit 24 completed mask/VIQ source fits without training, forwards, or target reads."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from scripts.sr111_physical_view_v1.losses import AUXILIARY_WEIGHT, microbatch_objective
from . import common as c
from .model import initialized_model
from .train import configuration


OPTIMIZER_MOMENTS = ("exp_avg", "exp_avg_sq")
LOSS_TERMS = ("main_future", "main_anchor", "auxiliary_future", "auxiliary_anchor")
VISIT_KEYS = ("main_future_label_visits", "main_anchor_label_visits",
              "auxiliary_future_label_visits", "auxiliary_anchor_label_visits",
              "diagnostic_target_visits", "diagnostic_valid_cell_visits")
ENVIRONMENT_KEYS = ("system", "GPU", "device", "precision", "torch", "python", "cuda", "cpu_threads")


class AuditMismatch(RuntimeError):
    pass


def require(condition, code):
    if not condition:
        raise AuditMismatch(code)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def source_inputs(fold, lock):
    fields = {"train": ("ids", "domains", "loss_mask", "anchor_capacity_state", "capacity_state"),
              "val": ("ids", "domains", "target_encoded", "score_mask", "anchor_label_encoded",
                      "anchor_capacity_state", "query_records", "scaler_sha256")}
    packs = {}
    for role, keys in fields.items():
        relative = Path(".cache") / "sr111_physical_view_v1" / "data" / fold / f"{role}.npz"
        path = c.ORIGINAL / relative
        for suffix in (".npz", ".json"):
            artifact = relative.with_suffix(suffix)
            expected = lock["source_role_artifacts"][artifact.as_posix()]
            require(expected == c.original_lock()["artifact_sha256"][artifact.as_posix()]
                    and c.sha(c.ORIGINAL / artifact) == expected, "ORIGINAL_SOURCE_ROLE_IDENTITY")
        with np.load(path, allow_pickle=False) as archive:
            packs[role] = {key: archive[key] for key in keys}
            require(np.array_equal(archive["query_records"], c.QUERY), "ORIGINAL_QUERY_GRID")
        pack = packs[role]
        require(fold not in set(pack["domains"].astype(str)), "SOURCE_ROLE_EXCLUDES_TARGET_DOMAIN")
        require(len(set(pack["ids"].astype(str))) == len(pack["ids"]), "SOURCE_ROLE_UNIQUE_IDS")
    require(not set(packs["train"]["ids"]) & set(packs["val"]["ids"]), "SOURCE_ROLES_DISJOINT")
    train = packs["train"]
    train["query_mask"] = train.pop("loss_mask")[:, c.QUERY - 1]
    return train, packs["val"]


def compare_original(unit, fit, parent_seal):
    fold, seed = unit["fold"], unit["seed"]
    name = f"{fold}_F_seed{seed}"
    receipt_path = c.ORIGINAL / "results/sr111_physical_view_v1/fits" / f"{name}.json"
    require(c.sha(receipt_path) == parent_seal["fit_receipt_sha256"][name], "PARENT_F_FIT_SEALED")
    old = c.read(receipt_path)
    require(old["source_only"] and old["target_label_reads"] == 0 and old["status"] == "COMPLETE"
            and old["unit"]["name"] == name and old["unit"]["arm"] == "F", "PARENT_F_FIT_IDENTITY")
    ledger_path = c.ORIGINAL_PRIVATE / "fits" / name / "EXECUTION_LEDGER.jsonl"
    require(c.sha(ledger_path) == old["execution_ledger_sha256"], "PARENT_F_LEDGER_IDENTITY")
    ledger = sorted((row for row in jsonl(ledger_path) if row.get("event") == "STEP_COMMIT"),
                    key=lambda row: row["update"])
    require([row["update"] for row in ledger] == list(range(1, old["successful_updates"] + 1)),
            "PARENT_F_COMMIT_SEQUENCE")
    previous_init = old["build"]["initial_state_sha256"]
    require(previous_init == fit["build"]["original_F_initial_state_sha256"], "MATCHED_ORIGINAL_F_INITIALIZER")
    environment = fit["environment"]
    before = old["environment"]
    host = "Windows" if fold == "MATR" and seed in (11, 33) else "Linux"
    gpu_type = "4060" if host == "Windows" else "A6000"
    require(environment["system"] == host and gpu_type in environment.get("GPU", "")
            and environment["device"].startswith("cuda") and environment["precision"] == "FP32",
            "REGISTERED_FP32_PLATFORM")
    require(all(environment[key] == before[key] for key in ("system", "GPU", "torch", "cuda")),
            "MATCHED_ORIGINAL_F_PLATFORM_AND_TORCH")
    return old, ledger


def validate_snapshot(snapshot, unit, lock_sha, cfg, structure, expected_update):
    init, parameters, buffers = structure
    require(snapshot["unit"] == unit and snapshot["lock_sha256"] == lock_sha
            and snapshot["configuration"] == cfg and snapshot["initial_state_sha256"] == init,
            "CHECKPOINT_REGISTRATION_IDENTITY")
    require(snapshot["state"]["update"] == expected_update, "CHECKPOINT_SUCCESSFUL_UPDATE_NUMBER")
    model = snapshot["model"]
    require(set(model) == set(parameters) | set(buffers), "COMPLETE_MODEL_STATE")
    for name, expected in buffers.items():
        require(torch.equal(model[name], expected), "UNCHANGED_MODEL_BUFFER")
    for name, (shape, dtype) in parameters.items():
        value = model[name]
        require(value.shape == shape and value.dtype == dtype == torch.float32
                and bool(torch.isfinite(value).all()), "CHECKPOINT_FP32_FINITE_PARAMETER")
    rng = snapshot["rng"]
    require(set(rng) == {"python", "numpy", "torch", "cuda"} and isinstance(rng["python"], tuple)
            and isinstance(rng["numpy"], tuple) and bool(rng["cuda"]), "COMPLETE_CPU_AND_CUDA_RNG_STATE")
    require(all(value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0
                for value in [rng["torch"], *rng["cuda"]]), "RNG_TENSOR_GEOMETRY")
    optimizer = snapshot["optimizer"]
    require(len(optimizer["param_groups"]) == 1, "ONE_ADAMW_PARAMETER_GROUP")
    group = optimizer["param_groups"][0]
    require(group["lr"] == cfg["learning_rate"] and group["weight_decay"] == cfg["weight_decay"]
            and group["eps"] == cfg["eps"] and list(group["betas"]) == cfg["betas"]
            and group["amsgrad"] is False, "REGISTERED_ADAMW_SETTINGS")
    require(len(group["params"]) == len(parameters) and set(group["params"]) == set(optimizer["state"]),
            "COMPLETE_ADAMW_STATE_PER_PARAMETER")
    for index, (name, (shape, _)) in zip(group["params"], parameters.items()):
        state = optimizer["state"][index]
        require(float(state["step"]) == expected_update, "ADAMW_PARAMETER_STEP_COUNT")
        for key in OPTIMIZER_MOMENTS:
            value = state[key]
            require(value.shape == shape and value.dtype == torch.float32 and bool(torch.isfinite(value).all()),
                    "FINITE_FP32_ADAMW_MOMENTS")


def replay_selection(history, fit, selected, last):
    count = fit["successful_updates"]
    require(history == last["state"]["history"] and
            [row["update"] for row in history] == list(range(100, count + 1, 100)),
            "EVERY_100_SUCCESSFUL_UPDATES_VALIDATED")
    best, best_update, stale, earliest_stop = float("inf"), None, 0, None
    for row in history:
        update = row["update"]
        score = row["source_validation"]["full"]["point_MAPE"]
        require(math.isfinite(score), "FINITE_SOURCE_SELECTION_SCORE")
        improved = score < best - 1e-12
        if improved:
            best, best_update = score, update
        stale = 0 if update <= 1500 or improved else stale + 1
        require(row["selected"] == improved and row["stale"] == stale, "SOURCE_SELECTION_AND_PATIENCE_REPLAY")
        if update >= 2500 and stale >= 10 and earliest_stop is None:
            earliest_stop = update
    require(count == (4000 if earliest_stop is None else earliest_stop), "FIRST_REGISTERED_STOPPING_STEP")
    se, la = selected["state"], last["state"]
    require(best_update == fit["selected_update"] == se["best_update"] == la["best_update"]
            and best == se["best_score"] == la["best_score"], "SELECTED_SOURCE_MINIMUM")
    require(se["history"] == [row for row in history if row["update"] <= best_update]
            and se["last_validated"] == best_update and la["last_validated"] == count,
            "SELECTED_VALIDATION_HISTORY_PREFIX")
    best_row = next(row for row in history if row["update"] == best_update)
    require(fit["source_validation"] == best_row["source_validation"], "RECEIPT_SELECTED_METRICS")
    return best, len(history), "validation_patience" if count < 4000 else "update_cap"


def replay_commits(ledger, old_commits, train, fit, last, initializer_manifest, selected=None):
    count = fit["successful_updates"]
    unit = fit["unit"]
    rows = sorted((row for row in ledger if row.get("event") == "STEP_COMMIT"), key=lambda row: row["update"])
    require([row["update"] for row in rows] == list(range(1, count + 1)), "UNIQUE_COMPLETE_STEP_COMMITS")
    completed = [row for row in ledger if row.get("event") == "FIT_COMPLETE"]
    require(completed and all(row["update"] == count and row["selected_update"] == fit["selected_update"]
                              for row in completed), "FIT_COMPLETE_EVENT_BOUND_TO_SELECTION")
    require(ledger[-1]["event"] == "FIT_COMPLETE", "TERMINAL_FIT_COMPLETE_EVENT")
    begins = {(row["invocation"], row["previous_update"], row["batch_sha256"], row["auxiliary_cutoff"])
              for row in ledger if row["event"] == "STEP_BEGIN"}
    require(all((row["invocation"], row["update"] - 1, row["batch_sha256"], row["auxiliary_cutoff"]) in begins
                for row in rows), "EVERY_COMMIT_HAS_MATCHING_ORIGINAL_STEP_BEGIN")
    epoch, cursor, samples = 1, 0, 0
    visits, cutoffs = Counter(), Counter()
    first_batch_hashes = []
    common = min(count, len(old_commits))
    order = None
    maximum_loss_delta = 0.
    for row in rows:
        step = row["update"]
        if cursor == 0:
            order = np.random.default_rng(np.random.SeedSequence([unit["seed"], epoch, 20261030])).permutation(
                len(train["ids"]))
        batch = order[cursor:cursor + 32]
        digest = hashlib.sha256(batch.astype(np.int64).tobytes()).hexdigest()
        require(digest == row["batch_sha256"] and len(batch) == row["samples"], "VALUE_EXACT_BATCH_ORDER")
        if step <= common:
            old = old_commits[step - 1]
            require(old["batch_sha256"] == digest and old["samples"] == len(batch), "MATCHED_OLD_F_BATCH_PREFIX")
        if step <= 5:
            first_batch_hashes.append(hashlib.sha256("\n".join(train["ids"][batch].astype(str)).encode()).hexdigest())
        cutoff = (40, 60, 80)[(step - 1) % 3]
        require(row["auxiliary_cutoff"] == cutoff, "REGISTERED_BOTH_AUXILIARY_CUTOFF_ORDER")
        qden = int(train["query_mask"][batch].sum())
        aden = int((train["anchor_capacity_state"][batch] == 1).sum())
        auxden = int((train["capacity_state"][batch, cutoff - 1] == 1).sum())
        require((row["query_denominator"], row["anchor_denominator"], row["auxiliary_anchor_denominator"],
                 row["diagnostic_cell_denominator"]) == (qden, aden, auxden, 0), "FULL_BATCH_SUPERVISION_DENOMINATORS")
        loss = row["losses"]
        expected = sum(loss[key] for key in LOSS_TERMS)
        require(loss["diagnostic_unweighted"] == loss["diagnostic_weighted"] == 0., "VALUE_DIAGNOSTIC_SUPERVISION_ABSENT")
        require(all(math.isfinite(value) and value >= 0 for value in loss.values())
                and np.isclose(loss["total"], expected, atol=1e-7, rtol=2e-6)
                and math.isfinite(row["gradient_norm_before_clip"]), "FINITE_REGISTERED_BOTH_OBJECTIVE")
        maximum_loss_delta = max(maximum_loss_delta, abs(loss["total"] - expected))
        samples += len(batch)
        visits.update(main_future_label_visits=qden, main_anchor_label_visits=aden,
                      auxiliary_future_label_visits=qden, auxiliary_anchor_label_visits=auxden)
        cutoffs[str(cutoff)] += 1
        cursor += len(batch)
        if cursor == len(train["ids"]):
            epoch, cursor = epoch + 1, 0
        if selected is not None and step == fit["selected_update"]:
            state = selected["state"]
            require((state["epoch"], state["cursor"], state["samples"], state["attempt"])
                    == (epoch, cursor, samples, step), "SELECTED_CHECKPOINT_CURSOR_AND_SAMPLE_PREFIX")
            require(state["auxiliary_cutoff_counts"] == {str(k): cutoffs[str(k)] for k in (40, 60, 80)}
                    and all(state[key] == visits[key] for key in VISIT_KEYS),
                    "SELECTED_CHECKPOINT_SUPERVISION_PREFIX")
    key = f"{unit['fold']}/{unit['seed']}"
    require(first_batch_hashes == initializer_manifest["first_batches"][key], "ORIGINAL_FIRST_FIVE_BATCH_ID_HASHES")
    state = last["state"]
    require((epoch, cursor) == (state["epoch"], state["cursor"]) and state["attempt"] == count,
            "DURABLE_TRAINING_CURSOR")
    require(state["samples"] == fit["sample_presentations"] == samples
            and state["auxiliary_cutoff_counts"] == dict(cutoffs), "EXACT_SAMPLE_AND_CUTOFF_COUNTS")
    for visit in VISIT_KEYS:
        require(state[visit] == fit["runtime"][visit] == visits[visit], "SUPERVISION_VISIT_ACCOUNTING")
    return rows, common, maximum_loss_delta


def replay_validation(path, validation, expected_score):
    with np.load(path, allow_pickle=False) as archive:
        for key, value in validation.items():
            require(np.array_equal(archive[key], value, equal_nan=True) if np.issubdtype(value.dtype, np.inexact)
                    else np.array_equal(archive[key], value), "SAVED_SOURCE_VALIDATION_IDENTITY")
        queries = archive["queries"]
        require(queries.shape == (len(validation["ids"]), 128) and np.isfinite(queries).all(), "SAVED_128_QUERY_GEOMETRY")
        positions = np.arange(1, 5001)
        dense = np.stack([np.interp(positions, c.QUERY, row) for row in queries])
        require(np.array_equal(dense, archive["prediction"]), "DENSE_PREDICTION_FROM_SAVED_128_QUERIES")
        require(np.isfinite(archive["anchor"]).all() and np.array_equal(archive["anchor"], archive["learned_anchor"]),
                "FINITE_LEARNED_ANCHOR_IDENTITY")
    target = (np.float32(.8) + np.float32(.2) * validation["target_encoded"].astype(np.float32)).astype(np.float64)
    prediction = (np.float32(.8) + np.float32(.2) * dense.astype(np.float32)).astype(np.float64)
    legal = validation["score_mask"] & (positions[None, :] >= 101) & (target > .01)
    require(np.isfinite(prediction).all() and np.isfinite(target[legal]).all() and legal.any(axis=1).all(),
            "FINITE_NATIVE_SOURCE_AND_SUPPORT")
    computed = float(100 * (np.abs(prediction[legal] - target[legal]) / target[legal]).mean())
    require(np.isclose(computed, expected_score, atol=1e-12, rtol=1e-10), "SOURCE_NATIVE_POINT_MAPE_ARRAY_REPLAY")
    return dict(recomputed_source_full_point_MAPE=computed, source_score_absolute_difference=abs(computed - expected_score),
                source_validation_cells=len(legal), source_validation_scored_points=int(legal.sum()))


def failure_cost(folder, ledger, fit):
    file = folder / "FAILURES.jsonl"
    entries = jsonl(file) if file.is_file() else []
    require(fit["failure_ledger_present"] == file.is_file(), "FAILURE_LEDGER_RECEIPT_IDENTITY")
    starts = [datetime.fromisoformat(row["utc"]) for row in ledger if row["event"] == "INVOCATION_BEGIN"]
    costs = []
    previous_failure = None
    for failure in entries:
        timestamp = datetime.fromisoformat(failure["utc"])
        active = [start for start in starts if start <= timestamp and (previous_failure is None or start > previous_failure)]
        if active:
            costs.append((timestamp - max(active)).total_seconds())
        previous_failure = timestamp
    recovered = fit["runtime"]["recoveries"]
    return dict(failure_records=len(entries), failure_types=dict(Counter(r["exception_type"] for r in entries)),
                failed_invocation_wall_seconds_from_logged_boundaries=sum(costs),
                failures_without_invocation_start=len(entries) - len(costs), recoveries=recovered,
                recovered_pending_updates=fit["runtime"]["recovered_pending_updates"],
                physical_pending_optimizer_status=fit["runtime"]["physical_pending_optimizer_status"],
                physical_step_attempts_started=sum(row["event"] == "STEP_BEGIN" for row in ledger),
                complete_tmp_commits_backfilled=sum(bool(row.get("recovered_from_complete_temporary_checkpoint"))
                                                    for row in ledger), invocations=len(starts))


def audit_unit(unit, lock, lock_sha, parent_seal, initializer_manifest, supports, structures):
    name, seed = unit["name"], unit["seed"]
    receipt_path = c.PUBLIC / "fits" / f"{name}.json"
    if not receipt_path.is_file():
        return dict(status="PENDING", unit=name)
    fit = c.read(receipt_path)
    cfg = configuration(unit["arm"])
    require(fit["unit"] == unit and fit["status"] == "COMPLETE" and fit["lock_sha256"] == lock_sha
            and fit["source_only"] and fit["target_label_reads"] == 0, "SOURCE_ONLY_FIT_REGISTRATION")
    require(fit["configuration"] == cfg and cfg["precision"] == "FP32"
            and cfg["auxiliary_cutoff_weight"] == AUXILIARY_WEIGHT == .25 and cfg["diagnostic_weight"] == 0.,
            "LOCKED_FP32_BOTH_CONFIGURATION")
    require(fit["build"] == lock["initializations"][f"{unit['arm']}/{seed}"] and fit["build"]["parameters"] == 110701,
            "MATCHED_UNTRAINED_F_CONTROL_INITIALIZER")
    require(fit["build"]["arm"] == unit["arm"] and fit["build"]["adapter_parameters"] == 1920
            and fit["build"]["diagnostic_parameters"] == 0,
            "REGISTERED_CONTROL_ARM_AND_ADAPTER")
    active_connections = 640 if unit["arm"] == "F_MASK" else 1920
    require(fit["build"]["data_active_adapter_connections"] == active_connections
            and fit["build"]["exact_zero_input_connections"] == 1920 - active_connections,
            "DECLARED_MASK_AND_VIQ_ACTIVE_INPUT_CAPACITY")
    count, selection = fit["successful_updates"], fit["selected_update"]
    require(2500 <= count <= 4000 and 0 < selection <= count and count % 100 == selection % 100 == 0,
            "VALUE_REGISTERED_SUCCESSFUL_UPDATE_BOUNDS")
    folder = c.PRIVATE / "fits" / name
    artifacts = {
        key: folder / filename for key, filename in (
            ("resume_checkpoint_sha256", "last.pt"), ("selected_checkpoint_sha256", "selected.pt"),
            ("source_prediction_sha256", "source_validation.npz"), ("history_sha256", "history.json"),
            ("execution_ledger_sha256", "EXECUTION_LEDGER.jsonl"))}
    if not all(path.is_file() for path in artifacts.values()) or not (folder / "BEGIN.json").is_file():
        return dict(status="PENDING", unit=name, waiting_for_private_artifacts=True)
    for key, path in artifacts.items():
        require(c.sha(path) == fit[key], "MATCHED_VALUE_ARTIFACT_" + key.upper())
    old, old_commits = compare_original(unit, fit, parent_seal)
    begin = c.read(folder / "BEGIN.json")
    require(begin["unit"] == unit and begin["lock_sha256"] == lock_sha and begin["configuration"] == cfg
            and begin["build"] == fit["build"] and begin["optimizer_updates"] == 0, "BEGIN_REGISTRATION_AT_ZERO_UPDATES")
    require(all(begin["environment"].get(key) == fit["environment"].get(key) for key in ("system", "GPU", "precision", "torch")),
            "MATCHED_START_AND_END_EXECUTION_ENVIRONMENT")
    if seed not in structures:
        network, metadata = initialized_model(unit, lock)
        structures[seed] = (metadata["initial_state_sha256"],
                            {key: (value.shape, value.dtype) for key, value in network.named_parameters()},
                            {key: value.detach().cpu().clone() for key, value in network.named_buffers()})
        del network
    last = torch.load(artifacts["resume_checkpoint_sha256"], map_location="cpu", weights_only=False)
    selected = torch.load(artifacts["selected_checkpoint_sha256"], map_location="cpu", weights_only=False)
    validate_snapshot(last, unit, lock_sha, cfg, structures[seed], count)
    validate_snapshot(selected, unit, lock_sha, cfg, structures[seed], selection)
    history = c.read(artifacts["history_sha256"])
    best, validations, stop = replay_selection(history, fit, selected, last)
    if unit["fold"] not in supports:
        supports[unit["fold"]] = source_inputs(unit["fold"], lock)
    train, validation = supports[unit["fold"]]
    ledger = jsonl(artifacts["execution_ledger_sha256"])
    _, shared_count, max_loss_difference = replay_commits(
        ledger, old_commits, train, fit, last, initializer_manifest, selected)
    score = replay_validation(artifacts["source_prediction_sha256"], validation, best)
    costs = failure_cost(folder, ledger, fit)
    timing = {key: fit["runtime"][key] for key in ("training_seconds", "validation_seconds", "checkpoint_seconds",
              "cuda_event_seconds", *VISIT_KEYS)}
    return dict(status="PASS", unit=name, fold=unit["fold"], seed=seed, arm=unit["arm"], successful_updates=count,
                parameters=110701, adapter_parameters=1920,
                data_active_adapter_connections=active_connections,
                exact_zero_input_connections=1920 - active_connections,
                source_selected_update=selection, source_full_point_MAPE=best, source_validation_checks=validations,
                stopping_boundary=stop, sample_presentations=fit["sample_presentations"],
                parent_F_successful_updates=old["successful_updates"], matched_F_batch_prefix_updates=shared_count,
                matched_F_platform=True, matched_F_python_version=fit["environment"]["python"] == old["environment"]["python"],
                maximum_logged_FP32_BOTH_loss_summation_delta=max_loss_difference,
                selected_and_last_optimizer_RNG_verified=True, source_only=True,
                source_fit_receipt_sha256=c.sha(receipt_path),
                initial_state_sha256=fit["build"]["initial_state_sha256"],
                **{key: fit[key] for key in artifacts},
                **{key: fit["environment"].get(key) for key in ENVIRONMENT_KEYS}, **timing, **score, **costs,
                fit_call_seconds_last_invocation=fit["seconds_this_invocation"],
                peak_gpu_allocated_bytes=fit["peak_gpu_allocated_bytes"],
                peak_gpu_reserved_bytes=fit["peak_gpu_reserved_bytes"])


def run_audit(*, allow_partial=False):
    began = time.perf_counter()
    torch.set_num_threads(2)
    lock = c.verify_lock()
    lock_sha = c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
    spec = c.read(c.CONFIG / "SPEC.json")
    path = c.ORIGINAL_REPORT / "SOURCE_SELECTIONS_SEALED.json"
    require(c.sha(path) == spec["original_seal_sha256"], "PARENT_SOURCE_SEAL_IDENTITY")
    parent_seal = c.read(path)
    require(parent_seal["status"] == "ALL_72_SOURCE_SELECTIONS_SEALED", "ORIGINAL_72_SOURCE_SELECTIONS_SEALED")
    path = c.ORIGINAL_REPORT / "INITIALIZER_AUTHENTICATION.json"
    require(c.sha(path) == spec["original_initializer_manifest_sha256"], "PARENT_INITIALIZER_MANIFEST")
    initializer = c.read(path)
    registered = c.units()
    require(len(registered) == 24
            and Counter(unit["arm"] for unit in registered) == {"F_MASK": 12, "F_VIQ": 12},
            "COMPLETE_24_CONTROL_REGISTRATION")
    supports, structures, rows, details = {}, {}, [], {}
    for unit in registered:
        try:
            result = audit_unit(unit, lock, lock_sha, parent_seal, initializer, supports, structures)
        except Exception as error:
            key = unit["name"]
            code = str(error) if isinstance(error, AuditMismatch) else type(error).__name__
            result = dict(status="FAIL", unit=key, reason=code)
            details[key] = dict(error_type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
        rows.append(result)
        print("VALUE_FIT_AUDIT", unit["name"], result["status"], result.get("reason", ""), flush=True)
    passed = [row for row in rows if row["status"] == "PASS"]
    failures = [row for row in rows if row["status"] == "FAIL"]
    status = "FAIL" if failures else "PASS" if len(passed) == 24 else "PARTIAL"
    total = sum(row["successful_updates"] for row in passed)
    require(total <= 96000, "VALUE_GLOBAL_SUCCESSFUL_UPDATE_CAP")
    result = dict(status=status, registered_fits=24, audited_complete_fits=len(passed),
                  pending_fits=len(rows) - len(passed) - len(failures), failed_fits=len(failures),
                  successful_updates=total, registered_successful_update_cap=96000, units=rows,
                  audit_code_sha256=c.sha(Path(__file__)), execution_lock_sha256=lock_sha,
                  verified_original_BOTH_auxiliary_weight=AUXILIARY_WEIGHT,
                  auxiliary_weight_certificate="locked_objective_code_and_frozen_configuration;logged_terms_already_weighted",
                  locked_BOTH_objective_sha256=c.sha(Path(microbatch_objective.__code__.co_filename)),
                  source_only=True, new_target_array_reads=0, additional_model_forwards=0,
                  additional_optimizer_constructions=0, additional_optimizer_updates=0,
                  wall_seconds=time.perf_counter() - began)
    if status == "PASS":
        output = c.PUBLIC / "RUNS.csv"
        temp = output.with_suffix(".csv.tmp")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(passed[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(dict(row, failure_types=json.dumps(row["failure_types"], sort_keys=True)) for row in passed)
        temp.replace(output)
        result["cost_table_sha256"] = c.sha(output)
        result["training_platform_counts"] = dict(Counter(row["system"] for row in passed))
        result["training_arm_counts"] = dict(Counter(row["arm"] for row in passed))
        result["maximum_source_score_replay_absolute_difference"] = max(
            row["source_score_absolute_difference"] for row in passed)
        result["maximum_BOTH_loss_summation_delta"] = max(
            row["maximum_logged_FP32_BOTH_loss_summation_delta"] for row in passed)
        result["logged_cost_totals"] = {key: sum(row[key] for row in passed) for key in (
            "sample_presentations", "training_seconds", "validation_seconds", "checkpoint_seconds",
            "cuda_event_seconds", "failure_records", "recoveries", "recovered_pending_updates",
            "failed_invocation_wall_seconds_from_logged_boundaries", "failures_without_invocation_start")}
    if details:
        c.write(c.PRIVATE / "source_execution_audit" / "FAILURE_DETAILS.json", details)
    c.write(c.REPORT / "SOURCE_EXECUTION_AUDIT.json", result)
    if status == "FAIL" or (status == "PARTIAL" and not allow_partial):
        raise RuntimeError(f"Physical-value source execution audit ended {status}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    report = run_audit(allow_partial=args.allow_partial)
    print(report["status"], report["audited_complete_fits"], "/24", flush=True)


if __name__ == "__main__":
    main()
