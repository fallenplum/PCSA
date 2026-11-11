"""Fixed-update native-SOH optimization with interval checkpoint recovery.

Source arrays, IO and global loss denominators reuse the audited native engine.
Full model/optimizer/RNG checkpoints persist at every100 successful updates.
Unpersisted physical work is archived and explicitly counted before recovery.
"""
from copy import deepcopy
import gc
import math
import time
import uuid

import numpy as np
import torch

from . import common as c
from .model import initialized_model
from scripts.viq10lodo_baseline_repair import io
from scripts.viq10lodo_baseline_repair import train_native as native
from scripts.signal_only_4lodo_epo.train import restore_rng, seed_training, state_hash


source_arrays = native.source_arrays
batch_denominators = native.batch_denominators
source_supervision = native.source_supervision
native_batch_objective = native.native_batch_objective


def build_optimizer(model, config):
    return torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                             lr=config["learning_rate"], weight_decay=config["weight_decay"],
                             betas=tuple(config["betas"]), eps=config["eps"], amsgrad=False)


def compute_gradients(model, arrays, batch, device, config, pack=None):
    """Accumulate one complete effective batch with its shared denominators.

    ``pack`` is required and contains only source-role data. Returning gradients
    without stepping permits a separately counted, discarded engineering probe.
    """
    c.require(pack is not None, "EXPLICIT_SOURCE_PACK_REQUIRED")
    c.require(not torch.is_autocast_enabled(), "SOURCE_ADAPT_FP32_NO_AUTOCAST_REQUIRED")
    denominator = batch_denominators(arrays, batch)
    sums, counts = {"query": 0.0, "anchor": 0.0}, {"query": 0, "anchor": 0}
    model.train()
    for begin in range(0, len(batch), config["microbatch"]):
        index = batch[begin:begin + config["microbatch"]]
        supervision = source_supervision(arrays, index, device)
        output = model(**io.inputs(pack, index, device))
        loss, terms, support = native_batch_objective(model, output, supervision, denominator)
        c.require(bool(torch.isfinite(loss)), "SOURCE_ADAPT_NONFINITE_BATCH_LOSS")
        loss.backward()
        for key in sums:
            sums[key] += float(terms[key].detach())
            counts[key] += support[key]
    c.require(counts == denominator, "SOURCE_ADAPT_FULL_BATCH_DENOMINATOR_CHANGED")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    c.require(all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in parameters),
              "SOURCE_ADAPT_NONFINITE_GRADIENT")
    norm = torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip"])
    c.require(bool(torch.isfinite(norm)), "SOURCE_ADAPT_NONFINITE_GRADIENT_NORM")
    return sums, counts


def rollback_unpersisted_interval(root, checkpoint_state, unit, checkpoint_sha):
    """Preserve completed and uncertain physical work beyond the last snapshot."""
    c.require(root.resolve().is_relative_to(c.PRIVATE.resolve()), "SOURCE_ADAPT_RECOVERY_OUTSIDE_PRIVATE_ROOT")
    def finish_move(manifest_path, event):
        for row in event["preserved_files"]:
            original = (root / row["original_relative_path"]).resolve()
            target = (root / row["discarded_relative_path"]).resolve()
            c.require(original.is_relative_to(root.resolve()) and target.is_relative_to(root.resolve()),
                      "SOURCE_ADAPT_RECOVERY_MOVE_OUTSIDE_UNIT")
            if not target.exists():
                c.require(original.is_file() and c.sha(original) == row["sha256"],
                          "SOURCE_ADAPT_PENDING_DISCARD_SOURCE_CHANGED")
                target.parent.mkdir(parents=True, exist_ok=True)
                original.replace(target)
            c.require(c.sha(target) == row["sha256"], "SOURCE_ADAPT_DISCARDED_FILE_CHANGED")
        event["status"] = "COMPLETE"
        c.write(manifest_path, event)
        return event

    for path in sorted((root / "discarded_intervals").glob("*/DISCARDED_WORK.json")):
        prior = c.read(path)
        if prior["status"] == "PREPARED":
            finish_move(path, prior)
    pending = []
    records = []
    for path in sorted((root / "steps").glob("update_*.json")):
        row = c.read(path)
        if row["update"] > checkpoint_state["update"]:
            c.require(row["unit_name"] == unit["name"] and row["status"] in ("OPTIMIZER_PENDING", "COMPLETE"),
                      "SOURCE_ADAPT_RECOVERY_STEP_IDENTITY")
            pending.append(path)
            records.append(row)
    for path in sorted((root / "validations").glob("update_*.npz")):
        if int(path.stem.removeprefix("update_")) > checkpoint_state["update"]:
            pending.append(path)
    selected = root / "selected.pt"
    if selected.is_file():
        value = torch.load(selected, map_location="cpu", weights_only=False)
        c.require(value["unit"] == unit, "SOURCE_ADAPT_RECOVERY_SELECTED_IDENTITY")
        if value["state"]["update"] > checkpoint_state["update"]:
            pending.append(selected)
        del value
    history_path = root / "history.json"
    if history_path.is_file() and c.read(history_path) != checkpoint_state["history"]:
        pending.append(history_path)
    event = dict(event_id=str(time.time_ns()) + "_" + uuid.uuid4().hex,
                 resumed_unix=time.time(), unit=unit, checkpoint_sha256=checkpoint_sha,
                 checkpoint_update=checkpoint_state["update"], discarded_completed_steps=0,
                 discarded_recomputed_steps=0, uncertain_optimizer_steps=0,
                 discarded_logical_update_numbers=[], preserved_files=[])
    if pending:
        destination = root / "discarded_intervals" / event["event_id"]
        destination.mkdir(parents=True)
        for path in pending:
            resolved = path.resolve()
            c.require(resolved.is_relative_to(root.resolve())
                      and destination.resolve().is_relative_to(root.resolve()), "SOURCE_ADAPT_RECOVERY_MOVE_OUTSIDE_UNIT")
            relative = path.relative_to(root)
            target = destination / relative
            digest = c.sha(path)
            event["preserved_files"].append({"original_relative_path": relative.as_posix(),
                                             "discarded_relative_path": target.relative_to(root).as_posix(),
                                             "sha256": digest})
    event.update(discarded_completed_steps=sum(row["status"] == "COMPLETE" for row in records),
                 discarded_recomputed_steps=sum(row["status"] == "COMPLETE" and row.get("recomputed_from_checkpoint", False)
                                                 for row in records),
                 uncertain_optimizer_steps=sum(row["status"] == "OPTIMIZER_PENDING" for row in records),
                 discarded_logical_update_numbers=[row["update"] for row in records],
                 discarded_source_sample_presentations=sum(row["samples"] for row in records),
                 discarded_query_label_presentations=sum(row["loss_counts"]["query"] for row in records),
                 discarded_anchor_label_presentations=sum(row["loss_counts"]["anchor"] for row in records))
    if pending:
        manifest = destination / "DISCARDED_WORK.json"
        event["status"] = "PREPARED"
        c.write(manifest, event)
        event = finish_move(manifest, event)
    else:
        event["status"] = "COMPLETE"
    accounting_path = root / "RECOVERY_ACCOUNTING.json"
    existing = c.read(accounting_path) if accounting_path.exists() else []
    by_id = {row["event_id"]: row for row in existing}
    for path in sorted((root / "discarded_intervals").glob("*/DISCARDED_WORK.json")):
        prior = c.read(path)
        c.require(prior["status"] == "COMPLETE", "SOURCE_ADAPT_INCOMPLETE_DISCARD_TRANSACTION")
        by_id[prior["event_id"]] = prior
    by_id[event["event_id"]] = event
    c.write(accounting_path, sorted(by_id.values(), key=lambda row: row["resumed_unix"]))
    return event


def physical_work(root):
    recovery = c.read(root / "RECOVERY_ACCOUNTING.json") if (root / "RECOVERY_ACCOUNTING.json").exists() else []
    completed = [c.read(path) for path in sorted((root / "steps").glob("update_*.json"))]
    c.require(all(row["status"] == "COMPLETE" for row in completed), "SOURCE_ADAPT_UNFINISHED_PHYSICAL_STEP")
    c.require([row["update"] for row in completed] == list(range(1, len(completed) + 1)),
              "SOURCE_ADAPT_LOGICAL_STEP_SEQUENCE_INCOMPLETE")
    discarded = sum(row["discarded_completed_steps"] for row in recovery)
    return dict(known_physical_successful_optimizer_steps=len(completed) + discarded,
                discarded_successful_optimizer_steps=discarded,
                recomputed_successful_optimizer_steps=sum(row.get("recomputed_from_checkpoint", False) for row in completed)
                    + sum(row["discarded_recomputed_steps"] for row in recovery),
                uncertain_physical_optimizer_steps=sum(row["uncertain_optimizer_steps"] for row in recovery),
                known_physical_source_sample_presentations=sum(row["samples"] for row in completed)
                    + sum(row["discarded_source_sample_presentations"] for row in recovery),
                known_physical_query_label_presentations=sum(row["loss_counts"]["query"] for row in completed)
                    + sum(row["discarded_query_label_presentations"] for row in recovery),
                known_physical_anchor_label_presentations=sum(row["loss_counts"]["anchor"] for row in completed)
                    + sum(row["discarded_anchor_label_presentations"] for row in recovery),
                recovery_events=len(recovery), recovery_forward_policy="restore_checkpoint_RNG_epoch_cursor_and_recompute")


def checkpoint(path, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config):
    native._checkpoint(path, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)


def selection_transition(state, value, config):
    """Exact earliest-tie selection and registered post-1500 patience rule."""
    improved = state["best_score"] is None or value < state["best_score"] - config["selection_tie_tolerance"]
    if improved:
        state.update(best_score=value, best_epoch=state["epoch"], best_update=state["update"], stale=0)
    elif state["update"] > config["patience_reset_through_update"]:
        state["stale"] += 1
    else:
        state["stale"] = 0
    stopped = state["update"] >= config["earliest_stopping_update"] and state["stale"] >= config["patience"]
    return improved, stopped


def _fit(unit, device):
    c.require(unit in c.units(), "SOURCE_ADAPT_UNIT_UNREGISTERED")
    c.verify_lock()
    config = c.configuration(unit["arm"])
    lock_sha = c.sha(c.lock_path())
    acceptance_path = c.PUBLIC / "acceptance" / (unit["arm"] + ".json")
    acceptance = c.read(acceptance_path)
    c.require(acceptance["status"] == "PASS" and acceptance["arm"] == unit["arm"]
              and acceptance["lock_sha256"] == lock_sha
              and acceptance["formal_optimizer_updates"] == 0
              and acceptance["debug_optimizer_updates"] <= 1,
              "SOURCE_ADAPT_REGISTERED_SOURCE_ACCEPTANCE_REQUIRED")
    root = c.PRIVATE / "fits" / unit["name"]
    receipt_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    if receipt_path.exists():
        result = c.read(receipt_path)
        c.require(result["status"] == "COMPLETE" and result["unit"] == unit
                  and result["lock_sha256"] == lock_sha and result["configuration"] == config
                  and c.sha(root / "selected.pt") == result["selected_checkpoint_sha256"]
                  and c.sha(root / "source_validation.npz") == result["validation_archive_sha256"],
                  "SOURCE_ADAPT_COMPLETED_ARTIFACT_CHANGED")
        return result
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, validation = c.load_source(unit["fold"], "train"), c.load_source(unit["fold"], "val")
    arrays = source_arrays(train, unit["arm"])
    model, metadata = initialized_model(unit)
    initial_sha = state_hash(model.state_dict())
    model.to(device)
    optimizer = build_optimizer(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    optimizer_groups = [{key: value for key, value in group.items() if key != "params"}
                        for group in optimizer.param_groups]
    seed_training(unit["seed"])
    state = dict(epoch=1, cursor=0, update=0, attempt=0, skips=0, phase="TRAIN",
                 samples=0, successful_samples=0, best_score=None, best_epoch=None, best_update=None,
                 stale=0, history=[], counters={}, training_seconds=0.0, validation_seconds=0.0,
                 peak_gpu_allocated_bytes=0, peak_gpu_reserved_bytes=0)
    last, selected_path = root / "last.pt", root / "selected.pt"
    root.mkdir(parents=True, exist_ok=True)
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        c.require(saved["unit"] == unit and saved["lock_sha256"] == lock_sha
                  and saved["initial_state_sha256"] == initial_sha and saved["configuration"] == config,
                  "SOURCE_ADAPT_RESUME_IDENTITY_CHANGED")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"])
        state = saved["state"]
        del saved
        rollback_unpersisted_interval(root, state, unit, c.sha(last))
        c.write(root / "history.json", state["history"])
    else:
        c.require(not (root / "BEGIN.json").exists(), "SOURCE_ADAPT_BEGIN_WITHOUT_CHECKPOINT")
        checkpoint(last, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)
        c.write(root / "BEGIN.json", dict(unit=unit, lock_sha256=lock_sha, configuration=config,
                                         initial_state_sha256=initial_sha, build=metadata,
                                         actual_optimizer_groups=optimizer_groups, environment=native._environment(device),
                                         started_unix=time.time()))
    began = time.perf_counter()
    recovery_events = c.read(root / "RECOVERY_ACCOUNTING.json") if (root / "RECOVERY_ACCOUNTING.json").exists() else []
    discarded_updates = {number for event in recovery_events for number in event["discarded_logical_update_numbers"]}
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    while state["phase"] != "COMPLETE":
        if state["phase"] == "VALIDATE":
            c.require(0 < state["update"] <= config["max_successful_updates"]
                      and state["update"] % config["validation_interval"] == 0,
                      "SOURCE_ADAPT_REGISTERED_VALIDATION_COORDINATE_REQUIRED")
            started = time.perf_counter()
            value, scores, _, output = native._score(model, validation, device, config["microbatch"])
            path = root / "validations" / ("update_" + str(state["update"]).zfill(7) + ".npz")
            c.save_npz(path, queries=output["queries"], learned_anchor=output["learned_anchor"])
            improved, stopped = selection_transition(state, value, config)
            state["validation_seconds"] += time.perf_counter() - started
            row = dict(validation_index=len(state["history"]) + 1, epoch=state["epoch"], update=state["update"],
                       attempt=state["attempt"], sample_presentations=state["samples"], **state["counters"],
                       source_validation=scores, selected=improved, best_epoch=state["best_epoch"],
                       best_update=state["best_update"], stale=state["stale"],
                       compact_validation_path=path.relative_to(root).as_posix(), compact_validation_sha256=c.sha(path),
                       learning_rate_next_update=[group["lr"] for group in optimizer.param_groups])
            state["history"].append(row)
            if improved:
                checkpoint(selected_path, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)
            state["counters"] = {}
            state["phase"] = "COMPLETE" if stopped or state["update"] >= config["max_successful_updates"] else "TRAIN"
            c.write(root / "history.json", state["history"])
            checkpoint(last, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)
            print("VALIDATION", unit["name"], state["update"], value, "best", state["best_update"], flush=True)
            del output
            continue
        c.require(state["update"] < config["max_successful_updates"], "SOURCE_ADAPT_UPDATE_LIMIT_WITHOUT_VALIDATION")
        order = np.random.default_rng(np.random.SeedSequence(
            [unit["seed"], state["epoch"], config["epoch_shuffle_seed_suffix"]])).permutation(len(train["raw"]))
        if state["cursor"] >= len(order):
            state["epoch"] += 1
            state["cursor"] = 0
            continue
        start = state["cursor"]
        batch = order[start:start + config["effective_batch"]]
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        sums, counts = compute_gradients(model, arrays, batch, device, config, pack=train)
        if device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(device))
        next_state = deepcopy(state)
        next_state.update(attempt=state["attempt"] + 1, update=state["update"] + 1,
                          cursor=start + len(batch), samples=state["samples"] + len(batch),
                          successful_samples=state["successful_samples"] + len(batch),
                          training_seconds=state["training_seconds"] + time.perf_counter() - started)
        native._capture_gpu_peak(next_state, device)
        for key in sums:
            next_state["counters"][key + "_sum"] = next_state["counters"].get(key + "_sum", 0.0) + sums[key]
            next_state["counters"][key + "_count"] = next_state["counters"].get(key + "_count", 0) + counts[key]
        if next_state["update"] % config["validation_interval"] == 0:
            next_state["phase"] = "VALIDATE"
        record = dict(unit_name=unit["name"], epoch=state["epoch"], update=next_state["update"],
                      attempt=next_state["attempt"], cursor_after=next_state["cursor"], samples=len(batch),
                      denominators=batch_denominators(arrays, batch), loss_sums=sums, loss_counts=counts,
                      gradient_finite=True, native_auxiliary_objectives=[], target_scored=False,
                      forward_microbatches=math.ceil(len(batch) / config["microbatch"]))
        record["recomputed_from_checkpoint"] = next_state["update"] in discarded_updates
        path = root / "steps" / ("update_" + str(next_state["update"]).zfill(7) + ".json")
        c.require(not path.exists(), "SOURCE_ADAPT_LOGICAL_STEP_ALREADY_EXISTS")
        c.write(path, dict(record, status="OPTIMIZER_PENDING"))
        optimizer.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(device))
        c.write(path, dict(record, status="COMPLETE", physical_optimizer_step_success=True))
        state = next_state
    c.require(selected_path.is_file() and state["best_update"] > 0, "SOURCE_ADAPT_NO_SELECTED_CHECKPOINT")
    selected = torch.load(selected_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model"], strict=True)
    value, scores, cells, output = native._score(model, validation, device, config["microbatch"])
    c.require(abs(value - state["best_score"]) <= 1e-10, "SOURCE_ADAPT_FRESH_SELECTED_SOURCE_RESTORE_FAILED")
    archive_path = (root / "source_validation.npz").resolve()
    c.require(archive_path.is_relative_to(c.PRIVATE.resolve()), "SOURCE_ADAPT_ARCHIVE_OUTSIDE_PRIVATE_STAGE")
    c.save_npz(archive_path, **output, **{key: validation[key] for key in io.ARCHIVE_FIELDS})
    c.write(root / "per_cell_source_validation.json", cells)
    result = dict(status="COMPLETE", unit=unit, configuration=config, build=metadata, new_fit=True,
                  lock_sha256=lock_sha, initial_state_sha256=initial_sha, selected_epoch=state["best_epoch"],
                  selected_update=state["best_update"], successful_updates=state["update"], attempts=state["attempt"],
                  validations_completed=len(state["history"]), epochs_completed=state["epoch"],
                  source_validation=scores, selected_checkpoint_sha256=c.sha(selected_path),
                  validation_archive_sha256=c.sha(root / "source_validation.npz"), history_sha256=c.sha(root / "history.json"),
                  actual_optimizer_groups=optimizer_groups, supervision_space="native_soh", source_only=True,
                  global_denominator_preserved=True, update0_eligible=False, target_scored=False,
                  training_seconds=state["training_seconds"], validation_seconds=state["validation_seconds"],
                  seconds_this_invocation=time.perf_counter() - began,
                  stop_reason="PATIENCE" if state["stale"] >= config["patience"] else "SUCCESSFUL_UPDATE_CAP",
                  peak_gpu_allocated_bytes=state["peak_gpu_allocated_bytes"],
                  peak_gpu_reserved_bytes=state["peak_gpu_reserved_bytes"], environment=native._environment(device))
    result["physical_work"] = physical_work(root)
    c.require(result["physical_work"]["known_physical_successful_optimizer_steps"]
              - result["physical_work"]["discarded_successful_optimizer_steps"] == state["update"],
              "SOURCE_ADAPT_PHYSICAL_LOGICAL_STEP_ACCOUNTING_MISMATCH")
    c.write(receipt_path, result)
    del model, optimizer, scaler, train, validation, arrays, output, selected
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def fit(unit, device="cuda"):
    try:
        return _fit(unit, device)
    except BaseException as error:
        c.write(c.PRIVATE / "fits" / unit["name"] / "incidents" / ("failure_" + str(time.time_ns()) + ".json"),
                dict(unit=unit, type=type(error).__name__, message=str(error), unix=time.time(),
                     required_resume_policy="same_execution_identity", target_scored=False,
                     partial_forward_label_visits_before_intent="UNKNOWN_IF_FAILURE_PRECEDED_INTENT"))
        raise
