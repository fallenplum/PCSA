"""Source-only FP32 fits with durable per-update optimizer recovery."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import traceback
import uuid

import numpy as np
import torch

from . import common as c
from . import io
from .losses import microbatch_objective
from .model import build
from scripts.common_flow_state_encoder_factorial.common import process_lock
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, seed_training


def configuration(arm):
    if arm not in c.ARMS:
        raise ValueError("REGISTERED_PHYSICAL_VIEW_ARM_REQUIRED")
    cfg = fair.configuration("B0-FAIR")
    cfg.update(
        arm=arm, auxiliary_cutoffs=[40, 60, 80], auxiliary_cutoff_weight=.25,
        diagnostic_weight=.05 if arm.endswith("_D") else 0.,
        diagnostic_huber_delta=1.,
        diagnostic_reduction="valid_bins_then_phases_then_lags_then_anchors_then_cells",
        diagnostic_forward="K100_only;causal_history_before_pooling",
        stochastic_order="main_then_auxiliary_per_microbatch",
        full_effective_batch_denominators=True,
        recovery_storage="full_each_successful_update;clipped_gradient_INTENT_until_snapshot",
        initial_state_eligible_for_selection=False,
        max_successful_updates=4000, earliest_stopping_update=2500)
    return cfg


def _atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                default=c.json_value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _public_root():
    return getattr(c, "PUBLIC", c.ROOT / "results/sr111_physical_view_v1")


def initialized_model(unit, lock):
    archive, entry = c.initializer(unit["seed"])
    saved = torch.load(archive, map_location="cpu", weights_only=True)
    if (saved["untrained"] is not True or saved["seed"] != unit["seed"]
            or saved["arm"] != "PM16" or c.sha(archive) != entry["sha256"]):
        raise ValueError("AUTHENTICATED_UNTRAINED_PM16_INITIALIZER_REQUIRED")
    network, metadata = build(unit["arm"], unit["seed"], base_state=saved["model"])
    if metadata["original_PM16_initial_state_sha256"] != entry["initial_state_sha256"]:
        raise ValueError("PM16_INITIALIZATION_STATE_IDENTITY_MISMATCH")
    key = f"{unit['arm']}/{unit['seed']}"
    if key in lock.get("initializations", {}):
        registered = lock["initializations"][key]
        expected = registered if isinstance(registered, str) else registered["initial_state_sha256"]
        if parameter_hash(network) != expected:
            raise ValueError("PHYSICAL_VIEW_ARM_INITIALIZATION_CHANGED")
    metadata["PM16_initializer_archive_sha256"] = entry["sha256"]
    return network, metadata


def _save_prediction(path, output, pack):
    fields = dict(output)
    for key in ("target_encoded", "score_mask", "loss_mask", "ids", "domains",
                "query_records", "anchor_label_encoded", "anchor_capacity_state",
                "legacy_score_mask", "original_target_mask", "scaler_sha256"):
        if key in pack:
            fields[key] = pack[key]
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **fields)
    os.replace(temporary, path)


def _fit(unit, device="cuda"):
    if str(device).startswith("cuda"):
        selected_device = torch.device(device)
        if selected_device.index is not None:
            torch.cuda.set_device(selected_device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lock = c.verify_lock()
    if unit not in c.units():
        raise ValueError("UNREGISTERED_TRAINING_UNIT")
    cfg = configuration(unit["arm"])
    root = c.PRIVATE / "fits" / unit["name"]
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = _public_root() / "fits" / (unit["name"] + ".json")
    lock_path = c.REPORT / "EXPERIMENT_LOCK.json"
    lock_sha = c.sha(lock_path)
    if receipt_path.is_file():
        receipt = c.read(receipt_path)
        if receipt["status"] != "COMPLETE" or receipt["lock_sha256"] != lock_sha:
            raise ValueError("EXISTING_FIT_RECEIPT_IDENTITY_MISMATCH")
        for filename, key in (("selected.pt", "selected_checkpoint_sha256"),
                              ("source_validation.npz", "source_prediction_sha256"),
                              ("history.json", "history_sha256")):
            if c.sha(root / filename) != receipt[key]:
                raise ValueError("EXISTING_FIT_ARTIFACT_IDENTITY_MISMATCH")
        return receipt

    train = io.load_data(unit["fold"], "train")
    validation = io.load_data(unit["fold"], "val")
    if not np.array_equal(train["query_records"], c.QUERY):
        raise ValueError("FIXED_QUERY_COORDINATES_REQUIRED")
    network, metadata = initialized_model(unit, lock)
    network = network.to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    seed_training(unit["seed"])
    gpu = str(device).startswith("cuda")
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    invocation = uuid.uuid4().hex
    environment = dict(
        python=platform.python_version(), torch=str(torch.__version__),
        system=platform.system(), device=str(device), precision="FP32",
        cpu_threads=torch.get_num_threads(), cuda=torch.version.cuda)
    if gpu:
        environment["GPU"] = torch.cuda.get_device_name()
    ledger = root / "EXECUTION_LEDGER.jsonl"
    _append(ledger, dict(event="INVOCATION_BEGIN", invocation=invocation,
                         utc=datetime.now(timezone.utc).isoformat(), environment=environment))
    state = dict(
        update=0, attempt=0, epoch=1, cursor=0, samples=0,
        best_score=float("inf"), best_update=None, stale=0, last_validated=0,
        history=[], training_seconds=0., validation_seconds=0., checkpoint_seconds=0.,
        cuda_event_seconds=0., main_future_label_visits=0, main_anchor_label_visits=0,
        auxiliary_future_label_visits=0, auxiliary_anchor_label_visits=0,
        diagnostic_target_visits=0, diagnostic_valid_cell_visits=0,
        auxiliary_cutoff_counts={"40": 0, "60": 0, "80": 0},
        recoveries=0, recovered_pending_updates=0,
        physical_pending_optimizer_status="NONE")
    last = root / "last.pt"
    pending = root / "pending.pt"

    def checkpoint(path):
        _atomic_torch_save(path, dict(
            unit=unit, lock_sha256=lock_sha, initial_state_sha256=metadata["initial_state_sha256"],
            model=network.state_dict(), optimizer=optimizer.state_dict(),
            rng=rng_state(), state=deepcopy(state), configuration=cfg))

    if last.exists():
        snapshot = torch.load(last, map_location=device, weights_only=False)
        if snapshot["unit"] != unit or snapshot["lock_sha256"] != lock_sha:
            raise ValueError("RESUME_UNIT_OR_LOCK_MISMATCH")
        network.load_state_dict(snapshot["model"], strict=True)
        optimizer.load_state_dict(snapshot["optimizer"])
        restore_rng(snapshot["rng"])
        state = snapshot["state"]
        state["recoveries"] += 1
        if pending.exists():
            intent = torch.load(pending, map_location="cpu", weights_only=False)
            if intent["unit"] != unit or intent["lock_sha256"] != lock_sha:
                raise ValueError("PENDING_GRADIENT_INTENT_IDENTITY_MISMATCH")
            if intent["previous_update"] == state["update"]:
                named = dict(network.named_parameters())
                if set(named) != set(intent["gradients"]):
                    raise ValueError("PENDING_GRADIENT_PARAMETER_IDENTITY_MISMATCH")
                for name, gradient in intent["gradients"].items():
                    named[name].grad = (None if gradient is None else
                                        gradient.to(device=device, copy=True))
                optimizer.step()
                restore_rng(intent["rng_after_forward"])
                recoveries = state["recoveries"]
                state = intent["next_state"]
                state["recoveries"] = recoveries
                state["recovered_pending_updates"] += 1
                state["physical_pending_optimizer_status"] = "ORIGINAL_APPLY_BEFORE_SNAPSHOT_UNKNOWN"
                checkpoint(last)
                _append(ledger, dict(event="RECOVER_PENDING_WITHOUT_FORWARD", invocation=invocation,
                                     update=state["update"], original_physical_apply="UNKNOWN"))
            elif intent["next_state"]["update"] == state["update"]:
                _append(ledger, dict(event="RECOVER_ALREADY_SNAPSHOTTED_PENDING", invocation=invocation,
                                     update=state["update"]))
            else:
                raise ValueError("PENDING_GRADIENT_UPDATE_SEQUENCE_MISMATCH")
            pending.unlink()
    else:
        if (root / "BEGIN.json").exists() or pending.exists():
            raise RuntimeError("MISSING_ORIGINAL_RESUME_STATE_NO_REINITIALIZATION")
        c.write(root / "BEGIN.json", dict(
            unit=unit, configuration=cfg, build=metadata, lock_sha256=lock_sha,
            environment=environment, optimizer_updates=0))
        checkpoint(last)

    queries = c.QUERY - 1
    target = train["target_encoded"][:, queries]
    future_valid = train["loss_mask"][:, queries]
    anchor_target = train["anchor_label_encoded"]
    anchor_valid = train["anchor_capacity_state"] == 1
    started = time.perf_counter()
    while True:
        if state["update"] > state["last_validated"] and state["update"] % 100 == 0:
            stamp = time.perf_counter()
            output = io.predict(network, validation, device=device, microbatch=cfg["microbatch"])
            scores, cells = metrics.score(
                output["prediction"], validation["target_encoded"], validation["score_mask"],
                validation["domains"], validation["ids"])
            score = scores["full"]["point_MAPE"]
            state["best_score"], state["best_update"], state["stale"], improved = fair.update_selection(
                score, state["update"], state["best_score"], state["best_update"], state["stale"], cfg)
            state["last_validated"] = state["update"]
            row = dict(update=state["update"], samples=state["samples"],
                       source_validation=scores, selected=improved, stale=state["stale"])
            state["validation_seconds"] += time.perf_counter() - stamp
            state["history"].append(row)
            c.write(root / "history.json", state["history"])
            if improved:
                checkpoint(root / "selected.pt")
                _save_prediction(root / "source_validation.npz", output, validation)
                c.write(root / "source_cells.json", cells)
            checkpoint(last)
            c.write(_public_root() / "progress" / (unit["name"] + ".json"), dict(
                status="SOURCE_TRAINING", unit=unit, successful_updates=state["update"],
                selected_update=state["best_update"], stale=state["stale"]))
            print("VALIDATION", unit["name"], state["update"], state["best_update"], score, flush=True)
            del output
        if (state["update"] >= 4000
                or (state["update"] >= 2500 and state["stale"] >= 10)):
            break
        network.train()
        stamp = time.perf_counter()
        if gpu:
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
        order = fair.epoch_order(len(target), unit["seed"], state["epoch"])
        batch = order[state["cursor"]:state["cursor"] + 32]
        qden = int(future_valid[batch].sum())
        aden = int(anchor_valid[batch].sum())
        auxiliary_cutoff = (40, 60, 80)[state["update"] % 3]
        aux_anchor_valid = train["capacity_state"][:, auxiliary_cutoff - 1] == 1
        auxden = int(aux_anchor_valid[batch].sum())
        diagnostic_mask = train["diagnostic_mask"][batch]
        diagden = int(diagnostic_mask.reshape(len(batch), -1).any(-1).sum())
        if not network.has_diagnostic_head:
            diagden = 0
        batch_hash = hashlib.sha256(batch.astype(np.int64).tobytes()).hexdigest()
        _append(ledger, dict(event="STEP_BEGIN", invocation=invocation,
                             previous_update=state["update"], batch_sha256=batch_hash,
                             auxiliary_cutoff=auxiliary_cutoff))
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        for offset in range(0, len(batch), cfg["microbatch"]):
            ix = batch[offset:offset + cfg["microbatch"]]
            def tensor(value, dtype=None):
                return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)
            loss, components = microbatch_objective(
                network, io.inputs(train, ix, device),
                tensor(np.where(future_valid[ix], target[ix], 0.)), tensor(future_valid[ix]),
                tensor(np.where(anchor_valid[ix], anchor_target[ix], 0.)), tensor(anchor_valid[ix]),
                qden, aden, auxiliary_cutoff,
                tensor(np.where(aux_anchor_valid[ix], train["target_encoded"][ix, auxiliary_cutoff - 1], 0.)),
                tensor(aux_anchor_valid[ix]), auxden,
                tensor(train["diagnostic_target"][ix], torch.float32),
                tensor(train["diagnostic_mask"][ix], torch.bool), diagden)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("NONFINITE_FP32_SOURCE_TRAINING_LOSS")
            loss.backward()
            for key, value in components.items():
                losses[key] = losses.get(key, 0.) + float(value.detach())
        if not fair.finite_gradients(network):
            raise RuntimeError("NONFINITE_FP32_SOURCE_TRAINING_GRADIENT")
        activation = None
        if state["update"] < 2 or (state["update"] + 1) % 100 == 0:
            activation = {}
            for name in ("physical_adapter", "fusion", "diagnostic_head"):
                module = getattr(network, name, None)
                if module is None:
                    continue
                gradients = [parameter.grad.detach().square().sum()
                             for parameter in module.parameters() if parameter.grad is not None]
                activation[name] = dict(
                    parameter_norm=float(torch.stack([
                        parameter.detach().square().sum() for parameter in module.parameters()]).sum().sqrt()),
                    gradient_norm_before_clip=(float(torch.stack(gradients).sum().sqrt())
                                               if gradients else 0.))
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(network.parameters(), 1.))
        if not np.isfinite(gradient_norm):
            raise RuntimeError("NONFINITE_SOURCE_GRADIENT_NORM")
        event_seconds = 0.
        if gpu:
            event_end.record()
            event_end.synchronize()
            event_seconds = event_start.elapsed_time(event_end) / 1000.
        next_state = deepcopy(state)
        next_state["update"] += 1
        next_state["attempt"] += 1
        next_state["samples"] += len(batch)
        next_state["cursor"] += len(batch)
        if next_state["cursor"] == len(target):
            next_state["epoch"] += 1
            next_state["cursor"] = 0
        next_state["training_seconds"] += time.perf_counter() - stamp
        next_state["cuda_event_seconds"] += event_seconds
        next_state["main_future_label_visits"] += qden
        next_state["main_anchor_label_visits"] += aden
        next_state["auxiliary_future_label_visits"] += qden
        next_state["auxiliary_anchor_label_visits"] += auxden
        next_state["auxiliary_cutoff_counts"][str(auxiliary_cutoff)] += 1
        if network.has_diagnostic_head:
            next_state["diagnostic_target_visits"] += int(diagnostic_mask.sum())
            next_state["diagnostic_valid_cell_visits"] += diagden
        record = dict(
            event="STEP_COMMIT", invocation=invocation, update=next_state["update"],
            batch_sha256=batch_hash, samples=len(batch), losses=losses,
            gradient_norm_before_clip=gradient_norm, auxiliary_cutoff=auxiliary_cutoff,
            query_denominator=qden, anchor_denominator=aden,
            auxiliary_anchor_denominator=auxden, diagnostic_cell_denominator=diagden,
            cuda_event_seconds=event_seconds, adapter_and_head_activation=activation)
        payload = dict(
            unit=unit, lock_sha256=lock_sha, previous_update=state["update"],
            next_state=next_state, record=record,
            gradients={name: None if parameter.grad is None else parameter.grad.detach().cpu().clone()
                       for name, parameter in network.named_parameters()},
            rng_after_forward=rng_state())
        checkpoint_stamp = time.perf_counter()
        _atomic_torch_save(pending, payload)
        optimizer.step()
        state = next_state
        checkpoint(last)
        _append(ledger, record)
        pending.unlink()
        state["checkpoint_seconds"] += time.perf_counter() - checkpoint_stamp
        del payload

    selected = torch.load(root / "selected.pt", map_location="cpu", weights_only=False)
    if selected["state"]["update"] != state["best_update"]:
        raise ValueError("SELECTED_CHECKPOINT_UPDATE_MISMATCH")
    best = next(row for row in state["history"] if row["update"] == state["best_update"])
    public_state = {key: value for key, value in state.items()
                    if key not in ("history", "best_score")}
    _append(ledger, dict(event="FIT_COMPLETE", invocation=invocation,
                         update=state["update"], selected_update=state["best_update"]))
    receipt = dict(
        status="COMPLETE", unit=unit, configuration=cfg, build=metadata,
        lock_sha256=lock_sha, environment=environment,
        successful_updates=state["update"], sample_presentations=state["samples"],
        selected_update=state["best_update"], source_validation=best["source_validation"],
        selected_checkpoint_sha256=c.sha(root / "selected.pt"),
        resume_checkpoint_sha256=c.sha(last),
        source_prediction_sha256=c.sha(root / "source_validation.npz"),
        history_sha256=c.sha(root / "history.json"), execution_ledger_sha256=c.sha(ledger),
        source_only=True, target_label_reads=0, runtime=public_state,
        seconds_this_invocation=time.perf_counter() - started,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else 0,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else 0,
        cuda_event_scope="forward_backward_clip;shared_device_contention_possible",
        two_seed_historical_results_reused=False,
        failure_ledger_present=(root / "FAILURES.jsonl").is_file())
    c.write(receipt_path, receipt)
    del network, optimizer, train, validation
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    return receipt


def fit(unit, device="cuda"):
    root = c.PRIVATE / "fits" / unit["name"]
    with process_lock(root / "process.lock"):
        try:
            return _fit(unit, device)
        except Exception as error:
            _append(root / "FAILURES.jsonl", dict(
                event="FIT_FAILURE", utc=datetime.now(timezone.utc).isoformat(),
                unit=unit, exception_type=type(error).__name__, message=str(error),
                traceback=traceback.format_exc(),
                selected_target_results_used=False,
                recovery_rule="same_checkpoint_optimizer_RNG_cursor;no_reinitialization"))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", required=True)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    matches = [unit for unit in c.units() if unit["name"] == arguments.unit]
    if len(matches) != 1:
        raise ValueError("EXACT_REGISTERED_UNIT_NAME_REQUIRED")
    receipt = fit(matches[0], device=arguments.device)
    print(json.dumps(dict(status=receipt["status"], unit=receipt["unit"],
                          selected_update=receipt["selected_update"])), flush=True)


if __name__ == "__main__":
    main()
