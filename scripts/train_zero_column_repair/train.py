"""Successful-update training, group-macro selection and durable same-unit resume.

Optimizer attempts are reserved in an independent append-only cost journal.
A batch checkpoint atomically commits the post-step model and next offset before
its journal reservation is settled. A reservation lacking a durable post-step
checkpoint remains conservatively charged as a discarded physical update.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import common as c
from scripts.condition_generalization import metrics
from src.models.causal_delta_bridge.model import state_hash
from .model import build, SHARED_DIM, RAW_DIM, INPUT_DIM

FEATURE_KEYS = ("features", "anchor")
MAX_UPDATES, MAX_ATTEMPTS, EVAL_EVERY, MIN_UPDATES, PATIENCE = 800, 1000, 25, 200, 6
MAX_CONFIGURATIONS, RECOVERY_UPDATES = 8, 200
GLOBAL_EFFECTIVE_UPDATES, GLOBAL_ACTUAL_UPDATES = 6400, 6600


def nested_hash(value):
    from scripts.valid_support_horizon.train import nested_hash as original
    return original(value)


def _split(unit):
    return unit.get("split", unit.get("task"))


def _sources(pack):
    return pack["sources"] if "sources" in pack else pack["domains"]


def to_device(pack, indices, device, arm=None):
    from .guard import apply_guard
    features = np.asarray(pack["features"][indices])
    c.require(features.ndim == 2 and features.shape[1] == INPUT_DIM,
              "SAME_RIDGE_SCALE_FEATURES_REQUIRE_B_882")
    c.require("guard_zero_columns" in pack, "FROZEN_TRAIN_ZERO_COLUMNS_REQUIRED")
    # Apply to FULL in its certified FP64 representation, then follow the exact
    # historical FP32 transport and NM content-zeroing order. No scaler changes.
    features = apply_guard(features, pack["guard_zero_columns"])
    features = np.ascontiguousarray(features, dtype=np.float32).copy()
    if arm == "Summary-MLP-NM":
        features[:, SHARED_DIM:SHARED_DIM + RAW_DIM] = 0.
    anchor = np.ascontiguousarray(pack["anchor"][indices], dtype=np.float32)
    return [torch.from_numpy(features).to(device), torch.from_numpy(anchor).to(device)]


def evaluate_model(model, pack, device, **unused):
    """A validation call never changes the caller's training/evaluation mode."""
    was_training = model.training
    queries = []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(pack["ids"]), 32):
                out, _ = model(*to_device(pack, slice(start, start + 32), device, model.arm))
                c.require(bool(torch.isfinite(out).all()), "NONFINITE_EVAL_QUERIES")
                queries.append(out.detach().float().cpu().numpy())
        c.require(bool(queries), "EMPTY_VALIDATION_PACK")
        q = np.concatenate(queries)
        prediction = metrics.dense_from_queries(q)
        summary, rows = metrics.score(prediction, pack["target_encoded"], pack["target_mask"],
            pack["ids"], _sources(pack), pack["split_groups"])
        return q, prediction, summary, rows
    finally:
        model.train(was_training)


def save_evaluation(path, queries, prediction, pack):
    arrays = dict(queries=queries, prediction=prediction, target_encoded=pack["target_encoded"],
        target_mask=pack["target_mask"], ids=pack["ids"], sources=_sources(pack), domains=_sources(pack),
        split_groups=pack["split_groups"], anchor=pack["anchor"],
        query_cycles=c.query_cycles(), query_indices=c.query_indices(), target_support=np.asarray("V1.1"))
    for key in ("provenance", "physical_cell_ids", "capacity_state", "original_experiment_groups"):
        if key in pack:
            arrays[key] = pack[key]
    c.save_npz(path, **arrays)


def capture_rng(generator, device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(), "shuffle": generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def restore_rng(state, generator, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    generator.set_state(state["shuffle"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def save_checkpoint(path, state):
    """Serialize once; retry only the final replacement on Windows sharing locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.25)


class UpdateBudget:
    """Serial execution journal; uncertain physical steps retain their cost.

    A root orchestrator may instead provide the same reserve/settle/reconcile/
    unit_counts interface. The default journal binds all units to one lock.
    """
    def __init__(self, path, lock_sha256, unit_ids):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        c.require(len(unit_ids) == len(set(unit_ids)) and 0 <= len(unit_ids) <= MAX_CONFIGURATIONS,
                  "NEW_TRAINING_MATRIX_LIMIT")
        effective_limit = MAX_UPDATES * len(unit_ids)
        actual_limit = effective_limit + RECOVERY_UPDATES
        self.identity = {"lock_sha256": lock_sha256, "unit_ids": sorted(unit_ids),
            "max_actual_updates": actual_limit, "max_effective_updates": effective_limit,
            "max_unit_attempts": MAX_ATTEMPTS}
        self.reservations = {}
        self._charged_updates = 0
        self._counts = {uid: {"attempted": 0, "successful": 0, "amp_skipped": 0,
            "uncertain_or_abandoned": 0, "charged_updates": 0} for uid in unit_ids}
        if self.path.exists():
            raw = self.path.read_bytes()
            c.require(not raw or raw.endswith(b"\n"), "PARTIAL_BUDGET_JOURNAL_REQUIRES_REPAIR")
            events = [json.loads(line) for line in raw.splitlines()]
            c.require(events and events[0] == {"event": "IDENTITY", **self.identity},
                      "BUDGET_JOURNAL_IDENTITY_CHANGED")
            for event in events[1:]:
                self._apply(event)
        else:
            self._append({"event": "IDENTITY", **self.identity}, apply=False)

    def _apply(self, event):
        token = event["token"]
        if event["event"] == "RESERVE":
            c.require(token not in self.reservations, "DUPLICATE_BUDGET_RESERVATION")
            c.require(event["unit_id"] in self._counts, "UNKNOWN_BUDGET_UNIT")
            self.reservations[token] = {**event, "outcome": "PENDING"}
            count = self._counts[event["unit_id"]]
            count["attempted"] += 1
            count["uncertain_or_abandoned"] += 1
            count["charged_updates"] += 1
            self._charged_updates += 1
        else:
            c.require(token in self.reservations, "UNKNOWN_BUDGET_RESERVATION")
            c.require(self.reservations[token]["outcome"] == "PENDING", "BUDGET_RESERVATION_ALREADY_SETTLED")
            self.reservations[token]["outcome"] = event["outcome"]
            count = self._counts[self.reservations[token]["unit_id"]]
            if event["outcome"] == "SUCCESS":
                count["successful"] += 1
                count["uncertain_or_abandoned"] -= 1
            elif event["outcome"] == "AMP_SKIPPED":
                count["amp_skipped"] += 1
                count["uncertain_or_abandoned"] -= 1
                count["charged_updates"] -= 1
                self._charged_updates -= 1
            else:
                c.require(event["outcome"] == "ABANDONED", "UNKNOWN_BUDGET_OUTCOME")

    def _append(self, event, *, apply=True):
        payload = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        with self.path.open("ab") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        if apply:
            self._apply(event)

    @property
    def charged_updates(self):
        return self._charged_updates

    def unit_counts(self, unit_id):
        return dict(self._counts[unit_id])

    def reserve(self, unit_id, next_update):
        c.require(unit_id in self.identity["unit_ids"], "UNREGISTERED_BUDGET_UNIT")
        c.require(type(next_update) is int and 1 <= next_update <= MAX_UPDATES,
                  "PER_UNIT_EFFECTIVE_UPDATE_LIMIT")
        if self.unit_counts(unit_id)["attempted"] >= MAX_ATTEMPTS:
            return None, "MAX_ATTEMPTS"
        if self.charged_updates >= self.identity["max_actual_updates"]:
            return None, "GLOBAL_ACTUAL_UPDATE_LIMIT"
        token = len(self.reservations) + 1
        self._append({"event": "RESERVE", "token": token, "unit_id": unit_id,
                      "effective_next_update": int(next_update)})
        return token, None

    def settle(self, token, successful):
        outcome = "SUCCESS" if successful else "AMP_SKIPPED"
        old = self.reservations[token]["outcome"]
        if old != "PENDING":
            c.require(old == outcome, "BUDGET_CHECKPOINT_OUTCOME_MISMATCH")
            return
        self._append({"event": "SETTLE", "token": token, "outcome": outcome})

    def reconcile(self, unit_id, state):
        token = state.get("pending_budget_token")
        if token is not None:
            c.require(self.reservations[token]["unit_id"] == unit_id, "BUDGET_CHECKPOINT_UNIT_MISMATCH")
            self.settle(token, state["pending_budget_successful"])
        for event in list(self.reservations.values()):
            if event["unit_id"] == unit_id and event["outcome"] == "PENDING":
                self._append({"event": "ABANDON", "token": event["token"], "outcome": "ABANDONED"})


def next_batch(state, size, generator):
    """Return an actual saved epoch permutation and the uncommitted next batch."""
    order = state["batch_order"]
    if order is None:
        order = torch.randperm(size, generator=generator).numpy()
        state["batch_order"] = order
        state["next_batch_offset"] = 0
    start = state["next_batch_offset"]
    return order[start:start + 32]


def _identity(unit, lock_sha):
    # The full lock authenticates split/scaler/schema/code/config/input hashes.
    return {"lock_sha256": lock_sha, "unit": unit,
        "guard_sha256": unit.get("guard_sha256"),
        "input_pipeline": "FULL_FP64_train_zero_assignment_then_FP32_then_NM_F_zero"}


def _validate_state(state, identity):
    c.require(all(state[k] == value for k, value in identity.items()), "RESUME_IDENTITY_CHANGED")
    c.require(state_hash(state["model"]) == state["model_state_sha256"], "CHECKPOINT_MODEL_HASH_CHANGED")
    for key in ("optimizer", "scaler", "rng"):
        c.require(nested_hash(state[key]) == state[key + "_state_sha256"], "CHECKPOINT_" + key.upper() + "_HASH_CHANGED")
    c.require(0 <= state["successful_updates"] <= MAX_UPDATES, "CHECKPOINT_EFFECTIVE_BUDGET_INVALID")
    c.require(state["last_eval_step"] <= state["successful_updates"], "CHECKPOINT_VALIDATION_AHEAD_OF_MODEL")


def _verify_contract(lock):
    training = lock.get("training", {})
    aliases = {"max_successful_updates": MAX_UPDATES, "max_updates": MAX_UPDATES,
        "max_attempts": MAX_ATTEMPTS, "max_optimizer_attempts": MAX_ATTEMPTS,
        "eval_every": EVAL_EVERY, "validation_every_updates": EVAL_EVERY,
        "minimum_updates": MIN_UPDATES, "patience": PATIENCE, "batch_size": 32,
        "lr": .0003, "weight_decay": .0001, "clip_norm": 1.0}
    for key, expected in aliases.items():
        if key in training:
            c.require(training[key] == expected, "TRAINING_CONTRACT_CHANGED_" + key)
    c.require("max_epochs" not in training, "EPOCH_BUDGET_FORBIDDEN")
    c.require(len(lock["units"]) <= MAX_CONFIGURATIONS, "NEW_CONFIGURATIONS_EXCEED_EIGHT")
    expected_effective = MAX_UPDATES * len(lock["units"])
    for key, expected in (("effective_total", expected_effective),
                          ("physical_total_including_recovery", expected_effective + RECOVERY_UPDATES)):
        if key in training:
            c.require(training[key] == expected, "TRAINING_CONTRACT_CHANGED_" + key)


def load_selected(unit, lock, device=None):
    c.require(unit in lock["units"], "UNIT_NOT_IN_FROZEN_MATRIX")
    device = torch.device(device if device is not None else lock["device"])
    directory = c.PRIVATE / "runs" / unit["unit_id"]
    state = torch.load(directory / "selected.pt", map_location=device, weights_only=False)
    _validate_state(state, _identity(unit, c.sha(c.LOCK)))
    model, hashes = build(unit["arm"], int(unit["seed"]), device)
    c.require(hashes["initial_state_sha256"] == unit["initial_state_sha256"]
        and hashes["shared_initial_sha256"] == unit["shared_initial_sha256"], "INITIAL_STATE_NOT_MATCHED_TO_LOCK")
    model.load_state_dict(state["model"], strict=True)
    return model, state


def fit(unit, lock, *, resume=True, budget=None):
    from .data import load_pack
    _verify_contract(lock)
    c.require(unit in lock["units"], "UNIT_NOT_IN_FROZEN_MATRIX")
    lock_sha = c.sha(c.LOCK)
    identity = _identity(unit, lock_sha)
    uid, split = unit["unit_id"], _split(unit)
    directory = c.PRIVATE / "runs" / uid
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path, resume_path, selected_path = [directory / name for name in ("receipt.json", "resume.pt", "selected.pt")]
    if receipt_path.exists():
        old = c.read(receipt_path)
        c.require(old["lock_sha256"] == lock_sha, "COMPLETED_UNIT_LOCK_CHANGED")
        if old["status"] in ("COMPLETE", "EXECUTION_LIMITED", "NO_QUERY_SUPERVISION"):
            for name, digest in old.get("private_artifact_sha256", {}).items():
                c.require(c.sha(directory / name) == digest, "COMPLETED_UNIT_ARTIFACT_CHANGED")
            for point in old.get("validation_checkpoints", []):
                c.authenticated(c.PRIVATE, point)
            return old
    train, val = load_pack(split, "train"), load_pack(split, "val")
    c.require(not set(train["ids"]) & set(val["ids"]), "TRAIN_VALIDATION_CELL_OVERLAP")
    c.require(train["features"].shape[1] == val["features"].shape[1] == INPUT_DIM, "PACK_FEATURE_DIM_CHANGED")
    device = torch.device(lock["device"])
    model, hashes = build(unit["arm"], int(unit["seed"]), device)
    c.require(all(hashes[key] == unit[key] for key in ("initial_state_sha256", "shared_initial_sha256")),
              "INITIAL_STATE_NOT_MATCHED_TO_LOCK")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = torch.Generator().manual_seed(int(unit["seed"]))
    budget = budget if budget is not None else UpdateBudget(c.PRIVATE / "optimizer_updates.jsonl", lock_sha,
                                                           [v["unit_id"] for v in lock["units"]])
    state = {**identity, "epoch": 1, "completed_epochs": 0, "batch_order": None, "next_batch_offset": 0,
        "epoch_supervised_attempts": 0, "successful_updates": 0, "effective_attempted_updates": 0,
        "effective_amp_skips": 0, "last_eval_step": 0, "stale_count": 0,
        "best": None, "best_step": None, "best_validation_event_id": None, "validation_history": [],
        "orders": [], "skipped_empty_batches": 0, "active": [], "nonzero": [], "seconds": 0.,
        "pending_budget_token": None, "pending_budget_successful": None, "stop_reason": None}
    started = time.monotonic()
    prior_seconds = 0.

    def snapshot():
        state["seconds"] = prior_seconds + time.monotonic() - started
        state["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        state["model_state_sha256"] = state_hash(state["model"])
        state["optimizer"], state["scaler"] = optimizer.state_dict(), scaler.state_dict()
        state["rng"] = capture_rng(generator, device)
        for key in ("optimizer", "scaler", "rng"):
            state[key + "_state_sha256"] = nested_hash(state[key])
        return state

    def commit():
        save_checkpoint(resume_path, snapshot())

    if resume_path.exists():
        c.require(resume, "EXISTING_UNIT_REQUIRES_SAME_IDENTITY_RESUME")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        _validate_state(state, identity)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], generator, device)
        prior_seconds = state["seconds"]
        started = time.monotonic()
    else:
        c.require(not budget.unit_counts(uid)["attempted"], "MISSING_RESUME_FOR_EXISTING_PHYSICAL_UPDATES")
        commit()
    budget.reconcile(uid, state)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    valid = train["target_mask"][:, c.query_indices()]
    target = np.where(valid, train["target_encoded"][:, c.query_indices()], np.float32(0))
    supervised_cells = int(valid.any(axis=1).sum())
    if not supervised_cells:
        receipt = {"status": "NO_QUERY_SUPERVISION", "unit_id": uid, "split": split,
            "arm": unit["arm"], "seed": unit["seed"], "lock_sha256": lock_sha,
            "stop_reason": "NO_QUERY_SUPERVISION", "effective_successful_updates": 0,
            "physical_successful_updates": 0, "physical_step_attempts": 0,
            "private_artifact_sha256": {"resume.pt": c.sha(resume_path)}}
        c.write(receipt_path, receipt)
        return receipt

    def validate():
        step = state["successful_updates"]
        if state["last_eval_step"] == step and state["validation_history"]:
            return
        _, _, summary, _ = evaluate_model(model, val, device)
        value = summary["full"]["mae"]
        c.require(value is not None and math.isfinite(value), "NO_GROUP_VALIDATION_SELECTION_SUPPORT")
        improved = state["best"] is None or value < state["best"]
        event_id = uid + "__validation_" + str(len(state["validation_history"]) + 1)
        state["last_eval_step"] = step
        if improved:
            state.update(best=value, best_step=step, best_validation_event_id=event_id, stale_count=0)
        else:
            state["stale_count"] += 1
        state["validation_history"].append({"validation_event_id": event_id, "step": step,
            "epoch": state["epoch"], "next_batch_offset": state["next_batch_offset"],
            "validation": summary, "selected": improved, "stale_count": state["stale_count"]})
        snapshot()
        # Write the independent validation state before marking the validation
        # complete in resume.pt. A crash before that commit simply replays the
        # due deterministic validation, without repeating an optimizer step.
        save_checkpoint(directory / "validation_checkpoints" / (f"step{step:06d}.pt"), state)
        if improved:
            save_checkpoint(selected_path, state)
        save_checkpoint(resume_path, state)
        c.write(directory / "history.json", state["validation_history"])
        print(f"{uid} update={step} val_group_MAE={value:.8f} best_step={state['best_step']} stale={state['stale_count']}", flush=True)

    try:
        model.train()
        while state["stop_reason"] is None:
            # A process can stop after the durable step checkpoint and before
            # its scheduled validation. Complete that event before any batch.
            if (state["successful_updates"] > state["last_eval_step"]
                    and state["successful_updates"] % EVAL_EVERY == 0):
                validate()
            if state["successful_updates"] >= MAX_UPDATES:
                state["stop_reason"] = "MAX_SUCCESSFUL_UPDATES"
                break
            if state["successful_updates"] >= MIN_UPDATES and state["stale_count"] >= PATIENCE:
                state["stop_reason"] = "EARLY_STOPPING"
                break
            if budget.unit_counts(uid)["attempted"] >= MAX_ATTEMPTS:
                state["stop_reason"] = "MAX_ATTEMPTS"
                break
            if state["batch_order"] is not None and state["next_batch_offset"] >= len(train["ids"]):
                if not state["epoch_supervised_attempts"]:
                    state["stop_reason"] = "EPOCH_NO_QUERY_SUPERVISION"
                    break
                state["orders"].append({"epoch": state["epoch"], "sample_order_sha256":
                    hashlib.sha256(np.asarray(state["batch_order"], dtype=np.int64).tobytes()).hexdigest()})
                state["completed_epochs"] += 1
                state["epoch"] += 1
                state["batch_order"], state["next_batch_offset"], state["epoch_supervised_attempts"] = None, 0, 0
                commit()
            batch = next_batch(state, len(train["ids"]), generator)
            # Save the actual permutation before executing its first batch.
            if state["next_batch_offset"] == 0:
                commit()
            mask = torch.from_numpy(np.ascontiguousarray(valid[batch])).to(device)
            if not int(mask.sum()):
                state["skipped_empty_batches"] += 1
                state["next_batch_offset"] += len(batch)
                commit()
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction, _ = model(*to_device(train, batch, device, unit["arm"]))
            y = torch.from_numpy(np.ascontiguousarray(target[batch])).to(device)
            loss = (prediction.float()[mask] - y.float()[mask]).square().mean()
            c.require(bool(torch.isfinite(loss)), "NONFINITE_QUERY_LOSS")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            active, nonzero, gradient_flags, gradient_names = set(state["active"]), set(state["nonzero"]), [], []
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    active.add(name)
                    gradient_names.append(name)
                    gradient_flags.append(parameter.grad.detach().ne(0).any())
            if gradient_flags:
                nonzero.update(name for name, flag in zip(gradient_names,
                    torch.stack(gradient_flags).cpu().tolist()) if flag)
            state["active"], state["nonzero"] = sorted(active), sorted(nonzero)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            token, reason = budget.reserve(uid, state["successful_updates"] + 1)
            if token is None:
                state["stop_reason"] = reason
                break
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < old_scale
            state["effective_attempted_updates"] += 1
            state["epoch_supervised_attempts"] += 1
            if skipped:
                state["effective_amp_skips"] += 1
            else:
                state["successful_updates"] += 1
            state["next_batch_offset"] += len(batch)
            state["pending_budget_token"], state["pending_budget_successful"] = token, not skipped
            commit()
            budget.settle(token, not skipped)
            # Checkpoints preceding a due validation recover that event once;
            # checkpoints following it retain last_eval_step and stale_count.
            if not skipped and state["successful_updates"] % EVAL_EVERY == 0:
                validate()
        if state["successful_updates"] > 0:
            validate()
        commit()
        save_checkpoint(directory / "last.pt", state)
        physical = budget.unit_counts(uid)
        c.require(state["successful_updates"] <= MAX_UPDATES and physical["attempted"] <= MAX_ATTEMPTS,
                  "PER_UNIT_UPDATE_LIMIT_EXCEEDED")
        c.require(budget.charged_updates <= budget.identity["max_actual_updates"], "GLOBAL_PHYSICAL_UPDATE_LIMIT_EXCEEDED")
        status = "COMPLETE" if state["stop_reason"] in ("EARLY_STOPPING", "MAX_SUCCESSFUL_UPDATES") else "EXECUTION_LIMITED"
        replay = {"status": "NO_SELECTED_CHECKPOINT"}
        summary = None
        selected_sha = selected_state_sha = None
        if selected_path.exists():
            selected = torch.load(selected_path, map_location=device, weights_only=False)
            _validate_state(selected, identity)
            event = next(e for e in state["validation_history"]
                         if e["validation_event_id"] == state["best_validation_event_id"])
            c.require(selected["best_validation_event_id"] == event["validation_event_id"]
                and selected["successful_updates"] == event["step"], "SELECTED_VALIDATION_EVENT_MISMATCH")
            model.load_state_dict(selected["model"], strict=True)
            q, dense, summary, _ = evaluate_model(model, val, device)
            metrics.assert_same(summary, event["validation"])
            save_evaluation(directory / "source_val.npz", q, dense, val)
            fresh, _ = build(unit["arm"], int(unit["seed"]), device)
            fresh.load_state_dict(selected["model"], strict=True)
            fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=.0003, weight_decay=.0001)
            fresh_optimizer.load_state_dict(selected["optimizer"])
            fresh_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            fresh_scaler.load_state_dict(selected["scaler"])
            restore_rng(selected["rng"], generator, device)
            for key, value in (("optimizer", fresh_optimizer.state_dict()), ("scaler", fresh_scaler.state_dict()),
                               ("rng", capture_rng(generator, device))):
                c.require(nested_hash(value) == selected[key + "_state_sha256"], "FULL_SELECTED_STATE_RESTORE_FAILED")
            rq, rdense, rsummary, _ = evaluate_model(fresh, val, device)
            c.require(nested_hash(capture_rng(generator, device)) == selected["rng_state_sha256"], "EVAL_CONSUMED_TRAINING_RNG")
            c.require(np.array_equal(q, rq) and np.array_equal(dense, rdense), "INDEPENDENT_SELECTED_REPLAY_FAILED")
            metrics.assert_same(summary, rsummary)
            replay = {"status": "PASS", "max_query_difference": float(np.max(np.abs(q - rq))),
                "optimizer_restored": True, "scaler_restored": True, "all_training_rng_restored": True,
                "validation_event_id": event["validation_event_id"], "best_step": event["step"]}
            selected_sha, selected_state_sha = c.sha(selected_path), selected["model_state_sha256"]
        c.write(directory / "replay.json", replay)
        c.write(directory / "history.json", state["validation_history"])
        c.write(directory / "orders.json", state["orders"])
        names = ["resume.pt", "last.pt", "history.json", "orders.json", "replay.json"]
        if selected_path.exists():
            names += ["selected.pt", "source_val.npz"]
        validation_checkpoints = [{"step": event["step"],
            "validation_event_id": event["validation_event_id"],
            "path": (directory / "validation_checkpoints" / ("step%06d.pt" % event["step"])).relative_to(c.PRIVATE).as_posix(),
            "sha256": c.sha(directory / "validation_checkpoints" / ("step%06d.pt" % event["step"]))}
            for event in state["validation_history"]]
        receipt = {"status": status, "unit_id": uid, "split": split, "task": split,
            "arm": unit["arm"], "seed": unit["seed"], "lock_sha256": lock_sha, **hashes,
            "selected_state_sha256": selected_state_sha, "selected_checkpoint_sha256": selected_sha,
            "best_step": state["best_step"], "best_validation_event_id": state["best_validation_event_id"],
            "completed_epochs": state["completed_epochs"] + int(state["batch_order"] is not None and state["next_batch_offset"] == len(train["ids"])),
            "epoch_boundary_transitions": state["completed_epochs"], "current_epoch": state["epoch"],
            "completed_full_traversals": state["completed_epochs"] + int(state["batch_order"] is not None and state["next_batch_offset"] == len(train["ids"])),
            "partial_offset": 0 if state["next_batch_offset"] == len(train["ids"]) else state["next_batch_offset"],
            "train_cells": len(train["ids"]),
            "next_batch_offset": state["next_batch_offset"], "stop_reason": state["stop_reason"],
            "effective_successful_updates": state["successful_updates"],
            "effective_step_attempts": state["effective_attempted_updates"], "effective_amp_skips": state["effective_amp_skips"],
            "physical_successful_updates": physical["successful"], "physical_step_attempts": physical["attempted"],
            "physical_amp_skips": physical["amp_skipped"], "physical_uncertain_or_abandoned_updates": physical["uncertain_or_abandoned"],
            "physical_charged_updates": physical["charged_updates"], "global_physical_charged_updates": budget.charged_updates,
            "skipped_empty_batches": state["skipped_empty_batches"], "supervised_train_cells": supervised_cells,
            "forward_gradient_parameters": sum(p.numel() for n, p in model.named_parameters() if n in state["active"]),
            "nonzero_gradient_parameters": sum(p.numel() for n, p in model.named_parameters() if n in state["nonzero"]),
            "known_unused_registered_parameters": 0,
            "validation": summary, "source_validation": summary, "replay": replay,
            "selection_metric": "full_native_MAE_cell_then_split_group_then_source_equal_weight",
            "input_pipeline": "FULL_FP64_train_zero_assignment_then_FP32_then_NM_F_zero",
            "guard_sha256": unit.get("guard_sha256"),
            "selected_checkpoint_role": "best_by_guard_validation",
            "validation_checkpoints": validation_checkpoints,
            "validation_checkpoints_complete": len(validation_checkpoints) == len(state["validation_history"]),
            "max_successful_updates": MAX_UPDATES, "max_attempts": MAX_ATTEMPTS,
            "late_best_at_budget": state["successful_updates"] == MAX_UPDATES and state["best_step"] is not None and state["best_step"] >= 750,
            "seconds": state["seconds"], "debug_optimizer_updates": 0, "test_evaluations": 0,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "private_artifact_sha256": {name: c.sha(directory / name) for name in names}}
        c.write(receipt_path, receipt)
        c.write(directory / "DONE.json", {"status": status, "unit_id": uid, "lock_sha256": lock_sha,
            "receipt_sha256": c.sha(receipt_path), "selected_checkpoint_sha256": selected_sha})
        return receipt
    except BaseException as error:
        c.write(directory / "INTERRUPTION.json", {"unit_id": uid, "error_type": type(error).__name__,
            "error": str(error), "resume_available": resume_path.exists(), "same_configuration_required": True,
            "budget_cost_preserved": True})
        raise
