"""Source-only four-baseline extension with the original durable gradient intents.

Each effective batch has one global denominator per supervised component.
Native model outputs and all SOH supervision use actual SOH units. The shared
prediction IO explicitly converts outputs to the encoded archival coordinates.
"""
from __future__ import annotations

from copy import deepcopy
import gc
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

from . import common as c
from scripts.mamba_flow_fair_confirmation.journal import (
    pack_gradients, restore_gradients, scaler_state_after, state_summary,
)
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import (
    rng_state, restore_rng, seed_training, state_hash,
)


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    c.atomic_replace(temporary, path)


def _configuration(arm):
    config = dict(c.configurations()[arm])
    required = ("optimizer", "learning_rate", "betas", "eps", "weight_decay",
                "effective_batch", "microbatch", "train_epochs", "patience", "precision")
    _require(all(key in config for key in required), "NATIVE_CONFIGURATION_INCOMPLETE")
    _require(config["optimizer"] in ("Adam", "AdamW", "Ranger"), "NATIVE_OPTIMIZER_UNREGISTERED")
    _require(int(config["effective_batch"]) >= int(config["microbatch"]) > 0,
             "INVALID_NATIVE_BATCH_CONFIGURATION")
    _require(int(config["train_epochs"]) > 0 and int(config["patience"]) > 0,
             "INVALID_NATIVE_EPOCH_BUDGET")
    _require(str(config["precision"]).upper() in ("FP32", "FP16_AUTOCAST_GRADSCALER"),
             "REGISTERED_PRECISION_REQUIRED")
    _require(config.get("scheduler", "constant") in
             ("constant", "none", "type1", "StepLR", "ReduceLROnPlateau"),
             "NATIVE_SCHEDULER_NOT_REGISTERED")
    return config


def _native(encoded):
    return np.float32(0.8) + np.float32(0.2) * np.asarray(encoded, dtype=np.float32)


def source_arrays(pack, arm):
    """Whitelisted source targets. No target-role dataset is accepted here."""
    _require(arm in c.NATIVE_ARMS, "EXTENSION_NATIVE_ARM_UNREGISTERED")
    query = np.asarray(pack["query_records"], dtype=np.int64)
    _require(np.array_equal(query, c.QUERY), "NATIVE_QUERY_GRID_CHANGED")
    target_encoded = np.asarray(pack["target_encoded"])
    query_mask = np.asarray(pack["loss_mask"][:, query - 1], dtype=bool)
    query_target = _native(target_encoded[:, query - 1])
    anchor_mask = np.asarray(pack["anchor_capacity_state"]) == 1
    anchor_target = _native(pack["anchor_label_encoded"])
    _require(np.isfinite(query_target[query_mask]).all()
             and np.isfinite(anchor_target[anchor_mask]).all(),
             "NATIVE_SOURCE_SUPERVISION_NONFINITE")
    arrays = {
        "query_target": np.where(query_mask, query_target, 0.0).astype(np.float32),
        "query_mask": query_mask,
        "anchor_target": np.where(anchor_mask, anchor_target, 0.0).astype(np.float32),
        "anchor_mask": anchor_mask,
    }
    return arrays


def batch_denominators(arrays, index):
    """Count each legal target over the full effective batch."""
    return {"query": int(arrays["query_mask"][index].sum()),
            "anchor": int(arrays["anchor_mask"][index].sum())}


def source_supervision(arrays, index, device):
    return {
        name: torch.as_tensor(np.ascontiguousarray(value[index]),
                              dtype=torch.bool if value.dtype == np.bool_ else torch.float32,
                              device=device)
        for name, value in arrays.items()
    }


def native_batch_objective(model, output, supervision, denominators):
    """Return native loss and raw component sums with global batch divisors."""
    query_difference = output["queries"].float() - supervision["query_target"]
    anchor_difference = output["anchor"].float() - supervision["anchor_target"]
    if model.arm == "RUL-Mamba-VIQ":
        from .official_models.rul_mamba import smape_terms
        query_sum, _ = smape_terms(output["queries"].float(), supervision["query_target"],
                                   supervision["query_mask"])
        anchor_sum, _ = smape_terms(output["anchor"].float(), supervision["anchor_target"],
                                    supervision["anchor_mask"])
    else:
        query_sum = torch.where(supervision["query_mask"], query_difference, 0.0).square().sum()
        anchor_sum = torch.where(supervision["anchor_mask"], anchor_difference, 0.0).square().sum()
    loss = query_sum / max(denominators["query"], 1)
    loss = loss + anchor_sum / max(denominators["anchor"], 1)
    sums = {"query": query_sum, "anchor": anchor_sum}
    counts = {
        "query": int(supervision["query_mask"].sum()),
        "anchor": int(supervision["anchor_mask"].sum()),
    }
    auxiliary = model.training_auxiliary(output, supervision)
    _require(not auxiliary, "EXTENSION_NATIVE_AUXILIARY_LOSS_NOT_REGISTERED")
    return loss, sums, counts


def _buffer_snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in model.named_buffers()}


def _optimizer_step(optimizer):
    if getattr(optimizer, "pcsa_requires_closure", False):
        optimizer.step(lambda: None)
    else:
        optimizer.step()


def _scheduler(optimizer, config):
    name = config.get("scheduler", "constant")
    if name == "type1":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 0.5 ** max(epoch - 1, 0))
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    if name == "ReduceLROnPlateau":
        from .official_models.rul_mamba import build_scheduler
        return build_scheduler(optimizer)
    return None


def materialize_intent(model, optimizer, scaler, payload):
    """Replay a recorded update with exact post-forward BatchNorm buffers."""
    restore_gradients(model, payload["gradients"])
    buffers = dict(model.named_buffers())
    _require(set(buffers) == set(payload["buffers_after_forward"]),
             "NATIVE_RECOVERY_BUFFER_NAMES_CHANGED")
    with torch.no_grad():
        for name, saved in payload["buffers_after_forward"].items():
            _require(saved.shape == buffers[name].shape and saved.dtype == buffers[name].dtype,
                     "NATIVE_RECOVERY_BUFFER_GEOMETRY_CHANGED")
            buffers[name].copy_(saved.to(buffers[name].device))
    if payload["finite"]:
        _optimizer_step(optimizer)
    scaler.load_state_dict(payload["scaler_after"])
    restore_rng(payload["rng_after_forward"])
    return deepcopy(payload["next_state"])


def _commit_record(payload, intent_path, model, optimizer, scaler, recovered):
    _require(scaler.state_dict() == payload["scaler_after"],
             "NATIVE_AMP_STATE_TRANSITION_MISMATCH")
    return dict(
        payload["record"], gradient_intent_sha256=c.sha(intent_path),
        post_state_summary=state_summary(model, optimizer),
        scaler_after=scaler.state_dict(), recovered_from_uncommitted_intent=recovered,
        original_physical_step_execution_known=not recovered,
    )


def _replay_journal(root, model, optimizer, scaler, state, unit, lock_sha):
    recovery = dict(materialized_updates=0, uncommitted_intents=0,
                    new_logical_updates=0, new_model_forwards=0,
                    new_label_presentations=0)
    for path in sorted((root / "journal").glob("attempt_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["next_state"]["attempt"] <= state["attempt"]:
            continue
        _require(payload["unit"] == unit and payload["lock_sha256"] == lock_sha,
                 "NATIVE_JOURNAL_EXECUTION_IDENTITY_CHANGED")
        _require(payload["previous_attempt"] == state["attempt"],
                 "NATIVE_JOURNAL_ATTEMPT_GAP")
        _require(scaler.state_dict() == payload["scaler_before"],
                 "NATIVE_JOURNAL_AMP_PRESTATE_CHANGED")
        state = materialize_intent(model, optimizer, scaler, payload)
        commit_path = root / "steps" / (path.stem + ".json")
        post = _commit_record(payload, path, model, optimizer, scaler, False)
        if commit_path.exists():
            old = c.read(commit_path)
            _require(old["gradient_intent_sha256"] == post["gradient_intent_sha256"]
                     and old["post_state_summary"] == post["post_state_summary"]
                     and old["scaler_after"] == post["scaler_after"],
                     "NATIVE_RECOVERY_POSTSTATE_MISMATCH")
        else:
            post["recovered_from_uncommitted_intent"] = True
            post["original_physical_step_execution_known"] = False
            recovery["uncommitted_intents"] += 1
            c.write(commit_path, post)
        recovery["materialized_updates"] += int(payload["finite"])
        del payload
    return state, recovery


def _prune_durable_intents(root, attempt, checkpoint_hash):
    directory = (root / "journal").resolve()
    _require(directory.is_relative_to(c.PRIVATE.resolve()), "NATIVE_PRUNE_OUTSIDE_PRIVATE_STAGE")
    rows = []
    for path in sorted(directory.glob("attempt_*.pt")):
        number = int(path.stem.removeprefix("attempt_"))
        if number <= attempt:
            _require(path.resolve().parent == directory and
                     (root / "steps" / (path.stem + ".json")).exists(),
                     "NATIVE_PRUNE_REQUIRES_COMMITTED_DURABLE_UPDATE")
            digest = c.sha(path)
            _require(c.read(root / "steps" / (path.stem + ".json"))["gradient_intent_sha256"] == digest,
                     "NATIVE_COMPACTION_INTENT_HASH_CHANGED")
            rows.append(dict(attempt=number, gradient_intent_sha256=digest))
    if rows:
        manifest = root / "journal_compaction" / f"through_attempt_{attempt:07d}.json"
        c.write(manifest, dict(checkpoint_sha256=checkpoint_hash, attempts=rows))
        for row in rows:
            (directory / f"attempt_{row['attempt']:07d}.pt").unlink()
    return len(rows)


def _environment(device):
    return dict(torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                platform=platform.system(), cuda_runtime=torch.version.cuda,
                device=device, gpu_name=torch.cuda.get_device_name(torch.device(device))
                if device.startswith("cuda") else None)


def _capture_gpu_peak(state, device):
    if device.startswith("cuda"):
        state["peak_gpu_allocated_bytes"] = max(state["peak_gpu_allocated_bytes"],
            int(torch.cuda.max_memory_allocated(torch.device(device))))
        state["peak_gpu_reserved_bytes"] = max(state["peak_gpu_reserved_bytes"],
            int(torch.cuda.max_memory_reserved(torch.device(device))))


def _score(model, pack, device, microbatch):
    from . import io
    output = io.predict(model, pack, device, microbatch)
    scores, rows = metrics.score(output["prediction"], pack["target_encoded"],
                                pack["score_mask"], pack["domains"], pack["ids"])
    value = scores["full"]["point_MAPE"]
    _require(value is not None and math.isfinite(value), "NATIVE_SELECTION_METRIC_NONFINITE")
    return float(value), scores, rows, output


def _checkpoint(path, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config):
    _atomic_torch_save(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scaler=scaler.state_dict(), rng=rng_state(), state=deepcopy(state),
                                 unit=unit, lock_sha256=lock_sha,
                                 initial_state_sha256=initial_sha, configuration=config))


def _fit(unit, device="cuda", on_epoch=None):
    from . import io
    from .model import initialized_model

    _require(unit in c.units() and unit["arm"] in c.NATIVE_ARMS and
             unit["action"] == "new_train", "NATIVE_UNIT_UNREGISTERED")
    c.verify_lock(unit["arm"])
    config = _configuration(unit["arm"])
    lock_sha = c.sha(c.arm_lock_path(unit["arm"]))
    root = c.PRIVATE / "fits" / unit["name"]
    receipt_path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    if receipt_path.exists():
        old = c.read(receipt_path)
        _require(old["status"] == "COMPLETE" and old["lock_sha256"] == lock_sha
                 and c.sha(root / "selected.pt") == old["selected_checkpoint_sha256"]
                 and c.sha(root / "source_validation.npz") == old["validation_archive_sha256"]
                 and old["unit"] == unit and old["configuration"] == config
                 and int(old["selected_update"]) > 0,
                 "NATIVE_COMPLETED_ARTIFACT_CHANGED")
        return old
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train = c.load_data(unit["fold"], "train", include_reference=False, include_capacity_state=False,
                        include_aux_life=False)
    validation = c.load_data(unit["fold"], "val", include_reference=False, include_capacity_state=False)
    _require(len(train["raw"]) > 0 and len(validation["raw"]) > 0, "NATIVE_NONEMPTY_SOURCE_REQUIRED")
    arrays = source_arrays(train, unit["arm"])
    model, build_meta = initialized_model(unit)
    _require(bool(getattr(model, "native_output", False)), "NATIVE_MODEL_OUTPUT_UNIT_UNDECLARED")
    initial_sha = state_hash(model.state_dict())
    model = model.to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if config["optimizer"] == "Ranger":
        from .official_models.rul_mamba import build_optimizer
        optimizer = build_optimizer(parameters)
        optimizer.pcsa_requires_closure = True
    else:
        optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[config["optimizer"]]
        optimizer = optimizer_class(parameters, lr=float(config["learning_rate"]), betas=tuple(config["betas"]),
                                    eps=float(config["eps"]), weight_decay=float(config["weight_decay"]),
                                    amsgrad=False)
    scheduler = _scheduler(optimizer, config)
    actual_optimizer_groups = [{key: value for key, value in group.items() if key != "params"}
                               for group in optimizer.param_groups]
    precision = str(config["precision"]).upper()
    _require(precision in ("FP32", "FP16", "FP16_AUTOCAST_GRADSCALER"),
             "NATIVE_PRECISION_UNREGISTERED")
    use_amp = precision != "FP32"
    _require(device.startswith("cuda") or not use_amp, "NATIVE_FP16_REQUIRES_CUDA")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    seed_training(unit["seed"])
    state = dict(epoch=1, cursor=0, update=0, attempt=0, skips=0,
                 samples=0, successful_samples=0, best_score=None,
                 best_epoch=None, best_update=None, stale=0, history=[],
                 counters={}, training_seconds=0.0, validation_seconds=0.0,
                 phase="TRAIN",
                 peak_gpu_allocated_bytes=0, peak_gpu_reserved_bytes=0)
    recovery = dict(materialized_updates=0, uncommitted_intents=0,
                    new_logical_updates=0, new_model_forwards=0, new_label_presentations=0)
    last = root / "last.pt"
    selected = root / "selected.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        _require(saved["unit"] == unit and saved["lock_sha256"] == lock_sha
                 and saved["initial_state_sha256"] == initial_sha
                 and saved["configuration"] == config, "NATIVE_RESUME_IDENTITY_CHANGED")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"])
        state = saved["state"]
        if scheduler is not None and state.get("scheduler_state") is not None:
            scheduler.load_state_dict(state["scheduler_state"])
        del saved
        state, recovery = _replay_journal(root, model, optimizer, scaler, state, unit, lock_sha)
        recovery_path = root / "RECOVERY_ACCOUNTING.json"
        events = c.read(recovery_path) if recovery_path.exists() else []
        events.append(dict(recovery, resumed_unix=time.time(), attempt=state["attempt"],
                           original_pending_physical_step_state="UNKNOWN"
                           if recovery["uncommitted_intents"] else "NO_UNCOMMITTED_INTENT"))
        c.write(recovery_path, events)
    else:
        _require(not (root / "BEGIN.json").exists(), "NATIVE_BEGIN_WITHOUT_DURABLE_STATE")
        _checkpoint(last, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)
        c.write(root / "BEGIN.json", dict(unit=unit, lock_sha256=lock_sha,
                                         initial_state_sha256=initial_sha,
                                         configuration=config, build=build_meta,
                                         actual_optimizer_groups=actual_optimizer_groups,
                                         environment=_environment(device),
                                         started_unix=time.time()))
    invocation_started = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(torch.device(device))
    while state["phase"] != "COMPLETE":
        if state["phase"] == "VALIDATE":
            _require(state["update"] > 0, "NATIVE_UPDATE_ZERO_SELECTION_FORBIDDEN")
            began = time.perf_counter()
            epoch = state["epoch"]
            _capture_gpu_peak(state, device)
            value, scores, _, output = _score(model, validation, device, int(config["microbatch"]))
            _capture_gpu_peak(state, device)
            compact_path = root / "validations" / f"epoch_{epoch:04d}.npz"
            c.save_npz(compact_path, queries=output["queries"], learned_anchor=output["learned_anchor"])
            improved = state["best_score"] is None or value < state["best_score"] - 1e-12
            if improved:
                state.update(best_score=value, best_epoch=epoch, best_update=state["update"], stale=0)
            else:
                state["stale"] += 1
            row = dict(epoch=epoch, update=state["update"], attempt=state["attempt"],
                       sample_presentations=state["samples"], **state["counters"],
                       source_validation=scores, selected=improved,
                       best_epoch=state["best_epoch"], stale=state["stale"],
                       compact_validation_sha256=c.sha(compact_path),
                       compact_validation_path=compact_path.relative_to(root).as_posix())
            state["validation_seconds"] += time.perf_counter() - began
            state["history"].append(row)
            # Source selection is an epoch operation. Complete snapshot follows
            # all selected artifacts, so an interrupted validation can replay it.
            if improved:
                _checkpoint(selected, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)
            if scheduler is not None:
                if config["scheduler"] == "ReduceLROnPlateau":
                    scheduler.step(value)
                else:
                    scheduler.step()
                state["scheduler_state"] = scheduler.state_dict()
            row["learning_rate_next_epoch"] = [float(group["lr"]) for group in optimizer.param_groups]
            minimum = int(config.get("least_epochs", 0))
            stopped = state["stale"] >= int(config["patience"]) and epoch >= minimum
            state["epoch"] += 1
            state["cursor"] = 0
            state["counters"] = {}
            state["phase"] = "COMPLETE" if stopped or epoch >= int(config["train_epochs"]) else "TRAIN"
            c.write(root / "history.json", state["history"])
            _checkpoint(last, model, optimizer, scaler, state, unit, lock_sha, initial_sha, config)
            _prune_durable_intents(root, state["attempt"], c.sha(last))
            print("EPOCH", unit["name"], epoch, "point_MAPE", value,
                  "selected_epoch", state["best_epoch"], "updates", state["update"], flush=True)
            if on_epoch is not None:
                on_epoch(unit, row)
            del output
            continue
        epoch = state["epoch"]
        order = np.random.default_rng(np.random.SeedSequence(
            [int(unit["seed"]), int(epoch), 20261108])).permutation(len(train["raw"]))
        start = state["cursor"]
        if start >= len(order):
            state["phase"] = "VALIDATE"
            continue
        batch = order[start:start + int(config["effective_batch"])]
        if config.get("drop_last", False) and len(batch) < int(config["effective_batch"]):
            state["cursor"] = len(order)
            state["phase"] = "VALIDATE"
            continue
        denominators = batch_denominators(arrays, batch)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        began = time.perf_counter()
        batch_sums, batch_counts = {}, {}
        for begin in range(0, len(batch), int(config["microbatch"])):
            index = batch[begin:begin + int(config["microbatch"])]
            supervision = source_supervision(arrays, index, device)
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=use_amp):
                result = model(**io.inputs(train, index, device))
                loss, sums, counts = native_batch_objective(model, result, supervision, denominators)
            _require(bool(torch.isfinite(loss)), "NATIVE_NONFINITE_BATCH_LOSS")
            scaler.scale(loss).backward()
            for component, component_sum in sums.items():
                batch_sums[component] = batch_sums.get(component, 0.0) + float(component_sum.detach().cpu())
                batch_counts[component] = batch_counts.get(component, 0) + counts[component]
        for component, count in batch_counts.items():
            _require(count == denominators[component], "NATIVE_MICROBATCH_SUPPORT_MISMATCH_" + component)
        scaler.unscale_(optimizer)
        if config.get("gradient_clip") is not None:
            torch.nn.utils.clip_grad_norm_(parameters, float(config["gradient_clip"]))
        finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                     for parameter in parameters)
        if device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(device))
        next_state = deepcopy(state)
        next_state.update(attempt=state["attempt"] + 1,
                          update=state["update"] + int(finite),
                          skips=state["skips"] + int(not finite),
                          cursor=min(start + len(batch), len(order)),
                          samples=state["samples"] + len(batch),
                          successful_samples=state["successful_samples"] + len(batch) * int(finite),
                          training_seconds=state["training_seconds"] + time.perf_counter() - began)
        _capture_gpu_peak(next_state, device)
        for component, value in batch_sums.items():
            key = component + "_sum"
            next_state["counters"][key] = next_state["counters"].get(key, 0.0) + value
            key = component + "_count"
            next_state["counters"][key] = next_state["counters"].get(key, 0) + batch_counts[component]
        if next_state["cursor"] >= len(order):
            next_state["phase"] = "VALIDATE"
        record = dict(unit_name=unit["name"], epoch=epoch, attempt=next_state["attempt"],
                      update=next_state["update"], cursor_after=next_state["cursor"],
                      samples=len(batch), denominators=denominators,
                      loss_sums=batch_sums, loss_counts=batch_counts, gradient_finite=finite,
                      native_auxiliary_objectives=[], target_scored=False,
                      forward_microbatches=math.ceil(len(batch) / int(config["microbatch"])))
        payload = dict(unit=unit, lock_sha256=lock_sha, previous_attempt=state["attempt"],
                       next_state=next_state, record=record, finite=finite,
                       gradients=pack_gradients(model),
                       buffers_after_forward=_buffer_snapshot(model),
                       scaler_before=scaler.state_dict(),
                       scaler_after=scaler_state_after(scaler.state_dict(), finite),
                       rng_after_forward=rng_state())
        intent_path = root / "journal" / f"attempt_{next_state['attempt']:07d}.pt"
        _atomic_torch_save(intent_path, payload)
        if finite:
            _optimizer_step(optimizer)
        if scaler.is_enabled():
            scaler.update()
        c.write(root / "steps" / (intent_path.stem + ".json"),
                _commit_record(payload, intent_path, model, optimizer, scaler, False))
        state = next_state
        del payload, result, loss
    _require(selected.exists() and state["best_epoch"] is not None,
             "NATIVE_TRAINING_FINISHED_WITHOUT_SELECTED_CHECKPOINT")
    saved = torch.load(selected, map_location=device, weights_only=False)
    _require(saved["unit"] == unit and saved["lock_sha256"] == lock_sha,
             "NATIVE_SELECTED_IDENTITY_CHANGED")
    model.load_state_dict(saved["model"], strict=True)
    selected_value, scores, cells, output = _score(
        model, validation, device, int(config["microbatch"]))
    _require(abs(selected_value - state["best_score"]) <= 1e-10,
             "NATIVE_SELECTED_SOURCE_REPLAY_MISMATCH")
    _capture_gpu_peak(state, device)
    io.archive_prediction(root / "source_validation.npz", output, validation)
    c.write(root / "per_cell_source_validation.json", cells)
    recovery_path = root / "RECOVERY_ACCOUNTING.json"
    recovery_events = c.read(recovery_path) if recovery_path.exists() else []
    receipt = dict(
        status="COMPLETE", unit=unit, configuration=config, build=build_meta,
        actual_optimizer_groups=actual_optimizer_groups,
        lock_sha256=lock_sha, initial_state_sha256=initial_sha, new_fit=True,
        selected_epoch=state["best_epoch"], selected_update=state["best_update"],
        successful_updates=state["update"], attempts=state["attempt"], amp_skips=state["skips"],
        epochs_completed=len(state["history"]), source_validation=scores,
        sample_presentations=state["samples"], successful_sample_presentations=state["successful_samples"],
        stop_reason="PATIENCE" if state["stale"] >= int(config["patience"]) else "EPOCH_CAP",
        selected_checkpoint_sha256=c.sha(selected), resume_checkpoint_sha256=c.sha(last),
        validation_archive_sha256=c.sha(root / "source_validation.npz"),
        history_sha256=c.sha(root / "history.json"),
        training_seconds=state["training_seconds"], validation_seconds=state["validation_seconds"],
        training_seconds_scope="forward_backward_unscale_and_sync_before_durable_INTENT",
        seconds_this_invocation=time.perf_counter() - invocation_started,
        peak_gpu_allocated_bytes=state["peak_gpu_allocated_bytes"],
        peak_gpu_reserved_bytes=state["peak_gpu_reserved_bytes"],
        recovery_events=recovery_events, target_scored=False,
        supervision_space="native_soh", native_auxiliary_objectives=[],
        epoch_shuffle="numpy_SeedSequence_seed_epoch_20261108_" +
            ("drop_last" if config.get("drop_last", False) else "no_drop_last"),
        global_denominator_preserved=True, update0_eligible=False,
        compact_validation_labels_repeated=False, environment=_environment(device),
        component_label_presentations={key.removesuffix("_count"): sum(int(row.get(key, 0)) for row in state["history"])
            for key in state["history"][0] if key.endswith("_count")},
    )
    c.write(receipt_path, receipt)
    del saved, model, optimizer, scaler, train, validation, output
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return receipt


def fit(unit, device="cuda", on_epoch=None):
    """Run or resume one registered native unit, retaining every failure record."""
    try:
        return _fit(unit, device=device, on_epoch=on_epoch)
    except BaseException as error:
        incident = c.PRIVATE / "fits" / unit["name"] / "incidents"
        incident.mkdir(parents=True, exist_ok=True)
        c.write(incident / f"failure_{time.time_ns()}.json",
                dict(unit=unit, type=type(error).__name__, message=str(error),
                     unix=time.time(), required_resume_policy="same_execution_identity",
                     partial_forward_label_visits_before_intent="UNKNOWN_IF_FAILURE_PRECEDED_INTENT",
                     target_scored=False))
        raise
