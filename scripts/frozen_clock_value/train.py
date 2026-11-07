"""Source-only 323-parameter adaptation on fixed, deterministic PM16 caches."""
from copy import deepcopy
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c
from .losses import cached_objective
from .model import CACHE_FIELDS, build, training_mechanism
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, seed_training


def configuration(arm):
    assert arm in c.NEW_ARMS
    cfg = fair.configuration("B0-FAIR")
    cfg.update(
        loss_arm=arm, initial_state_eligible_for_selection=True,
        auxiliary_cutoffs=[40, 60, 80], auxiliary_cutoff_weight=.25,
        auxiliary_future_enabled=True, auxiliary_anchor_enabled=True,
        full_effective_batch_denominators=True, trainable_parameters=323,
        frozen_parameters=100525, total_parameters=100848,
        base_training_mode="eval_for_all_updates_and_validation",
        controller_initialization="authenticated_untrained_NC_RATE_archive",
        recovery_storage="compact_controller_AdamW_RNG_each_update;durable_pending_clipped_gradients;all_step_COMMITs",
        inference="fixed128_query_interpolation;native_transform_only_in_scoring",
        anchor_supervision="original_BOTH_constant_term_with_zero_controller_gradient",
        cache_dtype="FP32", training_encoder_forward_calls=0)
    return cfg


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    c.atomic_replace(temporary, path)


def tensor_cache(cache, device):
    assert set(cache) == set(CACHE_FIELDS)
    result = {key: torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32,
                                   device=device) for key, value in cache.items()}
    assert all(not value.requires_grad and torch.isfinite(value).all() for value in result.values())
    return result


def select_cache(cache, index):
    return {key: value[index] for key, value in cache.items()}


@torch.no_grad()
def predict_cached(model, cache, microbatch=8):
    model.eval()
    queries, anchors = [], []
    for start in range(0, len(cache["state"]), microbatch):
        output = model.forward_cached(select_cache(cache, slice(start, start + microbatch)))
        queries.append(output["queries"].cpu().numpy().astype(np.float64))
        anchors.append(output["anchor"].cpu().numpy().astype(np.float64))
    q, a = np.concatenate(queries), np.concatenate(anchors)
    assert q.shape == (len(a), 128) and np.isfinite(q).all() and np.isfinite(a).all()
    return dict(queries=q, learned_anchor=a, prediction=metrics.dense_from_queries(q))


def archive_prediction(path, output, pack):
    fields = ("target_encoded", "score_mask", "legacy_score_mask", "ids", "domains",
              "loss_mask", "anchor_label_encoded", "anchor_capacity_state", "scaler_sha256",
              "query_records")
    c.save_npz(path, **output, **{key: pack[key] for key in fields})


def _snapshot(model, optimizer, state, unit, lock_sha, metadata, record=None, full=False):
    payload = dict(
        controller=model.clock_controller.state_dict(), optimizer=optimizer.state_dict(),
        rng=rng_state(), state=deepcopy(state), unit=unit, lock_sha256=lock_sha,
        frozen_base_state_sha256=metadata["frozen_base_state_sha256"],
        base_selected_checkpoint_sha256=metadata["selected_PM16_checkpoint_sha256"],
        initial_state_sha256=metadata["initial_state_sha256"],
        controller_initialization_sha256=metadata["controller_initialization_sha256"],
        last_record=record, scaler={})
    if full:
        payload["model"] = model.state_dict()
    return payload


def _restore_pending(root, model, optimizer, state, unit, lock_sha, metadata, recovery):
    pending = root / "pending.pt"
    if not pending.exists():
        return state
    payload = torch.load(pending, map_location="cpu", weights_only=False)
    digest = c.sha(pending)
    assert payload["unit"] == unit and payload["lock_sha256"] == lock_sha
    next_state = payload["next_state"]
    if payload["previous_update"] == state["update"]:
        named = list(model.clock_controller.named_parameters())
        assert [name for name, _ in named] == [name for name, _ in payload["gradients"]]
        for (_, parameter), (_, gradient) in zip(named, payload["gradients"]):
            parameter.grad = gradient.to(parameter.device, dtype=torch.float32, copy=True)
        optimizer.step()
        restore_rng(payload["rng_after_forward"])
        state = next_state
        recovery["materialized"] += 1
        recovery["original_pending"] += 1
        recovery["physical_pending_step_state"] = "UNKNOWN_BEFORE_DURABLE_POSTSTEP_SNAPSHOT"
        atomic_torch_save(root / "last.pt", _snapshot(
            model, optimizer, state, unit, lock_sha, metadata, payload["record"]))
    else:
        assert next_state["update"] == state["update"]
    commit_path = root / "steps" / f"{state['update']:07}.json"
    record = dict(payload["record"], gradient_intent_sha256=digest)
    if commit_path.exists():
        assert c.read(commit_path) == record
    else:
        c.write(commit_path, record)
    pending.unlink()
    c.write(root / "RECOVERY_ACCOUNTING.json", recovery)
    return state


def _fit(unit, device="cuda"):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c.verify_lock()
    assert unit in c.units() and unit["arm"] in c.NEW_ARMS
    name = unit["name"]
    root = c.PRIVATE / "fits" / name
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = c.PUBLIC / "fits" / (name + ".json")
    lock_sha = c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
    if receipt_path.exists():
        prior = c.read(receipt_path)
        assert prior["status"] == "COMPLETE" and prior["unit"] == unit
        assert prior["lock_sha256"] == lock_sha
        assert c.sha(root / "selected.pt") == prior["selected_checkpoint_sha256"]
        return prior
    cfg = configuration(unit["arm"])
    train = c.load_targets(unit["fold"], "train", include_aux_anchors=True)
    val = c.load_targets(unit["fold"], "val", include_aux_anchors=False)
    caches = {cutoff: tensor_cache(c.load_cache(unit["fold"], unit["seed"], "train", cutoff), device)
              for cutoff in (40, 60, 80, 100)}
    val_cache = tensor_cache(c.load_cache(unit["fold"], unit["seed"], "val", 100), device)
    assert all(len(context["state"]) == len(train["ids"]) for context in caches.values())
    assert len(val_cache["state"]) == len(val["ids"])
    model, metadata = build(unit, require_canonical=True)
    expected = c.verify_lock()["initializations"][name]["initial_state_sha256"]
    assert metadata["initial_state_sha256"] == expected
    model = model.to(device)
    parameters = list(model.clock_controller.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"], betas=tuple(cfg["betas"]), eps=cfg["eps"], amsgrad=False)
    assert sum(parameter.numel() for group in optimizer.param_groups for parameter in group["params"]) == 323
    assert not optimizer.state
    seed_training(unit["seed"])
    state = dict(update=0, attempt=0, epoch=1, cursor=0, samples=0, successful_samples=0,
                 skips=0, best_score=float("inf"), best_update=None, stale=0,
                 last_validated=-1, training_seconds=0., validation_seconds=0.,
                 validation_forward_calls=0, aux_input_presentations=0, cuda_event_seconds=0.)
    recovery = dict(materialized=0, original_pending=0, physical_pending_step_state="NOT_APPLICABLE")
    if (root / "last.pt").exists():
        checkpoint = torch.load(root / "last.pt", map_location=device, weights_only=False)
        assert checkpoint["unit"] == unit and checkpoint["lock_sha256"] == lock_sha
        assert checkpoint["frozen_base_state_sha256"] == metadata["frozen_base_state_sha256"]
        assert checkpoint["base_selected_checkpoint_sha256"] == metadata["selected_PM16_checkpoint_sha256"]
        model.clock_controller.load_state_dict(checkpoint["controller"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(checkpoint["rng"])
        state = checkpoint["state"]
        if (root / "RECOVERY_ACCOUNTING.json").exists():
            recovery = c.read(root / "RECOVERY_ACCOUNTING.json")
        state = _restore_pending(root, model, optimizer, state, unit, lock_sha, metadata, recovery)
    else:
        assert not (root / "BEGIN.json").exists(), "MISSING_RESUME_AFTER_BEGIN"
        atomic_torch_save(root / "last.pt", _snapshot(model, optimizer, state, unit, lock_sha, metadata))
        c.write(root / "BEGIN.json", dict(unit=unit, lock_sha256=lock_sha, configuration=cfg, build=metadata))
    model.assert_frozen()
    history = c.read(root / "history.json") if (root / "history.json").exists() else []
    qidx = c.QUERY - 1
    target, valid = train["target_encoded"][:, qidx], train["loss_mask"][:, qidx]
    anchor_label = train["anchor_label_encoded"]
    anchor_mask = train["anchor_capacity_state"] == 1
    started = time.perf_counter()
    while True:
        needs_validation = state["last_validated"] < state["update"] and state["update"] % 100 == 0
        if needs_validation:
            tic = time.perf_counter()
            model.assert_frozen()
            controller_hash = parameter_hash(model.clock_controller)
            existing = next((row for row in history if row["update"] == state["update"]), None)
            arc = root / "validations" / f"update_{state['update']:06}.npz"
            cell_path = arc.with_name(arc.stem + "_cells.json")
            if existing is not None:
                assert existing["controller_state_sha256"] == controller_hash
                assert c.sha(arc) == existing["validation_archive_sha256"]
                with np.load(arc, allow_pickle=False) as archive:
                    output = {key: archive[key] for key in ("queries", "learned_anchor", "prediction")}
                scores, cells = existing["source_validation"], c.read(cell_path)
                # The saved history proves these cached readouts occurred before
                # an interruption, even when its later last.pt update was lost.
                state["validation_forward_calls"] += existing.get(
                    "cached_forward_calls", (len(val["ids"]) + cfg["microbatch"] - 1) // cfg["microbatch"])
            else:
                output = predict_cached(model, val_cache, cfg["microbatch"])
                state["validation_forward_calls"] += (len(val["ids"]) + cfg["microbatch"] - 1) // cfg["microbatch"]
                scores, cells = metrics.score(output["prediction"], val["target_encoded"],
                                              val["score_mask"], val["domains"], val["ids"])
                archive_prediction(arc, output, val)
                c.write(cell_path, cells)
            score = scores["full"]["point_MAPE"]
            state["best_score"], state["best_update"], state["stale"], improved = fair.update_selection(
                score, state["update"], state["best_score"], state["best_update"], state["stale"], cfg)
            state["last_validated"] = state["update"]
            state["validation_seconds"] += time.perf_counter() - tic
            row = dict(update=state["update"], attempt=state["attempt"],
                sample_presentations=state["samples"], source_validation=scores,
                selected=improved, stale=state["stale"],
                controller_state_sha256=controller_hash,
                cached_forward_calls=(len(val["ids"]) + cfg["microbatch"] - 1) // cfg["microbatch"],
                validation_archive_path=arc.relative_to(root).as_posix(), validation_archive_sha256=c.sha(arc),
                cell_archive_path=cell_path.relative_to(root).as_posix(), cell_archive_sha256=c.sha(cell_path))
            if existing is None:
                history.append(row)
                c.write(root / "history.json", history)
            else:
                assert existing["selected"] == improved and existing["stale"] == state["stale"]
            if improved:
                atomic_torch_save(root / "selected.pt", _snapshot(
                    model, optimizer, state, unit, lock_sha, metadata, full=True))
                archive_prediction(root / "source_validation.npz", output, val)
                c.write(root / "source_cells.json", cells)
            atomic_torch_save(root / "last.pt", _snapshot(model, optimizer, state, unit, lock_sha, metadata))
            c.write(c.PUBLIC / "progress" / (name + ".json"), dict(
                status="SOURCE_TRAINING", unit=unit, successful_updates=state["update"],
                selected_update=state["best_update"], stale=state["stale"]))
            print("VALIDATION", name, state["update"], state["best_update"], score, flush=True)
        if state["update"] >= 4000 or (state["update"] > 1500 and state["stale"] >= 10):
            break
        model.train()
        tic = time.perf_counter()
        event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        event_start.record()
        order = fair.epoch_order(len(target), unit["seed"], state["epoch"])
        batch = order[state["cursor"]:state["cursor"] + cfg["batch_size"]]
        query_denominator = int(valid[batch].sum())
        anchor_denominator = int(anchor_mask[batch].sum())
        auxiliary_cutoff = (40, 60, 80)[state["update"] % 3]
        auxiliary_mask = train["capacity_state"][:, auxiliary_cutoff - 1] == 1
        auxiliary_anchor_denominator = int(auxiliary_mask[batch].sum())
        optimizer.zero_grad(set_to_none=True)
        model._collect_clock_diagnostics = state["update"] < 2 or (state["update"] + 1) % 100 == 0
        model._training_clock_outputs = []
        losses = dict.fromkeys(("public", "future_query", "anchor", "auxiliary", "auxiliary_future", "auxiliary_anchor"), 0.)
        for start in range(0, len(batch), cfg["microbatch"]):
            ix = batch[start:start + cfg["microbatch"]]
            truth = torch.as_tensor(np.where(valid[ix], target[ix], 0.), dtype=torch.float32, device=device)
            mask = torch.as_tensor(valid[ix], dtype=torch.bool, device=device)
            anchor_truth = torch.as_tensor(np.where(anchor_mask[ix], anchor_label[ix], 0.), dtype=torch.float32, device=device)
            anchor_valid = torch.as_tensor(anchor_mask[ix], dtype=torch.bool, device=device)
            auxiliary_truth = torch.as_tensor(np.where(auxiliary_mask[ix], train["target_encoded"][ix, auxiliary_cutoff - 1], 0.), dtype=torch.float32, device=device)
            auxiliary_valid = torch.as_tensor(auxiliary_mask[ix], dtype=torch.bool, device=device)
            loss, components = cached_objective(
                model, select_cache(caches[100], ix), select_cache(caches[auxiliary_cutoff], ix),
                truth, mask, anchor_truth, anchor_valid, query_denominator, anchor_denominator,
                auxiliary_cutoff, auxiliary_truth, auxiliary_valid, auxiliary_anchor_denominator)
            assert bool(torch.isfinite(loss)), "NONFINITE_FP32_OBJECTIVE"
            loss.backward()
            for key, value in components.items():
                losses[key] += float(value.detach())
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in parameters), "NONFINITE_OR_MISSING_CONTROLLER_GRADIENT"
        mechanism = training_mechanism(model, state["update"] + 1) if model._collect_clock_diagnostics else None
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"]))
        assert np.isfinite(gradient_norm)
        assert all(parameter.grad is None for parameter in model.base.parameters())
        event_end.record()
        event_end.synchronize()
        event_seconds = event_start.elapsed_time(event_end) / 1000.
        next_state = deepcopy(state)
        next_state["attempt"] += 1
        next_state["update"] += 1
        next_state["samples"] += len(batch)
        next_state["successful_samples"] += len(batch)
        next_state["aux_input_presentations"] += len(batch)
        next_state["cursor"] += len(batch)
        if next_state["cursor"] == len(target):
            next_state["epoch"] += 1
            next_state["cursor"] = 0
        next_state["training_seconds"] += time.perf_counter() - tic
        next_state["cuda_event_seconds"] += event_seconds
        record = dict(
            attempt=next_state["attempt"], update=next_state["update"], epoch=state["epoch"],
            next_epoch=next_state["epoch"], next_cursor=next_state["cursor"], samples=len(batch),
            cuda_event_seconds=event_seconds, batch_indices_sha256=hashlib.sha256(batch.tobytes()).hexdigest(),
            query_denominator=query_denominator, anchor_denominator=anchor_denominator,
            auxiliary_query_denominator=query_denominator, auxiliary_cutoff=auxiliary_cutoff,
            auxiliary_anchor_denominator=auxiliary_anchor_denominator,
            gradient_finite=True, unclipped_controller_gradient_norm=gradient_norm,
            main_forward_microbatches=(len(batch) + cfg["microbatch"] - 1) // cfg["microbatch"],
            auxiliary_forward_microbatches=(len(batch) + cfg["microbatch"] - 1) // cfg["microbatch"],
            losses=losses, clock_gradient_diagnostic=mechanism, frozen_anchor_controller_gradient_zero=True,
            base_encoder_forward_calls=0)
        payload = dict(
            unit=unit, lock_sha256=lock_sha, previous_update=state["update"],
            next_state=next_state, record=record, rng_after_forward=rng_state(),
            gradients=[(key, parameter.grad.detach().cpu().clone())
                       for key, parameter in model.clock_controller.named_parameters()])
        pending = root / "pending.pt"
        atomic_torch_save(pending, payload)
        digest = c.sha(pending)
        optimizer.step()
        state = next_state
        atomic_torch_save(root / "last.pt", _snapshot(
            model, optimizer, state, unit, lock_sha, metadata, record))
        c.write(root / "steps" / f"{state['update']:07}.json", dict(record, gradient_intent_sha256=digest))
        pending.unlink()
    model.assert_frozen()
    selected = torch.load(root / "selected.pt", map_location="cpu", weights_only=False)
    assert selected["state"]["update"] == state["best_update"]
    best = next(row for row in history if row["update"] == state["best_update"])
    rows = [c.read(path) for path in sorted((root / "steps").glob("*.json"))]
    assert [row["update"] for row in rows] == list(range(1, state["update"] + 1))
    c.write(root / "RECOVERY_ACCOUNTING.json", recovery)
    receipt = dict(
        status="COMPLETE", unit=unit, configuration=cfg, build=metadata, lock_sha256=lock_sha,
        successful_updates=state["update"], attempts=state["attempt"], amp_skips=0,
        selected_update=state["best_update"], selected_update0=state["best_update"] == 0,
        sample_presentations=state["samples"], successful_sample_presentations=state["successful_samples"],
        auxiliary_input_presentations=state["aux_input_presentations"],
        source_validation=best["source_validation"], validation_count=len(history),
        selected_checkpoint_sha256=c.sha(root / "selected.pt"), resume_checkpoint_sha256=c.sha(root / "last.pt"),
        validation_archive_sha256=c.sha(root / "source_validation.npz"), history_sha256=c.sha(root / "history.json"),
        frozen_base_state_before_sha256=metadata["frozen_base_state_sha256"],
        frozen_base_state_after_sha256=model.frozen_base_state_hash(), frozen_base_unchanged=True,
        controller_initialization_sha256=metadata["controller_initialization_sha256"],
        final_controller_state_sha256=parameter_hash(model.clock_controller),
        cap_reached=state["update"] == 4000, patience_reached=state["stale"] >= 10,
        training_seconds=state["training_seconds"], validation_seconds=state["validation_seconds"],
        seconds_this_invocation=time.perf_counter() - started, scaler_sha256=str(train["scaler_sha256"]),
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
        recovery=recovery, clock_gradient_diagnostics=[row["clock_gradient_diagnostic"] for row in rows if row["clock_gradient_diagnostic"]],
        cuda_event_seconds=state["cuda_event_seconds"],
        cuda_event_scope="cached_decoder_forward_backward_and_clip;includes_shared_GPU_contention",
        training_encoder_forward_calls=0, source_validation_encoder_forward_calls=0,
        source_validation_cached_forward_calls=state["validation_forward_calls"],
        main_future_label_presentations=sum(row["query_denominator"] for row in rows),
        main_anchor_label_presentations=sum(row["anchor_denominator"] for row in rows),
        auxiliary_future_label_presentations=sum(row["auxiliary_query_denominator"] for row in rows),
        auxiliary_anchor_label_presentations=sum(row["auxiliary_anchor_denominator"] for row in rows),
        training_main_forward_microbatches=sum(row["main_forward_microbatches"] for row in rows),
        training_auxiliary_forward_microbatches=sum(row["auxiliary_forward_microbatches"] for row in rows),
        per_cutoff_supervision={str(cutoff): dict(
            attempts=sum(row["auxiliary_cutoff"] == cutoff for row in rows),
            samples=sum(row["samples"] for row in rows if row["auxiliary_cutoff"] == cutoff),
            future_label_visits=sum(row["auxiliary_query_denominator"] for row in rows if row["auxiliary_cutoff"] == cutoff),
            anchor_label_visits=sum(row["auxiliary_anchor_denominator"] for row in rows if row["auxiliary_cutoff"] == cutoff))
            for cutoff in (40, 60, 80, 100)})
    c.write(receipt_path, receipt)
    print("COMPLETE", name, state["update"], "selected", state["best_update"], flush=True)
    del model, optimizer, train, val, caches, val_cache
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def fit(unit):
    with c.process_lock(c.PRIVATE / "fits" / unit["name"] / "PROCESS_LOCK"):
        return _fit(unit)
