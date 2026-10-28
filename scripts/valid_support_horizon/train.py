"""One matched V1.1 fit; source-native-MAE selection and same-config recovery."""
from __future__ import annotations
import hashlib
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from . import common as c, metrics
from src.models.causal_delta_bridge.model import build, state_hash, UNUSED_BASE_PREFIXES

FEATURE_KEYS = ("RAW", "physical", "soh_mask", "anchor", "point_mask")


def nested_hash(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().contiguous().numpy()
            h.update(b"tensor" + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        elif isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            h.update(b"array" + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        elif isinstance(v, dict):
            h.update(b"dict")
            for k in sorted(v, key=lambda k: (type(k).__name__, str(k))): visit(k); visit(v[k])
        elif isinstance(v, (tuple, list)):
            h.update(type(v).__name__.encode())
            for x in v: visit(x)
        else: h.update(type(v).__name__.encode() + repr(v).encode())
    visit(value)
    return h.hexdigest()


def to_device(pack, indices, device):
    return [torch.from_numpy(np.ascontiguousarray(pack[k][indices])).to(device)
            for k in FEATURE_KEYS]


def evaluate_model(model, pack, device, *, source_support=None):
    model.eval()
    queries = []
    with torch.no_grad():
        for start in range(0, len(pack["ids"]), 32):
            out, _ = model(*to_device(pack, slice(start, start + 32), device))
            c.require(bool(torch.isfinite(out).all()), "NONFINITE_EVAL_QUERIES")
            queries.append(out.detach().float().cpu().numpy())
    q = np.concatenate(queries)
    prediction = metrics.dense_from_queries(q)
    summary, rows = metrics.score(prediction, pack["target_encoded"], pack["target_mask"],
        pack["ids"], pack["domains"], source_support=source_support,
        provenance=pack.get("provenance"), offset_group=pack.get("origin_offset_group"))
    return q, prediction, summary, rows


def save_evaluation(path, queries, prediction, pack):
    c.save_npz(path, queries=queries, prediction=prediction, target_encoded=pack["target_encoded"],
        target_mask=pack["target_mask"], provenance=pack["provenance"], ids=pack["ids"], domains=pack["domains"],
        anchor=pack["anchor"], query_cycles=c.query_cycles(), query_indices=c.query_indices())


def capture_rng(generator, device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "shuffle": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def restore_rng(state, generator, device):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu()); generator.set_state(state["shuffle"].cpu())
    if device.type == "cuda": torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def save_checkpoint(path, state):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as f: torch.save(state, f)
    temporary.replace(path)


def verify_unit(unit, lock):
    c.require(unit in lock["units"] and unit["unit_id"] == f"{unit['task']}__{unit['arm']}__seed{unit['seed']}",
              "UNIT_NOT_IN_FROZEN_MATRIX")


def fit(unit, lock, *, resume=False):
    from .data import load_pack, load_manifest
    lock_sha = c.sha(c.LOCK)
    verify_unit(unit, lock)
    device = torch.device(lock["device"])
    uid = unit["unit_id"]
    directory = c.PRIVATE / "runs" / uid
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / "receipt.json"
    if receipt_path.exists() and c.read(receipt_path).get("status") == "COMPLETE":
        old = c.read(receipt_path)
        c.require(old["lock_sha256"] == lock_sha, "COMPLETED_UNIT_LOCK_CHANGED")
        for name, digest in old["private_artifact_sha256"].items():
            c.require(c.sha(directory / name) == digest, "COMPLETED_UNIT_ARTIFACT_CHANGED")
        return old
    train = load_pack(unit["task"], "train")
    val = load_pack(unit["task"], "val")
    manifest = load_manifest(unit["task"])
    c.require(not set(train["ids"]) & set(val["ids"]), "SOURCE_ROLE_OVERLAP")
    forbidden = set(unit["task"].replace("outer_", "", 1).split("__inner_"))
    c.require(not forbidden.intersection(set(train["domains"]) | set(val["domains"])), "INNER_OUTER_IN_SOURCE_FIT")
    model, base_hash, common_hash = build(unit["arm"], int(unit["seed"]), device)
    initial = state_hash(model)
    c.require(initial == unit["initial_state_sha256"] and common_hash == unit["shared_initial_sha256"],
              "INITIAL_STATE_NOT_MATCHED_TO_LOCK")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = torch.Generator().manual_seed(int(unit["seed"]))
    history, orders, best, best_epoch, stale, committed_updates, committed_steps, committed_skips = [], [], math.inf, 0, 0, 0, 0, 0
    active, nonzero = set(), set()
    prior_seconds, first_epoch = 0., 1
    resume_path, selected_path = directory / "resume.pt", directory / "selected.pt"
    ledger_path = directory / "attempt_ledger.json"
    ledger = c.read(ledger_path) if ledger_path.exists() else {"lock_sha256": lock_sha, "attempts": []}
    c.require(ledger["lock_sha256"] == lock_sha, "ATTEMPT_LEDGER_LOCK_CHANGED")
    if ledger["attempts"]:
        c.require(resume and resume_path.exists(), "EXISTING_FIT_REQUIRES_SAME_CONFIG_CHECKPOINT_RESUME")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        c.require(state["lock_sha256"] == lock_sha and state["unit"] == unit and
                  state_hash(state["model"]) == state["model_state_sha256"], "RESUME_IDENTITY_CHANGED")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"]); scaler.load_state_dict(state["scaler"])
        history, orders = state["history"], state["orders"]
        best, best_epoch, stale = state["best"], state["best_epoch"], state["stale"]
        first_epoch, prior_seconds = state["epoch"] + 1, state["seconds"]
        committed_updates, committed_steps, committed_skips = state["committed_updates"], state["committed_steps"], state["committed_amp_skips"]
        active, nonzero = set(state["active"]), set(state["nonzero"])
        restore_rng(state["rng"], generator, device)
        if ledger["attempts"][-1]["status"] == "RUNNING":
            ledger["attempts"][-1]["status"] = "INTERRUPTED_WITHOUT_TERMINAL_EVENT"
    else:
        # A same-configuration epoch-zero checkpoint also makes an interruption
        # during the first epoch recoverable. Discarded partial work remains in
        # the independent physical-attempt ledger, never erased from its cost.
        save_checkpoint(resume_path, {"lock_sha256":lock_sha,"unit":unit,
            "model":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            "model_state_sha256":state_hash(model),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
            "epoch":0,"best":best,"best_epoch":0,"stale":0,"history":[],"orders":[],
            "rng":capture_rng(generator,device),"active":[],"nonzero":[],
            "committed_updates":0,"committed_steps":0,"committed_amp_skips":0,"seconds":0.})
    attempt = {"attempt": len(ledger["attempts"]) + 1, "status": "RUNNING", "resume_after_epoch": first_epoch - 1,
        "optimizer_step_attempts": 0, "successful_updates": 0, "amp_skipped_steps": 0,
        "skipped_empty_batches": 0, "completed_epochs_this_attempt": 0}
    ledger["attempts"].append(attempt); c.write(ledger_path, ledger)
    started = time.monotonic()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    qindices = c.query_indices()
    valid = train["target_mask"][:, qindices]
    target = np.where(valid, train["target_encoded"][:, qindices], np.float32(0))
    c.require(valid.any(), "NO_SOURCE_QUERY_SUPERVISION")
    support = c.source_domain_counts(manifest)
    try:
        for epoch in range(first_epoch, int(lock["training"]["max_epochs"]) + 1):
            if stale >= 10: break
            model.train()
            order = torch.randperm(len(train["ids"]), generator=generator).numpy()
            epoch_sum, epoch_count = 0., 0
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]
                mask = torch.from_numpy(valid[batch]).to(device)
                count = int(mask.sum())
                if not count:
                    attempt["skipped_empty_batches"] += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    prediction, _ = model(*to_device(train, batch, device))
                y = torch.from_numpy(target[batch]).to(device)
                loss = (prediction.float()[mask] - y.float()[mask]).square().mean()
                c.require(bool(torch.isfinite(loss)), "NONFINITE_SOURCE_LOSS")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                if epoch == 1:
                    for name, parameter in model.named_parameters():
                        if parameter.grad is not None:
                            active.add(name)
                            if bool(parameter.grad.detach().ne(0).any()): nonzero.add(name)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                skipped = scaler.get_scale() < old_scale
                committed_steps += 1; attempt["optimizer_step_attempts"] += 1
                if skipped:
                    committed_skips += 1; attempt["amp_skipped_steps"] += 1
                else:
                    committed_updates += 1; attempt["successful_updates"] += 1
                c.write(ledger_path, ledger)
                epoch_sum += float(loss.detach()) * count; epoch_count += count
            c.require(epoch_count > 0, "ENTIRE_EPOCH_HAS_NO_QUERY_LABELS")
            _, _, summary, _ = evaluate_model(model, val, device, source_support=support)
            value = summary["full"]["mae"]
            c.require(value is not None and math.isfinite(value), "NO_SOURCE_VALIDATION_SELECTION_SUPPORT")
            improved = value < best
            if improved: best, best_epoch, stale = value, epoch, 0
            else: stale += 1
            orders.append({"epoch": epoch, "sample_order_sha256": hashlib.sha256(order.astype(np.int64).tobytes()).hexdigest()})
            history.append({"epoch": epoch, "train_masked_query_mse_encoded": epoch_sum / epoch_count,
                "source_validation": summary, "selected": improved, "selected_epoch": best_epoch,
                "optimizer_updates": committed_updates, "amp_skipped_steps": committed_skips})
            state = {"lock_sha256": lock_sha, "unit": unit, "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "model_state_sha256": state_hash(model), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "best": best, "best_epoch": best_epoch, "stale": stale,
                "history": history, "orders": orders, "rng": capture_rng(generator, device), "active": sorted(active),
                "nonzero": sorted(nonzero), "committed_updates": committed_updates, "committed_steps": committed_steps,
                "committed_amp_skips": committed_skips, "seconds": prior_seconds + time.monotonic() - started}
            state.update(optimizer_state_sha256=nested_hash(state["optimizer"]),
                         scaler_state_sha256=nested_hash(state["scaler"]),rng_state_sha256=nested_hash(state["rng"]))
            if improved: save_checkpoint(selected_path, state)
            save_checkpoint(resume_path, state)
            attempt["completed_epochs_this_attempt"] += 1
            c.write(ledger_path, ledger); c.write(directory / "history.json", history); c.write(directory / "orders.json", orders)
            print(f"{uid} epoch={epoch} source_MAE={value:.8f} best_epoch={best_epoch}", flush=True)
        c.require(selected_path.is_file(), "SELECTED_CHECKPOINT_NOT_CREATED")
        selected = torch.load(selected_path, map_location=device, weights_only=False)
        c.require(selected["lock_sha256"] == lock_sha and selected["unit"] == unit and
                  state_hash(selected["model"]) == selected["model_state_sha256"], "SELECTED_CHECKPOINT_IDENTITY_CHANGED")
        model.load_state_dict(selected["model"], strict=True)
        q, dense, summary, _ = evaluate_model(model, val, device, source_support=support)
        metrics.assert_same(summary, history[best_epoch - 1]["source_validation"])
        save_evaluation(directory / "source_val.npz", q, dense, val)
        fresh, _, _ = build(unit["arm"], int(unit["seed"]), device)
        fresh.load_state_dict(selected["model"], strict=True)
        # Full checkpoint restoration includes optimizer, scaler and all RNG
        # streams. Evaluation must consume no stochastic training operations.
        fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=3e-4, weight_decay=1e-4)
        fresh_optimizer.load_state_dict(selected["optimizer"])
        fresh_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        fresh_scaler.load_state_dict(selected["scaler"])
        restore_rng(selected["rng"], generator, device)
        c.require(nested_hash(fresh_optimizer.state_dict())==selected["optimizer_state_sha256"] and
                  nested_hash(fresh_scaler.state_dict())==selected["scaler_state_sha256"] and
                  nested_hash(capture_rng(generator,device))==selected["rng_state_sha256"],
                  "FULL_CHECKPOINT_STATE_RESTORE_FAILED")
        rq, rdense, rsummary, _ = evaluate_model(fresh, val, device, source_support=support)
        c.require(nested_hash(capture_rng(generator,device))==selected["rng_state_sha256"], "EVAL_CONSUMED_TRAINING_RNG")
        c.require(np.array_equal(q, rq) and np.array_equal(dense, rdense), "INDEPENDENT_SELECTED_REPLAY_FAILED")
        metrics.assert_same(summary, rsummary)
        tq, tdense, tsummary, _ = evaluate_model(fresh, train, device, source_support=support)
        save_evaluation(directory / "source_train.npz", tq, tdense, train)
        replay = {"status": "PASS", "max_query_difference": float(np.max(np.abs(q - rq))),
                  "optimizer_restored": True, "scaler_restored": True, "all_training_rng_restored": True}
        c.write(directory / "replay.json", replay)
        attempt["status"] = "COMPLETE"; c.write(ledger_path, ledger)
        names = ("selected.pt", "resume.pt", "source_val.npz", "source_train.npz", "history.json", "orders.json", "replay.json", "attempt_ledger.json")
        receipt = {"status": "COMPLETE", "unit_id": uid, "task": unit["task"], "seed": unit["seed"], "arm": unit["arm"],
            "lock_sha256": lock_sha, "initial_state_sha256": initial, "legacy_base_initial_sha256": base_hash,
            "shared_initial_sha256": common_hash, "selected_state_sha256": selected["model_state_sha256"],
            "selected_checkpoint_sha256": c.sha(selected_path), "best_epoch": best_epoch, "completed_epochs": len(history),
            "effective_successful_updates": committed_updates, "effective_step_attempts": committed_steps,
            "effective_amp_skips": committed_skips, "physical_successful_updates": sum(a["successful_updates"] for a in ledger["attempts"]),
            "physical_step_attempts": sum(a["optimizer_step_attempts"] for a in ledger["attempts"]),
            "physical_amp_skips": sum(a["amp_skipped_steps"] for a in ledger["attempts"]),
            "skipped_empty_batches": sum(a["skipped_empty_batches"] for a in ledger["attempts"]),
            "fit_process_attempts": len(ledger["attempts"]), "registered_parameters": sum(p.numel() for p in model.parameters()),
            "forward_gradient_parameters": sum(p.numel() for name, p in model.named_parameters() if name in active),
            "nonzero_gradient_parameters": sum(p.numel() for name, p in model.named_parameters() if name in nonzero),
            "known_unused_registered_parameters": sum(p.numel() for name, p in model.named_parameters() if name.startswith(UNUSED_BASE_PREFIXES)),
            "source_validation": summary, "source_train": tsummary, "replay": replay,
            "private_artifact_sha256": {name: c.sha(directory / name) for name in names},
            "seconds": prior_seconds + time.monotonic() - started,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "inner_evaluations": 0, "outer_evaluations": 0, "debug_optimizer_updates": 0, "selection_metric": "full_native_MAE_equal_source_domain",
            "max_epochs": 80, "budget_limited": bool(len(history) == 80 and best_epoch >= 76)}
        c.public_guard(receipt); c.write(receipt_path, receipt)
        c.write(directory / "DONE.json", {"status": "COMPLETE", "unit_id": uid, "lock_sha256": lock_sha,
            "receipt_sha256": c.sha(receipt_path), "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"]})
        return receipt
    except BaseException as error:
        attempt.update(status="FAILED_OR_INTERRUPTED", error_type=type(error).__name__)
        c.write(ledger_path, ledger)
        c.write(directory / "INTERRUPTION.json", {"unit_id": uid, "error_type": type(error).__name__,
            "error": str(error), "resume_available": resume_path.exists(), "same_configuration_required": True})
        raise
