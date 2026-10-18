"""Frozen early-reference modulation experiment; source selection precedes inner.

This executable never repairs/rebuilds the original L corpus and never evaluates
outer. Private state, dense predictions and battery identifiers stay under
``.cache/n36_reference_modulation``. Public receipts contain aggregates only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import _bootstrap  # noqa: F401,E402
import n36_common as original  # noqa: E402
from src.models.n36_reference_modulation import build  # noqa: E402
from verify_n36_retrospective_cache import load_task_data  # noqa: E402

LOCK = ROOT / "configs/N36_REFERENCE_MODULATION_LOCK.json"
PUBLIC = ROOT / "results/n36_reference_modulation"
PRIVATE = ROOT / ".cache/n36_reference_modulation"
ARMS = ("A", "B", "C", "D")
SEEDS = (42, 3407)
TASKS = (
    {"outer_fold": "HUST", "inner_holdout": "ISU_ILCC"},
    {"outer_fold": "ISU_ILCC", "inner_holdout": "MATR"},
    {"outer_fold": "RWTH", "inner_holdout": "Stanford_2"},
    {"outer_fold": "MATR", "inner_holdout": "Tongji"},
)
TRAINING_CONTRACT = {
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "batch_size": 32, "max_epochs": 40, "patience": 10,
    "gradient_clip_norm": 1.0, "loss": "masked_query_MSE",
    "regularizer": "NONE", "query_count": 128,
    "selection": "source_val_full_trajectory_equal_domain_MAPE_strict_improvement",
    "amp": "CUDA_float16_GradScaler", "num_workers": 0,
    "pin_memory": "CUDA_only", "shuffle": "source_train_only",
    "train_loader_seed": "formal_seed", "tau_coordinate": "record_offset_99_plus_tau",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jwrite(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(original.clean(payload), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def taskname(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def unit_key(unit: dict[str, Any]) -> tuple[str, str, str, int]:
    task = unit["task"]
    return unit["arm"], task["outer_fold"], task["inner_holdout"], int(unit["seed"])


def private_run(unit: dict[str, Any]) -> Path:
    return PRIVATE / unit["arm"] / taskname(unit["task"]) / f"seed{unit['seed']}"


def public_run(unit: dict[str, Any]) -> Path:
    return PUBLIC / unit["arm"] / taskname(unit["task"]) / f"seed{unit['seed']}"


def condition_statistics(task: dict[str, str], lock: dict[str, Any]) -> tuple[dict[str, np.ndarray], Path, str]:
    """Read already fitted, locked source-train prefix statistics; never fit here."""
    entry = lock.get("condition_statistics", {}).get(taskname(task), {})
    path = (ROOT / entry.get("path", "__MISSING__")).resolve()
    allowed = (PRIVATE / "condition_stats").resolve()
    if not path.is_relative_to(allowed) or path.suffix != ".npz" or not path.is_file():
        raise RuntimeError("MISSING_OR_UNREGISTERED_CONDITION_STATISTICS")
    digest = sha(path)
    if digest != entry.get("sha256"):
        raise RuntimeError("CONDITION_STATISTICS_FILE_HASH_CHANGED")
    with np.load(path, allow_pickle=False) as source:
        expected = {"physical_mean": (3,), "physical_std": (3,),
                    "condition_mean": (53,), "condition_std": (53,)}
        if set(source.files) != set(expected):
            raise RuntimeError("CONDITION_STATISTICS_KEYS_CHANGED")
        values = {name: np.asarray(source[name]).copy() for name in expected}
    for name, shape in expected.items():
        value = values[name]
        if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise RuntimeError(f"INVALID_CONDITION_STATISTICS:{name}")
        if name.endswith("_std") and not (value > 0).all():
            raise RuntimeError(f"NONPOSITIVE_CONDITION_STATISTICS:{name}")
    return values, path, digest


def install_condition_statistics(model: nn.Module, task: dict[str, str], lock: dict[str, Any]) -> str:
    values, _, digest = condition_statistics(task, lock)
    model.set_condition_stats(**values)
    return digest


def required_condition_gradients(arm: str) -> set[str]:
    return (set() if arm == "A" else {"interaction_up.weight", "interaction_down.weight",
                                       "condition_mlp.0.weight", "condition_mlp.2.weight"})


def verify_lock(path: Path = LOCK) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise RuntimeError("MISSING_FROZEN_EXECUTION_LOCK")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("status") != "FROZEN_READY_RETROSPECTIVE_REFERENCE_MODULATION":
        raise RuntimeError("EXECUTION_LOCK_NOT_READY_FOR_RETROSPECTIVE")
    if lock.get("scope") != "RETROSPECTIVE_EXISTING_L_REFERENCE_MODULATION":
        raise RuntimeError("WRONG_INFORMATION_CONTRACT")
    if lock.get("arms") != list(ARMS) or lock.get("seeds") != list(SEEDS):
        raise RuntimeError("ARM_OR_SEED_MATRIX_CHANGED")
    if lock.get("tasks") != list(TASKS):
        raise RuntimeError("TASKS_CHANGED_OR_TONGJI_REMOVED")
    if lock.get("training_contract") != TRAINING_CONTRACT:
        raise RuntimeError("ORIGINAL_TRAINING_CONTRACT_CHANGED")
    expected = {(arm, t["outer_fold"], t["inner_holdout"], seed)
                for arm in ARMS for t in TASKS for seed in SEEDS}
    units = lock.get("units", [])
    if len(units) != 32 or {unit_key(u) for u in units} != expected:
        raise RuntimeError("FORMAL_MATRIX_MUST_BE_EXACTLY_32_UNITS")
    if len({u["unit_id"] for u in units}) != 32:
        raise RuntimeError("DUPLICATE_UNIT_ID")
    for name, digest in lock.get("source_code_sha256", {}).items():
        target = ROOT / name
        if not target.is_file() or sha(target) != digest:
            raise RuntimeError(f"FROZEN_SOURCE_CHANGED: {name}")
    if rel(Path(__file__)) not in lock.get("source_code_sha256", {}):
        raise RuntimeError("RUNNER_NOT_BOUND_TO_LOCK")
    for kind in ("model", "cache", "runner"):
        acceptance = lock.get("acceptance", {}).get(kind, {})
        target = ROOT / acceptance.get("path", "__MISSING__")
        if not target.is_file() or sha(target) != acceptance.get("sha256"):
            raise RuntimeError(f"{kind.upper()}_ACCEPTANCE_NOT_BOUND")
        result = json.loads(target.read_text(encoding="utf-8"))
        if not result.get("acceptance_pass", result.get("passed", False)):
            raise RuntimeError(f"{kind.upper()}_ACCEPTANCE_NOT_PASS")
    if set(lock.get("condition_statistics", {})) != {taskname(task) for task in TASKS}:
        raise RuntimeError("CONDITION_STATISTICS_TASK_MATRIX_CHANGED")
    for task in TASKS:
        condition_statistics(task, lock)
    return lock, sha(path)


class FrozenDataset(Dataset):
    """Original materialized N32 rows, omitting future metadata from batches."""

    def __init__(self, data: dict[str, Any], indices: np.ndarray, stats: dict[str, np.ndarray]):
        source = original.n32.N32Dataset(data, indices, stats, "N1A-V4_SOH_RAW")
        self.rows = []
        for i in range(len(source)):
            row = source[i]
            row.pop("eol_index", None)
            valid = row["cycle_mask"].bool()
            if valid.shape != (100,) or not valid[0] or not valid[99] or not valid[:5].any():
                # Enforce one common input cohort for A/B/C/D. Never repair,
                # filter or silently replace an unsupported reference slot.
                raise RuntimeError("COMMON_CONDITION_PREFIX_SUPPORT_CONTRACT_FAILED")
            self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self.rows[index])


def get_data(task: dict[str, str], phase: str, cache_dir: Path | None):
    data, tr, va, inner, corpus_path, audit, stats = load_task_data(
        task, phase=phase, cache_dir=cache_dir)
    if phase == "source" and len(inner):
        raise RuntimeError("INNER_ROWS_PRESENT_DURING_SOURCE_STAGE")
    indices = {"train": tr, "val": va} if phase == "source" else {"inner": inner}
    sets = {name: FrozenDataset(data, ix, stats) for name, ix in indices.items()}
    if any(len(value) == 0 for value in sets.values()):
        raise RuntimeError("EMPTY_REGISTERED_SPLIT")
    del data
    gc.collect()
    return sets, audit, sha(corpus_path), stats


def make_loader(dataset: Dataset, device: torch.device, *, train: bool = False,
                generator: torch.Generator | None = None) -> DataLoader:
    return DataLoader(dataset, batch_size=32, shuffle=train, num_workers=0,
                      pin_memory=device.type == "cuda", generator=generator if train else None)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             *, save_to: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    model.eval()
    rows, predictions, targets, masks, battery_ids, domains = [], [], [], [], [], []
    source_indices, anchors = [], []
    with torch.no_grad():
        for raw in loader:
            batch = original.bdev(raw, device)
            query, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            if not torch.isfinite(query).all():
                raise RuntimeError("NONFINITE_INFERENCE")
            full = original.n1a.interpolate_queries(query.float(), model.query_positions.float(), 5000)
            mask = batch["target_mask"].clone()
            mask[:, :100] = False
            pred_np, target_np, mask_np = full.cpu().numpy(), batch["target"].cpu().numpy(), mask.cpu().numpy()
            batch_rows, _ = original.metrics(pred_np, target_np, mask_np, batch["battery_id"], batch["dataset"])
            rows.extend(batch_rows)
            predictions.append(pred_np)
            if save_to is not None:
                targets.append(target_np)
                masks.append(mask_np)
                battery_ids.extend(batch["battery_id"])
                domains.extend(batch["dataset"])
                source_indices.extend(raw["source_index"].tolist())
                anchors.append(raw["anchor_soh"].numpy())
    prediction = np.concatenate(predictions)
    summary = original.n32.metric_summary(rows)
    if not math.isfinite(summary["dataset_macro_mape_percent"]):
        raise RuntimeError("NONFINITE_PRIMARY_METRIC")
    if save_to is not None:
        save_to.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_to / "predictions_labels_masks.npz", prediction=prediction,
                            target=np.concatenate(targets), mask=np.concatenate(masks),
                            battery_id=np.asarray(battery_ids), dataset=np.asarray(domains),
                            source_index=np.asarray(source_indices), anchor_soh=np.concatenate(anchors))
        original.cwrite(save_to / "metrics_by_battery.csv", rows)
        jwrite(save_to / "metrics.json", summary)
    return rows, summary, prediction


def artifact_hashes(directory: Path, excluded: set[str] | None = None) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): sha(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name not in (excluded or set()) and not p.name.endswith(".tmp")}


def checked_receipt(unit: dict[str, Any], lock_sha: str, phase: str = "source") -> dict[str, Any]:
    path = public_run(unit) / f"{phase}_receipt.json"
    if not path.is_file():
        raise RuntimeError(f"MISSING_{phase.upper()}_RECEIPT: {unit['unit_id']}")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha:
        raise RuntimeError(f"INVALID_{phase.upper()}_RECEIPT: {unit['unit_id']}")
    for key in ("unit_id", "arm", "task", "seed"):
        if receipt.get(key) != unit[key]:
            raise RuntimeError(f"RECEIPT_UNIT_IDENTITY_MISMATCH: {key}")
    required = ({"selected.pt", "resume.pt", "source_train_scaler.npz", "source_train_condition_stats.npz", "training_history.csv",
                 "training_order_hashes.csv", "source_validation/predictions_labels_masks.npz",
                 "source_validation/replay.json", "attempt_ledger.json", "module_gradient_norms.csv"} if phase == "source" else
                {"inner/predictions_labels_masks.npz", "inner/replay.json", "inner/metrics_by_battery.csv"})
    if not required.issubset(receipt.get("private_artifact_sha256", {})):
        raise RuntimeError("REQUIRED_PRIVATE_ARTIFACTS_NOT_BOUND")
    for name, digest in receipt.get("private_artifact_sha256", {}).items():
        target = private_run(unit) / name
        if not target.is_file() or sha(target) != digest:
            raise RuntimeError(f"PRIVATE_ARTIFACT_CHANGED: {unit['unit_id']} {name}")
    if not receipt.get("independent_replay", {}).get("passed"):
        raise RuntimeError("INDEPENDENT_CHECKPOINT_REPLAY_NOT_PASS")
    if phase == "source":
        saved_condition = receipt["private_artifact_sha256"].get("source_train_condition_stats.npz")
        if saved_condition != receipt.get("condition_stats_sha256"):
            raise RuntimeError("SOURCE_CONDITION_STATISTICS_RECEIPT_MISMATCH")
        if not receipt.get("conditional_gradient_path", {}).get("passed"):
            raise RuntimeError("SOURCE_CONDITIONAL_GRADIENT_PATH_NOT_PASS")
    return receipt


def source_barrier(lock: dict[str, Any], lock_sha: str) -> list[dict[str, Any]]:
    expected = {(arm, t["outer_fold"], t["inner_holdout"], seed)
                for arm in ARMS for t in TASKS for seed in SEEDS}
    if len(lock["units"]) != 32 or {unit_key(u) for u in lock["units"]} != expected:
        raise RuntimeError("SOURCE_BARRIER_REQUIRES_EXACT_32_REGISTERED_UNITS")
    receipts = [checked_receipt(unit, lock_sha, "source") for unit in lock["units"]]
    for unit, receipt in zip(lock["units"], receipts):
        expected = lock["condition_statistics"][taskname(unit["task"])]["sha256"]
        if receipt.get("condition_stats_sha256") != expected:
            raise RuntimeError("SOURCE_BARRIER_CONDITION_STATISTICS_CHANGED")
    barrier = {"status": "ALL_32_SOURCE_SELECTIONS_COMPLETE", "lock_sha256": lock_sha,
               "source_units_complete": 32, "inner_units_assessed": 0,
               "source_receipt_sha256": {u["unit_id"]: sha(public_run(u) / "source_receipt.json") for u in lock["units"]}}
    path = PUBLIC / "SOURCE_COMPLETION_BARRIER.json"
    if path.exists():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior != barrier:
            raise RuntimeError("SOURCE_BARRIER_CONTENT_CHANGED")
    else:
        jwrite(path, barrier)
    return receipts


def capture_rng(generator: torch.Generator, device: torch.device) -> dict[str, Any]:
    return {"loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def restore_rng(payload: dict[str, Any], generator: torch.Generator, device: torch.device) -> None:
    generator.set_state(payload["loader_rng"])
    torch.set_rng_state(payload["torch_rng"])
    np.random.set_state(payload["numpy_rng"])
    random.setstate(payload["python_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(payload["cuda_rng"])


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, expected_lock: str) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("lock_sha256") != expected_lock:
        raise RuntimeError("CHECKPOINT_LOCK_MISMATCH")
    if original.thash(payload["model"]) != payload["model_state_sha256"]:
        raise RuntimeError("CHECKPOINT_MODEL_HASH_MISMATCH")
    return payload


def replay(unit: dict[str, Any], selected: Path, lock_sha: str, loader: DataLoader,
           device: torch.device, baseline: np.ndarray, baseline_metrics: dict[str, Any],
           destination: Path, lock: dict[str, Any]) -> dict[str, Any]:
    restored, _, _ = build(unit["arm"], int(unit["seed"]), device)
    condition_sha = install_condition_statistics(restored, unit["task"], lock)
    saved = load_checkpoint(selected, lock_sha)
    if saved.get("condition_stats_sha256") != condition_sha:
        raise RuntimeError("REPLAY_CONDITION_STATISTICS_CHANGED")
    restored.load_state_dict(saved["model"], strict=True)
    _, metrics, prediction = evaluate(restored, loader, device)
    maximum = float(np.max(np.abs(prediction - baseline)))
    same = bool(np.allclose(prediction, baseline, rtol=0, atol=1e-6))
    metric_delta = abs(metrics["dataset_macro_mape_percent"] - baseline_metrics["dataset_macro_mape_percent"])
    result = {"passed": same and metric_delta <= 1e-7,
              "prediction_max_absolute_difference_encoded": maximum,
              "primary_metric_absolute_difference_pp": metric_delta,
              "prediction_atol_encoded": 1e-6, "metric_atol_pp": 1e-7,
              "selected_checkpoint_sha256": sha(selected),
              "selected_model_state_sha256": saved["model_state_sha256"],
              "scope": "independent_model_construction_and_checkpoint_reload_same_process"}
    jwrite(destination, result)
    del restored
    if not result["passed"]:
        raise RuntimeError("INDEPENDENT_SELECTED_CHECKPOINT_REPLAY_FAILED")
    return result


def public_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"overall": summary,
            "by_domain": {domain: original.n32.metric_summary([r for r in rows if r["dataset"] == domain])
                          for domain in sorted({r["dataset"] for r in rows})},
            "tau_definition": "record offset; target array index 99 + tau; not verified physical cycle distance"}


def train_unit(unit: dict[str, Any], lock: dict[str, Any], lock_sha: str,
               device: torch.device, cache_dir: Path | None = None) -> dict[str, Any]:
    published = public_run(unit)
    receipt_path = published / "source_receipt.json"
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE":
            return checked_receipt(unit, lock_sha)
        if old.get("lock_sha256") != lock_sha:
            raise RuntimeError("EXISTING_RECEIPT_LOCK_CHANGED")
    if (PUBLIC / "SOURCE_COMPLETION_BARRIER.json").exists():
        raise RuntimeError("SOURCE_TRAINING_FORBIDDEN_AFTER_INNER_BARRIER")
    sets, audit, corpus_sha, stats = get_data(unit["task"], "source", cache_dir)
    directory = private_run(unit)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "source_train_scaler.npz", **stats)
    jwrite(directory / "split_audit.json", audit)
    stats_hash = original.shash(stats)
    model, base_hash, shared_hash = build(unit["arm"], int(unit["seed"]), device)
    initial_hash = original.thash(model.state_dict())
    actual_initial = {"full_initial_hash": initial_hash, "base_initial_hash": base_hash,
                      "shared_history_head_initial_hash": shared_hash,
                      "total_params": sum(p.numel() for p in model.parameters())}
    expected_initial = lock.get("model_initialization", {}).get(unit["arm"], {}).get(str(unit["seed"]))
    if actual_initial != expected_initial:
        raise RuntimeError("MODEL_INITIALIZATION_OR_STRUCTURE_NOT_MATCHED_TO_LOCK")
    condition_values, condition_path, condition_sha = condition_statistics(unit["task"], lock)
    model.set_condition_stats(**condition_values)
    shutil.copyfile(condition_path, directory / "source_train_condition_stats.npz")
    generator = torch.Generator().manual_seed(int(unit["seed"]))
    train_loader = make_loader(sets["train"], device, train=True, generator=generator)
    val_loader = make_loader(sets["val"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.as_tensor(original.n6.QUERY_INDICES, dtype=torch.long, device=device)
    selected_path, resume_path = directory / "selected.pt", directory / "resume.pt"
    first_epoch, best, best_epoch, stale = 1, math.inf, 0, 0
    history, orders, gradients = [], [], []
    active, nonzero = set(), set()
    prior_seconds, optimizer_updates = 0.0, 0
    committed_step_attempts, amp_skipped_steps = 0, 0
    if resume_path.is_file():
        state = load_checkpoint(resume_path, lock_sha)
        if (state["unit_id"] != unit["unit_id"] or state["stats_sha256"] != stats_hash
                or state["corpus_sha256"] != corpus_sha or state.get("condition_stats_sha256") != condition_sha):
            raise RuntimeError("RESUME_EXECUTION_IDENTITY_CHANGED")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value):
                    values[key] = value.to(device)
        scaler.load_state_dict(state["scaler"])
        first_epoch, best, best_epoch, stale = state["epoch"] + 1, state["best"], state["best_epoch"], state["stale"]
        history, orders, gradients = state["history"], state["orders"], state["gradients"]
        active, nonzero = set(state["active"]), set(state["nonzero"])
        prior_seconds, optimizer_updates = state["wall_seconds"], state["optimizer_updates"]
        committed_step_attempts = state["optimizer_step_attempts"]
        amp_skipped_steps = state["amp_skipped_steps"]
        restore_rng(state, generator, device)
    ledger_path = directory / "attempt_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {"lock_sha256": lock_sha, "attempts": []}
    if ledger["lock_sha256"] != lock_sha:
        raise RuntimeError("ATTEMPT_LEDGER_LOCK_MISMATCH")
    if ledger["attempts"] and ledger["attempts"][-1]["status"] == "RUNNING":
        ledger["attempts"][-1]["status"] = "INTERRUPTED_WITHOUT_TERMINAL_EVENT"
    attempt = {"attempt": len(ledger["attempts"]) + 1, "status": "RUNNING",
               "resume_epoch": first_epoch - 1, "committed_updates_at_start": optimizer_updates,
               "optimizer_step_attempts": 0, "amp_skipped_steps": 0, "successful_optimizer_updates": 0,
               "committed_step_attempts_at_start": committed_step_attempts,
               "committed_step_attempts_at_end": committed_step_attempts,
               "committed_updates_at_end": optimizer_updates}
    ledger["attempts"].append(attempt)
    jwrite(ledger_path, ledger)
    started = time.time()
    receipt = {"status": "RUNNING", "unit_id": unit["unit_id"], "arm": unit["arm"],
               "task": unit["task"], "seed": int(unit["seed"]), "scope": "RETROSPECTIVE_EXISTING_L_REFERENCE_MODULATION",
               "lock_sha256": lock_sha, "corpus_sha256": corpus_sha, "stats_sha256": stats_hash,
               "condition_stats_sha256": condition_sha,
               "base_initial_hash": base_hash, "shared_history_head_initial_hash": shared_hash,
               "full_initial_hash": initial_hash, "inner_assessment_count": 0,
               "training_contract": TRAINING_CONTRACT, "train_count": len(sets["train"]), "val_count": len(sets["val"])}
    jwrite(receipt_path, receipt)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(first_epoch, 41):
            if stale >= 10:
                break
            model.train()
            losses, order = [], []
            epoch_start = time.time()
            for raw in train_loader:
                batch = original.bdev(raw, device)
                order.extend(raw["source_index"].tolist())
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    prediction, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target, query_mask = original.n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                weight = query_mask.float()
                loss = ((prediction.float() - target.float()).square() * weight).sum() / weight.sum().clamp_min(1)
                if not torch.isfinite(loss):
                    raise RuntimeError("NONFINITE_TRAINING_LOSS")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if epoch == 1 or not required_condition_gradients(unit["arm"]).issubset(nonzero):
                    norms: dict[str, list[float]] = {}
                    for name, parameter in model.named_parameters():
                        if parameter.grad is None:
                            continue
                        active.add(name)
                        norm = float(parameter.grad.detach().float().square().sum())
                        if norm > 0 and math.isfinite(norm):
                            nonzero.add(name)
                        group = (name if name.startswith(("condition_mlp.", "interaction_down.", "interaction_up."))
                                 else name.split(".")[0])
                        norms.setdefault(group, []).append(norm)
                    gradients.extend({"epoch": epoch, "batch": len(losses), "module": name,
                                      "gradient_l2": float(np.sqrt(sum(values)))} for name, values in norms.items())
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped = scaler.get_scale() < old_scale
                committed_step_attempts += 1
                attempt["optimizer_step_attempts"] += 1
                if skipped:
                    amp_skipped_steps += 1
                    attempt["amp_skipped_steps"] += 1
                else:
                    optimizer_updates += 1
                    attempt["successful_optimizer_updates"] += 1
                # Persist actual execution even if this partial epoch is later
                # discarded and replayed from the last complete checkpoint.
                jwrite(ledger_path, ledger)
                losses.append(float(loss.detach()))
            orders.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(),
                           "sample_count": len(order)})
            _, validation, _ = evaluate(model, val_loader, device)
            value = validation["dataset_macro_mape_percent"]
            history.append({"epoch": epoch, "prediction_loss": float(np.mean(losses)), "regularizer_loss": 0.0,
                            "source_val_mape_percent": value, "epoch_seconds": time.time() - epoch_start})
            improved = value < best
            if improved:
                best, best_epoch, stale = value, epoch, 0
            else:
                stale += 1
            model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            payload = {"unit_id": unit["unit_id"], "arm": unit["arm"], "seed": unit["seed"], "task": unit["task"],
                       "lock_sha256": lock_sha, "stats_sha256": stats_hash, "corpus_sha256": corpus_sha,
                       "condition_stats_sha256": condition_sha,
                       "model": model_state, "model_state_sha256": original.thash(model_state),
                       "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                       "best": best, "best_epoch": best_epoch, "stale": stale, "history": history,
                       "orders": orders, "gradients": gradients, "active": sorted(active), "nonzero": sorted(nonzero),
                       "optimizer_updates": optimizer_updates, "optimizer_step_attempts": committed_step_attempts,
                       "amp_skipped_steps": amp_skipped_steps,
                       "wall_seconds": prior_seconds + time.time() - started,
                       "stats": stats, "training_contract": TRAINING_CONTRACT, **capture_rng(generator, device)}
            if improved:
                save_checkpoint(selected_path, payload)
            save_checkpoint(resume_path, payload)
            attempt["committed_updates_at_end"] = optimizer_updates
            attempt["committed_step_attempts_at_end"] = committed_step_attempts
            jwrite(ledger_path, ledger)
            original.cwrite(directory / "training_history.csv", history)
            original.cwrite(directory / "training_order_hashes.csv", orders)
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"unit_id": unit["unit_id"], "epoch": epoch, "source_val_mape_percent": value}), flush=True)
        selected = load_checkpoint(selected_path, lock_sha)
        model.load_state_dict(selected["model"], strict=True)
        rows, summary, prediction = evaluate(model, val_loader, device, save_to=directory / "source_validation")
        replay_result = replay(unit, selected_path, lock_sha, val_loader, device, prediction, summary,
                               directory / "source_validation/replay.json", lock)
        original.cwrite(directory / "module_gradient_norms.csv", gradients)
        required_gradients = required_condition_gradients(unit["arm"])
        gradient_path = {"required": sorted(required_gradients),
                         "nonzero": sorted(required_gradients.intersection(nonzero)),
                         "passed": required_gradients.issubset(nonzero),
                         "initial_zero_upstream_gradients_expected": unit["arm"] != "A"}
        if not gradient_path["passed"]:
            raise RuntimeError("CONDITIONAL_GRADIENT_PATH_NEVER_NONZERO")
        attempt["status"] = "COMPLETE"
        attempt["committed_updates_at_end"] = optimizer_updates
        attempt["committed_step_attempts_at_end"] = committed_step_attempts
        jwrite(ledger_path, ledger)
        physical_attempts = sum(a["optimizer_step_attempts"] for a in ledger["attempts"])
        receipt.update(status="COMPLETE", epochs_ran=len(history), best_epoch=best_epoch,
                       optimizer_updates=optimizer_updates, selected_state_hash=selected["model_state_sha256"],
                       optimizer_step_attempts_total=physical_attempts,
                       effective_optimizer_step_attempts=committed_step_attempts,
                       amp_skipped_steps_effective=amp_skipped_steps,
                       amp_skipped_steps_total=sum(a["amp_skipped_steps"] for a in ledger["attempts"]),
                       successful_optimizer_updates_total=sum(a["successful_optimizer_updates"] for a in ledger["attempts"]),
                       discarded_or_replayed_step_attempts=physical_attempts - committed_step_attempts,
                       attempt_count=len(ledger["attempts"]),
                       update_count_scope="optimizer_updates=successful effective updates; step attempts and AMP skips reported separately",
                       total_params=sum(p.numel() for p in model.parameters()),
                       active_params=sum(p.numel() for name, p in model.named_parameters() if name in active),
                       nonzero_gradient_params=sum(p.numel() for name, p in model.named_parameters() if name in nonzero),
                       conditional_gradient_path=gradient_path,
                       source_validation=public_summary(summary, rows), independent_replay=replay_result,
                       wall_seconds=prior_seconds + time.time() - started,
                       peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                       private_artifact_sha256=artifact_hashes(directory))
        jwrite(receipt_path, receipt)
        print(json.dumps({"source_complete": unit["unit_id"], "best_epoch": best_epoch,
                          "source_val_mape_percent": summary["dataset_macro_mape_percent"], "inner_assessed": False}), flush=True)
        return receipt
    except Exception as error:
        attempt["status"] = "FAILED"
        attempt["error_type"] = type(error).__name__
        jwrite(ledger_path, ledger)
        physical_attempts = sum(a["optimizer_step_attempts"] for a in ledger["attempts"])
        receipt.update(status="FAILED", error_type=type(error).__name__,
                       epochs_ran=len(history), optimizer_updates=optimizer_updates,
                       optimizer_step_attempts_total=physical_attempts,
                       effective_optimizer_step_attempts=committed_step_attempts,
                       amp_skipped_steps_effective=amp_skipped_steps,
                       amp_skipped_steps_total=sum(a["amp_skipped_steps"] for a in ledger["attempts"]),
                       attempt_count=len(ledger["attempts"]),
                       wall_seconds=prior_seconds + time.time() - started)
        # Detailed exceptions may contain private paths or identifiers; keep local.
        jwrite(directory / "failure.json", {"error": repr(error), "epoch_next": len(history) + 1})
        jwrite(receipt_path, receipt)
        raise
    finally:
        del model, sets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate_inner(unit: dict[str, Any], lock: dict[str, Any], lock_sha: str,
                   device: torch.device, cache_dir: Path | None = None) -> dict[str, Any]:
    source_barrier(lock, lock_sha)
    source = checked_receipt(unit, lock_sha)
    receipt_path = public_run(unit) / "inner_receipt.json"
    if receipt_path.is_file():
        prior = json.loads(receipt_path.read_text(encoding="utf-8"))
        if prior.get("status") == "COMPLETE":
            return checked_receipt(unit, lock_sha, "inner")
        raise RuntimeError("INTERRUPTED_INNER_ASSESSMENT_REQUIRES_EXPLICIT_AUDIT")
    sets, audit, corpus_sha, stats = get_data(unit["task"], "inner", cache_dir)
    if corpus_sha != source["corpus_sha256"] or original.shash(stats) != source["stats_sha256"]:
        raise RuntimeError("INNER_DATA_OR_SOURCE_TRAIN_SCALER_CHANGED")
    directory = private_run(unit)
    receipt = {"status": "RUNNING", "unit_id": unit["unit_id"], "arm": unit["arm"], "task": unit["task"],
               "seed": int(unit["seed"]), "lock_sha256": lock_sha, "scope": "RETROSPECTIVE_EXISTING_L_REFERENCE_MODULATION",
               "source_receipt_sha256": sha(public_run(unit) / "source_receipt.json"), "inner_assessment_count": 1}
    jwrite(receipt_path, receipt)
    model, _, _ = build(unit["arm"], int(unit["seed"]), device)
    condition_sha = install_condition_statistics(model, unit["task"], lock)
    selected_path = directory / "selected.pt"
    selected = load_checkpoint(selected_path, lock_sha)
    if condition_sha != source.get("condition_stats_sha256") or condition_sha != selected.get("condition_stats_sha256"):
        raise RuntimeError("INNER_CONDITION_STATISTICS_CHANGED")
    model.load_state_dict(selected["model"], strict=True)
    loader = make_loader(sets["inner"], device)
    try:
        rows, summary, prediction = evaluate(model, loader, device, save_to=directory / "inner")
        result = replay(unit, selected_path, lock_sha, loader, device, prediction, summary,
                        directory / "inner/replay.json", lock)
        receipt.update(status="COMPLETE", selected_state_hash=selected["model_state_sha256"],
                       inner=public_summary(summary, rows), independent_replay=result,
                       private_artifact_sha256={f"inner/{name}": digest for name, digest in artifact_hashes(directory / "inner").items()})
        jwrite(receipt_path, receipt)
        print(json.dumps({"inner_complete": unit["unit_id"], "mape_percent": summary["dataset_macro_mape_percent"]}), flush=True)
        return receipt
    except Exception as error:
        receipt.update(status="FAILED", error_type=type(error).__name__)
        jwrite(directory / "inner_failure.json", {"error": repr(error)})
        jwrite(receipt_path, receipt)
        raise
    finally:
        del model, sets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "train-all", "evaluate"))
    parser.add_argument("--unit", help="exact frozen unit_id")
    parser.add_argument("--all", action="store_true", help="all frozen inner units after the 32-source barrier")
    parser.add_argument("--cache-dir", type=Path, help="local existing frozen L cache; never published")
    parser.add_argument("--lock", type=Path, default=LOCK)
    args = parser.parse_args()
    lock, lock_sha = verify_lock(args.lock)
    torch.set_num_threads(4)
    if args.command == "prepare":
        print(json.dumps({"status": "FROZEN_CONTRACT_VALID", "lock_sha256": lock_sha,
                          "units": 32, "training_started": False}), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("FORMAL_ORIGINAL_CUDA_PROTOCOL_REQUIRES_GPU")
    device = torch.device("cuda")
    if args.command in {"train", "evaluate"} and not args.all:
        selected = [u for u in lock["units"] if u["unit_id"] == args.unit]
        if len(selected) != 1:
            raise RuntimeError("EXACT_FROZEN_UNIT_ID_REQUIRED")
    else:
        selected = lock["units"]
    if args.command == "train" and args.all:
        raise RuntimeError("USE_TRAIN_ALL_EXPLICITLY")
    if args.command in {"train", "train-all"}:
        for unit in selected:
            train_unit(unit, lock, lock_sha, device, args.cache_dir)
    else:
        source_barrier(lock, lock_sha)
        for unit in selected:
            evaluate_inner(unit, lock, lock_sha, device, args.cache_dir)


if __name__ == "__main__":
    main()
