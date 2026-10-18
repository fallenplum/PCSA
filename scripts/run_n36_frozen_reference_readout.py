"""Train only registered readout heads on hash-verified frozen A features.

No backbone is constructed in this runner. Inner feature materialization and
scoring are forbidden until all 24 source selections have been published.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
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
from src.models.n36_frozen_reference_readout.model import build_head  # noqa: E402

LOCK = ROOT / "configs/N36_FROZEN_REFERENCE_READOUT_LOCK.json"
PUBLIC = ROOT / "results/n36_frozen_reference_readout"
PRIVATE = ROOT / ".cache/n36_frozen_reference_readout"
ARMS = ("R1", "R2", "R3")
SEEDS = (42, 3407)
TASKS = ({"outer_fold": "HUST", "inner_holdout": "ISU_ILCC"},
         {"outer_fold": "ISU_ILCC", "inner_holdout": "MATR"},
         {"outer_fold": "RWTH", "inner_holdout": "Stanford_2"},
         {"outer_fold": "MATR", "inner_holdout": "Tongji"})
SCOPE = "RETROSPECTIVE_EXISTING_L_FROZEN_REFERENCE_READOUT"
TRAINING_CONTRACT = {
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "batch_size": 32, "max_epochs": 40, "patience": 10,
    "gradient_clip_norm": 1.0, "loss": "masked_query_MSE",
    "regularizer": "NONE", "query_count": 128,
    "selection": "source_val_full_trajectory_equal_domain_MAPE_strict_improvement",
    "amp": "CUDA_float16_GradScaler", "num_workers": 0,
    "pin_memory": "CUDA_only", "shuffle": "source_train_only",
    "train_loader_seed": "formal_seed", "tau_coordinate": "record_offset_99_plus_tau",
    "frozen_backbone": "existing_selected_A_no_new_backbone_forward_during_head_training",
    "scalers": "reuse_original_RAW_physical_condition_statistics_no_refit",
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


def taskname(task: dict) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def unit_key(unit: dict) -> tuple:
    return unit["arm"], taskname(unit["task"]), int(unit["seed"])


def private_run(unit: dict) -> Path:
    return PRIVATE / unit["arm"] / taskname(unit["task"]) / f"seed{unit['seed']}"


def public_run(unit: dict) -> Path:
    return PUBLIC / unit["arm"] / taskname(unit["task"]) / f"seed{unit['seed']}"


def verify_lock(path: Path = LOCK) -> tuple[dict, str]:
    lock_path = path
    if not path.is_file():
        raise RuntimeError("MISSING_FROZEN_READOUT_LOCK")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("status") != "FROZEN_READY_RETROSPECTIVE_FROZEN_REFERENCE_READOUT" or lock.get("scope") != SCOPE:
        raise RuntimeError("WRONG_OR_UNFROZEN_READOUT_CONTRACT")
    if lock.get("arms") != list(ARMS) or lock.get("seeds") != list(SEEDS) or lock.get("tasks") != list(TASKS):
        raise RuntimeError("REGISTERED_ARM_TASK_SEED_MATRIX_CHANGED")
    expected = {(a, taskname(t), s) for a in ARMS for t in TASKS for s in SEEDS}
    if len(lock.get("units", [])) != 24 or {unit_key(u) for u in lock["units"]} != expected:
        raise RuntimeError("FORMAL_MATRIX_MUST_BE_EXACTLY_24_UNITS")
    if len({u["unit_id"] for u in lock["units"]}) != 24:
        raise RuntimeError("DUPLICATE_FORMAL_UNIT_ID")
    if lock.get("training_contract") != TRAINING_CONTRACT:
        raise RuntimeError("REGISTERED_TRAINING_CONTRACT_CHANGED")
    code = lock.get("source_code_sha256", {})
    if rel(Path(__file__)) not in code:
        raise RuntimeError("RUNNER_NOT_BOUND_TO_LOCK")
    for name, digest in code.items():
        if not (ROOT / name).is_file() or sha(ROOT / name) != digest:
            raise RuntimeError(f"FROZEN_SOURCE_CHANGED:{name}")
    for name, entry in lock.get("acceptance", {}).items():
        target = ROOT / entry["path"]
        if not target.is_file() or sha(target) != entry["sha256"]:
            raise RuntimeError(f"ACCEPTANCE_CHANGED:{name}")
        report = json.loads(target.read_text(encoding="utf-8"))
        if not report.get("acceptance_pass", report.get("passed", False)):
            raise RuntimeError(f"ACCEPTANCE_NOT_PASS:{name}")
    if not lock.get("acceptance"):
        raise RuntimeError("MISSING_ENGINEERING_ACCEPTANCE")
    diagnostic = lock.get("diagnostic_gate", {})
    path = ROOT / diagnostic.get("path", "__MISSING__")
    if not path.is_file() or sha(path) != diagnostic.get("sha256"):
        raise RuntimeError("ZERO_TRAINING_DIAGNOSTIC_NOT_COMPLETE_OR_NOT_BOUND")
    if int(lock.get("debug_optimizer_updates", -1)) < 0 or int(lock.get("synthetic_optimizer_updates", -1)) < 0:
        raise RuntimeError("EXPLICIT_OPTIMIZER_UPDATE_ACCOUNTING_REQUIRED")
    return lock, sha(lock_path)


def feature_entry(lock: dict, unit: dict, phase: str) -> dict:
    try:
        entry = lock["feature_caches"][taskname(unit["task"])][str(unit["seed"])]["source"]
    except KeyError as error:
        raise RuntimeError("UNREGISTERED_FROZEN_FEATURE_CACHE") from error
    if phase == "inner":
        manifest = json.loads((PUBLIC / "INNER_FEATURE_MANIFEST.json").read_text(encoding="utf-8"))
        if manifest.get("lock_sha256") != sha(LOCK):
            raise RuntimeError("INNER_FEATURE_MANIFEST_LOCK_CHANGED")
        try:
            inner = manifest["feature_caches"][taskname(unit["task"])][str(unit["seed"])]["inner"]
        except KeyError as error:
            raise RuntimeError("UNREGISTERED_INNER_FEATURE_CACHE") from error
        for name in ("base_checkpoint_sha256", "base_state_sha256", "condition_stats_sha256", "corpus_sha256", "old_scaler_sha256"):
            if inner.get(name) != entry.get(name):
                raise RuntimeError("INNER_FEATURE_LINEAGE_CHANGED")
        return inner
    return entry


def checked_features(lock: dict, lock_sha: str, unit: dict, phase: str) -> tuple[dict[str, np.ndarray], dict]:
    if phase not in {"source", "inner"}:
        raise RuntimeError("UNKNOWN_FEATURE_PHASE")
    if phase == "inner":
        checked_published_barrier(lock, lock_sha)
    entry = feature_entry(lock, unit, phase)
    path = (ROOT / entry["path"]).resolve()
    allowed = (PRIVATE / "features" / taskname(unit["task"]) / f"seed{unit['seed']}").resolve()
    if not path.is_relative_to(allowed) or path.name != f"{phase}.npz" or not path.is_file():
        raise RuntimeError("MISSING_OR_UNREGISTERED_FROZEN_FEATURE_FILE")
    # Inner is generated only after the published barrier; its immutable hash is
    # in a separate manifest bound to original source/A identity, not a new lock.
    expected_hash = entry.get("sha256")
    if sha(path) != expected_hash:
        raise RuntimeError("FROZEN_FEATURE_HASH_CHANGED")
    with np.load(path, allow_pickle=False) as source:
        values = {key: source[key].copy() for key in source.files}
    validate_features(values, source=(phase == "source"))
    return values, {"path": rel(path), "sha256": expected_hash,
                    "base_checkpoint_sha256": entry["base_checkpoint_sha256"]}


def validate_features(values: dict[str, np.ndarray], *, source: bool) -> None:
    required = {"pooled", "base_queries", "condition", "target", "mask", "battery_id", "dataset",
                "source_index", "anchor_soh", "cycle_mask", "query_positions"} | ({"role"} if source else set())
    if not required.issubset(values):
        raise RuntimeError("INCOMPLETE_FROZEN_FEATURE_ARRAYS")
    n = len(values["battery_id"])
    shapes = {"pooled": (n, 128), "base_queries": (n, 128), "condition": (n, 53),
              "target": (n, 5000), "mask": (n, 5000), "cycle_mask": (n, 100),
              "dataset": (n,), "source_index": (n,), "query_positions": (128,)}
    for name, shape in shapes.items():
        if values[name].shape != shape:
            raise RuntimeError(f"FROZEN_FEATURE_SHAPE_MISMATCH:{name}")
    for name in ("pooled", "base_queries", "condition", "query_positions", "anchor_soh"):
        if not np.isfinite(values[name]).all():
            raise RuntimeError(f"NONFINITE_FROZEN_FEATURE:{name}")
    for name in ("mask", "cycle_mask"):
        if not np.isin(values[name], [0, 1]).all():
            raise RuntimeError(f"NONBINARY_FROZEN_FEATURE_MASK:{name}")
    if np.any(values["mask"][:, :100]):
        raise RuntimeError("FROZEN_TARGET_HISTORY_NOT_MASKED")
    if not np.isfinite(values["target"][values["mask"].astype(bool)]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_FROZEN_TARGET")
    positions = values["query_positions"]
    if not np.allclose(positions, np.linspace(100, 4999, 128), atol=0.001, rtol=0):
        raise RuntimeError("ORIGINAL_QUERY_POSITION_GRID_CHANGED")
    keys = list(zip(values["dataset"].astype(str), values["battery_id"].astype(str)))
    if len(set(keys)) != n or len(set(values["source_index"].tolist())) != n:
        raise RuntimeError("DUPLICATE_FROZEN_FEATURE_IDENTITY")
    if source:
        if values["role"].shape != (n,) or set(values["role"].astype(str)) != {"train", "val"}:
            raise RuntimeError("SOURCE_FEATURE_ROLE_MUST_BE_TRAIN_AND_VAL_ONLY")
    elif "role" in values and set(values["role"].astype(str)) != {"inner"}:
        raise RuntimeError("SOURCE_ROWS_PRESENT_IN_INNER_FEATURES")


class FrozenFeatureDataset(Dataset):
    def __init__(self, values: dict[str, np.ndarray], role: str):
        indices = np.flatnonzero(values["role"].astype(str) == role) if "role" in values else np.arange(len(values["battery_id"]))
        if not len(indices):
            raise RuntimeError("EMPTY_REGISTERED_FROZEN_FEATURE_SPLIT")
        self.values, self.indices = values, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        condition = np.asarray(self.values["condition"][i], dtype=np.float32)
        return {"pooled": np.asarray(self.values["pooled"][i], dtype=np.float32),
                "soh": condition[45:], "reference": condition[:45].reshape(3, 15).T.copy(),
                "base_queries": np.asarray(self.values["base_queries"][i], dtype=np.float32),
                "target": np.asarray(self.values["target"][i], dtype=np.float32),
                "target_mask": np.asarray(self.values["mask"][i], dtype=bool),
                "battery_id": str(self.values["battery_id"][i]), "dataset": str(self.values["dataset"][i]),
                "source_index": int(self.values["source_index"][i]),
                "anchor_soh": np.asarray(self.values["anchor_soh"][i], dtype=np.float32)}


def make_loader(dataset, device, *, train=False, generator=None):
    return DataLoader(dataset, batch_size=32, shuffle=train, num_workers=0,
                      pin_memory=device.type == "cuda", generator=generator if train else None)


def masked_query_loss(prediction, target, mask):
    indices = torch.as_tensor(np.rint(np.linspace(100, 4999, 128)).astype(np.int64), device=prediction.device)
    truth, supported = target[:, indices], mask[:, indices].bool()
    if not bool(supported.any()):
        raise RuntimeError("ALL_MISSING_QUERY_SUPERVISION")
    safe_error = torch.where(supported, prediction.float() - truth.float(), torch.zeros_like(prediction.float()))
    return safe_error.square().sum() / supported.sum()


def evaluate(head, loader, device, positions, *, save_to=None):
    if head is not None:
        head.eval()
    all_rows, predictions, targets, masks, ids, domains, indices, anchors = [], [], [], [], [], [], [], []
    positions = torch.as_tensor(positions, dtype=torch.float32, device=device)
    with torch.no_grad():
        for raw in loader:
            batch = original.bdev(raw, device)
            query = batch["base_queries"].float()
            if head is not None:
                query = query + head(batch["pooled"], batch["soh"], batch["reference"]).float()
            if not torch.isfinite(query).all():
                raise RuntimeError("NONFINITE_FROZEN_READOUT_INFERENCE")
            full = original.n1a.interpolate_queries(query, positions, 5000)
            prediction, target, mask = full.cpu().numpy(), raw["target"].numpy(), raw["target_mask"].numpy()
            rows, _ = original.metrics(prediction, target, mask, raw["battery_id"], raw["dataset"])
            all_rows.extend(rows)
            predictions.append(prediction)
            targets.append(target)
            masks.append(mask)
            ids.extend(raw["battery_id"])
            domains.extend(raw["dataset"])
            indices.extend(raw["source_index"].tolist())
            anchors.append(raw["anchor_soh"].numpy())
    summary = original.n32.metric_summary(all_rows)
    if not math.isfinite(summary["dataset_macro_mape_percent"]):
        raise RuntimeError("NONFINITE_PRIMARY_VALIDATION_METRIC")
    prediction = np.concatenate(predictions)
    if save_to is not None:
        save_to.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_to / "predictions_labels_masks.npz", prediction=prediction,
                            target=np.concatenate(targets), mask=np.concatenate(masks),
                            battery_id=np.asarray(ids), dataset=np.asarray(domains),
                            source_index=np.asarray(indices), anchor_soh=np.concatenate(anchors))
        original.cwrite(save_to / "metrics_by_battery.csv", all_rows)
        jwrite(save_to / "metrics.json", summary)
    return all_rows, summary, prediction


def artifact_hashes(directory, excluded=None):
    return {p.relative_to(directory).as_posix(): sha(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name not in (excluded or set()) and not p.name.endswith(".tmp")}


def checked_receipt(unit, lock_sha, phase="source"):
    path = public_run(unit) / f"{phase}_receipt.json"
    if not path.is_file():
        raise RuntimeError(f"MISSING_{phase.upper()}_RECEIPT")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha:
        raise RuntimeError("INCOMPLETE_OR_CHANGED_READOUT_RECEIPT")
    for field in ("unit_id", "arm", "task", "seed"):
        if receipt.get(field) != unit[field]:
            raise RuntimeError("READOUT_RECEIPT_UNIT_IDENTITY_MISMATCH")
    required = ({"selected.pt", "resume.pt", "attempt_ledger.json", "training_history.csv", "training_order_hashes.csv",
                 "module_gradient_norms.csv", "source_validation/predictions_labels_masks.npz", "source_validation/replay.json"}
                if phase == "source" else {"inner/predictions_labels_masks.npz", "inner/replay.json"})
    hashes = receipt.get("private_artifact_sha256", {})
    if not required.issubset(hashes):
        raise RuntimeError("MISSING_HASH_BOUND_PRIVATE_READOUT_ARTIFACT")
    for name, digest in hashes.items():
        file = private_run(unit) / name
        if not file.is_file() or sha(file) != digest:
            raise RuntimeError("PRIVATE_READOUT_ARTIFACT_CHANGED")
    if receipt.get("independent_replay", {}).get("passed") is not True:
        raise RuntimeError("READOUT_CHECKPOINT_REPLAY_NOT_PASS")
    if phase == "source" and receipt.get("conditional_gradient_path", {}).get("passed") is not True:
        raise RuntimeError("READOUT_GRADIENT_PATH_NOT_PASS")
    return receipt


def source_barrier(lock, lock_sha):
    receipts = [checked_receipt(unit, lock_sha) for unit in lock["units"]]
    if len(receipts) != 24:
        raise RuntimeError("SOURCE_BARRIER_REQUIRES_24_READOUT_SELECTIONS")
    content = {"status": "ALL_24_SOURCE_SELECTIONS_COMPLETE", "lock_sha256": lock_sha,
               "source_units_complete": 24, "inner_units_assessed": 0,
               "source_receipt_sha256": {u["unit_id"]: sha(public_run(u) / "source_receipt.json") for u in lock["units"]}}
    path = PUBLIC / "SOURCE_COMPLETION_BARRIER.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != content:
        raise RuntimeError("SOURCE_BARRIER_CONTENT_CHANGED")
    if not path.exists():
        jwrite(path, content)
    return receipts


def checked_published_barrier(lock, lock_sha):
    source_barrier(lock, lock_sha)
    marker = PUBLIC / "SOURCE_BARRIER_PUBLICATION.json"
    if not marker.is_file():
        raise RuntimeError("SOURCE_SELECTION_BARRIER_MUST_BE_PUSHED_BEFORE_INNER")
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("lock_sha256") != lock_sha or payload.get("barrier_sha256") != sha(PUBLIC / "SOURCE_COMPLETION_BARRIER.json"):
        raise RuntimeError("PUBLISHED_SOURCE_BARRIER_IDENTITY_CHANGED")
    commit = payload.get("published_commit", "")
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise RuntimeError("PUBLISHED_SOURCE_BARRIER_COMMIT_REQUIRED")
    return payload


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, lock_sha):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("lock_sha256") != lock_sha or original.thash(payload["head"]) != payload.get("head_state_sha256"):
        raise RuntimeError("HEAD_CHECKPOINT_IDENTITY_CHANGED")
    if "model" in payload or any(name.startswith("base.") for name in payload["head"]):
        raise RuntimeError("BACKBONE_STATE_MUST_NOT_ENTER_HEAD_CHECKPOINT")
    return payload


def capture_rng(generator, device):
    return {"loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def restore_rng(payload, generator, device):
    generator.set_state(payload["loader_rng"])
    torch.set_rng_state(payload["torch_rng"])
    np.random.set_state(payload["numpy_rng"])
    random.setstate(payload["python_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(payload["cuda_rng"])


def public_summary(summary, rows):
    return {"overall": summary, "by_domain": {d: original.n32.metric_summary([r for r in rows if r["dataset"] == d])
                                              for d in sorted({r["dataset"] for r in rows})},
            "tau_definition": "record offset; array index99+tau; not verified physical cycles"}


def ensure_baseline(unit, lock_sha, phase, loader, device, positions, feature):
    """Persist one zero-fit A baseline per task/seed, never one per head."""
    baseline = {**unit, "arm": "A", "unit_id": "A__" + taskname(unit["task"]) + f"__seed{unit['seed']}"}
    kind = "source" if phase == "source_validation" else "inner"
    destination = public_run(baseline) / f"{kind}_receipt.json"
    if destination.exists():
        prior = json.loads(destination.read_text(encoding="utf-8"))
        if prior.get("status") != "COMPLETE" or prior.get("lock_sha256") != lock_sha or prior.get("feature_cache") != feature:
            raise RuntimeError("FROZEN_A_BASELINE_IDENTITY_CHANGED")
        for name, digest in prior["private_artifact_sha256"].items():
            if sha(private_run(baseline) / name) != digest:
                raise RuntimeError("FROZEN_A_BASELINE_PREDICTION_CHANGED")
        return prior
    directory = private_run(baseline) / phase
    rows, summary, _ = evaluate(None, loader, device, positions, save_to=directory)
    content = {"status": "COMPLETE", "unit_id": baseline["unit_id"], "arm": "A", "task": unit["task"],
               "seed": int(unit["seed"]), "lock_sha256": lock_sha, "scope": "REUSED_FROZEN_A_ZERO_NEW_TRAINING",
               "feature_cache": feature, "new_optimizer_updates": 0, "new_formal_training_units": 0,
               phase: public_summary(summary, rows),
               "private_artifact_sha256": {phase + "/" + k: v for k, v in artifact_hashes(directory).items()}}
    jwrite(destination, content)
    return content


def replay(unit, selected, lock_sha, loader, device, positions, baseline, metrics, destination):
    restored = build_head(unit["arm"], int(unit["seed"]), positions, device=device)
    saved = load_checkpoint(selected, lock_sha)
    restored.load_state_dict(saved["head"], strict=True)
    _, other_metrics, prediction = evaluate(restored, loader, device, positions)
    difference = float(np.max(np.abs(prediction - baseline)))
    metric_delta = abs(metrics["dataset_macro_mape_percent"] - other_metrics["dataset_macro_mape_percent"])
    result = {"passed": difference <= 1e-6 and metric_delta <= 1e-7,
              "prediction_max_absolute_difference_encoded": difference,
              "primary_metric_absolute_difference_pp": metric_delta,
              "selected_checkpoint_sha256": sha(selected), "head_state_sha256": saved["head_state_sha256"],
              "scope": "new_head_construction_checkpoint_reload_no_backbone_execution"}
    jwrite(destination, result)
    if not result["passed"]:
        raise RuntimeError("HEAD_CHECKPOINT_REPLAY_FAILED")
    del restored
    return result


def train_unit(unit, lock, lock_sha, device):
    receipt_path = public_run(unit) / "source_receipt.json"
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous.get("status") == "COMPLETE":
            return checked_receipt(unit, lock_sha)
        raise RuntimeError("FAILED_OR_INTERRUPTED_FORMAL_FIT_NO_AUTOMATIC_RETRY")
    if (PUBLIC / "SOURCE_COMPLETION_BARRIER.json").exists():
        raise RuntimeError("NO_TRAINING_AFTER_SOURCE_COMPLETION_BARRIER")
    values, feature = checked_features(lock, lock_sha, unit, "source")
    train_set, val_set = FrozenFeatureDataset(values, "train"), FrozenFeatureDataset(values, "val")
    positions = values["query_positions"]
    head = build_head(unit["arm"], int(unit["seed"]), positions, device=device)
    initial = {"head_state_sha256": original.thash(head.state_dict()), "trainable_params": sum(p.numel() for p in head.parameters() if p.requires_grad)}
    expected = lock["model_initialization"][unit["arm"]][str(unit["seed"])]
    if initial != expected:
        raise RuntimeError("HEAD_STRUCTURE_OR_INITIALIZATION_CHANGED")
    generator = torch.Generator().manual_seed(int(unit["seed"]))
    torch.manual_seed(int(unit["seed"])); np.random.seed(int(unit["seed"])); random.seed(int(unit["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(unit["seed"]))
    train_loader = make_loader(train_set, device, train=True, generator=generator)
    val_loader = make_loader(val_set, device)
    ensure_baseline(unit, lock_sha, "source_validation", val_loader, device, positions, feature)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    directory = private_run(unit)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise RuntimeError("UNREGISTERED_EXISTING_HEAD_TRAINING_ARTIFACTS")
    selected_path, resume_path = directory / "selected.pt", directory / "resume.pt"
    history, orders, gradients = [], [], []
    active, nonzero = set(), set()
    best, best_epoch, stale, updates, attempts, skips = math.inf, 0, 0, 0, 0, 0
    ledger_path = directory / "attempt_ledger.json"
    attempt = {"attempt": 1, "status": "RUNNING", "optimizer_step_attempts": 0,
               "successful_optimizer_updates": 0, "amp_skipped_steps": 0,
               "committed_updates_at_start": 0, "committed_updates_at_end": 0,
               "committed_step_attempts_at_start": 0, "committed_step_attempts_at_end": 0}
    ledger = {"lock_sha256": lock_sha, "attempts": [attempt], "automatic_resume_or_retry": False}
    jwrite(ledger_path, ledger)
    receipt = {"status": "RUNNING", "unit_id": unit["unit_id"], "arm": unit["arm"], "task": unit["task"],
               "seed": int(unit["seed"]), "lock_sha256": lock_sha, "scope": SCOPE,
               "feature_cache": feature, "base_checkpoint_sha256": feature["base_checkpoint_sha256"],
               "trainable_params": initial["trainable_params"], "initial_head_state_sha256": initial["head_state_sha256"],
               "training_contract": TRAINING_CONTRACT, "train_count": len(train_set), "val_count": len(val_set),
               "inner_assessment_count": 0, "backbone_optimizer_updates": 0, "backbone_forward_during_training": 0}
    jwrite(receipt_path, receipt)
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(1, 41):
            if stale >= 10:
                break
            head.train()
            losses, order = [], []
            epoch_started = time.time()
            for raw in train_loader:
                batch = original.bdev(raw, device)
                order.extend(raw["source_index"].tolist())
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    correction = head(batch["pooled"], batch["soh"], batch["reference"])
                prediction = batch["base_queries"].float() + correction.float()
                loss = masked_query_loss(prediction, batch["target"], batch["target_mask"])
                if not torch.isfinite(loss):
                    raise RuntimeError("NONFINITE_HEAD_TRAINING_LOSS")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # First-step upstream zeros are expected. Every named parameter
                # must nevertheless obtain a finite nonzero gradient eventually.
                for name, parameter in head.named_parameters():
                    if parameter.grad is None:
                        continue
                    active.add(name)
                    norm = float(parameter.grad.detach().float().square().sum())
                    if not math.isfinite(norm):
                        raise RuntimeError("NONFINITE_HEAD_GRADIENT")
                    if norm > 0:
                        nonzero.add(name)
                    if epoch == 1:
                        gradients.append({"epoch": epoch, "batch": len(losses), "module": name, "gradient_l2": math.sqrt(norm)})
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                skipped = scaler.get_scale() < old_scale
                attempts += 1; attempt["optimizer_step_attempts"] += 1
                if skipped:
                    skips += 1; attempt["amp_skipped_steps"] += 1
                else:
                    updates += 1; attempt["successful_optimizer_updates"] += 1
                jwrite(ledger_path, ledger)
                losses.append(float(loss.detach()))
            orders.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(),
                           "sample_count": len(order)})
            _, validation, _ = evaluate(head, val_loader, device, positions)
            value = validation["dataset_macro_mape_percent"]
            history.append({"epoch": epoch, "prediction_loss": float(np.mean(losses)), "regularizer_loss": 0.0,
                            "source_val_mape_percent": value, "epoch_seconds": time.time() - epoch_started})
            improved = value < best
            if improved:
                best, best_epoch, stale = value, epoch, 0
            else:
                stale += 1
            state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            payload = {"unit_id": unit["unit_id"], "arm": unit["arm"], "seed": unit["seed"], "task": unit["task"],
                       "lock_sha256": lock_sha, "feature_cache": feature, "base_checkpoint_sha256": feature["base_checkpoint_sha256"],
                       "head": state, "head_state_sha256": original.thash(state), "optimizer": optimizer.state_dict(),
                       "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                       "stale": stale, "history": history, "orders": orders, "gradients": gradients,
                       "active": sorted(active), "nonzero": sorted(nonzero), "optimizer_updates": updates,
                       "optimizer_step_attempts": attempts, "amp_skipped_steps": skips,
                       "wall_seconds": time.time() - started, "training_contract": TRAINING_CONTRACT,
                       **capture_rng(generator, device)}
            if improved:
                save_checkpoint(selected_path, payload)
            save_checkpoint(resume_path, payload)
            attempt["committed_updates_at_end"] = updates; attempt["committed_step_attempts_at_end"] = attempts
            jwrite(ledger_path, ledger)
            original.cwrite(directory / "training_history.csv", history)
            original.cwrite(directory / "training_order_hashes.csv", orders)
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"unit_id": unit["unit_id"], "epoch": epoch, "source_val_mape_percent": value}), flush=True)
        selected = load_checkpoint(selected_path, lock_sha)
        head.load_state_dict(selected["head"], strict=True)
        rows, summary, prediction = evaluate(head, val_loader, device, positions, save_to=directory / "source_validation")
        result = replay(unit, selected_path, lock_sha, val_loader, device, positions, prediction, summary, directory / "source_validation/replay.json")
        original.cwrite(directory / "module_gradient_norms.csv", gradients)
        required = {name for name, p in head.named_parameters() if p.requires_grad}
        gradient_path = {"passed": required.issubset(nonzero), "required": sorted(required), "nonzero": sorted(nonzero),
                         "first_step_upstream_zero_gradients_expected": True}
        if not gradient_path["passed"]:
            raise RuntimeError("DECLARED_HEAD_PARAMETER_GRADIENT_NEVER_NONZERO")
        attempt["status"] = "COMPLETE"; jwrite(ledger_path, ledger)
        receipt.update(status="COMPLETE", epochs_ran=len(history), best_epoch=best_epoch,
                       optimizer_updates=updates, optimizer_step_attempts_total=attempts,
                       effective_optimizer_step_attempts=attempts, successful_optimizer_updates_total=updates,
                       amp_skipped_steps_total=skips, amp_skipped_steps_effective=skips,
                       discarded_or_replayed_step_attempts=0, attempt_count=1,
                       conditional_gradient_path=gradient_path, independent_replay=result,
                       source_validation=public_summary(summary, rows), selected_state_hash=selected["head_state_sha256"],
                       active_params=sum(p.numel() for name, p in head.named_parameters() if name in active),
                       nonzero_gradient_params=sum(p.numel() for name, p in head.named_parameters() if name in nonzero),
                       wall_seconds=time.time() - started,
                       peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                       private_artifact_sha256=artifact_hashes(directory))
        jwrite(receipt_path, receipt)
        return receipt
    except Exception as error:
        attempt["status"] = "FAILED"; attempt["error_type"] = type(error).__name__; jwrite(ledger_path, ledger)
        receipt.update(status="FAILED", error_type=type(error).__name__, epochs_ran=len(history), optimizer_updates=updates,
                       optimizer_step_attempts_total=attempts, effective_optimizer_step_attempts=attempts,
                       amp_skipped_steps_total=skips, amp_skipped_steps_effective=skips,
                       successful_optimizer_updates_total=updates, discarded_or_replayed_step_attempts=0, attempt_count=1)
        jwrite(directory / "failure.json", {"error": repr(error)})
        jwrite(receipt_path, receipt)
        raise
    finally:
        del head, values, train_set, val_set, train_loader, val_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate_inner(unit, lock, lock_sha, device):
    checked_published_barrier(lock, lock_sha)
    source = checked_receipt(unit, lock_sha)
    receipt_path = public_run(unit) / "inner_receipt.json"
    if receipt_path.exists():
        return checked_receipt(unit, lock_sha, "inner")
    values, feature = checked_features(lock, lock_sha, unit, "inner")
    if feature["base_checkpoint_sha256"] != source["base_checkpoint_sha256"]:
        raise RuntimeError("INNER_BACKBONE_A_IDENTITY_CHANGED")
    positions = values["query_positions"]
    loader = make_loader(FrozenFeatureDataset(values, "inner"), device)
    ensure_baseline(unit, lock_sha, "inner", loader, device, positions, feature)
    head = build_head(unit["arm"], int(unit["seed"]), positions, device=device)
    selected_path = private_run(unit) / "selected.pt"
    checkpoint = load_checkpoint(selected_path, lock_sha)
    head.load_state_dict(checkpoint["head"], strict=True)
    receipt = {"status": "RUNNING", "unit_id": unit["unit_id"], "arm": unit["arm"], "task": unit["task"],
               "seed": int(unit["seed"]), "lock_sha256": lock_sha, "scope": SCOPE,
               "source_receipt_sha256": sha(public_run(unit) / "source_receipt.json"),
               "feature_cache": feature, "base_checkpoint_sha256": source["base_checkpoint_sha256"],
               "inner_assessment_count": 1}
    jwrite(receipt_path, receipt)
    directory = private_run(unit)
    try:
        rows, summary, prediction = evaluate(head, loader, device, positions, save_to=directory / "inner")
        replay_result = replay(unit, selected_path, lock_sha, loader, device, positions, prediction, summary, directory / "inner/replay.json")
        receipt.update(status="COMPLETE", inner=public_summary(summary, rows), independent_replay=replay_result,
                       private_artifact_sha256=artifact_hashes(directory / "inner"))
        receipt["private_artifact_sha256"] = {"inner/" + key: value for key, value in receipt["private_artifact_sha256"].items()}
        jwrite(receipt_path, receipt)
        return receipt
    finally:
        del head, values, loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "barrier"))
    parser.add_argument("--unit"); parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    lock, lock_sha = verify_lock()
    if args.action == "barrier":
        source_barrier(lock, lock_sha); return
    units = lock["units"] if args.all else [u for u in lock["units"] if u["unit_id"] == args.unit]
    if not units or (args.all and args.unit):
        parser.error("specify exactly --unit or --all")
    device = torch.device(args.device)
    for unit in units:
        (train_unit if args.action == "train" else evaluate_inner)(unit, lock, lock_sha, device)


if __name__ == "__main__":
    main()
