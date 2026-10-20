"""Registered C-v1 source-only capacity baselines; never open RAW or inner.

This is a new MAE-selection experiment on a supplied-record capacity proxy.
It does not reproduce old HCLD MAPE selection or certify laboratory SOH/EOL.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
LOCK = ROOT / "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
PUBLIC = ROOT / "results/autonomous_research_20261020/baselines"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/baselines"
DEFAULT_DATA_ROOT = ROOT.parent / "_hcld_observation_dynamics_worktree/dataset/hcld_causal_v1"
SCOPE = "SUPPLIED_RECORD_CAPACITY_C_V1_SOURCE_ONLY"
LOCK_STATUS = "FROZEN_READY_SOURCE_ONLY_CAPACITY_BASELINES"
ARMS = ("BS_MLP", "SOH_TCN", "SOH_TRANSFORMER", "FITS_CORE")
SEEDS = (42, 3407)
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
RIDGE_ALPHAS = (1e-4, 1e-2, 1., 100., 1e4)
FUNCTIONAL_ARMS = ("ANCHOR_HOLD", "ANCHORED_OLS")
ALLOWED_ARRAYS = ("S", "soh_encoded", "z100", "target", "mask", "ids", "domains")
TRAINING_CONTRACT = {
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "batch_size": 32, "max_epochs": 40, "patience": 10,
    "gradient_clip_norm": 1., "loss": "masked_query_MSE_encoded",
    "query_count": 128, "query_label_indices": "numpy_float64_linspace_rint_nearest_even",
    "query_inference_positions": "torch_float32_linspace_100_4999_128",
    "selection": "source_val_full_trajectory_equal_domain_equal_battery_MAE_strict_improvement",
    "score_support": "original_mask_and_real_target_gt_0.01_history_excluded",
    "dtype": "float32_complex64_FITS", "amp": False,
    "device": "cpu", "torch_threads": 1, "numpy_blas_threads": 1,
    "shuffle": "source_train_torch_randperm_generator_formal_seed",
    "num_workers": 0, "scalers": "reuse_hash_verified_C_v1_no_refit",
    "automatic_fit_retries": 0, "inner_evaluations": 0, "outer_evaluations": 0,
}
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150),
           "100_200": (100, 200), "100_300": (100, 300),
           "100_500": (100, 500), "500_5000": (500, 5000)}
TAUS = (50, 100, 200, 400)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def state_sha(state):
    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        data = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(data.dtype).encode())
        digest.update(str(tuple(data.shape)).encode())
        digest.update(data.numpy().tobytes())
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def jwrite(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(clean(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def save_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def query_positions():
    return torch.linspace(100., 4999., 128, dtype=torch.float32)


def query_indices():
    return np.rint(np.linspace(100, 4999, 128, dtype=np.float64)).astype(np.int64)


def unit_id(arm, task, seed):
    return f"{task}__{arm}__seed{int(seed)}"


def ridge_id(task, alpha):
    return f"{task}__RIDGE__alpha{format(float(alpha), '.6g').replace('.', 'p').replace('-', 'm')}"


def formal_units():
    return [dict(unit_id=unit_id(arm, task, seed), arm=arm, task=task, seed=seed)
            for task in TASKS for seed in SEEDS for arm in ARMS]


def ridge_units():
    return [dict(unit_id=ridge_id(task, alpha), task=task, alpha=alpha)
            for task in TASKS for alpha in RIDGE_ALPHAS]


def task_entry(lock, name):
    found = [entry for entry in lock["tasks"] if entry["name"] == name]
    if len(found) != 1 or name not in TASKS:
        raise RuntimeError("UNREGISTERED_SOURCE_TASK")
    return found[0]


def verify_lock(path=LOCK):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError("MISSING_FROZEN_CAPACITY_BASELINES_LOCK")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("status") != LOCK_STATUS or lock.get("scope") != SCOPE:
        raise RuntimeError("WRONG_OR_UNFROZEN_CAPACITY_CONTRACT")
    if lock.get("source_root_alias") != "HCLD_C_V1":
        raise RuntimeError("SOURCE_ROOT_ALIAS_CHANGED")
    if lock.get("arms") != list(ARMS) or lock.get("seeds") != list(SEEDS):
        raise RuntimeError("NEURAL_ARMS_OR_SEEDS_CHANGED")
    if lock.get("ridge_alphas") != list(RIDGE_ALPHAS):
        raise RuntimeError("RIDGE_SEARCH_BUDGET_CHANGED")
    if lock.get("training_contract") != TRAINING_CONTRACT:
        raise RuntimeError("TRAINING_CONTRACT_CHANGED")
    if set(entry.get("name") for entry in lock.get("tasks", [])) != set(TASKS) or len(lock["tasks"]) != 4:
        raise RuntimeError("SOURCE_TASKS_CHANGED")
    expected = {(u["arm"], u["task"], u["seed"], u["unit_id"]) for u in formal_units()}
    actual = {(u["arm"], u["task"], u["seed"], u["unit_id"]) for u in lock.get("units", [])}
    if len(lock.get("units", [])) != 32 or actual != expected:
        raise RuntimeError("FORMAL_NEURAL_MATRIX_MUST_BE_32")
    if "ridge_units" in lock and lock["ridge_units"] != ridge_units():
        raise RuntimeError("RIDGE_MATRIX_MUST_BE_FIXED_20")
    if lock.get("debug_optimizer_updates") != 0 or lock.get("synthetic_optimizer_updates") != 0:
        raise RuntimeError("THIS_RUN_REQUIRES_ZERO_DEBUG_AND_SYNTHETIC_OPTIMIZER_UPDATES")
    if lock.get("query_positions") != query_positions().tolist():
        raise RuntimeError("QUERY_INFERENCE_GRID_CHANGED")
    code = lock.get("source_code_sha256", {})
    if "scripts/run_autonomous_capacity_baselines.py" not in code:
        raise RuntimeError("RUNNER_NOT_BOUND_TO_LOCK")
    for filename, expected_sha in code.items():
        target = (ROOT / filename).resolve()
        if not target.is_relative_to(ROOT.resolve()) or not target.is_file() or sha(target) != expected_sha:
            raise RuntimeError(f"FROZEN_SOURCE_CHANGED:{filename}")
    if not lock.get("acceptance"):
        raise RuntimeError("MISSING_ENGINEERING_ACCEPTANCE")
    for name, entry in lock["acceptance"].items():
        target = ROOT / entry["path"]
        if not target.is_file() or sha(target) != entry["sha256"]:
            raise RuntimeError(f"ENGINEERING_ACCEPTANCE_CHANGED:{name}")
        report = json.loads(target.read_text(encoding="utf-8"))
        if not report.get("passed", report.get("acceptance_pass", report.get("status") == "PASS")):
            raise RuntimeError(f"ENGINEERING_ACCEPTANCE_NOT_PASS:{name}")
    return lock, sha(path)


def source_path(data_root, task, role, entry):
    if role not in ("train", "val") or task not in TASKS:
        raise RuntimeError("SOURCE_TRAIN_VAL_ONLY")
    root = Path(data_root).resolve()
    path = (root / entry[role]["path"]).resolve()
    allowed = (root / task / f"{role}.npz").resolve()
    if path != allowed or not path.is_relative_to(root):
        raise RuntimeError("SOURCE_ROLE_PATH_ESCAPE_OR_INNER_REFUSED")
    return path


def validate_source(values, expected_count=None):
    if set(values) != set(ALLOWED_ARRAYS):
        raise RuntimeError("ONLY_EXPLICIT_SOH_SOURCE_ARRAYS_ALLOWED")
    n = len(values["S"])
    if not n or (expected_count is not None and n != int(expected_count)):
        raise RuntimeError("SOURCE_COHORT_COUNT_CHANGED")
    shapes = {"S": (n, 100), "soh_encoded": (n, 100), "z100": (n,),
              "target": (n, 5000), "mask": (n, 5000), "ids": (n,), "domains": (n,)}
    for key, shape in shapes.items():
        if values[key].shape != shape:
            raise RuntimeError(f"SOURCE_ARRAY_SHAPE_CHANGED:{key}")
    for key in ("S", "soh_encoded", "z100", "target"):
        if values[key].dtype != np.float32:
            raise RuntimeError(f"SOURCE_FP32_REQUIRED:{key}")
    if values["mask"].dtype != bool:
        raise RuntimeError("SOURCE_BOOLEAN_TARGET_MASK_REQUIRED")
    for key in ("S", "soh_encoded", "z100"):
        if not np.isfinite(values[key]).all():
            raise RuntimeError(f"NONFINITE_SOURCE_HISTORY:{key}")
    if not np.isfinite(values["target"][values["mask"]]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_SOURCE_TARGET")
    if not np.array_equal(values["soh_encoded"][:, -1], values["z100"]):
        raise RuntimeError("SOURCE_ANCHOR_NOT_SAME_BATTERY_HISTORY99")
    if len(set(values["ids"].astype(str).tolist())) != n:
        raise RuntimeError("DUPLICATE_SOURCE_BATTERY")


def load_source(lock, task, role, data_root=DEFAULT_DATA_ROOT):
    entry = task_entry(lock, task)
    path = source_path(data_root, task, role, entry)
    if not path.is_file() or sha(path) != entry[role]["sha256"]:
        raise RuntimeError("SOURCE_CONTENT_HASH_CHANGED")
    with np.load(path, allow_pickle=False) as archive:
        # Explicit names are essential: never iterate archive.files to decode RAW.
        values = {key: archive[key].copy() for key in ALLOWED_ARRAYS}
    validate_source(values, entry[role]["count"])
    return values


def load_task(lock, task, data_root=DEFAULT_DATA_ROOT):
    train = load_source(lock, task, "train", data_root)
    val = load_source(lock, task, "val", data_root)
    if set(train["ids"].astype(str)).intersection(val["ids"].astype(str)):
        raise RuntimeError("SOURCE_TRAIN_VALIDATION_ID_OVERLAP")
    return train, val


def load_soh_std(lock, task, data_root=DEFAULT_DATA_ROOT):
    entry = task_entry(lock, task)["scaler"]
    root = Path(data_root).resolve()
    path = (root / entry["path"]).resolve()
    if path != (root / task / "scaler.json").resolve() or not path.is_relative_to(root):
        raise RuntimeError("SCALER_PATH_ESCAPE")
    if not path.is_file() or sha(path) != entry["sha256"]:
        raise RuntimeError("C_V1_SCALER_HASH_CHANGED")
    scaler = json.loads(path.read_text(encoding="utf-8"))
    value = float(scaler["soh_std"])
    if not math.isfinite(value) or value <= 0 or scaler.get("fit_role") != "train":
        raise RuntimeError("INVALID_SOURCE_ONLY_SOH_SCALER")
    return value


def build_model(arm, seed, soh_std):
    from src.models.autonomous_capacity_baselines.model import build_model as construct
    return construct(arm, seed, query_positions(), soh_std).cpu()


def dense_from_queries(queries, history):
    q = np.asarray(queries, dtype=np.float32)
    if q.shape != (len(history), 128) or not np.isfinite(q).all():
        raise RuntimeError("NONFINITE_OR_INVALID_QUERY_PREDICTION")
    grid = query_positions().numpy()
    at = np.arange(100, 5000, dtype=np.float32)
    right = np.searchsorted(grid, at).clip(1, 127)
    left = right - 1
    weight = (at - grid[left]) / (grid[right] - grid[left])
    future = q[:, left] + weight[None] * (q[:, right] - q[:, left])
    return np.concatenate((np.asarray(history, dtype=np.float32), future), axis=1)


def score_predictions(prediction, values):
    """Per-cell first; then equal cells within domain and equal domains."""
    target = values["target"]
    real_target = target.astype(np.float64) * .2 + .8
    valid = values["mask"].copy() & (real_target > .01)
    valid[:, :100] = False
    if prediction.shape != target.shape or not np.isfinite(prediction[valid]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_SOURCE_PREDICTION")
    error = (prediction.astype(np.float64) - target.astype(np.float64)) * .2
    rows = []
    intervals = dict(WINDOWS)
    intervals.update({f"tau{tau}": (99 + tau, 100 + tau) for tau in TAUS})
    for i in range(len(target)):
        full = valid[i]
        full_bias = float(error[i, full].mean()) if full.any() else math.nan
        for label, (start, stop) in intervals.items():
            support = full[start:stop]
            count = int(support.sum())
            row = {"battery_id": str(values["ids"][i]), "domain": str(values["domains"][i]),
                   "horizon": label, "support": count}
            if count:
                e = error[i, start:stop][support]
                y = real_target[i, start:stop][support]
                p = prediction[i, start:stop][support].astype(np.float64) * .2 + .8
                residual = e - full_bias
                row.update(mape=float((abs(e) / abs(y)).mean() * 100), mae=float(abs(e).mean()),
                           rmse=float(np.sqrt(np.square(e).mean())), bias=float(e.mean()),
                           mse=float(np.square(e).mean()), level_mse=full_bias ** 2,
                           residual_mse=float(np.square(residual).mean()),
                           cross_term=float(2 * full_bias * residual.mean()),
                           negative_prediction_fraction=float((p < 0).mean()))
            rows.append(row)
    metrics = ("mape", "mae", "rmse", "bias", "mse", "level_mse", "residual_mse",
               "cross_term", "negative_prediction_fraction")
    summaries = {}
    for label in intervals:
        present = [r for r in rows if r["horizon"] == label and r["support"]]
        by_domain = {}
        for domain in sorted(set(r["domain"] for r in present)):
            group = [r for r in present if r["domain"] == domain]
            by_domain[domain] = dict(batteries=len(group), points=sum(r["support"] for r in group),
                                     **{m: float(np.mean([r[m] for r in group])) for m in metrics})
        summaries[label] = dict(batteries=len(present), unsupported_batteries=len(target) - len(present),
                                points=sum(r["support"] for r in present), domains=len(by_domain),
                                by_domain=by_domain,
                                **{m: float(np.mean([v[m] for v in by_domain.values()]))
                                   if by_domain else None for m in metrics})
    return summaries, rows, valid


def evaluate_model(model, values):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values["S"]), 32):
            s = torch.from_numpy(values["S"][start:start + 32])
            anchor = torch.from_numpy(values["z100"][start:start + 32])
            outputs.append(model(s, anchor).detach().cpu().float().numpy())
    queries = np.concatenate(outputs)
    prediction = dense_from_queries(queries, values["soh_encoded"])
    summary, rows, valid = score_predictions(prediction, values)
    return dict(queries=queries, prediction=prediction, summary=summary, rows=rows, valid=valid)


def save_evaluation(directory, name, values, evaluation):
    save_npz(directory / f"{name}_predictions_labels_masks.npz",
             queries=evaluation["queries"], prediction=evaluation["prediction"],
             target=values["target"], mask=evaluation["valid"],
             original_target_mask=values["mask"], ids=values["ids"], domains=values["domains"],
             anchor_encoded=values["z100"], query_positions=query_positions().numpy())
    jwrite(directory / f"{name}_metrics.json", dict(summary=evaluation["summary"], cells=evaluation["rows"]))


def artifact_manifest(directory):
    return {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()
            and p.suffix in (".pt", ".npz", ".json") and not p.name.endswith(".tmp")}


def public_directory(identifier):
    if any(c in identifier for c in ("/", "\\", ":")):
        raise RuntimeError("INVALID_REGISTERED_UNIT_IDENTIFIER")
    return PUBLIC / identifier


def checked_receipt(identifier, lock_sha):
    path = public_directory(identifier) / "source_receipt.json"
    if not path.is_file():
        raise RuntimeError("MISSING_COMPLETE_SOURCE_RECEIPT")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha:
        raise RuntimeError("FAILED_INTERRUPTED_OR_STALE_UNIT_NO_AUTOMATIC_RETRY")
    directory = PRIVATE / identifier
    for name, expected in receipt.get("private_artifact_sha256", {}).items():
        if Path(name).name != name or not (directory / name).is_file() or sha(directory / name) != expected:
            raise RuntimeError("PRIVATE_REPLAY_ARTIFACT_CHANGED")
    if not receipt.get("private_artifact_sha256"):
        raise RuntimeError("MISSING_REPRODUCIBLE_PRIVATE_ARTIFACTS")
    return receipt


def _begin(identifier, lock_sha, details):
    directory, public = PRIVATE / identifier, public_directory(identifier)
    if (public / "source_receipt.json").exists():
        return directory, public, checked_receipt(identifier, lock_sha)
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError("EXISTING_UNCOMPLETED_ATTEMPT_NO_AUTOMATIC_RETRY")
    directory.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    jwrite(public / "source_receipt.json", dict(status="RUNNING", scope=SCOPE,
           lock_sha256=lock_sha, unit_id=identifier, **details))
    return directory, public, None


def _failure(public, lock_sha, identifier, error, attempt):
    # Error messages can contain paths or identifiers: retain only exception type remotely.
    previous = json.loads((public / "source_receipt.json").read_text(encoding="utf-8"))
    jwrite(public / "source_receipt.json", dict(status="FAILED", scope=SCOPE, unit_id=identifier,
           lock_sha256=lock_sha, error_type=type(error).__name__, attempt=attempt,
           **{key: previous[key] for key in ("kind", "task", "arm", "seed", "alpha") if key in previous},
           automatic_retry=False, inner_evaluations=0, outer_evaluations=0))


def rng_state(generator):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), shuffle_generator=generator.get_state())


def train_unit(unit, lock, lock_sha, data_root=DEFAULT_DATA_ROOT):
    if unit not in lock["units"]:
        raise RuntimeError("UNREGISTERED_NEURAL_TRAINING_UNIT")
    identifier, task, arm, seed = unit["unit_id"], unit["task"], unit["arm"], int(unit["seed"])
    if (public_directory(identifier) / "source_receipt.json").exists():
        return checked_receipt(identifier, lock_sha)
    # Fail preflight before starting an attempt; no private-source paths enter receipts.
    train, val = load_task(lock, task, data_root)
    soh_std = load_soh_std(lock, task, data_root)
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(arm, seed, soh_std)
    initial = state_sha(model)
    expected = lock["model_initialization"][task][arm][str(seed)]
    if isinstance(expected, dict):
        expected = expected.get("state_sha256", expected.get("sha256"))
    if initial != expected:
        raise RuntimeError("REGISTERED_MODEL_INITIALIZATION_CHANGED")
    directory, public, prior = _begin(identifier, lock_sha, dict(kind="NEURAL", arm=arm, task=task, seed=seed))
    if prior:
        return prior
    attempt = dict(formal_fit_attempts=1, optimizer_updates=0, optimizer_step_attempts=0,
                   skipped_empty_batches=0, completed_epochs=0, debug_optimizer_updates=0,
                   synthetic_optimizer_updates=0, automatic_retries=0)
    started = time.monotonic()
    history, best_score, best_epoch = [], math.inf, None
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(seed)
        indices = query_indices()
        qtarget = torch.from_numpy(np.where(train["mask"][:, indices], train["target"][:, indices], 0.).astype(np.float32))
        qvalid = torch.from_numpy(train["mask"][:, indices].copy())
        tensor_s, tensor_anchor = torch.from_numpy(train["S"]), torch.from_numpy(train["z100"])
        for epoch in range(1, 41):
            model.train()
            order = torch.randperm(len(tensor_s), generator=generator)
            total_sse, total_labels = 0., 0
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]
                valid = qvalid[batch]
                count = int(valid.sum())
                if not count:
                    attempt["skipped_empty_batches"] += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                prediction = model(tensor_s[batch], tensor_anchor[batch])
                if prediction.shape != valid.shape or not torch.isfinite(prediction[valid]).all():
                    raise RuntimeError("NONFINITE_TRAIN_QUERY")
                difference = torch.where(valid, prediction - qtarget[batch], torch.zeros_like(prediction))
                sse = difference.square().sum()
                loss = sse / count
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                attempt["optimizer_step_attempts"] += 1
                jwrite(directory / "attempt.json", attempt)
                optimizer.step()
                attempt["optimizer_updates"] += 1
                total_sse += float(sse.detach())
                total_labels += count
                jwrite(directory / "attempt.json", attempt)
            if not total_labels:
                raise RuntimeError("NO_SOURCE_TRAIN_QUERY_LABELS")
            assessed = evaluate_model(model, val)
            score = assessed["summary"]["full"]["mae"]
            if score is None or not math.isfinite(score):
                raise RuntimeError("NO_FINITE_SOURCE_VALIDATION_MAE")
            row = dict(epoch=epoch, train_query_mse_encoded=total_sse / total_labels,
                       train_query_labels=total_labels, optimizer_updates=attempt["optimizer_updates"],
                       shuffle_order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                       source_validation=assessed["summary"], seconds=time.monotonic() - started)
            history.append(row)
            attempt["completed_epochs"] = epoch
            checkpoint = dict(lock_sha256=lock_sha, unit=unit, epoch=epoch, model_state=model.state_dict(),
                              model_state_sha256=state_sha(model), optimizer_state=optimizer.state_dict(),
                              rng=rng_state(generator), initial_state_sha256=initial,
                              selected_source_validation_mae=score, attempt=dict(attempt),
                              source_train_sha256=task_entry(lock, task)["train"]["sha256"],
                              source_val_sha256=task_entry(lock, task)["val"]["sha256"],
                              scaler_sha256=task_entry(lock, task)["scaler"]["sha256"])
            save_torch(directory / "last.pt", checkpoint)
            if score < best_score:
                best_score, best_epoch = score, epoch
                save_torch(directory / "selected.pt", checkpoint)
                save_evaluation(directory, "selected_source_val", val, assessed)
            jwrite(directory / "history.json", history)
            jwrite(directory / "attempt.json", attempt)
            print(json.dumps(clean(dict(unit=identifier, epoch=epoch, selected_epoch=best_epoch,
                             source_val_mae=score, optimizer_updates=attempt["optimizer_updates"])), allow_nan=False), flush=True)
            if epoch - best_epoch >= 10:
                break
        selected = torch.load(directory / "selected.pt", map_location="cpu", weights_only=False)
        if selected["lock_sha256"] != lock_sha or state_sha(selected["model_state"]) != selected["model_state_sha256"]:
            raise RuntimeError("SELECTED_CHECKPOINT_IDENTITY_CHANGED")
        fresh = build_model(arm, seed, soh_std)
        fresh.load_state_dict(selected["model_state"], strict=True)
        independent = evaluate_model(fresh, val)
        with np.load(directory / "selected_source_val_predictions_labels_masks.npz", allow_pickle=False) as saved:
            delta = float(np.max(abs(independent["queries"] - saved["queries"])))
            if delta != 0. or not np.array_equal(independent["valid"], saved["mask"]):
                raise RuntimeError("CHECKPOINT_INDEPENDENT_REPLAY_MISMATCH")
        save_evaluation(directory, "selected_source_train", train, evaluate_model(fresh, train))
        jwrite(directory / "replay.json", dict(status="PASS", max_query_absolute_difference=delta,
               source_validation=independent["summary"], checkpoint_state_sha256=selected["model_state_sha256"]))
        receipt = dict(status="COMPLETE", kind="NEURAL", scope=SCOPE, lock_sha256=lock_sha,
                       unit_id=identifier, arm=arm, task=task, seed=seed,
                       selected_epoch=best_epoch, completed_epochs=attempt["completed_epochs"],
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       trainable_real_degrees=sum(p.numel() * (2 if p.is_complex() else 1)
                                                  for p in model.parameters() if p.requires_grad),
                       initial_state_sha256=initial, selected_state_sha256=selected["model_state_sha256"],
                       source_validation=independent["summary"], attempt=attempt,
                       checkpoint_replay_max_query_difference=delta,
                       private_artifact_sha256=artifact_manifest(directory),
                       inner_evaluations=0, outer_evaluations=0, seconds=time.monotonic() - started)
        jwrite(public / "source_receipt.json", receipt)
        del fresh, optimizer, model
        gc.collect()
        return checked_receipt(identifier, lock_sha)
    except BaseException as error:
        jwrite(directory / "attempt.json", attempt)
        jwrite(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error), attempt=attempt))
        _failure(public, lock_sha, identifier, error, attempt)
        raise


def functional_queries(values, arm):
    if arm not in FUNCTIONAL_ARMS:
        raise RuntimeError("UNKNOWN_FUNCTIONAL_BASELINE")
    anchor = values["z100"].astype(np.float64)
    slope = np.zeros(len(anchor), dtype=np.float64)
    if arm == "ANCHORED_OLS":
        x = np.arange(100, dtype=np.float64)
        centered = x - x.mean()
        # Free-intercept OLS estimates slope; its intercept is discarded at prediction.
        slope = (values["soh_encoded"].astype(np.float64) * centered).sum(1) / np.square(centered).sum()
    queries = anchor[:, None] + slope[:, None] * (query_positions().numpy().astype(np.float64) - 99)
    return queries.astype(np.float32), slope


def evaluate_queries(queries, values):
    prediction = dense_from_queries(queries, values["soh_encoded"])
    summary, rows, valid = score_predictions(prediction, values)
    return dict(queries=queries, prediction=prediction, summary=summary, rows=rows, valid=valid)


def run_functional(task, arm, lock, lock_sha, data_root=DEFAULT_DATA_ROOT):
    identifier = f"{task}__{arm}"
    if (public_directory(identifier) / "source_receipt.json").exists():
        return checked_receipt(identifier, lock_sha)
    if task not in TASKS or arm not in FUNCTIONAL_ARMS:
        raise RuntimeError("UNREGISTERED_FUNCTIONAL_UNIT")
    val = load_source(lock, task, "val", data_root)
    directory, public, _ = _begin(identifier, lock_sha, dict(kind="FUNCTIONAL", task=task, arm=arm))
    try:
        queries, slope = functional_queries(val, arm)
        assessed = evaluate_queries(queries, val)
        save_evaluation(directory, "source_val", val, assessed)
        save_npz(directory / "prefix_local_parameters.npz", ids=val["ids"], slope_encoded_per_record=slope)
        receipt = dict(status="COMPLETE", kind="FUNCTIONAL", scope=SCOPE, lock_sha256=lock_sha,
                       unit_id=identifier, arm=arm, task=task, source_validation=assessed["summary"],
                       global_fits=0, optimizer_updates=0, prefix_local_estimation="prediction_computation_only",
                       private_artifact_sha256=artifact_manifest(directory), inner_evaluations=0, outer_evaluations=0)
        jwrite(public / "source_receipt.json", receipt)
        return checked_receipt(identifier, lock_sha)
    except BaseException as error:
        jwrite(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error)))
        _failure(public, lock_sha, identifier, error, {})
        raise


def fit_ridge(train, alpha):
    """128 masked objectives mean(error²)+alpha*||w||²; intercept unpenalized."""
    x = np.column_stack((train["S"].astype(np.float64), np.ones(len(train["S"]))))
    indices = query_indices()
    labels = train["target"][:, indices].astype(np.float64) - train["z100"].astype(np.float64)[:, None]
    valid = train["mask"][:, indices]
    coefficients = np.zeros((128, 101), dtype=np.float64)
    supports = valid.sum(0).astype(np.int64)
    penalty = np.diag(np.r_[np.ones(100), 0.])
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        for j in range(128):
            if not supports[j]:
                continue  # Fixed unsupported-node policy: zero residual, not target imputation.
            a, b = x[valid[:, j]], labels[valid[:, j], j]
            lhs = a.T @ a + float(alpha) * int(supports[j]) * penalty
            coefficients[j] = np.linalg.solve(lhs, a.T @ b)
    if not np.isfinite(coefficients).all():
        raise RuntimeError("NONFINITE_RIDGE_SOLUTION")
    return coefficients, supports


def ridge_queries(values, coefficients):
    x = np.column_stack((values["S"].astype(np.float64), np.ones(len(values["S"]))))
    return (x @ coefficients.T + values["z100"].astype(np.float64)[:, None]).astype(np.float32)


def run_ridge(unit, lock, lock_sha, data_root=DEFAULT_DATA_ROOT):
    if unit not in ridge_units():
        raise RuntimeError("UNREGISTERED_RIDGE_SEARCH_UNIT")
    identifier, task, alpha = unit["unit_id"], unit["task"], float(unit["alpha"])
    if (public_directory(identifier) / "source_receipt.json").exists():
        return checked_receipt(identifier, lock_sha)
    train, val = load_task(lock, task, data_root)
    directory, public, _ = _begin(identifier, lock_sha, dict(kind="RIDGE", task=task, alpha=alpha))
    try:
        coefficients, supports = fit_ridge(train, alpha)
        save_npz(directory / "selected_ridge.npz", coefficients=coefficients, query_train_support=supports,
                 query_positions=query_positions().numpy(), alpha=np.asarray(alpha))
        assessed = evaluate_queries(ridge_queries(val, coefficients), val)
        save_evaluation(directory, "source_val", val, assessed)
        with np.load(directory / "selected_ridge.npz", allow_pickle=False) as saved:
            independent = ridge_queries(val, saved["coefficients"])
        replay_difference = float(np.max(abs(independent - assessed["queries"])))
        if replay_difference != 0.:
            raise RuntimeError("RIDGE_INDEPENDENT_REPLAY_MISMATCH")
        jwrite(directory / "replay.json", dict(status="PASS", max_query_absolute_difference=replay_difference))
        receipt = dict(status="COMPLETE", kind="RIDGE", scope=SCOPE, lock_sha256=lock_sha,
                       unit_id=identifier, arm="RIDGE", task=task, alpha=alpha,
                       source_validation=assessed["summary"], closed_form_fits=1, optimizer_updates=0,
                       fitted_query_nodes=int((supports > 0).sum()), unsupported_query_nodes=int((supports == 0).sum()),
                       unsupported_query_policy="zero_residual_anchor_fallback",
                       private_artifact_sha256=artifact_manifest(directory),
                       inner_evaluations=0, outer_evaluations=0)
        jwrite(public / "source_receipt.json", receipt)
        return checked_receipt(identifier, lock_sha)
    except BaseException as error:
        jwrite(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error)))
        _failure(public, lock_sha, identifier, error, dict(closed_form_fit_attempts=1))
        raise


def all_identifiers(lock):
    return ([u["unit_id"] for u in lock["units"]] + [u["unit_id"] for u in ridge_units()]
            + [f"{task}__{arm}" for task in TASKS for arm in FUNCTIONAL_ARMS])


def status(lock, lock_sha):
    groups = {name: [] for name in ("complete", "failed", "running", "not_started")}
    receipts = []
    for identifier in all_identifiers(lock):
        path = public_directory(identifier) / "source_receipt.json"
        if not path.exists():
            groups["not_started"].append(identifier)
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("lock_sha256") != lock_sha:
            raise RuntimeError("STALE_BASELINE_RECEIPT")
        key = "complete" if row["status"] == "COMPLETE" else "failed" if row["status"] == "FAILED" else "running"
        groups[key].append(identifier)
        receipts.append(row)
    return dict(scope=SCOPE, lock_sha256=lock_sha, counts={k: len(v) for k, v in groups.items()},
                planned_neural_fits=32, completed_neural_fits=sum(r.get("kind") == "NEURAL" and r["status"] == "COMPLETE" for r in receipts),
                failed_neural_fits=sum(r.get("kind") == "NEURAL" and r["status"] == "FAILED" for r in receipts),
                running_neural_fits=sum(identifier in {u["unit_id"] for u in lock["units"]} for identifier in groups["running"]),
                not_started_neural_fits=sum(identifier in {u["unit_id"] for u in lock["units"]} for identifier in groups["not_started"]),
                formal_neural_attempts=sum(r.get("attempt", {}).get("formal_fit_attempts", 0) for r in receipts),
                neural_optimizer_updates=sum(r.get("attempt", {}).get("optimizer_updates", 0) for r in receipts),
                planned_closed_form_fits=20, completed_closed_form_fits=sum(r.get("kind") == "RIDGE" and r["status"] == "COMPLETE" for r in receipts),
                planned_functional_evaluations=8, completed_functional_evaluations=sum(r.get("kind") == "FUNCTIONAL" and r["status"] == "COMPLETE" for r in receipts),
                debug_optimizer_updates=0, synthetic_optimizer_updates=0, inner_evaluations=0, outer_evaluations=0,
                automatic_fit_retries=0, units=groups)


def summarize(lock, lock_sha):
    receipts = [checked_receipt(identifier, lock_sha) for identifier in all_identifiers(lock)]
    selected_ridge = {}
    for task in TASKS:
        candidates = [r for r in receipts if r["kind"] == "RIDGE" and r["task"] == task]
        selected_ridge[task] = min(candidates, key=lambda r: (r["source_validation"]["full"]["mae"], RIDGE_ALPHAS.index(r["alpha"])))
    jwrite(PUBLIC / "RIDGE_SELECTION.json", dict(lock_sha256=lock_sha, total_closed_form_search_fits=20,
           selection="task_source_validation_equal_domain_MAE_single_alpha_earliest_grid_tie",
           selected={task: dict(alpha=r["alpha"], unit_id=r["unit_id"], source_validation=r["source_validation"])
                     for task, r in selected_ridge.items()}))
    eligible = [r for r in receipts if r["kind"] != "RIDGE"] + list(selected_ridge.values())
    rows = []
    for arm in (*FUNCTIONAL_ARMS, "RIDGE", *ARMS):
        group = [r for r in eligible if r["arm"] == arm]
        row = dict(arm=arm, tasks=len(set(r["task"] for r in group)), source_units=len(group))
        for metric in ("mae", "rmse", "mape", "bias", "level_mse", "residual_mse", "negative_prediction_fraction"):
            task_means = [np.mean([r["source_validation"]["full"][metric] for r in group if r["task"] == task]) for task in TASKS]
            row[metric] = float(np.mean(task_means))
        rows.append(row)
    output = PUBLIC / "SOURCE_BASELINE_SUMMARY.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    jwrite(PUBLIC / "SOURCE_COMPLETION.json", dict(status="COMPLETE_SOURCE_ONLY_STOP", scope=SCOPE,
           lock_sha256=lock_sha, neural_fits=32, closed_form_fits=20, functional_evaluations=8,
           source_receipt_sha256={r["unit_id"]: sha(public_directory(r["unit_id"]) / "source_receipt.json") for r in receipts},
           summary_sha256=sha(output), inner_evaluations=0, outer_evaluations=0,
           interpretation="source_validation_selection_risk_not_independent_generalization",
           aggregation="seed_mean_within_task_then_equal_tasks_each_task_equal_domain_equal_battery"))
    return rows


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "neural", "ridge", "functional", "summary"))
    parser.add_argument("--unit-id")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--arm", choices=FUNCTIONAL_ARMS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    lock, lock_sha = verify_lock()
    if args.command == "status":
        print(json.dumps(status(lock, lock_sha), ensure_ascii=False, indent=2))
    elif args.command == "summary":
        print(json.dumps(summarize(lock, lock_sha), ensure_ascii=False, indent=2))
    elif args.command == "functional":
        if args.task is None or args.arm is None:
            parser.error("functional requires --task and --arm")
        run_functional(args.task, args.arm, lock, lock_sha, args.data_root)
    else:
        available = lock["units"] if args.command == "neural" else ridge_units()
        found = [unit for unit in available if unit["unit_id"] == args.unit_id]
        if len(found) != 1:
            parser.error("an exact registered --unit-id is required")
        (train_unit if args.command == "neural" else run_ridge)(found[0], lock, lock_sha, args.data_root)


if __name__ == "__main__":
    main()
