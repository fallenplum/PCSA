"""C-v1 BS_MLP query-L1 sidecar; no old code, lock, or result is modified.

The point loss is the sole scientific change from the eight retained query-MSE
runs.  This is a loss-sensitivity baseline, not an architecture innovation or a
fully dense/equal-cell MAE training objective.  All actual execution is explicit.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_autonomous_capacity_baselines as base

PUBLIC = ROOT / "results/autonomous_research_20261020/c_v1_l1_baseline_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/c_v1_l1_baseline_v1"
PROTOCOL = ROOT / "report/autonomous_research_20261020/c_v1_l1_baseline_v1/PROTOCOL.md"
SELF = Path(__file__).resolve()
TEST = ROOT / "tests/test_c_v1_l1_baseline.py"
SCOPE = "C_V1_BS_MLP_QUERY_L1_LOSS_SENSITIVITY_SOURCE_ONLY"
LOCK_STATUS = "FROZEN_READY_C_V1_L1_SOURCE_ONLY"
TRAINING_CONTRACT = dict(base.TRAINING_CONTRACT, loss="masked_query_L1_encoded")
REQUIRED_OLD_ARTIFACTS = {
    "attempt.json", "history.json", "last.pt", "replay.json", "selected.pt",
    "selected_source_train_metrics.json", "selected_source_train_predictions_labels_masks.npz",
    "selected_source_val_metrics.json", "selected_source_val_predictions_labels_masks.npz",
}
REQUIRED_NEW_ARTIFACTS = REQUIRED_OLD_ARTIFACTS | {"CLAIM.json", "scaler.json"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def units():
    return [dict(u) for u in base.formal_units() if u["arm"] == "BS_MLP"]


def runtime_environment():
    return {"python": platform.python_version(), "numpy": importlib.metadata.version("numpy"),
            "torch": importlib.metadata.version("torch")}


def identity():
    paths = (SELF, TEST, PROTOCOL)
    if any(not p.is_file() for p in paths):
        raise RuntimeError("MISSING_NEW_CODE_TEST_OR_PROTOCOL")
    return {p.relative_to(ROOT).as_posix(): base.sha(p) for p in paths}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def reviewed_commit():
    """Read-only Git provenance; this module never stages, commits, or pushes."""
    commit = git("rev-parse", "HEAD")
    for name in identity():
        tracked = git("rev-parse", f"{commit}:{name}")
        current = git("hash-object", "--path", name, name)
        if tracked != current:
            raise RuntimeError("COMMIT_REVIEWED_NEW_CODE_TEST_PROTOCOL_BEFORE_PREPARE")
    return commit


def loss_from_difference(difference, valid):
    """Same query support/point denominator as old MSE; absolute point loss only."""
    count = int(valid.sum())
    if not count:
        raise RuntimeError("EMPTY_QUERY_BATCH_HAS_NO_LOSS_OR_UPDATE")
    safe = torch.where(valid, difference, torch.zeros_like(difference))
    if not torch.isfinite(safe).all():
        raise RuntimeError("NONFINITE_SUPPORTED_QUERY_DIFFERENCE")
    absolute_sum = safe.abs().sum()
    return absolute_sum / count, absolute_sum, count


def unit_spec(identifier):
    found = [u for u in units() if u["unit_id"] == identifier]
    if len(found) != 1:
        raise RuntimeError("UNREGISTERED_L1_UNIT")
    return found[0]


def old_bindings(old, old_sha):
    """Opaque artifact checks; no checkpoint/NPZ tensor decoding."""
    completion_path = base.PUBLIC / "SOURCE_COMPLETION.json"
    recomputation_path = base.PUBLIC / "RECOMPUTATION.json"
    done, recomputed = read(completion_path), read(recomputation_path)
    if (done.get("status") != "COMPLETE_SOURCE_ONLY_STOP" or done.get("lock_sha256") != old_sha
            or recomputed.get("status") != "PASS" or recomputed.get("lock_sha256") != old_sha
            or recomputed.get("source_completion_sha256") != base.sha(completion_path)):
        raise RuntimeError("OLD_SOURCE_COMPLETION_AND_RECOMPUTATION_REQUIRED")
    reused = {}
    for spec in units():
        identifier = spec["unit_id"]
        if spec not in old["units"]:
            raise RuntimeError("OLD_MSE_MATRIX_DIFFERENT")
        receipt_path = base.PUBLIC / identifier / "source_receipt.json"
        receipt_sha = base.sha(receipt_path)
        if done["source_receipt_sha256"].get(identifier) != receipt_sha:
            raise RuntimeError("OLD_MSE_RECEIPT_NOT_BOUND_TO_COMPLETION")
        receipt = base.checked_receipt(identifier, old_sha)
        if any(receipt.get(k) != spec[k] for k in ("unit_id", "arm", "task", "seed")):
            raise RuntimeError("OLD_MSE_RECEIPT_SPEC_DIFFERENT")
        if not REQUIRED_OLD_ARTIFACTS.issubset(receipt["private_artifact_sha256"]):
            raise RuntimeError("OLD_MSE_ARTIFACTS_INCOMPLETE")
        expected_initial = old["model_initialization"][spec["task"]]["BS_MLP"][str(spec["seed"])]
        if receipt["initial_state_sha256"] != expected_initial:
            raise RuntimeError("OLD_MSE_INITIAL_IDENTITY_DIFFERENT")
        reused[identifier] = {
            "receipt_sha256": receipt_sha,
            "private_artifact_sha256": receipt["private_artifact_sha256"],
            "initial_state_sha256": expected_initial,
            "selected_state_sha256": receipt["selected_state_sha256"],
            "selected_epoch": receipt["selected_epoch"],
            "completed_epochs": receipt["completed_epochs"],
        }
    return {"source_lock_sha256": old_sha, "source_completion_sha256": base.sha(completion_path),
            "source_recomputation_sha256": base.sha(recomputation_path), "mse_units": reused}


def source_bindings(old, data_root):
    """Hash only registered source train/val, manifest and scaler, not inner."""
    entries = {}
    root = Path(data_root).resolve()
    for task in old["tasks"]:
        name = task["name"]
        for role in ("train", "val", "manifest", "scaler"):
            item = task[role]
            path = (root / item["path"]).resolve()
            if role in ("train", "val"):
                path = base.source_path(root, name, role, task)
            elif path != (root / name / f"{role}.json").resolve() or not path.is_relative_to(root):
                raise RuntimeError("SOURCE_METADATA_ROLE_PATH_ESCAPE")
            if not path.is_file() or base.sha(path) != item["sha256"]:
                raise RuntimeError("OLD_C_V1_SOURCE_CONTENT_CHANGED")
            entries[f"{name}/{role}"] = {"path": item["path"], "sha256": item["sha256"]}
    return entries


def validate_lock_payload(public, private):
    """Pure structural guard shared by real preflight and synthetic tests."""
    if public.get("status") != LOCK_STATUS or public.get("scope") != SCOPE:
        raise RuntimeError("WRONG_L1_LOCK_STATUS_OR_SCOPE")
    for key in ("units", "training_contract", "model_initialization", "old_bindings", "source_files",
                "source_code_sha256", "environment", "reviewed_implementation_commit"):
        if public.get(key) != private.get(key):
            raise RuntimeError("PUBLIC_PRIVATE_L1_LOCK_MISMATCH")
    if public["units"] != units() or len(public["units"]) != 8:
        raise RuntimeError("L1_MATRIX_MUST_BE_EXACTLY_EIGHT")
    if public["training_contract"] != TRAINING_CONTRACT:
        raise RuntimeError("ONLY_POINT_LOSS_MAY_DIFFER_FROM_OLD_TRAINING")
    if public.get("formal_budget") != {"new_l1_source_fits": 8, "old_mse_reused": 8}:
        raise RuntimeError("L1_BUDGET_CHANGED")
    if any(public.get(k) != 0 for k in ("debug_optimizer_updates", "synthetic_optimizer_updates",
                                        "inner_evaluations_allowed", "outer_evaluations_allowed")):
        raise RuntimeError("SOURCE_ONLY_ZERO_DEBUG_CONTRACT_REQUIRED")


def prepare(private_root=PRIVATE, public_root=PUBLIC, data_root=base.DEFAULT_DATA_ROOT):
    private_root, public_root = Path(private_root), Path(public_root)
    if any(p.exists() and any(p.iterdir()) for p in (private_root, public_root)):
        raise RuntimeError("NEW_L1_PREPARATION_ALREADY_ATTEMPTED")
    code = identity()
    commit = reviewed_commit()
    old, old_sha = base.verify_lock()
    if runtime_environment() != old["environment"]:
        raise RuntimeError("OLD_RUNTIME_ENVIRONMENT_CHANGED")
    private_root.mkdir(parents=True, exist_ok=True)
    public_root.mkdir(parents=True, exist_ok=True)
    with (private_root / "PREPARE_CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump({"stage": "OPAQUE_SOURCE_AND_OLD_ARTIFACT_HASHES_PLUS_INITIALIZATION",
                   "source_lock_sha256": old_sha}, stream)
    try:
        previous = old_bindings(old, old_sha)
        source = source_bindings(old, data_root)
        initial = {}
        for spec in units():
            std = base.load_soh_std(old, spec["task"], data_root)
            model = base.build_model("BS_MLP", spec["seed"], std)
            digest = base.state_sha(model)
            if digest != previous["mse_units"][spec["unit_id"]]["initial_state_sha256"]:
                raise RuntimeError("L1_MSE_INITIALIZATION_MISMATCH")
            initial[spec["unit_id"]] = digest
            del model
        common = {
            "status": LOCK_STATUS, "scope": SCOPE, "reviewed_implementation_commit": commit,
            "units": units(), "training_contract": TRAINING_CONTRACT,
            "model_initialization": initial, "old_bindings": previous, "source_files": source,
            "source_code_sha256": code, "environment": runtime_environment(),
            "formal_budget": {"new_l1_source_fits": 8, "old_mse_reused": 8},
            "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
            "inner_evaluations_allowed": 0, "outer_evaluations_allowed": 0,
            "scope_note": "loss_sensitivity_development_not_new_model_or_old_STOP_reversal",
        }
        private = dict(common, data_root=str(Path(data_root).resolve()))
        base.jwrite(private_root / "LOCK.json", private)
        public = dict(common, private_lock_sha256=base.sha(private_root / "LOCK.json"),
                      source_root_alias="HCLD_C_V1")
        validate_lock_payload(public, private)
        base.jwrite(public_root / "EXECUTION_LOCK.json", public)
        return {"status": LOCK_STATUS, "lock_sha256": base.sha(public_root / "EXECUTION_LOCK.json"),
                "model_forward_calls": 0, "optimizer_updates": 0, "source_arrays_decoded": 0,
                "inner_arrays_decoded": 0, "outer_arrays_decoded": 0}
    except BaseException as error:
        base.jwrite(private_root / "PREPARE_FAILURE.json",
                    {"error_type": type(error).__name__, "message": str(error), "new_fits": 0})
        raise


def verify_lock(expected_lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    path = public_root / "EXECUTION_LOCK.json"
    if not expected_lock_sha or not path.is_file() or base.sha(path) != expected_lock_sha:
        raise RuntimeError("EXPECTED_PUBLISHED_L1_LOCK_REQUIRED")
    public = read(path)
    private_path = private_root / "LOCK.json"
    if not private_path.is_file() or base.sha(private_path) != public.get("private_lock_sha256"):
        raise RuntimeError("L1_PRIVATE_PLAN_CHANGED")
    private = read(private_path)
    validate_lock_payload(public, private)
    if identity() != public["source_code_sha256"] or runtime_environment() != public["environment"]:
        raise RuntimeError("FROZEN_L1_CODE_OR_ENVIRONMENT_CHANGED")
    old, old_sha = base.verify_lock()
    if old_bindings(old, old_sha) != public["old_bindings"]:
        raise RuntimeError("RETAINED_MSE_IDENTITY_CHANGED")
    if source_bindings(old, private["data_root"]) != public["source_files"]:
        raise RuntimeError("L1_SOURCE_FILES_CHANGED")
    return public, private, old


def checked_receipt(identifier, lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    spec = unit_spec(identifier)
    private_root, public_root = Path(private_root), Path(public_root)
    path = public_root / identifier / "source_receipt.json"
    receipt = read(path)
    if (receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha
            or receipt.get("scope") != SCOPE or receipt.get("loss") != TRAINING_CONTRACT["loss"]
            or any(receipt.get(k) != spec[k] for k in ("unit_id", "task", "arm", "seed"))):
        raise RuntimeError("FAILED_INTERRUPTED_STALE_L1_UNIT_NO_RETRY")
    artifacts = receipt.get("private_artifact_sha256", {})
    if not REQUIRED_NEW_ARTIFACTS.issubset(artifacts):
        raise RuntimeError("L1_PRIVATE_ARTIFACTS_INCOMPLETE")
    for name, expected in artifacts.items():
        path = private_root / identifier / name
        if Path(name).name != name or not path.is_file() or base.sha(path) != expected:
            raise RuntimeError("L1_PRIVATE_ARTIFACT_CHANGED")
    if receipt.get("checkpoint_replay_max_query_difference") != 0.:
        raise RuntimeError("L1_CHECKPOINT_REPLAY_REQUIRED")
    return receipt


def begin_unit(spec, lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    identifier = spec["unit_id"]
    if spec != unit_spec(identifier):
        raise RuntimeError("UNREGISTERED_L1_UNIT_SPEC")
    directory, public = private_root / identifier, public_root / identifier
    if (public / "source_receipt.json").exists():
        return directory, public, checked_receipt(identifier, lock_sha, private_root, public_root)
    if any(p.exists() and any(p.iterdir()) for p in (directory, public)):
        raise RuntimeError("EXISTING_UNCOMPLETED_L1_ATTEMPT_NO_RETRY")
    directory.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    with (directory / "CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump({"unit_id": identifier, "lock_sha256": lock_sha, "formal_fit_attempts": 1}, stream)
    base.jwrite(public / "source_receipt.json", dict(status="RUNNING", scope=SCOPE,
                lock_sha256=lock_sha, kind="NEURAL", loss=TRAINING_CONTRACT["loss"], **spec))
    return directory, public, None


def assert_common_epoch_order(history, epoch, digest):
    if epoch <= len(history):
        old_row = history[epoch - 1]
        if old_row["epoch"] != epoch or old_row["shuffle_order_sha256"] != digest:
            raise RuntimeError("L1_MSE_COMMON_EPOCH_SHUFFLE_MISMATCH")


def train_one(identifier, expected_lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    lock, private, old = verify_lock(expected_lock_sha, private_root, public_root)
    spec = unit_spec(identifier)
    private_root, public_root = Path(private_root), Path(public_root)
    if (public_root / identifier / "source_receipt.json").exists():
        return checked_receipt(identifier, expected_lock_sha, private_root, public_root)
    task, seed = spec["task"], int(spec["seed"])
    train, val = base.load_task(old, task, private["data_root"])
    soh_std = base.load_soh_std(old, task, private["data_root"])
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = base.build_model("BS_MLP", seed, soh_std)
    initial = base.state_sha(model)
    if initial != lock["model_initialization"][identifier]:
        raise RuntimeError("REGISTERED_L1_INITIALIZATION_CHANGED")
    old_history = read(base.PRIVATE / identifier / "history.json")
    directory, public, prior = begin_unit(spec, expected_lock_sha, private_root, public_root)
    if prior:
        return prior
    attempt = dict(formal_fit_attempts=1, optimizer_updates=0, optimizer_step_attempts=0,
                   skipped_empty_batches=0, completed_epochs=0, debug_optimizer_updates=0,
                   synthetic_optimizer_updates=0, automatic_retries=0)
    started = time.monotonic()
    history, best_score, best_epoch = [], math.inf, None
    try:
        scaler_path = Path(private["data_root"]) / base.task_entry(old, task)["scaler"]["path"]
        shutil.copyfile(scaler_path, directory / "scaler.json")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(seed)
        indices = base.query_indices()
        qtarget = torch.from_numpy(np.where(train["mask"][:, indices], train["target"][:, indices], 0.).astype(np.float32))
        qvalid = torch.from_numpy(train["mask"][:, indices].copy())
        tensor_s, tensor_anchor = torch.from_numpy(train["S"]), torch.from_numpy(train["z100"])
        for epoch in range(1, 41):
            model.train()
            order = torch.randperm(len(tensor_s), generator=generator)
            order_sha = hashlib.sha256(order.numpy().tobytes()).hexdigest()
            assert_common_epoch_order(old_history, epoch, order_sha)
            total_absolute, total_labels = 0., 0
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]
                valid = qvalid[batch]
                if not int(valid.sum()):
                    attempt["skipped_empty_batches"] += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                prediction = model(tensor_s[batch], tensor_anchor[batch])
                if prediction.shape != valid.shape or not torch.isfinite(prediction[valid]).all():
                    raise RuntimeError("NONFINITE_TRAIN_QUERY")
                difference = torch.where(valid, prediction - qtarget[batch], torch.zeros_like(prediction))
                loss, absolute_sum, count = loss_from_difference(difference, valid)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                attempt["optimizer_step_attempts"] += 1
                base.jwrite(directory / "attempt.json", attempt)
                optimizer.step()
                attempt["optimizer_updates"] += 1
                total_absolute += float(absolute_sum.detach())
                total_labels += count
                base.jwrite(directory / "attempt.json", attempt)
            if not total_labels:
                raise RuntimeError("NO_SOURCE_TRAIN_QUERY_LABELS")
            assessed = base.evaluate_model(model, val)
            score = assessed["summary"]["full"]["mae"]
            if score is None or not math.isfinite(score):
                raise RuntimeError("NO_FINITE_SOURCE_VALIDATION_MAE")
            history.append(dict(epoch=epoch, train_query_mae_encoded=total_absolute / total_labels,
                                train_query_labels=total_labels, optimizer_updates=attempt["optimizer_updates"],
                                shuffle_order_sha256=order_sha, source_validation=assessed["summary"],
                                seconds=time.monotonic() - started))
            attempt["completed_epochs"] = epoch
            checkpoint = dict(lock_sha256=expected_lock_sha, unit=spec, epoch=epoch,
                              model_state=model.state_dict(), model_state_sha256=base.state_sha(model),
                              optimizer_state=optimizer.state_dict(), rng=base.rng_state(generator),
                              initial_state_sha256=initial, loss=TRAINING_CONTRACT["loss"],
                              selected_source_validation_mae=score, attempt=dict(attempt),
                              source_train_sha256=base.task_entry(old, task)["train"]["sha256"],
                              source_val_sha256=base.task_entry(old, task)["val"]["sha256"],
                              scaler_sha256=base.task_entry(old, task)["scaler"]["sha256"],
                              retained_mse_receipt_sha256=lock["old_bindings"]["mse_units"][identifier]["receipt_sha256"])
            base.save_torch(directory / "last.pt", checkpoint)
            if score < best_score:
                best_score, best_epoch = score, epoch
                base.save_torch(directory / "selected.pt", checkpoint)
                base.save_evaluation(directory, "selected_source_val", val, assessed)
            base.jwrite(directory / "history.json", history)
            base.jwrite(directory / "attempt.json", attempt)
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"unit_id": identifier, "epoch": epoch,
                                  "optimizer_updates": attempt["optimizer_updates"]}), flush=True)
            if epoch - best_epoch >= 10:
                break
        selected = torch.load(directory / "selected.pt", map_location="cpu", weights_only=False)
        if (selected["lock_sha256"] != expected_lock_sha
                or base.state_sha(selected["model_state"]) != selected["model_state_sha256"]):
            raise RuntimeError("SELECTED_CHECKPOINT_IDENTITY_CHANGED")
        fresh = base.build_model("BS_MLP", seed, soh_std)
        fresh.load_state_dict(selected["model_state"], strict=True)
        reproduced = base.evaluate_model(fresh, val)
        with np.load(directory / "selected_source_val_predictions_labels_masks.npz", allow_pickle=False) as saved:
            delta = float(np.max(abs(reproduced["queries"] - saved["queries"])))
            if delta != 0. or not np.array_equal(reproduced["valid"], saved["mask"]):
                raise RuntimeError("CHECKPOINT_INDEPENDENT_REPLAY_MISMATCH")
        base.save_evaluation(directory, "selected_source_train", train, base.evaluate_model(fresh, train))
        base.jwrite(directory / "replay.json", dict(status="PASS", max_query_absolute_difference=delta,
                    source_validation=reproduced["summary"], checkpoint_state_sha256=selected["model_state_sha256"],
                    algorithm_note="fresh_model_restore_same_forward_and_metrics_not_second_independent_algorithm"))
        receipt = dict(status="COMPLETE", kind="NEURAL", scope=SCOPE, lock_sha256=expected_lock_sha,
                       **spec, loss=TRAINING_CONTRACT["loss"], selected_epoch=best_epoch,
                       completed_epochs=attempt["completed_epochs"], trainable_parameters=29440,
                       initial_state_sha256=initial, selected_state_sha256=selected["model_state_sha256"],
                       source_validation=reproduced["summary"], attempt=attempt,
                       checkpoint_replay_max_query_difference=delta,
                       common_epoch_shuffle_hashes_match_old_mse=True,
                       private_artifact_sha256=base.artifact_manifest(directory),
                       retained_mse_receipt_sha256=lock["old_bindings"]["mse_units"][identifier]["receipt_sha256"],
                       source_scaler_sha256=base.task_entry(old, task)["scaler"]["sha256"],
                       inner_evaluations=0, outer_evaluations=0, seconds=time.monotonic() - started)
        base.jwrite(public / "source_receipt.json", receipt)
        del fresh, optimizer, model
        gc.collect()
        return checked_receipt(identifier, expected_lock_sha, private_root, public_root)
    except BaseException as error:
        base.jwrite(directory / "attempt.json", attempt)
        base.jwrite(directory / "failure.json", dict(error_type=type(error).__name__, message=str(error), attempt=attempt))
        base.jwrite(public / "source_receipt.json", dict(status="FAILED", kind="NEURAL", scope=SCOPE,
                    lock_sha256=expected_lock_sha, **spec, loss=TRAINING_CONTRACT["loss"],
                    error_type=type(error).__name__, attempt=attempt, automatic_retry=False,
                    inner_evaluations=0, outer_evaluations=0))
        raise


def verify_complete(expected_lock_sha, private_root=PRIVATE, public_root=PUBLIC):
    lock, _, _ = verify_lock(expected_lock_sha, private_root, public_root)
    receipts = [checked_receipt(u["unit_id"], expected_lock_sha, private_root, public_root) for u in units()]
    result = dict(status="COMPLETE_SOURCE_ONLY_STOP", scope=SCOPE, lock_sha256=expected_lock_sha,
                  neural_fits=8, old_mse_reused=8,
                  source_receipt_sha256={r["unit_id"]: base.sha(Path(public_root) / r["unit_id"] / "source_receipt.json")
                                         for r in receipts},
                  optimizer_updates=sum(r["attempt"]["optimizer_updates"] for r in receipts),
                  completed_epochs=sum(r["completed_epochs"] for r in receipts),
                  automatic_fit_retries=0, debug_optimizer_updates=0, synthetic_optimizer_updates=0,
                  inner_evaluations=0, outer_evaluations=0,
                  old_source_lock_sha256=lock["old_bindings"]["source_lock_sha256"],
                  interpretation="query_loss_sensitivity_only_no_architecture_claim")
    base.jwrite(Path(public_root) / "SOURCE_COMPLETION.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--prepare", action="store_true")
    operation.add_argument("--train-one", choices=[u["unit_id"] for u in units()])
    operation.add_argument("--verify-complete", action="store_true")
    parser.add_argument("--expected-lock-sha")
    parser.add_argument("--private-root", type=Path, default=PRIVATE)
    parser.add_argument("--public-root", type=Path, default=PUBLIC)
    parser.add_argument("--data-root", type=Path, default=base.DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    if args.prepare:
        output = prepare(args.private_root, args.public_root, args.data_root)
    elif args.train_one:
        output = train_one(args.train_one, args.expected_lock_sha, args.private_root, args.public_root)
    else:
        output = verify_complete(args.expected_lock_sha, args.private_root, args.public_root)
    print(json.dumps(base.clean(output), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
