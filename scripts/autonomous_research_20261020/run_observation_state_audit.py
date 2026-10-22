"""Source-only, bounded observer mechanism qualification; never loads inner.

Every formal unit is saved and published before another unit starts. All arrays,
weights, IDs and detailed exception text remain under the ignored private root.
This is an explicitly retrospective old-L experiment, not a deployment claim.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).parent)]
import n36_common as old
import run_n36_mechanism_attribution as original_runner
from src.models.n36_change_context.encoders import reference_change
from src.models.observation_state_audit import ARMS, build_local

NAME = "observation_state_audit_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
LOCK = PUBLIC / "EXECUTION_LOCK.json"
BRANCH = "codex/autonomous-research-20261020"
REMOTE = "https://github.com/fallenplum/PCSA.git"
TASKS = original_runner.TASKS
CONTRACT = {
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "batch_size": 32, "max_epochs": 40, "patience": 10,
    "clip_norm": 1.0, "device": "CPU_FP32", "threads": 1,
    "loss": "masked_query_encoded_SOH_MSE_plus_0.1_prefix_prior_observation_MSE",
    "aux_weight": 0.1, "aux_first_eligible_record": 5,
    "aux_support": "current_and_previous_record_valid",
    "selection": "source_validation_equal_domain_full_trajectory_MAPE_strict_improvement",
    "shuffle_seed": "formal_seed", "num_workers": 0, "pin_memory": False,
    "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
}
ARRAY_KEYS = {"observations", "reference", "cycle_mask", "anchor", "target",
              "target_mask", "ids", "domains", "source_index"}


def sha(path):
    return original_runner.sha(Path(path))


def write_json(path, value):
    original_runner.jwrite(Path(path), value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def name_task(task):
    return original_runner.taskname(task)


def units():
    return [{"unit_id": f"{name_task(task)}__{arm}__seed{seed}",
             "task": dict(task), "arm": arm, "seed": seed,
             "stage": "P0" if seed == 42 else "P1"}
            for seed in (42, 3407) for task in TASKS for arm in ARMS]


def initialization(arm, seed):
    model = build_local(arm, seed)
    layout = [(key, list(value.shape), str(value.dtype))
              for key, value in model.state_dict().items()]
    return {"state_sha256": old.thash(model.state_dict()),
            "structure_sha256": hashlib.sha256(json.dumps(layout).encode()).hexdigest(),
            "parameters": sum(p.numel() for p in model.parameters())}


def feature_arrays(dataset):
    collected = {key: [] for key in ARRAY_KEYS}
    for row in dataset.rows:
        valid = row["cycle_mask"].bool()
        curves = row["curves"].float().masked_fill(~valid[:, None, None], 0)
        physical = row["physical"].float().masked_fill(~valid[:, None], 0)
        reference, delta = reference_change(curves[None], valid[None])
        reference = reference.reshape(3, 15, 20).mean(-1).reshape(45)
        summary = delta[0].reshape(100, 3, 15, 20).mean(-1).reshape(100, 45)
        observation = torch.cat((summary, physical[:, :1]), -1).masked_fill(~valid[:, None], 0)
        if not torch.isfinite(observation).all() or not torch.isfinite(reference).all():
            raise RuntimeError("NONFINITE_DERIVED_PREFIX")
        values = {
            "observations": observation.numpy(), "reference": reference.numpy(),
            "cycle_mask": valid.numpy(), "anchor": row["anchor_soh"].numpy(),
            "target": row["target"].numpy(), "target_mask": row["target_mask"].numpy(),
            "ids": str(row["battery_id"]), "domains": str(row["dataset"]),
            "source_index": int(row["source_index"]),
        }
        for key in collected:
            collected[key].append(values[key])
    arrays = {key: np.asarray(value) for key, value in collected.items()}
    validate_arrays(arrays)
    return arrays


def validate_arrays(arrays):
    if set(arrays) != ARRAY_KEYS:
        raise RuntimeError("EXPLICIT_SOURCE_FEATURE_SCHEMA_REQUIRED")
    n = len(arrays["anchor"])
    shapes = {"observations": (n, 100, 46), "reference": (n, 45),
              "cycle_mask": (n, 100), "anchor": (n,), "target": (n, 5000),
              "target_mask": (n, 5000), "ids": (n,), "domains": (n,), "source_index": (n,)}
    if not n or any(arrays[key].shape != shape for key, shape in shapes.items()):
        raise RuntimeError("DERIVED_PREFIX_SHAPE_OR_EMPTY_SUPPORT")
    for key in ("observations", "reference", "anchor", "target"):
        if arrays[key].dtype != np.float32:
            raise RuntimeError("SOURCE_FP32_REQUIRED")
    for key in ("cycle_mask", "target_mask"):
        if arrays[key].dtype != np.bool_:
            raise RuntimeError("SOURCE_BOOLEAN_MASK_REQUIRED")
    if not arrays["cycle_mask"][:, 99].all() or not arrays["cycle_mask"][:, :5].any(1).all():
        raise RuntimeError("MISSING_ANCHOR_OR_REFERENCE")
    if not arrays["target_mask"][:, 100:].any(1).all():
        raise RuntimeError("NO_FUTURE_TARGET_SUPPORT")
    if not np.isfinite(arrays["target"][arrays["target_mask"]]).all():
        raise RuntimeError("NONFINITE_VALID_SOURCE_TARGET")
    if (not np.isfinite(arrays["observations"][arrays["cycle_mask"]]).all() or
            not np.isfinite(arrays["reference"]).all() or not np.isfinite(arrays["anchor"]).all()):
        raise RuntimeError("NONFINITE_VALID_PREFIX")
    if len(set(zip(arrays["domains"].tolist(), arrays["ids"].tolist()))) != n:
        raise RuntimeError("DUPLICATE_SOURCE_BATTERY")


def source_contract_hashes():
    parent = read_json(ROOT / "configs/N36_MECHANISM_EXECUTION_LOCK.json")
    for name, digest in parent["source_code_sha256"].items():
        if sha(ROOT / name) != digest:
            raise RuntimeError("OLD_FROZEN_DEPENDENCY_CHANGED")
    return parent


def prepare():
    if LOCK.exists():
        raise RuntimeError("EXISTING_LOCK_MUST_NOT_BE_OVERWRITTEN")
    torch.set_num_threads(1)
    acceptance = REPORT / "ENGINEERING_ACCEPTANCE.json"
    proof = read_json(acceptance)
    if proof.get("status") != "PASS" or proof.get("optimizer_updates") != 0:
        raise RuntimeError("ENGINEERING_ACCEPTANCE_REQUIRED")
    for path, digest in proof["source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise RuntimeError("ACCEPTED_CODE_CHANGED")
    parent = source_contract_hashes()
    manifests = []
    for task in TASKS:
        name = name_task(task)
        destination = PRIVATE / "data" / name
        if destination.exists():
            raise RuntimeError("DO_NOT_OVERWRITE_DERIVED_SOURCE_DATA")
        datasets, audit, corpus_sha, stats = original_runner.get_data(task, "source", None)
        if audit["inner_label_rows_materialized"] != 0 or audit["outer_label_rows_materialized"] != 0:
            raise RuntimeError("SOURCE_ROLE_ONLY")
        destination.mkdir(parents=True)
        identity = {"task": dict(task), "audit": audit, "corpus_sha256": corpus_sha, "roles": {}}
        for role in ("train", "val"):
            arrays = feature_arrays(datasets[role])
            path = destination / f"{role}.npz"
            np.savez_compressed(path, **arrays)
            identity["roles"][role] = {
                "sha256": sha(path), "count": len(arrays["anchor"]),
                "array_sha256": {key: hashlib.sha256(value.tobytes()).hexdigest()
                                 for key, value in sorted(arrays.items())},
            }
        np.savez_compressed(destination / "scaler.npz", **stats)
        identity["scaler_file_sha256"] = sha(destination / "scaler.npz")
        identity["scaler_semantic_sha256"] = old.shash(stats)
        manifests.append(identity)
        del datasets
        gc.collect()
        print(json.dumps({"source_cache_prepared": name, "inner_arrays": 0, "outer_arrays": 0}), flush=True)
    own_files = [relative(Path(__file__)),
                 "scripts/autonomous_research_20261020/observation_state_metrics.py",
                 "src/models/observation_state_audit/model.py", "src/models/observation_state_audit/__init__.py",
                 "tests/test_observation_state_audit.py", "tests/test_observation_state_metrics.py",
                 "tests/test_observation_state_runner.py"]
    initial = {str(seed): {arm: initialization(arm, seed) for arm in ARMS} for seed in (42, 3407)}
    if any(initial[str(seed)][ARMS[0]] != initial[str(seed)][ARMS[1]] for seed in (42, 3407)):
        raise RuntimeError("MATCHED_INITIALIZATION_REQUIRED")
    lock = {
        "status": "FROZEN_SOURCE_ONLY_QUALIFICATION", "scope": "RETROSPECTIVE_EXISTING_L_ONLY",
        "training_contract": CONTRACT, "arms": list(ARMS), "tasks": list(TASKS), "units": units(),
        "initialization": initial, "input_manifest": manifests,
        "code_sha256": {name: sha(ROOT / name) for name in own_files},
        "parent_code_sha256": parent["source_code_sha256"],
        "parent_lock_sha256": sha(ROOT / "configs/N36_MECHANISM_EXECUTION_LOCK.json"),
        "protocol_sha256": sha(REPORT / "PROTOCOL.md"),
        "acceptance_sha256": sha(acceptance), "max_formal_fits": 16,
        "P0_fits": 8, "P1_conditional_fits": 8,
        "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
        "inner_array_reads_allowed": 0, "outer_access_allowed": 0,
        "query_indices": np.rint(np.linspace(100, 4999, 128)).astype(np.int64).tolist(),
        "gate": {"minimum_macro_mape_gain_pp": .03, "minimum_favorable_tasks": 3,
                 "maximum_task_deterioration_pp": .10, "mae_nonworse": True,
                 "tau50_tau100_nonworse": True, "improvement_fraction_strictly_above": .5},
        "stage_preflight_deviation": "one old inner metrics JSON decoded for keys only; no values viewed or used",
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
    }
    write_json(LOCK, lock)
    write_json(PUBLIC / "RUN_STATUS.json", {"status": "READY", "completed": 0, "failed": 0,
               "P0_not_started": 8, "P1_conditional_not_started": 8, "inner_evaluations": 0,
               "outer_evaluations": 0, "optimizer_updates": 0})


def verify_lock():
    lock = read_json(LOCK)
    if lock["status"] != "FROZEN_SOURCE_ONLY_QUALIFICATION" or lock["training_contract"] != CONTRACT:
        raise RuntimeError("WRONG_OR_CHANGED_EXECUTION_LOCK")
    if lock["units"] != units() or lock["tasks"] != list(TASKS) or lock["arms"] != list(ARMS):
        raise RuntimeError("FORMAL_MATRIX_CHANGED")
    for path, digest in {**lock["parent_code_sha256"], **lock["code_sha256"]}.items():
        if sha(ROOT / path) != digest:
            raise RuntimeError("FROZEN_SOURCE_CHANGED")
    if sha(REPORT / "PROTOCOL.md") != lock["protocol_sha256"]:
        raise RuntimeError("PROTOCOL_CHANGED")
    if sha(REPORT / "ENGINEERING_ACCEPTANCE.json") != lock["acceptance_sha256"]:
        raise RuntimeError("ACCEPTANCE_CHANGED")
    return lock, sha(LOCK)


def load_arrays(task, role, lock):
    if role not in ("train", "val") or task not in TASKS:
        raise RuntimeError("INNER_AND_OUTER_REFUSED")
    matches = [item for item in lock["input_manifest"] if item["task"] == task]
    if len(matches) != 1:
        raise RuntimeError("UNREGISTERED_TASK")
    path = PRIVATE / "data" / name_task(task) / f"{role}.npz"
    expected = matches[0]["roles"][role]
    if sha(path) != expected["sha256"]:
        raise RuntimeError("FROZEN_DERIVED_ARRAYS_CHANGED")
    with np.load(path, allow_pickle=False) as pack:
        arrays = {key: pack[key] for key in pack.files}
    validate_arrays(arrays)
    if len(arrays["anchor"]) != expected["count"]:
        raise RuntimeError("SOURCE_COHORT_CHANGED")
    return arrays


class FeatureDataset(Dataset):
    def __init__(self, arrays):
        self.arrays = arrays

    def __len__(self):
        return len(self.arrays["anchor"])

    def __getitem__(self, index):
        return {key: torch.from_numpy(self.arrays[key][index]) if self.arrays[key][index].ndim else
                torch.tensor(self.arrays[key][index])
                for key in ("observations", "reference", "cycle_mask", "anchor", "target", "target_mask")} | {"index": index}


def losses(query, reps, batch, query_index):
    valid = batch["target_mask"][:, query_index]
    if not valid.any():
        raise RuntimeError("EMPTY_QUERY_LOSS_DENOMINATOR")
    target = batch["target"][:, query_index].masked_fill(~valid, 0)
    future_error = (query - target).masked_fill(~valid, 0)
    prediction_loss = future_error.square().sum() / valid.sum()
    aux = reps["aux_mask"]
    if aux[:, :5].any() or not aux.any():
        raise RuntimeError("EARLY_REFERENCE_LEAK_OR_EMPTY_AUX_SUPPORT")
    truth = batch["observations"].masked_fill(~aux[:, :, None], 0)
    difference = (reps["prior_prediction"] - truth).masked_fill(~aux[:, :, None], 0)
    observation_loss = difference.square().sum() / (aux.sum() * 46)
    loss = prediction_loss + CONTRACT["aux_weight"] * observation_loss
    if not torch.isfinite(loss):
        raise RuntimeError("NONFINITE_TRAINING_LOSS")
    return loss, prediction_loss, observation_loss


def evaluate(model, arrays):
    from observation_state_metrics import compute_rows, aggregate_rows
    model.eval()
    predictions, queries = [], []
    aux_squared, aux_count = 0., 0
    with torch.no_grad():
        for batch in DataLoader(FeatureDataset(arrays), batch_size=32, shuffle=False, num_workers=0):
            query, reps = model(batch["observations"], batch["reference"], batch["cycle_mask"], batch["anchor"])
            full = old.n1a.interpolate_queries(query, model.query_positions, 5000)
            if not torch.isfinite(full).all():
                raise RuntimeError("NONFINITE_FORECAST")
            predictions.append(full.numpy())
            queries.append(query.numpy())
            aux = reps["aux_mask"]
            difference = (reps["prior_prediction"] - batch["observations"]).masked_fill(~aux[:, :, None], 0)
            aux_squared += float(difference.double().square().sum())
            aux_count += int(aux.sum()) * 46
    prediction = np.concatenate(predictions)
    query_array = np.concatenate(queries)
    rows = compute_rows(prediction, arrays["target"], arrays["target_mask"], arrays["ids"], arrays["domains"])
    summary = aggregate_rows(rows)
    summary["prior_observation_mse"] = aux_squared / aux_count
    return summary, rows, prediction, query_array


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def receipt_path(unit):
    return PUBLIC / unit["unit_id"] / "source_receipt.json"


def train_unit(unit, lock, lock_sha):
    destination = PRIVATE / "runs" / unit["unit_id"]
    public = receipt_path(unit)
    if public.exists():
        receipt = read_json(public)
        if receipt["status"] == "COMPLETE" and receipt["lock_sha256"] == lock_sha:
            for path, digest in receipt["private_artifact_sha256"].items():
                if sha(destination / path) != digest:
                    raise RuntimeError("COMPLETED_UNIT_ARTIFACT_CHANGED")
            return receipt
        raise RuntimeError("FAILED_OR_PARTIAL_UNITS_NOT_AUTOMATICALLY_RETRIED")
    if destination.exists():
        raise RuntimeError("PRIVATE_PARTIAL_UNIT_MUST_NOT_BE_OVERWRITTEN")
    train = load_arrays(unit["task"], "train", lock)
    val = load_arrays(unit["task"], "val", lock)
    model = build_local(unit["arm"], unit["seed"])
    if initialization(unit["arm"], unit["seed"]) != lock["initialization"][str(unit["seed"])][unit["arm"]]:
        raise RuntimeError("INITIALIZATION_CHANGED")
    destination.mkdir(parents=True)
    torch.default_generator.manual_seed(unit["seed"])
    np.random.seed(unit["seed"])
    random.seed(unit["seed"])
    generator = torch.Generator().manual_seed(unit["seed"])
    loader = DataLoader(FeatureDataset(train), batch_size=32, shuffle=True, generator=generator,
                        num_workers=0, pin_memory=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    query_index = torch.tensor(lock["query_indices"], dtype=torch.long)
    history, orders, active, nonzero = [], [], set(), set()
    best, best_epoch, stale, updates = math.inf, 0, 0, 0
    started = time.monotonic()
    receipt = {"unit": unit, "status": "RUNNING", "lock_sha256": lock_sha,
               "optimizer_updates": 0, "inner_evaluations": 0, "outer_evaluations": 0}
    write_json(public, receipt)
    try:
        for epoch in range(1, 41):
            model.train()
            epoch_losses, future_losses, aux_losses, order = [], [], [], []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                prediction, reps = model(batch["observations"], batch["reference"], batch["cycle_mask"], batch["anchor"])
                loss, future_loss, aux_loss = losses(prediction, reps, batch, query_index)
                loss.backward()
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all():
                            raise RuntimeError("NONFINITE_GRADIENT")
                        active.add(name)
                        if parameter.grad.abs().sum() > 0:
                            nonzero.add(name)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                write_json(destination / "execution_ledger.json", {"optimizer_updates": updates,
                           "attempts": 1, "status": "RUNNING", "epoch": epoch})
                epoch_losses.append(float(loss.detach()))
                future_losses.append(float(future_loss.detach()))
                aux_losses.append(float(aux_loss.detach()))
                order.extend(train["source_index"][batch["index"].numpy()].tolist())
            validation, _, _, _ = evaluate(model, val)
            value = validation["primary_mape_percent"]
            if not math.isfinite(value):
                raise RuntimeError("NONFINITE_SELECTION_METRIC")
            history.append({"epoch": epoch, "mean_batch_total_loss": float(np.mean(epoch_losses)),
                            "mean_batch_query_mse": float(np.mean(future_losses)),
                            "mean_batch_prior_observation_mse": float(np.mean(aux_losses)),
                            "source_val_primary_mape_percent": value})
            orders.append({"epoch": epoch, "sample_count": len(order),
                           "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()})
            improved = value < best
            if improved:
                best, best_epoch, stale = value, epoch, 0
            else:
                stale += 1
            state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
            payload = {"unit": unit, "lock_sha256": lock_sha, "model": state,
                       "state_sha256": old.thash(state), "optimizer": optimizer.state_dict(),
                       "epoch": epoch, "best_epoch": best_epoch, "best": best, "stale": stale,
                       "torch_rng": torch.random.get_rng_state(), "loader_rng": generator.get_state(),
                       "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
                       "optimizer_updates": updates, "history": history, "orders": orders}
            if improved:
                save_checkpoint(destination / "selected.pt", payload)
            save_checkpoint(destination / "last.pt", payload)
            write_json(destination / "history.json", history)
            write_json(destination / "orders.json", orders)
            if epoch == 1 or epoch % 10 == 0:
                print(json.dumps({"unit": unit["unit_id"], "epoch": epoch,
                                  "source_validation_MAPE": value, "updates": updates}), flush=True)
            if stale >= 10:
                break
        selected = torch.load(destination / "selected.pt", map_location="cpu", weights_only=False)
        if selected["lock_sha256"] != lock_sha or old.thash(selected["model"]) != selected["state_sha256"]:
            raise RuntimeError("SELECTED_CHECKPOINT_IDENTITY_FAILURE")
        model.load_state_dict(selected["model"], strict=True)
        summary, rows, prediction, query = evaluate(model, val)
        restored = build_local(unit["arm"], unit["seed"])
        restored.load_state_dict(selected["model"], strict=True)
        replay_summary, _, replay_prediction, replay_query = evaluate(restored, val)
        difference = float(np.max(np.abs(prediction.astype(np.float64) - replay_prediction)))
        if not np.array_equal(query, replay_query) or difference != 0 or summary != replay_summary:
            raise RuntimeError("INDEPENDENT_CONSTRUCTION_RESTORE_FAILURE")
        valid_mask = val["target_mask"].copy()
        valid_mask[:, :100] = False
        _, legacy = old.metrics(prediction, val["target"], valid_mask, val["ids"].tolist(), val["domains"].tolist())
        discrepancy = abs(summary["primary_mape_percent"] - legacy["dataset_macro_mape_percent"])
        if discrepancy > 1e-4:
            raise RuntimeError("INDEPENDENT_NUMPY_AND_LEGACY_PRIMARY_DISAGREE")
        np.savez_compressed(destination / "source_validation_predictions.npz", prediction=prediction,
                            query=query, target=val["target"], mask=valid_mask,
                            ids=val["ids"], domains=val["domains"], anchor=val["anchor"])
        write_json(destination / "metrics_by_battery.json", rows)
        write_json(destination / "gradient_paths.json", {"active_names": sorted(active), "nonzero_names": sorted(nonzero)})
        if active != {name for name, _ in model.named_parameters()}:
            raise RuntimeError("TRAINABLE_PARAMETER_WITHOUT_GRADIENT_PATH")
        replay = {"status": "PASS", "model_reconstruction_max_abs_difference": difference,
                  "old_primary_vs_float64_difference_pp": discrepancy,
                  "scope": "same-process independent construction/load plus independent NumPy metric implementation"}
        write_json(destination / "replay.json", replay)
        write_json(destination / "execution_ledger.json", {"optimizer_updates": updates, "attempts": 1,
                   "status": "COMPLETE", "epochs": len(history)})
        receipt.update(status="COMPLETE", optimizer_updates=updates, epochs_ran=len(history),
                       selected_epoch=best_epoch, selected_state_sha256=selected["state_sha256"],
                       parameters=sum(p.numel() for p in model.parameters()),
                       active_parameters=sum(p.numel() for name, p in model.named_parameters() if name in active),
                       nonzero_gradient_parameters=sum(p.numel() for name, p in model.named_parameters() if name in nonzero),
                       source_validation=summary, replay=replay, wall_seconds=time.monotonic() - started,
                       training_order_hashes=orders,
                       private_artifact_sha256={relative_path.as_posix(): sha(destination / relative_path)
                            for relative_path in sorted(path.relative_to(destination) for path in destination.rglob("*") if path.is_file())})
        write_json(public, receipt)
        print(json.dumps({"completed": unit["unit_id"], "updates": updates,
                          "source_validation_MAPE": summary["primary_mape_percent"]}), flush=True)
        return receipt
    except Exception as error:
        receipt.update(status="FAILED", optimizer_updates=updates, epochs_ran=len(history), error_type=type(error).__name__)
        write_json(public, receipt)
        (destination / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise RuntimeError("FORMAL_UNIT_FAILED_DETAILS_RETAINED_PRIVATELY") from None


def publish(paths, message):
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.strip()
    if branch != BRANCH:
        raise RuntimeError("WRONG_PUBLICATION_BRANCH")
    approved = [relative(Path(path)) for path in paths]
    if any(not (value.startswith("results/autonomous_research_20261020/" + NAME + "/") or
                value.startswith("report/autonomous_research_20261020/" + NAME + "/")) for value in approved):
        raise RuntimeError("PUBLICATION_PATH_OUTSIDE_FIXED_AGGREGATE_ALLOWLIST")
    subprocess.run(["git", "add", "--", *approved], cwd=ROOT, check=True, capture_output=True)
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.splitlines()
    if set(staged) - set(approved):
        raise RuntimeError("UNRELATED_STAGED_FILES_REFUSED")
    subprocess.run(["git", "diff", "--cached", "--check"], cwd=ROOT, check=True, capture_output=True)
    changed = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode
    if changed == 1:
        subprocess.run(["git", "commit", "-m", message], cwd=ROOT, check=True, capture_output=True)
    elif changed != 0:
        raise RuntimeError("CANNOT_INSPECT_STAGED_PUBLICATION")
    git = ["git", "-c", "http.version=HTTP/1.1", "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2"]
    # No automatic retry or alternate route. A failed transport stops the queue.
    subprocess.run([*git, "push", REMOTE, f"HEAD:refs/heads/{BRANCH}"], cwd=ROOT, check=True, capture_output=True)
    local = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.strip()
    remote = subprocess.run([*git, "ls-remote", REMOTE, f"refs/heads/{BRANCH}"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.split()[0]
    if local != remote:
        raise RuntimeError("REMOTE_SHA_NOT_CONFIRMED")
    print(json.dumps({"published_sha": local}), flush=True)


def update_status(lock_sha):
    receipts = [read_json(receipt_path(unit)) for unit in units() if receipt_path(unit).exists()]
    completed = [item for item in receipts if item["status"] == "COMPLETE"]
    failed = [item for item in receipts if item["status"] == "FAILED"]
    status = {"status": "RUNNING", "lock_sha256": lock_sha, "completed": len(completed), "failed": len(failed),
              "P0_not_started": sum(not receipt_path(unit).exists() for unit in units() if unit["stage"] == "P0"),
              "P1_conditional_not_started": sum(not receipt_path(unit).exists() for unit in units() if unit["stage"] == "P1"),
              "optimizer_updates": sum(item["optimizer_updates"] for item in receipts),
              "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
              "inner_evaluations": 0, "outer_evaluations": 0}
    write_json(PUBLIC / "RUN_STATUS.json", status)
    return status


def gate(stage, lock, lock_sha):
    from observation_state_metrics import paired_rows
    seeds = (42,) if stage == "P0" else (42, 3407)
    comparisons = []
    for seed in seeds:
        for task in TASKS:
            matched = [unit for unit in units() if unit["task"] == task and unit["seed"] == seed]
            a, b = [read_json(PRIVATE / "runs" / unit["unit_id"] / "metrics_by_battery.json") for unit in matched]
            receipts = [read_json(receipt_path(unit)) for unit in matched]
            orders = [receipt["training_order_hashes"] for receipt in receipts]
            shared_epochs = min(map(len, orders))
            if orders[0][:shared_epochs] != orders[1][:shared_epochs]:
                raise RuntimeError("PAIRED_SOURCE_ORDER_CHANGED")
            comparison = paired_rows(a, b)
            comparisons.append({"task": dict(task), "seed": seed, **comparison})
    task_mape = [float(np.mean([item["mape_gain_pp"] for item in comparisons if item["task"] == task])) for task in TASKS]
    mean_gain = float(np.mean([item["mape_gain_pp"] for item in comparisons]))
    # Average repeated seeds inside each battery before counting improvements.
    # Cross-task occurrences are retained and never called independent cells.
    task_fractions = []
    for task in TASKS:
        arm_rows = {}
        for arm in ARMS:
            samples = [read_json(PRIVATE / "runs" / unit["unit_id"] / "metrics_by_battery.json")
                       for unit in units() if unit["task"] == task and unit["seed"] in seeds and unit["arm"] == arm]
            for sample in samples[1:]:
                paired_rows(samples[0], sample)  # Validate unchanged labels/support across seeds.
            by_seed = [{(row["domain"], row["id"]): row for row in sample} for sample in samples]
            arm_rows[arm] = {key: float(np.mean([sample[key]["mape_percent"] for sample in by_seed]))
                             for key in by_seed[0]}
        control, candidate = (arm_rows[arm] for arm in ARMS)
        domains = sorted({key[0] for key in control})
        task_fractions.append(float(np.mean([
            np.mean([candidate[key] < control[key] for key in control if key[0] == domain])
            for domain in domains])))
    fraction = float(np.mean(task_fractions))
    mae_gain = float(np.mean([item["mae_gain"] for item in comparisons]))
    tau_gain = {tau: float(np.mean([item[f"tau{tau}_mape_gain_pp"] for item in comparisons]))
                if all(item[f"tau{tau}_mape_gain_pp"] is not None for item in comparisons) else None
                for tau in (50, 100)}
    seed_gains = {str(seed): float(np.mean([item["mape_gain_pp"] for item in comparisons if item["seed"] == seed])) for seed in seeds}
    checks = {"macro_gain_at_least_0.03pp": mean_gain >= .03,
              "at_least_three_favorable_tasks": sum(value > 0 for value in task_mape) >= 3,
              "worst_task_deterioration_at_most_0.10pp": min(task_mape) >= -.10,
              "mae_nonworse": mae_gain >= 0, "tau50_nonworse": tau_gain[50] is not None and tau_gain[50] >= 0,
              "tau100_nonworse": tau_gain[100] is not None and tau_gain[100] >= 0, "majority_batteries_domain_macro": fraction > .5,
              "each_seed_positive": all(value > 0 for value in seed_gains.values())}
    result = {"stage": stage, "status": "PASS_QUALIFICATION_ONLY" if all(checks.values()) else "STOP_THIS_CONSTRUCTION",
              "lock_sha256": lock_sha, "gain_mape_percent": mean_gain, "gain_mae": mae_gain,
              "task_gains_mape_percent": task_mape, "seed_gains_mape_percent": seed_gains,
              "gain_tau_mape_percent": tau_gain, "domain_task_macro_improvement_fraction": fraction,
              "checks": checks, "comparisons": comparisons, "inner_evaluations": 0, "outer_evaluations": 0,
              "interpretation": "historically exposed source-validation, retrospective processed L; no novelty or deployment conclusion"}
    write_json(PUBLIC / f"{stage}_DECISION.json", result)
    status = update_status(lock_sha)
    status["status"] = result["status"]
    status["last_stage"] = stage
    write_json(PUBLIC / "RUN_STATUS.json", status)
    return result


def execute(stage):
    torch.set_num_threads(1)
    lock, lock_sha = verify_lock()
    if stage == "P1":
        prior = read_json(PUBLIC / "P0_DECISION.json")
        if prior["status"] != "PASS_QUALIFICATION_ONLY" or prior["lock_sha256"] != lock_sha:
            raise RuntimeError("P0_GATE_FAILED_P1_FORBIDDEN")
    for unit in [item for item in units() if item["stage"] == stage]:
        train_unit(unit, lock, lock_sha)
        update_status(lock_sha)
        publish([receipt_path(unit), PUBLIC / "RUN_STATUS.json"], f"Record {NAME} {unit['unit_id']} source completion")
        gc.collect()
    result = gate(stage, lock, lock_sha)
    publish([PUBLIC / f"{stage}_DECISION.json", PUBLIC / "RUN_STATUS.json"], f"Record {NAME} {stage} frozen gate")
    print(json.dumps({"stage": stage, "decision": result["status"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "P0", "P1"))
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare()
    else:
        try:
            execute(arguments.command)
        except Exception as error:
            PRIVATE.mkdir(parents=True, exist_ok=True)
            (PRIVATE / "queue_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(json.dumps({"queue_status": "STOPPED", "error_type": type(error).__name__,
                              "details": "retained_privately", "no_automatic_retry": True}), flush=True)
            raise SystemExit(2) from None


if __name__ == "__main__":
    main()
