"""Frozen C-native information groups; no inner/outer or legacy-L array path."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_autonomous_capacity_baselines as old
from src.models.c_raw_information_baselines import build_model

NAME = "c_raw_information_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
LOCK = PUBLIC / "EXECUTION_LOCK.json"
PARENT_LOCK = ROOT / "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
GROUPS = ("H", "HM", "HMR", "HMRD")
DIMENSIONS = {"H": 100, "HM": 310, "HMR": 400, "HMRD": 670}
TASKS = old.TASKS
SEEDS = (42, 3407)
BRANCH = "codex/autonomous-research-20261020"
REMOTE = "https://github.com/fallenplum/PCSA.git"
CONTRACT = {
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "batch_size": 32, "max_epochs": 40, "patience": 10,
    "clip_norm": 1., "device": "CPU_FP32", "threads": 1,
    "loss": "masked_128_query_encoded_capacity_MSE", "auxiliary_loss": "NONE",
    "selection": "source_val_equal_domain_battery_MAE_strict_improvement",
    "num_workers": 0, "pin_memory": False, "shuffle_seed": "formal_seed",
    "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
    "derived_constant_column_std_threshold": 1e-8,
    "original_C_scaler_unchanged": True, "derived_H_renormalized": False,
}
sha = old.sha
jwrite = old.jwrite


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def units():
    return [{"unit_id": f"{task}__{group}__seed{seed}", "task": task,
             "group": group, "seed": seed}
            for task in TASKS for seed in SEEDS for group in GROUPS]


def private_run(unit):
    return PRIVATE / "runs" / unit["unit_id"]


def receipt_path(unit):
    return PUBLIC / unit["unit_id"] / "source_receipt.json"


def derived_scaler(train_features):
    value = np.asarray(train_features)
    if value.dtype != np.float32 or value.ndim != 2 or value.shape[1] != 670 or len(value) < 2:
        raise RuntimeError("EXPECTED_FINITE_TRAIN_N_670_FP32")
    if not np.isfinite(value).all():
        raise RuntimeError("NONFINITE_DERIVED_FEATURE")
    mean = value.astype(np.float64).mean(0)
    std = value.astype(np.float64).std(0)
    keep = std > 1e-8
    # H remains the exact upstream source-standardized capacity history.
    mean[:100], std[:100] = 0., 1.
    std[~keep] = 1.
    if not keep[:100].any():
        raise RuntimeError("ALL_HISTORY_COLUMNS_SOURCE_CONSTANT")
    return {"mean": mean, "std": std, "keep": keep}


def apply_scaler(features, scaler):
    value = np.asarray(features)
    if value.ndim != 2 or value.shape[1] != 670 or value.dtype != np.float32 or not np.isfinite(value).all():
        raise RuntimeError("WRONG_DERIVED_FEATURE_SCHEMA")
    return ((value.astype(np.float64) - scaler["mean"]) / scaler["std"]).astype(np.float32)


def initial_identity(input_dim, seed):
    model = build_model(int(input_dim), int(seed))
    return {"state_sha256": old.state_sha(model.state_dict()),
            "head_sha256": old.state_sha(model.common_head.state_dict()),
            "structure_sha256": hashlib.sha256(json.dumps([(key, list(value.shape), str(value.dtype))
                                 for key, value in model.state_dict().items()]).encode()).hexdigest(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "input_dim": model.input_dim, "hidden_width": model.width}


def verify_lock():
    lock = read(LOCK)
    if (lock.get("status") != "FROZEN_SOURCE_C_RAW_INFORMATION" or
            lock.get("contract") != CONTRACT or lock.get("units") != units()):
        raise RuntimeError("WRONG_CHANGED_INFORMATION_LOCK")
    if sha(PARENT_LOCK) != lock["parent_lock_sha256"]:
        raise RuntimeError("PARENT_C_LOCK_CHANGED")
    old.verify_lock()
    for name, digest in lock["code_sha256"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != digest:
            raise RuntimeError("FROZEN_INFORMATION_SOURCE_CHANGED")
    for name, digest in lock["upstream_binding_sha256"].items():
        if sha(upstream_bindings()[name]) != digest:
            raise RuntimeError("UPSTREAM_C_BINDING_CHANGED")
    if sha(REPORT / "PROTOCOL.md") != lock["protocol_sha256"]:
        raise RuntimeError("INFORMATION_PROTOCOL_CHANGED")
    if sha(REPORT / "ENGINEERING_ACCEPTANCE.json") != lock["acceptance_sha256"]:
        raise RuntimeError("INFORMATION_ENGINEERING_ACCEPTANCE_CHANGED")
    return lock, sha(LOCK)


def upstream_bindings():
    upstream = ROOT.parent / "_hcld_observation_dynamics_worktree"
    return {
        "execution_lock": upstream / "configs/HCLD_EXECUTION_LOCK.json",
        "private_original_data_contract": upstream / "report/hcld_v1/DATA_CONTRACT.json",
        "public_data_contract": upstream / "report/hcld_v1/DATA_CONTRACT.PUBLIC.json",
        "prefix_acceptance": upstream / "report/hcld_v1/P0_PREFIX_CHECKS.json",
        "point_provenance": old.DEFAULT_DATA_ROOT / "PROVENANCE_MANIFEST.json",
        "source_transform": upstream / "scripts/hcld_data.py",
        "source_preparation": upstream / "scripts/prepare_hcld.py",
    }


def load_unit_data(lock, unit):
    if unit not in units() or unit not in lock["units"]:
        raise RuntimeError("UNREGISTERED_TASK_OR_SOURCE_UNIT")
    task = next(item for item in lock["input_manifest"] if item["task"] == unit["task"])
    for filename, key in (("derived_scaler.npz", "derived_scaler_sha256"),
                          ("original_C_scaler.json", "original_C_scaler_sha256")):
        if sha(PRIVATE / "data" / unit["task"] / filename) != task[key]:
            raise RuntimeError("LOCKED_LOCAL_SCALER_COPY_CHANGED")
    columns = np.asarray(task["group_columns"][unit["group"]], dtype=np.int64)
    output = []
    for role in ("train", "val"):
        path = PRIVATE / "data" / unit["task"] / f"{role}.npz"
        if sha(path) != task["roles"][role]["sha256"]:
            raise RuntimeError("DERIVED_SOURCE_CACHE_CHANGED")
        with np.load(path, allow_pickle=False) as pack:
            value = {key: pack[key] for key in old.ALLOWED_ARRAYS}
            features = pack["features"]
        old.validate_source(value, task["roles"][role]["count"])
        if features.shape != (len(value["S"]), 670) or not np.isfinite(features).all():
            raise RuntimeError("DERIVED_MATRIX_SHAPE_OR_FINITE_FAILURE")
        value["S"] = np.ascontiguousarray(features[:, columns], dtype=np.float32)
        value["role"] = "source-train" if role == "train" else "source-val"
        output.append(value)
    if set(output[0]["ids"].tolist()) & set(output[1]["ids"].tolist()):
        raise RuntimeError("TRAIN_VALIDATION_BATTERY_OVERLAP")
    return tuple(output)


def build_for_unit(lock, unit):
    if unit not in units() or unit not in lock["units"]:
        raise RuntimeError("UNREGISTERED_MODEL_UNIT")
    expected = lock["initialization"][unit["task"]][unit["group"]][str(unit["seed"])]
    if initial_identity(expected["input_dim"], unit["seed"]) != expected:
        raise RuntimeError("INFORMATION_MODEL_INITIALIZATION_CHANGED")
    return build_model(expected["input_dim"], unit["seed"])


def publish(paths, message):
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    if branch != BRANCH:
        raise RuntimeError("WRONG_INFORMATION_PUBLICATION_BRANCH")
    names = [Path(path).relative_to(ROOT).as_posix() for path in paths]
    prefix = "results/autonomous_research_20261020/" + NAME + "/"
    if any(not name.startswith(prefix) or name.endswith((".pt", ".npz", ".pkl")) for name in names):
        raise RuntimeError("INFORMATION_PUBLICATION_ALLOWLIST_REFUSED")
    subprocess.run(["git", "add", "--", *names], cwd=ROOT, check=True, capture_output=True)
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.splitlines()
    if set(staged) - set(names):
        raise RuntimeError("UNRELATED_STAGED_INFORMATION_FILES")
    subprocess.run(["git", "diff", "--cached", "--check"], cwd=ROOT, check=True, capture_output=True)
    changed = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode
    if changed == 1:
        subprocess.run(["git", "commit", "-m", message], cwd=ROOT, check=True, capture_output=True)
    elif changed != 0:
        raise RuntimeError("CANNOT_INSPECT_INFORMATION_PUBLICATION")
    git = ["git", "-c", "http.version=HTTP/1.1", "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2"]
    subprocess.run([*git, "push", REMOTE, f"HEAD:refs/heads/{BRANCH}"], cwd=ROOT, check=True, capture_output=True)
    local = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    remote = subprocess.run([*git, "ls-remote", REMOTE, f"refs/heads/{BRANCH}"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.split()[0]
    if remote != local:
        raise RuntimeError("INFORMATION_REMOTE_SHA_NOT_VERIFIED")
    print(json.dumps({"published_sha": local}), flush=True)
