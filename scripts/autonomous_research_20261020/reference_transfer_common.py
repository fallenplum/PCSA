"""Frozen source-domain reference transfer: inputs, label roles and identities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).parent)]
import run_autonomous_capacity_baselines as old
import prepare_reference_context_inputs as qualified
from src.models.c_raw_information_baselines.model import build_model

NAME = "reference_transfer_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
LOCK = PUBLIC / "EXECUTION_LOCK.json"
GROUPS = ("H", "H_STRONG", "HM", "HMR")
SEEDS = (42, 3407)
TASKS = old.TASKS
RIDGE_ALPHAS = old.RIDGE_ALPHAS
sha, jwrite = old.sha, old.jwrite
CONTRACT = {"optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
            "batch_size": 32, "max_epochs": 40, "patience": 10, "clip_norm": 1.,
            "device": "CPU_FP32", "threads_per_worker": 1, "max_workers": 4,
            "loss": "masked_128_query_encoded_capacity_MSE",
            "selection": "nonheld_source_validation_equal_domain_battery_MAE_strict_improvement",
            "query_count": 128, "history_points_excluded_from_training_scoring": 100,
            "ridge_alphas": list(RIDGE_ALPHAS), "ridge_objective": "mean_squared_residual_plus_alpha_L2_unpenalized_intercept",
            "ridge_selection": "per_fold_nonheld_selection_MAE_ascending_alpha_tie",
            "mask_inactive_fit_columns_to_zero_all_groups": True,
            "input_width": {"H": 400, "H_STRONG": 100, "HM": 400, "HMR": 400, "RIDGE_GRID": 100},
            "automatic_retries": 0, "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
            "neural_fits": 256, "ridge_fits": 160, "execution_units": 288,
            "input_scaler_refits": 0, "inner_outer_evaluations": 0,
            "held_labels_available_to_training": False}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def runtime_environment():
    import torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "numeric_device_contract": "CPU_FP32_no_AMP"}


def source_paths():
    names = ("scripts/autonomous_research_20261020/reference_transfer_common.py",
             "scripts/autonomous_research_20261020/prepare_reference_transfer.py",
             "tests/test_reference_transfer_data.py",
             "scripts/autonomous_research_20261020/run_reference_transfer.py",
             "tests/test_reference_transfer_runner.py",
             "scripts/autonomous_research_20261020/finalize_reference_transfer.py",
             "tests/test_reference_transfer_finalizer.py",
             "scripts/autonomous_research_20261020/reference_transfer_analysis.py",
             "tests/test_reference_transfer_analysis.py",
             "scripts/run_autonomous_capacity_baselines.py",
             "src/models/c_raw_information_baselines/model.py")
    return {name: ROOT / name for name in names}


def review_paths():
    return {name: REPORT / name for name in ("PROTOCOL.md", "ENERGY_PROTOCOL_REVIEW.md", "METHOD_PROTOCOL_REVIEW.md")}


def input_paths():
    return {"read_lock": qualified.PUBLIC / "READ_LOCK.json", "inputs_ready": qualified.PUBLIC / "INPUTS_READY.json",
            "verification": qualified.PUBLIC / "INPUT_VERIFICATION.json",
            "read_manifest": qualified.PRIVATE / "READ_MANIFEST.json",
            "artifact_manifest": qualified.PRIVATE / "ARTIFACT_MANIFEST.json", "done": qualified.PRIVATE / "DONE.json"}


def verified_inputs(check_artifacts=False):
    paths = input_paths()
    lock, ready, verification, manifest, artifacts, done = (read(paths[key]) for key in
            ("read_lock", "inputs_ready", "verification", "read_manifest", "artifact_manifest", "done"))
    if (lock.get("status") != "FROZEN_REFERENCE_CONTEXT_PREFIX_READ_PLAN" or
            ready.get("status") != "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION" or
            verification.get("status") != "PASS_SAVED_PREFIX_INPUT_VERIFICATION"):
        raise RuntimeError("PREFIX_INPUT_QUALIFICATION_NOT_COMPLETE_PASS")
    if (sha(paths["read_lock"]) != ready["read_lock_sha256"] or
            sha(paths["read_manifest"]) != lock["private_read_manifest_sha256"] or
            sha(paths["artifact_manifest"]) != ready["private_artifact_manifest_sha256"] or
            done["inputs_ready_sha256"] != sha(paths["inputs_ready"]) or
            done["artifact_manifest_sha256"] != sha(paths["artifact_manifest"]) or
            verification["inputs_ready_sha256"] != sha(paths["inputs_ready"]) or
            verification["read_lock_sha256"] != ready["read_lock_sha256"] or
            lock["identity"] != ready["identity"] or qualified.identity() != lock["identity"]):
        raise RuntimeError("PREFIX_QUALIFICATION_HASH_CHAIN_CHANGED")
    parent, parent_sha = qualified.verified_parent()
    if parent_sha != lock["parent_lock_sha256"] or parent["source_contract_binding_sha256"] != lock["source_contract_binding_sha256"]:
        raise RuntimeError("ORIGINAL_C_PARENT_BINDING_CHANGED")
    folds = manifest["folds"]
    if (len(folds) != 32 or [f["fold_id"] for f in folds] != [f"F{i:03d}" for i in range(1, 33)] or
            ready["fold_count"] != 32 or verification["verified_folds"] != 32 or
            verification["verified_artifact_hashes"] != 160):
        raise RuntimeError("EXACT_VERIFIED_32_FOLDS_REQUIRED")
    summaries = {f["fold_id"]: f for f in artifacts["folds"]}
    if len(summaries) != 32 or artifacts["consumption"] != ready["consumption"]:
        raise RuntimeError("PREFIX_ARTIFACT_MANIFEST_CHANGED")
    for fold in folds:
        item = summaries[fold["fold_id"]]
        if (item["roles"] != fold["roles"] or item["task"] != fold["task"] or item["held_domain"] != fold["held_domain"] or
                item["membership_sha256"] != qualified.digest(fold["roles"])):
            raise RuntimeError("QUALIFIED_FOLD_MEMBERSHIP_CHANGED")
        if check_artifacts:
            for name, expected in item["artifacts_sha256"].items():
                if Path(name).name != name or sha(qualified.PRIVATE / "data" / fold["fold_id"] / name) != expected:
                    raise RuntimeError("QUALIFIED_INPUT_ARTIFACT_CHANGED")
    return manifest, artifacts, {key: sha(path) for key, path in paths.items()}


def units(folds=None):
    if folds is None:
        folds = read(input_paths()["read_manifest"])["folds"]
    output = []
    for fold in folds:
        base = {key: fold[key] for key in ("fold_id", "task", "held_domain")}
        for seed in SEEDS:
            for group in GROUPS:
                output.append({**base, "unit_id": f"{fold['fold_id']}__{group}__seed{seed}",
                               "kind": "MLP", "group": group, "seed": seed})
        output.append({**base, "unit_id": f"{fold['fold_id']}__RIDGE_GRID", "kind": "RIDGE_GRID", "group": "H"})
    return output


def private_run(unit):
    if Path(unit["unit_id"]).name != unit["unit_id"]:
        raise RuntimeError("UNSAFE_UNIT_ID")
    return PRIVATE / "runs" / unit["unit_id"]


def receipt_path(unit):
    return PUBLIC / private_run(unit).name / "source_receipt.json"


def initial_identity(group, seed):
    model = build_model(100 if group == "H_STRONG" else 400, seed)
    return {"input_dim": model.input_dim, "hidden_width": model.width,
            "parameters": sum(p.numel() for p in model.parameters()),
            "state_sha256": old.state_sha(model), "head_sha256": old.state_sha(model.common_head.state_dict()),
            "structure_sha256": hashlib.sha256(json.dumps([(k, list(v.shape), str(v.dtype)) for k, v in model.state_dict().items()]).encode()).hexdigest()}


def verify_lock(require_data=True):
    lock = read(LOCK)
    if lock.get("status") != "FROZEN_REFERENCE_TRANSFER_SOURCE_DOMAIN_HELD" or lock.get("contract") != CONTRACT:
        raise RuntimeError("WRONG_OR_CHANGED_REFERENCE_TRANSFER_LOCK")
    if lock.get("environment") != runtime_environment():
        raise RuntimeError("REFERENCE_TRANSFER_RUNTIME_ENVIRONMENT_CHANGED")
    manifest, _, binding = verified_inputs()
    if lock.get("units") != units(manifest["folds"]) or len(lock["units"]) != 288 or lock.get("input_qualification_sha256") != binding:
        raise RuntimeError("EXECUTION_MATRIX_OR_INPUT_QUALIFICATION_CHANGED")
    for name, path in source_paths().items():
        if sha(path) != lock["code_sha256"].get(name):
            raise RuntimeError("REFERENCE_TRANSFER_SOURCE_CHANGED")
    if set(lock["code_sha256"]) != set(source_paths()):
        raise RuntimeError("SOURCE_ALLOWLIST_CHANGED")
    for name, path in review_paths().items():
        if sha(path) != lock["review_sha256"].get(name):
            raise RuntimeError("REFERENCE_TRANSFER_REVIEW_CHANGED")
    if sha(REPORT / "ENGINEERING_ACCEPTANCE.json") != lock["acceptance_sha256"]:
        raise RuntimeError("REFERENCE_TRANSFER_ACCEPTANCE_CHANGED")
    if sha(PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json") != lock["private_label_read_manifest_sha256"]:
        raise RuntimeError("SOURCE_LABEL_READ_MANIFEST_CHANGED")
    if require_data:
        data_ready(lock, sha(LOCK))
    return lock, sha(LOCK)


def data_ready(lock, lock_sha):
    path = PUBLIC / "DATA_READY.json"
    ready = read(path)
    if (ready.get("status") != "READY_REFERENCE_TRANSFER_SOURCE_LABELS" or ready.get("lock_sha256") != lock_sha or
            ready.get("private_label_manifest_sha256") != lock["private_label_read_manifest_sha256"] or
            sha(PRIVATE / "LABEL_ARTIFACT_MANIFEST.json") != ready["private_artifact_manifest_sha256"]):
        raise RuntimeError("SOURCE_LABELS_NOT_READY_OR_CHANGED")
    if read(PRIVATE / "DATA_READY_PUBLICATION.json").get("sha256") != sha(path):
        raise RuntimeError("DATA_READY_NOT_PUBLISHED")
    done = read(PRIVATE / "PREPARATION_DONE.json")
    if done.get("data_ready_sha256") != sha(path) or done.get("lock_sha256") != lock_sha:
        raise RuntimeError("LABEL_PREPARATION_DONE_CHANGED")
    return ready


def registered_fold(lock, unit):
    if unit not in lock["units"]:
        raise RuntimeError("UNREGISTERED_REFERENCE_TRANSFER_UNIT")
    for name in ("read_manifest", "artifact_manifest"):
        if sha(input_paths()[name]) != lock["input_qualification_sha256"][name]:
            raise RuntimeError("QUALIFIED_SOURCE_METADATA_CHANGED")
    manifest = read(input_paths()["read_manifest"])
    matches = [fold for fold in manifest["folds"] if fold["fold_id"] == unit["fold_id"]]
    if len(matches) != 1 or any(matches[0][key] != unit[key] for key in ("task", "held_domain")):
        raise RuntimeError("UNREGISTERED_OR_WRONG_SOURCE_FOLD")
    return matches[0], manifest


def arm_features(values, keep, unit):
    if keep.shape != (400,) or keep.dtype != np.bool_:
        raise RuntimeError("FIT_COLUMN_KEEP_SCHEMA_CHANGED")
    if unit["kind"] == "RIDGE_GRID" or unit["group"] == "H_STRONG":
        result = values["S"].copy()
        result[:, ~keep[:100]] = 0
    else:
        result = values["features400"].copy()
        width = {"H": 100, "HM": 310, "HMR": 400}[unit["group"]]
        result[:, width:] = 0
        result[:, ~keep] = 0
    return np.ascontiguousarray(result, dtype=np.float32)


def load_inputs(lock, unit, role):
    if role not in ("fit", "selection", "held"):
        raise RuntimeError("REGISTERED_FOLD_INPUT_ROLE_REQUIRED")
    fold, manifest = registered_fold(lock, unit)
    artifacts = read(input_paths()["artifact_manifest"])
    item = next(f for f in artifacts["folds"] if f["fold_id"] == fold["fold_id"])
    directory = qualified.PRIVATE / "data" / fold["fold_id"]
    for name in (f"{role}_inputs.npz", "derived_scaler.npz", "source_scaler.json"):
        if sha(directory / name) != item["artifacts_sha256"][name]:
            raise RuntimeError("QUALIFIED_FOLD_INPUT_OR_SCALER_CHANGED")
    with np.load(directory / f"{role}_inputs.npz", allow_pickle=False) as pack:
        if set(pack.files) != set(qualified.INPUT_FIELDS):
            raise RuntimeError("FUTURE_OR_EXTRA_INPUT_FIELD")
        values = {key: pack[key].copy() for key in qualified.INPUT_FIELDS}
    n = len(fold["roles"][role])
    for key, shape in {"S": (n, 100), "features400": (n, 400), "soh_encoded": (n, 100), "z100": (n,)}.items():
        if values[key].shape != shape or values[key].dtype != np.float32 or not np.isfinite(values[key]).all():
            raise RuntimeError("FOLD_INPUT_SHAPE_DTYPE_OR_FINITE_CHANGED")
    if (values["ids"].tolist() != fold["roles"][role] or values["domains"].tolist() !=
            [manifest["source_cells"][uid]["domain"] for uid in fold["roles"][role]] or
            not np.array_equal(values["S"], values["features400"][:, :100]) or
            not np.array_equal(values["z100"], values["soh_encoded"][:, 99])):
        raise RuntimeError("FOLD_INPUT_ID_DOMAIN_HISTORY_OR_ANCHOR_CHANGED")
    with np.load(directory / "derived_scaler.npz", allow_pickle=False) as pack:
        keep = pack["keep"].copy()
    values["S"] = arm_features(values, keep, unit)
    del values["features400"]
    values["role"] = {"fit": "source-train", "selection": "source-val", "held": "source-held-inputs"}[role]
    return values


def read_label_packs(lock, unit, role):
    if role not in ("fit", "selection"):
        raise RuntimeError("HELD_LABELS_FORBIDDEN_IN_TRAINING_DATA_API")
    fold, manifest = registered_fold(lock, unit)
    ready = data_ready(lock, sha(LOCK))
    path = PRIVATE / "labels" / fold["fold_id"] / f"{role}_labels.npz"
    item = ready["folds"][fold["fold_id"]][role]
    if sha(path) != item["sha256"]:
        raise RuntimeError("PREPARED_SOURCE_LABEL_ARTIFACT_CHANGED")
    with np.load(path, allow_pickle=False) as pack:
        if set(pack.files) != {"target", "mask", "ids", "domains"}:
            raise RuntimeError("UNREGISTERED_PREPARED_LABEL_FIELDS")
        values = {key: pack[key].copy() for key in ("target", "mask", "ids", "domains")}
    n = len(fold["roles"][role])
    if (values["target"].shape != values["mask"].shape or values["target"].shape != (n, 5000) or
            values["target"].dtype != np.float32 or values["mask"].dtype != np.bool_ or
            not np.isfinite(values["target"][values["mask"]]).all() or
            values["ids"].tolist() != fold["roles"][role] or values["domains"].tolist() !=
            [manifest["source_cells"][uid]["domain"] for uid in fold["roles"][role]]):
        raise RuntimeError("PREPARED_LABEL_SUPPORT_SCHEMA_OR_ID_CHANGED")
    return values


def load_unit_data(lock, unit):
    output = []
    for role in ("fit", "selection"):
        values, labels = load_inputs(lock, unit, role), read_label_packs(lock, unit, role)
        if not np.array_equal(values["ids"], labels["ids"]) or not np.array_equal(values["domains"], labels["domains"]):
            raise RuntimeError("INPUT_LABEL_ORDER_DISAGREES")
        values.update(target=labels["target"], mask=labels["mask"])
        output.append(values)
    return tuple(output)


def load_held_inputs(lock, unit):
    return load_inputs(lock, unit, "held")


def load_held_labels_after_barrier(lock, fold_id, counts=None):
    barrier_path = PUBLIC / "SOURCE_COMPLETION.json"
    barrier = read(barrier_path)
    if (barrier.get("status") != "COMPLETE_288_UNITS_416_FITS_UNSCORED" or
            barrier.get("lock_sha256") != sha(LOCK) or
            read(PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json").get("sha256") != sha(barrier_path)):
        raise RuntimeError("PUBLISHED_ALL_UNIT_BARRIER_REQUIRED_BEFORE_HELD_LABELS")
    manifest_path = PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json"
    if sha(manifest_path) != lock["private_label_read_manifest_sha256"]:
        raise RuntimeError("HELD_LABEL_SOURCE_MANIFEST_CHANGED")
    manifest = read(manifest_path)
    matches = [fold for fold in manifest["folds"] if fold["fold_id"] == fold_id]
    if len(matches) != 1:
        raise RuntimeError("UNREGISTERED_HELD_LABEL_FOLD")
    fold = matches[0]
    rows = []
    for uid in fold["roles"]["held"]:
        cell = manifest["source_cells"][uid]
        if {"task": fold["task"], "original_role": "train"} not in cell["roles"] or cell["domain"] != fold["held_domain"]:
            raise RuntimeError("HELD_LABEL_NOT_ORIGINAL_SOURCE_TRAIN")
        path = (qualified.SOURCE_ROOT / cell["target_path"]).resolve()
        expected = (qualified.SOURCE_ROOT / "private_cells" / hashlib.sha256(uid.encode()).hexdigest() / "source_target.npz").resolve()
        if path != expected or not path.is_relative_to(qualified.SOURCE_ROOT.resolve()) or sha(path) != cell["target_sha256"]:
            raise RuntimeError("HELD_SOURCE_TARGET_PATH_OR_HASH_CHANGED")
        if counts is not None:
            counts["target_file_open_attempts"] += 1
        with np.load(path, allow_pickle=False) as pack:
            row = {}
            for name in ("target", "mask"):
                row[name] = pack[name].copy()
                if counts is not None:
                    counts["source_target_arrays_decoded"][name] += 1
        if (row["target"].shape != (5000,) or row["target"].dtype != np.float32 or
                row["mask"].shape != (5000,) or row["mask"].dtype != np.bool_ or
                not np.isfinite(row["target"][row["mask"]]).all()):
            raise RuntimeError("HELD_SOURCE_TARGET_SCHEMA_OR_SUPPORT_CHANGED")
        rows.append(row)
    return {"target": np.stack([row["target"] for row in rows]), "mask": np.stack([row["mask"] for row in rows]),
            "ids": np.asarray(fold["roles"]["held"], dtype=str),
            "domains": np.asarray([manifest["source_cells"][uid]["domain"] for uid in fold["roles"]["held"]], dtype=str)}


def build_for_unit(lock, unit):
    if unit not in lock["units"] or unit["kind"] != "MLP":
        raise RuntimeError("REGISTERED_MLP_UNIT_REQUIRED")
    expected = lock["initialization"][unit["group"]][str(unit["seed"])]
    if initial_identity(unit["group"], unit["seed"]) != expected:
        raise RuntimeError("REFERENCE_TRANSFER_MODEL_INITIALIZATION_CHANGED")
    return build_model(expected["input_dim"], unit["seed"])


def publish(paths, message):
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if branch != "codex/autonomous-research-20261020":
        raise RuntimeError("WRONG_PUBLICATION_BRANCH")
    names = [Path(path).resolve().relative_to(ROOT.resolve()).as_posix() for path in paths]
    prefix = "results/autonomous_research_20261020/reference_transfer_v1/"
    if not names or any(not name.startswith(prefix) or Path(name).suffix not in (".json", ".csv") for name in names):
        raise RuntimeError("REFERENCE_PUBLICATION_ALLOWLIST_REFUSED")
    subprocess.run(["git", "add", "--", *names], cwd=ROOT, check=True, capture_output=True)
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    if set(staged) - set(names):
        raise RuntimeError("UNRELATED_STAGED_FILES")
    subprocess.run(["git", "diff", "--cached", "--check"], cwd=ROOT, check=True, capture_output=True)
    changed = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode
    if changed == 1:
        subprocess.run(["git", "commit", "-m", message], cwd=ROOT, check=True, capture_output=True)
    elif changed != 0:
        raise RuntimeError("CANNOT_INSPECT_PUBLICATION")
    git = ["git", "-c", "http.version=HTTP/1.1", "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2"]
    remote = "https://github.com/fallenplum/PCSA.git"
    branch = "codex/autonomous-research-20261020"
    subprocess.run([*git, "push", remote, f"HEAD:refs/heads/{branch}"], cwd=ROOT, check=True, capture_output=True)
    local = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    published = subprocess.run([*git, "ls-remote", remote, f"refs/heads/{branch}"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()[0]
    if local != published:
        raise RuntimeError("REMOTE_PUBLICATION_SHA_NOT_VERIFIED")
    return local
