"""Metadata-first access and frozen C-v1 encoder feature qualification.

Importing this module does not construct a model or read any research arrays.
``plan_inputs`` only hashes registered files. ``qualify`` requires a published
plan authorization before it may decode the explicitly registered source data.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = "c_v1_head_controls_20261027"
SCHEMA = "C_V1_FROZEN_ENCODER_HEAD_INPUT_PLAN_V1"
OLD_LOCK_RELATIVE = "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
OLD_LOCK_SHA256 = "488bb6e304fe26d88ffda3ada9aa828f3848f80f78e279c9084f064d9bcb2a54"
OLD_PUBLIC = "results/autonomous_research_20261020/baselines"
OLD_PRIVATE = ".cache/autonomous_research_20261020/baselines"
MODEL_SOURCE = "src/models/autonomous_capacity_baselines/model.py"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407)
SOURCE_KEYS = ("S", "soh_encoded", "z100", "target", "mask", "ids", "domains")
REPLAY_KEYS = ("queries", "ids", "query_positions")
FEATURE_KEYS = ("H", "z100", "target", "original_mask", "ids", "domains",
                "soh_encoded", "query_positions")
REPLAY_ABSOLUTE_TOLERANCE = 1e-6
ENCODER_PREFIXES = ("input_projection.", "layers.")


def require(value: Any, reason: str) -> None:
    if not value:
        raise RuntimeError(reason)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _inside(root: Path, relative: str) -> Path:
    require(isinstance(relative, str) and relative and "\\" not in relative,
            "NORMALIZED_RELATIVE_INPUT_PATH_REQUIRED")
    rel = Path(relative)
    require(not rel.is_absolute() and ":" not in relative and ".." not in rel.parts,
            "RELATIVE_INPUT_PATH_ESCAPE")
    resolved_root = Path(root).resolve()
    resolved = (resolved_root / rel).resolve()
    require(resolved.is_relative_to(resolved_root), "RESOLVED_INPUT_PATH_ESCAPE")
    return resolved


def runtime_environment() -> dict:
    return {"python": platform.python_version(), "numpy": importlib.metadata.version("numpy"),
            "torch": importlib.metadata.version("torch")}


def encoder_units() -> list[dict]:
    return [{"task": task, "seed": seed, "encoder_id": f"{task}__seed{seed}",
             "old_unit_id": f"{task}__SOH_TRANSFORMER__seed{seed}"}
            for task in TASKS for seed in SEEDS]


def _input_entry(namespace: str, kind: str, relative_path: str, expected_sha: str,
                 root: Path, **fields: Any) -> dict:
    target = _inside(root, relative_path)
    require(target.is_file() and file_sha256(target) == expected_sha,
            "REGISTERED_INPUT_CONTENT_CHANGED:" + kind)
    return dict(namespace=namespace, kind=kind, relative_path=relative_path,
                sha256=expected_sha, **fields)


def plan_inputs(source_root: Path, data_root: Path) -> dict:
    """Hash exact old checkpoint/val-query/source roles; decode no arrays/weights.

    Returned paths are relative to the SOURCE_RESEARCH or C_V1 namespace. The
    caller keeps actual root paths private and publishes this metadata first.
    """
    source_root, data_root = Path(source_root).resolve(), Path(data_root).resolve()
    old_path = _inside(source_root, OLD_LOCK_RELATIVE)
    require(old_path.is_file() and file_sha256(old_path) == OLD_LOCK_SHA256,
            "FROZEN_C_V1_SOURCE_LOCK_CHANGED")
    old = read_json(old_path)
    require(old.get("status") == "FROZEN_READY_SOURCE_ONLY_CAPACITY_BASELINES" and
            old.get("source_root_alias") == "HCLD_C_V1" and old.get("seeds") == list(SEEDS),
            "WRONG_OLD_C_V1_SOURCE_CONTRACT")
    require([entry["name"] for entry in old["tasks"]] == list(TASKS), "OLD_SOURCE_TASKS_CHANGED")
    require(runtime_environment() == old["environment"], "OLD_BASELINE_RUNTIME_ENVIRONMENT_CHANGED")
    completion_rel = OLD_PUBLIC + "/SOURCE_COMPLETION.json"
    completion_path = _inside(source_root, completion_rel)
    completion = read_json(completion_path)
    require(completion.get("status") == "COMPLETE_SOURCE_ONLY_STOP" and
            completion.get("lock_sha256") == OLD_LOCK_SHA256,
            "OLD_SOURCE_COMPLETION_REQUIRED")
    source_code = dict(old["source_code_sha256"])
    for name, expected in source_code.items():
        require(file_sha256(_inside(source_root, name)) == expected, "OLD_FROZEN_SOURCE_CODE_CHANGED")
    require(MODEL_SOURCE in source_code and file_sha256(ROOT / MODEL_SOURCE) == source_code[MODEL_SOURCE],
            "CURRENT_OLD_MODEL_IMPLEMENTATION_CHANGED")
    inputs, evidence, receipts = [], {}, {}
    for entry in old["tasks"]:
        task = entry["name"]
        for role in ("train", "val", "scaler", "manifest"):
            expected_relative = f"{task}/{role}." + ("npz" if role in ("train", "val") else "json")
            require(entry[role]["path"] == expected_relative, "SOURCE_ROLE_PATH_CHANGED")
            extra = {"task": task, "decoded_fields": list(SOURCE_KEYS) if role in ("train", "val") else []}
            if role in ("train", "val"):
                extra["count"] = int(entry[role]["count"])
            inputs.append(_input_entry("C_V1", role, expected_relative, entry[role]["sha256"],
                                       data_root, **extra))
    for unit in encoder_units():
        old_unit = unit["old_unit_id"]
        receipt_rel = f"{OLD_PUBLIC}/{old_unit}/source_receipt.json"
        receipt_path = _inside(source_root, receipt_rel)
        receipt_sha = file_sha256(receipt_path)
        require(completion["source_receipt_sha256"].get(old_unit) == receipt_sha,
                "OLD_ENCODER_RECEIPT_NOT_BOUND_TO_COMPLETION")
        receipt = read_json(receipt_path)
        expected_initial = old["model_initialization"][unit["task"]]["SOH_TRANSFORMER"][str(unit["seed"])]
        if isinstance(expected_initial, dict):
            expected_initial = expected_initial.get("state_sha256", expected_initial.get("sha256"))
        require(receipt.get("status") == "COMPLETE" and receipt.get("arm") == "SOH_TRANSFORMER" and
                receipt.get("unit_id") == old_unit and receipt.get("task") == unit["task"] and
                receipt.get("seed") == unit["seed"] and receipt.get("lock_sha256") == OLD_LOCK_SHA256 and
                receipt.get("trainable_parameters") == 108416 and
                receipt.get("initial_state_sha256") == expected_initial and
                receipt.get("checkpoint_replay_max_query_difference") == 0.,
                "OLD_SELECTED_ENCODER_IDENTITY_CHANGED")
        evidence[receipt_rel] = receipt_sha
        receipts[unit["encoder_id"]] = {
            "selected_epoch": int(receipt["selected_epoch"]),
            "selected_model_state_sha256": receipt["selected_state_sha256"],
            "initial_state_sha256": receipt["initial_state_sha256"],
            "completed_epochs": int(receipt["completed_epochs"]),
            "old_optimizer_updates": int(receipt["attempt"]["optimizer_updates"]),
        }
        for kind, filename, fields in (
            ("selected_checkpoint", "selected.pt", []),
            ("selected_val_query_replay", "selected_source_val_predictions_labels_masks.npz", list(REPLAY_KEYS)),
        ):
            relative = f"{OLD_PRIVATE}/{old_unit}/{filename}"
            inputs.append(_input_entry("SOURCE_RESEARCH", kind, relative,
                receipt["private_artifact_sha256"][filename], source_root,
                task=unit["task"], seed=unit["seed"], encoder_id=unit["encoder_id"], decoded_fields=fields))
    require(len(inputs) == 32, "EXACT_32_QUALIFICATION_INPUTS_REQUIRED")
    return {
        "schema": SCHEMA, "status": "PLANNED_METADATA_ONLY_NO_ARRAYS_DECODED", "stage": STAGE,
        "source_lock": {"relative_path": OLD_LOCK_RELATIVE, "sha256": OLD_LOCK_SHA256},
        "source_completion": {"relative_path": completion_rel, "sha256": file_sha256(completion_path)},
        "source_evidence": evidence, "source_code_sha256": source_code,
        "qualification_source_sha256": {
            "scripts/c_v1_head_controls_20261027/data.py": file_sha256(Path(__file__)),
            MODEL_SOURCE: file_sha256(ROOT / MODEL_SOURCE),
        },
        "environment": runtime_environment(), "tasks": list(TASKS), "seeds": list(SEEDS),
        "encoder_units": encoder_units(), "old_selected_models": receipts, "inputs": inputs,
        "query_replay_absolute_tolerance": REPLAY_ABSOLUTE_TOLERANCE,
        "runtime": {"device": "cpu", "dtype": "float32", "batch_size": 32, "torch_threads": 1,
                    "encoder_mode": "eval", "optimizer_updates": 0, "inner_array_reads": 0,
                    "outer_array_reads": 0, "old_optimizer_or_rng_applied": False},
    }


def _validate_plan(metadata: dict, authorization: dict | None) -> None:
    require(isinstance(authorization, dict) and
            authorization.get("status") == "AUTHORIZED_PUBLISHED_HEAD_QUALIFICATION",
            "PUBLISHED_QUALIFICATION_AUTHORIZATION_REQUIRED")
    require(authorization.get("metadata_sha256") == canonical_sha(metadata), "PUBLISHED_INPUT_PLAN_SHA_CHANGED")
    for name in ("published_code_commit", "verified_remote_head"):
        require(re.fullmatch(r"[0-9a-f]{40}", str(authorization.get(name, ""))) is not None,
                "ACTUAL_PUBLISHED_CODE_PROOF_REQUIRED")
    require(metadata.get("schema") == SCHEMA and metadata.get("stage") == STAGE and
            metadata.get("status") == "PLANNED_METADATA_ONLY_NO_ARRAYS_DECODED",
            "WRONG_QUALIFICATION_PLAN")
    require(metadata.get("tasks") == list(TASKS) and metadata.get("seeds") == list(SEEDS) and
            metadata.get("encoder_units") == encoder_units(), "EXACT_EIGHT_ENCODERS_REQUIRED")
    require(metadata.get("query_replay_absolute_tolerance") == REPLAY_ABSOLUTE_TOLERANCE,
            "FROZEN_REPLAY_TOLERANCE_CHANGED")
    require(metadata.get("environment") == runtime_environment(), "OLD_CPU_REPLAY_ENVIRONMENT_CHANGED")
    for name, expected in metadata["qualification_source_sha256"].items():
        require(file_sha256(_inside(ROOT, name)) == expected, "QUALIFICATION_CODE_CHANGED_AFTER_PUBLISH")


def _entry(metadata: dict, task: str, kind: str, seed: int | None = None) -> dict:
    found = [item for item in metadata["inputs"] if item["task"] == task and item["kind"] == kind and
             (seed is None or item.get("seed") == seed)]
    require(len(found) == 1, "EXACT_REGISTERED_INPUT_ROLE_REQUIRED")
    return found[0]


def _entry_path(item: dict, source_root: Path, data_root: Path) -> Path:
    require(item["namespace"] in ("SOURCE_RESEARCH", "C_V1"), "UNREGISTERED_SOURCE_NAMESPACE")
    root = source_root if item["namespace"] == "SOURCE_RESEARCH" else data_root
    path = _inside(root, item["relative_path"])
    require(path.is_file() and file_sha256(path) == item["sha256"], "QUALIFICATION_INPUT_BYTES_CHANGED")
    return path


def validate_source(values: dict, expected_count: int) -> None:
    require(set(values) == set(SOURCE_KEYS), "EXACT_SOURCE_SEVEN_FIELDS_REQUIRED")
    n = int(expected_count)
    shapes = {"S": (n, 100), "soh_encoded": (n, 100), "z100": (n,), "target": (n, 5000),
              "mask": (n, 5000), "ids": (n,), "domains": (n,)}
    require(n > 0 and all(values[k].shape == shape for k, shape in shapes.items()), "SOURCE_SHAPE_CHANGED")
    for name in ("S", "soh_encoded", "z100", "target"):
        require(values[name].dtype == np.float32, "SOURCE_FLOAT32_REQUIRED")
    require(values["mask"].dtype == np.bool_, "ORIGINAL_BOOLEAN_MASK_REQUIRED")
    require(all(np.isfinite(values[k]).all() for k in ("S", "soh_encoded", "z100")), "NONFINITE_PREFIX")
    require(np.isfinite(values["target"][values["mask"]]).all(), "NONFINITE_VALID_SOURCE_TARGET")
    require(np.array_equal(values["z100"], values["soh_encoded"][:, -1]), "SAME_BATTERY_ANCHOR_REQUIRED")
    require(all(values[k].dtype.kind in ("U", "S") for k in ("ids", "domains")), "STRING_IDENTITY_FIELDS_REQUIRED")
    require(len(set(values["ids"].astype(str))) == n, "DUPLICATE_SOURCE_BATTERY_ID")


def _load_source(item: dict, source_root: Path, data_root: Path, ledger: dict) -> dict:
    require(item["namespace"] == "C_V1" and item["kind"] in ("train", "val") and
            item["decoded_fields"] == list(SOURCE_KEYS), "SOURCE_TRAIN_VAL_SEVEN_KEY_ALLOWLIST_REQUIRED")
    with np.load(_entry_path(item, source_root, data_root), allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in SOURCE_KEYS}
    ledger["source_npz_decode_opens"] += 1
    ledger["source_array_fields_decoded"] += len(SOURCE_KEYS)
    validate_source(values, item["count"])
    banned = set(item["task"].replace("outer_", "", 1).split("__inner_"))
    require(not banned.intersection(values["domains"].astype(str)), "OUTER_OR_INNER_DOMAIN_IN_SOURCE")
    return values


def state_sha(state: Any) -> str:
    """Exact original baseline state hash recipe, including tensor dtype/shape."""
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def encoder_state_sha(model: Any) -> str:
    state = {name: value for name, value in model.state_dict().items()
             if name == "position_encoding" or name.startswith(ENCODER_PREFIXES)}
    require("position_encoding" in state and any(k.startswith("input_projection.") for k in state) and
            any(k.startswith("layers.") for k in state), "EXACT_OLD_ENCODER_STATE_REQUIRED")
    return state_sha(state)


def _extract(model: Any, values: dict, ledger: dict) -> np.ndarray:
    import torch
    require(not model.training and all(not module.training for module in model.modules()), "FROZEN_ENCODER_EVAL_REQUIRED")
    require(all(not parameter.requires_grad for parameter in model.parameters()), "FROZEN_OLD_PARAMETERS_REQUIRED")
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values["S"]), 32):
            S = torch.from_numpy(values["S"][start:start + 32])
            tokens = model.input_projection(S[:, :, None]) + model.position_encoding[None]
            for layer in model.layers:
                tokens = layer(tokens)
            outputs.append(tokens.detach().cpu().float().numpy().copy())
            ledger["encoder_forward_batches"] += 1
            ledger["encoder_samples_processed"] += len(S)
    H = np.concatenate(outputs)
    require(H.shape == (len(values["S"]), 100, 64) and H.dtype == np.float32 and np.isfinite(H).all(),
            "INVALID_FROZEN_HISTORY_FEATURES")
    return H


def _query_replay(model: Any, H: np.ndarray, val: dict, item: dict,
                  source_root: Path, data_root: Path, ledger: dict) -> dict:
    import torch
    require(item["decoded_fields"] == list(REPLAY_KEYS), "OLD_VAL_REPLAY_THREE_KEY_ALLOWLIST_REQUIRED")
    with np.load(_entry_path(item, source_root, data_root), allow_pickle=False) as archive:
        saved = {key: archive[key].copy() for key in REPLAY_KEYS}
    ledger["old_val_replay_npz_decode_opens"] += 1
    ledger["old_val_replay_fields_decoded"] += len(REPLAY_KEYS)
    require(np.array_equal(saved["ids"], val["ids"]) and
            np.array_equal(saved["query_positions"], model.query_positions.detach().cpu().numpy()),
            "OLD_QUERY_REPLAY_ID_OR_GRID_CHANGED")
    require(saved["queries"].shape == (len(H), 128) and saved["queries"].dtype == np.float32 and
            np.isfinite(saved["queries"]).all(), "INVALID_OLD_REPLAY_QUERIES")
    query_parts = []
    with torch.no_grad():
        for start in range(0, len(H), 32):
            h = torch.from_numpy(H[start:start + 32])
            z100 = torch.from_numpy(val["z100"][start:start + 32])
            query_parts.append((model.head(h.mean(1)).float() + z100[:, None]).numpy())
            ledger["old_head_replay_forward_batches"] += 1
            ledger["old_head_replay_samples"] += len(h)
    actual = np.concatenate(query_parts)
    difference = float(np.max(np.abs(actual.astype(np.float64) - saved["queries"].astype(np.float64))))
    exact = np.array_equal(actual, saved["queries"])
    require(difference <= REPLAY_ABSOLUTE_TOLERANCE, "OLD_SELECTED_QUERY_REPLAY_FAILED_NO_RETRY")
    return {"exact_equal": bool(exact), "max_query_absolute_difference": difference,
            "absolute_tolerance": REPLAY_ABSOLUTE_TOLERANCE, "relative_tolerance": 0.,
            "qualification_kind": "EXACT" if exact else "WITHIN_PREDECLARED_ABSOLUTE_TOLERANCE",
            "queries_compared": int(actual.size), "query_replay_attempts": 1}


def _save_features(path: Path, H: np.ndarray, values: dict, grid: np.ndarray) -> dict:
    arrays = {"H": H, "z100": values["z100"], "target": values["target"],
              "original_mask": values["mask"], "ids": values["ids"], "domains": values["domains"],
              "soh_encoded": values["soh_encoded"], "query_positions": grid}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return {"sha256": file_sha256(path), "count": len(H), "keys": list(FEATURE_KEYS),
            "H_shape": list(H.shape), "H_dtype": str(H.dtype)}


def qualify(metadata: dict, source_root: Path, data_root: Path, private_root: Path, *,
            qualification_authorization: dict | None = None) -> dict:
    """Single authorized eight-checkpoint qualification; zero optimizer steps.

    Full selected checkpoint deserialization includes its embedded optimizer/RNG
    objects; only model_state is applied. Those training states are never restored.
    A prior claim/failure is not automatically retried or overwritten.
    """
    _validate_plan(metadata, qualification_authorization)
    source_root, data_root = Path(source_root).resolve(), Path(data_root).resolve()
    require(plan_inputs(source_root, data_root) == metadata, "PUBLISHED_METADATA_NO_LONGER_MATCHES_ALL_INPUTS")
    private_root = Path(private_root).resolve()
    require(private_root.is_relative_to((ROOT / ".cache" / STAGE).resolve()),
            "QUALIFICATION_OUTPUT_MUST_STAY_IN_STAGE_PRIVATE_CACHE")
    private_root.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(private_root / "QUALIFICATION_CLAIM.json", {
        "metadata_sha256": canonical_sha(metadata), "authorization": qualification_authorization,
        "qualification_attempts": 1, "optimizer_updates": 0})
    ledger = dict(source_npz_decode_opens=0, source_array_fields_decoded=0,
        old_val_replay_npz_decode_opens=0, old_val_replay_fields_decoded=0,
        selected_checkpoint_decodes=0, embedded_optimizer_states_applied=0, embedded_rng_states_applied=0,
        encoder_forward_batches=0, encoder_samples_processed=0, old_head_replay_forward_batches=0,
        old_head_replay_samples=0, new_neural_fits=0, optimizer_updates=0, backwards=0,
        raw_array_reads=0, inner_array_reads=0, outer_array_reads=0, full_model_forward_calls=0)
    units = []
    try:
        import torch
        from src.models.autonomous_capacity_baselines.model import build_model
        torch.set_num_threads(1)
        for task in TASKS:
            train_entry, val_entry = _entry(metadata, task, "train"), _entry(metadata, task, "val")
            train = _load_source(train_entry, source_root, data_root, ledger)
            val = _load_source(val_entry, source_root, data_root, ledger)
            require(not set(train["ids"].astype(str)).intersection(val["ids"].astype(str)),
                    "SOURCE_TRAIN_VALIDATION_ID_OVERLAP")
            scaler_entry = _entry(metadata, task, "scaler")
            scaler = read_json(_entry_path(scaler_entry, source_root, data_root))
            std = float(scaler["soh_std"])
            require(scaler.get("fit_role") == "train" and math.isfinite(std) and std > 0,
                    "SOURCE_TRAIN_SCALER_REQUIRED")
            for seed in SEEDS:
                encoder_id = f"{task}__seed{seed}"
                checkpoint_entry = _entry(metadata, task, "selected_checkpoint", seed)
                checkpoint_path = _entry_path(checkpoint_entry, source_root, data_root)
                selected = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                ledger["selected_checkpoint_decodes"] += 1
                expected = metadata["old_selected_models"][encoder_id]
                require(selected["lock_sha256"] == OLD_LOCK_SHA256 and
                        selected["unit"]["task"] == task and selected["unit"]["seed"] == seed and
                        selected["unit"]["arm"] == "SOH_TRANSFORMER" and
                        selected["epoch"] == expected["selected_epoch"] and
                        selected["source_train_sha256"] == train_entry["sha256"] and
                        selected["source_val_sha256"] == val_entry["sha256"] and
                        selected["scaler_sha256"] == scaler_entry["sha256"] and
                        selected["initial_state_sha256"] == expected["initial_state_sha256"] and
                        selected["model_state_sha256"] == expected["selected_model_state_sha256"] and
                        state_sha(selected["model_state"]) == expected["selected_model_state_sha256"],
                        "SELECTED_CHECKPOINT_METADATA_OR_MODEL_STATE_CHANGED")
                model = build_model("SOH_TRANSFORMER", seed, torch.linspace(100., 4999., 128), std).cpu()
                model.load_state_dict(selected["model_state"], strict=True)
                require(sum(parameter.numel() for parameter in model.parameters()) == 108416 and
                        model.soh_std.item() == float(np.float32(std)), "OLD_ENCODER_STRUCTURE_OR_SCALER_CHANGED")
                model.eval()
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                full_before, encoder_before = state_sha(model), encoder_state_sha(model)
                H_train = _extract(model, train, ledger)
                H_val = _extract(model, val, ledger)
                replay = _query_replay(model, H_val, val,
                    _entry(metadata, task, "selected_val_query_replay", seed), source_root, data_root, ledger)
                require(state_sha(model) == full_before and encoder_state_sha(model) == encoder_before,
                        "ENCODER_OR_OLD_HEAD_STATE_CHANGED_DURING_FEATURE_EXTRACTION")
                require(all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()),
                        "FROZEN_ENCODER_HAS_GRADIENT_OR_TRAINABLE_PARAMETER")
                grid = model.query_positions.detach().cpu().float().numpy().copy()
                unit_directory = private_root / "features" / encoder_id
                train_path, val_path = unit_directory / "train.npz", unit_directory / "val.npz"
                train_info = _save_features(train_path, H_train, train, grid)
                val_info = _save_features(val_path, H_val, val, grid)
                identity = {
                    "task": task, "seed": seed, "old_selected_checkpoint_sha256": checkpoint_entry["sha256"],
                    "old_selected_model_state_sha256": full_before, "frozen_encoder_state_sha256": encoder_before,
                    "scaler_sha256": scaler_entry["sha256"], "source_train_sha256": train_entry["sha256"],
                    "source_val_sha256": val_entry["sha256"], "qualification_protocol_sha256": canonical_sha(metadata),
                    "train_feature_sha256": train_info["sha256"], "val_feature_sha256": val_info["sha256"],
                    "selected_epoch": expected["selected_epoch"], "old_completed_epochs": expected["completed_epochs"],
                    "old_optimizer_updates": expected["old_optimizer_updates"],
                }
                unit_manifest = {"encoder_id": encoder_id, "task": task, "seed": seed,
                    "encoder_identity": identity, "query_replay": replay, "query_positions": grid.tolist(),
                    "train": dict(train_info, relative_path=train_path.relative_to(private_root).as_posix()),
                    "val": dict(val_info, relative_path=val_path.relative_to(private_root).as_posix())}
                unit_manifest_path = unit_directory / "FEATURE_MANIFEST.json"
                _write_json_exclusive(unit_manifest_path, unit_manifest)
                identity = dict(identity, feature_manifest_sha256=file_sha256(unit_manifest_path))
                units.append(dict(unit_manifest, encoder_identity=identity,
                    feature_manifest_relative_path=unit_manifest_path.relative_to(private_root).as_posix(),
                    feature_manifest_sha256=file_sha256(unit_manifest_path)))
                _write_json_exclusive(private_root / f"QUALIFIED_{len(units):02d}.json", units[-1])
                del selected, model, H_train, H_val
        require(len(units) == 8 and ledger["selected_checkpoint_decodes"] == 8 and
                ledger["source_npz_decode_opens"] == 8 and ledger["old_val_replay_npz_decode_opens"] == 8,
                "INCOMPLETE_EIGHT_ENCODER_QUALIFICATION")
        require(plan_inputs(source_root, data_root) == metadata, "INPUT_OR_SOURCE_MUTATED_DURING_QUALIFICATION")
        manifest = {"status": "PASS_FROZEN_ENCODER_FEATURE_QUALIFICATION", "stage": STAGE,
            "metadata_sha256": canonical_sha(metadata), "authorization": qualification_authorization,
            "ledger": ledger, "groups": units, "feature_keys": list(FEATURE_KEYS),
            "qualification_attempts": 1, "new_training_authorized": False,
            "source_validation_is_previously_exposed_development_data": True}
        manifest_path = private_root / "QUALIFICATION.json"
        _write_json_exclusive(manifest_path, manifest)
        return {"manifest": manifest, "manifest_path": str(manifest_path),
                "manifest_sha256": file_sha256(manifest_path), "private_root": str(private_root)}
    except BaseException as error:
        _write_json_exclusive(private_root / "QUALIFICATION_FAILED.json", {
            "status": "FAILED_NO_AUTOMATIC_RETRY", "error_type": type(error).__name__,
            "error": str(error), "metadata_sha256": canonical_sha(metadata),
            "qualified_encoders": len(units), "ledger": ledger})
        raise


def _validate_feature_pack(values: dict, group: dict, role: str) -> None:
    require(set(values) == set(FEATURE_KEYS), "EXACT_EIGHT_FEATURE_FIELDS_REQUIRED")
    n = int(group[role]["count"])
    expected_shapes = {"H": (n, 100, 64), "z100": (n,), "target": (n, 5000),
        "original_mask": (n, 5000), "ids": (n,), "domains": (n,),
        "soh_encoded": (n, 100), "query_positions": (128,)}
    require(n > 0 and all(values[k].shape == shape for k, shape in expected_shapes.items()),
            "FROZEN_FEATURE_SHAPE_CHANGED")
    for name in ("H", "z100", "target", "soh_encoded", "query_positions"):
        require(values[name].dtype == np.float32, "FROZEN_FEATURE_FLOAT32_REQUIRED")
    require(values["original_mask"].dtype == np.bool_, "FROZEN_FEATURE_BOOLEAN_MASK_REQUIRED")
    require(all(np.isfinite(values[k]).all() for k in ("H", "z100", "soh_encoded", "query_positions")),
            "NONFINITE_FROZEN_FEATURE")
    require(np.isfinite(values["target"][values["original_mask"]]).all(), "NONFINITE_FEATURE_VALID_TARGET")
    require(np.array_equal(values["z100"], values["soh_encoded"][:, -1]), "FEATURE_ANCHOR_HISTORY_MISMATCH")
    require(np.array_equal(values["query_positions"], np.asarray(group["query_positions"], dtype=np.float32)),
            "FROZEN_FEATURE_GRID_CHANGED")
    require(all(values[k].dtype.kind in ("U", "S") for k in ("ids", "domains")) and
            len(set(values["ids"].astype(str))) == n, "FROZEN_FEATURE_IDENTITY_INVALID")


def load_qualified_feature_packs(manifest: dict, private_root: Path, task: str, seed: int,
                                 *, access_ledger: dict | None = None) -> tuple[dict, dict, dict]:
    """Open exactly one qualified group's two caches, never old inputs/weights.

    Optional caller-owned access_ledger records these formal-phase data reads
    separately from the prior feature qualification forward/decode ledger.
    """
    require(manifest.get("status") == "PASS_FROZEN_ENCODER_FEATURE_QUALIFICATION" and
            manifest.get("stage") == STAGE and manifest.get("feature_keys") == list(FEATURE_KEYS),
            "COMPLETE_FEATURE_QUALIFICATION_REQUIRED")
    require(task in TASKS and seed in SEEDS, "UNREGISTERED_HEAD_FEATURE_GROUP")
    groups = manifest.get("groups", [])
    require(len(groups) == 8 and {(g["task"], g["seed"]) for g in groups} ==
            {(t, s) for t in TASKS for s in SEEDS}, "EXACT_EIGHT_QUALIFIED_GROUPS_REQUIRED")
    group = next(g for g in groups if g["task"] == task and g["seed"] == seed)
    identity = group["encoder_identity"]
    require(identity["task"] == task and identity["seed"] == seed and
            identity["feature_manifest_sha256"] == group["feature_manifest_sha256"] and
            identity["qualification_protocol_sha256"] == manifest["metadata_sha256"],
            "FEATURE_ENCODER_IDENTITY_CHANGED")
    private_root = Path(private_root).resolve()
    group_id = f"{task}__seed{seed}"
    require(group.get("encoder_id") == group_id and
            group["feature_manifest_relative_path"] == f"features/{group_id}/FEATURE_MANIFEST.json",
            "FEATURE_MANIFEST_ROLE_PATH_CHANGED")
    feature_manifest_path = _inside(private_root, group["feature_manifest_relative_path"])
    require(feature_manifest_path.is_file() and file_sha256(feature_manifest_path) ==
            group["feature_manifest_sha256"], "QUALIFIED_FEATURE_MANIFEST_BYTES_CHANGED")
    arrays = {}
    for role in ("train", "val"):
        entry = group[role]
        require(entry["relative_path"] == f"features/{group_id}/{role}.npz" and
                entry["sha256"] == identity[f"{role}_feature_sha256"] and
                entry["keys"] == list(FEATURE_KEYS), "QUALIFIED_CACHE_ROLE_IDENTITY_CHANGED")
        path = _inside(private_root, entry["relative_path"])
        require(path.is_file() and file_sha256(path) == entry["sha256"], "QUALIFIED_FEATURE_CACHE_BYTES_CHANGED")
        with np.load(path, allow_pickle=False) as archive:
            require(set(archive.files) == set(FEATURE_KEYS), "QUALIFIED_CACHE_EXTRA_OR_MISSING_FIELDS")
            values = {key: archive[key].copy() for key in FEATURE_KEYS}
        if access_ledger is not None:
            access_ledger["qualified_feature_npz_decode_opens"] = access_ledger.get("qualified_feature_npz_decode_opens", 0) + 1
            access_ledger["qualified_feature_array_fields_decoded"] = access_ledger.get("qualified_feature_array_fields_decoded", 0) + len(FEATURE_KEYS)
        _validate_feature_pack(values, group, role)
        arrays[role] = values
    require(not set(arrays["train"]["ids"].astype(str)).intersection(arrays["val"]["ids"].astype(str)),
            "QUALIFIED_FEATURE_TRAIN_VAL_ID_OVERLAP")
    return arrays["train"], arrays["val"], dict(identity)
