"""Materialize frozen A features, then freeze the new readout-only contract.

This script never constructs an optimizer. Source preparation selectively
materializes source rows through the original locked loader. Inner preparation
requires the new runner's published all-24-source barrier before any inner
rows are materialized. Existing A weights and all preprocessing stay fixed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import _bootstrap  # noqa: F401,E402
import run_n36_reference_modulation as previous  # noqa: E402
import run_n36_frozen_reference_readout as runner  # noqa: E402
from src.models.n36_reference_modulation.model import condition_raw  # noqa: E402
from src.models.n36_frozen_reference_readout.model import build_head, trainable_parameter_count  # noqa: E402

SOURCE_MANIFEST = runner.PUBLIC / "SOURCE_FEATURE_MANIFEST.json"
INNER_MANIFEST = runner.PUBLIC / "INNER_FEATURE_MANIFEST.json"
REPORT = ROOT / "report/n36_frozen_reference_readout"
LINEAGE_FIELDS = ("corpus_sha256", "old_scaler_sha256", "condition_stats_sha256",
                  "base_checkpoint_sha256", "base_state_sha256")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _existing_a(task: dict, seed: int, previous_lock: dict, previous_lock_sha: str):
    matches = [unit for unit in previous_lock["units"]
               if unit["arm"] == "A" and unit["task"] == task and int(unit["seed"]) == seed]
    if len(matches) != 1:
        raise RuntimeError("EXACTLY_ONE_REGISTERED_A_REQUIRED")
    unit = matches[0]
    receipt = previous.checked_receipt(unit, previous_lock_sha, "source")
    checkpoint_path = previous.private_run(unit) / "selected.pt"
    checkpoint = previous.load_checkpoint(checkpoint_path, previous_lock_sha)
    if checkpoint.get("model_state_sha256") != receipt["selected_state_hash"]:
        raise RuntimeError("SELECTED_A_STATE_CHANGED")
    statistics, _, condition_hash = previous.condition_statistics(task, previous_lock)
    if condition_hash != receipt["condition_stats_sha256"] or checkpoint.get("condition_stats_sha256") != condition_hash:
        raise RuntimeError("SELECTED_A_CONDITION_STATISTICS_CHANGED")
    scaler_path = previous.private_run(unit) / "source_train_scaler.npz"
    lineage = {
        "corpus_sha256": receipt["corpus_sha256"],
        "old_scaler_sha256": previous.sha(scaler_path),
        "old_scaler_statistics_sha256": receipt["stats_sha256"],
        "condition_stats_sha256": condition_hash,
        "base_checkpoint_sha256": previous.sha(checkpoint_path),
        "base_state_sha256": checkpoint["model_state_sha256"],
    }
    return unit, receipt, checkpoint_path, checkpoint, statistics, lineage


def _check_cached_entry(entry: dict, lineage: dict, *, source: bool) -> dict[str, np.ndarray]:
    for key, digest in lineage.items():
        if entry.get(key) != digest:
            raise RuntimeError(f"EXISTING_FEATURE_LINEAGE_CHANGED:{key}")
    path = ROOT / entry["path"]
    if not path.resolve().is_relative_to((runner.PRIVATE / "features").resolve()):
        raise RuntimeError("FEATURE_CACHE_OUTSIDE_PRIVATE_FEATURE_DIRECTORY")
    if not path.is_file() or runner.sha(path) != entry.get("sha256"):
        raise RuntimeError("EXISTING_FEATURE_CACHE_CHANGED")
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    runner.validate_features(values, source=source)
    return values


def _verify_old_scaler(stats: dict, old_unit: dict, receipt: dict):
    if previous.original.shash(stats) != receipt["stats_sha256"]:
        raise RuntimeError("LOADED_OLD_SCALER_STATISTICS_CHANGED")
    with np.load(previous.private_run(old_unit) / "source_train_scaler.npz", allow_pickle=False) as stored:
        if set(stored.files) != set(stats) or any(not np.array_equal(stored[key], stats[key]) for key in stats):
            raise RuntimeError("LOADED_SCALER_NOT_BYTE_VALUE_EQUIVALENT_TO_A")


def _materialize(model, sets, statistics, device, *, source: bool):
    keys = ("pooled", "base_queries", "condition", "target", "mask", "battery_id", "dataset",
            "source_index", "anchor_soh", "cycle_mask", "role")
    parts: dict[str, list] = {key: [] for key in keys}
    roles = ("train", "val") if source else ("inner",)
    model.eval()
    with torch.no_grad():
        for role in roles:
            loader = previous.make_loader(sets[role], device, train=False)
            for raw in loader:
                batch = previous.original.bdev(raw, device)
                queries, reps = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                condition = condition_raw(batch["curves"], batch["physical"], batch["cycle_mask"],
                                          statistics["physical_mean"], statistics["physical_std"])
                mean = torch.as_tensor(statistics["condition_mean"], dtype=torch.float32, device=device)
                std = torch.as_tensor(statistics["condition_std"], dtype=torch.float32, device=device)
                normalized = (condition - mean) / std
                target_mask = batch["target_mask"].bool().clone()
                target_mask[:, :100] = False
                arrays = {
                    "pooled": reps["history_pooled"].float().cpu().numpy(),
                    "base_queries": queries.float().cpu().numpy(),
                    "condition": normalized.float().cpu().numpy(),
                    "target": batch["target"].float().cpu().numpy(),
                    "mask": target_mask.cpu().numpy(),
                    "cycle_mask": batch["cycle_mask"].bool().cpu().numpy(),
                    "battery_id": np.asarray(raw["battery_id"]),
                    "dataset": np.asarray(raw["dataset"]),
                    "source_index": raw["source_index"].numpy(),
                    "anchor_soh": raw["anchor_soh"].float().numpy(),
                    "role": np.full(len(raw["battery_id"]), role),
                }
                for key, values in arrays.items():
                    parts[key].append(np.asarray(values).copy())
    values = {key: np.concatenate(arrays) for key, arrays in parts.items()}
    values["query_positions"] = model.query_positions.detach().float().cpu().numpy().copy()
    runner.validate_features(values, source=source)
    return values


def _verify_predictions(values, old_unit, receipt, phase: str, device):
    role = "val" if phase == "source" else "inner"
    selection = np.flatnonzero(values["role"].astype(str) == role)
    old_path = previous.private_run(old_unit) / ("source_validation" if phase == "source" else "inner") / "predictions_labels_masks.npz"
    relative = old_path.relative_to(previous.private_run(old_unit)).as_posix()
    if previous.sha(old_path) != receipt["private_artifact_sha256"][relative]:
        raise RuntimeError("ORIGINAL_A_PREDICTIONS_CHANGED")
    with np.load(old_path, allow_pickle=False) as archive:
        saved = {key: archive[key].copy() for key in archive.files}
    for key in ("target", "mask", "battery_id", "dataset", "source_index", "anchor_soh"):
        if not np.array_equal(saved[key], values[key][selection]):
            raise RuntimeError(f"FROZEN_A_REPLAY_SUPPORT_CHANGED:{key}")
    query = torch.as_tensor(values["base_queries"][selection], dtype=torch.float32, device=device)
    positions = torch.as_tensor(values["query_positions"], dtype=torch.float32, device=device)
    with torch.no_grad():
        prediction = previous.original.n1a.interpolate_queries(query, positions, 5000).cpu().numpy()
    maximum = float(np.max(np.abs(prediction - saved["prediction"])))
    rows, _ = previous.original.metrics(prediction, saved["target"], saved["mask"], saved["battery_id"], saved["dataset"])
    metrics = previous.original.n32.metric_summary(rows)
    old_rows, _ = previous.original.metrics(saved["prediction"], saved["target"], saved["mask"], saved["battery_id"], saved["dataset"])
    old_metrics = previous.original.n32.metric_summary(old_rows)
    delta = abs(metrics["dataset_macro_mape_percent"] - old_metrics["dataset_macro_mape_percent"])
    result = {"passed": bool(np.allclose(prediction, saved["prediction"], rtol=0, atol=1e-6) and delta <= 1e-7),
              "prediction_max_absolute_difference_encoded": maximum,
              "primary_metric_absolute_difference_pp": delta,
              "prediction_atol_encoded": 1e-6, "primary_metric_atol_pp": 1e-7,
              "battery_count": len(selection), "saved_A_predictions_sha256": previous.sha(old_path),
              "summary": metrics}
    if not result["passed"]:
        raise RuntimeError("FROZEN_A_FEATURE_REPLAY_FAILED")
    return result


def prepare_features(phase: str, device, cache_dir=None):
    if phase not in {"source", "inner"}:
        raise ValueError("INVALID_FEATURE_PHASE")
    previous_lock, previous_lock_sha = previous.verify_lock()
    new_lock, new_lock_sha = (None, None)
    if phase == "inner":
        new_lock, new_lock_sha = runner.verify_lock()
        runner.checked_published_barrier(new_lock, new_lock_sha)
    destination = SOURCE_MANIFEST if phase == "source" else INNER_MANIFEST
    status = "COMPLETE_SOURCE_FEATURES" if phase == "source" else "COMPLETE_INNER_FEATURES"
    if destination.exists():
        manifest = _load_json(destination)
        if manifest.get("previous_lock_sha256") != previous_lock_sha:
            raise RuntimeError("EXISTING_FEATURE_MANIFEST_OLD_LOCK_CHANGED")
        if phase == "inner" and manifest.get("lock_sha256") != new_lock_sha:
            raise RuntimeError("EXISTING_INNER_MANIFEST_NEW_LOCK_CHANGED")
    else:
        manifest = {"status": "IN_PROGRESS", "phase": phase, "previous_lock_sha256": previous_lock_sha,
                    "lock_sha256": new_lock_sha, "feature_caches": {}, "new_optimizer_updates": 0,
                    "outer_rows_materialized": 0, "source_only": phase == "source",
                    "preparation_script_sha256": runner.sha(Path(__file__))}
    for task in runner.TASKS:
        name = runner.taskname(task)
        # The old loader checks the original corpus/scaler/split hashes and
        # never converts inner numeric rows in source phase.
        sets = None
        for seed in runner.SEEDS:
            old_unit, source_receipt, checkpoint_path, checkpoint, statistics, lineage = _existing_a(
                task, seed, previous_lock, previous_lock_sha)
            task_entries = manifest["feature_caches"].setdefault(name, {})
            existing = task_entries.get(str(seed), {}).get(phase)
            if existing:
                _check_cached_entry(existing, lineage, source=phase == "source")
                continue
            if phase == "inner":
                # Recheck immediately before reading any future-heldout rows,
                # even if a previous task was materialized successfully.
                runner.checked_published_barrier(new_lock, new_lock_sha)
            if sets is None:
                sets, audit, corpus_hash, stats = previous.get_data(task, phase, cache_dir)
                if corpus_hash != lineage["corpus_sha256"]:
                    raise RuntimeError("FEATURE_CORPUS_LINEAGE_CHANGED")
                if phase == "source" and audit.get("inner_label_rows_materialized") != 0:
                    raise RuntimeError("INNER_MATERIALIZED_DURING_SOURCE_PREPARATION")
                if audit.get("outer_label_rows_materialized") != 0:
                    raise RuntimeError("OUTER_MATERIALIZED_DURING_FEATURE_PREPARATION")
            _verify_old_scaler(stats, old_unit, source_receipt)
            model, _, _ = previous.build("A", seed, device)
            installed = previous.install_condition_statistics(model, task, previous_lock)
            if installed != lineage["condition_stats_sha256"]:
                raise RuntimeError("FEATURE_MODEL_CONDITION_STATS_CHANGED")
            model.load_state_dict(checkpoint["model"], strict=True)
            model.requires_grad_(False)
            model.eval()
            state_before = previous.original.thash(model.state_dict())
            if state_before != lineage["base_state_sha256"]:
                raise RuntimeError("FROZEN_A_LOADED_STATE_CHANGED")
            values = _materialize(model, sets, statistics, device, source=phase == "source")
            receipt = source_receipt if phase == "source" else previous.checked_receipt(old_unit, previous_lock_sha, "inner")
            replay = _verify_predictions(values, old_unit, receipt, phase, device)
            if previous.original.thash(model.state_dict()) != state_before or previous.sha(checkpoint_path) != lineage["base_checkpoint_sha256"]:
                raise RuntimeError("A_STATE_OR_CHECKPOINT_CHANGED_DURING_FEATURE_EXTRACTION")
            directory = runner.PRIVATE / "features" / name / f"seed{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{phase}.npz"
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **values)
            temporary.replace(path)
            entry = {"path": runner.rel(path), "sha256": runner.sha(path), **lineage,
                     "row_count": len(values["battery_id"]),
                     "role_counts": {role: int(np.sum(values["role"].astype(str) == role))
                                     for role in sorted(set(values["role"].astype(str)))},
                     "frozen_A_replay": replay, "backbone_state_unchanged": True,
                     "checkpoint_file_unchanged": True, "new_optimizer_updates": 0,
                     "outer_rows_materialized": 0,
                     "inner_label_rows_materialized": audit["inner_label_rows_materialized"]}
            if phase == "inner":
                source_entry = runner.feature_entry(new_lock, {"task": task, "seed": seed}, "source")
                if any(entry[key] != source_entry[key] for key in LINEAGE_FIELDS):
                    raise RuntimeError("SOURCE_INNER_FEATURE_LINEAGE_CHANGED")
            task_entries.setdefault(str(seed), {})[phase] = entry
            runner.jwrite(destination, manifest)
            print(json.dumps({"phase": phase, "task": name, "seed": seed,
                              "rows": entry["row_count"], "replay_passed": replay["passed"]}), flush=True)
            del model, values, checkpoint
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del sets
        gc.collect()
    if sum(len(seeds) for seeds in manifest["feature_caches"].values()) != 8:
        raise RuntimeError("FEATURE_MATRIX_NOT_EXACTLY_EIGHT_A_CHECKPOINTS")
    manifest["status"] = status
    manifest["frozen_A_models_reused"] = 8
    runner.jwrite(destination, manifest)
    if phase == "source":
        write_cache_acceptance(manifest)
    return manifest


def write_cache_acceptance(manifest: dict):
    """Publish aggregate engineering facts only, with no battery identities."""
    if manifest.get("status") != "COMPLETE_SOURCE_FEATURES":
        raise RuntimeError("CANNOT_ACCEPT_INCOMPLETE_SOURCE_FEATURES")
    previous_lock, previous_lock_sha = previous.verify_lock()
    checks = []
    for task in runner.TASKS:
        name = runner.taskname(task)
        for seed in runner.SEEDS:
            _, _, _, _, _, lineage = _existing_a(task, seed, previous_lock, previous_lock_sha)
            entry = manifest["feature_caches"][name][str(seed)]["source"]
            values = _check_cached_entry(entry, lineage, source=True)
            if not entry.get("frozen_A_replay", {}).get("passed"):
                raise RuntimeError("SOURCE_FEATURE_A_REPLAY_NOT_PASS")
            if not entry.get("backbone_state_unchanged") or not entry.get("checkpoint_file_unchanged"):
                raise RuntimeError("SOURCE_FEATURE_BACKBONE_NOT_FROZEN")
            if entry["inner_label_rows_materialized"] != 0 or entry["outer_rows_materialized"] != 0:
                raise RuntimeError("HELDOUT_MATERIALIZED_DURING_SOURCE_FEATURES")
            checks.append({"task": task, "seed": seed, "source": entry,
                           "train_count": int(np.sum(values["role"] == "train")),
                           "val_count": int(np.sum(values["role"] == "val")),
                           "prefix_target_mask_all_false": bool(not values["mask"][:, :100].any()),
                           "all_three_heads_share_the_same_feature_target_mask_cache": True})
    result = {"acceptance_pass": True, "scope": runner.SCOPE,
              "source_feature_manifest": {"path": runner.rel(SOURCE_MANIFEST), "sha256": runner.sha(SOURCE_MANIFEST)},
              "previous_execution_lock_sha256": previous_lock_sha,
              "preparation_script_sha256": runner.sha(Path(__file__)),
              "frozen_A_checkpoints": 8, "tasks": checks,
              "new_optimizer_updates": 0, "debug_optimizer_updates": 0,
              "inner_label_rows_materialized": 0, "outer_rows_materialized": 0,
              "scaler_policy": "reuse and verify the original source-only RAW/physical/53-condition statistics; no new fit",
              "new_training": False,
              "limitation": "Feature replay on the existing processed L contract does not establish upstream prefix causality; shared risks are not assumed to cancel."}
    runner.jwrite(REPORT / "CACHE_ACCEPTANCE.json", result)
    return result


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def freeze():
    """Freeze once, after source preparation and all acceptance are committed."""
    if runner.LOCK.exists():
        raise RuntimeError("FROZEN_READOUT_LOCK_ALREADY_EXISTS")
    previous_lock, previous_lock_sha = previous.verify_lock()
    if _git("branch", "--show-current") != "codex/n36-frozen-reference-readout":
        raise RuntimeError("WRONG_FROZEN_READOUT_BRANCH")
    if _git("status", "--porcelain"):
        raise RuntimeError("COMMIT_REVIEWED_IMPLEMENTATION_AND_ACCEPTANCE_BEFORE_FREEZE")
    reviewed_commit = _git("rev-parse", "HEAD")
    manifest = _load_json(SOURCE_MANIFEST)
    if manifest.get("status") != "COMPLETE_SOURCE_FEATURES" or manifest.get("previous_lock_sha256") != previous_lock_sha:
        raise RuntimeError("COMPLETE_LOCK_MATCHED_SOURCE_FEATURES_REQUIRED")
    if manifest.get("preparation_script_sha256") != runner.sha(Path(__file__)):
        raise RuntimeError("PREPARATION_CODE_CHANGED_SINCE_FEATURE_EXTRACTION")
    acceptance = {}
    acceptance_payloads = {}
    for kind in ("model", "cache", "runner"):
        path = REPORT / f"{kind.upper()}_ACCEPTANCE.json"
        report = _load_json(path)
        if not report.get("acceptance_pass", report.get("passed", False)):
            raise RuntimeError(f"{kind.upper()}_ACCEPTANCE_NOT_PASS")
        acceptance[kind] = {"path": runner.rel(path), "sha256": runner.sha(path)}
        acceptance_payloads[kind] = report
    source_manifest_binding = acceptance_payloads["cache"].get("source_feature_manifest", {})
    if source_manifest_binding != {"path": runner.rel(SOURCE_MANIFEST), "sha256": runner.sha(SOURCE_MANIFEST)}:
        raise RuntimeError("CACHE_ACCEPTANCE_SOURCE_MANIFEST_CHANGED")
    diagnostic_path = ROOT / "results/n36_d_frozen_sensitivity/AUDIT.json"
    diagnostic = _load_json(diagnostic_path)
    if diagnostic.get("status") != "COMPLETE_FROZEN_D_ZERO_TRAINING_SENSITIVITY":
        raise RuntimeError("COMPLETE_ZERO_TRAINING_D_DIAGNOSTIC_REQUIRED")
    if diagnostic.get("optimizer_updates") != 0:
        raise RuntimeError("D_DIAGNOSTIC_WAS_NOT_ZERO_TRAINING")
    for relative, expected in diagnostic.get("output_sha256", {}).items():
        path = ROOT / relative
        if not path.is_file() or runner.sha(path) != expected:
            raise RuntimeError(f"D_DIAGNOSTIC_OUTPUT_CHANGED:{relative}")
    source_features, base_identity = {}, []
    query_positions = None
    for task in runner.TASKS:
        name = runner.taskname(task)
        source_features[name] = {}
        for seed in runner.SEEDS:
            old_unit, _, _, _, _, lineage = _existing_a(task, seed, previous_lock, previous_lock_sha)
            entry = manifest["feature_caches"][name][str(seed)]["source"]
            values = _check_cached_entry(entry, lineage, source=True)
            if query_positions is None:
                query_positions = values["query_positions"].copy()
            elif not np.array_equal(query_positions, values["query_positions"]):
                raise RuntimeError("A_QUERY_GRIDS_DIFFER_BETWEEN_TASKS_OR_SEEDS")
            source_features[name][str(seed)] = {"source": entry}
            base_identity.append({"task": task, "seed": seed, "previous_unit_id": old_unit["unit_id"], **lineage})
    initialization = {arm: {} for arm in runner.ARMS}
    structures = {}
    for arm in runner.ARMS:
        for seed in runner.SEEDS:
            head = build_head(arm, seed, torch.from_numpy(query_positions), device="cpu")
            parameters = trainable_parameter_count(head)
            if parameters != 12033:
                raise RuntimeError("MATCHED_NEW_PARAMETER_COUNT_CHANGED")
            initialization[arm][str(seed)] = {
                "head_state_sha256": previous.original.thash(head.state_dict()),
                "trainable_params": parameters,
            }
            description = [(key, list(value.shape), str(value.dtype)) for key, value in head.state_dict().items()]
            structures[arm] = hashlib.sha256(json.dumps(description, separators=(",", ":")).encode()).hexdigest()
    code = set(previous_lock["source_code_sha256"])
    for pattern in ("src/models/n36_frozen_reference_readout/*.py", "scripts/*n36_frozen_reference_readout*.py",
                    "tests/test_n36_frozen_reference_readout*.py"):
        code.update(runner.rel(path) for path in ROOT.glob(pattern))
    code.update(("report/n36_frozen_reference_readout/EXPERIMENT_PROTOCOL.md",
                 "scripts/diagnose_n36_d_frozen_sensitivity.py", "tests/test_n36_d_frozen_sensitivity.py"))
    required_new = {"scripts/prepare_n36_frozen_reference_readout.py",
                    "scripts/run_n36_frozen_reference_readout.py",
                    "scripts/orchestrate_n36_frozen_reference_readout.py",
                    "scripts/finalize_n36_frozen_reference_readout.py"}
    if not required_new.issubset(code) or any(not (ROOT / path).is_file() for path in code):
        raise RuntimeError("FROZEN_SOURCE_SET_INCOMPLETE")
    units = [{"unit_id": f"{runner.taskname(task)}__{arm}__seed{seed}", "arm": arm, "seed": seed, "task": task}
             for task in runner.TASKS for seed in runner.SEEDS for arm in runner.ARMS]
    contract = {
        "status": "FROZEN_READY_RETROSPECTIVE_FROZEN_REFERENCE_READOUT", "scope": runner.SCOPE,
        "date": "2026-10-19", "reviewed_implementation_commit": reviewed_commit,
        "previous_execution_lock_sha256": previous_lock_sha,
        "user_explicit_budget": "maximum 24 fits: three new readouts x four tasks x seeds42/3407; A reuses eight selected checkpoints",
        "arms": list(runner.ARMS), "seeds": list(runner.SEEDS), "tasks": list(runner.TASKS), "units": units,
        "training_contract": runner.TRAINING_CONTRACT, "debug_optimizer_updates": 0,
        "synthetic_optimizer_updates": 3,
        "synthetic_update_scope": "one SGD update per new arm in artificial model tests only; no real-data debug update",
        "model_initialization": initialization, "model_structure_sha256": structures,
        "feature_caches": source_features, "reused_A_identity": base_identity,
        "source_feature_manifest": {"path": runner.rel(SOURCE_MANIFEST), "sha256": runner.sha(SOURCE_MANIFEST)},
        "source_code_sha256": {path: runner.sha(ROOT / path) for path in sorted(code)},
        "acceptance": acceptance,
        "diagnostic_gate": {"path": runner.rel(diagnostic_path), "sha256": runner.sha(diagnostic_path),
                            "criterion": "completed diagnostic only; no outcome-dependent architecture or threshold selection"},
        "metric_contract": {
            "primary": "original per-battery future MAPE; equal four inner domains and two seeds",
            "critical_structural_comparison": ["R3", "R2"],
            "paired_comparisons": [["R1", "A"], ["R2", "A"], ["R3", "A"], ["R2", "R1"], ["R3", "R1"], ["R3", "R2"]],
            "gain": "control minus candidate", "tau": "record offset; target array index 99+tau",
            "secondary": "real-SOH MAE, mean per-battery RMSE, tau50/100/200/400, fixed original windows, paired battery fractions, level/residual MSE",
            "MSE_shares_are_MAPE_shares": False, "confidence_intervals": "NOT_COMPUTED",
        },
        "evaluation_order": "all_24_source_selections_published_before_any_new_inner_feature_materialization_or_scoring",
        "unresolved_upstream_prefix_causality": True, "shared_risks_assumed_to_cancel": False,
        "no_causal_claim_for_freezing": True, "failed_fit_auto_retry": False,
        "outer_evaluations_allowed": 0, "automatic_followup_training": False,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
    }
    runner.jwrite(runner.LOCK, contract)
    _, digest = runner.verify_lock()
    print(json.dumps({"frozen": runner.rel(runner.LOCK), "sha256": digest, "planned": 24, "training_started": False}))
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("source-features", "inner-features", "freeze"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("REQUESTED_CUDA_NOT_AVAILABLE")
    torch.set_num_threads(1)
    prepare_features("source" if args.command == "source-features" else "inner", device, args.cache_dir)


if __name__ == "__main__":
    main()
