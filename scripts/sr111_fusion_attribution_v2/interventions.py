"""S0.2 frozen pathway interventions on the twelve completed F checkpoints."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN_DIRECTORY = "sr111_fusion_attribution_v2"
FOLDS = ("MATR", "HUST", "MICH", "ISU_ILCC")
SEEDS = (11, 22, 33)
CONDITIONS = ("all_physical_zero", "numeric_zero_keep_mask")
SCORE_METRICS = ("MAPE", "MAE", "RMSE", "signed_bias")
ANCHOR_METRICS = (
    "anchor_error", "anchor_MAE", "anchor_MSE", "change_MAE", "change_RMSE",
    "change_signed_bias", "change_MSE", "MSE_cross_term", "trajectory_MSE",
)
OLD_LOCK_SHA = "15593f25bc00b3520897b8a8bf43b82812005ef745c7bcb225859813c6959fee"
OLD_SEAL_SHA = "14821a9cbd87e55e7c14dd6585e688f120167512934f8b9b2ebd1971b2d6dc12"
ORIGINAL_EXECUTED_IMPLEMENTATION_SHA = "c6347705b2096c3bc86d011f8fa8aef7fa494e728e1efd85d0fb7dc91baae277"


def _old_modules(legacy_root):
    """Read old source from its original location so frozen byte checks apply."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(legacy_root))
    scripts = importlib.import_module("scripts")
    if str(legacy_root / "scripts") not in scripts.__path__:
        scripts.__path__.insert(0, str(legacy_root / "scripts"))
    namespace = "scripts.sr111_physical_view_v1."
    common = importlib.import_module(namespace + "common")
    if common.ROOT.resolve() != legacy_root:
        raise RuntimeError("USE_A_FRESH_INTERVENTIONS_PROCESS_TO_READ_LEGACY_MODULES")
    return (common, importlib.import_module(namespace + "io"),
            importlib.import_module(namespace + "evaluate"),
            importlib.import_module(namespace + "train"))


def _matrix_binding(root, common):
    directory = root / "configs" / RUN_DIRECTORY
    units_path = directory / "UNITS.json"
    spec_path = directory / "SPEC.json"
    units = common.read(units_path)
    specification = common.read(spec_path)
    expected = {(domain, seed, "F0", 4000) for domain in FOLDS for seed in SEEDS}
    selected = {(unit["fold"], unit["seed"], unit["arm"],
                 unit["max_successful_updates"]) for unit in units}
    if (len(units) != 12 or selected != expected
            or specification["new_neural_fits"] != 12
            or specification["parent_source_seal_sha256"] != OLD_SEAL_SHA
            or specification["S0"]["frozen_F_intervention_tasks"] != 24
            or not specification["existing_target_artifact_S0_allowed_after_matrix_registration"]):
        raise ValueError("FREEZE_THE_REGISTERED_12_F0_UNITS_BEFORE_TARGET_DIAGNOSTICS")
    return dict(units_sha256=common.sha(units_path), specification_sha256=common.sha(spec_path))


def _existing_target(fold, common, legacy_io, registered):
    """Authenticate and read existing role files without preparing new data."""
    archive_path = common.PRIVATE / "data" / fold / "test.npz"
    metadata_path = archive_path.with_suffix(".json")
    receipt = common.read(metadata_path)
    if (receipt["status"] != "AUTHENTICATED_ROLE_READY"
            or receipt["identity"] != legacy_io._role_identity(fold, "test", registered)
            or receipt["archive_sha256"] != common.sha(archive_path)):
        raise ValueError("LEGACY_TARGET_ROLE_IDENTITY_MISMATCH")
    fields = ("raw", "point_mask", "reference", "physical_features", "physical_mask",
              "ids", "domains", "query_records", "target_encoded", "score_mask",
              "anchor_label_encoded", "anchor_capacity_state")
    with np.load(archive_path, allow_pickle=False) as archive:
        pack = {key: archive[key] for key in fields}
    np.testing.assert_array_equal(pack["ids"], registered["folds"][fold]["target_ids"])
    np.testing.assert_array_equal(pack["query_records"], common.QUERY)
    if len(pack["ids"]) != common.DOMAIN_COUNTS[fold] or not np.all(pack["domains"] == fold):
        raise ValueError("LEGACY_TARGET_COHORT_MISMATCH")
    return pack, receipt["archive_sha256"]


def _original_output(common, score, unit, pack):
    name = unit["name"]
    receipt_path = common.PUBLIC / "evaluation_receipts" / (name + ".json")
    receipt = common.read(receipt_path)
    fit = common.read(common.PUBLIC / "fits" / (name + ".json"))
    directory = common.PRIVATE / "evaluations" / name
    archive_path = directory / "target.npz"
    anchor_path = directory / "target_anchor_change.csv"
    target = receipt["roles"]["target"]
    if (receipt["status"] != "COMPLETE" or receipt["unit"] != unit
            or receipt["lock_sha256"] != OLD_LOCK_SHA
            or receipt["source_seal_sha256"] != OLD_SEAL_SHA
            or receipt["selected_checkpoint_sha256"] != fit["selected_checkpoint_sha256"]
            or common.sha(archive_path) != target["archive_sha256"]
            or common.sha(anchor_path) != target["anchor_change_sha256"]):
        raise ValueError("LEGACY_F_EVALUATION_IDENTITY_MISMATCH")
    with np.load(archive_path, allow_pickle=False) as archive:
        for key in ("ids", "domains", "target_encoded", "score_mask", "query_records",
                    "anchor_label_encoded", "anchor_capacity_state"):
            np.testing.assert_array_equal(archive[key], pack[key])
        np.testing.assert_array_equal(score.dense_from_queries(archive["queries"]), archive["prediction"])
        prediction = archive["prediction"]
        anchor = archive["anchor"]
    with anchor_path.open(encoding="utf-8", newline="") as stream:
        anchor_rows = list(csv.DictReader(stream))
    return dict(receipt_sha256=common.sha(receipt_path), archive_sha256=target["archive_sha256"],
                selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                selected_update=fit["selected_update"], prediction=prediction, anchor=anchor,
                metrics=target["metrics"], anchor_rows=anchor_rows)


def _append_event(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _batch_predictions(network, pack, path, intervention, device, microbatch, legacy_io, torch):
    result = dict(queries=[], anchor=[])
    log = path / "FORWARD_EVENTS.jsonl"
    with torch.inference_mode():
        for first in range(0, len(pack["ids"]), microbatch):
            count = min(microbatch, len(pack["ids"]) - first)
            saved = path / f"batch_{first:03d}.npz"
            if not saved.is_file():
                values = legacy_io.inputs(pack, slice(first, first + count), device)
                values["physical_features"] = torch.zeros_like(values["physical_features"])
                if intervention == "all_physical_zero":
                    values["physical_mask"] = torch.zeros_like(values["physical_mask"])
                _append_event(log, dict(event="FORWARD_BEGIN", first=first, cells=count))
                began = time.perf_counter()
                try:
                    output = network(**values, return_context=True)
                    arrays = {key: output[key].detach().float().cpu().numpy() for key in result}
                    if not all(np.isfinite(value).all() for value in arrays.values()):
                        raise ValueError("NONFINITE_INTERVENTION_PREDICTIONS")
                    seconds = time.perf_counter() - began
                    temporary = saved.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.savez(stream, **arrays)
                        stream.flush()
                        os.fsync(stream.fileno())
                    temporary.replace(saved)
                    _append_event(log, dict(event="FORWARD_STORED", first=first,
                                            cells=count, wall_seconds=seconds))
                except Exception as error:
                    _append_event(log, dict(event="FORWARD_ERROR", first=first, cells=count,
                                            error_type=type(error).__name__,
                                            wall_seconds=time.perf_counter() - began))
                    raise
            with np.load(saved, allow_pickle=False) as archive:
                for key, shape in (("queries", (count, 128)), ("anchor", (count,))):
                    value = archive[key]
                    if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                        raise ValueError("INVALID_RESUME_INTERVENTION_BATCH")
                    result[key].append(value)
    return {key: np.concatenate(parts) for key, parts in result.items()}


def _paired_summary(score, pack, original, predictions, metrics, decomposition):
    legal = pack["score_mask"] & (score.native_soh(pack["target_encoded"]) > .01)
    delta = score.native_soh(predictions) - score.native_soh(original["prediction"])
    old_anchor = {(row["battery_id"], row["window"]): row for row in original["anchor_rows"]}
    new_anchor = {(row["battery_id"], row["window"]): row for row in decomposition}
    if old_anchor.keys() != new_anchor.keys():
        raise ValueError("INTERVENTION_CHANGED_LEGAL_ANCHOR_SUPPORT")
    rows = []
    for window, (start, stop) in score.WINDOWS.items():
        old = original["metrics"][window]
        new = metrics[window]
        for key in ("registered_cells", "cells", "points"):
            if old[key] != new[key]:
                raise ValueError("INTERVENTION_CHANGED_FROZEN_SCORE_SUPPORT")
        record = dict(window=window, first_record=start, last_record=stop,
                      registered_cells=new["registered_cells"], scored_cells=new["cells"],
                      scored_points=new["points"])
        for key in SCORE_METRICS:
            before, after = old["cell_equal"][key], new["cell_equal"][key]
            record.update({f"original_{key}": before, f"intervened_{key}": after,
                           f"intervention_minus_original_{key}":
                               None if before is None else after - before})
        support = legal[:, start - 1:stop]
        abs_change = [np.abs(value[mask]).mean()
                      for value, mask in zip(delta[:, start - 1:stop], support) if mask.any()]
        record["prediction_change_native_abs_cell_equal"] = (
            float(np.mean(abs_change)) if abs_change else None)
        anchor_keys = [key for key in old_anchor if key[1] == window]
        if any(int(old_anchor[key]["points"]) != new_anchor[key]["points"] for key in anchor_keys):
            raise ValueError("INTERVENTION_CHANGED_LEGAL_ANCHOR_POINT_SUPPORT")
        record["anchor_scored_cells"] = len(anchor_keys)
        record["anchor_scored_points"] = sum(new_anchor[key]["points"] for key in anchor_keys)
        for metric in ANCHOR_METRICS:
            before = float(np.mean([float(old_anchor[key][metric]) for key in anchor_keys])) if anchor_keys else None
            after = float(np.mean([new_anchor[key][metric] for key in anchor_keys])) if anchor_keys else None
            record.update({f"original_{metric}": before, f"intervened_{metric}": after,
                           f"intervention_minus_original_{metric}":
                               None if before is None else after - before})
        rows.append(record)
    return rows


def _task(common, score, legacy_io, torch, network, pack, original, identity, directory,
          intervention, device, microbatch):
    directory.mkdir(parents=True, exist_ok=True)
    binding_path = directory / "IDENTITY.json"
    if binding_path.is_file():
        if common.read(binding_path) != identity:
            raise ValueError("INTERVENTION_RESUME_IDENTITY_MISMATCH")
    else:
        common.write(binding_path, identity)
    complete = directory / "COMPLETE.json"
    if complete.is_file():
        receipt = common.read(complete)
        if any(common.sha(directory / key) != value for key, value in receipt["sha256"].items()):
            raise ValueError("INTERVENTION_COMPLETION_ARTIFACT_MISMATCH")
        return receipt
    started = time.perf_counter()
    cuda_device = torch.device(device).type == "cuda"
    if cuda_device:
        torch.cuda.reset_peak_memory_stats(device)
    output = _batch_predictions(network, pack, directory, intervention, device, microbatch,
                                legacy_io, torch)
    peak_gpu_allocated_bytes = torch.cuda.max_memory_allocated(device) if cuda_device else None
    prediction = score.dense_from_queries(output["queries"])
    metrics, rows = score.score_soh(prediction, pack["target_encoded"], pack["score_mask"],
                                    pack["domains"], pack["ids"])
    decomposition = score.anchor_change_decomposition(
        prediction, output["anchor"], pack["target_encoded"], pack["anchor_label_encoded"],
        pack["score_mask"], pack["anchor_capacity_state"] == 1, pack["domains"], pack["ids"])
    comparison = _paired_summary(score, pack, original, prediction, metrics, decomposition)
    score._save_arrays(directory / "predictions.npz",
                       dict(ids=pack["ids"], domains=pack["domains"], prediction=prediction, **output))
    score.write_csv(directory / "cells.csv", rows)
    score.write_csv(directory / "anchor_change.csv", decomposition)
    events = [json.loads(line) for line in (directory / "FORWARD_EVENTS.jsonl").read_text(
        encoding="utf-8").splitlines()]
    forward_started = sum(event["event"] == "FORWARD_BEGIN" for event in events)
    forward_stored = sum(event["event"] == "FORWARD_STORED" for event in events)
    forward_errors = sum(event["event"] == "FORWARD_ERROR" for event in events)
    receipt = dict(status="COMPLETE", identity=identity, windows=comparison,
                   attempted_forward_calls=forward_started, recorded_forward_completions=forward_stored,
                   recorded_forward_errors=forward_errors,
                   unresolved_forward_events=forward_started - forward_stored - forward_errors,
                   unique_prediction_microbatches=len(list(directory.glob("batch_*.npz"))),
                   known_forward_seconds=sum(event.get("wall_seconds", 0.) for event in events),
                   completed_invocation_wall_seconds=time.perf_counter() - started,
                   peak_gpu_allocated_bytes=peak_gpu_allocated_bytes,
                   optimizer_updates=0,
                   sha256={name: common.sha(directory / name) for name in (
                       "predictions.npz", "cells.csv", "anchor_change.csv", "FORWARD_EVENTS.jsonl")})
    common.write(complete, receipt)
    return receipt


def _main(legacy_root, device, microbatch, threads):
    legacy_root = Path(legacy_root).resolve(strict=True)
    loaded = sys.modules.get("scripts.sr111_physical_view_v1.common")
    if loaded is not None and loaded.ROOT.resolve() != legacy_root:
        # The unified runner has already imported the inherited copy. Isolate the
        # legacy-byte verification in a fresh interpreter with its own imports.
        subprocess.run(
            [sys.executable, "-B", "-m", f"scripts.{RUN_DIRECTORY}.interventions",
             "--legacy-root", str(legacy_root), "--device", str(device),
             "--microbatch", str(microbatch), "--threads", str(threads)],
            cwd=ROOT, check=True,
        )
        return

    import torch

    common, legacy_io, score, training = _old_modules(legacy_root)
    from scripts.common_flow_state_encoder_factorial.common import process_lock
    matrix = _matrix_binding(ROOT, common)
    if (common.sha(common.REPORT / "EXPERIMENT_LOCK.json") != OLD_LOCK_SHA
            or common.sha(common.REPORT / "SOURCE_SELECTIONS_SEALED.json") != OLD_SEAL_SHA):
        raise ValueError("REQUIRED_PREVIOUS_EXPERIMENT_LOCK_AND_SEAL")
    private = ROOT / ".cache" / RUN_DIRECTORY / "interventions"
    public = ROOT / "results" / RUN_DIRECTORY
    report = ROOT / "research" / RUN_DIRECTORY / "report"
    receipt_path = report / "FROZEN_F_PATH_INTERVENTIONS_RECEIPT.json"
    comparison_path = public / "FROZEN_F_PATH_INTERVENTIONS.csv"
    costs_path = public / "FROZEN_F_PATH_INTERVENTION_COSTS.csv"
    if receipt_path.is_file():
        existing = common.read(receipt_path)
        if (existing["status"] != "COMPLETE" or existing["model_level_tasks"] != 24
                or existing["intervention_domain_seed_window_rows"] != 144
                or existing["optimizer_updates"] != 0
                or existing["previous_source_seal_sha256"] != OLD_SEAL_SHA
                or existing["previous_lock_sha256"] != OLD_LOCK_SHA
                or existing["implementation_sha256"] not in (
                    ORIGINAL_EXECUTED_IMPLEMENTATION_SHA, common.sha(Path(__file__)))
                or any(existing[key] != value for key, value in matrix.items())
                or existing["native_metric_summary_sha256"] != common.sha(comparison_path)
                or existing["per_task_cost_sha256"] != common.sha(costs_path)):
            raise ValueError("COMPLETED_S0_PATH_RECEIPT_IDENTITY_MISMATCH")
        print("F_PATH_ALL_24_COMPLETED_TASKS_REUSED_WITHOUT_FORWARD", flush=True)
        return existing
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device_object = torch.device(device)
    environment = dict(system=platform.system(), python=platform.python_version(),
                       torch=str(torch.__version__), numpy=str(np.__version__), device=device,
                       threads=threads, precision="FP32", microbatch=microbatch,
                       GPU=(torch.cuda.get_device_name(device_object)
                            if device_object.type == "cuda" else None))
    rows, costs = [], []
    with process_lock(private / "process.lock"):
        began = time.perf_counter()
        common.verify_source_seal()
        lock = common.read(common.REPORT / "EXPERIMENT_LOCK.json")
        registered = common.bindings()
        for fold in FOLDS:
            pack, pack_sha = _existing_target(fold, common, legacy_io, registered)
            for unit in (unit for unit in common.units() if unit["fold"] == fold and unit["arm"] == "F"):
                original = _original_output(common, score, unit, pack)
                network, _ = training.initialized_model(unit, lock)
                checkpoint_path = common.PRIVATE / "fits" / unit["name"] / "selected.pt"
                if common.sha(checkpoint_path) != original["selected_checkpoint_sha256"]:
                    raise ValueError("INTERVENTION_SELECTED_CHECKPOINT_IDENTITY_MISMATCH")
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                if checkpoint["unit"] != unit or checkpoint["state"]["update"] != original["selected_update"]:
                    raise ValueError("INTERVENTION_CHECKPOINT_UNIT_OR_SELECTED_STEP_MISMATCH")
                network.load_state_dict(checkpoint["model"], strict=True)
                network.eval().requires_grad_(False).to(device)
                if network.physical_adapter.bias is not None:
                    raise ValueError("ZERO_VALUES_AND_MASK_MUST_ZERO_THE_PHYSICAL_RESIDUAL")
                for condition in CONDITIONS:
                    identity = dict(unit=unit, intervention=condition, environment=environment,
                                    matrix=matrix, original_receipt_sha256=original["receipt_sha256"],
                                    original_prediction_sha256=original["archive_sha256"],
                                    selected_checkpoint_sha256=original["selected_checkpoint_sha256"],
                                    target_pack_sha256=pack_sha, code_sha256=common.sha(Path(__file__)))
                    receipt = _task(common, score, legacy_io, torch, network, pack, original, identity,
                                    private / unit["name"] / condition, condition, device, microbatch)
                    key = dict(unit=unit["name"], domain=fold, seed=unit["seed"], intervention=condition)
                    rows.extend(dict(key, **window) for window in receipt["windows"])
                    costs.append(dict(key, **{key: receipt[key] for key in (
                        "attempted_forward_calls", "recorded_forward_completions", "recorded_forward_errors",
                        "unresolved_forward_events", "unique_prediction_microbatches",
                        "known_forward_seconds", "completed_invocation_wall_seconds",
                        "peak_gpu_allocated_bytes", "optimizer_updates")}))
                    print("F_PATH_TASK_COMPLETE", unit["name"], condition, len(costs), flush=True)
                del network, checkpoint
            del pack
        if len(costs) != 24 or len(rows) != 144 or len({(row["unit"], row["intervention"]) for row in costs}) != 24:
            raise ValueError("EXACT_24_REGISTERED_INTERVENTION_TASKS_REQUIRED")
        score.write_csv(comparison_path, rows)
        score.write_csv(costs_path, costs)
        common.write(receipt_path, dict(
            status="COMPLETE", previous_lock_sha256=OLD_LOCK_SHA, previous_source_seal_sha256=OLD_SEAL_SHA,
            **matrix, implementation_sha256=common.sha(Path(__file__)),
            model_level_tasks=24, original_F_outputs_reused=12, original_F_forward_calls=0,
            windows=list(score.WINDOWS), intervention_domain_seed_window_rows=144,
            optimizer_updates=0, optimizer_constructed=False, selected_checkpoint_ids_unchanged=True,
            targets_used_only_for_scoring=True, target_cells=319,
            attempted_forward_calls=sum(row["attempted_forward_calls"] for row in costs),
            recorded_forward_completions=sum(row["recorded_forward_completions"] for row in costs),
            recorded_forward_errors=sum(row["recorded_forward_errors"] for row in costs),
            unresolved_forward_events=sum(row["unresolved_forward_events"] for row in costs),
            known_forward_seconds=sum(row["known_forward_seconds"] for row in costs),
            current_invocation_wall_seconds=time.perf_counter() - began,
            native_metric_summary_sha256=common.sha(comparison_path),
            per_task_cost_sha256=common.sha(costs_path), environment=environment,
            relation="frozen_path_sensitivity_on_original_matched_support",
            raw_outputs_and_per_cell_values_private=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    arguments = parser.parse_args()
    if arguments.microbatch < 1 or arguments.threads < 1:
        parser.error("Positive microbatch and thread counts required")
    _main(arguments.legacy_root.resolve(strict=True), arguments.device,
          arguments.microbatch, arguments.threads)


if __name__ == "__main__":
    main()
