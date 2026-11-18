"""Summarize completed source and evaluation costs without opening target arrays."""
from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import time

from . import common as c


FOLD_CELLS = {"MATR": 103, "HUST": 44, "MICH": 30, "ISU_ILCC": 142}
VISITS = ("main_future_label_visits", "main_anchor_label_visits",
          "auxiliary_future_label_visits", "auxiliary_anchor_label_visits",
          "diagnostic_target_visits", "diagnostic_valid_cell_visits")
SOURCE_COSTS = ("sample_presentations", "training_seconds", "validation_seconds",
                "checkpoint_seconds", "cuda_event_seconds", "failure_records",
                "recoveries", "recovered_pending_updates",
                "failed_invocation_wall_seconds_from_logged_boundaries",
                "failures_without_invocation_start", "physical_step_attempts_started",
                "complete_tmp_commits_backfilled", "invocations", *VISITS)
NORMAL_SCOPE = (
    "evaluation-call wall after deterministic setup; includes target/source pack loading and "
    "identity checks, model/checkpoint loading, source prediction replay, target prediction, "
    "scoring and saved-array hashing; excludes receipt write and earlier failed invocations"
)
OFF_SCOPE = (
    "last successful per-model OFF invocation after model/checkpoint/pack loading; includes "
    "microbatch prediction or stored-batch reuse, transfers, array writes, scoring and hashes; "
    "excludes outer setup and earlier interrupted invocation wall"
)
OFF_FORWARD_SCOPE = (
    "sum of recorded per-microbatch completion/error wall; forward, CPU transfer and compressed "
    "microbatch-array write; known failed attempts included; unresolved events have unknown duration"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonnegative(value, field):
    require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
            "Finite nonnegative recorded cost required: " + field)
    return value


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def completion_guard():
    """Require complete source, normal/OFF evaluation and independent array audit first."""
    units = c.units()
    required = [c.REPORT / name for name in (
        "SOURCE_SELECTIONS_SEALED.json", "SOURCE_EXECUTION_AUDIT.json",
        "FROZEN_RESIDUAL_OFF_RECEIPT.json", "TARGET_ARRAY_RECALCULATION.json")]
    required += [c.PUBLIC / name for name in (
        "RUNS.csv", "VALUE_ANALYSIS_RECEIPT.json", "FROZEN_RESIDUAL_OFF_COSTS.csv")]
    required += [c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json") for unit in units]
    required += [c.PRIVATE / "residual_off" / unit["name"] / "COMPLETE.json" for unit in units]
    missing = [path.relative_to(c.ROOT).as_posix() for path in required if not path.is_file()]
    require(not missing, "Finish all registered stages before cost reporting: " + ", ".join(missing))
    seal = c.verify_source_seal()
    source = c.read(c.REPORT / "SOURCE_EXECUTION_AUDIT.json")
    require(source["status"] == "PASS" and source["audited_complete_fits"] == 24
            and source["pending_fits"] == source["failed_fits"] == 0
            and source["execution_lock_sha256"] == c.sha(c.REPORT / "EXPERIMENT_LOCK.json")
            and source["cost_table_sha256"] == c.sha(c.PUBLIC / "RUNS.csv"),
            "Complete current 24-fit source audit required")
    analysis = c.read(c.PUBLIC / "VALUE_ANALYSIS_RECEIPT.json")
    require(analysis["status"] == "COMPLETE" and analysis["stage"] == "final"
            and analysis["seeded_units"] == 60
            and set(analysis["new_target_evaluations"]) == {unit["name"] for unit in units}
            and analysis["new_source_seal_sha256"] == c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
            "Complete current five-model final evaluation required")
    arrays = c.read(c.REPORT / "TARGET_ARRAY_RECALCULATION.json")
    require(arrays["status"] == "PASS" and arrays["stage"] == "final"
            and arrays["units_count"] == 60 and arrays["new_units"] == 24
            and arrays["input_analysis_receipt_sha256"] == c.sha(c.PUBLIC / "VALUE_ANALYSIS_RECEIPT.json"),
            "Final independent 60-unit array recalculation must pass")
    off = c.read(c.REPORT / "FROZEN_RESIDUAL_OFF_RECEIPT.json")
    require(off["status"] == "COMPLETE" and off["new_model_level_tasks"] == 24
            and off["new_unique_prediction_microbatches"] == 246
            and off["optimizer_updates"] == 0
            and off["source_seal_sha256"] == c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
            "Complete registered 24-task frozen OFF diagnostics required")
    require(all(c.sha(c.PUBLIC / name) == digest for name, digest in off["public_sha256"].items()),
            "Completed OFF public cost/summary identities changed")
    return units, seal, source, analysis, off


def evaluation_rows(units, seal, source, analysis, off):
    costs = csv_rows(c.PUBLIC / "FROZEN_RESIDUAL_OFF_COSTS.csv")
    by_off = {row["unit"]: row for row in costs}
    require(len(costs) == len(by_off) == 24 and set(by_off) == {unit["name"] for unit in units},
            "All 24 unique OFF cost records required")
    by_source = {row["unit"]: row for row in source["units"]}
    result, replay = [], {}
    for unit in units:
        name = unit["name"]
        fit_path = c.PUBLIC / "fits" / (name + ".json")
        fit = c.read(fit_path)
        path = c.PUBLIC / "evaluation_receipts" / (name + ".json")
        normal = c.read(path)
        require(normal["status"] == "COMPLETE" and normal["unit"] == unit
                and normal["source_seal_sha256"] == c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json")
                and normal["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                and c.sha(fit_path) == seal["fit_receipt_sha256"][name]
                and c.sha(path) == analysis["new_target_evaluations"][name]["receipt_sha256"]
                and normal["target_used_for_selection"] is False
                and normal["additional_optimizer_updates"] == 0,
                "Authenticated source-selected normal evaluation required: " + name)
        differences = normal["source_selected_prediction_replay"]
        require(set(differences) == {"queries", "anchor", "prediction"},
                "All original source-prediction replay fields required")
        replay[name] = {key: nonnegative(value, key) for key, value in differences.items()}
        base = dict(unit=name, arm=unit["arm"], domain=unit["fold"], seed=unit["seed"],
            target_cells=FOLD_CELLS[unit["fold"]], additional_optimizer_updates=0)
        result.append(dict(base, stage="normal_target_evaluation",
            wall_seconds=nonnegative(normal["wall_seconds"], "normal wall_seconds"),
            wall_seconds_scope=NORMAL_SCOPE, known_forward_seconds=None, known_forward_scope=None,
            attempted_forward_calls=None, recorded_forward_completions=None, recorded_forward_errors=None,
            unresolved_forward_events=None, unique_prediction_microbatches=None,
            registered_target_microbatches=math.ceil(FOLD_CELLS[unit["fold"]] / 8),
            peak_gpu_allocated_bytes=None, inference_device=normal["inference_device"],
            inference_system=None, inference_GPU=None,
            source_training_system=by_source[name]["system"],
            source_replay_max_absolute_difference=max(differences.values()), receipt_sha256=c.sha(path)))
        complete_path = c.PRIVATE / "residual_off" / name / "COMPLETE.json"
        complete = c.read(complete_path)
        require(complete["status"] == "COMPLETE" and complete["identity"]["unit"] == unit
                and complete["identity"]["normal"]["receipt_sha256"] == c.sha(path)
                and complete["identity"]["source_seal_sha256"] == normal["source_seal_sha256"]
                and complete["optimizer_updates"] == 0 and complete["model_state_unchanged"],
                "Authenticated same-weight OFF task required: " + name)
        recorded = by_off[name]
        keys = ("attempted_forward_calls", "recorded_forward_completions", "recorded_forward_errors",
                "unresolved_forward_events", "unique_prediction_microbatches")
        for key in keys:
            require(int(recorded[key]) == complete[key] >= 0, "OFF cost count identity: " + key)
        for key in ("known_forward_seconds", "completed_invocation_wall_seconds"):
            require(float(recorded[key]) == nonnegative(complete[key], key), "OFF timing identity: " + key)
        require(complete["unique_prediction_microbatches"] == math.ceil(FOLD_CELLS[unit["fold"]] / 8),
                "Registered eight-battery OFF microbatches required")
        environment = complete["identity"]["environment"]
        result.append(dict(base, stage="frozen_whole_residual_OFF",
            wall_seconds=complete["completed_invocation_wall_seconds"], wall_seconds_scope=OFF_SCOPE,
            known_forward_seconds=complete["known_forward_seconds"], known_forward_scope=OFF_FORWARD_SCOPE,
            **{key: complete[key] for key in keys},
            registered_target_microbatches=math.ceil(FOLD_CELLS[unit["fold"]] / 8),
            peak_gpu_allocated_bytes=complete["peak_gpu_allocated_bytes"],
            inference_device=environment["device"], inference_system=environment["system"],
            inference_GPU=environment.get("GPU"), source_training_system=by_source[name]["system"],
            source_replay_max_absolute_difference=None, receipt_sha256=c.sha(complete_path)))
    require(sum(row["unique_prediction_microbatches"] for row in result
                if row["stage"] == "frozen_whole_residual_OFF") == 246,
            "Exactly 246 unique new OFF microbatches required")
    return result, replay


def run_costs():
    began = time.perf_counter()
    units, seal, source, analysis, off = completion_guard()
    source_rows = source["units"]
    require({row["unit"] for row in source_rows} == {unit["name"] for unit in units}
            and all(row["status"] == "PASS" for row in source_rows), "Current audited source rows required")
    platforms = dict(Counter(row["system"] for row in source_rows))
    require(platforms == {"Windows": 4, "Linux": 20}, "Registered four Windows/twenty Linux source fits required")
    acceptance = c.read(c.REPORT / "ACCEPTANCE.json")
    require(acceptance["status"] == "PASS" and acceptance["optimizer_updates"] == 0
            and acceptance["optimizer_constructed"] is False and acceptance["target_arrays_read"] is False,
            "Original zero-update acceptance required")
    spec = c.read(c.CONFIG / "SPEC.json")
    previous = [c.read(c.ORIGINAL_REPORT / "SOURCE_SELECTIONS_SEALED.json"),
                c.read(c.PARENT_REPORT / "SOURCE_SELECTIONS_SEALED.json")]
    prior_updates = sum(item["successful_updates"] for item in previous)
    prior_fits = sum(len(item["fit_receipt_sha256"]) for item in previous)
    require(prior_updates == spec["prior_successful_updates"] == 284100 and prior_fits == 84,
            "Original 84 fits/284100-update lineage required")
    rows, replay = evaluation_rows(units, seal, source, analysis, off)
    path = c.PUBLIC / "EVALUATION_COSTS.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    update_count = sum(row["successful_updates"] for row in source_rows)
    require(update_count == source["successful_updates"] == seal["successful_updates"] <= 96000,
            "Audited/sealed successful-update counts differ")
    costs = {key: sum(nonnegative(row[key], key) for row in source_rows) for key in SOURCE_COSTS}
    require(costs["diagnostic_target_visits"] == costs["diagnostic_valid_cell_visits"] == 0,
            "No diagnostic supervision in either registered control")
    failure_types = Counter()
    for row in source_rows:
        failure_types.update(row["failure_types"])
    result = dict(status="COMPLETE", registered_new_fits=24, completed_new_fits=24,
        failed_or_pending_logical_fits=0, prior_completed_fits=prior_fits,
        cumulative_completed_fits=prior_fits + 24, prior_successful_updates=prior_updates,
        new_successful_updates=update_count, cumulative_successful_updates=prior_updates + update_count,
        registered_new_update_cap=96000, debugging_optimizer_updates=0,
        training_platform_counts=platforms, source_costs=costs,
        source_failure_types=dict(failure_types), source_audit_wall_seconds=source["wall_seconds"],
        source_score_recalculation_max_absolute_difference=source["maximum_source_score_replay_absolute_difference"],
        source_selected_prediction_replay_tasks=24,
        source_selected_prediction_replay_max_absolute_difference=max(
            max(values.values()) for values in replay.values()),
        source_selected_prediction_replay_max_by_field={key: max(value[key] for value in replay.values())
            for key in ("queries", "anchor", "prediction")},
        normal_target_evaluation=dict(tasks=24, optimizer_updates=0,
            summed_unit_wall_seconds=sum(row["wall_seconds"] for row in rows
                if row["stage"] == "normal_target_evaluation"), wall_seconds_scope=NORMAL_SCOPE,
            registered_target_prediction_microbatches=246, actual_forward_attempt_count="not_logged"),
        frozen_OFF_evaluation=dict(tasks=24, optimizer_updates=0,
            unique_prediction_microbatches=246,
            summed_unit_last_successful_invocation_wall_seconds=sum(row["wall_seconds"] for row in rows
                if row["stage"] == "frozen_whole_residual_OFF"), wall_seconds_scope=OFF_SCOPE,
            known_forward_seconds=off["known_forward_seconds"], known_forward_scope=OFF_FORWARD_SCOPE,
            attempted_forward_calls=off["attempted_forward_calls"],
            recorded_forward_completions=off["recorded_forward_completions"],
            recorded_forward_errors=off["recorded_forward_errors"],
            unresolved_forward_events=off["unresolved_forward_events"],
            global_final_invocation_wall_seconds=off["invocation_wall_seconds"],
            global_invocation_scope="one outer diagnostics invocation, including old prediction loading, setup, OFF tasks and summaries"),
        reused_prior_normal_evaluation_tasks=36, reused_prior_OFF_tasks=12,
        new_main_evaluation_units=24, combined_five_model_main_evaluation_units=60,
        cost_scope=dict(
            source_CUDA_event="recorded forward/backward/clip interval; host dispatch gaps and shared GPU contention possible",
            unit_time_sums="cumulative unit costs; parallel experiment elapsed wall time requires separate scheduler start/end evidence",
            failure_wall="overlaps committed work counted in cumulative training; reported separately and never added again",
            unavailable_full_project_elapsed_wall_seconds=None,
            unmeasured_or_partial="source preparation/transfer/startup and earlier evaluation failures may be outside receipt timers",
            source_cost_table="RUNS.csv retains per-fit training, source-validation, checkpoint and failure/recovery costs",
            evaluation_cost_table="EVALUATION_COSTS.csv separates 24 normal and 24 OFF tasks"),
        provenance=dict(implementation_sha256=c.sha(Path(__file__)),
            source_audit_sha256=c.sha(c.REPORT / "SOURCE_EXECUTION_AUDIT.json"),
            source_seal_sha256=c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
            target_array_audit_sha256=c.sha(c.REPORT / "TARGET_ARRAY_RECALCULATION.json"),
            frozen_OFF_receipt_sha256=c.sha(c.REPORT / "FROZEN_RESIDUAL_OFF_RECEIPT.json"),
            runs_csv_sha256=c.sha(c.PUBLIC / "RUNS.csv"), evaluation_costs_csv_sha256=c.sha(path)),
        additional_model_forwards=0, additional_optimizer_updates=0,
        target_array_reads_by_this_cost_script=0, wall_seconds=time.perf_counter() - began)
    c.write(c.REPORT / "EXECUTION_TOTALS.json", result)
    print("PHYSICAL_VALUE_COST_SUMMARY_COMPLETE", update_count, flush=True)
    return result


if __name__ == "__main__":
    run_costs()
