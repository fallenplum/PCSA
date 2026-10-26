"""Locked-source prediction analysis; no trainer, torch, forward, or optimizer.

Only the sixteen explicitly supplied source-validation NPZ files are opened.
The existing pure-NumPy finalizer authenticates their schema and reference
metrics.  All individual predictions/targets/identities and Oracle arrays are
written only to private_root.  Returned tables contain aggregates and hashes.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from scripts import finalize_autonomous_capacity_baselines as legacy
from .oracle import (interpolation_matrix, masked_least_squares_oracle,
                     sampled_node_oracle)


TASKS = tuple(legacy.TASKS)
SEEDS = tuple(legacy.SEEDS)
OBJECTIVES = ("MSE", "L1")
COHORTS = ("full_support", "sample_common_support")
WINDOWS = dict(legacy.WINDOWS)
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse",
           "centered_mse", "centered_rmse", "local_cross_term",
           "full_bias", "global_level_mse", "global_residual_mse",
           "global_cross_term", "negative_prediction_fraction")
ABS_TOL = 1e-12
REL_TOL = 1e-10
SOURCE_PACK_NAME = "selected_source_val_predictions_labels_masks.npz"
# Exact pre-existing C-v1 query-supervision rule, independent of its saved
# float32 interpolation positions.  No grid is selected from target values.
NODE_SAMPLE_INDICES = np.rint(np.linspace(100, 4999, 128, dtype=np.float64)).astype(np.int64)


def _need(condition: bool, reason: str):
    if not condition:
        raise RuntimeError(reason)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mean(values):
    values = list(values)
    return math.fsum(float(value) for value in values) / len(values) if values else None


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _close(actual, expected, context, audit):
    actual, expected = float(actual), float(expected)
    _need(math.isfinite(actual) and math.isfinite(expected), "NONFINITE_ARITHMETIC_CHECK")
    discrepancy = abs(actual - expected)
    audit["max_moment_or_identity_absolute_discrepancy"] = max(
        audit["max_moment_or_identity_absolute_discrepancy"], discrepancy)
    audit["independent_numeric_comparisons"] += 1
    tolerance = ABS_TOL + REL_TOL * max(1.0, abs(actual), abs(expected))
    _need(discrepancy <= tolerance, f"NUMERICAL_RECOMPUTATION_FAILED:{context}")


def _entries(entries, source_root):
    _need(isinstance(entries, (list, tuple)) and len(entries) == 16, "EXACT_SIXTEEN_SOURCE_ENTRIES_REQUIRED")
    expected = {(task, seed, objective) for task in TASKS for seed in SEEDS for objective in OBJECTIVES}
    seen, paths = set(), set()
    checked = []
    for entry in entries:
        _need(isinstance(entry, dict), "ENTRY_MUST_BE_MAPPING")
        required = {"objective", "task", "seed", "unit_id", "pack_relative", "sha256",
                    "count", "expected_grid", "reference_summary"}
        _need(required <= set(entry), "INCOMPLETE_SOURCE_ENTRY")
        key = (entry["task"], entry["seed"], entry["objective"])
        _need(key in expected and key not in seen, "DUPLICATE_OR_UNREGISTERED_SOURCE_ENTRY")
        _need(entry["unit_id"] == f"{entry['task']}__BS_MLP__seed{entry['seed']}", "UNIT_IDENTITY_CHANGED")
        _need(type(entry["count"]) is int and entry["count"] > 0, "NONEMPTY_SOURCE_COHORT_REQUIRED")
        relative = Path(entry["pack_relative"])
        _need(not relative.is_absolute() and relative.parts and relative.parts[0] == ".cache" and
              ".." not in relative.parts and relative.name == SOURCE_PACK_NAME,
              "ONLY_EXPLICIT_SELECTED_SOURCE_VALIDATION_PACKS_ALLOWED")
        path = (source_root / relative).resolve()
        _need(path.is_relative_to(source_root) and path.is_file() and path not in paths,
              "SOURCE_PACK_PATH_ESCAPE_MISSING_OR_DUPLICATE")
        _need(isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64,
              "INVALID_EXPECTED_SOURCE_HASH")
        seen.add(key)
        paths.add(path)
        checked.append((entry, path))
    _need(seen == expected, "SOURCE_OBJECTIVE_TASK_SEED_MATRIX_INCOMPLETE")
    return sorted(checked, key=lambda item: (TASKS.index(item[0]["task"]), item[0]["seed"], item[0]["objective"]))


def _read(entry, path, audit):
    _need(_sha(path) == entry["sha256"], "SOURCE_PREDICTION_HASH_CHANGED_BEFORE_OPEN")
    # Exactly nine explicit keys; no other archive or raw dataset is opened.
    with np.load(path, allow_pickle=False) as archive:
        _need(set(archive.files) == legacy.PREDICTION_KEYS, "SAVED_SOURCE_NPZ_KEYS_CHANGED")
        values = {key: np.array(archive[key], copy=True) for key in sorted(legacy.PREDICTION_KEYS)}
    audit["source_validation_npz_opens"] += 1
    _need(_sha(path) == entry["sha256"], "SOURCE_PREDICTION_HASH_CHANGED_DURING_OPEN")
    discrepancy = legacy.verify_prediction_archive(values, entry["expected_grid"], entry["count"])
    audit["max_legacy_interpolation_absolute_discrepancy"] = max(
        audit["max_legacy_interpolation_absolute_discrepancy"], float(discrepancy))
    summary, old_rows, score, identity_error = legacy.independent_metrics(values)
    legacy.assert_same(summary, entry["reference_summary"], "registered_source_receipt_summary")
    audit["reference_summaries_verified"] += 1
    audit["max_legacy_window_MSE_identity_error"] = max(
        audit["max_legacy_window_MSE_identity_error"], float(identity_error))
    _need(np.isfinite(values["anchor_encoded"]).all(), "NONFINITE_OBSERVED_ANCHOR")
    return {"entry": entry, "values": values, "score": score, "legacy_rows": old_rows,
            "identity": legacy.cohort_hash(values)}


def _moments(prediction, target, mask, ids, domains, meta, audit):
    """Own FP64/fsum implementation; self-centered and full-bias windows.

    Self-centered window MSE = level + centered + local_cross (rounding only).
    Full-bias window MSE = global_level + global_residual + global_cross.
    Full-bias terms use this method's FULL support in the current cohort,
    which is the same paired mask for every method in that cohort.
    """
    _need(prediction.shape == target.shape == mask.shape == (len(ids), 5000), "ANALYSIS_SHAPES_CHANGED")
    _need(mask.dtype == bool and np.isfinite(prediction[mask]).all() and np.isfinite(target[mask]).all(),
          "NONFINITE_SUPPORTED_NATIVE_ANALYSIS_VALUES")
    rows = []
    for i in range(len(ids)):
        full_error = prediction[i, mask[i]] - target[i, mask[i]]
        full_bias = _mean(full_error)
        for horizon, (start, stop) in WINDOWS.items():
            selected = mask[i, start:stop]
            n = int(selected.sum())
            row = {**meta, "battery_id": str(ids[i]), "domain": str(domains[i]),
                   "horizon": horizon, "support": n}
            if n:
                error = prediction[i, start:stop][selected] - target[i, start:stop][selected]
                truth = target[i, start:stop][selected]
                bias = _mean(error)
                mse = _mean(error * error)
                centered = error - bias
                local_level = bias * bias
                local_centered = _mean(centered * centered)
                local_cross = 2.0 * bias * _mean(centered)
                global_residual = error - full_bias
                global_level = full_bias * full_bias
                global_shape = _mean(global_residual * global_residual)
                global_cross = 2.0 * full_bias * _mean(global_residual)
                _close(mse, local_level + local_centered + local_cross, "self_centered_window", audit)
                _close(mse, global_level + global_shape + global_cross, "full_bias_window", audit)
                fields = dict(mape=100.0 * _mean(np.abs(error) / np.abs(truth)),
                              mae=_mean(np.abs(error)), rmse=math.sqrt(mse), bias=bias,
                              mse=mse, level_mse=local_level, centered_mse=local_centered,
                              centered_rmse=math.sqrt(local_centered), local_cross_term=local_cross,
                              full_bias=full_bias, global_level_mse=global_level,
                              global_residual_mse=global_shape, global_cross_term=global_cross,
                              negative_prediction_fraction=_mean(prediction[i, start:stop][selected] < 0))
                _need(all(math.isfinite(value) for value in fields.values()), "NONFINITE_ANALYSIS_MOMENT")
                # Independent reductions use NumPy rather than math.fsum.
                for key, check in (("mse", np.mean(np.square(error))),
                                   ("mae", np.mean(np.abs(error))),
                                   ("bias", np.mean(error)),
                                   ("centered_mse", np.mean(np.square(error - np.mean(error)))),
                                   ("mape", 100.0 * np.mean(np.abs(error) / np.abs(truth)))):
                    _close(fields[key], check, key, audit)
                row.update(fields)
            else:
                row.update(dict.fromkeys(METRICS, None))
            rows.append(row)
    return rows


def _unit_tables(private_rows):
    buckets = defaultdict(list)
    for row in private_rows:
        key = tuple(row[k] for k in ("cohort", "method", "task", "seed", "horizon"))
        buckets[key].append(row)
    units, domains = [], []
    for key, rows in buckets.items():
        cohort, method, task, seed, horizon = key
        meta = dict(cohort=cohort, method=method, task=task, seed=seed, horizon=horizon)
        present = [row for row in rows if row["support"] > 0]
        domain_rows = []
        for domain in sorted({row["domain"] for row in rows}):
            group = [row for row in present if row["domain"] == domain]
            registered = sum(row["domain"] == domain for row in rows)
            item = {**meta, "domain": domain, "registered_batteries": registered,
                    "batteries": len(group), "unsupported_batteries": registered - len(group),
                    "points": sum(row["support"] for row in group),
                    **{metric: _mean(row[metric] for row in group) for metric in METRICS}}
            domains.append(item)
            if group:
                domain_rows.append(item)
        units.append({**meta, "registered_batteries": len(rows), "batteries": len(present),
                      "unsupported_batteries": len(rows) - len(present),
                      "points": sum(row["support"] for row in present), "domains": len(domain_rows),
                      **{metric: _mean(row[metric] for row in domain_rows) for metric in METRICS}})
    return units, domains


def _aggregate(units):
    buckets = defaultdict(list)
    for row in units:
        buckets[tuple(row[key] for key in ("cohort", "method", "task", "horizon"))].append(row)
    tasks = []
    for (cohort, method, task, horizon), rows in buckets.items():
        expected = set(SEEDS) if method in OBJECTIVES else {None}
        _need({row["seed"] for row in rows} == expected, "AGGREGATION_SEED_REPLICATES_CHANGED")
        for field in ("registered_batteries", "batteries", "unsupported_batteries", "points", "domains"):
            _need(len({row[field] for row in rows}) == 1, "SAME_COHORT_SEED_SUPPORT_CHANGED")
        tasks.append(dict(cohort=cohort, method=method, task=task, horizon=horizon,
                          seed_replicates=len(rows) if method in OBJECTIVES else 0,
                          deterministic_oracle=method not in OBJECTIVES,
                          **{field: rows[0][field] for field in
                             ("registered_batteries", "batteries", "unsupported_batteries", "points", "domains")},
                          **{metric: _mean(row[metric] for row in rows) if all(row[metric] is not None for row in rows)
                             else None for metric in METRICS}))
    overall_buckets, seed_buckets = defaultdict(list), defaultdict(list)
    for row in tasks:
        overall_buckets[row["cohort"], row["method"], row["horizon"]].append(row)
    for row in units:
        seed_buckets[row["cohort"], row["method"], row["seed"], row["horizon"]].append(row)
    overall, seeds = [], []
    for (cohort, method, horizon), rows in overall_buckets.items():
        _need({row["task"] for row in rows} == set(TASKS), "FOUR_TASK_AGGREGATION_REQUIRED")
        present = [row for row in rows if row["mae"] is not None]
        overall.append(dict(cohort=cohort, method=method, horizon=horizon, tasks=4,
                            supported_tasks=len(present),
                            **{metric: _mean(row[metric] for row in present) for metric in METRICS}))
    for (cohort, method, seed, horizon), rows in seed_buckets.items():
        _need({row["task"] for row in rows} == set(TASKS), "FOUR_TASK_SEED_SUMMARY_REQUIRED")
        present = [row for row in rows if row["mae"] is not None]
        seeds.append(dict(cohort=cohort, method=method, seed=seed, horizon=horizon,
                          tasks=4, supported_tasks=len(present), deterministic_oracle=method not in OBJECTIVES,
                          **{metric: _mean(row[metric] for row in present) for metric in METRICS}))
    return tasks, seeds, overall


def _comparisons(overall):
    lookup = {(row["cohort"], row["method"], row["horizon"]): row for row in overall}
    rows = []
    for cohort in COHORTS:
        oracle = "LS_ORACLE" if cohort == "full_support" else "SAMPLED_ORACLE"
        for baseline, candidate in (("MSE", "L1"), ("MSE", oracle), ("L1", oracle)):
            for horizon in WINDOWS:
                old, new = lookup[cohort, baseline, horizon], lookup[cohort, candidate, horizon]
                _need(old["supported_tasks"] == new["supported_tasks"], "PAIRED_OVERALL_TASK_SUPPORT_CHANGED")
                row = dict(cohort=cohort, baseline=baseline, candidate=candidate, horizon=horizon,
                           supported_tasks=old["supported_tasks"], descriptive_only=True,
                           candidate_is_label_using_oracle=candidate not in OBJECTIVES)
                for metric in ("mae", "rmse", "mse", "mape", "level_mse", "centered_mse"):
                    a, b = old[metric], new[metric]
                    row[f"baseline_{metric}"] = a
                    row[f"candidate_{metric}"] = b
                    row[f"baseline_minus_candidate_{metric}"] = a - b if a is not None and b is not None else None
                a, b = old["mae"], new["mae"]
                row["relative_mae_reduction"] = (a - b) / a if a is not None and a > 0 and b is not None else None
                rows.append(row)
    return rows


def _csv(path, rows):
    _need(rows and not path.exists(), "PRIVATE_TABLE_EMPTY_OR_ALREADY_EXISTS")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(entries: list[dict[str, Any]], source_root: Path, private_root: Path) -> dict[str, Any]:
    """Authenticate 16 saved source packs, solve offline oracles, aggregate.

    Return exactly ``{'results': public_safe_dict, 'tables': {name: rows}}``.
    source_root is the old repository root for explicit .cache pack paths.
    The verifier is imported from THIS locked worktree, not executed from the
    old repository.  No private ID, numerical array, or absolute path appears
    in the returned value.  No inference or model fitting is performed.
    """
    source_root, private_root = Path(source_root).resolve(), Path(private_root).resolve()
    checked = _entries(entries, source_root)
    _need(source_root.is_dir(), "SOURCE_ROOT_MISSING")
    private_root.mkdir(parents=True, exist_ok=True)
    private_names = ["per_battery.csv", "sample_coverage_per_battery.csv"] + [
        f"oracle_task_{number:02d}.npz" for number in range(len(TASKS))]
    _need(all(not (private_root / name).exists() for name in private_names), "ANALYSIS_PRIVATE_OUTPUTS_ALREADY_EXIST")
    audit = dict(source_validation_npz_opens=0, reference_summaries_verified=0,
                 max_legacy_interpolation_absolute_discrepancy=0.0,
                 max_legacy_window_MSE_identity_error=0.0,
                 max_moment_or_identity_absolute_discrepancy=0.0,
                 independent_numeric_comparisons=0, ls_space_bound_checks=0,
                 largest_ls_minus_model_space_MSE=0.0)
    records = [_read(entry, path, audit) for entry, path in checked]
    by_task = {task: [record for record in records if record["entry"]["task"] == task] for task in TASKS}
    private_rows, coverage_private, coverage_public, task_identity = [], [], [], {}
    unique_id_domains, overlap_ids = {}, defaultdict(set)
    artifacts = []
    solves = 0
    for number, task in enumerate(TASKS):
        group = by_task[task]
        _need(len(group) == 4 and len({record["identity"] for record in group}) == 1,
              "TASK_OBJECTIVE_SEED_COHORT_TARGET_MASK_GRID_OR_ANCHOR_CHANGED")
        reference = group[0]
        values, score = reference["values"], reference["score"]
        ids, domains = values["ids"].astype(str), values["domains"].astype(str)
        for battery, domain in zip(ids, domains):
            _need(battery not in unique_id_domains or unique_id_domains[battery] == domain,
                  "PHYSICAL_BATTERY_DOMAIN_IDENTITY_CONFLICT")
            unique_id_domains[battery] = domain
            overlap_ids[battery].add(task)
        task_identity[task] = dict(cohort_and_support_sha256=reference["identity"], batteries=len(ids),
                                   score_points=int(score.sum()), source_domains=len(set(domains)))
        grid = values["query_positions"].astype(np.float64)
        absolute_index = np.arange(5000, dtype=np.float64)
        target = values["target"].astype(np.float64) * .2 + .8
        # All validity in the sampled diagnostic, including node/interval
        # validity, is the SAME original scoring support, not the loss mask.
        sample = sampled_node_oracle(target, score, score, grid, absolute_index, NODE_SAMPLE_INDICES)
        ls = masked_least_squares_oracle(target, score, score, grid, absolute_index)
        solves += sum(bool(row["lstsq_called"]) for row in ls.per_sample)
        matrix = interpolation_matrix(grid, absolute_index)
        for i, battery in enumerate(ids):
            diagnostics = sample.per_sample[i]
            coverage_private.append(dict(task=task, battery_id=battery, domain=domains[i],
                requested_points=diagnostics["requested_points"], scored_points=diagnostics["scored_points"],
                coverage=diagnostics["coverage"], valid_sampled_nodes=diagnostics["valid_sampled_nodes"],
                missing_bracket_node_points=diagnostics["missing_bracket_node_points"],
                gap_crossing_points=diagnostics["gap_crossing_points"],
                outside_node_grid_points=diagnostics["outside_node_grid_points"],
                ls_rank=ls.per_sample[i]["rank"], ls_rank_deficit=ls.per_sample[i]["rank_deficit"],
                ls_rcond=ls.per_sample[i]["lstsq_rcond"]))
        for domain in sorted(set(domains)):
            subset = [i for i, value in enumerate(domains) if value == domain]
            wanted = sum(sample.per_sample[i]["requested_points"] for i in subset)
            covered = sum(sample.per_sample[i]["scored_points"] for i in subset)
            ranks = [ls.per_sample[i]["rank"] for i in subset]
            singular_max = [max(ls.per_sample[i]["singular_values"], default=0.) for i in subset]
            singular_min = [min(ls.per_sample[i]["singular_values"], default=0.) for i in subset]
            coverage_public.append(dict(task=task, domain=domain, batteries=len(subset),
                requested_points=wanted, sampled_points=covered,
                sampled_point_coverage=covered / wanted if wanted else None,
                sampled_battery_mean_coverage=_mean(sample.per_sample[i]["coverage"] for i in subset
                                                   if sample.per_sample[i]["coverage"] is not None),
                sampled_supported_batteries=sum(sample.per_sample[i]["scored_points"] > 0 for i in subset),
                sampled_zero_support_batteries=sum(sample.per_sample[i]["scored_points"] == 0 for i in subset),
                ls_rank_min=min(ranks), ls_rank_max=max(ranks), ls_rank_mean=_mean(ranks),
                ls_rank_deficient_batteries=sum(ls.per_sample[i]["rank_deficient"] for i in subset),
                ls_singular_value_max=max(singular_max), ls_returned_singular_value_min=min(singular_min)))
        for record in group:
            entry, current = record["entry"], record["values"]
            prediction = current["prediction"].astype(np.float64) * .2 + .8
            coefficients = current["queries"].astype(np.float64) * .2 + .8
            reconstructed = coefficients @ matrix.T
            for i in range(len(ids)):
                error = reconstructed[i, score[i]] - target[i, score[i]]
                model_mse = _mean(error * error)
                bound = ls.per_sample[i]["mse"]
                if model_mse is not None:
                    tolerance = ABS_TOL + REL_TOL * max(1., abs(bound), abs(model_mse))
                    audit["ls_space_bound_checks"] += 1
                    audit["largest_ls_minus_model_space_MSE"] = max(
                        audit["largest_ls_minus_model_space_MSE"], float(bound - model_mse))
                    _need(bound <= model_mse + tolerance, "LS_ORACLE_EXCEEDS_MODEL_IN_SAME_FP64_DECODER_SPACE")
            for cohort, mask in (("full_support", score), ("sample_common_support", sample.evaluation_mask)):
                meta = dict(cohort=cohort, method=entry["objective"], task=task, seed=entry["seed"])
                rows = _moments(prediction, target, mask, ids, domains, meta, audit)
                if cohort == "full_support":
                    # Legacy errors form (encoded_prediction-encoded_target)*.2;
                    # native subtraction is algebraically identical but may
                    # differ in last-bit rounding.  Verify every old metric.
                    old_index = {(r["battery_id"], r["horizon"]): r for r in record["legacy_rows"]}
                    for row in rows:
                        old = old_index[row["battery_id"], row["horizon"]]
                        _need(row["support"] == old["support"], "FULL_SUPPORT_CHANGED_DURING_NATIVE_CONVERSION")
                        if row["support"]:
                            for new_key, old_key in (("mape", "mape"), ("mae", "mae"), ("rmse", "rmse"),
                                                     ("bias", "bias"), ("mse", "mse"),
                                                     ("global_level_mse", "level_mse"),
                                                     ("global_residual_mse", "residual_mse"),
                                                     ("global_cross_term", "cross_term"),
                                                     ("negative_prediction_fraction", "negative_prediction_fraction")):
                                _close(row[new_key], old[old_key], "legacy_native_conversion", audit)
                private_rows.extend(rows)
        for cohort, method, oracle in (("full_support", "LS_ORACLE", ls),
                                       ("sample_common_support", "SAMPLED_ORACLE", sample)):
            private_rows.extend(_moments(oracle.prediction_native, target, oracle.evaluation_mask,
                ids, domains, dict(cohort=cohort, method=method, task=task, seed=None), audit))
        filename = f"oracle_task_{number:02d}.npz"
        path = private_root / filename
        with path.open("xb") as stream:
            np.savez_compressed(stream, ids=values["ids"], domains=values["domains"],
                target_native=target, requested_score_mask=score, absolute_index=absolute_index,
                query_positions=values["query_positions"], node_sample_indices=NODE_SAMPLE_INDICES,
                ls_prediction_native=ls.prediction_native, ls_node_values_native=ls.node_values_native,
                sampled_prediction_native=sample.prediction_native,
                sampled_node_values_native=sample.node_values_native,
                sampled_evaluation_mask=sample.evaluation_mask,
                ls_rank=np.asarray([row["rank"] for row in ls.per_sample], dtype=np.int64))
        artifacts.append(dict(filename=filename, sha256=_sha(path)))
    _need(audit["source_validation_npz_opens"] == 16 and audit["reference_summaries_verified"] == 16,
          "SIXTEEN_SOURCE_PACK_VERIFICATION_NOT_COMPLETE")
    units, domains = _unit_tables(private_rows)
    tasks, seeds, overall = _aggregate(units)
    # Support identity is checked separately for every method, task, seed and
    # window; Oracle subset results never replace the complete primary queue.
    for cohort in COHORTS:
        oracle = "LS_ORACLE" if cohort == "full_support" else "SAMPLED_ORACLE"
        for task in TASKS:
            for horizon in WINDOWS:
                selected = [r for r in units if r["cohort"] == cohort and r["task"] == task and r["horizon"] == horizon]
                _need({r["method"] for r in selected} == {"MSE", "L1", oracle}, "PAIRED_METHOD_SET_CHANGED")
                for field in ("registered_batteries", "batteries", "unsupported_batteries", "points", "domains"):
                    _need(len({r[field] for r in selected}) == 1, "METHOD_SCORE_SUPPORT_NOT_PAIRED")
    for filename, rows in (("per_battery.csv", private_rows),
                           ("sample_coverage_per_battery.csv", coverage_private)):
        path = private_root / filename
        _csv(path, rows)
        artifacts.append(dict(filename=filename, sha256=_sha(path), records=len(rows)))
    identity = hashlib.sha256(_json_bytes(sorted(unique_id_domains.items()))).hexdigest()
    results = dict(status="COMPLETE_SOURCE_VALIDATION_QUERY_ORACLE_DESCRIPTION",
        labels="existing_C_v1_supplied_record_capacity_proxy_not_RPT_SOH",
        source_prediction_packs=16, objectives=list(OBJECTIVES), tasks=list(TASKS), seeds=list(SEEDS),
        outer_array_reads=0, inner_array_reads=0, model_forwards=0, optimizer_updates=0, new_model_fits=0,
        oracle_linear_solves=solves, deterministic_oracle_replicates_per_task=1,
        unique_physical_batteries=len(unique_id_domains),
        unique_physical_identity_sha256=identity,
        repeated_physical_batteries_across_tasks=sum(len(group) > 1 for group in overlap_ids.values()),
        cohort_identity=task_identity, private_artifact_hashes=artifacts,
        numerical_verification=audit,
        numerical_tolerances=dict(new_abs=ABS_TOL, new_rel=REL_TOL,
                                  legacy_reference_abs=1e-11, legacy_reference_rel=2e-10),
        sampling_rule="rint(linspace(100,4999,128,dtype=float64)); actual saved float32 decoder positions preserved",
        ls_rcond="eps64*max(valid_matrix_rows,128)",
        score_support="original_target_mask AND native_target>.01 AND absolute_index>=100",
        aggregation="battery_within_domain_then_equal_domains_then_seeds_within_task_then_equal_tasks; deterministic_oracles_once",
        centering="centered_mse uses each window own bias; global_residual_mse/global_cross_term use same-cohort full bias",
        rmse_definition="mean_per_battery_RMSE_then_original_hierarchy_not_sqrt_aggregate_MSE",
        oracle_bound="LS minimizes native point MSE per battery in fixed FP64 interpolation space; not optimal MAE or MAPE",
        ls_bound_comparator="saved learned query values reconstructed with same FP64 interpolation matrix",
        sample_support="same scoremask at both sampled nodes and every closed-interval record; grid-outside unsupported",
        scientific_decision="DESCRIPTIVE_ONLY_NO_MODEL_SELECTION_OR_AUTOMATIC_NEXT_TRAINING",
        limitations=["source_validation_was_used_for_checkpoint_selection_and_previously_exposed",
                     "overlapping_tasks_and_two_seeds_are_not_independent_batteries",
                     "oracles_use_future_labels_and_are_not_deployable",
                     "sample_common_support_is_a_reported_subset_not_a_replacement_main_cohort",
                     "capacity_proxy_and_upstream_prefix_availability_not_revalidated_here"],
        overall=overall, comparisons=_comparisons(overall))
    tables = {"UNITS.csv": units, "DOMAINS.csv": domains, "TASKS.csv": tasks,
              "SEEDS.csv": seeds, "OVERALL.csv": overall,
              "COMPARISONS.csv": results["comparisons"], "ORACLE_COVERAGE.csv": coverage_public}
    # Fail closed if a future edit accidentally exposes IDs or private paths.
    public_text = _json_bytes({"results": results, "tables": tables}).decode("utf-8")
    for forbidden in (str(source_root), str(private_root)):
        _need(forbidden not in public_text, "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_OUTPUT")
    return {"results": results, "tables": tables}
