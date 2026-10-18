"""Post-hoc descriptive level/shape audit of saved N36 predictions only.

NumPy + standard library; no model, Torch import, inference, training, outer
evaluation, split/scaler fitting or data repair. A future-label-derived global
bias is an ORACLE diagnostic, never a deployable correction. MAPE is not an
additive level/shape decomposition. Source validation is selected-model output
used for checkpoint selection, not OOF or independent confirmation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("R0", "R1", "R2", "R3")
SEEDS = (42, 3407)
TASKS = (("HUST", "ISU_ILCC"), ("ISU_ILCC", "MATR"), ("RWTH", "Stanford_2"), ("MATR", "Tongji"))
COMPARISONS = (("R3", "R2"), ("R2", "R1"), ("R3", "R1"), ("R1", "R0"))
WINDOWS = ((100, 150), (100, 200), (100, 300), (100, 500), (500, 5000))
TAUS = (50, 100, 200, 400)
METRICS = ("signed_bias", "abs_bias", "level_mse", "shape_mse", "cross_mse", "mse", "rmse", "mae", "mape_percent",
           "local_mean_error", "local_mean_residual", "oracle_debiased_mape_percent", "oracle_debiased_mae", "oracle_debiased_rmse")
# Positive gain is beneficial for the following error magnitudes. Signed bias,
# signed local means and cross terms have no universally beneficial direction.
WIN_METRICS = ("abs_bias", "level_mse", "shape_mse", "mse", "rmse", "mae", "mape_percent",
               "oracle_debiased_mape_percent", "oracle_debiased_mae", "oracle_debiased_rmse")
META = ("phase", "task", "outer_fold", "inner_holdout", "evaluated_domain", "slice")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def jwrite(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def csvwrite(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(clean(r) for r in rows)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [(dict(zip(keys, key)), groups[key]) for key in sorted(groups, key=lambda k: tuple(map(str, k)))]


def decompose_one(prediction, target, mask):
    """Per-slice rows use the SAME whole-future b, including near/tau rows.

    For the full trajectory, mean residual=0 and MSE=b²+shape_MSE. For
    windows/tau, MSE=b²+residual_MSE+2*b*mean(window residual). The cross term
    is retained explicitly; no per-window re-estimation of b is performed.
    """
    prediction, target, mask = np.asarray(prediction), np.asarray(target), np.asarray(mask)
    if prediction.ndim != 1 or prediction.shape != target.shape or mask.shape != target.shape or len(target) <= 100:
        raise RuntimeError("EXPECTED_MATCHED_ONE_DIMENSIONAL_SAVED_TRAJECTORY")
    if not np.all((mask == 0) | (mask == 1)):
        raise RuntimeError("NON_BINARY_SAVED_MASK")
    if np.any(mask[:100]):
        raise RuntimeError("HISTORY_INCLUDED_IN_FUTURE_SCORING")
    prediction, target = prediction.astype(np.float64), target.astype(np.float64)
    real = target * 0.2 + 0.8
    observed = mask.astype(bool)
    if not np.isfinite(real[observed]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_LABEL")
    valid = observed & (real > 0.01)
    if not np.isfinite(prediction[valid]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_PREDICTION")
    error = (prediction - target) * 0.2
    full_error = error[valid]
    b = float(full_error.mean()) if len(full_error) else float("nan")
    scopes = [("full_future", 100, len(target))] + [(f"window_{a}_{z}", a, z) for a, z in WINDOWS] + [
        (f"tau{tau}", 99 + tau, 100 + tau) for tau in TAUS]
    rows = []
    for scope, start, stop in scopes:
        left, right = min(start, len(target)), min(stop, len(target))
        selected = valid[left:right]
        n = int(selected.sum())
        row = {"slice": scope, "record_start": start, "record_stop_exclusive": stop,
               "valid_points": n, "full_valid_points": len(full_error),
               "bias_scope": "whole_future_same_b_for_every_slice", "oracle_uses_future_labels": True,
               **{m: float("nan") for m in METRICS}, "identity_error": float("nan")}
        if n:
            e = error[left:right][selected]
            residual = e - b
            local_mean = float(e.mean())
            residual_mean = float(residual.mean())
            level, shape, mse = b * b, float(np.mean(residual ** 2)), float(np.mean(e ** 2))
            cross = 2 * b * residual_mean
            # The full-future cross term is mathematically zero. Keep its
            # floating-point value to expose numerical cancellation honestly.
            identity = abs(mse - level - shape - cross)
            if identity > 1e-12 * max(1.0, abs(mse)):
                raise RuntimeError("LEVEL_SHAPE_MSE_IDENTITY_FAILED")
            row.update(signed_bias=b, abs_bias=abs(b), level_mse=level, shape_mse=shape, cross_mse=cross,
                       mse=mse, rmse=math.sqrt(mse), mae=float(np.mean(np.abs(e))),
                       mape_percent=float(np.mean(np.abs(e) / real[left:right][selected]) * 100),
                       local_mean_error=local_mean, local_mean_residual=residual_mean,
                       oracle_debiased_mape_percent=float(np.mean(np.abs(residual) / real[left:right][selected]) * 100),
                       oracle_debiased_mae=float(np.mean(np.abs(residual))), oracle_debiased_rmse=math.sqrt(shape),
                       identity_error=identity)
        rows.append(row)
    return rows


def summarize(rows, keys):
    output = []
    for metadata, group in grouped(rows, keys):
        supported = [r for r in group if r["valid_points"] > 0]
        out = {**metadata, "cohort_battery_count": len(group), "supported_battery_count": len(supported),
               "valid_points": sum(r["valid_points"] for r in supported),
               **{m: mean(r[m] for r in supported) for m in METRICS}}
        out.update(rms_bias=math.sqrt(out["level_mse"]) if supported else float("nan"),
                   abs_mean_signed_bias=abs(out["signed_bias"]),
                   sqrt_mean_mse=math.sqrt(out["mse"]) if supported else float("nan"),
                   max_identity_error=max((r["identity_error"] for r in supported), default=float("nan")))
        output.append(out)
    return output


def paired_rows(rows):
    output = []
    base_keys = META + ("seed", "battery_id")
    for metadata, group in grouped(rows, base_keys):
        arms = {r["arm"]: r for r in group}
        if len(group) != 4 or set(arms) != set(ARMS):
            raise RuntimeError("MISSING_OR_DUPLICATE_ARM_FOR_BATTERY_SLICE")
        if len({(r["valid_points"], r["full_valid_points"]) for r in group}) != 1:
            raise RuntimeError("PAIRED_BATTERY_SCORING_SUPPORT_CHANGED")
        for candidate, control in COMPARISONS:
            c, b = arms[candidate], arms[control]
            values = {f"gain_{m}": b[m] - c[m] for m in METRICS}
            identity = abs(values["gain_mse"] - values["gain_level_mse"] - values["gain_shape_mse"] - values["gain_cross_mse"])
            if math.isfinite(identity) and identity > 1e-12:
                raise RuntimeError("PAIRED_MSE_GAIN_IDENTITY_FAILED")
            output.append({**metadata, "candidate": candidate, "control": control,
                           "valid_points": c["valid_points"], "full_valid_points": c["full_valid_points"], **values,
                           "negative_level_contribution": int(values["gain_level_mse"] < 0) if c["valid_points"] else 0,
                           "negative_shape_contribution": int(values["gain_shape_mse"] < 0) if c["valid_points"] else 0,
                           "level_shape_offset": int(values["gain_level_mse"] * values["gain_shape_mse"] < 0) if c["valid_points"] else 0,
                           "gain_identity_error": identity})
    return output


def mean_seed(rows, paired=False):
    """Average metrics/differences within battery; do NOT average predictions.

    abs(b), b² and shape_MSE are averaged directly. Squaring the across-seed
    average b would falsely erase opposite-signed biases and is forbidden.
    """
    identifiers = META + (("candidate", "control") if paired else ("arm",)) + ("battery_id",)
    values = tuple(f"gain_{m}" for m in METRICS) if paired else METRICS
    output = []
    for metadata, group in grouped(rows, identifiers):
        if len(group) != 2 or {r["seed"] for r in group} != set(SEEDS):
            raise RuntimeError("EXACT_TWO_SEEDS_REQUIRED_WITHIN_SAME_BATTERY")
        if len({(r["valid_points"], r["full_valid_points"]) for r in group}) != 1:
            raise RuntimeError("CROSS_SEED_SCORING_SUPPORT_CHANGED")
        averaged = {m: mean(r[m] for r in group) for m in values}
        row = {**metadata, "seed": "mean_two_seeds_same_battery", "valid_points": group[0]["valid_points"],
               "full_valid_points": group[0]["full_valid_points"], **averaged}
        if paired:
            row.update(negative_level_contribution=int(averaged["gain_level_mse"] < 0),
                       negative_shape_contribution=int(averaged["gain_shape_mse"] < 0),
                       level_shape_offset=int(averaged["gain_level_mse"] * averaged["gain_shape_mse"] < 0),
                       gain_identity_error=abs(averaged["gain_mse"] - averaged["gain_level_mse"] - averaged["gain_shape_mse"] - averaged["gain_cross_mse"]))
        else:
            row.update(identity_error=abs(averaged["mse"] - averaged["level_mse"] - averaged["shape_mse"] - averaged["cross_mse"]))
        output.append(row)
    return output


def summarize_pairs(rows, keys):
    output = []
    for metadata, group in grouped(rows, keys):
        supported = [r for r in group if r["valid_points"] > 0]
        values = {f"gain_{m}": mean(r[f"gain_{m}"] for r in supported) for m in METRICS}
        output.append({**metadata, "cohort_battery_count": len(group), "supported_battery_count": len(supported),
                       "valid_points": sum(r["valid_points"] for r in supported), **values,
                       "negative_level_batteries": sum(r["negative_level_contribution"] for r in supported),
                       "negative_shape_batteries": sum(r["negative_shape_contribution"] for r in supported),
                       "offset_batteries": sum(r["level_shape_offset"] for r in supported),
                       "mean_level_shape_offset": int(values["gain_level_mse"] * values["gain_shape_mse"] < 0),
                       "gain_identity_error": abs(values["gain_mse"] - values["gain_level_mse"] - values["gain_shape_mse"] - values["gain_cross_mse"])})
    return output


def win_fractions(rows):
    keys = META + ("seed", "candidate", "control")
    # ALL rows count unique task/domain/battery units, not independent folds.
    expanded = rows + [{**r, "task": "ALL_TASKS", "outer_fold": "ALL", "inner_holdout": "ALL", "evaluated_domain": "ALL_DOMAINS"} for r in rows]
    output = []
    for metadata, group in grouped(expanded, keys):
        supported = [r for r in group if r["valid_points"] > 0]
        for metric in WIN_METRICS:
            gains = [r[f"gain_{metric}"] for r in supported]
            output.append({**metadata, "metric": metric, "paired_battery_units": len(gains),
                           "improved_batteries": sum(v > 0 for v in gains), "worsened_batteries": sum(v < 0 for v in gains),
                           "tied_batteries": sum(v == 0 for v in gains),
                           "improved_fraction": mean(v > 0 for v in gains),
                           "unit": "unique_battery_for_inner; task_domain_battery_for_source_validation",
                           "interpretation": "descriptive_only_no_independent_fold_or_seed_claim"})
    return output


def overall(domain_rows, paired=False):
    """Equal domains within task, then equal tasks; seeds are kept explicit."""
    extra = ("candidate", "control") if paired else ("arm",)
    keys = ("phase", "seed", "slice") + extra
    fields = tuple(f"gain_{m}" for m in METRICS) if paired else METRICS
    output = []
    for metadata, group in grouped(domain_rows, keys):
        task_groups = grouped(group, ("task",))
        supported_groups = [r for r in group if r["supported_battery_count"] > 0]
        values = {m: mean(mean(r[m] for r in tg if r["supported_battery_count"] > 0) for _, tg in task_groups) for m in fields}
        row = {**metadata, "aggregation": "equal_supported_domains_within_task_then_equal_supported_tasks",
               "task_count": len(task_groups), "supported_domain_task_cells": len(supported_groups),
               "supported_battery_units": sum(r["supported_battery_count"] for r in group),
               "valid_points": sum(r["valid_points"] for r in group), **values}
        if paired:
            row.update(gain_identity_error=abs(values["gain_mse"] - values["gain_level_mse"] - values["gain_shape_mse"] - values["gain_cross_mse"]),
                       mean_level_shape_offset=int(values["gain_level_mse"] * values["gain_shape_mse"] < 0))
        else:
            row.update(rms_bias=math.sqrt(values["level_mse"]) if math.isfinite(values["level_mse"]) else float("nan"),
                       abs_mean_signed_bias=abs(values["signed_bias"]),
                       sqrt_mean_mse=math.sqrt(values["mse"]) if math.isfinite(values["mse"]) else float("nan"))
        output.append(row)
    return output


def path_inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError("ARTIFACT_PATH_ESCAPES_WORKSPACE")
    return path


def verify_inputs(root, lock_path):
    """Read receipts and hash the 64 saved NPZs; no model/weight loading."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_sha = sha(lock_path)
    if lock.get("status") != "FROZEN_READY_RETROSPECTIVE" or lock.get("scope") != "RETROSPECTIVE_EXISTING_L_ONLY":
        raise RuntimeError("WRONG_FROZEN_SCOPE")
    expected = {(a, o, i, s) for a in ARMS for o, i in TASKS for s in SEEDS}
    units = lock.get("units", [])
    actual = {(u["arm"], u["task"]["outer_fold"], u["task"]["inner_holdout"], u["seed"]) for u in units}
    if len(units) != 32 or actual != expected or len({u["unit_id"] for u in units}) != 32:
        raise RuntimeError("EXACT_FOUR_ARM_FOUR_TASK_TWO_SEED_MATRIX_REQUIRED")
    code_hashes = lock.get("source_code_sha256", {})
    if not code_hashes:
        raise RuntimeError("MISSING_ORIGINAL_FROZEN_CODE_HASHES")
    for name, expected_sha in code_hashes.items():
        if sha(path_inside(root, name)) != expected_sha:
            raise RuntimeError(f"ORIGINAL_FROZEN_CODE_CHANGED:{name}")
    public = root / "results/n36_mechanism_attribution"
    barrier_path = public / "SOURCE_COMPLETION_BARRIER.json"
    barrier = json.loads(barrier_path.read_text(encoding="utf-8"))
    if barrier.get("status") != "ALL_32_SOURCE_SELECTIONS_COMPLETE" or barrier.get("lock_sha256") != lock_sha or barrier.get("source_units_complete") != 32:
        raise RuntimeError("SOURCE_COMPLETION_BARRIER_FAILED")
    completed_path = public / "RECOMPUTATION.json"
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    if (completed.get("status") != "PASS_COMPLETE_32_RETROSPECTIVE" or completed.get("lock_sha256") != lock_sha or
            completed.get("counts", {}).get("formal_complete") != 32 or completed.get("counts", {}).get("inner_assessments_complete") != 32):
        raise RuntimeError("ORIGINAL_FULL_FINALIZATION_REQUIRED")
    artifacts, records = [], []
    for unit in units:
        task = unit["task"]
        name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        suffix = Path(unit["arm"]) / name / f"seed{unit['seed']}"
        source_path = public / suffix / "source_receipt.json"
        source_sha = sha(source_path)
        if barrier["source_receipt_sha256"].get(unit["unit_id"]) != source_sha:
            raise RuntimeError("SOURCE_RECEIPT_CHANGED_SINCE_BARRIER")
        source = json.loads(source_path.read_text(encoding="utf-8"))
        for phase, receipt_phase in (("source_validation", "source"), ("inner", "inner")):
            receipt_path = public / suffix / f"{receipt_phase}_receipt.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha or
                    receipt.get("unit_id") != unit["unit_id"] or not receipt.get("independent_replay", {}).get("passed")):
                raise RuntimeError("INVALID_COMPLETED_RUN_RECEIPT")
            if phase == "inner" and (receipt.get("source_receipt_sha256") != source_sha or receipt.get("selected_state_hash") != source.get("selected_state_hash")):
                raise RuntimeError("INNER_SOURCE_SELECTION_IDENTITY_CHANGED")
            artifact_key = f"{phase}/predictions_labels_masks.npz"
            file_path = root / ".cache/n36_mechanism_attribution" / suffix / artifact_key
            digest = sha(file_path)
            if receipt.get("private_artifact_sha256", {}).get(artifact_key) != digest:
                raise RuntimeError("SAVED_PREDICTION_ARTIFACT_CHANGED")
            artifacts.append((unit, phase, file_path, receipt))
            records.append({"unit_id": unit["unit_id"], "phase": phase, "receipt_sha256": sha(receipt_path),
                            "prediction_npz_sha256": digest})
    return lock, lock_sha, artifacts, {"inputs": records, "source_barrier_sha256": sha(barrier_path),
                                      "original_recomputation_sha256": sha(completed_path),
                                      "original_frozen_source_files_verified": len(code_hashes)}


def cohort_hash(target, mask, identities, domains):
    keys = [(str(d), str(i)) for d, i in zip(domains, identities)]
    if len(set(keys)) != len(keys):
        raise RuntimeError("DUPLICATE_DOMAIN_BATTERY_ID")
    order = sorted(range(len(keys)), key=keys.__getitem__)
    digest = hashlib.sha256(json.dumps([keys[i] for i in order], ensure_ascii=False).encode())
    for x in (target[order], mask[order].astype(bool)):
        digest.update(str(x.dtype).encode())
        digest.update(str(x.shape).encode())
        digest.update(np.ascontiguousarray(x).tobytes())
    return digest.hexdigest()


def analyze(root, lock_path, method_notice):
    if not method_notice.is_file():
        raise RuntimeError("METHOD_NOTICE_MUST_EXIST_BEFORE_ANALYSIS")
    if not method_notice.resolve().is_relative_to(root.resolve()):
        raise RuntimeError("METHOD_NOTICE_MUST_BE_WORKSPACE_ARTIFACT")
    lock, lock_sha, artifacts, provenance = verify_inputs(root, lock_path)
    source_sha, method_sha = sha(Path(__file__)), sha(method_notice)
    public = root / "results/n36_mechanism_attribution/level_shape"
    private = root / ".cache/n36_mechanism_attribution/level_shape"
    identity = {"lock_sha256": lock_sha, "analysis_code_sha256": source_sha, "method_notice_sha256": method_sha,
                "input_manifest_sha256": hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()}
    audit_path = public / "AUDIT.json"
    if audit_path.exists():
        previous = json.loads(audit_path.read_text(encoding="utf-8"))
        if previous.get("identity") != identity or previous.get("status") != "COMPLETE_ZERO_TRAINING_DESCRIPTIVE":
            raise RuntimeError("EXISTING_ANALYSIS_HAS_DIFFERENT_IDENTITY")
        for name, digest in previous["public_artifact_sha256"].items():
            if sha(public / name) != digest:
                raise RuntimeError("EXISTING_ANALYSIS_OUTPUT_CHANGED")
        for name, digest in previous["private_artifact_sha256"].items():
            if not (private / name).is_file() or sha(private / name) != digest:
                raise RuntimeError("EXISTING_PRIVATE_ANALYSIS_OUTPUT_CHANGED")
        return previous
    battery_rows, cohort, support_audit = [], {}, []
    for unit, phase, file_path, receipt in artifacts:
        task = unit["task"]
        task_name = f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        with np.load(file_path, allow_pickle=False) as pack:
            required = ("prediction", "target", "mask", "battery_id", "dataset")
            if not set(required).issubset(pack.files):
                raise RuntimeError("MISSING_SAVED_ARRAY")
            prediction, target, mask, identities, domains = (pack[k] for k in required)
            if prediction.shape != target.shape or mask.shape != target.shape or target.ndim != 2 or target.shape[1] != 5000:
                raise RuntimeError("ORIGINAL_5000_RECORD_ARRAY_CONTRACT_CHANGED")
            if len(identities) != len(target) or len(domains) != len(target):
                raise RuntimeError("SAVED_COHORT_LENGTH_MISMATCH")
            fingerprint = cohort_hash(target, mask, identities, domains)
            key = (phase, task_name)
            if key in cohort and cohort[key] != fingerprint:
                raise RuntimeError("CROSS_ARM_OR_CROSS_SEED_TARGET_MASK_COHORT_CHANGED")
            cohort[key] = fingerprint
            for pred, y, valid, bid, domain in zip(prediction, target, mask, identities, domains):
                for row in decompose_one(pred, y, valid):
                    battery_rows.append({"phase": phase, "task": task_name, **task, "evaluated_domain": str(domain),
                                         "arm": unit["arm"], "seed": int(unit["seed"]), "battery_id": str(bid), **row})
        supported_full = [r for r in battery_rows if r["phase"] == phase and r["task"] == task_name and r["arm"] == unit["arm"] and r["seed"] == unit["seed"] and r["slice"] == "full_future" and r["valid_points"]]
        summaries = receipt[phase]["by_domain"]
        if {r["evaluated_domain"] for r in supported_full} != set(summaries):
            raise RuntimeError("RECORDED_DOMAIN_SUPPORT_MISMATCH")
        discrepancy = 0.0
        for domain, recorded in summaries.items():
            selected = [r for r in supported_full if r["evaluated_domain"] == domain]
            if len(selected) != recorded["battery_count"]:
                raise RuntimeError("RECORDED_BATTERY_SUPPORT_MISMATCH")
            for field, recorded_field, tolerance in (("mape_percent", "dataset_macro_mape_percent", 1e-4), ("mae", "mae", 1e-6), ("rmse", "rmse", 1e-6)):
                delta = abs(mean(r[field] for r in selected) - recorded[recorded_field])
                if delta > tolerance:
                    raise RuntimeError("ORIGINAL_SCORE_RECOMPUTATION_MISMATCH")
                if field == "mape_percent":
                    discrepancy = max(discrepancy, delta)
        support_audit.append({"unit_id": unit["unit_id"], "phase": phase, "cohort_target_mask_sha256": fingerprint,
                              "scored_batteries": len(supported_full), "mape_recomputation_max_difference_pp": discrepancy})
    domain_keys = META + ("arm", "seed")
    pair_keys = META + ("candidate", "control", "seed")
    domain = summarize(battery_rows, domain_keys)
    pairs = paired_rows(battery_rows)
    comparisons = summarize_pairs(pairs, pair_keys)
    mean_batteries = mean_seed(battery_rows)
    mean_pairs = mean_seed(pairs, paired=True)
    mean_domain = summarize(mean_batteries, domain_keys)
    mean_comparisons = summarize_pairs(mean_pairs, pair_keys)
    files = {"LEVEL_SHAPE_DOMAIN_SEED.csv": domain, "LEVEL_SHAPE_COMPARISONS.csv": comparisons,
             "LEVEL_SHAPE_OVERALL.csv": overall(domain) + overall(mean_domain),
             "LEVEL_SHAPE_COMPARISONS_OVERALL.csv": overall(comparisons, paired=True) + overall(mean_comparisons, paired=True),
             "LEVEL_SHAPE_MEANSEED.csv": mean_domain, "LEVEL_SHAPE_COMPARISONS_MEANSEED.csv": mean_comparisons,
             "LEVEL_SHAPE_PAIRED_WIN_FRACTIONS.csv": win_fractions(pairs) + win_fractions(mean_pairs)}
    for name, rows in files.items():
        csvwrite(public / name, rows)
    private_files = {"BATTERY_LEVEL_SHAPE.csv": battery_rows, "PAIRED_BATTERY_LEVEL_SHAPE.csv": pairs,
                     "MEANSEED_BATTERY_LEVEL_SHAPE.csv": mean_batteries, "MEANSEED_PAIRED_BATTERY_LEVEL_SHAPE.csv": mean_pairs}
    for name, rows in private_files.items():
        csvwrite(private / name, rows)
    full_rows = [r for r in battery_rows if r["slice"] == "full_future" and r["valid_points"]]
    full_pairs = [r for r in pairs if r["slice"] == "full_future" and r["valid_points"]]
    audit = {"status": "COMPLETE_ZERO_TRAINING_DESCRIPTIVE", "scope": "POSTHOC_DESCRIPTIVE_EXISTING_L_SAVED_PREDICTIONS",
             "identity": identity, "new_optimizer_updates": 0, "new_training": False, "new_inference_calls": 0,
             "gpu_used": False, "outer_used": False, "new_data_or_scaler_fitting": False,
             "source_units": 32, "inner_units": 32, "source_validation_is_selected_model_not_OOF": True,
             "source_validation_used_for_checkpoint_selection": True, "source_validation_is_independent_confirmation": False,
             "oracle_bias_uses_future_labels": True, "oracle_is_deployable": False,
             "mape_has_additive_level_shape_decomposition": False, "mse_shares_are_mape_gain_shares": False,
             "whole_future_identity": "mean(e^2)=b^2+mean((e-b)^2); b=mean(e) over same future mask",
             "window_identity": "same whole-future b; window_MSE=b^2+window_mean((e-b)^2)+2*b*window_mean(e-b)",
             "cross_seed_policy": "average per-seed metrics/gains within same battery; never square mean-seed signed bias; not prediction ensembling",
             "overall_weighting": "inner: equal four domains/tasks; source supplement: equal domains within task then equal four tasks; two seeds equally weighted via same-battery means",
             "missing_support": "explicit zero supported count and null metrics; unsupported slices excluded from means, never zero-filled",
             "paired_gain_direction": "control_minus_candidate; signed metrics/cross term are differences, not universal improvement",
             "negative_component_policy": "preserved; no clipping, no MAPE-share interpretation",
             "new_p_values_confidence_intervals_or_gates": False,
             "full_mse_identity_max_abs_error": max(abs(r["mse"] - r["level_mse"] - r["shape_mse"]) for r in full_rows),
             "slice_mse_identity_max_abs_error": max(r["identity_error"] for r in battery_rows if r["valid_points"]),
             "full_paired_gain_identity_max_abs_error": max(abs(r["gain_mse"] - r["gain_level_mse"] - r["gain_shape_mse"]) for r in full_pairs),
             "slice_paired_gain_identity_max_abs_error": max(r["gain_identity_error"] for r in pairs if r["valid_points"]),
             "receipt_and_input_hashes": provenance, "support_checks": support_audit,
             "public_artifact_sha256": {name: sha(public / name) for name in files},
             "private_artifact_sha256": {name: sha(private / name) for name in private_files},
             "real_ids_predictions_or_labels_in_public_outputs": False}
    jwrite(audit_path, audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "configs/N36_MECHANISM_EXECUTION_LOCK.json")
    parser.add_argument("--method-notice", type=Path, required=True, help="method notice saved before reading analysis outputs; separately hashed")
    args = parser.parse_args()
    result = analyze(ROOT, args.lock, args.method_notice)
    print(json.dumps({"status": result["status"], "source_units": result["source_units"], "inner_units": result["inner_units"],
                      "new_optimizer_updates": result["new_optimizer_updates"], "new_inference_calls": result["new_inference_calls"]}), flush=True)


if __name__ == "__main__":
    main()
