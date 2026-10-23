"""Uniform HCR P2 scoring after the published twenty-fit completion barrier.

This module never imports a model/trainer, loads checkpoint objects, fits a
statistic, opens the corpus, or evaluates an outer battery. It hashes retained
checkpoints and scores only each locked unit's own source-validation export.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from scripts.hcr_v1.analysis import ARMS, FOLDS, SEEDS, analyze, bootstrap_intervals


COMPLETE = "COMPLETE_SOURCE_ONLY_SELECTED_CHECKPOINT_REPLAYED"
METRICS = ("mape", "mae", "rmse", "bias", "centered_rmse")
WINDOWS = {"full": (1, 4999), "tau_1_100": (1, 100),
           "tau_101_500": (101, 500), "tau_501_1000": (501, 1000),
           "tau_1001_2500": (1001, 2500), "tau_2501_4999": (2501, 4999)}
SCALES = (1, 10, 50, 100, 500)
ARRAY_FIELDS = frozenset({"prediction_native", "target_native", "mask", "file_name",
    "canonical_dataset_id", "context_cycles", "absolute_index", "checkpoint_sha256"})
DIAGNOSTIC_FIELDS = frozenset({"prediction_native", "target_native", "label_valid", "future_mask",
    "battery_id", "domain", "global_rows", "context_cycles", "absolute_index", "q_native",
    "q_before_native", "delta_native", "G_replayed", "counterfactual_hidden_rms",
    "noise_prediction_native", "noise_native", "original_anchor_native", "noise_anchor_native",
    "feedback_q_shift_native"})
REQUIRED_CODE = frozenset({"scripts/hcr_v1/finalize.py", "scripts/hcr_v1/analysis.py",
    "scripts/hcr_v1/train.py", "scripts/hcr_v1/frozen_diagnostics.py"})
MAIN_ATOL = MAIN_RTOL = 1e-12
SELECTION_ATOL, SELECTION_RTOL = 1e-6, 1e-5


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(_canonical([value.dtype.str, list(value.shape)]).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _safe(root, relative):
    _need(isinstance(relative, str) and relative and "\\" not in relative and
          not Path(relative).is_absolute(), "REPO_RELATIVE_PATH_REQUIRED")
    path = (root / relative).resolve()
    _need(path.is_relative_to(root), "PATH_ESCAPES_FINALIZATION_ROOT")
    return path


def _new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _new_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _close(a, b, *, atol=MAIN_ATOL, rtol=MAIN_RTOL):
    return math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol)


def _score(prediction, target, mask):
    """FP64 report arithmetic on saved native FP32 values; window-own centering."""
    _need(prediction.shape == target.shape == mask.shape and prediction.ndim == 1,
          "EXACT_ONE_BATTERY_SCORING_SHAPES_REQUIRED")
    n = int(np.count_nonzero(mask))
    if not n:
        return {"support": 0, "mape_support": 0, **{m: None for m in METRICS}}
    pred, truth = prediction[mask].astype(np.float64), target[mask].astype(np.float64)
    _need(np.isfinite(pred).all() and np.isfinite(truth).all(), "NONFINITE_SCORED_VALUES")
    error = pred - truth
    bias = float(np.mean(error))
    positive = truth > .01
    ape_count = int(positive.sum())
    result = {"support": n, "mape_support": ape_count,
        "mape": float(100 * np.mean(np.abs(error[positive]) / truth[positive])) if ape_count else None,
        "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": bias, "centered_rmse": float(np.sqrt(np.mean((error - bias) ** 2)))}
    _need(all(result[m] is None or math.isfinite(result[m]) for m in METRICS), "NONFINITE_REPORTED_METRIC")
    _need(_close(result["rmse"] ** 2, result["bias"] ** 2 + result["centered_rmse"] ** 2),
          "LEVEL_CENTERED_MSE_IDENTITY_FAILED")
    return result


def _independent_score(prediction, target, mask):
    """Separate Python scalar/math.fsum implementation, not a call to _score."""
    indices = [i for i, visible in enumerate(mask.tolist()) if visible]
    if not indices:
        return {"support": 0, "mape_support": 0, **{m: None for m in METRICS}}
    errors = [float(prediction[i]) - float(target[i]) for i in indices]
    n = len(errors)
    mean = math.fsum(errors) / n
    ratios = [abs(float(prediction[i]) - float(target[i])) / float(target[i])
              for i in indices if float(target[i]) > .01]
    return {"support": n, "mape_support": len(ratios),
        "mape": 100 * math.fsum(ratios) / len(ratios) if ratios else None,
        "mae": math.fsum(abs(e) for e in errors) / n,
        "rmse": math.sqrt(math.fsum(e * e for e in errors) / n), "bias": mean,
        "centered_rmse": math.sqrt(math.fsum((e - mean) ** 2 for e in errors) / n)}


def _audit_score(primary, independent, audit):
    _need(primary["support"] == independent["support"] and
          primary["mape_support"] == independent["mape_support"], "INDEPENDENT_SUPPORT_MISMATCH")
    audit["support_comparisons"] += 2
    for metric in METRICS:
        if primary[metric] is None:
            _need(independent[metric] is None, "INDEPENDENT_EMPTY_METRIC_MISMATCH")
        else:
            difference = abs(primary[metric] - independent[metric])
            audit["metric_comparisons"] += 1
            audit["maximum_absolute_difference"] = max(audit["maximum_absolute_difference"], difference)
            _need(_close(primary[metric], independent[metric]), "INDEPENDENT_MAIN_METRIC_MISMATCH")


def _continuous_pairs(mask, scale):
    if scale >= len(mask):
        return np.zeros(0, dtype=bool)
    prefix = np.concatenate(([0], np.cumsum(~mask, dtype=np.int64)))
    return prefix[scale + 1:] - prefix[:len(mask) - scale] == 0


def _delta_score(prediction, target, mask, scale):
    pair = _continuous_pairs(mask, scale)
    if not pair.size:
        pair = np.zeros(max(0, len(mask) - scale), dtype=bool)
    predicted = np.subtract(prediction[scale:], prediction[:-scale], dtype=np.float32)
    truth = np.subtract(target[scale:], target[:-scale], dtype=np.float32)
    native_error = np.subtract(predicted, truth, dtype=np.float32)
    encoded_error = np.divide(native_error, np.float32(.2), dtype=np.float32)
    rebound = pair & (truth > np.float32(0.0))
    results = []
    for kind, support in (("all_pairs", pair), ("positive_true_delta_pairs", rebound)):
        count = int(support.sum())
        if count:
            error = native_error[support].astype(np.float64)
            encoded = encoded_error[support].astype(np.float64)
            huber = np.where(np.abs(encoded) <= .1, .5 * encoded ** 2, .1 * (np.abs(encoded) - .05))
            values = {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
                "bias": float(np.mean(error)), "encoded_huber_mean": float(np.mean(huber)),
                "true_delta_mean": float(np.mean(truth[support].astype(np.float64))),
                "predicted_delta_mean": float(np.mean(predicted[support].astype(np.float64)))}
        else:
            values = {key: None for key in ("mae", "rmse", "bias", "encoded_huber_mean",
                                           "true_delta_mean", "predicted_delta_mean")}
        results.append({"pair_kind": kind, "scale": scale, "support": count, **values})
    return results


def _completion(root, lock_path, receipts, folds):
    lock_path = Path(lock_path).resolve()
    _need(lock_path == root / "configs/hcr_v1/protocol_lock.json", "EXACT_FORMAL_LOCK_PATH_REQUIRED")
    lock, lock_hash = _json(lock_path), _sha(lock_path)
    _need(lock.get("status") == "FROZEN_HCR_P2_SOURCE_ONLY" and lock.get("max_formal_fits") == 20 and
          lock.get("outer_allowed") is False and lock.get("source_only") is True and
          lock.get("p1_status") == "PASS", "FROZEN_20_SOURCE_FIT_LOCK_REQUIRED")
    _need(type(lock.get("P1_optimizer_steps_spent")) is int and
          0 <= lock["P1_optimizer_steps_spent"] <= 200, "ACTUAL_BOUNDED_P1_STEP_COUNT_REQUIRED")
    sources = lock.get("source_sha256", {})
    _need(REQUIRED_CODE <= set(sources) and all(_sha(_safe(root, p)) == digest for p, digest in sources.items()),
          "FROZEN_SCORING_OR_TRAINING_SOURCE_CHANGED")
    _need(hashlib.sha256(_canonical(folds).encode("utf-8")).hexdigest() ==
          lock.get("finalization_fold_metadata_sha256"), "FROZEN_SOURCE_VALIDATION_METADATA_CHANGED")
    units = lock.get("units", [])
    expected = {(arm, fold, seed) for arm in ARMS for fold in FOLDS for seed in SEEDS}
    _need(len(units) == 20 and len({u["unit_id"] for u in units}) == 20 and
          {(u["arm"], u["fold"], u["seed"]) for u in units} == expected, "EXACT_20_UNIT_MATRIX_REQUIRED")
    _need(isinstance(receipts, dict) and set(receipts) == {u["unit_id"] for u in units},
          "ALL_20_EXTERNAL_RECEIPTS_REQUIRED_BEFORE_ARRAY_READ")
    barrier_path = root / "results/hcr_v1/P2/TRAINING_COMPLETION.json"
    barrier = _json(barrier_path)
    _need(barrier.get("status") == "ALL_20_SOURCE_FITS_COMPLETED_AND_PUBLISHED_BEFORE_K100_GATES" and
          barrier.get("completed") == 20 and barrier.get("failed") == barrier.get("not_started") == 0 and
          barrier.get("protocol_lock_sha256") == lock_hash and barrier.get("outer_evaluated") is False,
          "PUBLISHED_COMPLETION_BARRIER_REQUIRED_BEFORE_ARRAY_READ")
    publication = _json(root / "outputs/hcr_v1/P2/publication/barrier.json")
    _need(publication.get("status") == "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED" and
          publication.get("commit") == publication.get("remote_ref_sha") and
          isinstance(publication.get("commit"), str) and len(publication["commit"]) == 40 and
          publication.get("branch") == "codex/hcr-v1" and
          publication.get("remote") == "https://github.com/fallenplum/PCSA.git" and
          publication.get("files") == [{"path": "results/hcr_v1/P2/TRAINING_COMPLETION.json",
                                         "sha256": _sha(barrier_path)}],
          "COMPLETION_BARRIER_PUBLICATION_RECEIPT_MISMATCH")
    completed = []
    for unit in units:
        uid = unit["unit_id"]
        _need(isinstance(uid, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", uid), "SAFE_UNIT_ID_REQUIRED")
        relative = "outputs/hcr_v1/P2/" + uid
        _need(unit.get("output") == relative, "FIXED_PRIVATE_UNIT_OUTPUT_REQUIRED")
        directory = _safe(root, relative)
        receipt = receipts[uid]
        disk_receipt = _json(root / "outputs/hcr_v1/P2/receipts" / (uid + ".json"))
        _need(receipt == disk_receipt and receipt.get("status") == "COMPLETED_EXTERNAL_PROCESS" and
              type(receipt.get("returncode")) is int and receipt["returncode"] == 0 and
              receipt.get("unit_id") == uid and receipt.get("output") == relative and
              receipt.get("protocol_lock_sha256") == lock_hash, "ACTUAL_EXTERNAL_PROCESS_SUCCESS_REQUIRED")
        _need(not (directory / "FAILED.json").exists(), "FAILED_FIT_CANNOT_BE_FINALIZED")
        done, manifest, history = (_json(directory / p) for p in ("DONE.json", "run_manifest.json", "history.json"))
        checkpoint_hash = _sha(directory / "selected_checkpoint.pt")
        _need(receipt.get("done_sha256") == _sha(directory / "DONE.json") and
              done.get("status") == manifest.get("status") == COMPLETE and done.get("unit_id") == uid and
              done.get("protocol_lock_sha256") == manifest.get("protocol_lock_sha256") == lock_hash and
              manifest.get("unit") == unit and done.get("manifest_sha256") == _sha(directory / "run_manifest.json") and
              done.get("history_sha256") == _sha(directory / "history.json") and
              done.get("checkpoint_sha256") == manifest.get("selected_checkpoint_sha256") == checkpoint_hash,
              "COMPLETE_SELECTED_ARTIFACT_IDENTITY_MISMATCH")
        _need(manifest.get("outer_evaluated") is False and manifest.get("outer_loader_constructed") is False and
              manifest.get("outer_numerical_rows_decoded") == 0 and
              manifest.get("K100_gate_evaluated") is False and
              manifest.get("checkpoint_restore_matches_selection") is True and
              manifest.get("native_SOH_model_and_target") is True and
              manifest.get("automatic_resume_allowed") is False, "SOURCE_ONLY_REPLAYED_FORMAL_FIT_REQUIRED")
        _need(manifest.get("parameters") == lock["parameter_counts"][unit["arm"]] and
              manifest.get("initial_state_hash") == lock["initial_state_sha256"][str(unit["seed"])][unit["arm"]] and
              manifest.get("common_history_initial_state_hash") ==
                  lock["common_history_initial_state_sha256"][str(unit["seed"])] and
              manifest.get("runtime") == lock["runtime"], "FROZEN_INITIALIZATION_PARAMETERS_OR_RUNTIME_CHANGED")
        counters = manifest.get("counters", {})
        _need(done.get("counters") == counters and isinstance(history, list) and len(history) > 0 and
              manifest.get("completed_epochs") == counters.get("completed_epochs") == len(history) <= 250 and
              [h.get("epoch") for h in history] == list(range(1, len(history) + 1)) and
              counters.get("successful_optimizer_updates", 0) > 0 and
              counters.get("actual_optimizer_step_calls_completed") == counters["successful_optimizer_updates"] and
              counters.get("attempted_optimizer_updates") == counters["successful_optimizer_updates"] +
                  counters.get("grad_scaler_skipped_updates", -1), "REAL_COMPLETED_TRAINING_COUNTERS_REQUIRED")
        _need(len(history) == 250 or (manifest.get("early_stopped") is True and
              manifest.get("patience_counter", 0) >= 50), "SMOKE_OR_SHORT_FIT_CANNOT_COUNT_AS_FORMAL")
        selections = [float(h["validation_all_K"]["mape_percent"]) for h in history]
        _need(all(math.isfinite(v) for v in selections), "NONFINITE_SELECTION_HISTORY")
        best = min(selections)
        best_epoch = max(i + 1 for i, value in enumerate(selections) if value == best)
        _need(manifest.get("best_epoch") == best_epoch and
              manifest["selection_all_K"] == history[best_epoch - 1]["validation_all_K"],
              "FROZEN_ALL_K_SELECTION_RULE_CHANGED")
        completed.append((unit, directory, manifest, history, checkpoint_hash))
    for fold in FOLDS:
        for seed in SEEDS:
            common = [item for item in completed if item[0]["fold"] == fold and item[0]["seed"] == seed]
            _need(len({item[2]["initial_state_hash"] for item in common if item[0]["arm"] != "A_native_anchor"}) == 1 and
                  len({item[2]["parameters"] for item in common if item[0]["arm"] != "A_native_anchor"}) == 1 and
                  len({item[2]["common_history_initial_state_hash"] for item in common}) == 1,
                  "PAIRED_CORE_OR_COMMON_HISTORY_INITIALIZATION_MISMATCH")
            for epoch in range(min(len(item[3]) for item in common)):
                hashes = [item[3][epoch].get("sample_order_hash") for item in common]
                _need(all(isinstance(value, str) and len(value) == 64 for value in hashes) and len(set(hashes)) == 1,
                      "COMMON_EPOCH_SAMPLE_ORDER_CHANGED")
    return lock, lock_hash, completed


def _read_export(directory, manifest, checkpoint_hash, fold):
    export_dir = directory / "validation_predictions"
    info = _json(export_dir / "manifest.json")
    path = export_dir / "prediction_arrays.npz"
    _need(info == manifest.get("validation_export") and info.get("arrays_sha256") == _sha(path) and
          info.get("source_validation_only") is True and info.get("outer_numeric_rows") == 0 and
          info.get("prediction_unit") == info.get("target_unit") == "native_SOH_float32" and
          info.get("checkpoint_sha256") == checkpoint_hash, "SOURCE_VALIDATION_EXPORT_MANIFEST_CHANGED")
    with np.load(path, allow_pickle=False) as archive:
        _need(set(archive.files) == ARRAY_FIELDS, "FIXED_VALIDATION_EXPORT_FIELDS_REQUIRED")
        arrays = {name: archive[name] for name in ARRAY_FIELDS}
    p, y, mask = (arrays[name] for name in ("prediction_native", "target_native", "mask"))
    _need(p.dtype == y.dtype == np.float32 and p.ndim == 2 and p.shape == y.shape == mask.shape and
          p.shape[1] == 5000 and np.isfinite(p).all() and np.isfinite(y[mask.astype(bool)]).all() and
          np.isin(mask, (0, 1)).all(), "FINITE_NATIVE_FLOAT32_FIXED5000_EXPORT_REQUIRED")
    n = p.shape[0]
    _need(n > 0 and n % 100 == 0 and info.get("sample_count") == n and info.get("battery_count") == n // 100,
          "COMPLETE_ALL_K_VALIDATION_EXPORT_REQUIRED")
    for name in ("file_name", "canonical_dataset_id"):
        _need(arrays[name].shape == (n,) and arrays[name].dtype.kind in "US", "FIXED_STRING_IDENTITY_COLUMNS_REQUIRED")
    contexts, positions = arrays["context_cycles"], arrays["absolute_index"]
    _need(contexts.dtype == np.int64 and np.array_equal(contexts, np.tile(np.arange(1, 101), n // 100)) and
          positions.dtype == np.int64 and np.array_equal(positions, np.arange(5000)) and
          arrays["checkpoint_sha256"].shape == () and str(arrays["checkpoint_sha256"].item()) == checkpoint_hash,
          "K_OR_ABSOLUTE_QUERY_OR_CHECKPOINT_IDENTITY_CHANGED")
    names, domains = arrays["file_name"].astype(str), arrays["canonical_dataset_id"].astype(str)
    expected = {c["battery_id"]: c["domain"] for c in fold["validation_cells"]}
    ordered = names[99::100].tolist()
    _need(len(set(ordered)) == len(ordered) == len(expected) and set(ordered) == set(expected),
          "FIXED_SOURCE_VALIDATION_COHORT_CHANGED")
    for start in range(0, n, 100):
        uid, domain = names[start], domains[start]
        _need(np.all(names[start:start + 100] == uid) and np.all(domains[start:start + 100] == domain) and
              expected.get(uid) == domain and domain in fold["source_domains"], "ORDERED_BATTERY_DOMAIN_CHANGED")
        truth = y[start]
        _need(np.array_equal(y[start:start + 100], np.broadcast_to(truth, (100, 5000)), equal_nan=True),
              "TARGET_CHANGED_ACROSS_PREFIXES")
        final_support = mask[start + 99].astype(bool)
        end = np.flatnonzero(final_support)
        _need(end.size and np.array_equal(final_support, (positions >= 100) & (positions <= end[-1])),
              "QUALIFIED_CONTIGUOUS_K100_MASK_CHANGED")
        wanted = (positions[None, :] >= contexts[start:start + 100, None]) & (positions[None, :] <= end[-1])
        _need(np.array_equal(mask[start:start + 100].astype(bool), wanted), "ALL_K_ORIGINAL_SUPPORT_CHANGED")
    identity = {name + "_sha256": _array_sha(arrays[name]) for name in (
        "target_native", "mask", "file_name", "canonical_dataset_id", "context_cycles", "absolute_index")}
    identity["units"] = "native_SOH_float32_fixed_5000_absolute_records_K1_to_100"
    return arrays, identity


def _all_k_recompute(arrays):
    mask = arrays["mask"].astype(bool)
    prediction, target = arrays["prediction_native"].astype(np.float64), arrays["target_native"].astype(np.float64)
    error = prediction[mask] - target[mask]
    truth = target[mask]
    positive = truth > .01
    _need(error.size and positive.any(), "ALL_K_REPLAY_SUPPORT_EMPTY")
    return {"mape_percent": float(100 * np.mean(np.abs(error[positive]) / truth[positive])),
            "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "valid_points": int(error.size), "mape_points": int(positive.sum())}


def _aggregate(records, dimensions, metric_names):
    """Public domain-macro summaries; unsupported metrics retain None/counts."""
    grouped = defaultdict(list)
    for row in records:
        grouped[tuple(row[d] for d in dimensions)].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        base = dict(zip(dimensions, key))
        by_domain = defaultdict(list)
        for row in rows:
            by_domain[row["domain"]].append(row)
        for domain in [None] + sorted(by_domain):
            source = rows if domain is None else by_domain[domain]
            entry = {**base, "scope": "equal_source_domain_macro" if domain is None else "source_domain",
                "domain": "ALL" if domain is None else domain, "possible_batteries": len(source),
                "supported_batteries": sum(row["support"] > 0 for row in source),
                "point_or_pair_occurrences": sum(row["support"] for row in source)}
            if all("mape_support" in row for row in source):
                entry["mape_point_occurrences"] = sum(row["mape_support"] for row in source)
            for metric in metric_names:
                relevant = [row for row in source if row.get(metric) is not None]
                means = []
                if domain is None:
                    for d in sorted(by_domain):
                        values = [row[metric] for row in by_domain[d] if row.get(metric) is not None]
                        if values:
                            means.append(math.fsum(values) / len(values))
                else:
                    means = [row[metric] for row in relevant]
                entry[metric] = math.fsum(means) / len(means) if means else None
                entry[metric + "_battery_support"] = len(relevant)
            result.append(entry)
    return result


def _gradient_summary(history, bridge):
    by_parameter = defaultdict(list)
    for epoch in history:
        observations = epoch.get("first_effective_batch_state_projection_gradients")
        _need(isinstance(observations, dict), "FORMAL_STATE_GRADIENT_OBSERVATION_MISSING")
        _need(bool(observations) != bridge, "BRIDGE_OR_CORE_STATE_GRADIENT_SCHEMA_CHANGED")
        for name, value in observations.items():
            _need(".state_projection." in name, "UNREGISTERED_GRADIENT_DIAGNOSTIC_PARAMETER")
            if value is not None:
                _need(type(value.get("finite")) is bool, "INVALID_GRADIENT_FINITE_FLAG")
                if value["finite"]:
                    _need(all(type(value.get(k)) in (int, float) and math.isfinite(value[k]) and value[k] >= 0
                              for k in ("unscaled_l2", "unscaled_maxabs")), "INVALID_FINITE_GRADIENT_OBSERVATION")
                else:
                    _need(value.get("unscaled_l2") is None and value.get("unscaled_maxabs") is None,
                          "NONFINITE_GRADIENT_NORMS_MUST_REMAIN_NONE")
            by_parameter[name].append(value)
    summaries, stable = [], True
    for name in sorted(by_parameter):
        entries = by_parameter[name]
        present = [v for v in entries if v is not None]
        finite_entries = [v for v in present if v["finite"]]
        missing = len(entries) - len(present)
        finite = sum(v["finite"] for v in present)
        stable &= missing == 0 and finite == len(present)
        summaries.append({"parameter": name, "epochs": len(entries), "missing_epochs": missing,
            "finite_epochs": finite, "nonfinite_epochs": len(present) - finite,
            "zero_l2_epochs": sum(v["unscaled_l2"] == 0 for v in finite_entries),
            "unscaled_l2_min": min((v["unscaled_l2"] for v in finite_entries), default=None),
            "unscaled_l2_max": max((v["unscaled_l2"] for v in finite_entries), default=None),
            "unscaled_maxabs_max": max((v["unscaled_maxabs"] for v in finite_entries), default=None)})
    return summaries, stable


def _diagnostics(directory, manifest, main, unit):
    location = directory / "frozen_diagnostics"
    capture = _json(location / "CAPTURE_DONE.json")
    path = location / "frozen_diagnostics.npz"
    _need(capture == manifest.get("frozen_diagnostics") and capture.get("status") ==
          "CAPTURED_FROZEN_SOURCE_VALIDATION_NO_LABEL_SCORING" and
          capture.get("array_sha256") == _sha(path) and capture.get("K") == 100 and
          capture.get("horizon") == 5000 and capture.get("outer_batteries") == 0 and
          capture.get("source_split_sha256") == manifest["split_sha256"] and
          capture.get("reference_prediction_checked") is True and
          capture.get("reference_native_atol") == 1e-6, "FROZEN_DIAGNOSTIC_CAPTURE_IDENTITY_CHANGED")
    for key in ("future_label_metrics_computed", "optimizer_updates", "weight_deserializations"):
        _need(capture["counters"].get(key) == 0, "DIAGNOSTICS_MUST_HAVE_NO_EARLY_LABEL_SCORING_OR_TRAINING")
    with np.load(path, allow_pickle=False) as archive:
        _need(set(archive.files) == DIAGNOSTIC_FIELDS, "FIXED_DIAGNOSTIC_ARRAY_FIELDS_REQUIRED")
        d = {name: archive[name] for name in DIAGNOSTIC_FIELDS}
    _need(capture.get("array_shapes") == {key: list(value.shape) for key, value in d.items()},
          "DIAGNOSTIC_ARRAY_SHAPES_CHANGED")
    selected = np.flatnonzero(main["context_cycles"] == 100)
    names = main["file_name"][selected].astype(str)
    domains = main["canonical_dataset_id"][selected].astype(str)
    n, layers = len(selected), 0 if unit["arm"] == "A_native_anchor" else 3
    _need(capture.get("layers") == layers and capture.get("bridge") is (layers == 0) and
          capture.get("feedback_mode") == ("dynamic" if unit["arm"] in ("A10", "A11") else "static"),
          "FROZEN_CAPTURE_ARM_OR_FEEDBACK_MODE_CHANGED")
    _need(np.array_equal(d["battery_id"].astype(str), names) and
          np.array_equal(d["domain"].astype(str), domains) and
          np.array_equal(d["context_cycles"], np.full(n, 100)) and
          np.array_equal(d["absolute_index"], np.arange(5000)) and
          np.array_equal(d["target_native"], main["target_native"][selected], equal_nan=True) and
          np.array_equal(d["future_mask"], main["mask"][selected].astype(bool)) and
          np.array_equal(d["future_mask"], d["label_valid"] & (np.arange(5000)[None, :] >= 100)),
          "DIAGNOSTIC_AND_MAIN_K100_QUEUE_TARGET_MASK_OR_QUERY_CHANGED")
    identity = {key: d[key].tolist() for key in ("battery_id", "domain", "global_rows", "context_cycles")}
    _need(capture.get("ordered_identity_sha256") == hashlib.sha256(_canonical(identity).encode()).hexdigest(),
          "DIAGNOSTIC_ORDERED_IDENTITY_HASH_CHANGED")
    _need(d["global_rows"].shape == (n,) and np.issubdtype(d["global_rows"].dtype, np.integer) and
          np.all(d["global_rows"] >= 0) and len(set(d["global_rows"].tolist())) == n,
          "DIAGNOSTIC_GLOBAL_ROW_DECLARATION_INVALID")
    for key, value in d.items():
        _need(not value.dtype.hasobject, "OBJECT_DIAGNOSTIC_FIELD_FORBIDDEN")
        if value.dtype.kind == "f":
            finite_values = value[d["label_valid"]] if key == "target_native" else value
            _need(value.dtype == np.float32 and np.isfinite(finite_values).all(), "FINITE_NATIVE_FP32_DIAGNOSTICS_REQUIRED")
    _need(d["prediction_native"].shape == (n, 5000) and
          np.max(np.abs(d["prediction_native"] - main["prediction_native"][selected])) <= 1e-6,
          "DIAGNOSTIC_PREDICTION_CANNOT_REPLACE_MAIN_PREDICTION")
    _need(d["label_valid"].dtype == d["future_mask"].dtype == np.bool_ and
          np.array_equal(d["noise_native"], np.array([-.002, .002], dtype=np.float32)) and
          d["feedback_q_shift_native"].shape == () and
          d["feedback_q_shift_native"].item() == np.float32(.002), "FROZEN_INTERVENTION_DEFINITION_CHANGED")
    _need(d["noise_prediction_native"].shape == (n, 2, 5000) and
          d["original_anchor_native"].shape == (n,) and d["noise_anchor_native"].shape == (n, 2) and
          np.array_equal(d["original_anchor_native"], d["target_native"][:, 99]) and
          np.array_equal(d["noise_anchor_native"], d["original_anchor_native"][:, None] + d["noise_native"][None, :]),
          "OBSERVED_SOH100_NOISE_ANCHOR_CHANGED")
    for key in ("q_native", "q_before_native", "delta_native", "G_replayed", "counterfactual_hidden_rms"):
        _need(d[key].shape == (n, layers, 5000), "DIAGNOSTIC_LAYER_AXIS_CHANGED")
    boundary = (np.arange(5000) >= 100)[None, None, :]
    if layers:
        anchor = d["original_anchor_native"][:, None, None]
        _need(np.array_equal(d["q_native"][:, -1], d["prediction_native"]) and
              np.array_equal(d["q_before_native"][:, 0], np.broadcast_to(anchor[:, 0], (n, 5000))) and
              np.array_equal(d["q_before_native"][:, 1:], d["q_native"][:, :-1]) and
              np.array_equal(d["q_native"], d["q_before_native"] + boundary * d["delta_native"]) and
              np.array_equal(d["q_native"][:, :, 99], np.broadcast_to(anchor[:, :, 0], (n, layers))) and
              np.max(np.abs(d["delta_native"] - np.float32(.2 / layers) * d["G_replayed"])) <= 1e-7,
              "ACTUAL_Q_G_DELTA_OR_ANCHOR_IDENTITY_FAILED")
        if unit["arm"] in ("A00", "A01"):
            _need(float(d["counterfactual_hidden_rms"].max()) <= 1e-7,
                  "STATIC_FEEDBACK_COUNTERFACTUAL_CHANGED_HIDDEN")
    rows, distribution = [], []
    common = {key: unit[key] for key in ("arm", "fold", "seed")}
    for layer in range(layers):
        support = d["future_mask"]
        g = d["G_replayed"][:, layer][support].astype(np.float64)
        distribution.append({**common, "layer": layer + 1, "scope": "supported_query_weighted_distribution",
            "query_support": int(g.size), "G_mean": float(g.mean()), "G_std": float(g.std()),
            "G_min": float(g.min()), "G_p05": float(np.quantile(g, .05)),
            "G_median": float(np.quantile(g, .5)), "G_p95": float(np.quantile(g, .95)), "G_max": float(g.max())})
        for i, uid in enumerate(names):
            mask = support[i]
            score = _score(d["q_native"][i, layer], d["target_native"][i], mask)
            rows.append({**common, "battery_id": uid, "domain": domains[i], "kind": "layer_q",
                "layer": layer + 1, "noise_native": None, "window": "full", **score,
                "G_mean": float(np.mean(d["G_replayed"][i, layer][mask].astype(np.float64))),
                "delta_mean": float(np.mean(d["delta_native"][i, layer][mask].astype(np.float64))),
                "feedback_hidden_rms_mean": float(np.mean(d["counterfactual_hidden_rms"][i, layer][mask].astype(np.float64))),
                "feedback_hidden_rms_max": float(np.max(d["counterfactual_hidden_rms"][i, layer][mask]))})
    for i, uid in enumerate(names):
        for noise in range(2):
            for window, (low, high) in WINDOWS.items():
                tau = np.arange(5000) - 99
                mask = d["future_mask"][i] & (tau >= low) & (tau <= high)
                score = _score(d["noise_prediction_native"][i, noise], d["target_native"][i], mask)
                change = (d["noise_prediction_native"][i, noise][mask].astype(np.float64) -
                          d["prediction_native"][i][mask].astype(np.float64))
                rows.append({**common, "battery_id": uid, "domain": domains[i], "kind": "SOH100_noise",
                    "layer": 0, "noise_native": float(d["noise_native"][noise]), "window": window, **score,
                    "prediction_change_mae": float(np.mean(np.abs(change))) if change.size else None,
                    "prediction_change_bias": float(np.mean(change)) if change.size else None})
    return rows, distribution, {"main_prediction_max_abs_native": float(np.max(np.abs(
        d["prediction_native"] - main["prediction_native"][selected]))),
        "capture_arrays_sha256": capture["array_sha256"],
        "scope": "frozen_numerical_sensitivity_not_retrained_ablation_or_physical_causality"}


def finalize(root, lock_path, *, receipts, folds, write_outputs=True):
    """Validate all twenty real-fit receipts before opening any prediction NPZ.

    ``receipts`` is the external driver's exact 20-entry mapping, also retained
    in fixed private receipts/<unit>.json files. ``folds`` is the frozen private
    finalization_folds.json content. Return explicit newly written public paths
    for the driver's exact publication whitelist. Checkpoints are only hashed.
    """
    root = Path(root).resolve()
    lock, lock_hash, completed = _completion(root, lock_path, receipts, folds)
    private_dir = root / "outputs/hcr_v1/P2/finalization"
    if write_outputs:
        _new_json(private_dir / "CLAIM.json", {"status": "ONE_UNIFORM_FINALIZATION_NO_AUTO_RETRY",
                                              "protocol_lock_sha256": lock_hash})
    audit = {"status": "PASS_INDEPENDENT_K100_NATIVE_SCORING", "metric_comparisons": 0,
        "support_comparisons": 0, "maximum_absolute_difference": 0.,
        "main_relative_tolerance": MAIN_RTOL, "main_absolute_tolerance": MAIN_ATOL,
        "selection_relative_tolerance": SELECTION_RTOL, "selection_absolute_tolerance": SELECTION_ATOL,
        "independent_method": "Python_float_and_math_fsum_on_saved_FP32_values_vs_vectorized_FP64",
        "checkpoint_object_deserializations": 0, "model_forwards": 0, "optimizer_updates": 0,
        "outer_array_reads": 0, "validation_npz_reads": 20, "diagnostic_npz_reads": 20,
        "global_row_scope": "capture_source_roles_provenance_inherited_not_redecoded_from_corpus"}
    scored_units, window_rows, delta_rows, diagnostic_rows, distributions, run_rows = [], [], [], [], [], []
    identities, diagnostic_checks = {}, []
    for unit, directory, manifest, history, checkpoint_hash in completed:
        arrays, identity = _read_export(directory, manifest, checkpoint_hash, folds[unit["fold"]])
        if unit["fold"] in identities:
            _need(identity == identities[unit["fold"]], "COMMON_EVALUATION_IDENTITY_MISMATCH")
        identities[unit["fold"]] = identity
        all_k = _all_k_recompute(arrays)
        for key in ("mape_percent", "mae", "rmse"):
            _need(_close(all_k[key], manifest["selection_all_K"][key],
                         atol=SELECTION_ATOL, rtol=SELECTION_RTOL), "INDEPENDENT_ALL_K_SELECTION_REPLAY_MISMATCH")
        _need(all(all_k[key] == manifest["selection_all_K"][key] for key in ("valid_points", "mape_points")),
              "ALL_K_SELECTION_SUPPORT_CHANGED")
        gradients, stable = _gradient_summary(history, unit["arm"] == "A_native_anchor")
        cells = []
        selected = np.flatnonzero(arrays["context_cycles"] == 100)
        common = {key: unit[key] for key in ("arm", "fold", "seed")}
        for row in selected:
            uid, domain = str(arrays["file_name"][row]), str(arrays["canonical_dataset_id"][row])
            prediction, target = arrays["prediction_native"][row], arrays["target_native"][row]
            original_mask = arrays["mask"][row].astype(bool)
            scores = {}
            for window, (low, high) in WINDOWS.items():
                tau = arrays["absolute_index"] - 99
                mask = original_mask & (tau >= low) & (tau <= high)
                score = _score(prediction, target, mask)
                _audit_score(score, _independent_score(prediction, target, mask), audit)
                scores[window] = score
                window_rows.append({**common, "battery_id": uid, "domain": domain, "window": window, **score})
            cells.append({"battery_id": uid, "domain": domain, **{m: scores["full"][m] for m in METRICS},
                "support": scores["full"]["support"], "near_support": scores["tau_1_100"]["support"],
                "near_mae": scores["tau_1_100"]["mae"]})
            _need(scores["full"]["mape_support"] > 0, "STOP_K100_MAIN_MAPE_UNAVAILABLE_NO_QUEUE_RESELECTION")
            for scale in SCALES:
                for score in _delta_score(prediction, target, original_mask, scale):
                    delta_rows.append({**common, "battery_id": uid, "domain": domain, **score})
        diagnostic, distribution, check = _diagnostics(directory, manifest, arrays, unit)
        diagnostic_rows.extend(diagnostic)
        distributions.extend(distribution)
        diagnostic_checks.append({**common, **check})
        scored_units.append({**common, "stable": stable, "evaluation_identity": identity, "cells": cells})
        run_rows.append({**common, "unit_id": unit["unit_id"], "external_returncode": 0,
            "completed_epochs": manifest["completed_epochs"], "best_epoch": manifest["best_epoch"],
            "early_stopped": manifest["early_stopped"], "parameters": manifest["parameters"],
            "counters": manifest["counters"], "walltime_seconds": manifest["walltime_seconds"],
            "peak_allocated_bytes": manifest["peak_allocated_bytes"], "peak_reserved_bytes": manifest["peak_reserved_bytes"],
            "runtime": manifest["runtime"], "flops_estimate": manifest["flops_estimate"],
            "selection_all_K": manifest["selection_all_K"], "selection_independent_FP64_recompute": all_k,
            "selected_checkpoint_sha256": checkpoint_hash, "state_projection_gradient_summary": gradients,
            "stable": stable})
        del arrays
    public, private_pairs = analyze(scored_units, folds)
    public["bootstrap_95ci"] = bootstrap_intervals(scored_units, folds)
    public["run_accounting"] = {"completed_formal_fits": 20, "failed_formal_fits": 0,
        "not_started_formal_fits": 0, "formal_fit_limit": 20,
        "epochs": sum(r["completed_epochs"] for r in run_rows),
        "attempted_optimizer_updates": sum(r["counters"]["attempted_optimizer_updates"] for r in run_rows),
        "successful_optimizer_updates": sum(r["counters"]["successful_optimizer_updates"] for r in run_rows),
        "grad_scaler_skipped_updates": sum(r["counters"]["grad_scaler_skipped_updates"] for r in run_rows),
        "P1_optimizer_steps_spent": lock["P1_optimizer_steps_spent"],
        "P1_optimizer_step_limit": 200,
        "new_fits_during_finalization": 0, "outer_evaluations": 0, "automatic_next_stage": False}
    public["runs"] = run_rows
    public["protocol_lock_sha256"] = lock_hash
    public["P2_is_L_retrospective"] = True
    public["scoring_arithmetic"] = "native_FP32_storage_promoted_before_FP64_report_differences; delta_differences_FP32"
    public["window_centering"] = "each_battery_and_window_own_mean_error; diagnostic_not_deployment_calibration"
    public["stability_flag_definition"] = {
        "requires": ["completed_real_source_training_and_selected_checkpoint_replay",
            "finite_predictions_and_supervised_targets", "finite_retained_internal_and_noise_diagnostics",
            "all_core_first_effective_batch_state_projection_gradients_present_and_finite"],
        "AMP_skipped_updates_alone_mark_unstable": False,
        "zero_gradient_norms_reported_not_automatically_failed": True,
        "meaning": "operational_numerical_guard_not_a_proof_of_optimization_or_generalization_stability"}
    windows = _aggregate(window_rows, ("arm", "fold", "seed", "window"), METRICS)
    deltas = _aggregate(delta_rows, ("arm", "fold", "seed", "scale", "pair_kind"),
                        ("mae", "rmse", "bias", "encoded_huber_mean", "true_delta_mean", "predicted_delta_mean"))
    layer_rows = [r for r in diagnostic_rows if r["kind"] == "layer_q"]
    noise_rows = [r for r in diagnostic_rows if r["kind"] == "SOH100_noise"]
    diagnostics_public = {"status": "COMPLETE_FROZEN_MODEL_DIAGNOSTIC_SCORING",
        "layer_q": _aggregate(layer_rows, ("arm", "fold", "seed", "layer"),
            METRICS + ("G_mean", "delta_mean", "feedback_hidden_rms_mean", "feedback_hidden_rms_max")),
        "observed_SOH100_noise": _aggregate(noise_rows, ("arm", "fold", "seed", "noise_native", "window"),
            METRICS + ("prediction_change_mae", "prediction_change_bias")),
        "G_query_weighted_distributions": distributions, "capture_checks": diagnostic_checks,
        "noise_native": [-.002, .002], "counterfactual_q_shift_native": .002,
        "limitations": ["interventions_are_not_retrained_ablations_or_causal_effects",
            "hidden_sensitivity_does_not_establish_prediction_benefit",
            "main_predictions_are_never_replaced_by_diagnostic_predictions",
            "G_distribution_weights_supported_queries_not_physical_batteries"]}
    audit["common_fold_evaluation_identities"] = identities
    public_paths = []
    private = {"scored_units": scored_units, "window_rows": window_rows, "delta_rows": delta_rows,
               "diagnostic_rows": diagnostic_rows, "paired_gain": private_pairs}
    if write_outputs:
        outputs = {"results/hcr_v1/P2/RESULTS.json": public,
            "results/hcr_v1/P2/FROZEN_DIAGNOSTICS.json": diagnostics_public,
            "results/hcr_v1/P2/SCORING_AUDIT.json": audit}
        for relative, value in outputs.items():
            _new_json(root / relative, value)
            public_paths.append(relative)
        for relative, rows in (("results/hcr_v1/P2/WINDOW_METRICS.csv", windows),
                               ("results/hcr_v1/P2/DELTA_METRICS.csv", deltas),
                               ("results/hcr_v1/P2/per_domain_seed.csv", _domain_rows(public))):
            _new_csv(root / relative, rows)
            public_paths.append(relative)
        _new_json(private_dir / "PER_BATTERY_AND_DIAGNOSTIC_RECORDS.json", private)
        _new_csv(private_dir / "per_battery_per_seed.csv", window_rows)
        _new_csv(private_dir / "paired_gain.csv", [_flatten_pair(row) for row in private_pairs])
        supports = [{key: row[key] for key in ("arm", "fold", "seed", "battery_id", "domain", "window",
                                              "support", "mape_support")} for row in window_rows]
        supports.extend({key: row[key] for key in ("arm", "fold", "seed", "battery_id", "domain", "scale",
                                                   "pair_kind", "support")} for row in delta_rows)
        _new_csv(private_dir / "support_counts.csv", supports)
        result_report = _report(public, audit)
        failure_report = ("**HCR v1 P2：执行失败与停止边界**\n\n"
            "正式训练完成20，失败0，未启动0。AMP跳过更新单独记录于结果，不记作成功优化器更新。\n\n"
            "科学判定为 `" + public["decision"] + "`；不将未通过的工程门称为已证实机制。"
            "本轮停止，不启动P3/P4、Mamba、额外种子或outer评估。\n")
        for relative, text in (("reports/hcr_v1/RESULT.md", result_report),
                               ("reports/hcr_v1/FAILURES.md", failure_report)):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
            public_paths.append(relative)
        _new_json(private_dir / "DONE.json", {"status": "COMPLETE_UNIFORM_P2_SCORING_STOP",
            "protocol_lock_sha256": lock_hash, "public_files": [{"path": p, "sha256": _sha(root / p)}
                for p in public_paths], "private_records_sha256": _sha(private_dir / "PER_BATTERY_AND_DIAGNOSTIC_RECORDS.json")})
    return {"public": public, "diagnostics": diagnostics_public, "scoring_audit": audit,
            "window_aggregates": windows, "delta_aggregates": deltas,
            "private": private, "public_paths": public_paths}


def _domain_rows(public):
    rows = []
    for unit in public["unit_summaries"]:
        for domain in unit["domains"]:
            rows.append({"arm": unit["arm"], "fold": unit["fold"], "seed": unit["seed"],
                **{key: value for key, value in domain.items() if key != "metrics"}, **domain["metrics"]})
    return rows


def _flatten_pair(row):
    result = {key: value for key, value in row.items() if not isinstance(value, dict)}
    for category in ("baseline", "candidate", "candidate_minus_baseline"):
        result.update({category + "_" + key: value for key, value in row[category].items()})
    return result


def _report(public, audit):
    def number(value):
        return f"{value:.6f}" if value is not None else "无法估计"
    accounting = public["run_accounting"]
    lines = ["**HCR v1 P2：源验证结果与机制归因**", "", "判定：**" + public["decision"] + "**。",
        "", f"正式训练完成{accounting['completed_formal_fits']}，失败{accounting['failed_formal_fits']}，"
        f"未启动{accounting['not_started_formal_fits']}；P1已使用{accounting['P1_optimizer_steps_spent']}次optimizer更新。"
        f"正式成功更新{accounting['successful_optimizer_updates']}次，AMP跳过{accounting['grad_scaler_skipped_updates']}次。"
        "未运行outer。当前为既有L数据上的回顾性研究，不能证明原始前缀加工全过程因果安全。",
        "", "| 组别 | MAPE (%) | MAE (native SOH) | RMSE | 有符号偏差 | Centered RMSE |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in public["main_unique_battery_summaries"]:
        lines.append("| " + row["arm"] + " | " + " | ".join(number(row["metrics"][m]) for m in METRICS) + " |")
    lines.extend(["", "| 比较 | 四任务平均相对MAPE改善 | 改善任务 | 改善/恶化域 | 分类 |",
                  "|---|---:|---:|---:|---|"])
    comparison_details = []
    for name, c in public["comparisons"].items():
        relative, domains = c["mean_task_relative_mape_improvement"], c["unique_battery_main_pair"]["mape_domain_direction_counts"]
        lines.append("| " + name + " | " + (f"{100 * relative:.6f}%" if relative is not None else "无法估计") +
                     " | " + str(c["improved_tasks"]) + "/4 | " + str(domains["improved"]) + "/" +
                     str(domains["worsened"]) + " | " + c["classification"] + " |")
        task_effects = [str(t["fold"]) + "/" + str(t["seed"]) + ":" +
            (number(100 * t["relative_mape_improvement"]) + "%" if t["relative_mape_improvement"] is not None else "无法估计")
            for t in c["tasks"]]
        harms = [r["domain"] for r in c["unique_battery_main_pair"]["domain_comparisons"]
                 if r["mape_direction"] == "worsened"]
        near_harms = [str(t["fold"]) + "/" + str(t["seed"]) + " ΔMAE=" +
            number(t["near_candidate_minus_baseline"]) + "，安全门失败=" + str(t["near_safety_failed"])
            for t in c["tasks"] if t["near_candidate_minus_baseline"] is not None and
            t["near_candidate_minus_baseline"] > 0]
        comparison_details.extend(["", "**" + name + "**：" + "；".join(task_effects) + "。",
            "全轨迹恶化域：" + ("、".join(harms) if harms else "本比较没有域均值恶化") + "。"
            "近端恶化任务：" + ("；".join(near_harms) if near_harms else "没有观测到") + "。",
            "四任务近端ΔMAE=" + number(c["near_four_task_mean_candidate_minus_baseline"]) +
            "，容许上限=" + number(c["near_permitted_harm"]) + "；分类来源=" +
            "、".join(c["classification_sources"]) + "。"])
    lines.extend(comparison_details)
    h1, h2 = public["comparisons"]["H1_feedback"], public["comparisons"]["H2_loss_dynamic"]
    if public["bridge_warning"]["triggered"]:
        interpretation = "A00和A11均比桥接基线恶化超过5%，暂停扩展。即使局部反馈比较通过，也不能用被削弱的query/池化对照宣称总体优势。"
    elif public["decision"] == "INCONCLUSIVE":
        interpretation = "主机制仍不确定：接近预登记门槛、seed方向相反或支持不足的来源已逐项列出；不能把未通过门写成正结果。"
    elif h1["passed"] and h2["passed"]:
        interpretation = "内部反馈与动态结构中的新增loss分别通过工程筛选，A11可列为待确认候选；这不是跨架构、盲外域或论文级创新的完成证明。"
    elif h1["passed"]:
        interpretation = "仅反馈方向通过工程筛选，A10可保留为待确认候选；不把没有独立收益的loss包装成第二项有效创新。"
    elif h2["passed"]:
        interpretation = "仅新增训练目标在动态结构中的比较通过；不能据此宣称健康坐标反馈具有独立收益。"
    else:
        interpretation = "两个主门均未通过，停止HCR v1；A11相对A00的组合差异不能替代H1/H2的独立归因。"
    lines.extend(["", interpretation, "", "桥接告警触发=" + str(public["bridge_warning"]["triggered"]) +
        "；A00相对桥接平均MAPE退化=" + number(public["bridge_warning"]["relative_harm_vs_bridge"]["A00"]) +
        "，A11=" + number(public["bridge_warning"]["relative_harm_vs_bridge"]["A11"]) + "（均为相对比例）。",
        "", "**已排除的实现解释**：核心组具有相同参数总量、共同初值、query/目标/mask/输入身份、共同epoch样本顺序与冻结预算；"
        "H1没有同时更换损失，H2没有同时更换动态结构。独立复算约束了评分实现错误的解释。",
        "", "**尚未排除的解释**：静态状态列部分不活跃，不代表有效函数容量完全一致；桥接与核心还同时涉及query、pooling和中间监督。"
        "L数据上游加工风险、重复开发曝光、两个源验证fold的电池重叠、仅两个seed和有限source域均限制外推。未完成CPMLP/Mamba迁移或outer确认。",
        "", "**可以写**：本轮冻结条件下五组匹配比较的实际增益、反例、支持数，以及已通过或未通过的预声明工程门。"
        "**不能写**：健康标量已识别电化学退化状态、物理因果、盲测泛化、两个创新已普遍有效，或已经达到CCF B/A录用水平。",
        "", "优势是同信息、同参数和因子对照带来的可归因性。风险是历史L/开发验证暴露、fold重叠、两seed与没有outer确认。"
        "数值复算证据与科学泛化结论分开：当前机制推广可信度为中低；工程PASS不能将其自动升级为高。",
        "", "stable只表示完成真实训练/选点复算、预测与内部诊断有限、核心首effective-batch状态投影梯度存在且有限；"
        "AMP跳步单独披露，并不单凭跳步次数判为不稳定。所有run的实际显存、时长、参数与更新数见RESULTS.json。"])
    lines.extend(["", "2%为预登记工程筛选门；[1.5%,2%)只在其它门均通过时记为INCONCLUSIVE，不是统计显著性。"
        "全部checks、近端安全、各域/种子和反例保存在RESULTS.json，不以总体均值替代。",
        "", "主表先在同一物理电池/seed内平均可用fold，再跨seed平均，最后域内电池均值与等域宏平均。"
        "重复fold/seed不是独立电池；bootstrap在固定域内重采样unique物理电池，携带全部匹配预测，不用于gate。",
        "", "全轨迹与五个固定τ窗口已按native SOH评分；τ是记录位置差。水平偏差与centered RMSE为事后诊断，"
        "不能用于部署时真值校准。差分尺度固定1/10/50/100/500；回升定义为连续有效段中的真实Δ>0，未调阈值。",
        "", "独立math.fsum主指标复算通过，比较" + str(audit["metric_comparisons"]) + "个数值字段，最大绝对差" +
        format(audit["maximum_absolute_difference"], ".6g") + "。checkpoint仅做字节hash；未新建模型或新增训练。",
        "", "冻结模型的逐层误差、G输出分布、q反馈反事实和SOH100±0.002观测扰动已另表保存。"
        "这些只表明数值敏感性，不能替代重新训练消融或证明物理因果。",
        "", "本轮完成后停止；不自动进入P3、CPMLP、Mamba、参考一致性或outer。新结构是否达到论文贡献要求仍须结合强基线、"
        "跨域证据与后续获批确认判断，不能由本轮工程门直接宣布。", ""])
    return "\n".join(lines)
