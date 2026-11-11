"""Gated independent aggregation for the repaired 10LODO experiment.

All 210 baseline target receipts and their sealed source chain must pass before
any target NPZ is opened. The SR manifest command reads existing JSON metadata
only and carries the target digest from its certified evaluation receipt.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


STAGE = "viq_only_10lodo_baseline_validity_repair_v1"
ARMS = ("S-Mamba-VIQ", "SambaMixer-VIQ", "iTransformer-VIQ", "CPMLP-VIQ",
        "PatchTST-VIQ", "TimeMixerPP-VIQ", "RUL-Mamba-VIQ")
MODELS = ("SR-111",) + ARMS
HISTORICAL = frozenset(("iTransformer-VIQ", "CPMLP-VIQ", "PatchTST-VIQ", "TimeMixerPP-VIQ"))
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)
WINDOWS = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
           "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
METRICS = ("MAPE", "MAE", "RMSE")
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
TIE_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def unit_name(model, fold, seed):
    return model.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed)


def unit_metadata(model, fold, seed):
    return {"name": unit_name(model, fold, seed), "arm": model, "fold": fold, "seed": seed}


def verify_completion_metadata(completion, seal_sha, names):
    require(completion.get("status") == "ALL210_EVALUATIONS_COMPLETE"
            and completion.get("units") == 210
            and completion.get("new_training_units") == 170
            and completion.get("authenticated_reuse_units") == 40
            and completion.get("source_replays") == 210
            and completion.get("target_evaluations") == 210
            and completion.get("training_jobs_launched") == 0
            and completion.get("new_optimizer_updates") == 0,
            "FINALIZER_COMPLETION_COUNTS_OR_STATUS_CHANGED")
    require(completion.get("source_selection_seal_sha256") == seal_sha
            and set(completion.get("evaluation_receipt_sha256", {})) == names,
            "FINALIZER_COMPLETION_SEAL_OR_UNIT_SET_CHANGED")


def verify_baseline_gate(project):
    """Metadata-only gate. No array path is resolved or read by this function."""
    public = project / "results" / STAGE
    names = {unit_name(a, f, s) for a in ARMS for f in FOLDS for s in SEEDS}
    fit_paths = {name: public / "fits" / (name + ".json") for name in names}
    evaluation_paths = {name: public / "evaluation_receipts" / (name + ".json") for name in names}
    missing_fits = sum(not path.is_file() for path in fit_paths.values())
    missing_evaluations = sum(not path.is_file() for path in evaluation_paths.values())
    seal_path = public / "ALL_SOURCE_SELECTIONS_SEALED.json"
    completion_path = public / "EVALUATION_MATRIX_COMPLETE.json"
    require(not missing_fits and not missing_evaluations and seal_path.is_file() and completion_path.is_file(),
            "FINAL_GATE_INCOMPLETE_210_BASELINES_REQUIRED_fits_missing_" + str(missing_fits)
            + "_target_receipts_missing_" + str(missing_evaluations)
            + "_finalizer_completion_missing_" + str(not completion_path.is_file()))
    seal = read_json(seal_path)
    require(seal.get("status") == "ALL_210_SOURCE_SELECTED" and seal.get("target_scored") is False
            and set(seal.get("units", {})) == names, "SOURCE_SEAL_METADATA_IDENTITY")
    seal_sha = file_sha(seal_path)
    completion = read_json(completion_path)
    verify_completion_metadata(completion, seal_sha, names)
    records, counts = {}, defaultdict(int)
    debug_updates = {}
    for model in ARMS:
        arm_lock_path = project / "report" / STAGE / "arm_locks" / (model + ".json")
        arm_lock = read_json(arm_lock_path)
        arm_sha = file_sha(arm_lock_path)
        require(arm_lock.get("status") == "SOURCE_TRAIN_LOCK" and arm_lock.get("arm") == model, "ARM_LOCK_IDENTITY")
        acceptance = read_json(public / "acceptance" / (model + ".json"))
        require(acceptance.get("status") == "PASS" and acceptance.get("lock_sha256") == arm_sha
                and type(acceptance.get("debug_optimizer_updates")) is int
                and acceptance["debug_optimizer_updates"] >= 0
                and acceptance.get("formal_optimizer_updates") == 0
                and acceptance.get("debug_weights_discarded") is True,
                "SOURCE_ACCEPTANCE_DEBUG_COUNT_OR_LOCK_NOT_CERTIFIED")
        debug_updates[model] = acceptance["debug_optimizer_updates"]
        for fold in FOLDS:
            for seed in SEEDS:
                unit = unit_metadata(model, fold, seed)
                name = unit["name"]
                fit = read_json(fit_paths[name])
                evaluation = read_json(evaluation_paths[name])
                require(completion["evaluation_receipt_sha256"][name] == file_sha(evaluation_paths[name]),
                        "FINALIZER_CERTIFIED_EVALUATION_RECEIPT_CHANGED")
                for key in ("name", "arm", "fold", "seed"):
                    require(fit["unit"].get(key) == unit[key] and evaluation["unit"].get(key) == unit[key], "UNIT_COORDINATES_CHANGED")
                reused = model in HISTORICAL and seed == 2024
                require(fit.get("status") == ("AUTHENTICATED_REUSE" if reused else "COMPLETE"), "FIT_EXECUTION_KIND_CHANGED")
                require(fit.get("target_scored") is False and fit["selected_update"] > 0
                        and fit["lock_sha256"] == arm_sha and fit["configuration"] == arm_lock["configuration"], "FIT_LOCK_OR_SELECTION_CHANGED")
                require(seal["units"][name]["receipt_sha256"] == file_sha(fit_paths[name]), "SEALED_FIT_CHANGED")
                replay_path = public / "source_replay_receipts" / (name + ".json")
                replay = read_json(replay_path)
                require(replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("target_scored") is False
                        and replay.get("target_used_for_selection") is False
                        and replay.get("fit_receipt_sha256") == file_sha(fit_paths[name]), "SOURCE_REPLAY_NOT_CERTIFIED")
                require(seal["units"][name].get("source_replay_receipt_sha256") == file_sha(replay_path), "SEALED_SOURCE_REPLAY_CHANGED")
                require(replay.get("lock_sha256") == arm_sha
                        and replay.get("selected_checkpoint_sha256") == fit["selected_checkpoint_sha256"]
                        and replay.get("new_optimizer_updates") == 0
                        and replay.get("independent_checks", 0) > 0
                        and replay["outputs"]["source"]["archive_sha256"] == seal["units"][name]["source_archive_sha256"],
                        "SOURCE_REPLAY_SELECTED_OR_ARCHIVE_IDENTITY_CHANGED")
                require(evaluation.get("status") == "COMPLETE" and evaluation.get("target_scored") is True
                        and evaluation.get("target_used_for_selection") is False
                        and evaluation.get("new_optimizer_updates") == 0
                        and set(evaluation.get("outputs", {})) == {"source", "target"}
                        and evaluation.get("independent_checks", 0) > 0, "TARGET_EVALUATION_NOT_CERTIFIED")
                require(evaluation["source_selection_seal_sha256"] == seal_sha
                        and evaluation["fit_receipt_sha256"] == file_sha(fit_paths[name])
                        and evaluation["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                        and evaluation["lock_sha256"] == arm_sha, "TARGET_RECEIPT_CHAIN_CHANGED")
                require(evaluation["evaluator_sha256"] == replay["evaluator_sha256"]
                        == completion["evaluator_sha256"]
                        and evaluation["outputs"]["source"]["archive_sha256"] == replay["outputs"]["source"]["archive_sha256"],
                        "SOURCE_TARGET_EVALUATOR_OR_SOURCE_ARRAY_CHANGED")
                require(math.isfinite(evaluation["maximum_scoring_difference"]), "EVALUATION_INDEPENDENT_CHECK_NONFINITE")
                if not reused:
                    require(evaluation.get("maximum_restored_all_prediction_encoded_difference", math.inf) <= 1e-10,
                            "NEW_SELECTED_SOURCE_RESTORE_NOT_CERTIFIED")
                counts["reuse" if reused else "new"] += 1
                records[name] = {"unit": unit, "fit": fit, "evaluation": evaluation,
                                 "evaluation_sha256": file_sha(evaluation_paths[name])}
    require(dict(counts) == {"new": 170, "reuse": 40} or dict(counts) == {"reuse": 40, "new": 170}, "REGISTERED_170_40_IDENTITY")
    return records, {"status": "PASS", "source_seal_sha256": seal_sha,
                     "finalizer_completion_sha256": file_sha(completion_path),
                     "completed_new": counts["new"], "authenticated_reuse": counts["reuse"],
                     "complete_target_evaluations": len(records), "arrays_opened_by_gate": 0,
                     "source_acceptance_debug_updates_by_arm": debug_updates,
                     "source_acceptance_debug_updates": sum(debug_updates.values())}


def make_sr_manifest(project, output):
    """Bind exactly 30 certified SR receipts without hashing or opening target NPZ."""
    entries = []
    for fold in FOLDS:
        for seed in SEEDS:
            stage = "viq_only_10lodo_v1" if seed == 2024 else "viq_only_10lodo_flow_seed_extension_v1"
            name = unit_name("SR-111", fold, seed)
            relative = Path("results") / stage / "evaluation_receipts" / (name + ".json")
            receipt = read_json(project / relative)
            require(receipt.get("status") == "COMPLETE" and receipt["unit"]["arm"] == "SR-111"
                    and receipt["unit"]["fold"] == fold and receipt["unit"]["seed"] == seed
                    and receipt.get("target_used_for_selection") is False
                    and receipt.get("new_optimizer_updates") == 0
                    and receipt.get("independent_checks", 0) > 0, "SR_REFERENCE_RECEIPT_NOT_CERTIFIED")
            entries.append({"model": "SR-111", "fold": fold, "seed": seed, "name": name,
                "evaluation_receipt": relative.as_posix(), "evaluation_receipt_sha256": file_sha(project / relative),
                "target_archive": (Path(".cache") / stage / "evaluations" / name / "target.npz").as_posix(),
                "target_archive_sha256": receipt["outputs"]["target"]["archive_sha256"],
                "source_seal": (Path("results") / stage / "SOURCE_SELECTIONS_SEALED.json").as_posix(),
                "source_seal_sha256": receipt["source_selection_seal_sha256"],
                "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"]})
    result = {"status": "SR111_30_RECEIPTS_BOUND_METADATA_ONLY", "entries": entries,
              "seeds": list(SEEDS), "folds": list(FOLDS), "target_npz_opened": 0,
              "target_npz_hashed_this_command": 0,
              "seed_selection": "three_seeds_historically_selected_from_ten_seed_results"}
    save_json(output, result)
    return result


def load_reference_records(project, manifest_path):
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "SR111_30_RECEIPTS_BOUND_METADATA_ONLY", "SR_MANIFEST_NOT_EXPLICITLY_BOUND")
    require(set(manifest["seeds"]) == set(SEEDS) and set(manifest["folds"]) == set(FOLDS), "SR_MANIFEST_TASKS_CHANGED")
    wanted = {unit_name("SR-111", f, s) for f in FOLDS for s in SEEDS}
    require(len(manifest["entries"]) == 30 and {x["name"] for x in manifest["entries"]} == wanted, "EXACT_30_SR_REFERENCES_REQUIRED")
    records = {}
    for entry in manifest["entries"]:
        path = project / entry["evaluation_receipt"]
        require(file_sha(path) == entry["evaluation_receipt_sha256"], "SR_RECEIPT_SHA_CHANGED")
        receipt = read_json(path)
        require(receipt["status"] == "COMPLETE" and receipt["unit"]["arm"] == "SR-111"
                and receipt["unit"]["fold"] == entry["fold"] and receipt["unit"]["seed"] == entry["seed"]
                and receipt.get("target_used_for_selection") is False and receipt.get("new_optimizer_updates") == 0
                and receipt.get("independent_checks", 0) > 0, "SR_CERTIFIED_TASK_IDENTITY_CHANGED")
        require(file_sha(project / entry["source_seal"]) == entry["source_seal_sha256"]
                == receipt["source_selection_seal_sha256"], "SR_SOURCE_SEAL_CHANGED")
        require(receipt["selected_checkpoint_sha256"] == entry["selected_checkpoint_sha256"]
                and receipt["outputs"]["target"]["archive_sha256"] == entry["target_archive_sha256"], "SR_SELECTED_OR_TARGET_BINDING_CHANGED")
        records[entry["name"]] = {"unit": unit_metadata("SR-111", entry["fold"], entry["seed"]),
                                  "evaluation": receipt, "evaluation_sha256": entry["evaluation_receipt_sha256"],
                                  "archive": project / entry["target_archive"]}
    return records


def archive_path(project, record, overrides, reuse_bindings):
    name = record["unit"]["name"]
    if name in overrides:
        item = overrides[name]
        return Path(item["archive_path"] if isinstance(item, dict) else item)
    if "archive" in record:
        return record["archive"]
    if record["fit"]["status"] == "AUTHENTICATED_REUSE":
        require(name in reuse_bindings, "AUTHENTICATED_REUSE_ARRAY_BINDING_REQUIRED")
        return Path(reuse_bindings[name]["target_archive_path"])
    return project / ".cache" / STAGE / "evaluations" / name / "target.npz"


def native_score(archive, fold):
    prediction = np.asarray(archive["prediction"], np.float64)
    encoded = np.asarray(archive["target_encoded"], np.float64)
    mask = np.asarray(archive["score_mask"])
    ids = np.asarray(archive["ids"]).astype(str)
    domains = np.asarray(archive["domains"]).astype(str)
    require(prediction.shape == encoded.shape == mask.shape and prediction.ndim == 2
            and prediction.shape[1] == 5000 and mask.dtype == np.bool_, "TARGET_SCORE_GEOMETRY")
    require(len(ids) == len(set(ids)) == len(prediction) and set(domains) == {fold}, "TARGET_ID_OR_DOMAIN_GEOMETRY")
    require(np.isfinite(prediction).all() and np.isfinite(encoded[mask]).all(), "NONFINITE_SUPPORTED_TARGET_VALUES")
    np.testing.assert_array_equal(np.asarray(archive["query_records"]), QUERY)
    query = np.asarray(archive["queries"], np.float64)
    require(query.shape == (len(ids), 128) and np.isfinite(query).all(), "TARGET_QUERY_GEOMETRY")
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY, row) for row in query])
    np.testing.assert_array_equal(prediction, dense)
    # This FP32 decode is the frozen metrics.score definition. All subsequent
    # accumulation is FP64, including native MAE and native RMSE.
    p = (np.float32(.8) + np.float32(.2) * prediction.astype(np.float32)).astype(np.float64)
    y = (np.float32(.8) + np.float32(.2) * encoded.astype(np.float32)).astype(np.float64)
    mask = mask & (np.arange(5000)[None] >= 100) & (y > .01)
    require(mask.any(1).all(), "EVERY_FROZEN_BATTERY_NEEDS_FULL_FUTURE_SUPPORT")
    order = np.argsort(ids)
    signature = hashlib.sha256()
    signature.update(json.dumps(ids[order].tolist(), ensure_ascii=True).encode())
    signature.update(np.ascontiguousarray(mask[order]).tobytes())
    for index in order:
        signature.update(np.ascontiguousarray(y[index, mask[index]]).tobytes())
    signature.update(str(np.asarray(archive["scaler_sha256"]).item()).encode())
    cells, aggregates = [], {}
    for window, (left, right) in WINDOWS.items():
        rows = []
        for index, identity in enumerate(ids):
            valid = mask[index].copy()
            valid[:left - 1] = False
            valid[right:] = False
            if not valid.any():
                continue
            error = p[index, valid] - y[index, valid]
            row = {"id": identity, "domain": fold, "window": window, "points": int(valid.sum()),
                   "MAPE": float(100 * np.mean(np.abs(error) / y[index, valid])),
                   "MAE": float(np.abs(error).mean()), "RMSE": float(np.sqrt(np.square(error).mean()))}
            rows.append(row)
        total = sum(row["points"] for row in rows)
        aggregates[window] = {"cells": len(rows), "points": total,
            **{metric: float(np.mean([row[metric] for row in rows])) if rows else None for metric in METRICS},
            "point_MAPE": sum(row["MAPE"] * row["points"] for row in rows) / total if total else None}
        cells.extend(rows)
    return cells, aggregates, signature.hexdigest()


def average_seed_cells(cell_records):
    groups = defaultdict(list)
    for row in cell_records:
        groups[(row["model"], row["domain"], row["id"], row["window"])].append(row)
    result = []
    for (model, domain, identity, window), rows in groups.items():
        require(len(rows) == len(SEEDS) and {row["seed"] for row in rows} == set(SEEDS)
                and len({row["points"] for row in rows}) == 1, "SEED_PAIRED_SUPPORT_CHANGED")
        result.append({"model": model, "domain": domain, "id": identity, "window": window,
                       "points": rows[0]["points"],
                       **{metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}})
    return result


def aggregate_windows(seed_averaged):
    output = []
    for model in MODELS:
        for window in WINDOWS:
            rows = [row for row in seed_averaged if row["model"] == model and row["window"] == window]
            domains = sorted({row["domain"] for row in rows})
            points = sum(row["points"] for row in rows)
            for weighting in ("domain_equal", "battery_equal", "point_pooled"):
                entry = {"model": model, "window": window, "weighting": weighting,
                         "domains": len(domains), "batteries": len(rows), "points": points,
                         "missing_domains": "|".join(x for x in FOLDS if x not in domains)}
                for metric in METRICS:
                    if not rows:
                        value = None
                    elif weighting == "domain_equal":
                        value = np.mean([np.mean([row[metric] for row in rows if row["domain"] == d]) for d in domains])
                    elif weighting == "battery_equal":
                        value = np.mean([row[metric] for row in rows])
                    elif metric == "RMSE":
                        # Seed averaging RMSE then squaring is not pooled MSE.
                        # Exact pooled RMSE is computed from the seed-level table.
                        value = None
                    else:
                        value = sum(row[metric] * row["points"] for row in rows) / points
                    entry[metric] = float(value) if value is not None else None
                output.append(entry)
    return output


def paired_comparisons(seed_averaged):
    lookup = {(r["model"], r["domain"], r["id"], r["window"]): r for r in seed_averaged}
    reference = [r for r in seed_averaged if r["model"] == "SR-111"]
    output, domain_output = [], []
    for baseline in ARMS:
        for window in WINDOWS:
            rows = [r for r in reference if r["window"] == window]
            pairs = [(r, lookup[(baseline, r["domain"], r["id"], window)]) for r in rows]
            for metric in METRICS:
                domains = sorted({a["domain"] for a, _ in pairs})
                changes = [b[metric] - a[metric] for a, b in pairs]
                gain = np.mean([np.mean([b[metric] - a[metric] for a, b in pairs if a["domain"] == d]) for d in domains]) if domains else None
                output.append({"baseline": baseline, "window": window, "metric": metric,
                    "positive_favors": "SR-111", "domain_equal_gain": float(gain) if gain is not None else None,
                    "battery_equal_gain": float(np.mean(changes)) if changes else None,
                    "batteries": len(pairs), "domains": len(domains),
                    "improved": sum(x > TIE_TOLERANCE for x in changes),
                    "worsened": sum(x < -TIE_TOLERANCE for x in changes),
                    "tied": sum(abs(x) <= TIE_TOLERANCE for x in changes),
                    "improved_fraction": sum(x > TIE_TOLERANCE for x in changes) / len(changes) if changes else None})
                for domain in domains:
                    changes_d = [b[metric] - a[metric] for a, b in pairs if a["domain"] == domain]
                    domain_output.append({"baseline": baseline, "domain": domain, "window": window,
                        "metric": metric, "gain": float(np.mean(changes_d)), "batteries": len(changes_d),
                        "improved_fraction": sum(x > TIE_TOLERANCE for x in changes_d) / len(changes_d)})
    return output, domain_output


def near_far_comparisons(seed_averaged):
    lookup = {(r["model"], r["domain"], r["id"], r["window"]): r for r in seed_averaged}
    rows = []
    for baseline in ARMS:
        for domain in FOLDS + ("ALL_BATTERIES",):
            ids = [(r["domain"], r["id"]) for r in seed_averaged
                   if r["model"] == "SR-111" and r["window"] == "near"
                   and (domain == "ALL_BATTERIES" or r["domain"] == domain)
                   and ("SR-111", r["domain"], r["id"], "tail") in lookup]
            for metric in METRICS:
                near, far = [], []
                for d, identity in ids:
                    near.append(lookup[(baseline, d, identity, "near")][metric] - lookup[("SR-111", d, identity, "near")][metric])
                    far.append(lookup[(baseline, d, identity, "tail")][metric] - lookup[("SR-111", d, identity, "tail")][metric])
                rows.append({"baseline": baseline, "domain": domain, "metric": metric,
                    "near_window": "101-200", "far_window": "1001-5000", "paired_batteries": len(ids),
                    "near_gain_same_cells": float(np.mean(near)) if near else None,
                    "far_gain_same_cells": float(np.mean(far)) if far else None,
                    "both_improved": sum(a > TIE_TOLERANCE and b > TIE_TOLERANCE for a, b in zip(near, far)),
                    "near_improved_far_worsened": sum(a > TIE_TOLERANCE and b < -TIE_TOLERANCE for a, b in zip(near, far)),
                    "near_worsened_far_improved": sum(a < -TIE_TOLERANCE and b > TIE_TOLERANCE for a, b in zip(near, far)),
                    "both_worsened": sum(a < -TIE_TOLERANCE and b < -TIE_TOLERANCE for a, b in zip(near, far))})
                rows[-1]["near_or_far_tied"] = sum(abs(a) <= TIE_TOLERANCE or abs(b) <= TIE_TOLERANCE
                                                   for a, b in zip(near, far))
    return rows


def domain_seed_window_pairs(cell_records):
    lookup = {(r["model"], r["seed"], r["domain"], r["id"], r["window"]): r for r in cell_records}
    groups = defaultdict(list)
    for row in cell_records:
        if row["model"] == "SR-111":
            groups[(row["seed"], row["domain"], row["window"])].append(row)
    result = []
    for baseline in ARMS:
        for (seed, domain, window), reference in sorted(groups.items()):
            for metric in METRICS:
                changes = [lookup[(baseline, seed, domain, row["id"], window)][metric] - row[metric]
                           for row in reference]
                result.append({"baseline": baseline, "seed": seed, "domain": domain,
                    "window": window, "metric": metric, "batteries": len(changes),
                    "points": sum(row["points"] for row in reference),
                    "gain": float(np.mean(changes)),
                    "improved_fraction": sum(x > TIE_TOLERANCE for x in changes) / len(changes),
                    "worsened_fraction": sum(x < -TIE_TOLERANCE for x in changes) / len(changes)})
    return result


def write_csv(path, rows):
    require(bool(rows), "NONEMPTY_AGGREGATE_TABLE_REQUIRED")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classified_execution_cost(incident, diagnostic, baseline):
    """Separate recorded failed invocations, debug work and recovery replays."""
    require(incident.get("status") == "SOURCE_ENGINEERING_FAILURES_CLASSIFIED",
            "CLASSIFIED_ENGINEERING_INCIDENT_SUMMARY_REQUIRED")
    rows = incident["unit_rows"]
    require(len({row["unit"] for row in rows}) == len(rows)
            and all(row["unit"] in baseline for row in rows), "ENGINEERING_INCIDENT_UNITS_CHANGED")
    keys = ("lock_entry_failures_before_fit", "nonfinite_batch_loss_failures")
    require(all(type(row[key]) is int and row[key] >= 0 for row in rows for key in keys),
            "ENGINEERING_INCIDENT_COUNTS_INVALID")
    locks = sum(row[keys[0]] for row in rows)
    nonfinite = sum(row[keys[1]] for row in rows)
    require(locks == incident["duplicate_lock_entry_invocation_failures"]
            and nonfinite == incident["nonfinite_batch_loss_invocation_failures"]
            and incident.get("new_logical_optimizer_updates_from_lock_entry_failures") == 0
            and incident.get("counter_reset_performed") is False,
            "ENGINEERING_INCIDENT_CLASSIFICATION_MISMATCH")
    require(diagnostic.get("status") == "PASS"
            and diagnostic.get("new_logical_optimizer_updates") == 0
            and diagnostic.get("optimizer_steps_on_new_gradients") == 0
            and diagnostic.get("diagnostic_gradients_discarded") is True
            and diagnostic.get("model_state_unchanged") is True
            and diagnostic.get("optimizer_state_unchanged") is True
            and diagnostic.get("protected_formal_files_unchanged") is True,
            "RUL_DIAGNOSTIC_COST_EVIDENCE_INVALID")
    require(all(type(diagnostic.get(key)) is int and diagnostic[key] >= 0 for key in
                ("diagnostic_backward_calls", "physical_previously_committed_updates_replayed")),
            "RUL_DIAGNOSTIC_WORK_COUNTS_INVALID")
    events = [event for record in baseline.values() if record["fit"]["status"] == "COMPLETE"
              for event in record["fit"].get("recovery_events", [])]
    recovery_fields = ("materialized_updates", "uncommitted_intents", "new_logical_updates",
                       "new_model_forwards", "new_label_presentations")
    require(all(type(event[key]) is int and event[key] >= 0 for event in events for key in recovery_fields),
            "FORMAL_RECOVERY_ACCOUNTING_FIELDS_INCOMPLETE")
    return {
        "recorded_nonfinite_loss_invocation_failures": nonfinite,
        "recorded_duplicate_lock_entry_invocation_failures": locks,
        "recorded_classified_failed_invocations": nonfinite + locks,
        "lock_entry_failures_model_initializations": 0,
        "lock_entry_failures_new_logical_optimizer_updates": 0,
        "failure_counters_reset": False,
        "failure_classification_evidence": incident["classification_evidence"],
        "failure_classification_snapshot_unix": incident.get("unix"),
        "RUL_numerical_diagnostic_backward_calls": diagnostic["diagnostic_backward_calls"],
        "RUL_numerical_diagnostic_optimizer_steps_on_new_gradients": 0,
        "RUL_numerical_diagnostic_new_logical_optimizer_updates": 0,
        "RUL_numerical_diagnostic_previously_committed_updates_materialized":
            diagnostic["physical_previously_committed_updates_replayed"],
        "formal_recovery_recorded_events": len(events),
        **{"formal_recovery_" + key: sum(event[key] for event in events) for key in recovery_fields},
        "recovery_budget_accounting": "re-materialized historical updates are physical replay work; never add them again to fit.successful_updates",
        "failure_attempt_scope": "classified incident summary snapshot plus retained formal recovery events; these are failed invocations, separate from completed registered units",
    }


def classified_samba_inference_cost(approval, approval_sha, baseline, source_replays):
    """Certify the inference-only revision and preserve prior failed calls."""
    require(approval.get("status") == "APPROVED" and approval.get("arm") == "SambaMixer-VIQ"
            and approval.get("user_authorized") is True
            and approval.get("scope") == "inference_only_all_registered_LayerNorm"
            and approval.get("training_unchanged") is True
            and approval.get("selected_checkpoints_unchanged") is True
            and approval.get("no_new_parameters") is True and approval.get("optimizer_updates") == 0
            and approval.get("ordinary_forward") == "original_nn_LayerNorm_unchanged"
            and approval.get("fallback_trigger") == "native_output_nonfinite_and_input_parameters_finite"
            and approval.get("exception_compute_dtype") == "FP64"
            and approval.get("parameter_dtype") == approval.get("output_dtype") == "FP32",
            "SAMBA_INFERENCE_NUMERICAL_APPROVAL_REQUIRED")
    failed_calls = approval.get("original_target_forward_failed_invocations")
    require(type(failed_calls) is int and failed_calls == 2,
            "SAMBA_ORIGINAL_FAILED_TARGET_CALL_COUNT_REQUIRED")
    identity_keys = ("compatibility_id", "approved_certificate_sha256", "approved_certificate_public_relative_path",
                     "selected_checkpoint_sha256", "selected_model_state_sha256", "base_arm_lock_sha256",
                     "code_sha256", "module_names", "module_specs")
    target_calls, source_calls, maximum_source_restore = 0, 0, 0.0
    units = []
    for name, record in baseline.items():
        if record["unit"]["arm"] != "SambaMixer-VIQ":
            require(record["evaluation"].get("metadata", {}).get("samba_inference_numerical_compat") is None,
                    "SAMBA_INFERENCE_REVISION_APPLIED_OUTSIDE_REGISTERED_ARM")
            continue
        replay = source_replays[name]
        source = replay.get("metadata", {}).get("samba_inference_numerical_compat")
        evaluated = record["evaluation"].get("metadata", {}).get("samba_inference_numerical_compat")
        require(isinstance(source, dict) and isinstance(evaluated, dict)
                and all(key in source and key in evaluated and source[key] == evaluated[key] for key in identity_keys),
                "SAMBA_SOURCE_TARGET_NUMERICAL_IDENTITY_MISMATCH")
        require(source["approved_certificate_sha256"] == approval_sha
                and source["compatibility_id"] == approval["compatibility_id"]
                and source["approved_certificate_public_relative_path"] ==
                    "numerical_compat/SAMBA_INFERENCE_LAYERNORM_COMPAT_APPROVED.json"
                and source["selected_checkpoint_sha256"] == record["fit"]["selected_checkpoint_sha256"]
                and source["selected_model_state_sha256"] == record["evaluation"]["selected_model_state_sha256"]
                and source["base_arm_lock_sha256"] == record["fit"]["lock_sha256"]
                and source["code_sha256"] == approval["code_sha256"]
                and source["module_names"] == approval["module_names"]
                and source["module_specs"] == approval["module_specs"]
                and source["base_arm_lock_sha256"] == approval["base_arm_lock_sha256"],
                "SAMBA_NUMERICAL_REVISION_CERTIFICATE_OR_SELECTED_IDENTITY_CHANGED")
        require(all(metadata.get("parameter_objects_preserved") is True
                    and metadata.get("state_dict_unchanged") is True
                    and metadata.get("rng_unchanged_at_installation") is True
                    and metadata.get("inference_only") is True and metadata.get("optimizer_updates") == 0
                    for metadata in (source, evaluated)), "SAMBA_INFERENCE_MODEL_OR_TRAINING_IDENTITY_CHANGED")
        modules = set(source["module_names"])
        require(len(modules) == len(source["module_names"]) and len(modules) > 0,
                "SAMBA_LAYER_NORM_MODULE_SCOPE_REQUIRED")
        for metadata, roles in ((source, {"source"}), (evaluated, {"source", "target"})):
            counters = metadata["fallback_counters"]
            require(set(counters) == roles, "SAMBA_LAYER_NORM_ROLE_COUNTER_SCOPE_CHANGED")
            for role in roles:
                counts = counters[role]
                require(set(counts["modules"]) == modules
                        and all(type(value) is int and value >= 0 for value in counts["modules"].values())
                        and type(counts["fallback_calls"]) is int
                        and counts["fallback_calls"] == sum(counts["modules"].values()),
                        "SAMBA_LAYER_NORM_FALLBACK_COUNTERS_INVALID")
            require(metadata["total_fallback_calls"] == sum(row["fallback_calls"] for row in counters.values()),
                    "SAMBA_LAYER_NORM_TOTAL_COUNTER_MISMATCH")
        require(source["fallback_counters"]["source"] == evaluated["fallback_counters"]["source"],
                "SAMBA_SOURCE_REPLAY_AND_FINAL_SOURCE_COUNTERS_DIFFER")
        restores = (replay.get("maximum_restored_all_prediction_encoded_difference", math.inf),
                    record["evaluation"].get("maximum_restored_all_prediction_encoded_difference", math.inf))
        require(all(math.isfinite(value) and value <= 1e-10 for value in restores),
                "SAMBA_SELECTED_SOURCE_RESTORE_NOT_IDENTICAL")
        restore = max(restores)
        maximum_source_restore = max(maximum_source_restore, restore)
        source_calls += source["fallback_counters"]["source"]["fallback_calls"]
        target_calls += evaluated["fallback_counters"]["target"]["fallback_calls"]
        units.append(name)
    require(set(units) == {unit_name("SambaMixer-VIQ", fold, seed) for fold in FOLDS for seed in SEEDS},
            "SAMBA_EXACT30_REVISED_SOURCE_AND_TARGET_RECEIPTS_REQUIRED")
    return {"Samba_original_FP32_target_failed_invocations": failed_calls,
        "Samba_inference_approved_certificate_sha256": approval_sha,
        "Samba_inference_compatibility_id": approval["compatibility_id"],
        "Samba_inference_revised_source_units": len(units), "Samba_inference_revised_target_units": len(units),
        "Samba_inference_source_fallback_calls": source_calls, "Samba_inference_target_fallback_calls": target_calls,
        "Samba_inference_maximum_restored_source_prediction_difference": maximum_source_restore,
        "Samba_inference_new_optimizer_updates": 0, "Samba_selected_checkpoint_reselection": False,
        "final_algorithm_source_replays_authenticated": len(baseline),
        "final_algorithm_target_evaluations_authenticated": len(baseline),
        "Samba_inference_layernorm_module_names": approval["module_names"],
        "Samba_inference_unit_receipt_scope": "all30 source and target receipts bound to one approval identity"}


def execution_cost_evidence(project, baseline):
    public = project / "results" / STAGE
    incident_path = public / "ENGINEERING_INCIDENT_SUMMARY.json"
    diagnostic_path = public / "numerical_compat" / "RUL_LAYERNORM_COMPAT_ACCEPTANCE.json"
    cost = classified_execution_cost(read_json(incident_path), read_json(diagnostic_path), baseline)
    cost["engineering_incident_summary_sha256"] = file_sha(incident_path)
    cost["RUL_numerical_diagnostic_acceptance_sha256"] = file_sha(diagnostic_path)
    samba_path = public / "numerical_compat" / "SAMBA_INFERENCE_LAYERNORM_COMPAT_APPROVED.json"
    approval = read_json(samba_path)
    authorization = approval["authorization"]
    authorization_path = (public / authorization["public_relative_path"]).resolve()
    require(authorization_path.is_relative_to(public.resolve())
            and file_sha(authorization_path) == authorization["sha256"], "SAMBA_USER_AUTHORIZATION_ARTIFACT_CHANGED")
    authorized = read_json(authorization_path)
    require(authorized.get("status") == "APPROVED_BY_USER" and bool(authorized.get("user_reply"))
            and authorized.get("training_jobs_added") == 0
            and authorized.get("weights_or_checkpoint_selection_changed") is False
            and authorized.get("loss_data_budget_unchanged") is True
            and authorized.get("original_target_evaluation_failed_calls") ==
                approval["original_target_forward_failed_invocations"], "SAMBA_USER_AUTHORIZATION_SCOPE_CHANGED")
    for key in ("prior_failure_evidence_sha256", "diagnostic_evidence_sha256"):
        values = approval.get(key)
        require(isinstance(values, list) and bool(values)
                and all(isinstance(value, str) and len(value) == 64
                        and all(character in "0123456789abcdef" for character in value) for value in values),
                "SAMBA_PRIOR_FAILURE_EVIDENCE_DIGEST_REQUIRED")
        cost["Samba_" + key] = values
    for relative, expected in approval["code_sha256"].items():
        path = (project / relative).resolve()
        require(path.is_relative_to(project.resolve()) and file_sha(path) == expected,
                "SAMBA_INFERENCE_IMPLEMENTATION_SOURCE_CHANGED")
    source_replays = {name: read_json(public / "source_replay_receipts" / (name + ".json"))
                      for name, record in baseline.items() if record["unit"]["arm"] == "SambaMixer-VIQ"}
    cost.update(classified_samba_inference_cost(approval, file_sha(samba_path), baseline, source_replays))
    cost["Samba_user_authorization_sha256"] = authorization["sha256"]
    return cost


def build(project, sr_manifest, output, array_bindings=None):
    baseline, gate = verify_baseline_gate(project)
    execution_cost = execution_cost_evidence(project, baseline)
    # This is the only path to target data. A missing source or target receipt
    # returns above, before reading reference manifests or resolving any arrays.
    reference = load_reference_records(project, sr_manifest)
    records = {**baseline, **reference}
    overrides = read_json(array_bindings) if array_bindings else {}
    if "units" in overrides:
        overrides = overrides["units"]
    reuse_path = project / ".cache" / STAGE / "REUSE_BINDINGS.json"
    reuse_bindings = read_json(reuse_path) if reuse_path.is_file() else {}
    cohort_signatures, per_cell, per_unit, replay = {}, [], [], []
    for name in sorted(records):
        record = records[name]
        unit = record["unit"]
        path = archive_path(project, record, overrides, reuse_bindings)
        wanted_sha = record["evaluation"]["outputs"]["target"]["archive_sha256"]
        require(file_sha(path) == wanted_sha, "CERTIFIED_TARGET_ARCHIVE_SHA_CHANGED_" + name)
        with np.load(path, allow_pickle=False) as values:
            fields = ("prediction", "queries", "target_encoded", "score_mask", "ids", "domains", "query_records", "scaler_sha256")
            archive = {key: values[key] for key in fields}
        cells, scores, signature = native_score(archive, unit["fold"])
        if unit["fold"] in cohort_signatures:
            require(signature == cohort_signatures[unit["fold"]], "CROSS_MODEL_LABEL_SUPPORT_OR_SCALER_MISMATCH_" + unit["fold"])
        cohort_signatures[unit["fold"]] = signature
        maximum_difference = 0.0
        certified = record["evaluation"]["outputs"]["target"]["scoring"]
        for window, block in scores.items():
            require(block["cells"] == certified[window]["cells"] and block["points"] == certified[window]["points"], "CERTIFIED_METRIC_SUPPORT_CHANGED")
            for metric in METRICS + ("point_MAPE",):
                actual, expected = block[metric], certified[window][metric]
                require((actual is None) == (expected is None), "CERTIFIED_METRIC_MISSINGNESS_CHANGED")
                if actual is not None:
                    difference = abs(actual - expected)
                    maximum_difference = max(maximum_difference, difference)
                    require(difference <= 1e-8 + 1e-10 * abs(expected), "CERTIFIED_NATIVE_METRIC_REPLAY_FAILED")
            per_unit.append({"model": unit["arm"], "domain": unit["fold"], "seed": unit["seed"], "window": window, **block})
        per_cell.extend({"model": unit["arm"], "seed": unit["seed"], **row} for row in cells)
        replay.append({"unit": name, "target_archive_sha256": wanted_sha,
                       "evaluation_receipt_sha256": record["evaluation_sha256"],
                       "maximum_native_metric_replay_difference": maximum_difference,
                       "target_cells": scores["full"]["cells"]})
    for model in MODELS:
        for seed in SEEDS:
            count = sum(r["window"] == "full" and r["model"] == model and r["seed"] == seed for r in per_cell)
            require(count == 576, "FROZEN_576_TARGET_COHORT_REQUIRED")
    averaged = average_seed_cells(per_cell)
    windows = aggregate_windows(averaged)
    for row in windows:
        if row["weighting"] == "point_pooled":
            raw = [r for r in per_cell if r["model"] == row["model"] and r["window"] == row["window"]]
            total = sum(r["points"] for r in raw)
            row["RMSE"] = float(np.sqrt(sum(r["RMSE"] ** 2 * r["points"] for r in raw) / total)) if total else None
    comparisons, domain_comparisons = paired_comparisons(averaged)
    near_far = near_far_comparisons(averaged)
    domain_seed_pairs = domain_seed_window_pairs(per_cell)
    overall = [dict(row) for row in windows if row["window"] == "full"]
    seed_summary = []
    for model in MODELS:
        for seed in SEEDS:
            rows = [r for r in per_unit if r["model"] == model and r["seed"] == seed and r["window"] == "full"]
            require(len(rows) == 10, "TEN_DOMAIN_SEED_AGGREGATION_REQUIRED")
            seed_summary.append({"model": model, "seed": seed,
                                 **{metric: float(np.mean([r[metric] for r in rows])) for metric in METRICS}})
    seed_comparisons = []
    seed_lookup = {(row["model"], row["seed"]): row for row in seed_summary}
    unit_lookup = {(row["model"], row["domain"], row["seed"]): row
                   for row in per_unit if row["window"] == "full"}
    for model in ARMS:
        for seed in SEEDS:
            for metric in METRICS:
                seed_comparisons.append({"baseline": model, "seed": seed, "metric": metric,
                    "domain_equal_gain": seed_lookup[(model, seed)][metric] - seed_lookup[("SR-111", seed)][metric],
                    "improved_domains": sum(unit_lookup[(model, d, seed)][metric] >
                        unit_lookup[("SR-111", d, seed)][metric] + TIE_TOLERANCE for d in FOLDS),
                    "supported_domains": 10})
    cost = {"new_training_completed": 170, "new_training_failed_or_missing_final_units": 0,
            "authenticated_reused_units": 40, "baseline_target_evaluations": 210, "SR111_reused_evaluations": 30,
            "new_successful_updates": sum(r["fit"]["successful_updates"] for r in baseline.values() if r["fit"]["status"] == "COMPLETE"),
            "historical_reuse_successful_updates": sum(r["fit"]["successful_updates"] for r in baseline.values() if r["fit"]["status"] == "AUTHENTICATED_REUSE"),
            "reused_source_candidates_independently_replayed": sum(r["evaluation"]["validation_snapshots_replayed"] for r in baseline.values() if r["fit"]["status"] == "AUTHENTICATED_REUSE"),
            "new_fit_recorded_recovery_events": sum(len(r["fit"].get("recovery_events", [])) for r in baseline.values() if r["fit"]["status"] == "COMPLETE")}
    cost["source_acceptance_debug_updates"] = gate["source_acceptance_debug_updates"]
    cost["source_acceptance_debug_updates_by_arm"] = gate["source_acceptance_debug_updates_by_arm"]
    cost.update(execution_cost)
    summary = {"status": "COMPLETE_REGISTERED_COMPARISON", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gate": gate, "cost": cost, "models": list(MODELS), "seeds": list(SEEDS),
        "folds": list(FOLDS), "overall": overall, "window_metrics": windows,
        "seed_summary": seed_summary, "seed_comparisons": seed_comparisons, "comparisons": comparisons,
        "aggregation": "mean fitted-seed risks per battery, then mean batteries per domain, then equal domains",
        "RMSE_definition": "domain_equal/battery_equal average individual battery RMSE; point_pooled is root of point-weighted seed-level MSE",
        "provided_record_coordinates": True, "certified_physical_cycles": False,
        "seed_selection_limitation": "31415/2024/1234 were historically selected after ten-seed results",
        "target_development_exposure": True, "upstream_static_capacity_phase_mask": True,
        "official_budgets_are_not_equal_compute": True, "RUL_primary_loss": "user_confirmed_MSE",
        "RUL_numerical_precision": "FP32 parameters/optimizer; user-approved FP64 recomputation of base.dec.0.grn.norm only when original output is nonfinite for finite inputs and parameters; cast back to FP32",
        "Samba_inference_numerical_precision": "FP32 parameters and selected checkpoint with user-approved same-formula guarded FP64 LayerNorm recomputation for inference only, followed by FP32 output",
        "final_evaluation_algorithm_identity": "all210 source and target receipts share the final evaluator identity. Samba-specific inference approval is bound in all30 Samba receipts",
        "new_hyperparameter_selection": False}
    protocol = {"windows": {key: list(value) for key, value in WINDOWS.items()},
        "overlapping_windows": ["far800 and far1000 overlap and are descriptive views"],
        "same_battery_near_far": "intersection of near and tail support within each domain; same cells used for both means",
        "improvement_fraction": "baseline risk minus SR111 risk >1e-12 after averaging the same battery's three seeds",
        "uncertainty": "three historically chosen seeds are descriptive; no independent-generalization or p-value claim",
        "native_decode": "FP32(0.8)+FP32(0.2)*FP32(encoded), then FP64 scoring accumulation",
        "final_gate": "210 certified baseline target receipts plus source seals before any target array load"}
    # Nothing is written with FINAL in its name until the entire independently
    # checked comparison has been calculated successfully.
    output.mkdir(parents=True, exist_ok=True)
    tables = {"OVERALL_METRICS.csv": overall, "DOMAIN_SEED_WINDOW_METRICS.csv": per_unit,
              "WINDOW_METRICS.csv": windows, "SEED_SUMMARY.csv": seed_summary,
              "SEED_PAIRED_COMPARISONS.csv": seed_comparisons,
              "SR111_PAIRED_COMPARISONS.csv": comparisons,
              "DOMAIN_PAIRED_COMPARISONS.csv": domain_comparisons, "SAME_CELL_NEAR_FAR.csv": near_far}
    tables["DOMAIN_SEED_WINDOW_PAIRED_COMPARISONS.csv"] = domain_seed_pairs
    for filename, rows in tables.items():
        write_csv(output / filename, rows)
    save_json(output / "COMPARISON_SUMMARY.json", summary)
    save_json(output / "STATISTICAL_PROTOCOL.json", protocol)
    save_json(output / "ARRAY_REPLAY_AUTHENTICATION.json", {"status": "PASS", "arrays": replay,
              "all_models_same_label_support_scaler": True, "per_battery_values_published": False})
    (output / "FINAL_REPORT_ZH.md").write_text(render_report(summary, domain_comparisons, near_far), encoding="utf-8")
    return summary


def render_report(summary, domains, near_far):
    main = [r for r in summary["overall"] if r["weighting"] == "domain_equal"]
    paired = [r for r in summary["comparisons"] if r["window"] == "full" and r["metric"] == "MAPE"]
    wins = sum(r["domain_equal_gain"] > TIE_TOLERANCE for r in paired)
    debug_by_arm = summary["cost"]["source_acceptance_debug_updates_by_arm"]
    debug_scope = "（七臂各1次）" if set(debug_by_arm) == set(ARMS) and all(
        value == 1 for value in debug_by_arm.values()) else "（逐臂数见成本JSON）"
    lines = ["# VIQ-only 10LODO强基线修复与统一评价最终报告", "",
        "**210个baseline评价与30个SR-111既有评价全部通过身份及数组复算检查。SR-111主指标优于七个修复基线中的"
        + str(wins) + "个。**", "", "## 实际执行与成本", "",
        "完成170个新增正式训练、40个认证复用和210个baseline target评价，另复用30个SR-111评价。新增成功更新总数为"
        + str(summary["cost"]["new_successful_updates"]) + "，复用模型的历史成功更新为"
        + str(summary["cost"]["historical_reuse_successful_updates"]) + "。170个新增登记单元最终均完成，执行中的失败调用与恢复计算分别保留。", "",
        "工程事件摘要记录" + str(summary["cost"]["recorded_nonfinite_loss_invocation_failures"])
        + "次真实非有限／NaN损失失败，以及" + str(summary["cost"]["recorded_duplicate_lock_entry_invocation_failures"])
        + "次重复启动导致的单元锁冲突。锁冲突均发生在fit与模型初始化之前，新增模型初始化和学习更新均为0。原学习进程继续运行，历史失败计数与incident保留，未通过清零计数隐藏故障。分类摘要的SHA和快照时刻随成本JSON保存。", "",
        "正式恢复记录包含" + str(summary["cost"]["formal_recovery_recorded_events"]) + "个恢复事件、"
        + str(summary["cost"]["formal_recovery_materialized_updates"]) + "次既有梯度意图的更新物化及"
        + str(summary["cost"]["formal_recovery_uncommitted_intents"]) + "个未提交意图。恢复记录中的新增逻辑更新为"
        + str(summary["cost"]["formal_recovery_new_logical_updates"])
        + "。物化是恢复已登记状态的物理计算，正式successful_updates按原逻辑账本计数，不能再叠加这些重放次数。", "",
        "40个复用单元独立重算的source候选合计" + str(summary["cost"]["reused_source_candidates_independently_replayed"])
        + "个，source验收调试更新记录为" + str(summary["cost"]["source_acceptance_debug_updates"])
        + "次" + debug_scope + "，正式结果与弃用调试权重分开。官方训练预算按模型固定，epoch、batch和优化器存在差异，同信息与同评价并未形成等算力比较。RUL-Mamba的主损失采用用户确认的masked MSE，原生SMAPE改动单独披露。", "",
        "RUL数值诊断另外执行" + str(summary["cost"]["RUL_numerical_diagnostic_backward_calls"])
        + "次backward，诊断新梯度的optimizer step和新增逻辑更新均为0，诊断梯度弃用。克隆验证物化了"
        + str(summary["cost"]["RUL_numerical_diagnostic_previously_committed_updates_materialized"])
        + "次历史已记录更新，这部分诊断重放独立于正式续训与七臂验收调试成本。", "",
        "RUL-Mamba在Tongji／seed31415的源训练曾出现两次相同非有限损失。克隆恢复至311次更新后，已定位到有限大幅值输入下的LayerNorm方差超出FP32范围。经用户授权，仅对base.dec.0.grn.norm原输出非有限且输入、参数有限的情况，以相同公式进行FP64计算并转回FP32。参数与优化器仍为FP32，普通有限路径保留原算子。原执行锁与失败快照保留，新增独立兼容证书记录例外。从原进度续训，初始化与优化预算沿用原定义。本轮采用上述局部精度例外。LayerNorm公式沿用官方定义。[PyTorch 2.9文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LayerNorm.html)", "",
        "SambaMixer-VIQ在SNL／seed1234的原FP32目标前向记录"
        + str(summary["cost"]["Samba_original_FP32_target_failed_invocations"])
        + "次非有限输出失败。有限VIQ输入与有限权重下的LayerNorm方差超出FP32范围后，经用户授权加入仅推理的同公式数值兼容。原LayerNorm输出非有限且输入与参数有限时，以FP64计算并转回FP32，普通有限路径继续使用原算子。原selected checkpoint与权重保持认证身份。该修订具有独立审批证书，新增optimizer更新为0。", "",
        "原209份成功目标数组及原source seal保留。全部210个source单元及210个target单元按最终评价算法身份重新计算，SambaMixer的30个source及30个target回执额外绑定同一推理数值审批。原source预测恢复的最大编码差异为"
        + f'{summary["cost"]["Samba_inference_maximum_restored_source_prediction_difference"]:.3g}'
        + "。SambaMixer在source的兼容回退调用合计"
        + str(summary["cost"]["Samba_inference_source_fallback_calls"]) + "次，target合计"
        + str(summary["cost"]["Samba_inference_target_fallback_calls"])
        + "次。失败调用与重算属于额外评价成本，正式训练更新沿原账本计数。原FP32失败与推理修订后的风险同时留痕。", "",
        "SambaMixer保留官方输出头的Sigmoid，输出范围为0到1。本轮冻结合法SOH支持包含大于1的值，这项表示边界应与VIQ轨迹任务适配一起披露。各方法的输入映射与输出适配均保留在代码和配置中。", "",
        "## 全轨迹主结果", "", "| 模型 | 十域等权MAPE % | native MAE | 平均电池RMSE |", "|---|---:|---:|---:|"]
    lines += ["| " + r["model"] + " | " + f'{r["MAPE"]:.6f} | {r["MAE"]:.6f} | {r["RMSE"]:.6f}' + " |" for r in main]
    lines += ["", "先平均同电池三个已拟合种子的风险，再平均域内电池，最后十域等权。全电池等权及point-pooled结果独立列于表中。平均电池RMSE与全评分点合并后开根号的RMSE分别报告。", "",
        "## SR-111的收益与反例", "", "| 对照 | 对照减SR-111 MAPE百分点 | 改善电池比例 | 改善域／10 | 改善种子／3 |", "|---|---:|---:|---:|---:|"]
    for r in paired:
        positive_domains = sum(x["baseline"] == r["baseline"] and x["window"] == "full" and x["metric"] == "MAPE" and x["gain"] > TIE_TOLERANCE for x in domains)
        positive_seeds = sum(x["baseline"] == r["baseline"] and x["metric"] == "MAPE"
                             and x["domain_equal_gain"] > TIE_TOLERANCE for x in summary["seed_comparisons"])
        lines.append("| " + r["baseline"] + " | " + f'{r["domain_equal_gain"]:+.6f} | {r["improved_fraction"]:.2%} | {positive_domains}/10 | {positive_seeds}/3 |')
    lines += [""]
    for baseline in ARMS:
        adverse = [x["domain"] for x in domains if x["baseline"] == baseline and x["window"] == "full"
                   and x["metric"] == "MAPE" and x["gain"] < -TIE_TOLERANCE]
        lines.append("相对" + baseline + "的全轨迹MAPE恶化域为" + ("、".join(adverse) if adverse else "零个") + "。")
    lines += ["", "所有逐域、逐种子及六窗口结果保留。near为记录101–200，mid为201–500，far800为501–800，far1000为501–1000，tail为1001–5000。far800与far1000存在重叠。缺少远端支持的电池没有被补零，窗口表同时报告电池、点数、可用域和缺失域。", "",
        "## 同电池近远端代价", "", "| 对照 | near与tail共同电池 | near MAE增益 | tail MAE增益 | 近优远劣 | 近劣远优 |", "|---|---:|---:|---:|---:|---:|"]
    for r in near_far:
        if r["domain"] == "ALL_BATTERIES" and r["metric"] == "MAE":
            def number(value):
                return "缺支持" if value is None else f"{value:+.6f}"
            lines.append("| " + r["baseline"] + " | " + str(r["paired_batteries"]) + " | " + number(r["near_gain_same_cells"])
                         + " | " + number(r["far_gain_same_cells"]) + " | " + str(r["near_improved_far_worsened"])
                         + " | " + str(r["near_worsened_far_improved"]) + " |")
    lines += ["", "近远端均值严格使用同一电池交集，全体行采用电池等权。逐域交集结果另存，未用两个不同支持队列的均值解释时距收益。", "",
        "## 历史无效结果与本轮修复", "",
        "旧补充实验的80个新增native单元受到双重SOH缩放影响，包含S-Mamba30、SambaMixer30、iTransformer10和CPMLP10。错误曾影响source选模、早停与target评分。旧S-Mamba与SambaMixer还替换了官方核心，相关旧排名继续暂停引用。本轮官方核心恢复与native单位修复从头执行，40个可复用单元依据独立source审计保留。", "",
        "## 优势、局限与结论边界", "",
        "优势是本轮各模型使用相同VIQ-only前缀、冻结576电池、原LODO划分、scaler、合法标签及评分支持，并在统一source门后评价target。聚合主表由认证数组独立复算，逐电池改善比例使用相同电池和种子配对。", "",
        "风险包括31415、2024、1234来自历史十种子结果后的择优选择，相关域也有历史研发曝光。三个种子的波动属于描述性结果，不能表述为独立盲测或覆盖训练搜索的置信保证。输入为前100条provided records，尚未认证为前100个物理循环。上游phase mask仍使用静态容量阈值，该既有风险保留披露。官方预算并不等算力，任务适配也限制对原论文原生任务的外推。", "",
        "身份与数组复算的一致性置信度高，其依据是完整回执链、SHA及逐窗口独立复算。对未知来源普遍泛化的置信度低，其依据是本轮没有独立于历史研发和种子选择的新来源确认。", "",
        "本轮可以讨论限定协议下的预测风险差异及跨域、近远端代价。真实电化学因果、未知来源保证和严格物理循环部署能力仍需其它证据。此次任务结束后不自动增加模型、种子或损失搜索。", "",
        "## 拓展思考", "", "若总体收益与部分来源或近端风险冲突，下一阶段应先界定适用条件，再建立独立确认方案。", "",
        "## 你可能想知道", "", "三种子的平均风险先在同电池上计算，重复种子没有被当成三倍独立电池。公开产物只有聚合表和身份摘要，逐电池数组与标识保留在私有工件中。", ""]
    return "\n".join(lines)


def self_test():
    # Entirely synthetic, with no workspace target artifacts opened.
    names = {"synthetic-unit-" + str(index) for index in range(210)}
    completion = {"status": "ALL210_EVALUATIONS_COMPLETE", "units": 210,
        "new_training_units": 170, "authenticated_reuse_units": 40,
        "source_replays": 210, "target_evaluations": 210,
        "training_jobs_launched": 0, "new_optimizer_updates": 0,
        "source_selection_seal_sha256": "synthetic-seal",
        "evaluation_receipt_sha256": {name: "synthetic-receipt" for name in names}}
    verify_completion_metadata(completion, "synthetic-seal", names)
    for key, value in (("status", "RUNNING"), ("target_evaluations", 209),
                       ("source_replays", 209), ("new_training_units", 169),
                       ("source_selection_seal_sha256", "changed-seal"),
                       ("evaluation_receipt_sha256", {})):
        changed = dict(completion)
        changed[key] = value
        try:
            verify_completion_metadata(changed, "synthetic-seal", names)
        except ValueError:
            pass
        else:
            raise AssertionError("SYNTHETIC_INCOMPLETE_FINALIZER_NOT_REJECTED_" + key)
    reuse_record = {"unit": {"name": "synthetic-reuse"}, "fit": {"status": "AUTHENTICATED_REUSE"}}
    binding = {"synthetic-reuse": {"source_archive_path": "synthetic-source.npz",
                                    "target_archive_path": "synthetic-target.npz"}}
    require(archive_path(Path("synthetic-project"), reuse_record, {}, binding) == Path("synthetic-target.npz"),
            "SYNTHETIC_REUSE_TARGET_BINDING_KEY_CHANGED")
    fake = []
    for model in MODELS:
        for seed in SEEDS:
            for domain, count, risk in (("A", 1, 1.), ("B", 3, 3.)):
                for index in range(count):
                    for window in WINDOWS:
                        fake.append({"model": model, "seed": seed, "domain": domain,
                            "id": "synthetic-" + domain + str(index), "window": window, "points": 2,
                            "MAPE": risk + (0 if model == "SR-111" else 1.), "MAE": risk, "RMSE": risk})
    averaged = average_seed_cells(fake)
    table = aggregate_windows(averaged)
    domain = next(r for r in table if r["model"] == "SR-111" and r["window"] == "full" and r["weighting"] == "domain_equal")
    battery = next(r for r in table if r["model"] == "SR-111" and r["window"] == "full" and r["weighting"] == "battery_equal")
    require(domain["MAPE"] == 2 and battery["MAPE"] == 2.5, "SYNTHETIC_WEIGHTING_FAILED")
    pairs, synthetic_domains = paired_comparisons(averaged)
    require(all(abs(r["domain_equal_gain"] - 1) < 1e-12 for r in pairs if r["metric"] == "MAPE"), "SYNTHETIC_PAIRING_FAILED")
    archive = {"queries": np.full((2, 128), .5), "prediction": np.full((2, 5000), .5),
        "target_encoded": np.zeros((2, 5000)), "score_mask": np.zeros((2, 5000), bool),
        "ids": np.array(["synthetic-a", "synthetic-b"]), "domains": np.array(["HUST", "HUST"]),
        "query_records": QUERY.copy(), "scaler_sha256": np.array("synthetic-scaler")}
    archive["score_mask"][0, [100, 101]] = True
    archive["score_mask"][1, [100, 1000]] = True
    _, native, _ = native_score(archive, "HUST")
    p = float(np.float32(.8) + np.float32(.2) * np.float32(.5))
    y = float(np.float32(.8))
    require(abs(native["full"]["MAPE"] - 100 * abs(p - y) / y) < 1e-12
            and native["near"]["cells"] == 2 and native["tail"]["cells"] == 1
            and native["far800"]["MAPE"] is None, "SYNTHETIC_NATIVE_UNIT_OR_WINDOW_SUPPORT_FAILED")
    conflicting = [dict(row) for row in averaged]
    for row in conflicting:
        if row["model"] == ARMS[0] and row["window"] == "tail":
            row["MAPE"] -= 2
    tradeoffs = near_far_comparisons(conflicting)
    matched = next(row for row in tradeoffs if row["baseline"] == ARMS[0]
                   and row["domain"] == "ALL_BATTERIES" and row["metric"] == "MAPE")
    require(matched["paired_batteries"] == matched["near_improved_far_worsened"] == 4,
            "SYNTHETIC_SAME_CELL_NEAR_FAR_FAILED")
    synthetic_incident = {"status": "SOURCE_ENGINEERING_FAILURES_CLASSIFIED",
        "unit_rows": [{"unit": "synthetic-rul", "lock_entry_failures_before_fit": 32,
                       "nonfinite_batch_loss_failures": 2}],
        "duplicate_lock_entry_invocation_failures": 32, "nonfinite_batch_loss_invocation_failures": 2,
        "new_logical_optimizer_updates_from_lock_entry_failures": 0, "counter_reset_performed": False,
        "classification_evidence": "synthetic process_lock precedes fit/model construction", "unix": 1}
    synthetic_diagnostic = {"status": "PASS", "new_logical_optimizer_updates": 0,
        "optimizer_steps_on_new_gradients": 0, "diagnostic_gradients_discarded": True,
        "model_state_unchanged": True, "optimizer_state_unchanged": True,
        "protected_formal_files_unchanged": True, "diagnostic_backward_calls": 1,
        "physical_previously_committed_updates_replayed": 3}
    recovery = {"materialized_updates": 5, "uncommitted_intents": 2, "new_logical_updates": 0,
                "new_model_forwards": 0, "new_label_presentations": 0}
    synthetic_baseline = {"synthetic-rul": {"fit": {"status": "COMPLETE", "successful_updates": 17,
                                                   "recovery_events": [recovery]}}}
    execution_cost = classified_execution_cost(synthetic_incident, synthetic_diagnostic, synthetic_baseline)
    require(execution_cost["recorded_nonfinite_loss_invocation_failures"] == 2
            and execution_cost["recorded_duplicate_lock_entry_invocation_failures"] == 32
            and execution_cost["lock_entry_failures_new_logical_optimizer_updates"] == 0
            and execution_cost["formal_recovery_materialized_updates"] == 5
            and execution_cost["formal_recovery_new_logical_updates"] == 0
            and execution_cost["RUL_numerical_diagnostic_previously_committed_updates_materialized"] == 3
            and synthetic_baseline["synthetic-rul"]["fit"]["successful_updates"] == 17,
            "SYNTHETIC_PHYSICAL_REPLAY_INCORRECTLY_COUNTED_AS_NEW_LEARNING")
    changed = dict(synthetic_incident, duplicate_lock_entry_invocation_failures=31)
    try:
        classified_execution_cost(changed, synthetic_diagnostic, synthetic_baseline)
    except ValueError:
        pass
    else:
        raise AssertionError("SYNTHETIC_FAILURE_CLASSIFICATION_TOTAL_NOT_CHECKED")
    module_names = ["backbone.layers." + str(index) + "." + kind + ".norm"
                    for index in range(8) for kind in ("token_mixer", "channel_mixer")] + ["backbone.norm_f"]
    approval = {"status": "APPROVED", "arm": "SambaMixer-VIQ", "user_authorized": True,
        "scope": "inference_only_all_registered_LayerNorm", "training_unchanged": True,
        "selected_checkpoints_unchanged": True, "no_new_parameters": True, "optimizer_updates": 0,
        "ordinary_forward": "original_nn_LayerNorm_unchanged",
        "fallback_trigger": "native_output_nonfinite_and_input_parameters_finite",
        "exception_compute_dtype": "FP64", "parameter_dtype": "FP32", "output_dtype": "FP32",
        "original_target_forward_failed_invocations": 2, "compatibility_id": "synthetic_samba_inference",
        "base_arm_lock_sha256": "1" * 64, "code_sha256": {"synthetic_operator.py": "2" * 64},
        "module_names": module_names, "module_specs": {name: {"normalized_shape": [256], "eps": 1e-5}
                                                        for name in module_names}}
    samba_records, samba_replays = {}, {}
    for fold in FOLDS:
        for seed in SEEDS:
            unit = unit_metadata("SambaMixer-VIQ", fold, seed)
            source_counts = {"modules": dict.fromkeys(module_names, 0), "fallback_calls": 0}
            target_counts = {"modules": dict.fromkeys(module_names, 0), "fallback_calls": 0}
            if fold == "SNL" and seed == 1234:
                target_counts["modules"][module_names[12]] = 1
                target_counts["fallback_calls"] = 1
            identity = {"compatibility_id": approval["compatibility_id"], "approved_certificate_sha256": "3" * 64,
                "approved_certificate_public_relative_path": "numerical_compat/SAMBA_INFERENCE_LAYERNORM_COMPAT_APPROVED.json",
                "selected_checkpoint_sha256": "4" * 64, "selected_model_state_sha256": "5" * 64,
                "base_arm_lock_sha256": approval["base_arm_lock_sha256"], "code_sha256": approval["code_sha256"],
                "module_names": module_names, "module_specs": approval["module_specs"],
                "parameter_objects_preserved": True, "state_dict_unchanged": True,
                "rng_unchanged_at_installation": True, "inference_only": True, "optimizer_updates": 0}
            source_metadata = dict(identity, fallback_counters={"source": source_counts}, total_fallback_calls=0)
            target_metadata = dict(identity, fallback_counters={"source": source_counts, "target": target_counts},
                                   total_fallback_calls=target_counts["fallback_calls"])
            samba_replays[unit["name"]] = {"maximum_restored_all_prediction_encoded_difference": 0.0,
                "metadata": {"samba_inference_numerical_compat": source_metadata}}
            samba_records[unit["name"]] = {"unit": unit,
                "fit": {"lock_sha256": "1" * 64, "selected_checkpoint_sha256": "4" * 64},
                "evaluation": {"selected_model_state_sha256": "5" * 64,
                    "maximum_restored_all_prediction_encoded_difference": 0.0,
                    "metadata": {"samba_inference_numerical_compat": target_metadata}}}
    samba_cost = classified_samba_inference_cost(approval, "3" * 64, samba_records, samba_replays)
    require(samba_cost["Samba_original_FP32_target_failed_invocations"] == 2
            and samba_cost["Samba_inference_revised_source_units"] == 30
            and samba_cost["Samba_inference_source_fallback_calls"] == 0
            and samba_cost["Samba_inference_target_fallback_calls"] == 1
            and samba_cost["Samba_inference_new_optimizer_updates"] == 0,
            "SYNTHETIC_SAMBA_INFERENCE_COST_OR_FAILURE_COUNT_CHANGED")
    altered_replays = json.loads(json.dumps(samba_replays))
    altered_replays[next(iter(altered_replays))]["metadata"]["samba_inference_numerical_compat"][
        "approved_certificate_sha256"] = "6" * 64
    try:
        classified_samba_inference_cost(approval, "3" * 64, samba_records, altered_replays)
    except ValueError:
        pass
    else:
        raise AssertionError("SYNTHETIC_OLD_SAMBA_RECEIPT_IDENTITY_ACCEPTED")
    fake_summary = {"overall": [row for row in table if row["window"] == "full"], "comparisons": pairs,
        "seed_comparisons": [{"baseline": model, "seed": seed, "metric": "MAPE", "domain_equal_gain": 1.}
                             for model in ARMS for seed in SEEDS],
        "cost": {"new_successful_updates": 17, "historical_reuse_successful_updates": 4,
                 "reused_source_candidates_independently_replayed": 1783, "source_acceptance_debug_updates": 7,
                 "source_acceptance_debug_updates_by_arm": {arm: 1 for arm in ARMS}, **execution_cost, **samba_cost}}
    report_text = render_report(fake_summary, synthetic_domains, tradeoffs)
    require("历史十种子" in report_text and "静态容量阈值" in report_text
            and "provided records" in report_text and "80个新增native" in report_text,
            "SYNTHETIC_REPORT_LIMITATIONS_MISSING")
    require("2次真实非有限／NaN损失失败" in report_text and "32次重复启动" in report_text
            and "七臂各1次" in report_text and "另外执行1次backward" in report_text
            and "物化了3次历史已记录更新" in report_text,
            "SYNTHETIC_FAILURE_AND_DEBUG_REPORT_DISCLOSURE_MISSING")
    require("2次非有限输出失败" in report_text and "仅推理的同公式数值兼容" in report_text
            and "原209份成功目标数组及原source seal保留" in report_text
            and "全部210个source单元及210个target单元" in report_text,
            "SYNTHETIC_SAMBA_REVISION_FAILURE_AND_RECOMPUTE_DISCLOSURE_MISSING")
    impossible = Path("__synthetic_missing_project_for_gate__")
    original = np.load
    def forbidden(*args, **kwargs):
        raise AssertionError("TARGET_ARRAY_OPENED_BEFORE_COMPLETE_GATE")
    np.load = forbidden
    try:
        try:
            build(impossible, impossible / "missing_sr_manifest", impossible / "no_final_output")
        except ValueError as error:
            require(str(error).startswith("FINAL_GATE_INCOMPLETE_"), "SYNTHETIC_GATE_FAILED")
        else:
            raise AssertionError("MISSING_TARGET_GATE_DID_NOT_REJECT")
    finally:
        np.load = original
    return {"status": "PASS", "real_target_arrays_opened": 0,
            "synthetic_checks": ["finalizer_completion_counts_seal_and_exact210_receipts",
                                 "incomplete_finalizer_metadata_rejected", "reuse_target_archive_binding_key",
                                 "seed_before_domain_weighting", "battery_weighting", "paired_improvement",
                                 "frozen_FP32_native_decode", "six_window_support_and_missingness",
                                 "same_cell_near_far_tradeoff", "Chinese_report_required_disclosures",
                                 "NaN_failures_vs_zero_learning_lock_conflicts",
                                 "formal_and_diagnostic_physical_replays_not_added_to_logical_updates",
                                 "seven_discarded_debug_updates_and_one_zero_step_backward",
                                 "Samba_two_original_FP32_failures_and_inference_only_revision",
                                 "Samba_all30_source_target_approval_and_fallback_counter_binding",
                                 "Samba_old_receipt_identity_rejected_and_no_new_learning",
                                 "incomplete_210_gate_precedes_np_load_and_FINAL"]}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("make-sr-manifest")
    manifest.add_argument("--project", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    final = commands.add_parser("build")
    final.add_argument("--project", type=Path, required=True)
    final.add_argument("--sr-manifest", type=Path, required=True)
    final.add_argument("--array-bindings", type=Path)
    final.add_argument("--output", type=Path, required=True)
    commands.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        result = self_test()
    elif args.command == "make-sr-manifest":
        result = make_sr_manifest(args.project.resolve(), args.output)
        result = {"status": result["status"], "references": len(result["entries"]), "target_npz_opened": 0}
    else:
        result = build(args.project.resolve(), args.sr_manifest, args.output, args.array_bindings)
        result = {"status": result["status"], "gate": result["gate"]}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
