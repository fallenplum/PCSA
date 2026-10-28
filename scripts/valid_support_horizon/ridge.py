"""Preserved bridge Ridge fits with V1.1/source-native-MAE selection.

The first two contexts reuse all nine authenticated coefficients. Only the last
two contexts call the original fit routine, with their changed query support.
This module never opens inner targets or performs inner model selection.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path
import pickle
import shutil
import time

import numpy as np

from scripts.causal_delta_bridge import ridge as original
from . import common as c, metrics


ALPHA_GRID = original.ALPHA_GRID
SELECTION = "source_validation_full_native_MAE_battery_then_equal_domain_strict"
PREFIX_FIELDS = ("RAW", "S", "soh_mask", "point_mask", "anchor", "ids", "domains")


def _data():
    return importlib.import_module("scripts.valid_support_horizon.data")


def _lock(task, lock=None):
    c.require(task in c.TASKS, "UNREGISTERED_RIDGE_CONTEXT")
    actual = c.read(c.LOCK)
    c.require(lock is None or actual == lock, "RIDGE_EXECUTION_LOCK_CHANGED")
    return c.sha(c.LOCK)


def _directory(task):
    return c.PRIVATE / "ridges" / task


def _public_path(task, variant):
    return c.PUBLIC / "ridges" / (task + "__" + variant + ".json")


def _load_fit(path, digest):
    # Decode only locally produced, receipt-authenticated model bytes.
    c.require(path.is_file() and c.sha(path) == digest, "RIDGE_FIT_BYTES_CHANGED_BEFORE_DECODE")
    with path.open("rb") as stream:
        fitted = pickle.load(stream)
    c.require(fitted.get("schema") == original.FIT_SCHEMA and
              np.array_equal(fitted["alpha_grid"], np.asarray(ALPHA_GRID)),
              "RIDGE_ALL_NINE_ALPHA_FIT_REQUIRED")
    return fitted


def _save_fit(path, fitted):
    c.require(not path.exists(), "RIDGE_FIT_OVERWRITE_FORBIDDEN")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(fitted, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def _score(queries, pack, support):
    dense = metrics.dense_from_queries(queries)
    summary, _ = metrics.score(dense, pack["target_encoded"], pack["target_mask"],
        pack["ids"], pack["domains"], source_support=support,
        provenance=pack.get("provenance"), offset_group=pack.get("origin_offset_group"))
    return dense, summary


def select_alpha(fitted, features, validation, support):
    """Select by one strictly smaller full native MAE; ties retain grid order."""
    best, selected, candidates, retained = math.inf, None, [], None
    for alpha in ALPHA_GRID:
        queries = original.predict_queries(fitted, features, alpha)
        dense, summary = _score(queries, validation, support)
        value = summary["full"]["mae"]
        c.require(value is not None and math.isfinite(value), "FINITE_SOURCE_NATIVE_MAE_REQUIRED")
        improved = value < best
        candidates.append({"alpha": alpha, "source_validation": summary,
                           "strict_improvement": improved})
        if improved:
            best, selected, retained = value, alpha, (queries, dense, summary)
    c.require(selected is not None, "NO_RIDGE_ALPHA_SELECTED")
    return selected, candidates, retained


def _old_source(task, variant):
    directory = c.OLD_PRIVATE / "ridges" / task
    receipt_path = directory / variant / "receipt.json"
    complete = c.read(directory / "SOURCE_COMPLETE.json")
    c.require(complete.get("status") == "COMPLETE_ALL_THREE_SOURCE_RIDGES" and
              complete.get("task") == task and
              complete["source_receipt_sha256"][variant] == c.sha(receipt_path),
              "ORIGINAL_RIDGE_SOURCE_COMPLETION_CHANGED")
    receipt = c.read(receipt_path)
    c.require(receipt.get("status") == "COMPLETE" and receipt.get("phase") == "source" and
              receipt.get("task") == task and receipt.get("variant") == variant and
              receipt.get("alpha_candidates") == len(ALPHA_GRID), "ORIGINAL_RIDGE_SOURCE_IDENTITY_CHANGED")
    public = c.OLD_ROOT / "results/causal_delta_bridge_20261028/ridges" / (task + "__" + variant + ".json")
    c.require(c.read(public) == receipt, "ORIGINAL_PUBLIC_PRIVATE_RIDGE_RECEIPT_DIFFER")
    fit_path = directory / variant / "fit.pkl"
    c.require(c.sha(fit_path) == receipt["private_artifact_sha256"]["fit.pkl"],
              "ORIGINAL_ALL_ALPHA_FIT_BYTES_CHANGED")
    scaler_path = directory / "scaler.json"
    c.require(c.sha(scaler_path) == receipt["shared_scaler_file_sha256"], "ORIGINAL_SHARED_SCALER_CHANGED")
    manifest = c.read(c.OLD_PRIVATE / "tasks" / task / "manifest.json")
    c.require(c.canonical_sha(manifest) == receipt["data_manifest_sha256"], "ORIGINAL_RIDGE_TRAINING_MANIFEST_CHANGED")
    return receipt, fit_path, scaler_path, manifest


def _checked_complete(task, variant, lock_sha):
    directory = _directory(task) / variant
    receipt = c.read(directory / "receipt.json")
    c.require(receipt.get("status") == "COMPLETE" and receipt.get("task") == task and
              receipt.get("variant") == variant and receipt.get("lock_sha256") == lock_sha and
              receipt.get("selection") == SELECTION and receipt.get("inner_evaluations") == 0,
              "COMPLETED_V_RIDGE_SOURCE_IDENTITY_CHANGED")
    for name, digest in receipt["private_artifact_sha256"].items():
        c.require(Path(name).name == name and c.sha(directory / name) == digest,
                  "COMPLETED_V_RIDGE_SOURCE_ARTIFACT_CHANGED")
    c.require(c.sha(_directory(task) / "scaler.json") == receipt["shared_scaler_file_sha256"],
              "COMPLETED_V_RIDGE_SHARED_SCALER_CHANGED")
    public = _public_path(task, variant)
    if public.exists():
        c.require(c.read(public) == receipt, "PUBLIC_V_RIDGE_RECEIPT_CHANGED")
    else:
        c.public_guard(receipt)
        c.write(public, receipt, exclusive=True)
    return receipt


def _prepare_fit(task, variant, features, train, scaler, old_fit_path, old_receipt, fit_path):
    """A completed local fit is resumable without another factorization."""
    action = "RESELECT_EXISTING_NINE_ALPHAS" if task in c.TASKS[:2] else "REFIT_NINE_ALPHAS_ON_V"
    fit_receipt_path = fit_path.with_name("fit_receipt.json")
    if fit_receipt_path.exists():
        record = c.read(fit_receipt_path)
        c.require(record["action"] == action and record["variant"] == variant and
                  record["training_query_support_sha256"] == c.array_sha({"mask": train["target_mask"][:, c.query_indices()]}) and
                  record["original_fit_sha256"] == old_receipt["private_artifact_sha256"]["fit.pkl"] and
                  record["shared_scaler_sha256"] == original.scaler_hash(scaler),
                  "RESUMED_RIDGE_FIT_SUPPORT_OR_ACTION_CHANGED")
        return _load_fit(fit_path, record["fit_sha256"]), record
    c.require(not fit_path.exists(), "UNRECEIPTED_RIDGE_FIT_REQUIRES_IDENTITY_REPAIR")
    started = time.monotonic()
    if action == "RESELECT_EXISTING_NINE_ALPHAS":
        shutil.copyfile(old_fit_path, fit_path)
        fitted = _load_fit(fit_path, old_receipt["private_artifact_sha256"]["fit.pkl"])
        invocations, factorizations = 0, 0
    else:
        fitted = original.fit_alpha_grid(features, train["target_encoded"], train["target_mask"],
                                          variant=variant, scaler=scaler)
        _save_fit(fit_path, fitted)
        invocations, factorizations = 1, int(fitted["factorizations"])
    c.require(fitted["variant"] == variant and fitted["shared_scaler_sha256"] == original.scaler_hash(scaler) and
              np.array_equal(fitted["source_support"], train["target_mask"][:, c.query_indices()].sum(axis=0)),
              "PRESERVED_OR_REFITTED_RIDGE_IDENTITY_CHANGED")
    record = {"action": action, "variant": variant, "fit_sha256": c.sha(fit_path),
        "shared_scaler_sha256": original.scaler_hash(scaler), "ridge_fit_invocations": invocations,
        "factorizations": factorizations, "alpha_coefficient_sets": len(ALPHA_GRID),
        "training_query_support_sha256": c.array_sha({"mask": train["target_mask"][:, c.query_indices()]}),
        "original_fit_sha256": old_receipt["private_artifact_sha256"]["fit.pkl"],
        "seconds": time.monotonic() - started}
    c.write(fit_receipt_path, record, exclusive=True)
    return fitted, record


def run_source(task, lock):
    """Complete the three predeclared source-only Ridge groups for one context."""
    lock_sha = _lock(task, lock)
    directory = _directory(task)
    directory.mkdir(parents=True, exist_ok=True)
    if all((directory / variant / "receipt.json").is_file() for variant in c.RIDGES):
        receipts = [_checked_complete(task, variant, lock_sha) for variant in c.RIDGES]
        manifest = _data().load_manifest(task)
        c.require(all(item["data_manifest_sha256"] == c.canonical_sha(manifest) for item in receipts),
                  "COMPLETED_RIDGE_DATA_MANIFEST_CHANGED")
        for role in ("train", "val"):
            c.authenticated(c.OLD_PRIVATE, manifest["files"][role])
        hashes = {variant: c.sha(directory / variant / "receipt.json") for variant in c.RIDGES}
        complete_path = directory / "SOURCE_COMPLETE.json"
        if complete_path.exists():
            saved = c.read(complete_path)
            c.require(saved.get("lock_sha256") == lock_sha and saved.get("source_receipt_sha256") == hashes,
                      "COMPLETED_RIDGE_TASK_RECEIPT_CHANGED")
        else:
            c.write(complete_path, {"status": "COMPLETE_ALL_THREE_SOURCE_RIDGES", "task": task,
                "lock_sha256": lock_sha, "source_receipt_sha256": hashes,
                "completion_recovered_from_verified_receipts": True,
                "neural_fits": 0, "inner_evaluations": 0, "outer_evaluations": 0})
        return receipts
    started = time.monotonic()
    data = _data()
    train, validation = data.load_pack(task, "train"), data.load_pack(task, "val")
    manifest = data.load_manifest(task)
    support = c.source_domain_counts(manifest)
    c.require(support.shape == (128,), "RIDGE_SOURCE_DOMAIN_SUPPORT_SHAPE_CHANGED")
    forbidden = set(task.replace("outer_", "", 1).split("__inner_"))
    c.require(not forbidden.intersection(set(train["domains"]) | set(validation["domains"])) and
              not set(train["ids"]) & set(validation["ids"]), "RIDGE_SOURCE_ROLE_LEAKAGE")
    feature_started = time.monotonic()
    train_features, val_features = original.extract_features(train), original.extract_features(validation)
    shared_feature_seconds = time.monotonic() - feature_started
    receipts = []
    for variant in c.RIDGES:
        _lock(task, lock)
        variant_directory = directory / variant
        if (variant_directory / "receipt.json").is_file():
            receipts.append(_checked_complete(task, variant, lock_sha))
            continue
        variant_started = time.monotonic()
        variant_directory.mkdir(parents=True, exist_ok=True)
        old_receipt, old_fit_path, old_scaler_path, old_manifest = _old_source(task, variant)
        # Preparation retains these authenticated source files and changes only
        # the target support returned by its loader.
        for role in ("train", "val"):
            c.require(manifest["files"][role] == old_manifest["files"][role], "RIDGE_ORIGINAL_SOURCE_PACK_REFERENCE_CHANGED")
        old_train_path = c.authenticated(c.OLD_PRIVATE, old_manifest["files"]["train"])
        with np.load(old_train_path, allow_pickle=False) as archive:
            old_mask = archive["target_mask"]
        new_mask = train["target_mask"]
        c.require(old_mask.shape == new_mask.shape and not np.any(new_mask & ~old_mask), "RIDGE_V_SUPPORT_MUST_BE_SUBSET")
        removed_queries = int(np.sum(old_mask[:, c.query_indices()] & ~new_mask[:, c.query_indices()]))
        expected_removed = 0 if task in c.TASKS[:2] else 253
        c.require(removed_queries == expected_removed, "RIDGE_PREDECLARED_QUERY_SUPPORT_CHANGE_MISMATCH")
        scaler_path = directory / "scaler.json"
        if scaler_path.exists():
            c.require(c.sha(scaler_path) == c.sha(old_scaler_path), "RIDGE_SHARED_SCALER_REUSE_CHANGED")
        else:
            shutil.copyfile(old_scaler_path, scaler_path)
        scaler = original.deserialize_scaler(c.read(scaler_path))
        c.require(original.scaler_hash(scaler) == old_receipt["shared_scaler_sha256"], "RIDGE_ORIGINAL_SCALER_IDENTITY_CHANGED")
        fit_path = variant_directory / "fit.pkl"
        fitted, fit_record = _prepare_fit(task, variant, train_features, train, scaler,
                                          old_fit_path, old_receipt, fit_path)
        alpha, candidates, (queries, dense, summary) = select_alpha(fitted, val_features, validation, support)
        selection = {"selection": SELECTION, "selected_alpha": alpha, "tie_rule": "earlier_fixed_grid_alpha",
                     "candidates": candidates, "inner_evaluations": 0, "outer_evaluations": 0}
        c.write(variant_directory / "alpha_selection.json", selection)
        c.save_npz(variant_directory / "source_val.npz", queries=queries, prediction=dense,
            target_encoded=validation["target_encoded"], target_mask=validation["target_mask"],
            provenance=validation["provenance"],
            ids=validation["ids"], domains=validation["domains"], anchor=validation["anchor"],
            query_cycles=c.query_cycles(), query_indices=c.query_indices())
        restored = _load_fit(fit_path, fit_record["fit_sha256"])
        replay = original.predict_queries(restored, val_features, alpha)
        c.require(np.array_equal(replay, queries) and np.array_equal(metrics.dense_from_queries(replay), dense),
                  "RIDGE_SAVED_FIT_QUERY_OR_DENSE_REPLAY_CHANGED")
        c.write(variant_directory / "replay.json", {"status": "PASS", "maximum_query_difference": 0.,
                "maximum_dense_difference": 0., "selected_alpha": alpha})
        names = ("fit.pkl", "fit_receipt.json", "alpha_selection.json", "source_val.npz", "replay.json")
        receipt = {"status": "COMPLETE", "phase": "source", "kind": "RIDGE", "task": task,
            "variant": variant, "lock_sha256": lock_sha, "selection": SELECTION, "selected_alpha": alpha,
            "source_validation": summary, "data_manifest_sha256": c.canonical_sha(manifest),
            "shared_scaler_sha256": original.scaler_hash(scaler), "shared_scaler_file_sha256": c.sha(scaler_path),
            "action": fit_record["action"], "ridge_fit_invocations": fit_record["ridge_fit_invocations"],
            "factorizations": fit_record["factorizations"], "alpha_candidates": len(ALPHA_GRID),
            "feature_dimension": int(fitted["source_feature_dimension"]),
            "source_zero_query_count": int(fitted["source_zero_query_count"]),
            "training_query_points_removed": removed_queries,
            "original_fit_sha256": old_receipt["private_artifact_sha256"]["fit.pkl"],
            "original_source_receipt_sha256": c.sha(old_fit_path.with_name("receipt.json")),
            "private_artifact_sha256": {name: c.sha(variant_directory / name) for name in names},
            "source_selection_finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds": time.monotonic() - variant_started,
            "context_shared_feature_seconds": shared_feature_seconds, "neural_fits": 0, "optimizer_updates": 0,
            "inner_evaluations": 0, "outer_evaluations": 0}
        c.public_guard(receipt)
        c.write(variant_directory / "receipt.json", receipt, exclusive=True)
        c.write(_public_path(task, variant), receipt, exclusive=True)
        receipts.append(receipt)
    _lock(task, lock)
    c.write(directory / "SOURCE_COMPLETE.json", {"status": "COMPLETE_ALL_THREE_SOURCE_RIDGES", "task": task,
        "lock_sha256": lock_sha, "source_receipt_sha256": {variant: c.sha(directory / variant / "receipt.json")
        for variant in c.RIDGES}, "context_total_seconds": time.monotonic() - started,
        "context_shared_feature_seconds": shared_feature_seconds,
        "neural_fits": 0, "inner_evaluations": 0, "outer_evaluations": 0})
    return receipts


def predict_inner(task, prefix_pack, source_barrier):
    """Return S/A/D queries after the universal barrier; never load targets."""
    lock_sha = _lock(task)
    barrier = Path(source_barrier).resolve()
    c.require(barrier == (c.PUBLIC / "SOURCE_SELECTION_COMPLETE.json").resolve(), "EXACT_UNIVERSAL_SOURCE_BARRIER_REQUIRED")
    saved = c.read(barrier)
    c.require(saved.get("status") == "COMPLETE" and saved.get("source_selection_complete") is True and
              saved.get("lock_sha256") == lock_sha and saved.get("neural_fits") == 24 and
              saved.get("ridge_reselected_groups") == 6 and saved.get("ridge_refit_groups") == 6 and
              saved.get("control_contexts") == 4,
              "VALID_UNIVERSAL_SOURCE_BARRIER_REQUIRED")
    c.require(not {"target_encoded", "target_mask", "provenance"}.intersection(prefix_pack),
              "INNER_RIDGE_ACCEPTS_PREFIX_ONLY")
    features = original.extract_features(prefix_pack)
    output = {}
    for variant in c.RIDGES:
        receipt = _checked_complete(task, variant, lock_sha)
        fitted = _load_fit(_directory(task) / variant / "fit.pkl", receipt["private_artifact_sha256"]["fit.pkl"])
        output[variant] = original.predict_queries(fitted, features, receipt["selected_alpha"])
    return output
