"""Source alpha selection and separately authorized retained-Ridge inner scoring.

No neural forward/optimizer or new representation is introduced. A source task
selects all three prescribed Ridge variants once; an incomplete or failed task
requires explicit review rather than an automatic score-driven refit. Complete
artifacts can be verified and reused after a publication interruption.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path
import pickle
import time
import traceback

import numpy as np

from . import common as c, metrics, ridge
from .train import save_evaluation


PREFIX_FIELDS = ("RAW", "S", "soh_mask", "point_mask", "anchor", "ids", "domains")
TARGET_FIELDS = ("target_encoded", "target_mask", "provenance", "ids", "domains", "origin_offset_group")


def _data():
    return importlib.import_module("scripts.causal_delta_bridge.data")


def _checked_lock(task, lock):
    c.require(task in c.TASKS and isinstance(lock, dict) and
        any(unit.get("task") == task for unit in lock.get("units", [])), "RIDGE_TASK_NOT_IN_LOCK")
    c.require(c.read(c.LOCK) == lock, "RIDGE_EXECUTION_LOCK_CONTENT_CHANGED")
    return c.sha(c.LOCK)


def _directory(task):
    c.require(task in c.TASKS, "UNKNOWN_RIDGE_TASK")
    return c.PRIVATE / "ridges" / task


def _variant_directory(task, variant):
    c.require(variant in c.RIDGES, "UNKNOWN_RIDGE_VARIANT")
    return _directory(task) / variant


def _public_path(task, variant):
    return c.PUBLIC / "ridges" / (task + "__" + variant + ".json")


def _artifact_hashes(directory, names):
    return {name: c.sha(directory / name) for name in names}


def _same_arrays(left, right):
    a, b = np.asarray(left), np.asarray(right)
    return a.dtype == b.dtype and a.shape == b.shape and (
        np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(a, b))


def _pack_fingerprint(pack):
    names = [name for name in (*PREFIX_FIELDS, *TARGET_FIELDS) if name in pack]
    return c.array_sha({name: pack[name] for name in dict.fromkeys(names)})


def _save_pickle(path, value):
    c.require(not path.exists(), "EXISTING_RIDGE_FIT_MAY_NOT_BE_OVERWRITTEN")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def _load_own_fit(path, expected_sha):
    # This is a locally generated own pickle; authenticate its bytes BEFORE
    # decoding. Arbitrary dataset pickles or user paths are never loaded here.
    c.require(path.is_file() and c.sha(path) == expected_sha, "RIDGE_PICKLE_BYTES_CHANGED")
    with path.open("rb") as stream:
        return pickle.load(stream)


def _score(queries, pack, support):
    prediction = metrics.dense_from_queries(queries)
    summary, _ = metrics.score(prediction, pack["target_encoded"], pack["target_mask"],
        pack["ids"], pack["domains"], source_support=support,
        provenance=pack.get("provenance"), offset_group=pack.get("origin_offset_group"))
    return prediction, summary


def _verify_archive(path, queries, prediction, pack):
    expected = dict(queries=queries, prediction=prediction, target_encoded=pack["target_encoded"],
        target_mask=pack["target_mask"], provenance=pack["provenance"], ids=pack["ids"], domains=pack["domains"],
        anchor=pack["anchor"], query_cycles=c.query_cycles(), query_indices=c.query_indices())
    with np.load(path, allow_pickle=False) as archive:
        c.require(set(archive.files) == set(expected), "RIDGE_PREDICTION_EXPORT_SCHEMA_CHANGED")
        for name, value in expected.items():
            c.require(_same_arrays(archive[name], value), "RIDGE_SAVED_PREDICTION_REPLAY_CHANGED:" + name)


def _checked_source_receipt(task, variant, lock_sha):
    directory = _variant_directory(task, variant)
    receipt = c.read(directory / "receipt.json")
    c.require(receipt.get("status") == "COMPLETE" and receipt.get("phase") == "source" and
        receipt.get("task") == task and receipt.get("variant") == variant and
        receipt.get("lock_sha256") == lock_sha and receipt.get("selected_alpha") in ridge.ALPHA_GRID,
        "COMPLETED_RIDGE_SOURCE_IDENTITY_CHANGED")
    c.require(not (directory / "failure.json").exists(), "RIDGE_VARIANT_HAS_FAILURE_RECORD")
    c.require(c.sha(_directory(task) / "scaler.json") == receipt["shared_scaler_file_sha256"],
              "SHARED_RIDGE_SCALER_FILE_CHANGED")
    expected_names = {"fit.pkl", "alpha_selection.json", "source_val.npz", "source_train.npz", "replay.json"}
    c.require(set(receipt["private_artifact_sha256"]) == expected_names, "RIDGE_SOURCE_ARTIFACT_SET_CHANGED")
    for name, digest in receipt["private_artifact_sha256"].items():
        c.require(Path(name).name == name and c.sha(directory / name) == digest, "RIDGE_SOURCE_ARTIFACT_CHANGED")
    replay = c.read(directory / "replay.json")
    c.require(replay.get("status") == "PASS" and replay.get("maximum_query_difference") ==
              replay.get("maximum_dense_difference") == 0., "RIDGE_SOURCE_REPLAY_NOT_EXACT")
    return receipt


def _ensure_public_receipt(task, variant, receipt):
    path = _public_path(task, variant)
    c.public_guard(receipt)
    if path.exists():
        c.require(c.read(path) == receipt, "PUBLIC_RIDGE_SOURCE_RECEIPT_CHANGED")
    else:
        c.write(path, receipt, exclusive=True)


def _verify_source_data(task, expected_manifest_sha):
    """Reuse checks read metadata/opaque source bytes, not future inner labels."""
    manifest = _data().load_manifest(task)
    c.require(c.canonical_sha(manifest) == expected_manifest_sha, "RETAINED_RIDGE_DATA_MANIFEST_CHANGED")
    for role in ("train", "val"):
        item = manifest["files"][role]
        path = (c.PRIVATE / item["path"]).resolve()
        c.require(path.is_relative_to(c.PRIVATE.resolve()) and c.sha(path) == item["sha256"],
                  "RETAINED_RIDGE_SOURCE_PACK_CHANGED")
    return manifest


def run_source(task, lock):
    """Select S/A/D using only source-train/source-validation, return safe receipts.

    This function writes the three public aggregate receipts but does not push;
    the root runner publishes all three as one task-level exact publication.
    """
    lock_sha = _checked_lock(task, lock)
    directory = _directory(task)
    complete = directory / "SOURCE_COMPLETE.json"
    if complete.exists():
        saved = c.read(complete)
        c.require(saved.get("status") == "COMPLETE_ALL_THREE_SOURCE_RIDGES" and
                  saved.get("task") == task and saved.get("lock_sha256") == lock_sha,
                  "COMPLETED_RIDGE_TASK_IDENTITY_CHANGED")
        c.require(not (directory / "SOURCE_FAILURE.json").exists(), "FAILED_RIDGE_TASK_REQUIRES_REVIEW")
        receipts = []
        for variant in c.RIDGES:
            receipt = _checked_source_receipt(task, variant, lock_sha)
            c.require(c.sha(_variant_directory(task, variant) / "receipt.json") ==
                      saved["source_receipt_sha256"][variant], "RIDGE_TASK_RECEIPT_CHANGED")
            _ensure_public_receipt(task, variant, receipt)
            receipts.append(receipt)
        c.require(len({r["data_manifest_sha256"] for r in receipts}) == 1, "RIDGES_HAVE_DIFFERENT_DATA_MANIFESTS")
        _verify_source_data(task, receipts[0]["data_manifest_sha256"])
        return receipts
    c.require(not directory.exists() or not any(directory.iterdir()),
              "PARTIAL_OR_FAILED_RIDGE_TASK_NO_AUTOMATIC_REFIT")
    directory.mkdir(parents=True, exist_ok=True)
    c.write(directory / "SOURCE_CLAIM.json", {"status": "CLAIMED_SOURCE_RIDGE_TASK", "task": task,
        "lock_sha256": lock_sha, "variants": list(c.RIDGES), "neural_fits": 0, "optimizer_updates": 0}, exclusive=True)
    began = time.monotonic()
    try:
        data = _data()
        train, validation = data.load_pack(task, "train"), data.load_pack(task, "val")
        manifest = data.load_manifest(task)
        support = c.source_domain_counts(manifest)
        c.require(support.shape == (128,) and np.all(support >= 0), "INVALID_SOURCE_DOMAIN_QUERY_SUPPORT")
        forbidden = set(task.replace("outer_", "", 1).split("__inner_"))
        c.require(not forbidden.intersection(set(train["domains"]) | set(validation["domains"])),
                  "INNER_OUTER_PRESENT_IN_RIDGE_SOURCE")
        c.require(not set(train["ids"]) & set(validation["ids"]), "RIDGE_SOURCE_TRAIN_VAL_ID_OVERLAP")
        c.require(train["target_mask"][:, c.query_indices()].any(), "NO_RIDGE_SOURCE_QUERY_SUPERVISION")
        train_fingerprint, val_fingerprint = _pack_fingerprint(train), _pack_fingerprint(validation)
        train_features, val_features = ridge.extract_features(train), ridge.extract_features(validation)
        scaler = ridge.fit_shared_scaler(train_features)
        c.write(directory / "scaler.json", ridge.serialize_scaler(scaler), exclusive=True)
        scaler_file_sha, shared_scaler_sha = c.sha(directory / "scaler.json"), ridge.scaler_hash(scaler)
        manifest_sha = c.canonical_sha(manifest)
        receipts = []
        for variant in c.RIDGES:
            c.require(_checked_lock(task, lock) == lock_sha, "RIDGE_LOCK_CHANGED_DURING_SOURCE")
            variant_directory = _variant_directory(task, variant)
            c.require(not variant_directory.exists(), "RIDGE_VARIANT_ALREADY_ATTEMPTED")
            variant_directory.mkdir()
            c.write(variant_directory / "claim.json", {"task": task, "variant": variant,
                "lock_sha256": lock_sha, "source_alpha_selection_attempts": 1}, exclusive=True)
            started = time.monotonic()
            fitted = ridge.fit_alpha_grid(train_features, train["target_encoded"], train["target_mask"],
                                         variant=variant, scaler=scaler)
            c.require(fitted["shared_scaler_sha256"] == shared_scaler_sha and
                      np.array_equal(np.asarray(fitted["source_support"]) == 0, support == 0),
                      "FITTED_RIDGE_SCALER_OR_ZERO_SUPPORT_CHANGED")
            fit_path = variant_directory / "fit.pkl"
            _save_pickle(fit_path, fitted)
            fit_sha = c.sha(fit_path)
            candidates, best, selected = [], math.inf, None
            selected_queries, selected_dense, selected_summary = None, None, None
            for alpha in ridge.ALPHA_GRID:
                queries = ridge.predict_queries(fitted, val_features, alpha)
                dense, summary = _score(queries, validation, support)
                value = summary["full"]["mape"]
                c.require(value is not None and math.isfinite(value), "NO_FINITE_RIDGE_SOURCE_VALIDATION_MAPE")
                improved = value < best
                candidates.append({"alpha": alpha, "source_validation": summary, "strict_improvement": improved})
                if improved:
                    best, selected = value, alpha
                    selected_queries, selected_dense, selected_summary = queries, dense, summary
            c.require(selected is not None, "RIDGE_ALPHA_NOT_SELECTED")
            c.write(variant_directory / "alpha_selection.json", {"selection": "source_val_full_equal_domain_MAPE_strict",
                "tie_rule": "earlier_fixed_grid_alpha", "selected_alpha": selected, "candidates": candidates}, exclusive=True)
            save_evaluation(variant_directory / "source_val.npz", selected_queries, selected_dense, validation)
            # Independently deserialize the own fit and shared scaler; evaluation
            # starts from restored bytes and does not rerun alpha selection.
            fresh = _load_own_fit(fit_path, fit_sha)
            restored_scaler = ridge.deserialize_scaler(c.read(directory / "scaler.json"))
            c.require(ridge.scaler_hash(restored_scaler) == fresh["shared_scaler_sha256"] == shared_scaler_sha,
                      "RELOADED_RIDGE_SHARED_SCALER_CHANGED")
            fresh["scaler"] = restored_scaler
            replay_queries = ridge.predict_queries(fresh, val_features, selected)
            replay_dense, replay_summary = _score(replay_queries, validation, support)
            c.require(np.array_equal(replay_queries, selected_queries) and np.array_equal(replay_dense, selected_dense),
                      "RIDGE_PICKLE_QUERY_OR_DENSE_REPLAY_CHANGED")
            metrics.assert_same(replay_summary, selected_summary)
            _verify_archive(variant_directory / "source_val.npz", replay_queries, replay_dense, validation)
            train_queries = ridge.predict_queries(fresh, train_features, selected)
            train_dense, train_summary = _score(train_queries, train, support)
            save_evaluation(variant_directory / "source_train.npz", train_queries, train_dense, train)
            c.require(c.sha(fit_path) == fit_sha, "RIDGE_FIT_BYTES_MUTATED_BY_REPLAY")
            c.write(variant_directory / "replay.json", {"status": "PASS", "maximum_query_difference": 0.,
                "maximum_dense_difference": 0., "selected_alpha": selected, "source_validation": replay_summary,
                "fit_sha256": fit_sha, "shared_scaler_sha256": shared_scaler_sha}, exclusive=True)
            names = ("fit.pkl", "alpha_selection.json", "source_val.npz", "source_train.npz", "replay.json")
            receipt = {"status": "COMPLETE", "phase": "source", "kind": "RIDGE", "task": task, "variant": variant,
                "lock_sha256": lock_sha, "selected_alpha": selected, "source_validation": replay_summary,
                "source_train": train_summary, "shared_scaler_sha256": shared_scaler_sha,
                "shared_scaler_file_sha256": scaler_file_sha, "data_manifest_sha256": manifest_sha,
                "source_train_pack_fingerprint_sha256": train_fingerprint,
                "source_validation_pack_fingerprint_sha256": val_fingerprint,
                "source_zero_query_count": int(fitted["source_zero_query_count"]),
                "solver_group_count": len(fitted["solver_groups"]), "factorizations": int(fitted["factorizations"]),
                "feature_dimension": int(fitted["source_feature_dimension"]), "alpha_candidates": len(ridge.ALPHA_GRID),
                "seconds": time.monotonic() - started, "neural_fits": 0, "optimizer_updates": 0,
                "inner_evaluations": 0, "outer_evaluations": 0,
                "private_artifact_sha256": _artifact_hashes(variant_directory, names)}
            c.public_guard(receipt)
            c.write(variant_directory / "receipt.json", receipt, exclusive=True)
            _ensure_public_receipt(task, variant, receipt)
            receipts.append(receipt)
        c.require(_checked_lock(task, lock) == lock_sha and c.sha(directory / "scaler.json") == scaler_file_sha,
                  "RIDGE_SOURCE_INPUT_IDENTITY_CHANGED_BEFORE_COMPLETION")
        c.require(_pack_fingerprint(train) == train_fingerprint and _pack_fingerprint(validation) == val_fingerprint,
                  "RIDGE_FEATURE_PIPELINE_MUTATED_SOURCE_PACK")
        c.write(complete, {"status": "COMPLETE_ALL_THREE_SOURCE_RIDGES", "task": task, "lock_sha256": lock_sha,
            "source_receipt_sha256": {variant: c.sha(_variant_directory(task, variant) / "receipt.json")
                                      for variant in c.RIDGES}, "seconds": time.monotonic() - began,
            "neural_fits": 0, "optimizer_updates": 0}, exclusive=True)
        return receipts
    except BaseException as error:
        c.write(directory / "SOURCE_FAILURE.json", {"status": "FAILED_SOURCE_RIDGES_NO_AUTOMATIC_REFIT",
            "task": task, "lock_sha256": lock_sha, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "seconds": time.monotonic() - began}, exclusive=True)
        raise


def evaluate_inner(task, variant, pack, targetpack, lock, *, source_barrier):
    """Score an already-selected Ridge only after the caller's source barrier.

    The data accessor independently validates that barrier before reading labels.
    Pass targetpack=None to use its authorized result, or pass an already loaded
    pack that must match it exactly. Completed inner archives are hash-verified
    and reused by P1b without another prediction or alpha-selection pass.
    """
    lock_sha = _checked_lock(task, lock)
    c.require(source_barrier is not None, "SOURCE_BARRIER_REQUIRED_FOR_RIDGE_INNER")
    barrier = Path(source_barrier)
    c.require(barrier.is_file() and barrier.resolve().is_relative_to(c.ROOT.resolve()),
              "REAL_STAGE_SOURCE_BARRIER_REQUIRED")
    c.require(not {"target_encoded", "target_mask", "provenance"}.intersection(pack),
              "INNER_PREFIX_PACK_MUST_NOT_CONTAIN_FUTURE_LABELS")
    source = _checked_source_receipt(task, variant, lock_sha)
    authorized = _data().load_inner_target(task, source_barrier=barrier)
    c.require(set(TARGET_FIELDS) <= set(authorized), "COMPLETE_AUTHORIZED_INNER_TARGET_REQUIRED")
    if targetpack is not None:
        c.require(set(TARGET_FIELDS) <= set(targetpack) and
                  all(_same_arrays(targetpack[key], authorized[key]) for key in TARGET_FIELDS),
                  "PASSED_INNER_TARGET_DIFFERS_FROM_AUTHORIZED_TARGET")
    c.require(_same_arrays(pack["ids"], authorized["ids"]) and
              _same_arrays(pack["domains"], authorized["domains"]), "INNER_PREFIX_TARGET_IDENTITY_MISMATCH")
    merged = dict(pack)
    for key in TARGET_FIELDS:
        merged[key] = authorized[key]
    prefix_fingerprint = c.array_sha({key: pack[key] for key in PREFIX_FIELDS})
    target_fingerprint = c.array_sha({key: authorized[key] for key in TARGET_FIELDS})
    directory = _variant_directory(task, variant)
    source_receipt_sha = c.sha(directory / "receipt.json")
    inner_receipt_path = directory / "inner_receipt.json"
    if inner_receipt_path.exists():
        old = c.read(inner_receipt_path)
        c.require(old.get("status") == "COMPLETE" and old.get("phase") == "inner" and
            old.get("task") == task and old.get("variant") == variant and old.get("lock_sha256") == lock_sha and
            old.get("source_receipt_sha256") == source_receipt_sha and
            old.get("selected_alpha") == source["selected_alpha"] and
            old.get("prefix_pack_fingerprint_sha256") == prefix_fingerprint and
            old.get("target_pack_fingerprint_sha256") == target_fingerprint,
            "COMPLETED_RIDGE_INNER_IDENTITY_CHANGED")
        c.require(not (directory / "inner_failure.json").exists(), "FAILED_RIDGE_INNER_REQUIRES_REVIEW")
        for name, digest in old["private_artifact_sha256"].items():
            c.require(Path(name).name == name and c.sha(directory / name) == digest, "RIDGE_INNER_ARTIFACT_CHANGED")
        c.require(c.sha(c.ROOT / old["source_barrier_path"]) == old["source_barrier_sha256"],
                  "ORIGINAL_INNER_AUTHORIZATION_BARRIER_CHANGED")
        return old
    c.require(not any((directory / name).exists() for name in ("inner_claim.json", "inner_failure.json", "inner.npz")),
              "PARTIAL_OR_FAILED_RIDGE_INNER_NO_AUTOMATIC_REEVALUATION")
    c.write(directory / "inner_claim.json", {"task": task, "variant": variant, "lock_sha256": lock_sha,
        "source_barrier_sha256": c.sha(barrier), "selected_alpha": source["selected_alpha"]}, exclusive=True)
    began = time.monotonic()
    try:
        manifest = _data().load_manifest(task)
        support = c.source_domain_counts(manifest)
        fitted = _load_own_fit(directory / "fit.pkl", source["private_artifact_sha256"]["fit.pkl"])
        scaler = ridge.deserialize_scaler(c.read(_directory(task) / "scaler.json"))
        c.require(ridge.scaler_hash(scaler) == fitted["shared_scaler_sha256"] == source["shared_scaler_sha256"],
                  "INNER_RETAINED_RIDGE_SCALER_CHANGED")
        fitted["scaler"] = scaler
        features = ridge.extract_features(pack)
        queries = ridge.predict_queries(fitted, features, source["selected_alpha"])
        dense, summary = _score(queries, merged, support)
        path = directory / "inner.npz"
        save_evaluation(path, queries, dense, merged)
        fresh = _load_own_fit(directory / "fit.pkl", source["private_artifact_sha256"]["fit.pkl"])
        replay_queries = ridge.predict_queries(fresh, features, source["selected_alpha"])
        replay_dense, replay_summary = _score(replay_queries, merged, support)
        c.require(np.array_equal(queries, replay_queries) and np.array_equal(dense, replay_dense),
                  "RIDGE_INNER_PICKLE_REPLAY_CHANGED")
        metrics.assert_same(summary, replay_summary)
        _verify_archive(path, replay_queries, replay_dense, merged)
        c.write(directory / "inner_replay.json", {"status": "PASS", "maximum_query_difference": 0.,
            "maximum_dense_difference": 0., "selected_alpha": source["selected_alpha"], "summary": summary}, exclusive=True)
        receipt = {"status": "COMPLETE", "phase": "inner", "kind": "RIDGE", "task": task, "variant": variant,
            "lock_sha256": lock_sha, "selected_alpha": source["selected_alpha"], "summary": summary,
            "source_receipt_sha256": source_receipt_sha, "source_fit_sha256": source["private_artifact_sha256"]["fit.pkl"],
            "shared_scaler_sha256": source["shared_scaler_sha256"],
            "prefix_pack_fingerprint_sha256": prefix_fingerprint, "target_pack_fingerprint_sha256": target_fingerprint,
            "source_barrier_path": barrier.resolve().relative_to(c.ROOT.resolve()).as_posix(),
            "source_barrier_sha256": c.sha(barrier),
            "predictions_path": path.resolve().relative_to(c.PRIVATE.resolve()).as_posix(),
            "predictions_sha256": c.sha(path), "seconds": time.monotonic() - began,
            "private_artifact_sha256": _artifact_hashes(directory, ("inner.npz", "inner_replay.json")),
            "alpha_selection_repeated": False, "neural_fits": 0, "optimizer_updates": 0, "outer_evaluations": 0}
        c.public_guard(receipt)
        c.write(inner_receipt_path, receipt, exclusive=True)
        return receipt
    except BaseException as error:
        c.write(directory / "inner_failure.json", {"status": "FAILED_RIDGE_INNER_NO_AUTOMATIC_REEVALUATION",
            "task": task, "variant": variant, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "seconds": time.monotonic() - began}, exclusive=True)
        raise
