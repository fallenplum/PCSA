"""Audited canonical prefix/processed-future packs with explicit role access.

All physical identities, numerical arrays, targets and absolute source paths
stay in PRIVATE.  Public artifacts contain only counts, SHA and aggregates.
The source alignment audit is reused, not recomputed by scanning legacy L.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np

from . import common as C
from . import legacy_c_primitives as legacy
from . import prefix as P
from . import targets as T


AUDIT_NAME = "P0_TARGET_ALIGNMENT_AUDIT.json"
INDEX_NAME = "P0_DATA_MANIFEST.json"
SUMMARY_NAME = "P0_DATA_SUMMARY.json"
PREFIX_KEYS = ("RAW", "point_valid", "soh_real", "soh_capacity_index", "left", "right", "weight", "grid_time")
COMMON_KEYS = ("RAW", "S", "physical", "soh_mask", "point_mask", "anchor", "soh_real", "ids", "domains",
               "query_cycles", "query_indices")
TARGET_KEYS = ("target_encoded", "target_mask", "provenance")
DIAGNOSTIC_KEYS = ("ids", "domains", "origin_offset", "origin_offset_group")


def _path(root: Path, relative: str) -> Path:
    C.require(isinstance(relative, str) and relative and ":" not in relative and not Path(relative).is_absolute(),
              "RELATIVE_PRIVATE_ARTIFACT_REQUIRED")
    result = (Path(root) / relative).resolve()
    C.require(result.is_relative_to(Path(root).resolve()) and ".." not in Path(relative).parts,
              "PRIVATE_ARTIFACT_PATH_ESCAPE")
    return result


def _file(path: Path, **extra) -> dict:
    return {"path": path.resolve().relative_to(C.PRIVATE.resolve()).as_posix(), "sha256": C.sha(path), **extra}


def _load_exact(path: Path, keys) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        C.require(set(archive.files) == set(keys), "EXACT_SAVED_PACK_FIELDS_REQUIRED")
        return {key: archive[key].copy() for key in keys}


def _audit_array_sha(value) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(str(array.dtype).encode() + str(tuple(array.shape)).encode() + array.tobytes()).hexdigest()


def _observed_cycles(values) -> np.ndarray:
    C.require(set(values) == {"supplied_record", "supplied_cycle_number"}, "ONLY_C_COORDINATE_FIELDS_ALLOWED")
    keep, numbers = values["supplied_record"], values["supplied_cycle_number"]
    C.require(keep.dtype == np.bool_ and keep.shape == numbers.shape == (5000,), "C_COORDINATE_TRACE_SHAPES_CHANGED")
    parsed = []
    for text in numbers[keep]:
        try:
            number = float(str(text))
        except (TypeError, ValueError) as error:
            raise RuntimeError("UNPARSABLE_PROVEN_C_COORDINATE") from error
        C.require(np.isfinite(number) and number.is_integer() and number > 0, "NONPOSITIVE_OR_NONINTEGER_C_COORDINATE")
        parsed.append(int(number))
    result = np.asarray(parsed, dtype=np.int64)
    C.require(len(result) > 0 and bool((np.diff(result) > 0).all()), "C_COORDINATE_MAPPING_NOT_UNIQUE_ORDERED")
    return result


def _minimal(row: dict) -> dict:
    return {key: row[key] for key in ("RAW", "point_mask", "soh_real", "soh_mask", "anchor_encoded")}


def _reference(raw: np.ndarray, point: np.ndarray):
    """Same fixed five-slot masked linear quantiles as the model, in NumPy."""
    observed = np.broadcast_to(point[:5, :, None, :], raw[:5].shape)
    ordered = np.sort(np.where(observed, raw[:5], np.float32(np.inf)), axis=0)
    count = observed.sum(0)

    def quantile(fraction):
        place = np.maximum(count - 1, 0).astype(np.float32) * np.float32(fraction)
        lo, hi = np.floor(place).astype(int), np.ceil(place).astype(int)
        low = np.take_along_axis(ordered, lo[None], axis=0)[0]
        high = np.take_along_axis(ordered, hi[None], axis=0)[0]
        low, high = np.where(count > 0, low, 0.), np.where(count > 0, high, 0.)
        return low + (high - low) * (place - lo)
    low, high = quantile(.25), quantile(.75)
    clipped = np.minimum(np.maximum(raw[:5], low[None]), high[None])
    reference = np.where(observed, clipped, 0.).sum(0) / np.maximum(count, 1)
    reference_mask = point[:5].any(0)
    return reference.astype(np.float32), point & reference_mask[None]


def representation_summary(rows: list[dict], scaler: dict) -> dict:
    count = np.zeros((2, 3), dtype=np.int64)
    stats = {arm: {name: np.zeros((2, 3), dtype=np.float64) for name in ("sum", "square", "absolute")}
             for arm in ("absolute", "delta")}
    observed, common, soh = 0, 0, 0
    for row in rows:
        arrays = P.apply_source_scaler(row, scaler)
        raw, point = arrays["RAW"], arrays["point_mask"]
        reference, star = _reference(raw, point)
        mask = np.broadcast_to(star[:, :, None, :], raw.shape)
        count += mask.sum((0, 3))
        for arm, value in (("absolute", raw), ("delta", raw - reference[None])):
            safe = np.where(mask, value, 0.).astype(np.float64)
            stats[arm]["sum"] += safe.sum((0, 3))
            stats[arm]["square"] += np.square(safe).sum((0, 3))
            stats[arm]["absolute"] += np.abs(safe).sum((0, 3))
        observed += int(point.sum()); common += int(star.sum()); soh += int(arrays["soh_mask"].sum())
    output = {"fit_role": "source_train_only", "batteries": len(rows), "SOH_observations": soh,
              "original_RAW_points": observed, "common_Mstar_points": common,
              "common_fraction_of_original_points": common / observed if observed else None,
              "phase_channel_point_counts": count.tolist(), "delta_specific_scaler": False}
    for arm in stats:
        mean = stats[arm]["sum"] / np.maximum(count, 1)
        output[arm] = {"mean": mean.tolist(),
            "std": np.sqrt(np.maximum(stats[arm]["square"] / np.maximum(count, 1) - mean ** 2, 0.)).tolist(),
            "RMS": np.sqrt(stats[arm]["square"] / np.maximum(count, 1)).tolist(),
            "mean_absolute": (stats[arm]["absolute"] / np.maximum(count, 1)).tolist()}
    return output


def source_query_support(pack: dict) -> list[dict]:
    domains = sorted(set(pack["domains"].astype(str)))
    selected = pack["target_mask"][:, C.query_indices()]
    return [{"query_cycle": int(cycle), "battery_count": int(selected[:, i].sum()),
             "domain_count": sum(bool(selected[pack["domains"] == domain, i].any()) for domain in domains),
             "by_domain": {domain: int(selected[pack["domains"] == domain, i].sum()) for domain in domains}}
            for i, cycle in enumerate(C.query_cycles())]


def origin_groups(values, quantiles: dict) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    groups = np.full(values.shape, -1, dtype=np.int8)
    if quantiles["q25"] is not None and quantiles["q75"] is not None:
        valid = np.isfinite(values)
        groups[valid] = np.where(values[valid] <= quantiles["q25"], 0,
                                 np.where(values[valid] <= quantiles["q75"], 1, 2))
    return groups


def _pack(ids, domains, prefixes, scaler, *, labels=None) -> dict:
    rows = [P.apply_source_scaler(prefixes[bid], scaler) for bid in ids]
    C.require(bool(rows), "EMPTY_ELIGIBLE_ROLE")
    output = {key: np.stack([row[key] for row in rows]) for key in
              ("RAW", "S", "physical", "soh_mask", "point_mask", "soh_real")}
    output.update(anchor=np.asarray([row["anchor_encoded"] for row in rows], dtype=np.float32),
                  ids=np.asarray(ids, dtype=str), domains=np.asarray([domains[bid] for bid in ids], dtype=str),
                  query_cycles=C.query_cycles(), query_indices=C.query_indices())
    if labels is not None:
        output.update({key: np.stack([labels[bid][key] for bid in ids]) for key in TARGET_KEYS})
    return output


def _identity_inputs() -> tuple[dict, dict, legacy.RoleRegistry, dict]:
    provenance_path = C.C_DATA / "PROVENANCE_MANIFEST.json"
    provenance = C.read(provenance_path)
    C.require(provenance.get("status") == "PASS" and provenance.get("private_battery_count") == 576,
              "EXACT_EXISTING_C_PROVENANCE_REQUIRED")
    role_path = C.C_ROOT / "configs/N46_E02_EXECUTION_LOCK.json"
    role_lock = C.read(role_path)
    registry = legacy.RoleRegistry(role_lock)
    audit_path = C.PRIVATE / AUDIT_NAME
    audit = C.read(audit_path)
    C.require(audit.get("status") == "PASS_576_SOURCE_PROCESSED_LABEL_IDENTITY_AND_COORDINATE_MAPPING" and
              audit.get("source_numeric_unique_batteries") == 576 and audit.get("outer_target_rows_decoded") == 0,
              "EXACT_576_SOURCE_ALIGNMENT_AUDIT_REQUIRED")
    records = {row["battery_id"]: row for row in audit["records"]}
    entries = {row["battery_id"]: row for row in provenance["entries"]}
    original = {bid for roles in registry.roles.values() for role in ("train", "val", "inner") for bid in roles[role]}
    C.require(len(records) == len(entries) == len(original) == 576 and set(records) == set(entries) == original,
              "REGISTERED_C_AND_PROCESSED_IDENTITIES_DIFFER")
    for name, expected in ((audit["source_preprocess_manifest_relative_path"], audit["source_preprocess_manifest_sha256"]),
                           (audit["legacy_lock_relative_path"], audit["legacy_lock_sha256"])):
        C.require(C.sha(_path(C.ROOT.parent, name)) == expected, "AUDITED_LABEL_SOURCE_METADATA_CHANGED")
    sources = {"C_provenance_manifest_sha256": C.sha(provenance_path), "role_lock_sha256": C.sha(role_path),
               "target_alignment_audit_sha256": C.sha(audit_path), "target_alignment_audit": audit,
               "records": records}
    return entries, sources, registry, records


def _prepare_cell(bid, entry, aligned, registry, audit_sha):
    task, role = aligned["first_legal_source_context"], aligned["source_role"]
    C.require(role in ("train", "val") and task in C.TASKS, "LEGITIMATE_PER_CELL_SOURCE_ROLE_REQUIRED")
    registry.assert_access(task, role, bid, purpose="source_future")
    C.require({"task": task, "role": role} in entry["source_target_roles"], "C_TARGET_COORDINATE_ROLE_NOT_AUTHORIZED")
    paths = {kind: _path(C.C_ROOT, entry[name]) for kind, name in
             (("receipt", "receipt_path"), ("prefix", "prefix_trace_path"), ("coordinates", "source_target_trace_path"))}
    for kind, field in (("receipt", "receipt_sha256"), ("prefix", "prefix_trace_sha256"),
                        ("coordinates", "source_target_trace_sha256")):
        C.require(C.sha(paths[kind]) == entry[field], "EXISTING_C_CELL_SOURCE_BYTES_CHANGED")
    original = C.read(paths["receipt"])
    C.require(original["battery_id"] == bid and original["raw_sha256"] == entry["raw_sha256"], "C_RECEIPT_IDENTITY_CHANGED")
    with np.load(paths["prefix"], allow_pickle=False) as archive:
        names = PREFIX_KEYS + (("observed",) if "observed" in archive.files else ())
        cached = {name: archive[name].copy() for name in names}
    built = P.build_prefix_from_c_cache(cached, original)
    coordinates = C.load_npz(paths["coordinates"], ("supplied_record", "supplied_cycle_number"))
    observed = _observed_cycles(coordinates)
    processed_path = _path(C.ROOT.parent, aligned["processed_relative_path"])
    C.require(processed_path.is_relative_to(C.PROCESSED.resolve()) and C.sha(processed_path) == aligned["processed_file_sha256"],
              "AUDITED_PROCESSED_FILE_CHANGED")
    with processed_path.open("rb") as stream:
        processed = pickle.load(stream)
    C.require(_audit_array_sha(np.asarray(processed["SOH"], dtype=np.float32)) == aligned["processed_soh_float32_sha256"] and
              _audit_array_sha(np.asarray(processed["cycle_numbers"], dtype=np.int64)) == aligned["processed_cycle_numbers_int64_sha256"] and
              aligned["processed_labels_exact"] is True and aligned["legacy_mask_exact"] is True,
              "AUDITED_PROCESSED_LABEL_OR_COORDINATE_IDENTITY_CHANGED")
    labels = T.bridge_target(processed, observed)
    labels["metadata"]["prior_exact_legacy_alignment"] = {
        "alignment_audit_sha256": audit_sha, "legacy_encoded_sha256": aligned["legacy_encoded_sha256"],
        "legacy_mask_sha256": aligned["legacy_mask_sha256"], "original_source_context": task,
        "original_source_role": role, "legacy_numeric_rows_redecoded_now": 0,
        "legacy_values_exact_checked_in_prior_audit": True}
    key = hashlib.sha256(bid.encode()).hexdigest()
    directory = C.PRIVATE / "cells" / key
    C.save_npz(directory / "prefix.npz", **built["arrays"])
    C.save_npz(directory / "target.npz", **{name: value for name, value in labels.items() if isinstance(value, np.ndarray)})
    receipt = {"battery_id": bid, "domain": aligned["domain"], "prefix": built["metadata"], "target": labels["metadata"],
               "source_role": {"task": task, "role": role}, "source_hashes": {
                   "C_receipt": entry["receipt_sha256"], "C_prefix": entry["prefix_trace_sha256"],
                   "C_coordinates": entry["source_target_trace_sha256"], "processed": aligned["processed_file_sha256"],
                   "alignment_audit": audit_sha, "raw_file_declared_in_C_receipt": entry["raw_sha256"]},
               "raw_path_private": original["raw_path"], "prefix_source_kind": "pinned_C_record_local_cache_exact_canonical_reindex",
               "whole_processed_pickle_future_label_bytes_deserialized_for_legitimate_source_role": True,
               "C_coordinate_member_fields_decoded": ["supplied_record", "supplied_cycle_number"],
               "C_capacity_target_or_mask_fields_decoded": False, "raw_file_hash_recomputed_this_cell": False,
               "prefix_file_sha256": C.sha(directory / "prefix.npz"), "target_file_sha256": C.sha(directory / "target.npz")}
    C.write(directory / "receipt.json", receipt)
    index = {"key": key, "eligible": built["metadata"]["eligible"], "domain": aligned["domain"],
             "prefix": _file(directory / "prefix.npz"), "target": _file(directory / "target.npz"),
             "receipt": _file(directory / "receipt.json")}
    return index, _minimal(built["arrays"]), {name: labels[name] for name in TARGET_KEYS}, receipt


def _offset(bid, prefixes, receipts):
    origin = receipts[bid]["target"]["origin_processed_SOH100"]
    return float(prefixes[bid]["soh_real"][-1]) - float(origin) if origin is not None else np.nan


def _task_summary(role_ids, domains, receipts):
    output = {}
    for role, ids in role_ids.items():
        by_domain = {}
        for domain in sorted({domains[bid] for bid in ids}):
            members = [bid for bid in ids if domains[bid] == domain]
            by_domain[domain] = {"batteries": len(members),
                "future_supported_batteries": sum(receipts[bid]["target"]["has_scored_future"] for bid in members),
                "future_points": sum(receipts[bid]["target"]["scored_future_points"] for bid in members),
                "unsupported_derived_future_points_excluded": sum(receipts[bid]["target"]["unsupported_future_rows_excluded"] for bid in members),
                "declared_cleaned_processed_rows": sum(receipts[bid]["target"]["declared_cleaned_rows"] for bid in members),
                "upstream_value_cleaning_unknown_rows": sum(receipts[bid]["target"]["upstream_cleaning_unknown_rows"] for bid in members),
                "canonical_future_in_old_ordinal_prefix": sum(receipts[bid]["target"]["old_ordinal_prefix_new_canonical_future_points"] for bid in members),
                "processed_rows_beyond_cycle5000": sum(receipts[bid]["target"]["truncated_processed_rows_after_max_cycle"] for bid in members)}
        output[role] = {"batteries": len(ids), "by_domain": by_domain}
    return output


def _real_prefix_checks(registry, prefixes, receipts, task_scalers) -> list[dict]:
    choices = defaultdict(list)
    for task in C.TASKS:
        for bid in registry.roles[task]["train"]:
            if bid in prefixes and receipts[bid]["prefix"]["eligible"]:
                choices[receipts[bid]["domain"]].append((bid, task))
    results = []
    q_hash = C.array_sha({"query_cycles": C.query_cycles(), "query_indices": C.query_indices()})
    for domain in sorted(choices):
        bid, task = min(choices[domain], key=lambda pair: (pair[0], pair[1]))
        registry.assert_access(task, "train", bid, purpose="prefix")
        receipt = receipts[bid]
        path = Path(receipt["raw_path_private"])
        C.require(C.sha(path) == receipt["source_hashes"]["raw_file_declared_in_C_receipt"], "FIXED_REAL_SAMPLE_RAW_BYTES_CHANGED")
        with path.open("rb") as stream:
            product = pickle.load(stream)
        original = P.build_prefix(product)
        cell = C.PRIVATE / "cells" / hashlib.sha256(bid.encode()).hexdigest() / "prefix.npz"
        with np.load(cell, allow_pickle=False) as archive:
            cached = {name: archive[name] for name in archive.files}
        C.require(C.array_sha(original["arrays"]) == C.array_sha(cached), "REAL_CACHE_REINDEX_NOT_EXACT_RECORD_LOCAL_REBUILD")
        changed = {name: value for name, value in product.items()}
        changed["cycle_data"] = [record if int(record["cycle_number"]) <= 100 else
            {"cycle_number": record["cycle_number"], "discharge_capacity_in_Ah": object(), "voltage_in_V": object(),
             "current_in_A": object(), "charge_capacity_in_Ah": object(), "time_in_s": object()}
            for record in product["cycle_data"]]
        changed.update(EOL=object(), eol=object(), future_length=object(), SOH=object())
        intervened = P.build_prefix(changed)
        C.require(C.array_sha(original["arrays"]) == C.array_sha(intervened["arrays"]), "REAL_FUTURE_INTERVENTION_CHANGED_PREFIX")
        ids = [name for name in registry.roles[task]["train"] if name in prefixes and receipts[name]["prefix"]["eligible"]]
        replacement = [_minimal(intervened["arrays"]) if name == bid else prefixes[name] for name in ids]
        fitted = P.fit_source_scaler(replacement)
        C.require(C.canonical_sha(fitted) == C.canonical_sha(task_scalers[task]), "FUTURE_INTERVENTION_CHANGED_SOURCE_SCALER")
        C.require(q_hash == C.array_sha({"query_cycles": C.query_cycles(), "query_indices": C.query_indices()}),
                  "FUTURE_INTERVENTION_CHANGED_QUERY_COORDINATES")
        results.append({"domain": domain, "source_context": task, "sample_identity_sha256": hashlib.sha256(bid.encode()).hexdigest(),
            "selection": "lexicographically_first_registered_eligible_source_train_battery_per_domain",
            "raw_file_sha256_verified": True, "cache_reindex_equals_record_local_rebuild": True,
            "future_numeric_and_endpoint_intervention_prefix_exact": True, "source_scaler_replacement_exact": True,
            "query_identity_exact": True, "whole_raw_pickle_including_future_bytes_deserialized": True,
            "model_forwards": 0, "optimizer_updates": 0})
    return results


def prepare(*, resume=False, real_checks=True) -> dict:
    """Materialize P0 once. All labels are read via an authenticated source role.

    No predictor is constructed, no optimization occurs, and no inner score is
    computed.  Inner-prefix packs are separated from all target and offset data.
    """
    start = time.monotonic()
    summary_path, index_path = C.PUBLIC / SUMMARY_NAME, C.PRIVATE / INDEX_NAME
    if index_path.is_file() and summary_path.is_file():
        summary = C.read(summary_path)
        C.require(resume and summary.get("status") == "P0_DATA_GO" and
                  summary["private_data_manifest_sha256"] == C.sha(index_path), "P0_OUTPUT_EXISTS_USE_EXPLICIT_RESUME")
        for task in C.TASKS:
            load_manifest(task)
        return summary
    C.require(not (C.PRIVATE / "P0_PREPARE_FAILED.json").exists() or resume, "P0_FAILED_REQUIRES_EXPLICIT_RESUME")
    claim = C.PRIVATE / "P0_PREPARE_CLAIM.json"
    if not claim.exists():
        C.write(claim, {"config_sha256": C.sha(C.CONFIG), "model_forwards": 0, "optimizer_updates": 0}, exclusive=True)
    else:
        C.require(resume and C.read(claim)["config_sha256"] == C.sha(C.CONFIG), "P0_PREPARATION_ALREADY_CLAIMED")
    try:
        entries, source, registry, aligned = _identity_inputs()
        cells, prefixes, labels, receipts = {}, {}, {}, {}
        for number, bid in enumerate(sorted(entries), 1):
            cells[bid], prefixes[bid], labels[bid], receipts[bid] = _prepare_cell(
                bid, entries[bid], aligned[bid], registry, source["target_alignment_audit_sha256"])
            if number % 50 == 0:
                print("P0_CANONICAL_CELL_PREPARED " + str(number), flush=True)
        domains = {bid: item["domain"] for bid, item in cells.items()}
        task_entries, public_tasks, task_scalers = {}, {}, {}
        for task in C.TASKS:
            directory = C.PRIVATE / "tasks" / task
            role_ids = {role: [bid for bid in registry.roles[task][role] if cells[bid]["eligible"]]
                        for role in ("train", "val", "inner")}
            C.require(all(role_ids.values()), "P0_BLOCKED_EMPTY_PLANNED_ROLE_OR_INNER_DOMAIN")
            train_rows = [prefixes[bid] for bid in role_ids["train"]]
            scaler = P.fit_source_scaler(train_rows)
            scaler.update(source_train_ids_sha256=C.ids_sha(role_ids["train"]), context=task)
            # Keep the numerical scaler definition immutable for intervention replay.
            numerical_scaler = {key: value for key, value in scaler.items() if key not in ("source_train_ids_sha256", "context")}
            task_scalers[task] = numerical_scaler
            C.write(directory / "scaler.json", scaler)
            train_offsets = np.asarray([_offset(bid, prefixes, receipts) for bid in role_ids["train"]])
            finite = train_offsets[np.isfinite(train_offsets)]
            bounds = np.quantile(finite, [.25, .75]) if len(finite) else [None, None]
            quantiles = {"q25": float(bounds[0]) if bounds[0] is not None else None,
                         "q75": float(bounds[1]) if bounds[1] is not None else None,
                         "fit_role": "train_only", "finite_training_batteries": int(len(finite)),
                         "definition": "legal_prefix_SOH100_minus_processed_SOH_at_cycle100",
                         "groups": "0<=q25, 1>(q25)<=q75, 2>q75; -1 unavailable"}
            files, diagnostics, supports = {}, {}, None
            for role in ("train", "val", "inner"):
                name = "inner_prefix" if role == "inner" else role
                packed = _pack(role_ids[role], domains, prefixes, scaler, labels=None if role == "inner" else labels)
                path = directory / (name + ".npz")
                C.save_npz(path, **packed)
                files[name] = _file(path, count=len(role_ids[role]), keys=list(packed))
                if role != "inner":
                    C.require(bool(packed["target_mask"].any()), "P0_BLOCKED_EMPTY_SOURCE_SCORING_SUPPORT")
                    if role == "train":
                        C.require(bool(packed["target_mask"][:, C.query_indices()].any()), "P0_BLOCKED_EMPTY_SOURCE_QUERY_SUPERVISION")
                        supports = source_query_support(packed)
                    offsets = np.asarray([_offset(bid, prefixes, receipts) for bid in role_ids[role]], dtype=np.float64)
                    diagnostic = {"ids": packed["ids"], "domains": packed["domains"], "origin_offset": offsets,
                                  "origin_offset_group": origin_groups(offsets, quantiles)}
                    dp = directory / (role + "_diagnostics.npz")
                    C.save_npz(dp, **diagnostic)
                    diagnostics[role] = _file(dp, count=len(role_ids[role]), keys=list(diagnostic))
                del packed
            C.require(any(labels[bid]["target_mask"].any() for bid in role_ids["inner"]),
                      "P0_BLOCKED_PLANNED_INNER_DOMAIN_HAS_NO_SUPPORTED_FUTURE")
            changes = {role: {"original": len(registry.roles[task][role]), "eligible": len(role_ids[role]),
                "excluded": len(registry.roles[task][role]) - len(role_ids[role]),
                "reasons": dict(Counter(receipts[bid]["prefix"]["reason"] for bid in registry.roles[task][role] if not cells[bid]["eligible"]))}
                for role in role_ids}
            support_summary = _task_summary(role_ids, domains, receipts)
            raw_scale = representation_summary(train_rows, scaler)
            manifest = {"task": task, "files": files, "scaler": _file(directory / "scaler.json"),
                "eligible_ids_sha256": {role: C.ids_sha(ids) for role, ids in role_ids.items()},
                "eligible_ids": role_ids, "origin_offset_quantiles": quantiles, "diagnostics": diagnostics,
                "source_query_support": supports, "cohort_changes": changes, "support_summary": support_summary,
                "source_train_representation_scale": raw_scale,
                "zero_future_support_identities": {role: [bid for bid in ids if not receipts[bid]["target"]["has_scored_future"]]
                    for role, ids in role_ids.items()},
                "inner_prefix_excludes_targets_future_masks_endpoint_offsets": True}
            C.write(directory / "manifest.json", manifest)
            task_entries[task] = _file(directory / "manifest.json")
            public_tasks[task] = {"cohort_changes": changes, "support_summary": support_summary,
                "source_query_support": supports, "origin_offset_quantiles": quantiles,
                "source_train_representation_scale": raw_scale,
                "scaler_sha256": C.sha(directory / "scaler.json"), "manifest_sha256": C.sha(directory / "manifest.json")}
        checks = _real_prefix_checks(registry, prefixes, receipts, task_scalers) if real_checks else []
        C.require(real_checks and len(checks) == len(set(domains.values())), "P0_REQUIRES_ONE_REAL_SOURCE_CHECK_PER_DOMAIN")
        index = {"status": "P0_DATA_GO", "config_sha256_at_preparation": C.sha(C.CONFIG), "cells": cells, "tasks": task_entries,
                 "source_identities": {key: value for key, value in source.items() if key not in ("records", "target_alignment_audit")},
                 "real_prefix_checks": checks, "outer_label_evaluations": 0, "inner_scores_computed": 0,
                 "neural_fits": 0, "optimizer_updates": 0}
        C.write(index_path, index)
        summary = {"status": "P0_DATA_GO", "private_data_manifest_sha256": C.sha(index_path),
            "unique_registered_batteries": len(cells), "eligible_batteries": sum(item["eligible"] for item in cells.values()),
            "tasks": public_tasks, "real_prefix_checks": checks,
            "label_name": "legacy_processed_SOH_on_observed_supplied_cycle_support_not_certified_RPT",
            "endpoint_semantics": "legacy_processed_sequence_end_not_uniformly_verified_80_percent_EOL",
            "whole_processed_label_pickle_reads_for_legitimate_source_roles": len(cells),
            "C_future_capacity_label_or_mask_member_decodes": 0, "legacy_numeric_rows_redecoded_now": 0,
            "prior_label_alignment_audit_sha256": source["target_alignment_audit_sha256"],
            "C_provenance_manifest_sha256": source["C_provenance_manifest_sha256"],
            "inner_scores_computed": 0, "outer_label_evaluations": 0, "model_forwards": 0, "optimizer_updates": 0,
            "previous_development_exposure_not_erased": True, "seconds": time.monotonic() - start}
        C.public_guard(summary)
        C.write(summary_path, summary)
        return summary
    except BaseException as error:
        C.write(C.PRIVATE / "P0_PREPARE_FAILED.json", {"status": "P0_BLOCKED_OR_IMPLEMENTATION_FAILURE_NO_TRAINING",
            "error_type": type(error).__name__, "error": str(error), "seconds": time.monotonic() - start,
            "neural_fits": 0, "optimizer_updates": 0})
        raise


def load_manifest(task: str) -> dict:
    C.require(task in C.TASKS, "UNREGISTERED_BRIDGE_CONTEXT")
    index_path = C.PRIVATE / INDEX_NAME
    summary = C.read(C.PUBLIC / SUMMARY_NAME)
    C.require(summary.get("status") == "P0_DATA_GO" and summary["private_data_manifest_sha256"] == C.sha(index_path),
              "P0_DATA_INDEX_NOT_AUTHENTICATED")
    index = C.read(index_path)
    item = index["tasks"][task]
    path = _path(C.PRIVATE, item["path"])
    C.require(C.sha(path) == item["sha256"], "TASK_MANIFEST_CHANGED")
    manifest = C.read(path)
    C.require(manifest["task"] == task and set(manifest["files"]) == {"train", "val", "inner_prefix"}, "TASK_ROLE_MANIFEST_CHANGED")
    scaler = manifest["scaler"]
    C.require(C.sha(_path(C.PRIVATE, scaler["path"])) == scaler["sha256"], "TASK_SOURCE_SCALER_CHANGED")
    return manifest


def load_pack(task: str, role: str, allow_inner=False) -> dict[str, np.ndarray]:
    C.require(role in ("train", "val", "inner_prefix"), "NO_GENERIC_FUTURE_PACK_ACCESS")
    C.require(role != "inner_prefix" or allow_inner is True, "INNER_PREFIX_REQUIRES_EXPLICIT_ACCESS")
    manifest = load_manifest(task)
    item = manifest["files"][role]
    path = _path(C.PRIVATE, item["path"])
    C.require(C.sha(path) == item["sha256"], "SAVED_ROLE_PACK_BYTES_CHANGED")
    keys = COMMON_KEYS + (() if role == "inner_prefix" else TARGET_KEYS)
    C.require(set(item["keys"]) == set(keys), "ROLE_FIELD_ALLOWLIST_CHANGED")
    pack = _load_exact(path, keys)
    count = int(item["count"])
    C.require(pack["RAW"].shape == (count, 100, 2, 3, 150) and pack["point_mask"].shape == (count, 100, 2, 150) and
              pack["physical"].shape == (count, 100, 3) and pack["soh_mask"].shape == (count, 100), "ROLE_INPUT_SHAPES_CHANGED")
    C.require(np.array_equal(pack["query_cycles"], C.query_cycles()) and np.array_equal(pack["query_indices"], C.query_indices()),
              "SINGLE_FIXED_QUERY_CONTRACT_CHANGED")
    original_role = "inner" if role == "inner_prefix" else role
    C.require(pack["ids"].astype(str).tolist() == manifest["eligible_ids"][original_role] and
              C.ids_sha(pack["ids"]) == manifest["eligible_ids_sha256"][original_role], "ROLE_IDENTITY_ORDER_CHANGED")
    C.require(pack["soh_mask"].dtype == pack["point_mask"].dtype == np.bool_ and pack["soh_mask"][:, 99].all(),
              "SOH100_OR_POINT_MASK_CHANGED")
    for key in ("RAW", "S", "physical", "anchor", "soh_real"):
        C.require(pack[key].dtype == np.float32 and np.isfinite(pack[key]).all(), "NONFINITE_OR_NONFLOAT32_MODEL_INPUT")
    C.require((pack["physical"][:, :, 1:] == 0).all(), "CE_EE_CONTENT_IS_FORBIDDEN")
    if role != "inner_prefix":
        C.require(pack["target_encoded"].shape == pack["target_mask"].shape == pack["provenance"].shape == (count, 5000) and
                  pack["target_mask"].dtype == np.bool_ and np.isfinite(pack["target_encoded"][pack["target_mask"]]).all(),
                  "SOURCE_TARGET_PACK_CHANGED")
    return pack


def load_diagnostics(task: str, role: str) -> dict:
    C.require(role in ("train", "val"), "INNER_DIAGNOSTICS_REQUIRE_SEALED_TARGET_ACCESS")
    manifest = load_manifest(task)
    item = manifest["diagnostics"][role]
    path = _path(C.PRIVATE, item["path"])
    C.require(C.sha(path) == item["sha256"], "SOURCE_DIAGNOSTIC_PACK_CHANGED")
    return _load_exact(path, DIAGNOSTIC_KEYS)


def _verify_source_barrier(source_barrier: Path) -> dict:
    path = Path(source_barrier).resolve()
    C.require(path in {(C.PUBLIC / "P1A_SOURCE_COMPLETE.json").resolve(), (C.PUBLIC / "P1B_SOURCE_COMPLETE.json").resolve()},
              "EXACT_SOURCE_SELECTION_BARRIER_PATH_REQUIRED")
    barrier = C.read(path)
    stage = barrier.get("stage")
    C.require(stage in ("p1a", "p1b") and barrier.get("status") == "ALL_REGISTERED_SOURCE_SELECTIONS_COMPLETE" and
              barrier.get("lock_sha256") == C.sha(C.LOCK), "VALID_SOURCE_SELECTION_BARRIER_REQUIRED")
    seeds = (42, 3407) if stage == "p1a" else (42, 3407, 2024)
    expected = {(task, arm, seed) for task in C.TASKS for arm in C.ARMS for seed in seeds}
    units = barrier.get("units", [])
    C.require(barrier.get("expected_units") == len(expected) and len(units) == len(expected) and
              {(u["task"], u["arm"], u["seed"]) for u in units} == expected, "ALL_REGISTERED_SOURCE_SELECTIONS_REQUIRED")
    if stage == "p1b":
        C.require(C.read(C.PUBLIC / "P1_DECISION_p1a.json").get("expand") is True,
                  "THIRD_SEED_EXPANSION_WAS_NOT_AUTHORIZED")
    for unit in units:
        uid = f"{unit['task']}__{unit['arm']}__seed{unit['seed']}"
        C.require(unit["unit_id"] == uid, "SOURCE_BARRIER_UNIT_IDENTITY_CHANGED")
        for name in ("selected", "receipt", "external_receipt"):
            C.require(C.sha(_path(C.PRIVATE, unit[name + "_path"])) == unit[name + "_sha256"],
                      "SEALED_SOURCE_ARTIFACT_BYTES_CHANGED")
        receipt = C.read(_path(C.PRIVATE, unit["receipt_path"]))
        external = C.read(_path(C.PRIVATE, unit["external_receipt_path"]))
        lock_sha = receipt.get("lock_sha256", receipt.get("lock_sha"))
        selected_sha = receipt.get("selected_checkpoint_sha256", receipt.get("selected_checkpoint_sha"))
        C.require(receipt.get("status") == "COMPLETE" and receipt.get("unit_id") == uid and
                  lock_sha == barrier["lock_sha256"] and selected_sha == unit["selected_sha256"],
                  "SOURCE_MODEL_SELECTION_RECEIPT_CHANGED")
        C.require(external.get("unit_id") == uid and type(external.get("actual_process_returncode")) is int and
                  external["actual_process_returncode"] == 0 and external.get("receipt_sha256") == unit["receipt_sha256"],
                  "ACTUAL_SUCCESSFUL_SOURCE_PROCESS_EXIT_REQUIRED")
    return barrier


def load_inner_target(task: str, *, source_barrier: Path) -> dict[str, np.ndarray]:
    _verify_source_barrier(source_barrier)
    prefix = load_pack(task, "inner_prefix", allow_inner=True)
    manifest, index = load_manifest(task), C.read(C.PRIVATE / INDEX_NAME)
    labels, offsets = [], []
    for bid in prefix["ids"].astype(str):
        entry = index["cells"][bid]
        path = _path(C.PRIVATE, entry["target"]["path"])
        receipt_path = _path(C.PRIVATE, entry["receipt"]["path"])
        C.require(C.sha(path) == entry["target"]["sha256"] and C.sha(receipt_path) == entry["receipt"]["sha256"],
                  "PRIVATE_INNER_BRIDGE_TARGET_CHANGED")
        labels.append(C.load_npz(path, TARGET_KEYS))
        metadata = C.read(receipt_path)["target"]
        origin = metadata["origin_processed_SOH100"]
        i = len(offsets)
        offsets.append(float(prefix["soh_real"][i, -1]) - float(origin) if origin is not None else np.nan)
    offsets = np.asarray(offsets, dtype=np.float64)
    return {**{name: np.stack([row[name] for row in labels]) for name in TARGET_KEYS},
            "ids": prefix["ids"], "domains": prefix["domains"], "origin_offset": offsets,
            "origin_offset_group": origin_groups(offsets, manifest["origin_offset_quantiles"])}
