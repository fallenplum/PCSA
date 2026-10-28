"""Authenticated once-per-cell observation census; never loads model outputs.

The supplied whole PKL is deserialised, including future bytes. All provided
records are classified for endpoint evidence. No VIQ resampling is performed.
The scalar target origin below establishes current-product consistency only.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import pickle
import traceback

import numpy as np

from . import common as c
from .observation import classify_record
from scripts.causal_delta_bridge.legacy_c_primitives import RoleRegistry

ORIGIN = {"absent": 0, "current_record_local_consistency": 1,
          "cleaned_from_supported": 2, "copied_without_capacity": 3,
          "interpolated": 4, "explicitly_synthetic": 5, "unknown": 6}
SEMANTICS = {"unclear": 0, "reference_capacity": 1, "operational_capacity_proxy": 2}
MAX_CYCLE = 5000


def _now():
    return datetime.now(timezone.utc).isoformat()


def _stat(path):
    value = Path(path).stat()
    return {"size": value.st_size, "mtime_ns": value.st_mtime_ns}


class HashingReader:
    """Hash precisely the bytes consumed by pickle and any subsequent tail."""
    def __init__(self, stream):
        self.stream, self.digest, self.bytes = stream, hashlib.sha256(), 0

    def _add(self, value):
        self.digest.update(value); self.bytes += len(value)
        return value

    def read(self, size=-1):
        return self._add(self.stream.read(size))

    def readline(self, size=-1):
        return self._add(self.stream.readline(size))

    def readinto(self, buffer):
        n = self.stream.readinto(buffer)
        if n:
            self._add(memoryview(buffer)[:n])
        return n


def _read_pickle(path, expected_sha):
    before = _stat(path)
    with Path(path).open("rb") as stream:
        reader = HashingReader(stream)
        value = pickle.load(reader)
        stop_bytes = reader.bytes
        while reader.read(4 * 1024 * 1024):
            pass
    c.require(before == _stat(path), "SOURCE_CHANGED_DURING_DESERIALISATION")
    c.require(reader.bytes == before["size"], "WHOLE_FILE_BYTE_COUNT_MISMATCH")
    c.require(reader.digest.hexdigest() == expected_sha, "FROZEN_SOURCE_FILE_SHA_CHANGED")
    return value, {"stat": before, "whole_file_sha256": expected_sha,
                   "bytes_hashed": reader.bytes, "bytes_after_pickle_stop": reader.bytes-stop_bytes,
                   "whole_pickle_future_bytes_deserialised": True}


def _safe_path(root, relative):
    root = Path(root).resolve(); path = Path(relative)
    c.require(not path.is_absolute() and ".." not in path.parts, "RELATIVE_ARTIFACT_PATH_REQUIRED")
    result = (root / path).resolve()
    c.require(result.is_relative_to(root), "ARTIFACT_PATH_ESCAPES_ROOT")
    return result


def _authenticated(root, record):
    result = _safe_path(root, record["path"])
    c.require(c.sha(result) == record["sha256"], "OLD_PRIVATE_ARTIFACT_CHANGED")
    return result


def _cycle(value):
    c.require(not isinstance(value, (bool, np.bool_)), "BOOLEAN_CYCLE_NOT_ALLOWED")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise RuntimeError("UNREADABLE_EXPLICIT_PROVIDED_CYCLE") from exc
    c.require(np.isfinite(number) and number > 0 and number == np.floor(number),
              "POSITIVE_EXACT_INTEGER_PROVIDED_CYCLE_REQUIRED")
    return int(number)


def _encode(value):
    return (np.float32(value) - np.float32(.8)) / np.float32(.2)


def endpoint_summary(observations, *, legacy_last_cycle, legacy_last_value,
                     legacy_target_present):
    """Summarise complete provided-record evidence without creating labels."""
    observations = sorted(observations, key=lambda item: item["cycle"])
    valid = [r for r in observations if r["capacity_state"] == 1]
    below = [r for r in valid if r["record_local_capacity_ratio"] <= .8]
    first = below[0] if below else None
    previous = ([r for r in valid if r["cycle"] < first["cycle"] and
                 r["record_local_capacity_ratio"] > .8] if first else [])
    previous = previous[-1] if previous else None
    recovered = [r for r in valid if first is not None and r["cycle"] > first["cycle"]
                 and r["record_local_capacity_ratio"] > .8]
    legacy = next((r for r in observations if r["cycle"] == legacy_last_cycle), None)
    state = {0: "missing", 1: "supported", 2: "invalid", 3: "uncertain"}[
        0 if legacy is None else legacy["capacity_state"]]
    local = None if legacy is None else legacy["record_local_capacity_ratio"]
    status = "endpoint_definition_unknown"
    if legacy_last_cycle is not None and legacy_last_cycle > MAX_CYCLE:
        status = "beyond_fixed_query_range"
    elif state == "invalid":
        status = "legacy_stop_at_invalid_record"
    elif (first is not None and first["cycle"] == legacy_last_cycle and state == "supported"
          and legacy_last_value is not None and legacy_last_value <= .8
          and local is not None and local <= .8 and not recovered):
        # This is an observed proxy crossing; no certified physical EOL follows.
        status = "supported_threshold_crossing"
    elif (first is None and state == "supported" and legacy_last_value is not None
          and legacy_last_value > .8 and observations
          and legacy_last_cycle == observations[-1]["cycle"]):
        status = "data_stop_before_observed_crossing"
    crossing = ("supported_record_local_crossing_with_later_recovery" if recovered else
                "supported_record_local_crossing_observed" if first else
                "no_crossing_among_supported_provided_observations")
    interval = ([previous["cycle"], first["cycle"]] if first and previous and
                first["cycle"] - previous["cycle"] > 1 else None)
    endpoint = {
        "status": status, "legacy_last_cycle": legacy_last_cycle,
        "legacy_processed_last_value": legacy_last_value,
        "legacy_endpoint_capacity_state": state,
        "legacy_endpoint_record_local_capacity_ratio": local,
        "observed_crossing_status": crossing,
        "first_supported_record_local_crossing_cycle": None if first is None else first["cycle"],
        "first_supported_crossing_native_ratio": None if first is None else first["record_local_capacity_ratio"],
        "previous_supported_above_cycle": None if previous is None else previous["cycle"],
        "crossing_interval": interval,
        "supported_above_after_first_cross_count": len(recovered),
        "supported_below_point8_within_fixed_range": sum(r["cycle"] <= MAX_CYCLE for r in below),
        "supported_below_point8_beyond_fixed_range": sum(r["cycle"] > MAX_CYCLE for r in below),
        "threshold_basis": "first_supported_record_local_operational_capacity_proxy_le_0.8_no_monotonicity",
        "threshold_observation_scope": "all_provided_records_including_beyond_5000",
        "complete_80_percent_EOL_certified": False,
        "independent_right_censoring_certified": False,
    }
    after = [r for r in observations if legacy_last_cycle is not None and r["cycle"] > legacy_last_cycle]
    def counts(rows):
        values = Counter(r["capacity_state"] for r in rows)
        return {"records": len(rows), "supported": values[1], "invalid": values[2], "uncertain": values[3]}
    within = [r for r in after if r["cycle"] <= MAX_CYCLE]
    beyond = [r for r in after if r["cycle"] > MAX_CYCLE]
    candidate = [r["cycle"] for r in within if r["capacity_state"] == 1
                 and r["cycle"] > 100 and not legacy_target_present[r["cycle"]-1]]
    queries = set(map(int, c.query_cycles()))
    query = [cycle for cycle in candidate if cycle in queries]
    post = {"within_fixed_query_range": counts(within), "beyond_fixed_query_range": counts(beyond),
            "recoverable_dense_candidate_count": len(candidate),
            "recoverable_query_candidate_count": len(query),
            "recoverable_dense_candidate_cycles": candidate,
            "recoverable_query_candidate_cycles": query,
            "candidates_are_not_restored_labels": True}
    return endpoint, post


def _classify_cell(raw, processed, legacy, receipt, *, config):
    records = raw.get("cycle_data")
    c.require(isinstance(records, (list, tuple)), "EXPLICIT_PROVIDED_RECORD_LIST_REQUIRED")
    try:
        nominal = raw.get("nominal_capacity_in_Ah")
        interval = np.asarray(raw.get("SOC_interval"), dtype=np.float64)
        dod = float(interval[1] - interval[0]) if interval.shape == (2,) else None
    except (ValueError, TypeError, OverflowError):
        nominal, dod = raw.get("nominal_capacity_in_Ah"), None
    cycles = [_cycle(record.get("cycle_number")) for record in records]
    c.require(len(cycles) == len(set(cycles)), "PROVIDED_CYCLE_COORDINATE_NOT_UNIQUE")
    c.require(all(a < b for a, b in zip(cycles, cycles[1:])), "PROVIDED_CYCLES_NOT_STRICTLY_ORDERED")
    present = np.asarray(legacy["processed_ordinal_index"]) >= 0
    shape = (MAX_CYCLE,)
    c.require(present.shape == shape, "LEGACY_DENSE_TARGET_SHAPE_CHANGED")
    arrays = {"capacity_state": np.zeros(shape, dtype=np.uint8),
              "coordinate_present": np.zeros(shape, dtype=bool),
              "target_value_origin": np.where(present, ORIGIN["unknown"], ORIGIN["absent"]).astype(np.uint8),
              "measurement_semantics": np.zeros(shape, dtype=np.uint8),
              "legacy_target_present": present,
              "legacy_target_value": np.asarray(legacy["target_encoded"]) * np.float32(.2) + np.float32(.8),
              "record_local_capacity_ratio": np.full(shape, np.nan, dtype=np.float64)}
    arrays["legacy_target_value"][~present] = np.nan
    # Authentic processed coordinates establish exact source values; dense decoded
    # values above are replaced to avoid treating inverse-rounding as provenance.
    pc = np.asarray(processed["cycle_numbers"])
    ps = np.asarray(processed["SOH"], dtype=np.float32)
    c.require(pc.ndim == ps.ndim == 1 and len(pc) == len(ps), "PROCESSED_COORDINATE_VALUE_SHAPE")
    pc = np.asarray([_cycle(x) for x in pc], dtype=np.int64)
    c.require(len(pc) == len(set(pc.tolist())), "PROCESSED_COORDINATES_NOT_UNIQUE")
    original = np.asarray(processed.get("SOH_original", []), dtype=np.float32)
    original_ok = original.shape == ps.shape
    for ordinal, cycle in enumerate(pc):
        if cycle <= MAX_CYCLE:
            at = cycle - 1
            c.require(present[at] and int(legacy["processed_ordinal_index"][at]) == ordinal,
                      "OLD_BRIDGE_PROCESSED_JOIN_CHANGED")
            old = legacy["target_encoded"][at]
            c.require((np.isnan(old) and np.isnan(ps[ordinal])) or old == _encode(ps[ordinal]),
                      "OLD_BRIDGE_PROCESSED_VALUE_CHANGED")
            arrays["legacy_target_value"][at] = ps[ordinal]
    observations, reasons = [], Counter()
    origin_counts = Counter()
    for cycle, record in zip(cycles, records):
        result = classify_record(record, nominal, dod, config=config)
        reasons[result["reason"]] += 1
        item = {"cycle": cycle, **result}
        observations.append(item)
        if cycle > MAX_CYCLE:
            continue
        at = cycle - 1
        arrays["coordinate_present"][at] = True
        arrays["capacity_state"][at] = result["capacity_state"]
        arrays["measurement_semantics"][at] = SEMANTICS[result["measurement_semantics"]]
        ratio = result["record_local_capacity_ratio"]
        if ratio is not None:
            arrays["record_local_capacity_ratio"][at] = ratio
            if present[at]:
                ordinal = int(legacy["processed_ordinal_index"][at])
                if legacy["target_encoded"][at] == _encode(ratio):
                    arrays["target_value_origin"][at] = ORIGIN["current_record_local_consistency"]
                elif (result["capacity_state"] == 1 and original_ok
                      and original[ordinal] != ps[ordinal] and np.isfinite(original[ordinal])
                      and _encode(original[ordinal]) == _encode(ratio)):
                    arrays["target_value_origin"][at] = ORIGIN["cleaned_from_supported"]
        if present[at]:
            origin_counts[str(int(arrays["target_value_origin"][at]))] += 1
    c.require(np.array_equal(arrays["coordinate_present"], legacy["raw_coordinate_support"]),
              "OLD_RAW_CANONICAL_COORDINATES_CHANGED")
    c.require(not np.any(legacy["target_mask"] & (arrays["capacity_state"] == 0)),
              "LEGACY_SCORED_TARGET_HAS_NO_OBSERVATION_CLASSIFICATION")
    last_cycle = receipt["target"]["legacy_last_supplied_cycle"]
    last_value = receipt["target"]["legacy_last_soh"]
    endpoint, post = endpoint_summary(observations, legacy_last_cycle=last_cycle,
                                      legacy_last_value=last_value, legacy_target_present=present)
    state = arrays["capacity_state"]
    old = np.asarray(legacy["target_mask"], dtype=bool)
    summary = {"provided_records": len(records), "last_provided_cycle": cycles[-1] if cycles else None,
               "record_state_counts_all_provided": dict(Counter(r["capacity_observation_state"] for r in observations)),
               "reason_counts_all_provided": dict(reasons),
               "legacy_score_state_counts": {name: int(np.sum(old & (state == code)))
                                             for name, code in c.STATE.items()},
               "legacy_target_origin_counts_with_coordinate": dict(origin_counts),
               "endpoint": endpoint, "post_terminal": post,
               "static_denominator": {"nominal_Ah": float(nominal) if nominal is not None else None,
                                      "DoD": dod, "not_fitted_from_future": True},
               "current_product_value_agreement_certifies_historical_processing": False,
               "new_target_labels_created": 0, "new_VIQ_resampling": 0}
    return arrays, summary


def _scan_lock(rules, manifest_path, audit_path, role_lock_path):
    code = {str(path.relative_to(c.ROOT)).replace("\\", "/"): c.sha(path) for path in (
        Path(__file__), c.ROOT / "scripts/target_observation_validity/observation.py",
        c.ROOT / "scripts/target_observation_validity/common.py")}
    identity = {"version": "OBSERVATION_CENSUS_EXECUTION_V1", "rules_sha256": c.sha(c.REPORT / "OBSERVATION_RULES_V1.json"),
                "code_sha256": code, "old_P0_manifest_sha256": c.sha(manifest_path),
                "old_alignment_audit_sha256": c.sha(audit_path), "source_role_lock_sha256": c.sha(role_lock_path),
                "origin_codes": ORIGIN, "semantics_codes": SEMANTICS,
                "coordinate_rule": "exact_positive_integer_provided_cycle_unique_strict_order_no_row_join",
                "origin_rule": "FP32_encoded_current_value_agreement_only_not_historical_provenance;unknown_otherwise",
                "measurement_rule": "frozen_V1_classify_record_all_provided_records;no_resampling",
                "raw_read_rule": "once_whole_pickle_with_streaming_whole_file_SHA_including_trailing_bytes",
                "resume_rule": "execution_lock_and_receipt_artifact_SHA_source_stat_and_frozen_SHA_binding",
                "classification_config": rules["classification_config"],
                "new_neural_fits": 0, "optimizer_updates": 0, "outer_scoring": False}
    path = c.PRIVATE / "SCAN_EXECUTION_LOCK.json"
    if path.exists():
        old = c.read(path)
        c.require({k: v for k, v in old.items() if k != "frozen_at_utc"} == identity,
                  "SCAN_EXECUTION_LOCK_CHANGED_REPAIR_RECORD_REQUIRED")
    else:
        c.write(path, {**identity, "frozen_at_utc": _now()}, exclusive=True)
    return c.sha(path)


def _ledger(event):
    path = c.PRIVATE / "SCAN_LEDGER.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"utc": _now(), **event}, ensure_ascii=False, allow_nan=False)+"\n")


def run_census():
    """Complete/resume all registered cells with durable per-cell receipts."""
    rules = c.verify_rule_lock()
    manifest_path = c.OLD_PRIVATE / "P0_DATA_MANIFEST.json"
    audit_path = c.OLD_PRIVATE / "P0_TARGET_ALIGNMENT_AUDIT.json"
    role_lock_path = c.C_DATA.parents[1] / "configs/N46_E02_EXECUTION_LOCK.json"
    manifest, audit = c.read(manifest_path), c.read(audit_path)
    c.require(len(manifest["cells"]) == 576, "REGISTERED_576_CELL_COHORT_REQUIRED")
    c.require(c.sha(audit_path) == manifest["source_identities"]["target_alignment_audit_sha256"],
              "OLD_ALIGNMENT_AUDIT_CHANGED")
    c.require(c.sha(role_lock_path) == manifest["source_identities"]["role_lock_sha256"],
              "OLD_SOURCE_ROLE_LOCK_CHANGED")
    registry = RoleRegistry.from_file(role_lock_path)
    alignment = {row["battery_id"]: row for row in audit["records"]}
    c.require(set(alignment) == set(manifest["cells"]), "SOURCE_ALIGNMENT_COHORT_CHANGED")
    lock_sha = _scan_lock(rules, manifest_path, audit_path, role_lock_path)
    index = {"status": "RUNNING", "rules_sha256": c.sha(c.REPORT / "OBSERVATION_RULES_V1.json"),
             "scan_execution_lock_sha256": lock_sha, "old_P0_manifest_sha256": c.sha(manifest_path),
             "cells": {}, "failed": [], "new_neural_fits": 0, "optimizer_updates": 0,
             "outer_scoring": False}
    public = {"domain_counts": {}, "provided_record_counts": {}, "legacy_score_state_counts": {},
              "endpoint_status_counts": {}, "post_terminal_candidates": {"dense": 0, "query": 0}}
    _ledger({"event": "CENSUS_STARTED_OR_RESUMED", "lock_sha256": lock_sha})
    for number, (bid, cell) in enumerate(sorted(manifest["cells"].items()), 1):
        key = cell["key"]; directory = c.PRIVATE / "cells" / key
        summary_path, capacity_path = directory / "summary.json", directory / "capacity.npz"
        try:
            old_receipt_path = _authenticated(c.OLD_PRIVATE, cell["receipt"])
            receipt = c.read(old_receipt_path); align = alignment[bid]
            role = receipt["source_role"]
            c.require(role == {"task": align["first_legal_source_context"], "role": align["source_role"]},
                      "LEGAL_SOURCE_ROLE_TRACE_CHANGED")
            registry.assert_access(role["task"], role["role"], bid, purpose="source_future")
            raw_path = Path(receipt["raw_path_private"])
            expected_raw = receipt["source_hashes"]["raw_file_declared_in_C_receipt"]
            source_identity = {"old_receipt_sha256": cell["receipt"]["sha256"],
                               "raw_sha256": expected_raw, "raw_stat": _stat(raw_path),
                               "processed_sha256": align["processed_file_sha256"],
                               "old_target_sha256": cell["target"]["sha256"]}
            if summary_path.exists():
                summary = c.read(summary_path)
                c.require(summary["status"] == "COMPLETE" and summary["scan_execution_lock_sha256"] == lock_sha
                          and summary["source_identity"] == source_identity,
                          "CACHED_CELL_IDENTITY_CHANGED_REQUIRES_REPAIR_RECORD")
                c.require(c.sha(capacity_path) == summary["capacity_npz_sha256"], "CACHED_CAPACITY_SHA_CHANGED")
                c.require(c.sha(c.ROOT.parent / align["processed_relative_path"]) == align["processed_file_sha256"],
                          "CACHED_PROCESSED_SOURCE_CHANGED")
                _ledger({"event": "CELL_CACHE_VERIFIED", "cell_key": key, "ordinal": number})
            else:
                _ledger({"event": "CELL_STARTED", "cell_key": key, "ordinal": number})
                raw, raw_io = _read_pickle(raw_path, expected_raw)
                processed, processed_io = _read_pickle(c.ROOT.parent / align["processed_relative_path"],
                                                       align["processed_file_sha256"])
                legacy = c.load_npz(_authenticated(c.OLD_PRIVATE, cell["target"]))
                arrays, result = _classify_cell(raw, processed, legacy, receipt, config=rules["classification_config"])
                c.save_npz(capacity_path, **arrays)
                summary = {"status": "COMPLETE", "battery_id": bid, "domain": cell["domain"],
                           "key": key, "scan_execution_lock_sha256": lock_sha,
                           "rules_sha256": index["rules_sha256"], "source_identity": source_identity,
                           "source_role": role, "raw_io": raw_io, "processed_io": processed_io,
                           "capacity_npz_sha256": c.sha(capacity_path), **result}
                c.write(summary_path, summary)
                _ledger({"event": "CELL_COMPLETE", "cell_key": key, "ordinal": number})
                del raw, processed, legacy, arrays
                gc.collect()
            index["cells"][bid] = {"key": key,
                "capacity_npz": {"path": str(capacity_path.relative_to(c.PRIVATE)).replace("\\", "/"),
                                 "sha256": summary["capacity_npz_sha256"]},
                "summary": {"path": str(summary_path.relative_to(c.PRIVATE)).replace("\\", "/"),
                            "sha256": c.sha(summary_path)}}
            domain = cell["domain"]
            public["domain_counts"][domain] = public["domain_counts"].get(domain, 0)+1
            public["provided_record_counts"][domain] = public["provided_record_counts"].get(domain, 0)+summary["provided_records"]
            for name, count in summary["legacy_score_state_counts"].items():
                public["legacy_score_state_counts"].setdefault(domain, {}).setdefault(name, 0)
                public["legacy_score_state_counts"][domain][name] += count
            status = summary["endpoint"]["status"]
            public["endpoint_status_counts"].setdefault(domain, {}).setdefault(status, 0)
            public["endpoint_status_counts"][domain][status] += 1
            for label in ("dense", "query"):
                public["post_terminal_candidates"][label] += summary["post_terminal"]["recoverable_"+label+"_candidate_count"]
        except Exception as exc:
            index["failed"].append({"cell_key": key, "ordinal": number, "error_type": type(exc).__name__, "error": str(exc)})
            _ledger({"event": "CELL_FAILED", "cell_key": key, "ordinal": number,
                     "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
            c.write(c.PRIVATE / "CENSUS_INDEX.json", index)
            raise
        c.write(c.PRIVATE / "CENSUS_INDEX.json", index)
        if number % 10 == 0 or number == 576:
            print(json.dumps({"census_cells_complete": number, "registered_cells": 576,
                              "new_neural_fits": 0, "optimizer_updates": 0}), flush=True)
    index["status"] = "COMPLETE"; index["completed_at_utc"] = _now()
    c.write(c.PRIVATE / "CENSUS_INDEX.json", index)
    public.update(status="COMPLETE", cells=576, rules_sha256=index["rules_sha256"],
                  scan_execution_lock_sha256=lock_sha, census_index_sha256=c.sha(c.PRIVATE / "CENSUS_INDEX.json"),
                  new_neural_fits=0, optimizer_updates=0, outer_scoring=False,
                  whole_provided_pickles_deserialised=True, new_VIQ_resampling=0,
                  recoverable_candidates_are_not_new_target_labels=True)
    c.write(c.PUBLIC / "OBSERVATION_CENSUS_AGGREGATES.json", public)
    _ledger({"event": "CENSUS_COMPLETE", "lock_sha256": lock_sha, "cells": 576})
    return public
