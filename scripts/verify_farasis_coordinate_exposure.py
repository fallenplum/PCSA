"""Second vectorized exposure implementation on finished audit caches only.

No raw or RPT file is opened, and no existing reader/reducer/model is imported.
Public output contains discrepancies, counts and hashes, never observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/coordinate_events"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
RESULT = PUBLIC / "COORDINATE_EVENT_RESULT.json"
PREPARATION = PUBLIC / "COORDINATE_EVENT_PREPARATION.json"
OUTPUT = PUBLIC / "COORDINATE_EXPOSURE_RECOMPUTATION.json"
NOMINAL_AH = {"PA-b1": 73., "PA-b2": 73., "PA-b3": 73., "PB-b1": 76.,
              "PB-b2": 76., "PC-b1": 76., "PC-b2": 76., "PD": 84.}
FIELDS = ("positive_Ah", "negative_Ah", "absolute_Ah", "Eobs", "covered_seconds")
ATOL = 1e-8
RTOL = 1e-10


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite_float(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else np.nan
    except (TypeError, ValueError, OverflowError):
        return np.nan


def parse_time(value):
    """Independent UTC/naive microsecond ticks; never mix timezone awareness."""
    try:
        moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        aware = moment.tzinfo is not None and moment.utcoffset() is not None
        if aware:
            moment = moment.astimezone(timezone.utc)
            epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        else:
            epoch = datetime(1970, 1, 1)
        delta = moment - epoch
        ticks = delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds
        return ticks, aware, True
    except (TypeError, ValueError, OverflowError):
        return 0, False, False


def independent_exposure(stamps, currents, sources, nominal):
    """Vectorized eligible intervals, excluding an uncertain triggering record."""
    n = len(stamps)
    require(len(currents) == len(sources) == n and nominal > 0, "INVALID_EXPOSURE_CACHE_COLUMNS")
    parsed = [parse_time(value) for value in stamps]
    ticks = np.asarray([row[0] for row in parsed], dtype=np.int64)
    aware = np.asarray([row[1] for row in parsed], dtype=bool)
    valid = np.asarray([row[2] for row in parsed], dtype=bool)
    dt_us = np.diff(ticks)
    bad = ~valid
    if n > 1:
        bad[1:] |= (aware[1:] != aware[:-1]) | (dt_us <= 0)
    bad_indices = np.flatnonzero(bad)
    stop = int(bad_indices[0]) if len(bad_indices) else n
    # A finished audit cache must contain no rows after the triggering stop row.
    require(stop == n or stop == n - 1, "CACHE_HAS_UNCONSUMED_SUFFIX_AFTER_TIME_STOP")
    current = np.asarray([finite_float(v) for v in currents[:stop]], dtype=np.float64)
    source = [None if v is None else str(v) for v in sources[:stop]]
    dt = dt_us[:max(0, stop - 1)].astype(np.float64) / 1_000_000
    same = np.asarray([a is not None and b is not None and a == b for a, b in zip(source[:-1], source[1:])], dtype=bool)
    eligible = (dt > 0) & (dt <= 60.) & same & np.isfinite(current[:-1]) & np.isfinite(current[1:])
    left, right, duration = current[:-1][eligible], current[1:][eligible], dt[eligible]
    positive = (np.maximum(left, 0) + np.maximum(right, 0)) * duration / 7200
    negative = (np.maximum(-left, 0) + np.maximum(-right, 0)) * duration / 7200
    result = {"positive_Ah": float(np.sum(positive)), "negative_Ah": float(np.sum(negative)),
              "absolute_Ah": float(np.sum(positive + negative)),
              "Eobs": float(np.sum(positive + negative) / nominal), "covered_seconds": float(np.sum(duration))}
    counts = {"cached_rows": n, "valid_time_rows_before_stop": stop,
              "uncertain_trigger_rows_excluded_from_intervals": int(stop < n),
              "eligible_intervals": int(np.count_nonzero(eligible))}
    return result, counts


def verify():
    # This completion gate precedes every private RESULT or Arrow access.
    require(RESULT.is_file(), "WAIT_FOR_FINAL_COORDINATE_EVENT_RESULT")
    done, preparation = read(RESULT), read(PREPARATION)
    require(done.get("status") == "FIXED_SOURCE_COORDINATE_EVENT_AUDIT_FINISHED_NO_MODELLING"
            and done.get("cases_completed") == 10 and len(done.get("cases", {})) == 10,
            "ALL_TEN_COORDINATE_CASES_MUST_FINISH")
    require(done.get("identity") == preparation.get("identity") and done.get("optimizer_updates") == 0
            and done.get("model_samples_created") == 0 and done.get("sealed_values_read") == 0,
            "COORDINATE_IDENTITY_OR_ZERO_TRAINING_CONTRACT_CHANGED")
    require(not OUTPUT.exists(), "EXPOSURE_RECOMPUTATION_ALREADY_EXISTS")
    prepared_path = PRIVATE / "PREPARED.json"
    require(sha(prepared_path) == preparation["private_preparation_sha256"], "COORDINATE_PREPARATION_HASH_CHANGED")
    prepared = read(prepared_path)
    require(prepared.get("identity") == done["identity"] and len(prepared.get("cases", [])) == 10,
            "FIXED_TEN_SOURCE_PREPARATION_CHANGED")
    require({c["case"] for c in prepared["cases"]} == set(done["cases"]), "COMPLETED_CASE_REGISTRY_CHANGED")
    import pyarrow as pa
    maximum = {field: 0. for field in FIELDS}
    per_case = []
    inputs = {"final_result": sha(RESULT), "preparation_receipt": sha(PREPARATION),
              "private_preparation": sha(prepared_path)}
    available, unavailable = 0, 0
    for ordinal, case in enumerate(prepared["cases"], 1):
        require(case["record"]["mapping"]["audit_role"] == "source", "ONLY_FIXED_SOURCE_CACHE_REPLAY_ALLOWED")
        alias = case["case"]
        require(Path(alias).name == alias and not any(c in alias for c in ("/", "\\", ":")), "INVALID_CASE_CACHE_PATH")
        receipt = done["cases"][alias]
        result_path = PRIVATE / alias / "RESULT.json"
        require(sha(result_path) == receipt["result_sha256"], "COMPLETED_PRIVATE_RESULT_HASH_CHANGED")
        result = read(result_path)
        require(result.get("source_role_only") is True and result.get("optimizer_updates") == 0,
                "PRIVATE_CASE_ROLE_OR_BUDGET_CHANGED")
        inputs[f"case_result_{ordinal:02}"] = sha(result_path)
        summary = result["summary"]
        cache_path = PRIVATE / alias / "sensor_prefix.arrow"
        if result["sensor_cache_sha256"] is None:
            require(receipt["sensor_cache_sha256"] is None and not cache_path.exists()
                    and summary["rows_examined"] == 0 and summary["status"].startswith("PARTIAL"),
                    "MISSING_CACHE_NOT_EXPLAINED_BY_ZERO_ROW_PARTIAL")
            unavailable += 1
            per_case.append({"result_sha256": sha(result_path), "status": "UNAVAILABLE_NO_CACHE_ZERO_ROW_PARTIAL",
                             "cached_rows": 0})
            continue
        expected = result["sensor_cache_sha256"]
        require(expected == receipt["sensor_cache_sha256"] == sha(cache_path), "COMPLETED_ARROW_CACHE_HASH_CHANGED")
        inputs[f"sensor_cache_{ordinal:02}"] = expected
        stamps, currents, sources = [], [], []
        with pa.memory_map(str(cache_path), "r") as stream:
            reader = pa.ipc.open_file(stream)
            for index in range(reader.num_record_batches):
                batch = reader.get_batch(index)
                require(all(name in batch.schema.names for name in ("time_stamp", "current (A)", "source")),
                        "EXPOSURE_CACHE_REQUIRED_COLUMNS_MISSING")
                stamps.extend(batch.column(batch.schema.get_field_index("time_stamp")).to_pylist())
                currents.extend(batch.column(batch.schema.get_field_index("current (A)")).to_pylist())
                sources.extend(batch.column(batch.schema.get_field_index("source")).to_pylist())
        nominal = NOMINAL_AH[case["record"]["mapping"]["cell_type"]]
        computed, counts = independent_exposure(stamps, currents, sources, nominal)
        require(counts["cached_rows"] == summary["rows_examined"] == result["read_ledger"]["rows_cached"],
                "COMPLETED_CACHE_ROW_COUNT_MISMATCH")
        differences = {}
        for field in FIELDS:
            original = float(summary[field])
            require(math.isfinite(original) and math.isclose(computed[field], original, abs_tol=ATOL, rel_tol=RTOL),
                    "SECOND_IMPLEMENTATION_EXPOSURE_MISMATCH")
            differences[field] = abs(computed[field] - original)
            maximum[field] = max(maximum[field], differences[field])
        available += 1
        per_case.append({"status": "PASS", "result_sha256": sha(result_path), "sensor_cache_sha256": expected,
                         **counts, "absolute_differences": differences})
    report = {"status": "PASS" if available == 10 else "PASS_AVAILABLE_CACHES_ONLY",
              "scope": "SECOND_NUMPY_INTEGRAL_IMPLEMENTATION_FINISHED_SOURCE_AUDIT_CACHES_ONLY",
              "script_sha256": sha(__file__), "source_cases_completed": 10,
              "cases_recomputed": available, "cases_unavailable": unavailable,
              "maximum_absolute_differences": maximum, "absolute_tolerance": ATOL, "relative_tolerance": RTOL,
              "input_sha256": inputs, "cases": per_case,
              "raw_or_RPT_original_files_reopened": 0, "predictor_fits": 0, "model_forward_calls": 0,
              "optimizer_updates": 0, "author_EFC_or_event_completion_certified": False,
              "scope_note": "Independent vectorized integration only; prior event replay uses the same EventReducer. Audit rows and block boundaries do not establish model features or a prediction cutoff."}
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(OUTPUT)
    return {"status": report["status"], "cases_recomputed": available, "cases_unavailable": unavailable,
            "maximum_absolute_differences": maximum, "output_sha256": sha(OUTPUT), "optimizer_updates": 0}


def self_test():
    stamps = ["2020-01-01T00:00:00", "2020-01-01T00:00:30", "2020-01-01T00:01:00",
              "2020-01-01T00:01:30", "2020-01-01T00:03:00", "2020-01-01T00:03:30", "invalid"]
    actual, counts = independent_exposure(stamps, [73, 73, 73, -73, -73, -73, 999999],
                                         ["A", "A", "B", "B", "B", "B", "B"], 73.)
    # 30s positive, source-boundary interval excluded, 30s sign-change,
    # 90s gap excluded, 30s negative; the invalid triggering row contributes 0.
    require(math.isclose(actual["positive_Ah"], 73 * 45 / 3600, abs_tol=1e-12)
            and math.isclose(actual["negative_Ah"], 73 * 45 / 3600, abs_tol=1e-12)
            and math.isclose(actual["Eobs"], 90 / 3600, abs_tol=1e-12)
            and actual["covered_seconds"] == 90 and counts["uncertain_trigger_rows_excluded_from_intervals"] == 1,
            "ARTIFICIAL_UNIT_GAP_SOURCE_STOP_CALCULATION_FAILED")
    return {"self_test": "PASS", "hand_calculated_cases": 1, "real_cache_rows_read": 0, "optimizer_updates": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_test() if args.self_test else verify(), ensure_ascii=False))
