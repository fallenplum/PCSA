"""Canonical provided-cycle 1--100 inputs using pinned C record primitives.

Only selected record values enter arithmetic.  A first out-of-prefix cycle
number is a boundary marker; its VIQ/capacity/time values and all later records
are not read.  This is a supplied-product dependency statement, not a claim
about instrument-level processing or physical-cycle numbering upstream.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import legacy_c_primitives as legacy


LEGACY_C_COMMIT = "921a87d59ee269ad5fd4f47b1802ba434865ec06"
LEGACY_C_SHA256 = "da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817"
K, PHASES, CHANNELS, POINTS = 100, 2, 3, 150


class PrefixContractError(ValueError):
    """An explicit prefix definition cannot be applied without guessing."""


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise PrefixContractError(message)


def verify_pinned_primitives() -> None:
    path = Path(legacy.__file__).resolve()
    _require(hashlib.sha256(path.read_bytes()).hexdigest() == LEGACY_C_SHA256,
             "PINNED_C_RECORD_PRIMITIVES_CHANGED")


def _cycle(value: Any) -> int:
    _require(not isinstance(value, (bool, np.bool_)), "BOOLEAN_CYCLE_NUMBER")
    _require(isinstance(value, (int, float, np.integer, np.floating)),
             "NON_NUMERIC_CYCLE_NUMBER_NO_GUESSED_CONVERSION")
    _require(bool(np.isfinite(value)) and float(value).is_integer(),
             "NON_INTEGER_CYCLE_NUMBER")
    number = int(value)
    _require(number > 0, "NONPOSITIVE_CYCLE_NUMBER_NO_ZERO_BASE_INFERENCE")
    return number


def _empty_arrays() -> dict[str, np.ndarray]:
    return {
        "RAW": np.zeros((K, PHASES, CHANNELS, POINTS), np.float32),
        "point_mask": np.zeros((K, PHASES, POINTS), bool),
        "soh_real": np.zeros(K, np.float32), "soh_mask": np.zeros(K, bool),
        "anchor_encoded": np.asarray(0., np.float32),
        "canonical_cycles": np.arange(1, K + 1, dtype=np.int64),
        "source_record_index": np.full(K, -1, np.int32),
        "supplied_cycle_number": np.zeros(K, np.int64),
        "left": np.full((K, PHASES, POINTS), -1, np.int32),
        "right": np.full((K, PHASES, POINTS), -1, np.int32),
        "weight": np.zeros((K, PHASES, POINTS), np.float32),
        "grid_time": np.zeros((K, PHASES, POINTS), np.float64),
        "soh_capacity_index": np.full(K, -1, np.int32),
    }


def _information(arrays: Mapping[str, np.ndarray], nominal: float, dod: float) -> dict[str, Any]:
    return {
        "eligible": bool(arrays["soh_mask"][-1]),
        "reason": "ELIGIBLE" if arrays["soh_mask"][-1] else "MISSING_OR_INVALID_SOH100",
        "coordinate_semantics": "positive_integer_supplied_product_cycle_number_no_physical_cycle_certification",
        "cutoff_cycle": K, "selected_record_count": int((arrays["source_record_index"] >= 0).sum()),
        "missing_canonical_slots": (np.flatnonzero(arrays["source_record_index"] < 0) + 1).tolist(),
        "invalid_soh_slots": (np.flatnonzero(~arrays["soh_mask"]) + 1).tolist(),
        "anchor_source_record_index": int(arrays["source_record_index"][-1]),
        "nominal_capacity_Ah": nominal, "DoD": dod,
        "denominator": "static_supplied_nominal_capacity_Ah_times_SOC_interval_difference",
        "out_of_prefix_numeric_values_used": False, "future_length_or_endpoint_used": False,
        "point_trace_source": "original_within_record_sample_indices",
        "legacy_record_primitives_sha256": LEGACY_C_SHA256,
    }


def build_prefix(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``arrays`` and non-identifying eligibility/provenance metadata.

    Missing canonical slots remain missing.  No record after the cutoff is
    substituted.  The primitive's strict record-local SOH validation remains
    unchanged, but invalid historical SOH is masked instead of deleting all
    other legal history; an invalid/missing SOH100 makes this battery ineligible.
    """
    verify_pinned_primitives()
    _require(isinstance(raw, Mapping), "RAW_PRODUCT_MAPPING_REQUIRED")
    sequence = raw.get("cycle_data")
    _require(isinstance(sequence, (list, tuple)), "EXPLICIT_ORDERED_RECORD_LIST_REQUIRED")
    metadata = {name: raw[name] for name in legacy.METADATA_FIELDS if name in raw}
    nominal, dod = legacy.nominal_capacity_and_dod(legacy.PrefixRecords(metadata, (), np.empty(0, np.int64), K))

    arrays = _empty_arrays()
    previous, selected = 0, 0
    for record_index, record in enumerate(sequence):
        _require(isinstance(record, Mapping), "OBSERVED_RECORD_MAPPING_REQUIRED")
        number = _cycle(record.get("cycle_number"))
        if number > K:
            # No tail numeric field, tail length, endpoint or label is inspected.
            break
        _require(number > previous, "DUPLICATE_OR_NONINCREASING_PREFIX_CYCLE")
        previous = number
        slot = number - 1
        arrays["source_record_index"][slot] = record_index
        arrays["supplied_cycle_number"][slot] = number
        soh, valid_soh, capacity_index = legacy.record_soh(record, nominal * dod)
        if valid_soh:
            converted = np.float32(soh)
            _require(bool(np.isfinite(converted)), "NONFINITE_FLOAT32_OBSERVED_SOH")
            arrays["soh_real"][slot] = converted
            arrays["soh_mask"][slot] = True
        arrays["soh_capacity_index"][slot] = capacity_index
        observed = legacy.resample_record(record, nominal)
        point = np.asarray(observed["point_valid"], dtype=bool)
        values = np.asarray(observed["RAW"], dtype=np.float32)
        _require(np.isfinite(values[np.broadcast_to(point[:, None, :], values.shape)]).all(),
                 "NONFINITE_RESAMPLED_VALID_RAW")
        arrays["RAW"][slot] = np.where(point[:, None, :], values, np.float32(0))
        arrays["point_mask"][slot] = point
        for name in ("left", "right", "weight", "grid_time"):
            arrays[name][slot] = observed[name]
        selected += 1
    eligible = bool(arrays["soh_mask"][-1])
    if eligible:
        arrays["anchor_encoded"] = np.asarray(
            (arrays["soh_real"][-1] - np.float32(.8)) / np.float32(.2), np.float32)
    return {"arrays": arrays, "metadata": _information(arrays, nominal, dod)}


def build_prefix_from_c_cache(cache_arrays: Mapping[str, np.ndarray], receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Reindex pinned unstandardized record-local C results, never refit them.

    The caller authenticates cache/receipt/raw SHA and fixed-commit provenance.
    Whole cached arrays may already materialize >100 supplied-cycle slots; only
    selected <=100 values are validated or enter prefix arithmetic.  This entry
    never certifies upstream instrument processing or calls an old task scaler.
    """
    verify_pinned_primitives()
    coordinates = receipt.get("supplied_record_coordinates", {})
    supplied = coordinates.get("supplied_cycle_number", [])
    record_index = coordinates.get("record_index_zero_based", [])
    _require(len(supplied) == K and list(record_index) == list(range(K)), "EXACT_C_FIRST100_RECORD_COORDINATES_REQUIRED")
    cycles = np.asarray([_cycle(value) for value in supplied], np.int64)
    _require(bool((np.diff(cycles) > 0).all()), "DUPLICATE_OR_NONINCREASING_C_CACHE_CYCLE")
    _require(receipt.get("downstream_prefix_only") is True and receipt.get("nominal_override_applied") is False,
             "PINNED_C_CACHE_PROVENANCE_REQUIRED")
    nominal, dod = float(receipt["nominal_capacity_Ah"]), float(receipt["DoD"])
    _require(np.isfinite(nominal) and nominal > 0 and np.isfinite(dod) and 0 < dod <= 1,
             "VALID_STATIC_CAPACITY_AND_DOD_REQUIRED")
    shapes = {"RAW": (K, PHASES, CHANNELS, POINTS), "point_valid": (K, PHASES, POINTS),
              "soh_real": (K,), "soh_capacity_index": (K,), "left": (K, PHASES, POINTS),
              "right": (K, PHASES, POINTS), "weight": (K, PHASES, POINTS), "grid_time": (K, PHASES, POINTS)}
    _require(all(name in cache_arrays and np.asarray(cache_arrays[name]).shape == shape for name, shape in shapes.items()),
             "ORIGINAL_UNSTANDARDIZED_C_CACHE_FIELDS_REQUIRED")
    _require(np.asarray(cache_arrays["RAW"]).dtype == np.float32 and
             np.asarray(cache_arrays["point_valid"]).dtype == np.bool_ and
             np.asarray(cache_arrays["soh_real"]).dtype == np.float32,
             "ORIGINAL_C_CACHE_DTYPES_REQUIRED")
    selected = np.flatnonzero(cycles <= K)
    arrays = _empty_arrays()
    for index in selected:
        slot = int(cycles[index]) - 1
        point = np.asarray(cache_arrays["point_valid"])[index]
        values = np.asarray(cache_arrays["RAW"])[index]
        observed = np.broadcast_to(point[:, None, :], values.shape)
        if "observed" in cache_arrays:
            original_observed = np.asarray(cache_arrays["observed"])
            _require(original_observed.shape == (K, PHASES, CHANNELS, POINTS) and
                     original_observed.dtype == np.bool_ and np.array_equal(original_observed[index], observed),
                     "C_CACHE_POINT_AND_CHANNEL_MASK_DISAGREE")
        _require(np.isfinite(values[observed]).all(), "C_CACHE_NONFINITE_OBSERVED_RAW")
        arrays["RAW"][slot] = np.where(observed, values, np.float32(0))
        arrays["point_mask"][slot] = point
        soh = np.float32(np.asarray(cache_arrays["soh_real"])[index])
        _require(np.isfinite(soh) and soh > .01, "ORIGINAL_C_CACHE_SOH_ACCEPTANCE_CHANGED")
        arrays["soh_real"][slot], arrays["soh_mask"][slot] = soh, True
        arrays["source_record_index"][slot] = index
        arrays["supplied_cycle_number"][slot] = cycles[index]
        arrays["soh_capacity_index"][slot] = np.asarray(cache_arrays["soh_capacity_index"])[index]
        for name in ("left", "right", "weight", "grid_time"):
            value = np.asarray(cache_arrays[name])[index]
            if name in ("left", "right"):
                _require(np.issubdtype(value.dtype, np.integer) and (value[point] >= 0).all(),
                         "C_CACHE_OBSERVED_POINT_WITHOUT_SOURCE_INDEX")
                arrays[name][slot] = np.where(point, value, -1)
            else:
                _require(np.isfinite(value[point]).all(), "C_CACHE_NONFINITE_POINT_PROVENANCE")
                if name == "weight":
                    _require(((value[point] >= 0) & (value[point] <= 1)).all(), "C_CACHE_INVALID_INTERPOLATION_WEIGHT")
                # grid_time is an entire phase grid, including unsupported points.
                arrays[name][slot] = value if name == "grid_time" else np.where(point, value, 0.)
    if arrays["soh_mask"][-1]:
        arrays["anchor_encoded"] = np.asarray((arrays["soh_real"][-1] - np.float32(.8)) / np.float32(.2), np.float32)
    information = _information(arrays, nominal, dod)
    information.update(prefix_construction="exact_reindex_of_pinned_record_local_unstandardized_C_cache",
                       cached_out_of_prefix_values_may_have_been_materialized=bool((cycles > K).any()),
                       out_of_prefix_cached_slots_discarded=int((cycles > K).sum()))
    return {"arrays": arrays, "metadata": information}


def _arrays(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return row["arrays"] if "arrays" in row else row


def _validate(row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    row = _arrays(row)
    raw = np.asarray(row["RAW"], dtype=np.float64)
    point = np.asarray(row["point_mask"])
    soh = np.asarray(row["soh_real"], dtype=np.float64)
    soh_mask = np.asarray(row["soh_mask"])
    _require(raw.shape == (K, PHASES, CHANNELS, POINTS) and point.shape == (K, PHASES, POINTS),
             "PREFIX_RAW_SHAPES_CHANGED")
    _require(soh.shape == soh_mask.shape == (K,), "PREFIX_SOH_SHAPES_CHANGED")
    _require(point.dtype == soh_mask.dtype == np.bool_, "EXPLICIT_BOOLEAN_MASKS_REQUIRED")
    observed = np.broadcast_to(point[:, :, None, :], raw.shape)
    _require(np.isfinite(raw[observed]).all() and np.isfinite(soh[soh_mask]).all(),
             "NONFINITE_SUPPORTED_PREFIX_VALUE")
    return raw, point, soh, soh_mask


def fit_source_scaler(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fit pooled absolute-prefix statistics; caller authenticates source role.

    Missing SOH and RAW values never enter arithmetic.  No per-battery, cycle
    or difference-specific normalization is applied.  All arms reuse this scaler.
    """
    _require(bool(rows), "NONEMPTY_SOURCE_TRAIN_ROWS_REQUIRED")
    count = np.zeros((PHASES, CHANNELS), np.int64)
    total = np.zeros((PHASES, CHANNELS), np.float64)
    square = np.zeros((PHASES, CHANNELS), np.float64)
    observed_soh = []
    for row in rows:
        raw, point, soh, soh_mask = _validate(row)
        observed_soh.append(soh[soh_mask])
        mask = np.broadcast_to(point[:, :, None, :], raw.shape)
        safe = np.where(mask, raw, 0.)
        count += mask.sum((0, 3))
        total += safe.sum((0, 3))
        square += np.square(safe).sum((0, 3))
    soh = np.concatenate(observed_soh)
    _require(soh.size > 0, "NO_SOURCE_TRAIN_OBSERVED_SOH")
    mean = total / np.maximum(count, 1)
    deviation = np.sqrt(np.maximum(square / np.maximum(count, 1) - mean * mean, 0.))
    scaler = {
        "schema": "CANONICAL_PREFIX_MASKED_SOURCE_SCALER_V1", "fit_role": "source_train_only",
        "soh_mean": float(soh.mean()), "soh_std": max(float(soh.std()), 1e-6),
        "soh_count": int(soh.size), "raw_mean": mean.tolist(),
        "raw_std": np.maximum(deviation, 1e-6).tolist(), "raw_count": count.tolist(),
        "std_floor": 1e-6, "delta_specific_scaler": False,
        "legacy_record_primitives_sha256": LEGACY_C_SHA256,
    }
    _require(all(np.isfinite(np.asarray(scaler[k])).all() for k in ("soh_mean", "soh_std", "raw_mean", "raw_std")),
             "NONFINITE_SOURCE_SCALER")
    return scaler


def apply_source_scaler(row: Mapping[str, Any], scaler: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Return safe standardized prefix arrays while retaining original masks."""
    row = _arrays(row)
    raw, point, soh, soh_mask = _validate(row)
    _require(scaler.get("schema") == "CANONICAL_PREFIX_MASKED_SOURCE_SCALER_V1" and
             scaler.get("fit_role") == "source_train_only" and scaler.get("delta_specific_scaler") is False,
             "SHARED_SOURCE_TRAIN_SCALER_REQUIRED")
    mean, std = (np.asarray(scaler[name], dtype=np.float64) for name in ("raw_mean", "raw_std"))
    soh_mean, soh_std = float(scaler["soh_mean"]), float(scaler["soh_std"])
    _require(mean.shape == std.shape == (PHASES, CHANNELS) and np.isfinite(mean).all() and
             np.isfinite(std).all() and (std >= 1e-6).all() and np.isfinite(soh_mean) and
             np.isfinite(soh_std) and soh_std >= 1e-6, "INVALID_SCALER_SHAPE_OR_SCALE")
    observed = np.broadcast_to(point[:, :, None, :], raw.shape)
    safe = np.where(observed, raw, 0.)
    standardized = np.where(observed, (safe - mean[None, :, :, None]) / std[None, :, :, None], 0.).astype(np.float32)
    safe_soh = np.where(soh_mask, soh, 0.)
    S = np.where(soh_mask, (safe_soh - soh_mean) / soh_std, 0.).astype(np.float32)
    encoded = np.where(soh_mask, (safe_soh - .8) / .2, 0.).astype(np.float32)
    anchor = np.asarray(row["anchor_encoded"], dtype=np.float32)
    _require(anchor.shape == () and np.isfinite(anchor), "FINITE_SCALAR_PREFIX_ANCHOR_REQUIRED")
    _require(not soh_mask[-1] or anchor == np.float32((np.float32(soh[-1]) - np.float32(.8)) / np.float32(.2)),
             "ANCHOR_IS_NOT_THE_SAME_BATTERY_SOH100")
    result = {key: np.asarray(value).copy() for key, value in row.items() if isinstance(value, np.ndarray)}
    result.update(RAW=standardized, S=S, physical=np.stack((S, np.zeros_like(S), np.zeros_like(S)), axis=-1),
                  anchor_encoded=anchor.copy(), z100=anchor.copy(), soh_encoded=encoded,
                  soh_mask=soh_mask.copy(), point_mask=point.copy(), observed=observed.copy(),
                  coverage=point.reshape(K, PHASES, 15, 10).mean(-1).astype(np.float32))
    _require(all(np.isfinite(result[key]).all() for key in ("RAW", "S", "physical", "soh_encoded", "anchor_encoded")),
             "NONFINITE_TRANSFORMED_PREFIX")
    return result
