"""Exact supplied-cycle join for the legacy processed-future bridge.

This module consumes labels only.  None of its outputs are predictor inputs.
Legacy ordinal masks are checked for lineage, then replaced by the explicitly
authorized canonical-cycle scoring support; they do not discard cycle>100
labels merely because their old row number happened to be below 100.

Observed support means a supplied raw record exists at that canonical cycle,
not that the processed number is certified RPT SOH or an untouched measurement.
No label is shifted to fit the prefix anchor, interpolated, or extrapolated.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


PROCESSED = np.uint16(1)
OBSERVED_COORDINATE = np.uint16(2)
DECLARED_CLEANED = np.uint16(4)
UPSTREAM_CLEANING_UNKNOWN = np.uint16(8)
UNOBSERVED_DERIVED = np.uint16(16)
LEGACY_ORDINAL_PREFIX = np.uint16(32)
INVALID_VALUE = np.uint16(64)
PROVENANCE_FLAGS = {
    "processed": int(PROCESSED), "observed_coordinate": int(OBSERVED_COORDINATE),
    "declared_cleaned": int(DECLARED_CLEANED),
    "upstream_cleaning_unknown": int(UPSTREAM_CLEANING_UNKNOWN),
    "unobserved_derived": int(UNOBSERVED_DERIVED),
    "legacy_ordinal_prefix": int(LEGACY_ORDINAL_PREFIX),
    "invalid_value": int(INVALID_VALUE),
}


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _cycles(value: Any, name: str, *, strictly_ordered: bool) -> np.ndarray:
    raw = np.asarray(value)
    _need(raw.ndim == 1 and raw.dtype.kind in "iuf", name + "_NUMERIC_VECTOR_REQUIRED")
    _need(bool(np.isfinite(raw).all()) and bool(np.equal(raw, np.rint(raw)).all()),
          name + "_FINITE_INTEGER_CANONICAL_COORDINATES_REQUIRED")
    _need(bool((raw >= 1).all()) and bool((raw < np.iinfo(np.int64).max).all()),
          name + "_POSITIVE_ONE_BASED_COORDINATES_REQUIRED")
    result = raw.astype(np.int64)
    _need(len(np.unique(result)) == len(result), name + "_DUPLICATE_CYCLE_MAPPING")
    if strictly_ordered:
        _need(bool((np.diff(result) > 0).all()), name + "_NONINCREASING_CYCLE_MAPPING")
    return result


def _encode(soh: np.ndarray) -> np.ndarray:
    """Exact legacy float32 encoding; exclude invalid values before arithmetic."""
    result = np.zeros(len(soh), dtype=np.float32)
    valid = np.isfinite(soh)
    result[valid] = (soh[valid] - np.float32(.8)) / np.float32(.2)
    return result


def _verify_legacy(soh: np.ndarray, encoded: Any, mask: Any) -> dict:
    _need((encoded is None) == (mask is None), "LEGACY_VALUES_AND_MASK_MUST_BE_PAIRED")
    if encoded is None:
        return {"checked": False, "reason": "NOT_SUPPLIED"}
    old = np.asarray(encoded)
    old_mask = np.asarray(mask)
    _need(old.ndim == 1 and old.dtype == np.float32 and old_mask.shape == old.shape,
          "LEGACY_FLOAT32_VECTOR_AND_MATCHING_MASK_REQUIRED")
    _need(old_mask.dtype.kind in "biuf" and bool(np.isfinite(old_mask).all()) and
          bool(np.isin(old_mask, [0, 1]).all()), "LEGACY_BINARY_MASK_REQUIRED")
    n = min(len(soh), len(old))
    expected = _encode(soh)
    # Nonfinite values never enter arithmetic.  A legacy nonfinite value must
    # have the same missing/Inf identity, and remains excluded in the new mask.
    bad = ~np.isfinite(soh)
    expected[bad] = soh[bad]
    _need(np.array_equal(old[:n], expected[:n], equal_nan=True),
          "LEGACY_PROCESSED_VALUES_NOT_EXACT_FLOAT32_ENCODING")
    _need(bool(np.equal(old[n:], np.float32(0.)).all()), "LEGACY_PADDING_NOT_ZERO")
    expected_mask = np.zeros(len(old), dtype=bool)
    expected_mask[100:n] = True
    _need(np.array_equal(old_mask.astype(bool), expected_mask), "LEGACY_ORDINAL_FUTURE_MASK_CHANGED")
    return {"checked": True, "encoded_values_exact": True, "ordinal_mask_exact": True,
            "compared_processed_rows": n, "legacy_buffer_length": len(old),
            "encoding": "float32((float32(processed_SOH)-float32(0.8))/float32(0.2))"}


def _declared_cleaning(processed: Mapping, soh: np.ndarray) -> tuple[np.ndarray, dict]:
    """Keep current-object cleaning evidence; never certify all upstream steps."""
    changed = np.zeros(len(soh), dtype=bool)
    original = processed.get("SOH_original")
    meta = {"original_values_present": original is not None,
            "original_values_length_matches": None,
            "declared_anomaly_records": len(processed.get("anomalies", []))
                if isinstance(processed.get("anomalies", []), (list, tuple)) else None,
            "complete_upstream_point_provenance_certified": False}
    if original is not None:
        old = np.asarray(original, dtype=np.float32)
        meta["original_values_length_matches"] = bool(old.shape == soh.shape)
        if old.shape == soh.shape:
            finite = np.isfinite(old) & np.isfinite(soh)
            changed[finite] = old[finite] != soh[finite]
            changed[~np.isfinite(old) & np.isfinite(soh)] = True
    return changed, meta


def bridge_target(processed: Mapping, observed_cycles: Any, *,
                  legacy_encoded: Any = None, legacy_mask: Any = None,
                  max_cycle: int = 5000) -> dict:
    """Return dense encoded labels/masks and explicit join/provenance metadata.

    ``cycle_numbers`` and ``observed_cycles`` must already be canonical one-based
    cycles from an explicit source mapping.  This layer never guesses offsets,
    resolves duplicates, uses row numbers as cycles, or derives coordinates from
    a future trajectory.  All observed coordinates must be unique.

    The principal mask is finite processed SOH at an observed coordinate with
    100 < cycle <= max_cycle.  Explicitly unsupported derived values stay in the
    private dense label buffer when finite but have a false score/loss mask.
    Empty future support returns an intact result with an all-false mask.
    """
    _need(isinstance(processed, Mapping) and "SOH" in processed and "cycle_numbers" in processed,
          "EXPLICIT_PROCESSED_SOH_AND_CYCLES_REQUIRED")
    _need(type(max_cycle) is int and max_cycle >= 101, "FIXED_POSITIVE_FUTURE_LIMIT_REQUIRED")
    soh = np.asarray(processed["SOH"], dtype=np.float32)
    _need(soh.ndim == 1, "PROCESSED_SOH_VECTOR_REQUIRED")
    cycles = _cycles(processed["cycle_numbers"], "PROCESSED", strictly_ordered=True)
    observed = _cycles(observed_cycles, "OBSERVED", strictly_ordered=False)
    _need(len(cycles) == len(soh), "PROCESSED_CYCLE_VALUE_LENGTH_MISMATCH")
    lineage = _verify_legacy(soh, legacy_encoded, legacy_mask)
    finite = np.isfinite(soh)
    observed_membership = np.isin(cycles, observed)
    ordinal = np.arange(len(soh), dtype=np.int64)
    in_range = cycles <= max_cycle
    future = cycles > 100
    score = finite & observed_membership & in_range & future
    encoded = _encode(soh)
    cleaned, cleaning_meta = _declared_cleaning(processed, soh)

    target = np.zeros(max_cycle, dtype=np.float32)
    target_mask = np.zeros(max_cycle, dtype=bool)
    observation_support = np.zeros(max_cycle, dtype=bool)
    raw_coordinate_support = np.zeros(max_cycle, dtype=bool)
    provenance = np.zeros(max_cycle, dtype=np.uint16)
    original_rows = np.full(max_cycle, -1, dtype=np.int64)
    slots = cycles[in_range] - 1
    target[slots] = encoded[in_range]
    target_mask[slots] = score[in_range]
    observation_support[slots] = observed_membership[in_range]
    raw_coordinate_support[observed[observed <= max_cycle] - 1] = True
    original_rows[slots] = ordinal[in_range]
    flags = np.full(len(soh), PROCESSED | UPSTREAM_CLEANING_UNKNOWN, dtype=np.uint16)
    flags[observed_membership] |= OBSERVED_COORDINATE
    flags[cleaned] |= DECLARED_CLEANED
    flags[~observed_membership] |= UNOBSERVED_DERIVED
    flags[ordinal < 100] |= LEGACY_ORDINAL_PREFIX
    flags[~finite] |= INVALID_VALUE
    provenance[slots] = flags[in_range]

    origin_rows = np.flatnonzero(cycles == 100)
    origin = int(origin_rows[0]) if len(origin_rows) else None
    origin_soh = float(soh[origin]) if origin is not None and finite[origin] else None
    crossings = np.flatnonzero(finite & (soh <= np.float32(.8)))
    first_cross = int(crossings[0]) if len(crossings) else None
    max_observed = int(np.max(observed)) if len(observed) else None
    absent = ~observed_membership
    unsupported_tail = absent if max_observed is None else absent & (cycles > max_observed)
    unsupported_interior = absent & ~unsupported_tail
    meta = {
        "mapping": "processed_cycle_numbers_to_explicit_canonical_observed_cycles",
        "label_name": "legacy_processed_SOH_not_certified_RPT",
        "future_rule": "canonical_cycle_101_to_fixed_limit_with_observed_coordinate_and_finite_value",
        "legacy_ordinal_mask_is_new_scoring_mask": False,
        "processed_rows": len(soh), "processed_rows_with_observed_coordinates": int(observed_membership.sum()),
        "processed_rows_without_observed_coordinates": int(absent.sum()),
        "unsupported_tail_rows": int(unsupported_tail.sum()),
        "unsupported_interior_rows": int(unsupported_interior.sum()),
        "unsupported_future_rows_excluded": int((absent & future & in_range).sum()),
        "nonfinite_processed_rows_excluded": int((~finite).sum()),
        "declared_cleaned_rows": int(cleaned.sum()),
        "upstream_cleaning_unknown_rows": len(soh),
        "scored_future_points": int(score.sum()), "has_scored_future": bool(score.any()),
        "truncated_processed_rows_after_max_cycle": int((~in_range).sum()),
        "truncated_observed_rows_after_max_cycle": int((observed > max_cycle).sum()),
        "old_ordinal_prefix_new_canonical_future_points": int((score & (ordinal < 100)).sum()),
        "legacy_array_length_endpoint": len(soh),
        "legacy_last_supplied_cycle": int(cycles[-1]) if len(cycles) else None,
        "legacy_last_soh": float(soh[-1]) if len(soh) and finite[-1] else None,
        "processed_threshold_first_crossing_cycle": int(cycles[first_cross]) if first_cross is not None else None,
        "first_threshold_crossing_is_last_processed_row": bool(first_cross is not None and first_cross == len(soh) - 1),
        "endpoint_semantics": "legacy_processed_sequence_end_not_uniformly_verified_80_percent_EOL",
        "origin_processed_SOH100": origin_soh,
        "origin_processed_row": origin,
        "origin_has_observed_coordinate": bool(origin is not None and observed_membership[origin]),
        "origin_offset_must_be_computed_against_legal_prefix_without_label_shift": True,
        "legacy_lineage": lineage, "cleaning_evidence": cleaning_meta,
        "provenance_flags": PROVENANCE_FLAGS,
    }
    return {"target_encoded": target, "target_mask": target_mask,
            "provenance": provenance, "observed_support": observation_support,
            "raw_coordinate_support": raw_coordinate_support,
            "processed_ordinal_index": original_rows, "metadata": meta}
