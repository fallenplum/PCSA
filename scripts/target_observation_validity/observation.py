"""V1 record-local capacity support, independent of labels and predictions.

Named V/A/Ah/s fields use the inspected supplied-product conversion convention;
they do not certify instrumentation. No health-value threshold is applied.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np


RULE_CONFIG = {
    "version": "OBSERVATION_SUPPORT_V1",
    "phase_current_threshold_C": .01,
    "time_gap_median_multiplier": 10.,
    "minimum_discharge_run_points": 2,
    "minimum_positive_capacity_edges": 1,
    "capacity_change_tolerance_Ah": 0.,
    "capacity_decrease_splits_accumulation_run": True,
    "time_rule": "adjacent_original_indices; finite; strictly_increasing; gap_bounded",
    "capacity_source": "record_local_max_discharge_capacity_in_Ah",
    "capacity_denominator": "supplied_static_nominal_Ah_times_static_DoD",
    "units": {"time_in_s": "s", "voltage_in_V": "V", "current_in_A": "A",
              "discharge_capacity_in_Ah": "Ah"},
    "unit_evidence": "supplied_named_fields_and_inspected_converters_not_instrument_calibration",
    "independent_capacity_source_registry": {},
    "documented_lower_rate_override_registry": {},
    "minimum_health_ratio": None,
    "maximum_health_ratio": None,
    "constant_capacity_across_records_implies_invalid": False,
    "partial_discharge_with_static_DoD": "operational_capacity_proxy_not_RPT",
    "no_new_resampling": True,
}
STATE_CODE = {"supported": 1, "invalid": 2, "uncertain": 3}


def _configuration(config):
    value = RULE_CONFIG if config is None else config
    if value != RULE_CONFIG:
        raise ValueError("FROZEN_V1_OBSERVATION_RULE_CONFIG_CHANGED")
    return value


def classify_record(record, nominal_Ah, dod, *, config=None):
    """Classify one provided record without any processed value or model input.

    Missing/ambiguous measurement provenance remains uncertain. Clearly absent
    discharge activity with no registered independent measurement is invalid.
    A positive, even very small, capacity increment is sufficient; capacity and
    SOH magnitude are never used to reject real low-capacity observations.
    """
    rule = _configuration(config)
    result = {
        "capacity_observation_state": "uncertain", "capacity_state": 3,
        "reason": "unclassified", "measurement_semantics": "unclear",
        "record_local_capacity_ratio": None, "max_discharge_capacity_Ah": None,
        "max_capacity_source_index": -1, "associated_discharge_run": None,
        "capacity_max_association": "not_established",
        "discharge_samples": 0, "low_rate_negative_samples": 0,
        "charge_samples": 0, "strict_time_discharge_edges": 0,
        "positive_capacity_edges": 0, "capacity_decrease_edges": 0,
        "nonpositive_time_edges": 0, "valid_accumulation_runs": 0,
        "independent_measurement_used": False,
    }

    def finish(state, reason):
        result.update(capacity_observation_state=state, capacity_state=STATE_CODE[state], reason=reason)
        if state == "supported":
            result["measurement_semantics"] = "operational_capacity_proxy"
        return result

    try:
        nominal, depth = float(nominal_Ah), float(dod)
    except (ValueError, TypeError, OverflowError):
        return finish("uncertain", "missing_or_unreadable_static_denominator")
    if not math.isfinite(nominal) or not math.isfinite(depth):
        return finish("invalid", "nonfinite_static_denominator")
    if nominal <= 0 or not 0 < depth <= 1:
        return finish("invalid", "nonpositive_or_out_of_range_static_denominator")
    if not isinstance(record, Mapping):
        return finish("uncertain", "missing_record_mapping")
    keys = ("time_in_s", "voltage_in_V", "current_in_A", "discharge_capacity_in_Ah")
    if any(key not in record for key in keys):
        return finish("uncertain", "missing_required_named_signal")
    try:
        arrays = [np.asarray(record[key], dtype=np.float64) for key in keys]
    except (ValueError, TypeError, OverflowError):
        return finish("uncertain", "unreadable_signal_array")
    if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1 or not len(arrays[0]):
        return finish("uncertain", "empty_or_unaligned_signal_arrays")
    t, voltage, current, qd = arrays
    if not np.isfinite(qd).all():
        return finish("invalid", "nonfinite_capacity_series")
    if np.any(qd < 0):
        return finish("invalid", "negative_capacity_in_named_nonnegative_Ah_field")
    peak_index = int(np.argmax(qd))
    peak = float(qd[peak_index])
    ratio = peak / nominal / depth
    if not math.isfinite(ratio):
        return finish("invalid", "nonfinite_capacity_ratio_from_static_denominator")
    result.update(max_discharge_capacity_Ah=peak, max_capacity_source_index=peak_index,
                  record_local_capacity_ratio=ratio)
    finite_time = np.isfinite(t)
    safe_time = np.where(finite_time, t, 0.)
    result["nonpositive_time_edges"] = int(np.count_nonzero(
        finite_time[:-1] & finite_time[1:] & (np.diff(safe_time) <= 0)))
    finite_phase = np.isfinite(t) & np.isfinite(voltage) & np.isfinite(current)
    finite_current = np.isfinite(current)
    if not finite_current.all():
        # A later coherent run can still be adequate; never let NaNs enter phase
        # arithmetic or serve as bridges between original source points.
        safe_current = np.where(finite_current, current, 0.)
    else:
        safe_current = current
    threshold = nominal * rule["phase_current_threshold_C"]
    valid = finite_phase & (voltage > 0)
    discharge = valid & (safe_current < -threshold)
    low_rate = valid & (safe_current < 0) & (safe_current >= -threshold)
    charge = valid & (safe_current > threshold)
    result.update(discharge_samples=int(discharge.sum()), low_rate_negative_samples=int(low_rate.sum()),
                  charge_samples=int(charge.sum()))
    indices = np.flatnonzero(discharge)
    if not len(indices):
        if low_rate.any():
            return finish("uncertain", "only_below_engineering_threshold_negative_current")
        if not finite_phase.all() or not bool((voltage > 0).all()):
            return finish("uncertain", "phase_or_time_measurement_incomplete")
        if bool((current == 0).all()) and bool((qd == 0).all()):
            return finish("invalid", "all_zero_current_capacity_without_measurement_source")
        return finish("invalid", "no_discharge_or_registered_independent_capacity_source")
    if len(indices) < rule["minimum_discharge_run_points"]:
        return finish("uncertain", "insufficient_discharge_sampling")
    dt = np.diff(t[indices])
    adjacent = np.diff(indices) == 1
    positive = adjacent & np.isfinite(dt) & (dt > 0)
    positive_dt = dt[positive]
    if not len(positive_dt):
        return finish("uncertain", "no_strictly_increasing_discharge_time_support")
    gap_limit = float(rule["time_gap_median_multiplier"] * np.median(positive_dt))
    edge = positive & (dt <= gap_limit)
    dq = np.diff(qd[indices])
    result["strict_time_discharge_edges"] = int(edge.sum())
    result["positive_capacity_edges"] = int(np.count_nonzero(edge & (dq > 0)))
    result["capacity_decrease_edges"] = int(np.count_nonzero(edge & (dq < 0)))
    # Counter resets split a candidate accumulation run. A different complete
    # run may still provide evidence; one bad edge never invalidates a record.
    accumulation_edge = edge & (dq >= 0)
    bounds = np.r_[0, np.flatnonzero(~accumulation_edge) + 1, len(indices)]
    runs = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        run = indices[left:right]
        if len(run) >= rule["minimum_discharge_run_points"] and np.count_nonzero(np.diff(qd[run]) > 0) >= rule["minimum_positive_capacity_edges"]:
            runs.append(run)
    result["valid_accumulation_runs"] = len(runs)
    if not runs:
        return finish("uncertain", "no_local_capacity_accumulation_with_coherent_time_support")
    for run in runs:
        if np.any(qd[run] == peak):
            result.update(associated_discharge_run=[int(run[0]), int(run[-1])],
                          capacity_max_association="within_growing_discharge_run")
            return finish("supported", "record_local_discharge_capacity_observed")
    # The capacity counter can reach its maximum at the first rest point after
    # discharge (e.g. trapezoidal current integration). Require an uninterrupted
    # noncharging, nondecreasing counter path rather than treating rest as a
    # new capacity measurement or rejecting the entire record.
    maxima = np.flatnonzero(qd == peak)
    for run in runs:
        end = int(run[-1])
        candidates = maxima[maxima > end]
        if not len(candidates):
            continue
        at = int(candidates[0])
        path = np.arange(end, at + 1, dtype=np.int64)
        if not bool(valid[path].all()):
            continue
        dtime = np.diff(t[path])
        linked = (bool((safe_current[path] <= threshold).all()) and
                  bool(np.isfinite(dtime).all()) and bool((dtime > 0).all()) and
                  bool((dtime <= gap_limit).all()) and bool((np.diff(qd[path]) >= 0).all()))
        if linked:
            result.update(associated_discharge_run=[int(run[0]), end], max_capacity_source_index=at,
                          capacity_max_association="continuous_noncharging_tail_after_discharge")
            return finish("supported", "discharge_capacity_counter_continues_into_rest_or_low_current_tail")
    return finish("uncertain", "capacity_maximum_not_associated_with_growing_discharge_or_connected_tail")
