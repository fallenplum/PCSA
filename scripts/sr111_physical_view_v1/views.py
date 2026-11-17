"""Frozen, label-free observable VIQ construction for record100 V1.

All extraction arithmetic uses FP64. The main VIQ views and their point mask
are inputs owned by the caller and are never modified here.
"""
from collections import deque

import numpy as np


CONFIG = {
    "version": "sr111_physical_observable_record100_v1",
    "records": 100,
    "reference_records": 20,
    "voltage_min_V": 0.0,
    "voltage_max_V": 5.0,
    "voltage_bin_width_V": 0.1,
    "voltage_tolerance_V": 1e-8,
    "minimum_cc_points": 12,
    "minimum_abs_current_A": 1e-3,
    "absolute_current_tolerance_A": 1e-3,
    "relative_current_tolerance": 0.05,
    "minimum_segment_voltage_span_V": 0.30,
    "maximum_boundary_bracket_span_V": 0.05,
    "minimum_bin_interior_points": 2,
    "minimum_reference_records": 3,
    "minimum_reference_bins": 3,
    "minimum_reference_charge_Ah": 1e-8,
    "minimum_scaler_std": 1e-6,
    "minimum_diagnostic_std": 1e-3,
    "minimum_diagnostic_cells": 3,
    "minimum_diagnostic_pairs": 30,
    "diagnostic_anchors": list(range(20, 91)),
    "diagnostic_lags": [5, 10],
}
BOUNDARIES = np.arange(51, dtype=np.float64) * 0.1


def _contiguous_runs(mask):
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    changes = np.diff(padded.astype(np.int8))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def _append_ordered(queue, values, index, decreasing):
    while queue and ((values[queue[-1]] <= values[index]) if decreasing
                     else (values[queue[-1]] >= values[index])):
        queue.pop()
    queue.append(index)


def select_cc_segment(values, point_mask):
    """Select the exact maximum-span stable-current interval in original order.

    Current admissibility is hereditary under interval restriction. For each
    start, its longest admissible interval therefore has the greatest voltage
    range and wins the point-count tie over its shorter subintervals.
    """
    values = np.asarray(values, dtype=np.float64)
    voltage, current = values[:, 0], values[:, 1]
    absolute = np.abs(current)
    valid = (np.asarray(point_mask, dtype=bool) & np.isfinite(values).all(-1)
             & (absolute > CONFIG["minimum_abs_current_A"]))
    best = None
    for sign in (-1, 1):
        for first, stop in _contiguous_runs(valid & (np.sign(current) == sign)):
            low_i, high_i, low_v, high_v = deque(), deque(), deque(), deque()
            end = first
            for start in range(first, stop):
                while end < stop:
                    minimum = min(absolute[low_i[0]], absolute[end]) if low_i else absolute[end]
                    maximum = max(absolute[high_i[0]], absolute[end]) if high_i else absolute[end]
                    tolerance = max(CONFIG["absolute_current_tolerance_A"],
                                    CONFIG["relative_current_tolerance"] * minimum)
                    if maximum - minimum > tolerance:
                        break
                    _append_ordered(low_i, absolute, end, False)
                    _append_ordered(high_i, absolute, end, True)
                    _append_ordered(low_v, voltage, end, False)
                    _append_ordered(high_v, voltage, end, True)
                    end += 1
                count = end - start
                if count >= CONFIG["minimum_cc_points"]:
                    span = voltage[high_v[0]] - voltage[low_v[0]]
                    if span >= CONFIG["minimum_segment_voltage_span_V"]:
                        key = (float(span), count, -int(start))
                        if best is None or key > best[0]:
                            best = (key, int(start), int(end))
                for queue in (low_i, high_i, low_v, high_v):
                    if queue and queue[0] == start:
                        queue.popleft()
    if best is None:
        return None
    return best[1], best[2]


def _boundary_intersections(voltage, charge, offset):
    """One common interpolation table for all bins, with original brackets."""
    tolerance = CONFIG["voltage_tolerance_V"]
    left_v, right_v = voltage[:-1], voltage[1:]
    left_q, right_q = charge[:-1], charge[1:]
    delta_v = right_v - left_v
    boundary = BOUNDARIES[:, None]
    exact_left = np.abs(boundary - left_v[None]) <= tolerance
    exact_right = np.abs(boundary - right_v[None]) <= tolerance
    flat = exact_left & exact_right
    nonflat = np.abs(delta_v) > 2 * tolerance
    brackets = ((boundary >= np.minimum(left_v, right_v)[None] - tolerance)
                & (boundary <= np.maximum(left_v, right_v)[None] + tolerance)
                & nonflat[None])
    safe_delta = np.where(nonflat, delta_v, 1.0)
    fraction = (boundary - left_v[None]) / safe_delta[None]
    fraction = np.where(exact_left, 0.0, np.where(exact_right, 1.0, fraction))
    positions = np.arange(len(delta_v), dtype=np.float64)[None] + fraction
    interpolated = left_q[None] + fraction * (right_q - left_q)[None]
    result_q = np.zeros(51, dtype=np.float64)
    result_position = np.zeros(51, dtype=np.float64)
    result_brackets = np.full((51, 2), -1, dtype=np.int16)
    valid = np.zeros(51, dtype=bool)
    reason = np.full(51, "NO_BRACKET", dtype="U32")
    for index in range(51):
        edges = np.flatnonzero(brackets[index])
        # A voltage-boundary plateau with different Q has no single Q value.
        if np.any(flat[index] & (right_q != left_q)):
            reason[index] = "BOUNDARY_Q_PLATEAU"
            continue
        if not len(edges):
            continue
        crossing = positions[index, edges]
        unique = np.unique(crossing)
        # Adjacent edges meeting at one exact original endpoint count once.
        if len(unique) != 1:
            reason[index] = "MULTIPLE_CROSSINGS"
            continue
        acceptable = edges[np.abs(delta_v[edges]) <= CONFIG["maximum_boundary_bracket_span_V"]]
        if not len(acceptable):
            reason[index] = "BRACKET_TOO_WIDE"
            continue
        edge = int(acceptable[0])
        valid[index] = True
        result_q[index] = interpolated[index, edge]
        result_position[index] = positions[index, edge] + offset
        result_brackets[index] = (edge + offset, edge + offset + 1)
        reason[index] = "VALID"
    return result_q, result_position, result_brackets, valid, reason


def extract_bin_observations(values, point_mask):
    """Extract one phase/record before reference-current/window filtering."""
    values = np.asarray(values, dtype=np.float64)
    segment = select_cc_segment(values, point_mask)
    result = {
        "segment": np.asarray((-1, -1) if segment is None else segment, dtype=np.int16),
        "representative_current_A": np.nan,
        "values_Ah": np.zeros(50, dtype=np.float64),
        "valid": np.zeros(50, dtype=bool),
        "boundary_Q_Ah": np.zeros(51, dtype=np.float64),
        "boundary_position": np.zeros(51, dtype=np.float64),
        "boundary_brackets": np.full((51, 2), -1, dtype=np.int16),
        "boundary_valid": np.zeros(51, dtype=bool),
        "boundary_reason": np.full(51, "NO_SEGMENT", dtype="U32"),
        "reason": "NO_CC_SEGMENT",
    }
    if segment is None:
        return result
    first, stop = segment
    voltage, current, charge = values[first:stop].T
    net_charge = charge[-1] - charge[0]
    charge_span = float(np.ptp(charge))
    direction_q = np.sign(net_charge)
    epsilon_q = max(1e-7, 1e-4 * charge_span)
    if not np.isfinite(charge_span) or charge_span <= 0 or direction_q == 0:
        result["reason"] = "Q_DIRECTION_OR_SPAN"
        return result
    reverse = float(np.maximum(-direction_q * np.diff(charge), 0.0).sum())
    if reverse > epsilon_q:
        result["reason"] = "Q_REVERSE_OR_RESET"
        return result
    direction_v = np.sign(voltage[-1] - voltage[0])
    if direction_v == 0:
        result["reason"] = "V_DIRECTION_UNDEFINED"
        return result
    result["representative_current_A"] = float(np.median(current))
    q, position, brackets, supported, reason = _boundary_intersections(voltage, charge, first)
    result.update(boundary_Q_Ah=q, boundary_position=position,
                  boundary_brackets=brackets, boundary_valid=supported,
                  boundary_reason=reason)
    tolerance = CONFIG["voltage_tolerance_V"]
    interior = ((voltage[None] > BOUNDARIES[:-1, None] + tolerance)
                & (voltage[None] < BOUNDARIES[1:, None] - tolerance)).sum(-1)
    directed_charge = direction_q * direction_v * np.diff(q)
    ordered = direction_v * np.diff(position) > 0
    good = (supported[:-1] & supported[1:] & ordered & (directed_charge >= 0)
            & (interior >= CONFIG["minimum_bin_interior_points"]))
    result["valid"] = good
    result["values_Ah"] = np.where(good, np.abs(np.diff(q)), 0.0)
    result["reason"] = "VALID" if np.any(good) else "NO_SUPPORTED_BIN"
    return result


def _reference(raw_values, raw_valid, currents):
    window = np.zeros((2, 50), dtype=bool)
    reference = np.zeros((2, 50), dtype=np.float64)
    support = np.zeros((2, 50), dtype=np.int32)
    reference_current = np.zeros(2, dtype=np.float64)
    q_star = np.zeros(2, dtype=np.float64)
    reasons = np.full(2, "INSUFFICIENT_REFERENCE_RECORDS", dtype="U40")
    comparable = np.zeros((100, 2), dtype=bool)
    for phase in range(2):
        first_currents = currents[:20, phase]
        finite = np.isfinite(first_currents)
        if int(finite.sum()) < CONFIG["minimum_reference_records"]:
            continue
        current = float(np.median(first_currents[finite]))
        reference_current[phase] = current
        tolerance = max(CONFIG["absolute_current_tolerance_A"],
                        CONFIG["relative_current_tolerance"] * abs(current))
        comparable[:, phase] = (np.isfinite(currents[:, phase])
                                 & (np.abs(currents[:, phase] - current) <= tolerance))
        valid = raw_valid[:20, phase] & comparable[:20, phase, None]
        support[phase] = valid.sum(0)
        eligible = support[phase] >= CONFIG["minimum_reference_records"]
        chains = list(_contiguous_runs(eligible))
        if not chains:
            reasons[phase] = "NO_REFERENCE_BIN"
            continue
        first, stop = max(chains, key=lambda limits: (limits[1] - limits[0], -limits[0]))
        if stop - first < CONFIG["minimum_reference_bins"]:
            reasons[phase] = "REFERENCE_WINDOW_TOO_SHORT"
            continue
        for bin_id in range(first, stop):
            reference[phase, bin_id] = np.median(raw_values[:20, phase, bin_id][valid[:, bin_id]])
        scale = float(reference[phase, first:stop].sum())
        if not np.isfinite(scale) or scale <= CONFIG["minimum_reference_charge_Ah"]:
            reasons[phase] = "REFERENCE_CHARGE_TOO_SMALL"
            continue
        q_star[phase] = scale
        window[phase, first:stop] = True
        reasons[phase] = "VALID"
    return {"window": window, "c_ref": reference, "q_star": q_star,
            "I_ref": reference_current, "support_count": support,
            "valid": window.any(-1), "reasons": reasons}, comparable


def construct_physical_view(physical_viq, point_mask):
    """Build one battery's immutable-reference feature pack without labels."""
    values = np.asarray(physical_viq, dtype=np.float64)
    mask = np.asarray(point_mask, dtype=bool)
    if values.shape != (100, 2, 150, 3) or mask.shape != (100, 2, 150):
        raise ValueError("RECORD100_PHYSICAL_VIQ_AND_POINT_MASK_REQUIRED")
    raw_values = np.zeros((100, 2, 50), dtype=np.float64)
    raw_valid = np.zeros((100, 2, 50), dtype=bool)
    currents = np.full((100, 2), np.nan, dtype=np.float64)
    segments = np.full((100, 2, 2), -1, dtype=np.int16)
    boundary_q = np.zeros((100, 2, 51), dtype=np.float64)
    boundary_position = np.zeros((100, 2, 51), dtype=np.float64)
    boundary_brackets = np.full((100, 2, 51, 2), -1, dtype=np.int16)
    boundary_valid = np.zeros((100, 2, 51), dtype=bool)
    record_reasons = np.empty((100, 2), dtype="U40")
    for record in range(100):
        for phase in range(2):
            observation = extract_bin_observations(values[record, phase], mask[record, phase])
            raw_values[record, phase] = observation["values_Ah"]
            raw_valid[record, phase] = observation["valid"]
            currents[record, phase] = observation["representative_current_A"]
            segments[record, phase] = observation["segment"]
            boundary_q[record, phase] = observation["boundary_Q_Ah"]
            boundary_position[record, phase] = observation["boundary_position"]
            boundary_brackets[record, phase] = observation["boundary_brackets"]
            boundary_valid[record, phase] = observation["boundary_valid"]
            record_reasons[record, phase] = observation["reason"]
    reference, comparable = _reference(raw_values, raw_valid, currents)
    bin_valid = raw_valid & reference["window"][None] & comparable[..., None]
    bin_features = np.zeros((100, 2, 50, 2), dtype=np.float64)
    for phase in range(2):
        if reference["valid"][phase]:
            scale = reference["q_star"][phase]
            bin_features[:, phase, :, 0] = raw_values[:, phase] / scale
            bin_features[:, phase, :, 1] = (raw_values[:, phase] - reference["c_ref"][phase]) / scale
    bin_features = np.where(bin_valid[..., None], bin_features, 0.0)
    point_features = np.zeros((100, 2, 150, 2), dtype=np.float64)
    physical_mask = np.zeros((100, 2, 150), dtype=bool)
    point_bin_ids = np.full((100, 2, 150), -1, dtype=np.int16)
    for phase in range(2):
        active = np.flatnonzero(reference["window"][phase])
        if not len(active):
            continue
        last_bin = int(active[-1])
        for record in range(100):
            first, stop = segments[record, phase]
            if first < 0:
                continue
            voltage = values[record, phase, first:stop, 0]
            # Invalid voltage never reaches integer conversion.
            finite = np.isfinite(voltage)
            safe_voltage = np.where(finite, voltage, -1.0)
            coordinates = safe_voltage / 0.1
            nearest = np.rint(coordinates)
            exact_boundary = np.abs(safe_voltage - nearest * 0.1) <= CONFIG["voltage_tolerance_V"]
            bins = np.where(exact_boundary, nearest, np.floor(coordinates)).astype(np.int64)
            right_edge = np.abs(voltage - BOUNDARIES[last_bin + 1]) <= CONFIG["voltage_tolerance_V"]
            bins[right_edge] = last_bin
            inside = finite & (bins >= 0) & (bins < 50)
            local = np.flatnonzero(inside)
            local = local[bin_valid[record, phase, bins[local]]]
            indices = first + local
            indices = indices[mask[record, phase, indices]]
            selected_bins = bins[indices - first]
            physical_mask[record, phase, indices] = True
            point_bin_ids[record, phase, indices] = selected_bins
            point_features[record, phase, indices] = bin_features[record, phase, selected_bins]
    return {"physical_features": point_features.astype(np.float32),
            "physical_mask": physical_mask, "point_bin_ids": point_bin_ids,
            "bin_values": raw_values,
            "bin_valid": bin_valid, "bin_features": bin_features,
            "raw_bin_valid": raw_valid, "reference": reference,
            "representative_current_A": currents, "current_comparable": comparable,
            "selected_segments": segments, "record_reasons": record_reasons,
            "boundary_Q_Ah": boundary_q, "boundary_position": boundary_position,
            "boundary_brackets": boundary_brackets, "boundary_valid": boundary_valid}


def fit_physical_scaler(views, ids=None):
    """Each valid (cell,record,phase,bin) contributes exactly once."""
    count = 0
    mean = np.zeros(2, dtype=np.float64)
    sum_squared_deviation = np.zeros(2, dtype=np.float64)
    cells = 0
    for view in views:
        rows = np.asarray(view["bin_features"], dtype=np.float64)[view["bin_valid"]]
        if len(rows):
            batch_count = len(rows)
            batch_mean = rows.mean(0)
            batch_squared_deviation = np.square(rows - batch_mean).sum(0)
            new_count = count + batch_count
            difference = batch_mean - mean
            sum_squared_deviation += (batch_squared_deviation
                                      + np.square(difference) * count * batch_count / new_count)
            mean += difference * batch_count / new_count
            count = new_count
            cells += 1
    if not count:
        raise ValueError("NO_SOURCE_TRAIN_PHYSICAL_SCALER_SUPPORT")
    variance = np.maximum(sum_squared_deviation / count, 0.0)
    std = np.maximum(np.sqrt(variance), CONFIG["minimum_scaler_std"])
    return {"mean": mean.tolist(), "std": std.tolist(), "ddof": 0,
            "unique_bin_observations": int(count), "supporting_cells": cells,
            "fit_role": "source_train", "weighting": "one_per_cell_record_phase_bin"}


def apply_physical_scaler(view, scaler):
    mean = np.asarray(scaler["mean"], dtype=np.float64)
    std = np.asarray(scaler["std"], dtype=np.float64)
    if mean.shape != (2,) or std.shape != (2,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("INVALID_FROZEN_PHYSICAL_SCALER")
    mask = view["physical_mask"]
    bin_ids = np.asarray(view["point_bin_ids"], dtype=np.int64)
    if np.any(mask & ((bin_ids < 0) | (bin_ids >= 50))):
        raise ValueError("INVALID_SUPPORTED_POINT_BIN_ID")
    point_values = view["bin_features"][np.arange(100)[:, None, None],
                                         np.arange(2)[None, :, None],
                                         np.maximum(bin_ids, 0)]
    features = np.where(mask[..., None],
                        (point_values - mean) / std, 0.0)
    if not np.isfinite(features).all():
        raise ValueError("NONFINITE_PHYSICAL_FEATURES")
    return features.astype(np.float32), mask.copy()


def diagnostic_targets(view):
    anchors = np.asarray(CONFIG["diagnostic_anchors"], dtype=np.int64) - 1
    lags = CONFIG["diagnostic_lags"]
    values, valid = view["bin_values"], view["bin_valid"]
    result = np.zeros((71, 2, 2, 50), dtype=np.float64)
    support = np.zeros(result.shape, dtype=bool)
    scale = np.asarray(view["reference"]["q_star"], dtype=np.float64)
    safe_scale = np.where(scale > 0, scale, 1.0)
    for lag_index, lag in enumerate(lags):
        support[:, lag_index] = valid[anchors] & valid[anchors + lag]
        result[:, lag_index] = (values[anchors + lag] - values[anchors]) / safe_scale[None, :, None]
    result = np.where(support, result, 0.0)
    return result, support


def fit_diagnostic_scaler(targets, masks, ids=None):
    values = np.asarray(targets, dtype=np.float64)
    support = np.asarray(masks, dtype=bool)
    if values.shape != support.shape or values.ndim != 5 or values.shape[1:] != (71, 2, 2, 50):
        raise ValueError("CELL_ANCHOR_LAG_PHASE_BIN_DIAGNOSTICS_REQUIRED")
    finite = np.isfinite(values)
    if np.any(support & ~finite):
        raise ValueError("NONFINITE_SUPPORTED_DIAGNOSTIC_TARGET")
    counts = support.sum((0, 1))
    cell_counts = support.any(1).sum(0)
    safe = np.where(support, values, 0.0)
    denominator = np.maximum(counts, 1)
    mean = safe.sum((0, 1)) / denominator
    deviation = np.where(support, values - mean[None, None], 0.0)
    variance = np.square(deviation).sum((0, 1)) / denominator
    sigma = np.maximum(np.sqrt(variance), CONFIG["minimum_diagnostic_std"])
    active = ((cell_counts >= CONFIG["minimum_diagnostic_cells"])
              & (counts >= CONFIG["minimum_diagnostic_pairs"]))
    return {"sigma": sigma.tolist(), "active": active.tolist(),
            "pair_counts": counts.tolist(), "cell_counts": cell_counts.tolist(),
            "ddof": 0, "center_targets": False, "fit_role": "source_train",
            "has_nonzero_active_target": bool(np.any(support & active[None, None] & (values != 0)))}
