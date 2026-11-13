"""Input-only Q coordinate geometry with original storage order and mask gaps."""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np


EPS_Q = 1e-8
COORDINATES = ('raw', 'shifted', 'relative_range', 'relative_endpoint_sensitivity')


def union_intervals(intervals):
    """Return a sorted positive-length union without tolerance-based gap filling."""
    parts = []
    for lower, upper in intervals:
        lower, upper = float(lower), float(upper)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            raise ValueError('FINITE_ORDERED_INTERVAL_ENDPOINTS_REQUIRED')
        if upper > lower:
            parts.append((lower, upper))
    parts.sort()
    merged = []
    for lower, upper in parts:
        if merged and lower <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
        else:
            merged.append((lower, upper))
    return merged


def _intersection_sorted(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        lower, upper = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if upper > lower:
            result.append((lower, upper))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def intersection_intervals(left, right):
    """Intersect supported interval unions, discarding isolated zero-length points."""
    return _intersection_sorted(union_intervals(left), union_intervals(right))


def interval_length(intervals):
    return math.fsum(upper - lower for lower, upper in union_intervals(intervals))


def coverage_intervals(supports, required_count):
    """Keep coordinates supported by at least required_count distinct units.

    Empty units remain in the requested population. A unit's overlapping
    intervals contribute one vote after their own union is formed.
    """
    if isinstance(required_count, bool) or not isinstance(required_count, Integral) or required_count < 1:
        raise ValueError('POSITIVE_INTEGER_REQUIRED_COUNT_REQUIRED')
    normalized = [union_intervals(unit) for unit in supports]
    if required_count > len(normalized):
        return []
    events = {}
    for unit in normalized:
        for lower, upper in unit:
            events[lower] = events.get(lower, 0) + 1
            events[upper] = events.get(upper, 0) - 1
    coordinates = sorted(events)
    count = 0
    result = []
    for index, lower in enumerate(coordinates[:-1]):
        count += events[lower]
        upper = coordinates[index + 1]
        if count >= required_count and upper > lower:
            result.append((lower, upper))
    return union_intervals(result)


def pairwise_jaccard(supports):
    """Return mean intersection/union, defined-pair count and all-pair count."""
    normalized = [union_intervals(unit) for unit in supports]
    lengths = [math.fsum(upper - lower for lower, upper in unit) for unit in normalized]
    ratios = []
    total_pairs = len(normalized) * (len(normalized) - 1) // 2
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            common = math.fsum(upper - lower for lower, upper in
                               _intersection_sorted(normalized[i], normalized[j]))
            combined = math.fsum((lengths[i], lengths[j], -common))
            if combined > 0:
                ratios.append(common / combined)
    return (math.fsum(ratios) / len(ratios) if ratios else None, len(ratios), total_pairs)


def coverage_stats(supports, requested_count=100):
    """Summarize available supports alongside the complete fixed-slot count."""
    if isinstance(requested_count, bool) or not isinstance(requested_count, Integral) or requested_count < 1:
        raise ValueError('POSITIVE_INTEGER_REQUESTED_COUNT_REQUIRED')
    normalized = [union_intervals(unit) for unit in supports]
    n = len(normalized)
    if n > requested_count:
        raise ValueError('AVAILABLE_COUNT_EXCEEDS_REQUESTED_FIXED_SLOTS')
    lengths = [math.fsum(upper - lower for lower, upper in unit) for unit in normalized]
    mean = math.fsum(lengths) / n if n else None
    common = interval_length(coverage_intervals(normalized, n)) if n else 0.
    jaccard, valid_pairs, total_pairs = pairwise_jaccard(normalized)
    return dict(
        available_records=n,
        records_with_positive_support=sum(length > 0 for length in lengths),
        mean_support_length=mean,
        union_length=interval_length(part for unit in normalized for part in unit),
        intersection_length=common,
        intersection_over_mean=common / mean if n >= 2 and mean and mean > 0 else None,
        coverage80_available_length=interval_length(coverage_intervals(normalized, (4 * n + 4) // 5)) if n else 0.,
        coverage80_requested_length=interval_length(coverage_intervals(normalized, (4 * requested_count + 4) // 5)),
        coverage100_requested_length=interval_length(coverage_intervals(normalized, requested_count)),
        pairwise_jaccard_mean=jaccard,
        pairwise_jaccard_valid_pairs=valid_pairs,
        pairwise_jaccard_total_pairs=total_pairs,
    )


def record_geometry(values, mask):
    """Describe one phase using supported VIQ points and contiguous Q edges.

    Raw and shifted bounds remain available for a constant curve. Primary
    supports are all None unless Q_range > EPS_Q, ensuring a paired cohort.
    Range-valid records without a positive-length adjacent edge retain [].
    Direction uses EPS_Q while geometric edges use strict nonzero differences.
    """
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if values.shape != (150, 3) or mask.shape != (150,):
        raise ValueError('EXACT_150_BY3_VIQ_AND150_MASK_REQUIRED')
    finite = np.isfinite(values).all(axis=1)
    valid = mask & finite
    positions = np.flatnonzero(valid)
    borders = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(np.int8)))
    runs = list(zip(borders[::2], borders[1::2]))
    edge_indices = np.flatnonzero(valid[:-1] & valid[1:])
    # Select legal endpoints before subtraction, preserving masked NaN safety.
    left = values[edge_indices, 2]
    right = values[edge_indices + 1, 2]
    changes = right - left
    positive = int(np.count_nonzero(changes > EPS_Q))
    negative = int(np.count_nonzero(changes < -EPS_Q))
    flat = int(len(changes) - positive - negative)
    reversals = 0
    for begin, end in runs:
        dq = values[begin + 1:end, 2] - values[begin:end - 1, 2]
        signs = np.sign(dq[np.abs(dq) > EPS_Q])
        reversals += int(np.count_nonzero(signs[1:] != signs[:-1]))
    direction = 'no_valid_points'
    if len(positions):
        if not len(changes):
            direction = 'no_adjacent_edges'
        elif positive and negative:
            direction = 'mixed'
        elif positive:
            direction = 'increasing'
        elif negative:
            direction = 'decreasing'
        else:
            direction = 'flat'
    raw_support = union_intervals((min(a, b), max(a, b)) for a, b in zip(left, right) if a != b)
    metrics = dict(
        original_mask_points=int(mask.sum()), valid_points=int(len(positions)),
        mask_runs=len(runs), longest_mask_run=max((int(end - begin) for begin, end in runs), default=0),
        adjacent_edges=len(edge_indices), nonzero_adjacent_edges=int(np.count_nonzero(changes)),
        first_valid_index=int(positions[0]) if len(positions) else None,
        last_valid_index=int(positions[-1]) if len(positions) else None,
        valid_point_fraction=float(valid.mean()), valid_edge_fraction=float(len(edge_indices) / 149),
        orig_mask_nonfinite_points=int((mask & ~finite).sum()),
        masked_nonfinite_points=int((~mask & ~finite).sum()),
        Q_start=None, Q_end=None, Q_min=None, Q_max=None, Q_range=None, Q_net=None,
        Q_abs_net=None, Q_total_variation=math.fsum(np.abs(changes)) if len(changes) else None,
        Q_05=None, Q_95=None, Q95_minus_Q05=None, unique_Q=0,
        positive_edges=positive, negative_edges=negative, flat_edges=flat,
        positive_edge_fraction=positive / len(changes) if len(changes) else None,
        negative_edge_fraction=negative / len(changes) if len(changes) else None,
        flat_edge_fraction=flat / len(changes) if len(changes) else None,
        direction_reversals=reversals, direction=direction,
        q_start_near_zero=None, q_end_near_zero=None, range_valid=False, endpoint_valid=False,
        endpoint_to_range_ratio=None, raw_support_length=interval_length(raw_support),
    )
    supports = {coordinate: None for coordinate in COORDINATES}
    bounds = {coordinate: None for coordinate in COORDINATES}
    if len(positions):
        q = values[positions, 2]
        q0, q1, qmin, qmax = float(q[0]), float(q[-1]), float(q.min()), float(q.max())
        span, net = qmax - qmin, q1 - q0
        if not math.isfinite(span) or not math.isfinite(net):
            raise ValueError('FINITE_DERIVED_Q_RANGE_AND_NET_REQUIRED')
        low, high = np.quantile(q, [.05, .95], method='linear')
        metrics.update(Q_start=q0, Q_end=q1, Q_min=qmin, Q_max=qmax, Q_range=span,
                       Q_net=net, Q_abs_net=abs(net), Q_05=float(low), Q_95=float(high),
                       Q95_minus_Q05=float(high - low), unique_Q=int(np.unique(q).size),
                       q_start_near_zero=abs(q0) <= EPS_Q, q_end_near_zero=abs(q1) <= EPS_Q,
                       range_valid=span > EPS_Q, endpoint_valid=abs(net) > EPS_Q,
                       endpoint_to_range_ratio=abs(net) / span if span > 0 else None)
        bounds['raw'], bounds['shifted'] = (qmin, qmax), (qmin - q0, qmax - q0)
        if span > EPS_Q:
            supports['raw'] = raw_support
            supports['shifted'] = [(lower - q0, upper - q0) for lower, upper in raw_support]
            supports['relative_range'] = [((lower - q0) / span, (upper - q0) / span)
                                          for lower, upper in raw_support]
            bounds['relative_range'] = ((qmin - q0) / span, (qmax - q0) / span)
        if abs(net) > EPS_Q:
            supports['relative_endpoint_sensitivity'] = [((lower - q0) / abs(net), (upper - q0) / abs(net))
                                                        for lower, upper in raw_support]
            bounds['relative_endpoint_sensitivity'] = ((qmin - q0) / abs(net), (qmax - q0) / abs(net))
    return dict(metrics=metrics, supports=supports, coordinate_bounds=bounds)
