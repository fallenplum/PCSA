"""Finite provided-capacity information controls; importing performs no I/O.

Feature functions never accept targets. Future coordinates are used for fitting
on fitting groups only; held-out predictions always use the fixed daily grid.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

ARMS = ("H", "IT", "ITV")
GRID = np.arange(366, dtype=np.float64)
CANDIDATES = (
    ("RIDGE_0.01", "ridge", 0.01),
    ("RIDGE_1", "ridge", 1.0),
    ("RIDGE_100", "ridge", 100.0),
    ("ET_LEAF_3", "trees", 3),
    ("ET_LEAF_10", "trees", 10),
)


def _number(value, default=0.0):
    if value is None:
        return float(default)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("NONFINITE_PREFIX_FEATURE")
    return value


def capacity_history(record):
    values = [v for v in record["capacity_history"] if v["capacity_valid"]]
    if not values:
        raise ValueError("NO_VALID_OBSERVED_CAPACITY")
    q = np.array([_number(v["capacity_over_nominal"]) for v in values])
    measurement = np.array([_number(v["record_offset_from_reference_seconds"]) for v in values]) / 86400
    available = np.array([_number(v["available_offset_to_cutoff_seconds"]) for v in values]) / 86400
    if np.any(available > 0) or np.any(measurement > 7) or np.any(q <= 0):
        raise ValueError("CAPACITY_NOT_OBSERVED_BEFORE_CUTOFF")
    return q, measurement, available


def history_slope(q, measurement):
    centered = measurement - measurement.mean()
    denominator = float(centered @ centered)
    if denominator <= 0:
        return 0.0, False
    return float(centered @ (q - q.mean()) / denominator), True


def prefix_features(record, raw_columns, arm):
    """No target arguments or disk access; RAW values cannot enter H."""
    if arm not in ARMS or not record["constructible"]:
        raise ValueError("INVALID_ARM_OR_PREFIX")
    q, measurement, available = capacity_history(record)
    slope, estimable = history_slope(q, measurement)
    count = int(record["RAW_rpt_missing_rows"])
    if count < 0 or bool(record["RAW_support_mask"]) != (count > 0):
        raise ValueError("INVALID_RAW_SUPPORT_COUNT")
    nominal = _number(record["nominal_capacity_Ah"])
    if nominal <= 0:
        raise ValueError("INVALID_STATIC_NOMINAL")
    valid_counts = record["RAW_valid_counts"]
    features = dict(
        q_first=q[0], q_last=q[-1], q_mean=q.mean(), q_std=q.std(),
        q_min=q.min(), q_max=q.max(), history_count=len(q),
        slope_30_days=slope * 30, slope_estimable=float(estimable),
        measurement_age_days=7 - measurement[-1], availability_age_days=-available[-1],
        nominal_Ah=nominal, observed_age_days=_number(record["observed_age_seconds"]) / 86400,
        window_days=_number(record["cutoff_offset_from_reference_seconds"]) / 86400,
        Eobs=_number(record["observed_absolute_charge_exposure"]),
        integrated_days=_number(record["integrated_coverage_seconds"]) / 86400,
        unintegrated_days=_number(record["unintegrated_observed_seconds"]) / 86400,
        tail_gap_days=_number(record.get("observed_tail_to_cutoff_seconds")) / 86400,
        log_RAW_rows=np.log1p(count), RAW_support=float(bool(record["RAW_support_mask"])),
    )
    for channel in ("current", "voltage", "temperature"):
        n_valid = int(valid_counts[channel])
        if not 0 <= n_valid <= count:
            raise ValueError("INVALID_RAW_VALID_COUNT")
        features[channel + "_valid_fraction"] = n_valid / count if count else 0.0
    if arm == "H":
        return tuple(features), np.array(list(features.values()), dtype=np.float64)
    if raw_columns is None:
        raise ValueError("RAW_CONTAINER_REQUIRED")

    def channel_values(name, valid_name):
        values = np.asarray(raw_columns[name], dtype=np.float64)
        mask = np.asarray(raw_columns[valid_name], dtype=bool)
        if values.shape != (count,) or mask.shape != (count,):
            raise ValueError("RAW_COUNT_OR_MASK_SHAPE_MISMATCH")
        if np.any(mask != np.isfinite(values)):
            raise ValueError("RAW_FINITE_MASK_MISMATCH")
        semantic = {"current_A": "current", "voltage_V": "voltage", "temperature_C": "temperature"}[name]
        if int(mask.sum()) != int(valid_counts[semantic]):
            raise ValueError("RAW_INPUT_VALID_COUNT_MISMATCH")
        return values[mask]

    offsets = np.asarray(raw_columns["offset_to_cutoff_seconds"], dtype=np.float64)
    from_reference = np.asarray(raw_columns["offset_from_reference_seconds"], dtype=np.float64)
    if offsets.shape != (count,) or from_reference.shape != (count,):
        raise ValueError("RAW_TIME_COUNT_MISMATCH")
    if np.any(~np.isfinite(offsets)) or np.any(~np.isfinite(from_reference)):
        raise ValueError("RAW_TIME_NOT_FINITE")
    if np.any(offsets > 0) or np.any(from_reference < 0) or np.any(from_reference > 604800):
        raise ValueError("RAW_OUTSIDE_LOCKED_WINDOW")
    if not np.allclose(offsets, from_reference - 604800, rtol=0, atol=1e-6):
        raise ValueError("RAW_RELATIVE_CLOCK_MISMATCH")
    current = channel_values("current_A", "current_valid") / nominal
    temperature = channel_values("temperature_C", "temperature_valid")

    def summaries(values, prefix, extras):
        if len(values):
            p10, p50, p90 = np.quantile(values, [0.1, 0.5, 0.9], method="linear")
            result = [values.mean(), values.std(), p10, p50, p90]
            if extras == "current":
                result += [np.sqrt(np.mean(values ** 2)), np.mean(values > 0)]
            if extras == "voltage":
                result += [values[0], values[-1], values[-1] - values[0]]
        else:
            result = [0.0] * (7 if extras == "current" else 8 if extras == "voltage" else 5)
        labels = ["mean", "std", "p10", "p50", "p90"]
        labels += ["rms", "positive_fraction"] if extras == "current" else ["first", "last", "change"] if extras == "voltage" else []
        features.update({prefix + "_" + k: float(v) for k, v in zip(labels, result)})

    summaries(current, "I_over_nominal", "current")
    summaries(temperature, "T", None)
    if arm == "ITV":
        summaries(channel_values("voltage_V", "voltage_valid"), "V", "voltage")
    result = np.array(list(features.values()), dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("NONFINITE_FEATURE_RESULT")
    return tuple(features), result


def valid_targets(target_record):
    """Separate scorer/fitting boundary, never called by prefix_features."""
    h, q = [], []
    for row in target_record["provided_records"]:
        t = row["relative_calendar_day"]
        value = row["capacity_over_nominal"]
        if row["query_support"] and t is not None and 0 < float(t) <= 365:
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError("REGISTERED_TARGET_SUPPORT_NOT_VALID")
            h.append(float(t)); q.append(float(value))
    return np.array(h), np.array(q)


def weights_for_cells(cells):
    groups = defaultdict(list)
    for c in cells:
        if len(c["h"]):
            groups[c["group"]].append(c)
    if not groups:
        raise ValueError("NO_FITTING_TARGETS")
    result = []
    for c in cells:
        n = len(c["h"])
        result.append(np.full(n, 1 / (len(groups) * len(groups[c["group"]]) * n)) if n else np.empty(0))
    out = np.concatenate(result)
    if not np.isclose(out.sum(), 1):
        raise ValueError("GROUP_CELL_WEIGHT_DENOMINATOR")
    return out


def design(prefix_x, h, mean, scale, family):
    z = (np.asarray(prefix_x, dtype=np.float64) - mean) / scale
    h = np.asarray(h, dtype=np.float64) / 365
    if np.any(h < 0) or np.any(h > 1):
        raise ValueError("QUERY_OUTSIDE_FIXED_GRID")
    if family == "trees":
        return np.column_stack([np.tile(z, (len(h), 1)), h])
    basis = np.column_stack([np.ones(len(h)), np.sqrt(h), h, h ** 2])
    return np.concatenate([basis, (basis[:, :, None] * z[None, None, :]).reshape(len(h), -1)], axis=1)


def fit(cells, candidate):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    if any(len(c["h"]) == 0 for c in cells):
        cells = [c for c in cells if len(c["h"])]
    if not cells:
        raise ValueError("NO_FITTING_CELLS")
    _, family, parameter = candidate
    x = np.stack([c["x"] for c in cells])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    matrix = np.concatenate([design(c["x"], c["h"], mean, scale, family) for c in cells])
    residual = np.concatenate([c["q"] - c["anchor"] for c in cells])
    model = (Ridge(alpha=parameter, solver="svd") if family == "ridge" else
             ExtraTreesRegressor(n_estimators=256, max_features=1.0, max_depth=12,
                                 min_samples_leaf=int(parameter), random_state=2024, n_jobs=1))
    model.fit(matrix, residual, sample_weight=weights_for_cells(cells))
    return dict(estimator=model, mean=mean, scale=scale, family=family, candidate=candidate[0])


def predict_grid(bundle, prefix_x, anchor):
    # No target/time/mask arguments: every cell gets exactly the same 366 queries.
    return anchor + bundle["estimator"].predict(design(prefix_x, GRID, bundle["mean"], bundle["scale"], bundle["family"]))


def direct_grids(record):
    q, measurement, _ = capacity_history(record)
    slope, _ = history_slope(q, measurement)
    return {"HOLD": np.full(366, q[-1]), "OLS": q[-1] + slope * (7 + GRID - measurement[-1])}


def group_metric(rows, key):
    groups = defaultdict(list)
    for row in rows:
        if row["support"]:
            groups[row["group"]].append(float(row[key]))
    if not groups:
        return None
    value = float(np.mean([np.mean(v) for v in groups.values()]))
    return float(np.sqrt(value)) if key == "mse" else value


def score_grid(grid, targets, group, unit, window="full"):
    h, q = valid_targets(targets)
    keep = np.ones(len(h), dtype=bool)
    if window == "near": keep = h <= 30
    elif window == "middle": keep = (h > 30) & (h <= 90)
    elif window == "far": keep = h > 90
    elif window != "full": raise ValueError("UNKNOWN_WINDOW")
    h, q = h[keep], q[keep]
    result = dict(group=group, unit=unit, support=len(h))
    if not len(h): return result
    grid = np.asarray(grid)
    if grid.shape != (366,) or not np.isfinite(grid).all():
        raise ValueError("INVALID_FROZEN_GRID")
    error = np.interp(h, GRID, grid) - q
    bias = float(error.mean())
    result.update(mae=float(np.abs(error).mean()), mape=float((np.abs(error) / q).mean() * 100),
                  mse=float(np.mean(error ** 2)), bias=bias,
                  level_mse=bias ** 2, residual_mse=float(np.mean((error - bias) ** 2)),
                  distinct_measurement_times=len(np.unique(h)),
                  shape_support=len(np.unique(h)) >= 2)
    return result


def aggregate(rows):
    return dict(cells=sum(bool(r["support"]) for r in rows),
                groups=len({r["group"] for r in rows if r["support"]}),
                target_points=sum(r["support"] for r in rows),
                mae=group_metric(rows, "mae"), mape=group_metric(rows, "mape"),
                rmse=group_metric(rows, "mse"), bias=group_metric(rows, "bias"))


def paired_group_interval(control, proposal):
    a = {r["unit"]: r for r in control if r["support"]}
    b = {r["unit"]: r for r in proposal if r["support"]}
    if set(a) != set(b): raise ValueError("PAIRED_COHORT_MISMATCH")
    groups = defaultdict(list)
    improved = 0
    for key, ra in a.items():
        rb = b[key]
        if ra["support"] != rb["support"] or ra["group"] != rb["group"]:
            raise ValueError("PAIRED_SUPPORT_MISMATCH")
        groups[ra["group"]].append(ra["mae"] - rb["mae"])
        improved += int(rb["mae"] < ra["mae"])
    values = np.array([np.mean(groups[k]) for k in sorted(groups)])
    if not len(values): return dict(groups=0, cells=0)
    rng = np.random.default_rng(2024)
    boot = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return dict(groups=len(values), cells=len(a), improved_cells=improved,
                improved_fraction=improved / len(a), mean_gain=float(values.mean()),
                ci95=np.quantile(boot, [.025, .975]).tolist(),
                resampling_unit="original_group_with_cells_paired_fixed_predictions_no_refit")
