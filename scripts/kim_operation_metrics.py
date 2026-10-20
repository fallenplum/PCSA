"""Pure NumPy metrics for the registered Kim known-operation capacity task.

Inputs and errors are in Ah; MAPE is in percent.  A true supervision mask
asserts a finite, positive target and finite prediction.  Violations fail
closed rather than changing the scoring cohort.  Nonfinite masked-out values
are allowed.  This module performs no IO, fitting, model inference or routing.

Seed combination averages each cell's risks, not its predictions.  Thus an
averaged level_mse need not equal the square of its averaged signed bias.
Group bootstrap conditions on the saved predictions and does not account for
training/model-selection uncertainty or dependence from overlapping fits.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

import numpy as np


WINDOWS = {"full": (0, 20), "near": (0, 2), "middle": (2, 8), "far": (8, 20)}
METRIC_KEYS = ("mae", "mse", "rmse", "mape", "bias")
SHAPE_KEYS = ("level_mse", "residual_mse", "cross_term")
META_KEYS = ("uid", "group", "fold", "first_category")


def _metadata(items, n):
    if len(items) != n:
        raise ValueError("case_metadata length differs from the prediction rows")
    result = []
    seen = set()
    group_roles = {}
    for item in items:
        if not isinstance(item, Mapping) or not all(k in item for k in META_KEYS):
            raise ValueError("each case requires uid/group/fold/first_category")
        row = {k: item[k] for k in META_KEYS}
        if any(not isinstance(row[k], str) or not row[k] for k in ("uid", "group", "first_category")):
            raise ValueError("uid/group/first_category must be nonempty strings")
        fold = row["fold"]
        if isinstance(fold, bool) or not isinstance(fold, (int, str)) or (isinstance(fold, str) and not fold):
            raise ValueError("fold must be an integer or a nonempty string")
        if row["uid"] in seen:
            raise ValueError("duplicate cell uid")
        seen.add(row["uid"])
        role = (fold, row["first_category"])
        if row["group"] in group_roles and group_roles[row["group"]] != role:
            raise ValueError("one original group spans folds or first categories")
        group_roles[row["group"]] = role
        result.append(row)
    return result


def _target_hash(slots, values):
    hasher = hashlib.sha256()
    hasher.update(np.asarray(slots, dtype="<i8").tobytes())
    hasher.update(np.asarray(values, dtype="<f8").tobytes())
    return hasher.hexdigest()


def cell_metrics(predAh, targetAh, mask, case_metadata: Sequence[Mapping], window="full"):
    """Return one private metric record per registered cell, including no-support cells.

    The fixed 20 columns are future slots 1..20.  ``support_slots`` and the
    target hash bind the actual scoring support for subsequent strict pairing.
    Neither per-cell identities nor these target fingerprints are public output
    by default; publication and anonymisation belong to the caller.
    """
    if window not in WINDOWS:
        raise ValueError("unknown fixed window")
    pred = np.asarray(predAh, dtype=np.float64)
    target = np.asarray(targetAh, dtype=np.float64)
    valid = np.asarray(mask)
    if pred.ndim != 2 or pred.shape[1] != 20 or target.shape != pred.shape or valid.shape != pred.shape:
        raise ValueError("predictions/targets/mask must have identical [n,20] shape")
    if valid.dtype != np.dtype(bool):
        raise ValueError("mask must be boolean")
    metadata = _metadata(case_metadata, len(pred))
    start, stop = WINDOWS[window]
    records = []
    for i, meta in enumerate(metadata):
        chosen = np.flatnonzero(valid[i, start:stop]) + start
        pp = pred[i, chosen]
        yy = target[i, chosen]
        if not np.all(np.isfinite(pp)) or not np.all(np.isfinite(yy)) or np.any(yy <= 0):
            raise ValueError("supported predictions must be finite and supported targets finite positive")
        slots = (chosen + 1).tolist()
        row = {
            **meta, "window": window, "unit": "Ah", "support": len(slots),
            "support_slots": slots, "target_sha256": _target_hash(slots, yy),
            "shape_support": len(slots) if len(slots) >= 2 else 0,
            **dict.fromkeys(METRIC_KEYS + SHAPE_KEYS),
        }
        if len(slots):
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    error = pp - yy
                    mse = float(np.mean(error * error))
                    bias = float(np.mean(error))
                    row.update(mae=float(np.mean(np.abs(error))), mse=mse,
                               rmse=math.sqrt(mse), mape=float(100 * np.mean(np.abs(error) / yy)), bias=bias)
                    if len(slots) >= 2:
                        residual = error - bias
                        row.update(level_mse=bias * bias, residual_mse=float(np.mean(residual * residual)),
                                   cross_term=float(2 * bias * np.mean(residual)))
            except (FloatingPointError, OverflowError) as exc:
                raise ValueError("nonfinite metric arithmetic") from exc
            if any(row[k] is not None and not math.isfinite(row[k]) for k in METRIC_KEYS + SHAPE_KEYS):
                raise ValueError("nonfinite metric arithmetic")
        records.append(row)
    return records


def _validated_records(records):
    rows = list(records)
    _metadata(rows, len(rows))
    windows = {r.get("window") for r in rows}
    if len(windows) > 1 or (rows and next(iter(windows)) not in WINDOWS):
        raise ValueError("records must belong to one fixed window")
    for r in rows:
        if r.get("unit") != "Ah":
            raise ValueError("metric unit must be Ah")
        count = r.get("support")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("support must be a nonnegative integer")
        slots = r.get("support_slots")
        lo, hi = WINDOWS[r["window"]]
        if not isinstance(slots, list) or any(type(x) is not int for x in slots):
            raise ValueError("support slots must be integer lists")
        if slots != sorted(set(slots)) or len(slots) != count or any(x < lo + 1 or x > hi for x in slots):
            raise ValueError("inconsistent support positions")
        sha = r.get("target_sha256")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("missing target support fingerprint")
        for key in METRIC_KEYS:
            value = r.get(key)
            if (count == 0 and value is not None) or (count > 0 and (value is None or not math.isfinite(value))):
                raise ValueError("invalid metric/support combination")
        shape_count = count if count >= 2 else 0
        if r.get("shape_support") != shape_count:
            raise ValueError("inconsistent shape support")
        for key in SHAPE_KEYS:
            value = r.get(key)
            if (shape_count == 0 and value is not None) or (shape_count and (value is None or not math.isfinite(value))):
                raise ValueError("invalid shape metric/support combination")
    return rows


def _mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def aggregate_cells(records):
    """Average cell risks within original groups, then weight groups equally.

    RMSE is sqrt(group-equal mean cell MSE), never a mean of cell RMSEs.
    Shape uses only cells with at least two valid slots and reports its own
    support/MSE; with missing windows it need not use the full metric cohort.
    """
    rows = _validated_records(records)
    by_group = []
    for group in sorted({r["group"] for r in rows}):
        all_cells = [r for r in rows if r["group"] == group]
        supported = [r for r in all_cells if r["support"]]
        shape = [r for r in supported if r["shape_support"]]
        item = {
            "group": group, "fold": all_cells[0]["fold"], "first_category": all_cells[0]["first_category"],
            "registered_cells": len(all_cells), "supported_cells": len(supported),
            "scored_points": sum(r["support"] for r in supported),
            "shape_cells": len(shape), "shape_points": sum(r["shape_support"] for r in shape),
            **{k: _mean(supported, k) for k in ("mae", "mse", "mape", "bias")},
            "shape_mse": _mean(shape, "mse"), **{k: _mean(shape, k) for k in SHAPE_KEYS},
        }
        item["rmse"] = math.sqrt(item["mse"]) if item["mse"] is not None else None
        by_group.append(item)
    result = {
        "window": rows[0]["window"] if rows else None, "unit": "Ah", "mape_unit": "percent",
        "weighting": "equal_original_group_mean_of_cell_risks",
        "registered_cells": len(rows), "supported_cells": sum(r["support"] > 0 for r in rows),
        "registered_groups": len(by_group), "supported_groups": sum(g["supported_cells"] > 0 for g in by_group),
        "scored_points": sum(r["support"] for r in rows),
        **{k: _mean(by_group, k) for k in ("mae", "mse", "mape", "bias")},
        "shape": {
            "centering_scope": "each_cell_within_this_window_and_seed",
            "window_decompositions_are_not_additive": True,
            "supported_cells": sum(r["shape_support"] > 0 for r in rows),
            "supported_groups": sum(g["shape_cells"] > 0 for g in by_group),
            "scored_points": sum(r["shape_support"] for r in rows),
            "mse": _mean(by_group, "shape_mse"), **{k: _mean(by_group, k) for k in SHAPE_KEYS},
        },
        "by_group": by_group,
    }
    result["rmse"] = math.sqrt(result["mse"]) if result["mse"] is not None else None
    return result


def _paired_rows(newrecords, baserecords):
    new = {r["uid"]: r for r in _validated_records(newrecords)}
    base = {r["uid"]: r for r in _validated_records(baserecords)}
    if new.keys() != base.keys():
        raise ValueError("paired cell cohorts differ")
    pairs = []
    fields = META_KEYS + ("window", "unit", "support", "support_slots", "target_sha256", "shape_support")
    for uid in sorted(new):
        nn, bb = new[uid], base[uid]
        if any(nn[k] != bb[k] for k in fields):
            raise ValueError("paired metadata, targets, windows or support positions differ")
        if "seeds" in nn and "seeds" in bb and nn["seeds"] != bb["seeds"]:
            raise ValueError("paired neural seed sets differ")
        pairs.append((nn, bb))
    return pairs


def combine_seed_metrics(seed_records: Mapping[int, Sequence[Mapping]]):
    """Combine paired neural seeds by averaging each cell's saved metric risks."""
    if not isinstance(seed_records, Mapping) or not seed_records:
        raise ValueError("at least one explicitly identified seed is required")
    if any(type(s) is not int for s in seed_records):
        raise ValueError("seed identifiers must be integers")
    seeds = sorted(seed_records)
    reference = _validated_records(seed_records[seeds[0]])
    aligned = {s: dict((r["uid"], r) for r in _validated_records(seed_records[s])) for s in seeds}
    for s in seeds[1:]:
        _paired_rows(reference, seed_records[s])
    result = []
    for r in sorted(reference, key=lambda row: row["uid"]):
        out = dict(r)
        for key in METRIC_KEYS + SHAPE_KEYS:
            out[key] = _mean([aligned[s][r["uid"]] for s in seeds], key)
        # A cell's combined RMSE follows its averaged MSE, not mean seed RMSE.
        out["rmse"] = math.sqrt(out["mse"]) if out["mse"] is not None else None
        out.update(seeds=seeds, seed_count=len(seeds), seed_reduction="mean_cell_risk_not_prediction_ensemble")
        result.append(out)
    return result


def paired_comparison(newrecords, baserecords, seed=2024, nboot=10000):
    """Paired group bootstrap of baseline-minus-new MAE; positive means gain.

    Identical support includes the exact valid slots and target fingerprint,
    not just an equal number of future records.  Zero-support cells remain in
    the registered cohort but do not receive invented zero errors.
    """
    if type(seed) is not int or type(nboot) is not int or nboot <= 0:
        raise ValueError("integer bootstrap seed and positive integer nboot required")
    pairs = _paired_rows(newrecords, baserecords)
    good = [(nn, bb) for nn, bb in pairs if nn["support"]]
    by_group = []
    for group in sorted({nn["group"] for nn, _ in good}):
        pp = [(nn, bb) for nn, bb in good if nn["group"] == group]
        new_mae = float(np.mean([nn["mae"] for nn, _ in pp]))
        base_mae = float(np.mean([bb["mae"] for _, bb in pp]))
        by_group.append({"group": group, "new_mae": new_mae, "baseline_mae": base_mae,
                         "absolute_gain": base_mae - new_mae, "supported_cells": len(pp)})
    result = {
        "window": pairs[0][0]["window"] if pairs else None,
        "registered_cells": len(pairs), "paired_cells": len(good), "paired_groups": len(by_group),
        "scored_points": sum(nn["support"] for nn, _ in good),
        "new_mae": _mean(by_group, "new_mae"), "baseline_mae": _mean(by_group, "baseline_mae"),
        "absolute_gain": _mean(by_group, "absolute_gain"), "relative_gain_percent": None,
        "improved_cells": sum(nn["mae"] < bb["mae"] for nn, bb in good),
        "worsened_cells": sum(nn["mae"] > bb["mae"] for nn, bb in good),
        "improved_cell_fraction": None, "improved_group_fraction": None,
        "absolute_gain_ci95": None, "bootstrap_seed": seed, "bootstrap_resamples": nboot,
        "bootstrap_unit": "original_operation_order_group",
        "uncertainty_scope": "fixed_predictions_conditional_not_retraining_or_model_selection",
        "by_group": by_group, "status": "NO_SCORING_SUPPORT",
    }
    if by_group:
        gains = np.asarray([g["absolute_gain"] for g in by_group], dtype=np.float64)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(gains), size=(nboot, len(gains)))
        ci = np.quantile(gains[draws].mean(axis=1), [0.025, 0.975], method="linear")
        result.update(absolute_gain_ci95=ci.tolist(),
                      improved_cell_fraction=result["improved_cells"] / len(good),
                      improved_group_fraction=float(np.mean(gains > 0)), status="COMPLETE")
        if result["baseline_mae"] > 0:
            result["relative_gain_percent"] = 100 * result["absolute_gain"] / result["baseline_mae"]
        else:
            result["status"] = "INCONCLUSIVE_ZERO_CONTROL_RISK"
    return result
