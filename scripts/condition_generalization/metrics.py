"""V1.1 native risks: points -> cells -> protocol groups -> sources.

The old battery-to-domain aggregate is deliberately not reused. The integer
query grid and FP64 interpolation are reused byte for byte.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

from scripts.causal_delta_bridge.metrics import dense_from_queries, assert_same

WINDOWS = {"full": (100, 5000), "near": (100, 200),
           "mid": (200, 500), "far": (500, 5000)}
METRICS = ("mae", "rmse", "bias", "mse")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def mean(values):
    values = list(values)
    require(all(v is not None and math.isfinite(float(v)) for v in values),
            "RISK_MEANS_MUST_NOT_SILENTLY_DROP_MISSING_VALUES")
    return math.fsum(float(v) for v in values) / len(values) if values else None


def valid_mask(mask, capacity_state=None):
    mask = np.asarray(mask)
    require(mask.dtype == np.bool_ and mask.ndim == 2 and mask.shape[1] == 5000
            and not mask[:, :100].any(), "V1_1_CANONICAL_FUTURE_MASK_REQUIRED")
    if capacity_state is None:
        return mask.copy()
    state = np.asarray(capacity_state)
    require(state.shape == mask.shape and np.isin(state, (0, 1, 2, 3)).all(),
            "CAPACITY_STATE_SCHEMA_CHANGED")
    return mask & (state == 1)


def joint_population(mask):
    mask = valid_mask(mask)
    return mask[:, 100:200].any(axis=1) & mask[:, 500:].any(axis=1)


def _risk(rows):
    chosen = [row for row in rows if row.get("in_population", True)]
    supported = [row for row in chosen if row["points"] > 0]
    return dict(registered_batteries=len(rows), population_batteries=len(chosen),
        batteries=len(supported), unsupported_batteries=len(chosen)-len(supported),
        points=sum(row["points"] for row in supported),
        **{metric: mean(row[metric] for row in supported) for metric in METRICS})


def aggregate(rows):
    """True group-macro primary risk and separately labelled cell macro risk.

    Missing window support is explicit; an empty source is omitted only from
    descriptive window averages, and recorded in unsupported_sources. Decision
    code separately requires every prespecified full/near comparison layer.
    """
    result = {}
    for window in WINDOWS:
        selected = [row for row in rows if row["window"] == window]
        sources = sorted({row["source_dataset"] for row in selected})
        by_source, by_group = {}, {}
        for source in sources:
            source_cells = [row for row in selected if row["source_dataset"] == source]
            group_risks = {}
            for group in sorted({row["split_group_id"] for row in source_cells}):
                risk = _risk([row for row in source_cells if row["split_group_id"] == group])
                group_risks[group] = risk
                by_group[source + "::" + group] = dict(source_dataset=source,
                    split_group_id=group, **risk)
            supported = [row for row in group_risks.values() if row["batteries"]]
            cell_risk = _risk(source_cells)
            by_source[source] = dict(cell_risk, groups=len(supported),
                registered_groups=len(group_risks), unsupported_groups=len(group_risks)-len(supported),
                by_group=group_risks,
                **{"cell_macro_"+metric: cell_risk[metric] for metric in METRICS},
                **{metric: mean(row[metric] for row in supported) for metric in METRICS})
        supported = [row for row in by_source.values() if row["batteries"]]
        cell_pooled = _risk(selected)
        result[window] = dict(cell_pooled, sources=len(supported), registered_sources=len(sources),
            unsupported_sources=len(sources)-len(supported),
            groups=sum(row["groups"] for row in by_source.values()),
            registered_groups=sum(row["registered_groups"] for row in by_source.values()),
            by_source=by_source, by_group=by_group,
            **{"cell_pooled_"+metric: cell_pooled[metric] for metric in METRICS},
            **{"cell_macro_"+metric: mean(row["cell_macro_"+metric] for row in supported)
               for metric in METRICS},
            **{metric: mean(row[metric] for row in supported) for metric in METRICS})
    return result


def score(prediction, target, mask, ids, sources, split_groups, *,
          capacity_state=None, members=None):
    """Native .2*(encoded prediction-target), with each cell weighted equally.

    Passing capacity_state filters legacy support. Otherwise mask must already
    be certified V1.1 by the data/selection caller. No target-value threshold is
    applied and no supported future label is restored.
    """
    prediction, target = np.asarray(prediction), np.asarray(target)
    valid = valid_mask(mask, capacity_state)
    require(prediction.shape == target.shape == valid.shape,
            "DENSE_SCORE_SHAPES_CHANGED")
    require(np.isfinite(prediction[valid]).all() and np.isfinite(target[valid]).all(),
            "NONFINITE_SUPPORTED_VALUES")
    ids, sources, split_groups = list(map(str, ids)), list(map(str, sources)), list(map(str, split_groups))
    require(len(ids) == len(sources) == len(split_groups) == len(target)
            and len(set(ids)) == len(ids) and all(ids) and all(sources) and all(split_groups),
            "EXPLICIT_UNIQUE_CELL_SOURCE_AND_PROTOCOL_IDENTITIES_REQUIRED")
    chosen = np.ones(len(ids), dtype=np.bool_) if members is None else np.asarray(members)
    require(chosen.dtype == np.bool_ and chosen.shape == (len(ids),), "FIXED_POPULATION_REQUIRED")
    rows = []
    for index, (cell, source, group) in enumerate(zip(ids, sources, split_groups)):
        support = valid[index] if chosen[index] else np.zeros(5000, dtype=np.bool_)
        # Mask first, preserving exactly the old FP64 subtraction arithmetic.
        error = .2 * (np.where(support, prediction[index], 0.).astype(np.float64)
                      - np.where(support, target[index], 0.).astype(np.float64))
        for window, (start, stop) in WINDOWS.items():
            at = support[start:stop]
            values = error[start:stop][at]
            n = len(values)
            row = dict(battery_id=cell, source_dataset=source, split_group_id=group,
                window=window, in_population=bool(chosen[index]), points=n,
                **{metric: None for metric in METRICS})
            if n:
                mse = float(np.mean(values * values))
                row.update(mae=float(np.abs(values).mean()), rmse=math.sqrt(mse),
                    bias=float(values.mean()), mse=mse)
            rows.append(row)
    return aggregate(rows), rows
