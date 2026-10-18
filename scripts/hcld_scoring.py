"""Source-only HCLD scoring on the complete supported future trajectory.

All identities stay in private prediction artifacts. Public summaries contain
counts and domain aggregates. Missing predictions on supported targets fail.
"""
from __future__ import annotations

import numpy as np
from hcld_common import query_grid

HORIZONS = (("101_200", 100, 200), ("201_500", 200, 500),
            ("501_1000", 500, 1000), ("1001_plus", 1000, 5000))
_FLOAT_GRID=query_grid().numpy()
_RECORD_GRID=np.arange(100,5000,dtype=np.float32)
_RIGHT=np.clip(np.searchsorted(_FLOAT_GRID,_RECORD_GRID),1,127)
_LEFT=_RIGHT-1
_WEIGHT=(_RECORD_GRID-_FLOAT_GRID[_LEFT])/(_FLOAT_GRID[_RIGHT]-_FLOAT_GRID[_LEFT])
_QUERY_INDICES=np.rint(np.linspace(100,4999,128)).astype(np.int64)


def future_arrays(target, mask):
    target = np.asarray(target)
    mask = np.asarray(mask)
    if target.shape != mask.shape or target.ndim != 2 or mask.dtype != bool:
        raise ValueError("Target and Boolean mask must share [battery,record] shape")
    if target.shape[1] == 5000:
        target, mask = target[:, 100:], mask[:, 100:]
    elif target.shape[1] != 4900:
        raise ValueError("Full-future scoring requires 5000 or 4900 labels")
    real = target.astype(np.float64) / 5. + .8
    if not np.isfinite(real[mask]).all():
        raise ValueError("Nonfinite supported target")
    return real, mask & (real > .01)


def dense_prediction(queries):
    queries = np.asarray(queries)
    if queries.ndim != 2 or queries.shape[1] != 128:
        raise ValueError("Prediction must contain the 128 registered query nodes")
    if not np.isfinite(queries).all():
        raise ValueError("Nonfinite model prediction; failed cells cannot be skipped")
    # Same FP32 interpolation nodes as the implementation's deployment path.
    nodes=queries.astype(np.float32,copy=False)
    left=np.take(nodes,_LEFT,axis=1)
    encoded=left+_WEIGHT*(np.take(nodes,_RIGHT,axis=1)-left)
    return encoded.astype(np.float64) / 5. + .8


def _point_errors(prediction,real,valid):
    # The ufunc where mask sanitizes invalid target NaNs before subtraction.
    diff=np.subtract(prediction,real,out=np.zeros_like(prediction),where=valid)
    absolute=np.abs(diff)
    percentage=np.divide(absolute,real,out=np.zeros_like(diff),where=valid)
    return diff,absolute,percentage,diff**2


def _battery_metrics(errors, valid, columns=slice(None)):
    """Reduce precomputed point errors; horizons only select their columns."""
    n = valid[:,columns].sum(axis=1)
    diff,absolute,percentage,squared=(value[:,columns] for value in errors)
    return dict(support=n, mape=np.divide(percentage.sum(1) * 100., n,
                out=np.full(len(n), np.nan), where=n > 0),
                mae=np.divide(absolute.sum(1), n, out=np.full(len(n), np.nan), where=n > 0),
                bias=np.divide(diff.sum(1), n, out=np.full(len(n), np.nan), where=n > 0),
                rmse=np.sqrt(np.divide(squared.sum(1), n,
                                     out=np.full(len(n), np.nan), where=n > 0)))


def _aggregate(values, domains):
    supported = values["support"] > 0
    by_domain = {}
    for domain in sorted(set(domains.tolist())):
        selected = (domains == domain) & supported
        if not selected.any():
            continue
        by_domain[str(domain)] = dict(batteries=int(selected.sum()),
            points=int(values["support"][selected].sum()),
            **{name:float(np.mean(values[name][selected])) for name in ("mape", "mae", "bias", "rmse")})
    if not by_domain:
        raise ValueError("No supported battery in evaluation cohort")
    return dict(domain_macro_mape=float(np.mean([v["mape"] for v in by_domain.values()])),
                supported_batteries=int(supported.sum()), total_batteries=len(domains),
                unsupported_batteries=int((~supported).sum()),
                total_domains=len(set(domains.tolist())),
                unsupported_domains=sorted(set(domains.tolist())-set(by_domain)),
                supported_points=int(values["support"].sum()), by_domain=by_domain)


class ScoringContext:
    """Read-only target-derived evaluation cache, never passed to a model."""
    def __init__(self,target,mask):
        self.target=target;self.mask=mask
        self.real,self.valid=future_arrays(target,mask)
        indices=_QUERY_INDICES if np.asarray(target).shape[1]==5000 else _QUERY_INDICES-100
        self.query_target=np.asarray(target)[:,indices].astype(np.float64)
        self.query_valid=np.asarray(mask)[:,indices]


def score_queries(queries, target, mask, domains, ids=None, context=None):
    """Return public aggregates and private, matched per-battery arrays.

    MAPE averages supported points within a battery, then batteries within a
    domain, then domains equally. Horizon support is reported independently.
    """
    prediction = dense_prediction(queries)
    if context is None:context=ScoringContext(target,mask)
    elif context.target is not target or context.mask is not mask:
        raise ValueError('Scoring cache belongs to different target/mask arrays')
    real,valid=context.real,context.valid
    domains = np.asarray(domains).astype(str)
    if prediction.shape != real.shape or domains.shape != (len(real),):
        raise ValueError("Prediction, target and domain cohort mismatch")
    errors=_point_errors(prediction,real,valid)
    values = _battery_metrics(errors, valid)
    summary = _aggregate(values, domains)
    horizons = {}
    private = dict(**values, domains=domains)
    if ids is not None:
        ids = np.asarray(ids).astype(str)
        if ids.shape != domains.shape or len(set(ids.tolist())) != len(ids):
            raise ValueError("Battery identity is missing or duplicated")
        private["ids"] = ids
    for name, start, stop in HORIZONS:
        partial = _battery_metrics(errors,valid,slice(start-100,stop-100))
        if partial["support"].any():
            horizons[name] = _aggregate(partial, domains)
        else:
            horizons[name] = dict(supported_batteries=0, supported_points=0,
                                  domain_macro_mape=None, by_domain={})
        for key, array in partial.items():
            private[f"horizon_{name}_{key}"] = array
    summary["horizons"] = horizons
    # Query loss uses its own sparse-valid reduction, never the metric weights.
    yy=context.query_target;vv=context.query_valid
    q=np.asarray(queries,dtype=np.float64)
    diff=np.subtract(q,yy,out=np.zeros_like(q),where=vv)
    summary["query_valid_points"] = int(vv.sum())
    summary["query_mse_encoded"] = float((diff**2).sum() / vv.sum()) if vv.any() else None
    return summary, private
