"""Standard deterministic Ridge control using the same usable VIQ summaries."""
import numpy as np


ALPHAS = (.1, 1., 10., 100.)


def summary(features):
    frames = (features[:, :20].mean(1), features.mean(1), features[:, -20:].mean(1),
              features[:, -20:].mean(1) - features[:, :20].mean(1))
    return np.concatenate(frames, axis=-1).astype(np.float64)


def fit_predictions(features, y, support, val, alpha):
    # Center separately on each query's legal rows. A constant fallback uses
    # the longest observed source-query fit, shared across all missing horizons.
    coefficients = np.zeros((features.shape[1], y.shape[1]))
    offsets = np.full(y.shape[1], np.nan)
    inv_rows = 1 / support.sum(1).clip(1)
    regularizer = np.eye(features.shape[1]) * alpha
    for j in range(y.shape[1]):
        keep = support[:,j]
        if not keep.any():
            continue
        x = features[keep]
        target = y[keep,j]
        weights = inv_rows[keep]
        xx = np.average(x,axis=0,weights=weights)
        yy = np.average(target,weights=weights)
        x = x - xx
        weighted = x * weights[:,None]
        param = np.linalg.solve(weighted.T@x+regularizer,weighted.T@(target-yy))
        offsets[j], coefficients[:,j] = yy-xx@param, param
    missing = ~np.isfinite(offsets)
    observed = np.flatnonzero(~missing)
    if not len(observed):
        raise ValueError("No source supervision for Ridge")
    for j in np.flatnonzero(missing):
        candidates = observed[observed > 0] if j else observed
        source = candidates[np.argmin(np.abs(candidates-j))]
        offsets[j], coefficients[:,j] = offsets[source], coefficients[:,source]
    return val@coefficients+offsets, (coefficients,offsets)
