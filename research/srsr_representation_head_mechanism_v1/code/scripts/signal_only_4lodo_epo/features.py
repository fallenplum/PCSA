"""Two preregistered signal-only summaries; all features are functions of X."""
from __future__ import annotations
import numpy as np
from . import common as c

def raw_summary(raw, point_mask):
    """Original four history blocks x two phases x 15 storage bins, no SOH/M."""
    x, m = np.asarray(raw, np.float64), np.asarray(point_mask)
    c.require(x.shape[1:] == (100, 2, 150, 3) and m.shape == x.shape[:-1]
        and m.dtype == np.bool_, 'RAW_SUMMARY_GEOMETRY')
    x = np.where(m[..., None], x, 0.).reshape(len(x), 4, 25, 2, 15, 10, 3)
    mm = m.reshape(len(x), 4, 25, 2, 15, 10)
    count = mm.sum((2, 5))
    mean = x.sum((2, 5)) / np.maximum(count[..., None], 1)
    fraction = count / 250.
    return np.concatenate((mean.reshape(len(x), 360), fraction.reshape(len(x), 120)), -1)

def path_summary(features, path_mask, bin_index):
    """Length-weighted descriptors by block/phase/geometric bin; static runs separate.

    1920 descriptor means +120 observed-cycle fractions +128 static-run means
    +8 static-cycle fractions =2176. A gap is never a measured path segment.
    """
    x, valid, bins = np.asarray(features, np.float64), np.asarray(path_mask), np.asarray(bin_index)
    c.require(x.ndim == 5 and x.shape[1:3] == (100, 2) and x.shape[-1] == 16
        and valid.shape == bins.shape == x.shape[:-1] and valid.dtype == np.bool_, 'PATH_SUMMARY_GEOMETRY')
    n = len(x)
    values = np.zeros((n, 4, 2, 15, 16), np.float64)
    coverage = np.zeros((n, 4, 2, 15), np.float64)
    static = np.zeros((n, 4, 2, 16), np.float64)
    static_coverage = np.zeros((n, 4, 2), np.float64)
    for block in range(4):
        xx = x[:, block * 25:(block + 1) * 25]
        vv = valid[:, block * 25:(block + 1) * 25]
        bb = bins[:, block * 25:(block + 1) * 25]
        for j in range(15):
            keep = vv & (bb == j)
            weight = np.where(keep, xx[..., 15], 0.)
            denominator = weight.sum((1, 3))
            total = (np.where(keep[..., None], xx, 0.) * weight[..., None]).sum((1, 3))
            values[:, block, :, j] = total / np.maximum(denominator[..., None], np.finfo(np.float64).tiny)
            coverage[:, block, :, j] = keep.any(-1).mean(1)
        keep = vv & (bb == -1)
        counts = keep.sum((1, 3))
        static[:, block] = np.where(keep[..., None], xx, 0.).sum((1, 3)) / np.maximum(counts[..., None], 1)
        static_coverage[:, block] = keep.any(-1).mean(1)
    result = np.concatenate((values.reshape(n, -1), coverage.reshape(n, -1), static.reshape(n, -1),
        static_coverage.reshape(n, -1)), -1)
    c.require(result.shape == (n, 2176) and np.isfinite(result).all(), 'FINITE_PATH_SUMMARY_2176_REQUIRED')
    return result

def fit_scaler(x):
    x = np.asarray(x, np.float64)
    c.require(x.ndim == 2 and len(x) > 0 and np.isfinite(x).all(), 'FINITE_TRAIN_FEATURES')
    mean = x.mean(0)
    std = x.std(0)
    zero = std == 0
    scale = np.where(zero, 1., std)
    return {'mean': mean, 'scale': scale, 'train_constant': zero,
            'train_zero': (x == 0.).all(0)}

def transform(x, scaler):
    result = (np.asarray(x, np.float64) - scaler['mean']) / scaler['scale']
    # Columns absent/constant in training cannot be assigned unseen effects.
    result[:, scaler['train_constant']] = 0.
    c.require(np.isfinite(result).all(), 'FINITE_TRANSFORMED_SUMMARY')
    return result
