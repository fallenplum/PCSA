"""Prefix-only features for TOTAL life regression; no label enters preprocessing."""
import hashlib
import json
import numpy as np

VERSION = 'life_prefix_v1_float32'
BUDGETS = (10, 20, 50, 100)

def finite(x):
    a = np.asarray(x if x is not None else [], dtype=np.float64).reshape(-1)
    return a[np.isfinite(a)]

def cycle_values(cycle, nominal):
    qd = finite(cycle.get('discharge_capacity_in_Ah'))
    qc = finite(cycle.get('charge_capacity_in_Ah'))
    v = finite(cycle.get('voltage_in_V'))
    i = finite(cycle.get('current_in_A'))
    t = finite(cycle.get('time_in_s'))
    if not len(qd) or not len(v) or not len(i):
        raise ValueError('Missing observed capacity/voltage/current')
    return np.array([np.max(qd)/nominal, np.max(qc)/nominal if len(qc) else np.nan,
                     np.min(v), np.max(v), np.mean(v), np.std(v),
                     np.min(i)/nominal, np.max(i)/nominal, np.mean(np.abs(i))/nominal,
                     np.max(t)-np.min(t) if len(t) else np.nan], dtype=np.float64)

def prefix_features(raw, budget):
    if not isinstance(budget, int) or budget <= 0:
        raise ValueError('Budget must be a positive absolute integer')
    # Slice before inspecting values. No EOL, full-trajectory statistics or padding.
    cycles = raw['cycle_data'][:budget]
    if len(cycles) != budget:
        raise ValueError('Unavailable absolute budget')
    nominal = float(raw['nominal_capacity_in_Ah'])
    if not np.isfinite(nominal) or nominal <= 0:
        raise ValueError('Invalid nominal capacity')
    a = np.stack([cycle_values(c, nominal) for c in cycles])
    x = np.arange(budget, dtype=np.float64)
    x -= x.mean()
    slope = np.nansum(x[:, None] * (a-np.nanmean(a, axis=0)), axis=0) / max(float(x@x), 1)
    # Preserve capacity amplitude and degradation; nominal is a cell specification.
    return np.concatenate([a[0], a[-1], np.nanmean(a, axis=0), np.nanstd(a, axis=0),
                           a[-1]-a[0], slope, [nominal, budget]]).astype(np.float32)

def masked_standardize(x, valid):
    x = np.asarray(x, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError('Empty visible prefix')
    visible = x[valid]
    mean = visible.mean(axis=0)
    std = np.sqrt(visible.var(axis=0)+1e-5)
    return np.where(valid[:, None], (np.where(valid[:, None], x, mean)-mean)/std, 0)

def cache_identity(raw_sha256, budget, alignment='feature', label_version='v10_frozen'):
    payload = dict(version=VERSION, raw_sha256=raw_sha256, budget=budget,
                   alignment=alignment, dtype='float32', label_version=label_version)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

def assert_disjoint(groups):
    names = list(groups)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            overlap = set(groups[name]) & set(groups[other])
            if overlap:
                raise ValueError(f'Cell split overlap: {name}/{other}: {sorted(overlap)}')
