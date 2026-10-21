"""Fixed-prefix features: neither target values nor future availability enters X."""
from __future__ import annotations

import numpy as np

NOMINAL_MAH = 35.0
PREFIX, HORIZON = 20, 96


def anchor(p: dict, cell: int) -> float:
    valid = np.flatnonzero(p['prefix_q_mask'][cell])
    if not len(valid):
        raise ValueError('NO_PREFIX_ANCHOR')
    return float(p['prefix_q'][cell, valid[-1]])


def history_summary(p: dict, cell: int) -> np.ndarray:
    mask = np.asarray(p['prefix_q_mask'][cell, 1:], dtype=bool)
    x = np.arange(1, PREFIX + 1, dtype=float)[mask]
    y = np.asarray(p['prefix_q'][cell, 1:], dtype=float)[mask] / NOMINAL_MAH
    if not len(y):
        raise ValueError('NO_ORDINARY_PREFIX')
    slope = float(np.sum((x-x.mean())*(y-y.mean())) / np.sum((x-x.mean())**2)) if len(y) > 1 else 0.0
    a = anchor(p, cell) / NOMINAL_MAH
    return np.array([a, y[0], y.mean(), y.std(), slope*PREFIX, np.ptp(y), a-y[0], len(y)/PREFIX])


def masked_statistics(values: np.ndarray, valid: np.ndarray, axis) -> tuple[np.ndarray, np.ndarray]:
    """Unobserved entries have no effect; zero variance remains unit scale."""
    count = valid.sum(axis=axis)
    total = np.where(valid, values, 0.0).sum(axis=axis)
    mean = np.divide(total, count, out=np.zeros_like(total, dtype=float), where=count > 0)
    expand = mean
    for dim in sorted((axis,) if isinstance(axis, int) else axis):
        expand = np.expand_dims(expand, dim)
    variance_sum = np.where(valid, (values-expand)**2, 0.0).sum(axis=axis)
    variance = np.divide(variance_sum, count, out=np.zeros_like(total, dtype=float), where=count > 0)
    scale = np.sqrt(variance)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return mean, scale


def fit_scaler(p: dict, fitting_cells: list[int]) -> dict:
    ids = np.asarray(fitting_cells, dtype=int)
    if not len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError('INVALID_FITTING_CELL_SET')
    qmean, qscale = masked_statistics(p['prefix_q'][ids]/NOMINAL_MAH, p['prefix_q_mask'][ids], 0)
    amean, ascale = masked_statistics(p['past_actions'][ids]/NOMINAL_MAH, p['past_actions_mask'][ids], (0, 1))
    summaries = np.stack([history_summary(p, int(i)) for i in ids])
    smean, sscale = masked_statistics(summaries, np.ones_like(summaries, dtype=bool), 0)
    zmean, zscale = masked_statistics(p['eis'][ids], p['eis_mask'][ids], 0)
    return {name: np.asarray(value) for name, value in dict(qmean=qmean, qscale=qscale, amean=amean,
            ascale=ascale, smean=smean, sscale=sscale, zmean=zmean, zscale=zscale).items()}


def action_support(p: dict, cell: int) -> np.ndarray:
    return np.logical_and.accumulate(np.all(p['future_actions_mask'][cell], axis=1))


def evaluation_support(p: dict, cell: int) -> np.ndarray:
    return action_support(p, cell) & np.asarray(p['target_mask'][cell], dtype=bool)


def query_features(p: dict, cell: int, h: int, arm: str, scaler: dict) -> np.ndarray:
    if not 1 <= h <= HORIZON or arm not in ('H', 'HEIS'):
        raise ValueError('QUERY_OR_ARM_OUT_OF_CONTRACT')
    # This check is confined to the requested action prefix. No mask is a feature.
    if not np.all(p['future_actions_mask'][cell, :h]):
        raise ValueError('QUERY_ACTION_PREFIX_UNSUPPORTED')
    qmask, amask = p['prefix_q_mask'][cell], p['past_actions_mask'][cell]
    q = np.where(qmask, (p['prefix_q'][cell]/NOMINAL_MAH-scaler['qmean'])/scaler['qscale'], 0.0)
    a = np.where(amask, (p['past_actions'][cell]/NOMINAL_MAH-scaler['amean'])/scaler['ascale'], 0.0)
    summary = (history_summary(p, cell)-scaler['smean'])/scaler['sscale']
    trace = np.zeros((HORIZON, 3), dtype=float)
    trace[:h] = (p['future_actions'][cell, :h]/NOMINAL_MAH-scaler['amean'])/scaler['ascale']
    active = (np.arange(HORIZON) < h).astype(float)  # Determined by query h only.
    known = trace[:h]
    future_summary = np.concatenate([known[-1], known.mean(axis=0), known.std(axis=0), known[-1]-known[0]])
    t = h/HORIZON
    offsets = np.array([t, t*t, np.log1p(h)/np.log1p(HORIZON)])
    if arm == 'H':
        z = np.zeros_like(p['eis'][cell], dtype=float)
    else:
        if not np.all(p['eis_mask'][cell]):
            raise ValueError('CURRENT_EIS_UNSUPPORTED')
        z = (p['eis'][cell]-scaler['zmean'])/scaler['zscale']
    result = np.concatenate([q, qmask.astype(float), a.ravel(), amask.astype(float).ravel(),
                             summary, trace.ravel(), active, future_summary, offsets, z.ravel()])
    if result.shape != (683,) or not np.all(np.isfinite(result)):
        raise ValueError('FEATURE_SHAPE_OR_FINITE_FAILURE')
    return result.astype(np.float32)


def rows(p: dict, cells: list[int], arm: str, scaler: dict) -> dict:
    xs, ys, ids, hs, anchors = [], [], [], [], []
    for cell in cells:
        for j in np.flatnonzero(evaluation_support(p, cell)):
            h = int(j)+1
            value = anchor(p, cell)
            xs.append(query_features(p, cell, h, arm, scaler))
            ys.append((float(p['targets'][cell, j])-value)/NOMINAL_MAH)
            ids.append(cell); hs.append(h); anchors.append(value)
    if not xs:
        raise ValueError('NO_SUPPORTED_QUERIES')
    return dict(X=np.stack(xs), y=np.asarray(ys, dtype=np.float32), cells=np.asarray(ids),
                h=np.asarray(hs), anchor=np.asarray(anchors))


def prediction_rows(p: dict, cells: list[int], arm: str, scaler: dict) -> dict:
    """Inference support never reads future target values or their masks."""
    xs, ids, hs, anchors = [], [], [], []
    for cell in cells:
        for j in np.flatnonzero(action_support(p, cell)):
            h = int(j)+1
            xs.append(query_features(p, cell, h, arm, scaler))
            ids.append(cell); hs.append(h); anchors.append(anchor(p, cell))
    if not xs:
        raise ValueError('NO_INPUT_SUPPORTED_QUERIES')
    return dict(X=np.stack(xs), cells=np.asarray(ids), h=np.asarray(hs), anchor=np.asarray(anchors))


def fixed_folds(channels: list[str], seed: int = 2024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = sorted(set(channels))
    if len(channels) != 24 or len(groups) != 8:
        raise ValueError('FIXED_SOURCE_COHORT_SIZE')
    folds = np.full(24, -1, dtype=np.int64)
    for group in groups:
        ids = np.flatnonzero(np.asarray(channels) == group)
        if len(ids) != 3:
            raise ValueError('THREE_CELLS_PER_CHANNEL_REQUIRED')
        folds[rng.permutation(ids)] = np.arange(3)
    return folds


def direct_predictions(p: dict) -> dict[str, np.ndarray]:
    """Zero population fits: persistence and OLS of the fixed observed 20 slots."""
    carry, linear = [], []
    future_x = np.arange(PREFIX+1, PREFIX+HORIZON+1, dtype=float)
    for cell in range(len(p['prefix_q'])):
        carry.append(np.full(HORIZON, anchor(p, cell)))
        mask = p['prefix_q_mask'][cell, 1:]
        x = np.arange(1, PREFIX+1, dtype=float)[mask]
        y = p['prefix_q'][cell, 1:][mask]
        slope = np.sum((x-x.mean())*(y-y.mean())) / np.sum((x-x.mean())**2) if len(x) > 1 else 0.0
        last_cycle = int(np.flatnonzero(p['prefix_q_mask'][cell])[-1])
        linear.append(anchor(p, cell) + slope*(future_x-last_cycle))
    return {'persistence': np.stack(carry), 'prefix_OLS': np.stack(linear)}
