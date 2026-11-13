"""Exactly two fixed nine-alpha signal-only Ridge grids per held-out source."""
from __future__ import annotations
import time
import numpy as np
from . import common as c, features, metrics

def fit_grid(x, y, mask):
    """Centered dual eigensolver, unpenalized intercept; no own SOH anchor."""
    x, y, mask = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(mask)
    c.require(x.ndim == y.ndim == 2 and len(x) == len(y) and y.shape[1] == 128
        and mask.shape == y.shape and mask.dtype == np.bool_ and np.isfinite(x).all()
        and np.isfinite(y[mask]).all(), 'RIDGE_TRAIN_GEOMETRY')
    co = np.zeros((len(c.ALPHAS), 128, x.shape[1]), np.float64)
    intercept = np.zeros((len(c.ALPHAS), 128), np.float64)
    counts = mask.sum(0)
    patterns = {}
    for j in np.flatnonzero(counts):
        patterns.setdefault(np.packbits(mask[:, j]).tobytes(), []).append(j)
    factor_count = 0
    for columns in patterns.values():
        keep = mask[:, columns[0]]
        xx, yy = x[keep], y[keep][:, columns]
        xm, ym = xx.mean(0), yy.mean(0)
        if len(xx) == 1:
            intercept[:, columns] = ym
            continue
        xc, yc = xx - xm, yy - ym
        gram = xc @ xc.T
        ev, vec = np.linalg.eigh(gram)
        factor_count += 1
        # The Gram matrix is PSD; remove only negative roundoff eigenvalues.
        c.require(float(ev.min()) >= -1e-9 * max(1., float(ev.max())), 'GRAM_NOT_PSD_WITHIN_ROUNDOFF')
        ev = np.maximum(ev, 0.)
        rhs = vec.T @ yc
        left = xc.T @ vec
        for k, alpha in enumerate(c.ALPHAS):
            beta = left @ (rhs / (ev[:, None] + alpha))
            co[k, columns] = beta.T
            intercept[k, columns] = ym - xm @ beta
    c.require((counts > 0).any(), 'NO_SUPPORTED_SOURCE_QUERY_FOR_RIDGE')
    return co, intercept, counts, factor_count

def predict_grid(x, co, intercept, counts):
    x = np.asarray(x, np.float64)
    predicted = np.einsum('bd,aqd->abq', x, co, optimize=True) + intercept[:, None, :]
    supported = np.flatnonzero(counts)
    # Unsupported queries carry the linear interpolation of supported fitted
    # functions, constant outside trained support. No hidden future labels.
    for a in range(len(predicted)):
        for b in range(len(x)):
            predicted[a, b] = np.interp(c.queries(), c.queries()[supported], predicted[a, b, supported])
    c.require(np.isfinite(predicted).all(), 'NONFINITE_RIDGE_PREDICTION')
    return predicted

def feature_matrix(pack, family):
    if family == 'RAW_SUMMARY':
        return features.raw_summary(pack['raw'], pack['point_mask'])
    c.require(family == 'PATH_SUMMARY', 'ONLY_TWO_PREREGISTERED_RIDGE_FAMILIES')
    return features.path_summary(pack['path_features'], pack['path_mask'], pack['path_bin_index'])

def fit(fold, family, train, val, lock_sha):
    name = fold + '_' + family
    root = c.PRIVATE / 'ridge' / name
    receipt_path = c.PUBLIC / 'ridge' / (name + '.json')
    if receipt_path.exists():
        old = c.read(receipt_path)
        c.require(old['status'] == 'COMPLETE' and old['lock_sha256'] == lock_sha
            and old['coefficient_sha256'] == c.sha(root / 'coefficients.npz')
            and old['validation_archive_sha256'] == c.sha(root / 'source_validation.npz'), 'RIDGE_REUSE_IDENTITY_CHANGED')
        return old
    xx, vv = feature_matrix(train, family), feature_matrix(val, family)
    scaler = features.fit_scaler(xx)
    x, v = features.transform(xx, scaler), features.transform(vv, scaler)
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if (root / 'coefficients.npz').exists():
        saved = c.load_npz(root / 'coefficients.npz')
        identity = c.read(root / 'COEFFICIENTS_COMPLETE.json')
        c.require(identity['lock_sha256'] == lock_sha
            and identity['sha256'] == c.sha(root / 'coefficients.npz'), 'UNVERIFIED_RIDGE_COEFFICIENT_CACHE')
        co, inter, counts, factors = saved['coefficients'], saved['intercept'], saved['support_count'], identity['EIGH_calls']
        c.require(all(np.array_equal(saved[k], v) for k, v in scaler.items())
            and np.array_equal(counts, train['loss_mask'][:, c.queries() - 1].sum(0)),
            'CACHED_RIDGE_SCALER_OR_SUPPORT_CHANGED')
    else:
        c.require(not (root / 'BEGIN.json').exists(), 'UNCERTAIN_STARTED_RIDGE_GRID_STOP')
        c.write(root / 'BEGIN.json', {'fold': fold, 'family': family, 'lock_sha256': lock_sha,
            'alpha_count': len(c.ALPHAS), 'start_unix': c.now()}, exclusive=True)
        co, inter, counts, factors = fit_grid(x, train['target_encoded'][:, c.queries() - 1],
            train['loss_mask'][:, c.queries() - 1])
        c.save_npz(root / 'coefficients.npz', coefficients=co, intercept=inter, support_count=counts, **scaler)
        c.write(root / 'COEFFICIENTS_COMPLETE.json', {'lock_sha256': lock_sha,
            'sha256': c.sha(root / 'coefficients.npz'), 'EIGH_calls': factors})
    grid = predict_grid(v, co, inter, counts)
    results = []
    for i, alpha in enumerate(c.ALPHAS):
        scored, _ = metrics.score(metrics.dense_from_queries(grid[i]), val['target_encoded'],
            val['score_mask'], val['domains'])
        results.append({'alpha': alpha, 'source_validation': scored})
    best_value = min(row['source_validation']['full']['point_MAPE'] for row in results)
    selected = max(i for i, row in enumerate(results)
        if row['source_validation']['full']['point_MAPE'] <= best_value + 1e-12)
    c.save_npz(root / 'source_validation.npz', all_alpha_queries=grid, selected_queries=grid[selected],
        target_encoded=val['target_encoded'], score_mask=val['score_mask'],
        ids=val['ids'], domains=val['domains'])
    receipt = {'status': 'COMPLETE', 'fold': fold, 'family': family, 'lock_sha256': lock_sha,
        'feature_dimensions': int(x.shape[1]), 'constant_train_columns': int(scaler['train_constant'].sum()),
        'alphas': list(c.ALPHAS), 'selected_alpha': c.ALPHAS[selected], 'selected_index': selected,
        'grid': results, 'source_validation': results[selected]['source_validation'],
        'support_counts': counts.tolist(), 'EIGH_calls': factors,
        'coefficient_sha256': c.sha(root / 'coefficients.npz'),
        'validation_archive_sha256': c.sha(root / 'source_validation.npz'),
        'selection': 'K100_full_native_point_weighted_MAPE; tie1e-12_larger_alpha',
        'target_scored': False, 'seconds_this_invocation': time.perf_counter() - start,
        'missing_query_rule': 'interpolate_supported_query_functions; constant_extrapolation',
        'true_SOH_anchor_input': False}
    c.write(receipt_path, receipt, exclusive=True)
    return receipt
