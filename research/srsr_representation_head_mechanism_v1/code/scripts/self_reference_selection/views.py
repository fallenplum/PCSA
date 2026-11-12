"""Physical-unit early reference, train-only statistics and deterministic views."""
from pathlib import Path
import os
import time
import numpy as np

from . import common as c
from scripts.signal_only_4lodo_epo.data import standardize, signal_statistics, scaler_from_statistics


def reference_scale(physical, mask):
    """Use only the first twenty provided slots, with the registered phase priority."""
    assert physical.shape == (100, 2, 150, 3) and mask.shape == (100, 2, 150)
    spans = [[], []]
    for phase in (0, 1):
        for record in range(20):
            values = physical[record, phase, :, 2][mask[record, phase]].astype(np.float64)
            if len(values) < 10 or not np.isfinite(values).all():
                continue
            low, high = np.quantile(values, [.05, .95], method='linear')
            span = float(high - low)
            if np.isfinite(span) and span > 1e-8:
                spans[phase].append(span)
    phase = 0 if len(spans[0]) >= 3 else 1
    if len(spans[phase]) < 3:
        return dict(valid=False, scale=0., phase=-1, support=[len(v) for v in spans])
    return dict(valid=True, scale=float(np.median(np.asarray(spans[phase], np.float64))),
                phase=phase, support=[len(v) for v in spans])


def physical_cell(name):
    entry = c.read(c.PRIVATE / 'PHYSICAL_BINDINGS.json')['cells'][str(name)]
    path = c.resolve(entry['path'])
    assert c.sha(path) == entry['sha256']
    with np.load(path, allow_pickle=False) as archive:
        physical, mask = archive['physical_viq'].copy(), archive['point_mask'].copy()
    assert physical.dtype == np.float32 and mask.dtype == np.bool_
    assert physical.shape == (100, 2, 150, 3) and mask.shape == (100, 2, 150)
    assert np.isfinite(physical[mask]).all()
    return physical, mask


def construct_views(physical, mask, original_scaler, reference_scaler):
    """Physical arrays may have a batch axis; both views return FP32."""
    physical, mask = np.asarray(physical), np.asarray(mask)
    single = physical.ndim == 4
    if single:
        physical, mask = physical[None], mask[None]
    assert physical.shape[1:] == (100, 2, 150, 3) and mask.shape == physical.shape[:-1]
    assert mask.dtype == np.bool_ and np.isfinite(physical[mask]).all()
    R = standardize(physical, mask, original_scaler)
    N = R.copy()
    records = []
    mu = np.asarray(reference_scaler['mean'], dtype=np.float64)
    sigma = np.asarray(reference_scaler['scale'], dtype=np.float64)
    for i in range(len(physical)):
        info = reference_scale(physical[i], mask[i])
        records.append(info)
        if info['valid']:
            safe = np.where(mask[i, ..., None], physical[i], 0.).astype(np.float64)
            quotient = safe[..., 1:3] / info['scale']
            N[i, ..., 1:3] = np.where(mask[i, ..., None], (quotient - mu[1:3]) / sigma[1:3], 0.).astype(np.float32)
    np.testing.assert_array_equal(N[..., 0], R[..., 0])
    assert np.isfinite(N[mask]).all()
    return (R[0], N[0], records[0]) if single else (R, N, records)


def scalers(fold):
    binding = c.read(c.PRIVATE / 'ORIGINAL_SCALER_BINDINGS.json')[fold]
    path = c.resolve(binding['path'])
    assert c.sha(path) == binding['sha256']
    return c.read(path), c.read(c.PRIVATE / 'reference_scalers' / (fold + '.json'))


def fit_source_scaler(fold):
    target = c.PRIVATE / 'reference_scalers' / (fold + '.json')
    if target.exists():
        return c.read(target)
    with np.load(c.original_data_path(fold, 'train'), allow_pickle=False) as archive:
        names = archive['ids'].astype(str)
    statistics = []
    references = []
    for name in names:
        physical, mask = physical_cell(name)
        info = reference_scale(physical, mask)
        references.append(dict(name=name, **info))
        if info['valid']:
            quotient = np.where(mask[..., None], physical, 0.).astype(np.float64)
            quotient[..., 1:3] /= info['scale']
            statistics.append(signal_statistics(quotient, mask))
    if not statistics:
        raise RuntimeError('NO_VALID_SOURCE_TRAIN_REFERENCE_FOR_SCALER')
    result = scaler_from_statistics(statistics)
    result.update(view='physical_I_Q_divided_by_early_Q_span',
        voltage_channel='uses_original_R_directly;reference_V_statistics_unused',
        reference_valid_train_cells=len(statistics), total_train_cells=len(names),
        reference_records=[1, 20], quantile_method='linear_FP64', original_data_role='train')
    c.write(target, result)
    c.write(c.PRIVATE / 'reference_scalers' / (fold + '_fit_references.json'), references)
    return result


def prepare_role(fold, role):
    lock_path = c.PRIVATE / 'view_locks' / (fold + '_' + role + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.write(b'0');handle.flush();handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            return _prepare_role(fold, role)
        finally:
            if os.name == 'nt':
                handle.seek(0);msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _prepare_role(fold, role):
    """Create N without changing any original R, mask, labels or row order."""
    if role == 'test':
        c.verify_diagnostic_seal()
    directory = c.PRIVATE / 'views' / fold
    path, receipt_path = directory / (role + '.npz'), directory / (role + '.json')
    if receipt_path.exists():
        receipt = c.read(receipt_path)
        assert c.sha(path) == receipt['archive_sha256']
        return receipt
    original, ref_scaler = scalers(fold)
    with np.load(c.original_data_path(fold, role), allow_pickle=False) as archive:
        names = archive['ids'].astype(str)
        old_R, old_mask = archive['raw'].copy(), archive['point_mask'].copy()
    normalized = np.empty_like(old_R)
    refs, min_values, max_values = [], np.full(3, np.inf), np.full(3, -np.inf)
    for i, name in enumerate(names):
        physical, mask = physical_cell(name)
        np.testing.assert_array_equal(mask, old_mask[i])
        R, N, info = construct_views(physical, mask, original, ref_scaler)
        np.testing.assert_array_equal(R, old_R[i])
        normalized[i] = N
        refs.append(info)
        if mask.any():
            min_values = np.minimum(min_values, N[mask].min(0))
            max_values = np.maximum(max_values, N[mask].max(0))
    valid = np.asarray([r['valid'] for r in refs], bool)
    scales = np.asarray([r['scale'] for r in refs], np.float64)
    phases = np.asarray([r['phase'] for r in refs], np.int64)
    c.save_npz(path, ids=names, reference=normalized, reference_valid=valid,
        reference_scale=scales, reference_phase=phases)
    receipt = dict(status='COMPLETE', fold=fold, role=role, cells=len(names),
        original_R_exact=True, original_mask_exact=True, labels_modified=False,
        reference_valid_cells=int(valid.sum()), fallback_cells=int((~valid).sum()),
        phase0_cells=int((phases == 0).sum()), phase1_cells=int((phases == 1).sum()),
        scale_Ah_summary=dict(min=float(scales[valid].min()), median=float(np.median(scales[valid])), max=float(scales[valid].max())) if valid.any() else None,
        reference_standardized_minimum=min_values.tolist(), reference_standardized_maximum=max_values.tolist(),
        reference_scaler_sha256=c.sha(c.PRIVATE / 'reference_scalers' / (fold + '.json')),
        archive_sha256=c.sha(path), reference_first20_only=True, fallback_equals_R_exact=True,
        view_dtype='float32', reference_arithmetic='float64', optimizer_updates=0)
    c.write(receipt_path, receipt)
    c.write(c.PUBLIC / 'view_receipts' / (fold + '_' + role + '.json'), receipt)
    return receipt


def prepare_source():
    rows = []
    for fold in c.FOLDS:
        fit_source_scaler(fold)
        for role in ('train', 'val'):
            rows.append(prepare_role(fold, role))
    result = dict(status='ALL_SOURCE_REFERENCE_VIEWS_READY', rows=rows,
        source_contexts_overlap=True, no_batteries_removed=True,
        no_new_labels_or_masks=True, original_R_bitwise_equal=True,
        reference_fit_role='valid_reference_source_train_cells_only')
    c.write(c.PUBLIC / 'SOURCE_REFERENCE_VIEW_AUDIT.json', result)
    return result


if __name__ == '__main__':
    prepare_source()
