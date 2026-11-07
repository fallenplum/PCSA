"""Source-only global reference using the unchanged individual-view scaler."""
from contextlib import contextmanager
import hashlib
import json
import os

import numpy as np

from . import common as c
from scripts.self_reference_selection.views import reference_scale
from scripts.signal_only_4lodo_epo.data import standardize


def _semantic_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


@contextmanager
def _cache_lock(path):
    """Wait for concurrent view preparation on the same local filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            if handle.tell() == 0:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def construct_global_views(physical, mask, original_scaler, reference_scaler, global_scale):
    """Return R, global N and individual-reference validity metadata.

    All valid batteries use the same denominator and the original SR-111
    reference scaler. Invalid references retain the original N=R fallback.
    """
    physical, mask = np.asarray(physical), np.asarray(mask)
    single = physical.ndim == 4
    if single:
        physical, mask = physical[None], mask[None]
    assert physical.ndim == 5 and physical.shape[1:] == (100, 2, 150, 3)
    assert mask.shape == physical.shape[:-1] and mask.dtype == np.bool_
    assert np.isfinite(physical[mask]).all()
    global_scale = float(global_scale)
    assert np.isfinite(global_scale) and global_scale > 0, 'POSITIVE_GLOBAL_REFERENCE_REQUIRED'
    mean = np.asarray(reference_scaler['mean'], np.float64)
    scale = np.asarray(reference_scaler['scale'], np.float64)
    assert mean.shape == scale.shape == (3,)
    assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
    raw = standardize(physical, mask, original_scaler)
    normalized = raw.copy()
    metadata = []
    for index in range(len(physical)):
        info = reference_scale(physical[index], mask[index])
        metadata.append(dict(info, applied_scale=global_scale if info['valid'] else 0.))
        if info['valid']:
            safe = np.where(mask[index, ..., None], physical[index], 0.).astype(np.float64)
            quotient = safe[..., 1:3] / global_scale
            normalized[index, ..., 1:3] = np.where(
                mask[index, ..., None], (quotient - mean[1:3]) / scale[1:3], 0.).astype(np.float32)
    np.testing.assert_array_equal(normalized[..., 0], raw[..., 0])
    assert np.isfinite(normalized).all()
    return (raw[0], normalized[0], metadata[0]) if single else (raw, normalized, metadata)


def fit_global_scale(fold):
    """Freeze the battery-equal median of valid source-train q_ref values."""
    assert fold in c.FOLDS
    source = c.original_data_path(fold, 'train')
    original_scaler, reference_scaler = c.scalers(fold)
    identity = dict(source_archive_sha256=c.sha(source),
        original_scaler_semantic_sha256=_semantic_sha256(original_scaler),
        reference_scaler_semantic_sha256=_semantic_sha256(reference_scaler))
    path = c.PRIVATE / 'global_scales' / (fold + '.json')
    with _cache_lock(c.PRIVATE / 'view_locks' / (fold + '_global_scale.lock')):
        if path.exists():
            saved = c.read(path)
            assert saved['status'] == 'SOURCE_TRAIN_GLOBAL_REFERENCE_FROZEN'
            definition = {key: value for key, value in saved.items() if key != 'definition_sha256'}
            assert saved['definition_sha256'] == _semantic_sha256(definition)
            assert all(saved[key] == value for key, value in identity.items())
            return saved
        with np.load(source, allow_pickle=False) as archive:
            names = archive['ids'].astype(str)
        assert len(np.unique(names)) == len(names)
        references = []
        for name in names:
            physical, mask = c.physical_cell(name)
            references.append(dict(name=str(name), **reference_scale(physical, mask)))
        valid_scales = [row['scale'] for row in references if row['valid']]
        if not valid_scales:
            raise RuntimeError('NO_VALID_SOURCE_TRAIN_REFERENCE_FOR_GLOBAL_MEDIAN')
        result = dict(status='SOURCE_TRAIN_GLOBAL_REFERENCE_FROZEN', fold=fold,
            global_scale=float(np.median(np.asarray(valid_scales, np.float64))),
            fit_role='source_train_only', weighting='equal_valid_reference_battery',
            statistic='FP64_median_of_original_first20_Q_reference_scales',
            reference_scaler_refitted=False, original_R_scaler_refitted=False,
            reference_valid_train_cells=len(valid_scales), total_train_cells=len(names),
            source_train_ids_sha256=_semantic_sha256(names.tolist()), **identity)
        result['definition_sha256'] = _semantic_sha256(result)
        c.write(c.PRIVATE / 'global_scales' / (fold + '_fit_references.json'), references)
        c.write(path, result)
        return result


def prepare_role(fold, role):
    """Construct one global view archive after authenticating the legacy R."""
    assert fold in c.FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        c.verify_source_seal()
    source = c.original_data_path(fold, role)
    global_reference = fit_global_scale(fold)
    original_scaler, reference_scaler = c.scalers(fold)
    identity = dict(original_archive_sha256=c.sha(source),
        global_scale_sha256=c.sha(c.PRIVATE / 'global_scales' / (fold + '.json')),
        global_scale_definition_sha256=global_reference['definition_sha256'],
        original_scaler_semantic_sha256=_semantic_sha256(original_scaler),
        reference_scaler_semantic_sha256=_semantic_sha256(reference_scaler))
    directory = c.PRIVATE / 'views' / fold
    path, receipt_path = directory / (role + '.npz'), directory / (role + '.json')
    with _cache_lock(c.PRIVATE / 'view_locks' / (fold + '_' + role + '.lock')):
        if receipt_path.exists():
            receipt = c.read(receipt_path)
            assert receipt['status'] == 'COMPLETE'
            assert all(receipt[key] == value for key, value in identity.items())
            assert c.sha(path) == receipt['archive_sha256']
            return receipt
        with np.load(source, allow_pickle=False) as archive:
            names = archive['ids'].astype(str)
            old_raw, old_mask = archive['raw'].copy(), archive['point_mask'].copy()
        normalized = np.empty_like(old_raw)
        references = []
        for index, name in enumerate(names):
            physical, mask = c.physical_cell(name)
            np.testing.assert_array_equal(mask, old_mask[index])
            raw, view, info = construct_global_views(physical, mask, original_scaler,
                reference_scaler, global_reference['global_scale'])
            np.testing.assert_array_equal(raw, old_raw[index])
            normalized[index] = view
            references.append(info)
        valid = np.asarray([row['valid'] for row in references], bool)
        phases = np.asarray([row['phase'] for row in references], np.int64)
        c.save_npz(path, ids=names, reference=normalized, reference_valid=valid,
            global_scale=np.asarray(global_reference['global_scale'], np.float64),
            global_scale_sha256=np.asarray(identity['global_scale_sha256']),
            global_scale_definition_sha256=np.asarray(identity['global_scale_definition_sha256']))
        receipt = dict(status='COMPLETE', fold=fold, role=role, cells=len(names),
            original_R_exact=True, original_mask_exact=True, labels_modified=False,
            reference_valid_cells=int(valid.sum()), fallback_cells=int((~valid).sum()),
            phase0_cells=int((phases == 0).sum()), phase1_cells=int((phases == 1).sum()),
            global_scale=global_reference['global_scale'], reference_first20_only=True,
            fallback_equals_R_exact=True, voltage_uses_R_exact=True,
            reference_scaler_refitted=False, view_dtype='float32',
            reference_arithmetic='float64', optimizer_updates=0,
            archive_path=path.relative_to(c.ROOT).as_posix(),
            archive_sha256=c.sha(path), **identity)
        c.write(receipt_path, receipt)
        return receipt


def prepare_source():
    rows = [prepare_role(fold, role) for fold in c.FOLDS for role in ('train', 'val')]
    public_rows = [{key: value for key, value in row.items() if key != 'archive_path'} for row in rows]
    result = dict(status='ALL_SOURCE_GLOBAL_REFERENCE_VIEWS_READY', rows=public_rows,
        source_contexts_overlap=True, global_reference_fit_role='valid_source_train_batteries_only',
        global_reference_weighting='equal_battery_median', reference_scaler_refitted=False,
        no_batteries_removed=True, no_new_labels_or_masks=True, original_R_bitwise_equal=True)
    c.write(c.PUBLIC / 'SOURCE_GLOBAL_REFERENCE_VIEW_AUDIT.json', result)
    return result


if __name__ == '__main__':
    prepare_source()
