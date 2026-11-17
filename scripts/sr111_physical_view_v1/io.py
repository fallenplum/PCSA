"""Private, identity-checked observable caches with no SOH-label access."""
import hashlib
from pathlib import Path
import json
import zipfile

import numpy as np

from . import common as c
from . import views


def observable_path(name):
    key = hashlib.sha256(str(name).encode()).hexdigest()
    revision = c.sha(Path(views.__file__))[:16]
    return c.PRIVATE / 'observable_views' / revision / (key + '.npz')


def load_observable(name, registered, *, construct=True):
    path = observable_path(name)
    source = registered['cells'][name]
    if path.is_file():
        manifest_path = c.PRIVATE / 'OBSERVABLE_CACHE_BINDINGS.json'
        if manifest_path.is_file():
            entry = c.read(manifest_path)[name]
            assert c.sha(path) == entry['sha256'], 'OBSERVABLE_CACHE_ARCHIVE_CHANGED'
        with np.load(path, allow_pickle=False) as archive:
            assert str(archive['source_sha256']) == source['sha256']
            assert str(archive['views_code_sha256']) == c.sha(Path(views.__file__))
            result = {key: archive[key].copy() for key in archive.files
                      if key not in ('source_sha256', 'views_code_sha256') and not key.startswith('reference__')}
            result['reference'] = {key.removeprefix('reference__'): archive[key].copy()
                                   for key in archive.files if key.startswith('reference__')}
        assert result['physical_features'].shape == (100, 2, 150, 2)
        assert result['physical_mask'].shape == (100, 2, 150)
        assert result['physical_mask'].dtype == np.bool_
        assert np.isfinite(result['physical_features']).all()
        assert np.all(result['physical_features'][~result['physical_mask']] == 0)
        return result, False
    if not construct:
        raise FileNotFoundError(path)
    physical, mask = c.load_physical(name, registered)
    result = views.construct_physical_view(physical, mask)
    assert not np.any(result['physical_mask'] & ~mask)
    assert np.isfinite(result['physical_features']).all()
    assert np.all(result['physical_features'][~result['physical_mask']] == 0)
    fields = {key: value for key, value in result.items() if key != 'reference'}
    fields.update({'reference__' + key: value for key, value in result['reference'].items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **fields, source_sha256=source['sha256'],
                            views_code_sha256=c.sha(Path(views.__file__)))
    temporary.replace(path)
    return result, True


def inputs(pack, index, device):
    """Only prefix observables enter the model. Targets remain in the caller."""
    import torch
    names = ('raw', 'point_mask', 'reference', 'physical_features', 'physical_mask')
    return {name: torch.as_tensor(np.ascontiguousarray(pack[name][index]),
                                 dtype=torch.bool if name.endswith('mask') else torch.float32,
                                 device=device) for name in names}


PACK_FIELDS = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
               'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
               'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')


def _original_json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       indent=2, allow_nan=False) + '\n').encode('utf-8')


def _legacy_root(registered):
    return Path(registered['old_authentication_path']).parents[2]


def _scalers(fold, registered):
    row = registered['folds'][fold]
    if 'reconstructed_original_scalers' in row:
        recovered = row['reconstructed_original_scalers']
        raw, reference = recovered['raw'], recovered['reference']
        raw_sha = recovered['certification']['scaler']['expected_sha256']
        reference_sha = recovered['certification']['reference_scaler']['expected_sha256']
    else:
        raw_row, ref_row = (row['existing_local_scalers'][key] for key in ('raw', 'reference'))
        assert c.sha(raw_row['path']) == raw_row['sha256']
        assert c.sha(ref_row['path']) == ref_row['sha256']
        raw, reference = c.read(raw_row['path']), c.read(ref_row['path'])
        raw_sha, reference_sha = raw_row['sha256'], ref_row['sha256']
    assert hashlib.sha256(_original_json_bytes(raw)).hexdigest() == raw_sha
    assert hashlib.sha256(_original_json_bytes(reference)).hexdigest() == reference_sha
    return raw, reference, raw_sha, reference_sha


def _selected_npy_rows(path, key, indices):
    """Interpret only requested source rows from an authenticated NPY member.

    A compressed seek can decompress skipped opaque bytes. Those rows are never
    converted to numerical arrays or used to construct any target or statistic.
    """
    indices = np.asarray(indices, dtype=np.int64)
    assert indices.ndim == 1 and len(np.unique(indices)) == len(indices)
    with zipfile.ZipFile(path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
        assert not fortran and not dtype.hasobject and len(shape) >= 1
        assert np.all((indices >= 0) & (indices < shape[0]))
        row_size = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        offset = stream.tell()
        result = np.empty((len(indices), *shape[1:]), dtype=dtype)
        for output in np.argsort(indices):
            stream.seek(offset + int(indices[output]) * row_size)
            content = stream.read(row_size)
            assert len(content) == row_size, 'TRUNCATED_SOURCE_LABEL_ROW'
            result[output] = np.frombuffer(content, dtype=dtype).reshape(shape[1:])
    return result


def _capacity_support(names, registered):
    manifest = c.read(registered['signal_manifest_path'])
    record = manifest['folds']['HUST']['capacity_states']
    path = Path(registered['signal_manifest_path']).parent / record['path']
    assert c.sha(path) == record['sha256']
    with np.load(path, allow_pickle=False) as archive:
        all_names = archive['names'].astype(str)
    lookup = {name: index for index, name in enumerate(all_names)}
    return _selected_npy_rows(path, 'capacity_state', [lookup[name] for name in names])


def _corpus_labels(names, registered):
    """Reuse original SOH values with exact V1.1 support on the selected IDs."""
    from scripts.signal_only_4lodo_epo.data import target_masks
    # The original corpus path is already authenticated by the frozen manifest.
    manifest = c.read(registered['signal_manifest_path'])
    record = manifest['frozen_inputs']['six_baseline_corpus']
    path = Path(record['absolute_path'])
    assert c.sha(path) == record['sha256']
    with np.load(path, allow_pickle=False) as archive:
        identifiers = archive['battery_id'].astype(str)
    lookup = {name: index for index, name in enumerate(identifiers)}
    indices = [lookup[name] for name in names]
    values = _selected_npy_rows(path, 'soh_trajectory', indices)
    old_mask = _selected_npy_rows(path, 'trajectory_mask', indices).astype(bool)
    capacity = _capacity_support(names, registered)
    masks = [target_masks(y, m, state) for y, m, state in zip(values, old_mask, capacity)]
    return dict(target_encoded=values, original_target_mask=old_mask,
                loss_mask=np.stack([item[0] for item in masks]),
                score_mask=np.stack([item[1] for item in masks]),
                legacy_score_mask=np.stack([item[2] for item in masks]),
                anchor_label_encoded=values[:, 99].copy(),
                anchor_capacity_state=capacity[:, 99].copy(), capacity_state=capacity)


def _original_pack(fold, role, names, registered):
    from scripts.self_reference_selection.views import construct_views
    row = registered['folds'][fold]
    raw_scaler, ref_scaler, raw_sha, ref_sha = _scalers(fold, registered)
    if role in ('train', 'val') and row['local_source_archives']:
        source = row['local_source_archives'][role]
        assert c.sha(source['path']) == source['sha256']
        with np.load(source['path'], allow_pickle=False) as archive:
            pack = {key: archive[key].copy() for key in PACK_FIELDS}
        np.testing.assert_array_equal(pack['ids'].astype(str), names)
        old_private = _legacy_root(registered) / '.cache/self_reference_selection_factorial_v1'
        path = old_private / 'views' / fold / (role + '.npz')
        receipt = c.read(path.with_suffix('.json'))
        assert c.sha(path) == receipt['archive_sha256']
        assert receipt['reference_scaler_sha256'] == ref_sha
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ids'].astype(str), names)
            pack['reference'] = archive['reference'].copy()
        pack['capacity_state'] = _capacity_support(names, registered)
        if role == 'train':
            auxiliary = row['local_source_archives']['auxiliary_support']
            assert c.sha(auxiliary['path']) == auxiliary['sha256']
            with np.load(auxiliary['path'], allow_pickle=False) as archive:
                np.testing.assert_array_equal(pack['capacity_state'], archive['capacity_state'])
        assert str(pack['scaler_sha256']) == raw_sha
        return pack, dict(kind='exact_original_source_pack', archive_sha256=source['sha256'],
                          reference_archive_sha256=receipt['archive_sha256'])
    raw = np.empty((len(names), 100, 2, 150, 3), dtype=np.float32)
    reference = np.empty_like(raw)
    point_mask = np.empty(raw.shape[:-1], dtype=bool)
    for index, name in enumerate(names):
        physical, mask = c.load_physical(name, registered)
        raw[index], reference[index], _ = construct_views(physical, mask, raw_scaler, ref_scaler)
        point_mask[index] = mask
    pack = dict(raw=raw, reference=reference, point_mask=point_mask,
                ids=np.asarray(names), domains=np.asarray([registered['cells'][n]['domain'] for n in names]),
                query_records=c.QUERY.copy(), scaler_sha256=np.asarray(raw_sha))
    pack.update(_corpus_labels(names, registered))
    return pack, dict(kind='original_corpus_selected_rows_and_exact_authenticated_scalers',
                      raw_scaler_sha256=raw_sha, reference_scaler_sha256=ref_sha,
                      only_requested_rows_interpreted=True,
                      compressed_container_may_decompress_skipped_opaque_bytes=True)


def _role_path(fold, role):
    return c.PRIVATE / 'data' / fold / (role + '.npz')


def _role_identity(fold, role, registered):
    scaler_dir = c.PRIVATE / 'scalers' / fold
    return dict(fold=fold, role=role, input_binding_sha256=c.binding_identity(registered),
                split_sha256=registered['folds'][fold]['split_sha256'],
                views_code_sha256=c.sha(Path(views.__file__)),
                physical_scaler_sha256=c.sha(scaler_dir / 'physical_scaler.json'),
                diagnostic_scaler_sha256=c.sha(scaler_dir / 'diagnostic_scaler.json'))


def prepare_data(fold, role):
    assert fold in c.FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        c.verify_source_seal()
    registered = c.bindings()
    support = c.read(c.REPORT / 'P0_SOURCE_SUPPORT.json')
    assert support['status'] == 'P0_SOURCE_SUPPORT_PASS', 'P0_SOURCE_GATE_NOT_PASSED'
    assert support['views_code_sha256'] == c.sha(Path(views.__file__)), 'P0_EXTRACTOR_IDENTITY_CHANGED'
    assert support['p0_input_lock_sha256'] == c.sha(c.REPORT / 'P0_INPUT_LOCK.json')
    path = _role_path(fold, role)
    identity = _role_identity(fold, role, registered)
    if path.with_suffix('.json').is_file():
        receipt = c.read(path.with_suffix('.json'))
        assert receipt['identity'] == identity
        assert c.sha(path) == receipt['archive_sha256']
        return receipt
    key = {'train': 'source_train_ids', 'val': 'source_validation_ids', 'test': 'target_ids'}[role]
    names = registered['folds'][fold][key]
    pack, original = _original_pack(fold, role, names, registered)
    physical_scaler = c.read(c.PRIVATE / 'scalers' / fold / 'physical_scaler.json')
    diagnostic_scaler = c.read(c.PRIVATE / 'scalers' / fold / 'diagnostic_scaler.json')
    sigma = np.asarray(diagnostic_scaler['sigma'], dtype=np.float64)
    active = np.asarray(diagnostic_scaler['active'], dtype=bool)
    features, feature_masks, diagnostics, diagnostic_masks = [], [], [], []
    for name in names:
        observable, _ = load_observable(name, registered, construct=False)
        feature, mask = views.apply_physical_scaler(observable, physical_scaler)
        target, target_mask = views.diagnostic_targets(observable)
        target_mask &= active[None]
        features.append(feature)
        feature_masks.append(mask)
        diagnostics.append(np.where(target_mask, target / sigma[None], 0.).astype(np.float32))
        diagnostic_masks.append(target_mask)
    pack.update(physical_features=np.stack(features), physical_mask=np.stack(feature_masks),
                diagnostic_target=np.stack(diagnostics), diagnostic_mask=np.stack(diagnostic_masks),
                diagnostic_sigma=sigma, diagnostic_active_mask=active)
    assert np.array_equal(pack['query_records'], c.QUERY)
    assert np.isfinite(pack['diagnostic_target']).all()
    assert not np.any(pack['physical_mask'] & ~pack['point_mask'])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **pack)
    temporary.replace(path)
    receipt = dict(status='AUTHENTICATED_ROLE_READY', identity=identity,
                   archive_sha256=c.sha(path), cells=len(names),
                   ordered_ID_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest(),
                   original_reuse=original, source_only_scaler=True,
                   label_rows_interpreted=len(names), target_rows_interpreted=0 if role != 'test' else len(names),
                   physical_support_points=int(pack['physical_mask'].sum()),
                   diagnostic_pairs=int(pack['diagnostic_mask'].sum()))
    c.write(path.with_suffix('.json'), receipt)
    return receipt


def prepare_source_data():
    receipts = {}
    for fold in c.FOLDS:
        for role in ('train', 'val'):
            receipts[fold + '/' + role] = prepare_data(fold, role)
            print('SOURCE_ROLE_READY', fold, role, receipts[fold + '/' + role]['cells'], flush=True)
    c.write(c.REPORT / 'SOURCE_DATA_CERTIFICATION.json', dict(
        status='ALL_EIGHT_SOURCE_ROLE_PACKS_AUTHENTICATED', roles=receipts,
        target_label_rows_interpreted=0, original_SOH_labels_and_masks_reused=True,
        original_R_N_scalers_reused=True,
        skipped_NPZ_rows='compressed_seek_can_decompress_opaque_bytes;only_source_rows_interpreted',
        successful_optimizer_updates=0))
    return receipts


def load_data(fold, role):
    if role == 'test':
        c.verify_source_seal()
    receipt = prepare_data(fold, role)
    with np.load(_role_path(fold, role), allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in archive.files}
    assert len(pack['ids']) == receipt['cells']
    return pack


def predict(model, pack, device='cuda', microbatch=8):
    import torch
    from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
    model.eval()
    query_values, anchors = [], []
    with torch.no_grad():
        for start in range(0, len(pack['raw']), microbatch):
            output = model(**inputs(pack, slice(start, start + microbatch), device))
            query_values.append(output['queries'].float().cpu().numpy().astype(np.float64))
            anchors.append(output['anchor'].float().cpu().numpy().astype(np.float64))
    query, anchor = np.concatenate(query_values), np.concatenate(anchors)
    assert query.shape == (len(pack['raw']), 128) and np.isfinite(query).all()
    assert np.isfinite(anchor).all()
    return dict(queries=query, anchor=anchor, learned_anchor=anchor,
                prediction=dense_from_queries(query))
