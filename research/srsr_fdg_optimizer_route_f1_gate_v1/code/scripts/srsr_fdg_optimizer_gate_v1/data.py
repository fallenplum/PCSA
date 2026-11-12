"""Client-local input statistics and strictly source-held-out proxy contexts."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import numpy as np

from . import common as c
from scripts.signal_only_4lodo_epo.data import signal_statistics, scaler_from_statistics, standardize
from scripts.self_reference_selection.views import reference_scale, construct_views


FOLDS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
PROXY_HELDOUT = ('HUST', 'MICH', 'SNL', 'Stanford_2')
DOMAIN_COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
                     RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
LABEL_FIELDS = ('target_encoded', 'loss_mask', 'score_mask', 'anchor_label_encoded',
                'anchor_capacity_state', 'capacity_state')
OLD_STAGE = 'viq_only_10lodo_v1'
F0_STAGE = 'srsr_federated_domain_generalization_f0_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def old_root():
    return c.ROOT / '.cache' / OLD_STAGE


def directory(fold, context):
    require(fold in FOLDS and context in ('proxy', 'full'), 'REGISTERED_SOURCE_CONTEXT_REQUIRED')
    return c.PRIVATE / 'data' / fold / context


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(tuple(value.shape)).encode() + value.tobytes()).hexdigest()


def authenticate_original(path):
    lock_path = c.ROOT / 'report' / F0_STAGE / 'EXPERIMENT_LOCK.json'
    lock = c.read(lock_path)
    name = path.relative_to(c.ROOT).as_posix()
    require(name in lock['artifact_sha256'] and c.sha(path) == lock['artifact_sha256'][name],
            'ORIGINAL_F0_SOURCE_ARTIFACT_IDENTITY_CHANGED_' + path.name)


def original_role(fold, role):
    require(role in ('train', 'val', 'test'), 'ORIGINAL_ROLE_REQUIRED')
    if role == 'test':
        require(callable(getattr(c, 'verify_source_seal', None)), 'TARGET_REQUIRES_NEW_STAGE_SOURCE_SEAL_GATE')
        c.verify_source_seal()
    folder = old_root() / 'data/folds' / fold
    path, receipt_path = folder / (role + '.npz'), folder / (role + '.json')
    if role != 'test':
        authenticate_original(path)
        authenticate_original(receipt_path)
    receipt = c.read(receipt_path)
    require(c.sha(path) == receipt['archive']['sha256'], 'ORIGINAL_ROLE_ARCHIVE_CHANGED')
    if role == 'test':
        evidence = c.ROOT / 'results' / F0_STAGE / 'evaluations'
        prior = [c.read(item) for item in sorted(evidence.glob('*__' + fold + '__*.json'))]
        expected = {item['target_archive_sha256'] for item in prior if item.get('fold') == fold}
        require(len(expected) == 1 and receipt['archive']['sha256'] in expected,
                'ORIGINAL_TARGET_IDENTITY_DIFFERS_FROM_COMPLETED_F0')
    with np.load(path, allow_pickle=False) as archive:
        names = ('ids', 'domains', 'raw', 'reference', 'point_mask', 'query_records') + LABEL_FIELDS
        require(set(names) <= set(archive.files), 'ORIGINAL_CAPACITY_OR_INPUT_FIELD_MISSING')
        pack = {name: archive[name].copy() for name in names}
    require(np.array_equal(pack['query_records'], QUERY), 'ORIGINAL_QUERY_COORDINATES_CHANGED')
    require(pack['capacity_state'].shape == pack['target_encoded'].shape, 'ORIGINAL_AUXILIARY_SUPPORT_CHANGED')
    require(pack['point_mask'].dtype == np.bool_, 'EXPLICIT_POINT_MASK_REQUIRED')
    require(len(set(pack['ids'].astype(str))) == len(pack['ids']), 'DUPLICATE_ORIGINAL_ROLE_IDENTITIES')
    authenticate_original(folder / 'roles.json')
    require(np.array_equal(pack['ids'].astype(str), np.asarray(c.read(folder / 'roles.json')[role])),
            'ORDERED_ORIGINAL_ROLE_CHANGED')
    is_outer = pack['domains'].astype(str) == fold
    require(bool(is_outer.all()) if role == 'test' else not bool(is_outer.any()), 'ORIGINAL_LODO_ROLE_MISMATCH')
    return pack, c.sha(receipt_path)


def source_roles(fold):
    folder = old_root() / 'data/folds' / fold
    for filename in ('roles.json', 'scaler.json', 'reference_scaler.json'):
        authenticate_original(folder / filename)
    roles = c.read(folder / 'roles.json')
    train, train_sha = original_role(fold, 'train')
    val, val_sha = original_role(fold, 'val')
    for role, pack in (('train', train), ('val', val)):
        require(np.array_equal(pack['ids'].astype(str), np.asarray(roles[role])), 'ORDERED_ORIGINAL_ROLE_CHANGED')
    require(not set(roles['train']) & set(roles['val']), 'SOURCE_TRAIN_VALIDATION_OVERLAP')
    require(sum(map(len, roles.values())) == sum(DOMAIN_COUNTS.values()), 'FROZEN_COHORT_SIZE_CHANGED')
    counts = Counter(np.concatenate((train['domains'], val['domains'])).astype(str))
    require(counts == Counter({name: count for name, count in DOMAIN_COUNTS.items() if name != fold}),
            'FROZEN_SOURCE_DOMAIN_COUNTS_CHANGED')
    require(len(roles['test']) == DOMAIN_COUNTS[fold], 'FROZEN_OUTER_COUNT_CHANGED')
    return dict(train=train, val=val), dict(train=train_sha, val=val_sha,
        roles=c.sha(folder / 'roles.json'), old_raw_scaler=c.sha(folder / 'scaler.json'),
        old_reference_scaler=c.sha(folder / 'reference_scaler.json'))


def physical_cell(name, reference_rows):
    """Read one allowed client's physical input with its original cache hash."""
    token = hashlib.sha256(str(name).encode()).hexdigest()
    path = old_root() / 'data/physical_cells' / (token + '.npz')
    record = reference_rows[str(name)]['physical_cache']
    require(record['path'] == path.relative_to(old_root()).as_posix()
            and c.sha(path) == record['sha256'], 'AUTHENTICATED_PHYSICAL_PREFIX_CHANGED')
    with np.load(path, allow_pickle=False) as archive:
        physical, mask = archive['physical_viq'].copy(), archive['point_mask'].copy()
    require(physical.shape == (100, 2, 150, 3) and physical.dtype == np.float32
            and mask.shape == physical.shape[:-1] and mask.dtype == np.bool_, 'PHYSICAL_PREFIX_GEOMETRY_CHANGED')
    require(np.isfinite(physical[mask]).all(), 'NONFINITE_OBSERVED_PHYSICAL_INPUT')
    return physical, mask


def merge_statistics(rows):
    """Return sufficient statistics, keeping between-cell variance in FP64."""
    if not rows:
        return None
    count = np.zeros(3, np.int64)
    mean, M2 = np.zeros(3, np.float64), np.zeros(3, np.float64)
    minimum, maximum = np.full(3, np.inf), np.full(3, -np.inf)
    for row in rows:
        n = np.asarray(row['count'], np.int64)
        require(n.shape == (3,) and (n > 0).all(), 'LOCAL_STATISTICS_SUPPORT_REQUIRED')
        joined = count + n
        shift = np.asarray(row['mean'], np.float64) - mean
        M2 += np.asarray(row['M2'], np.float64) + shift * shift * count * n / joined
        mean += shift * n / joined
        count = joined
        minimum = np.minimum(minimum, row['minimum'])
        maximum = np.maximum(maximum, row['maximum'])
    require(np.isfinite(mean).all() and np.isfinite(M2).all() and (M2 >= 0).all(),
            'NONFINITE_CLIENT_SUFFICIENT_STATISTICS')
    return dict(count=count.tolist(), mean=mean.tolist(), M2=M2.tolist(),
                minimum=minimum.tolist(), maximum=maximum.tolist())


def client_statistics(client, names, reference_rows):
    """A simulated client reads only its supplied local training prefix IDs."""
    raw_rows, ref_rows, phase_counts = [], [], Counter()
    for name in names:
        physical, mask = physical_cell(name, reference_rows)
        raw_rows.append(signal_statistics(physical, mask))
        info = reference_scale(physical, mask)
        phase_counts[str(info['phase'])] += 1
        if info['valid']:
            quotient = np.where(mask[..., None], physical, 0.).astype(np.float64)
            quotient[..., 1:3] /= info['scale']
            ref_rows.append(signal_statistics(quotient, mask))
    return dict(client=client, train_batteries=len(names), reference_valid_batteries=len(ref_rows),
        fallback_batteries=len(names) - len(ref_rows), phase_counts=dict(phase_counts),
        raw=merge_statistics(raw_rows), normalized=merge_statistics(ref_rows))


def aggregate_client_statistics(summaries):
    """The server interface accepts summaries and has no raw-array argument."""
    ordered = sorted(summaries, key=lambda row: row['client'])
    require(ordered and len({row['client'] for row in ordered}) == len(ordered), 'UNIQUE_TRAINING_CLIENTS_REQUIRED')
    raw = scaler_from_statistics([row['raw'] for row in ordered])
    reference_rows = [row['normalized'] for row in ordered if row['normalized'] is not None]
    require(bool(reference_rows), 'NO_VALID_REFERENCE_IN_TRAINING_CLIENTS')
    reference = scaler_from_statistics(reference_rows)
    reference.update(view='physical_I_Q_divided_by_early_Q_span',
        voltage_channel='uses_original_R_directly;reference_V_statistics_unused',
        reference_valid_train_cells=sum(row['reference_valid_batteries'] for row in ordered),
        total_train_cells=sum(row['train_batteries'] for row in ordered),
        reference_records=[1, 20], quantile_method='linear_FP64', original_data_role='train')
    return raw, reference


def scaler_difference(current, original):
    result = {}
    for name in ('mean', 'scale'):
        old, new = np.asarray(original[name], np.float64), np.asarray(current[name], np.float64)
        result[name + '_maximum_absolute_difference'] = float(np.max(np.abs(new - old)))
        result[name + '_maximum_relative_difference'] = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), 1e-12)))
    return result


def write_role(fold, context, role, entries, originals, reference_rows, scalers):
    folder = directory(fold, context)
    names = [name for name, _, _ in entries]
    require(bool(names), 'NONEMPTY_SOURCE_ROLE_REQUIRED')
    raw = np.empty((len(names), 100, 2, 150, 3), np.float32)
    reference = np.empty_like(raw)
    point_mask = np.empty(raw.shape[:-1], bool)
    refs, differences = [], dict(raw_maximum_absolute=0., reference_maximum_absolute=0.,
                                raw_changed_elements=0, reference_changed_elements=0)
    old_folder = old_root() / 'data/folds' / fold
    old_raw, old_ref = c.read(old_folder / 'scaler.json'), c.read(old_folder / 'reference_scaler.json')
    for index, (name, old_role, old_index) in enumerate(entries):
        old_pack = originals[old_role]
        physical, mask = physical_cell(name, reference_rows)
        np.testing.assert_array_equal(mask, old_pack['point_mask'][old_index])
        old_R, old_N, _ = construct_views(physical, mask, old_raw, old_ref)
        np.testing.assert_array_equal(old_R, old_pack['raw'][old_index])
        np.testing.assert_array_equal(old_N, old_pack['reference'][old_index])
        R, N, info = construct_views(physical, mask, scalers[0], scalers[1])
        raw[index], reference[index], point_mask[index] = R, N, mask
        refs.append(info)
        for view, current, previous in (('raw', R, old_R), ('reference', N, old_N)):
            differences[view + '_maximum_absolute'] = max(differences[view + '_maximum_absolute'],
                float(np.max(np.abs(current.astype(np.float64) - previous))))
            differences[view + '_changed_elements'] += int(np.count_nonzero(current != previous))
    pack = dict(raw=raw, reference=reference, point_mask=point_mask, ids=np.asarray(names),
        domains=np.asarray([str(originals[r]['domains'][i]) for _, r, i in entries]),
        query_records=QUERY.copy(), scaler_sha256=np.asarray(c.sha(folder / 'scaler.json')),
        reference_scaler_sha256=np.asarray(c.sha(folder / 'reference_scaler.json')),
        reference_valid=np.asarray([row['valid'] for row in refs], bool),
        reference_scale=np.asarray([row['scale'] for row in refs], np.float64),
        reference_phase=np.asarray([row['phase'] for row in refs], np.int64))
    for field in LABEL_FIELDS:
        pack[field] = np.stack([originals[r][field][i] for _, r, i in entries])
    path = folder / (role + '.npz')
    c.save_arrays(path, **pack)
    counts = Counter(pack['domains'].astype(str))
    receipt = dict(status='SOURCE_CONTEXT_ROLE_READY' if role != 'test' else 'TARGET_CONTEXT_ROLE_READY',
        fold=fold, context=context, role=role, cells=len(names), domain_counts=dict(counts),
        archive_sha256=c.sha(path), scaler_sha256=c.sha(folder / 'scaler.json'),
        reference_scaler_sha256=c.sha(folder / 'reference_scaler.json'),
        reference_valid_cells=int(pack['reference_valid'].sum()),
        fallback_cells=int((~pack['reference_valid']).sum()), original_labels_and_masks_unchanged=True,
        original_R_N_physical_roundtrip_exact=True, differences_from_original_cached_views=differences,
        legal_query_labels=int(pack['loss_mask'][:, QUERY - 1].sum()),
        legal_dense_score_labels=int(pack['score_mask'].sum()),
        ordered_identity_sha256=array_sha(pack['ids']), model_input_fields=['raw', 'reference', 'point_mask'],
        capacity_states_are_supervision_only=True)
    c.write(folder / (role + '.json'), receipt)
    return receipt


def verify_context(fold, context):
    folder = directory(fold, context)
    receipt = c.read(folder / 'CONTEXT.json')
    require(receipt['status'] == 'SOURCE_CONTEXT_FROZEN' and receipt['fold'] == fold
            and receipt['context'] == context, 'COMPLETE_SOURCE_CONTEXT_REQUIRED')
    for relative, expected in receipt['files_sha256'].items():
        path = folder / relative
        require(path.is_relative_to(folder) and '..' not in Path(relative).parts and c.sha(path) == expected,
                'FROZEN_SOURCE_CONTEXT_CHANGED_' + relative)
    return receipt


def prepare_context(fold, context='proxy'):
    folder = directory(fold, context)
    if (folder / 'CONTEXT.json').exists():
        return verify_context(fold, context)
    originals, original_receipts = source_roles(fold)
    statistics_path = old_root() / 'data/REFERENCE_CELL_STATISTICS.json'
    statistics = c.read(statistics_path)
    reference_rows = statistics['cells']
    entries = []
    for role in ('train', 'val'):
        entries.extend((str(name), role, index) for index, name in enumerate(originals[role]['ids']))
    by_domain = {name: [] for name in sorted(set(originals['train']['domains'].astype(str)))}
    for name, role, index in entries:
        domain = str(originals[role]['domains'][index])
        if role == 'train' and (context == 'full' or domain not in PROXY_HELDOUT):
            by_domain[domain].append(name)
    by_domain = {name: names for name, names in by_domain.items() if names}
    require(len(by_domain) == (5 if context == 'proxy' else 9), 'REGISTERED_TRAINING_CLIENT_COUNT_REQUIRED')
    summaries = [client_statistics(name, names, reference_rows) for name, names in sorted(by_domain.items())]
    scalers = aggregate_client_statistics(summaries)
    folder.mkdir(parents=True, exist_ok=True)
    c.write(folder / 'scaler.json', scalers[0])
    c.write(folder / 'reference_scaler.json', scalers[1])
    c.write(folder / 'CLIENT_STATISTICS.json', dict(status='CLIENT_LOCAL_STATISTICS_AGGREGATED_FP64',
        clients=summaries, client_order=sorted(by_domain), server_receives_raw_arrays=False,
        statistics_input_fields=['physical_viq', 'point_mask'], statistic_range=[1, 100],
        reference_range=[1, 20], source_only=True))
    trains = set(name for names in by_domain.values() for name in names)
    roles = dict(train=[entry for entry in entries if entry[0] in trains])
    if context == 'proxy':
        roles['val'] = [entry for entry in entries if str(originals[entry[1]]['domains'][entry[2]]) in PROXY_HELDOUT]
        roles['seen_val'] = [entry for entry in entries if entry[1] == 'val'
                             and str(originals['val']['domains'][entry[2]]) not in PROXY_HELDOUT]
    else:
        roles['val'] = [entry for entry in entries if entry[1] == 'val']
    require(not {entry[0] for entry in roles['train']} & {entry[0] for entry in roles['val']},
            'SOURCE_PROXY_IDENTITY_OVERLAP')
    c.write(folder / 'ROLE_IDENTITIES.json', {name: [entry[0] for entry in rows] for name, rows in roles.items()})
    role_receipts = {name: write_role(fold, context, name, rows, originals, reference_rows, scalers)
                     for name, rows in roles.items()}
    old_folder = old_root() / 'data/folds' / fold
    source_files = ['scaler.json', 'reference_scaler.json', 'CLIENT_STATISTICS.json', 'ROLE_IDENTITIES.json']
    source_files.extend(name + suffix for name in roles for suffix in ('.npz', '.json'))
    receipt = dict(status='SOURCE_CONTEXT_FROZEN', fold=fold, context=context,
        clients=sorted(by_domain), train_counts={name: len(names) for name, names in by_domain.items()},
        client_weights={name: len(names) / len(trains) for name, names in by_domain.items()},
        heldout_source_domains=list(PROXY_HELDOUT) if context == 'proxy' else [],
        validation_semantics='four_completely_held_out_source_domains' if context == 'proxy' else 'seen_source_battery_validation',
        role_receipts=role_receipts, old_source_receipt_sha256=original_receipts,
        original_input_statistics_sha256=c.sha(statistics_path), source_only=True,
        scaler_comparison_to_old=dict(raw_view=scaler_difference(scalers[0], c.read(old_folder / 'scaler.json')),
            normalized_view=scaler_difference(scalers[1], c.read(old_folder / 'reference_scaler.json'))),
        aggregation='FP64_client_sufficient_statistics_then_sorted_client_parallel_Welford',
        client_statistics_json_bytes=(folder / 'CLIENT_STATISTICS.json').stat().st_size,
        files_sha256={name: c.sha(folder / name) for name in sorted(source_files)})
    c.write(folder / 'CONTEXT.json', receipt)
    public = {key: value for key, value in receipt.items() if key != 'files_sha256'}
    c.write(c.PUBLIC / 'data' / (fold + '__' + context + '.json'), public)
    return receipt


def prepare_source_all():
    rows = [prepare_context(fold, context) for fold in FOLDS for context in ('proxy', 'full')]
    result = dict(status='ALL_SIX_SOURCE_CONTEXTS_FROZEN', contexts=len(rows),
                  target_packs_created=0, target_label_archives_read=0,
                  provided_records_not_certified_physical_cycles=True,
                  upstream_static_capacity_phase_mask_disclosure_retained=True,
                  context_sha256={fold + '/' + context: c.sha(directory(fold, context) / 'CONTEXT.json')
                                  for fold in FOLDS for context in ('proxy', 'full')})
    c.write(c.PUBLIC / 'SOURCE_DATA_READY.json', result)
    return result


def load_context(fold, context, role):
    if role == 'unseen':
        require(context == 'proxy', 'UNSEEN_SOURCE_ROLE_ONLY_EXISTS_IN_PROXY')
        role = 'val'
    require(role in ('train', 'val', 'seen_val', 'test'), 'CONTEXT_ROLE_REQUIRED')
    folder = directory(fold, context)
    verify_context(fold, context)
    if role == 'test':
        require(context == 'full' and callable(getattr(c, 'verify_source_seal', None)),
                'TARGET_REQUIRES_FULL_CONTEXT_AND_SOURCE_SEAL')
        c.verify_source_seal()
        if not (folder / 'test.json').exists():
            old, _ = original_role(fold, 'test')
            statistics = c.read(old_root() / 'data/REFERENCE_CELL_STATISTICS.json')
            entries = [(str(name), 'test', index) for index, name in enumerate(old['ids'])]
            write_role(fold, context, 'test', entries, dict(test=old), statistics['cells'],
                       (c.read(folder / 'scaler.json'), c.read(folder / 'reference_scaler.json')))
    receipt = c.read(folder / (role + '.json'))
    path = folder / (role + '.npz')
    require(c.sha(path) == receipt['archive_sha256'], 'SOURCE_CONTEXT_ARCHIVE_CHANGED')
    require(receipt['scaler_sha256'] == c.sha(folder / 'scaler.json')
            and receipt['reference_scaler_sha256'] == c.sha(folder / 'reference_scaler.json'),
            'CONTEXT_SCALER_BINDING_CHANGED')
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name].copy() for name in archive.files}
    result['archive_sha256'] = receipt['archive_sha256']
    result['context_receipt_sha256'] = c.sha(folder / 'CONTEXT.json')
    return result


if __name__ == '__main__':
    prepare_source_all()
