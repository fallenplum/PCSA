"""Authenticate fixed prior artifacts and freeze the finite coordinate study."""
from copy import deepcopy
from pathlib import Path
import argparse
import ast
import hashlib
import platform
import numpy as np
from . import common as c

BASE = '2c04247db309dbdf5492b93a47fae98d8fdf2b69'
DYNAMIC_CONFIGURATION_FILES = ('configs/baselines.json',
    'configs/MAMBA_FLOW_FAIR_CONFIRMATION_V1.json',
    'configs/SIGNAL_ONLY_4LODO_EPO_V1.json', 'configs/CAUSAL_DELTA_BRIDGE_20261028.json')


def _array_sha(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def _data_authentication():
    source_private = c.loss_root() / '.cache/multiprefix_loss_attribution_v1'
    source_public = c.loss_root() / 'results/multiprefix_loss_attribution_v1'
    original = c.legacy_root() / '.cache/state_dynamics_shared_flow_v1'
    auth = deepcopy(c.read(source_public / 'INPUT_REUSE_AUTHENTICATION.json'))
    assert c.sha(original / 'DATA_AUTHENTICATION.json') == auth['legacy_data_authentication_sha256']
    prior_bindings = c.read(source_private / 'DATA_BINDINGS.json')
    cached = {}
    index = original / 'LOCAL_DELIVERY_INDEX.json'
    summary = c.legacy_root() / 'results/state_dynamics_shared_flow_v1/LOCAL_DELIVERY_SUMMARY.json'
    if index.exists() and summary.exists():
        assert c.sha(index) == c.read(summary)['private_index_sha256']
        cached = {str(Path(row['path']).resolve()): row for row in c.read(index)['artifacts']
                  if row['kind'] == 'immutable_processed_data'}
    bindings, reused = {}, 0
    for name, record in sorted(auth['archives'].items()):
        direct = original / 'data' / (name + '.npz')
        path = (direct if direct.exists() else Path(prior_bindings[name])).resolve()
        assert path.is_file() and path.stat().st_size == record['bytes']
        if str(path) in cached:
            assert cached[str(path)]['sha256'] == record['sha256']
            reused += 1
        else:
            assert c.sha(path) == record['sha256']
        bindings[name] = str(path)
    assert len(bindings) == 12
    for fold in c.FOLDS:
        for filename, field in (('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')):
            assert c.sha(original / 'data' / fold / filename) == auth['folds'][fold][field]
        assert c.read(original / 'data' / fold / 'scaler.json')['fit_role'] == 'source_train_only'
    c.write(c.PRIVATE / 'DATA_BINDINGS.json', bindings)
    auth.update(status='EXISTING_FROZEN_ARCHIVES_AUTHENTICATED',
        original_cache_prior_index_hashes_reused=reused, original_cache_hashes_freshly_verified=12-reused,
        cached_hash_scope='authenticated_prior_index_plus_same_original_path_and_size',
        new_labels=0, new_scalers=0, new_splits=0,
        target_support_metadata_decoded_in_preparation=True,
        target_SOH_labels_decoded=False, target_RAW_values_decoded=False,
        preparation_target_read_scope='only_provided_ID_and_original_capacity_support_metadata;previously_exposed_target_masks;no_SOH_or_RAW_values')
    auth.pop('target_arrays_decoded', None)
    return auth


def _capacity_support(auth):
    path = c.PRIVATE / 'CAPACITY_SUPPORT_BINDINGS.json'
    records_path = c.PRIVATE / 'CAPACITY_SUPPORT_PROVENANCE.json'
    expected = {fold + '/' + role for fold in c.FOLDS for role in ('val', 'test')}
    # On the server these eight tiny, authenticated support-only files are
    # uploaded from preparation; original EPO arrays need not be transferred.
    if path.exists() and records_path.exists():
        bindings, provenance = c.read(path), c.read(records_path)
        assert set(bindings) == set(provenance['records']) == expected
        for name, record in provenance['records'].items():
            fold = name.split('/')[0]
            assert record['source_capacity_states_sha256'] == auth['folds'][fold]['capacity_states_sha256']
            canonical = c.PRIVATE / 'capacity_support' / (name + '.npz')
            actual = canonical if canonical.is_file() else Path(bindings[name])
            assert c.sha(actual) == record['sha256']
            bindings[name] = str(actual.resolve())
        c.write(path, bindings)
        auth['capacity_support'] = provenance['records']
        return
    epo = c.legacy_root().parent / '_signal_only_4lodo_epo_worktree'
    manifest_path = epo / '.cache/signal_only_4lodo_epo_v1/DATA_MANIFEST.json'
    from scripts.mamba_flow_fair_confirmation.data import EPO_MANIFEST_SHA
    assert c.sha(manifest_path) == EPO_MANIFEST_SHA
    manifest = c.read(manifest_path)
    data = c.read(c.PRIVATE / 'DATA_BINDINGS.json')
    bindings, records = {}, {}
    for fold in c.FOLDS:
        source = manifest['folds'][fold]['capacity_states']
        assert source['sha256'] == auth['folds'][fold]['capacity_states_sha256']
        source_path = (epo / '.cache/signal_only_4lodo_epo_v1' / source['path']).resolve()
        assert source_path.is_relative_to((epo / '.cache/signal_only_4lodo_epo_v1').resolve())
        assert c.sha(source_path) == source['sha256']
        with np.load(source_path, allow_pickle=False) as values:
            names = values['names'].astype(str)
            states = values['capacity_state'][:, :100].copy()
        table = {name: number for number, name in enumerate(names)}
        assert len(table) == len(names)
        for role in ('val', 'test'):
            name = fold + '/' + role
            # Decode only IDs, never RAW, targets or SOH, from each fixed pack.
            with np.load(data[name], allow_pickle=False) as values:
                ids = values['ids'].copy()
            indices = np.asarray([table[str(value)] for value in ids], dtype=np.int64)
            projected = states[indices]
            target = c.PRIVATE / 'capacity_support' / fold / (role + '.npz')
            c.save_npz(target, capacity_state=projected, ids=ids)
            bindings[name] = str(target.resolve())
            records[name] = dict(sha256=c.sha(target), shape=list(projected.shape),
                source_capacity_states_sha256=source['sha256'], source_manifest_sha256=EPO_MANIFEST_SHA,
                row_mapping_sha256=_array_sha(indices), provided_ID_order_sha256=_array_sha(ids),
                original_provided_record_support=True, prefix_columns=100,
                derived_by='row_selection_and_first100_columns_only;no_new_labels_or_cleaning')
    c.write(path, bindings)
    c.write(records_path, dict(records=records, target_SOH_labels_decoded=False,
        whole_fold_support_metadata_contains_previously_exposed_target_masks=True,
        original_support_projection_not_recomputed=True))
    auth['capacity_support'] = records


def _reuse_authentication():
    bindings, auth = {}, {}
    previous_lock = c.read(c.previous_root() / 'report/multiprefix_signal_confirmation_v1/EXPERIMENT_LOCK.json')
    for unit in c.units():
        if unit['action'] != 'reuse':
            continue
        observer = unit['arm'] == 'O-BOTH'
        prior_root = c.loss_root() if observer else c.previous_root()
        stage = 'multiprefix_loss_attribution_v1' if observer else 'multiprefix_signal_confirmation_v1'
        private, public = prior_root / '.cache' / stage, prior_root / 'results' / stage
        old_arm = 'O-BOTH' if observer else 'P-MULTI'
        old_name = f"{unit['fold']}_{old_arm}_seed{unit['seed']}"
        evaluation_path = public / 'evaluation_receipts' / (old_name + '.json')
        evaluation = c.read(evaluation_path)
        old = evaluation['unit']
        assert evaluation['status'] == 'COMPLETE' and (old['fold'], old['arm'], old['seed']) == (unit['fold'], old_arm, unit['seed'])
        assert evaluation['source_selection_seal_sha256'] == c.sha(public / 'SOURCE_SELECTIONS_SEALED.json')
        if observer:
            previous = c.read(private / 'REUSE_BINDINGS.json')[old_name]
            prior_auth = c.read(public / 'REUSE_AUTHENTICATION.json')[old_name]
            fit_root, fit_path = Path(previous['fit_root']), Path(previous['fit_receipt_path'])
            assert c.sha(fit_path) == prior_auth['old_fit_receipt_sha256']
        else:
            fit_root = private / 'fits' / old_name
            fit_path = public / 'fits' / (old_name + '.json')
            seal = c.read(public / 'SOURCE_SELECTIONS_SEALED.json')
            assert c.sha(fit_path) == seal['new_fit_receipt_sha256'][old_name]
        fit = c.read(fit_path)
        weight_sha = evaluation['selected_checkpoint_sha256']
        assert weight_sha == fit['selected_checkpoint_sha256']
        selected = fit_root / 'selected.pt'
        available = selected.is_file()
        if available:
            assert c.sha(selected) == weight_sha
        archives = {}
        for role in ('source', 'target'):
            archive = private / 'evaluations' / old_name / (role + '.npz')
            assert c.sha(archive) == evaluation['outputs'][role]['archive_sha256']
            archives[role] = str(archive.resolve())
        initial = fit['build']['initial_state_sha256']
        key = c.builder_arm(unit) + '/' + str(unit['seed'])
        assert initial == previous_lock['initializations'][key]['initial_state_sha256']
        bindings[unit['name']] = dict(selected_path=str(selected.resolve()) if available else None,
            source_archive=archives['source'], target_archive=archives['target'],
            fit_root=str(fit_root.resolve()), evaluation_receipt_path=str(evaluation_path.resolve()),
            fit_receipt_path=str(fit_path.resolve()))
        auth[unit['name']] = dict(old_unit=old, selected_checkpoint_sha256=weight_sha,
            selected_available=available, source_diagnostic_available=available,
            source_archive_sha256=evaluation['outputs']['source']['archive_sha256'],
            target_archive_sha256=evaluation['outputs']['target']['archive_sha256'],
            old_evaluation_receipt_sha256=c.sha(evaluation_path), old_fit_receipt_sha256=c.sha(fit_path),
            initial_state_sha256=initial, source_scores=evaluation['outputs']['source']['scoring'],
            missing_selected_policy='diagnostic_NA;no_retraining', new_optimizer_updates=0)
    assert len(auth) == len(bindings) == 16
    c.write(c.PRIVATE / 'REUSE_BINDINGS.json', bindings)
    c.write(c.PUBLIC / 'REUSE_AUTHENTICATION.json', auth)
    return previous_lock


def _initializations(previous_lock):
    import torch
    torch.set_num_threads(2)
    p0 = c.read(c.previous_root() / 'results/multiprefix_signal_confirmation_v1/P0_ACCEPTANCE.json')
    previous_torch = p0.get('environment', {}).get('torch', p0.get('torch'))
    matched = str(torch.__version__) == previous_torch
    result = dict(status='AWAITING_MATCHED_SERVER_INITIALIZER_VALIDATION', initializations={},
        environment=dict(torch=str(torch.__version__), previous_torch=previous_torch, matched=matched),
        model_forward_calls=0, new_optimizer_updates=0)
    if matched:
        from scripts.multiprefix_signal_confirmation.model import build
    for builder in ('O-MULTI', 'P-MULTI'):
        for seed in (3407, 2024):
            key = builder + '/' + str(seed)
            expected = previous_lock['initializations'][key]
            if matched:
                network, actual = build(builder, seed)
                assert actual['initial_state_sha256'] == expected['initial_state_sha256']
                assert actual['parameters'] == expected['parameters']
                del network
            result['initializations'][key] = dict(initial_state_sha256=expected['initial_state_sha256'],
                parameters=expected['parameters'], active_parameters=expected['active_parameters'],
                new_trainable_parameters=0, exact_previous_initialization_match=matched,
                new_arm_names_affect_constructor_seed=False)
    if matched:
        result['status'] = 'PASS_MATCHED_SERVER_INITIALIZATIONS'
        result['untrained_constructor_calls'] = 4
    c.write(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json', result)
    return result


def run(freeze=False):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return c.verify_lock()
    data = _data_authentication()
    _capacity_support(data)
    c.write(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json', data)
    previous = _reuse_authentication()
    result = _initializations(previous)
    print('ANCHOR_COORDINATE_PREPARED 16_REUSE 8_SUPPORT', result['status'], flush=True)
    return freeze_lock() if freeze else result


def _scientific_code_paths():
    # Use the already reviewed bounded static import scanner, with this stage
    # supplied explicitly through its module binding in a private local scope.
    from scripts.multiprefix_loss_attribution import prepare as prior
    import inspect
    source = inspect.getsource(prior._scientific_code_paths).replace('multiprefix_loss_attribution', 'anchor_change_coordinates')
    namespace = dict(c=c, ast=ast, DYNAMIC_CONFIGURATION_FILES=DYNAMIC_CONFIGURATION_FILES)
    exec(compile(source, '<bounded_static_dependency_scan>', 'exec'), namespace)
    return namespace['_scientific_code_paths']()


def freeze_lock(acceptance_path=None):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return c.verify_lock()
    from .train import configuration
    import torch
    initial = c.read(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json')
    assert initial['status'] == 'PASS_MATCHED_SERVER_INITIALIZATIONS'
    acceptance = Path(acceptance_path) if acceptance_path else c.PUBLIC / 'P0_ACCEPTANCE.json'
    assert c.read(acceptance)['status'] == 'PASS' and acceptance.resolve().is_relative_to(c.ROOT.resolve())
    from scripts.causal_delta_bridge.common import public_guard
    public_guard(c.read(acceptance))
    assert not list((c.PUBLIC / 'fits').glob('*.json')), 'NEW_TRAINING_BEFORE_FREEZE'
    paths = _scientific_code_paths()
    old = c.read(c.previous_root() / 'report/multiprefix_signal_confirmation_v1/EXPERIMENT_LOCK.json')
    for relative in set(paths) & set(old['code_sha256']):
        assert c.sha(c.ROOT / relative) == old['code_sha256'][relative], relative
    units = c.units()
    new = [unit for unit in units if unit['action'] == 'new_train']
    spec = c.read(c.REPORT / 'SUPPLIED_SPEC.json')
    assert [unit['name'] for unit in new] == [row['name'] for row in spec['new_fits']]
    lock = dict(status='FROZEN_BEFORE_NEW_REAL_UPDATES', base_commit=BASE,
        code_sha256={relative: c.sha(c.ROOT / relative) for relative in sorted(paths)},
        specification_sha256=c.sha(c.REPORT / 'SUPPLIED_SPEC.json'), task_sha256=c.sha(c.REPORT / 'TASK_SPEC.md'),
        input_authentication_sha256=c.sha(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC / 'REUSE_AUTHENTICATION.json'),
        initialization_authentication_sha256=c.sha(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json'),
        P0_sha256=c.sha(acceptance), P0_path=acceptance.relative_to(c.ROOT).as_posix(),
        initializations=initial['initializations'], units=units, new_units=new,
        configurations={arm: configuration(arm) for arm in ('O-COORD', 'P-COORD')},
        new_fits=16, reused_units=16, logical_units=32, max_new_successful_updates=64000,
        all_new_units_mandatory=True, source_performance_gate=False,
        all_new_source_selection_sealed_before_new_target_scoring=True,
        statistics=dict(bootstrap_seed=old['statistics']['bootstrap_seed'], replicates=10000,
            primary_comparison_coverage=.975, exploratory_coverage=.95),
        auxiliary=spec['auxiliary'], original_data_and_support_contract_unchanged=True,
        support_metadata_previously_exposed_target_masks=True, target_SOH_labels_decoded_in_preparation=False,
        old_mutable_shared_reports_bound=False, new_real_data_debug_updates=0,
        environment=dict(python=platform.python_version(), torch=str(torch.__version__)))
    c.write(c.PUBLIC / 'RUN_REGISTRY.json', [dict(unit, status='PLANNED_MANDATORY'
        if unit['action'] == 'new_train' else 'EXACT_ARCHIVE_REUSE') for unit in units])
    lock['registry_sha256'] = c.sha(c.PUBLIC / 'RUN_REGISTRY.json')
    c.write(c.REPORT / 'EXPERIMENT_LOCK.json', lock)
    print('ANCHOR_COORDINATE_EXECUTION_FROZEN', c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), flush=True)
    return lock


def freeze(acceptance_path=None): return freeze_lock(acceptance_path)
def verify(): return c.verify_lock()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    run(freeze=parser.parse_args().freeze)
