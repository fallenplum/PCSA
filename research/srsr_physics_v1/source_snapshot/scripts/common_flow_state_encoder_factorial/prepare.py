"""Authenticate eight archived controls and freeze the bounded factorial."""
from copy import deepcopy
from pathlib import Path
import argparse
import ast
import hashlib
import inspect
import platform
import numpy as np
from . import common as c

BASE = 'c0ea08b098fbcea6eff38961c591f2ca3a9c0415'
ARMS = ('OM16', 'PM16', 'OA16', 'PA16')
NEW_ARMS = ('PM16', 'OA16', 'PA16')
DYNAMIC_CONFIGURATION_FILES = ('configs/baselines.json',
    'configs/MAMBA_FLOW_FAIR_CONFIRMATION_V1.json',
    'configs/SIGNAL_ONLY_4LODO_EPO_V1.json', 'configs/CAUSAL_DELTA_BRIDGE_20261028.json')


def _data_authentication():
    public = c.anchor_root() / 'results/anchor_change_coordinates_v1'
    private = c.anchor_root() / '.cache/anchor_change_coordinates_v1'
    original = c.legacy_root() / '.cache/state_dynamics_shared_flow_v1'
    auth = deepcopy(c.read(public / 'INPUT_REUSE_AUTHENTICATION.json'))
    assert c.sha(original / 'DATA_AUTHENTICATION.json') == auth['legacy_data_authentication_sha256']
    prior_bindings = c.read(private / 'DATA_BINDINGS.json')
    cached = {}
    index = original / 'LOCAL_DELIVERY_INDEX.json'
    summary = c.legacy_root() / 'results/state_dynamics_shared_flow_v1/LOCAL_DELIVERY_SUMMARY.json'
    if index.exists() and summary.exists():
        assert c.sha(index) == c.read(summary)['private_index_sha256']
        cached = {str(Path(row['path']).resolve()): row for row in c.read(index)['artifacts']
                  if row['kind'] == 'immutable_processed_data'}
    expected = {fold + '/' + role for fold in c.FOLDS for role in ('train', 'val', 'test')}
    assert set(prior_bindings) == set(auth['archives']) == expected
    bindings, prior_hashes = {}, 0
    for name in sorted(expected):
        direct = original / 'data' / (name + '.npz')
        path = (direct if direct.exists() else Path(prior_bindings[name])).resolve()
        record = auth['archives'][name]
        assert path.is_file() and path.stat().st_size == record['bytes']
        if str(path) in cached:
            assert cached[str(path)]['sha256'] == record['sha256']
            prior_hashes += 1
        else:
            assert c.sha(path) == record['sha256']
        bindings[name] = str(path)
    for fold in c.FOLDS:
        for filename, key in (('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')):
            assert c.sha(original / 'data' / fold / filename) == auth['folds'][fold][key]
        assert c.read(original / 'data' / fold / 'scaler.json')['fit_role'] == 'source_train_only'
    c.write(c.PRIVATE / 'DATA_BINDINGS.json', bindings)
    for key in ('capacity_support', 'target_arrays_decoded',
                'target_support_metadata_decoded_in_preparation', 'preparation_target_read_scope'):
        auth.pop(key, None)
    auth.update(status='EXISTING_FROZEN_ARCHIVES_AUTHENTICATED',
        original_cache_prior_index_hashes_reused=prior_hashes,
        original_cache_hashes_freshly_verified=12-prior_hashes,
        cached_hash_scope='authenticated_prior_index_plus_same_original_path_and_size',
        new_labels=0, new_scalers=0, new_splits=0, NPZ_members_decoded_in_preparation=0,
        target_SOH_labels_decoded=False, target_RAW_values_decoded=False,
        inherited_target_support_metadata_previously_exposed=True,
        preparation_read_scope='file_hashes_and_prior_authenticated_metadata_only')
    c.write(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json', auth)


def _reuse_authentication():
    private = c.anchor_root() / '.cache/anchor_change_coordinates_v1'
    public = c.anchor_root() / 'results/anchor_change_coordinates_v1'
    previous = c.read(private / 'REUSE_BINDINGS.json')
    previous_auth = c.read(public / 'REUSE_AUTHENTICATION.json')
    bindings, authenticated, initial = {}, {}, {}
    for unit in c.units():
        if unit['action'] != 'reuse':
            continue
        name = f"{unit['fold']}_O-BOTH_seed{unit['seed']}"
        source = previous[name]
        old_auth = previous_auth[name]
        fit_path = Path(source['fit_receipt_path'])
        assert c.sha(fit_path) == old_auth['old_fit_receipt_sha256']
        fit = c.read(fit_path)
        evaluation_path = public / 'evaluation_receipts' / (name + '.json')
        evaluation = c.read(evaluation_path)
        assert evaluation['status'] == 'COMPLETE' and evaluation['unit']['arm'] == 'O-BOTH'
        assert (evaluation['unit']['fold'], evaluation['unit']['seed']) == (unit['fold'], unit['seed'])
        assert evaluation['source_selection_seal_sha256'] == c.sha(public / 'SOURCE_SELECTIONS_SEALED.json')
        weight_sha = evaluation['selected_checkpoint_sha256']
        assert weight_sha == fit['selected_checkpoint_sha256'] == old_auth['selected_checkpoint_sha256']
        selected = Path(source['selected_path']) if source.get('selected_path') else Path(source['fit_root']) / 'selected.pt'
        available = selected.is_file()
        if available:
            assert c.sha(selected) == weight_sha
        archives = {}
        for role in ('source', 'target'):
            path = private / 'evaluations' / name / (role + '.npz')
            digest = evaluation['outputs'][role]['archive_sha256']
            assert c.sha(path) == digest == old_auth[role + '_archive_sha256']
            archives[role] = str(path.resolve())
        state_hash = fit['build']['initial_state_sha256']
        assert state_hash == old_auth['initial_state_sha256']
        initial.setdefault(str(unit['seed']), set()).add(state_hash)
        bindings[unit['name']] = dict(selected_path=str(selected.resolve()) if available else None,
            source_archive=archives['source'], target_archive=archives['target'],
            fit_root=str(Path(source['fit_root']).resolve()), fit_receipt_path=str(fit_path.resolve()),
            evaluation_receipt_path=str(evaluation_path.resolve()))
        authenticated[unit['name']] = dict(old_unit=evaluation['unit'],
            selected_checkpoint_sha256=weight_sha, selected_available=available,
            source_archive_sha256=evaluation['outputs']['source']['archive_sha256'],
            target_archive_sha256=evaluation['outputs']['target']['archive_sha256'],
            old_evaluation_receipt_sha256=c.sha(evaluation_path), old_fit_receipt_sha256=c.sha(fit_path),
            initial_state_sha256=state_hash, source_scores=evaluation['outputs']['source']['scoring'],
            missing_selected_policy='reuse_authenticated_archives;optional_model_checks_NA;no_retraining',
            new_optimizer_updates=0, target_scores_copied=False)
    assert len(bindings) == len(authenticated) == 8 and set(initial) == {'3407', '2024'}
    assert all(len(values) == 1 for values in initial.values())
    c.write(c.PRIVATE / 'REUSE_BINDINGS.json', bindings)
    c.write(c.PUBLIC / 'REUSE_AUTHENTICATION.json', authenticated)
    return {seed: next(iter(values)) for seed, values in initial.items()}


def _state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _initializations(expected):
    import torch
    from .model import build
    from scripts.causal_delta_bridge.common import public_guard
    torch.set_num_threads(2)
    canonical = _canonical_identity(expected)
    result = dict(status='AWAITING_MATCHED_RUNTIME_INITIALIZATIONS', initializations={},
        expected_OM_initial_state_sha256=expected,
        environment=dict(python=platform.python_version(), torch=str(torch.__version__)),
        model_forward_calls=0, optimizer_updates=0,
        source='authenticated_untrained_canonical_restore;pooled_projection_uses_fixed_local_initialization_key',
        canonical_initializers=canonical,
        raw_constructor_difference_evidence_preserved=True)
    # Known Torch2.4 constructors have different original-state hashes. Preserve
    # the expected identity and let the designated runtime perform the audit.
    if not str(torch.__version__).startswith('2.9.1'):
        c.write(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json', result)
        return result
    common_hashes = {}
    for arm in ARMS:
        for seed in (3407, 2024):
            network, meta = build(arm, seed, require_canonical=True)
            public_guard(meta)
            assert meta['canonical_initializer_restored'] is True
            assert meta['initialization_mode'] == 'authenticated_untrained_initializer_restore'
            assert meta['canonical_manifest_sha256'] == canonical['manifest_sha256']
            artifact = canonical['entries'][arm[1] + '/' + str(seed)]
            assert meta['canonical_archive_sha256'] == artifact['archive_sha256']
            assert meta['canonical_archive_filename'] == artifact['file']
            if arm.startswith('O'):
                assert meta['initial_state_sha256'] == artifact['parameter_hash']
            assert meta['parameters'] == meta['active_parameters']
            assert meta['state_estimator_parameters'] == (5824 if arm.startswith('O') else 5816)
            state = network.state_dict()
            assert _state_hash(state) == meta['initial_state_sha256']
            schema = [(name, str(value.dtype), list(value.shape)) for name, value in state.items()]
            shared = {name: value for name, value in state.items()
                if not name.startswith(('generator_h.', 'measurement.', 'gain.', 'state_projection.'))}
            shared_hash = _state_hash(shared)
            pair = arm[1] + '/' + str(seed)
            if pair in common_hashes:
                assert common_hashes[pair] == shared_hash, 'PUBLIC_MODULE_INITIALIZATIONS_DIFFER'
            common_hashes[pair] = shared_hash
            result['initializations'][arm + '/' + str(seed)] = dict(meta,
                parameter_buffer_schema_sha256=hashlib.sha256(
                    __import__('json').dumps(schema, separators=(',', ':')).encode()).hexdigest(),
                common_state_dictionary_sha256=shared_hash,
                original_OM_initialization_match=(meta['initial_state_sha256'] == expected[str(seed)])
                    if arm == 'OM16' else None)
            del network, state, shared
    matched = all(result['initializations']['OM16/' + seed]['original_OM_initialization_match']
                  for seed in ('3407', '2024'))
    result['status'] = 'PASS_MATCHED_INITIALIZATIONS' if matched else 'FAIL_ORIGINAL_OM_INITIALIZATION_MISMATCH'
    result['untrained_constructor_calls'] = 8
    c.write(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json', result)
    return result


def _canonical_identity(expected):
    path = c.PRIVATE / 'initializations/manifest.json'
    manifest = c.read(path)
    assert manifest['format'] == 'pcsa_common_flow_untrained_initializers_v1'
    assert manifest['status'] == 'AUTHENTICATED_UNTRAINED_CPU_INITIALIZERS'
    assert manifest['model_forwards'] == manifest['optimizer_updates'] == 0
    assert manifest['selected_parameters_used'] is False
    assert set(manifest['entries']) == {backbone + '/' + str(seed)
        for backbone in ('M', 'A') for seed in (3407, 2024)}
    for key, record in manifest['entries'].items():
        relative = Path(record['file'])
        assert not relative.is_absolute() and '..' not in relative.parts and len(relative.parts) == 1
        archive = c.PRIVATE / 'initializations' / relative
        assert c.sha(archive) == record['archive_sha256']
        if key.startswith('M/'):
            assert record['parameter_hash'] == expected[key.split('/')[1]]
    auth_path = c.PUBLIC / 'CANONICAL_INITIALIZER_AUTHENTICATION.json'
    provenance_path = c.PUBLIC / 'CANONICAL_INITIALIZER_PROVENANCE.json'
    auth, provenance = c.read(auth_path), c.read(provenance_path)
    assert auth['manifest_sha256'] == c.sha(path) and auth['entries'] == manifest['entries']
    assert auth['original_M_initializations_match_historical'] is True
    assert auth['selected_parameters_used'] is provenance['selected_parameters_used'] is False
    assert auth['model_forwards'] == auth['optimizer_updates'] == auth['server_GPU_training_runs'] == 0
    assert provenance['model_forwards'] == provenance['optimizer_updates'] == provenance['server_GPU_training_runs'] == 0
    return dict(manifest_sha256=c.sha(path), entries=manifest['entries'],
        authentication_sha256=c.sha(auth_path), provenance_sha256=c.sha(provenance_path),
        local_constructor_difference_sha256=c.sha(c.REPORT / 'LOCAL_CONSTRUCTOR_INITIALIZATION_DIFFERENCE.json'),
        initializer_platform_differences_sha256=c.sha(c.REPORT / 'INITIALIZER_PLATFORM_DIFFERENCES.json'))


def run(freeze=False):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return c.verify_lock()
    _data_authentication()
    expected = _reuse_authentication()
    result = _initializations(expected)
    print('COMMON_FLOW_FACTORIAL_PREPARED 8_REUSE', result['status'], flush=True)
    return freeze_lock() if freeze else result


def _scientific_code_paths():
    from scripts.multiprefix_loss_attribution import prepare as prior
    source = inspect.getsource(prior._scientific_code_paths).replace(
        'multiprefix_loss_attribution', 'common_flow_state_encoder_factorial')
    namespace = dict(c=c, ast=ast, DYNAMIC_CONFIGURATION_FILES=DYNAMIC_CONFIGURATION_FILES)
    exec(compile(source, '<bounded_import_dependency_scan>', 'exec'), namespace)
    paths = namespace['_scientific_code_paths']()
    paths.update(path.relative_to(c.ROOT).as_posix() for path in c.CONFIG.glob('*.json'))
    return paths


def freeze_lock(acceptance_path=None, resource_policy=None):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return c.verify_lock()
    import torch
    from .train import configuration
    from scripts.causal_delta_bridge.common import public_guard
    initial = c.read(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json')
    assert initial['status'] == 'PASS_MATCHED_INITIALIZATIONS'
    acceptance = Path(acceptance_path) if acceptance_path else c.PUBLIC / 'P0_ACCEPTANCE.json'
    p0 = c.read(acceptance)
    assert p0['status'] == 'PASS' and acceptance.resolve().is_relative_to(c.ROOT.resolve())
    public_guard(p0)
    resources = resource_policy if resource_policy is not None else p0.get('resource_policy')
    assert isinstance(resources, dict) and resources, 'REGISTERED_RESOURCE_POLICY_REQUIRED'
    public_guard(resources)
    assert not list((c.PUBLIC / 'fits').glob('*.json')), 'REAL_TRAINING_BEFORE_FREEZE'
    units = c.units()
    new = [unit for unit in units if unit['action'] == 'new_train']
    assert len(new) == 24 and all(sum(unit['arm'] == arm for unit in new) == 8 for arm in NEW_ARMS)
    paths = _scientific_code_paths()
    lock = dict(status='FROZEN_BEFORE_NEW_REAL_UPDATES', base_commit=BASE,
        code_sha256={relative: c.sha(c.ROOT / relative) for relative in sorted(paths)},
        specification_sha256=c.sha(c.SPEC), task_sha256=c.sha(c.TASK),
        input_authentication_sha256=c.sha(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC / 'REUSE_AUTHENTICATION.json'),
        initialization_authentication_sha256=c.sha(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json'),
        canonical_initializers=initial['canonical_initializers'],
        P0_sha256=c.sha(acceptance), P0_path=acceptance.relative_to(c.ROOT).as_posix(),
        units=units, new_units=new, initializations=initial['initializations'],
        configurations={arm: configuration(arm) for arm in NEW_ARMS},
        resource_policy=resources, new_fits=24, reused_units=8, logical_units=32,
        max_new_successful_updates=96000, max_successful_updates_per_fit=4000,
        source_performance_gate=False, all_new_units_mandatory=True,
        all_24_source_selections_sealed_before_new_target_scoring=True,
        statistics=dict(bootstrap_seed=20261104, replicates=10000,
            primary_comparison_coverage=.975, exploratory_coverage=.95,
            paired_seed_risks_averaged_before_battery_bootstrap=True, source_bootstrap=False),
        new_real_data_debug_optimizer_updates=0, synthetic_optimizer_updates=0,
        preparation_optimizer_updates=0, historical_target_exposure_retained=True,
        configuration_scope='original_BOTH;common_r16_flow_decoder_anchor;fixed_4way_state_condition_factorial',
        environment=dict(python=platform.python_version(), torch=str(torch.__version__)))
    c.write(c.PUBLIC / 'RUN_REGISTRY.json', [dict(unit, status='EXACT_ARCHIVE_REUSE'
        if unit['action'] == 'reuse' else 'PLANNED_MANDATORY') for unit in units])
    lock['registry_sha256'] = c.sha(c.PUBLIC / 'RUN_REGISTRY.json')
    c.write(c.REPORT / 'EXPERIMENT_LOCK.json', lock)
    print('COMMON_FLOW_FACTORIAL_EXECUTION_FROZEN', c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), flush=True)
    return lock


def freeze(acceptance_path=None, resource_policy=None):
    return freeze_lock(acceptance_path, resource_policy)


def verify(): return c.verify_lock()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    run(freeze=parser.parse_args().freeze)
