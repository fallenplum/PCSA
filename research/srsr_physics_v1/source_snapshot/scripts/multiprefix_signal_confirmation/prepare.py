"""Authenticate frozen artifacts, then freeze the new finite experiment.

Only existing-file hashes and untrained CPU initializers are examined here.
No selected model is forwarded, no target array is decoded, and no optimizer
is constructed. Local cache references and server staging may have different
physical paths; those bindings remain private.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import platform
from . import common as c

BASE = 'cbc5399b4471bee8484879809afe8375c0e00051'
OLD_STAGE = 'state_dynamics_shared_flow_v1'
POOLED_42 = '59ece21f1d699345b953ac482b9bb2c8948969ddc63550b8732fb09be7069f50'


def _old_paths():
    root = c.legacy_root().resolve()
    return root, root / '.cache' / OLD_STAGE, root / 'results' / OLD_STAGE, root / 'report' / OLD_STAGE


def _data_authentication(private, public, report):
    auth_path = private / 'DATA_AUTHENTICATION.json'
    auth = c.read(auth_path)
    assert c.sha(auth_path) == c.sha(public / 'INPUT_REUSE_AUTHENTICATION.json')
    fallbacks = {}
    index = private / 'UPLOAD_SOURCES.json'
    if index.exists():
        for row in c.read(index):
            fallbacks[row['destination']] = row
    bindings = {}
    assert set(auth['archives']) == {f + '/' + role for f in c.FOLDS for role in ('train', 'val', 'test')}
    for fold in c.FOLDS:
        for role in ('train', 'val', 'test'):
            name = fold + '/' + role
            destination = 'data/' + name + '.npz'
            path = private / destination
            if not path.exists():
                row = fallbacks[destination]
                assert row['role'] == role and row['sha256'] == auth['archives'][name]['sha256']
                path = Path(row['source'])
            assert c.sha(path) == auth['archives'][name]['sha256'], name
            assert path.stat().st_size == auth['archives'][name]['bytes'], name
            bindings[name] = str(path.resolve())
        for filename, key in [('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')]:
            assert c.sha(private / 'data' / fold / filename) == auth['folds'][fold][key]
        assert c.read(private / 'data' / fold / 'scaler.json')['fit_role'] == 'source_train_only'
    c.write(c.PRIVATE / 'DATA_BINDINGS.json', bindings)
    result = deepcopy(auth)
    result.update(status='EXISTING_FROZEN_ARCHIVES_AUTHENTICATED',
        legacy_data_authentication_sha256=c.sha(auth_path),
        legacy_execution_lock_sha256=c.sha(report / 'EXPERIMENT_LOCK.json'),
        new_labels=0, new_scalers=0, new_splits=0,
        target_arrays_decoded=False, target_file_hash_bytes_read=True)
    c.write(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json', result)
    return result


def _reuse_authentication(private, public):
    seal_path = public / 'SOURCE_SELECTIONS_SEALED.json'
    seal = c.read(seal_path)
    assert seal['status'] == 'ALL_AUTHORIZED_SOURCE_SELECTIONS_SEALED'
    complete = c.read(public / 'COMPLETE.json')
    assert complete['status'] == 'COMPLETE_VERIFIED' and complete['new_training_completed'] == 88
    assert complete['source_selection_seal_sha256'] == c.sha(seal_path)
    c0_auth = c.read(public / 'C0_REUSE_AUTHENTICATION.json')
    bindings, authenticated, initial_refs = {}, {}, {}
    for unit in c.units():
        if unit['action'] != 'reuse':
            continue
        choices = [old for old in seal['all_units'] if (old['arm'], old['seed'], old['fold']) ==
            (unit['legacy_arm'], unit['seed'], unit['fold'])]
        assert len(choices) == 1, unit['name']
        old = choices[0]
        ev_path = public / 'evaluation_receipts' / (old['name'] + '.json')
        ev = c.read(ev_path)
        assert ev['status'] == 'COMPLETE' and ev['unit'] == old
        assert ev['source_selection_seal_sha256'] == c.sha(seal_path)
        if old['arm'] == 'C0' and old['seed'] == 42:
            fit_root = private / 'reused' / old['fold']
            fit_receipt_path = fit_root / 'receipt.json'
            fit = c.read(fit_receipt_path)
            assert c.sha(fit_receipt_path) == c0_auth[old['fold']]['receipt_sha256']
            expected_initial = c0_auth[old['fold']]['initial_state_sha256']
        else:
            fit_root = private / 'fits' / old['name']
            fit_receipt_path = public / 'fits' / (old['name'] + '.json')
            assert c.sha(fit_receipt_path) == seal['unit_receipts'][old['name']]
            fit = c.read(fit_receipt_path)
            expected_initial = fit['build']['initial_state_sha256']
        selected = fit_root / 'selected.pt'
        assert c.sha(selected) == fit['selected_checkpoint_sha256'] == ev['selected_checkpoint_sha256']
        source = private / 'evaluations' / old['name'] / 'source.npz'
        heldout = private / 'evaluations' / old['name'] / 'target.npz'
        assert c.sha(source) == ev['outputs']['source']['archive_sha256']
        assert c.sha(heldout) == ev['outputs']['target']['archive_sha256']
        bindings[unit['name']] = dict(selected_path=str(selected.resolve()),
            source_archive=str(source.resolve()), target_archive=str(heldout.resolve()),
            fit_root=str(fit_root.resolve()), evaluation_receipt_path=str(ev_path.resolve()),
            fit_receipt_path=str(fit_receipt_path.resolve()))
        authenticated[unit['name']] = dict(
            selected_checkpoint_sha256=ev['selected_checkpoint_sha256'],
            source_archive_sha256=ev['outputs']['source']['archive_sha256'],
            target_archive_sha256=ev['outputs']['target']['archive_sha256'],
            old_evaluation_receipt_sha256=c.sha(ev_path), old_fit_receipt_sha256=c.sha(fit_receipt_path),
            old_unit=old, source_scores=ev['outputs']['source']['scoring'],
            initial_state_sha256=expected_initial, new_optimizer_updates=0,
            reused_prediction_environment='previous_SDFlow_server_scoring;not_bitwise_original_Windows_output_claim',
            original_training_environment_note=('historical_Windows_Torch2.4.1;new_P_MULTI42_uses_identical_initial_state_on_server'
                if old['arm'] == 'C0' and old['seed'] == 42 else 'previous_SDFlow_Torch2.9_server'))
        prefix = 'P' if unit['arm'].startswith('P-') else 'O'
        initial_refs.setdefault((prefix, unit['seed']), set()).add(expected_initial)
    assert len(authenticated) == len(bindings) == 28
    assert all(len(values) == 1 for values in initial_refs.values())
    c.write(c.PRIVATE / 'REUSE_BINDINGS.json', bindings)
    c.write(c.PUBLIC / 'REUSE_AUTHENTICATION.json', authenticated)
    return {key: next(iter(values)) for key, values in initial_refs.items()}


def _state_hash(state):
    import hashlib
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode());digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def _initialization_authentication(private, public, old_lock, expected):
    import torch
    archive = c.PRIVATE / 'initializations' / 'pooled_seed42.pt'
    ck = torch.load(archive, map_location='cpu', weights_only=True)
    assert ck['seed'] == 42 and 'UNTRAINED_INITIALIZATION' in ck['kind']
    assert ck['initial_state_sha256'] == _state_hash(ck['model']) == expected[('P', 42)] == POOLED_42
    assert 'optimizer' not in ck and 'state' not in ck
    historical_env = c.read(public / 'P0_ACCEPTANCE.json')['environment']
    environment_match = str(torch.__version__) == historical_env['torch']
    result = dict(status='AWAITING_MATCHED_SERVER_INITIALIZER_VALIDATION',
        pooled_seed42=dict(archive_sha256=c.sha(archive), initial_state_sha256=POOLED_42,
            source_torch=ck['source_torch'], untrained_state_only=True,
            matches_original_four_fold_initializations=True,
            previous_server_constructor_hash=old_lock['initializations']['C0/42']['initial_state_sha256'],
            original_initialization_restored_not_selected_finetuning=True),
        constructor_environment=dict(current_torch=str(torch.__version__),
            previous_SDFlow_server_torch=historical_env['torch'], matched=environment_match),
        initializations={}, new_optimizer_updates=0, model_forward_calls=0)
    # initialized_model authenticates the seed42 initializer against this header.
    c.write(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json', result)
    if environment_match:
        from .train import initialized_model
        torch.set_num_threads(2)
        for prefix, arm in [('P', 'P-MULTI'), ('O', 'O-MULTI')]:
            for seed in (42, 3407, 2024):
                network, meta = initialized_model(dict(arm=arm, seed=seed))
                assert meta['initial_state_sha256'] == expected[(prefix, seed)], arm + '/' + str(seed)
                assert meta['new_trainable_parameters'] == 0
                if prefix == 'O':
                    assert expected[(prefix, seed)] == old_lock['initializations']['C-MU/' + str(seed)]['initial_state_sha256']
                elif seed != 42:
                    assert expected[(prefix, seed)] == old_lock['initializations']['C0/' + str(seed)]['initial_state_sha256']
                result['initializations'][arm + '/' + str(seed)] = dict(meta,
                    expected_previous_initial_state_sha256=expected[(prefix, seed)],
                    exact_previous_initialization_match=True)
                del network
        result['status'] = 'PASS_MATCHED_SERVER_INITIALIZATIONS'
        result['untrained_model_constructor_calls'] = 6
    else:
        result['server_initializers_not_claimed_verified_on_local_Torch2_4'] = True
    c.write(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json', result)
    return result


def verify():
    lock = c.verify_lock()
    for field, path in [
        ('specification_sha256', c.REPORT / 'SUPPLIED_SPEC.json'),
        ('task_sha256', c.REPORT / 'TASK_SPEC.md'),
        ('input_authentication_sha256', c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256', c.PUBLIC / 'REUSE_AUTHENTICATION.json'),
        ('initialization_authentication_sha256', c.REPORT / 'INITIALIZATION_AUTHENTICATION.json')]:
        assert c.sha(path) == lock[field], field
    assert c.sha(c.PRIVATE / 'initializations' / 'pooled_seed42.pt') == lock['pooled_seed42_archive_sha256']
    return lock


def run(freeze=False):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return verify()
    _, private, public, report = _old_paths()
    old_lock = c.read(report / 'EXPERIMENT_LOCK.json')
    _data_authentication(private, public, report)
    expected = _reuse_authentication(private, public)
    initialization = _initialization_authentication(private, public, old_lock, expected)
    print('PREPARED_FROZEN_REUSE 28 INITIALIZATIONS', initialization['status'], flush=True)
    return freeze_lock() if freeze else initialization


def freeze_lock(acceptance_path=None):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return verify()
    import torch
    from .train import configuration
    _, _, old_public, old_report = _old_paths()
    initial = c.read(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json')
    assert initial['status'] == 'PASS_MATCHED_SERVER_INITIALIZATIONS'
    acceptance = Path(acceptance_path) if acceptance_path is not None else c.PUBLIC / 'P0_ACCEPTANCE.json'
    assert acceptance.resolve().is_relative_to(c.ROOT.resolve())
    assert c.read(acceptance)['status'] == 'PASS', 'FINITE_INTERFACE_ACCEPTANCE_REQUIRED_BEFORE_FREEZE'
    old_lock = c.read(old_report / 'EXPERIMENT_LOCK.json')
    paths = set(old_lock['code_sha256'])
    for rel, digest in old_lock['code_sha256'].items():
        assert c.sha(c.ROOT / rel) == digest, 'INHERITED_SCIENTIFIC_CODE_CHANGED:' + rel
    paths.update(p.relative_to(c.ROOT).as_posix() for p in (c.ROOT / 'scripts/multiprefix_signal_confirmation').glob('*.py'))
    paths.update(p.relative_to(c.ROOT).as_posix() for p in (c.ROOT / 'tests').glob('test_multiprefix_signal_confirmation*.py'))
    paths.update(p.relative_to(c.ROOT).as_posix() for p in (c.ROOT / 'configs').glob('*multiprefix_signal_confirmation*.json'))
    for rel in list(paths):
        for parent in (c.ROOT / rel).parents:
            if parent == c.ROOT:
                break
            init = parent / '__init__.py'
            if init.exists():
                paths.add(init.relative_to(c.ROOT).as_posix())
    units = c.units();new = [u for u in units if u['action'] == 'new_train']
    assert len(units) == 48 and len(new) == 20
    assert sum(u['arm'] == 'P-MULTI' for u in new) == 12
    assert sum(u['arm'] == 'O-MULTI' for u in new) == 8
    assert not list((c.PUBLIC / 'fits').glob('*.json')), 'SOURCE_TRAINING_ALREADY_STARTED_BEFORE_FREEZE'
    lock = dict(status='FROZEN_BEFORE_NEW_REAL_UPDATES', base_commit=BASE,
        code_sha256={rel: c.sha(c.ROOT / rel) for rel in sorted(paths)},
        specification_sha256=c.sha(c.REPORT / 'SUPPLIED_SPEC.json'), task_sha256=c.sha(c.REPORT / 'TASK_SPEC.md'),
        input_authentication_sha256=c.sha(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC / 'REUSE_AUTHENTICATION.json'),
        initialization_authentication_sha256=c.sha(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json'),
        pooled_seed42_archive_sha256=initial['pooled_seed42']['archive_sha256'],
        P0_sha256=c.sha(acceptance), P0_path=acceptance.relative_to(c.ROOT).as_posix(),
        legacy_lock_sha256=c.sha(old_report / 'EXPERIMENT_LOCK.json'),
        legacy_source_selection_seal_sha256=c.sha(old_public / 'SOURCE_SELECTIONS_SEALED.json'),
        legacy_complete_sha256=c.sha(old_public / 'COMPLETE.json'),
        units=units, new_units=new, initializations=initial['initializations'],
        configurations={arm: configuration(arm) for arm in ('P-MULTI', 'O-MULTI')},
        new_fits=20, reused_units=28, logical_units=48, max_new_successful_updates=80000,
        max_successful_updates_per_fit=4000, all_new_units_mandatory=True,
        source_performance_gate=False, all_new_source_selection_sealed_before_new_target_scoring=True,
        statistics=dict(bootstrap_seed=old_lock['statistics']['bootstrap_seed'], replicates=10000,
            primary_comparisons=['O-SINGLE minus O-MULTI', 'P-SINGLE minus P-MULTI'],
            primary_comparison_coverage=.975, exploratory_coverage=.95,
            resampling_unit='paired_battery_within_fixed_domain;seed_risks_averaged_first',
            source_confidence_intervals='not_reported;no_independent_resampling_of191_appearances'),
        auxiliary=dict(cutoffs=[40, 60, 80], weight=.25, schedule='successful_update_index_before_increment_mod3',
            future_label_indices='unchanged_actual_query_minus1',
            anchor_label_index='actual_cutoff_minus1_with_original_capacity_state_equal1',
            pooled_internal_query='actual_query+100-cutoff', internal_query_clipping=False),
        historical_target_exposure_retained=True, hard_sharing_NO_GO_retained=True,
        inherited_training_environment_limit='P_SINGLE42_Windows_Torch2.4_vs_new_server_training;identical_initial_state_restored_not_identical_trajectory_claim',
        environment=dict(python=platform.python_version(), torch=str(torch.__version__)),
        new_real_data_debug_updates=0, new_optimizer_updates_from_preparation=0)
    c.write(c.PUBLIC / 'RUN_REGISTRY.json', [dict(u, status='EXACT_ARTIFACT_REUSE' if u['action'] == 'reuse' else 'PLANNED_MANDATORY') for u in units])
    lock['registry_sha256'] = c.sha(c.PUBLIC / 'RUN_REGISTRY.json')
    c.write(c.REPORT / 'EXPERIMENT_LOCK.json', lock)
    print('MULTIPREFIX_EXECUTION_FROZEN', c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), flush=True)
    return lock


def freeze(acceptance_path=None):
    return freeze_lock(acceptance_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    arguments = parser.parse_args()
    run(freeze=arguments.freeze)
