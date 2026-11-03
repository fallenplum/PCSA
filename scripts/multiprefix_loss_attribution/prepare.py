"""Authenticate finite reuse and freeze only after this round's P0 passes.

No training, selected-weight inference or target-array decoding is performed.
Large processed caches may reuse a prior authenticated delivery index; the
private original paths remain private and the verification scope is explicit.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import ast
import platform
from . import common as c

BASE = '773fed26fe08a7319b9d33636c7124a481d49753'
PREVIOUS_STAGE = 'multiprefix_signal_confirmation_v1'
NEW_ARMS = ('O-REPEAT100', 'O-AUX-FUTURE', 'O-AUX-ANCHOR')
# The selected M/r16 constructor and FAIR configuration use Python constants.
# These are explicit file-backed configurations in imported legacy helpers;
# lock them defensively even though CP/BMF and old pipeline entrypoints are not
# invoked by this round's observer training.
DYNAMIC_CONFIGURATION_FILES = (
    'configs/baselines.json',
    'configs/MAMBA_FLOW_FAIR_CONFIRMATION_V1.json',
    'configs/SIGNAL_ONLY_4LODO_EPO_V1.json',
    'configs/CAUSAL_DELTA_BRIDGE_20261028.json',
)


def _previous():
    root = c.previous_root()
    return root / '.cache' / PREVIOUS_STAGE, root / 'results' / PREVIOUS_STAGE, root / 'report' / PREVIOUS_STAGE


def _data_authentication():
    previous_private, previous_public, _ = _previous()
    original_private = c.legacy_root() / '.cache/state_dynamics_shared_flow_v1'
    prior_auth = c.read(previous_public / 'INPUT_REUSE_AUTHENTICATION.json')
    auth_path = original_private / 'DATA_AUTHENTICATION.json'
    assert c.sha(auth_path) == prior_auth['legacy_data_authentication_sha256']
    old_bindings = c.read(previous_private / 'DATA_BINDINGS.json')
    cached = {}
    # This compact historical index authenticates the 12 original data paths;
    # never recursively hash old fits, step logs or diagnostic arrays.
    old_index = original_private / 'LOCAL_DELIVERY_INDEX.json'
    old_summary = c.legacy_root() / 'results/state_dynamics_shared_flow_v1/LOCAL_DELIVERY_SUMMARY.json'
    prior_index_sha = None
    if old_index.exists() and old_summary.exists():
        summary = c.read(old_summary)
        assert summary['status'] == 'ALL_PRIMARY_PRIVATE_ARTIFACTS_LOCAL_SHA_VERIFIED'
        prior_index_sha = c.sha(old_index)
        assert prior_index_sha == summary['private_index_sha256']
        cached = {str(Path(row['path']).resolve()): row for row in c.read(old_index)['artifacts']
                  if row['kind'] == 'immutable_processed_data'}
    expected = {fold + '/' + role for fold in c.FOLDS for role in ('train', 'val', 'test')}
    assert set(old_bindings) == set(prior_auth['archives']) == expected
    bindings, reused_hashes = {}, 0
    for name in sorted(expected):
        direct = original_private / 'data' / (name + '.npz')
        path = direct if direct.exists() else Path(old_bindings[name])
        path = path.resolve()
        row = prior_auth['archives'][name]
        assert path.is_file() and path.stat().st_size == row['bytes']
        saved = cached.get(str(path))
        if saved is not None:
            assert saved['sha256'] == row['sha256'] and saved['role'] == name.split('/')[1]
            reused_hashes += 1
        else:
            assert c.sha(path) == row['sha256']
        bindings[name] = str(path)
    for fold in c.FOLDS:
        for filename, key in (('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')):
            assert c.sha(original_private / 'data' / fold / filename) == prior_auth['folds'][fold][key]
        assert c.read(original_private / 'data' / fold / 'scaler.json')['fit_role'] == 'source_train_only'
    c.write(c.PRIVATE / 'DATA_BINDINGS.json', bindings)
    result = deepcopy(prior_auth)
    result.update(status='EXISTING_FROZEN_ARCHIVES_AUTHENTICATED',
        previous_input_authentication_sha256=c.sha(previous_public / 'INPUT_REUSE_AUTHENTICATION.json'),
        prior_original_data_index_sha256=prior_index_sha,
        original_cache_prior_index_hashes_reused=reused_hashes,
        original_cache_hashes_freshly_verified=12-reused_hashes,
        cached_hash_scope='prior_authenticated_index_plus_same_original_path_and_size;not_fresh_bytes',
        new_labels=0, new_scalers=0, new_splits=0, target_arrays_decoded=False)
    c.write(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json', result)


def _reuse_authentication():
    private, public, report = _previous()
    old_lock = c.read(report / 'EXPERIMENT_LOCK.json')
    seal_path = public / 'SOURCE_SELECTIONS_SEALED.json'
    seal = c.read(seal_path)
    complete = c.read(public / 'COMPLETE.json')
    assert seal['status'] == 'ALL_20_NEW_SOURCE_SELECTIONS_SEALED'
    assert seal['lock_sha256'] == c.sha(report / 'EXPERIMENT_LOCK.json')
    assert complete['status'] == 'COMPLETE_VERIFIED' and complete['new_training_completed'] == 20
    assert complete['evaluation_units'] == 48 and complete['reused_units'] == 28
    assert complete['source_selection_seal_sha256'] == c.sha(seal_path)
    old_reuse = c.read(private / 'REUSE_BINDINGS.json')
    old_auth = c.read(public / 'REUSE_AUTHENTICATION.json')
    bindings, authenticated = {}, {}
    for unit in c.units():
        if unit['action'] != 'reuse':
            continue
        candidates = [old for old in seal['all_units'] if
            (old['fold'], old['arm'], old['seed']) == (unit['fold'], unit['legacy_arm'], unit['seed'])]
        assert len(candidates) == 1
        old = candidates[0]
        evaluation_path = public / 'evaluation_receipts' / (old['name'] + '.json')
        evaluation = c.read(evaluation_path)
        assert evaluation['status'] == 'COMPLETE' and evaluation['unit'] == old
        assert evaluation['source_selection_seal_sha256'] == c.sha(seal_path)
        if old['action'] == 'new_train':
            fit_root = private / 'fits' / old['name']
            fit_path = public / 'fits' / (old['name'] + '.json')
            assert c.sha(fit_path) == seal['new_fit_receipt_sha256'][old['name']]
        else:
            binding = old_reuse[old['name']]
            fit_root, fit_path = Path(binding['fit_root']), Path(binding['fit_receipt_path'])
            assert c.sha(fit_path) == old_auth[old['name']]['old_fit_receipt_sha256']
        fit = c.read(fit_path)
        selected = fit_root / 'selected.pt'
        assert c.sha(selected) == fit['selected_checkpoint_sha256'] == evaluation['selected_checkpoint_sha256']
        sources = {}
        for role in ('source', 'target'):
            path = private / 'evaluations' / old['name'] / (role + '.npz')
            assert c.sha(path) == evaluation['outputs'][role]['archive_sha256']
            sources[role] = str(path.resolve())
        initial = fit['build']['initial_state_sha256']
        reference = old_lock['initializations']['O-MULTI/' + str(unit['seed'])]
        assert initial == reference['initial_state_sha256']
        bindings[unit['name']] = dict(selected_path=str(selected.resolve()),
            source_archive=sources['source'], target_archive=sources['target'],
            fit_root=str(fit_root.resolve()), evaluation_receipt_path=str(evaluation_path.resolve()),
            fit_receipt_path=str(fit_path.resolve()))
        authenticated[unit['name']] = dict(old_unit=old,
            selected_checkpoint_sha256=evaluation['selected_checkpoint_sha256'],
            source_archive_sha256=evaluation['outputs']['source']['archive_sha256'],
            target_archive_sha256=evaluation['outputs']['target']['archive_sha256'],
            old_evaluation_receipt_sha256=c.sha(evaluation_path),
            old_fit_receipt_sha256=c.sha(fit_path), initial_state_sha256=initial,
            source_scores=evaluation['outputs']['source']['scoring'],
            new_optimizer_updates=0, target_scores_copied=False)
    assert len(bindings) == len(authenticated) == 16
    c.write(c.PRIVATE / 'REUSE_BINDINGS.json', bindings)
    c.write(c.PUBLIC / 'REUSE_AUTHENTICATION.json', authenticated)
    return old_lock


def _initialization_authentication(old_lock):
    import torch
    _, public, _ = _previous()
    previous_acceptance = c.read(public / 'P0_ACCEPTANCE.json')
    previous_torch = previous_acceptance.get('environment', {}).get('torch', previous_acceptance.get('torch'))
    assert isinstance(previous_torch, str) and previous_torch, 'PREVIOUS_P0_TORCH_IDENTITY_REQUIRED'
    matched = str(torch.__version__) == previous_torch
    result = dict(status='AWAITING_MATCHED_SERVER_INITIALIZER_VALIDATION',
        constructor_environment=dict(current_torch=str(torch.__version__),
            previous_server_torch=previous_torch, matched=matched),
        initializations={}, model_forward_calls=0, new_optimizer_updates=0,
        source='previous_O_MULTI_untrained_constructor;not_selected_weights')
    if matched:
        from scripts.multiprefix_signal_confirmation.model import build
        torch.set_num_threads(2)
    for seed in (3407, 2024):
        expected = old_lock['initializations']['O-MULTI/' + str(seed)]
        if matched:
            network, meta = build('O-MULTI', seed)
            assert meta['initial_state_sha256'] == expected['initial_state_sha256']
            assert meta['parameters'] == expected['parameters'] and meta['new_trainable_parameters'] == 0
            del network
        else:
            meta = dict(expected)
        result['initializations'][str(seed)] = dict(
            initial_state_sha256=expected['initial_state_sha256'], parameters=expected['parameters'],
            active_parameters=meta['active_parameters'], new_trainable_parameters=0,
            exact_previous_initialization_match=matched,
            new_arm_names_affect_constructor_seed=False)
    if matched:
        result['status'] = 'PASS_MATCHED_SERVER_INITIALIZATIONS'
        result['untrained_constructor_calls'] = 2
    c.write(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json', result)
    return result


def run(freeze=False):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return c.verify_lock()
    _data_authentication()
    old_lock = _reuse_authentication()
    result = _initialization_authentication(old_lock)
    print('LOSS_ATTRIBUTION_PREPARED 16_REUSE', result['status'], flush=True)
    return freeze_lock() if freeze else result


def _scientific_code_paths():
    """Finite local static-import closure, without private artifact traversal."""
    pending = list((c.ROOT / 'scripts/multiprefix_loss_attribution').glob('*.py'))
    pending += list((c.ROOT / 'tests').glob('test_multiprefix_loss_attribution*.py'))
    paths = set()

    def enqueue(module):
        if not module:
            return
        base = c.ROOT.joinpath(*module.split('.'))
        for candidate in (base.with_suffix('.py'), base / '__init__.py'):
            if candidate.is_file() and candidate.relative_to(c.ROOT).as_posix() not in paths:
                pending.append(candidate)

    while pending:
        path = pending.pop()
        relative = path.relative_to(c.ROOT).as_posix()
        if relative in paths:
            continue
        paths.add(relative)
        parts = list(path.relative_to(c.ROOT).with_suffix('').parts)
        package = parts[:-1]
        for parent in path.parents:
            if parent == c.ROOT:
                break
            initializer = parent / '__init__.py'
            if initializer.is_file():
                pending.append(initializer)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    enqueue(alias.name)
            elif isinstance(node, ast.ImportFrom):
                head = package[:len(package)-node.level+1] if node.level else []
                base = '.'.join(head + (node.module.split('.') if node.module else []))
                enqueue(base)
                for alias in node.names:
                    if alias.name != '*':
                        enqueue(base + '.' + alias.name if base else alias.name)
    for relative in DYNAMIC_CONFIGURATION_FILES:
        assert (c.ROOT / relative).is_file(), 'LEGACY_DYNAMIC_CONFIGURATION_MISSING:' + relative
        paths.add(relative)
    return paths


def freeze_lock(acceptance_path=None):
    if (c.REPORT / 'EXPERIMENT_LOCK.json').exists():
        return c.verify_lock()
    import torch
    from .train import configuration
    initial = c.read(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json')
    assert initial['status'] == 'PASS_MATCHED_SERVER_INITIALIZATIONS'
    acceptance = Path(acceptance_path) if acceptance_path else c.PUBLIC / 'P0_ACCEPTANCE.json'
    assert acceptance.resolve().is_relative_to(c.ROOT.resolve())
    assert c.read(acceptance)['status'] == 'PASS'
    assert not list((c.PUBLIC / 'fits').glob('*.json')), 'NEW_TRAINING_BEFORE_FREEZE'
    _, old_public, old_report = _previous()
    old_lock = c.read(old_report / 'EXPERIMENT_LOCK.json')
    paths = _scientific_code_paths()
    for relative in sorted(paths & set(old_lock['code_sha256'])):
        assert c.sha(c.ROOT / relative) == old_lock['code_sha256'][relative], relative
    units = c.units()
    new = [row for row in units if row['action'] == 'new_train']
    spec = c.read(c.REPORT / 'SUPPLIED_SPEC.json')
    assert [row['name'] for row in new] == [row['name'] for row in spec['new_units']]
    assert len(new) == 24 and all(sum(row['arm'] == arm for row in new) == 8 for arm in NEW_ARMS)
    lock = dict(status='FROZEN_BEFORE_NEW_REAL_UPDATES', base_commit=BASE,
        code_sha256={relative: c.sha(c.ROOT / relative) for relative in sorted(paths)},
        explicit_dynamic_configuration_files=list(DYNAMIC_CONFIGURATION_FILES),
        specification_sha256=c.sha(c.REPORT / 'SUPPLIED_SPEC.json'), task_sha256=c.sha(c.REPORT / 'TASK_SPEC.md'),
        input_authentication_sha256=c.sha(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC / 'REUSE_AUTHENTICATION.json'),
        initialization_authentication_sha256=c.sha(c.REPORT / 'INITIALIZATION_AUTHENTICATION.json'),
        P0_sha256=c.sha(acceptance), P0_path=acceptance.relative_to(c.ROOT).as_posix(),
        previous_lock_sha256=c.sha(old_report / 'EXPERIMENT_LOCK.json'),
        previous_source_selection_seal_sha256=c.sha(old_public / 'SOURCE_SELECTIONS_SEALED.json'),
        previous_complete_sha256=c.sha(old_public / 'COMPLETE.json'),
        units=units, new_units=new, initializations=initial['initializations'],
        configurations={arm: configuration(arm) for arm in NEW_ARMS},
        new_fits=24, reused_units=16, logical_units=40, max_new_successful_updates=96000,
        max_successful_updates_per_fit=4000, all_new_units_mandatory=True,
        source_performance_gate=False, all_new_source_selection_sealed_before_new_target_scoring=True,
        losses=spec['losses'], auxiliary=dict(cutoffs=[40, 60, 80], weight=.25,
            schedule='successful_update_index_before_increment_mod3', future_label_indices='actual_query_minus1',
            auxiliary_anchor_support='capacity_state_K_equal1;not_loaded_by_F_only_or_REPEAT100',
            repeat100='independent_second_stochastic_forward;no_loss_rescaling'),
        statistics=dict(bootstrap_seed=old_lock['statistics']['bootstrap_seed'], replicates=10000,
            primary_comparison_coverage=spec['comparisons']['main_intervals']['MAPE_pointwise_level'],
            exploratory_coverage=.95, primary_MAPE_family_size=3,
            resampling_unit='paired_battery_within_fixed_domain;seed_risks_averaged_first',
            source_confidence_intervals='not_reported;191_appearances_are_not_independent'),
        historical_target_exposure_retained=True, hard_sharing_NO_GO_retained=True,
        environment=dict(python=platform.python_version(), torch=str(torch.__version__)),
        new_real_data_debug_updates=0, new_optimizer_updates_from_preparation=0)
    c.write(c.PUBLIC / 'RUN_REGISTRY.json', [dict(row,
        status='EXACT_ARTIFACT_REUSE' if row['action'] == 'reuse' else 'PLANNED_MANDATORY') for row in units])
    lock['registry_sha256'] = c.sha(c.PUBLIC / 'RUN_REGISTRY.json')
    c.write(c.REPORT / 'EXPERIMENT_LOCK.json', lock)
    print('LOSS_ATTRIBUTION_EXECUTION_FROZEN', c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), flush=True)
    return lock


def freeze(acceptance_path=None):
    return freeze_lock(acceptance_path)


def verify():
    return c.verify_lock()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    run(freeze=parser.parse_args().freeze)
