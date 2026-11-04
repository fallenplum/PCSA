"""Authenticate completed source selections and record their execution origins.

This supplemental controller reads source metadata and file hashes. It does
not load checkpoints, prediction arrays, training inputs or evaluation labels.
"""
from copy import deepcopy
from pathlib import Path, PurePosixPath
import argparse
import json

from . import common as c
from . import remote_worker
from . import runtime_report


SOURCE_PLAN_SHA256 = '2c9bbb1f3dbbb06b0a1161c374e90101ec02f2968e000f0f75e9572d2ce81f84'
MANIFEST_NAME = 'RUNTIME_EXECUTION_MANIFEST.json'
EVALUATION_PLAN_NAME = 'MIGRATION_EVALUATION_PLAN.json'


def _same_or_write(path, value):
    path = Path(path)
    if path.exists():
        assert c.read(path) == value, 'EXISTING_EXECUTION_METADATA_DIFFERS'
    else:
        c.write(path, value)


def _source_history(root, receipt):
    path = Path(root)/'history.json'
    assert c.sha(path) == receipt['history_sha256'], 'SOURCE_HISTORY_SHA'
    history = c.read(path)
    updates = [row['update'] for row in history]
    last = receipt['successful_updates']
    assert type(last) is int and 0 < last <= 4000
    assert updates == list(range(100, last+1, 100)), 'SOURCE_VALIDATION_UPDATE_SUPPORT'
    assert last % 100 == 0 and len(history) == receipt['validation_count']
    selected = [row for row in history if row['update'] == receipt['selected_update']]
    assert len(selected) == 1 and selected[0]['selected'] is True
    assert max(row['update'] for row in history if row['selected']) == receipt['selected_update']
    assert selected[0]['validation_archive_sha256'] == receipt['validation_archive_sha256']
    # Paths are authenticated history metadata. Array contents stay unopened.
    for row in history:
        relative = PurePosixPath(row['validation_archive_path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        assert '\\' not in row['validation_archive_path'] and ':' not in row['validation_archive_path']
    return history


def _new_source(unit, lock):
    name = unit['name']
    path = c.PUBLIC/'fits'/(name+'.json')
    receipt = c.read(path)
    assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
    assert receipt['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    assert receipt['configuration'] == lock['configurations'][unit['arm']]
    assert receipt['build']['initial_state_sha256'] == lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
    root = c.PRIVATE/'fits'/name
    for filename, key in (('selected.pt', 'selected_checkpoint_sha256'),
            ('last.pt', 'resume_checkpoint_sha256'), ('history.json', 'history_sha256'),
            ('source_validation.npz', 'validation_archive_sha256')):
        assert c.sha(root/filename) == receipt[key], 'NEW_SOURCE_CORE_SHA_'+filename
    history = _source_history(root, receipt)
    return receipt, history, c.sha(path)


def _reused_source(unit, authentication, bindings, lock):
    name = unit['name']
    auth, binding = authentication[name], bindings[name]
    path = Path(binding['fit_receipt_path'])
    assert c.sha(path) == auth['old_fit_receipt_sha256']
    assert c.sha(binding['evaluation_receipt_path']) == auth['old_evaluation_receipt_sha256']
    receipt = c.read(path)
    assert receipt['status'] == 'COMPLETE'
    assert receipt['unit']['fold'] == unit['fold'] and receipt['unit']['seed'] == unit['seed']
    assert receipt['build']['initial_state_sha256'] == auth['initial_state_sha256']
    assert auth['initial_state_sha256'] == lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
    assert receipt['selected_checkpoint_sha256'] == auth['selected_checkpoint_sha256']
    if auth['selected_available']:
        assert binding['selected_path'] and c.sha(binding['selected_path']) == auth['selected_checkpoint_sha256']
    assert c.sha(binding['source_archive']) == auth['source_archive_sha256']
    history = _source_history(Path(binding['fit_root']), receipt)
    return receipt, history, c.sha(path)


def _environments(plan):
    local_path = c.PUBLIC/'P0_ACCEPTANCE.json'
    local = c.read(local_path)['environment']
    server_path = c.ROOT/plan['platform_acceptance_relative_path']
    server = c.read(server_path)['environment']
    historical_path = c.previous_root()/'results/multiprefix_signal_confirmation_v1/P0_ACCEPTANCE.json'
    historical = c.read(historical_path)
    assert local['platform'] == 'Windows' and local['torch'] == '2.9.1+cu126'
    assert server['platform'] == 'Linux' and server['torch'] == '2.9.1+cu128'
    assert historical['status'] == 'PASS' and historical['torch'] == '2.9.1+cu128'
    assert 'A6000' in historical['gpu']
    return dict(
        windows_4060_cu126=dict(os='Windows', device=local['gpu'], torch=local['torch'],
            cuda_runtime=local['cuda_runtime'], python=local['python'], source_metadata_sha256=c.sha(local_path)),
        linux_a6000_cu128=dict(os='Linux', device=server['gpu'], torch=server['torch'],
            cuda_runtime=server['cuda_build'], python=server['python'], source_metadata_sha256=c.sha(server_path)),
        historical_linux_a6000_cu128=dict(os='Linux', device=historical['gpu'], torch=historical['torch'],
            cuda_runtime='12.8', source_metadata_sha256=c.sha(historical_path),
            execution_scope='preserved_historical_server_training_records_and_previous_stage_P0'))


def _initialization_provenance(plan):
    path = c.PRIVATE/'initializations/pooled_projection_manifest.json'
    pooled = c.read(path)
    assert c.sha(path) == plan['pooled_projection_manifest_sha256']
    return dict(
        observer_canonical_manifest_sha256=c.sha(c.PUBLIC/'CANONICAL_INITIALIZER_AUTHENTICATION.json'),
        observer_canonical_origin='authenticated_untrained_Linux_CPU_observer_constructors',
        pooled_projection_manifest_sha256=c.sha(path),
        pooled_projection_source_environments={seed: row['source_environment'] for seed, row in pooled['entries'].items()},
        pooled_projection_archive_sha256=plan['pooled_projection_archive_sha256'],
        pooled_projection_scope='four_untrained_Windows_CPU_projection_tensors_per_seed_restored_by_authenticated_runtime_entry',
        runtime_entry_sha256=plan['runtime_entry_sha256'],
        server_platform_acceptance_sha256=plan['platform_acceptance_sha256'],
        server_all_eight_full_frozen_initial_state_hashes_verified=True,
        selected_parameters_used=False)


def _source_row(unit, receipt, history, receipt_sha, plan, authentication):
    name = unit['name']
    source_origin = plan['evaluation_locations'][name]['source_origin']
    if source_origin == 'mixed':
        assert name == plan['boundary_resume']['unit'] == 'RWTH_OA16_seed3407'
        segments = [dict(host_alias='local_01', first_successful_update=1,
            last_successful_update=100, origin_kind='normal'),
            dict(host_alias='server_01', first_successful_update=101,
            last_successful_update=101, origin_kind='materialized_local_INTENT'),
            dict(host_alias='server_01', first_successful_update=102,
            last_successful_update=receipt['successful_updates'], origin_kind='normal')]
        assert receipt['successful_updates'] >= 200
        origins = {str(row['update']): 'local_01' if row['update'] == 100 else 'server_01' for row in history}
        boundary = plan['boundary_resume']
        assert history[0]['validation_archive_sha256'] == boundary['selected_boundary_source_archive_sha256']
        if receipt['selected_update'] == 100:
            assert receipt['selected_checkpoint_sha256'] == boundary['selected_boundary_checkpoint_sha256']
            assert receipt['validation_archive_sha256'] == boundary['selected_boundary_source_archive_sha256']
            selected_host = 'local_01'
        else:
            assert receipt['selected_update'] >= 200
            selected_host = 'server_01'
    else:
        host = {'local': 'local_01', 'remote': 'server_01', 'historical_server': 'historical_server_01'}[source_origin]
        segments = [dict(host_alias=host, first_successful_update=1,
            last_successful_update=receipt['successful_updates'],
            origin_kind='historical_training' if unit['action'] == 'reuse' else 'normal')]
        origins = {str(row['update']): host for row in history}
        selected_host = host
    reused = unit['action'] == 'reuse'
    archive_sha = authentication[name]['source_archive_sha256'] if reused else receipt['validation_archive_sha256']
    row = dict(name=name, action=unit['action'], initial_state_sha256=receipt['build']['initial_state_sha256'],
        successful_updates=receipt['successful_updates'], training_segments=segments,
        validation_origins=origins, selected_update=receipt['selected_update'],
        selected_validation_origin_host=selected_host, selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
        source_fit_receipt_sha256=receipt_sha, source_history_sha256=receipt['history_sha256'],
        source_validation_archive_sha256=archive_sha,
        evaluation=dict(mode='archive_reuse' if reused else 'selected_checkpoint_forward',
            host_alias='server_01' if reused else selected_host,
            restore_status='PENDING', max_abs_difference=None, tolerance=1e-10))
    assert runtime_report.selected_origin_for_update(row, row['selected_update']) == selected_host
    return row


def _verify_supplemental_code(plan):
    for relative, expected in plan['supplemental_code_sha256'].items():
        assert relative in (
            'scripts/common_flow_state_encoder_factorial/execution_manifest.py',
            'scripts/common_flow_state_encoder_factorial/runtime_report.py')
        assert c.sha(c.ROOT/relative) == expected, 'SUPPLEMENTAL_EXECUTION_CODE_CHANGED'


def _verify_remote_torch_version(runtime, plan):
    # importlib.metadata can omit the CUDA local-version suffix. The accepted
    # framework build is authenticated separately by platform acceptance.
    package_version = runtime['runtime']['torch']
    assert package_version in ('2.9.1', '2.9.1+cu128'), 'REMOTE_TORCH_PACKAGE_VERSION'
    assert runtime['worker_source_sha256'] == plan['remote_worker_sha256']
    assert runtime['runtime_entry_sha256'] == plan['runtime_entry_sha256']
    assert c.sha(c.ROOT/'scripts/common_flow_state_encoder_factorial/runtime_entry.py') == plan['runtime_entry_sha256']
    acceptance_path = c.ROOT/plan['platform_acceptance_relative_path']
    assert c.sha(acceptance_path) == plan['platform_acceptance_sha256']
    acceptance = c.read(acceptance_path)
    assert acceptance['status'] == 'PASS'
    assert acceptance['environment']['torch'] == '2.9.1+cu128'
    assert acceptance['environment']['cuda_build'] == '12.8'


def prepare_evaluation():
    """Seal all 24 selected source fits and freeze source-only evaluation routes."""
    source_path = c.PUBLIC/'MIGRATION_SOURCE_PLAN.json'
    plan, remote, local, _ = remote_worker.load_plan(source_path, SOURCE_PLAN_SHA256, 'source')
    lock = c.verify_lock()
    registered = c.units()
    authentication = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')
    bindings = c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    receipt_hashes, fit_receipts, manifest_rows = {}, {}, []
    for unit in registered:
        if unit['action'] == 'new_train':
            receipt, history, receipt_sha = _new_source(unit, lock)
            receipt_hashes[unit['name']] = receipt_sha
            fit_receipts[unit['name']] = receipt
            if unit in remote:
                runtime_path = c.PUBLIC/'remote_runtime_receipts'/(unit['name']+'_source.json')
                runtime = c.read(runtime_path)
                assert runtime['status'] == 'COMPLETE' and runtime['unit'] == unit
                assert runtime['mode'] == 'source' and runtime['plan_sha256'] == SOURCE_PLAN_SHA256
                _verify_remote_torch_version(runtime, plan)
        else:
            receipt, history, receipt_sha = _reused_source(unit, authentication, bindings, lock)
        manifest_rows.append(_source_row(unit, receipt, history, receipt_sha, plan, authentication))
    assert len(receipt_hashes) == 24 and sum(row['successful_updates'] for row in fit_receipts.values()) <= 96000
    seal_path = c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    seal = dict(status='ALL_24_NEW_SOURCE_SELECTIONS_SEALED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'), new_fit_receipt_sha256=receipt_hashes,
        reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        all_units=registered, source_checkpoint_selection_only=True, new_target_evaluations_at_seal=0)
    if not seal_path.exists():
        assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json')), 'EVALUATION_RECEIPT_BEFORE_SOURCE_SEAL'
        assert not list((c.PRIVATE/'evaluations').glob('*/target.npz')), 'EVALUATION_ARCHIVE_BEFORE_SOURCE_SEAL'
    _same_or_write(seal_path, seal)
    c.verify_source_seal()
    recovery_events = []
    for name, receipt in fit_receipts.items():
        recovery = receipt.get('recovery', {})
        if recovery.get('materialized', 0) or recovery.get('original_pending', 0):
            recovery_events.append(dict(unit=name, kind='completed_source_receipt_recovery',
                materialized_intents=recovery.get('materialized'),
                original_pending=recovery.get('original_pending'),
                physical_pending_step_state=recovery.get('physical_pending_step_state'),
                source_fit_receipt_sha256=receipt_hashes[name]))
    recovery_events.extend([
        dict(unit=plan['boundary_resume']['unit'], kind='cross_platform_INTENT_continuation',
            full_checkpoint_update=100, pending_intent_update=101,
            source_host_alias='local_01', destination_host_alias='server_01',
            materialized_intents=1, physical_pending_step_state='UNKNOWN',
            pending_intent_sha256=plan['boundary_resume']['pending_intent_sha256']),
        dict(unit='HUST_PM16_seed2024', kind='preserved_uncommitted_partial_backward_incident',
            partial_backward_count=None, uncommitted_wall_seconds=None,
            unknown_costs_preserved=True)])
    manifest = dict(schema=runtime_report.SCHEMA, status='EVALUATION_PENDING',
        scientific_lock_sha256=seal['lock_sha256'], source_plan_sha256=SOURCE_PLAN_SHA256,
        source_selection_seal_sha256=c.sha(seal_path), environments=_environments(plan),
        hosts=dict(local_01=dict(environment_id='windows_4060_cu126'),
            server_01=dict(environment_id='linux_a6000_cu128'),
            historical_server_01=dict(environment_id='historical_linux_a6000_cu128')),
        initialization_provenance=_initialization_provenance(plan), units=manifest_rows,
        recovery_events=recovery_events)
    runtime_report.validate_manifest(manifest, final=False)
    manifest_path = c.PRIVATE/MANIFEST_NAME
    evaluation_plan_path = c.PUBLIC/EVALUATION_PLAN_NAME
    if evaluation_plan_path.exists():
        existing = c.read(evaluation_plan_path)
        assert existing['source_plan_sha256'] == SOURCE_PLAN_SHA256
        assert existing['global_source_seal_sha256'] == c.sha(seal_path)
        _verify_supplemental_code(existing)
        if c.read(manifest_path)['status'] == 'EVALUATION_PENDING':
            assert c.sha(manifest_path) == existing['runtime_manifest_before_evaluation_sha256']
            assert c.read(manifest_path) == manifest
        else:
            runtime_report.validate_manifest(c.read(manifest_path), final=True)
        return existing
    _same_or_write(manifest_path, manifest)
    evaluation_plan = deepcopy(plan)
    evaluation_plan.update(status='FROZEN_SOURCE_ONLY_EVALUATION_PLAN', source_plan_sha256=SOURCE_PLAN_SHA256,
        global_source_seal_sha256=c.sha(seal_path), runtime_manifest_before_evaluation_sha256=c.sha(manifest_path),
        supplemental_code_sha256={
            'scripts/common_flow_state_encoder_factorial/execution_manifest.py': c.sha(Path(__file__)),
            'scripts/common_flow_state_encoder_factorial/runtime_report.py': c.sha(Path(runtime_report.__file__))})
    locations = evaluation_plan['evaluation_locations']
    for row in manifest_rows:
        location = locations[row['name']]
        location.update(evaluation_origin='local' if row['evaluation']['host_alias'] == 'local_01' else 'remote',
            selected_validation_origin_host=row['selected_validation_origin_host'],
            selected_checkpoint_sha256=row['selected_checkpoint_sha256'],
            source_validation_archive_sha256=row['source_validation_archive_sha256'])
    evaluation_plan['local_evaluation_units'] = [unit for unit in registered if locations[unit['name']]['evaluation_origin'] == 'local']
    evaluation_plan['remote_evaluation_units'] = [unit for unit in registered if locations[unit['name']]['evaluation_origin'] == 'remote']
    assert len(evaluation_plan['local_evaluation_units']) in (10, 11)
    assert len(evaluation_plan['remote_evaluation_units']) == 32-len(evaluation_plan['local_evaluation_units'])
    runtime_report._public_metadata_only(evaluation_plan)
    _same_or_write(evaluation_plan_path, evaluation_plan)
    return evaluation_plan


def complete_manifest():
    """Bind all 32 completed evaluation receipts to the frozen source origins."""
    c.verify_lock()
    c.verify_source_seal()
    plan_path = c.PUBLIC/EVALUATION_PLAN_NAME
    plan = c.read(plan_path)
    assert plan['source_plan_sha256'] == SOURCE_PLAN_SHA256
    assert c.sha(c.PUBLIC/'MIGRATION_SOURCE_PLAN.json') == SOURCE_PLAN_SHA256
    assert plan['global_source_seal_sha256'] == c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    _verify_supplemental_code(plan)
    path = c.PRIVATE/MANIFEST_NAME
    manifest = c.read(path)
    if manifest['status'] == 'EVALUATION_PENDING':
        assert c.sha(path) == plan['runtime_manifest_before_evaluation_sha256']
    else:
        assert manifest['status'] == 'COMPLETE'
    completed = deepcopy(manifest)
    registry = {unit['name']: unit for unit in c.units()}
    for row in completed['units']:
        unit = registry[row['name']]
        receipt_path = c.PUBLIC/'evaluation_receipts'/(row['name']+'.json')
        receipt = c.read(receipt_path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
        assert receipt['lock_sha256'] == completed['scientific_lock_sha256']
        assert receipt['source_selection_seal_sha256'] == plan['global_source_seal_sha256']
        assert receipt['selected_checkpoint_sha256'] == row['selected_checkpoint_sha256']
        assert receipt['reused_archives'] == (unit['action'] == 'reuse')
        origin = plan['evaluation_locations'][row['name']]['evaluation_origin']
        host = 'local_01' if origin == 'local' else 'server_01'
        if unit['action'] == 'reuse':
            evaluation = dict(mode='archive_reuse', host_alias=host,
                restore_status='BYTE_IDENTICAL_ARCHIVE_REUSE', max_abs_difference=None, tolerance=1e-10)
        else:
            difference = receipt['maximum_restored_all_prediction_encoded_difference']
            assert 0 <= difference <= 1e-10
            evaluation = dict(mode='selected_checkpoint_forward', host_alias=host,
                restore_status='PASS', max_abs_difference=difference, tolerance=1e-10)
        row['evaluation'] = evaluation
        row['evaluation_receipt_sha256'] = c.sha(receipt_path)
        if origin == 'remote':
            runtime_path = c.PUBLIC/'remote_runtime_receipts'/(row['name']+'_evaluate.json')
            runtime = c.read(runtime_path)
            assert runtime['status'] == 'COMPLETE' and runtime['unit'] == unit
            assert runtime['mode'] == 'evaluate' and runtime['plan_sha256'] == c.sha(plan_path)
            _verify_remote_torch_version(runtime, plan)
            row['evaluation_runtime_receipt_sha256'] = c.sha(runtime_path)
        else:
            row['evaluation_dispatch_evidence'] = 'registered_local_runner_and_same_source_prediction_replay'
    completed.update(status='COMPLETE', evaluation_plan_sha256=c.sha(plan_path),
        source_only_manifest_sha256=plan['runtime_manifest_before_evaluation_sha256'])
    runtime_report.validate_manifest(completed, final=True)
    if manifest['status'] == 'COMPLETE':
        assert completed == manifest, 'COMPLETED_EXECUTION_MANIFEST_CHANGED'
    else:
        c.write(path, completed)
    return completed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('prepare_evaluation', 'complete_manifest'))
    arguments = parser.parse_args()
    result = prepare_evaluation() if arguments.mode == 'prepare_evaluation' else complete_manifest()
    print(json.dumps(dict(status=result['status'], logical_units=32), ensure_ascii=False))
