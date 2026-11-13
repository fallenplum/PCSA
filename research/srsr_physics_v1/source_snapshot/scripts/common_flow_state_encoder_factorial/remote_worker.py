"""Hash-bound Linux scheduling for the registered source migration.

The caller supplies an immutable migration-plan SHA. Source mode executes only
the fourteen registered remote trajectories. Evaluation needs a separate,
explicit unit list and the authenticated global twenty-four-source seal.
"""
from pathlib import Path, PurePosixPath
import argparse
import csv
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

import psutil
from . import common as c

MODULE = 'scripts.common_flow_state_encoder_factorial.'
PUBLIC_STATUS = c.PUBLIC / 'REMOTE_WORKER_STATUS.json'
DEFAULT_POLICY = dict(maximum_workers=4, workers_per_physical_gpu=1,
    minimum_free_gpu_MiB=4096, minimum_available_host_bytes=8 * 2**30,
    minimum_free_disk_bytes=8 * 2**30, launch_spacing_seconds=2, poll_seconds=2)


def require(condition, code):
    if not condition:
        raise AssertionError(code)


def digest(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'SHA256_REQUIRED')


def relative_path(text):
    require(isinstance(text, str) and '\\' not in text and ':' not in text, 'RELATIVE_PATH_REQUIRED')
    relative = PurePosixPath(text)
    require(not relative.is_absolute() and '..' not in relative.parts
            and text == relative.as_posix(), 'RELATIVE_PATH_REQUIRED')
    path = (c.ROOT / Path(relative.as_posix())).resolve()
    require(path.is_relative_to(c.ROOT.resolve()), 'PLAN_PATH_OUTSIDE_ROOT')
    return path


def runtime_versions():
    versions = dict(python=platform.python_version(), implementation=platform.python_implementation(),
        system=platform.system(), machine=platform.machine())
    for package in ('torch', 'numpy', 'psutil'):
        versions[package] = importlib.metadata.version(package)
    return versions


def policy_from(plan):
    configured = plan.get('resource_policy', {})
    require(isinstance(configured, dict), 'RESOURCE_POLICY_MAPPING_REQUIRED')
    require(set(configured) <= set(DEFAULT_POLICY), 'UNREGISTERED_RESOURCE_POLICY_FIELD')
    policy = dict(DEFAULT_POLICY, **configured)
    require(type(policy['maximum_workers']) is int and 1 <= policy['maximum_workers'] <= 4,
            'MAXIMUM_FOUR_REMOTE_WORKERS')
    require(policy['workers_per_physical_gpu'] == 1, 'ONE_OWN_WORKER_PER_PHYSICAL_GPU')
    for key in ('minimum_free_gpu_MiB', 'minimum_available_host_bytes', 'minimum_free_disk_bytes'):
        require(type(policy[key]) is int and policy[key] >= DEFAULT_POLICY[key], 'RESOURCE_MINIMUM_CANNOT_BE_WEAKENED')
    require(type(policy['launch_spacing_seconds']) in (int, float)
            and 0 <= policy['launch_spacing_seconds'] <= 60, 'INVALID_LAUNCH_SPACING')
    require(type(policy['poll_seconds']) in (int, float)
            and 1 <= policy['poll_seconds'] <= 60, 'INVALID_POLL_PERIOD')
    return policy


def registered_units(rows, registry):
    require(isinstance(rows, list), 'REGISTERED_UNIT_LIST_REQUIRED')
    output = []
    for unit in rows:
        require(isinstance(unit, dict) and unit.get('name') in registry
                and unit == registry[unit['name']], 'PLAN_UNIT_DIFFERS_FROM_FROZEN_REGISTRY')
        output.append(unit)
    require(len({unit['name'] for unit in output}) == len(output), 'DUPLICATE_PLAN_UNIT')
    return output


def source_receipt(unit):
    return c.PUBLIC / 'fits' / (unit['name'] + '.json')


def selected_source_identity(unit, checkpoint_sha, validation_sha, require_weight):
    digest(checkpoint_sha)
    digest(validation_sha)
    if unit['action'] == 'reuse':
        row = c.read(c.PUBLIC / 'REUSE_AUTHENTICATION.json')[unit['name']]
        require(row['selected_checkpoint_sha256'] == checkpoint_sha
                and row['source_archive_sha256'] == validation_sha, 'REUSED_SELECTED_SOURCE_IDENTITY')
        return
    receipt = c.read(source_receipt(unit))
    require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
            and receipt['selected_checkpoint_sha256'] == checkpoint_sha
            and receipt['validation_archive_sha256'] == validation_sha, 'SELECTED_SOURCE_RECEIPT_IDENTITY')
    if require_weight:
        root = c.PRIVATE / 'fits' / unit['name']
        require(c.sha(root / 'selected.pt') == checkpoint_sha, 'SELECTED_SOURCE_WEIGHT_SHA')
        require(c.sha(root / 'source_validation.npz') == validation_sha, 'SELECTED_SOURCE_VALIDATION_SHA')


def verify_runtime_entry(plan):
    entry_path = c.ROOT / 'scripts/common_flow_state_encoder_factorial/runtime_entry.py'
    digest(plan['runtime_entry_sha256'])
    require(c.sha(entry_path) == plan['runtime_entry_sha256'], 'RUNTIME_ENTRY_SOURCE_SHA')
    initializer_root = c.PRIVATE / 'initializations'
    manifest_path = initializer_root / 'pooled_projection_manifest.json'
    digest(plan['pooled_projection_manifest_sha256'])
    require(c.sha(manifest_path) == plan['pooled_projection_manifest_sha256'], 'POOLED_PROJECTION_MANIFEST_SHA')
    manifest = c.read(manifest_path)
    require(manifest['format'] == 'pcsa_common_flow_untrained_pooled_projection_initializers_v1'
            and manifest['status'] == 'AUTHENTICATED_UNTRAINED_LOCAL_CPU_PROJECTIONS'
            and manifest['lock_sha256'] == plan['original_lock_sha256']
            and manifest['initialization_key'] == 'common_flow_state_encoder_pooled_r16_width40_v1'
            and manifest['untrained'] is True, 'POOLED_PROJECTION_MANIFEST_IDENTITY')
    hashes = plan['pooled_projection_archive_sha256']
    require(isinstance(hashes, dict) and set(hashes) == {'3407', '2024'}
            and set(manifest['entries']) == set(hashes), 'POOLED_PROJECTION_TWO_REGISTERED_SEEDS')
    for seed, expected_sha in hashes.items():
        digest(expected_sha)
        record = manifest['entries'][seed]
        filename = 'pooled_projection_seed' + seed + '.pt'
        require(record['file'] == filename and record['parameters'] == 5816
                and record['archive_sha256'] == expected_sha, 'POOLED_PROJECTION_ARCHIVE_IDENTITY')
        require(c.sha(initializer_root / filename) == expected_sha, 'POOLED_PROJECTION_ARCHIVE_SHA')


def load_plan(path, expected_sha, mode):
    digest(expected_sha)
    require(c.sha(path) == expected_sha, 'MIGRATION_PLAN_SHA_CHANGED')
    plan = c.read(path)
    require(plan['original_lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), 'MIGRATION_ORIGINAL_LOCK_SHA')
    require(plan['remote_worker_sha256'] == c.sha(Path(__file__)), 'REMOTE_WORKER_SOURCE_SHA')
    c.verify_lock()
    verify_runtime_entry(plan)
    registry = {unit['name']: unit for unit in c.units()}
    remote = registered_units(plan['remote_source_units'], registry)
    local = registered_units(plan['local_source_completed'], registry)
    expected_new = {name for name, unit in registry.items() if unit['action'] == 'new_train'}
    require(len(remote) == 14 and len(local) == 10
            and {unit['name'] for unit in remote}.isdisjoint({unit['name'] for unit in local})
            and {unit['name'] for unit in remote + local} == expected_new,
            'SOURCE_MIGRATION_MUST_PARTITION_ORIGINAL_24_AS_14_AND_10')
    local_hashes = plan['local_source_receipt_sha256']
    require(set(local_hashes) == {unit['name'] for unit in local}, 'LOCAL_SOURCE_RECEIPT_HASH_SET')
    for unit in local:
        require(c.sha(source_receipt(unit)) == local_hashes[unit['name']], 'LOCAL_COMPLETED_SOURCE_RECEIPT_SHA')
        receipt = c.read(source_receipt(unit))
        require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                and receipt['lock_sha256'] == plan['original_lock_sha256'], 'LOCAL_COMPLETED_SOURCE_IDENTITY')
    acceptance_path = relative_path(plan['platform_acceptance_relative_path'])
    digest(plan['platform_acceptance_sha256'])
    require(c.sha(acceptance_path) == plan['platform_acceptance_sha256'], 'REMOTE_PLATFORM_ACCEPTANCE_SHA')
    require(c.read(acceptance_path)['status'] == 'PASS', 'REMOTE_PLATFORM_ACCEPTANCE_REQUIRED')
    locations = plan['evaluation_locations']
    require(isinstance(locations, dict) and set(locations) == set(registry), 'EVALUATION_LOCATION_REGISTRY')
    if mode == 'source':
        # No global source seal is created here. The local broker authenticates
        # all twenty-four completed trajectories before allowing target work.
        return plan, remote, local, policy_from(plan)
    c.verify_source_seal()
    require(plan['global_source_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
            'EVALUATION_GLOBAL_SOURCE_SEAL_SHA')
    digest(plan['source_plan_sha256'])
    source_completion = c.read(c.PRIVATE / 'REMOTE_WORKER_COMPLETE_source.json')
    require(source_completion['status'] == 'REMOTE_SOURCE_SELECTIONS_COMPLETE'
            and source_completion['plan_sha256'] == plan['source_plan_sha256']
            and source_completion['original_lock_sha256'] == plan['original_lock_sha256']
            and source_completion['assigned_units'] == 14, 'COMPLETED_REMOTE_SOURCE_PLAN_IDENTITY')
    requested = registered_units(plan['remote_evaluation_units'], registry)
    require(bool(requested), 'EXPLICIT_REMOTE_EVALUATION_UNITS_REQUIRED')
    for unit in requested:
        location = locations[unit['name']]
        require(isinstance(location, dict) and location['evaluation_origin'] == 'remote', 'REMOTE_EVALUATION_ORIGIN_REQUIRED')
        selected_source_identity(unit, location['selected_checkpoint_sha256'],
            location['source_validation_archive_sha256'], require_weight=unit['action'] != 'reuse')
    return plan, requested, local, policy_from(plan)


def gpu_cards():
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,name,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True, timeout=20)
    rows = []
    for record in csv.reader(io.StringIO(output)):
        require(len(record) == 5, 'UNEXPECTED_GPU_TELEMETRY_SCHEMA')
        index, uuid, model, free, utilization = [item.strip() for item in record]
        rows.append(dict(index=int(index), uuid=uuid, model=model,
            free_MiB=int(free), utilization_percent=int(utilization)))
    require(bool(rows) and len({row['uuid'] for row in rows}) == len(rows), 'GPU_PHYSICAL_IDENTITIES_REQUIRED')
    require(all(row['index'] >= 0 and row['free_MiB'] >= 0
                and 0 <= row['utilization_percent'] <= 100 for row in rows), 'INVALID_GPU_TELEMETRY_VALUES')
    return rows


def choose_card(cards, running, policy):
    if len(running) >= policy['maximum_workers']:
        return None
    occupied = {job['card']['uuid'] for job in running.values()}
    available = [card for card in cards if card['uuid'] not in occupied
                 and card['free_MiB'] >= policy['minimum_free_gpu_MiB']]
    available.sort(key=lambda card: (card['utilization_percent'], -card['free_MiB'], card['index']))
    return available[0] if available else None


def resources_ready(running, policy):
    if len(running) >= policy['maximum_workers']:
        return None
    if psutil.virtual_memory().available < policy['minimum_available_host_bytes']:
        return None
    if min(shutil.disk_usage(c.ROOT).free, shutil.disk_usage(c.PRIVATE).free) < policy['minimum_free_disk_bytes']:
        return None
    return choose_card(gpu_cards(), running, policy)


def refuse_orphan_workers(allowed_pids=()):
    for process in psutil.process_iter(['pid', 'cmdline']):
        try:
            if process.info['pid'] in allowed_pids:
                continue
            command = process.info['cmdline'] or []
            if not any(module in command for module in
                       (MODULE + 'train', MODULE + 'evaluate', MODULE + 'runtime_entry')):
                continue
            if Path(process.cwd()).resolve() == c.ROOT.resolve():
                raise RuntimeError('LIVE_SCIENTIFIC_WORKER_REQUIRES_OPERATOR_RECONCILIATION')
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            raise RuntimeError('REGISTERED_WORKER_IDENTITY_NOT_READABLE') from None


def completed(unit, mode, lock_sha, verify_core=False):
    path = source_receipt(unit) if mode == 'source' else c.PUBLIC / 'evaluation_receipts' / (unit['name'] + '.json')
    if not path.exists():
        return False
    receipt = c.read(path)
    require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
            and receipt['lock_sha256'] == lock_sha, 'COMPLETED_REMOTE_RECEIPT_IDENTITY')
    if mode == 'source':
        require(0 < receipt['successful_updates'] <= 4000, 'SOURCE_SUCCESSFUL_UPDATE_CAP')
        if verify_core:
            root = c.PRIVATE / 'fits' / unit['name']
            for name, key in (('selected.pt', 'selected_checkpoint_sha256'),
                              ('last.pt', 'resume_checkpoint_sha256'),
                              ('history.json', 'history_sha256'),
                              ('source_validation.npz', 'validation_archive_sha256')):
                require(c.sha(root / name) == receipt[key], 'COMPLETED_REMOTE_SOURCE_CORE_SHA')
    elif verify_core:
        c.verify_source_seal()
        require(receipt['source_selection_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
                'COMPLETED_REMOTE_EVALUATION_SEAL_SHA')
        for role in ('source', 'target'):
            require(c.sha(c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz'))
                    == receipt['outputs'][role]['archive_sha256'], 'COMPLETED_REMOTE_EVALUATION_ARCHIVE_SHA')
    return True


def publish_status(mode, plan_sha, assigned, finished, running, failures, runtime, status):
    models = sorted({job['card']['model'] for job in running.values()})
    value = dict(status=status, mode=mode, plan_sha256=plan_sha,
        worker_source_sha256=c.sha(Path(__file__)), runtime=runtime, gpu_models=models,
        assigned_units=len(assigned), completed_units=sorted(finished),
        active_units=sorted(running), failed_units=sorted(failures),
        remaining_units=len(assigned)-len(finished)-len(running)-len(failures),
        server_git_operations=0, scientific_source_files_changed=False)
    c.write(PUBLIC_STATUS, value)


def run(path, expected_sha, mode):
    require(os.name == 'posix' and platform.system() == 'Linux', 'LINUX_REMOTE_RUNTIME_REQUIRED')
    require(sys.version_info[:2] == (3, 11), 'ACCEPTED_PYTHON311_RUNTIME_REQUIRED')
    plan, assigned, local, policy = load_plan(path, expected_sha, mode)
    runtime = runtime_versions()
    lock_sha = plan['original_lock_sha256']
    event_path = c.PRIVATE / ('REMOTE_SCHEDULER_EVENTS_' + mode + '.json')
    events = c.read(event_path) if event_path.exists() else []
    with c.process_lock(c.PRIVATE / 'DRIVER_LOCK'):
        refuse_orphan_workers()
        finished = {unit['name'] for unit in assigned if completed(unit, mode, lock_sha, verify_core=True)}
        queue = [unit for unit in assigned if unit['name'] not in finished]
        running, failures = {}, set()
        last_launch, last_status, last_telemetry_error = 0., 0., 0.
        while queue or running:
            require(c.sha(path) == expected_sha, 'ACTIVE_MIGRATION_PLAN_CHANGED')
            for name, job in list(running.items()):
                code = job['process'].poll()
                if code is None:
                    continue
                job['log'].close()
                verification_error = None
                try:
                    success = code == 0 and completed(job['unit'], mode, lock_sha, verify_core=True)
                except Exception as error:
                    success = False
                    verification_error = type(error).__name__
                events.append(dict(event='EXIT', mode=mode, unit=name, pid=job['process'].pid,
                    physical_gpu_index=job['card']['index'], gpu_uuid=job['card']['uuid'],
                    returncode=code, receipt_COMPLETE=success, unix=time.time(), plan_sha256=expected_sha))
                c.write(event_path, events)
                metadata = c.read(job['metadata_path'])
                metadata.update(status='COMPLETE' if success else 'FAILED_RETAINED', returncode=code,
                    completed_unix=time.time(), verification_error=verification_error)
                c.write(job['metadata_path'], metadata)
                public_metadata = c.read(job['public_metadata_path'])
                public_metadata.update(status=metadata['status'], verification_error=verification_error)
                c.write(job['public_metadata_path'], public_metadata)
                if success:
                    finished.add(name)
                    print('REMOTE_UNIT_COMPLETE', mode, name, flush=True)
                else:
                    failures.add(name)
                    print('REMOTE_UNIT_FAILED_RETAINED', mode, name, flush=True)
                del running[name]
            if failures:
                if not running:
                    break
            elif queue and time.time()-last_launch >= policy['launch_spacing_seconds']:
                try:
                    card = resources_ready(running, policy)
                except (OSError, subprocess.SubprocessError) as error:
                    card = None
                    if time.time()-last_telemetry_error >= 60:
                        events.append(dict(event='RESOURCE_TELEMETRY_UNAVAILABLE', mode=mode,
                            exception_type=type(error).__name__, unix=time.time(), plan_sha256=expected_sha))
                        c.write(event_path, events)
                        last_telemetry_error = time.time()
                if card is not None:
                    refuse_orphan_workers({job['process'].pid for job in running.values()})
                    # All existing owned workers remain in this controller's
                    # bounded map. Never terminate an external process.
                    unit = queue.pop(0)
                    name = unit['name']
                    log_path = c.PRIVATE / 'logs' / (name + '_remote_' + mode + '.log')
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = log_path.open('ab', buffering=0)
                    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=card['uuid'],
                        CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONPATH=str(c.ROOT),
                        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1', PYTHONUTF8='1')
                    entry_mode = 'train' if mode == 'source' else 'evaluate'
                    process = subprocess.Popen([sys.executable, '-u', '-m', MODULE + 'runtime_entry',
                        '--mode', entry_mode, '--unit-json', json.dumps(unit)],
                        cwd=c.ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True)
                    metadata_path = c.PRIVATE / 'runtime_metadata' / (name + '_' + mode + '_' + str(process.pid) + '.json')
                    public_metadata_path = c.PUBLIC / 'remote_runtime_receipts' / (name + '_' + mode + '.json')
                    running[name] = dict(process=process, log=log, unit=unit, card=card,
                        metadata_path=metadata_path, public_metadata_path=public_metadata_path)
                    c.write(metadata_path, dict(status='STARTED', unit=unit, mode=mode,
                        pid=process.pid, physical_gpu_index=card['index'], gpu_uuid=card['uuid'],
                        gpu_model=card['model'], python_executable=sys.executable,
                        runtime=runtime, environment={key: environment[key] for key in
                            ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'PYTHONPATH', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                        started_unix=time.time(), plan_sha256=expected_sha, original_lock_sha256=lock_sha))
                    c.write(public_metadata_path, dict(status='STARTED', unit=unit, mode=mode,
                        gpu_model=card['model'], runtime=runtime, plan_sha256=expected_sha,
                        original_lock_sha256=lock_sha, worker_source_sha256=c.sha(Path(__file__)),
                        runtime_entry_sha256=plan['runtime_entry_sha256'],
                        pooled_projection_manifest_sha256=plan['pooled_projection_manifest_sha256']))
                    events.append(dict(event='START', mode=mode, unit=name, pid=process.pid,
                        physical_gpu_index=card['index'], gpu_uuid=card['uuid'],
                        gpu_model=card['model'], free_gpu_MiB=card['free_MiB'],
                        utilization_percent=card['utilization_percent'], unix=time.time(), plan_sha256=expected_sha))
                    c.write(event_path, events)
                    last_launch = time.time()
            if time.time()-last_status >= 15:
                publish_status(mode, expected_sha, assigned, finished, running, failures, runtime,
                    'DRAINING_ACTIVE_AFTER_FAILURE' if failures else 'REMOTE_SOURCE_RUNNING' if mode == 'source' else 'REMOTE_EVALUATION_RUNNING')
                last_status = time.time()
            time.sleep(policy['poll_seconds'])
        state = 'FAILED_RETAINED_UNSTARTED_PRESERVED' if failures else 'REMOTE_SOURCE_SELECTIONS_COMPLETE' if mode == 'source' else 'REMOTE_EVALUATION_UNITS_COMPLETE'
        publish_status(mode, expected_sha, assigned, finished, {}, failures, runtime, state)
        if failures:
            raise RuntimeError('REMOTE_WORKERS_FAILED;UNSTARTED_UNITS_PRESERVED')
        require(len(finished) == len(assigned), 'REMOTE_ASSIGNED_UNITS_INCOMPLETE')
        if mode == 'source':
            total = sum(c.read(source_receipt(unit))['successful_updates'] for unit in assigned + local)
            require(total <= 96000, 'GLOBAL_ORIGINAL_24_UPDATE_CAP')
        c.write(c.PRIVATE / ('REMOTE_WORKER_COMPLETE_' + mode + '.json'), dict(status=state,
            mode=mode, plan_sha256=expected_sha, original_lock_sha256=lock_sha,
            assigned_units=len(assigned), completed_units=sorted(finished),
            global_source_seal_created_by_worker=False, server_git_operations=0))
        print(state, len(finished), flush=True)


def selftest():
    from unittest.mock import patch
    policy = policy_from({})
    cards = [dict(index=number, uuid='synthetic-' + str(number), model='synthetic_GPU',
        free_MiB=6000 + number, utilization_percent=100-number) for number in range(8)]
    selected = choose_card(cards, {}, policy)
    require(selected['index'] == 7, 'SHARED_BUSY_GPU_MUST_BE_ELIGIBLE')
    running = {'synthetic_unit': dict(card=selected)}
    require(choose_card(cards, running, policy)['index'] == 6, 'ONE_OWN_WORKER_PER_PHYSICAL_GPU')
    require(choose_card(cards, {str(i): dict(card=cards[i]) for i in range(4)}, policy) is None,
            'GLOBAL_FOUR_WORKER_CAP')
    require(choose_card([dict(cards[0], free_MiB=4095)], {}, policy) is None, 'GPU_FREE_MEMORY_GATE')
    try:
        policy_from(dict(resource_policy=dict(maximum_workers=5)))
    except AssertionError:
        pass
    else:
        raise AssertionError('WORKER_BUDGET_WEAKENING_ACCEPTED')
    for unsafe in ('../private.json', '/outside_fixture/private.json', 'part:component', 'nested\\private.json'):
        try:
            relative_path(unsafe)
        except AssertionError:
            pass
        else:
            raise AssertionError('UNSAFE_PLAN_RELATIVE_PATH_ACCEPTED')
    require(relative_path('results/synthetic.json') == (c.ROOT / 'results/synthetic.json').resolve(),
            'VALID_PLAN_RELATIVE_PATH_REJECTED')
    fake_sha = '0' * 64
    manifest = dict(format='pcsa_common_flow_untrained_pooled_projection_initializers_v1',
        status='AUTHENTICATED_UNTRAINED_LOCAL_CPU_PROJECTIONS', lock_sha256=fake_sha,
        initialization_key='common_flow_state_encoder_pooled_r16_width40_v1', untrained=True,
        entries={seed: dict(file='pooled_projection_seed' + seed + '.pt', parameters=5816,
            archive_sha256=fake_sha) for seed in ('3407', '2024')})
    plan = dict(runtime_entry_sha256=fake_sha, pooled_projection_manifest_sha256=fake_sha,
        original_lock_sha256=fake_sha, pooled_projection_archive_sha256={seed: fake_sha for seed in ('3407', '2024')})
    with patch.object(c, 'sha', return_value=fake_sha), patch.object(c, 'read', return_value=manifest):
        verify_runtime_entry(plan)
        for invalid in (dict(manifest, untrained=False), dict(manifest, entries={'3407': manifest['entries']['3407']})):
            with patch.object(c, 'read', return_value=invalid):
                try:
                    verify_runtime_entry(plan)
                except AssertionError:
                    pass
                else:
                    raise AssertionError('UNAUTHENTICATED_PROJECTION_MANIFEST_ACCEPTED')
    print('REMOTE_WORKER_SYNTHETIC_POLICY_PASS 13_CASES;TRAINING_0;TARGET_ARRAY_READS_0', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan')
    parser.add_argument('--plan-sha256')
    parser.add_argument('--mode', choices=('source', 'evaluate'), default='source')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    require(args.plan and args.plan_sha256, 'IMMUTABLE_PLAN_AND_SHA_REQUIRED')
    run(Path(args.plan), args.plan_sha256, args.mode)


if __name__ == '__main__':
    main()
