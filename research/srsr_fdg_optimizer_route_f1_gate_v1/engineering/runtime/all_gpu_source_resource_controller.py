"""One further resource-only handoff, retaining the registered source planner."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
PARTIAL_SHA = '1079934a3bfa864fca64dfa94f9b9bca35317590d088319feecfcd7718e3ef1d'
import hashlib
import importlib.util

path = HERE / 'partial_source_resource_controller.py'
if hashlib.sha256(path.read_bytes()).hexdigest() != PARTIAL_SHA:
    raise ValueError('UNCHANGED_REGISTERED_PARTIAL_HELPER_SHA_REQUIRED')
spec = importlib.util.spec_from_file_location('fdg_all_gpu_partial_delegate', path)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
r = p.r
RUNTIME_NAME = 'ALL_GPU_SOURCE_RESOURCE_RUNTIME_SPEC.json'
GPUS = (0, 1, 6, 2, 4, 7, 3, 5)


def runtime(c, frozen, *, register=False):
    original = p.runtime(c, frozen)
    record = dict(original, status='REGISTERED_EIGHT_GPU_RESOURCE_ONLY_HANDOFF',
                  helper_sha256=r.sha(__file__), delegate_partial_helper_sha256=PARTIAL_SHA,
                  previous_coordinator_script='partial_source_resource_controller.py',
                  previous_runtime_spec_sha256=c.sha(c.REPORT / p.RUNTIME_NAME),
                  allowed_gpus=list(GPUS), slots_per_gpu=4,
                  change='same_dependency_ready_source_rows_add_GPU3_and_GPU5_slots',
                  source_ready_ledger_preserved=True, previous_generation_release_required=True,
                  storage_coordinator_adapter='original_107_factory_explicit_new_wrapper_path_and_SHA')
    destination = c.REPORT / RUNTIME_NAME
    if register:
        r.require(not destination.exists(), 'EXISTING_ALL_GPU_REGISTRATION_MUST_NOT_BE_OVERWRITTEN')
        c.write(destination, dict(record, registered_utc=r.utc()))
    else:
        saved = c.read(destination)
        r.require(all(saved.get(key) == value for key, value in record.items()), 'ALL_GPU_RUNTIME_IDENTITY_DIFFERS')
    return record


def released_generation(value):
    r.require(value.get('helper_sha256') == PARTIAL_SHA and value.get('old_coordinator_release'),
              'PREVIOUS_ADOPTED_GENERATION_MUST_HAVE_REAL_CONFIRMED_RELEASE_BEFORE_HANDOFF')
    release = value['old_coordinator_release']
    r.require(release.get('status') == 'OLD_COORDINATOR_EXIT_CONFIRMED_AFTER_TERM_THEN_CONT'
              and release.get('training_workers_signaled') == 0,
              'REAL_PREVIOUS_GENERATION_RELEASE_RECEIPT_REQUIRED')


def execute(root, old_pid):
    r.require(sys.platform == 'linux', 'LINUX_PIDFD_SOURCE_ADOPTION_REQUIRED')
    c, frozen = p.modules(root)
    registration = runtime(c, frozen)
    locking = importlib.import_module('scripts.common_flow_state_encoder_factorial.common')
    with locking.process_lock(c.PRIVATE / 'all_gpu_source_resource_controller.lock'):
        migration_path = c.PRIVATE / 'RESOURCE_MIGRATION.json'
        released_generation(c.read(migration_path))
        parent = p.ScriptParentReference(old_pid, c.ROOT, HERE / 'partial_source_resource_controller.py', PARTIAL_SHA)
        committed = False
        try:
            payload, state, identities, events = r.freeze_snapshot(c, parent)
            r.require(state['lock_sha256'] == registration['lock_sha256'], 'ADOPTED_LOCK_IDENTITY_DIFFERS')
            r.require(Path(sys.executable).resolve() == (Path('/proc') / str(old_pid) / 'exe').resolve(),
                      'NEW_AND_PREVIOUS_COORDINATOR_PYTHON_EXECUTABLES_DIFFER')
            occupied = [(item['gpu'], item['lane']) for item in state['attempts'] if item.get('exit_code') is None]
            r.require(len(occupied) == len(set(occupied)) and all(gpu in GPUS and lane in range(4)
                      for gpu, lane in occupied), 'ALL_ORIGINAL_GPU_LANES_MUST_BE_PRESERVED')
            previous_payload = migration_path.read_bytes()
            released_generation(json.loads(previous_payload))
            migration_id = f"eightgpu_parent{old_pid}_start{parent.identity['start_ticks']}_{time.time_ns()}"
            archive = c.PRIVATE / 'resource_migration' / migration_id
            r.atomic_bytes(archive / 'CONTROLLER.before.json', payload)
            r.atomic_bytes(archive / 'RESOURCE_MIGRATION.before.json', previous_payload)
            migration = dict(status='PREVIOUS_COORDINATOR_STOPPED_WORKERS_UNINTERRUPTED', migration_id=migration_id,
                **{key: registration[key] for key in ('lock_sha256', 'scientific_source_files', 'controller_source', 'controller_source_sha256')},
                helper_sha256=r.sha(__file__), delegate_partial_helper_sha256=PARTIAL_SHA,
                runtime_spec_sha256=c.sha(c.REPORT / RUNTIME_NAME), original_controller_sha256=r.sha_bytes(payload),
                original_controller_snapshot=(archive / 'CONTROLLER.before.json').relative_to(c.ROOT).as_posix(),
                previous_migration_snapshot=(archive / 'RESOURCE_MIGRATION.before.json').relative_to(c.ROOT).as_posix(),
                previous_migration_sha256=r.sha_bytes(previous_payload), previous_coordinator=parent.identity,
                freeze_events=events, active_worker_identities=identities, original_attempts=len(state['attempts']),
                adopted_workers=len(identities), adopted_attempts_appended=0, expanded_gpus=list(GPUS), slots_per_gpu=4,
                training_workers_signaled=0, source_scientific_code_modified=False,
                model_input_loss_sampling_selection_and_update_budgets_changed=False, started_utc=r.utc())
            planner = p.ReadyPlanner(c, frozen)
            r.write(migration_path, migration)
            committed = True
            result = r.coordinate(c, planner, parent, state, identities, GPUS, 4, migration)
            if result['status'] == 'ALL36_PRIMARY_SOURCE_REFITS_COMPLETE':
                planner.require_final_equivalence()
            migration.update(status='EIGHT_GPU_SOURCE_RESOURCE_COORDINATOR_FINISHED', completed_utc=r.utc(),
                             final_controller_status=result['status'], final_attempts=len(result['attempts']))
            r.write(migration_path, migration)
            result['resource_migration_sha256'] = r.sha(migration_path)
            c.write(c.PRIVATE / 'CONTROLLER.json', result)
            return dict(status=result['status'], completed_formal=result['completed_formal'],
                        attempts=len(result['attempts']), training_workers_signaled=0)
        finally:
            if not committed:
                parent.resume()
            parent.close()


def storage_operation(root, operation, coordinator_pids, finisher_pid):
    c, frozen = p.modules(root)
    runtime(c, frozen)
    storage = p.load_file('fdg_all_gpu_original_storage', 'local_checkpoint_storage.py', p.STORAGE_SHA)
    adapted = p.storage_adapter(storage, Path(__file__).resolve(), r.sha(__file__))
    instance = adapted(root)
    if operation == 'status':
        return instance.status()
    r.require(operation == 'restore', 'ONLY_ORIGINAL_DRAINED_OR_QUIESCENT_RESTORE_IS_EXPOSED')
    return instance.transfer(operation, coordinator_pids, finisher_pid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('register', 'adopt', 'storage-status', 'storage-restore'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--adopt-controller-pid', type=int)
    parser.add_argument('--coordinator-pids', type=int, nargs='*', default=[])
    parser.add_argument('--finisher-pid', type=int)
    args = parser.parse_args()
    if args.operation == 'register':
        result = runtime(*p.modules(args.root), register=True)
    elif args.operation == 'adopt':
        r.require(args.adopt_controller_pid is not None, 'EXPLICIT_PREVIOUS_COORDINATOR_PID_REQUIRED')
        result = execute(args.root, args.adopt_controller_pid)
    else:
        result = storage_operation(args.root, args.operation.removeprefix('storage-'), args.coordinator_pids, args.finisher_pid)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
