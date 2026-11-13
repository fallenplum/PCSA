"""Dependency-ready scheduling of the unchanged finite source experiment.

The frozen controller and all neural workers remain byte-identical.  This
adapter removes only the unrelated FedAdam-candidate scheduling barrier.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time


HERE = Path(__file__).resolve().parent
RESOURCE_SHA = 'd05e3b0198f2fc482ce4370effbb311a4e37467af8bbde9461bbe96109d86a40'
STORAGE_SHA = '48a7c1ea995c49af8c3ce75ebbafd580c260978397e4f75604677d2faf21bb2f'
RUNTIME_NAME = 'PARTIAL_SOURCE_RESOURCE_RUNTIME_SPEC.json'


def load_file(name, filename, expected=None):
    path = HERE / filename
    if expected is not None:
        import hashlib
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('REGISTERED_UNCHANGED_ENGINEERING_HELPER_SHA_REQUIRED/' + filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r = load_file('fdg_partial_original_resource', 'resource_controller.py', RESOURCE_SHA)


def row_sha(row):
    return r.sha_bytes(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


class ReadyPlanner:
    """Reuse the original selectors and prove early rows equal their later rows."""

    def __init__(self, common, frozen):
        self.c, self.frozen = common, frozen
        self.path = common.PRIVATE / 'DEPENDENCY_READY_SOURCE_ROWS.json'
        self.ledger = common.read(self.path) if self.path.exists() else dict(
            status='SOURCE_DEPENDENCY_READY_ROWS', lock_sha256=common.sha(common.REPORT / 'EXPERIMENT_LOCK.json'),
            rows={}, target_used_for_selection=False, training_budget_changed=False)
        r.require(self.ledger['lock_sha256'] == common.sha(common.REPORT / 'EXPERIMENT_LOCK.json'),
                  'READY_LEDGER_LOCK_IDENTITY_CHANGED')
        self.read_complete = frozen.read_complete

    def remember(self, item, dependencies):
        name = self.c.unit_name(item)
        proof = dict(row=copy.deepcopy(item), row_sha256=row_sha(item), dependencies=dependencies)
        previous = self.ledger['rows'].get(name)
        if previous is not None:
            r.require(all(previous[key] == value for key, value in proof.items()),
                      'READY_UNIT_ROW_OR_SOURCE_DEPENDENCIES_CHANGED/' + name)
        else:
            self.ledger['rows'][name] = dict(proof, frozen_final_equivalence_verified=False)

    def source_plan(self, choices, done_or_failed):
        pending, pairs = self.frozen.source_plan(choices, done_or_failed)
        canonical = {self.c.unit_name(item): item for item in pending}
        for proxy, formal in pairs:
            canonical[self.c.unit_name(proxy)] = proxy
            canonical[self.c.unit_name(formal)] = formal

        for fold in self.c.FOLDS:
            initial = self.frozen.initial_tuners(fold)
            if not all(done_or_failed(item) for item in initial):
                continue
            candidates = []
            for lr in self.frozen.SGD_LRS:
                group = [item for item in initial if item['arm'] in ('CENT_SGD', 'FEDAVG') and item['lr'] == lr]
                if all(self.read_complete(item) is not None for item in group):
                    candidates.append((sum(self.read_complete(item)['selected_source_score'] for item in group) / 4., lr))
            adam = self.frozen.best_candidate([item for item in initial if item['arm'] == 'CENT_ADAM0'])
            if not candidates or adam is None:
                continue
            _, lr = min(candidates)
            dependencies = {self.c.unit_name(item): self.c.sha(self.c.fit_path(item))
                            for item in initial if self.read_complete(item) is not None}
            selected = [adam if arm == 'CENT_ADAM0' else self.frozen.row(fold, arm, architecture, lr)
                        for arm, architecture in self.c.MAIN_CELLS if arm != 'FEDADAM']
            for original in selected:
                for seed in self.c.SEEDS:
                    proxy = original if seed == 2024 else dict(original, phase='confirm_proxy', seed=seed)
                    self.remember(proxy, dependencies)
                    if not done_or_failed(proxy):
                        pending.append(proxy)
                        continue
                    receipt = self.read_complete(proxy)
                    if receipt is None:
                        continue
                    formal = dict(proxy, phase='formal', selected_round=receipt['best_round'],
                                  source_proxy_receipt_sha256=self.c.sha(self.c.fit_path(proxy)),
                                  source_proxy_unit=self.c.unit_name(proxy))
                    self.remember(formal, dict(dependencies, **{self.c.unit_name(proxy): self.c.sha(self.c.fit_path(proxy))}))
                    pairs.append((proxy, formal))
                    if not done_or_failed(formal):
                        pending.append(formal)

        # Once the original dependency barrier clears, its complete rows are
        # the authority.  Matching the unit name alone is insufficient.
        for name, proof in self.ledger['rows'].items():
            if name in canonical:
                r.require(canonical[name] == proof['row'], 'EARLY_ROW_DIFFERS_FROM_FROZEN_ORIGINAL_PLAN/' + name)
                proof['frozen_final_equivalence_verified'] = True
        unique_pending, unique_pairs = {}, {}
        for item in pending:
            name = self.c.unit_name(item)
            r.require(name not in unique_pending or unique_pending[name] == item, 'SAME_UNIT_DIFFERENT_PENDING_ROW')
            unique_pending[name] = item
        for proxy, formal in pairs:
            name = self.c.unit_name(formal)
            r.require(name not in unique_pairs or unique_pairs[name] == (proxy, formal), 'SAME_UNIT_DIFFERENT_SOURCE_PAIR')
            unique_pairs[name] = (proxy, formal)
        self.ledger['updated_utc'] = r.utc()
        self.c.write(self.path, self.ledger)
        return list(unique_pending.values()), list(unique_pairs.values())

    def require_final_equivalence(self):
        r.require(all(proof['frozen_final_equivalence_verified'] for proof in self.ledger['rows'].values()),
                  'ALL_EARLY_ROWS_MUST_MATCH_LATER_FROZEN_PLAN')


def authenticate_script(pid, root, path, expected_sha):
    before, argv = r.proc_stat(pid), r.argv_for(pid)
    matches = [value for value in argv if Path(value).name == Path(path).name]
    r.require(len(matches) == 1 and '--root' in argv, 'ONE_EXACT_COORDINATOR_SCRIPT_AND_ROOT_ARGUMENT_REQUIRED')
    actual = Path(matches[0])
    if not actual.is_absolute():
        actual = (Path('/proc') / str(pid) / 'cwd').resolve() / actual
    r.require(actual.resolve() == Path(path).resolve() and r.sha(actual) == expected_sha,
              'COORDINATOR_SCRIPT_PATH_OR_SHA_DIFFERS')
    r.require(Path(argv[argv.index('--root') + 1]).resolve() == Path(root).resolve()
              and (Path('/proc') / str(pid) / 'cwd').resolve() == Path(root).resolve(),
              'EXACT_COORDINATOR_PROJECT_ROOT_REQUIRED')
    return before, argv


class ScriptParentReference(r.ParentReference):
    """Same pidfd lifecycle, authenticated against the previous private script."""

    def __init__(self, pid, root, path, expected_sha):
        before, argv = authenticate_script(pid, root, path, expected_sha)
        r.require(r.default_sigterm(pid), 'COORDINATOR_DEFAULT_SIGTERM_REQUIRED')
        self.pid, self.fd = pid, r.pidfd_open(pid)
        after = r.proc_stat(pid)
        if after['start_ticks'] != before['start_ticks']:
            self.close()
            raise ValueError('COORDINATOR_PID_REUSED_DURING_AUTHENTICATION')
        self.identity = dict(after, argv=argv, script_sha256=expected_sha,
                             pidfd_open_backend='python_native' if callable(getattr(os, 'pidfd_open', None)) else 'linux_x86_64_syscall434',
                             pidfd_signal_backend='python_native' if callable(getattr(signal, 'pidfd_send_signal', None)) else 'linux_x86_64_syscall424')
        self.stopped, self.released = False, False


def modules(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    c = importlib.import_module(r.MODULE + '.common')
    frozen = importlib.import_module(r.MODULE + '.controller')
    r.require(c.ROOT.resolve() == root and c.STAGE == r.STAGE, 'EXPLICIT_FROZEN_PROJECT_ROOT_REQUIRED')
    return c, frozen


def runtime(c, frozen, *, register=False):
    proof = r.locked_code_proof(c, frozen)
    drivers = c.read(c.REPORT / 'POST_TRAINING_DRIVER_SPEC.json')['drivers']
    for name, record in drivers.items():
        r.require(r.sha(HERE / name) == record['sha256'], 'REGISTERED_POST_TRAINING_DRIVER_CHANGED')
    record = dict(status='REGISTERED_SOURCE_SCHEDULING_DEPENDENCY_REVISION', **proof,
                  helper_sha256=r.sha(__file__), previous_resource_helper_sha256=RESOURCE_SHA,
                  unchanged_storage_helper_sha256=STORAGE_SHA, registered_driver_sha256=drivers,
                  spec_sha256=c.sha(c.CONFIG / 'SPEC.json'),
                  change='dispatch_non_FedAdam_rows_as_soon_as_their_original_source_dependencies_are_complete',
                  source_choices_not_fabricated=True, original_primary_models=90,
                  original_formal_models=36, original_optimizer_updates_maximum=1368000,
                  source_model_loss_sampling_and_selection_rules_changed=False,
                  target_used_for_design=False, target_used_for_selection=False,
                  storage_coordinator_adapter='explicit_new_script_path_and_SHA_only_original_storage_operations_reused')
    path = c.REPORT / RUNTIME_NAME
    if register:
        r.require(not path.exists(), 'EXISTING_RUNTIME_REGISTRATION_MUST_NOT_BE_OVERWRITTEN')
        c.write(path, dict(record, registered_utc=r.utc()))
    else:
        saved = c.read(path)
        r.require(all(saved.get(key) == value for key, value in record.items()), 'RUNTIME_REGISTRATION_IDENTITY_DIFFERS')
    return record


def execute(root, old_pid, gpus, slots_per_gpu):
    r.require(sys.platform == 'linux', 'LINUX_PIDFD_SOURCE_ADOPTION_REQUIRED')
    c, frozen = modules(root)
    registration = runtime(c, frozen)
    locking = importlib.import_module('scripts.common_flow_state_encoder_factorial.common')
    with locking.process_lock(c.PRIVATE / 'partial_source_resource_controller.lock'):
        parent = ScriptParentReference(old_pid, c.ROOT, HERE / 'resource_controller.py', RESOURCE_SHA)
        committed = False
        try:
            payload, state, identities, events = r.freeze_snapshot(c, parent)
            r.require(state['lock_sha256'] == registration['lock_sha256'], 'ADOPTED_LOCK_IDENTITY_DIFFERS')
            r.require(Path(sys.executable).resolve() == (Path('/proc') / str(old_pid) / 'exe').resolve(),
                      'NEW_AND_PREVIOUS_COORDINATOR_PYTHON_EXECUTABLES_DIFFER')
            occupied = [(item['gpu'], item['lane']) for item in state['attempts'] if item.get('exit_code') is None]
            r.require(len(occupied) == len(set(occupied)) and all(gpu in gpus and lane in range(slots_per_gpu)
                      for gpu, lane in occupied), 'EVERY_EXISTING_WORKER_GPU_LANE_MUST_BE_PRESERVED')
            migration_id = f"partial_parent{old_pid}_start{parent.identity['start_ticks']}_{time.time_ns()}"
            archive = c.PRIVATE / 'resource_migration' / migration_id
            r.atomic_bytes(archive / 'CONTROLLER.before.json', payload)
            previous_path = c.PRIVATE / 'RESOURCE_MIGRATION.json'
            previous_payload = previous_path.read_bytes()
            previous = json.loads(previous_payload)
            r.require(previous.get('old_coordinator_release'), 'PREVIOUS_RESOURCE_GENERATION_MUST_ALREADY_BE_RELEASED')
            r.atomic_bytes(archive / 'RESOURCE_MIGRATION.before.json', previous_payload)
            migration = dict(status='PREVIOUS_COORDINATOR_STOPPED_WORKERS_UNINTERRUPTED', migration_id=migration_id,
                **{key: registration[key] for key in ('lock_sha256', 'scientific_source_files', 'controller_source', 'controller_source_sha256')},
                helper_sha256=r.sha(__file__), runtime_spec_sha256=c.sha(c.REPORT / RUNTIME_NAME),
                original_controller_sha256=r.sha_bytes(payload),
                original_controller_snapshot=(archive / 'CONTROLLER.before.json').relative_to(c.ROOT).as_posix(),
                previous_migration_snapshot=(archive / 'RESOURCE_MIGRATION.before.json').relative_to(c.ROOT).as_posix(),
                previous_migration_sha256=r.sha_bytes(previous_payload), previous_coordinator=parent.identity,
                freeze_events=events, active_worker_identities=identities, original_attempts=len(state['attempts']),
                adopted_workers=len(identities), adopted_attempts_appended=0, expanded_gpus=list(gpus),
                slots_per_gpu=slots_per_gpu, training_workers_signaled=0, source_scientific_code_modified=False,
                model_input_loss_sampling_selection_and_update_budgets_changed=False, started_utc=r.utc())
            planner = ReadyPlanner(c, frozen)
            r.write(c.PRIVATE / 'RESOURCE_MIGRATION.json', migration)
            committed = True
            result = r.coordinate(c, planner, parent, state, identities, gpus, slots_per_gpu, migration)
            if result['status'] == 'ALL36_PRIMARY_SOURCE_REFITS_COMPLETE':
                planner.require_final_equivalence()
            migration.update(status='DEPENDENCY_READY_RESOURCE_COORDINATOR_FINISHED', completed_utc=r.utc(),
                             final_controller_status=result['status'], final_attempts=len(result['attempts']))
            r.write(c.PRIVATE / 'RESOURCE_MIGRATION.json', migration)
            result['resource_migration_sha256'] = r.sha(c.PRIVATE / 'RESOURCE_MIGRATION.json')
            c.write(c.PRIVATE / 'CONTROLLER.json', result)
            return dict(status=result['status'], completed_formal=result['completed_formal'],
                        attempts=len(result['attempts']), training_workers_signaled=0)
        finally:
            if not committed:
                parent.resume()
            parent.close()


def storage_adapter(storage, coordinator_path, coordinator_sha):
    """Bind the alternative script explicitly while reusing original operations."""
    original_reference = storage.ProcessReference

    class ScriptAwareReference(original_reference):
        def __init__(self, pid, role, project_root, pidfd, journal, **kwargs):
            if role != 'coordinator':
                super().__init__(pid, role, project_root, pidfd, journal, **kwargs)
                return
            scripts = kwargs.get('scripts')
            r.require(scripts is not None, 'EXPLICIT_REGISTERED_COORDINATOR_SCRIPT_REQUIRED')
            before, argv = authenticate_script(pid, project_root, scripts[role]['path'], scripts[role]['sha256'])
            self.pid, self.role, self.p, self.journal = pid, role, pidfd, journal
            self.fd = pidfd.pidfd_open(pid)
            after = pidfd.proc_stat(pid)
            if after['start_ticks'] != before['start_ticks']:
                self.close()
                raise ValueError('STORAGE_COORDINATOR_PID_REUSED')
            self.identity = dict(after, argv=argv, role=role)
            self.paused_by_us, self.was_stopped = False, after['state'] in ('T', 't')

    class RegisteredStorage(storage.Storage):
        def scripts(self):
            records = super().scripts()
            records['coordinator'] = dict(path=str(Path(coordinator_path).resolve()), sha256=coordinator_sha)
            return records

    # This freshly loaded private module is confined to this wrapper process.
    # Its original operations, frozen-file checks and storage state stay intact.
    storage.ProcessReference = ScriptAwareReference
    return RegisteredStorage


def storage_operation(root, operation, coordinator_pids, finisher_pid):
    """Explicit script-identity adapter, without changing the registered storage file."""
    c, frozen = modules(root)
    runtime(c, frozen)
    storage = load_file('fdg_partial_unchanged_storage', 'local_checkpoint_storage.py', STORAGE_SHA)
    adapted = storage_adapter(storage, Path(__file__).resolve(), r.sha(__file__))
    instance = adapted(root)
    if operation == 'status':
        return instance.status()
    r.require(operation == 'restore', 'ONLY_ORIGINAL_FINAL_DRAIN_RESTORE_IS_EXPOSED')
    return instance.transfer(operation, coordinator_pids, finisher_pid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('register', 'adopt', 'storage-status', 'storage-restore'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--adopt-controller-pid', type=int)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 6, 2, 4, 7])
    parser.add_argument('--slots-per-gpu', type=int, choices=range(1, 7), default=4)
    parser.add_argument('--coordinator-pids', type=int, nargs='*', default=[])
    parser.add_argument('--finisher-pid', type=int)
    args = parser.parse_args()
    r.require(len(args.gpus) == len(set(args.gpus)) and all(gpu >= 0 for gpu in args.gpus), 'UNIQUE_VALID_GPU_LIST_REQUIRED')
    if args.operation == 'register':
        result = runtime(*modules(args.root), register=True)
    elif args.operation == 'adopt':
        r.require(args.adopt_controller_pid is not None, 'EXPLICIT_PREVIOUS_COORDINATOR_PID_REQUIRED')
        result = execute(args.root, args.adopt_controller_pid, args.gpus, args.slots_per_gpu)
    else:
        result = storage_operation(args.root, args.operation.removeprefix('storage-'), args.coordinator_pids, args.finisher_pid)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
