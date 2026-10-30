"""Adopt existing workers without restarting their models; original v1 remains immutable."""
import argparse, errno, importlib.util, json, msvcrt, os, shutil, subprocess, sys, time
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from scripts.mamba_flow_fair_confirmation import common as c
V1_SHA = '5e6baa7637add8f956e6f562cc6631eb60c97118d8fe007f4d8d58b75b00039e'
MANIFEST = c.PRIVATE/'PARALLEL_ADOPTION_PRE_HANDOFF.json'
V1_PATH = c.PRIVATE/'parallel_remaining_controller.py'
c.require(c.sha(V1_PATH) == V1_SHA, 'ORIGINAL_V1_CONTROLLER_CHANGED')
spec = importlib.util.spec_from_file_location('immutable_parallel_v1', V1_PATH)
v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
NEW = ['MATR_B0-FAIR_seed42', 'MATR_BatteryMFormer-VIQ-FAIR_seed42']


def lock_held(path):
    c.require(path.exists(), 'EXPECTED_UNIT_LOCK_FILE_MISSING')
    with path.open('r+b') as handle:
        handle.seek(0)
        try: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK): return True
            raise
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1); return False


def authenticate(process, identity):
    c.require(process.pid == identity['pid'] and process.create_time() == identity['create_time']
        and process.cmdline() == identity['cmdline'] and Path(process.cwd()).resolve() == ROOT
        and Path(identity['cwd']).resolve() == ROOT, 'ADOPTED_WORKER_HOST_IDENTITY_CHANGED')


class Adopted:
    def __init__(self, process, name): self.process, self.pid, self.name = process, process.pid, name
    def poll(self):
        if self.process.is_running(): return None
        path = c.PUBLIC/'fits'/(self.name+'.json')
        if not path.exists(): return 1
        receipt = c.read(path); status = c.read(c.PRIVATE/'parallel_worker_status'/(self.name+'.json'))
        return 0 if receipt['status'] == 'COMPLETE' and receipt['lock_sha256'] == v1.LOCK_SHA \
            and status['pid'] == self.pid and status['status'] == 'WORKER_COMPLETE' else 1


def controller(max_workers=4, max_heavy=3):
    c.require(1 <= max_workers <= 4 and 1 <= max_heavy <= min(3, max_workers), 'UNAUTHORIZED_CONCURRENCY')
    manifest = c.read(MANIFEST); identities = manifest['host_processes']
    owners = [p for p in identities if '--controller' in p['cmdline']]
    workers = [p for p in identities if '--worker' in p['cmdline']]
    c.require(len(owners) == 1 and len(workers) == 2, 'EXACT_TWO_WORKER_ADOPTION_REQUIRED')
    former = owners[0]; c.require(not psutil.pid_exists(former['pid']), 'OLD_CONTROLLER_MUST_EXIT_FIRST')
    helper = v1.compatibility(); active = {}; record = dict(status='V2_ADOPTION_STARTING', pid=os.getpid(),
        started_unix=c.now(), script_sha256=c.sha(__file__), original_v1_sha256=V1_SHA,
        adoption_manifest_sha256=c.sha(MANIFEST), max_workers=max_workers, max_heavy=max_heavy,
        adopted_workers=[], completed_workers=[], new_logical_trajectory_limit=12)
    with v1.byte_lock(c.PRIVATE/'PARALLEL_CONTROLLER.lock'):
        with v1.byte_lock(c.PRIVATE/'SINGLE_DRIVER.lock'):
            from scripts.mamba_flow_fair_confirmation import driver
            driver.verify_lock()
            old_live_sha = c.sha(c.PRIVATE/'LIVE_EXECUTION.json'); old_live = c.read(c.PRIVATE/'LIVE_EXECUTION.json')
            c.require(old_live['pid'] == 27116 and old_live['status'] == 'USER_PAUSED_FOR_ROUTING', 'ORIGINAL_LIVE_IDENTITY_CHANGED')
            c.require(not (c.PUBLIC/'SOURCE_SELECTION_SEAL.json').exists() and not (c.PUBLIC/'TARGET_RESULTS.json').exists(), 'TARGET_GATE_ALREADY_OPEN')
            c.require({p.stem for p in (c.PUBLIC/'failures').glob('*.json')} == {v1.HUST}, 'UNEXPECTED_FAILURE_SCOPE')
            old_lease = c.read(v1.LEASE)
            c.require(c.sha(v1.LEASE) == manifest['metadata_files']['PARALLEL_WORKER_LEASE.json']['sha256']
                and old_lease['controller_pid'] == former['pid'] and old_lease['script_sha256'] == V1_SHA, 'OLD_LEASE_CHANGED')
            history = c.PRIVATE/'execution_history'; history.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(v1.LEASE, history/'PARALLEL_WORKER_LEASE_before_v2.json')
            failed_name = 'MATR_B0-FAIR_seed42'; failed_root = c.PRIVATE/'fits'/failed_name
            c.require(not (failed_root/'BEGIN.json').exists() and not list((failed_root/'steps').glob('*.json')), 'IMPORT_FAILURE_ALREADY_CONSUMED_FORMAL_TRAINING')
            failure_log = c.PRIVATE/'parallel_logs'/(failed_name+'.stderr.log')
            expected_log = manifest['metadata_files']['parallel_logs\\'+failed_name+'.stderr.log']['sha256']
            c.require(c.sha(failure_log) == expected_log, 'ORIGINAL_IMPORT_FAILURE_LOG_CHANGED')
            shutil.copyfile(failure_log, history/'MATR_B0_worker51208_import_only_failure.stderr.log')
            for identity in workers:
                name = identity['cmdline'][identity['cmdline'].index('--worker')+1]
                c.require(name in ('ISU_ILCC_BatteryMFormer-VIQ-FAIR_seed42', 'MATR_CPTransformer-VIQ-FAIR_seed42'), 'UNREGISTERED_ADOPTION_UNIT')
                process = psutil.Process(identity['pid']); authenticate(process, identity)
                status = c.read(c.PRIVATE/'parallel_worker_status'/(name+'.json'))
                c.require(status['pid'] == process.pid and status['unit']['name'] == name
                    and status['controller_pid'] == former['pid'], 'WORKER_STATUS_IDENTITY_CHANGED')
                c.require(lock_held(c.PRIVATE/'unit_locks'/(name+'.lock')), 'ADOPTED_UNIT_NOT_EXCLUSIVELY_LOCKED')
                active[name] = dict(process=Adopted(process, name), allocation_ready_path=old_lease['allocation_ready_paths'][name],
                    started_monotonic=time.monotonic()-max(0., time.time()-process.create_time()), adopted=True)
                record['adopted_workers'].append(dict(unit=name, pid=process.pid, create_time=process.create_time(), model_restarted=False))
            current = psutil.Process(os.getpid()); pending = list(NEW)
            for name in pending:
                c.require(not (c.PRIVATE/'fits'/name/'BEGIN.json').exists(), 'NEW_WORKER_UNIT_ALREADY_STARTED')
            ready_paths = {name:str(c.PRIVATE/'parallel_allocation_ready'/(name+'_'+str(current.pid)+'.json')) for name in NEW}
            # Original workers captured their old lease once before training; new workers use v1.worker unchanged.
            c.write(v1.LEASE, dict(controller_pid=current.pid, controller_create_time=current.create_time(),
                controller_cmdline=current.cmdline(), authorized_units=NEW, lock_sha256=v1.LOCK_SHA,
                script_sha256=V1_SHA, global_single_driver_lock_held=True, allocation_ready_paths=ready_paths))
            c.write(c.PUBLIC/'PARALLEL_ADOPTION_APPENDIX.json', dict(status='USER_AUTHORIZED_ENGINEERING_ADOPTION',
                controller_script_sha256=c.sha(__file__), original_v1_sha256=V1_SHA, lock_sha256=v1.LOCK_SHA,
                adopted_existing_models=2, adopted_models_restarted=0, import_only_failures=1,
                import_failure_formal_updates=0, import_failure_BEGIN_created=False,
                new_units=NEW, scientific_fit_unchanged=True, source_target_gate_unchanged=True))
            units = {u['name']:u for u in c.units()}; failed = False
            try:
                while pending or active:
                    for name, item in list(active.items()):
                        code = item['process'].poll()
                        if code is None: continue
                        record['completed_workers'].append(dict(unit=name, pid=item['process'].pid, returncode=code, adopted=item.get('adopted', False)))
                        del active[name]; failed |= code != 0
                    if not failed:
                        for name in list(pending):
                            arm = units[name]['arm']; arms = [units[n]['arm'] for n in active]
                            heavy_count = sum(a != 'B0-FAIR' for a in arms)
                            guarded = heavy_count >= 2 or arm == 'BatteryMFormer-VIQ-FAIR' and arm in arms
                            if guarded and len(arms) < max_workers and heavy_count < max_heavy and not v1.allocations_settled(active): continue
                            resource = (v1.resource_snapshot() if arm != 'B0-FAIR' and guarded
                                and len(arms) < max_workers and heavy_count < max_heavy else None)
                            if not v1.eligible(arm, arms, max_workers, max_heavy, resource): continue
                            with (c.PRIVATE/'parallel_logs'/(name+'.log')).open('ab', buffering=0) as out, \
                                    (c.PRIVATE/'parallel_logs'/(name+'.stderr.log')).open('ab', buffering=0) as err:
                                child = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker', name],
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err, close_fds=True,
                                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
                            active[name] = dict(process=child, started_monotonic=time.monotonic(), allocation_ready_path=ready_paths[name]); pending.remove(name)
                            print('V2_SOURCE_WORKER_STARTED', name, child.pid, 'resource', resource, flush=True)
                    record.update(status='V2_SOURCE_WORKERS_RUNNING', active_workers={n:v['process'].pid for n,v in active.items()},
                        pending_workers=pending, updated_unix=c.now())
                    c.write(c.PRIVATE/'PARALLEL_EXECUTION_V2.json', record)
                    if failed and not active: raise RuntimeError('WORKER_FAILURE_RETAINED_NO_FURTHER_SCHEDULING')
                    if pending or active: time.sleep(5)
                c.require(not failed and not active, 'ACTIVE_OR_FAILED_WORKER_AT_HANDOFF')
                c.require(c.sha(c.PRIVATE/'LIVE_EXECUTION.json') == old_live_sha, 'EXTERNAL_OPERATOR_CHANGED_ORIGINAL_LIVE')
                c.require({p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json')} == set(units), 'ORIGINAL12_BEGIN_REQUIRED')
                for name in units:
                    if name == v1.HUST: continue
                    receipt = c.read(c.PUBLIC/'fits'/(name+'.json'))
                    c.require(receipt['status'] == 'COMPLETE' and receipt['lock_sha256'] == v1.LOCK_SHA, 'OTHER11_NOT_COMPLETE')
                record.update(status='V2_LOCK_HANDOFF_READY', all_workers_exited=True)
                c.write(c.PRIVATE/'PARALLEL_EXECUTION_V2.json', record)
            except BaseException as error:
                record.update(status='V2_CONTROLLER_EXCEPTION', error_type=type(error).__name__, private_error=str(error))
                c.write(c.PRIVATE/'PARALLEL_EXECUTION_V2.json', record)
                while any(item['process'].poll() is None for item in active.values()): time.sleep(5)
                raise
        record.update(status='V2_GLOBAL_LOCK_RELEASED_NO_ACTIVE_WORKERS'); c.write(c.PRIVATE/'PARALLEL_EXECUTION_V2.json', record)
        helper.execute(27116, [v1.HUST])
        record.update(status='COMPLETE_AFTER_ORIGINAL_HUST_RECOVERY_AND_LOCKED_DRIVER', finished_unix=c.now())
        c.write(c.PRIVATE/'PARALLEL_EXECUTION_V2.json', record)


def selftest():
    path = c.PRIVATE/'V2_SYNTHETIC_UNIT_LOCK.lock'
    with v1.byte_lock(path): assert lock_held(path)
    assert not lock_held(path)
    fake = dict(pid=7, create_time=11., cmdline=['FAKE'], cwd=str(ROOT))
    class Process:
        pid=7
        def create_time(self): return 11.
        def cmdline(self): return ['FAKE']
        def cwd(self): return str(ROOT)
    authenticate(Process(), fake)
    try: authenticate(Process(), dict(fake, create_time=12.))
    except RuntimeError: pass
    else: raise AssertionError('IDENTITY_MISMATCH_ACCEPTED')
    proof = dict(status='PASS', checks=4, model_forwards=0, optimizer_attempts=0, real_data_reads=0,
        original_v1_unchanged=c.sha(V1_PATH)==V1_SHA, original_LOCK_unchanged=c.sha(c.LOCK)==v1.LOCK_SHA,
        script_sha256=c.sha(__file__), created_unix=c.now())
    c.write(c.PRIVATE/'PARALLEL_ADOPTION_SELFTEST.json', proof); print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--controller', action='store_true'); parser.add_argument('--worker')
    parser.add_argument('--selftest', action='store_true'); parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--max-heavy', type=int, default=3); args=parser.parse_args()
    if args.selftest: selftest()
    elif args.worker:
        c.require(args.worker in NEW, 'V2_NEW_WORKER_UNIT_NOT_AUTHORIZED'); v1.worker(args.worker)
    elif args.controller: controller(args.max_workers,args.max_heavy)
    else: print('PREPARED_ONLY; no adoption, model, optimizer, or process launch executed.')
