"""Private operational scheduler. Frozen fit, objectives, data and LOCK remain unchanged."""
import argparse, contextlib, ctypes, importlib.util, json, msvcrt, os, shutil
import subprocess, sys, time, traceback
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.mamba_flow_fair_confirmation import common as c
LOCK_SHA = 'db0530e2daac9999279ad2965447c9c9bf2d73d6a909fb362d3f7deb26938594'
WRAPPER_SHA = '9a081d3009092d077065966a3041c0e0fff8e9031fce802541d388c8a03af8eb'
HUST = 'HUST_B0-FAIR_seed42'
PENDING = ['ISU_ILCC_BatteryMFormer-VIQ-FAIR_seed42', 'MATR_CPTransformer-VIQ-FAIR_seed42',
    'MATR_B0-FAIR_seed42', 'MATR_BatteryMFormer-VIQ-FAIR_seed42']
LEASE = c.PRIVATE/'PARALLEL_WORKER_LEASE.json'


@contextlib.contextmanager
def byte_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+b'); handle.seek(0)
    if not handle.read(1): handle.write(b'0'); handle.flush()
    handle.seek(0)
    try: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except BaseException: handle.close(); raise
    try: yield handle
    finally:
        handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1); handle.close()


def compatibility():
    path = c.PRIVATE/'recover_telemetry_io.py'
    c.require(c.sha(path) == WRAPPER_SHA and c.sha(c.LOCK) == LOCK_SHA, 'FROZEN_COMPATIBILITY_OR_LOCK_CHANGED')
    spec = importlib.util.spec_from_file_location('tested_status_io_compatibility', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def resource_snapshot():
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=10)
    c.require(result.returncode == 0, 'GPU_RESOURCE_TELEMETRY_UNAVAILABLE')
    return dict(gpu_free_MiB=float(result.stdout.strip().splitlines()[0]),
        host_available_MiB=psutil.virtual_memory().available/2**20,
        disk_free_GiB=shutil.disk_usage(ROOT.anchor).free/2**30)


def eligible(arm, active_arms, max_workers, max_heavy, resource=None):
    heavy = arm != 'B0-FAIR'; active_heavy = sum(a != 'B0-FAIR' for a in active_arms)
    if len(active_arms) >= max_workers or heavy and active_heavy >= max_heavy: return False
    if heavy and (active_heavy >= 2 or arm == 'BatteryMFormer-VIQ-FAIR' and arm in active_arms):
        if resource is None: return False
        reserve = 822083584/2**20 + 256.  # observed BMF reservation plus context allowance
        return (arm == 'BatteryMFormer-VIQ-FAIR' and resource['gpu_free_MiB'] >= 2048
            and resource['gpu_free_MiB']-reserve >= 1024
            and resource['host_available_MiB'] >= 4096 and resource['disk_free_GiB'] >= 20)
    return True


def allocations_settled(active, now=None, exists=lambda p: Path(p).exists()):
    now = time.monotonic() if now is None else now
    return all(now-item['started_monotonic'] >= 30 and exists(item['allocation_ready_path'])
        for item in active.values())


def worker(name):
    c.require(name in PENDING, 'WORKER_NOT_AUTHORIZED_FOR_UNIT')
    lease = c.read(LEASE); owner = psutil.Process(lease['controller_pid'])
    c.require(owner.create_time() == lease['controller_create_time'] and owner.cmdline() == lease['controller_cmdline']
        and Path(owner.cwd()).resolve() == ROOT and name in lease['authorized_units']
        and lease['lock_sha256'] == LOCK_SHA and lease['script_sha256'] == c.sha(__file__), 'CONTROLLER_LEASE_IDENTITY_CHANGED')
    unit = next(u for u in c.units() if u['name'] == name)
    with byte_lock(c.PRIVATE/'unit_locks'/(name+'.lock')):
        from scripts.mamba_flow_fair_confirmation import driver, data, train
        driver.verify_lock(); driver.settings(); original_write = c.write
        helper = compatibility()
        c.write, events = helper.telemetry_writer(original_write, c.PUBLIC/'RUN_STATUS.json', c.PRIVATE/'telemetry_io_incidents')
        status = dict(status='WORKER_RUNNING', unit=unit, pid=os.getpid(), controller_pid=owner.pid,
            started_unix=c.now(), original_fit_called=True, scientific_code_changed=False)
        destination = c.PRIVATE/'parallel_worker_status'/(name+'.json')
        c.write(destination, status)
        try:
            tr, va = data.load(unit['fold'], 'train'), data.load(unit['fold'], 'val')
            allocation_ready = False
            def on_step(u, row):
                nonlocal allocation_ready
                if not allocation_ready and row['gradient_finite']:
                    step_path = c.PRIVATE/'fits'/name/'steps'/f"attempt_{row['attempt']:06d}.json"
                    c.write(lease['allocation_ready_paths'][name], dict(unit=name, controller_pid=owner.pid,
                        worker_pid=os.getpid(), successful_attempt=row['attempt'], optimizer_updates=row['optimizer_updates'],
                        gradient_finite=True, closed_step_sha256=c.sha(step_path), recorded_unix=c.now()))
                    allocation_ready = True
            def on_validation(u, row):
                status.update(last_validation_update=row['update'], attempts=row['optimizer_attempts'],
                    successful_updates=row['optimizer_updates'], updated_unix=c.now())
                c.write(destination, status)
            receipt = train.fit(unit, tr, va, LOCK_SHA, on_validation=on_validation, on_step=on_step)
            c.require(receipt['status'] == 'COMPLETE', 'WORKER_RETURNED_INCOMPLETE_RECEIPT')
            status.update(status='WORKER_COMPLETE', finished_unix=c.now(), receipt_sha256=c.sha(c.PUBLIC/'fits'/(name+'.json')))
            c.write(destination, status)
        except BaseException as error:
            status.update(status='WORKER_FAILED_RETAINED', error_type=type(error).__name__,
                private_error=str(error), traceback=traceback.format_exc(), finished_unix=c.now())
            c.write(destination, status)
            c.write(c.PRIVATE/'failures'/(name+'.json'), dict(unit=unit, error=str(error), traceback=status['traceback'], fresh_restart_not_authorized=True))
            c.write(c.PUBLIC/'failures'/(name+'.json'), dict(unit=unit, status='FAILED_RETAINED', error_type=type(error).__name__))
            raise
        finally: c.write = original_write


def controller(max_workers, max_heavy):
    c.require(1 <= max_workers <= 4 and 1 <= max_heavy <= min(3, max_workers), 'UNAUTHORIZED_CONCURRENCY')
    with byte_lock(c.PRIVATE/'PARALLEL_CONTROLLER.lock'):
        helper = compatibility()
        c.require(not psutil.pid_exists(27116) and not psutil.pid_exists(48532), 'OLD_DRIVER_OR_QUEUE_STILL_ALIVE')
        old_live = c.read(c.PRIVATE/'LIVE_EXECUTION.json'); old_live_sha = c.sha(c.PRIVATE/'LIVE_EXECUTION.json')
        c.require(old_live['pid'] == 27116 and old_live['status'] == 'USER_PAUSED_FOR_ROUTING', 'EXPECTED_PAUSE_IDENTITY_REQUIRED')
        for process in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                if process.pid == os.getpid() or process.info['name'].lower() not in ('python.exe', 'pythonw.exe'): continue
                args = process.info['cmdline'] or []
                c.require(not any('parallel_remaining_controller.py' in a or 'wait_telemetry_recovery' in a
                    or 'recover_telemetry_io.py' in a for a in args), 'ANOTHER_WORKER_CONTROLLER_OR_RECOVERY_ALREADY_RUNNING')
            except (psutil.NoSuchProcess, psutil.AccessDenied): continue
        record = dict(status='PARALLEL_CONTROLLER_STARTING', pid=os.getpid(), started_unix=c.now(),
            script_sha256=c.sha(__file__), lock_sha256=LOCK_SHA, max_workers=max_workers, max_heavy=max_heavy,
            original_live_sha256=old_live_sha, active_workers={}, completed_workers=[], new_logical_trajectory_limit=12,
            user_authorized_parallel_execution=True, original_LIVE_bytes_changed=False)
        active, pending = {}, []
        with byte_lock(c.PRIVATE/'SINGLE_DRIVER.lock'):
            from scripts.mamba_flow_fair_confirmation import driver
            driver.verify_lock()
            c.require(not (c.PUBLIC/'SOURCE_SELECTION_SEAL.json').exists() and not (c.PUBLIC/'TARGET_RESULTS.json').exists(), 'TARGET_GATE_ALREADY_OPEN')
            units = {u['name']:u for u in c.units()}
            c.require({p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json')} <= set(units), 'EXTRA_FORMAL_TRAJECTORY_FOUND')
            c.require({p.stem for p in (c.PUBLIC/'failures').glob('*.json')} == {HUST}, 'UNEXPECTED_FAILURE_SCOPE')
            helper.permitted_status_failure(c.read(c.PRIVATE/'failures'/(HUST+'.json')), c.read(c.PUBLIC/'failures'/(HUST+'.json')), units[HUST])
            for name, unit in units.items():
                receipt_path = c.PUBLIC/'fits'/(name+'.json')
                if receipt_path.exists():
                    receipt = c.read(receipt_path)
                    c.require(receipt['status'] == 'COMPLETE' and receipt['lock_sha256'] == LOCK_SHA, 'EXISTING_RECEIPT_INVALID')
                elif name != HUST:
                    c.require(name in PENDING, 'UNEXPECTED_INCOMPLETE_UNIT'); pending.append(name)
            pending.sort(key=PENDING.index)
            current = psutil.Process(os.getpid())
            ready_paths = {name:str(c.PRIVATE/'parallel_allocation_ready'/(name+'_'+str(current.pid)+'.json')) for name in pending}
            c.write(LEASE, dict(controller_pid=current.pid, controller_create_time=current.create_time(),
                controller_cmdline=current.cmdline(), authorized_units=pending, lock_sha256=LOCK_SHA,
                script_sha256=c.sha(__file__), global_single_driver_lock_held=True, allocation_ready_paths=ready_paths))
            c.write(c.PUBLIC/'PARALLEL_EXECUTION_APPENDIX.json', dict(status='USER_AUTHORIZED_OPERATIONAL_SCHEDULING_CHANGE',
                lock_sha256=LOCK_SHA, controller_script_sha256=c.sha(__file__), max_workers=max_workers, max_heavy=max_heavy,
                fixed_order=PENDING, process_policy='independent_process_RNG_and_exclusive_unit_lock;single_controller_global_lock',
                third_heavy_requirements=dict(gpu_free_MiB=2048, host_available_MiB=4096, disk_free_GiB=20,
                    projected_gpu_free_after_BMF_reservation_and_256MiB_context_MiB=1024,
                    each_active_worker_minimum_seconds=30, each_active_worker_has_new_committed_finite_step=True),
                second_concurrent_BMF_uses_same_resource_and_settling_guard=True,
                training_graph_data_loss_order_seed_and_budget_unchanged=True, concurrent_bitwise_equivalence_asserted=False,
                source_seal_requires_all12=True, no_new_model_search=True))
            record['status'] = 'PARALLEL_SOURCE_WORKERS_RUNNING'; c.write(c.PRIVATE/'PARALLEL_EXECUTION.json', record)
            failed = False
            try:
                while pending or active:
                    for name, item in list(active.items()):
                        code = item['process'].poll()
                        if code is None: continue
                        record['completed_workers'].append(dict(unit=name, pid=item['process'].pid, returncode=code))
                        del active[name]; failed |= code != 0
                    if not failed:
                        for name in list(pending):
                            arm = units[name]['arm']; arms = [units[n]['arm'] for n in active]
                            heavy_count = sum(a != 'B0-FAIR' for a in arms)
                            guarded = (heavy_count >= 2 or arm == 'BatteryMFormer-VIQ-FAIR' and arm in arms)
                            if guarded and len(arms) < max_workers and heavy_count < max_heavy and not allocations_settled(active): continue
                            resource = (resource_snapshot() if arm != 'B0-FAIR' and guarded
                                and len(arms) < max_workers and heavy_count < max_heavy else None)
                            if not eligible(arm, arms, max_workers, max_heavy, resource): continue
                            out_path, err_path = c.PRIVATE/'parallel_logs'/(name+'.log'), c.PRIVATE/'parallel_logs'/(name+'.stderr.log')
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            with out_path.open('ab', buffering=0) as out, err_path.open('ab', buffering=0) as err:
                                child = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--worker', name],
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err, close_fds=True,
                                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
                            active[name] = dict(process=child, started_monotonic=time.monotonic(), allocation_ready_path=ready_paths[name]); pending.remove(name)
                            print('SOURCE_WORKER_STARTED', name, child.pid, 'third_heavy_resource', resource, flush=True)
                    record['active_workers'] = {n:v['process'].pid for n,v in active.items()}
                    record['pending_workers'] = pending; record['updated_unix'] = c.now()
                    c.write(c.PRIVATE/'PARALLEL_EXECUTION.json', record)
                    if failed and not active: raise RuntimeError('WORKER_FAILURE_RETAINED_NO_FURTHER_SCHEDULING')
                    if pending or active: time.sleep(5)
                c.require(not active and not failed, 'ACTIVE_OR_FAILED_WORKER_AT_HANDOFF')
                c.require(c.sha(c.PRIVATE/'LIVE_EXECUTION.json') == old_live_sha, 'EXTERNAL_OPERATOR_CHANGED_ORIGINAL_LIVE')
                c.require({p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json')} == set(units), 'ORIGINAL12_BEGIN_REQUIRED')
                for name in units:
                    if name == HUST: continue
                    receipt = c.read(c.PUBLIC/'fits'/(name+'.json'))
                    c.require(receipt['status'] == 'COMPLETE' and receipt['lock_sha256'] == LOCK_SHA, 'OTHER11_NOT_COMPLETE')
                record.update(status='GLOBAL_LOCK_HANDOFF_READY', all_workers_exited=True, source_others_complete=11)
                c.write(c.PRIVATE/'PARALLEL_EXECUTION.json', record)
            except BaseException as error:
                record.update(status='PARALLEL_CONTROLLER_EXCEPTION', error_type=type(error).__name__, private_error=str(error))
                c.write(c.PRIVATE/'PARALLEL_EXECUTION.json', record)
                # Keep the global ownership lease until every already launched worker exits.
                while any(item['process'].poll() is None for item in active.values()): time.sleep(5)
                raise
        record.update(status='GLOBAL_LOCK_RELEASED_NO_ACTIVE_WORKERS', global_lock_held=False)
        c.write(c.PRIVATE/'PARALLEL_EXECUTION.json', record)
        c.require(not psutil.pid_exists(27116), 'FORMER_DRIVER_PID_REUSED_OR_LIVE')
        helper.execute(27116, [HUST])
        record.update(status='COMPLETE_AFTER_ORIGINAL_HUST_RECOVERY_AND_LOCKED_DRIVER', finished_unix=c.now())
        c.write(c.PRIVATE/'PARALLEL_EXECUTION.json', record)


def selftest():
    good = dict(gpu_free_MiB=3000, host_available_MiB=5000, disk_free_GiB=30)
    heavy = ['BatteryMFormer-VIQ-FAIR', 'CPTransformer-VIQ-FAIR']
    assert eligible('B0-FAIR', heavy, 3, 2)
    assert not eligible('BatteryMFormer-VIQ-FAIR', heavy, 3, 2, good)
    assert eligible('BatteryMFormer-VIQ-FAIR', heavy+['B0-FAIR'], 4, 3, good)
    for key, bad in [('gpu_free_MiB', 2000), ('host_available_MiB', 4000), ('disk_free_GiB', 19)]:
        assert not eligible('BatteryMFormer-VIQ-FAIR', heavy, 4, 3, dict(good, **{key:bad}))
    assert not eligible('CPTransformer-VIQ-FAIR', heavy, 4, 3, good)
    assert not eligible('B0-FAIR', heavy+['B0-FAIR'], 3, 2)
    assert not eligible('BatteryMFormer-VIQ-FAIR', ['BatteryMFormer-VIQ-FAIR'], 3, 2)
    assert eligible('BatteryMFormer-VIQ-FAIR', ['BatteryMFormer-VIQ-FAIR'], 3, 2, good)
    active = {'a':dict(started_monotonic=100., allocation_ready_path='SYNTHETIC_READY')}
    assert not allocations_settled(active, now=129., exists=lambda _: True)
    assert not allocations_settled(active, now=130., exists=lambda _: False)
    assert allocations_settled(active, now=130., exists=lambda _: True)
    with byte_lock(c.PRIVATE/'PARALLEL_SYNTHETIC_LOCK_TEST.lock'):
        try:
            with byte_lock(c.PRIVATE/'PARALLEL_SYNTHETIC_LOCK_TEST.lock'): pass
        except OSError: pass
        else: raise AssertionError('PER_UNIT_EXCLUSION_NOT_ENFORCED')
    c.require(c.sha(c.LOCK) == LOCK_SHA and c.sha(c.PRIVATE/'recover_telemetry_io.py') == WRAPPER_SHA, 'FROZEN_FILES_CHANGED')
    proof = dict(status='PASS', checks=15, optimizer_attempts=0, model_forwards=0, real_data_reads=0,
        script_sha256=c.sha(__file__), scientific_LOCK_unchanged=True, original_9a_wrapper_unchanged=True,
        scheduling_and_resource_gate_only=True, created_unix=c.now())
    c.write(c.PRIVATE/'PARALLEL_CONTROLLER_SELFTEST.json', proof); print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--worker'); parser.add_argument('--controller', action='store_true')
    parser.add_argument('--selftest', action='store_true'); parser.add_argument('--max-workers', type=int, default=3)
    parser.add_argument('--max-heavy', type=int, default=2); args = parser.parse_args()
    if args.selftest: selftest()
    elif args.worker: worker(args.worker)
    elif args.controller: controller(args.max_workers, args.max_heavy)
    else: print('PREPARED_ONLY; explicit --controller required; no model or optimizer called.')
