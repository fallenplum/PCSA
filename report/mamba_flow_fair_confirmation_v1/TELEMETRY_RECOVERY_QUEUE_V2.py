"""Private configurable wait queue; --launch creates an independent no-console process."""
import argparse, ctypes, importlib.util, json, msvcrt, os, subprocess, sys, time, traceback
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.mamba_flow_fair_confirmation import common as c
WRAPPER_SHA = '9a081d3009092d077065966a3041c0e0fff8e9031fce802541d388c8a03af8eb'
LOCK_SHA = 'db0530e2daac9999279ad2965447c9c9bf2d73d6a909fb362d3f7deb26938594'
UNIT = 'HUST_B0-FAIR_seed42'
WRAPPER = c.PRIVATE/'recover_telemetry_io.py'


def authenticate(process, identity):
    c.require(process.pid == identity['pid'] and process.create_time() == identity['create_time']
        and process.cmdline() == identity['cmdline'] and Path(process.cwd()).resolve() == ROOT
        and Path(identity['cwd']).resolve() == ROOT, 'CONTINUATION_DRIVER_IDENTITY_CHANGED')


def queue(identity, identity_path):
    handle = (c.PRIVATE/'RECOVERY_QUEUE.lock').open('a+b')
    handle.seek(0)
    if not handle.read(1): handle.write(b'0'); handle.flush()
    handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    record = dict(status='QUEUE_V2_STARTING', pid=os.getpid(), former_driver=identity,
        identity_sha256=c.sha(identity_path), script_sha256=c.sha(__file__), wrapper_sha256=WRAPPER_SHA,
        queued_unix=c.now(), queue_model_forwards=0, queue_optimizer_attempts=0, new_logical_trajectories=0,
        requested_creation_flags=['DETACHED_PROCESS', 'CREATE_NEW_PROCESS_GROUP'])
    try:
        c.require(c.sha(WRAPPER) == WRAPPER_SHA and c.sha(c.LOCK) == LOCK_SHA, 'FROZEN_WRAPPER_OR_LOCK_CHANGED')
        c.require(ctypes.windll.kernel32.GetConsoleWindow() == 0, 'QUEUE_MUST_HAVE_NO_CONSOLE')
        authenticate(psutil.Process(identity['pid']), identity)
        record.update(status='QUEUED_WAITING_FOR_CONTINUATION_EXIT', console_window_handle=0)
        c.write(c.PRIVATE/'RECOVERY_QUEUE_V2.json', record); print(json.dumps(record), flush=True)
        while psutil.pid_exists(identity['pid']):
            try: authenticate(psutil.Process(identity['pid']), identity)
            except psutil.NoSuchProcess: break
            time.sleep(5)
        previous = c.read(c.PRIVATE/'LIVE_EXECUTION.json')
        c.require(previous['pid'] == identity['pid'] and previous['status'] in ('EXITED_SUCCESS', 'EXITED_EXCEPTION'), 'CONTINUATION_EXIT_NOT_RECORDED')
        c.require(c.sha(WRAPPER) == WRAPPER_SHA and c.sha(c.LOCK) == LOCK_SHA, 'FROZEN_WRAPPER_OR_LOCK_CHANGED_WHILE_QUEUED')
        c.require(not (c.PUBLIC/'SOURCE_SELECTION_SEAL.json').exists() and not (c.PUBLIC/'TARGET_RESULTS.json').exists(), 'TARGET_GATE_ALREADY_OPEN')
        units = c.units()
        c.require({p.stem for p in (c.PUBLIC/'failures').glob('*.json')} == {UNIT}, 'UNEXPECTED_FAILURE_SCOPE')
        c.require({p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json')} == {u['name'] for u in units}, 'ORIGINAL12_BEGIN_REQUIRED')
        for unit in units:
            if unit['name'] == UNIT: continue
            receipt = c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
            c.require(receipt['status'] == 'COMPLETE' and receipt['lock_sha256'] == LOCK_SHA, 'OTHER11_MUST_COMPLETE')
        record.update(status='DEQUEUED_CONTINUATION_EXIT_CONFIRMED', dequeued_unix=c.now())
        c.write(c.PRIVATE/'RECOVERY_QUEUE_V2.json', record)
        spec = importlib.util.spec_from_file_location('tested_private_recovery', WRAPPER)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.execute(identity['pid'], [UNIT])
        record.update(status='RECOVERY_FINISHED', finished_unix=c.now()); c.write(c.PRIVATE/'RECOVERY_QUEUE_V2.json', record)
    except BaseException as error:
        record.update(status='QUEUE_V2_EXITED_EXCEPTION', error_type=type(error).__name__, private_error=str(error), finished_unix=c.now())
        c.write(c.PRIVATE/'RECOVERY_QUEUE_V2.json', record); traceback.print_exc(); raise
    finally:
        handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1); handle.close()


def launch(identity, identity_path):
    authenticate(psutil.Process(identity['pid']), identity)
    c.require(c.sha(WRAPPER) == WRAPPER_SHA and c.sha(c.LOCK) == LOCK_SHA, 'FROZEN_WRAPPER_OR_LOCK_CHANGED')
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if process.pid == os.getpid() or process.info['name'].lower() not in ('python.exe', 'pythonw.exe'): continue
            c.require(not any('wait_telemetry_recovery' in arg or 'recover_telemetry_io.py' in arg
                for arg in process.info['cmdline'] or []), 'ANOTHER_RECOVERY_QUEUE_OR_EXECUTOR_ALREADY_RUNNING')
        except (psutil.NoSuchProcess, psutil.AccessDenied): continue
    with (c.PRIVATE/'RECOVERY_V2.log').open('ab', buffering=0) as out, (c.PRIVATE/'RECOVERY_V2.stderr.log').open('ab', buffering=0) as err:
        child = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--identity', str(identity_path)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err, close_fds=True,
            creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    print(json.dumps(dict(status='QUEUE_V2_LAUNCHED', pid=child.pid, creationflags=0x208,
        script_sha256=c.sha(__file__), identity_sha256=c.sha(identity_path))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--identity', required=True); parser.add_argument('--launch', action='store_true')
    args = parser.parse_args(); identity_path = Path(args.identity).resolve()
    c.require(identity_path.is_relative_to(c.PRIVATE.resolve()), 'IDENTITY_MUST_BE_PRIVATE_STAGE_FILE')
    identity = c.read(identity_path)
    (launch if args.launch else queue)(identity, identity_path)
