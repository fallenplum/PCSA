"""Resume the original finite matrix after a recorded external interruption."""
import importlib.util
import msvcrt
import os
from pathlib import Path
import traceback
from scripts.mamba_flow_fair_confirmation import common as c

LOCK_SHA = 'db0530e2daac9999279ad2965447c9c9bf2d73d6a909fb362d3f7deb26938594'
WRAPPER_SHA = '9a081d3009092d077065966a3041c0e0fff8e9031fce802541d388c8a03af8eb'
handle = (c.PRIVATE/'SINGLE_DRIVER.lock').open('a+b')
handle.seek(0)
msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
original_write = c.write
record = None
try:
    from scripts.mamba_flow_fair_confirmation import driver
    c.require(c.sha(c.LOCK) == LOCK_SHA, 'ORIGINAL_LOCK_CHANGED')
    driver.verify_lock()
    previous = c.read(c.PRIVATE/'LIVE_EXECUTION.json')
    c.require(previous['pid'] == 20256 and previous['status'] == 'EXITED_EXCEPTION'
        and previous['error_type'] == 'KeyboardInterrupt', 'RECORDED_EXTERNAL_INTERRUPT_REQUIRED')
    c.require(not (c.PUBLIC/'SOURCE_SELECTION_SEAL.json').exists()
        and not (c.PUBLIC/'TARGET_RESULTS.json').exists(), 'NO_TARGET_BEFORE_SOURCE_COMPLETION')
    original_write(c.PRIVATE/'execution_history'/'driver_20256_external_interrupt.json', previous)
    wrapper = c.PRIVATE/'recover_telemetry_io.py'
    c.require(c.sha(wrapper) == WRAPPER_SHA, 'TESTED_TELEMETRY_COMPATIBILITY_CHANGED')
    spec = importlib.util.spec_from_file_location('tested_status_compatibility', wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    c.write, events = module.telemetry_writer(original_write, c.PUBLIC/'RUN_STATUS.json',
        c.PRIVATE/'telemetry_io_incidents')
    authorized = {u['name'] for u in c.units()}
    begins = {p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json')}
    c.require(begins <= authorized, 'UNREGISTERED_TRAJECTORY_ALREADY_EXISTS')
    record = dict(status='RUNNING_CONTINUATION', pid=os.getpid(), former_pid=20256,
        started_unix=c.now(), launcher_sha256=c.sha(__file__), lock_sha256=LOCK_SHA,
        status_compatibility_sha256=WRAPPER_SHA, single_driver_lock_held=True,
        registered_trajectories=12, begun_before_continuation=len(begins),
        initialization_or_scientific_protocol_changed=False)
    c.write(c.PRIVATE/'LIVE_EXECUTION.json', record)
    print('CONTINUING_ORIGINAL_FINITE_MATRIX', len(begins), 'ORIGINAL_BEGIN_IDENTITIES', flush=True)
    result = driver.run_all()
    record.update(status='EXITED_SUCCESS', finished_unix=c.now(), result_status=result['status'])
    c.write(c.PRIVATE/'LIVE_EXECUTION.json', record)
except BaseException as error:
    if record is not None:
        record.update(status='EXITED_EXCEPTION', error_type=type(error).__name__,
            private_error=str(error), finished_unix=c.now())
        c.write(c.PRIVATE/'LIVE_EXECUTION.json', record)
    traceback.print_exc()
    raise
finally:
    c.write = original_write
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    handle.close()
