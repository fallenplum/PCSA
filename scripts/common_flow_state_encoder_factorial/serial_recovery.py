"""Documented resource-only serial recovery under the original scientific lock."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import time

from . import common as c
from . import driver


class PerformanceInformation(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD)]+[
        (name,ctypes.c_size_t) for name in (
            'CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable',
            'SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[
        (name,wintypes.DWORD) for name in ('HandleCount','ProcessCount','ThreadCount')]


def memory_status():
    """Read Windows commit headroom separately from available physical RAM."""
    library=ctypes.WinDLL('psapi',use_last_error=True)
    function=library.GetPerformanceInfo
    function.argtypes=[ctypes.POINTER(PerformanceInformation),wintypes.DWORD]
    function.restype=wintypes.BOOL
    information=PerformanceInformation()
    information.cb=ctypes.sizeof(information)
    if not function(ctypes.byref(information),information.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    page=information.PageSize
    return dict(committed_bytes=information.CommitTotal*page,
        commit_limit_bytes=information.CommitLimit*page,
        commit_headroom_bytes=(information.CommitLimit-information.CommitTotal)*page,
        available_physical_bytes=information.PhysicalAvailable*page)


def main():
    lock=c.verify_lock()
    plan=c.read(c.PUBLIC/'RUNTIME_RECOVERY_PLAN.json')
    assert plan['original_experiment_lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    relative=Path(__file__).relative_to(c.ROOT).as_posix()
    assert plan['supplemental_controller_sha256']==c.sha(Path(__file__))
    assert plan['supplemental_controller']==relative
    assert plan['actual_maximum_workers']==1
    assert lock['resource_policy']['maximum_workers']>=1
    original_admission=driver.resources_ready
    last_status=0

    def serial_admission(active, maximum):
        nonlocal last_status
        if active:
            return None
        status=memory_status()
        ready=status['commit_headroom_bytes']>=plan['minimum_commit_headroom_bytes']
        if time.time()-last_status>=60:
            c.write(c.PUBLIC/'LOCAL_RESOURCE_STATUS.json',dict(status,
                commit_admission_ready=ready,maximum_workers=1,unix=time.time(),
                experiment_lock_sha256=plan['original_experiment_lock_sha256'],
                supplemental_controller_sha256=plan['supplemental_controller_sha256']))
            last_status=time.time()
        return original_admission(active,1) if ready else None

    power=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
    power.argtypes=[wintypes.DWORD]
    power.restype=wintypes.DWORD
    if not power(0x80000001):
        raise ctypes.WinError(ctypes.get_last_error())
    driver.resources_ready=serial_admission
    try:
        with c.process_lock(c.PRIVATE/'DRIVER_LOCK'):
            driver.main()
    except BaseException as error:
        path=c.PUBLIC/'RUNTIME_RECOVERY_FAILURES.json'
        failures=c.read(path) if path.exists() else []
        failures.append(dict(status='FAILED_RETAINED',unix=time.time(),
            exception_type=type(error).__name__,original_lock_retained=True,
            new_initialization=False))
        c.write(path,failures)
        raise
    finally:
        driver.resources_ready=original_admission
        power(0x80000000)
    c.write(c.PUBLIC/'RUNTIME_RECOVERY_COMPLETION.json',dict(status='COMPLETE',
        original_experiment_lock_sha256=plan['original_experiment_lock_sha256'],
        supplemental_controller_sha256=plan['supplemental_controller_sha256'],
        actual_maximum_workers=1,model_loss_data_and_selection_unchanged=True,
        automatic_sleep_request_released=True,unix=time.time()))
    driver.publish('Verify serial recovery and complete bounded factorial delivery')


if __name__=='__main__':
    main()
