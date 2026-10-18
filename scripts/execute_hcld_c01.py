"""Registered serial P1 pipeline; every phase fails closed on a nonzero exit."""
from __future__ import annotations
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from hcld_common import ROOT,REPORT,STATE,write_json,require_execution_ready,sha


def windows_process_alive(pid):
    """Read-only process query; never use os.kill(pid,0) on Windows."""
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return False if ctypes.get_last_error()==87 else None
    try:
        code=wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):return None
        return code.value==259
    finally:kernel.CloseHandle(handle)


def claim_pipeline():
    STATE.mkdir(parents=True,exist_ok=True);path=STATE/'PIPELINE_PROCESS_LOCK.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        for pid in (previous.get('manager_pid'),previous.get('child_pid')):
            if pid is None:continue
            alive=windows_process_alive(pid)
            if alive is not False:raise RuntimeError('EXISTING_PIPELINE_PROCESS_ACTIVE_OR_UNCONFIRMED: '+str(pid))
        path.unlink()  # One verified stale task-local file; never a process kill.
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    with os.fdopen(fd,'w',encoding='utf-8') as stream:json.dump(dict(manager_pid=os.getpid(),child_pid=None),stream)
    return path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=('cuda:0','cuda','cpu'),default='cuda:0')
    args=parser.parse_args();require_execution_ready();process_lock=claim_pipeline()
    phases=[('source',['scripts/run_hcld.py','source-matrix','--device',args.device]),
        ('barrier',['scripts/finalize_hcld.py','barrier']),
        ('inner',['scripts/finalize_hcld.py','inner','--device',args.device]),
        ('summary',['scripts/finalize_hcld.py','summary']),
        ('verify',['scripts/verify_hcld.py','final'])]
    logs=STATE/'logs';logs.mkdir(parents=True,exist_ok=True);history=[]
    identity=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json')
    environment=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONUTF8='1')
    for phase,command in phases:
        require_execution_ready();path=logs/(phase+'.log');started=time.time()
        with path.open('ab') as output:
            child=subprocess.Popen([sys.executable,*command],cwd=ROOT,env=environment,stdout=output,stderr=subprocess.STDOUT)
            write_json(process_lock,dict(manager_pid=os.getpid(),child_pid=child.pid,phase=phase))
            write_json(REPORT/'PIPELINE_STATE.json',dict(status='RUNNING',phase=phase,pid=child.pid,
                execution_lock_sha256=identity,completed_phases=history,started_epoch_seconds=started,
                private_log=str(path.relative_to(ROOT)),outer_evaluations=0))
            code=child.wait()
            write_json(process_lock,dict(manager_pid=os.getpid(),child_pid=None,phase=phase))
        history.append(dict(phase=phase,exit_code=code,seconds=time.time()-started,log_sha256=sha(path)))
        if code:
            write_json(REPORT/'PIPELINE_STATE.json',dict(status='FAILED',phase=phase,exit_code=code,
                execution_lock_sha256=identity,completed_phases=history,outer_evaluations=0))
            process_lock.unlink()
            raise SystemExit(code)
        print('PHASE_COMPLETE',phase,flush=True)
    write_json(REPORT/'PIPELINE_STATE.json',dict(status='COMPLETE_VERIFIED_P1_NEEDS_RESEARCH_INTERPRETATION',
        execution_lock_sha256=identity,completed_phases=history,outer_evaluations=0,
        automatic_followup=False))
    process_lock.unlink()


if __name__=='__main__':main()
