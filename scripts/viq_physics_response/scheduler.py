"""Resource-aware bounded subprocess queue for registered source-only fits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from . import data


def cards():
    command=["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"]
    text=subprocess.check_output(command,text=True)
    rows=[]
    for line in text.strip().splitlines():
        index,uuid,free,util=[v.strip() for v in line.split(",")]
        rows.append(dict(index=index,uuid=uuid,free_MiB=int(free),utilization=int(util)))
    return rows


def queue(binding_path,spec_path,units,*,mode="fit",role="inner",maximum_workers=8):
    binding=data.read(binding_path)
    root=Path(binding["runtime_root"])
    public=Path(binding["public_root"])
    private=Path(binding["private_root"])
    pending=list(units)
    running={}
    failures=[]
    completed=[]
    retries={}
    last_launch=0.
    began=time.perf_counter()
    phase=mode+"__"+role
    while pending or running:
        for pid,job in list(running.items()):
            code=job["process"].poll()
            if code is None:
                continue
            job["log"].close()
            del running[pid]
            unit=job["unit"]
            attempt=dict(unit=unit,mode=mode,role=role,returncode=code,
                         wall_seconds=time.perf_counter()-job["began"],gpu_index=job["card"]["index"],pid=pid)
            path=public/"PROCESS_ATTEMPTS.jsonl"
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(attempt)+"\n")
            receipt=(public/"fits"/(unit["name"]+".json") if mode=="fit" else
                     public/"evaluations"/(unit["name"]+"__"+role+".json"))
            if code==0 and receipt.exists():
                completed.append(unit)
                print("QUEUE_COMPLETE",unit["name"],mode,flush=True)
            else:
                log=Path(job["log_path"]).read_text(encoding="utf-8",errors="replace")[-16000:]
                recoverable=any(key in log for key in ("out of memory","CUDA error: out of memory","No space left on device","Connection reset"))
                count=retries.get(unit["name"],0)
                if recoverable and count<2:
                    retries[unit["name"]]=count+1
                    pending.append(unit)
                else:
                    failures.append(dict(unit=unit,returncode=code,
                                         log_tail_sha256=hashlib.sha256(log.encode()).hexdigest(),
                                         private_log_retained=True))
        used={job["card"]["uuid"] for job in running.values()}
        telemetry=cards()
        admitted=[c for c in telemetry if c["uuid"] not in used and c["free_MiB"]>=4096]
        admitted.sort(key=lambda c:(c["utilization"],-c["free_MiB"]))
        can_launch=(pending and admitted and len(running)<maximum_workers and
                    psutil.virtual_memory().available>=12*2**30 and
                    psutil.disk_usage(private).free>=4*2**30 and time.monotonic()-last_launch>=6)
        if can_launch:
            unit=pending.pop(0)
            card=admitted[0]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=card["uuid"],OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                     OPENBLAS_NUM_THREADS="2",PYTHONUNBUFFERED="1")
            log_path=private/"logs"/(unit["name"]+"__"+mode+".log")
            log_path.parent.mkdir(parents=True,exist_ok=True)
            log=log_path.open("ab")
            command=[sys.executable,"-u","-m","scripts.viq_physics_response.runtime",mode,
                     "--binding",str(binding_path),"--spec",str(spec_path),"--unit",json.dumps(unit)]
            if mode=="evaluate":
                command.extend(("--role",role))
            process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            running[process.pid]=dict(process=process,unit=unit,card=card,log=log,log_path=str(log_path),began=time.perf_counter())
            last_launch=time.monotonic()
            print("QUEUE_START",unit["name"],card["index"],process.pid,mode,flush=True)
        data.write(public/"QUEUE_STATUS.json",dict(status="RUNNING",mode=mode,role=role,
            completed_count=len(completed),pending_count=len(pending),failed_count=len(failures),
            running=[dict(unit=j["unit"],gpu_index=j["card"]["index"],pid=pid) for pid,j in running.items()],
            elapsed_seconds=time.perf_counter()-began))
        if pending or running:
            time.sleep(5)
    result=dict(status="DONE_WITH_EVIDENCE" if not failures else "FAILED_RETAINED",mode=mode,role=role,
                completed_units=completed,failures=failures,retries=retries,
                elapsed_seconds=time.perf_counter()-began)
    data.write(public/("QUEUE_COMPLETION__"+phase+"__"+str(len(units))+".json"),result)
    if failures:
        raise RuntimeError("REGISTERED_QUEUE_FAILURES_RETAINED")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--binding",required=True)
    parser.add_argument("--spec",required=True)
    parser.add_argument("--units",required=True)
    parser.add_argument("--mode",default="fit",choices=("fit","evaluate"))
    parser.add_argument("--role",default="inner")
    args=parser.parse_args()
    queue(args.binding,args.spec,data.read(args.units),mode=args.mode,role=args.role)
