"""Observe artifacts and push each completed matched quartet; no GPU work."""
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/m5_local_gating"
STATUS=ROOT/"audit/M5_MONITOR_STATUS.json"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(d):
    temp=STATUS.with_suffix(".tmp")
    temp.write_text(json.dumps(d,indent=2)+"\n")
    temp.replace(STATUS)


def main():
    started=time.monotonic()
    last_pushed=read(STATUS).get("pushed_completed_fits",0) if STATUS.exists() else 0
    batches=list((ROOT/"audit").glob("M5_INCREMENTAL_SYNC_*.json"))
    batch=max([int(p.stem.rsplit("_",1)[1]) for p in batches],default=0)
    while time.monotonic()-started < 10800:
        complete=list((OUT/"fits").glob("*/*/seed*/COMPLETE.json"))
        count=len(complete)
        process=read(ROOT/"audit/M5_PROCESS_STATUS.json")
        log=ROOT/"logs/m5_pipeline.log"
        lines=log.read_text(errors="replace").splitlines() if log.exists() else []
        latest=lines[-1] if lines else "loading"
        if len(latest)>180:
            latest=latest[:180]
        d={"status":"MONITORING","completed_fits":count,"formal_budget":48,"pushed_completed_fits":last_pushed,
            "pipeline_status":process["status"],"log_age_s":time.time()-log.stat().st_mtime if log.exists() else None,"last_log":latest,
            "wall_time":time.time(),"monitor_does_not_prove_process_liveness":True}
        save(d)
        print(f"PROGRESS complete={count}/48 pushed={last_pushed}/48 pipeline={process['status']} {latest}",flush=True)
        if count-last_pushed >= 4 or (count==48 and count>last_pushed):
            batch+=1
            result=subprocess.run([sys.executable,"scripts/sync_m5_completed.py","--batch",str(batch)],cwd=ROOT,capture_output=True,text=True)
            if result.returncode:
                d.update(status="SYNC_FAILED",sync_exit_code=result.returncode,sync_error=result.stderr[-4000:])
                save(d)
                print(result.stdout[-1000:]+result.stderr[-2000:],flush=True)
                raise SystemExit(result.returncode)
            print(result.stdout[-350:],flush=True)
            last_pushed=count
            d["pushed_completed_fits"]=last_pushed
            save(d)
        if process["status"]=="EXIT_ZERO":
            assert count==48 and read(OUT/"M5_COMPLETION.json")["status"]=="DONE"
            d.update(status="FORMAL_PIPELINE_DONE",pushed_completed_fits=last_pushed)
            save(d)
            print("MONITOR_FORMAL_DONE",flush=True)
            return
        if process["status"]=="FAILED_AFTER_THREE_ATTEMPTS":
            raise SystemExit("formal supervisor failed; inspect epoch and error artifacts")
        time.sleep(30)
    raise SystemExit("monitor duration exhausted; no completion claim")


if __name__=="__main__":
    main()
