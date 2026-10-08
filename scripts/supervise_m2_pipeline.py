"""Persistent serial launcher, finite retries, frozen scientific runner unchanged."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'audit'; LOG=ROOT/'logs/m2_pipeline.log'

def write(value):
    path=AUDIT/'M2_PROCESS_STATUS.json'; tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(path)

def main():
    LOG.parent.mkdir(exist_ok=True)
    value={'status':'RUNNING','pid':os.getpid(),'started_at':time.time(),
        'command':[sys.executable,'-u','scripts/run_m2_trend_horizon.py','--stage','pipeline','--resume'],
        'gpu_concurrency':1,'attempts':[]}
    write(value)
    with LOG.open('a',buffering=1) as output:
        for attempt in range(1,4):
            item={'attempt':attempt,'started_at':time.time()}
            value['attempts'].append(item); write(value)
            output.write(f'\nSUPERVISOR_ATTEMPT {attempt}\n')
            child=subprocess.Popen(value['command'],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            item['child_pid']=child.pid; write(value)
            code=child.wait(); item.update(exit_code=code,ended_at=time.time()); write(value)
            if code==0:
                value.update(status='EXIT_ZERO',ended_at=time.time()); write(value); return
    value.update(status='FAILED_AFTER_THREE_ATTEMPTS',ended_at=time.time()); write(value)
    raise SystemExit(1)

if __name__=='__main__': main()
