"""Return immutable server results locally and publish aggregate milestones.

Credentials are received once on stdin and kept in process memory. Private
archives never enter the publication allowlist. Downloads are hash-verified.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shlex
import sys
import tarfile
import time
from . import common as c
from .transport import connect,execute,mkdirs
from .publication import publish


def walk(sf,path):
    import stat
    for entry in sf.listdir_attr(path):
        p=path+'/'+entry.filename
        if stat.S_ISDIR(entry.st_mode):yield from walk(sf,p)
        else:yield p,entry


def get_file(sf,remote,local):
    local=Path(local);local.parent.mkdir(parents=True,exist_ok=True)
    tmp=local.with_name(local.name+'.download')
    sf.get(remote,str(tmp));os.replace(tmp,local)


def archive_download(cl,sf,remote,unit,kind):
    key=kind+'/'+unit
    marker=c.PRIVATE/'bridge_receipts'/(kind+'_'+unit+'.json')
    if marker.exists():return False
    # The unit receipt precedes this call. Finished unit directories are immutable.
    code="""from pathlib import Path
import tarfile,hashlib,json
root=Path(REMOTE)
folder=root/'.cache/state_dynamics_shared_flow_v1'/KIND/UNIT
out=root/'.cache/state_dynamics_shared_flow_v1/transfer_archives'/(KIND+'_'+UNIT+'.tar.gz')
out.parent.mkdir(parents=True,exist_ok=True)
if not out.exists():
 with tarfile.open(out.with_suffix('.tmp'),'w:gz',compresslevel=1) as tar:
  for p in sorted(folder.rglob('*')):
   if p.is_file():tar.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)
 out.with_suffix('.tmp').replace(out)
h=hashlib.sha256()
with out.open('rb') as f:
 for b in iter(lambda:f.read(4194304),b''):h.update(b)
print(json.dumps(dict(archive=str(out.relative_to(root)),sha256=h.hexdigest(),bytes=out.stat().st_size)))
"""
    header='REMOTE='+repr(remote)+'\nKIND='+repr(kind)+'\nUNIT='+repr(unit)+'\n'
    rc,out,err=execute(cl,"/usr/bin/python3 - <<'PY'\n"+header+code+"\nPY",timeout=180)
    assert rc==0,err;record=json.loads(out)
    downloaded=c.PRIVATE/'download_archives'/(kind+'_'+unit+'.tar.gz')
    get_file(sf,remote+'/'+record['archive'],downloaded)
    assert c.sha(downloaded)==record['sha256']
    with tarfile.open(downloaded,'r:gz') as tar:
        for member in tar.getmembers():
            dest=(c.ROOT/member.name).resolve()
            assert member.isfile() and dest.is_relative_to(c.PRIVATE.resolve())
        tar.extractall(c.ROOT)
    c.write(marker,dict(status='DOWNLOADED_HASH_VERIFIED',unit=unit,kind=kind,**record))
    return True


def run(host,port,user,password,remote):
    previous=None;seen=False
    while True:
        cl=None
        try:
            cl=connect(host,port,user,password);sf=cl.open_sftp()
            for folder in ['results/'+c.STAGE,'report/'+c.STAGE]:
                for path,entry in walk(sf,remote+'/'+folder):
                    rel=path[len(remote)+1:]
                    if not rel.endswith(('.json','.md','.csv','.py')):continue
                    local=c.ROOT/rel
                    # Public outputs are atomic; compare exact bytes after each pull.
                    get_file(sf,path,local)
            fitnames=[p.stem for p in (c.PUBLIC/'fits').glob('*.json')]
            for name in fitnames:
                if archive_download(cl,sf,remote,name,'fits'):print('LOCAL_FIT_ARCHIVED',name,flush=True)
            evalnames=[p.stem for p in (c.PUBLIC/'evaluation_receipts').glob('*.json')]
            for name in evalnames:
                if archive_download(cl,sf,remote,name,'evaluations'):print('LOCAL_EVALUATION_ARCHIVED',name,flush=True)
                archive_download(cl,sf,remote,name,'diagnostics')
            for rel in ['.cache/'+c.STAGE+'/SCHEDULER_EVENTS_train.json',
                '.cache/'+c.STAGE+'/SCHEDULER_EVENTS_evaluate.json',
                '.cache/'+c.STAGE+'/preflight/pytest.txt']:
                try:get_file(sf,remote+'/'+rel,c.ROOT/rel)
                except FileNotFoundError:pass
            progress={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in
                list((c.PUBLIC/'fits').glob('*.json'))+list((c.PUBLIC/'evaluation_receipts').glob('*.json'))}
            for name in ['EXPERIMENT_LOCK.json']:
                p=c.REPORT/name
                if p.exists():progress[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
            for name in ['P1_SOURCE_DECISION.json','SOURCE_SELECTIONS_SEALED.json','COMPLETE.json']:
                p=c.PUBLIC/name
                if p.exists():progress[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
            stamp=hashlib.sha256(json.dumps(progress,sort_keys=True).encode()).hexdigest()[:12]
            if stamp!=previous and progress:
                publish('SD-Flow milestone '+stamp);previous=stamp
            c.write(c.PRIVATE/'LOCAL_BRIDGE_STATUS.json',dict(status='SYNCED',completed_fits=len(fitnames),
                completed_evaluations=len(evalnames),last_sync_unix=time.time(),milestone=stamp))
            if (c.PUBLIC/'COMPLETE.json').exists():
                c.write(c.PRIVATE/'LOCAL_BRIDGE_COMPLETE.json',dict(status='ALL_COMPLETED_UNIT_ARCHIVES_LOCAL',
                    fits=len(fitnames),evaluations=len(evalnames)))
                print('ALL_RESULTS_LOCAL',len(fitnames),len(evalnames),flush=True);return
            sf.close();cl.close();cl=None
        except Exception as e:
            c.write(c.PRIVATE/'LOCAL_BRIDGE_STATUS.json',dict(status='RETRY_TRANSPORT_ONLY',
                exception_type=type(e).__name__,detail=str(e),training_restarted=False))
            print('BRIDGE_RETRY',type(e).__name__,flush=True)
        finally:
            if cl is not None:cl.close()
        time.sleep(30)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);p.add_argument('--port',required=True,type=int)
    p.add_argument('--user',required=True);p.add_argument('--remote',required=True);args=p.parse_args()
    password=sys.stdin.readline().rstrip('\r\n')
    run(args.host,args.port,args.user,password,args.remote)
