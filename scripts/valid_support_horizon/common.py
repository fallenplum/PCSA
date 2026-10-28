from __future__ import annotations
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from scripts.causal_delta_bridge.common import public_guard, array_sha, canonical_sha

ROOT = Path(__file__).resolve().parents[2]
STAGE = "valid_support_horizon_study_20261028"
PRIVATE = ROOT / ".cache" / STAGE
PUBLIC = ROOT / "results" / STAGE
REPORT = ROOT / "report" / STAGE
CONFIG = ROOT / "configs/VALID_SUPPORT_HORIZON_STUDY_20261028.json"
LOCK = REPORT / "EXECUTION_LOCK.json"
AUDIT_ROOT = ROOT.parent / "_target_validity_worktree"
AUDIT_PRIVATE = AUDIT_ROOT / ".cache/target_observation_validity_20261028"
OLD_ROOT = ROOT.parent / "_causal_delta_bridge_20261028_worktree"
OLD_PRIVATE = OLD_ROOT / ".cache/causal_delta_bridge_20261028"
BASE = "6c133207774a9155eab3aca9950fc9578bf9fea8"
BRANCH = "codex/valid-support-horizon-study-20261028"
REMOTE = "https://github.com/fallenplum/PCSA.git"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR", "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407)
ARMS = ("N", "A", "D")
RIDGES = ("S", "A", "D")

def require(ok, why):
    if not ok: raise RuntimeError(why)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path, value, *, exclusive=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    require(not exclusive or not path.exists(),"EXCLUSIVE_ARTIFACT_EXISTS")
    temp=path.with_name(path.name+".tmp")
    with temp.open("w",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    temp.replace(path)

def save_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    with temp.open("wb") as f: np.savez_compressed(f,**arrays)
    temp.replace(path)

def load_npz(path, keys=None):
    with np.load(path,allow_pickle=False) as a:
        if keys is not None: require(set(keys)<=set(a.files),"MISSING_NPZ_FIELDS")
        return {k:a[k].copy() for k in (a.files if keys is None else keys)}

def query_cycles():
    return np.rint(np.linspace(101.,5000.,128,dtype=np.float64)).astype(np.int64)

def query_indices(): return query_cycles()-1

def source_domain_counts(manifest):
    return np.array([r['domain_count'] for r in manifest['source_query_support']],dtype=np.int64)

def authenticated(root, item):
    root=Path(root).resolve();p=(root/item['path']).resolve()
    require(p.is_relative_to(root) and sha(p)==item['sha256'],"ARTIFACT_HASH_OR_ROOT_CHANGED")
    return p

def git(*args):
    p=subprocess.run(['git','-c','core.autocrlf=false','-c','http.version=HTTP/1.1',
        '-c','http.sslBackend=schannel',*args],cwd=ROOT,env=dict(os.environ,GIT_TERMINAL_PROMPT='0'),
        capture_output=True,timeout=60)
    if p.returncode:
        write(PRIVATE/'git_errors'/(str(time.time_ns())+'.json'),{'args':list(args),'returncode':p.returncode,
              'stdout':p.stdout.decode(errors='replace'),'stderr':p.stderr.decode(errors='replace')})
        raise RuntimeError('GIT_FAILED_'+args[0]+'_'+str(p.returncode))
    return p.stdout

def remote_head():
    fields=git('ls-remote','--heads',REMOTE,'refs/heads/'+BRANCH).decode().split()
    require(not fields or (len(fields)==2 and fields[1]=='refs/heads/'+BRANCH),'REMOTE_BRANCH_MISMATCH')
    return fields[0] if fields else None

def publish(paths,name,message):
    """Persist the exact commit before transport; failures never retrain a fit."""
    receipt=PRIVATE/'publications'/(name+'.json')
    pending=PRIVATE/'publications'/(name+'.pending.json')
    if receipt.exists():
        saved=read(receipt);require(saved['status']=='PUSHED_VERIFIED','BAD_PUBLICATION_RECEIPT')
        git('merge-base','--is-ancestor',saved['commit'],'HEAD')
        return saved
    if pending.exists():
        saved=read(pending)
        require(git('rev-parse','HEAD').decode().strip()==saved['commit'],'PENDING_PUBLICATION_HEAD_CHANGED')
    else:
        require(paths and len(paths)==len(set(paths)),'EXACT_PATH_LIST_REQUIRED')
        allowed=('scripts/valid_support_horizon/','scripts/run_valid_support_horizon.py',
                 'tests/test_valid_support_horizon','configs/VALID_SUPPORT_HORIZON_STUDY_20261028.json',
                 f'report/{STAGE}/',f'results/{STAGE}/')
        files=[]
        for relative in paths:
            require(relative=='.gitignore' or relative.startswith(allowed),'PUBLIC_PATH_OUTSIDE_STAGE')
            path=(ROOT/relative).resolve();require(path.is_relative_to(ROOT.resolve()),'PUBLIC_PATH_ESCAPE')
            b=path.read_bytes();require(b'\r' not in b,'PUBLIC_TEXT_REQUIRES_LF')
            public_guard(b.decode('utf-8'))
            if path.suffix=='.json':public_guard(read(path))
            files.append({'path':relative,'sha256':hashlib.sha256(b).hexdigest()})
        parent=git('rev-parse','HEAD').decode().strip();before=remote_head()
        require(before==parent or before is None and parent==BASE,'REMOTE_PARENT_DIVERGENCE')
        require(not git('diff','--cached','--name-only').strip(),'UNREVIEWED_STAGED_CHANGES')
        require(set(git('diff','--name-only').decode().splitlines())<=set(paths),'UNRELATED_TRACKED_CHANGES')
        git('add','--',*paths)
        require(set(git('diff','--cached','--name-only').decode().splitlines())<=set(paths),'UNREVIEWED_INDEX_PATH')
        git('commit','-m',message)
        commit=git('rev-parse','HEAD').decode().strip()
        for r in files:require(hashlib.sha256(git('show',commit+':'+r['path'])).hexdigest()==r['sha256'],'GIT_BLOB_CHANGED')
        saved={'status':'COMMITTED_PENDING_TRANSPORT','commit':commit,'parent':parent,'files':files,'branch':BRANCH}
        write(pending,saved,exclusive=True)
    attempts=[]
    for attempt in range(3):
        current=remote_head()
        require(current in (saved['parent'],saved['commit'],None),'REMOTE_CHANGED_DURING_TRANSPORT')
        if current==saved['commit']:break
        try:
            git('push',REMOTE,saved['commit']+':refs/heads/'+BRANCH)
            attempts.append({'attempt':attempt+1,'returncode':0})
        except (RuntimeError,subprocess.TimeoutExpired) as e:
            attempts.append({'attempt':attempt+1,'error_type':type(e).__name__})
        if remote_head()==saved['commit']:break
    require(remote_head()==saved['commit'],'PUBLISH_TRANSPORT_PENDING_NO_RETRAIN')
    saved.update(status='PUSHED_VERIFIED',remote_sha=saved['commit'],transport_attempts=attempts)
    write(receipt,saved)
    return saved
