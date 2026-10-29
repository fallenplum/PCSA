"""Exact-path, aggregate-only publication; transport failure never reruns fits."""
from __future__ import annotations
import os
import subprocess
import time
from . import common as c

def git(*args,timeout=50):
    p=subprocess.run(['git','-c','core.autocrlf=false','-c','http.version=HTTP/1.1',*args],cwd=c.ROOT,
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0'),capture_output=True,timeout=timeout)
    if p.returncode:
        c.write(c.PRIVATE/'publication_errors'/(str(time.time_ns())+'.json'),
            {'args':list(args),'returncode':p.returncode,'stdout':p.stdout.decode(errors='replace'),'stderr':p.stderr.decode(errors='replace')})
        raise RuntimeError('GIT_FAILED_'+args[0]+'_'+str(p.returncode))
    return p.stdout.decode().strip()

def paths():
    result=['.gitignore','configs/BATTERY_MAMBA_PREFIX_FUTURE_V1.json','scripts/run_battery_mamba_prefix_future.py']
    for folder in ('scripts/battery_mamba_prefix_future','src/models/battery_mamba_prefix_future','report/mamba_prior_art',f'results/{c.STAGE}',f'report/{c.STAGE}'):
        result.extend(p.relative_to(c.ROOT).as_posix() for p in sorted((c.ROOT/folder).rglob('*'))
                      if p.is_file() and p.suffix in ('.py','.md','.csv','.json'))
    result.extend(p.relative_to(c.ROOT).as_posix() for p in sorted((c.ROOT/'tests').glob('test_battery_mamba*.py')))
    return sorted(set(result))

def publish(name):
    c.require(git('branch','--show-current')==c.BRANCH,'PUBLICATION_WRONG_BRANCH')
    pp=paths(); records=[]
    for rel in pp:
        path=c.ROOT/rel
        if not path.exists():continue
        raw=path.read_bytes()
        c.require(b'\r' not in raw,'PUBLIC_LF_REQUIRED_'+rel)
        c.public_guard(raw.decode('utf-8'))
        if path.suffix=='.json':c.public_guard(c.read(path))
        records.append({'path':rel,'sha256':c.sha(path)})
    actual=[r['path'] for r in records]
    staged=git('diff','--cached','--name-only').splitlines()
    c.require(not set(staged)-set(actual),'UNREVIEWED_STAGED_PATH')
    c.require(not set(git('diff','--name-only').splitlines())-set(actual),'UNRELATED_TRACKED_CHANGES')
    git('add','--',*actual)
    if git('diff','--cached','--name-only'):
        git('commit','-m','research: '+name)
    commit=git('rev-parse','HEAD')
    receipt={'name':name,'status':'LOCAL_COMMIT_TRANSPORT_PENDING','commit':commit,'branch':c.BRANCH,'files':records}
    c.write(c.PRIVATE/'publications'/(name+'.json'),receipt)
    # One bounded transport attempt per completed unit. Continue scientific work
    # if unavailable and flush this exact branch at final delivery.
    try:
        git('push',c.REMOTE,commit+':refs/heads/'+c.BRANCH)
        remote=git('ls-remote','--heads',c.REMOTE,'refs/heads/'+c.BRANCH).split()
        c.require(remote and remote[0]==commit,'REMOTE_SHA_NOT_YET_VERIFIED')
        receipt.update(status='PUSHED_VERIFIED',remote_sha=remote[0])
    except (RuntimeError,subprocess.TimeoutExpired) as error:
        receipt['transport_error']=str(error)
    c.write(c.PRIVATE/'publications'/(name+'.json'),receipt)
    print('PUBLICATION',receipt['status'],commit,flush=True)
    return receipt
