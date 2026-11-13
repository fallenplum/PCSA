"""Share only reviewed code, configuration, hashes and aggregate evidence."""
from pathlib import Path
import os
import subprocess
from . import common as c
from scripts.causal_delta_bridge.common import public_guard

BRANCH='codex/state-dynamics-shared-flow-v1'
BASE='a492c08627033b9ba93e6f8a15930e69d4a844fc'
REMOTE='https://github.com/fallenplum/PCSA.git'


def allowed():
    paths=[c.ROOT/'.gitignore',c.ROOT/'configs/state_dynamics_shared_flow_v1.json',c.ROOT/'tests/test_state_dynamics_shared_flow.py']
    for root in [c.ROOT/'scripts/state_dynamics_shared_flow',c.PUBLIC,c.REPORT]:
        paths += [p for p in root.rglob('*') if p.is_file() and p.suffix in ['.py','.md','.json','.csv']]
    return sorted(set(paths))


def review():
    paths=allowed()
    for p in paths:
        assert p.is_relative_to(c.ROOT) and not p.is_relative_to(c.PRIVATE)
        raw=p.read_bytes();assert b'\r' not in raw,p
        public_guard(raw.decode('utf-8'))
        if p.suffix=='.json':public_guard(c.read(p))
    return paths


def git(*args):
    p=subprocess.run(['git','-c','core.autocrlf=false','-c','http.version=HTTP/1.1',*args],cwd=c.ROOT,
        capture_output=True,text=True,timeout=55,env=dict(os.environ,GIT_TERMINAL_PROMPT='0'))
    if p.returncode:
        c.write(c.PRIVATE/'PUBLICATION_ERROR.json',dict(command=list(args),returncode=p.returncode,stderr=p.stderr))
        raise RuntimeError('GIT_TRANSPORT_OR_IDENTITY_FAILURE')
    return p.stdout.strip()


def publish(message):
    assert git('branch','--show-current')==BRANCH
    git('merge-base','--is-ancestor',BASE,'HEAD')
    paths=review();relative=[p.relative_to(c.ROOT).as_posix() for p in paths]
    changes=set(git('diff','--name-only').splitlines())|set(git('diff','--cached','--name-only').splitlines())
    assert not changes-set(relative),'UNREVIEWED_TRACKED_CHANGE'
    git('add','--',*relative)
    if git('diff','--cached','--name-only'):git('commit','-m','research: '+message)
    head=git('rev-parse','HEAD');git('push',REMOTE,head+':refs/heads/'+BRANCH)
    actual=git('ls-remote','--heads',REMOTE,'refs/heads/'+BRANCH).split()[0]
    assert head==actual
    c.write(c.PRIVATE/'PUBLICATION_RECEIPT.json',dict(status='PUSHED_VERIFIED',commit=head,
        remote_sha=actual,branch=BRANCH,shared_files=len(paths)))
    print('PUSHED_VERIFIED',head,flush=True)


if __name__=='__main__':
    import sys
    publish(' '.join(sys.argv[1:]))
