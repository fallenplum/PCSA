"""Exact text-only publication scope for the twelve-fit confirmation."""
import os
import subprocess
import time
from . import common as c
from scripts.causal_delta_bridge.common import public_guard


def git(*args, timeout=55):
    run = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'http.version=HTTP/1.1', *args],
        cwd=c.ROOT, capture_output=True, timeout=timeout,
        env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    if run.returncode:
        c.write(c.PRIVATE/'publication_errors'/(str(c.now())+'.json'),
            {'args': list(args), 'returncode': run.returncode,
             'stdout': run.stdout.decode(errors='replace'), 'stderr': run.stderr.decode(errors='replace')})
        raise RuntimeError('GIT_FAILED_'+args[0]+'_'+str(run.returncode))
    return run.stdout.decode().strip()


def allowed_paths():
    paths = ['.gitignore', c.CONFIG.relative_to(c.ROOT).as_posix(),
        'scripts/run_mamba_flow_fair_confirmation.py']
    for root in (c.ROOT/'scripts/mamba_flow_fair_confirmation', c.PUBLIC, c.REPORT):
        paths += [p.relative_to(c.ROOT).as_posix() for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.md', '.json', '.csv')]
    paths += [p.relative_to(c.ROOT).as_posix()
        for p in sorted((c.ROOT/'tests').glob('test_mamba_flow_fair_*.py'))]
    return sorted(set(p for p in paths if (c.ROOT/p).is_file()))


def review_public_paths():
    paths = allowed_paths()
    for rel in paths:
        raw = (c.ROOT/rel).read_bytes()
        c.require(b'\r' not in raw, 'PUBLIC_ARTIFACT_REQUIRES_LF_'+rel)
        public_guard(raw.decode('utf-8'))
        if rel.endswith('.json'):
            public_guard(c.read(c.ROOT/rel))
    return paths


def publish(name):
    c.require(git('branch','--show-current') == c.BRANCH, 'EXACT_FAIR_BRANCH_REQUIRED')
    c.require(c.REMOTE == 'https://github.com/fallenplum/PCSA.git', 'EXACT_PCSA_REMOTE_REQUIRED')
    git('merge-base','--is-ancestor',c.BASE,'HEAD')
    paths = review_public_paths()
    for args in (('diff','--cached','--name-only'), ('diff','--name-only')):
        c.require(not set(git(*args).splitlines())-set(paths), 'UNREVIEWED_TRACKED_CHANGE')
    git('add','--',*paths)
    if git('diff','--cached','--name-only'):
        git('commit','-m','research: '+name)
    head = git('rev-parse','HEAD')
    receipt_path = c.PRIVATE/'publications'/(name+'.json')
    receipt = dict(status='LOCAL_COMMIT_TRANSPORT_PENDING', commit=head, branch=c.BRANCH,
        name=name, files=[{'path': rel, 'sha256': c.sha(c.ROOT/rel)} for rel in paths])
    c.write(receipt_path, receipt)
    git('push',c.REMOTE,head+':refs/heads/'+c.BRANCH)
    remote = git('ls-remote','--heads',c.REMOTE,'refs/heads/'+c.BRANCH).split()
    c.require(bool(remote) and remote[0]==head, 'EXACT_REMOTE_SHA_NOT_VERIFIED')
    receipt.update(status='PUSHED_VERIFIED', remote_sha=head)
    c.write(receipt_path,receipt)
    print('PUBLICATION_PUSHED_VERIFIED',head,flush=True)
    return receipt


def progress():
    paths = [c.LOCK,c.PUBLIC/'SOURCE_SELECTION_SEAL.json',c.PUBLIC/'COMPLETE.json']
    paths += sorted((c.PUBLIC/'fits').glob('*.json'))
    paths += sorted((c.PUBLIC/'target_receipts').glob('*.json'))
    return {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in paths if p.is_file()}


def watch():
    previous = None
    while True:
        current = progress()
        if current != previous:
            try:
                publish('FAIR milestone '+c.canonical_sha(current)[:12])
            except Exception as error:
                c.write(c.PRIVATE/'PUBLICATION_WATCH_STATUS.json',
                    dict(status='TRANSPORT_RETRY_PENDING',error_type=type(error).__name__,
                         private_error=str(error),no_training_repeated=True))
                print('PUBLICATION_TRANSPORT_PENDING',type(error).__name__,flush=True)
            else:
                previous = current
                c.write(c.PRIVATE/'PUBLICATION_WATCH_STATUS.json',
                    dict(status='PUSHED_VERIFIED',updated_unix=c.now(),progress=current))
                if (c.PUBLIC/'COMPLETE.json').exists():
                    return
        time.sleep(15)
