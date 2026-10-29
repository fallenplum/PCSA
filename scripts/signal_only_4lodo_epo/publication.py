"""Publish only this study's reviewed text and aggregates; never model files."""
from __future__ import annotations
import os
import subprocess
from . import common as c
from scripts.causal_delta_bridge.common import public_guard

def git(*args, timeout=55):
    p = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'http.version=HTTP/1.1', *args],
        cwd=c.ROOT, capture_output=True, timeout=timeout, env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    if p.returncode:
        c.write(c.PRIVATE / 'publication_errors' / (str(c.now()) + '.json'),
            {'args': list(args), 'returncode': p.returncode,
             'stdout': p.stdout.decode(errors='replace'), 'stderr': p.stderr.decode(errors='replace')})
        raise RuntimeError('GIT_FAILED_' + args[0] + '_' + str(p.returncode))
    return p.stdout.decode().strip()

def allowed_paths():
    pp = ['.gitignore', c.CONFIG.relative_to(c.ROOT).as_posix(), 'scripts/run_signal_only_4lodo_epo.py']
    for folder in (c.ROOT / 'scripts/signal_only_4lodo_epo', c.PUBLIC, c.REPORT):
        pp.extend(p.relative_to(c.ROOT).as_posix() for p in sorted(folder.rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.md', '.json', '.csv'))
    pp.extend(p.relative_to(c.ROOT).as_posix() for p in sorted((c.ROOT / 'tests').glob('test_epo_*.py')))
    return sorted(set(pp))

def publish(name):
    c.require(git('branch', '--show-current') == c.BRANCH, 'WRONG_PUBLICATION_BRANCH')
    pp = [p for p in allowed_paths() if (c.ROOT / p).is_file()]
    for rel in pp:
        p = c.ROOT / rel
        raw = p.read_bytes()
        c.require(b'\r' not in raw, 'PUBLIC_LF_REQUIRED_' + rel)
        public_guard(raw.decode('utf-8'))
        if p.suffix == '.json':
            public_guard(c.read(p))
    c.require(not set(git('diff', '--cached', '--name-only').splitlines()) - set(pp), 'UNREVIEWED_STAGED_FILES')
    c.require(not set(git('diff', '--name-only').splitlines()) - set(pp), 'UNRELATED_TRACKED_CHANGES')
    git('add', '--', *pp)
    if git('diff', '--cached', '--name-only'):
        git('commit', '-m', 'research: ' + name)
    commit = git('rev-parse', 'HEAD')
    receipt = {'status': 'LOCAL_COMMIT_TRANSPORT_PENDING', 'commit': commit, 'branch': c.BRANCH,
        'files': [{'path': p, 'sha256': c.sha(c.ROOT / p)} for p in pp], 'name': name}
    path = c.PRIVATE / 'publications' / (name + '.json')
    c.write(path, receipt)
    try:
        git('push', c.REMOTE, commit + ':refs/heads/' + c.BRANCH)
        remote = git('ls-remote', '--heads', c.REMOTE, 'refs/heads/' + c.BRANCH).split()
        c.require(remote and remote[0] == commit, 'REMOTE_SHA_NOT_VERIFIED')
        receipt.update(status='PUSHED_VERIFIED', remote_sha=remote[0])
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        receipt['transport_error'] = str(error)
    c.write(path, receipt)
    print('PUBLICATION', receipt['status'], commit, flush=True)
    return receipt

def safe_publish(name):
    try:
        return publish(name)
    except Exception as error:
        c.write(c.PRIVATE / 'publication_failures' / (str(c.now()) + '.json'),
            {'status': 'PUBLICATION_FAILED_RETAINED_LOCALLY', 'name': name,
             'error_type': type(error).__name__, 'private_error': str(error), 'repeat_training': False})
        print('PUBLICATION_FAILED_RETAINED_LOCALLY', type(error).__name__, flush=True)
        return None
