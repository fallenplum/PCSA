"""Exact text-only publication allowlist; private model/data artifacts excluded."""
import os
import subprocess
from . import common as c
from scripts.causal_delta_bridge.common import public_guard

def git(*args, timeout=30):
    result = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'http.version=HTTP/1.1', *args],
        cwd=c.ROOT, capture_output=True, timeout=timeout,
        env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    if result.returncode:
        c.write(c.PRIVATE / 'publication_errors' / (str(c.now()) + '.json'),
            {'args': list(args), 'returncode': result.returncode,
                'stdout': result.stdout.decode(errors='replace'),
                'stderr': result.stderr.decode(errors='replace')})
        raise RuntimeError('GIT_FAILED_' + args[0] + '_' + str(result.returncode))
    return result.stdout.decode().strip()

def allowed_paths():
    paths = ['.gitignore', c.CONFIG.relative_to(c.ROOT).as_posix(),
        'scripts/run_viq4lodo_baselines_attribution.py']
    for root in (c.ROOT / 'scripts/viq4lodo_baselines_attribution', c.PUBLIC, c.REPORT):
        paths.extend(p.relative_to(c.ROOT).as_posix() for p in sorted(root.rglob('*'))
            if p.is_file() and p.suffix in ('.py', '.md', '.json', '.csv'))
    paths.extend(p.relative_to(c.ROOT).as_posix() for p in sorted((c.ROOT / 'tests').glob('test_viq4lodo_*.py')))
    return sorted(set(paths))

def publish(name):
    c.require(git('branch', '--show-current') == c.BRANCH, 'WRONG_PUBLICATION_BRANCH')
    paths = [p for p in allowed_paths() if (c.ROOT / p).is_file()]
    for rel in paths:
        raw = (c.ROOT / rel).read_bytes()
        c.require(b'\r' not in raw, 'PUBLIC_LF_REQUIRED_' + rel)
        public_guard(raw.decode('utf-8'))
        if rel.endswith('.json'):
            public_guard(c.read(c.ROOT / rel))
    c.require(not set(git('diff', '--cached', '--name-only').splitlines()) - set(paths), 'UNREVIEWED_STAGED_FILES')
    c.require(not set(git('diff', '--name-only').splitlines()) - set(paths), 'UNRELATED_TRACKED_CHANGE')
    git('add', '--', *paths)
    if git('diff', '--cached', '--name-only'):
        git('commit', '-m', 'research: ' + name, timeout=55)
    commit = git('rev-parse', 'HEAD')
    receipt = {'status': 'LOCAL_COMMIT_TRANSPORT_PENDING', 'commit': commit,
        'branch': c.BRANCH, 'name': name,
        'files': [{'path': p, 'sha256': c.sha(c.ROOT / p)} for p in paths]}
    record = c.PRIVATE / 'publications' / (name + '.json')
    c.write(record, receipt)
    try:
        git('push', c.REMOTE, commit + ':refs/heads/' + c.BRANCH)
        remote = git('ls-remote', '--heads', c.REMOTE, 'refs/heads/' + c.BRANCH).split()
        c.require(bool(remote) and remote[0] == commit, 'REMOTE_SHA_NOT_VERIFIED')
        receipt.update(status='PUSHED_VERIFIED', remote_sha=commit)
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        receipt['transport_error'] = str(error)
    c.write(record, receipt)
    print('PUBLICATION', receipt['status'], commit, flush=True)
    return receipt

def safe_publish(name):
    try:
        return publish(name)
    except Exception as error:
        c.write(c.PRIVATE / 'publication_failures' / (str(c.now()) + '.json'),
            {'status': 'PUBLICATION_FAILED_RETAINED_LOCALLY', 'name': name,
                'error_type': type(error).__name__, 'private_error': str(error),
                'repeat_training': False})
        print('PUBLICATION_FAILED_RETAINED_LOCALLY', type(error).__name__, flush=True)
        return None
