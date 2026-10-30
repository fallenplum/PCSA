"""Publish the reviewed finite task, including one authenticated archival move.

The frozen publisher only enumerates existing paths. This compatibility entry
also stages the deletion of one active-failure path whose identical original
bytes are preserved under resolved_incidents. No other deletion is accepted.
"""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.mamba_flow_fair_confirmation import common as c
from scripts.mamba_flow_fair_confirmation import publication as p

OLD = 'results/mamba_flow_fair_confirmation_v1/failures/HUST_B0-FAIR_seed42.json'
NEW = ('results/mamba_flow_fair_confirmation_v1/resolved_incidents/'
    'HUST_B0-FAIR_seed42_2b077938954b.json')
SOURCE_COMMIT = 'ce8d6bda7e2376d7438da0ab3d4ff60f6e56db97'
ORIGINAL_SHA = '2b077938954bb923c3933d904087b1898760026d6bbd77ae46f838a0e2dbbe57'


def main():
    c.require(p.git('branch', '--show-current') == c.BRANCH, 'EXACT_FAIR_BRANCH_REQUIRED')
    c.require(c.REMOTE == 'https://github.com/fallenplum/PCSA.git', 'EXACT_PCSA_REMOTE_REQUIRED')
    p.git('merge-base', '--is-ancestor', c.BASE, 'HEAD')
    p.git('merge-base', '--is-ancestor', SOURCE_COMMIT, 'HEAD')
    old = subprocess.run(['git', 'show', SOURCE_COMMIT + ':' + OLD], cwd=ROOT,
        capture_output=True, timeout=30, env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    c.require(old.returncode == 0 and old.stdout == (ROOT / NEW).read_bytes(),
        'ORIGINAL_FAILURE_NOT_PRESERVED_IDENTICALLY')
    c.require(not (ROOT / OLD).exists() and c.sha(ROOT / NEW) == ORIGINAL_SHA,
        'ARCHIVAL_MOVE_CHANGED')
    resolution_path = c.PUBLIC / 'resolved_incidents' / 'HUST_B0-FAIR_seed42_resolution.json'
    resolution = c.read(resolution_path)
    c.require(resolution['original_public_failure_sha256'] == ORIGINAL_SHA and
        resolution['status'] == 'RESOLVED_TELEMETRY_IO_WITHOUT_NEW_TRAJECTORY',
        'ARCHIVAL_RESOLUTION_CHANGED')
    move = dict(old_path=OLD, archived_path=NEW, source_commit=SOURCE_COMMIT,
        original_sha256=ORIGINAL_SHA, original_size_bytes=len(old.stdout),
        original_bytes_preserved=True, resolution_sha256=c.sha(resolution_path))
    c.write(c.PUBLIC / 'FINAL_PUBLICATION_ARCHIVAL_MOVE.json', dict(
        status='AUTHENTICATED_IDENTICAL_PUBLIC_FAILURE_ARCHIVE', archival_move=move,
        compatibility_publisher_sha256=c.sha(Path(__file__)),
        frozen_publication_module_modified=False, extra_deletions_allowed=0))
    paths = p.review_public_paths()
    tracked = set()
    for args in (('diff', '--cached', '--name-only'), ('diff', '--name-only')):
        tracked.update(p.git(*args).splitlines())
    c.require(not tracked - set(paths) - {OLD}, 'UNREVIEWED_TRACKED_CHANGE')
    deleted = set(p.git('diff', '--name-only', '--diff-filter=D').splitlines())
    deleted.update(p.git('diff', '--cached', '--name-only', '--diff-filter=D').splitlines())
    c.require(not deleted - {OLD}, 'UNAUTHENTICATED_DELETION')
    p.git('add', '--', *paths)
    if OLD in tracked:
        p.git('add', '--', OLD)
    if p.git('diff', '--cached', '--name-only'):
        p.git('commit', '-m', 'research: FAIR final reviewed delivery')
    head = p.git('rev-parse', 'HEAD')
    receipt_path = c.PRIVATE / 'publications' / 'FAIR final reviewed delivery.json'
    receipt = dict(status='LOCAL_COMMIT_TRANSPORT_PENDING', commit=head, branch=c.BRANCH,
        name='FAIR final reviewed delivery', archival_moves=[move],
        files=[dict(path=rel, sha256=c.sha(ROOT / rel)) for rel in paths])
    c.write(receipt_path, receipt)
    p.git('push', c.REMOTE, head + ':refs/heads/' + c.BRANCH)
    remote = p.git('ls-remote', '--heads', c.REMOTE, 'refs/heads/' + c.BRANCH).split()
    c.require(bool(remote) and remote[0] == head, 'EXACT_REMOTE_SHA_NOT_VERIFIED')
    receipt.update(status='PUSHED_VERIFIED', remote_sha=head)
    c.write(receipt_path, receipt)
    print('PUBLICATION_PUSHED_VERIFIED', head, flush=True)


if __name__ == '__main__':
    main()
