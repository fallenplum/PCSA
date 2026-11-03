"""Publish an explicit redacted view; preserve original scientific receipts.

Use this exporter for final updates. The original milestone publisher would
otherwise stage the unredacted canonical acceptance log again. A deliberately
modified canonical P0 in the source worktree is expected after publication.
No scientific file, receipt, execution lock or original COMPLETE is rewritten.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_loss_attribution import common as c
from scripts.multiprefix_loss_attribution import publication as p

P0 = 'results/' + c.STAGE + '/P0_ACCEPTANCE.json'
MANIFEST = c.PUBLIC / 'FINAL_PUBLIC_EXPORT_MANIFEST.json'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def redact_acceptance(raw):
    original = json.loads(raw)
    assert isinstance(original['pytest_summary'], str)
    view = deepcopy(original)
    # Match only a user-workspace prefix before the registered test filename.
    # No original account name or absolute workspace is embedded in this tool.
    pattern = r'/(?:data[0-9]+|home|mnt)/[^\s:]+/(tests/test_multiprefix_loss_attribution\.py)'
    value, count = re.subn(pattern, r'<SERVER_WORKSPACE>/\1', original['pytest_summary'])
    assert count == 1, 'EXACTLY_ONE_PRE_REGISTERED_ENVIRONMENT_PATH_EXPECTED'
    view['pytest_summary'] = value
    unchanged = deepcopy(view)
    unchanged['pytest_summary'] = original['pytest_summary']
    assert unchanged == original
    exported = (json.dumps(view, ensure_ascii=False, sort_keys=True, indent=2,
                           allow_nan=False) + '\n').encode('utf-8')
    assert digest(exported) != digest(raw)
    return exported


def git(*args, data=None, isolated_index=None):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
    if isolated_index is not None:
        env['GIT_INDEX_FILE'] = str(isolated_index)
    started = time.time()
    c.write(c.PRIVATE/'FINAL_EXPORT_LAST_OPERATION.json', dict(
        command=list(args), status='STARTED', unix=started))
    result = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c',
                             'core.fsmonitor=false', '-c', 'core.untrackedCache=false', '-c',
                             'http.version=HTTP/1.1', *args], cwd=ROOT, env=env,
                            input=data, capture_output=True, timeout=90)
    c.write(c.PRIVATE/'FINAL_EXPORT_LAST_OPERATION.json', dict(
        command=list(args), status='RETURNED', returncode=result.returncode,
        elapsed_seconds=time.time()-started))
    if result.returncode:
        c.write(c.PRIVATE/'FINAL_EXPORT_GIT_FAILURE.json', dict(
            command=list(args), returncode=result.returncode,
            stderr=result.stderr.decode('utf-8', errors='replace')))
        raise RuntimeError('FINAL_EXPORT_GIT_OPERATION_FAILED')
    return result.stdout


def prepare():
    c.verify_lock()
    c.verify_source_seal()
    complete = c.read(c.PUBLIC/'COMPLETE.json')
    delivery = c.read(c.PUBLIC/'LOCAL_DELIVERY_VERIFICATION.json')
    bridge = c.read(c.PRIVATE/'LOCAL_BRIDGE_COMPLETE.json')
    assert complete['status'] == 'COMPLETE_VERIFIED'
    assert delivery['status'] == 'PASS'
    assert bridge['status'] == 'ALL_COMPLETED_UNIT_ARCHIVES_LOCAL'
    for row in complete['outputs']:
        assert c.sha(ROOT/row['path']) == row['sha256'], row['path']
    original = (ROOT/P0).read_bytes()
    exported = redact_acceptance(original)
    records = []
    for path in p.review():
        if path == MANIFEST:
            continue
        relative = path.relative_to(ROOT).as_posix()
        raw_sha = c.sha(path)
        records.append(dict(path=relative, canonical_sha256=raw_sha,
            exported_sha256=digest(exported) if relative == P0 else raw_sha,
            transform='pytest_summary_environment_path_only' if relative == P0 else 'none'))
    assert sum(row['transform'] != 'none' for row in records) == 1
    manifest = dict(status='EXPLICIT_PUBLIC_VIEW_DEFINED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        original_server_COMPLETE_sha256=c.sha(c.PUBLIC/'COMPLETE.json'),
        local_delivery_verification_sha256=c.sha(c.PUBLIC/'LOCAL_DELIVERY_VERIFICATION.json'),
        private_core_file_index_sha256=delivery['private_core_file_index_sha256'],
        canonical_P0_sha256=digest(original), exported_P0_sha256=digest(exported),
        redacted_json_pointer='/pytest_summary', replacement_count=1,
        scientific_values_or_outcomes_changed=False,
        original_P0_LOCK_COMPLETE_preserved_locally_and_on_server=True,
        original_COMPLETE_and_lock_P0_references='original_evidence_bytes_not_redacted_public_P0',
        pytest_output_sha256_reference='original_private_pytest_log_not_public_summary_text',
        public_view_validation='exported_sha256_in_this_manifest;do_not_silently_substitute_original_receipt_hashes',
        expected_source_worktree_difference=[P0],
        expected_difference_scope='reviewed_stage_inventory_only;unrelated_worktree_files_not_staged_or_scanned',
        original_milestone_environment_path_in_git_history=True,
        history_rewritten=False, force_push=False,
        full_file_inventory_excludes_this_self_referential_manifest=True,
        file_count=len(records), files=records)
    c.write(MANIFEST, manifest)
    reviewed = p.review()
    assert set(reviewed) == {ROOT/row['path'] for row in records} | {MANIFEST}
    return reviewed, manifest, exported


def verify_git_blobs(head, paths, manifest):
    expected = {row['path']: row['exported_sha256'] for row in manifest['files']}
    expected[MANIFEST.relative_to(ROOT).as_posix()] = c.sha(MANIFEST)
    names = [path.relative_to(ROOT).as_posix() for path in paths]
    raw = git('cat-file', '--batch', data=('\n'.join(head+':'+name for name in names)+'\n').encode())
    offset = 0
    for name in names:
        end = raw.index(b'\n', offset)
        header = raw[offset:end].split()
        assert len(header) == 3 and header[1] == b'blob'
        size = int(header[2])
        block = raw[end+1:end+1+size]
        assert len(block) == size and digest(block) == expected[name], name
        assert raw[end+1+size:end+2+size] == b'\n'
        offset = end+2+size
    assert offset == len(raw)
    return len(names)


def publish(message):
    assert git('branch', '--show-current').decode().strip() == p.BRANCH
    git('merge-base', '--is-ancestor', p.BASE, 'HEAD')
    assert not git('diff', '--cached', '--name-only', '-z'), 'EXISTING_STAGED_CHANGES'
    paths, manifest, exported = prepare()
    relative = [path.relative_to(ROOT).as_posix() for path in paths]
    # An isolated index starts from HEAD and receives only reviewed paths.
    # Unrelated historical worktree files are neither refreshed nor staged.
    parent = git('rev-parse', 'HEAD').decode().strip()
    canonical_sha = c.sha(ROOT/P0)
    index_name = git('rev-parse', '--git-path', 'index').decode().strip()
    default_index = Path(index_name)
    if not default_index.is_absolute():
        default_index = ROOT/default_index
    index_before = c.sha(default_index)
    isolated = c.PRIVATE/'FINAL_EXPORT_INDEX'
    if isolated.exists():
        isolated.unlink()
    git('read-tree', 'HEAD', isolated_index=isolated)
    assert all('\n' not in name and '\0' not in name for name in relative)
    # Stage only these already-reviewed exact bytes, without a worktree scan
    # or clean-filter process. All reviewed files are UTF-8/LF plain text.
    blobs = git('hash-object', '-w', '--no-filters', '--stdin-paths',
                data=('\n'.join(relative)+'\n').encode()).decode().splitlines()
    assert len(blobs) == len(relative)
    entries = b''.join(('100644 '+oid+'\t'+name+'\0').encode()
                       for name, oid in zip(relative, blobs))
    git('update-index', '-z', '--index-info', data=entries, isolated_index=isolated)
    public_blob = git('hash-object', '-w', '--stdin', data=exported).decode().strip()
    git('update-index', '--cacheinfo', '100644', public_blob, P0, isolated_index=isolated)
    staged = set(git('diff', '--cached', '--name-only', '-z', isolated_index=isolated).decode().split('\0'))-{''}
    assert staged <= set(relative)
    assert digest(git('show', ':'+P0, isolated_index=isolated)) == manifest['exported_P0_sha256']
    if staged:
        tree = git('write-tree', isolated_index=isolated).decode().strip()
        head = git('commit-tree', tree, '-p', parent, '-m', 'research: '+message).decode().strip()
    else:
        head = parent
    verified = verify_git_blobs(head, paths, manifest)
    assert c.sha(default_index) == index_before, 'DEFAULT_INDEX_CHANGED_CONCURRENTLY'
    if head != parent:
        git('update-ref', 'refs/heads/'+p.BRANCH, head, parent)
    # Update only index metadata. Preserve every canonical working file.
    git('read-tree', 'HEAD')
    assert c.sha(ROOT/P0) == canonical_sha
    for row in manifest['files']:
        assert c.sha(ROOT/row['path']) == row['canonical_sha256'], row['path']
    assert not git('diff', '--cached', '--name-only', '-z')
    git('push', p.REMOTE, head+':refs/heads/'+p.BRANCH)
    remote = git('ls-remote', '--heads', p.REMOTE, 'refs/heads/'+p.BRANCH).decode().split()
    assert remote[0] == head
    c.write(c.PRIVATE/'FINAL_PUBLICATION_RECEIPT.json', dict(status='PUSHED_VERIFIED',
        commit=head, remote_sha=head, branch=p.BRANCH,
        reviewed_exported_files=verified,
        public_manifest_sha256=c.sha(MANIFEST),
        canonical_original_P0_preserved=True,
        expected_canonical_worktree_difference=[P0],
        force_push=False))
    print('FINAL_REDACTED_EXPORT_PUSHED_VERIFIED', head, verified, flush=True)


def selftest():
    location = '/'.join(('', 'data9', 'synthetic_account', 'synthetic_run',
                         'tests', 'test_multiprefix_loss_attribution.py'))
    source = dict(pytest_summary='21 passed\n  '+location+':222: warning\n',
                  scalar=21, nested=dict(unchanged=True))
    output = json.loads(redact_acceptance(json.dumps(source).encode()))
    assert location not in output['pytest_summary']
    assert '<SERVER_WORKSPACE>/tests/' in output['pytest_summary']
    assert output['scalar'] == 21 and output['nested'] == source['nested']
    for summary in ('no matching path', source['pytest_summary']*2):
        try:
            redact_acceptance(json.dumps(dict(source, pytest_summary=summary)).encode())
        except AssertionError:
            pass
        else:
            raise AssertionError('PATH_COUNT_GUARD_FAILED')
    print('PUBLIC_EXPORT_SYNTHETIC_PASS 3_CASES MODEL_FORWARDS_0 OPTIMIZER_CALLS_0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--message', default='final loss attribution evidence and explicit public export')
    args = parser.parse_args()
    assert sum((args.selftest, args.dry_run, args.publish)) == 1
    if args.selftest:
        selftest()
    elif args.dry_run:
        paths, manifest, exported = prepare()
        print('PUBLIC_EXPORT_READY', len(paths), 'ONE_P0_LOG_PATH_REDACTED', digest(exported))
    else:
        publish(args.message)
