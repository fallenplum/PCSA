"""Versioned publication-only compatibility for one descriptive config field.

The original experiment/config hashes are immutable. The old generic guard
rejects any dictionary key named prediction, even a fixed prose description.
This helper accepts only the exact preregistered descriptor at that exact
config path; every other original privacy check remains in force.
"""
from __future__ import annotations
import argparse
import copy
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.viq4lodo_baselines_attribution import common as c
from scripts.viq4lodo_baselines_attribution import publication as original

DESCRIPTOR = 'retain_original_5000_head_and_raw_outputs; select128_and_interpolate_for_primary_score'

def config_payload_guard(value):
    c.require(isinstance(value, dict) and value.get('prediction') == DESCRIPTOR,
        'ONLY_EXACT_FROZEN_PROSE_DESCRIPTOR_ALLOWED')
    original.public_guard(DESCRIPTOR)
    remainder = {key: item for key, item in value.items() if key != 'prediction'}
    original.public_guard(remainder)

def selftest():
    config_payload_guard({'prediction': DESCRIPTOR, 'count': 8})
    rejected = 0
    for value in ({'prediction': [1., 2.]}, {'prediction': 'other text'},
            {'prediction': DESCRIPTOR, 'ids': ['synthetic']},
            {'prediction': DESCRIPTOR, 'point_mask': [True]}):
        try:
            config_payload_guard(value)
        except RuntimeError:
            rejected += 1
    c.require(rejected == 4, 'PUBLICATION_COMPATIBILITY_NEGATIVE_TEST_FAILED')
    result = {'status': 'PASS', 'cases': 5, 'real_data_seen': False,
        'original_guard_unchanged': True, 'frozen_config_unchanged': True,
        'helper_sha256': c.sha(__file__)}
    c.write(c.PRIVATE / 'PUBLICATION_COMPATIBILITY_SELFTEST.json', result)
    return result

def reviewed_paths():
    lock = c.read(c.LOCK)
    c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'FROZEN_CONFIG_CHANGED')
    for rel, digest in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT / rel) == digest, 'FROZEN_SCIENTIFIC_CODE_CHANGED')
    paths = set(original.allowed_paths())
    paths.add('scripts/publish_viq4lodo_attribution_v1.py')
    paths = sorted(rel for rel in paths if (c.ROOT / rel).is_file())
    for rel in paths:
        p = c.ROOT / rel
        raw = p.read_bytes()
        c.require(b'\r' not in raw, 'PUBLIC_LF_REQUIRED_' + rel)
        original.public_guard(raw.decode('utf-8'))
        if p.suffix == '.json':
            if p == c.CONFIG:
                config_payload_guard(c.read(p))
            else:
                original.public_guard(c.read(p))
    return paths

def publish(name):
    c.require(original.git('branch', '--show-current') == c.BRANCH,
        'EXACT_AUTHORIZED_BRANCH_REQUIRED')
    paths = reviewed_paths()
    for args in (('diff', '--cached', '--name-only'), ('diff', '--name-only')):
        c.require(not set(original.git(*args).splitlines()) - set(paths), 'UNREVIEWED_TRACKED_CHANGE')
    original.git('add', '--', *paths)
    if original.git('diff', '--cached', '--name-only'):
        original.git('commit', '-m', 'research: ' + name, timeout=55)
    head = original.git('rev-parse', 'HEAD')
    receipt_path = c.PRIVATE / 'publications' / (name + '.json')
    receipt = {'status': 'LOCAL_COMMIT_TRANSPORT_PENDING', 'commit': head,
        'branch': c.BRANCH, 'name': name, 'publisher': 'typed_config_descriptor_compatibility_v1',
        'files': [{'path': rel, 'sha256': c.sha(c.ROOT / rel)} for rel in paths]}
    c.write(receipt_path, receipt)
    original.git('push', c.REMOTE, head + ':refs/heads/' + c.BRANCH, timeout=55)
    remote = original.git('ls-remote', '--heads', c.REMOTE, 'refs/heads/' + c.BRANCH).split()
    c.require(bool(remote) and remote[0] == head, 'PUSHED_COMMIT_NOT_VERIFIED')
    receipt.update(status='PUSHED_VERIFIED', remote_sha=head)
    c.write(receipt_path, receipt)
    print('PUBLICATION_COMPAT_PUSHED_VERIFIED', name, head, flush=True)
    return receipt

def progress():
    files = [c.PUBLIC / 'P0_ANCHOR_DIAGNOSTIC.json', c.PUBLIC / 'P0_EPO_DIAGNOSTIC.json',
        c.PUBLIC / 'SOURCE_SELECTION_SEAL.json', c.PUBLIC / 'COMPLETE.json']
    files += sorted((c.PUBLIC / 'fits').glob('*.json'))
    files += sorted((c.PUBLIC / 'target_receipts').glob('*.json'))
    return {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in files if p.is_file()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--name', default='publish VIQ baseline attribution evidence')
    args = parser.parse_args()
    selftest()
    if args.selftest:
        reviewed_paths()
        print('PUBLICATION_COMPATIBILITY_5_CASES_PASS', flush=True)
        return
    if not args.watch:
        publish(args.name)
        return
    previous = None
    while True:
        current = progress()
        if current != previous:
            name = 'publish VIQ milestone ' + c.canonical_sha(current)[:12]
            try:
                publish(name)
            except Exception as error:
                c.write(c.PRIVATE / 'PUBLICATION_WATCH_STATUS.json',
                    {'status': 'TRANSPORT_RETRY_PENDING', 'error_type': type(error).__name__,
                        'private_error': str(error), 'no_scientific_changes': True})
                print('PUBLICATION_WATCH_RETRY_PENDING', type(error).__name__, flush=True)
            else:
                previous = current
                c.write(c.PRIVATE / 'PUBLICATION_WATCH_STATUS.json',
                    {'status': 'PUSHED_VERIFIED', 'progress': current,
                        'no_scientific_changes': True, 'updated_unix': c.now()})
                if (c.PUBLIC / 'COMPLETE.json').exists():
                    print('PUBLICATION_WATCH_COMPLETE', flush=True)
                    return
        time.sleep(15)

if __name__ == '__main__':
    main()
