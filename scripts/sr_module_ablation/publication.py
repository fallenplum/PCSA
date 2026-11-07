"""Publish only registered code and nonidentifying experiment aggregates."""
import csv
import io
import json
import os
import subprocess
from copy import deepcopy
import re
import math
from . import common as c
from scripts.common_flow_state_encoder_factorial import publication as original


BASE = '87858b1e88f1f7a9c8bcec5882594176253f6fcf'
BRANCH = 'codex/sr-module-ablation-record100-v1'


def review_json(value, path):
    checked = deepcopy(value)
    if path.name.startswith('P0_ACCEPTANCE'):
        sample = checked.get('source_sample', {})
        hashes = sample.get('shared_source_tensor_sha256', {})
        assert all(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest)
                   for digest in hashes.values())
        if hashes:
            sample['shared_source_tensor_sha256'] = {
                name + '_sha256': digest for name, digest in hashes.items()}
    if path.parent == c.PUBLIC / 'evaluation_receipts':
        assert value['unit'] in c.units() and value['status'] == 'COMPLETE'
        assert value['target_used_for_selection'] is False and value['new_optimizer_updates'] == 0
        assert set(value['outputs']) == {'source', 'target'}
        domains = {'HUST', 'RWTH', 'ISU_ILCC', 'MATR', 'CALCE', 'MICH',
                   'SNL', 'Stanford_2', 'Tongji', 'UL_PUR'}
        for block in value['outputs'].values():
            assert set(block) == {'scoring', 'cells', 'archive_sha256',
                                  'independent_checks', 'maximum_scoring_difference'}
            original.digest(block['archive_sha256'])
            for row in block['scoring'].values():
                original.scalar_metrics(row, True, domains)
        checked['outputs']['heldout_domain_aggregates'] = checked['outputs'].pop('target')
        assert set(value['inference_cost']) == {'source', 'target'}
        checked['inference_cost']['heldout_domain_cost'] = checked['inference_cost'].pop('target')
        replay = value['source_selected_replay_maximum_encoded_differences']
        assert set(replay) == {'queries', 'learned_anchor', 'prediction'}
        assert all(type(item) in (int, float) and math.isfinite(item) and item >= 0
                   for item in replay.values())
        checked['source_selected_replay_maximum_encoded_differences'] = {
            'maximum_' + field + '_encoded_difference': item for field, item in replay.items()}
    original.private_guard(checked)


def review():
    paths = []
    for folder in (c.ROOT / 'scripts/sr_module_ablation', c.CONFIG, c.PUBLIC, c.REPORT):
        paths.extend(path for path in folder.rglob('*') if path.is_file()
                     and path.suffix in ('.py', '.json', '.csv', '.md'))
    paths.extend((c.ROOT / 'tests').glob('test_sr_module_ablation*.py'))
    snapshots = {}
    for path in sorted(set(paths)):
        raw = path.read_bytes()
        assert b'\r' not in raw
        text = raw.decode('utf-8')
        original.public_guard(text)
        if path.suffix == '.json':
            review_json(json.loads(text), path)
        if path.suffix == '.csv':
            fields = csv.DictReader(io.StringIO(text)).fieldnames or []
            assert not {field.lower() for field in fields}.intersection(original.PRIVATE_FIELDS | {'id'})
        snapshots[path] = raw
    original._REVIEWED_BYTES = snapshots
    return sorted(snapshots)


def git(*args, input_bytes=None, index=None):
    environment = dict(os.environ, GIT_TERMINAL_PROMPT='0')
    if index is not None:
        environment['GIT_INDEX_FILE'] = str(index.resolve())
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0
    result = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'http.version=HTTP/1.1', *args],
        cwd=c.ROOT, capture_output=True, input=input_bytes, timeout=55,
        env=environment, creationflags=flags)
    if result.returncode:
        c.write(c.PRIVATE / 'PUBLICATION_ERROR.json', dict(command=list(args),
            returncode=result.returncode, stderr=result.stderr.decode('utf-8', errors='replace')))
        raise RuntimeError('REGISTERED_BRANCH_PUBLICATION_FAILED')
    return result.stdout.decode('utf-8').strip('\r\n')


def publish(message):
    original.c, original.BASE, original.BRANCH = c, BASE, BRANCH
    original.git, original.review = git, review
    original.publish(message)
