"""Publish only reviewed stage code and scalar domain aggregates."""
from copy import deepcopy
from pathlib import Path
import csv
import hashlib
import io
import math
import os
import re
import subprocess
from . import common as c
from scripts.causal_delta_bridge.common import public_guard

BRANCH = 'codex/multiprefix-loss-attribution-v1'
BASE = '773fed26fe08a7319b9d33636c7124a481d49753'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
METRICS = {'MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE'}
COUNTS = {'cells', 'points'}
WINDOWS = {'full', 'near', 'mid', 'far800', 'far1000', 'tail'}
COUNTERS = {'independent_checks', 'validation_snapshots_replayed',
    'validation_snapshot_model_forward_calls', 'main_prediction_forward_calls',
    'source_analysis_forward_calls', 'new_optimizer_updates'}
NONNEGATIVE = {'maximum_scoring_difference', 'maximum_restored_query_encoded_difference',
    'maximum_restored_all_prediction_encoded_difference', 'seconds'}
EVAL_FIELDS = COUNTERS | NONNEGATIVE | {'status', 'unit', 'reused_archives', 'lock_sha256',
    'source_selection_seal_sha256', 'selected_checkpoint_sha256', 'outputs',
    'target_used_for_selection', 'restored_prediction_check'}
PRIVATE_FIELDS = {'battery_id', 'battery_ids', 'ids', 'cell_id', 'labels', 'label',
    'target_encoded', 'prediction', 'predictions', 'raw', 'point_mask', 'weights',
    'state_dict', 'password', 'access_token', 'api_key'}


def integer(value):
    assert type(value) is int and value >= 0, 'NONNEGATIVE_INTEGER_REQUIRED'


def number(value, nullable=False, nonnegative=False):
    if nullable and value is None:
        return
    assert type(value) in (int, float) and math.isfinite(value), 'FINITE_SCALAR_REQUIRED'
    assert not nonnegative or value >= 0, 'NONNEGATIVE_SCALAR_REQUIRED'


def digest(value):
    assert isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'SHA256_REQUIRED'


def private_guard(value):
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value)
        assert not {key.lower() for key in value}.intersection(PRIVATE_FIELDS), 'PRIVATE_FIELD_IN_PUBLIC_ARTIFACT'
        for child in value.values():
            private_guard(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            private_guard(child)
    public_guard(value)


def scalar_metrics(row, aggregate, sources):
    fields = METRICS | COUNTS | ({'sources', 'source_count', 'point_MAPE'} if aggregate else set())
    assert isinstance(row, dict) and set(row) == fields, 'EXACT_METRIC_SCHEMA_REQUIRED'
    for key in COUNTS:
        integer(row[key])
    for key in METRICS:
        number(row[key], nullable=True, nonnegative=key != 'signed_bias')
    if row['cells']:
        assert row['points'] > 0 and all(row[key] is not None for key in METRICS)
    else:
        assert row['points'] == 0 and all(row[key] is None for key in METRICS)
    if aggregate:
        integer(row['source_count'])
        number(row['point_MAPE'], nullable=True, nonnegative=True)
        assert isinstance(row['sources'], dict) and set(row['sources']) <= set(sources), 'UNREGISTERED_SOURCE'
        assert row['source_count'] == len(row['sources'])
        assert (row['point_MAPE'] is None) == (row['cells'] == 0)
        for source in row['sources'].values():
            scalar_metrics(source, False, sources)
        assert sum(source['cells'] for source in row['sources'].values()) == row['cells']
        assert sum(source['points'] for source in row['sources'].values()) == row['points']


def validate_receipt(value, unit, sources, scaler_sha256=None, lock_sha256=None, seal_sha256=None):
    """Pure exact-schema check; no archive, label or model is accessed."""
    assert isinstance(value, dict) and set(value) == EVAL_FIELDS, 'EXACT_RECEIPT_SCHEMA_REQUIRED'
    assert value['status'] == 'COMPLETE' and value['unit'] == unit
    reused = unit['action'] == 'reuse'
    assert type(value['reused_archives']) is bool and value['reused_archives'] == reused
    assert value['target_used_for_selection'] is False
    for key in COUNTERS:
        integer(value[key])
    assert value['new_optimizer_updates'] == value['source_analysis_forward_calls'] == value['validation_snapshot_model_forward_calls'] == 0
    assert value['main_prediction_forward_calls'] == 0 if reused else value['main_prediction_forward_calls'] > 0
    for key in NONNEGATIVE:
        number(value[key], nonnegative=True)
    assert value['maximum_restored_query_encoded_difference'] == value['maximum_restored_all_prediction_encoded_difference']
    assert value['maximum_restored_all_prediction_encoded_difference'] <= 1e-10
    for key in ('lock_sha256', 'source_selection_seal_sha256', 'selected_checkpoint_sha256'):
        digest(value[key])
    if lock_sha256 is not None:
        assert value['lock_sha256'] == lock_sha256
    if seal_sha256 is not None:
        assert value['source_selection_seal_sha256'] == seal_sha256
    assert value['restored_prediction_check'] == ('authenticated_byte_identical_archive_reuse'
        if reused else 'new_selected_all_outputs_abs<=1e-10')
    assert isinstance(value['outputs'], dict) and set(value['outputs']) == {'source', 'target'}
    query_hash = hashlib.sha256(c.QUERY.tobytes()).hexdigest()
    for role, block in value['outputs'].items():
        assert isinstance(block, dict) and set(block) == {'scoring', 'cells', 'archive_sha256',
            'scaler_sha256', 'scaler_identity_storage', 'query_records_sha256'}
        integer(block['cells'])
        for key in ('archive_sha256', 'scaler_sha256', 'query_records_sha256'):
            digest(block[key])
        assert block['query_records_sha256'] == query_hash
        if scaler_sha256 is not None:
            assert block['scaler_sha256'] == scaler_sha256
        assert block['scaler_identity_storage'] == ('authenticated_receipt_binding' if reused else 'archive_and_receipt')
        assert isinstance(block['scoring'], dict) and set(block['scoring']) == WINDOWS
        allowed_sources = {unit['fold']} if role == 'target' else set(sources) - {unit['fold']}
        for row in block['scoring'].values():
            scalar_metrics(row, True, allowed_sources)
            assert row['cells'] <= block['cells']
        assert block['scoring']['full']['cells'] == block['cells']
    return True


def allowed():
    paths = [c.ROOT / '.gitignore']
    for root in (c.ROOT / 'scripts/multiprefix_loss_attribution', c.REPORT, c.PUBLIC):
        paths.extend(path for path in root.rglob('*') if path.is_file()
                     and path.suffix in ('.py', '.md', '.json', '.csv'))
    paths.extend((c.ROOT / 'tests').glob('test_multiprefix_loss_attribution*.py'))
    return sorted(set(path for path in paths if path.is_file()))


def review():
    lock = c.verify_lock()
    receipt_paths = list((c.PUBLIC / 'evaluation_receipts').glob('*.json'))
    if receipt_paths:
        c.verify_source_seal()
    units = {unit['name']: unit for unit in c.units()}
    auth = c.read(c.PUBLIC / 'REUSE_AUTHENTICATION.json')
    sources = set(c.FOLDS)
    for row in auth.values():
        sources.update(row['source_scores']['full']['sources'])
    input_auth = c.read(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')
    paths = allowed()
    for path in paths:
        resolved = path.resolve()
        assert resolved.is_relative_to(c.ROOT.resolve()) and not resolved.is_relative_to(c.PRIVATE.resolve())
        raw = path.read_bytes()
        assert b'\r' not in raw, 'PUBLIC_UTF8_LF_REQUIRED'
        text = raw.decode('utf-8')
        public_guard(text)
        if path.suffix == '.csv':
            fields = csv.DictReader(io.StringIO(text)).fieldnames or []
            assert not {field.lower() for field in fields}.intersection(PRIVATE_FIELDS | {'id'}), 'PRIVATE_CSV_COLUMN'
        if path.suffix != '.json':
            continue
        value = c.read(path)
        if path.parent == c.PUBLIC / 'evaluation_receipts':
            assert path.stem in units, 'UNREGISTERED_EVALUATION_UNIT'
            unit = units[path.stem]
            validate_receipt(value, unit, sources,
                input_auth['folds'][unit['fold']]['scaler_sha256'],
                c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'))
            value = deepcopy(value)
            value['outputs']['heldout_domain_aggregates'] = value['outputs'].pop('target')
        private_guard(value)
    assert lock['logical_units'] == 40
    return paths


def git(*args):
    process = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'http.version=HTTP/1.1', *args],
        cwd=c.ROOT, capture_output=True, text=True, timeout=55,
        env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    if process.returncode:
        c.write(c.PRIVATE / 'PUBLICATION_ERROR.json', dict(command=list(args),
            returncode=process.returncode, stderr=process.stderr))
        raise RuntimeError('GIT_TRANSPORT_OR_IDENTITY_FAILURE')
    return process.stdout.strip('\r\n')


def publish(message):
    assert git('branch', '--show-current') == BRANCH
    git('merge-base', '--is-ancestor', BASE, 'HEAD')
    relative = [path.relative_to(c.ROOT).as_posix() for path in review()]
    changed = set(git('diff', '--name-only', '-z').split('\0')) | set(git('diff', '--cached', '--name-only', '-z').split('\0'))
    changed.discard('')
    assert not changed - set(relative), 'UNREVIEWED_TRACKED_CHANGE'
    path = c.PRIVATE / 'REVIEWED_GIT_PATHSPEC.bin'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(('\0'.join(relative) + '\0').encode('utf-8'))
    git('--literal-pathspecs', 'add', '--pathspec-from-file=' + str(path), '--pathspec-file-nul')
    if git('diff', '--cached', '--name-only', '-z'):
        git('commit', '-m', 'research: ' + message)
    head = git('rev-parse', 'HEAD')
    git('push', REMOTE, head + ':refs/heads/' + BRANCH)
    assert git('ls-remote', '--heads', REMOTE, 'refs/heads/' + BRANCH).split()[0] == head
    c.write(c.PRIVATE / 'PUBLICATION_RECEIPT.json', dict(status='PUSHED_VERIFIED',
        commit=head, remote_sha=head, branch=BRANCH, shared_files=len(relative)))
    print('PUSHED_VERIFIED', head, flush=True)


def selftest():
    unit = dict(name='HUST_O-AUX-FUTURE_seed3407', fold='HUST', arm='O-AUX-FUTURE',
                seed=3407, action='new_train', legacy_arm=None)
    sources = {'HUST', 'RWTH'}
    def block(domain):
        rows = {}
        for window in WINDOWS:
            scalar = dict(MAPE=1., MAE=.1, RMSE=.2, signed_bias=-.01,
                level_MSE=.001, centered_MSE=.002, cells=1, points=2)
            rows[window] = dict(scalar, sources={domain: deepcopy(scalar)}, source_count=1, point_MAPE=1.)
        return dict(scoring=rows, cells=1, archive_sha256='a'*64, scaler_sha256='b'*64,
            scaler_identity_storage='archive_and_receipt', query_records_sha256=hashlib.sha256(c.QUERY.tobytes()).hexdigest())
    good = dict.fromkeys(EVAL_FIELDS, 0)
    good.update(status='COMPLETE', unit=unit, reused_archives=False, target_used_for_selection=False,
        lock_sha256='c'*64, source_selection_seal_sha256='d'*64, selected_checkpoint_sha256='e'*64,
        main_prediction_forward_calls=2, restored_prediction_check='new_selected_all_outputs_abs<=1e-10',
        outputs={'source': block('RWTH'), 'target': block('HUST')})
    cases = {'valid_scalar_aggregate': validate_receipt(good, unit, sources)}
    empty = deepcopy(good)
    empty['outputs']['source']['scoring']['tail'] = dict.fromkeys(METRICS, None)
    empty['outputs']['source']['scoring']['tail'].update(cells=0, points=0, sources={}, source_count=0, point_MAPE=None)
    cases['valid_empty_window'] = validate_receipt(empty, unit, sources)
    reused = deepcopy(good)
    reused_unit = dict(unit, arm='O-BOTH', action='reuse', legacy_arm='O-MULTI', name='HUST_O-BOTH_seed3407')
    reused.update(unit=reused_unit, reused_archives=True, main_prediction_forward_calls=0,
                  restored_prediction_check='authenticated_byte_identical_archive_reuse')
    for row in reused['outputs'].values():
        row['scaler_identity_storage'] = 'authenticated_receipt_binding'
    cases['valid_reused_aggregate'] = validate_receipt(reused, reused_unit, sources)
    def rejected(name, change):
        value = deepcopy(good)
        change(value)
        try:
            validate_receipt(value, unit, sources)
        except (AssertionError, TypeError, ValueError):
            cases[name] = True
        else:
            raise AssertionError('UNSAFE_SYNTHETIC_RECEIPT_ACCEPTED:' + name)
    rejected('array_point_MAPE_rejected', lambda value: value['outputs']['target']['scoring']['full'].__setitem__('point_MAPE', [1., 2.]))
    rejected('NaN_point_MAPE_rejected', lambda value: value['outputs']['target']['scoring']['full'].__setitem__('point_MAPE', float('nan')))
    rejected('unknown_source_rejected', lambda value: value['outputs']['source']['scoring']['full'].__setitem__('sources', {'UNREGISTERED': {}}))
    rejected('labels_rejected', lambda value: value['outputs']['target'].__setitem__('labels', [1., 2.]))
    rejected('identifiers_rejected', lambda value: value.__setitem__('ids', ['synthetic_identifier']))
    rejected('bad_SHA_rejected', lambda value: value['outputs']['source'].__setitem__('archive_sha256', 'bad'))
    rejected('bool_count_rejected', lambda value: value['outputs']['source'].__setitem__('cells', True))
    rejected('array_count_rejected', lambda value: value['outputs']['source'].__setitem__('cells', [1]))
    rejected('unregistered_scaler_storage_rejected', lambda value: value['outputs']['source'].__setitem__('scaler_identity_storage', 'unregistered'))
    rejected('wrong_query_hash_rejected', lambda value: value['outputs']['source'].__setitem__('query_records_sha256', 'f'*64))
    assert len(cases) == 13 and all(cases.values())
    print('PUBLICATION_SYNTHETIC_GUARD_PASS', len(cases), 'REAL_RECEIPTS_0 MODEL_FORWARDS_0 OPTIMIZER_UPDATES_0', flush=True)
    return cases


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        publish(' '.join(sys.argv[1:]))
