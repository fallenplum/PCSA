"""Strict scalar-only aggregate review around the frozen publisher.

Run with --selftest for finite, in-memory guard tests. Otherwise the original
bridge CLI (--host/--port/--user/--remote) is forwarded unchanged. No frozen
module, prediction or numerical aggregate is rewritten by this adapter.
"""
from copy import deepcopy
from pathlib import Path
import math
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_signal_confirmation import common as c
from scripts.multiprefix_signal_confirmation import publication

METRICS = {'MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE'}
COUNTS = {'cells', 'points'}
WINDOWS = {'full', 'near', 'mid', 'far800', 'far1000', 'tail'}
COUNTER_FIELDS = {'independent_checks', 'validation_snapshots_replayed',
    'main_prediction_forward_calls', 'source_analysis_forward_calls', 'new_optimizer_updates'}
NONNEGATIVE_FIELDS = {'maximum_scoring_difference',
    'maximum_restored_query_encoded_difference', 'seconds'}
_INSTALLED_ATTRIBUTE = '_pcsa_multiprefix_strict_aggregate_review'


def _integer(value):
    assert type(value) is int and value >= 0, 'NONNEGATIVE_INTEGER_REQUIRED'


def _number(value, nullable=False, nonnegative=False):
    if nullable and value is None:
        return
    assert type(value) in (int, float) and math.isfinite(value), 'FINITE_SCALAR_REQUIRED'
    assert not nonnegative or value >= 0, 'NONNEGATIVE_SCALAR_REQUIRED'


def _digest(value):
    assert isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{64}', value), 'SHA256_HEX_REQUIRED'


def _metrics(row, aggregate, known_sources):
    keys = METRICS | COUNTS | ({'sources', 'source_count', 'point_MAPE'} if aggregate else set())
    assert isinstance(row, dict) and set(row) == keys, 'EXACT_AGGREGATE_FIELDS_REQUIRED'
    for key in COUNTS:
        _integer(row[key])
    for key in METRICS:
        _number(row[key], nullable=True, nonnegative=(key != 'signed_bias'))
    if row['cells']:
        assert row['points'] > 0 and all(row[key] is not None for key in METRICS)
    else:
        assert row['points'] == 0 and all(row[key] is None for key in METRICS)
    if not aggregate:
        return
    _number(row['point_MAPE'], nullable=True, nonnegative=True)
    _integer(row['source_count'])
    assert isinstance(row['sources'], dict), 'SOURCE_AGGREGATES_MUST_BE_MAPPING'
    assert set(row['sources']) <= known_sources, 'UNREGISTERED_SOURCE_NAME'
    assert row['source_count'] == len(row['sources'])
    assert (row['point_MAPE'] is None) == (row['cells'] == 0)
    for source in row['sources'].values():
        _metrics(source, False, known_sources)
    assert sum(source['cells'] for source in row['sources'].values()) == row['cells']
    assert sum(source['points'] for source in row['sources'].values()) == row['points']


def validate_receipt(value, expected_unit, known_sources):
    """Pure validator; it neither loads a file nor changes the supplied value."""
    assert isinstance(value, dict) and set(value) == publication.EVAL_FIELDS, 'EXACT_RECEIPT_FIELDS_REQUIRED'
    assert value['status'] == 'COMPLETE' and value['unit'] == expected_unit
    assert type(value['reused_archives']) is bool
    assert value['reused_archives'] == (expected_unit['action'] == 'reuse')
    assert value['target_used_for_selection'] is False
    assert type(value['new_optimizer_updates']) is int and value['new_optimizer_updates'] == 0
    for key in COUNTER_FIELDS:
        _integer(value[key])
    for key in NONNEGATIVE_FIELDS:
        _number(value[key], nonnegative=True)
    for key in ('source_selection_seal_sha256', 'selected_checkpoint_sha256'):
        _digest(value[key])
    expected_restore = ('not_repeated;authenticated_archive_reuse' if value['reused_archives']
                        else 'new_selected_same_environment_abs<=1e-10')
    assert value['restored_prediction_check'] == expected_restore
    assert isinstance(value['outputs'], dict) and set(value['outputs']) == {'source', 'target'}
    for block in value['outputs'].values():
        assert isinstance(block, dict) and set(block) == {'scoring', 'archive_sha256', 'cells'}
        _digest(block['archive_sha256'])
        _integer(block['cells'])
        assert isinstance(block['scoring'], dict) and set(block['scoring']) == WINDOWS
        for row in block['scoring'].values():
            _metrics(row, True, known_sources)
            assert row['cells'] <= block['cells']
        assert block['scoring']['full']['cells'] == block['cells']
    return True


def _known_sources():
    path = c.PUBLIC / 'REUSE_AUTHENTICATION.json'
    lock = c.read(c.REPORT / 'EXPERIMENT_LOCK.json')
    assert c.sha(path) == lock['reuse_authentication_sha256'], 'FROZEN_REUSE_AUTHENTICATION_CHANGED'
    assert c.sha(c.REPORT / 'SUPPLIED_SPEC.json') == lock['specification_sha256'], 'REGISTERED_48_UNIT_SPEC_CHANGED'
    sources = set(c.FOLDS)
    for row in c.read(path).values():
        sources.update(row['source_scores']['full']['sources'])
    assert all(isinstance(source, str) and source for source in sources)
    return sources


def install():
    """Capture the current base once, so repeated installs cannot recurse."""
    if getattr(publication.review, _INSTALLED_ATTRIBUTE, False):
        return publication.review
    base_review = publication.review

    def strict_review():
        # Enumerating names is sufficient to fail closed before the base
        # reviewer reads an evaluation receipt containing target aggregates.
        if any((c.PUBLIC / 'evaluation_receipts').glob('*.json')):
            c.verify_source_seal()
        known_sources = _known_sources()
        known_units = {unit['name']: unit for unit in c.units()}
        assert len(known_units) == 48
        paths = base_review()
        for path in paths:
            resolved = path.resolve()
            assert resolved.is_relative_to(c.ROOT.resolve()) and not resolved.is_relative_to(c.PRIVATE.resolve())
            if path.parent == c.PUBLIC / 'evaluation_receipts':
                assert path.stem in known_units
                validate_receipt(c.read(path), known_units[path.stem], known_sources)
        return paths

    setattr(strict_review, _INSTALLED_ATTRIBUTE, True)
    publication.review = strict_review
    c.write(c.PUBLIC / 'STRICT_PUBLIC_REVIEW_ADAPTER.json', dict(
        status='STRICT_SCALAR_AGGREGATE_REVIEW_INSTALLED',
        scope='registered48_evaluation_receipts_only;existing_review_still_required',
        source_name_whitelist='frozen_reuse_source_scores_full_sources_union_registered_folds',
        point_MAPE_finite_scalar_or_null=True, archive_SHA256_64hex_required=True,
        cells_and_points_nonnegative_integers=True, complete_new_source_seal_required_before_receipt_review=True,
        model_or_prediction_or_score_mutations=False, generic_private_guard_unchanged=True,
        frozen_publication_code_sha256=c.sha(Path(publication.__file__)),
        adapter_sha256=c.sha(Path(__file__))))
    return strict_review


def selftest(write_receipt=True):
    """Use synthetic mappings only: no real evaluation or target file reads."""
    unit = dict(arm='P-MULTI', seed=42, fold='HUST', action='new_train',
                legacy_arm=None, name='HUST_P-MULTI_seed42')
    sources = {'HUST', 'RWTH'}

    def block(domain):
        scoring = {}
        for window in WINDOWS:
            scalar = dict(MAPE=1., MAE=.1, RMSE=.2, signed_bias=0.,
                level_MSE=.01, centered_MSE=.03, cells=1,
                points=4 if window == 'full' else 1)
            scoring[window] = dict(scalar, sources={domain: deepcopy(scalar)},
                                  source_count=1, point_MAPE=1.)
        return dict(scoring=scoring, archive_sha256='c'*64, cells=1)

    valid = {key: 0 for key in publication.EVAL_FIELDS}
    valid.update(status='COMPLETE', unit=unit, reused_archives=False,
        source_selection_seal_sha256='a'*64, selected_checkpoint_sha256='b'*64,
        outputs={'source': block('RWTH'), 'target': block('HUST')},
        target_used_for_selection=False,
        restored_prediction_check='new_selected_same_environment_abs<=1e-10')
    cases = {'valid_aggregate_passed': validate_receipt(valid, unit, sources)}
    empty = deepcopy(valid)
    empty['outputs']['target']['scoring']['tail'] = dict(
        **{key: None for key in METRICS}, cells=0, points=0,
        sources={}, source_count=0, point_MAPE=None)
    cases['valid_empty_support_passed'] = validate_receipt(empty, unit, sources)

    def rejected(name, change):
        candidate = deepcopy(valid)
        change(candidate)
        try:
            validate_receipt(candidate, unit, sources)
        except (AssertionError, TypeError, ValueError):
            cases[name] = True
        else:
            raise AssertionError('SYNTHETIC_PRIVATE_OR_INVALID_AGGREGATE_ACCEPTED:' + name)

    rejected('nonscalar_point_metric_rejected', lambda x: x['outputs']['target']['scoring']['full'].__setitem__('point_MAPE', [.8, .9, 1.]))
    rejected('nonfinite_point_metric_rejected', lambda x: x['outputs']['target']['scoring']['full'].__setitem__('point_MAPE', float('nan')))
    rejected('unregistered_source_rejected', lambda x: x['outputs']['target']['scoring']['full'].__setitem__('sources',
        {'UNREGISTERED_TOKEN_PLACEHOLDER': deepcopy(x['outputs']['target']['scoring']['full']['sources']['HUST'])}))
    rejected('label_array_rejected', lambda x: x['outputs']['target'].__setitem__('labels', [.8, .9, 1.]))
    rejected('identifier_field_rejected', lambda x: x.__setitem__('ids', ['synthetic_identifier_not_real']))
    rejected('nonhex_archive_digest_rejected', lambda x: x['outputs']['source'].__setitem__('archive_sha256', 'not_a_digest'))
    rejected('nonscalar_archive_digest_rejected', lambda x: x['outputs']['source'].__setitem__('archive_sha256', [.8, .9]))
    rejected('noninteger_block_count_rejected', lambda x: x['outputs']['source'].__setitem__('cells', 1.5))
    rejected('boolean_block_count_rejected', lambda x: x['outputs']['source'].__setitem__('cells', True))
    assert len(cases) == 11 and all(cases.values())
    result = dict(status='PASS', synthetic_contract_cases=len(cases), cases=cases,
        real_evaluation_receipts_read=0, new_target_arrays_read=0,
        model_forward_calls=0, optimizer_updates=0, private_arrays_written=0,
        pure_in_memory_fixtures=True, adapter_sha256=c.sha(Path(__file__)))
    if write_receipt:
        c.write(c.PUBLIC / 'STRICT_PUBLIC_REVIEW_SELFTEST.json', result)
    print('STRICT_PUBLIC_REVIEW_SYNTHETIC_PASS', len(cases), flush=True)
    return result


def main():
    if sys.argv[1:] == ['--selftest']:
        selftest()
        return
    install()
    from scripts.multiprefix_signal_confirmation import bridge
    bridge.main()


if __name__ == '__main__':
    main()
