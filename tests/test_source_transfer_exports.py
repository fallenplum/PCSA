"""Synthetic serialization checks; no historical prediction access."""
import csv
import io

import pytest

from scripts.source_transfer_failure_v1 import exports


def prefix(role='train', mean=2., missing=0):
    return {'source': 'MATR', 'split': 'MG1', 'role': role, 'scope': 'role', 'canonical_cells': 2,
        'physical_cells': 2, 'groups': 1, 'SOH100': {'n': 2, 'mean': mean, 'median': mean},
        'known_metadata': {'charge_rate_1_C': {'missing_cells': missing,
            'values': {'n': 2 - missing, 'mean': 3., 'median': 3.} if missing < 2 else {'n': 0, 'status': 'NOT_ESTIMABLE'}}},
        'RAW_coverage': [{'block': [1, 25], 'phase': 'charge', 'channel': 'Q', 'observed_points': 500,
            'possible_points': 1000, 'coverage': .5, 'cell_mean_observed_value': {'n': 2, 'mean': .2, 'median': .2}}]}


def test_csv_LF_roundtrip_and_none_does_not_become_zero():
    text = exports.render_csv([{'source': 'MATR', 'points': 0, 'mae': None, 'status': 'NOT_ESTIMABLE'},
                               {'source': 'ISU_ILCC', 'points': 3, 'mae': .012345678901234567}])
    assert '\r' not in text
    rows = list(csv.DictReader(io.StringIO(text)))
    assert rows[0]['mae'] == '' and rows[0]['points'] == '0'
    assert float(rows[1]['mae']) == .012345678901234567


def test_public_guard_rejects_private_identity():
    with pytest.raises(RuntimeError, match='PRIVATE_CONTENT'):
        exports.render_csv([{'battery_id': 'private'}])


def test_prefix_one_row_and_train_delta_keeps_missing_and_point_denominators():
    rows = [prefix(), prefix('val', 3., 2), prefix('test', 4.)]
    shifts = exports.train_val_shift(rows)
    mean = next(x for x in shifts if x['role'] == 'val' and x['feature'] == 'SOH100')
    assert mean['mean_minus_train'] == 1. and mean['median_minus_train'] == 1.
    missing = next(x for x in shifts if x['role'] == 'val' and x['feature'] == 'known_charge_rate_1_C')
    assert missing['mean'] is None and missing['n'] == 0 and missing['missing_known'] == 2
    assert missing['mean_minus_train'] is None and missing['SMD'] is None
    coverage = next(x for x in shifts if x['role'] == 'test' and x['feature'].endswith('point_coverage'))
    assert coverage['n'] == 1000 and coverage['missing_known'] == 500 and not coverage['used_for_model_routing']
    flat = exports._prefix_row(rows[0])
    assert flat['RAW_1_25_charge_Q_observed_points'] == 500
    assert flat['RAW_1_25_charge_Q_possible_points'] == 1000


def test_collect_preserves_rows_raw_values_and_does_not_serialize_group_pairs_as_fake_rows():
    data = {'prefix': [prefix()], 'support': [{'source': 'MATR', 'split': 'MG1',
        'trained_query_nodes': 56, 'zero_train_query_nodes': 72, 'minimum_trained_query': 101,
        'maximum_trained_query': 2223,
        'segments': [{'source': 'MATR', 'split': 'MG1', 'role': 'test', 'segment': '501_800',
            'coordinates': [501, 800], 'dense_points': 996, 'dense_cells': 4, 'dense_groups': 2}],
        'query_rows': [{'cycle': 101, 'n_train': 39, 'n_val': 6, 'n_test': 10}]}]}
    risk = {'source': 'MATR', 'split': 'MG1', 'population': 'all', 'mae': .0132310038,
            'batteries': 10, 'points': 4900}
    scores = {'by_split_seed': [risk], 'overall': [risk],
        'paired_comparisons': [{'gain': -.002, 'groups': 2, 'group_pairs': [{'gain': -.002}]}]}
    result = exports.collect_tables(data, scores, {'rows': [{'status': 'NOT_ESTIMABLE', 'common_points': 0}]})
    assert len(result['HORIZON_MATCHED_RISKS.csv']) == 1
    assert result['HORIZON_MATCHED_RISKS.csv'][0] == risk
    assert len(result['HORIZON_PAIRED.csv']) == 1 and 'group_pairs' not in result['HORIZON_PAIRED.csv'][0]
    assert result['SOURCE_SUPPORT.csv'][0]['coordinate_start_inclusive'] == 501
    assert result['SOURCE_SUPPORT.csv'][0]['dense_points'] == 996
    assert result['SOURCE_SUPPORT.csv'][0]['zero_train_query_nodes'] == 72


def test_downsample_all_alphas_retained_and_selected_flag_not_reselected():
    receipt = {'split': 'G1', 'family': 'RAW', 'model': 'Ridge_RAW_A', 'subset_seed': 19,
        'status': 'COMPLETE', 'selected_index': 1, 'selected_alpha': 100., 'guard_sha256': 'abc',
        'scaler_context_sha256': 'def', 'train_cells': 39, 'train_groups': 12,
        'alpha_grid': [{'alpha': 10., 'validation': {'full': {'mae': .01, 'points': 9, 'group_risks': [{'mae': 2.}]}}},
                       {'alpha': 100., 'validation': {'full': {'mae': .02, 'points': 9}}}]}
    rows = exports.downsample_rows([receipt], [])
    assert len(rows) == 2 and rows[1]['is_selected'] and not rows[0]['is_selected']
    assert rows[1]['mae'] == .02  # exporter never substitutes lower scoring alpha
    assert rows[0]['guard_sha256'] == 'abc' and rows[0]['scaler_context_sha256'] == 'def'
    assert 'group_risks' not in rows[0] and rows[0]['points'] == 9


def test_failed_grid_retained_no_invented_alpha_support():
    receipt = {'split': 'G1', 'family': 'S', 'model': 'Ridge_S_A', 'subset_seed': 41, 'status': 'EXECUTION_LIMITED'}
    rows = exports.downsample_rows([receipt], [])
    assert len(rows) == 1 and rows[0]['alpha'] is None and rows[0]['window'] is None
    assert 'points' not in rows[0] and rows[0]['status'] == 'EXECUTION_LIMITED'
