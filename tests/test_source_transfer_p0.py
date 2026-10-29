"""Pure synthetic checks; no historical arrays or models are executed."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.source_transfer_failure_v1 import common as c, p0


WINDOWS = {'full': [101, 5000], 'near': [101, 200], 'mid': [201, 500],
           'far800': [501, 800], 'far1000': [501, 1000]}
SEGMENTS = {'101_200': [101, 200], '201_500': [201, 500], '501_800': [501, 800],
            '801_1000': [801, 1000], '1001_1500': [1001, 1500], '1501_5000': [1501, 5000]}


def pack(n=3):
    return {'ids': np.asarray([f'cell{i}' for i in range(n)]), 'sources': np.asarray(['ISU_ILCC'] * n),
            'split_groups': np.asarray(['g0'] * (n - 1) + ['g1']), 'anchor': np.ones(n, np.float32),
            'target_encoded': np.ones((n, 5000), np.float32), 'target_mask': np.zeros((n, 5000), bool)}


def archive(n=3):
    x = pack(n)
    x['target_mask'][:, 100:1000] = True
    x.update(queries=np.ones((n, 128)), query_cycles=c.query_cycles())
    x['prediction'] = p0.interpolate(x['queries'], x['query_cycles'])
    return x


def spec(model='Ridge_S_A', seed=None, split='G1'):
    return {'source': 'ISU_ILCC', 'role': 'source_validation', 'split': split,
            'model': model, 'seed': seed, 'budget': 'A'}


def test_joint_is_same_population_every_window_and_requires_all_finite_windows():
    x = archive()
    x['target_mask'][1, 200:500] = False
    x['target_mask'][2, 500:800] = False
    assert p0.joint_population(x['target_mask'], WINDOWS).tolist() == [True, False, False]
    cells, groups = p0.score_archive(x, spec(), {'score_windows': WINDOWS})
    for window in WINDOWS:
        selected = [r for r in cells if r['population'] == 'JOINT_FIXED' and r['window'] == window]
        assert len(selected) == 1 and selected[0]['battery_id'] == 'cell0'


def test_native_macro_is_group_equal_not_cell_pooled():
    x = archive()
    x['prediction'][0:2, 100:] += 1.
    x['prediction'][2, 100:] += 3.
    _, groups = p0.score_archive(x, spec(), {'score_windows': WINDOWS})
    result = next(r for r in p0.hierarchical_summary(groups)['overall'] if r['window'] == 'full' and r['population'] == 'all')
    assert result['mae'] == pytest.approx(.4)
    assert result['mae'] != pytest.approx((.2 + .2 + .6) / 3)


def test_empty_window_not_zero_and_denominators_preserved():
    x = archive()
    x['target_mask'][:, 500:] = False
    cells, groups = p0.score_archive(x, spec(), {'score_windows': WINDOWS})
    result = next(r for r in p0.hierarchical_summary(groups)['by_split_seed'] if r['population'] == 'all' and r['window'] == 'far800')
    assert result['mae'] is None and result['status'] == 'NOT_ESTIMABLE'
    assert result['registered_batteries'] == 3 and result['batteries'] == 0
    assert all(r['mae'] is None for r in cells if r['window'] == 'far800')


def test_seed_and_G_macro_no_deterministic_pseudoseeds():
    rows = []
    for split, seed, error in [('G1', 42, 1), ('G2', 42, 3), ('G1', 3407, 5), ('G2', 3407, 7)]:
        x = archive()
        x['prediction'][:, 100:] += error
        rows.extend(p0.score_archive(x, spec('HierMamba_Flow_A', seed, split), {'score_windows': WINDOWS})[1])
    a = next(x for x in p0.hierarchical_summary(rows)['overall'] if x['window'] == 'full' and x['population'] == 'all')
    assert a['mae'] == pytest.approx(.8)
    assert a['seeds'] == [42, 3407] and a['split_seed_units'] == 4


def test_support_distinguishes_dense_query_and_nearest_trained():
    packs = {r: pack(2) for r in ('train', 'val', 'test')}
    q = c.query_cycles()
    packs['train']['target_mask'][:, q[0] - 1] = True
    packs['train']['target_mask'][:, 101] = True  # dense support, not a query
    packs['test']['target_mask'][:, 139] = True  # query140 has no train target
    table = p0.support_tables(packs, source='ISU_ILCC', split='G1', segments=SEGMENTS, query_cycles=q)
    assert table['zero_train_query_nodes'] == 127
    near = next(r for r in table['segments'] if r['role'] == 'test' and r['segment'] == '101_200')
    assert near['dense_points'] == 2
    assert near['points_nearest_canonical_query_has_no_training_support'] == 2
    assert near['nearest_trained_query_distance_record_offsets']['mean'] == 39
    assert near['points_beyond_max_trained_query'] == 2


def test_support_empty_segments_explicit_not_estimable():
    packs = {r: pack(2) for r in ('train', 'val', 'test')}
    result = p0.support_tables(packs, source='ISU_ILCC', split='G1', segments=SEGMENTS, query_cycles=c.query_cycles())
    assert result['trained_query_nodes'] == 0
    assert all(r['status'] == 'NOT_ESTIMABLE' for r in result['segments'])
    assert result['segments'][0]['nearest_trained_query_distance_record_offsets']['n'] == 0


def test_common_error_MSE_additive_MAE_not_claimed_additive():
    x = archive()
    x['prediction'][0, 100:] += 1.
    x['prediction'][1, 100:] += 3.
    rows = p0.condition_error_decomposition(x, spec(), WINDOWS, {'cell0': 'p0', 'cell1': 'p1', 'cell2': 'p2'})
    row = next(r for r in rows if r['status'] == 'ESTIMABLE' and r['window'] == 'near')
    assert row['mse_total'] == pytest.approx(.2)
    assert row['mse_common'] == pytest.approx(.16)
    assert row['mse_centered'] == pytest.approx(.04)
    assert row['mse_total'] == pytest.approx(row['mse_common'] + row['mse_centered'])
    assert row['mae_total'] != pytest.approx(row['mae_common'] + row['mae_centered'])
    assert row['mechanism_evidence']


@pytest.mark.parametrize('physical', [{'cell0': 'same', 'cell1': 'same', 'cell2': 'p2'}, {'cell0': 'p0', 'cell2': 'p2'}])
def test_alias_or_unknown_identity_not_independent_replicate(physical):
    rows = p0.condition_error_decomposition(archive(), spec(), WINDOWS, physical)
    assert all(r['status'] == 'NOT_ESTIMABLE' for r in rows)


def test_common_coordinates_intersection_not_union():
    x = archive()
    x['target_mask'][0, 100:200] = False
    rows = p0.condition_error_decomposition(x, spec(), WINDOWS, {'cell0': 'p0', 'cell1': 'p1', 'cell2': 'p2'})
    row = next(r for r in rows if r['group_sha256'] == p0._digest('g0') and r['window'] == 'near')
    assert row['status'] == 'NOT_ESTIMABLE' and row['common_points'] == 0


def test_prefix_coverage_uses_mask_and_original_units():
    p = pack(2)
    native = {}
    for cell in p['ids']:
        pm = np.zeros((100, 2, 150), bool)
        pm[:25, 0, :75] = True
        raw = np.zeros((100, 2, 3, 150), np.float32)
        raw[:, :, 0] = 4.
        raw[:, :, 1] = 0.  # observed zero current is still observed
        raw[:, :, 2] = .125
        native[str(cell)] = {'arrays': {'RAW': raw, 'point_mask': pm, 'soh_real': np.ones(100),
                                       'soh_mask': np.ones(100, bool), 'anchor_encoded': np.asarray(1.)},
                             'metadata': {'nominal_capacity_Ah': .25, 'DoD': .5, 'denominator': 'static_definition'}}
    rows, _ = p0.prefix_summary(p, native, {}, source='ISU_ILCC', split='G1', role='train', blocks=[[1, 25]])
    current = next(r for r in rows[0]['RAW_coverage'] if r['channel'] == 'I' and r['phase'] == 'charge')
    assert current['coverage'] == .5 and current['observed_points'] == 2 * 25 * 75
    assert current['possible_points'] == 2 * 25 * 150
    assert current['cell_mean_observed_value']['mean'] == 0.
    assert rows[0]['SOH_denominator_Ah']['mean'] == .125
    c.public_guard(rows)


def test_interpolation_and_identity_are_verified():
    x = archive()
    p = {k: x[k] for k in ('ids', 'sources', 'split_groups', 'anchor', 'target_encoded', 'target_mask')}
    assert p0._validated_archive(x, p, c.query_cycles()) is x
    x['prediction'][0, 500] += 1.
    with pytest.raises(RuntimeError, match='INTERPOLATION'):
        p0._validated_archive(x, p, c.query_cycles())


def test_paired_information_contrasts_preserve_support_and_Ridge_seed():
    cells, groups = [], []
    for model, seed, error in [('Ridge_S_A', None, 3), ('Ridge_RAW_A', None, 2),
                                ('HierMamba_Direct_A', 42, 2), ('HierMamba_Flow_A', 42, 1)]:
        a = archive()
        a['prediction'][:, 100:] += error
        cs, gs = p0.score_archive(a, spec(model, seed), {'score_windows': WINDOWS})
        cells += cs
        groups += gs
    contrasts = p0.paired_comparisons(cells, groups)
    assert len(contrasts) == 3 * 2 * 5
    row = next(r for r in contrasts if r['candidate'] == 'Ridge_RAW_A' and r['window'] == 'full' and r['population'] == 'all')
    assert row['seed'] is None and row['gain'] == pytest.approx(.2)
    assert row['improved_batteries'] == 3 and row['improved_groups'] == 2


def test_run_requires_exact_preanalysis_and_does_not_call_models(monkeypatch):
    monkeypatch.setattr(c, 'PREANALYSIS_LOCK', c.PRIVATE / '__synthetic_missing_lock__.json')
    with pytest.raises(RuntimeError, match='EXACT_FROZEN_RULES'):
        p0.run({})
