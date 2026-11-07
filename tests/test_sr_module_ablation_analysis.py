"""Synthetic-only reporting checks. Real target artifacts are never opened."""
from itertools import product

import numpy as np
import pytest

from scripts.sr_module_ablation import common as c
from scripts.sr_module_ablation import report
from scripts.sr_module_ablation import independent_review as independent
from scripts.signal_only_4lodo_epo import metrics
from scripts.frozen_clock_value.independent_review import Review


def synthetic_archive():
    query = np.asarray([np.linspace(.2, -.7, 128), np.linspace(.1, -.5, 128), np.linspace(-.1, -.6, 128)])
    target = np.tile(np.linspace(.2, -.8, 5000), (3, 1))
    mask = np.ones_like(target, dtype=bool)
    mask[0, 1000:] = False
    mask[1, 100:200] = False
    mask[2, 250:300] = False
    target[~mask] = np.nan
    return dict(queries=query, query_records=c.QUERY.copy(), prediction=metrics.dense_from_queries(query),
        target_encoded=target, score_mask=mask,
        domains=np.asarray(['synthetic_one', 'synthetic_one', 'synthetic_two']),
        ids=np.asarray(['synthetic_a', 'synthetic_b', 'synthetic_c']))


def risk_tables():
    units, cache = [], {}
    for arm, seed, fold in product(c.ARMS, c.SEEDS, c.FOLDS):
        unit = dict(arm=arm, seed=seed, fold=fold, name=f'{fold}_{arm}_{seed}')
        units.append(unit)
        ai, fi = c.ARMS.index(arm), c.FOLDS.index(fold)
        rows = []
        for index in range(fi+2):
            risk = 1+ai*(.4+index*.03)+fi*.2+(.3 if seed == 2024 else .1)
            rows.append(dict(window='full', battery_id=f'synthetic_{fold}_{index}', domain=fold,
                points=10+index, MAPE=risk, MAE=risk*.01, RMSE=risk*.015,
                signed_bias=-risk*.001, level_MSE=risk*.0001, centered_MSE=risk*.0002))
        cache[(unit['name'], 'target')] = rows
    return units, cache


def test_independent_formulas_match_frozen_native_protocol():
    archive = synthetic_archive()
    actual, actual_cells = independent.score_arrays(archive)
    expected, expected_cells = metrics.score(archive['prediction'], archive['target_encoded'],
        archive['score_mask'], archive['domains'], archive['ids'])
    review = Review()
    review.compare(actual, expected)
    review.compare(actual_cells, expected_cells)
    assert review.checks > 100 and review.maximum < 1e-10
    assert actual['near']['cells'] == 2
    assert actual['tail']['cells'] == 2


def test_independent_formulas_reject_modified_dense_prediction():
    archive = synthetic_archive()
    archive['prediction'][0, 100] += .01
    with pytest.raises(AssertionError):
        independent.score_arrays(archive)


@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf])
def test_independent_formulas_reject_nonfinite_confirmed_target_before_threshold(invalid):
    archive = synthetic_archive()
    assert archive['score_mask'][0, 150]
    archive['target_encoded'][0, 150] = invalid
    with pytest.raises(AssertionError, match='NONFINITE_CONFIRMED_TARGET'):
        independent.score_arrays(archive)
    with pytest.raises((AssertionError, RuntimeError)):
        metrics.score(archive['prediction'], archive['target_encoded'], archive['score_mask'],
                      archive['domains'], archive['ids'])


def test_paired_resampling_matches_independent_risk_difference_formula(monkeypatch):
    monkeypatch.setattr(c, 'verify_source_seal', lambda: None)
    units, cache = risk_tables()
    table = report.Tables(units, cache)
    actual = report.primary_intervals(table)
    independent_primary, support = independent.independent_primary_intervals(cache, units)
    Review().compare(actual['primary'], independent_primary)
    assert actual['bootstrap']['cells_by_domain'] == support
    assert actual['bootstrap']['seed'] == 20261108
    assert actual['bootstrap']['replicates'] == 10000
    for key in report.PRIMARY:
        value = actual['primary'][key]['MAPE']
        assert value['estimate'] > 0
        assert value['conditional_Bonferroni_97p5']['coverage'] == .975
        assert value['conditional_Bonferroni_97p5']['lower'] <= value['conditional_95']['lower']
        assert value['conditional_Bonferroni_97p5']['upper'] >= value['conditional_95']['upper']


def test_seed_risks_average_before_fixed_domain_risks(monkeypatch):
    monkeypatch.setattr(c, 'verify_source_seal', lambda: None)
    units, cache = risk_tables()
    table = report.Tables(units, cache)
    actual = table.cells('SR-111', c.SEEDS)
    for fold in c.FOLDS:
        for index, name in enumerate(sorted(actual[fold])):
            seed_values = [cache[(table.units[('SR-111', seed, fold)]['name'], 'target')][index]['MAPE']
                           for seed in c.SEEDS]
            assert actual[fold][name]['MAPE'] == np.mean(seed_values)


def test_seed_support_difference_is_rejected(monkeypatch):
    monkeypatch.setattr(c, 'verify_source_seal', lambda: None)
    units, cache = risk_tables()
    table = report.Tables(units, cache)
    key = table.units[('SR-111', 2024, 'HUST')]['name']
    cache[(key, 'target')].pop()
    with pytest.raises(AssertionError, match='SEED_SUPPORT_DIFFERS'):
        table.cells('SR-111', c.SEEDS)


def test_method_support_difference_is_rejected(monkeypatch):
    monkeypatch.setattr(c, 'verify_source_seal', lambda: None)
    units, cache = risk_tables()
    table = report.Tables(units, cache)
    for seed in c.SEEDS:
        key = table.units[('SR-NoCross', seed, 'HUST')]['name']
        cache[(key, 'target')].pop()
    with pytest.raises(AssertionError, match='METHOD_SUPPORT_DIFFERENCE'):
        report.primary_intervals(table)


def test_real_readers_fail_on_missing_source_seal_before_io(monkeypatch):
    class MissingSeal(RuntimeError):
        pass
    def reject():
        raise MissingSeal('synthetic_seal_missing')
    def forbidden(*args, **kwargs):
        raise AssertionError('REAL_ARRAY_IO_REACHED_BEFORE_SOURCE_SEAL')
    monkeypatch.setattr(c, 'verify_source_seal', reject)
    monkeypatch.setattr(np, 'load', forbidden)
    for function, arguments in ((report.read_archive, ({}, 'target')),
        (report.archive_identity, ({}, 'target')), (report.generate, ()),
        (independent.run, ()), (independent.source_support, ('HUST',))):
        with pytest.raises(MissingSeal):
            function(*arguments)


def test_exact_two_registered_comparisons():
    assert report.PRIMARY == {'INDIVIDUAL_REFERENCE': 'SR-GlobalRef', 'CROSS_RECORD_STACK': 'SR-NoCross'}
    assert set(independent.COMPARISONS) == set(report.PRIMARY)
    assert len(c.ARMS) == 6
    assert report.WINDOWS == tuple(independent.WINDOWS)


def test_publication_metadata_recovery_is_kept_separate_from_formal_failures(monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    directory = c.PRIVATE/'synthetic_tests'
    assert directory.resolve().is_relative_to(c.ROOT.resolve())
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='publication_metadata_', dir=directory) as temporary:
        workspace = Path(temporary)
        assert workspace.resolve().is_relative_to(directory.resolve())
        monkeypatch.setattr(c, 'PUBLIC', workspace)
        record = dict(status='RESUMED_AFTER_PUBLICATION_SCHEMA_REVIEW',
            event='synthetic_aggregate_metadata_guard_interruption',
            existing_source_seal_preserved=True, formal_training_repeated=False,
            scientific_code_or_lock_changed=False, real_private_arrays_published=False)
        path = workspace/'PUBLICATION_SCHEMA_RECOVERY.json'
        c.write(path, record)
        actual = report.engineering_records()
        assert actual['publication_schema_recovery']['record'] == record
        assert actual['publication_schema_recovery']['receipt_sha256'] == c.sha(path)
        assert actual['unresolved_formal_failure_records'] == 0
