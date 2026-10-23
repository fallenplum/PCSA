"""Independent flat-weight verifier qualification on invented rows only."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

from scripts.autonomous_research_20261020 import h_aux_route_analysis as original
from scripts.autonomous_research_20261020 import verify_h_aux_route_aggregation as verifier

FIXTURE_PATH = Path(__file__).with_name('test_h_aux_route_analysis.py')
SPEC = importlib.util.spec_from_file_location('frozen_h_aux_synthetic_fixture', FIXTURE_PATH)
fixtures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixtures)


def test_complete_independent_reconstruction_matches_original_on_synthetic_only():
    records, folds = fixtures.synthetic()
    expected = original.analyze(records, folds)
    rebuilt = verifier.recompute(records, folds)
    audit = verifier.compare_recomputed(rebuilt, expected)
    assert audit['compared_fields'] > 10000
    assert audit['numeric_fields'] > 1000
    assert audit['maximum_absolute_difference'] < 1e-12


def test_manual_nonuniform_macro_weights_and_unseeded_ridge():
    records, folds = fixtures.synthetic()
    task_index = {task: i for i, task in enumerate(original.TASKS)}
    for record in records:
        ti = task_index[record['task']]
        first = record['fold_id'] == 'F001'
        for row in record['cells']:
            value = ((1. if row['battery_id'].endswith('_a') else 3.) if first else 10.) if ti == 0 else (ti + 1) * 10.
            if record['seed'] == 3407: value *= 3
            row.update(mae=value, rmse=value, mse=value*value, residual_mse=value*value,
                       mape=value*100, bias=0., level_mse=0., cross_term=0., negative_prediction_fraction=0.)
            if row['battery_id'].endswith('_a'):
                row['support'] = (row['support'] + 1) // 2
    rebuilt = verifier.recompute(records, folds)
    # Cell means first: task0=((1+3)/2+7*10)/8=9. Other tasks20/30/40.
    # Neural seed risks24.75 and74.25; aggregate49.5. Ridge stays24.75.
    assert rebuilt['by_seed']['H_STRONG']['42']['full']['mae'] == 24.75
    assert rebuilt['by_seed']['H_STRONG']['3407']['full']['mae'] == 74.25
    assert rebuilt['overall']['H_STRONG']['full']['mae'] == 49.5
    assert rebuilt['overall']['H_STRONG']['full']['rmse'] == 49.5
    assert rebuilt['overall']['RIDGE']['full']['mae'] == 24.75
    assert set(rebuilt['by_seed']['RIDGE']) == {'NONE'}
    verifier.compare_recomputed(rebuilt, original.analyze(records, folds))


def test_fraction_averages_paired_seed_risks_before_comparison():
    records, folds = fixtures.synthetic()
    fixtures.risk_change(records, 'I_MR__S_FUSED', seed=42, value=.5)
    fixtures.risk_change(records, 'I_MR__S_FUSED', seed=3407, value=1.1)
    rebuilt = verifier.recompute(records, folds)
    full = rebuilt['comparisons']['I_MR__S_FUSED_vs_H_STRONG']['overall']['full']
    assert full['paired_seed_mean']['fraction_task_fold_equal'] == 1.
    assert full['paired_seed_mean']['paired_battery_occurrences'] == 64
    assert not rebuilt['gate']['candidates']['I_MR']['all_checks_pass']
    verifier.compare_recomputed(rebuilt, original.analyze(records, folds))


@pytest.mark.parametrize('tamper', ['risk', 'bool', 'missing', 'support'])
def test_saved_field_corruption_is_detected(tamper):
    records, folds = fixtures.synthetic()
    saved = original.analyze(records, folds)
    rebuilt = verifier.recompute(records, folds)
    if tamper == 'risk': saved['overall']['H_STRONG']['full']['mae'] += .001
    if tamper == 'bool': saved['gate']['all_checks_pass'] = False
    if tamper == 'missing': del saved['by_seed']['RIDGE']['NONE']['full']['mae']
    if tamper == 'support': saved['overall']['H_STRONG']['full']['points_without_seed_duplication'] += 1
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        verifier.compare_recomputed(rebuilt, saved)


def test_missing_support_is_preserved_and_fails_gate():
    records, folds = fixtures.synthetic()
    for record in records:
        for row in record['cells']:
            start, stop = original.WINDOWS[row['horizon']]
            row['support'] -= max(0, min(stop, 150) - max(start, 100))
            if not row['support']:
                for metric in original.METRICS: row.pop(metric)
    rebuilt = verifier.recompute(records, folds)
    assert rebuilt['overall']['H_STRONG']['near_100_150']['mae'] is None
    assert rebuilt['gate']['decision'] == 'STOP_H_AUX_ROUTE_DIRECTION'
    verifier.compare_recomputed(rebuilt, original.analyze(records, folds))


def test_saved_verifier_requires_new_done_before_any_risk_record_read(monkeypatch, tmp_path):
    monkeypatch.setattr(verifier, 'PUBLIC', tmp_path / 'public')
    monkeypatch.setattr(verifier, 'PRIVATE', tmp_path / 'private')
    calls = []
    def reader(path):
        calls.append(Path(path).name)
        return {'status': 'STILL_SOURCE_TRAINING', 'stage': verifier.NAME}
    monkeypatch.setattr(verifier, '_read', reader)
    with pytest.raises(verifier.VerificationError, match='COMPLETE_NEW_FINALIZATION_REQUIRED'):
        verifier.verify_saved()
    assert calls == ['FINALIZATION_DONE.json']


def test_lock_manifest_enumerates_control_metadata_and_opaque_reads():
    payload = verifier.extra_lock_payload('a' * 64, 'b' * 64, 'c' * 64)
    assert payload['scientific_lock_sha256'] == 'a' * 64
    assert 'AGGREGATION_VERIFICATION_LOCK.json' in payload['allowed_inputs']['public']
    assert 'AGGREGATION_VERIFICATION_LOCK_PUBLICATION.json' in payload['allowed_inputs']['private']
    assert payload['allowed_inputs']['opaque_done_bound_output_aliases'] == list(verifier.OUTPUT_ALIASES)
    assert len(payload['allowed_inputs']['opaque_code_hash_inputs']) == 2
    assert payload['model_fits'] == payload['model_forwards'] == payload['optimizer_steps'] == 0
    assert payload['target_prediction_arrays_or_weights_decoded'] == 0
