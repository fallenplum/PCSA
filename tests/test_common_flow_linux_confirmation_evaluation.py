"""Synthetic-only source barriers, fallback identity and factorial reporting."""
from copy import deepcopy
from pathlib import Path
import json
import shutil

import numpy as np
import pytest

from scripts.common_flow_linux_confirmation import common as c
from scripts.common_flow_linux_confirmation import evaluate as e
from scripts.common_flow_linux_confirmation import report as r


@pytest.fixture
def stage(tmp_path, monkeypatch):
    actual_root = c.ROOT
    units = c.units()
    for name, value in dict(ROOT=tmp_path, PRIVATE=tmp_path/'private', PUBLIC=tmp_path/'results/stage',
            REPORT=tmp_path/'report/stage', OLD_PRIVATE=tmp_path/'old_private',
            OLD_PUBLIC=tmp_path/'old_results', OLD_REPORT=tmp_path/'old_report').items():
        monkeypatch.setattr(c, name, value)
    monkeypatch.setattr(c, 'units', lambda: units)
    lock = dict(initializations={arm+'/'+str(seed): dict(initial_state_sha256=arm+str(seed),
        parameters=1000, active_parameters=1000) for arm in r.ARMS for seed in r.SEEDS},
        statistics=dict(bootstrap_seed=r.BOOTSTRAP_SEED,
            primary_comparison_coverage=.975, replicates=10000))
    c.write(c.REPORT/'EXPERIMENT_LOCK.json', lock)
    monkeypatch.setattr(c, 'verify_lock', lambda: lock)
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json', dict(status='SYNTHETIC_SOURCE_SELECTION_SEAL'))
    monkeypatch.setattr(c, 'verify_source_seal', lambda: c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'))
    code = {}
    for relative in ('scripts/common_flow_linux_confirmation/evaluate.py',
            'scripts/common_flow_linux_confirmation/report.py',
            'tests/test_common_flow_linux_confirmation_evaluation.py'):
        destination = c.ROOT/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual_root/relative, destination)
        code[relative] = c.sha(destination)
    c.write(c.REPORT/'ANALYSIS_EXECUTION_LOCK.json', dict(status='FROZEN_BEFORE_NEW_TARGET',
        code_sha256=code, source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        new_experiment_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json')))
    monkeypatch.setattr(e, '_math_flags', lambda: None)
    monkeypatch.setattr(e.torch.cuda, 'empty_cache', lambda: None)
    return units, lock


def pack_and_archive():
    query = np.full((1, 128), .3, np.float64)
    pack = dict(raw=np.zeros((1, 100, 2, 150, 3), np.float32),
        target_encoded=np.full((1, 5000), .5, np.float32),
        score_mask=np.ones((1, 5000), bool), legacy_score_mask=np.ones((1, 5000), bool),
        loss_mask=np.ones((1, 5000), bool), ids=np.asarray(['synthetic_cell']), domains=np.asarray(['HUST']),
        anchor_label_encoded=np.asarray([.5], np.float32), anchor_capacity_state=np.asarray([2]),
        scaler_sha256=np.asarray('synthetic_scaler'), query_records=c.QUERY)
    output = dict(queries=query, learned_anchor=np.asarray([.2]), prediction=e.original.metrics.dense_from_queries(query))
    archive = dict(**output, **{key: value for key, value in pack.items() if key != 'raw'})
    return pack, archive


def replay_fixture(unit, monkeypatch, shift=0., available=True):
    pack, reference = pack_and_archive()
    source = c.PRIVATE/'reference_source.npz'
    c.save_npz(source, **reference)
    selected = c.PRIVATE/'selected_fixture.pt'
    selected.write_bytes(b'synthetic_checkpoint_identity_only')
    scores, _ = e.original.independent_scores(reference, return_cells=True)
    fit = dict(selected_update=100, source_validation=scores, validation_archive_sha256='training_source_sha')
    binding = dict(selected_path=selected, source_archive=source)
    auth = dict(selected_checkpoint_sha256=c.sha(selected), selected_available=available,
        source_archive_sha256=c.sha(source))
    monkeypatch.setattr(e, '_identity', lambda requested: (binding, auth, fit))
    monkeypatch.setattr(c, 'load_data', lambda *args, **kwargs: deepcopy(pack))
    monkeypatch.setattr(e, '_network', lambda *args: object() if available else None)
    monkeypatch.setattr(e.original, 'replay_history', lambda *args: 1)
    def predict(*args):
        query = reference['queries']+shift
        return dict(queries=query, learned_anchor=reference['learned_anchor']+shift,
            prediction=e.original.metrics.dense_from_queries(query)), 1
    monkeypatch.setattr(e, 'predict', predict)
    return reference


@pytest.mark.parametrize('version_change', ['code', 'seal', 'status', 'missing'])
def test_analysis_lock_fail_closed(stage, version_change):
    path = c.REPORT/'ANALYSIS_EXECUTION_LOCK.json'
    if version_change == 'missing':
        path.unlink()
    else:
        lock = c.read(path)
        if version_change == 'code':
            lock['code_sha256']['scripts/common_flow_linux_confirmation/evaluate.py'] = 'f'*64
        elif version_change == 'seal':
            lock['source_selection_seal_sha256'] = 'f'*64
        else:
            lock['status'] = 'NOT_FROZEN'
        c.write(path, lock)
    with pytest.raises((AssertionError, RuntimeError)):
        e.verify_analysis_lock()


def test_analysis_lock_passes(stage):
    assert e.verify_analysis_lock()['status'] == 'FROZEN_BEFORE_NEW_TARGET'


@pytest.mark.parametrize('available,shift,expected', [(True, 0., e.LINUX_SOURCE),
    (True, .1, e.ORIGINAL_SOURCE), (False, 0., e.ORIGINAL_SOURCE)])
def test_reuse_fallback_is_fixed_from_source(stage, monkeypatch, available, shift, expected):
    unit = next(row for row in stage[0] if row['action'] == 'reuse')
    replay_fixture(unit, monkeypatch, shift=shift, available=available)
    first = e.source_replay(unit)
    assert first['main_prediction_source'] == expected
    assert first['source_validation_archive_sha256'] == 'training_source_sha'
    assert first['reference_source_archive_sha256'] != 'training_source_sha'
    assert first['target_arrays_read'] == 0
    assert first['linux_replay_available'] == available
    assert e.source_replay(unit) == first
    if expected == e.ORIGINAL_SOURCE:
        assert first['source_archive_sha256'] == first['reference_source_archive_sha256']


@pytest.mark.parametrize('shift,accepted', [(0., True), (.1, False)])
def test_new_source_cannot_fall_back_to_windows(stage, monkeypatch, shift, accepted):
    unit = next(row for row in stage[0] if row['action'] == 'new_train')
    replay_fixture(unit, monkeypatch, shift=shift)
    if accepted:
        assert e.source_replay(unit)['main_prediction_source'] == e.LINUX_SOURCE
    else:
        with pytest.raises(AssertionError, match='ORIGINAL_TOLERANCE'):
            e.source_replay(unit)


def fake_source_receipts(units):
    lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    selection_sha = c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    for unit in units:
        path = c.PRIVATE/'evaluations'/unit['name']/'source.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'synthetic_main_source')
        replay_path = c.PRIVATE/'source_replays'/unit['name']/'source.npz'
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        replay_path.write_bytes(b'synthetic_Linux_source')
        c.write(c.PUBLIC/'source_replay_receipts'/(unit['name']+'.json'), dict(status='COMPLETE',
            unit=unit, lock_sha256=lock_sha, source_selection_seal_sha256=selection_sha,
            source_archive_sha256=c.sha(path), linux_replay_available=True,
            linux_source_archive_sha256=c.sha(replay_path), main_source_choice_fixed_without_target=True,
            target_arrays_read=0))


def test_all_32_source_replays_are_required(stage):
    units, _ = stage
    fake_source_receipts(units[:-1])
    with pytest.raises(FileNotFoundError):
        e.seal_source_replays()


def test_source_replay_seal_is_identity_bound(stage):
    fake_source_receipts(stage[0])
    seal = e.seal_source_replays()
    assert len(seal['source_replay_receipt_sha256']) == 32
    assert e.seal_source_replays() == seal
    path = c.PRIVATE/'source_replays'/stage[0][0]['name']/'source.npz'
    path.write_bytes(b'changed')
    with pytest.raises(AssertionError):
        e.verify_source_replay_seal()


def test_target_eval_requires_global_replay_seal(stage):
    with pytest.raises(RuntimeError, match='ALL_32_SOURCE_REPLAYS'):
        e.eval_one(stage[0][0])


@pytest.mark.parametrize('source_shift,expected', [(0., e.LINUX_SOURCE), (.1, e.ORIGINAL_SOURCE)])
def test_target_gain_cannot_change_source_fixed_choice(stage, monkeypatch, source_shift, expected):
    units, _ = stage
    unit = next(row for row in units if row['action'] == 'reuse')
    fake_source_receipts([row for row in units if row != unit])
    reference = replay_fixture(unit, monkeypatch, shift=source_shift)
    e.source_replay(unit)
    e.seal_source_replays()
    binding, auth, fit = e._identity(unit)
    binding['target_archive'] = binding['source_archive']
    auth['target_archive_sha256'] = auth['source_archive_sha256']
    auth['old_unit'] = unit
    legacy_path = c.PRIVATE/'old_evaluation_receipt.json'
    c.write(legacy_path, dict(unit=unit, selected_checkpoint_sha256=auth['selected_checkpoint_sha256'],
        outputs={role: dict(scoring=fit['source_validation'], archive_sha256=auth[role+'_archive_sha256'])
            for role in ('source', 'target')}))
    binding['evaluation_receipt_path'] = legacy_path
    def better_target(*args):
        query = reference['queries']+.2
        return dict(queries=query, learned_anchor=reference['learned_anchor']+.2,
            prediction=e.original.metrics.dense_from_queries(query)), 1
    monkeypatch.setattr(e, 'predict', better_target)
    result = e.eval_one(unit)
    assert result['main_prediction_source'] == expected
    assert result['reused_selected_checkpoint']
    assert result['reused_archives'] == (expected == e.ORIGINAL_SOURCE)
    assert result['heldout_replay_has_visible_difference']
    assert result['source_validation_archive_sha256'] == 'training_source_sha'
    assert result['linux_replay']['heldout']['scoring']['full']['MAE'] == 0.
    if expected == e.ORIGINAL_SOURCE:
        assert result['outputs']['target']['archive_sha256'] == auth['target_archive_sha256']
        assert result['outputs']['target']['scoring']['full']['MAE'] > 0.
    else:
        assert result['outputs']['target']['scoring']['full']['MAE'] == 0.
    assert e.eval_one(unit) == result


def test_prediction_difference_preserves_native_fp32_rule():
    _, a = pack_and_archive()
    b = deepcopy(a)
    b['prediction'] = b['prediction']+.01
    b['queries'] = b['queries']+.01
    result = e.prediction_difference(a, b)
    assert result['maximum_encoded_difference'] == pytest.approx(.01)
    assert result['legal_points'] == 4900
    expected = np.float32(.8)+np.float32(.2)*np.float32(.31)
    reference = np.float32(.8)+np.float32(.2)*np.float32(.3)
    assert result['mean_legal_native_absolute_difference'] == float(expected-reference)


def test_bootstrap_averages_paired_seed_risks_before_resampling():
    deltas = {fold: [1., 1., 1.] for fold in c.FOLDS}
    interval = r.paired_bootstrap(deltas, .975)
    assert interval['estimate'] == interval['lower'] == interval['upper'] == 1.
    assert interval['coverage'] == .975 and interval['replicates'] == 10000
    assert interval['sampling_unit'].startswith('paired_provided_battery_within_fixed_domain')


def test_full_32_report_uses_receipts_without_old_step_IO(stage, monkeypatch):
    units, lock = stage
    fake_source_receipts(units)
    e.seal_source_replays()
    source_counts = (52, 45, 48, 46)
    target_counts = (44, 48, 142, 103)
    far_counts = (44, 48, 115, 81)
    source_ids = [[(index+fold*13) % 56 for index in range(count)] for fold, count in enumerate(source_counts)]
    assert len(set(index for values in source_ids for index in values)) == 56
    bases = dict(OM16=1., PM16=1.2, OA16=1.4, PA16=1.3)
    for unit in units:
        name = unit['name']
        fold = c.FOLDS.index(unit['fold'])
        fit = dict(selected_update=100, successful_updates=200, attempts=200,
            build=lock['initializations'][unit['arm']+'/'+str(unit['seed'])],
            sample_presentations=6400, auxiliary_input_presentations=6400,
            main_future_label_presentations=100, main_anchor_label_presentations=100,
            auxiliary_future_label_presentations=100, auxiliary_anchor_label_presentations=100,
            training_main_forward_microbatches=800, training_auxiliary_forward_microbatches=800,
            per_cutoff_supervision={'40':dict(attempts=200, samples=6400, future_label_visits=100, anchor_label_visits=100)},
            recovery=dict(materialized=0, physical_pending_step_state='NOT_APPLICABLE'))
        if unit['action'] == 'new_train':
            c.write(c.PUBLIC/'fits'/(name+'.json'), fit)
            c.write(c.OLD_PUBLIC/'fits'/(c.base_name(unit)+'.json'), fit)
        else:
            fit_path = c.PRIVATE/'old_fits'/name/'fit.json'
            c.write(fit_path, fit)
            binding_path = c.PRIVATE/'REUSE_BINDINGS.json'
            binding = c.read(binding_path) if binding_path.exists() else {}
            binding[name] = dict(fit_receipt_path=str(fit_path))
            c.write(binding_path, binding)
        outputs = {}
        for role in ('source', 'target'):
            all_cells = []
            scoring = {}
            for window in r.WINDOWS:
                ids = source_ids[fold] if role == 'source' else list(range(target_counts[fold]))
                if role == 'target' and window in ('far800', 'far1000'):
                    ids = ids[:far_counts[fold]]
                cells = []
                for index in ids:
                    value = bases[unit['arm']]+index*.001+(unit['seed']==2024)*.01
                    cells.append(dict(battery_id=str(index), domain='s'+str(index % 3) if role == 'source' else unit['fold'],
                        window=window, points=100, MAPE=value, MAE=value*.01, RMSE=value*.012,
                        signed_bias=value*.002, level_MSE=value*.00001, centered_MSE=value*.00002))
                all_cells.extend(cells)
                domains = sorted({row['domain'] for row in cells})
                source_scores = {domain:dict(cells=sum(row['domain']==domain for row in cells), points=100,
                    **{metric:float(np.mean([row[metric] for row in cells if row['domain']==domain])) for metric in r.METRICS}) for domain in domains}
                score = dict(cells=len(cells), points=len(cells)*100,
                    **{metric:float(np.mean([block[metric] for block in source_scores.values()])) for metric in r.METRICS},
                    sources=source_scores)
                score['point_MAPE'] = score['MAPE']
                scoring[window] = score
            path = c.PRIVATE/'evaluations'/name/(role+'.npz')
            path.write_bytes((name+role).encode())
            c.write(path.with_name(role+'_cells.json'), all_cells)
            outputs[role] = dict(scoring=scoring, archive_sha256=c.sha(path))
            if unit['action'] == 'new_train':
                old_path = c.OLD_PRIVATE/'evaluations'/c.base_name(unit)/(role+'.npz')
                old_path.parent.mkdir(parents=True, exist_ok=True)
                old_path.write_bytes(path.read_bytes())
        replay_path = c.PUBLIC/'source_replay_receipts'/(name+'.json')
        replay = c.read(replay_path)
        replay.update(source_archive_sha256=outputs['source']['archive_sha256'],
            main_prediction_source=e.LINUX_SOURCE, source_replay_within_tolerance=True,
            fallback_reason=None, source_prediction_difference=dict(maximum_encoded_difference=0.),
            reference_source_scoring=outputs['source']['scoring'], linux_source_scoring=outputs['source']['scoring'],
            main_source_scoring=outputs['source']['scoring'], independent_checks=10,
            maximum_scoring_difference=0., validation_snapshots_replayed=2 if unit['action']=='new_train' else 0)
        c.write(replay_path, replay)
        evaluation = dict(status='COMPLETE', unit=unit, source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
            source_replay_seal_sha256='placeholder', outputs=outputs, new_optimizer_updates=0, target_used_for_selection=False,
            independent_checks=10, maximum_scoring_difference=0., heldout_replay_has_visible_difference=False)
        c.write(c.PUBLIC/'evaluation_receipts'/(name+'.json'), evaluation)
        if unit['action'] == 'new_train':
            c.write(c.OLD_PUBLIC/'evaluation_receipts'/(c.base_name(unit)+'.json'), evaluation)
    # Re-seal synthetic receipts after constructing their final identities.
    seal_path = c.PUBLIC/'SOURCE_REPLAYS_SEALED.json'
    seal = c.read(seal_path)
    seal['source_replay_receipt_sha256'] = {unit['name']: c.sha(c.PUBLIC/'source_replay_receipts'/(unit['name']+'.json')) for unit in units}
    c.write(seal_path, seal)
    for unit in units:
        path = c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')
        receipt = c.read(path)
        receipt['source_replay_seal_sha256'] = c.sha(seal_path)
        c.write(path, receipt)
    historical = [dict(group='MATCHED_TWO', arm=arm, role=role, MAPE=2., MAE=.02, battery_equal_MAPE=2.)
        for arm in r.ARMS for role in ('source', 'target')]
    monkeypatch.setattr(r, '_history', lambda: historical)
    monkeypatch.setattr(r, 'load_archive', lambda path: {})
    monkeypatch.setattr(r, 'prediction_difference', lambda *args: dict(maximum_encoded_difference=0.))
    result = r.generate()
    assert result['D_M']['MAPE_gain'] == pytest.approx(.2)
    assert result['D_A']['MAPE_gain'] == pytest.approx(-.1)
    complete = c.read(c.PUBLIC/'COMPLETE.json')
    assert complete['new_training_completed'] == 11 and complete['reused_units'] == 21
    assert complete['successful_updates'] == 2200
    assert all(c.sha(c.ROOT/row['path']) == row['sha256'] for row in complete['outputs'])
    assert c.read(c.PUBLIC/'INDEPENDENT_REPLAY.json')['old_training_step_JSONs_read_for_reporting'] == 0
    assert len((c.PUBLIC/'EXECUTION_ENVIRONMENT_SENSITIVITY.csv').read_text(encoding='utf-8').splitlines()) == 23
