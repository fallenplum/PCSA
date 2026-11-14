"""Zero-update synthetic regression for source response diagnostics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from test_viq_physics_response_model import builder, config, inputs


def source_pack():
    values = {name: np.repeat(value.numpy(), 8, axis=0) for name, value in inputs().items()}
    values['ids'] = np.asarray(['SYNTHETIC_PRIVATE_CELL_' + str(index) for index in range(8)])
    values['domains'] = np.asarray(['SOURCE_A'] * 4 + ['SOURCE_B'] * 4)
    target = np.tile(np.linspace(.4, -.3, 5000, dtype=np.float32), (8, 1))
    mask = np.ones((8, 5000), dtype=bool)
    mask[:, :100] = False
    values.update(target_encoded=target, score_mask=mask, loss_mask=mask.copy(),
                  anchor_label_encoded=np.full(8, .4, np.float32),
                  anchor_capacity_state=np.ones(8, np.int8), capacity_state=np.ones((8, 5000), np.int8))
    return values


def test_full_bank_compatible_donor_and_receiver_preservation(builder):
    from scripts.viq_physics_response import mechanism
    pack = source_pack()
    train = dict(pack, ids=np.asarray(['SYNTHETIC_DONOR_' + str(index) for index in range(8)]))
    train['features'] = train['features'] + .7
    train['feature_mask'] = train['feature_mask'].copy()
    train['feature_mask'][4:] = False
    changed, eligible, reasons, donors = mechanism.intervention_inputs(pack, train, mechanism.INTERVENTIONS[2])
    assert eligible.tolist() == [True] * 4 + [False] * 4
    assert all(reasons[index] == 'NO_COMPATIBLE_SAME_SOURCE_DONOR' for index in range(4, 8))
    assert all(donors[index] == '' for index in range(4, 8))
    for name in mechanism.INPUTS:
        if name != 'features':
            assert np.array_equal(changed[name], pack[name])
    observed = pack['feature_mask'].astype(bool)
    np.testing.assert_allclose(changed['features'][:4][observed[:4]], (pack['features'][:4] + .7)[observed[:4]])


@pytest.mark.parametrize('local', ['MAMBA', 'TCN'])
def test_capture_reconstruction_gap_and_two_real_backward_batches(builder, local):
    from scripts.viq_physics_response import mechanism
    changes = dict(local=local)
    if local == 'TCN':
        changes.update(view='FUSION', route_bits='000')
    model, _ = builder(**changes)
    pack = source_pack()
    captured = mechanism.captured_forward(model, pack, 'cpu')
    assert captured['queries'].shape == (8, 128)
    assert captured['previous_valid_record_gap'][0, 4, 0] == 2
    if local == 'MAMBA':
        assert captured['kernel'].shape == (8, 8, 2, 4, 15, 15)
        assert float(captured['maximum_kernel_replay_abs_error']) < 2e-6
    else:
        assert not bool(captured['local_ssm_present'])
        assert 'kernel' not in captured
    gradients = mechanism.gradient_diagnostics(model, pack, 'cpu')
    assert gradients['batches'] == 2 and gradients['optimizer_updates'] == 0
    for row in gradients['records']:
        if row['scope'] == 'feature_bank_group' and row['group'] in ('signature', 'ICA', 'DVA'):
            assert row['status'] == 'NOT_SELECTED'
        if row['scope'] == 'actual_forward_operator':
            assert row['status'] == ('NO_LOCAL_SSM' if local == 'TCN' else 'ACTIVE_NONZERO')


@pytest.mark.parametrize('local', ['MAMBA', 'TCN'])
def test_private_source_unit_pipeline_and_public_no_level_exports(builder, tmp_path, monkeypatch, local):
    from scripts.viq_physics_response import mechanism
    from scripts.viq_physics_response import data, protocol, runtime
    settings = dict(local=local)
    if local == 'TCN':
        settings.update(view='FUSION', route_bits='000')
    model, metadata = builder(**settings)
    configuration = config(**settings)
    unit = dict(name='SYNTHETIC_UNIT_' + local, phase='development', stage='LOCAL',
                context='SYNTHETIC_CONTEXT', fold='HUST', arm=metadata['arm'], seed=2024,
                config=configuration, config_sha256=protocol.config_sha256(configuration))
    stage = tmp_path / 'SYNTHETIC_STAGE'
    final = tmp_path / 'SYNTHETIC_FINAL'
    stage_binding = dict(private_root=str(stage / 'private'), public_root=str(stage / 'public'),
                         execution_lock=str(stage / 'LOCK.json'))
    final_binding = dict(private_root=str(final / 'private'), public_root=str(final / 'public'),
                         execution_lock=str(final / 'LOCK.json'))
    binding_path, spec_path = stage / 'BINDING.json', stage / 'SPEC.json'
    data.write(binding_path, stage_binding)
    data.write(spec_path, dict(development_units=[unit], fixed_confirmation_units=[]))
    data.write(stage / 'LOCK.json', dict(synthetic_only=True))
    data.write(final / 'LOCK.json', dict(synthetic_only=True))
    stage_sha = data.sha(stage / 'LOCK.json')
    path = stage / 'private/fits' / unit['name'] / 'selected.pt'
    runtime.save(path, dict(model=model.state_dict(), unit=unit, lock_sha256=stage_sha,
                            state=dict(update=1), synthetic_not_research=True))
    pack = source_pack()
    predictions = runtime.predict(model, runtime.tensor_pack(pack, 'cpu'))
    archive_path = path.with_name('source_validation.npz')
    runtime.save_array(archive_path, **predictions, ids=pack['ids'], domains=pack['domains'],
                       target_encoded=pack['target_encoded'], score_mask=pack['score_mask'])
    data.write(stage / 'public/fits' / (unit['name'] + '.json'),
               dict(status='DONE_WITH_EVIDENCE', unit=unit, lock_sha256=stage_sha,
                    selected_checkpoint_sha256=data.sha(path), validation_archive_sha256=data.sha(archive_path),
                    target_used_for_selection=False, build=metadata))
    train = dict(pack, ids=np.asarray(['SYNTHETIC_DONOR_' + str(index) for index in range(8)]))
    monkeypatch.setattr(runtime, 'authenticate', lambda *args: stage_sha)
    archive_root = Path(__import__('os').environ['PCSA_PM16_INITIALIZER_DIR'])
    monkeypatch.setattr(runtime, 'initializer', lambda *args: archive_root / 'PM16_seed2024.pt')
    monkeypatch.setattr(data, 'load', lambda binding, context, fold, role: train if role == 'train' else pack)
    entry = dict(unit=unit, binding_path=str(binding_path), spec_path=str(spec_path))
    result = mechanism.run(final_binding, {}, [entry], 'cpu')
    assert result['status'] == 'DONE_WITH_EVIDENCE' and result['TCN_NO_LOCAL_SSM_models'] == int(local == 'TCN')
    assert result['optimizer_updates'] == result['target_array_reads'] == result['inner_array_reads'] == 0
    assert (final / 'public/P2_SOURCE_SEALED.json').exists()
    completed = next((final / 'private/P2').glob('SOURCE__*/COMPLETE.json'))
    completed = data.read(completed)
    assert completed['selected_forward_restoration']['status'] == 'PASS'
    assert completed['selected_source_array_identity']['score_mask']['exactly_equal']
    assert completed['device'] == 'cpu'
    public_text = ''.join(path.read_text(encoding='utf-8-sig') for path in (final / 'public').rglob('*') if path.suffix in ('.json', '.csv'))
    for forbidden in ('SYNTHETIC_PRIVATE_CELL_', 'SYNTHETIC_DONOR_', str(tmp_path), 'true_native_anchor', 'predicted_native_anchor'):
        assert forbidden not in public_text
    operator_path = next((final / 'public/P2').glob('*__OPERATORS.csv'))
    assert ('NO_LOCAL_SSM' if local == 'TCN' else 'PRESENT') in operator_path.read_text(encoding='utf-8-sig')
    repeated = mechanism.run(final_binding, {}, [entry], 'cpu')
    assert repeated['status'] == 'DONE_WITH_EVIDENCE'


def test_archive_support_identity_and_registered_replay_tolerance(builder, tmp_path):
    from scripts.viq_physics_response import data, mechanism, runtime
    pack = source_pack()
    stored = dict(queries=np.full((8, 128), .1, np.float64),
                  learned_anchor=np.full(8, .1, np.float64))
    stored['prediction'] = mechanism.metrics.dense_from_queries(stored['queries'])
    path = tmp_path / 'SYNTHETIC_SOURCE.npz'
    runtime.save_array(path, **stored, ids=pack['ids'], domains=pack['domains'],
                       target_encoded=pack['target_encoded'], score_mask=pack['score_mask'])
    receipt = dict(validation_archive_sha256=data.sha(path))
    subset, _ = mechanism.restore_validation_arrays(path, receipt, pack, [7, 1])
    np.testing.assert_array_equal(subset['queries'], stored['queries'][[7, 1]])
    result = dict(queries=subset['queries'] + 1e-6, anchor=subset['learned_anchor'])
    assert mechanism.compare_selected_predictions(result, subset)['status'] == 'PASS'
    result['queries'] += 1e-3
    with pytest.raises(AssertionError, match='SELECTED_SOURCE_FORWARD_REPLAY_FAILED'):
        mechanism.compare_selected_predictions(result, subset)
    changed = dict(pack, score_mask=~pack['score_mask'])
    with pytest.raises(AssertionError, match='SCORE_MASK'):
        mechanism.restore_validation_arrays(path, receipt, changed, [7, 1])


def test_descriptive_association_seeds_average_within_cell_and_contexts_stay_separate(builder, tmp_path):
    from scripts.viq_physics_response import data, mechanism
    completed = []
    for context in ('SYNTHETIC_CONTEXT_A', 'SYNTHETIC_CONTEXT_B'):
        for seed in (2024, 31415):
            identity = context + str(seed)
            completed.append(dict(diagnostic_identity=identity, config_sha256='a' * 64))
            rows = []
            for cell in range(4):
                rows.append(dict(context=context, seed=seed, battery_id='SYNTHETIC_SHARED_CELL_' + str(cell),
                                 domain='SYNTHETIC_SOURCE', diagnosable=True,
                                 intervention=mechanism.INTERVENTIONS[1], MAPE_gain=(cell + 1) * (1 if seed == 2024 else 3),
                                 kernel_absolute_change=cell + 1, kernel_relative_change=cell + 1,
                                 native_prediction_absolute_change=cell + 1))
            mechanism._csv(tmp_path / 'private/P2' / ('SOURCE__' + identity) / 'PER_CELL_INTERVENTIONS.csv', rows)
    result = mechanism.behavior_gain_associations(dict(private_root=str(tmp_path / 'private'),
                                                     public_root=str(tmp_path / 'public')), completed)
    assert result['association_rows'] == 36
    with (tmp_path / 'public/P2_BEHAVIOR_GAIN_ASSOCIATIONS.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(__import__('csv').DictReader(stream))
    averages = [row for row in rows if row['seed'] == 'seed_mean_within_battery']
    assert len(averages) == 12
    assert all(row['unique_cells'] == '4' and row['rows'] == '4' for row in averages)
    assert all(float(row['coefficient']) == pytest.approx(1.) for row in averages)
    assert all('SYNTHETIC_SHARED_CELL_' not in path.read_text(encoding='utf-8-sig') for path in (tmp_path / 'public').glob('*'))
