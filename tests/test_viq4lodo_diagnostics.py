"""Synthetic acceptance of frozen-model diagnostics, never real-data training."""
import numpy as np
import pytest
import torch

from scripts.signal_only_4lodo_epo import model as old_model
from scripts.viq4lodo_baselines_attribution import diagnostics as d


def test_native_conversion_matches_original_fp32_contract():
    encoded = np.asarray([-5., -.125, 0., 1., 2.345678], np.float64)
    expected = (np.float32(.8) + np.float32(.2) * encoded.astype(np.float32)).astype(np.float64)
    assert np.array_equal(d.native(encoded), expected)
    assert d.native(encoded).dtype == np.float64


def test_anchor_increment_point_and_mse_identity():
    truth = np.asarray([.91, .89, .83, .79])
    prediction = np.asarray([.96, .93, .84, .76])
    out = d.anchor_decomposition(prediction, truth, .97, .92)
    assert out['point_identity_max_abs_error'] < 1e-14
    assert out['MSE_identity_abs_error'] < 1e-14
    expected = out['anchor_squared_error'] + out['anchor_increment_cross_term'] + out['increment_MSE']
    assert out['total_MSE'] == pytest.approx(expected, abs=1e-14)


def test_oracle_can_worsen_due_to_negative_cross_term():
    truth = np.asarray([.85, .80])
    prediction = truth.copy()
    out = d.anchor_decomposition(prediction, truth, 1., .9)
    oracle = prediction - 1. + .9
    assert out['anchor_increment_cross_term'] < 0
    assert out['total_MSE'] == 0
    assert d.risk_native(oracle, truth)['MAE'] > d.risk_native(prediction, truth)['MAE']


def test_native_risk_uses_cell_rmse_not_sqrt_of_macro_mse():
    aa = d.risk_native(np.asarray([1., 1.]), np.asarray([1., .8]))
    assert aa['RMSE'] == pytest.approx(np.sqrt(.02))
    assert aa['level_MSE'] + aa['centered_MSE'] == pytest.approx(.02)


def test_unsupported_anchor_remains_na_in_coverage():
    rows = [dict(role='SOURCE_VAL_PRIMARY', fold='HUST', arm='B0', domain='A', window='full',
                 points=3, anchor_supported=True, total_MSE=.1),
            dict(role='SOURCE_VAL_PRIMARY', fold='HUST', arm='B0', domain='A', window='full',
                 points=4, anchor_supported=False)]
    result = d._aggregate(rows, ['role', 'fold', 'arm', 'domain', 'window'], ['total_MSE'])
    assert len(result) == 1
    assert result[0]['cells_total'] == 2 and result[0]['cells_eligible'] == 1
    assert result[0]['anchor_unsupported'] == 1 and result[0]['points'] == 3
    assert result[0]['total_MSE'] == .1


def test_equal_source_macro_does_not_pool_cell_count():
    rows = [dict(fold='X', domain='A', points=1, v=10.)]
    rows += [dict(fold='X', domain='B', points=1, v=0.) for _ in range(9)]
    out = d._aggregate(rows, ['fold', 'domain'], ['v'])
    macro = next(x for x in out if x['domain'] == '__EQUAL_SOURCE_MACRO__')
    assert macro['v'] == 5.
    assert macro['cells_total'] == 10


def test_norm_recorder_exact_quantiles_and_no_invalid_values():
    recorder = d.NormRecorder()
    recorder.add('x', np.asarray([[1., np.nan], [2., 8.]]), np.asarray([[True, False], [True, True]]))
    row = recorder.summary(fold='X')[0]
    assert row['observations'] == 3 and row['q50'] == 2.
    assert row['q00'] == 1. and row['q100'] == 8.
    with pytest.raises(RuntimeError, match='NONFINITE_ACTIVATION'):
        recorder.add('bad', np.asarray([np.inf]))


def test_omega_epsilon_and_epsilon_squared_scaling():
    torch.manual_seed(12)
    entries = torch.randn(4, 3, 6, dtype=torch.float64)
    generators = old_model.antisymmetric_generators(entries)
    descriptors = torch.randn(2, 5, 16, dtype=torch.float64)
    first, second = d.omega_components(descriptors, generators)
    scaled_first, scaled_second = d.omega_components(descriptors, .02 * generators)
    assert torch.allclose(scaled_first, .02 * first, atol=1e-14)
    assert torch.allclose(scaled_second, .02**2 * second, atol=1e-14)
    assert torch.equal(first + second, old_model.path_omega(descriptors[..., 9:12], descriptors[..., 12:15], generators, True))


def _toy():
    torch.manual_seed(21)
    local = old_model.EPOBlock('B3').eval()
    value = torch.randn(2, 4, old_model.WIDTH)
    valid = torch.asarray([[True, True, False, True], [True, False, True, True]])
    descriptor = torch.randn(2, 4, 16) * .1
    descriptor[..., 15] = torch.rand(2, 4) + .1
    return local, value, valid, descriptor


def test_observer_is_exact_original_forward_and_preserves_weights():
    local, value, valid, descriptor = _toy()
    before = old_model.parameter_hash(local)
    with torch.no_grad():
        expected = local(value, valid, descriptor, return_states=True)
        recorder = d.NormRecorder()
        with d.observe_epo(local, recorder):
            observed = local(value, valid, descriptor, return_states=True)
    assert all(torch.equal(a, b) for a, b in zip(expected, observed))
    assert old_model.parameter_hash(local) == before
    summaries = {r['measure']: r for r in recorder.summary()}
    assert summaries['delta_L2_per_supported_token']['observations'] == int(valid.sum())
    assert summaries['Omega2_frobenius_per_supported_token_head']['observations'] == int(valid.sum()) * 4
    assert summaries['D_times_x_bypass_L2_per_supported_token_head']['observations'] == int(valid.sum()) * 4


def test_area_intervention_preserves_area_token_and_restores_on_failure():
    local, value, valid, descriptor = _toy()
    before_descriptor = descriptor.clone()
    before_weights = old_model.parameter_hash(local)
    with pytest.raises(ValueError):
        with d.disable_area(local):
            assert local.arm == 'B4'
            assert torch.equal(descriptor, before_descriptor)
            raise ValueError('synthetic interruption')
    assert local.arm == 'B3' and old_model.parameter_hash(local) == before_weights


def test_zero_area_intervention_does_not_change_local_output():
    local, value, valid, descriptor = _toy()
    descriptor[..., 12:15] = 0
    with torch.no_grad():
        expected = local(value, valid, descriptor)
        with d.disable_area(local):
            changed = local(value, valid, descriptor)
    assert torch.equal(expected, changed)


def test_observer_restores_forward_on_exception():
    local, value, valid, descriptor = _toy()
    original_function = local.forward.__func__
    with pytest.raises(ValueError):
        with d.observe_epo(local, d.NormRecorder()):
            raise ValueError('synthetic interruption')
    assert local.forward.__func__ is original_function


def test_diagnostic_never_contains_optimizer_step():
    import inspect
    source = inspect.getsource(d)
    assert 'torch.optim.' not in source
    assert '.backward(' not in source
    assert 'optimizer.step(' not in source


def test_window_coordinates_are_provided_records():
    assert d.WINDOWS == {'full': (101, 5000), 'near': (101, 200), 'far1000': (501, 1000)}
    assert d.ORACLE_LABEL == 'LABEL_USING_DIAGNOSTIC_NOT_DEPLOYABLE'


def test_forward_ledger_retains_completed_failed_and_uncertain_attempts(tmp_path):
    path = tmp_path / 'forward_ledger.json'
    identity = dict(unit='SYNTHETIC', role='val', intervention='ORIGINAL_B3_OBSERVED')
    ledger = d.ForwardLedger(path)
    first = ledger.begin(identity, 0, 2)
    ledger.finish(first, 'COMPLETE')
    second = ledger.begin(identity, 2, 4)
    ledger.finish(second, 'FAILED', ValueError('synthetic'))
    ledger.begin(identity, 4, 6)  # Simulate process termination before completion.
    resumed = d.ForwardLedger(path)
    assert resumed.totals() == dict(started_call_attempts=3, completed_returned_model_forwards=1,
        failed_call_attempts=1, interrupted_unresolved_call_attempts=1,
        completed_prefix_exposures=2, unresolved_prefix_exposure_upper_bound=2)
    fourth = resumed.begin(identity, 4, 6)
    resumed.finish(fourth, 'COMPLETE')
    assert resumed.totals()['completed_returned_model_forwards'] == 2
    assert resumed.totals()['interrupted_unresolved_call_attempts'] == 1
    assert resumed.totals()['started_call_attempts'] == 4


def test_failed_forward_is_logged_and_repeat_usage_accumulates(tmp_path, monkeypatch):
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, value):
            self.calls += 1
            if self.calls == 2:
                raise ValueError('synthetic forward failure')
            return {'queries': value[:, None].repeat(1, 128), 'anchor': value}

    monkeypatch.setattr(d, 'make_tensors', lambda pack, index, device:
                        {'value': torch.as_tensor(pack['raw'][index], dtype=torch.float32)})
    ledger = d.ForwardLedger(tmp_path / 'ledger.json')
    identity = dict(unit='SYNTHETIC', role='val', intervention='AREA_OFF')
    pack = {'raw': np.arange(4)}
    model = ToyModel()
    with pytest.raises(ValueError, match='synthetic forward failure'):
        d._predict_frozen(model, pack, 'cpu', microbatch=2, ledger=ledger, identity=identity)
    assert ledger.totals()['completed_returned_model_forwards'] == 1
    assert ledger.totals()['failed_call_attempts'] == 1
    q, a, calls = d._predict_frozen(model, pack, 'cpu', microbatch=2, ledger=ledger, identity=identity)
    assert calls == 2 and q.shape == (4, 128) and a.shape == (4,)
    assert ledger.totals()['completed_returned_model_forwards'] == 3
    assert ledger.totals()['started_call_attempts'] == 4


def test_completed_receipt_requires_unchanged_tables_and_identities(tmp_path, monkeypatch):
    monkeypatch.setattr(d.c, 'PUBLIC', tmp_path)
    table = tmp_path / 'TABLE.csv'
    table.write_text('synthetic\n1\n', encoding='utf-8')
    receipt = {'status': 'COMPLETE', 'diagnostic_code_sha256': d.c.sha(d.__file__),
               'input_cache_identities': [{'synthetic': 'input'}],
               'public_table_sha256': {'TABLE.csv': d.c.sha(table)},
               'private_artifact_sha256': {}, 'prior_archive_identities': [{'unit': 'SYNTHETIC'}]}
    d.c.write(tmp_path / 'DONE.json', receipt)
    verified = []
    monkeypatch.setattr(d, '_verify_cache_identities', lambda entries: verified.append('input'))
    monkeypatch.setattr(d, '_verify_unit_identity', lambda identity: verified.append('weight_and_prediction'))
    assert d._reuse_completed('DONE.json', 'anchor') == receipt
    assert verified == ['input', 'weight_and_prediction']
    table.write_text('synthetic\n2\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='PUBLIC_TABLE_CHANGED'):
        d._reuse_completed('DONE.json', 'anchor')


def test_completed_run_skips_all_model_forwards(monkeypatch):
    receipts = {'anchor': {'status': 'COMPLETE', 'kind': 'anchor'},
                'epo': {'status': 'COMPLETE', 'kind': 'epo'}}
    monkeypatch.setattr(d, '_reuse_completed', lambda filename, kind: receipts[kind])
    monkeypatch.setattr(d.old_model, 'build', lambda *a, **k: pytest.fail('completed diagnosis must not build model'))
    monkeypatch.setattr(d, '_predict_frozen', lambda *a, **k: pytest.fail('completed diagnosis must not forward'))
    assert d.run('cpu') == receipts
