"""Pure synthetic arithmetic/forward acceptance: zero fits and optimizer updates."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import calendar_baseline_data as d
from scripts.autonomous_research_20261020 import calendar_baseline_models as m


@pytest.fixture(autouse=True)
def forbid_fitting(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('NO_SYNTHETIC_OR_REAL_FIT_OR_OPTIMIZER_ALLOWED')
    monkeypatch.setattr(m.ExtraTreesRegressor, 'fit', forbidden)
    monkeypatch.setattr(torch.optim.AdamW, 'step', forbidden)
    monkeypatch.setattr(m, 'differential_evolution', forbidden)
    monkeypatch.setattr(m, 'minimize', forbidden)


def prefix(uid='A', condition=('T', '0.5', '25'), role='train'):
    return d.PrefixRecord(uid, condition, role, np.array([1., .99, .98, .97]),
                          np.array([0., 7., 14., 21.]), 'T', .5, 25.)


def scaler():
    # A hand-constructed fixed affine transform, not a fitted preprocessor.
    return d.PrefixScaler(np.zeros(10), np.ones(10), ('T',), 3)


def target(p, h=(1, 2), y=(.96, .95), purpose='source_supervised_fitting'):
    return d.TargetRecord(p.uid, np.array(h), np.array(y), np.ones(len(h), bool), purpose)


def test_hand_calculated_weighted_median_and_profile():
    assert m.weighted_median([5., 1., 3.], [1., 3., 1.]) == 1.
    assert m._slope([-3., -2., -1., 0.], [.03, .02, .01, 0.]) == pytest.approx(-.01)
    t = np.array([0., 1., 2., 3.]); q = 1. - .01 * t
    a, loss = m.power_profile(1., t, q)
    assert a == pytest.approx(1.) and loss < 1e-15  # percent coefficient, not ratio coefficient
    assert m.power_profile(0., t, q)[0] == 0.
    a, loss = m.power_profile(10., np.array([0., 100., 200., 300.]), np.array([1., .99, .98, .97]))
    assert 0 <= a <= 1000 and np.isfinite(loss) and a < 1e-20


def test_query_features_are_fixed_per_query_and_calendar_units():
    p, sc = prefix(), scaler()
    allqueries = m.query_matrix(p, [0, 7, 7305], sc)
    np.testing.assert_array_equal(m.query_matrix(p, [7], sc)[0], allqueries[1])
    assert allqueries.shape == (3, sc.dimension + 3)
    np.testing.assert_allclose(allqueries[0, -3:], [3 / 52, np.sqrt(3 / 52), np.log1p(3 / 52)])
    np.testing.assert_array_equal(allqueries[:, :sc.dimension], np.broadcast_to(allqueries[0, :sc.dimension], (3, sc.dimension)))
    for invalid in ([7306], [-1], [.1], [np.nan]):
        with pytest.raises((m.ModelContractError, d.DataContractError)): m.query_matrix(p, invalid, sc)


def test_support_roles_condition_weights_and_validation_macro():
    a, b, c = prefix('A'), prefix('B'), prefix('C', ('T', '1', '25'))
    rows = [(a, np.array([1]), np.array([.8])), (b, np.array([1, 2]), np.array([.8, .8])),
            (c, np.array([1, 2, 3]), np.array([.8] * 3))]
    weights = m.row_weights(rows)
    np.testing.assert_allclose([weights[:1].sum(), weights[1:3].sum(), weights[3:].sum()], [1.5, 1.5, 3.])
    assert weights.mean() == 1.
    assert m.condition_macro_mae([np.array([.9]), np.array([1., 1.]), np.array([1.2] * 3)], rows) == pytest.approx(.275)
    parsed = m._legal_rows([a], {'A': target(a)}, 'train')
    assert len(parsed) == 1
    with pytest.raises(m.ModelContractError): m._legal_rows([a], {'A': target(a, purpose='frozen_source_validation_reporting')}, 'train')
    with pytest.raises(m.ModelContractError): m._legal_rows([prefix(role='val')], {'A': target(a)}, 'train')


def test_kernel_anchor_psd_and_analytic_log_gradients():
    block = dict(age=np.array([2., 3., 3., 5.]), h=np.array([0., 1., 7., 12.]),
                 z=np.arange(32, dtype=float).reshape(4, 8) / 100.)
    theta = np.log([.8, 1.2, .7, .1])
    signal, gradients = m._gp_signal(block, block, theta, .02, gradients=True)
    np.testing.assert_array_equal(signal[0], 0.)
    np.testing.assert_allclose(signal, signal.T, atol=1e-18)
    assert np.linalg.eigvalsh(signal).min() > -1e-16
    for k in range(3):
        step = np.zeros(4); step[k] = 1e-5
        finite_difference = (m._gp_signal(block, block, theta + step, .02) - m._gp_signal(block, block, theta - step, .02)) / 2e-5
        np.testing.assert_allclose(gradients[k], finite_difference, rtol=3e-5, atol=2e-13)


def test_mlp_initial_anchor_seed_and_unlocked_gradient_paths_without_updates():
    sc = scaler(); model = m.build_mlp(sc.dimension, 42); same = m.build_mlp(sc.dimension, 42)
    assert sum(v.numel() for v in model.parameters()) == 128 * sc.dimension + 8832
    for key in model.state_dict(): torch.testing.assert_close(model.state_dict()[key], same.state_dict()[key], rtol=0, atol=0)
    p = prefix(); x = torch.tensor(m.query_matrix(p, [7, 30], sc), dtype=torch.float32)
    x0 = torch.tensor(m.query_matrix(p, [0, 0], sc), dtype=torch.float32); anchors = torch.tensor([.97, .97])
    torch.testing.assert_close(model(x, x0, anchors), anchors, rtol=0, atol=0)
    model(x, x0, anchors).sum().backward()
    assert model.layers[-1].weight.grad.abs().sum() > 0
    assert model.layers[0].weight.grad.abs().sum() == 0  # expected while final head is zero
    model.zero_grad(set_to_none=True)
    with torch.no_grad(): model.layers[-1].weight.fill_(.1)  # fixture, not an optimizer update
    model(x, x0, anchors).square().sum().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.layers[0].weight.grad.abs().sum() > 0
    torch.testing.assert_close(model.residual(x0, x0), torch.zeros(2), rtol=0, atol=0)


def test_hand_constructed_local_pooled_gp_predictions_and_subset_invariance():
    p, sc = prefix(), scaler(); grid = np.array([0, 7, 14])
    linear = m.FittedModel('LINEAR', None, {'slope': -.01})
    power = m.FittedModel('POWER', None, {'coefficient_percent': 1., 'exponent': 1.})
    for model in (linear, power): np.testing.assert_allclose(m.predict_grid(model, [p], sc, grid), [[.97, .96, .95]])
    mean = m.FittedModel('POOLED_TREND', None, dict(conditions=(p.condition,), coefficients=np.array([.1, -.2, .03, -.01])))
    block = dict(z=np.ones((2, 8)) * .1, age=np.array([2., 3.]), h=np.array([1., 2.]), alpha=np.array([.1, -.2]))
    gp = m.FittedModel('BLOCK_GP', None, dict(mean_state=mean, blocks={p.condition: block},
                                           log_parameters=np.log([1., 1., 1., .1]), residual_scale=.1))
    for model in (mean, gp):
        full = m.predict_grid(model, [p], sc, grid)
        assert full[0, 0] == p.q_ratio[-1]
        np.testing.assert_allclose(m.predict_grid(model, [p], sc, [14]), full[:, 2:], rtol=0, atol=1e-15)
    unknown = prefix('U', ('unseen', '.5', '25'), 'val')
    np.testing.assert_array_equal(m.predict_grid(gp, [unknown], sc, grid), m.predict_grid(mean, [unknown], sc, grid))


def test_persisted_selected_and_last_without_fit(tmp_path):
    p, sc = prefix(), scaler(); neural = m.build_mlp(sc.dimension, 3407)
    with torch.no_grad(): neural.layers[-1].weight.copy_(torch.linspace(-.1, .1, 64).reshape(1, 64))
    checkpoint = dict(model_state=m._cpu_state(neural), optimizer_state={}, torch_rng_state=torch.get_rng_state(),
                      numpy_order_rng={}, epoch=1)
    model = m.FittedModel('MLP', 3407, dict(selected=checkpoint, last=copy.deepcopy(checkpoint)),
                          consumption=dict(completed_updates=0), config=dict(static_dimension=sc.dimension))
    before = m.predict_grid(model, [p], sc, [0, 7, 21]); directory = tmp_path / 'neural'
    manifest = m.save_model(model, directory, 'scaler_fixture_sha'); restored = m.load_model(directory)
    np.testing.assert_array_equal(m.predict_grid(restored, [p], sc, [0, 7, 21]), before)
    assert before[0, 0] == p.q_ratio[-1] and manifest['scaler_sha256'] == 'scaler_fixture_sha'
    linear = m.FittedModel('LINEAR', None, dict(slope=-.01)); m.save_model(linear, tmp_path / 'linear')
    np.testing.assert_array_equal(m.predict_grid(m.load_model(tmp_path / 'linear'), [p], sc, [7]), [[.96]])
    saved = json.loads((directory / 'MODEL_MANIFEST.json').read_text()); saved['model_sha256'] = '0' * 64
    (directory / 'MODEL_MANIFEST.json').write_text(json.dumps(saved))
    with pytest.raises(m.ModelContractError): m.load_model(directory)


def test_missing_targets_do_not_become_valid_rows():
    p = prefix(); targets = d.TargetRecord(p.uid, np.array([1, -1, 7]), np.array([.96, np.nan, .95]),
                                          np.array([True, False, True]), 'source_supervised_fitting')
    rows = m._legal_rows([p], {p.uid: targets}, 'train')
    np.testing.assert_array_equal(rows[0][1], [1, 7]); np.testing.assert_array_equal(rows[0][2], [.96, .95])
    invalid = d.TargetRecord(p.uid, np.array([1]), np.array([0.]), np.array([True]), 'source_supervised_fitting')
    with pytest.raises(m.ModelContractError): m._legal_rows([p], {p.uid: invalid}, 'train')


def test_gp_status_budget_is_not_abnormal_line_search():
    assert m.gp_optimizer_budget_status(None) is False
    assert m.gp_optimizer_budget_status(SimpleNamespace(success=True, status=0)) is False
    assert m.gp_optimizer_budget_status(SimpleNamespace(success=False, status=1)) is True
    with pytest.raises(m.ModelContractError, match='OUTSIDE_FIXED_BUDGET'):
        m.gp_optimizer_budget_status(SimpleNamespace(success=False, status=2))
