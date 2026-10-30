import numpy as np
import pytest
import torch
from scripts.viq4lodo_baselines_attribution import common as c, train, replay
from scripts.signal_only_4lodo_epo import metrics

def test_literal_original_budgets_and_actual_optimizer_rules():
    cp = train.configuration('CPTransformer-VIQ')
    bm = train.configuration('BatteryMFormer-VIQ')
    assert (cp['train_epochs'], cp['patience'], cp['batch_size'], cp['learning_rate']) == (250, 50, 512, .00005)
    assert (bm['train_epochs'], bm['patience'], bm['batch_size'], bm['learning_rate']) == (300, 30, 128, .00015)
    assert cp['gradient_clip'] is bm['gradient_clip'] is None
    assert (bm['lambda_recovery'], bm['lambda_mem'], bm['lambda_life_loss']) == (100., 10., 0.)
    assert bm['dropout'] == .1 and cp['dropout'] == .2

def test_native_anchor_scale_and_effective_batch_denominators():
    query = torch.tensor([[2., 9.], [3., 4.]], requires_grad=True)
    anchor = torch.tensor([2., 7.], requires_grad=True)
    target = torch.ones_like(query)
    mask = torch.tensor([[True, False], [True, True]])
    amask = torch.tensor([True, False])
    loss, qs, aa = train.batch_losses({'queries': query, 'anchor': anchor}, target,
        mask, torch.ones(2), amask, 3, 1)
    assert qs.item() == 14.
    assert aa.item() == pytest.approx(.04)
    assert loss.item() == pytest.approx(14. / 3. + .04)
    loss.backward()
    assert anchor.grad[0].item() == pytest.approx(.08)
    assert anchor.grad[1].item() == 0.

def test_microbatch_losses_have_same_gradient_as_effective_batch():
    q = torch.arange(8., requires_grad=True).reshape(4, 2)
    q.retain_grad()
    a = torch.arange(4., requires_grad=True)
    target, mask = torch.ones_like(q), torch.ones_like(q, dtype=torch.bool)
    labels, valid = torch.ones(4), torch.tensor([True, False, True, True])
    full = train.batch_losses({'queries': q, 'anchor': a}, target, mask, labels, valid, 8, 3)[0]
    micro = sum(train.batch_losses({'queries': q[i:i+1], 'anchor': a[i:i+1]},
        target[i:i+1], mask[i:i+1], labels[i:i+1], valid[i:i+1], 8, 3)[0] for i in range(4))
    assert torch.equal(full, micro)
    assert all(torch.allclose(x, y) for x, y in zip(torch.autograd.grad(full, (q, a), retain_graph=True),
        torch.autograd.grad(micro, (q, a))))

def test_replay_nested_float_lists_use_same_leaf_tolerance():
    checks = replay.Checks()
    checks.compare({'x': [{'z': 1. + 2e-16}]}, {'x': [{'z': 1.}]}, 'toy')
    assert checks.count == 1
    with pytest.raises(RuntimeError):
        checks.compare({'x': [{'z': 1.001}]}, {'x': [{'z': 1.}]}, 'bad')

def test_independent_metrics_match_production_with_unequal_support():
    rng = np.random.default_rng(17)
    target = rng.uniform(.1, 1., (4, 5000))
    prediction = target + rng.normal(0., .03, target.shape)
    mask = np.zeros(target.shape, dtype=bool)
    mask[0, 100:180] = True
    mask[1, 100:900] = True
    mask[2, 100:1100] = True
    mask[3, 100:440] = True
    domains = np.asarray(['one', 'two', 'two', 'three'])
    archive = dict(prediction=prediction, target_encoded=target, score_mask=mask, domains=domains)
    actual = replay.independent_scores(archive)
    expected, _ = metrics.score(prediction, target, mask, domains)
    replay.Checks().compare(actual, expected, 'synthetic_metric')

def test_prediction_input_whitelist_ignores_labels_and_metadata():
    pack = {'raw': np.ones((2, 100, 2, 150, 3), np.float32),
        'point_mask': np.ones((2, 100, 2, 150), bool),
        'SOH': np.full((2, 100), np.nan), 'future_length': np.asarray([2, 3])}
    assert set(train.inputs(pack, slice(None), 'cpu')) == {'raw', 'point_mask'}

def test_finite_budget_and_no_implicit_seeds_or_ridge():
    assert len(c.units()) == 8
    assert {u['seed'] for u in c.units()} == {42}
    assert {u['arm'] for u in c.units()} == set(c.ARMS)
    assert len(c.queries()) == 128 and c.queries()[0] == 101 and c.queries()[-1] == 5000
