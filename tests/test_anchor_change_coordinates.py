"""Bounded CPU synthetic acceptance; no real labels or optimizer updates."""
from copy import deepcopy

import pytest
import torch

from scripts.anchor_change_coordinates.losses import anchor_change_auxiliary
from scripts.multiprefix_signal_confirmation.model import build
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.state_dynamics_shared_flow.model import build as legacy_build


@pytest.fixture(scope='module', autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def sample(batch=1):
    generator = torch.Generator().manual_seed(612)
    raw = torch.randn(batch, 100, 2, 150, 3, generator=generator)
    mask = torch.rand(batch, 100, 2, 150, generator=generator) > .12
    mask[:, 27:29] = False
    raw[~mask] = float('nan')
    return raw, mask


def mixed_labels():
    generator = torch.Generator().manual_seed(714)
    future = torch.randn(4, 7, generator=generator, dtype=torch.float64)
    qmask = torch.tensor([[True, False, True, True, False, True, False],
                          [True, True, False, False, True, False, True],
                          [False, False, False, False, False, False, False],
                          [True, False, False, True, True, True, True]])
    amask = torch.tensor([True, False, True, False])
    anchor = torch.tensor([.4, float('nan'), -.2, float('nan')], dtype=torch.float64)
    future[~qmask] = float('nan')
    return future, anchor, qmask, amask


def legacy_loss(p, a, y, ak, qm, am, nq, na):
    error = torch.where(qm, p, 0.)-torch.where(qm, y, 0.)
    anchor_error = torch.where(am, a, 0.)-torch.where(am, ak, 0.)
    return error.square().sum()/max(nq, 1)+anchor_error.square().sum()/max(na, 1)


def test_masked_legacy_minus_coordinate_equals_registered_cross_term():
    future, anchor, qm, am = mixed_labels()
    generator = torch.Generator().manual_seed(18)
    p = torch.randn(4, 7, generator=generator, dtype=torch.float64)
    a = torch.randn(4, generator=generator, dtype=torch.float64)
    p[~qm] = float('nan'); a[~am] = float('nan')
    nq, na = int(qm.sum()), int(am.sum())
    actual, components = anchor_change_auxiliary(p, a, future, anchor, qm, am, nq, na)
    paired = qm & am[:, None]
    pp, yy = torch.where(paired, p, 0.), torch.where(paired, future, 0.)
    aa, tt = torch.where(paired, a[:, None], 0.), torch.where(paired, anchor[:, None], 0.)
    cross = 2*((aa-tt)*((pp-aa)-(yy-tt))).sum()/nq
    torch.testing.assert_close(legacy_loss(p, a, future, anchor, qm, am, nq, na)-actual,
                               cross, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(actual, sum(components.values()), rtol=0, atol=0)
    assert nq != int(paired.sum()) and components['fallback'] > 0


def test_fp64_hessian_in_independent_anchor_change_output_coordinates():
    target_a, target_d = .4, -.2
    qm, am = torch.ones(1, 1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)
    y, ak = torch.tensor([[target_a+target_d]], dtype=torch.float64), torch.tensor([target_a], dtype=torch.float64)
    def coordinate(x):
        return anchor_change_auxiliary((x[0]+x[1]).reshape(1, 1), x[0].reshape(1),
                                       y, ak, qm, am, 1, 1)[0]
    def old(x):
        return (x[0]+x[1]-target_a-target_d).square()+(x[0]-target_a).square()
    value = torch.tensor([.8, -.5], dtype=torch.float64, requires_grad=True)
    old_h = torch.autograd.functional.hessian(old, value)
    new_h = torch.autograd.functional.hessian(coordinate, value)
    torch.testing.assert_close(old_h, torch.tensor([[4., 2.], [2., 2.]], dtype=torch.float64), rtol=0, atol=0)
    torch.testing.assert_close(new_h, torch.tensor([[4., 0.], [0., 2.]], dtype=torch.float64), rtol=0, atol=0)
    torch.testing.assert_close(old_h.diag(), new_h.diag(), rtol=0, atol=0)


def test_microbatch_loss_and_shared_parameter_gradients_use_global_denominators():
    future, anchor, qm, am = mixed_labels()
    generator = torch.Generator().manual_seed(384)
    full = torch.nn.Linear(3, 8).double()
    with torch.no_grad():
        for parameter in full.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)*.1)
    split = deepcopy(full)
    features = torch.randn(4, 3, generator=generator, dtype=torch.float64)
    nq, na = int(qm.sum()), int(am.sum())
    def objective(model, ix):
        output = model(features[ix])
        return anchor_change_auxiliary(output[:, :7], output[:, 7], future[ix], anchor[ix],
                                       qm[ix], am[ix], nq, na)[0]
    whole = objective(full, slice(None)); whole.backward()
    parts = sum(objective(split, slice(i, i+1)) for i in range(4)); parts.backward()
    torch.testing.assert_close(whole, parts, rtol=1e-13, atol=1e-13)
    for p, q in zip(full.parameters(), split.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-13, atol=1e-13)


def test_no_legal_anchor_retains_original_future_loss_and_no_anchor_gradient():
    p = torch.tensor([[.8, .4, float('nan')]], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([float('nan')], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[.2, .1, float('nan')]], dtype=torch.float64)
    ak, qm, am = torch.tensor([float('nan')]), torch.tensor([[True, True, False]]), torch.tensor([False])
    loss, parts = anchor_change_auxiliary(p, a, y, ak, qm, am, 2, 0)
    expected = ((p[0, :2]-y[0, :2]).square()).mean()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    assert parts['residual'] == parts['point_anchor'] == parts['original_anchor'] == 0
    loss.backward()
    assert torch.isfinite(p.grad).all()
    torch.testing.assert_close(a.grad, torch.zeros_like(a), rtol=0, atol=0)


def test_legal_anchor_without_future_keeps_original_anchor_term():
    p = torch.full((1, 2), float('nan'), requires_grad=True)
    a = torch.tensor([.8], requires_grad=True)
    loss, parts = anchor_change_auxiliary(p, a, torch.full_like(p, float('nan')),
        torch.tensor([.3]), torch.zeros_like(p, dtype=torch.bool), torch.tensor([True]), 0, 1)
    torch.testing.assert_close(loss, (a-.3).square().sum(), rtol=0, atol=0)
    assert parts['residual'] == parts['point_anchor'] == parts['fallback'] == 0
    loss.backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    torch.testing.assert_close(p.grad, torch.zeros_like(p), rtol=0, atol=0)


def test_all_missing_nan_inputs_produce_finite_differentiable_zero():
    p = torch.full((2, 3), float('nan'), requires_grad=True)
    a = torch.full((2,), float('nan'), requires_grad=True)
    loss, parts = anchor_change_auxiliary(p, a, torch.full_like(p, float('nan')),
        torch.full_like(a, float('nan')), torch.zeros_like(p, dtype=torch.bool),
        torch.zeros_like(a, dtype=torch.bool), 0, 0)
    assert loss.requires_grad and torch.isfinite(loss) and loss.detach().item() == 0
    assert all(torch.isfinite(value) and value.detach().item() == 0 for value in parts.values())
    loss.backward()
    torch.testing.assert_close(p.grad, torch.zeros_like(p), rtol=0, atol=0)
    torch.testing.assert_close(a.grad, torch.zeros_like(a), rtol=0, atol=0)


@pytest.mark.parametrize('field', ['queries', 'anchor', 'target_queries', 'target_anchor'])
def test_nonfinite_values_on_legal_support_are_rejected(field):
    values = dict(queries=torch.ones(1, 2), anchor=torch.ones(1), target_queries=torch.ones(1, 2),
                  target_anchor=torch.ones(1), query_mask=torch.ones(1, 2, dtype=torch.bool),
                  anchor_mask=torch.ones(1, dtype=torch.bool), query_denominator=2, anchor_denominator=1)
    for nonfinite in (float('nan'), float('inf')):
        bad = {key: value.clone() if torch.is_tensor(value) else value for key, value in values.items()}
        bad[field].reshape(-1)[0] = nonfinite
        with pytest.raises(ValueError, match='Nonfinite value on legal support'):
            anchor_change_auxiliary(**bad)


def test_shape_boolean_mask_and_whole_batch_denominator_guards():
    values = dict(queries=torch.ones(1, 2), anchor=torch.ones(1), target_queries=torch.ones(1, 2),
                  target_anchor=torch.ones(1), query_mask=torch.ones(1, 2, dtype=torch.bool),
                  anchor_mask=torch.ones(1, dtype=torch.bool), query_denominator=2, anchor_denominator=1)
    for field, value, error in (('queries', torch.ones(2), ValueError),
                                ('anchor_mask', torch.ones(1), TypeError),
                                ('query_denominator', True, TypeError),
                                ('query_denominator', 1, ValueError),
                                ('anchor_denominator', -1, ValueError)):
        with pytest.raises(error):
            anchor_change_auxiliary(**dict(values, **{field: value}))


def test_residual_subtraction_keeps_anchor_gradient_and_explicit_branch_cancels():
    y, ak = torch.tensor([[.2]], dtype=torch.float64), torch.tensor([.4], dtype=torch.float64)
    qm, am = torch.ones(1, 1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)
    p = torch.tensor([[.8]], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([.3], dtype=torch.float64, requires_grad=True)
    _, independent = anchor_change_auxiliary(p, a, y, ak, qm, am, 1, 1)
    gp, ga = torch.autograd.grad(independent['residual'], (p, a))
    error = (p.detach()-a.detach()[:, None])-(y-ak[:, None])
    torch.testing.assert_close(gp, 2*error, rtol=0, atol=0)
    torch.testing.assert_close(ga, -2*error.sum(1), rtol=0, atol=0)
    shared_a = torch.tensor([.3], dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([[.5]], dtype=torch.float64, requires_grad=True)
    _, linked = anchor_change_auxiliary(shared_a[:, None]+delta, shared_a, y, ak, qm, am, 1, 1)
    ga, gd = torch.autograd.grad(linked['residual'], (shared_a, delta))
    torch.testing.assert_close(ga, torch.zeros_like(ga), rtol=0, atol=0)
    assert gd.abs().sum() > 0


def test_loss_stays_unweighted_encoded_and_does_not_clip_outputs():
    p = torch.tensor([[4.]], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([-2.], dtype=torch.float64, requires_grad=True)
    loss, _ = anchor_change_auxiliary(p, a, torch.tensor([[.5]], dtype=torch.float64),
        torch.tensor([.8], dtype=torch.float64), torch.tensor([[True]]), torch.tensor([True]), 1, 1)
    torch.testing.assert_close(loss, torch.tensor(55.37, dtype=torch.float64), rtol=1e-14, atol=1e-14)
    gradients = torch.autograd.grad(loss, (p, a))
    assert all(torch.isfinite(value).all() and value.abs().sum() > 0 for value in gradients)


@pytest.mark.parametrize('builder_arm,legacy_arm', [('O-MULTI', 'T-MULTI-U'), ('P-MULTI', 'C0')])
def test_existing_builder_zero_added_parameters_exact_initial_states_and_forward(builder_arm, legacy_arm):
    for seed in (3407, 2024):
        model, metadata = build(builder_arm, seed)
        old, old_metadata = legacy_build(legacy_arm, seed, 'M')
        assert metadata['new_trainable_parameters'] == 0
        assert metadata['parameters'] == old_metadata['parameters']
        assert metadata['initial_state_sha256'] == parameter_hash(old)
        assert list(model.state_dict()) == list(old.state_dict())
        for name, value in old.state_dict().items():
            assert torch.equal(model.state_dict()[name], value), (builder_arm, seed, name)
        raw, mask = sample(); model.eval(); old.eval()
        with torch.no_grad():
            a, b = model(raw, mask, cutoff=100), old(raw, mask)
        for key in ('queries', 'anchor'):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


@pytest.mark.parametrize('arm', ['O-MULTI', 'P-MULTI'])
def test_actual_model_truncation_and_coordinate_gradient_to_shared_frontend(arm):
    model, _ = build(arm, 3407); model.eval()
    raw, mask = sample()
    for cutoff in (40, 60, 80):
        changed, changed_mask = raw.clone(), mask.clone()
        changed[:, cutoff:] = float('nan'); changed_mask[:, cutoff:] = True
        with torch.no_grad():
            first, second = model(raw, mask, cutoff=cutoff), model(changed, changed_mask, cutoff=cutoff)
        for key in ('queries', 'anchor'):
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    out = model(raw, mask, cutoff=60)
    loss, parts = anchor_change_auxiliary(out['queries'], out['anchor'],
        torch.full_like(out['queries'], .7), torch.full_like(out['anchor'], .4),
        torch.ones_like(out['queries'], dtype=torch.bool), torch.ones_like(out['anchor'], dtype=torch.bool), 128, 1)
    anchor_bias = model.anchor_head[-1].bias if arm == 'O-MULTI' else model.query_head.intercept[-1].bias
    explicit_anchor_gradient = torch.autograd.grad(parts['residual'], anchor_bias, retain_graph=True)[0]
    torch.testing.assert_close(explicit_anchor_gradient, torch.zeros_like(explicit_anchor_gradient), rtol=0, atol=0)
    loss.backward()
    gradients = [parameter.grad for parameter in model.frontend.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(value).all() for value in gradients)
    assert sum(float(value.detach().abs().sum()) for value in gradients) > 0


def test_actual_training_path_both_architectures_main_then_auxiliary_and_one_weight(monkeypatch):
    from scripts.anchor_change_coordinates import train
    from scripts.mamba_flow_fair_confirmation.train import batch_losses
    # Compare actual initialized_model locally against the literal old builder;
    # server P0 separately authenticates its environment-specific frozen hashes.
    synthetic_report = train.c.REPORT/'SYNTHETIC_INITIALIZER_NO_LOCK'
    assert not (synthetic_report/'EXPERIMENT_LOCK.json').exists()
    monkeypatch.setattr(train.c, 'REPORT', synthetic_report)
    raw, mask = sample()
    future_mask = torch.ones(1, 128, dtype=torch.bool)
    future_mask[:, 17::5] = False
    future = torch.full((1, 128), .8)
    future[~future_mask] = float('nan')
    main_anchor, extra_anchor = torch.tensor([1.2]), torch.tensor([.4])
    anchor_mask = torch.tensor([True])
    # Full-batch denominators deliberately exceed this microbatch's support.
    qden, aden, extra_aden = int(future_mask.sum())+9, 3, 2
    for arm, builder in (('O-COORD', 'O-MULTI'), ('P-COORD', 'P-MULTI')):
        model, metadata = train.initialized_model(dict(arm=arm, seed=2024))
        original, original_metadata = build(builder, 2024)
        assert metadata['builder_arm'] == builder and metadata['loss_arm'] == arm
        assert metadata['new_parameters'] == 0
        assert metadata['initial_state_sha256'] == original_metadata['initial_state_sha256']
        for name, value in original.state_dict().items():
            assert torch.equal(model.state_dict()[name], value), (arm, name)
        model.train()
        cutoffs, outputs = [], []
        def before_forward(module, args, kwargs):
            assert set(kwargs) <= {'raw', 'point_mask', 'cutoff'}
            cutoffs.append(kwargs.get('cutoff', 100))
        before = model.register_forward_pre_hook(before_forward, with_kwargs=True)
        after = model.register_forward_hook(lambda module, args, output: outputs.append(output))
        try:
            torch.manual_seed(812)
            actual, components = train.microbatch_objective(model, arm,
                dict(raw=raw, point_mask=mask), future, future_mask, main_anchor,
                anchor_mask, qden, aden, 60, extra_anchor, anchor_mask, extra_aden)
        finally:
            before.remove(); after.remove()
        assert cutoffs == [100, 60] and len(outputs) == 2
        assert outputs[0]['queries'] is not outputs[1]['queries']
        main = batch_losses(outputs[0], future, future_mask, main_anchor,
                            anchor_mask, qden, aden)[0]
        coordinate, parts = anchor_change_auxiliary(outputs[1]['queries'], outputs[1]['anchor'],
            future, extra_anchor, future_mask, anchor_mask, qden, extra_aden)
        torch.testing.assert_close(actual, main+.25*coordinate, rtol=0, atol=0)
        torch.testing.assert_close(components['public'], main, rtol=0, atol=0)
        torch.testing.assert_close(components['auxiliary'], .25*coordinate, rtol=0, atol=0)
        for name, value in parts.items():
            torch.testing.assert_close(components['coordinate_'+name], .25*value, rtol=0, atol=0)
        bias = model.anchor_head[-1].bias if arm == 'O-COORD' else model.query_head.intercept[-1].bias
        main_gradient = torch.autograd.grad(main, bias, retain_graph=True)[0]
        coordinate_gradient = torch.autograd.grad(coordinate, bias, retain_graph=True)[0]
        actual_gradient = torch.autograd.grad(actual, bias)[0]
        assert main_gradient.abs().sum() > 0 and coordinate_gradient.abs().sum() > 0
        torch.testing.assert_close(actual_gradient, main_gradient+.25*coordinate_gradient,
                                   rtol=1e-6, atol=1e-6)
