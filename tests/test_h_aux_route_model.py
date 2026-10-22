"""Synthetic graph checks only; no optimizer construction or update."""
from io import BytesIO

import pytest
import torch

from src.models.c_raw_information_baselines.model import build_model
from src.models.h_aux_route_audit.model import HAuxRouteAudit, route_gradients


def fixture(seed=42):
    generator = torch.Generator().manual_seed(seed + 20001)
    h = torch.randn(3, 100, generator=generator)
    aux = torch.randn(3, 300, generator=generator)
    anchor = torch.tensor([-.2, .1, .7], dtype=torch.float32)
    target = torch.randn(3, 128, generator=generator)
    valid = torch.rand(3, 128, generator=generator) > .2
    target[~valid] = float('nan')
    return h, aux, anchor, target, valid


def mse(prediction, target, valid):
    difference = prediction.masked_fill(~valid, 0) - target.masked_fill(~valid, 0)
    return difference.square().sum() / valid.sum()


def open_residual(model):
    """Explicit synthetic intervention, not an optimizer update or trained fit."""
    with torch.no_grad():
        model.out.weight.copy_(torch.linspace(-.02, .03, 128 * 128).reshape(128, 128))
        model.out.bias.copy_(torch.linspace(-.01, .01, 128))


@pytest.mark.parametrize('seed', [42, 3407])
def test_base_identity_rng_and_active_parameter_partition(seed):
    before = torch.get_rng_state().clone()
    model = HAuxRouteAudit(seed)
    assert torch.equal(before, torch.get_rng_state())
    old = build_model(100, seed)
    assert all(torch.equal(value, old.state_dict()[name]) for name, value in model.base.state_dict().items())
    base, aux = model.base_parameters(), model.auxiliary_parameters()
    assert len(base) == len(aux) == 6
    assert sum(p.numel() for p in base) == 93355
    assert sum(p.numel() for p in aux) == 60480
    assert sum(p.numel() for p in model.parameters()) == 153835
    assert not ({id(p) for p in base} & {id(p) for p in aux})
    assert {id(p) for p in base + aux} == {id(p) for p in model.parameters()}


@pytest.mark.parametrize('seed', [42, 3407])
def test_zero_residual_starts_at_original_prediction_and_anchor_once(seed):
    model = HAuxRouteAudit(seed)
    h, aux, anchor, _, _ = fixture(seed)
    out = model(h, aux, anchor)
    assert torch.equal(out['base'], model.base(h, anchor))
    assert torch.equal(out['base'], out['fused'])
    assert torch.count_nonzero(out['residual']) == 0
    with torch.no_grad():
        model.base.common_head.weight.zero_()
        model.base.common_head.bias.zero_()
    out = model(h, aux, anchor)
    assert torch.equal(out['fused'], anchor[:, None].expand(-1, 128))


@pytest.mark.parametrize('seed', [42, 3407])
def test_h_only_readout_never_consumes_auxiliary_values(seed):
    model = HAuxRouteAudit(seed)
    open_residual(model)
    h, aux, anchor, _, _ = fixture(seed)
    changed = aux + .5
    a, b = model(h, aux, anchor), model(h, changed, anchor)
    assert torch.equal(a['base'], b['base'])
    assert not torch.equal(a['fused'], b['fused'])
    assert not torch.equal(a['residual'], b['residual'])


def test_isolated_base_gradient_is_exact_original_h_gradient():
    model, old = HAuxRouteAudit(42), build_model(100, 42)
    open_residual(model)
    h, aux, anchor, target, valid = fixture()
    info = route_gradients(model, model(h, aux, anchor), target, valid, 'ISOLATED')
    mse(old(h, anchor), target, valid).backward()
    assert info['count'] == int(valid.sum()) and not info['skipped']
    assert all(torch.equal(a.grad, b.grad) for a, b in zip(model.base_parameters(), old.parameters()))


def test_joint_base_and_auxiliary_receive_different_exact_objectives():
    model = HAuxRouteAudit(3407)
    open_residual(model)
    h, aux, anchor, target, valid = fixture(3407)
    outputs = model(h, aux, anchor)
    lh, lf = mse(outputs['base'], target, valid), mse(outputs['fused'], target, valid)
    expected_b = torch.autograd.grad(.5 * lh + .5 * lf, model.base_parameters(), retain_graph=True)
    expected_a = torch.autograd.grad(lf, model.auxiliary_parameters())
    route_gradients(model, model(h, aux, anchor), target, valid, 'JOINT')
    assert all(torch.equal(p.grad, g) for p, g in zip(model.base_parameters(), expected_b))
    assert all(torch.equal(p.grad, g) for p, g in zip(model.auxiliary_parameters(), expected_a))


def test_auxiliary_condition_is_detached_from_base_but_not_aux_parameters():
    model = HAuxRouteAudit(42)
    open_residual(model)
    h, aux, anchor, _, _ = fixture()
    outputs = model(h, aux, anchor)
    base = torch.autograd.grad(outputs['residual'].sum(), model.base_parameters(), allow_unused=True, retain_graph=True)
    assert all(value is None for value in base)
    gradients = torch.autograd.grad(outputs['residual'].sum(), model.auxiliary_parameters())
    assert all(torch.isfinite(value).all() and torch.count_nonzero(value) for value in gradients)


def test_zero_initialized_head_has_expected_initial_gradient_boundary():
    model = HAuxRouteAudit(42)
    h, aux, anchor, target, valid = fixture()
    route_gradients(model, model(h, aux, anchor), target, valid, 'ISOLATED')
    params = model.auxiliary_parameters()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert all(torch.count_nonzero(p.grad) == 0 for p in params[:-2])
    assert all(torch.count_nonzero(p.grad) for p in params[-2:])


def test_empty_support_clears_stale_gradients_without_update():
    model = HAuxRouteAudit(42)
    h, aux, anchor, target, valid = fixture()
    route_gradients(model, model(h, aux, anchor), target, valid, 'ISOLATED')
    out = route_gradients(model, model(h, aux, anchor), torch.full_like(target, float('nan')), torch.zeros_like(valid), 'JOINT')
    assert out['count'] == 0 and out['skipped']
    assert all(p.grad is None for p in model.parameters())


def test_unsupported_nan_targets_are_excluded_from_both_denominators():
    model = HAuxRouteAudit(42)
    h, aux, anchor, _, _ = fixture()
    target = torch.full((3, 128), float('nan'))
    valid = torch.zeros((3, 128), dtype=torch.bool)
    valid[0, :2] = True
    target[0, :2] = torch.tensor([2., 4.])
    outputs = model(h, aux, anchor)
    expected = mse(outputs['base'], target, valid).detach()
    result = route_gradients(model, outputs, target, valid, 'ISOLATED')
    assert result['count'] == 2 and torch.equal(result['loss_h'], expected)
    assert torch.equal(result['loss_f'], expected)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_separate_auxiliary_clipping_does_not_change_base_gradient():
    model = HAuxRouteAudit(42)
    open_residual(model)
    h, aux, anchor, target, valid = fixture()
    route_gradients(model, model(h, aux, anchor), target, valid, 'ISOLATED')
    before = [p.grad.clone() for p in model.base_parameters()]
    torch.nn.utils.clip_grad_norm_(model.auxiliary_parameters(), .0001, error_if_nonfinite=True)
    assert all(torch.equal(p.grad, saved) for p, saved in zip(model.base_parameters(), before))


def test_synthetic_checkpoint_restore_and_predictions_are_exact():
    model, restored = HAuxRouteAudit(42), HAuxRouteAudit(42)
    open_residual(model)
    h, aux, anchor, _, _ = fixture()
    stream = BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    a, b = model(h, aux, anchor), restored(h, aux, anchor)
    assert all(torch.equal(a[key], b[key]) for key in a)


@pytest.mark.parametrize('bad', ['history_width', 'aux_width', 'dtype', 'nan', 'anchor'])
def test_invalid_input_fails_closed(bad):
    model = HAuxRouteAudit(42)
    h, aux, anchor, _, _ = fixture()
    if bad == 'history_width': h = h[:, :-1]
    if bad == 'aux_width': aux = aux[:, :-1]
    if bad == 'dtype': aux = aux.double()
    if bad == 'nan': aux[0, 0] = float('nan')
    if bad == 'anchor': anchor = anchor[:, None]
    with pytest.raises((RuntimeError, ValueError)):
        model(h, aux, anchor)
