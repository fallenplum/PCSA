"""Synthetic-only interface and functional tests; zero optimizer.step calls."""
from __future__ import annotations

import io

import pytest
import torch

from src.models.native_curve_information_probe import NativeCurveInformationProbe, numeric_slots


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(916)
    history = torch.randn(2, 100, generator=generator)
    raw = torch.randn(2, 100, 2, 3, 150, generator=generator)
    mask = torch.rand(2, 100, 2, 150, generator=generator) > .2
    return history, raw, mask, torch.tensor([.7, .8])


def _enabled_model():
    # Synthetic functional intervention, not an optimizer update or a fit.
    model = NativeCurveInformationProbe(42)
    with torch.no_grad():
        generator = torch.Generator().manual_seed(615)
        model.out.weight.copy_(torch.randn(model.out.weight.shape, generator=generator) * .1)
    return model


def test_rng_state_and_exact_initial_base(inputs):
    before = torch.get_rng_state().clone()
    model = NativeCurveInformationProbe(42)
    assert torch.equal(before, torch.get_rng_state())
    history, raw, mask, anchor = inputs
    for mode in ("Z", "C", "F"):
        outputs = model(history, numeric_slots(raw, mask, mode), mask, anchor)
        assert torch.equal(outputs["residual"], torch.zeros_like(outputs["residual"]))
        assert torch.equal(outputs["fused"], model.base(history, anchor))


def test_structure_initialization_and_freeze_are_shared():
    first, second = NativeCurveInformationProbe(42), NativeCurveInformationProbe(42)
    assert first.parameter_counts() == second.parameter_counts()
    assert all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    first.train()
    assert first.training and not first.base.training
    assert all(not p.requires_grad for p in first.base.parameters())
    assert all(p.requires_grad for n, p in first.named_parameters() if not n.startswith("base."))


def test_masked_mean_control_preserves_support_and_has_no_new_scale():
    raw = torch.zeros(1, 100, 2, 3, 150)
    mask = torch.zeros(1, 100, 2, 150, dtype=torch.bool)
    raw[..., :10] = float("nan")
    mask[..., 0] = True
    mask[..., 3] = True
    raw[..., 0], raw[..., 3] = 2., 8.
    raw_before, mask_before = raw.clone(), mask.clone()
    coarse = numeric_slots(raw, mask, "C")
    assert torch.equal(coarse[..., 0], torch.full_like(coarse[..., 0], 5.))
    assert torch.equal(coarse[..., 3], torch.full_like(coarse[..., 3], 5.))
    assert torch.equal(coarse.masked_select(~mask.unsqueeze(-2).expand_as(coarse)), torch.zeros(100 * 2 * 3 * 148))
    assert torch.equal(mask_before, mask)
    torch.testing.assert_close(raw_before, raw, equal_nan=True, rtol=0, atol=0)


def test_all_missing_values_are_removed_before_arithmetic(inputs):
    history, raw, mask, anchor = inputs
    raw = torch.full_like(raw, float("nan"))
    mask = torch.zeros_like(mask)
    model = _enabled_model()
    for mode in ("Z", "C", "F"):
        values = numeric_slots(raw, mask, mode)
        assert torch.equal(values, torch.zeros_like(values))
        assert torch.equal(model.curve_features(values, mask), torch.zeros(2, 320))
        assert torch.isfinite(model(history, values, mask, anchor)["fused"]).all()


def test_raw_numeric_path_and_within_bin_control_are_functional(inputs):
    history, raw, mask, anchor = inputs
    model = _enabled_model()
    outputs = {mode: model(history, numeric_slots(raw, mask, mode), mask, anchor)["fused"]
               for mode in ("Z", "C", "F")}
    assert not torch.equal(outputs["F"], outputs["Z"])
    assert not torch.equal(outputs["F"], outputs["C"])
    changed = raw.clone()
    changed[mask.unsqueeze(-2).expand_as(changed)] += .7
    z = model(history, numeric_slots(changed, mask, "Z"), mask, anchor)["fused"]
    assert torch.equal(outputs["Z"], z)
    f = model(history, numeric_slots(changed, mask, "F"), mask, anchor)["fused"]
    assert not torch.equal(outputs["F"], f)


def test_zero_initialization_and_later_gradient_paths(inputs):
    history, raw, mask, anchor = inputs
    initial = NativeCurveInformationProbe(42)
    initial(history, raw, mask, anchor)["fused"].square().mean().backward()
    assert initial.out.weight.grad.abs().sum() > 0
    assert initial.curve1.weight.grad is not None and initial.curve1.weight.grad.abs().sum() == 0
    model = _enabled_model()
    model(history, raw, mask, anchor)["fused"].square().mean().backward()
    for module in (model.curve1, model.curve2, model.record, model.temporal, model.fusion, model.out):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert all(p.grad is None for p in model.base.parameters())


def test_restore_and_anchor_once(inputs):
    history, raw, mask, anchor = inputs
    model = _enabled_model().eval()
    state_buffer = io.BytesIO()
    torch.save(model.state_dict(), state_buffer)
    state_buffer.seek(0)
    restored = NativeCurveInformationProbe(42)
    restored.load_state_dict(torch.load(state_buffer, weights_only=True))
    before = restored(history, raw, mask, anchor)
    for key, value in model(history, raw, mask, anchor).items():
        assert torch.equal(before[key], value)
    after = restored(history, raw, mask, anchor + .125)
    assert torch.equal(after["residual"], before["residual"])
    torch.testing.assert_close(after["fused"] - before["fused"], torch.full((2, 128), .125), rtol=0, atol=1e-6)


@pytest.mark.parametrize("fault", ["future_record", "bad_support", "bad_dtype", "supported_nan", "bad_mode"])
def test_illegal_inputs_fail_closed(inputs, fault):
    _, raw, mask, _ = inputs
    if fault == "future_record":
        raw = torch.cat((raw, raw[:, :1]), dim=1)
    elif fault == "bad_support":
        mask = mask.to(torch.float32)
    elif fault == "bad_dtype":
        raw = raw.to(torch.float16)
    elif fault == "supported_nan":
        raw = raw.clone()
        raw[mask.unsqueeze(-2).expand_as(raw)] = float("nan")
    with pytest.raises(ValueError):
        numeric_slots(raw, mask, "unknown" if fault == "bad_mode" else "F")
