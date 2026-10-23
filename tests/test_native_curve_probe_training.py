"""Artificial tensor-only training-helper tests: zero optimizer.step calls.

No qualification entrypoint is called and no optimizer step is mocked/counted
as a real update. The separate budget-gated script owns actual-update evidence.
"""
from __future__ import annotations

import inspect

import pytest
import torch

from scripts.autonomous_research_20261020 import native_curve_probe_training as t
from src.models.native_curve_information_probe import NativeCurveInformationProbe


@pytest.fixture
def fixture():
    generator = torch.Generator().manual_seed(9271)
    prefix = {"S": torch.randn(2, 100, generator=generator),
              "RAW": torch.randn(2, 100, 2, 3, 150, generator=generator),
              "point_valid": torch.rand(2, 100, 2, 150, generator=generator) > .2,
              "z100": torch.tensor([.1, .8], dtype=torch.float32)}
    target = torch.randn(2, 128, generator=generator)
    valid = torch.rand(2, 128, generator=generator) > .2
    target[~valid] = float("nan")
    return prefix, target, valid


def test_original_supported_loss_masks_before_subtraction():
    prediction = torch.ones(2, 128, requires_grad=True)
    target = torch.full((2, 128), float("nan"))
    valid = torch.zeros(2, 128, dtype=torch.bool)
    valid[0, :2] = True
    target[0, :2] = torch.tensor([3., 5.])
    loss, squared, count = t.masked_query_mse(prediction, target, valid)
    assert count == 2 and float(loss.detach()) == 10. and float(squared.detach()) == 20.
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert torch.equal(prediction.grad[~valid], torch.zeros(254))


@pytest.mark.parametrize("mode", ["Z", "C", "F"])
def test_backward_zero_head_and_base_freeze_without_step(fixture, mode):
    prefix, target, valid = fixture
    model = NativeCurveInformationProbe(42)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = t.backward_batch(model, prefix, target, valid, mode)
    assert result.count == int(valid.sum()) and not result.skipped and result.optimizer_step_calls == 0
    assert result.loss is not None and result.gradient_norm_before_clip is not None
    assert all(not value.requires_grad and value.grad is None for value in model.base.parameters())
    assert not model.base.training
    assert model.out.weight.grad.abs().sum() > 0
    for name, value in model.named_parameters():
        if not name.startswith(("base.", "out.")):
            assert value.grad is not None and value.grad.abs().sum() == 0
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(value.grad) for value in t.trainable_parameters(model)]))
    assert norm <= 1.000001


def test_empty_supervision_clears_grads_without_loss_or_step(fixture):
    prefix, target, valid = fixture
    model = NativeCurveInformationProbe(42)
    t.backward_batch(model, prefix, target, valid, "F")
    result = t.backward_batch(model, prefix, torch.full_like(target, float("nan")), torch.zeros_like(valid), "F")
    assert result == t.BatchResult(0, True, None, None, None)
    assert all(value.grad is None for value in model.parameters())


def test_target_free_predictions_and_exact_initial_base(fixture):
    prefix, _, _ = fixture
    model = NativeCurveInformationProbe(42)
    for mode in ("Z", "C", "F"):
        output = t.predict_queries(model, prefix, mode)
        assert set(output) == {"base", "fused", "residual"}
        assert all(value.shape == (2, 128) and not value.requires_grad for value in output.values())
        assert torch.equal(output["fused"], model.base(prefix["S"], prefix["z100"]))
    assert t.PREDICTION_BATCH_SIZE == 32
    assert "target" not in inspect.signature(t.predict_queries).parameters


@pytest.mark.parametrize("fault", ["target", "mask", "missing", "shape", "dtype", "supported_nan", "bad_mode"])
def test_prefix_interface_rejects_labels_and_illegal_values(fixture, fault):
    prefix, target, valid = fixture
    prefix = dict(prefix)
    if fault in ("target", "mask"):
        prefix[fault] = target if fault == "target" else valid
    elif fault == "missing":
        del prefix["z100"]
    elif fault == "shape":
        prefix["RAW"] = prefix["RAW"][:, :99]
    elif fault == "dtype":
        prefix["point_valid"] = prefix["point_valid"].float()
    elif fault == "supported_nan":
        prefix["RAW"] = prefix["RAW"].clone()
        prefix["RAW"][prefix["point_valid"].unsqueeze(-2).expand_as(prefix["RAW"])] = float("nan")
    with pytest.raises(ValueError):
        t.predict_queries(NativeCurveInformationProbe(42), prefix, "bad" if fault == "bad_mode" else "F")


@pytest.mark.parametrize("fault", ["valid_target_nan", "valid_mask_dtype", "target_shape", "unfreeze_base", "freeze_branch"])
def test_loss_and_parameter_contract_fail_closed(fixture, fault):
    prefix, target, valid = fixture
    model = NativeCurveInformationProbe(42)
    if fault == "valid_target_nan":
        target = target.clone()
        target[valid] = float("nan")
    elif fault == "valid_mask_dtype":
        valid = valid.float()
    elif fault == "target_shape":
        target = target[:, :127]
    elif fault == "unfreeze_base":
        next(model.base.parameters()).requires_grad_(True)
    else:
        model.curve1.weight.requires_grad_(False)
    with pytest.raises(ValueError):
        t.backward_batch(model, prefix, target, valid, "F")


def test_optimizer_ownership_construction_performs_no_step():
    model = NativeCurveInformationProbe(42)
    optimizer = t.make_optimizer(model)
    assert len(optimizer.state) == 0
    assert t._validate_optimizer(model, optimizer) == t.trainable_parameters(model)
    assert tuple(map(id, optimizer.param_groups[0]["params"])) == tuple(map(id, t.trainable_parameters(model)))
    assert not set(map(id, model.base.parameters())) & set(map(id, optimizer.param_groups[0]["params"]))
