"""Finite synthetic CPMLP acceptance with no real data or optimizer steps."""
import ast
import hashlib
import io
from pathlib import Path

import pytest
import torch

from scripts.viq10lodo_extension import cpmlp as cp


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    return cp.build(seed=3407).eval()


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(3407)
    raw = torch.randn(2, 100, 2, 150, 3, generator=generator)
    mask = torch.ones(raw.shape[:-1], dtype=torch.bool)
    mask[:, 12] = False
    mask[:, 22, 0, :30] = False
    return raw, mask


def test_official_class_identity_and_fixed_architecture(model):
    manifest = cp.verify_vendored_core()
    core = Path(cp.__file__).with_name("_cpmlp_official_core.py")
    actual = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
              for node in ast.parse(core.read_text(encoding="utf-8")).body
              if isinstance(node, ast.ClassDef)}
    assert actual == manifest["files"][0]["classes"]
    assert len(model.base.intra_MLP) == 12
    assert len(model.base.inter_MLP) == 7
    assert model.base.intra_embed.in_features == 900
    assert model.base.intra_embed.out_features == 32
    assert model.base.inter_flatten[1].in_features == 3200
    assert model.base.inter_flatten[1].out_features == 32
    assert model.base.head_output.in_features == 32
    assert model.base.head_output.out_features == 129
    assert model.config["d_ff"] == 256
    assert model.config["dropout"] == 0
    assert model.config["global_batch_size"] == 32
    assert model.config["selected_table_per_process_batch_size"] == 16
    assert model.config["selected_table_processes"] == 2
    assert model.config["train_epochs"] == 100
    assert model.config["patience"] == model.config["least_epochs"] == 5
    assert model.config["learning_rate"] == 5e-5
    assert model.config["optimizer"] == "Adam"
    assert model.config["weight_decay"] == 0
    assert model.config["scheduler"] == "constant"
    assert model.config["auxiliary_prefixes"] == []
    assert model.config["output_space"] == "native_soh"
    assert torch.equal(model.query_records, torch.linspace(101, 5000, 128).round().long())


def test_curve_interface_preserves_channels_and_phases(inputs):
    raw, mask = inputs
    curves, records = cp._curves_and_record_mask(raw, mask)
    assert curves.shape == (2, 100, 3, 300)
    assert torch.equal(curves[:, 0, :, :150], raw[:, 0, 0].transpose(1, 2))
    assert torch.equal(curves[:, 0, :, 150:], raw[:, 0, 1].transpose(1, 2))
    assert torch.equal(curves[:, 12], torch.zeros_like(curves[:, 12]))
    assert torch.equal(curves[:, 22, :, :30], torch.zeros(2, 3, 30))
    assert not records[:, 12].any()


def test_masked_junk_and_all_missing_inputs(model, inputs):
    raw, mask = inputs
    clean = torch.where(mask[..., None], raw, 0.0)
    masked_junk = raw.clone()
    masked_junk[~mask] = torch.nan
    with torch.no_grad():
        expected = model(clean, mask)
        actual = model(masked_junk, mask)
        absent = model(torch.full_like(raw, torch.nan), torch.zeros_like(mask))
    assert actual["anchor"].shape == (2,)
    assert actual["queries"].shape == (2, 128)
    for key in actual:
        assert actual[key].dtype == torch.float32
        assert torch.equal(actual[key], expected[key])
        assert torch.isfinite(actual[key]).all()
        assert torch.isfinite(absent[key]).all()


def test_contract_rejects_extra_information_and_invalid_inputs(model, inputs):
    raw, mask = inputs
    with pytest.raises(ValueError, match="K100"):
        model(raw, mask, cutoff=40)
    with pytest.raises(ValueError, match="FIXED_QUERY"):
        model(raw, mask, query_records=model.query_records + 1)
    with pytest.raises(TypeError):
        model(raw, mask, history_soh=torch.ones(2, 100))
    with pytest.raises(TypeError):
        model(raw, mask, nominal_capacity=torch.ones(2))
    with pytest.raises(ValueError, match="BOOLEAN_POINT_MASK"):
        model(raw, mask.float())
    with pytest.raises(ValueError, match="FP32_RAW"):
        model(raw.double(), mask)
    with pytest.raises(ValueError, match="RAW_B_100_2_150_3"):
        model(raw[:, :99], mask[:, :99])
    invalid = raw.clone()
    invalid[0, 0, 0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match="FINITE_SUPPORTED"):
        model(invalid, mask)


def test_adapter_preserves_official_forward(model, inputs):
    raw, mask = inputs
    curves, records = cp._curves_and_record_mask(raw, mask)
    with torch.no_grad():
        official = model.base(curves, records)
        actual = model(raw, mask)
    assert torch.equal(official[:, 0], actual["anchor"])
    assert torch.equal(official[:, 1:], actual["queries"])


def test_all_head_rows_and_encoder_parameters_have_finite_gradients(model, inputs):
    raw, mask = inputs
    raw = raw.detach().requires_grad_(True)
    model.train()
    model.zero_grad(set_to_none=True)
    result = model(raw, mask)
    forbidden = torch.full((2, 100), 0.95, requires_grad=True)
    assert model.training_auxiliary(result, {"history_soh": forbidden}) == {}
    loss = (result["queries"] - 0.9).square().mean() + (result["anchor"] - 0.95).square().mean()
    loss.backward()
    assert forbidden.grad is None
    assert torch.count_nonzero(raw.grad[~mask]) == 0
    assert raw.grad[mask].abs().sum() > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    head = model.base.head_output
    assert (head.weight.grad.abs().sum(-1) > 0).all()
    assert (head.bias.grad.abs() > 0).all()
    model.zero_grad(set_to_none=True)
    model.eval()
    with pytest.raises(RuntimeError, match="SOURCE_AUXILIARY"):
        model.training_auxiliary(result, {})


def test_checkpoint_roundtrip_and_isolated_seed(model, inputs):
    raw, mask = inputs
    state = io.BytesIO()
    torch.save(model.state_dict(), state)
    state.seek(0)
    rng_before = torch.random.get_rng_state().clone()
    restored = cp.build(seed=2024).eval()
    assert torch.equal(rng_before, torch.random.get_rng_state())
    restored.load_state_dict(torch.load(state, weights_only=True))
    with torch.no_grad():
        expected = model(raw, mask)
        actual = restored(raw, mask, query_records=model.query_records)
    assert torch.equal(expected["anchor"], actual["anchor"])
    assert torch.equal(expected["queries"], actual["queries"])


def test_native_soh_output_has_no_label_affine(model, inputs):
    raw, mask = inputs
    handle = model.base.head_output.register_forward_hook(
        lambda module, args, output: torch.full_like(output, 0.9))
    try:
        with torch.no_grad():
            result = model(raw, mask)
    finally:
        handle.remove()
    for value in result.values():
        assert value.dtype == torch.float32
        assert torch.equal(value, torch.full_like(value, 0.9))
