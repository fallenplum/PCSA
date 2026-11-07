"""Finite synthetic acceptance, without real batteries or optimizer updates."""
import ast
import hashlib
import io
import json
from pathlib import Path

import pytest
import torch

from scripts.viq10lodo import cp_transformer as cp


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    return cp.build(seed=3407).eval()


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(3407)
    raw = torch.randn(1, 100, 2, 150, 3, generator=generator)
    mask = torch.ones(raw.shape[:-1], dtype=torch.bool)
    mask[:, 12] = False
    mask[:, 22, 0, :30] = False
    return raw, mask


def test_pinned_class_bodies_and_strong_config(model):
    manifest = cp.verify_vendored_core()
    core_path = Path(cp.__file__).with_name("_cp_official_core.py")
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    actual = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
              for node in tree.body if isinstance(node, ast.ClassDef)}
    expected = {name: value for row in manifest["files"] for name, value in row["classes"].items()}
    assert actual == expected
    assert len(model.base.inter_TransformerEncoder.attn_layers) == 12
    assert model.base.intra_embed.in_features == 900
    assert model.base.intra_embed.out_features == 256
    assert model.base.projection.in_features == 25600
    assert model.base.projection.out_features == 129
    assert model.config["n_heads"] == 4
    assert model.config["d_ff"] == 64
    assert model.config["e_layers"] == 1
    assert model.config["auxiliary_prefixes"] == []
    assert model.config["train_epochs"] == 100
    assert model.config["patience"] == 5
    assert model.config["global_batch_size"] == 256
    assert model.config["selected_table_per_process_batch_size"] == 128
    assert model.config["selected_table_processes"] == 2
    assert model.config["output_space"] == "native_soh"
    assert torch.equal(model.query_records, torch.linspace(101, 5000, 128).round().long())


def test_curve_interface_preserves_channels_phases_and_masks(inputs):
    raw, mask = inputs
    curves, records = cp._curves_and_record_mask(raw, mask)
    assert curves.shape == (1, 100, 3, 300)
    assert torch.equal(curves[0, 0, :, :150], raw[0, 0, 0].T)
    assert torch.equal(curves[0, 0, :, 150:], raw[0, 0, 1].T)
    assert torch.equal(curves[0, 12], torch.zeros_like(curves[0, 12]))
    assert torch.equal(curves[0, 22, :, :30], torch.zeros(3, 30))
    assert not records[0, 12]


def test_output_mask_sanitization_and_all_missing(model, inputs):
    raw, mask = inputs
    clean = torch.where(mask[..., None], raw, 0.0)
    invalid_nan = raw.clone()
    invalid_nan[~mask] = torch.nan
    with torch.no_grad():
        expected = model(clean, mask)
        actual = model(invalid_nan, mask)
        absent = model(torch.full_like(raw, torch.nan), torch.zeros_like(mask))
    assert actual["anchor"].shape == (1,)
    assert actual["queries"].shape == (1, 128)
    for key in actual:
        assert torch.equal(actual[key], expected[key])
        assert torch.isfinite(actual[key]).all()
        assert torch.isfinite(absent[key]).all()


def test_input_contract_rejects_nonprefix_information(model, inputs):
    raw, mask = inputs
    with pytest.raises(ValueError, match="K100"):
        model(raw, mask, cutoff=40)
    with pytest.raises(ValueError, match="FIXED_QUERY"):
        model(raw, mask, query_records=model.query_records + 1)
    with pytest.raises(TypeError):
        model(raw, mask, soh=torch.zeros(1, 100))
    invalid = raw.clone()
    invalid[0, 0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="FINITE_SUPPORTED"):
        model(invalid, mask)


def test_every_head_row_and_encoder_has_gradient(model, inputs):
    raw, mask = inputs
    model.train()
    model.zero_grad(set_to_none=True)
    result = model(raw, mask)
    unused_history = torch.full((1, 100), 0.95, requires_grad=True)
    unused_lifetime = torch.ones(1, requires_grad=True)
    assert model.training_auxiliary(result, {"history_soh": unused_history, "rul": unused_lifetime}) == {}
    loss = (result["queries"] - 0.9).square().mean() + (result["anchor"] - 0.95).square().mean()
    loss.backward()
    assert unused_history.grad is None
    assert unused_lifetime.grad is None
    head = model.base.projection
    assert torch.isfinite(head.weight.grad).all()
    assert (head.weight.grad.abs().sum(-1) > 0).all()
    assert (head.bias.grad.abs() > 0).all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    assert model.training_auxiliary(result, {}) == {}
    model.zero_grad(set_to_none=True)
    model.eval()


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


def test_fp32_native_soh_readout_without_encoded_affine(model, inputs):
    raw, mask = inputs
    handle = model.base.projection.register_forward_hook(
        lambda module, args, output: torch.full_like(output, 0.9))
    try:
        with torch.no_grad():
            result = model(raw, mask)
    finally:
        handle.remove()
    for value in result.values():
        assert value.dtype == torch.float32
        assert torch.equal(value, torch.full_like(value, 0.9))
