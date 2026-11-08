"""Synthetic-only acceptance for the isolated official transformer extension."""
import ast
import hashlib
import io
import re
import shutil
from pathlib import Path

import pytest
import torch

from scripts.viq10lodo_extension import patch_itransformer as official


@pytest.fixture(scope="module", params=("PatchTST", "iTransformer"))
def model(request):
    torch.set_num_threads(2)
    return official.build(request.param, seed=3407).eval()


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(2024)
    raw = torch.randn(1, 100, 2, 150, 3, generator=generator)
    mask = torch.ones(raw.shape[:-1], dtype=torch.bool)
    mask[:, 12] = False
    mask[:, 22, 0, :30] = False
    return raw, mask


def test_official_identity_and_unchanged_class_ast():
    manifest = official.verify_official_sources()
    for relative, row in manifest["files"].items():
        data = (official.DEFAULT_SOURCE_ROOT / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        if "classes" in row:
            classes = {node.name: node for node in ast.parse(data.decode("utf-8-sig")).body
                       if isinstance(node, ast.ClassDef)}
            for name, digest in row["classes"].items():
                assert hashlib.sha256(ast.dump(classes[name], include_attributes=False).encode()).hexdigest() == digest


@pytest.mark.parametrize("name", ("PatchTST", "iTransformer"))
def test_configuration_matches_complete_official_shell(name):
    source = (official.DEFAULT_SOURCE_ROOT / "train_eval_scripts" / (name + ".sh")).read_text()
    assignments = dict(re.findall(r"^(\w+)=([^\s#]+)", source, flags=re.MULTILINE))
    config = official.official_config(name)
    for key in ("d_model", "d_ff", "e_layers", "d_layers", "n_heads", "dropout",
                "learning_rate", "train_epochs", "patience", "early_cycle_threshold",
                "charge_discharge_length", "seq_len", "accumulation_steps"):
        assert config[key] == float(assignments[key])
    assert config["global_batch_size"] == int(assignments["batch_size"]) * int(assignments["num_process"])
    assert config["activation"] == "relu"
    assert config["optimizer"] == "Adam"
    assert config["weight_decay"] == 0.0
    assert config["scheduler"] == assignments["lradj"] == "constant"
    assert config["least_epochs"] == 5
    assert config["auxiliary_prefixes"] == []
    if name == "PatchTST":
        assert config["patch_len"] == int(assignments["patch_len"]) == 150
        assert config["stride"] == int(assignments["stride"]) == 150


def test_masked_curve_channel_and_storage_order(inputs):
    raw, mask = inputs
    curves, records = official.curves_and_record_mask(raw, mask)
    assert curves.shape == (1, 100, 3, 300)
    assert torch.equal(curves[0, 0, :, :150], raw[0, 0, 0].T)
    assert torch.equal(curves[0, 0, :, 150:], raw[0, 0, 1].T)
    assert torch.equal(curves[0, 12], torch.zeros(3, 300))
    assert torch.equal(curves[0, 22, :, :30], torch.zeros(3, 30))
    assert not records[0, 12]


def test_original_encoder_and_minimal_projection_replacement(model):
    config = model.config
    assert len(model.base.encoder.attn_layers) == config["e_layers"]
    assert model.base.projection.out_features == 129
    if model.model_name == "PatchTST":
        assert model.base.patch_embedding.patch_len == 150
        assert model.base.projection.in_features == 201 * 64 * 3
    else:
        assert model.base.enc_embedding.value_embedding.in_features == 100 * 300
        assert model.base.projection.in_features == 128 * 3
    assert torch.equal(model.query_records, torch.linspace(101, 5000, 128).round().long())


def test_shape_native_readout_mask_sanitization_and_empty_prefix(model, inputs):
    raw, mask = inputs
    missing_nan = raw.clone()
    missing_nan[~mask] = torch.nan
    clean = torch.where(mask[..., None], raw, 0.0)
    readouts = []
    handle = model.base.projection.register_forward_hook(lambda module, args, result: readouts.append(result))
    with torch.no_grad():
        expected = model(clean, mask)
        actual = model(missing_nan, mask)
        absent = model(torch.full_like(raw, torch.nan), torch.zeros_like(mask))
    handle.remove()
    assert actual["anchor"].shape == (1,)
    assert actual["queries"].shape == (1, 128)
    assert torch.equal(actual["anchor"], readouts[1][:, 0])
    assert torch.equal(actual["queries"], readouts[1][:, 1:])
    for key in actual:
        assert actual[key].dtype == torch.float32
        assert torch.equal(actual[key], expected[key])
        assert torch.isfinite(actual[key]).all()
        assert torch.isfinite(absent[key]).all()


def test_prefix_only_contract(model, inputs):
    raw, mask = inputs
    with pytest.raises(ValueError, match="K100"):
        model(raw, mask, cutoff=50)
    with pytest.raises(ValueError, match="FIXED_QUERY"):
        model(raw, mask, query_records=model.query_records + 1)
    for field in ("soh", "metadata", "future_length"):
        with pytest.raises(TypeError):
            model(raw, mask, **{field: torch.ones(1)})
    with pytest.raises(ValueError, match="FP32"):
        model(raw.double(), mask)
    with pytest.raises(ValueError, match="BOOLEAN"):
        model(raw, mask.float())
    bad = raw.clone()
    bad[0, 0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="FINITE_SUPPORTED"):
        model(bad, mask)
    with pytest.raises(RuntimeError, match="FORBIDDEN_IN_EVAL"):
        model.training_auxiliary({}, {})


def test_every_supervised_row_and_backbone_receive_finite_gradients(model, inputs):
    raw, mask = inputs
    model.train()
    model.zero_grad(set_to_none=True)
    output = model(raw, mask)
    labels = torch.full((1, 100), 0.95, requires_grad=True)
    assert model.training_auxiliary(output, {"history_soh": labels}) == {}
    loss = (output["queries"] - 0.9).square().mean() + (output["anchor"] - 0.95).square().mean()
    loss.backward()
    assert labels.grad is None
    assert (model.base.projection.weight.grad.abs().sum(-1) > 0).all()
    assert (model.base.projection.bias.grad.abs() > 0).all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    model.zero_grad(set_to_none=True)
    model.eval()


def test_state_roundtrip_and_isolated_initialization(model, inputs):
    raw, mask = inputs
    archive = io.BytesIO()
    torch.save(model.state_dict(), archive)
    archive.seek(0)
    state_before = torch.random.get_rng_state().clone()
    restored = official.build(model.model_name, seed=2024).eval()
    assert torch.equal(state_before, torch.random.get_rng_state())
    restored.load_state_dict(torch.load(archive, weights_only=True), strict=True)
    with torch.no_grad():
        before = model(raw, mask)
        after = restored(raw, mask, query_records=model.query_records)
    for key in before:
        assert torch.equal(before[key], after[key])


def test_changed_official_bytes_fail_closed(tmp_path):
    source = tmp_path / "sources"
    shutil.copytree(official.DEFAULT_SOURCE_ROOT, source)
    altered = source / "models" / "PatchTST.py"
    altered.write_bytes(altered.read_bytes() + b"\n# altered\n")
    with pytest.raises(RuntimeError, match="SOURCE_HASH_MISMATCH"):
        official.build("PatchTST", seed=3407, source_root=source)
