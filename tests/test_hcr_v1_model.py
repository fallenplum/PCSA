"""Synthetic functional checks only; no optimizer or private data access."""
from dataclasses import replace
from copy import deepcopy
import inspect

import pytest
import torch

from src.models.hcr_v1 import HCRBlock, HCRConfig, HCRModel, query_features


def tiny_config(**changes):
    return replace(HCRConfig(horizon=120, history_length=100, curve_length=4,
        d_model=8, d_ff=16, n_heads=2, intra_layers=1, history_layers=1,
        dropout=0.0), **changes)


def synthetic_batch():
    torch.manual_seed(901)
    X = torch.randn(4, 100, 3, 4)
    S = torch.linspace(1.0, 0.9, 100)[None, :, None].expand(4, -1, -1).clone()
    K = torch.tensor([1, 10, 50, 100])
    M = torch.arange(100)[None, :] < K[:, None]
    return X, S, M, K


def test_mixed_prefix_anchor_and_all_layer_boundaries():
    X, S, M, K = synthetic_batch()
    model = HCRModel(tiny_config(), "dynamic").eval()
    with torch.no_grad():
        output = model(X, S, M, K)
    expected = S[torch.arange(4), K - 1, 0]
    torch.testing.assert_close(output["anchor"], expected, rtol=0, atol=0)
    assert output["prediction"].shape == (4, 120)
    assert len(output["intermediates"]) == 3
    for q in output["intermediates"]:
        assert q.dtype == torch.float32
        torch.testing.assert_close(q[torch.arange(4), K - 1], expected, rtol=0, atol=0)
        assert torch.isfinite(q).all()


def test_unobserved_nan_and_soh100_are_ignored_before_encoding():
    X, S, M, K = synthetic_batch()
    model = HCRModel(tiny_config(), "dynamic").eval()
    changed_X = X.clone()
    changed_S = S.clone()
    changed_X[~M] = float("nan")
    changed_S[~M] = float("nan")
    with torch.no_grad():
        original = model(X, S, M, K)["prediction"]
        perturbed = model(changed_X, changed_S, M, K)["prediction"]
    torch.testing.assert_close(original, perturbed, rtol=0, atol=0)
    # Even an incorrectly permissive M cannot expose positions >=K.
    with torch.no_grad():
        permissive = model(changed_X, changed_S, torch.ones_like(M), K)["prediction"]
    torch.testing.assert_close(original, permissive, rtol=0, atol=0)


def test_last_valid_observation_is_anchor_and_all_missing_rejected():
    X, S, M, K = synthetic_batch()
    M[1, 9] = False
    model = HCRModel(tiny_config()).eval()
    with torch.no_grad():
        out = model(X, S, M, K)
    assert out["anchor"][1] == S[1, 8, 0]
    M[0] = False
    with pytest.raises(ValueError, match="anchor"):
        model(X, S, M, K)


def test_modes_have_identical_initial_state_and_one_layer_equivalence():
    config = tiny_config(depth=1)
    torch.manual_seed(71)
    static = HCRModel(config, "static").eval()
    torch.manual_seed(71)
    dynamic = HCRModel(config, "dynamic").eval()
    assert list(static.state_dict()) == list(dynamic.state_dict())
    assert sum(p.numel() for p in static.parameters()) == sum(p.numel() for p in dynamic.parameters())
    for name, value in static.state_dict().items():
        torch.testing.assert_close(value, dynamic.state_dict()[name], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(static(*synthetic_batch())["prediction"],
                                   dynamic(*synthetic_batch())["prediction"], rtol=0, atol=0)


def test_q_counterfactual_affects_dynamic_hidden_only():
    config = tiny_config()
    torch.manual_seed(42)
    static = HCRBlock(config, "static").eval()
    dynamic = HCRBlock(config, "dynamic").eval()
    dynamic.load_state_dict(static.state_dict())
    hidden = torch.randn(2, 7, 8)
    anchor = torch.tensor([0.97, 0.91]).view(2, 1, 1)
    q = anchor.expand(-1, 7, -1).clone()
    context = torch.randn(2, 8)
    with torch.no_grad():
        original_s = static.update_hidden(hidden, q, anchor, context)
        changed_s = static.update_hidden(hidden, q - 0.2, anchor, context)
        original_d = dynamic.update_hidden(hidden, q, anchor, context)
        changed_d = dynamic.update_hidden(hidden, q - 0.2, anchor, context)
    torch.testing.assert_close(original_s, changed_s, rtol=0, atol=0)
    assert not torch.allclose(original_d, changed_d)


def test_eval_chunk_and_checkpoint_flag_preserve_grid():
    model = HCRModel(tiny_config(), "dynamic").eval()
    batch = synthetic_batch()
    with torch.no_grad():
        full = model(*batch)
        chunked = model(*batch, query_chunk_size=17, use_checkpoint=True)
    for left, right in zip(full["intermediates"], chunked["intermediates"]):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=2e-7)


def test_forbidden_future_arguments_are_not_forward_inputs():
    names = set(inspect.signature(HCRModel.forward).parameters)
    assert names == {"self", "X", "S", "M", "K", "query_chunk_size", "use_checkpoint"}
    model = HCRModel(tiny_config())
    with pytest.raises(TypeError):
        model(*synthetic_batch(), trajectory_mask=torch.ones(4, 120))


def test_fixed_query_coordinates_and_native_roundtrip():
    features = query_features(torch.tensor([0, 9, 10, 119]), torch.tensor([10]))
    assert features.shape == (1, 4, 12)
    assert features.dtype == torch.float32
    assert features[0, 1, 1] == 0
    torch.testing.assert_close(features[0, 2, 1], torch.tensor(1.0 / 5000.0))
    assert features[0, 3, 3] == 0.1
    native = torch.tensor([0.1, 0.8, 0.9999, 1.2])
    torch.testing.assert_close(0.8 + 0.2 * ((native - 0.8) / 0.2), native, rtol=0, atol=1e-6)


def test_amp_q_fp32_small_updates_and_zero_heads():
    model = HCRModel(tiny_config(), "dynamic").eval()
    for block in model.blocks:
        with torch.no_grad():
            block.update_head.weight.zero_()
            block.update_head.bias.fill_(0.0015)  # .2/3*.0015 = 1e-4 per layer.
    batch = synthetic_batch()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = model(*batch, query_chunk_size=31)
    assert output["prediction"].dtype == torch.float32
    torch.testing.assert_close(output["prediction"][:, 110] - output["anchor"],
                               torch.full((4,), 3e-4), rtol=0, atol=2e-7)
    for block in model.blocks:
        with torch.no_grad():
            block.update_head.bias.zero_()
    with torch.no_grad():
        output = model(*batch)
    for q in output["intermediates"]:
        torch.testing.assert_close(q, output["anchor"][:, None].expand_as(q), rtol=0, atol=0)


def test_nonzero_gradient_paths_without_optimizer_steps():
    model = HCRModel(tiny_config(), "dynamic").train()
    output = model(*synthetic_batch(), query_chunk_size=41, use_checkpoint=True)
    output["prediction"][:, 100:].square().mean().backward()
    for parameter in (model.intra_embed.weight, model.soh_fusion.weight,
                      model.encoder.attn_layers[0].attention.query_projection.weight,
                      model.blocks[0].state_projection.weight,
                      model.blocks[1].state_projection.weight,
                      model.blocks[-1].update_head.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_training_checkpoint_preserves_dropout_outputs_gradients_and_rng():
    ordinary = HCRModel(tiny_config(dropout=.2), "dynamic").train()
    checkpointed = deepcopy(ordinary)
    batch = synthetic_batch()
    torch.manual_seed(121)
    output = ordinary(*batch, query_chunk_size=31, use_checkpoint=False)
    output["prediction"][:, 100:].square().mean().backward()
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(121)
    repeated = checkpointed(*batch, query_chunk_size=31, use_checkpoint=True)
    repeated["prediction"][:, 100:].square().mean().backward()
    torch.testing.assert_close(output["prediction"], repeated["prediction"], rtol=0, atol=0)
    for first, second in zip(ordinary.parameters(), checkpointed.parameters()):
        assert (first.grad is None) == (second.grad is None)
        if first.grad is not None:
            torch.testing.assert_close(first.grad, second.grad, rtol=1e-6, atol=1e-7)
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_bridge_reuses_active_flatten_head_and_has_no_dormant_modules():
    model = HCRModel(tiny_config(), bridge=True).eval()
    assert model.output_projection.in_features == 800
    assert model.output_projection.out_features == 120
    assert not hasattr(model, "soh_output_projection")
    assert not hasattr(model, "soh_embed")
    assert not hasattr(model, "blocks")
    with torch.no_grad():
        output = model(*synthetic_batch())
        encoded, _, anchor, _ = model.encode_history(*synthetic_batch())
        expected = anchor[:, 0, :] + 0.2 * model.output_projection(encoded.flatten(1)).float()
    assert output["prediction"].shape == (4, 120)
    assert output["prediction"].dtype == torch.float32
    assert len(output["intermediates"]) == 1
    torch.testing.assert_close(output["prediction"], expected, rtol=0, atol=0)


def test_bridge_and_core_common_history_initial_values_match():
    torch.manual_seed(71)
    core = HCRModel(tiny_config(), "static")
    torch.manual_seed(71)
    bridge = HCRModel(tiny_config(), bridge=True)
    common = [name for name in core.state_dict() if name in bridge.state_dict()]
    assert any(name.startswith("encoder.") for name in common)
    assert "soh_fusion.weight" in common
    for name in common:
        torch.testing.assert_close(core.state_dict()[name], bridge.state_dict()[name], rtol=0, atol=0)


def test_observed_invalid_values_and_shapes_fail_closed():
    model = HCRModel(tiny_config())
    X, S, M, K = synthetic_batch()
    with pytest.raises(ValueError, match="bool"):
        model(X, S, M.float(), K)
    with pytest.raises(ValueError, match="range"):
        model(X, S, M, torch.tensor([0, 10, 50, 100]))
    with pytest.raises(ValueError, match="Nonfinite"):
        changed = X.clone()
        changed[0, 0, 0, 0] = float("nan")
        model(changed, S, M, K)
