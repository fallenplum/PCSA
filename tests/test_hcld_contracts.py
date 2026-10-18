"""Engineering tests for a new implementation; not supplied-package tests."""
from __future__ import annotations
import inspect
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.hcld import HCLD, query_grid
from src.models.hcld.patch import extract_patches, VIQPatchEncoder
from src.models.hcld.regions import ContentRegionReader, FixedRegionReader, safe_attention
from src.models.hcld.temporal import LocalTemporalEncoder, evolution_difference

torch.set_num_threads(4)


def sample(batch=1, seed=101):
    generator = torch.Generator().manual_seed(seed)
    S = torch.randn(batch, 100, generator=generator)
    anchor = torch.randn(batch, generator=generator)
    raw = torch.randn(batch, 100, 2, 3, 150, generator=generator)
    valid = torch.ones_like(raw, dtype=torch.bool)
    return S, anchor, raw, valid


@pytest.mark.parametrize("variant", HCLD.VARIANTS)
def test_variants_return_tensor_and_branch_contract(variant):
    model = HCLD(variant, dropout=0).eval()
    S, anchor, raw, valid = sample()
    result = model.forward_branches(S, anchor, raw, valid)
    assert model(S, anchor, raw, valid).shape == (1, 128)
    torch.testing.assert_close(result["joint"], model(S, anchor, raw, valid), rtol=0, atol=0)
    assert set(result) == {"joint", "soh", "raw", "diagnostics"}
    assert torch.isfinite(result["joint"]).all()
    assert (result["soh"] is None) == (variant == "B_R")
    assert (result["raw"] is None) == (variant == "B_S")


def test_forward_signature_excludes_future_identity_metadata():
    allowed = {"self", "S", "z100", "RAW", "observed"}
    assert set(inspect.signature(HCLD.forward).parameters) == allowed
    assert set(inspect.signature(HCLD.forward_branches).parameters) == allowed
    with pytest.raises(TypeError):
        HCLD("B_S")(*sample()[:2], future_mask=torch.ones(128))


def test_soh_is_exact_historical_function_structure():
    model = HCLD("B_S", dropout=0)
    assert sum(p.numel() for p in model.parameters()) == 29440
    assert set(dict(model.named_children())) == {"soh_branch"}
    S, anchor, _, _ = sample()
    with torch.no_grad():
        model.soh_branch.head.weight.zero_()
        model.soh_branch.head.bias.zero_()
    torch.testing.assert_close(model(S, anchor), anchor[:, None].expand(-1, 128), rtol=0, atol=0)


def test_float_query_coordinates_and_horizon_units():
    grid = query_grid()
    assert grid.dtype == torch.float32 and grid.shape == (128,)
    assert grid[0] == 100 and grid[-1] == 4999
    assert not torch.equal(grid, grid.round())
    time = HCLD("H_ALIGN").fusion.horizon_features
    torch.testing.assert_close(time[:, 0], (grid - 99) / 5000, rtol=0, atol=0)
    assert time[0, 0] > 0 and time[-1, 0] == .98


def test_patch_length_stride_phase_and_channel_order():
    _, _, raw, valid = sample()
    raw.zero_()
    for phase in range(2):
        for channel in range(3):
            raw[:, :, phase, channel] = phase * 10000 + channel * 1000 + torch.arange(150)
    values, coverage, visible = extract_patches(raw, valid)
    assert values.shape == (1, 100, 2, 15, 30)
    for phase in range(2):
        for patch in (0, 14):
            expected = torch.cat([phase * 10000 + channel * 1000 + torch.arange(patch * 10, patch * 10 + 10)
                                  for channel in range(3)])
            torch.testing.assert_close(values[0, 0, phase, patch], expected.float())
    assert (coverage == 1).all() and visible.all()


def test_patch_coverage_is_observed_scalar_fraction():
    _, _, raw, valid = sample()
    valid[:, :, 0, 0, :10] = False
    raw[~valid] = float("nan")
    values, coverage, _ = extract_patches(raw, valid)
    torch.testing.assert_close(coverage[:, :, 0, 0], torch.full((1, 100), 2 / 3))
    assert (values[:, :, 0, 0, :10] == 0).all()


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_invalid_nonfinite_raw_is_removed_before_arithmetic(invalid):
    S, anchor, raw, valid = sample()
    valid[:, :20, 0] = False
    altered = raw.clone()
    altered[~valid] = invalid
    clean = torch.where(valid, raw, torch.zeros_like(raw))
    model = HCLD("H_FULL", dropout=0).eval()
    torch.testing.assert_close(model(S, anchor, altered, valid), model(S, anchor, clean, valid), rtol=0, atol=0)


def test_valid_nonfinite_raw_fails_closed():
    S, anchor, raw, valid = sample()
    raw[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        HCLD("H_ALIGN")(S, anchor, raw, valid)


def test_input_shapes_masks_and_finite_soh_fail_closed():
    S, anchor, raw, valid = sample()
    model = HCLD("H_ALIGN")
    with pytest.raises(ValueError):
        model(S, anchor, raw, valid.float())
    with pytest.raises(ValueError):
        model(S, anchor, raw[..., :149], valid[..., :149])
    with pytest.raises(ValueError):
        model(S[:, :-1], anchor, raw, valid)
    S[0, 0] = float("nan")
    with pytest.raises(ValueError):
        model(S, anchor, raw, valid)


@pytest.mark.parametrize("variant", ["B_CAT", "H_FIXED", "H_ALIGN", "H_FULL"])
def test_all_raw_missing_is_bitwise_soh_fallback(variant):
    S, anchor, raw, valid = sample(batch=2)
    valid[0] = False
    raw[0] = float("nan")
    model = HCLD(variant, dropout=0).eval()
    output = model.forward_branches(S, anchor, raw, valid)
    assert torch.equal(output["joint"][0], output["soh"][0])
    assert torch.isfinite(output["joint"]).all()
    assert (output["diagnostics"]["region_attention"][0] == 0).all()
    loss = output["joint"].square().mean() + .1 * output["raw"].square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_raw_plus_anchor_has_no_full_soh_history_shortcut():
    S, anchor, raw, valid = sample()
    model = HCLD("B_R", dropout=0).eval()
    assert not hasattr(model, "soh_branch")
    torch.testing.assert_close(model(S, anchor, raw, valid), model(S * 91 + 37, anchor, raw, valid), rtol=0, atol=0)
    prediction = model(S, anchor, raw, valid)
    torch.testing.assert_close(model(S, anchor + 1, raw, valid), prediction + 1, rtol=1e-6, atol=1e-6)


def test_empty_phase_has_zero_regions_and_no_cross_phase_reading():
    _, _, raw, valid = sample()
    encoder = VIQPatchEncoder()
    reader = ContentRegionReader()
    valid[:, :, 0] = False
    raw[:, :, 0] = float("nan")
    patches = encoder(raw, valid)
    regions = reader(patches.tokens, patches.coverage, patches.valid)
    assert not regions.valid[..., :8].any()
    assert regions.valid[..., 8:].all()
    assert (regions.tokens[..., :8, :] == 0).all()
    assert (regions.attention[:, :, 0] == 0).all()
    changed = raw.clone()
    changed[:, :, 1] += 5
    other = encoder(changed, valid)
    torch.testing.assert_close(patches.tokens[:, :, 0], other.tokens[:, :, 0], rtol=0, atol=0)


def test_attention_has_fifteen_keys_rows_sum_one_and_shared_queries():
    _, _, raw, valid = sample()
    encoder = VIQPatchEncoder()
    reader = ContentRegionReader()
    patches = encoder(raw, valid)
    result = reader(patches.tokens, patches.coverage, patches.valid)
    assert reader.region_queries.shape == (2, 8, 64)
    assert result.attention.shape == (1, 100, 2, 4, 8, 15)
    torch.testing.assert_close(result.attention.sum(-1), torch.ones(1, 100, 2, 4, 8), atol=4e-7, rtol=0)
    result.tokens.square().mean().backward()
    assert reader.region_queries.grad is not None and reader.region_queries.grad.norm() > 0
    # Repeated records reuse the same parameters (allow FP32 GEMM rounding).
    repeat = patches.tokens[:, :1].expand(-1, 100, -1, -1, -1).clone()
    repeated = reader(repeat, patches.coverage, patches.valid)
    torch.testing.assert_close(repeated.tokens[:, 0], repeated.tokens[:, 99], rtol=1e-6, atol=1e-7)


def test_zero_values_cannot_be_replaced_by_query_residual():
    reader = ContentRegionReader()
    tokens = torch.zeros(1, 100, 2, 15, 64)
    valid = torch.ones(1, 100, 2, 15, dtype=torch.bool)
    result = reader(tokens, valid.float(), valid)
    assert (result.tokens == 0).all()
    assert not any("bias" in name for name, _ in reader.named_parameters())


def test_safe_attention_never_softmaxes_an_empty_minus_inf_row():
    logits = torch.randn(2, 4, 8, 15, requires_grad=True)
    mask = torch.ones(2, 1, 1, 15, dtype=torch.bool)
    mask[0] = False
    weights = safe_attention(logits, mask)
    assert torch.isfinite(weights).all() and (weights[0] == 0).all()
    weights.square().sum().backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad[0] == 0).all()


def test_quality_changes_actual_multikey_reading_and_receives_gradient():
    torch.manual_seed(13)
    reader = ContentRegionReader(quality=True)
    tokens = torch.randn(1, 100, 2, 15, 64)
    valid = torch.ones(1, 100, 2, 15, dtype=torch.bool)
    coverage = torch.linspace(.1, 1., 15)[None, None, None].expand(1, 100, 2, 15)
    output = reader(tokens, coverage, valid)
    uniform = reader(tokens, torch.ones_like(coverage), valid)
    assert not torch.allclose(output.attention, uniform.attention)
    torch.testing.assert_close(reader.beta, torch.tensor(1.))
    output.tokens.square().sum().backward()
    assert reader.b_raw.grad.abs() > 0


def test_fixed_region_active_capacity_is_matched_and_used():
    content = ContentRegionReader()
    fixed = FixedRegionReader()
    assert sum(p.numel() for p in content.parameters()) == 17408
    assert sum(p.numel() for p in fixed.parameters()) == 17414
    tokens = torch.randn(1, 100, 2, 15, 64)
    valid = torch.ones(1, 100, 2, 15, dtype=torch.bool)
    output = fixed(tokens, valid.float(), valid)
    output.tokens.square().mean().backward()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in fixed.parameters())
    torch.testing.assert_close(output.attention.sum(-1), torch.ones(1, 100, 2, 4, 8), rtol=0, atol=2e-7)


def test_difference_of_constant_representation_is_exactly_zero():
    Z = torch.randn(1, 1, 16, 64).expand(-1, 100, -1, -1)
    valid = torch.ones(1, 100, 16, dtype=torch.bool)
    _, delta, dv = evolution_difference(Z, valid)
    assert (delta == 0).all()
    assert not dv[:, 0].any() and dv[:, 1:].all()


def test_difference_cannot_bridge_missing_record():
    Z = torch.randn(1, 100, 16, 64)
    valid = torch.ones(1, 100, 16, dtype=torch.bool)
    valid[:, 40] = False
    Z[:, 40] = float("nan")
    _, delta, dv = evolution_difference(Z, valid)
    assert not dv[:, 40:42].any()
    assert (delta[:, 40:42] == 0).all()
    assert torch.isfinite(delta).all()


def test_temporal_shared_encoder_and_masked_last_valid_pooling():
    encoder = LocalTemporalEncoder(dropout=0).eval()
    assert len(encoder.encoder.layers) == 2
    assert encoder.encoder.layers[0].norm_first
    Z = torch.randn(1, 100, 1, 64).expand(-1, -1, 16, -1).clone()
    valid = torch.zeros(1, 100, 16, dtype=torch.bool)
    valid[:, :30] = True
    out = encoder(Z, valid, valid.float())
    torch.testing.assert_close(out.tokens[:, 0], out.tokens[:, 15], rtol=1e-6, atol=2e-7)
    changed = Z.clone()
    changed[:, 30:] = float("nan")
    torch.testing.assert_close(out.tokens, encoder(changed, valid, valid.float()).tokens, rtol=0, atol=0)
    assert out.valid.all()


def test_health_time_quality_and_every_functional_group_receive_joint_gradient():
    torch.manual_seed(92)
    S, anchor, raw, valid = sample()
    valid[:, :50, 0, :, :75] = False
    valid[:, :25, 1, :, :35] = False
    model = HCLD("H_FULL", dropout=0)
    output = model.forward_branches(S, anchor, raw, valid)
    output["joint"].square().mean().backward()
    for name in ("soh_branch", "patch_encoder", "region_reader", "temporal_encoder", "fusion"):
        module = getattr(model, name)
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and sum(g.abs().sum() for g in gradients) > 0, name
        assert all(torch.isfinite(g).all() for g in gradients), name
    assert model.region_reader.region_queries.grad.norm() > 0
    query_grad = model.fusion.query_mlp[0].weight.grad
    assert query_grad[:, :128].norm() > 0 and query_grad[:, 128:].norm() > 0
    assert model.region_reader.b_raw.grad.abs() > 0
    assert model.fusion.b_raw.grad.abs() > 0
    # Auxiliary RAW head receives its own actual-future loss in training.
    assert model.raw_head.head[-1].weight.grad is None
    model.zero_grad(set_to_none=True)
    out = model.forward_branches(S, anchor, raw, valid)
    (out["joint"].square().mean() + .1 * out["soh"].square().mean() + .1 * out["raw"].square().mean()).backward()
    assert model.raw_head.head[-1].weight.grad.norm() > 0


def test_fusion_initialization_is_small_nonzero_without_global_zero_gamma():
    model = HCLD("H_ALIGN", dropout=0)
    last = model.fusion.correction_mlp[-1]
    assert last.weight.std() > 0 and last.weight.std() < .003
    assert (last.bias == 0).all()
    assert not any("gamma" in name for name, _ in model.named_parameters())


def test_diagnostics_are_computed_from_actual_attention_not_constants():
    S, anchor, raw, valid = sample()
    model = HCLD("H_FULL", dropout=0).eval()
    diag = model.forward_branches(S, anchor, raw, valid)["diagnostics"]
    a = diag["region_attention"]
    expected = -(a * a.clamp_min(1e-12).log()).sum(-1).mean()
    torch.testing.assert_close(diag["region_attention_entropy"], expected)
    assert diag["region_correlation"].isfinite()
    assert len(diag["region_attention"].shape) == 6
