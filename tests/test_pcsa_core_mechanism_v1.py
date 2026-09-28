from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter
from src.models.moirai_battery_adapter.model import DegradationConditionedBlock


def make_block(scope: str) -> DegradationConditionedBlock:
    block = DegradationConditionedBlock(
        hidden_dim=16,
        state_dim=23,
        n_heads=4,
        dropout=0.0,
        state_modulation_scope=scope,
    ).eval()
    with torch.no_grad():
        block.condition[-1].weight.normal_(0.0, 0.1)
        block.condition[-1].bias.normal_(0.0, 0.1)
    return block


def make_adapter(**kwargs) -> MoiraiBatteryAdapter:
    return MoiraiBatteryAdapter(
        moirai_dim=32,
        physical_dim=3,
        hidden_dim=16,
        horizon=32,
        anchor_count=8,
        pyramid_bins=(1, 2),
        temporal_layers=1,
        n_heads=4,
        dropout=0.0,
        adapter_variant="stage_conditioned_pattern",
        trajectory_decoder="dual_coordinate",
        **kwargs,
    ).eval()


def inputs(cycles: int = 100):
    torch.manual_seed(7)
    moirai = torch.randn(2, cycles, 32)
    physical = torch.randn(2, cycles, 3)
    baseline = torch.tensor([0.9, 0.85])
    return moirai, physical, baseline


def test_none_scope_is_state_invariant_and_has_no_condition_gradient():
    block = make_block("none")
    tokens = torch.randn(2, 10, 16, requires_grad=True)
    state = torch.randn(2, 10, 23)
    mask = torch.ones(2, 10, dtype=torch.bool)
    first = block(tokens, state, mask)
    second = block(tokens, torch.zeros_like(state), mask)
    assert torch.allclose(first, second, atol=1e-6)
    first.sum().backward()
    assert block.condition[-1].weight.grad is None


def test_attention_and_ffn_scopes_use_only_their_selected_modulation_rows():
    tokens = torch.randn(2, 10, 16, requires_grad=True)
    state = torch.randn(2, 10, 23)
    mask = torch.ones(2, 10, dtype=torch.bool)
    for scope, inactive_rows in (("attention", slice(32, None)), ("ffn", slice(None, 32))):
        block = make_block(scope)
        block(tokens, state, mask).sum().backward()
        grad = block.condition[-1].weight.grad
        assert grad is not None
        assert torch.count_nonzero(grad[inactive_rows]) == 0


def test_pattern_off_bypasses_both_conditioning_and_fusion_pattern_token():
    model = make_adapter(pattern_mode="off", state_modulation_scope="both", use_state_summary=True)
    assert model.pattern_mode == "off"
    assert model.pattern_summary_projection is not None
    assert not any(p.requires_grad for p in model.pattern_summary_projection.parameters())
    moirai, physical, baseline = inputs()
    output = model(moirai, physical, torch.ones(2, 100, dtype=torch.bool), trajectory_baseline=baseline)
    assert output.shape == (2, 32)
    assert model.last_pattern_summary is None


def test_state_summary_off_keeps_slot_but_has_no_gradient():
    model = make_adapter(pattern_mode="off", state_modulation_scope="none", use_state_summary=False)
    assert model.state_summary_slot
    assert not model.use_state_summary
    assert model.state_summary_projection is not None
    assert not any(p.requires_grad for p in model.state_summary_projection.parameters())
    moirai, physical, baseline = inputs()
    output = model(moirai, physical, torch.ones(2, 100, dtype=torch.bool), trajectory_baseline=baseline)
    output.square().mean().backward()
    assert all(p.grad is None for p in model.state_summary_projection.parameters())


def test_causal_visibility_is_preserved_for_k10_25_50_100():
    model = make_adapter(pattern_mode="off", state_modulation_scope="both", use_state_summary=True)
    model.eval()
    moirai, physical, baseline = inputs()
    for k in (10, 25, 50, 100):
        mask = torch.arange(100).expand(2, -1) < k
        altered_moirai = moirai.clone()
        altered_physical = physical.clone()
        if k < 100:
            altered_moirai[:, k:] += 100.0
            altered_physical[:, k:] += 100.0
        first = model(moirai, physical, mask, trajectory_baseline=baseline)
        second = model(altered_moirai, altered_physical, mask, trajectory_baseline=baseline)
        assert torch.allclose(first, second, atol=1e-5), k


def test_pattern_off_uses_clean_11d_conditioner_and_matched_state_budget():
    off = make_adapter(pattern_mode="off", state_modulation_scope="both")
    true = make_adapter(pattern_mode="off", state_modulation_scope="both", state_mode="true")
    mean = make_adapter(pattern_mode="off", state_modulation_scope="both", state_mode="mean")
    assert off.conditioned_layers[0].condition[0].normalized_shape == (11,)
    assert sum(p.numel() for p in true.parameters()) == sum(p.numel() for p in mean.parameters())


def test_primary_no_summary_can_remove_fusion_slot():
    model = make_adapter(
        pattern_mode="off",
        state_modulation_scope="both",
        use_state_summary=True,
        state_summary_mode="off",
        state_summary_slot=False,
    )
    assert not model.state_summary_slot
    assert model.state_summary_projection is None
    moirai, physical, baseline = inputs()
    output = model(
        moirai,
        physical,
        torch.ones(2, 100, dtype=torch.bool),
        trajectory_baseline=baseline,
    )
    assert output.shape == (2, 32)


def test_no_explicit_ods_reference_is_state_invariant_but_keeps_anchor():
    model = make_adapter(
        pattern_mode="off",
        state_modulation_scope="none",
        state_mode="off",
        state_summary_mode="off",
        state_summary_slot=False,
        use_state_summary=False,
    )
    assert model.pattern_mode == "off"
    assert model.state_modulation_scope == "none"
    assert model.state_mode == "off"
    assert model.state_summary_mode == "off"
    assert model.state_summary_slot is False
    assert model.state_summary_projection is None
    assert len(model.conditioned_layers) == 1
    assert all(
        not parameter.requires_grad
        for parameter in model.conditioned_layers[0].condition.parameters()
    )
    moirai, physical, baseline = inputs()
    mask = torch.ones(2, 100, dtype=torch.bool)
    state = torch.randn(2, 100, 11)
    altered_state = state + torch.randn_like(state) * 10.0
    first = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline,
        state_override=state,
    )
    second = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline,
        state_override=altered_state,
    )
    assert torch.equal(first, second)
    assert model.last_pattern_summary is None
    loss = first.square().mean()
    loss.backward()
    assert all(
        parameter.grad is None
        for parameter in model.conditioned_layers[0].condition.parameters()
    )
    shifted_baseline = baseline + 0.1
    anchored = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=shifted_baseline,
        state_override=state,
    )
    assert not torch.equal(first.detach(), anchored.detach())


def test_mean_summary_is_independent_of_modulation_state_mode():
    """NoMod_M-Sum must retain a train-mean summary when modulation is off."""
    model = make_adapter(
        pattern_mode="off",
        state_modulation_scope="none",
        state_mode="off",
        state_summary_mode="mean",
        use_state_summary=True,
    )
    moirai, physical, baseline = inputs()
    mask = torch.ones(2, 100, dtype=torch.bool)
    profile = torch.zeros(100, 100, 11)
    profile[..., 0] = 1.0
    model.set_state_profile(profile)
    with_profile = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline,
    )
    model.set_state_profile(torch.zeros_like(profile))
    without_profile = model(
        moirai,
        physical,
        mask,
        trajectory_baseline=baseline,
    )
    assert not torch.allclose(with_profile, without_profile, atol=1e-6)


def test_matched_latent_delta_controls_keep_width_and_parameter_count():
    models = [
        make_adapter(first_delta_mode=first, previous_delta_mode=previous)
        for first, previous in (
            ("true", "true"),
            ("true", "train_mean"),
            ("train_mean", "true"),
            ("train_mean", "train_mean"),
        )
    ]
    assert all(
        model.delta_projection[0].normalized_shape == (48,)
        for model in models
    )
    assert len({sum(parameter.numel() for parameter in model.parameters()) for model in models}) == 1
    profile = torch.zeros(100, 100, 16)
    profile[..., 0] = 0.25
    for model in models[1:]:
        model.set_latent_delta_profiles(profile, profile)
    moirai, physical, baseline = inputs()
    mask = torch.ones(2, 100, dtype=torch.bool)
    outputs = [
        model(moirai, physical, mask, trajectory_baseline=baseline)
        for model in models
    ]
    assert all(output.shape == (2, 32) for output in outputs)
    assert not torch.allclose(outputs[0], outputs[-1], atol=1e-7)
