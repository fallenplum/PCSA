from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


def build_model(adapter_variant: str, decoder: str) -> MoiraiBatteryAdapter:
    return MoiraiBatteryAdapter(
        moirai_dim=32,
        physical_dim=3,
        hidden_dim=16,
        horizon=80,
        anchor_count=8,
        pyramid_bins=(1, 2),
        temporal_layers=1,
        n_heads=4,
        dropout=0.0,
        adapter_variant=adapter_variant,
        trajectory_decoder=decoder,
    )


def sample_inputs():
    torch.manual_seed(3)
    moirai = torch.randn(2, 10, 32)
    physical = torch.randn(2, 10, 3)
    mask = torch.tensor(
        [[True] * 10, [True] * 7 + [False] * 3], dtype=torch.bool
    )
    baseline = torch.tensor([0.9, 0.85])
    return moirai, physical, mask, baseline


def test_feature_matched_generic_uses_same_descriptor_summaries():
    model = build_model("feature_matched_generic", "anchor_mlp")
    assert model.use_state_summary
    assert model.use_pattern_summary
    assert model.temporal_encoder is not None
    assert len(model.conditioned_layers) == 0
    output = model(*sample_inputs()[:3])
    assert output.shape == (2, 80)
    assert model.last_pattern_summary is not None


def test_no_pattern_is_structurally_present_but_functionally_zeroed():
    model = build_model("stage_conditioned_pattern", "dual_coordinate")
    model.configure_functional_ablation("no_pattern")
    assert model.pattern_summary_projection is not None
    assert not any(
        parameter.requires_grad
        for parameter in model.pattern_summary_projection.parameters()
    )
    moirai, physical, mask, baseline = sample_inputs()
    output = model(moirai, physical, mask, trajectory_baseline=baseline)
    assert output.shape == (2, 80)
    assert model.last_pattern_summary is not None
    assert torch.count_nonzero(model.last_pattern_summary) == 0
