import numpy as np
import torch

from scripts.run_moirai_battery_adapter_probe import population_profile_control
from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


def _model(first: str, previous: str) -> MoiraiBatteryAdapter:
    return MoiraiBatteryAdapter(
        moirai_dim=128,
        physical_dim=3,
        hidden_dim=128,
        horizon=5000,
        anchor_count=128,
        pyramid_bins=(1, 4, 8),
        temporal_layers=2,
        n_heads=4,
        dropout=0.2,
        residual_zero_init=True,
        adapter_variant="stage_conditioned_pattern",
        trajectory_decoder="dual_coordinate",
        trajectory_decoder_layers=2,
        pattern_mode="off",
        state_modulation_scope="none",
        use_state_summary=False,
        state_mode="off",
        state_summary_mode="off",
        state_summary_slot=False,
        stage_pooling="pyramid",
        latent_delta_mode="both",
        first_delta_mode=first,
        previous_delta_mode=previous,
    )


def test_r3_modes_keep_parameter_budget_and_projection_width():
    modes = ("train_mean", "zero", "global_mean", "time_permuted_mean", "aligned_frozen_mean")
    models = [_model(mode, mode) for mode in modes]
    counts = [sum(parameter.numel() for parameter in model.parameters()) for model in models]
    trainable = [sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) for model in models]
    widths = [model.delta_projection[0].normalized_shape[0] for model in models]
    assert len(set(counts)) == 1
    assert len(set(trainable)) == 1
    assert widths == [384] * len(modes)


def test_r3_zero_global_and_permutation_semantics():
    profile = torch.arange(4 * 4 * 3, dtype=torch.float32).reshape(4, 4, 3)
    assert torch.count_nonzero(population_profile_control(profile, "zero")) == 0
    global_profile = population_profile_control(profile, "global_mean")
    assert torch.allclose(global_profile, global_profile[:, :1])
    permuted = population_profile_control(profile, "time_permuted_mean")
    for context in range(profile.shape[0]):
        expected = profile[context, : context + 1].numpy().tolist()
        observed = permuted[context, : context + 1].numpy().tolist()
        assert sorted(expected) == sorted(observed)
    assert torch.equal(
        permuted,
        population_profile_control(profile, "time_permuted_mean"),
    )


def test_r3_permutation_uses_same_mapping_for_cumulative_and_local():
    first = torch.arange(4 * 4 * 2, dtype=torch.float32).reshape(4, 4, 2)
    previous = first + 1000.0
    first_perm = population_profile_control(first, "time_permuted_mean")
    previous_perm = population_profile_control(previous, "time_permuted_mean")
    for context in range(4):
        order_first = np.argsort(first_perm[context, : context + 1, 0].numpy())
        order_previous = np.argsort((previous_perm[context, : context + 1, 0] - 1000.0).numpy())
        assert np.array_equal(order_first, order_previous)

