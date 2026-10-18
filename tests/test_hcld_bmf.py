"""Synthetic contracts for the complete, information-matched BMF adaptation."""
import inspect
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.hcld.bmf import HCLDBatteryMFormer, native_config


@pytest.fixture(autouse=True)
def cpu_single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(74018)
    yield
    torch.set_num_threads(previous)


def model():
    return HCLDBatteryMFormer(native_config(
        d_model=32, d_ff=32, d_ffs=32, k_dim=64,
        n_heads=4, e_layers=2, d_layers=2, num_query=8,
        num_slots=16, dropout=0.,
    ))


def inputs(batch=3):
    return (torch.randn(batch, 100), torch.randn(batch),
            torch.randn(batch, 100, 2, 3, 150),
            torch.ones(batch, 100, 2, 3, 150, dtype=torch.bool))


def test_public_forward_excludes_future_ids_metadata_and_eol():
    expected = ["self", "S", "z100", "RAW", "observed"]
    assert list(inspect.signature(HCLDBatteryMFormer.forward).parameters) == expected
    assert list(inspect.signature(HCLDBatteryMFormer.forward_branches).parameters) == expected


def test_default_has_full_dual_view_decoder_memory_auxiliary_modules():
    m = HCLDBatteryMFormer()
    n = m.native
    assert n.d_model == 128 and n.k_dim == 512
    assert len(n.intra_MLP) == 2 and len(n.decoder.layers) == 4
    assert n.soc_patch_encoder.num_patches == 30
    assert n.M_val.shape == (64, 512)
    assert n.learnable_queries.shape == (8, 128)
    assert n.trajectory_encoder.pred_len == 128
    assert n.output_extrapolation.out_features == 128
    assert m.parameter_audit()["inactive"] == {
        "native.aging_condition_embed.weight": 131072,
        "native.life_predictor.weight": 512,
        "native.life_predictor.bias": 1,
    }
    assert m.parameter_audit()["trainable"] > 1_000_000


def test_default_fullsize_predictive_and_auxiliary_backward_cpu():
    m = HCLDBatteryMFormer().train()
    branches = m.forward_branches(*inputs(1))
    target = torch.randn(1, 128)
    mask = torch.ones_like(target, dtype=torch.bool)
    loss = (branches["joint"] - target).square().mean() + m.auxiliary_loss(branches, target, mask)
    loss.backward()
    assert branches["joint"].shape == (1, 128)
    assert torch.isfinite(loss)
    for name, parameter in m.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name


def test_complete_inputs_equal_official_native_predictive_forward():
    m = model().eval()
    S, anchor, raw, valid = inputs(2)
    curves, _, physical = m._inputs(S, anchor, raw, valid)
    with torch.no_grad():
        expected = m.native(curves[:, :, :3], torch.ones_like(S),
                            aging_condition_embedding=S.new_zeros(2, 1, 1024),
                            soc_input=curves[:, :, 3], soh_input=physical[:, :, :1],
                            cycle_level_features=physical[:, :, 1:]) + anchor[:, None]
        actual = m(S, anchor, raw, valid)
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


def test_anchor_added_once():
    m = model().eval()
    S, anchor, raw, valid = inputs(2)
    with torch.no_grad():
        first = m(S, anchor, raw, valid)
        second = m(S, anchor + .125, raw, valid)
    torch.testing.assert_close(second - first, torch.full_like(first, .125), atol=2e-7, rtol=0.)


def test_phase_index_resets_and_no_patch_crosses_phase_boundary():
    m = model()
    S, anchor, raw, valid = inputs(1)
    raw = torch.zeros_like(raw)
    raw[:, :, 1] = 9.
    curves, _, _ = m._inputs(S, anchor, raw, valid)
    patches = curves[:, :, :3].reshape(1, 100, 3, 30, 10)
    assert torch.all(patches[:, :, :, :15] == 0.)
    assert torch.all(patches[:, :, :, 15:] == 9.)
    assert curves[0, 0, 3, 149] == 1.
    assert curves[0, 0, 3, 150] == 0.


def test_unobserved_nan_sanitized_and_invariant():
    m = model().eval()
    S, anchor, raw, valid = inputs(2)
    valid[:, :, 1, :, :100] = False
    contaminated = raw.clone()
    contaminated[~valid] = float("nan")
    replaced = raw.clone()
    replaced[~valid] = 1e20
    with torch.no_grad():
        first = m(S, anchor, contaminated, valid)
        second = m(S, anchor, replaced, valid)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0., atol=0.)


def test_all_raw_missing_keeps_observed_soh_and_finite_attention():
    m = model().eval()
    S, anchor, raw, valid = inputs(2)
    valid[:] = False
    raw[:] = float("nan")
    with torch.no_grad():
        branches = m.forward_branches(S, anchor, raw, valid)
    assert torch.isfinite(branches["joint"]).all()
    assert branches["source_valid"][:, :100].all()
    assert not branches["source_valid"][:, 100:].any()
    assert not branches["raw_available"].any()
    assert torch.isfinite(branches["memory_weights"]).all()


def test_auxiliary_future_labels_do_not_change_predictive_output():
    m = model().eval()
    x = inputs(2)
    branches = m.forward_branches(*x)
    before = branches["joint"].clone()
    mask = torch.ones(2, 128, dtype=torch.bool)
    one = m.auxiliary_loss_terms(branches, torch.randn(2, 128), mask)
    two = m.auxiliary_loss_terms(branches, torch.randn(2, 128) * 3., mask)
    assert not torch.allclose(one["recovery_sum"], two["recovery_sum"])
    torch.testing.assert_close(branches["joint"], before, rtol=0., atol=0.)


def test_auxiliary_invalid_nan_and_empty_cell_are_excluded():
    m = model()
    branches = m.forward_branches(*inputs(2))
    target = torch.randn(2, 128)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[0, 64:] = False
    mask[1] = False
    target[~mask] = float("nan")
    terms = m.auxiliary_loss_terms(branches, target, mask)
    assert terms["recovery_count"] == 64
    assert terms["alignment_count"] == 1
    assert torch.isfinite(terms["recovery_sum"])
    assert torch.isfinite(terms["alignment_sum"])
    assert terms["recovery_weight"] == 100.
    assert terms["alignment_weight"] == 10.


def test_auxiliary_sums_exact_microbatch_weighting():
    m = model()
    x = inputs(3)
    target = torch.randn(3, 128)
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[0, 13:] = False
    mask[2] = False
    all_terms = m.auxiliary_loss_terms(m.forward_branches(*x), target, mask)
    split = [m.auxiliary_loss_terms(m.forward_branches(*(q[i:i+1] for q in x)),
                                    target[i:i+1], mask[i:i+1]) for i in range(3)]
    for key in ("recovery_sum", "recovery_count", "alignment_sum", "alignment_count"):
        torch.testing.assert_close(sum(t[key] for t in split), all_terms[key], rtol=1e-6, atol=1e-6)


def test_predictive_and_legitimate_auxiliary_modules_receive_gradient():
    m = model().train()
    branches = m.forward_branches(*inputs(2))
    target = torch.randn(2, 128)
    mask = torch.ones_like(target, dtype=torch.bool)
    loss = (branches["joint"] - target).square().mean() + m.auxiliary_loss(branches, target, mask)
    loss.backward()
    n = m.native
    groups = dict(patch=n.soc_patch_encoder.patch_embedding,
                  temporal_view=n.intra_embed, decoder=n.decoder,
                  memory=n.M_val, gating=n.gating_network,
                  target_encoder=n.trajectory_encoder, recovery=n.trajectory_decoder,
                  soh_features=n.feature_embed, output=n.output_extrapolation)
    for name, group in groups.items():
        parameters = [group] if isinstance(group, torch.nn.Parameter) else list(group.parameters())
        norm = sum(float(p.grad.abs().sum()) for p in parameters if p.grad is not None)
        assert norm > 0., name
        assert all(torch.isfinite(p.grad).all() for p in parameters if p.grad is not None), name
    assert n.life_predictor.weight.grad is None
    assert n.aging_condition_embed.weight.grad is None


def test_invalid_observed_nan_fails_closed():
    m = model()
    S, anchor, raw, valid = inputs(1)
    raw[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="observed VIQ"):
        m(S, anchor, raw, valid)


def test_non_boolean_mask_fails_closed():
    m = model()
    S, anchor, raw, valid = inputs(1)
    with pytest.raises(TypeError, match="Boolean"):
        m(S, anchor, raw, valid.float())


def test_invalid_auxiliary_label_fails_closed():
    m = model()
    branches = m.forward_branches(*inputs(1))
    target = torch.randn(1, 128)
    target[0, 2] = float("nan")
    with pytest.raises(ValueError, match="auxiliary targets"):
        m.auxiliary_loss_terms(branches, target, torch.ones_like(target, dtype=torch.bool))
