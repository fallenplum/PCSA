"""Independent local integration tests, NOT the missing supplied 37 tests."""
import inspect
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
import numpy as np
import pytest
import torch
from src.models.smht import (FlatSOHMLP, SMHT, dense_future, fixed_basis, query_grid,
                            support_prior, safe_masked_mse, local_delta_loss, detail_penalty, objective)
from src.models.n1_history_query.model import interpolate_queries

torch.set_num_threads(4)


@pytest.fixture
def prefix():
    torch.manual_seed(47100)
    return torch.randn(4, 100), torch.randn(4, 100)


def test_parent_parameter_count():
    assert sum(p.numel() for p in FlatSOHMLP().parameters()) == 29440


def test_wide_parameter_count():
    assert sum(p.numel() for p in FlatSOHMLP(256).parameters()) == 58752


def test_hierarchy_parameter_count_and_fixed_buffers():
    model = SMHT(FlatSOHMLP())
    assert sum(p.numel() for p in model.parameters()) == 29440
    assert not any("transform" in n for n, _ in model.named_parameters())


def test_basis_inverse_and_resolution_sizes():
    t, groups = fixed_basis()
    assert t.shape == (128, 128)
    assert torch.linalg.matrix_rank(t) == 128
    assert [int((groups == i).sum()) for i in range(5)] == [8, 8, 16, 32, 64]
    torch.testing.assert_close(t @ torch.linalg.inv(t), torch.eye(128, dtype=torch.float64), atol=1e-10, rtol=1e-10)


def test_detail_apices_are_unit_and_local():
    t, _ = fixed_basis()
    for k in range(8, 128):
        assert t[:, k].min() >= 0. and t[:, k].max() == 1.
        active = torch.where(t[:, k] > 0.)[0]
        assert len(active) == int(active[-1]-active[0]+1)


def test_conversion_preserves_cpu_and_cuda_rng():
    model = FlatSOHMLP()
    cpu = torch.get_rng_state().clone()
    cuda = [s.clone() for s in torch.cuda.get_rng_state_all()]
    SMHT(model)
    assert torch.equal(cpu, torch.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all()))


def test_parent_unmodified_by_conversion():
    p = FlatSOHMLP(); before = {k: v.clone() for k, v in p.state_dict().items()}
    SMHT(p)
    assert all(torch.equal(v, p.state_dict()[k]) for k, v in before.items())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_function_equivalence_eval(prefix, device):
    x, z = (v.to(device) for v in prefix)
    p = FlatSOHMLP(); h = SMHT(p); p.to(device).eval(); h.to(device).eval()
    torch.testing.assert_close(p(x, z).queries, h(x, z).queries, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_same_dropout_rng_equivalence(prefix, device):
    x, z = (v.to(device) for v in prefix)
    p = FlatSOHMLP(); h = SMHT(p); p.to(device).train(); h.to(device).train()
    cpu = torch.get_rng_state(); cuda = torch.cuda.get_rng_state_all()
    a = p(x, z).queries
    torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(cuda)
    torch.testing.assert_close(a, h(x, z).queries, atol=1e-6, rtol=1e-6)


def test_forward_signature_is_prefix_only():
    for cls in (FlatSOHMLP, SMHT):
        assert tuple(inspect.signature(cls.forward).parameters) == ("self", "standardized_soh", "encoded_prefix", "observed")


def test_future_and_eol_are_rejected_by_interface(prefix):
    p = FlatSOHMLP()
    with pytest.raises(TypeError):
        p(*prefix, future=torch.zeros(4, 4900), eol=torch.zeros(4))


def test_anchor_is_unstandardized_and_added_once(prefix):
    p = FlatSOHMLP()
    for parameter in p.parameters():
        parameter.data.zero_()
    out = p(*prefix).queries
    torch.testing.assert_close(out, prefix[1][:, 99, None].expand(-1, 128))


def test_missing_prefix_rejected(prefix):
    observed = torch.ones(4, 100, dtype=torch.bool); observed[0, 2] = False
    with pytest.raises(ValueError):
        FlatSOHMLP()(*prefix, observed)


def test_nonfinite_prefix_rejected(prefix):
    prefix[0][0, 0] = float("nan")
    with pytest.raises(ValueError):
        FlatSOHMLP()(*prefix)


def test_integer_dense_interpolation_matches_parent():
    q = torch.randn(5, 128)
    torch.testing.assert_close(dense_future(q), interpolate_queries(q, query_grid(), 5000)[:, 100:], atol=0., rtol=0.)


def test_float_grid_and_historical_integer_query_are_distinct():
    old = torch.from_numpy(np.rint(np.linspace(100, 4999, 128)).astype(np.int64))
    assert not torch.equal(old.float(), query_grid())
    assert int(old[0]) == 100 and int(old[-1]) == 4999


def test_masked_mse_invalid_nan_and_extreme_keep_loss_and_gradients():
    mask = torch.rand(3, 40) > .5; target = torch.randn(3, 40)
    values = torch.randn(3, 40)
    losses, grads = [], []
    for invalid in (0., float("nan"), 1e30):
        pred = values.clone().requires_grad_(); y = target.clone(); y[~mask] = invalid
        loss = safe_masked_mse(pred, y, mask); loss.backward()
        losses.append(loss.detach()); grads.append(pred.grad)
    assert all(torch.equal(losses[0], v) for v in losses)
    assert all(torch.equal(grads[0], v) for v in grads)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_valid_nonfinite_target_raises(bad):
    y = torch.tensor([[bad]])
    with pytest.raises(ValueError):
        safe_masked_mse(torch.ones_like(y), y, torch.ones_like(y, dtype=torch.bool))


def test_aux_delta_invalid_nan_and_gradients():
    mask = torch.ones(2, 4900, dtype=torch.bool); mask[0, 120] = False; mask[1, 1000:] = False
    target = torch.randn(2, 4900); values = torch.randn(2, 4900)
    checks = []
    for fill in (0., float("nan"), 1e30):
        p = values.clone().requires_grad_(); y = target.clone(); y[~mask] = fill
        loss, info = local_delta_loss(p, y, mask); loss.backward(); checks.append((loss.detach(), p.grad))
    assert all(torch.equal(checks[0][0], v[0]) and torch.equal(checks[0][1], v[1]) for v in checks)


def test_aux_holes_exclude_entire_pair_and_no_support_reports_na():
    y = torch.zeros(1, 4900); mask = torch.zeros_like(y, dtype=torch.bool); mask[:, :32] = True
    _, a = local_delta_loss(y, y, mask)
    assert a["16"]["valid_pairs"] == 1
    assert a["512"] == {"valid_pairs": 0, "mse": None}
    mask[:, 1] = False; _, b = local_delta_loss(y, y, mask)
    assert b["16"] == {"valid_pairs": 0, "mse": None}


def test_delta_retains_fixed_four_scale_reduction():
    y = torch.zeros(1, 32); p = y.clone(); p[:, 16:] = 2.
    result, info = local_delta_loss(p, y, torch.ones_like(y, dtype=torch.bool))
    assert float(result) == 1. and info["16"]["mse"] == 4.


def test_support_prior_rejects_wrong_role_and_ids():
    for role, expected in (("inner", ["a"]), ("source_train", ["b"])):
        with pytest.raises(ValueError):
            support_prior(torch.ones(1, 4900, dtype=torch.bool), ["A"], role, ["a"], expected)


def test_full_coverage_domain_cap_and_energy_normalization():
    ids = [str(i) for i in range(50)]
    prior = support_prior(torch.ones(50, 4900, dtype=torch.bool), ["A"]*25+["B"]*25, "source_train", ids, ids)
    torch.testing.assert_close(prior["support"], torch.full((120,), 40.))
    torch.testing.assert_close(prior["weights"], torch.ones(120))
    torch.testing.assert_close((prior["energy"]*prior["weights"]).sum(), prior["energy"].sum())


def test_support_weights_increase_when_future_coverage_is_low():
    ids = [str(i) for i in range(30)]; mask = torch.zeros(30, 4900, dtype=torch.bool); mask[:, :800] = True
    prior = support_prior(mask, ["A"]*30, "source_train", ids, ids)
    assert prior["weights"].max() > prior["weights"].min()
    assert torch.isfinite(prior["weights"]).all()


def test_detail_penalty_does_not_penalize_coarse_coefficients():
    theta = torch.zeros(4, 128, requires_grad=True); theta.data[:, :8] = 3.
    prior = {"weights": torch.ones(120), "energy": torch.ones(120)}
    loss = detail_penalty(theta, prior); loss.backward()
    assert float(loss) == 0. and theta.grad.abs().sum() == 0.


def test_no_valid_batch_cannot_optimize_prior(prefix):
    h = SMHT(FlatSOHMLP()); output = h(*prefix)
    with pytest.raises(ValueError, match="SKIP_BATCH"):
        objective(output, torch.zeros(4, 4900), torch.zeros(4, 4900, dtype=torch.bool), "H_FULL", {})
