"""Targeted synthetic regressions for frozen-base adapter gradients and selection."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from scripts.frozen_clock_value.model import FrozenClockValue
from scripts.frozen_clock_value.losses import cached_objective
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.normalized_clock_flow.clock import ClockController
from scripts.state_dynamics_shared_flow.model import flow


class ToyBase(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(109)
            self.decoder = nn.Sequential(nn.Linear(16, 12), nn.GELU(), nn.Linear(12, 1))
        self.dropout = nn.Dropout(.7)
        self.register_buffer("query_records", torch.linspace(101, 5000, 128).round().long())


def example(arm="FNC-CLOCK", batch=9):
    base = ToyBase()
    rates = torch.logspace(-.5, 1.5, 16)
    controller = ClockController("NC-COND" if arm == "FNC-CLOCK" else "NC-RATE", 3407, rates)
    network = FrozenClockValue(base, controller, arm)
    rng = torch.Generator().manual_seed(42)
    context = dict(state=torch.rand(batch, 16, generator=rng) * .6,
        condition=torch.rand(batch, 16, generator=rng),
        rate=rates[None].expand(batch, -1).clone(),
        mean=-torch.rand(batch, 16, generator=rng) * .7,
        anchor=torch.rand(batch, generator=rng))
    return network, context


def test_train_mode_keeps_base_and_buffers_frozen():
    network, _ = example()
    before = network.frozen_base_state_hash()
    network.train()
    network.assert_frozen()
    assert network.training and network.clock_controller.training
    assert not network.base.training and not network.base.dropout.training
    network.eval()
    network.train()
    assert before == network.frozen_base_state_hash()
    assert sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad) == 323


def test_invalid_observed_prefix_rejected_before_encoding():
    network, _ = example()
    raw = torch.zeros(1, 100, 2, 150, 3)
    mask = torch.zeros(1, 100, 2, 150, dtype=torch.bool)
    mask[0, 0, 0, 0] = True
    raw[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="FINITE_OBSERVED_PREFIX_VIQ_REQUIRED"):
        network.encode_context(raw, mask, cutoff=40)


@pytest.mark.parametrize("cutoff", (40, 60, 80, 100))
def test_zero_controller_matches_same_frozen_flow(cutoff):
    clock, context = example()
    rate, _ = example("FNC-RATE")
    rate.base.load_state_dict(clock.base.state_dict())
    q = torch.tensor([cutoff, cutoff + 1, cutoff + 100, 5000])
    a = clock.forward_cached(context, q, cutoff)
    b = rate.forward_cached(context, q, cutoff)
    assert torch.equal(a["queries"], b["queries"])
    tau = (q.float() - cutoff) / 1000.
    future = flow(context["state"][:, None], tau[None, :, None],
                  (context["rate"][:, None], context["mean"][:, None]))
    expected = context["anchor"][:, None] + clock.base.decoder(future).squeeze(-1)
    expected = expected - clock.base.decoder(context["state"]).squeeze(-1)[:, None]
    torch.testing.assert_close(a["queries"][:, 1:], expected[:, 1:], rtol=0, atol=6e-8)
    assert torch.equal(a["queries"][:, 0], context["anchor"])


def test_decoder_transmits_gradients_without_updating_frozen_weights():
    network, context = example()
    network.train()
    output = network.forward_cached(context)
    assert output["queries"].requires_grad and not output["anchor"].requires_grad
    output["queries"].square().mean().backward()
    last = network.clock_controller.net[-1]
    assert torch.count_nonzero(last.weight.grad[0]) > 0
    assert torch.count_nonzero(last.weight.grad[1:]) == 0
    assert torch.count_nonzero(last.bias.grad[1:]) == 0
    assert all(parameter.grad is None for parameter in network.base.parameters())
    network.assert_frozen()


def test_onset_and_width_can_receive_gradients_after_gamma_changes():
    network, context = example()
    with torch.no_grad():
        network.clock_controller.net[-1].bias[0] = .3
    network.forward_cached(context)["queries"].square().mean().backward()
    gradient = network.clock_controller.net[-1].bias.grad
    assert bool((gradient != 0).all())
    network.assert_frozen()


def test_three_rate_outputs_have_gradient_paths():
    network, context = example("FNC-RATE")
    network.forward_cached(context)["queries"].square().mean().backward()
    assert bool((network.clock_controller.net[-1].bias.grad != 0).all())
    network.assert_frozen()


def test_queries_and_batches_are_independent():
    network, context = example()
    with torch.no_grad():
        network.clock_controller.net[-1].bias.copy_(torch.tensor([.4, -.6, .2]))
    q = torch.tensor([101, 200, 700, 1500, 4999])
    original = network.forward_cached(context, q)["queries"]
    permutation = torch.tensor([4, 0, 3, 1, 2])
    permuted = network.forward_cached(context, q[permutation])["queries"]
    torch.testing.assert_close(original[:, permutation], permuted, rtol=0, atol=0)
    pieces = [network.forward_cached({key: value[part] for key, value in context.items()}, q)["queries"]
              for part in (slice(0, 3), slice(3, 9))]
    torch.testing.assert_close(original, torch.cat(pieces), rtol=1e-6, atol=1e-7)


def test_cached_objective_uses_full_batch_denominators():
    first, context = example(batch=9)
    second = deepcopy(first)
    truth = torch.linspace(-.3, .2, 128)[None].expand(9, -1).clone()
    mask = torch.ones_like(truth, dtype=torch.bool)
    mask[0, 3:] = False
    anchor = torch.arange(9).float() / 30
    amask = torch.tensor([True, False, True, True, False, True, True, True, False])
    qden, aden = int(mask.sum()), int(amask.sum())
    full, _ = cached_objective(first, context, context, truth, mask, anchor, amask,
        qden, aden, 40, anchor, amask, aden)
    full.backward()
    total = 0.
    for part in (slice(0, 4), slice(4, 8), slice(8, 9)):
        small = {key: value[part] for key, value in context.items()}
        loss, _ = cached_objective(second, small, small, truth[part], mask[part],
            anchor[part], amask[part], qden, aden, 40, anchor[part], amask[part], aden)
        total += float(loss.detach())
        loss.backward()
    assert total == pytest.approx(float(full.detach()), abs=2e-7)
    for a, b in zip(first.clock_controller.parameters(), second.clock_controller.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=1e-7)


def test_update_zero_remains_selected_on_ties_and_patience_starts_after_1500():
    cfg = fair.configuration("B0-FAIR")
    best, update, stale, improved = fair.update_selection(1., 0, float("inf"), None, 0, cfg)
    assert improved and update == 0
    for step in range(100, 1600, 100):
        best, update, stale, improved = fair.update_selection(1. - 5e-13, step, best, update, stale, cfg)
        assert update == 0 and stale == 0 and not improved
    for expected, step in enumerate(range(1600, 2600, 100), 1):
        best, update, stale, improved = fair.update_selection(1., step, best, update, stale, cfg)
        assert update == 0 and stale == expected
