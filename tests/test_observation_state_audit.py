"""Synthetic observer acceptance only: zero fit/optimizer updates or real data."""
import io

import pytest
import torch

from src.models.observation_state_audit import ARMS, build_local


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inputs(batch=2):
    generator = torch.Generator().manual_seed(81)
    return (torch.randn(batch, 100, 46, generator=generator),
            torch.randn(batch, 45, generator=generator),
            torch.ones(batch, 100, dtype=torch.bool),
            torch.tensor([.9, .8])[:batch])


def test_same_initial_state_parameter_count_and_caller_rng():
    before = torch.random.get_rng_state().clone()
    generic = build_local("GENERIC", 42)
    innovation = build_local("INNOVATION", 42)
    assert torch.equal(before, torch.random.get_rng_state())
    assert list(generic.state_dict()) == list(innovation.state_dict())
    assert all(torch.equal(value, innovation.state_dict()[name]) for name, value in generic.state_dict().items())
    assert sum(parameter.numel() for parameter in generic.parameters()) == 45646
    assert generic.query_positions.shape == (128,)
    assert torch.equal(generic.query_positions, torch.linspace(100, 4999, 128))
    assert not any(isinstance(module, torch.nn.Dropout) for module in generic.modules())
    assert all(parameter.device.type == "cpu" for parameter in generic.parameters())
    assert any(not torch.equal(value, build_local("GENERIC", 3407).state_dict()[name])
               for name, value in generic.state_dict().items() if name != "query_positions")


@pytest.mark.parametrize("arm", ARMS)
def test_shapes_preupdate_prediction_and_update_definition(arm):
    model = build_local(arm, 42)
    observation, reference, mask, anchor = inputs()
    output, reps = model(observation, reference, mask, anchor)
    assert output.shape == (2, 128) and torch.isfinite(output).all()
    assert reps["prior_prediction"].shape == (2, 100, 46)
    assert reps["posterior_states"].shape == (2, 100, 32)
    assert reps["aux_mask"].dtype == torch.bool
    assert not reps["aux_mask"][:, :5].any() and reps["aux_mask"][:, 5:].all()
    expected = observation if arm == "GENERIC" else observation - reps["prior_prediction"]
    torch.testing.assert_close(reps["update_observation"], expected, rtol=0, atol=0)
    # Holding the already completed prefix-five reference fixed, no observation
    # at or after slot 5 can enter its own pre-update prediction directly.
    for record in (5, 70):
        changed = observation.clone()
        changed[:, record] += 3
        _, second = model(changed, reference, mask, anchor)
        assert torch.equal(reps["prior_prediction"][:, :record+1], second["prior_prediction"][:, :record+1])
        assert not torch.equal(reps["posterior_states"][:, record], second["posterior_states"][:, record])


@pytest.mark.parametrize("arm", ARMS)
def test_invalid_nan_records_do_not_update_or_contribute_to_mean(arm):
    model = build_local(arm, 42)
    observation, reference, mask, anchor = inputs()
    mask[:, [0, 2, 3, 50]] = False
    poisoned = observation.clone()
    poisoned[~mask] = float("nan")
    poisoned[:, 50] = float("inf")
    clean = observation.masked_fill(~mask.unsqueeze(-1), 0)
    result, reps = model(poisoned, reference, mask, anchor)
    restored, _ = model(clean, reference, mask, anchor)
    assert torch.equal(result, restored)
    assert all(torch.isfinite(value).all() for value in reps.values())
    assert not reps["aux_mask"][:, [0, 1, 2, 3, 4, 50, 51]].any()
    assert torch.equal(reps["aux_mask"][:, 5:], mask[:, 4:-1] & mask[:, 5:])
    initial = model.initial_state(model.reference_encoder(reference))
    assert torch.equal(reps["posterior_states"][:, 0], initial)
    assert torch.equal(reps["posterior_states"][:, 2], reps["posterior_states"][:, 1])
    assert torch.equal(reps["posterior_states"][:, 3], reps["posterior_states"][:, 1])
    assert torch.equal(reps["last_state"], reps["posterior_states"][:, 99])
    expected = reps["posterior_states"].masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True)
    torch.testing.assert_close(reps["mean_state"], expected, rtol=0, atol=0)


def test_exact_input_contract_rejects_bad_support_shapes_and_values():
    model = build_local("GENERIC", 42)
    observation, reference, mask, anchor = inputs()
    bad = []
    bad.append((observation[:, :99], reference, mask[:, :99], anchor))
    bad.append((torch.cat([observation, observation[:, :1]], 1), reference,
                torch.cat([mask, mask[:, :1]], 1), anchor))
    bad.append((observation, reference[:, :44], mask, anchor))
    bad.append((observation, reference, mask.float(), anchor))
    bad.append((observation, reference, mask, anchor[:, None]))
    bad.append((observation.double(), reference, mask, anchor))
    for index in (99, "first5"):
        invalid = mask.clone()
        if index == "first5": invalid[:, :5] = False
        else: invalid[:, index] = False
        bad.append((observation, reference, invalid, anchor))
    for item in (0, 1, 3):
        values = [observation.clone(), reference.clone(), mask.clone(), anchor.clone()]
        values[item].reshape(-1)[0] = float("nan")
        bad.append(tuple(values))
    for arguments in bad:
        with pytest.raises(ValueError): model(*arguments)
    with pytest.raises(ValueError): build_local("UNREGISTERED", 42)
    with pytest.raises(ValueError): build_local("GENERIC", True)
    with pytest.raises(ValueError): model(*[value[:0] for value in inputs()])


def test_observation_reference_influence_and_anchor_added_once():
    observation, reference, mask, anchor = inputs()
    for arm in ARMS:
        model = build_local(arm, 42)
        result, _ = model(observation, reference, mask, anchor)
        changed = observation.clone()
        changed[:, 99] += .5
        changed_observation, _ = model(changed, reference, mask, anchor)
        changed_reference, _ = model(observation, reference + .5, mask, anchor)
        shifted, _ = model(observation, reference, mask, anchor + .25)
        assert not torch.allclose(result, changed_observation)
        assert not torch.allclose(result, changed_reference)
        torch.testing.assert_close(shifted - result, torch.full_like(result, .25), rtol=0, atol=2e-7)


def test_generic_decoder_has_auxiliary_gradient_but_no_forecast_gradient():
    model = build_local("GENERIC", 42)
    observation, reference, mask, anchor = inputs()
    result, reps = model(observation, reference, mask, anchor)
    result.square().mean().backward()
    assert all(parameter.grad is None for parameter in model.observation_decoder.parameters())
    model.zero_grad(set_to_none=True)
    _, reps = model(observation, reference, mask, anchor)
    error = reps["prior_prediction"] - observation
    error[reps["aux_mask"]].square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               and parameter.grad.abs().sum() > 0 for parameter in model.observation_decoder.parameters())


def test_innovation_decoder_has_forecast_gradient_path():
    model = build_local("INNOVATION", 42)
    result, _ = model(*inputs())
    result.square().mean().backward()
    for module in (model.reference_encoder, model.initial_state, model.prior,
                   model.observation_decoder, model.update, model.direct_head):
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   and parameter.grad.abs().sum() > 0 for parameter in module.parameters())


def test_serialized_state_restores_exact_eval_output():
    for arm in ARMS:
        model = build_local(arm, 42).eval()
        expected, before = model(*inputs())
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = build_local(arm, 3407).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        result, after = restored(*inputs())
        assert torch.equal(result, expected)
        assert all(torch.equal(value, after[name]) for name, value in before.items())
