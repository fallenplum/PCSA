"""Synthetic-only baseline acceptance; no fits or optimizer steps."""
import io

import pytest
import torch

from src.models.c_raw_information_baselines import build_model


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def artificial_inputs(d):
    generator = torch.Generator().manual_seed(831)
    return torch.randn(3, d, generator=generator), torch.tensor([.7, .8, .9])


@pytest.mark.parametrize("dimension", [100, 310, 400, 670, 257])
def test_parameter_budget_query_positions_and_no_dead_modules(dimension):
    model = build_model(dimension, 42)
    width = round(76704 / (dimension + 129))
    count = sum(parameter.numel() for parameter in model.parameters())
    assert model.width == width > 0
    assert count == model.parameter_count == width * (dimension + 129) + 16640
    assert abs(count - 93344) / 93344 <= .005
    assert model.extractor[0].in_features == dimension
    assert model.extractor[0].out_features == width
    assert model.extractor[2].in_features == width and model.extractor[2].out_features == 128
    assert not any(isinstance(module, torch.nn.Dropout) for module in model.modules())
    assert torch.equal(model.query_positions, torch.linspace(100, 4999, 128))
    features, anchor = artificial_inputs(dimension)
    features.requires_grad_()
    output = model(features, anchor)
    assert output.shape == (3, 128) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               and parameter.grad.abs().sum() > 0 for parameter in model.parameters())
    assert torch.isfinite(features.grad).all() and (features.grad.abs().sum(0) > 0).all()


def test_common_head_seed_offsets_and_different_seed():
    models = [build_model(d, 42) for d in (100, 310, 400, 670, 257)]
    reference = models[0].common_head.state_dict()
    assert all(torch.equal(value, model.common_head.state_dict()[name])
               for model in models for name, value in reference.items())
    before = torch.random.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(42 + 9901)
        expected_head = torch.nn.Linear(128, 128)
        torch.default_generator.manual_seed(42 + 8851)
        expected_first = torch.nn.Linear(100, models[0].width)
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(torch.equal(value, expected_head.state_dict()[name]) for name, value in reference.items())
    assert all(torch.equal(value, expected_first.state_dict()[name])
               for name, value in models[0].extractor[0].state_dict().items())
    repeat = build_model(100, 42)
    assert all(torch.equal(value, repeat.state_dict()[name]) for name, value in models[0].state_dict().items())
    changed = build_model(100, 3407)
    assert not torch.equal(models[0].common_head.weight, changed.common_head.weight)
    assert not torch.equal(models[0].extractor[0].weight, changed.extractor[0].weight)


def test_build_restores_cpu_rng_without_cuda_seed_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA RNG must not be seeded")
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
    before = torch.random.get_rng_state().clone()
    model = build_model(257, 42)
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(parameter.device.type == "cpu" and parameter.dtype == torch.float32 for parameter in model.parameters())


def test_input_influence_and_exactly_one_anchor_addition():
    model = build_model(257, 42)
    features, anchor = artificial_inputs(257)
    prediction = model(features, anchor)
    changed = features.clone()
    changed[:, -1] += .75
    assert not torch.allclose(prediction, model(changed, anchor))
    torch.testing.assert_close(prediction, model.common_head(model.extractor(features)) + anchor[:, None], rtol=0, atol=0)
    shifted = model(features, anchor + .25)
    torch.testing.assert_close(shifted - prediction, torch.full_like(prediction, .25), rtol=0, atol=2e-7)


def test_input_and_factory_contract_are_strict():
    model = build_model(100, 42)
    features, anchor = artificial_inputs(100)
    bad = [(features[:, :-1], anchor), (features[:, None], anchor), (features[:0], anchor[:0]),
           (features, anchor[:, None]), (features.double(), anchor), (features, anchor.double())]
    for index, value in ((0, float("nan")), (0, float("inf")), (1, float("nan"))):
        pair = [features.clone(), anchor.clone()]
        pair[index].reshape(-1)[0] = value
        bad.append(tuple(pair))
    for pair in bad:
        with pytest.raises(ValueError): model(*pair)
    for dimension in (0, 671, -1, True, 100.0):
        with pytest.raises(ValueError): build_model(dimension, 42)
    with pytest.raises(ValueError): build_model(100, True)


def test_checkpoint_restores_exact_prediction():
    model = build_model(400, 42).eval()
    inputs = artificial_inputs(400)
    expected = model(*inputs)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = build_model(400, 3407).eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    assert torch.equal(restored(*inputs), expected)
