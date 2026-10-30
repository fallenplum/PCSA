"""Synthetic CPU/CUDA equivalence of gradient-only trajectory recovery."""
import copy
import numpy as np
import pytest
import torch

from scripts.mamba_flow_fair_confirmation import journal
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, seed_training


def assert_bits(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert torch.equal(left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        right.detach().cpu().contiguous().reshape(-1).view(torch.uint8))


@pytest.mark.parametrize('style', ['none', 'zero', 'negative_zero_sparse', 'dense', 'transposed'])
def test_gradient_formats_preserve_every_bit_and_none(style):
    if style == 'none':
        assert journal.pack_gradient(None) is None
        assert journal.unpack_gradient(None, torch.nn.Parameter(torch.ones(2))) is None
        return
    grad = torch.zeros(100, 30)
    if style == 'negative_zero_sparse':
        grad.reshape(-1)[2] = -0.
        grad.reshape(-1)[58] = 2.
    if style == 'dense':
        grad.normal_()
    if style == 'transposed':
        grad = grad.T
        grad[1, 20] = -0.
        grad[20, 1] = 3.
    packed = journal.pack_gradient(grad)
    result = journal.unpack_gradient(packed, torch.nn.Parameter(torch.empty_like(grad)))
    assert result.stride() == grad.stride()
    assert_bits(grad, result)


def _equal_state(model_a, optimizer_a, scaler_a, model_b, optimizer_b, scaler_b):
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert na == nb
        assert_bits(pa, pb)
        aa, bb = optimizer_a.state.get(pa, {}), optimizer_b.state.get(pb, {})
        assert aa.keys() == bb.keys()
        for name in aa:
            if torch.is_tensor(aa[name]):
                assert_bits(aa[name], bb[name])
            else:
                assert aa[name] == bb[name]
    assert scaler_a.state_dict() == scaler_b.state_dict()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('pending', [False, True])
def test_cpu_cuda_amp_skip_pending_intent_and_next_rng_are_bitwise(tmp_path, device, pending):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    seed_training(742)
    network = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Dropout(.2), torch.nn.Linear(7, 2)).to(device)
    unused = torch.nn.Parameter(torch.randn(20, 4, device=device))
    network.register_parameter('unused', unused)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.003, weight_decay=.01)
    scaler = torch.amp.GradScaler(device, init_scale=32., growth_interval=2, enabled=True)
    initial_model = copy.deepcopy(network.state_dict())
    initial_opt = copy.deepcopy(optimizer.state_dict())
    initial_scaler = copy.deepcopy(scaler.state_dict())
    initial_rng = rng_state()
    state = dict(attempts=0, updates=0, skipped=0, cursor=0, sample_presentations=0)
    directory = tmp_path/device/str(pending)
    expected = None
    for step in range(1, 5):
        optimizer.zero_grad(set_to_none=True)
        data = torch.randn(3, 4, device=device)
        output = network(data)
        scaler.scale(output.square().mean()).backward()
        if step == 2:
            next(p for p in network.parameters() if p.grad is not None).grad.reshape(-1)[0] = float('inf')
        scaler.unscale_(optimizer)
        finite = step != 2
        before = copy.deepcopy(scaler.state_dict())
        state = dict(attempts=step, updates=state['updates']+int(finite), skipped=state['skipped']+int(not finite),
            cursor=3*step, sample_presentations=3*step)
        _, intent = journal.write_intent(directory, network, state, rng_state(), before, finite)
        scaler.step(optimizer)
        scaler.update()
        assert scaler.state_dict() == journal.scaler_state_after(before, finite)
        if not (pending and step == 4):
            journal.commit(directory, intent, network, optimizer, scaler.state_dict())
    expected_rng = rng_state()
    expected_numpy = np.random.random(4)
    expected_tensor = torch.randn(9, device=device)
    rebuilt = copy.deepcopy(network)
    rebuilt.load_state_dict(initial_model)
    reoptimizer = torch.optim.AdamW(rebuilt.parameters(), lr=.003, weight_decay=.01)
    reoptimizer.load_state_dict(initial_opt)
    rescaler = torch.amp.GradScaler(device, enabled=True)
    rescaler.load_state_dict(initial_scaler)
    restore_rng(initial_rng)
    recovered, count = journal.recover(directory, rebuilt, reoptimizer, rescaler,
        dict(attempts=0, updates=0, skipped=0, cursor=0, sample_presentations=0))
    assert recovered == state
    assert count['recovery_materialization_steps'] == 3
    assert count['uncommitted_intents_materialized'] == int(pending)
    assert count['new_logical_optimizer_updates'] == count['new_model_forwards'] == 0
    _equal_state(network, optimizer, scaler, rebuilt, reoptimizer, rescaler)
    assert np.array_equal(expected_numpy, np.random.random(4))
    assert_bits(expected_tensor, torch.randn(9, device=device))
    assert rebuilt.unused.grad is None


def test_pending_intent_before_original_physical_step_is_materialized_once(tmp_path):
    seed_training(42)
    a = torch.nn.Linear(3, 2)
    b = copy.deepcopy(a)
    oa, ob = torch.optim.AdamW(a.parameters()), torch.optim.AdamW(b.parameters())
    sa, sb = torch.amp.GradScaler('cpu', enabled=False), torch.amp.GradScaler('cpu', enabled=False)
    a(torch.randn(2, 3)).square().sum().backward()
    state = dict(attempts=1, updates=1, skipped=0, cursor=2)
    _, intent = journal.write_intent(tmp_path, a, state, rng_state(), {}, True)
    oa.step()
    recovered, count = journal.recover(tmp_path, b, ob, sb, dict(attempts=0, updates=0, skipped=0, cursor=0))
    _equal_state(a, oa, sa, b, ob, sb)
    assert count['uncommitted_intents_materialized'] == 1
    row = journal.c.read(tmp_path/'commit_000001.json')
    assert not row['original_physical_step_execution_known']
    assert recovered['updates'] == 1


def test_checksum_detects_poststep_mutation(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    before = journal.state_summary(model, optimizer)
    with torch.no_grad():
        model.weight[0, 0] += .1
    assert journal.state_summary(model, optimizer) != before


def test_scaler_growth_overflow_and_backoff_follow_float32_kernel():
    state = dict(scale=float(np.finfo(np.float32).max), growth_factor=2., backoff_factor=.5,
        growth_interval=2, _growth_tracker=1)
    after = journal.scaler_state_after(state, True)
    assert after['scale'] == state['scale'] and after['_growth_tracker'] == 0
    after = journal.scaler_state_after(state, False)
    assert after['scale'] == state['scale']*.5 and after['_growth_tracker'] == 0


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('count', [0, 1, 16, 17, 2**24+1, 64_000_000, 64_650_120])
def test_summary_sample_indices_are_exact_int64_beyond_fp32_integer_range(count, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    index = journal.summary_indices(count, device)
    assert index.dtype == torch.int64
    assert index.numel() == min(count, 17)
    if count:
        assert int(index[0]) == 0
        assert int(index[-1]) == count-1
        assert bool(((index >= 0) & (index < count)).all())
        assert index.cpu().tolist() == [i*(count-1)//max(min(count, 17)-1, 1)
            for i in range(min(count, 17))]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_batched_device_transfer_summary_matches_prior_per_tensor_algorithm(device):
    """Zero optimizer calls: initialize synthetic optimizer state directly."""
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    model = torch.nn.Sequential(torch.nn.Linear(5, 9), torch.nn.LayerNorm(9), torch.nn.Linear(9, 2)).to(device)
    model.register_buffer('zero_length', torch.empty(0, device=device))
    model.register_buffer('position', torch.arange(31, dtype=torch.int64, device=device))
    optimizer = torch.optim.AdamW(model.parameters())
    for parameter in model.parameters():
        optimizer.state[parameter] = dict(step=torch.tensor(3.),
            exp_avg=torch.randn_like(parameter), exp_avg_sq=torch.rand_like(parameter))

    def prior_tensor(name, tensor):
        bits = journal._integer_view(tensor).reshape(-1)
        total = torch.zeros((), dtype=torch.int64, device=bits.device)
        weighted = torch.zeros_like(total)
        for start in range(0, bits.numel(), 1 << 20):
            values = bits[start:start+(1 << 20)].to(torch.int64)
            weights = torch.arange(len(values), device=bits.device, dtype=torch.int64) % 1024 + 1
            total += values.sum()
            weighted += (values*weights).sum()
        index = journal.summary_indices(bits.numel(), bits.device)
        values = torch.cat((total.reshape(1), weighted.reshape(1), bits[index].to(torch.int64))).cpu().tolist()
        return dict(name=name, dtype=str(tensor.dtype), shape=list(tensor.shape),
            stride=list(tensor.stride()), bit_sum=values[0], weighted_bit_sum=values[1], samples=values[2:])

    rows = [prior_tensor('model/'+name, value) for name, value in model.state_dict().items()]
    for name, parameter in model.named_parameters():
        rows.extend(prior_tensor('optimizer/'+name+'/'+key, value)
            for key, value in sorted(optimizer.state[parameter].items()))
    expected = dict(algorithm='noncryptographic_integer_bit_sums_weighted_sums_and17samples_per_tensor',
        sha256_of_diagnostic_rows=journal.c.canonical_sha(rows), tensor_rows=len(rows))
    assert journal.state_summary(model, optimizer) == expected
