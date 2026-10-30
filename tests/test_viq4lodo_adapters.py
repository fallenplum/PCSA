"""Synthetic contract checks; no observed battery data or optimizer updates."""
import inspect
import gc

import pytest
import torch

from scripts.viq4lodo_baselines_attribution import adapters as a


@pytest.fixture(scope='module', params=a.ARMS)
def model(request):
    torch.set_num_threads(2)
    result, meta = a.build(request.param, seed=42)
    yield result, meta
    result.zero_grad(set_to_none=True)
    del result
    gc.collect()


def signals(batch=1):
    generator = torch.Generator().manual_seed(81)
    raw = torch.randn(batch, 100, 2, 150, 3, generator=generator)
    valid = torch.ones(raw.shape[:-1], dtype=torch.bool)
    return raw, valid


def test_signal_coordinate_mapping():
    raw = torch.arange(100 * 2 * 150 * 3).reshape(1, 100, 2, 150, 3).float()
    curves, point, records = a.curve_interface(raw, torch.ones(raw.shape[:-1], dtype=torch.bool))
    for record, phase, point_index, channel in ((0, 0, 0, 0), (9, 1, 72, 2), (99, 1, 149, 1)):
        assert curves[0, record, channel, phase * 150 + point_index] == raw[0, record, phase, point_index, channel]
    assert curves.shape == (1, 100, 3, 300)
    assert point.all() and records.all()


def test_record_query_anchor_mapping():
    synthetic = torch.arange(1., 5001.)[None]
    output = a.select_outputs(synthetic)
    assert output['anchor'].item() == 100.
    assert torch.equal(output['queries'][0], torch.tensor(a.QUERY_RECORDS).float())
    assert len(a.QUERY_RECORDS) == len(set(a.QUERY_RECORDS)) == 128


def test_resolved_config_identity():
    cp = a.resolved_config('CPTransformer-VIQ')
    bmf = a.resolved_config('BatteryMFormer-VIQ')
    assert (cp['train_epochs'], cp['patience'], cp['batch_size']) == (250, 50, 512)
    assert (bmf['train_epochs'], bmf['patience'], bmf['batch_size']) == (300, 30, 128)
    assert cp['dropout'] == .2 and bmf['dropout'] == .1
    assert bmf['lambda_recovery'] == 100. and bmf['lambda_mem'] == 10.
    assert bmf['lambda_life_loss'] == 0. and bmf['stride'] == 10
    assert not cp['grad_clip_called'] and not bmf['grad_clip_called']


def test_forward_signature_has_only_observed_inputs(model):
    network, _ = model
    assert tuple(inspect.signature(network.forward).parameters) == ('raw', 'point_mask')


def test_preserved_vendor_prediction_when_fully_supported(model):
    network, meta = model
    network.eval()
    raw, valid = signals()
    curves, _, record = a.curve_interface(raw, valid)
    with torch.no_grad():
        result = network(raw, valid)
        if network.arm == 'CPTransformer-VIQ':
            original = network.base.forecast_soh_from_curves(curves, record.float())
        else:
            original = network.base(
                cycle_curve_data=curves, curve_attn_mask=record.float(),
                aging_condition_embedding=curves.new_zeros(1, 1, 1024),
                soc_input=curves.new_zeros(1, 100, 300),
                soh_input=curves.new_zeros(1, 100, 1),
                cycle_level_features=curves.new_zeros(1, 100, 2))
    assert torch.equal(result['prediction'], original)
    assert result['queries'].shape == (1, 128)
    assert result['anchor'].shape == (1,)
    assert meta['new_anchor_parameters'] == 0


def test_invalid_point_values_cannot_change_prediction(model):
    network, _ = model
    network.eval()
    raw, valid = signals()
    valid[:, :2] = False
    valid[:, 9, 1, 40:80] = False
    poisoned = raw.clone()
    poisoned[~valid] = float('nan')
    with torch.no_grad():
        expected = network(raw, valid)['prediction']
        actual = network(poisoned, valid)['prediction']
    assert torch.equal(expected, actual)


def test_all_missing_prefix_finite(model):
    network, _ = model
    network.eval()
    raw, valid = signals()
    valid[:] = False
    raw[:] = float('nan')
    with torch.no_grad():
        result = network(raw, valid)
    assert torch.isfinite(result['prediction']).all()


def test_prediction_responds_to_observed_input(model):
    network, _ = model
    network.eval()
    raw, valid = signals()
    other = raw.clone()
    other[:, 1:5, 0, 20:40, 0] += 3.
    with torch.no_grad():
        expected = network(raw, valid)['queries']
        changed = network(other, valid)['queries']
    assert (expected - changed).abs().max() > 1e-7


def test_source_auxiliary_forbidden_in_eval(model):
    network, _ = model
    network.eval()
    with pytest.raises(RuntimeError, match='FORBIDDEN_IN_EVAL'):
        network.training_auxiliary({}, torch.zeros(1, 5000), torch.ones(1, 5000, dtype=torch.bool))


def test_disabled_auxiliary_zero_does_not_overflow_fp16(model):
    network, _ = model
    if network.arm != 'CPTransformer-VIQ':
        return
    network.train()
    output = {'prediction': torch.full((8, 5000), 1000., dtype=torch.float16)}
    auxiliary = network.training_auxiliary(output, torch.zeros(8, 5000),
                                            torch.ones(8, 5000, dtype=torch.bool))
    assert torch.isfinite(auxiliary['recovery_sum']) and auxiliary['recovery_sum'].item() == 0.


def test_direct_head_supervision_row_support(model):
    network, _ = model
    network.eval()
    network.zero_grad(set_to_none=True)
    raw, valid = signals()
    result = network(raw, valid)
    loss = result['queries'].square().sum() + result['anchor'].square().sum()
    loss.backward()
    head = network.base.output_projection if network.arm == 'CPTransformer-VIQ' else network.base.output_extrapolation
    rows = head.weight.grad.abs().sum(-1) > 0
    expected = torch.zeros(5000, dtype=torch.bool)
    expected[torch.tensor(a.QUERY_RECORDS) - 1] = True
    expected[99] = True
    assert torch.equal(rows, expected)
    assert int((~rows).sum()) == 4871
    prefix_weight = network.base.intra_embed.weight if network.arm == 'CPTransformer-VIQ' else network.base.intra_embed[0].weight
    assert prefix_weight.grad.abs().sum() > 0
    if network.arm == 'BatteryMFormer-VIQ':
        assert network.base.M_val.grad.abs().sum() > 0
    network.zero_grad(set_to_none=True)


def test_source_auxiliary_masks_target_and_has_gradient(model):
    network, _ = model
    network.train()
    raw, valid = signals(batch=2)
    result = network(raw, valid)
    target = torch.linspace(1., -1., 5000)[None].repeat(2, 1)
    mask = torch.zeros(2, 5000, dtype=torch.bool)
    mask[0, 100:110] = True
    mask[1, 100:120] = True
    poisoned = target.clone()
    poisoned[~mask] = float('nan')
    auxiliary = network.training_auxiliary(result, poisoned, mask)
    original = network.training_auxiliary(result, target, mask)
    assert torch.equal(auxiliary['recovery_sum'], original['recovery_sum'])
    assert torch.equal(auxiliary['alignment_sum'], original['alignment_sum'])
    if network.arm == 'BatteryMFormer-VIQ':
        assert auxiliary['recovery_count'] == 30 and auxiliary['alignment_count'] == 2
        loss = 100. * auxiliary['recovery_sum'] / 30 + 10. * auxiliary['alignment_sum'] / 2
        loss.backward()
        assert network.base.trajectory_encoder.linear1.weight.grad.abs().sum() > 0
        assert network.base.trajectory_decoder.weight.grad.abs().sum() > 0
        assert network.base.M_val.grad.abs().sum() > 0
    else:
        assert auxiliary['recovery_count'] == auxiliary['alignment_count'] == 0
    network.zero_grad(set_to_none=True)


def test_auxiliary_microbatch_denominators(model):
    network, _ = model
    network.eval()
    raw, valid = signals(batch=2)
    with torch.no_grad():
        full_result = network(raw, valid)
        separate = [network(raw[i:i+1], valid[i:i+1]) for i in range(2)]
    network.train()
    target = torch.ones(2, 5000)
    mask = torch.zeros(2, 5000, dtype=torch.bool)
    mask[0, 101:108] = True
    mask[1, 111:134] = True
    full = network.training_auxiliary(full_result, target, mask)
    parts = [network.training_auxiliary(separate[i], target[i:i+1], mask[i:i+1]) for i in range(2)]
    for name in ('recovery_sum', 'alignment_sum'):
        assert torch.allclose(full[name], sum(p[name] for p in parts), atol=1e-5, rtol=1e-5)
    assert full['recovery_count'] == sum(p['recovery_count'] for p in parts)
    assert full['alignment_count'] == sum(p['alignment_count'] for p in parts)


def test_unknown_baseline_rejected():
    with pytest.raises(ValueError):
        a.resolved_config('unknown')
