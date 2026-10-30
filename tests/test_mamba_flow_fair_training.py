"""Synthetic training-policy and loss checks; never load a real battery."""
import copy
import uuid
import numpy as np
import pytest
import torch

from scripts.mamba_flow_fair_confirmation import train, common as c, models


def test_policy_keeps_first_tie_and_minimum_does_not_consume_patience():
    cfg = train.configuration('B0-FAIR')
    best, selected, stale = float('inf'), 0, 0
    stopped = []
    for update in range(100, 2600, 100):
        best, selected, stale, improved = train.update_selection(1., update, best, selected, stale, cfg)
        assert selected == 100
        if update <= 1500:
            assert stale == 0
        if stale >= 10:
            stopped.append(update)
    assert stopped == [2500]


def test_selection_only_accepts_strict_improvement_over_tolerance():
    cfg = train.configuration('B0-FAIR')
    assert train.update_selection(1.-.5e-12, 1600, 1., 100, 0, cfg)[1:] == (100, 1, False)
    assert train.update_selection(1.-2e-12, 1600, 1., 100, 4, cfg)[1:] == (1600, 0, True)


def test_native_point02_maps_to_encoded_point1_for_both_public_terms():
    query = torch.full((2, 128), .1, requires_grad=True)
    anchor = torch.full((2,), .1, requires_grad=True)
    loss, qsum, asum = train.batch_losses(dict(queries=query, anchor=anchor),
        torch.zeros_like(query), torch.ones_like(query, dtype=torch.bool),
        torch.zeros_like(anchor), torch.ones_like(anchor, dtype=torch.bool), 256, 2)
    assert loss.item() == pytest.approx(.02)
    assert qsum.item()/256 == pytest.approx(.01)
    assert asum.item()/2 == pytest.approx(.01)
    assert .2*.1 == pytest.approx(.02)


def test_masked_nan_labels_and_outputs_do_not_poison_gradients():
    q = torch.tensor([[2., float('nan')]], requires_grad=True)
    a = torch.tensor([float('nan')], requires_grad=True)
    loss, _, _ = train.batch_losses(dict(queries=q, anchor=a),
        torch.tensor([[1., float('nan')]]), torch.tensor([[True, False]]),
        torch.tensor([float('nan')]), torch.tensor([False]), 1, 0)
    loss.backward()
    assert loss.item() == 1.
    assert torch.equal(q.grad, torch.tensor([[2., 0.]]))
    assert torch.equal(a.grad, torch.zeros_like(a))


def test_effective_batch_loss_and_gradient_equal_microbatch_accumulation():
    torch.manual_seed(3)
    x, target, anchor = torch.randn(7, 4), torch.randn(7, 128), torch.randn(7)
    mask = torch.rand(7, 128) > .3
    am = torch.tensor([True, False, True, True, False, True, True])
    full = torch.nn.Linear(4, 129)
    accumulated = copy.deepcopy(full)
    output = full(x)
    loss, _, _ = train.batch_losses(dict(queries=output[:, :128], anchor=output[:, 128]),
        target, mask, anchor, am, int(mask.sum()), int(am.sum()))
    loss.backward()
    micro_loss = 0.
    for start in range(0, len(x), 3):
        rr = slice(start, start+3)
        out = accumulated(x[rr])
        partial, _, _ = train.batch_losses(dict(queries=out[:, :128], anchor=out[:, 128]),
            target[rr], mask[rr], anchor[rr], am[rr], int(mask.sum()), int(am.sum()))
        micro_loss += float(partial.detach())
        partial.backward()
    assert micro_loss == pytest.approx(float(loss.detach()), rel=1e-6)
    for p, q in zip(full.parameters(), accumulated.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-7, rtol=1e-6)


def test_orders_equal_across_models_tail_is_not_padded():
    for epoch in (1, 2, 17):
        order = train.epoch_order(477, 42, epoch)
        assert np.array_equal(order, train.epoch_order(477, 42, epoch))
        batches = [order[i:i+32] for i in range(0, len(order), 32)]
        assert len(batches[-1]) == 29
        assert sorted(np.concatenate(batches)) == list(range(477))
    assert not np.array_equal(train.epoch_order(477, 42, 1), train.epoch_order(477, 42, 2))


def test_only_prescribed_config_differences_remain():
    for arm in c.ARMS:
        cfg = train.configuration(arm)
        assert (cfg['batch_size'], cfg['microbatch'], cfg['max_successful_updates']) == (32, 8, 4000)
        assert cfg['query_loss_scale'] == cfg['anchor_loss_scale'] == 'encoded'
        assert cfg['validation_every_successful_updates'] == 100
        assert cfg['minimum_successful_updates'] == 1500
        assert cfg['patience_validations'] == 10
        assert cfg['public_anchor_weight'] == cfg['public_future_weight'] == 1.
    assert train.configuration('B0-FAIR')['gradient_clip'] == 1.
    assert train.configuration('CPTransformer-VIQ-FAIR')['gradient_clip'] is None
    assert train.configuration('BatteryMFormer-VIQ-FAIR')['lambda_recovery'] == 100.
    assert train.configuration('BatteryMFormer-VIQ-FAIR')['lambda_mem'] == 10.


class Tiny(torch.nn.Module):
    fair_arm = 'B0-FAIR'
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(3, 129)
    def forward(self, raw, point_mask):
        out = self.head(raw)
        return dict(queries=out[:, :128], anchor=out[:, 128])


def _synthetic_pack():
    rng = np.random.default_rng(40)
    n = 5
    target = np.zeros((n, 5000), np.float32)
    mask = np.zeros_like(target, bool)
    mask[:, 100:250] = True
    return dict(raw=rng.normal(size=(n, 3)).astype(np.float32), point_mask=np.ones((n, 3), bool),
        target_encoded=target, score_mask=mask, loss_mask=mask,
        anchor_label_encoded=np.zeros(n, np.float32), anchor_capacity_state=np.ones(n, np.uint8),
        ids=np.asarray(['SYNTHETIC_'+str(i) for i in range(n)]), domains=np.asarray(['SYNTHETIC']*n))


def _assert_recursive_equal(left, right):
    if torch.is_tensor(left):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left.cpu().contiguous().reshape(-1).view(torch.uint8), right.cpu().contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            _assert_recursive_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for aa, bb in zip(left, right):
            _assert_recursive_equal(aa, bb)
    else:
        assert left == right


def test_full_runner_gradient_journal_resume_preserves_logical_trajectory(tmp_path, monkeypatch):
    # Keep the synthetic fixture below legacy Windows MAX_PATH as well.
    tmp_path = c.PRIVATE/'t'/uuid.uuid4().hex[:8]
    original = train.configuration
    def cfg(arm):
        row = original(arm)
        row.update(max_successful_updates=4, validation_every_successful_updates=2,
            minimum_successful_updates=2, batch_size=3, microbatch=2)
        return row
    def build(arm, seed, device):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = Tiny().to(device)
        return model, dict(parameters=sum(p.numel() for p in model.parameters()))
    monkeypatch.setattr(train, 'configuration', cfg)
    monkeypatch.setattr(models, 'build', build)
    pack = _synthetic_pack()
    unit = dict(name='SYNTHETIC_B0-FAIR_seed42', arm='B0-FAIR', seed=42, fold='SYNTHETIC')
    monkeypatch.setattr(c, 'PRIVATE', tmp_path/'uninterrupted_private')
    monkeypatch.setattr(c, 'PUBLIC', tmp_path/'uninterrupted_public')
    first = train.fit(unit, pack, pack, 'SYNTHETIC_LOCK', device='cpu')
    first_state = torch.load(c.PRIVATE/'fits'/unit['name']/'last.pt', weights_only=False)
    monkeypatch.setattr(c, 'PRIVATE', tmp_path/'resumed_private')
    monkeypatch.setattr(c, 'PUBLIC', tmp_path/'resumed_public')
    def interrupt(unit, row):
        raise RuntimeError('SYNTHETIC_INTERRUPT_AFTER_COMMITTED_STEP')
    with pytest.raises(RuntimeError, match='SYNTHETIC_INTERRUPT'):
        train.fit(unit, pack, pack, 'SYNTHETIC_LOCK', device='cpu', on_step=interrupt)
    resumed = train.fit(unit, pack, pack, 'SYNTHETIC_LOCK', device='cpu')
    second_state = torch.load(c.PRIVATE/'fits'/unit['name']/'last.pt', weights_only=False)
    for key in ('model', 'optimizer', 'amp_scaler', 'rng'):
        _assert_recursive_equal(first_state[key], second_state[key])
    for key in ('optimizer_updates', 'optimizer_attempts', 'sample_presentations',
            'successful_sample_presentations', 'selected_update', 'source_validation'):
        assert first[key] == resumed[key]
    assert resumed['recovery_accounting']['recovery_materialization_steps'] == 1
    assert resumed['optimizer_updates'] == 4
    assert len(list((c.PRIVATE/'fits'/unit['name']/'steps').glob('*.json'))) == 4
