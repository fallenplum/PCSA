import numpy as np
import pytest
import torch
from scripts.signal_only_4lodo_epo import train as t, common as c

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 1)
        self.dropout = torch.nn.Dropout(.1)

    def forward(self, raw, point_mask, path_features, path_mask):
        anchor = self.linear(self.dropout(raw[:, 0, 0, 0])).squeeze(-1)
        return {'queries': anchor[:, None].expand(-1, 128), 'anchor': anchor}

def _pack():
    rng = np.random.default_rng(14)
    raw = rng.normal(size=(7, 100, 2, 150, 3)).astype(np.float32)
    y = rng.normal(size=(7, 5000)).astype(np.float32) * .1
    mask = np.zeros_like(y, bool)
    mask[:, 100:] = True
    return dict(raw=raw, point_mask=np.ones(raw.shape[:-1], bool),
        path_features=np.zeros((7, 100, 2, 1, 16), np.float32),
        path_mask=np.ones((7, 100, 2, 1), bool), target_encoded=y, loss_mask=mask,
        score_mask=mask, domains=np.array(['a'] * 7), ids=np.arange(7).astype(str),
        anchor_label_encoded=y[:, 99], anchor_capacity_state=np.array([1, 1, 1, 3, 1, 1, 1]))

def test_masked_microbatch_gradient_matches_full_effective_batch():
    torch.manual_seed(22)
    x = torch.randn(7, 3)
    y = torch.randn(7, 5)
    mask = torch.rand(7, 5) > .4
    anchor = torch.randn(7)
    am = torch.tensor([1, 1, 0, 1, 0, 1, 1], dtype=torch.bool)
    a, b = torch.nn.Linear(3, 6), torch.nn.Linear(3, 6)
    b.load_state_dict(a.state_dict())
    output = a(x)
    full = torch.where(mask, (output[:, :5] - y).square(), 0.).sum() / mask.sum()
    full += torch.where(am, (output[:, 5] - anchor).square(), 0.).sum() / am.sum()
    full.backward()
    for start in range(0, 7, 2):
        oo = b(x[start:start + 2])
        loss = torch.where(mask[start:start + 2], (oo[:, :5] - y[start:start + 2]).square(), 0.).sum() / mask.sum()
        loss += torch.where(am[start:start + 2], (oo[:, 5] - anchor[start:start + 2]).square(), 0.).sum() / am.sum()
        loss.backward()
    for aa, bb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(aa.grad, bb.grad, atol=2e-7, rtol=1e-6)

@pytest.mark.parametrize('interruption_phase', ['epoch', 'batch'])
def test_checkpoint_resume_and_selected_replay(tmp_path, monkeypatch, interruption_phase):
    from scripts.signal_only_4lodo_epo import model
    def builder(arm, seed, device):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            result = Toy().to(device)
        return result, {'parameters': 4}
    monkeypatch.setattr(model, 'build', builder)
    monkeypatch.setattr(t, 'EPOCHS', 3)
    monkeypatch.setattr(t, 'PATIENCE', 3)
    monkeypatch.setattr(t, 'EFFECTIVE_BATCH', 4)
    monkeypatch.setattr(t, 'MICROBATCH', 2)
    pack = _pack()
    unit = dict(name='SYNTHETIC_B0_seed42', arm='B0', seed=42, fold='SYNTHETIC')
    for folder in ('straight', 'resumed'):
        monkeypatch.setattr(c, 'PRIVATE', tmp_path / folder / 'private')
        monkeypatch.setattr(c, 'PUBLIC', tmp_path / folder / 'public')
        if folder == 'resumed':
            def interruption(unit, row):
                if row['epoch'] == 1:
                    raise InterruptedError('synthetic_interruption')
            if interruption_phase == 'epoch':
                with pytest.raises(InterruptedError):
                    t.fit(unit, pack, pack, 'synthetic_lock', device='cpu', on_epoch=interruption)
            else:
                original_save = t.atomic_torch_save
                def batch_interruption(path, value):
                    original_save(path, value)
                    if value.get('phase') == 'BATCH_COMPLETE':
                        raise InterruptedError('synthetic_batch_interruption')
                monkeypatch.setattr(t, 'atomic_torch_save', batch_interruption)
                with pytest.raises(InterruptedError):
                    t.fit(unit, pack, pack, 'synthetic_lock', device='cpu')
                monkeypatch.setattr(t, 'atomic_torch_save', original_save)
        receipt = t.fit(unit, pack, pack, 'synthetic_lock', device='cpu')
        assert receipt['optimizer_updates'] == 6
        saved = torch.load(c.PRIVATE / 'fits' / unit['name'] / 'last.pt', weights_only=False)
        if folder == 'straight':
            baseline = saved
        else:
            for key in baseline['model']:
                torch.testing.assert_close(baseline['model'][key], saved['model'][key], atol=0., rtol=0.)
        old = t.fit(unit, pack, pack, 'synthetic_lock', device='cpu')
        assert old['selected_checkpoint_sha256'] == receipt['selected_checkpoint_sha256']
