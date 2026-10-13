import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.models.n34_info_dynamics import N34FixedRK4


def test_zero_vector_field_anchor_and_shape():
    field = torch.nn.Sequential(torch.nn.Linear(33, 32), torch.nn.Tanh())
    # Replace with a true zero field, avoiding learned numerical drift.
    class Zero(torch.nn.Module):
        def forward(self, x): return torch.zeros_like(x[..., :32])
    solver = N34FixedRK4(Zero(), steps=8)
    z0 = torch.randn(3, 32)
    q = torch.tensor([100.0, 200.0, 500.0])
    z = solver(z0, q)
    assert z.shape == (3, 3, 32)
    assert torch.allclose(z[:, 0], z0, atol=1e-7)
    assert torch.allclose(z, z0[:, None], atol=1e-7)


def test_rk4_linear_decay_converges():
    class Linear(torch.nn.Module):
        def forward(self, x): return -0.5 * x[:, :1]
    solver = N34FixedRK4(Linear(), steps=32, time_scale=1.0)
    z = solver(torch.ones(1, 1), torch.tensor([0.25, 0.5]))
    assert abs(float(z[0, -1, 0]) - 0.7788) < 0.002


def test_contract_constants():
    import json
    lock = json.loads((ROOT / "configs/N34_INFO_DYNAMICS_BATCH_LOCK.json").read_text(encoding="utf-8-sig"))
    assert lock["context_cycles"] == 100
    assert lock["horizon"] == 5000
    assert lock["query_count"] == 128
    assert lock["input_contract"]["anchor"] == "soh_prefix[99]"
    assert len(lock["cells"]["F"] + lock["cells"]["S"] + lock["cells"]["D"] + lock["cells"]["H"]) == 24
