"""Small deterministic N32 structural tests used by the P0.5 gate."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import run_n7_pretraining_audit as n7
import run_n32_local_cycle_attribution as n32
from src.models.n32_local_cycle import LocalPatchCycleEncoder, N32LocalCycleModel


def _inputs():
    torch.manual_seed(2024)
    curves = torch.randn(2, 100, 4, 300)
    curves[:, :, 3] = torch.linspace(0.0, 1.0, 300)
    return curves, torch.randn(2, 100, 3), torch.ones(2, 100, dtype=torch.bool), torch.randn(2)


def test_initial_equivalence_all_cells():
    curves, physical, mask, anchor = _inputs()
    base = n7.build_base(torch.device("cpu")).eval()
    models = {cell: N32LocalCycleModel(cell, copy.deepcopy(base)).eval() for cell in n32.CELLS}
    reference = models["B0_SADT"](curves, physical, mask, anchor)[0]
    for model in models.values():
        output, _ = model(curves, physical, mask, anchor)
        assert float((output - reference).abs().max()) <= 1e-7


def test_delta_public_shift_cancels():
    curves, _, mask, _ = _inputs()
    base = n7.build_base(torch.device("cpu"))
    model = N32LocalCycleModel("C3_DELTA_K1", base)
    shifted = curves.clone(); shifted[:, :, :3] += 0.37
    assert float((model._delta_input(curves, mask) - model._delta_input(shifted, mask)).abs().max()) <= 1e-6


def test_cycle_mixer_radius():
    torch.manual_seed(7)
    z = torch.randn(1, 100, 15, 32); shifted = z.clone(); shifted[:, 0] += 5.0
    seq = z.permute(0, 2, 3, 1).reshape(15, 32, 100)
    seq_shifted = shifted.permute(0, 2, 3, 1).reshape(15, 32, 100)
    k1 = LocalPatchCycleEncoder(1); k5 = LocalPatchCycleEncoder(5)
    assert float((k1.cycle_mixer(seq)[:, :, 2] - k1.cycle_mixer(seq_shifted)[:, :, 2]).abs().max()) <= 1e-6
    assert float((k5.cycle_mixer(seq)[:, :, 2] - k5.cycle_mixer(seq_shifted)[:, :, 2]).abs().max()) > 1e-8

