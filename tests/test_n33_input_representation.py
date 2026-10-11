"""N33 representation and position-control tests."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import run_n7_pretraining_audit as n7
from src.models.n33_input_representation import N33InputRepresentationModel, N33PatchEncoder


def _inputs():
    torch.manual_seed(33)
    curves = torch.randn(2, 100, 4, 300)
    curves[:, :, 3] = torch.linspace(0.0, 1.0, 300)
    return curves, torch.randn(2, 100, 3), torch.ones(2, 100, dtype=torch.bool), torch.randn(2)


def test_all_cells_initially_match_sadt():
    curves, physical, mask, anchor = _inputs()
    base = n7.build_base(torch.device("cpu")).eval()
    cells = ["B0_SADT", "M0_NULL_POS", "C1_ABS_POS", "C2_ABS_NOPOS", "C3_DELTA_POS", "C4_DELTA_NOPOS"]
    models = {cell: N33InputRepresentationModel(cell, copy.deepcopy(base)).eval() for cell in cells}
    reference = models["B0_SADT"](curves, physical, mask, anchor)[0]
    for model in models.values():
        output, _ = model(curves, physical, mask, anchor)
        assert float((output - reference).abs().max()) <= 1e-7


def test_no_position_is_patch_permutation_invariant():
    torch.manual_seed(7)
    curves = torch.randn(2, 100, 3, 300)
    permuted = curves.reshape(2, 100, 3, 15, 20).permute(0, 1, 3, 2, 4)
    permuted = permuted[:, :, torch.arange(14, -1, -1)].permute(0, 1, 3, 2, 4).reshape(2, 100, 3, 300)
    pos = N33PatchEncoder("pos").eval()
    no_pos = N33PatchEncoder("none").eval()
    no_pos.load_state_dict(pos.state_dict())
    assert float((no_pos.hidden_representation(curves) - no_pos.hidden_representation(permuted)).abs().max()) <= 1e-6
    assert float((pos.hidden_representation(curves) - pos.hidden_representation(permuted)).abs().max()) > 1e-8


def test_delta_public_shift_and_equal_capacity():
    curves, _, mask, _ = _inputs()
    base = n7.build_base(torch.device("cpu"))
    model = N33InputRepresentationModel("C3_DELTA_POS", base)
    shifted = curves.clone(); shifted[:, :, :3] += 0.37
    assert float((model._delta_input(curves, mask) - model._delta_input(shifted, mask)).abs().max()) <= 1e-6
    candidates = ["M0_NULL_POS", "C1_ABS_POS", "C2_ABS_NOPOS", "C3_DELTA_POS", "C4_DELTA_NOPOS"]
    counts = []
    for cell in candidates:
        counts.append(sum(p.numel() for p in N33InputRepresentationModel(cell, copy.deepcopy(base)).parameters()))
    assert len(set(counts)) == 1
