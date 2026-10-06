from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_saed1 as base  # noqa: E402
import run_saed1_causal_ablation as run  # noqa: E402


def test_causal_cell_stream_contract():
    _corpus, data, _split, train, val, stats, global_ref = base.fold_setup("HUST")
    indices = train[:1]
    rows = {cell: run.CausalDataset(data, indices, stats, global_ref, cell)[0] for cell in run.CELLS}
    assert torch.all(rows["C0_ZERO_ZERO"]["phenotype_input"] == 0)
    assert torch.all(rows["C0_ZERO_ZERO"]["evolution_input"] == 0)
    assert torch.any(rows["C1_R_ZERO"]["phenotype_input"] != 0)
    assert torch.all(rows["C1_R_ZERO"]["evolution_input"] == 0)
    assert torch.all(rows["C2_ZERO_X"]["phenotype_input"] == 0)
    assert torch.any(rows["C2_ZERO_X"]["evolution_input"] != 0)
    assert torch.any(rows["C3_R_X"]["phenotype_input"] != 0)
    assert torch.any(rows["C3_R_X"]["evolution_input"] != 0)
    assert torch.equal(rows["C0_ZERO_ZERO"]["curves"], rows["C3_R_X"]["curves"])
    assert torch.equal(rows["C0_ZERO_ZERO"]["physical"], rows["C3_R_X"]["physical"])
