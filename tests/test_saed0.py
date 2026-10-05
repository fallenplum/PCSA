from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_t1_target_coordinate_matched as t1  # noqa: E402,F401
import run_saed0 as saed  # noqa: E402
from src.models.n1_history_query import N1HistoryQueryModel  # noqa: E402
from src.models.saed0 import SAEDM1Model  # noqa: E402


def test_saed0_reference_and_query_contract():
    data, split_path = saed.n1.fold_data("HUST")[1:]
    train = np.flatnonzero(data["split"].astype(str) == "train")
    stats = saed.n1.fit_stats(data, train)
    ds = saed.SAEDDataset(data, train[:2], stats, "N1A-V4_SOH_RAW")
    row = ds[0]
    assert row["curves"].shape == (100, 4, 300)
    assert float(row["anchor_soh"]) == float(data["soh_input"][train[0], 99])
    _, _, _, _, _, _, global_reference = saed.fold_setup("HUST")
    assert np.isfinite(global_reference).all()
    assert saed.QUERY_INDICES[0] == 100
    assert saed.CONTEXT == 100


def test_saed0_zero_gate_matches_a0():
    torch.manual_seed(20261005)
    model = SAEDM1Model(reference_mode="self", dropout=0.0)
    base = N1HistoryQueryModel("N1-C0_DIRECT", dropout=0.0)
    from src.models.saed0.model import copy_base_state
    copy_base_state(base, model)
    curves = torch.randn(2, 100, 4, 300)
    physical = torch.randn(2, 100, 3)
    mask = torch.ones(2, 100, dtype=torch.bool)
    model.eval(); base.eval()
    with torch.no_grad():
        saed_out = model(curves, physical, mask).trajectory_queries
        base_out = base(curves, physical, mask).trajectory_queries
    assert torch.max(torch.abs(saed_out - base_out)).item() < 1e-7
    assert float(model.relative_gate) == 0.0


def test_saed0_self_and_global_parameter_counts_match():
    self_model = SAEDM1Model(reference_mode="self")
    global_model = SAEDM1Model(reference_mode="global")
    assert sum(p.numel() for p in self_model.parameters()) == sum(p.numel() for p in global_model.parameters())
