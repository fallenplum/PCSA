from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_saed1 as s  # noqa: E402
from src.models.saed1 import SAED1Model  # noqa: E402


def _hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def test_saed1_matching_and_no_aux_dropout():
    hashes = []
    counts = []
    for _ in s.CELLS:
        s.set_seed(2024)
        model = SAED1Model()
        hashes.append(_hash(model)); counts.append(sum(p.numel() for p in model.parameters()))
        assert all(not isinstance(module, torch.nn.Dropout) for branch in (model.phenotype_encoder, model.evolution_encoder, model.evolution_temporal, model.interaction, model.horizon_embedding, model.correction_head) for module in branch.modules())
    assert len(set(hashes)) == 1
    assert len(set(counts)) == 1


def test_saed1_zero_gate_and_first_future_query():
    s.set_seed(2024)
    model = SAED1Model(dropout=0.0).eval()
    curves = torch.randn(2, 100, 4, 300)
    physical = torch.randn(2, 100, 3)
    mask = torch.ones(2, 100, dtype=torch.bool)
    coord = torch.linspace(0, 1, 300).view(1, 1, 300).expand(2, -1, -1)
    evo_coord = coord.unsqueeze(1).expand(2, 100, -1, -1)
    with torch.no_grad():
        output = model(curves, physical, mask, torch.randn(2, 3, 300), coord, torch.randn(2, 100, 3, 300), evo_coord)
        base = model.base(curves, physical, mask).trajectory_queries
    assert torch.max(torch.abs(output.trajectory_queries - base)).item() < 1e-7
    assert int(s.QUERY_INDICES[0]) == 100
    assert s.CONTEXT == 100


def test_saed1_algebra_identity_on_v_i_q():
    _corpus, data, _split, train, _val, stats, global_ref = s.fold_setup("HUST")
    x = (data["cycle_curve_data"].astype(np.float32)[:, :, :3, :] - stats["curve_mean"][:3][None, None, :, None]) / stats["curve_std"][:3][None, None, :, None]
    ref = x[:, :5].mean(axis=1)
    error = (x - global_ref[None, None]) - ((ref - global_ref[None])[..., None, :, :] + (x - ref[:, None]))
    assert np.max(np.abs(error)) < 1e-5
    assert len(train) > 0


def test_saed1_base_input_is_exact_n1a_v4_soh_raw():
    """The wrapped base stream must equal the locked T1/N1A-V4 stream."""
    _corpus, data, _split, train, _val, stats, global_ref = s.fold_setup("HUST")
    index = train[: min(3, len(train))]
    reference = s.n1a.AttributionDataset(data, index, stats, "N1A-V4_SOH_RAW")
    wrapped = s.SAED1Dataset(data, index, stats, global_ref, "P0_RAW_AUX_CONTROL")
    for pos in range(len(index)):
        expected = reference[pos]
        actual = wrapped[pos]
        assert torch.equal(actual["curves"], expected["curves"])
        assert torch.equal(actual["physical"], expected["physical"])
        assert torch.equal(actual["cycle_mask"], expected["cycle_mask"])
        assert torch.all(actual["physical"][:, 1:] == 0)
        assert actual["curves"].shape[0] == s.CONTEXT
        assert actual["physical"].shape[0] == s.CONTEXT


def test_saed1_auxiliary_transforms_are_source_only_and_p2_zeroes_phenotype():
    _corpus, data, _split, train, val, stats, global_ref = s.fold_setup("HUST")
    train_ds = s.SAED1Dataset(data, train[:1], stats, global_ref, "P2_SELF_RELATIVE_CONTROL")
    val_ds = s.SAED1Dataset(data, val[:1], stats, global_ref, "P2_SELF_RELATIVE_CONTROL")
    assert torch.equal(train_ds[0]["phenotype_input"], torch.zeros_like(train_ds[0]["phenotype_input"]))
    assert torch.equal(val_ds[0]["phenotype_input"], torch.zeros_like(val_ds[0]["phenotype_input"]))
    assert train_ds[0]["phenotype_input"].shape == (3, 300)
    assert train_ds[0]["evolution_input"].shape[0] == s.CONTEXT
