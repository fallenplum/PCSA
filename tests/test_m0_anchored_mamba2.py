"""Actual M0 contract tests; CUDA/official-Mamba tests fail closed in preflight."""
import importlib.util
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.models.m0_anchored_mamba2.model import M0Model, OfficialResidualMamba2, masked_future_mse, query_indices, validate_mask
from src.models.n1_history_query.model import N1HistoryQueryModel
from scripts.m0_common import SourceDataset, fit_stats, module_hash, set_seed

torch.set_num_threads(4)


def inputs(device="cpu"):
    return (torch.randn(2, 100, 4, 300, device=device), torch.randn(2, 100, 3, device=device),
            torch.ones(2, 100, dtype=torch.bool, device=device), torch.arange(100, device=device).float().repeat(2, 1))


def test_off_by_one_anchor_and_future():
    set_seed(2024); m = M0Model("R0").eval()
    for p in m.core.direct_head.parameters(): p.data.zero_()
    x = inputs(); x[3][:, 98] = -444; x[3][:, 99] = 999
    assert torch.equal(m(*x).trajectory_queries, torch.full((2, 128), 999.))
    grid = query_indices()
    assert grid[0] == 100 and grid[-1] == 4999
    target = torch.arange(5000).reshape(1, -1)
    assert target[:, grid][0, 0] == 100  # physical cycle 101, index 100


def test_future_sentinel_invariance():
    set_seed(2024); model = M0Model("R0").eval(); x = inputs()
    future = torch.randn(2, 5000)
    before = model(*x).trajectory_queries
    future[:, 100:] = torch.randn_like(future[:, 100:]) * 99999
    assert torch.equal(before, model(*x).trajectory_queries)


@pytest.mark.parametrize("variant", ["R0", "R1", "R2"])
def test_same_shared_init(variant):
    if variant != "R0" and importlib.util.find_spec("mamba_ssm") is None: pytest.skip("official dependency missing")
    set_seed(2024); base = M0Model("R0")
    set_seed(2024); candidate = M0Model(variant)
    for name in ("cycle_encoder", "direct_head"):
        assert module_hash(getattr(base.core, name)) == module_hash(getattr(candidate.core, name))
    assert torch.equal(base.query_positions, candidate.query_positions)
    assert torch.count_nonzero(candidate.core.position) == 0


def test_R0_exact_original_graph_replay():
    set_seed(2024); original = N1HistoryQueryModel("N1-C0_DIRECT").eval()
    set_seed(2024); current = M0Model("R0").eval()
    assert module_hash(original) == module_hash(current.core)
    x = inputs()
    expected = original(*x[:3]).trajectory_queries + x[3][:, 99, None]
    assert torch.equal(expected, current(*x).trajectory_queries)


def test_stats_source_train_only():
    rng = np.random.default_rng(13)
    data = {"cycle_curve_data": rng.normal(size=(4, 100, 4, 300)).astype(np.float32),
            "soh_input": rng.normal(size=(4, 100)).astype(np.float32),
            "cycle_features": rng.normal(size=(4, 100, 2)).astype(np.float32)}
    before = fit_stats(data, np.array([0, 1]))
    for v in data.values(): v[2:] = 1e10
    after = fit_stats(data, np.array([0, 1]))
    assert all(np.array_equal(before[k], after[k]) for k in before)


def test_source_loader_seals_synthetic_target(tmp_path, monkeypatch):
    import scripts.m0_common as common
    root = tmp_path / "canonical"; (root / "splits/li_lodo").mkdir(parents=True)
    from scripts.m0_common import write_json
    write_json(root / "splits/li_lodo/HUST.json", {"train": ["source_a"], "val": ["source_b"], "test": ["sealed_c"]})
    np.savez(root / "corpus.npz", battery_id=np.array(["source_a", "source_b", "sealed_c"]),
        canonical_dataset_id=np.array(["RWTH", "MATR", "HUST"]), chemistry=np.array(["Li-ion"] * 3),
        cycle_curve_data=np.ones((3, 100, 4, 300)), cycle_attn_mask=np.ones((3, 100)),
        soh_input=np.ones((3, 100)), cycle_features=np.ones((3, 100, 2)),
        soh_trajectory=np.ones((3, 5000)), trajectory_mask=np.ones((3, 5000)), eol_index=np.full(3, -99999))
    monkeypatch.setattr(common, "data_root", lambda: root)
    data, train, val, stats, lineage = common.load_fold("HUST")
    assert set(data["battery_id"]) == {"source_a", "source_b"}
    assert not (set(train) & set(val))
    assert not data["trajectory_mask"][:, :100].any()
    assert data["trajectory_mask"][:, 100:].all()
    assert lineage["eol_column_loaded"] is False


def test_partial_has_no_completion(tmp_path):
    from scripts.m0_common import verify_complete, write_json
    write_json(tmp_path / "run_manifest.json", {"status": "PARTIAL"})
    with pytest.raises(FileNotFoundError): verify_complete(tmp_path)


def test_completion_hash_detects_corruption(tmp_path):
    from scripts.m0_common import verify_complete, write_json, sha
    artifact = tmp_path / "validation_metrics.json"; write_json(artifact, {"sentinel": 1})
    write_json(tmp_path / "COMPLETE.json", {"status": "COMPLETE", "artifact_sha256": {artifact.name: sha(artifact)}})
    write_json(artifact, {"sentinel": 2})
    with pytest.raises(RuntimeError, match="hash mismatch"): verify_complete(tmp_path)


def test_metrics_exclude_observed_sentinels():
    from scripts.m0_common import metric_rows
    target = np.zeros((1, 5000)); pred = np.zeros_like(target); mask = np.ones_like(target, dtype=bool)
    before = metric_rows(pred, target, mask, ["synthetic"], ["source"])
    pred[:, :100] = 1e10
    assert metric_rows(pred, target, mask, ["synthetic"], ["source"]) == before


def test_dataset_anchor_raw_and_cf_off():
    data = {"cycle_curve_data": np.ones((1, 100, 4, 300)), "soh_input": np.arange(100).reshape(1, 100),
            "cycle_features": np.ones((1, 100, 2)), "cycle_attn_mask": np.ones((1, 100)),
            "soh_trajectory": np.ones((1, 5000)), "trajectory_mask": np.ones((1, 5000)),
            "battery_id": np.array(["synthetic"]), "canonical_dataset_id": np.array(["source"])}
    stats = fit_stats(data, np.array([0])); row = SourceDataset(data, [0], stats)[0]
    assert row["soh_prefix"][99] == 99
    assert torch.count_nonzero(row["physical"][:, 1:]) == 0


def test_official_import_hard_failure():
    with patch("src.models.m0_anchored_mamba2.model.importlib.import_module", side_effect=ImportError("sentinel")):
        with pytest.raises(RuntimeError, match="no fallback"): OfficialResidualMamba2()


def test_non_contiguous_and_empty_masks_fail():
    for mask in (torch.zeros(2, 100, dtype=torch.bool), torch.tensor([[True, False, True]])):
        with pytest.raises(ValueError): validate_mask(mask)


@pytest.mark.parametrize("variant", ["R0", "R1", "R2", "R3"])
def test_cuda_shapes_gradients_and_padding(variant):
    if not torch.cuda.is_available(): pytest.skip("CUDA unavailable")
    if variant != "R0" and importlib.util.find_spec("mamba_ssm") is None: pytest.skip("official dependency missing")
    device = "cuda"; set_seed(2024)
    model = M0Model(variant, {"expand": 2, "d_state": 128}).to(device)
    x = inputs(device); output = model(*x)
    assert output.trajectory_queries.shape == (2, 128)
    assert model.full_trajectory(output).shape == (2, 5000)
    loss = masked_future_mse(output.trajectory_queries, torch.randn(2, 128, device=device), torch.ones(2, 128, dtype=torch.bool, device=device))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    if variant != "R0":
        from mamba_ssm.modules.block import Block
        assert all(isinstance(b, Block) for b in model.mamba.blocks)
        assert len(model.mamba.blocks) == 4
        assert all(b.mixer.use_mem_eff_path for b in model.mamba.blocks)
    model.eval(); x[2][:, 75:] = False
    with torch.no_grad():
        a = model.encode_history(*x[:3])[:, :75]
        x[0][:, 75:] = 100000; x[1][:, 75:] = -100000
        b = model.encode_history(*x[:3])[:, :75]
    assert torch.allclose(a, b, atol=1e-6, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_float32_masked_reduction(dtype):
    pred = torch.full((32, 128), 200., dtype=dtype, requires_grad=True)
    target = torch.zeros_like(pred); mask = torch.ones_like(pred, dtype=torch.bool)
    loss = masked_future_mse(pred, target, mask)
    assert loss.dtype == torch.float32 and float(loss.detach()) == 40000
    loss.backward(); assert torch.isfinite(pred.grad).all()
    target[:, 64:] = float("nan"); mask[:, 64:] = False
    assert torch.isfinite(masked_future_mse(pred, target, mask))


@pytest.mark.parametrize("variant", ["R0", "R1", "R2"])
def test_amp_forward_backward_finite(variant):
    if not torch.cuda.is_available(): pytest.skip("CUDA unavailable")
    if variant != "R0" and importlib.util.find_spec("mamba_ssm") is None: pytest.skip("official dependency missing")
    set_seed(2024); model = M0Model(variant).cuda(); x = inputs("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(*x)
        loss = masked_future_mse(output.trajectory_queries, torch.zeros(2, 128, device="cuda"), torch.ones(2, 128, dtype=torch.bool, device="cuda"))
    loss.backward()
    assert torch.isfinite(output.trajectory_queries).all() and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
