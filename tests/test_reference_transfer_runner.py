"""Synthetic runner invariants; no predictor fitting or optimizer step."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/run_reference_transfer.py"
SPEC = importlib.util.spec_from_file_location("reference_transfer_runner_tested", PATH)
r = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)


def test_masked_nan_loss_denominator_and_gradients_without_optimizer():
    prediction = torch.zeros(2, 128, requires_grad=True)
    target = torch.full((2, 128), float("nan"))
    mask = torch.zeros(2, 128, dtype=torch.bool)
    target[0, :2] = torch.tensor([2., 4.]); mask[0, :2] = True
    loss, squared, count = r.masked_query_mse(prediction, target, mask)
    assert count == 2 and squared.item() == 20 and loss.item() == 10
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[0, :2].tolist() == [-2., -4.]
    assert (prediction.grad[~mask] == 0).all()


def test_empty_supervision_requests_no_step():
    p = torch.zeros(1, 128, requires_grad=True)
    assert r.masked_query_mse(p, torch.full_like(p, float("nan")), torch.zeros_like(p, dtype=torch.bool)) == (None, None, 0)


def test_shared_epoch_shuffle_uses_only_explicit_generator():
    a = torch.Generator().manual_seed(42); b = torch.Generator().manual_seed(42)
    for _ in range(3):
        x, dx = r.epoch_order(a, 37); y, dy = r.epoch_order(b, 37)
        assert torch.equal(x, y) and dx == dy and len(set(x.tolist())) == 37


def test_same_graph_initialization_and_strong_history_head():
    identities = [r.c.initial_identity(group, 42) for group in ("H", "HM", "HMR")]
    assert identities[0] == identities[1] == identities[2]
    strong = r.c.initial_identity("H_STRONG", 42)
    assert identities[0]["parameters"] == 93345 and strong["parameters"] == 93355
    assert strong["head_sha256"] == identities[0]["head_sha256"]


def test_unscored_prediction_anchor_once_and_label_api_rejected():
    model = r.c.build_model(400, 42)
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
    values = {"S": np.zeros((2, 400), np.float32), "z100": np.array([2., 3.], np.float32),
              "soh_encoded": np.ones((2, 100), np.float32)}
    query, dense = r.predict_neural(model, values)
    assert np.array_equal(query, np.repeat(values["z100"][:, None], 128, 1))
    assert np.array_equal(dense[:, :100], values["soh_encoded"])
    assert np.array_equal(dense[:, 100:], np.repeat(values["z100"][:, None], 4900, 1))
    with pytest.raises(RuntimeError, match="MUST_NOT_RECEIVE_TARGETS"):
        r.predict_neural(model, {**values, "target": np.zeros((2, 5000))})


def test_nonzero_reference_has_actual_output_and_gradient_path():
    model = r.c.build_model(400, 42)
    x = torch.zeros(2, 400, requires_grad=True)
    a = model(x, torch.zeros(2))
    changed = torch.cat((torch.zeros(2, 310), torch.ones(2, 90)), 1)
    b = model(changed, torch.zeros(2))
    assert not torch.equal(a, b)
    a.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad[:, 310:]) > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_saved_held_artifact_has_no_target_or_mask(tmp_path):
    values = {"ids": np.array(["synthetic"]), "domains": np.array(["synthetic_domain"]), "z100": np.zeros(1, np.float32)}
    r.save_held(np.zeros((1, 128), np.float32), np.zeros((1, 5000), np.float32), values, tmp_path)
    with np.load(tmp_path / "held_predictions.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {"queries", "prediction", "ids", "domains", "anchor_encoded", "query_positions"}


def test_mock_ridge_grid_counts_five_without_hidden_refit_or_held_scoring(tmp_path, monkeypatch):
    unit = {"unit_id": "F001__RIDGE_GRID", "kind": "RIDGE_GRID", "group": "H"}
    monkeypatch.setattr(r.c, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(r.c, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(r.c, "units", lambda: [unit])
    def values(prefix, role):
        return {"S": np.zeros((2, 100), np.float32), "soh_encoded": np.ones((2, 100), np.float32),
                "z100": np.ones(2, np.float32), "target": np.zeros((2, 5000), np.float32),
                "mask": np.ones((2, 5000), bool), "ids": np.array([prefix+"a", prefix+"b"]),
                "domains": np.array(["fake_domain", "fake_domain"]), "role": role}
    train, selection = values("train", "source-train"), values("val", "source-val")
    held = values("held", "source-held-inputs"); del held["target"]; del held["mask"]
    monkeypatch.setattr(r.c, "load_unit_data", lambda *args: (train, selection))
    monkeypatch.setattr(r.c, "load_held_inputs", lambda *args: held)
    calls = []
    def fake_fit(data, alpha):
        assert data is train
        calls.append(alpha)
        coefficients = np.zeros((128, 101), np.float64)
        coefficients[:, -1] = -1 if alpha <= .01 else 0
        return coefficients, np.full(128, 2, np.int64)
    monkeypatch.setattr(r.c.old, "fit_ridge", fake_fit)
    result = r.train_ridge_grid(unit, {}, "fake_lock")
    assert calls == list(r.c.RIDGE_ALPHAS) and len(calls) == 5
    assert result["attempt"]["formal_fit_attempts"] == result["attempt"]["completed_formal_fits"] == 5
    assert result["attempt"]["optimizer_updates"] == 0 and result["selected_alpha"] == 1e-4
    with np.load(r.c.private_run(unit) / "held_predictions.npz", allow_pickle=False) as pack:
        assert "target" not in pack.files and "mask" not in pack.files
    # This is a mocked state-machine test: no linear system/predictor was fit.
    assert r.train_ridge_grid(unit, {}, "fake_lock")["selected_alpha"] == 1e-4 and len(calls) == 5


@pytest.mark.parametrize("count,expected", [(416, True), (415, False)])
def test_completion_barrier_requires_all_formal_fits(tmp_path, monkeypatch, count, expected):
    monkeypatch.setattr(r.c, "PUBLIC", tmp_path)
    fake_units = [{"unit_id": f"fake{i}"} for i in range(288)]
    monkeypatch.setattr(r.c, "units", lambda: fake_units)
    monkeypatch.setattr(r.c, "receipt_path", lambda unit: tmp_path / unit["unit_id"] / "source_receipt.json")
    monkeypatch.setattr(r.c, "sha", lambda path: "0"*64)
    def receipt(unit, lock_sha):
        n = fake_units.index(unit)
        fits = 5 if n < 32 else 1
        if n == 287: fits += count-416
        return {"attempt": {"completed_formal_fits": fits}, "private_artifact_sha256": {"held_predictions.npz": "1"*64}}
    monkeypatch.setattr(r, "checked_receipt", receipt)
    if expected:
        assert r.completion_barrier({}, "a"*64)["completed_formal_fits"] == 416
    else:
        with pytest.raises(RuntimeError, match="EXACT_416"):
            r.completion_barrier({}, "a"*64)
