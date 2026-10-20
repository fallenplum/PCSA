"""Synthetic source-only contracts; no optimizer construction or updates."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_autonomous_capacity_baselines as run
import orchestrate_autonomous_capacity_baselines as orchestrate


def toy(n=3):
    history = np.tile(np.linspace(.9, .8, 100, dtype=np.float32), (n, 1))
    target = np.tile(np.linspace(.9, .1, 5000, dtype=np.float32), (n, 1))
    return dict(S=history.copy(), soh_encoded=history.copy(), z100=history[:, -1].copy(),
                target=target, mask=np.ones((n, 5000), dtype=bool),
                ids=np.asarray([f"synthetic-{i}" for i in range(n)]),
                domains=np.asarray(["A"] * (n - 1) + ["B"]))


def test_exact_registered_budgets_and_unique_ids():
    assert len(run.formal_units()) == 32
    assert len({u["unit_id"] for u in run.formal_units()}) == 32
    assert len(run.ridge_units()) == 20
    assert len({u["unit_id"] for u in run.ridge_units()}) == 20
    assert run.TRAINING_CONTRACT["device"] == "cpu"
    assert run.TRAINING_CONTRACT["amp"] is False


def test_source_role_rejects_inner_and_path_escape(tmp_path):
    task = run.TASKS[0]
    entry = {"train": {"path": f"{task}/train.npz"}, "inner": {"path": f"{task}/inner_prefix.npz"}}
    assert run.source_path(tmp_path, task, "train", entry) == (tmp_path / task / "train.npz").resolve()
    with pytest.raises(RuntimeError, match="TRAIN_VAL_ONLY"):
        run.source_path(tmp_path, task, "inner", entry)
    entry["train"]["path"] = "../escape/train.npz"
    with pytest.raises(RuntimeError, match="PATH_ESCAPE"):
        run.source_path(tmp_path, task, "train", entry)


def test_source_loader_decodes_only_soh_whitelist(tmp_path, monkeypatch):
    task = run.TASKS[0]
    path = tmp_path / task / "train.npz"
    arrays = toy()
    # The RAW member cannot be read with allow_pickle=False; it must stay unopened.
    run.save_npz(path, **arrays, RAW=np.asarray([{"must_not_decode": True}], dtype=object))
    lock = {"tasks": [dict(name=task, train=dict(path=f"{task}/train.npz", sha256=run.sha(path), count=3))]}
    decoded = []
    original = np.load
    class Spy:
        def __init__(self, archive):
            self.archive = archive
        def __enter__(self):
            return self
        def __exit__(self, *unused):
            self.archive.close()
        def __getitem__(self, key):
            decoded.append(key)
            assert key != "RAW"
            return self.archive[key]
    monkeypatch.setattr(run.np, "load", lambda *a, **k: Spy(original(*a, **k)))
    loaded = run.load_source(lock, task, "train", tmp_path)
    assert set(loaded) == set(run.ALLOWED_ARRAYS)
    assert decoded == list(run.ALLOWED_ARRAYS)


def test_source_anchor_and_nan_validation():
    values = toy()
    run.validate_source(values, 3)
    values["z100"][0] += .01
    with pytest.raises(RuntimeError, match="ANCHOR"):
        run.validate_source(values)
    values = toy()
    values["target"][0, 101] = np.nan
    values["mask"][0, 101] = False
    run.validate_source(values)
    values["mask"][0, 101] = True
    with pytest.raises(RuntimeError, match="SUPPORTED_SOURCE_TARGET"):
        run.validate_source(values)


def test_data_hash_checked_before_decode(tmp_path):
    task = run.TASKS[0]
    path = tmp_path / task / "train.npz"
    run.save_npz(path, **toy())
    lock = {"tasks": [dict(name=task, train=dict(path=f"{task}/train.npz", sha256="0" * 64, count=3))]}
    with pytest.raises(RuntimeError, match="CONTENT_HASH"):
        run.load_source(lock, task, "train", tmp_path)


def test_original_query_rounding_and_interpolation():
    q = run.query_positions().numpy()
    assert np.array_equal(run.query_indices(), np.rint(np.linspace(100, 4999, 128)).astype(np.int64))
    history = np.zeros((2, 100), dtype=np.float32)
    prediction = run.dense_from_queries(np.tile(q * np.float32(.001), (2, 1)), history)
    assert prediction.shape == (2, 5000)
    np.testing.assert_allclose(prediction[:, 100:], np.tile(np.arange(100, 5000) * .001, (2, 1)), atol=1e-6)
    assert not prediction[:, :100].any()


def test_functional_ols_is_anchored_no_clipping():
    values = toy(2)
    history = np.tile(np.arange(100, dtype=np.float32) * -.01 + 2, (2, 1))
    values["soh_encoded"] = history
    values["z100"] = history[:, -1].copy()
    q, slope = run.functional_queries(values, "ANCHORED_OLS")
    np.testing.assert_allclose(slope, -.01, atol=1e-8)
    np.testing.assert_allclose(q, values["z100"][:, None] - .01 * (run.query_positions().numpy() - 99), atol=1e-5)
    assert (q[:, -1] < 0).all()
    hold, zero = run.functional_queries(values, "ANCHOR_HOLD")
    assert np.array_equal(hold, np.repeat(values["z100"][:, None], 128, axis=1))
    assert not zero.any()


def test_metric_equal_domain_and_mse_decomposition():
    values = toy(3)
    values["target"][:] = 0.  # real capacity ratio .8, not a zero denominator.
    prediction = np.zeros_like(values["target"])
    prediction[0] = 1.
    prediction[1] = 1.
    prediction[2] = 3.
    summary, rows, valid = run.score_predictions(prediction, values)
    # A contributes .2, B .6: equal-domain MAE .4, not battery-micro 1/3.
    assert summary["full"]["mae"] == pytest.approx(.4)
    assert summary["full"]["mape"] == pytest.approx(50.)
    assert not valid[:, :100].any()
    assert summary["tau50"]["points"] == 3
    assert summary["near_100_150"]["points"] == 150
    for row in rows:
        if row["support"]:
            assert row["mse"] == pytest.approx(row["level_mse"] + row["residual_mse"] + row["cross_term"], abs=1e-12)


def test_zero_support_and_small_target_keep_original_mask():
    values = toy(2)
    values["target"][:, 100:150] = -4.  # real value zero, rejected by fixed >.01 rule.
    values["mask"][0, 500:] = False
    prediction = np.zeros_like(values["target"])
    summary, _, valid = run.score_predictions(prediction, values)
    assert summary["near_100_150"]["batteries"] == 0
    assert summary["near_100_150"]["mae"] is None
    assert not valid[:, 100:150].any()
    assert summary["500_5000"]["batteries"] == 1


def test_ridge_unpenalized_intercept_and_unsupported_fallback():
    values = toy(4)
    values["S"][:] = 0.
    values["z100"][:] = .7
    values["target"][:] = values["z100"][:, None] + 2.5
    values["mask"][:, run.query_indices()[-1]] = False
    coefficients, supports = run.fit_ridge(values, 10000.)
    np.testing.assert_allclose(coefficients[:-1, -1], 2.5, atol=1e-6)
    assert not coefficients[-1].any()
    assert supports[-1] == 0
    predicted = run.ridge_queries(values, coefficients)
    np.testing.assert_allclose(predicted[:, -1], values["z100"])


def test_ridge_matches_mean_loss_objective():
    values = toy(3)
    values["S"][:] = 0.
    x = np.asarray([-1., 0., 1.], dtype=np.float32)
    values["S"][:, 0] = x
    values["z100"][:] = .1
    values["target"][:] = (3 * x + 2 + .1)[:, None]
    coefficients, _ = run.fit_ridge(values, 1.)
    # sum(x*y)/(sum(x*x)+n*alpha) = 6/(2+3) = 1.2.
    assert coefficients[0, 0] == pytest.approx(1.2, abs=1e-6)
    assert coefficients[0, -1] == pytest.approx(2., abs=1e-6)


def test_failure_or_interrupted_attempt_cannot_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(run, "PRIVATE", tmp_path / "private")
    identifier = "synthetic-unit"
    directory, public, _ = run._begin(identifier, "frozen", {"kind": "NEURAL", "task": run.TASKS[0]})
    run._failure(public, "frozen", identifier, ValueError("private-path"), {"optimizer_updates": 2})
    with pytest.raises(RuntimeError, match="NO_AUTOMATIC_RETRY"):
        run._begin(identifier, "frozen", {})
    receipt = json.loads((public / "source_receipt.json").read_text())
    assert receipt["kind"] == "NEURAL"
    assert "private-path" not in (public / "source_receipt.json").read_text()
    assert receipt["attempt"]["optimizer_updates"] == 2


def test_public_filter_rejects_ids_stats_paths_and_weights(tmp_path):
    path = tmp_path / "receipt.json"
    run.jwrite(path, {"summary": {"mae": .01}, "private_artifact_sha256": {"selected.pt": "abc"}})
    orchestrate.validate_public_files(tmp_path, {"synthetic-private-id"})
    for payload in ({"battery_id": "synthetic-private-id"}, {"text": "synthetic-private-id"},
                    {"soh_std": .01}, {"path": "D:/private/file"}):
        run.jwrite(path, payload)
        with pytest.raises(RuntimeError):
            orchestrate.validate_public_files(tmp_path, {"synthetic-private-id"})
    path.unlink()
    (tmp_path / "selected.pt").write_bytes(b"private")
    with pytest.raises(RuntimeError, match="NONAGGREGATE"):
        orchestrate.validate_public_files(tmp_path, set())


def test_state_hash_roundtrip_includes_complex(tmp_path):
    state = {"real": torch.tensor([1., 2.]), "complex": torch.tensor([1 + 2j], dtype=torch.complex64)}
    path = tmp_path / "checkpoint.pt"
    run.save_torch(path, {"model_state": state})
    restored = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
    assert run.state_sha(restored) == run.state_sha(state)
    restored["complex"][0] += 1j
    assert run.state_sha(restored) != run.state_sha(state)


def test_scaler_stays_private_and_is_hash_bound(tmp_path):
    task = run.TASKS[0]
    path = tmp_path / task / "scaler.json"
    run.jwrite(path, {"fit_role": "train", "soh_std": .027})
    lock = {"tasks": [dict(name=task, scaler=dict(path=f"{task}/scaler.json", sha256=run.sha(path)))]}
    assert run.load_soh_std(lock, task, tmp_path) == .027
    run.jwrite(path, {"fit_role": "train", "soh_std": .04})
    with pytest.raises(RuntimeError, match="SCALER_HASH"):
        run.load_soh_std(lock, task, tmp_path)


@pytest.mark.parametrize("arm", run.ARMS)
def test_actual_model_evaluation_and_checkpoint_replay_without_updates(tmp_path, arm):
    torch.set_num_threads(1)
    values = toy(3)
    first = run.build_model(arm, 42, .03)
    assessed = run.evaluate_model(first, values)
    path = tmp_path / "selected.pt"
    run.save_torch(path, {"model_state": first.state_dict(), "state_sha256": run.state_sha(first)})
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    fresh = run.build_model(arm, 42, .03)
    fresh.load_state_dict(loaded["model_state"], strict=True)
    replayed = run.evaluate_model(fresh, values)
    assert run.state_sha(fresh) == loaded["state_sha256"]
    assert np.array_equal(assessed["queries"], replayed["queries"])
    assert np.array_equal(assessed["prediction"], replayed["prediction"])
    assert assessed["summary"] == replayed["summary"]
