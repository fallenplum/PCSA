"""Artificial training-core acceptance. Never imports any data product/runner.

The single test named exactly_three_tiny_fits performs one Ridge, one ET, and
one two-update MLP fit. Independent reviews should exclude that test to avoid
spending the synthetic budget twice; all other cases are pure guards/math.
"""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


SPEC = importlib.util.spec_from_file_location(
    "eis_training_core_acceptance",
    Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/eis_strong_baseline_training.py",
)
q = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = q
SPEC.loader.exec_module(q)


def test_macro_cell_weighting_is_not_row_weighting():
    cells = np.array([0, 0, 1], dtype=np.int64)
    weights = q.cell_row_weights(cells)
    np.testing.assert_allclose(weights, [.75, .75, 1.5], rtol=0, atol=0)
    errors = np.array([1., 1., 3.])
    assert np.mean(weights * errors ** 2) == 5.
    assert q.macro_cell_mae(np.zeros(3), errors, cells) == 70.
    # Batches of two and one retain their global weights, without ratio bias.
    first = q.weighted_batch_mse(torch.tensor(errors[:2]), torch.tensor(weights[:2]))
    last = q.weighted_batch_mse(torch.tensor(errors[2:]), torch.tensor(weights[2:]))
    assert (first.item() * 2 + last.item()) / 3 == 5.


def test_ceil_median_uses_upward_half_rounding():
    assert q.ceil_median_epoch([2, 3]) == 3
    assert q.ceil_median_epoch([3, 2]) == 3
    assert q.ceil_median_epoch([100, 100]) == 100
    with pytest.raises(ValueError):
        q.ceil_median_epoch([1])


def test_mlp_same_seed_zero_head_parameter_count_and_rng_preserved():
    rng_before = torch.get_rng_state().clone()
    a, b = q.make_mlp(7, 42), q.make_mlp(7, 42)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert q.state_dict_sha256(a) == q.state_dict_sha256(b)
    assert q.state_dict_sha256(a) != q.state_dict_sha256(q.make_mlp(7, 3407))
    assert sum(p.numel() for p in a.parameters()) == 128 * 7 + 8449
    with torch.no_grad():
        np.testing.assert_array_equal(a(torch.ones(3, 7)).numpy(), np.zeros(3))


def test_zero_head_has_expected_delayed_upstream_gradient_without_optimizer():
    model = q.make_mlp(3, 42)
    X = torch.tensor([[1., 2., 3.], [3., 2., 1.]])
    (model(X) - 1).square().mean().backward()
    assert model.net[-1].weight.grad.abs().sum() > 0
    assert model.net[0].weight.grad.abs().sum() == 0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.net[-1].weight.fill_(.01)
    (model(X) - 1).square().mean().backward()
    assert model.net[0].weight.grad.abs().sum() > 0


def test_overlap_is_rejected_before_estimator_construction(monkeypatch):
    monkeypatch.setattr(q, "Ridge", lambda *a, **kw: pytest.fail("constructed before role check"))
    X, y, cells = np.ones((2, 2)), np.zeros(2), np.array([0, 1])
    with pytest.raises(ValueError, match="overlap"):
        q.fit_model(q.FitSpec("RIDGE", alpha=.1), X, y, cells, q.ValidationData(X, y, cells))


@pytest.mark.parametrize("bad", ["empty", "nonfinite", "bad_cells"])
def test_invalid_processed_support_rejected_before_any_fit(monkeypatch, bad):
    monkeypatch.setattr(q, "Ridge", lambda *a, **kw: pytest.fail("constructed for invalid support"))
    X, y, cells = np.ones((2, 2)), np.zeros(2), np.array([0, 1])
    if bad == "empty":
        X, y, cells = X[:0], y[:0], cells[:0]
    elif bad == "nonfinite":
        y[0] = np.nan
    else:
        cells = np.array([0., 1.])
    with pytest.raises(ValueError):
        q.fit_model(q.FitSpec("RIDGE", alpha=.1), X, y, cells)


def test_registered_candidates_and_final_epoch_role_guards():
    with pytest.raises(ValueError):
        q.FitSpec("ET", min_leaf=2).validate()
    with pytest.raises(ValueError):
        q.FitSpec("RIDGE", alpha=1.).validate()
    X, y, cells = np.ones((2, 2)), np.zeros(2), np.array([0, 1])
    with pytest.raises(ValueError, match="XOR"):
        q.fit_model(q.FitSpec("MLP", seed=42), X, y, cells)
    with pytest.raises(ValueError, match="epoch budgets"):
        q.fit_model(q.FitSpec("ET", min_leaf=1), X, y, cells, fixed_epochs=1)


def test_exactly_three_tiny_fits_two_optimizer_updates_and_checkpoint_replay(tmp_path):
    """The only estimator fits/optimizer updates in this entire test module."""
    X = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], dtype=np.float32)
    X.setflags(write=False)
    y, cells = np.array([.1, .3, .2, .5]), np.array([0, 0, 1, 1])
    valid_cells = np.array([2, 2, 3, 3])
    accounting = {"RIDGE_fits": 0, "ET_fits": 0, "MLP_fits": 0, "optimizer_updates": 0}
    for spec in [q.FitSpec("RIDGE", alpha=.1), q.FitSpec("ET", min_leaf=1)]:
        fit = q.fit_model(spec, X, y, cells, q.ValidationData(X, y, valid_cells))
        accounting[spec.family + "_fits"] += 1
        directory = tmp_path / spec.family
        q.save_model(fit, directory)
        restored = q.load_model(directory)
        np.testing.assert_array_equal(q.predict_model(fit, X), q.predict_model(restored, X))
        assert restored.metadata == fit.metadata
        assert fit.metadata["optimizer_updates"] == 0
        if spec.family == "ET":
            assert fit.model.max_features == 1.0 and type(fit.model.max_features) is float
            assert fit.model.n_estimators == 300 and fit.model.n_jobs == 1
        else:
            assert fit.model.solver == "cholesky"

    # Negative validation targets oppose positive training targets. The second
    # update worsens validation, exercising restoration of the earlier state.
    zeros = np.zeros((4, 2), dtype=np.float32)
    spec = q.FitSpec("MLP", seed=42, max_epochs=2, patience=1, batch_size=256)
    fit = q.fit_model(spec, zeros, np.full(4, .25), cells,
                      q.ValidationData(zeros, np.full(4, -.25), valid_cells))
    accounting["MLP_fits"] += 1
    accounting["optimizer_updates"] += fit.metadata["optimizer_updates"]
    assert fit.metadata["optimizer_updates"] == 2
    assert fit.metadata["epochs_run"] == 2 and fit.metadata["selected_epoch"] == 1
    assert fit.metadata["history"][1]["validation_macro_mae_mAh"] > fit.metadata["validation_mae_mAh"]
    assert q.macro_cell_mae(np.full(4, -.25), q.predict_model(fit, zeros), valid_cells) == fit.metadata["validation_mae_mAh"]
    directory = tmp_path / "MLP"
    q.save_model(fit, directory)
    restored = q.load_model(directory)
    np.testing.assert_array_equal(q.predict_model(fit, X), q.predict_model(restored, X))
    assert q.state_dict_sha256(restored.model) == fit.metadata["selected_state_sha256"]
    assert restored.metadata == fit.metadata
    assert fit.metadata["anchor_additions_in_core"] == fit.metadata["input_scaler_fits"] == 0
    assert accounting == {"RIDGE_fits": 1, "ET_fits": 1, "MLP_fits": 1, "optimizer_updates": 2}
    (tmp_path / "SYNTHETIC_ACCOUNTING.json").write_text(json.dumps(accounting), encoding="utf-8")
    with pytest.raises(FileExistsError):
        q.save_model(fit, directory)
    with (directory / "MODEL_METADATA.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="metadata identity"):
        q.load_model(directory)
