"""Training-boundary fixtures: real estimator fitting/NN optimization forbidden.

The two sklearn routing fixtures use a pickleable constant fake estimator.
No real model forward, backward or optimizer construction is allowed here.
"""

import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kim_operation_baseline_core as core
import kim_operation_metrics as metrics
import kim_operation_training as training


class ConstantFakeEstimator:
    calls = []

    def __init__(self, **kwargs):
        self.configuration = kwargs

    def fit(self, features, residuals, sample_weight):
        self.features = np.array(features, copy=True)
        self.residuals = np.array(residuals, copy=True)
        self.sample_weight = np.array(sample_weight, copy=True)
        ConstantFakeEstimator.calls.append(self)
        return self

    def predict(self, features):
        return np.full(len(features), 0.25, dtype=np.float64)


@pytest.fixture(autouse=True)
def forbid_real_fits_optimization_and_nn_forward(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("real fit/optimizer/model forward forbidden in artificial training tests")
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(ExtraTreesRegressor, "fit", forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    monkeypatch.setattr(torch.optim, "SGD", forbidden)
    monkeypatch.setattr(core.QueryMLP, "forward", forbidden)
    monkeypatch.setattr(core.CausalGRU, "forward", forbidden)
    ConstantFakeEstimator.calls.clear()


def artificial_inputs(n=3):
    q = np.repeat((3.0 + np.arange(n) * 0.1)[:, None], 5, axis=1)
    return core.PrefixInputs(q, np.ones((n, 5), bool), np.zeros((n, 10)),
                             np.ones((n, 10), bool), np.zeros((n, 4), int),
                             np.tile(np.repeat(np.arange(4), 5), (n, 1)))


def job_arguments(tmp_path, family="RIDGE"):
    inputs = artificial_inputs()
    target = np.repeat(inputs.q_history[:, -1, None], 20, axis=1) + 0.32
    mask = np.zeros((3, 20), bool)
    mask[0, :2] = True; mask[1, :4] = True; mask[2] = True
    return dict(family=family, information="HDI", seed=2024,
                candidate=1.0 if family == "RIDGE" else 3,
                train_inputs=inputs, train_target=target, train_mask=mask,
                train_groups=["a", "a", "b"], train_ids=["fit0", "fit1", "fit2"],
                predict_inputs=artificial_inputs(1), directory=tmp_path / family)


def test_group_weights_exclude_unsupported_cells_not_registered_cohort():
    mask = np.ones((4, 20), bool); mask[1] = False
    weights = training.group_weights(["a", "a", "a", "b"], mask)
    assert weights.tolist() == [0.25, 0, 0.25, 0.5]
    assert weights.sum() == 1
    with pytest.raises(ValueError, match="EMPTY"):
        training.group_weights(["a"], np.zeros((1, 20), bool))


def test_batch_loss_unbiased_for_unequal_group_sizes_without_optimization():
    weights = torch.tensor(training.group_weights(["a", "a", "a", "b"]), dtype=torch.float64)
    risk = torch.tensor([2., 2., 2., 10.], dtype=torch.float64)
    losses = []
    for idx in itertools.combinations(range(4), 2):
        losses.append(float(training.weighted_batch_loss(risk[list(idx)], weights[list(idx)], 4)))
    assert np.mean(losses) == pytest.approx(6.0)
    assert float(training.weighted_batch_loss(risk, weights, 4)) == 6
    with pytest.raises(ValueError, match="SHAPE"):
        training.weighted_batch_loss(risk, weights[:2], 4)


def test_validation_mae_matches_group_equal_metric_core():
    target = np.full((3, 20), 2.0)
    pred = target + np.array([1., 3., 10.])[:, None]
    mask = np.ones((3, 20), bool)
    groups = ["a", "a", "b"]
    meta = [dict(uid=f"s{i}", group=g, fold=0, first_category="L") for i, g in enumerate(groups)]
    score, by_group = training.validation_mae(pred, target, mask, groups)
    assert score == metrics.aggregate_cells(metrics.cell_metrics(pred, target, mask, meta))["mae"] == 6
    assert by_group == {"a": 2., "b": 10.}


def test_supported_targets_are_validated_and_masked_storage_is_sanitized():
    target = np.full((1, 20), 2.0); target[0, 0] = np.nan
    mask = np.ones((1, 20), bool); mask[0, 0] = False
    sanitized, returned_mask = training.checked_targets(target, mask, 1)
    assert sanitized[0, 0] == 0 and not returned_mask[0, 0]
    mask[0, 0] = True
    with pytest.raises(ValueError, match="INVALID_SUPPORTED"):
        training.checked_targets(target, mask, 1)


@pytest.mark.parametrize("family", ["RIDGE", "ET"])
def test_fake_sklearn_fit_weights_anchor_once_and_exact_restore(tmp_path, monkeypatch, family):
    monkeypatch.setattr(training, "Ridge", ConstantFakeEstimator)
    monkeypatch.setattr(training, "ExtraTreesRegressor", ConstantFakeEstimator)
    kwargs = job_arguments(tmp_path, family)
    result, prediction = training.fit_job(**kwargs)
    assert len(ConstantFakeEstimator.calls) == 1
    fake = ConstantFakeEstimator.calls[0]
    expected_weights = np.repeat([0.125, 0.0625, 0.025], [2, 4, 20])
    assert fake.sample_weight == pytest.approx(expected_weights)
    assert fake.sample_weight.sum() == pytest.approx(1)
    expected_residual = (kwargs["train_target"] / 3.2 - core.anchor_scaled(kwargs["train_inputs"])[:, None])[kwargs["train_mask"]]
    assert fake.residuals == pytest.approx(expected_residual)
    assert prediction.shape == (1, 20)
    assert prediction == pytest.approx(np.full((1, 20), float(core.anchor_scaled(kwargs["predict_inputs"])[0] + 0.25) * 3.2))
    assert result["optimizer_updates"] == 0 and result["exact_checkpoint_replay"]
    assert result["shared_predictor_fit_attempts"] == result["completed_shared_predictor_fits"] == 1
    if family == "ET":
        assert type(fake.configuration["max_features"]) is float and fake.configuration["max_features"] == 1.0
    scaler = json.loads((kwargs["directory"] / "SCALER.json").read_text(encoding="utf-8"))
    expected_scaler = core.PrefixScaler.fit(kwargs["train_inputs"], cell_ids=kwargs["train_ids"])
    assert scaler["fit_cell_ids_sha256"] == expected_scaler.to_dict()["fit_cell_ids_sha256"]
    assert all(training.sha(kwargs["directory"] / name) == value for name, value in result["artifacts"].items())
    with pytest.raises(FileExistsError):
        training.fit_job(**kwargs)
    assert len(ConstantFakeEstimator.calls) == 1


def test_job_rejects_orphan_validation_labels_before_fit(tmp_path):
    kwargs = job_arguments(tmp_path)
    kwargs["validation_target"] = np.ones((1, 20))
    with pytest.raises(ValueError, match="ORPHAN"):
        training.fit_job(**kwargs)
    assert not ConstantFakeEstimator.calls


def test_fit_job_neural_routing_has_no_prediction_label_api(tmp_path, monkeypatch):
    kwargs = job_arguments(tmp_path, "MLP")
    kwargs.update(seed=42, candidate=None, fixed_epochs=7)
    captured = {}
    def fake_neural(**values):
        captured.update(values)
        return dict(optimizer_updates=0, best_epoch=7), np.full((1, 20), 3.0)
    monkeypatch.setattr(training, "_fit_neural", fake_neural)
    result, _ = training.fit_job(**kwargs)
    assert captured["fixed_epochs"] == 7 and captured["validation_target"] is None
    assert result["scaler_fits"] == 1 and result["optimizer_updates"] == 0
    assert "predict_target" not in inspect.signature(training.fit_job).parameters


@pytest.mark.parametrize("validation,fixed", [(None, None), (object(), 1)])
def test_neural_selection_mode_rejected_before_optimizer(validation, fixed, tmp_path):
    with pytest.raises(ValueError, match="CHOOSE_INNER"):
        training._fit_neural(family="MLP", information="H", seed=42,
                             train_inputs=None, train_target=None, train_mask=None, weights=None,
                             predict_inputs=None, scaler=None, directory=tmp_path,
                             validation_inputs=validation, validation_target=None,
                             validation_mask=None, validation_groups=None, fixed_epochs=fixed)


def test_state_hash_api_accepts_module_not_state_mapping_without_forward():
    model = core.build_model("MLP", seed=42)
    assert len(core.state_dict_sha256(model)) == 64
    assert core.state_dict_sha256(model) == core.state_dict_sha256(core.build_model("MLP", seed=42))
    assert core.parameter_count(model) == 53458
