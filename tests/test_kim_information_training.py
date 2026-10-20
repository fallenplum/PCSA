"""Artificial routing checks plus exactly two one-update synthetic MLP fits.

No real source products, original records, formal jobs or labels are opened.
The compatibility test fits old/new HO on the same tiny artificial prefix;
these two optimizer updates are synthetic and are not formal fits.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kim_operation_baseline_core as core
import kim_operation_training as old_training
import kim_information_features as features
import kim_information_training as training


class ConstantFakeEstimator:
    calls = []

    def __init__(self, **kwargs):
        self.configuration = kwargs

    def fit(self, values, residuals, sample_weight):
        self.features = np.array(values, copy=True)
        self.residuals = np.array(residuals, copy=True)
        self.sample_weight = np.array(sample_weight, copy=True)
        ConstantFakeEstimator.calls.append(self)
        return self

    def predict(self, values):
        return np.full(len(values), 0.25, dtype=np.float64)


class RestoreMismatchEstimator(ConstantFakeEstimator):
    def predict(self, values):
        return np.full(len(values), 0.5 if getattr(self, "restored", False) else 0.25)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.restored = True


def artificial_inputs(n=3, shift=0.0):
    q = 3.0 + np.arange(n)[:, None] * 0.03 - np.arange(5)[None, :] * 0.01 + shift
    return core.PrefixInputs(
        q, np.ones((n, 5), dtype=bool),
        np.arange(n * 10, dtype=float).reshape(n, 10), np.ones((n, 10), dtype=bool),
        np.tile([0, 0, 1, 2], (n, 1)),
        np.tile(np.repeat(np.arange(4), 5), (n, 1)))


def job_arguments(tmp_path, information="HF", family="ET"):
    inputs = artificial_inputs()
    target = inputs.q_history[:, -1, None] - np.arange(1, 21)[None, :] * 0.002
    mask = np.zeros((3, 20), bool)
    mask[0, :2] = True
    mask[1, :4] = True
    mask[2] = True
    return dict(family=family, information=information,
                seed=2024 if family == "ET" else 42,
                candidate=3 if family == "ET" else None,
                train_inputs=inputs, train_target=target, train_mask=mask,
                train_groups=["fixture-a", "fixture-a", "fixture-b"],
                train_ids=["fixture-fit0", "fixture-fit1", "fixture-fit2"],
                predict_inputs=artificial_inputs(1, shift=0.3),
                directory=tmp_path / (family + "_" + information))


def use_fake_et(monkeypatch, cls=ConstantFakeEstimator):
    ConstantFakeEstimator.calls.clear()
    monkeypatch.setattr(training, "ExtraTreesRegressor", cls)


@pytest.mark.parametrize("information", ["HF", "HP", "HC", "HO"])
def test_fake_et_registered_features_weights_anchor_and_persisted_restore(tmp_path, monkeypatch, information):
    use_fake_et(monkeypatch)
    arguments = job_arguments(tmp_path, information)
    result, prediction = training.fit_job(**arguments)
    fake = ConstantFakeEstimator.calls[0]
    scaler = core.PrefixScaler.fit(arguments["train_inputs"], cell_ids=arguments["train_ids"])
    static = scaler.transform_static(arguments["train_inputs"], information="H")
    expected = features.build_query_features(static, arguments["train_inputs"].future_plan, information)
    assert np.array_equal(fake.features, expected[arguments["train_mask"]].astype(np.float64))
    assert fake.sample_weight == pytest.approx(np.repeat([0.125, 0.0625, 0.025], [2, 4, 20]))
    residual = arguments["train_target"] / 3.2 - core.anchor_scaled(arguments["train_inputs"])[:, None]
    assert np.array_equal(fake.residuals, residual[arguments["train_mask"]])
    expected_prediction = (float(core.anchor_scaled(arguments["predict_inputs"])[0]) + 0.25) * 3.2
    assert prediction == pytest.approx(np.full((1, 20), expected_prediction))
    assert result["exact_checkpoint_replay"] and result["maximum_replay_difference"] == 0
    assert result["scaler_static_information"] == "H" and result["query_feature_width"] == 133
    assert result["feature_semantics"] == training.FEATURE_SEMANTICS[information]
    assert result["information"] == information
    assert result["optimizer_updates"] == 0 and result["scaler_fits"] == 1
    assert fake.configuration == dict(n_estimators=256, max_features=1.0, max_depth=12,
                                      min_samples_leaf=3, random_state=2024, n_jobs=1)
    assert all(training.sha(arguments["directory"] / name) == digest
               for name, digest in result["artifacts"].items())
    assert json.loads((arguments["directory"] / "SCALER.json").read_text()) == scaler.to_dict()
    with pytest.raises(FileExistsError):
        training.fit_job(**arguments)
    assert len(ConstantFakeEstimator.calls) == 1


def test_fit_local_scaler_not_influenced_by_prediction_prefix(tmp_path, monkeypatch):
    use_fake_et(monkeypatch)
    arguments = job_arguments(tmp_path)
    arguments["predict_inputs"] = artificial_inputs(1, shift=100.0)
    result, _ = training.fit_job(**arguments)
    state = json.loads((arguments["directory"] / "SCALER.json").read_text())
    expected = core.PrefixScaler.fit(arguments["train_inputs"], cell_ids=arguments["train_ids"]).to_dict()
    assert state == expected and result["fitting_cells"] == 3


def test_restore_mismatch_retains_claim_and_has_no_done(tmp_path, monkeypatch):
    use_fake_et(monkeypatch, RestoreMismatchEstimator)
    arguments = job_arguments(tmp_path)
    with pytest.raises(ValueError, match="CHECKPOINT_REPLAY_MISMATCH"):
        training.fit_job(**arguments)
    assert (arguments["directory"] / "FIT_CLAIM.json").exists()
    assert not (arguments["directory"] / "FIT_DONE.json").exists()
    with pytest.raises(FileExistsError):
        training.fit_job(**arguments)


@pytest.mark.parametrize("family,information", [("RIDGE", "HF"), ("GRU", "HO"), ("ET", "H")])
def test_unregistered_fit_rejected_before_scaler_or_estimator(tmp_path, monkeypatch, family, information):
    use_fake_et(monkeypatch)
    arguments = job_arguments(tmp_path)
    arguments.update(family=family, information=information)
    with pytest.raises(ValueError, match="UNREGISTERED_FIT"):
        training.fit_job(**arguments)
    assert not ConstantFakeEstimator.calls
    assert not (arguments["directory"] / "SCALER.json").exists()


def test_orphan_validation_labels_rejected_before_fit(tmp_path, monkeypatch):
    use_fake_et(monkeypatch)
    arguments = job_arguments(tmp_path)
    arguments["validation_target"] = np.ones((1, 20))
    with pytest.raises(ValueError, match="ORPHAN_VALIDATION_LABELS"):
        training.fit_job(**arguments)
    assert not ConstantFakeEstimator.calls


def test_neural_route_has_no_prediction_label_api(tmp_path, monkeypatch):
    arguments = job_arguments(tmp_path, "HC", "MLP")
    arguments["fixed_epochs"] = 7
    captured = {}

    def fake_neural(**values):
        captured.update(values)
        return dict(optimizer_updates=0, best_epoch=7), np.full((1, 20), 3.0)

    monkeypatch.setattr(training, "_fit_neural", fake_neural)
    result, _ = training.fit_job(**arguments)
    assert captured["information"] == "HC" and captured["fixed_epochs"] == 7
    assert captured["validation_target"] is None and result["scaler_fits"] == 1
    assert "predict_target" not in inspect.signature(training.fit_job).parameters


@pytest.mark.parametrize("validation,fixed", [(None, None), (object(), 1)])
def test_selection_mode_rejected_before_optimizer(validation, fixed, tmp_path):
    with pytest.raises(ValueError, match="CHOOSE_INNER_SELECTION_OR_FIXED_FINAL_EPOCHS"):
        training._fit_neural(family="MLP", information="HF", seed=42,
                             train_inputs=None, train_target=None, train_mask=None, weights=None,
                             predict_inputs=None, scaler=None, directory=tmp_path,
                             validation_inputs=validation, validation_target=None,
                             validation_mask=None, validation_groups=None, fixed_epochs=fixed)


def test_masked_support_and_group_weight_numerics_unchanged():
    mask = np.ones((4, 20), bool)
    mask[1] = False
    assert training.group_weights(["a", "a", "a", "b"], mask).tolist() == [0.25, 0, 0.25, 0.5]
    risk = torch.tensor([2., 2., 2., 10.], dtype=torch.float64)
    weights = torch.tensor(training.group_weights(["a", "a", "a", "b"]), dtype=torch.float64)
    losses = [float(training.weighted_batch_loss(risk[list(i)], weights[list(i)], 4))
              for i in itertools.combinations(range(4), 2)]
    assert np.mean(losses) == pytest.approx(6.0)
    values = np.full((1, 20), 2.0)
    values[0, 0] = np.nan
    supported = np.ones((1, 20), bool)
    supported[0, 0] = False
    assert training.checked_targets(values, supported, 1)[0][0, 0] == 0
    supported[0, 0] = True
    with pytest.raises(ValueError, match="INVALID_SUPPORTED_CAPACITY_TARGET"):
        training.checked_targets(values, supported, 1)
    with pytest.raises(ValueError, match="EMPTY_FITTING_GROUPS"):
        training.group_weights(["a"], np.zeros((1, 20), bool))


def test_copied_numerical_helpers_and_neural_loop_match_old_ast():
    for name in ("group_weights", "validation_mae", "weighted_batch_loss", "checked_targets", "_predict_torch"):
        assert ast.dump(ast.parse(inspect.getsource(getattr(training, name)))) == ast.dump(
            ast.parse(inspect.getsource(getattr(old_training, name))))

    class NormalizeApprovedDifferences(ast.NodeTransformer):
        def visit_Assign(self, node):
            self.generic_visit(node)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "expected":
                node.value = ast.Constant(value=53458)
            return node

        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "features" and node.func.attr == "build_model":
                    node.func.value.id = "core"
                    node.args = [ast.Name(id="family", ctx=ast.Load())]
                    node.keywords = [k for k in node.keywords if k.arg != "information"]
                elif node.func.value.id == "torch" and node.func.attr == "save":
                    checkpoint = node.args[0]
                    checkpoint.keywords = [k for k in checkpoint.keywords if k.arg != "information"]
            return node

    old = NormalizeApprovedDifferences().visit(ast.parse(inspect.getsource(old_training._fit_neural)))
    new = NormalizeApprovedDifferences().visit(ast.parse(inspect.getsource(training._fit_neural)))
    assert ast.dump(new) == ast.dump(old)


def test_exactly_two_synthetic_optimizer_updates_verify_ho_old_path(tmp_path):
    """One new HO update + one frozen-old H update; no formal data or jobs."""
    new_arguments = job_arguments(tmp_path, "HO", "MLP")
    new_arguments["fixed_epochs"] = 1
    old_arguments = dict(new_arguments, information="H", directory=tmp_path / "OLD_H_FIXTURE")
    new_result, new_prediction = training.fit_job(**new_arguments)
    old_result, old_prediction = old_training.fit_job(**old_arguments)
    assert new_result["optimizer_updates"] == old_result["optimizer_updates"] == 1
    assert new_result["completed_epochs"] == old_result["completed_epochs"] == 1
    assert new_result["parameter_count"] == old_result["parameter_count"] == 53458
    assert new_result["initial_state_sha256"] == old_result["initial_state_sha256"]
    assert np.array_equal(new_prediction, old_prediction)
    new_state = torch.load(new_arguments["directory"] / "MODEL.pt", map_location="cpu", weights_only=True)
    old_state = torch.load(old_arguments["directory"] / "MODEL.pt", map_location="cpu", weights_only=True)
    assert new_state["information"] == "HO"
    assert new_state["state_dict"].keys() == old_state["state_dict"].keys()
    assert all(torch.equal(new_state["state_dict"][k], old_state["state_dict"][k])
               for k in new_state["state_dict"])
    assert json.loads((new_arguments["directory"] / "HISTORY.json").read_text()) == json.loads(
        (old_arguments["directory"] / "HISTORY.json").read_text())
    assert new_result["exact_checkpoint_replay"] and old_result["exact_checkpoint_replay"]

