"""Pure synthetic features and mock backend; never import or run real TabPFN."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import sys
import urllib.request

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qualify_kim_tabpfn as qualify


class MockRuntime:
    def __init__(self, failure=None):
        self.failure = failure
        self.fit_calls = self.predict_calls = self.dumps = self.loads = 0

    def make_estimator(self):
        return {"parameter_sha": "artificial-unchanged-parameters"}

    def fit(self, model, X, y, phase):
        self.fit_calls += 1
        assert X.shape == (960, 133) and y.shape == (960,)
        if self.failure == "fit":
            raise qualify.QualificationBlocked("MOCK_CONTEXT_FAILURE")
        return model

    def predict(self, model, X, phase):
        self.predict_calls += 1
        out = X[:, 0].astype(float) * .00001 + X[:, -1].astype(float) * .001
        if self.failure == "pressure" and phase.endswith(":pressure"):
            out[0] += .01
        if self.failure == "persisted" and phase == "HO:persisted_replay":
            out[-1] += .01
        return out

    def parameter_sha(self, model):
        return model["parameter_sha"]

    def dump(self, model, path):
        self.dumps += 1
        path.write_text(json.dumps(model), encoding="utf-8")

    def load(self, path):
        self.loads += 1
        return json.loads(path.read_text(encoding="utf-8"))

    def release(self):
        pass


def contexts(tmp_path):
    fixtures, invariants = qualify.synthetic_fixtures()
    for info, data in fixtures.items():
        np.savez_compressed(tmp_path / (info + "_CONTEXT.npz"), **data)
    return fixtures, invariants


def test_default_plan_no_asset_reads_or_runtime(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qualify, "check_assets", lambda *a, **kw: pytest.fail("plan opened assets"))
    qualify.main([])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PLAN_ONLY_ZERO_FIT_FORWARD"
    assert result["contract"]["context_fit_budget"] == 4 and result["contract"]["predict_call_budget"] == 17


def test_artificial_shapes_masks_legal_recipe_pressure_and_invariants(tmp_path):
    fixtures, invariants = contexts(tmp_path)
    assert all(invariants.values()) and set(fixtures) == set(qualify.INFOS)
    for info, data in fixtures.items():
        assert data["context_features"].shape == (960, 133)
        assert data["context_features"].dtype == np.float32
        assert data["context_residuals"].shape == (960,) and np.isfinite(data["context_residuals"]).all()
        assert data["batch_features"].shape == data["pressure_features"].shape == (480, 133)
        assert np.array_equal(data["batch_features"][0], data["pressure_features"][0])
        assert np.array_equal(data["batch_features"][:, 5:30], data["pressure_features"][:, 5:30])
        assert not np.array_equal(data["batch_features"][1:, :5], data["pressure_features"][1:, :5])
        if info == "HF":
            assert not data["pressure_features"][:, 30:130].any()
        elif info == "HP":
            assert not data["pressure_features"][:, 46:130].any()
            assert not np.array_equal(data["batch_features"][1:, 30:46], data["pressure_features"][1:, 30:46])
        elif info == "HC":
            assert not data["pressure_features"][:, 46:122].any()
            assert np.allclose(data["pressure_features"][:, 122:126].sum(axis=1), 1)
            assert np.allclose(data["pressure_features"][:, 126:130].sum(axis=1), data["pressure_features"][:, 130])
        elif info == "HO":
            assert not np.array_equal(data["batch_features"][1:, 46:126], data["pressure_features"][1:, 46:126])


def test_mock_full_four_contexts_seventeen_predictions_and_persisted_batch(tmp_path):
    fixtures, _ = contexts(tmp_path)
    runtime = MockRuntime()
    result = qualify.exercise_contexts(fixtures, tmp_path, runtime)
    assert result["context_fits"] == runtime.fit_calls == 4
    assert result["predict_calls"] == runtime.predict_calls == 17
    assert runtime.dumps == runtime.loads == 1
    assert result["maximum_absolute_Ah"] == 0 and result["parameters_unchanged"] is True
    assert len(result["comparison_max_absolute_Ah"]) == 13
    assert (tmp_path / "HO_PERSISTED_REPLAY.npz").exists()


def test_pressure_sensitivity_stops_at_first_arm_without_fallback(tmp_path):
    fixtures, _ = contexts(tmp_path)
    runtime = MockRuntime("pressure")
    with pytest.raises(qualify.QualificationBlocked, match="COMPANION_OR_ORDER_SENSITIVITY"):
        qualify.exercise_contexts(fixtures, tmp_path, runtime)
    assert runtime.fit_calls == 1 and runtime.predict_calls == 4
    assert runtime.dumps == runtime.loads == 0
    assert (tmp_path / "HF_CALL_LEDGER.json").exists()
    assert not (tmp_path / "HP_CALL_LEDGER.json").exists()


def test_fit_failure_retains_attempt_ledger_and_stops(tmp_path):
    fixtures, _ = contexts(tmp_path)
    runtime = MockRuntime("fit")
    with pytest.raises(qualify.QualificationBlocked, match="MOCK_CONTEXT_FAILURE"):
        qualify.exercise_contexts(fixtures, tmp_path, runtime)
    assert runtime.fit_calls == 1 and runtime.predict_calls == 0
    assert json.loads((tmp_path / "HF_CALL_LEDGER.json").read_text()) == [
        dict(phase="HF:fit", operation="fit", status="ATTEMPT")]


def test_persisted_batch_failure_consumes_only_registered_seventeenth_call(tmp_path):
    fixtures, _ = contexts(tmp_path)
    runtime = MockRuntime("persisted")
    with pytest.raises(qualify.QualificationBlocked, match="PERSISTED_FULL_BATCH_REPLAY_MISMATCH"):
        qualify.exercise_contexts(fixtures, tmp_path, runtime)
    assert runtime.fit_calls == 4 and runtime.predict_calls == 17
    assert runtime.dumps == runtime.loads == 1


def test_network_guards_fail_before_real_socket_or_http_connection():
    audit = {}
    with qualify.network_disabled(audit):
        with pytest.raises(qualify.QualificationBlocked, match="NETWORK_FORBIDDEN"):
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        with pytest.raises(qualify.QualificationBlocked, match="NETWORK_FORBIDDEN"):
            urllib.request.urlopen("https://example.invalid/never-requested")
        with pytest.raises(qualify.QualificationBlocked, match="NETWORK_FORBIDDEN"):
            socket.create_connection(("127.0.0.1", 1))
    assert audit["blocked_network_attempts"] == 3


def test_wrong_checkpoint_is_rejected_before_tabpfn_import(tmp_path):
    checkpoint = tmp_path / "NOT_A_MODEL.ckpt"
    checkpoint.write_bytes(b"artificial-invalid-checkpoint")
    before = "tabpfn" in sys.modules
    runtime = qualify.TabPFNRuntime(checkpoint, tmp_path / "unused-source")
    with pytest.raises(qualify.QualificationBlocked, match="CHECKPOINT_SIZE_OR_SHA"):
        with runtime:
            pytest.fail("entered actual runtime")
    assert ("tabpfn" in sys.modules) == before
    assert runtime.snapshot()["parameter_freezes_completed"] == 0
    assert runtime.snapshot()["parameter_freeze_applied_after_fit"] is False


def test_pass_proof_helper_uses_only_metadata_not_arrays_or_model(tmp_path, monkeypatch):
    p, u = tmp_path / "private", tmp_path / "public"
    p.mkdir(); u.mkdir()
    monkeypatch.setattr(qualify, "identity", lambda: {"artificial": "fixed"})
    qualify.new_json(p / "LOCK.json", dict(identity=qualify.identity(), contract=qualify.CONTRACT))
    qualify.new_json(u / "QUALIFICATION_LOCK.json", dict(private_lock_sha256=qualify.sha(p / "LOCK.json")))
    result = dict(status="PASS_ARTIFICIAL_QUALIFICATION", checkpoint_sha256=qualify.MODEL_SHA,
                  qualification_lock_sha256=qualify.sha(u / "QUALIFICATION_LOCK.json"),
                  private_lock_sha256=qualify.sha(p / "LOCK.json"), actual_capacity_labels_read=0, formal_contexts_started=0,
                  result=dict(context_fits=4, predict_calls=17, maximum_absolute_Ah=0., parameters_unchanged=True),
                  runtime=dict(model_forward_attempts=136, model_forwards_completed=136,
                               blocked_network_attempts=0, forbidden_learning_attempts=0,
                               context_fits_completed=4, predicts_completed=17, versions={"tabpfn": "2.0.9"}))
    qualify.new_json(p / "DONE.json", result)
    qualify.new_json(u / "QUALIFICATION_RESULT.json", result)
    monkeypatch.setattr(qualify.np, "load", lambda *a, **kw: pytest.fail("proof helper decoded arrays"))
    binding = qualify.verify_pass(p, u)
    assert binding["qualification_result_sha256"] == qualify.sha(u / "QUALIFICATION_RESULT.json")
    assert binding["fixed_checkpoint_sha256"] == qualify.MODEL_SHA
