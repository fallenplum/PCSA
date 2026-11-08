"""Synthetic-only shared IO, identity and sealed-evaluation regressions."""
import json

import numpy as np
import pytest
import torch
from torch import nn

from scripts.viq10lodo_extension import common as c
from scripts.viq10lodo_extension import evaluate, io
from scripts.signal_only_4lodo_epo.train import state_hash
from scripts.mamba_flow_fair_confirmation.replay import Checks


class ConstantModel(nn.Module):
    def __init__(self, arm="CPMLP-VIQ", native_output=False, value=0.5):
        super().__init__()
        self.arm = arm
        self.native_output = native_output
        self.value = nn.Parameter(torch.tensor(float(value)))
        self.reference_calls = 0

    def forward(self, raw, point_mask, reference=None):
        if self.arm == "SR-111":
            assert reference is not None
            self.reference_calls += 1
        else:
            assert reference is None
        n = len(raw)
        return {"queries": self.value.expand(n, 128), "anchor": self.value.expand(n)}


@pytest.fixture
def pack():
    n = 2
    raw = np.zeros((n, 100, 2, 150, 3), dtype=np.float32)
    points = np.ones(raw.shape[:-1], dtype=bool)
    points[0] = False
    target = np.full((n, 5000), 0.25, dtype=np.float32)
    mask = np.ones(target.shape, dtype=bool)
    mask[:, :100] = False
    return dict(raw=raw, point_mask=points, reference=np.ones_like(raw),
        target_encoded=target, score_mask=mask.copy(), legacy_score_mask=mask.copy(),
        loss_mask=mask.copy(), original_target_mask=mask.copy(),
        anchor_label_encoded=np.full(n, 0.25, dtype=np.float32),
        anchor_capacity_state=np.ones(n, dtype=np.int8),
        ids=np.asarray(["synthetic-cell-a", "synthetic-cell-b"]),
        domains=np.asarray(["SYNTH_A", "SYNTH_B"]),
        scaler_sha256=np.asarray("synthetic-only-scaler"), query_records=c.QUERY.copy())


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = tmp_path / "w"
    monkeypatch.setattr(c, "ROOT", root)
    monkeypatch.setattr(c.base, "PRIVATE", root / "b")
    monkeypatch.setattr(c, "PRIVATE", c.base.PRIVATE / "extensions" / "four_baselines_v1")
    monkeypatch.setattr(c, "PUBLIC", root / "results" / "viq_only_10lodo_v1")
    monkeypatch.setattr(c, "REPORT", root / "report" / "viq_only_10lodo_v1")
    c.write(c.REPORT / "EXPERIMENT_LOCK.json", {"synthetic": True})
    c.write(c.PUBLIC / "SOURCE_SELECTIONS_SEALED.json", {"synthetic": True})
    events = []
    monkeypatch.setattr(c, "verify_lock", lambda: events.append("lock"))
    monkeypatch.setattr(c, "verify_source_seal", lambda: events.append("seal"))
    return events


def make_fit(unit, pack, monkeypatch, *, mismatch=False):
    network = ConstantModel(arm=unit["arm"], native_output=True, value=0.9)
    initial_sha = state_hash(network.state_dict())
    directory = c.PRIVATE / "fits" / unit["name"]
    directory.mkdir(parents=True, exist_ok=True)
    selected = directory / "selected.pt"
    config = {"synthetic_native_configuration": True}
    torch.save({"model": network.state_dict(), "unit": unit,
        "state": {"update": 100}, "initial_state_sha256": initial_sha,
        "configuration": config, "lock_sha256": c.sha(c.REPORT / "EXPERIMENT_LOCK.json")}, selected)
    output = io.predict(network, pack, device="cpu", microbatch=1)
    if mismatch:
        output["queries"] += 1.0
        from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
        output["prediction"] = dense_from_queries(output["queries"])
    source = directory / "source_validation.npz"
    io.archive_prediction(source, output, pack)
    scores, _ = evaluate.score_archive(evaluate.load_archive(source), Checks(), "synthetic")
    receipt = dict(status="COMPLETE", unit=unit, new_fit=True,
        selected_checkpoint_sha256=c.sha(selected), selected_update=100,
        validation_archive_sha256=c.sha(source), initial_state_sha256=initial_sha,
        lock_sha256=c.sha(c.REPORT / "EXPERIMENT_LOCK.json"), configuration=config,
        source_validation=scores)
    c.write(c.PUBLIC / "fits" / (unit["name"] + ".json"), receipt)
    monkeypatch.setattr(c, "units", lambda: [unit])
    monkeypatch.setattr(c, "configurations", lambda: {unit["arm"]: config})
    monkeypatch.setattr(evaluate, "_initialized_model", lambda unit: (
        ConstantModel(arm=unit["arm"], native_output=True, value=0.9), {"parameters": 1}))
    return receipt


def test_inputs_use_only_viq_and_point_support(pack):
    pack["lifetime"] = "unused"
    values = io.inputs(pack, [0], "cpu")
    assert set(values) == {"raw", "point_mask"}
    assert values["raw"].dtype == torch.float32
    assert values["point_mask"].dtype == torch.bool
    assert not values["point_mask"].any()


def test_native_conversion_is_fp32_once_and_zero_input_cells_remain(pack):
    model = ConstantModel(native_output=True, value=0.9)
    output = io.predict(model, pack, device="cpu", microbatch=1)
    expected = ((torch.tensor(0.9, dtype=torch.float32) - 0.8) / 0.2).item()
    np.testing.assert_array_equal(output["queries"], np.full((2, 128), expected))
    np.testing.assert_array_equal(output["learned_anchor"], np.full(2, expected))
    assert output["prediction"].shape == (2, 5000)
    assert model.last_inference_cost["cells"] == 2
    assert model.last_inference_cost["forward_microbatches"] == 2
    assert model.last_inference_cost["native_to_encoded_FP32"]
    encoded = io.predict(ConstantModel(value=0.5), pack, device="cpu")
    np.testing.assert_array_equal(encoded["queries"], np.full((2, 128), 0.5))


def test_prediction_archive_is_private_and_keeps_every_scoring_field(environment, pack):
    output = io.predict(ConstantModel(), pack, device="cpu")
    path = c.PRIVATE / "synthetic.npz"
    io.archive_prediction(path, output, pack)
    archive = evaluate.load_archive(path)
    evaluate.check_cohort(archive, pack)
    assert set(io.ARCHIVE_FIELDS).issubset(archive)
    assert "original_target_mask" in archive
    assert "raw" not in archive and "reference" not in archive
    scores, cells = evaluate.score_archive(archive, Checks(), "synthetic")
    assert scores["full"]["cells"] == 2
    assert len([row for row in cells if row["window"] == "full"]) == 2
    with pytest.raises(ValueError, match="PRIVATE_PREDICTION"):
        io.archive_prediction(c.PUBLIC / "forbidden.npz", output, pack)


def test_seal_rejection_precedes_any_model_or_data_access(environment, monkeypatch):
    unit = dict(name="synthetic", fold="HUST", arm="CPMLP-VIQ", seed=2024, action="new_train")
    def reject():
        raise RuntimeError("SYNTHETIC_SEAL_CLOSED")
    monkeypatch.setattr(c, "verify_source_seal", reject)
    monkeypatch.setattr(c, "load_data", lambda *args, **kwargs: pytest.fail("DATA_BEFORE_SEAL"))
    monkeypatch.setattr(evaluate, "load_selected", lambda *args, **kwargs: pytest.fail("MODEL_BEFORE_SEAL"))
    with pytest.raises(RuntimeError, match="SEAL_CLOSED"):
        evaluate.eval_one(unit, device="cpu")


def test_new_unit_source_replay_precedes_target_and_public_receipt_has_no_ids(environment, pack, monkeypatch):
    unit = dict(name="SYNTH_CP_seed2024", fold="HUST", arm="CPMLP-VIQ", seed=2024, action="new_train")
    make_fit(unit, pack, monkeypatch)
    def load(fold, role, **kwargs):
        environment.append(role)
        return pack
    monkeypatch.setattr(c, "load_data", load)
    receipt = evaluate.eval_one(unit, device="cpu", microbatch=1)
    assert environment.index("seal") < environment.index("val") < environment.index("test")
    assert receipt["outputs"]["source"]["cells"] == 2
    assert receipt["outputs"]["target"]["cells"] == 2
    assert receipt["independent_checks"] > 0
    assert receipt["maximum_scoring_difference"] <= 1e-11
    assert receipt["source_restore_replay"]["queries_maximum_encoded_difference"] == 0.0
    assert "synthetic-cell" not in json.dumps(receipt)
    assert (c.PRIVATE / "evaluations" / unit["name"] / "target_cells.json").exists()
    before = list(environment)
    assert evaluate.eval_one(unit, device="cpu") == receipt
    assert environment[len(before):] == ["lock", "seal"]


def test_failed_source_replay_never_loads_target(environment, pack, monkeypatch):
    unit = dict(name="SYNTH_BAD_SOURCE", fold="HUST", arm="CPMLP-VIQ", seed=2024, action="new_train")
    make_fit(unit, pack, monkeypatch, mismatch=True)
    def load(fold, role, **kwargs):
        environment.append(role)
        assert role == "val"
        return pack
    monkeypatch.setattr(c, "load_data", load)
    with pytest.raises(AssertionError, match="SELECTED_RESTORE"):
        evaluate.eval_one(unit, device="cpu")
    assert "prepare_target" not in environment and "test" not in environment


def test_selected_checkpoint_identity_and_update_are_enforced(environment, pack, monkeypatch):
    unit = dict(name="SYNTH_BAD_UPDATE", fold="HUST", arm="CPMLP-VIQ", seed=2024, action="new_train")
    receipt = make_fit(unit, pack, monkeypatch)
    path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    c.write(path, dict(receipt, selected_update=200))
    with pytest.raises(ValueError, match="SELECTED_UPDATE"):
        evaluate.load_selected(unit, device="cpu")
    c.write(path, receipt)
    selected = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    selected.write_bytes(selected.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SELECTED_CHECKPOINT_IDENTITY"):
        evaluate.load_selected(unit, device="cpu")


def test_extension_test_load_gate_precedes_base_data_access(monkeypatch):
    events = []
    monkeypatch.setattr(c, "verify_source_seal", lambda: events.append("combined_seal"))
    monkeypatch.setattr(c.base, "load_data", lambda fold, role, **kwargs: events.append(role) or {"role": role})
    assert c.load_data("HUST", "train")["role"] == "train"
    assert c.load_data("HUST", "val")["role"] == "val"
    assert c.load_data("HUST", "test")["role"] == "test"
    assert events == ["train", "val", "combined_seal", "test"]
    def closed():
        raise RuntimeError("COMBINED_SOURCE_SEAL_CLOSED")
    monkeypatch.setattr(c, "verify_source_seal", closed)
    with pytest.raises(RuntimeError, match="COMBINED_SOURCE_SEAL_CLOSED"):
        c.load_data("HUST", "test")
    assert events[-1] == "test"


def test_initializer_identity_mismatch_blocks_source_and_target(environment, pack, monkeypatch):
    unit = dict(name="SYNTH_BAD_INITIALIZER", fold="HUST", arm="CPMLP-VIQ", seed=2024, action="new_train")
    receipt = make_fit(unit, pack, monkeypatch)
    c.write(c.PUBLIC / "fits" / (unit["name"] + ".json"), dict(receipt, initial_state_sha256="changed"))
    monkeypatch.setattr(c, "load_data", lambda *args, **kwargs: pytest.fail("DATA_BEFORE_INITIALIZER_CHECK"))
    with pytest.raises(ValueError, match="INITIALIZER_IDENTITY"):
        evaluate.eval_one(unit, device="cpu")


def test_update_zero_checkpoint_is_ineligible(environment, pack, monkeypatch):
    unit = dict(name="SYNTH_UPDATE_ZERO", fold="HUST", arm="CPMLP-VIQ", seed=2024, action="new_train")
    receipt = make_fit(unit, pack, monkeypatch)
    selected = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    checkpoint = torch.load(selected, map_location="cpu", weights_only=False)
    checkpoint["state"]["update"] = 0
    torch.save(checkpoint, selected)
    c.write(c.PUBLIC / "fits" / (unit["name"] + ".json"), dict(receipt,
        selected_update=0, selected_checkpoint_sha256=c.sha(selected)))
    with pytest.raises(ValueError, match="UPDATE_ZERO"):
        evaluate.load_selected(unit, device="cpu")
