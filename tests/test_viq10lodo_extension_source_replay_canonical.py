"""Synthetic canonical-source replay repair tests, without training or target data."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.viq10lodo_extension import source_replay_canonical as repair


@pytest.fixture
def environment(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(repair.e, "PUBLIC", tmp_path / "p")
    monkeypatch.setattr(repair.e, "verify_source_seal", lambda: events.append("global_seal"))
    monkeypatch.setattr(repair, "verify_repair_lock", lambda: events.append("repair_lock"))
    monkeypatch.setattr(repair, "preserve_prior_attempt", lambda *args: events.append("preserve_attempt"))
    return events


def install_origin(monkeypatch, events, *, arm="CPMLP-VIQ", canonical=16, fit_micro=None,
                   source_failure=False, target_failure=False, cached=None):
    unit = dict(name="synthetic", arm=arm, fold="HUST", seed=3407, action="new_train")
    common = SimpleNamespace(FLOW_ARMS=("SR-111", "Vanilla-Mamba2-Flow"),
        NATIVE_ARMS=("BatteryMFormer-VIQ", "IC2ML-VIQ", "CPTransformer-VIQ", "PatchTST-VIQ", "iTransformer-VIQ", "CPMLP-VIQ", "TimeMixerPP-VIQ"),
        units=lambda: [unit], configurations=lambda: {arm: {"microbatch": canonical}})
    fit = dict(configuration={"microbatch": canonical if fit_micro is None else fit_micro}, selected_checkpoint_sha256="a" * 64)
    def source(unit, network, fit, binding, checks, *, device="cuda", microbatch=8):
        events.append(("source", microbatch))
        if source_failure:
            raise AssertionError("SELECTED_RESTORE_queries")
        return ({"scoring": {}}, {"queries_maximum_encoded_difference": 0.0}, {"microbatch": microbatch})
    def target(*args, microbatch=8, **kwargs):
        events.append(("target", microbatch))
        if target_failure:
            raise RuntimeError("SYNTHETIC_TARGET_FAILURE")
    evaluation = SimpleNamespace(source_prediction=source, predict=target,
        RESTORE_ATOL=2e-6, RESTORE_RTOL=1e-5)
    def run(current, phase):
        events.append(("run_unit", phase))
        assert current == unit and phase == "evaluate"
        if cached is not None:
            return cached
        evaluation.source_prediction(current, object(), fit, None, object(), microbatch=8)
        evaluation.predict(object(), microbatch=8)
        return dict(status="COMPLETE")
    runner = SimpleNamespace(run=run)
    def modules(origin):
        events.append("origin_modules")
        return common, evaluation, runner
    monkeypatch.setattr(repair, "origin_modules", modules)
    return unit, evaluation, source, target


@pytest.mark.parametrize("origin,arm,canonical", [
    ("base", "BatteryMFormer-VIQ", 128), ("base", "IC2ML-VIQ", 128), ("base", "CPTransformer-VIQ", 128),
    ("extension", "PatchTST-VIQ", 16), ("extension", "iTransformer-VIQ", 32),
    ("extension", "CPMLP-VIQ", 16), ("extension", "TimeMixerPP-VIQ", 1),
    ("base", "SR-111", 8), ("base", "Vanilla-Mamba2-Flow", 8),
])
def test_only_source_uses_canonical_batch_and_target_keeps_eight(environment, monkeypatch, origin, arm, canonical):
    unit, evaluation, source, target = install_origin(monkeypatch, environment, arm=arm, canonical=canonical)
    repair.run(origin, unit["name"])
    assert environment[:3] == ["global_seal", "repair_lock", "origin_modules"]
    assert ("source", canonical) in environment and ("target", 8) in environment
    assert ("run_unit", "evaluate") in environment
    assert evaluation.source_prediction is source and evaluation.predict is target
    assert evaluation.RESTORE_ATOL == 2e-6 and evaluation.RESTORE_RTOL == 1e-5
    metadata = repair.e.read(repair.e.PUBLIC / "canonical_source_verification" / origin / "synthetic.json")
    assert metadata["canonical_source_microbatch"] == canonical
    assert metadata["target_microbatch"] == 8 and metadata["new_optimizer_updates"] == 0


def test_flow_keeps_eight_even_when_historical_fit_micro_differs(environment, monkeypatch):
    unit, evaluation, source, target = install_origin(monkeypatch, environment, arm="SR-111", canonical=8, fit_micro=4)
    repair.run("base", unit["name"])
    assert ("source", 8) in environment and ("target", 8) in environment


def test_gate_rejection_precedes_origin_model_or_dataset_access(environment, monkeypatch):
    def reject():
        raise RuntimeError("GLOBAL_SOURCE_SEAL_CLOSED")
    monkeypatch.setattr(repair.e, "verify_source_seal", reject)
    monkeypatch.setattr(repair, "origin_modules", lambda *args: pytest.fail("ORIGIN_BEFORE_GLOBAL_SEAL"))
    with pytest.raises(RuntimeError, match="GLOBAL_SOURCE_SEAL_CLOSED"):
        repair.run("base", "synthetic")
    assert environment == []


def test_noncanonical_fit_micro_fails_before_source_or_target(environment, monkeypatch):
    unit, evaluation, source, target = install_origin(monkeypatch, environment, canonical=16, fit_micro=8)
    with pytest.raises(RuntimeError, match="SEALED_NATIVE"):
        repair.run("extension", unit["name"])
    assert not any(isinstance(row, tuple) and row[0] in ("source", "target") for row in environment)
    assert evaluation.source_prediction is source


def test_failed_source_assert_preserves_tolerance_and_never_predicts_target(environment, monkeypatch):
    unit, evaluation, source, target = install_origin(monkeypatch, environment, source_failure=True)
    with pytest.raises(AssertionError, match="SELECTED_RESTORE"):
        repair.run("extension", unit["name"])
    assert ("target", 8) not in environment and evaluation.source_prediction is source
    assert not (repair.e.PUBLIC / "canonical_source_verification").exists()


def test_target_failure_keeps_verified_source_summary(environment, monkeypatch):
    unit, evaluation, source, target = install_origin(monkeypatch, environment, target_failure=True)
    with pytest.raises(RuntimeError, match="SYNTHETIC_TARGET_FAILURE"):
        repair.run("extension", unit["name"])
    metadata = repair.e.read(repair.e.PUBLIC / "canonical_source_verification" / "extension" / "synthetic.json")
    assert metadata["status"] == "SOURCE_CANONICAL_RESTORE_VERIFIED"
    assert evaluation.source_prediction is source and evaluation.predict is target


def test_successful_cached_receipt_is_not_rewritten_or_repredicted(environment, monkeypatch):
    cached = dict(status="COMPLETE", original_success=True)
    unit, evaluation, source, target = install_origin(monkeypatch, environment, cached=cached)
    path = repair.e.PUBLIC / "evaluation_receipts" / "synthetic.json"
    repair.e.write(path, cached)
    original = path.read_bytes()
    assert repair.run("extension", unit["name"]) is cached
    assert path.read_bytes() == original
    assert not any(isinstance(row, tuple) and row[0] in ("source", "target") for row in environment)
    assert not (repair.e.PUBLIC / "canonical_source_verification").exists()


def test_source_seal_files_are_read_only(environment, monkeypatch, tmp_path):
    base_seal, extension_seal = tmp_path / "base_seal.json", tmp_path / "extension_seal.json"
    base_seal.write_bytes(b"original-base-seal")
    extension_seal.write_bytes(b"original-extension-seal")
    expected = [base_seal.read_bytes(), extension_seal.read_bytes()]
    unit, evaluation, source, target = install_origin(monkeypatch, environment)
    original_write = repair.e.write
    def write(path, value):
        assert Path(path).name != "SOURCE_SELECTIONS_SEALED.json"
        original_write(path, value)
    monkeypatch.setattr(repair.e, "write", write)
    repair.run("extension", unit["name"])
    assert [base_seal.read_bytes(), extension_seal.read_bytes()] == expected
