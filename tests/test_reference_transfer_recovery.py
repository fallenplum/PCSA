"""Synthetic recovery guards only: no production files, models, or steps."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts/autonomous_research_20261020/recover_reference_transfer_io.py"


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def artificial_driver(tmp_path, monkeypatch):
    """Import the entry point with every research module replaced by a fake."""
    private, public = tmp_path / "private", tmp_path / "public"
    private.mkdir(); public.mkdir()
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("FORBIDDEN_RUNTIME")
        pytest.fail("No training, model, production verification, or install is allowed")

    def guarded_path(path):
        path = Path(path).resolve()
        assert path.is_relative_to(tmp_path.resolve()), "Only artificial files may be read"
        return path

    common = types.ModuleType("reference_transfer_common")
    common.PRIVATE, common.PUBLIC, common.REPORT = private, public, tmp_path / "report"
    common.sha = lambda path: _digest(guarded_path(path))
    common.read = lambda path: json.loads(guarded_path(path).read_text(encoding="utf-8"))
    common.jwrite = lambda path, value: _write(guarded_path(path), value)
    common.receipt_path = lambda unit: public / unit["unit_id"] / "source_receipt.json"
    common.private_run = lambda unit: private / unit["unit_id"]
    common.verify_lock = forbidden
    common.old = types.SimpleNamespace(state_sha=lambda value: hashlib.sha256(
        json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest())
    unit = {"unit_id": "F003__HMR__seed42", "kind": "MLP", "seed": 42}
    common.units = lambda: [copy.deepcopy(unit)]
    exact = types.ModuleType("reference_transfer_exact_resume")
    exact.create_resumer, exact.generated_identity = forbidden, forbidden
    safeio = types.ModuleType("reference_transfer_safe_io")
    safeio.install = forbidden
    original = types.ModuleType("run_reference_transfer")
    original.c = common
    original.train_neural = original.train_ridge_grid = original.run = forbidden
    original.checked_receipt = forbidden
    for name, module in ((common.__name__, common), (exact.__name__, exact),
                         (safeio.__name__, safeio), (original.__name__, original)):
        monkeypatch.setitem(sys.modules, name, module)
    name = "_artificial_reference_transfer_recovery"
    spec = importlib.util.spec_from_file_location(name, DRIVER)
    driver = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, driver)
    spec.loader.exec_module(driver)
    assert calls == []
    return driver, unit, calls


def _snapshot(driver):
    path = driver.SNAPSHOT / "unit" / "last.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"artificial checkpoint bytes, not a torch archive")
    row = {"snapshot_relative_path": "unit/last.pt", "sha256": _digest(path)}
    manifest = {"unit_id": driver.UNIT_ID, "files": [row]}
    manifest_path = driver.SNAPSHOT / "SNAPSHOT_MANIFEST.json"
    _write(manifest_path, manifest)
    audit = {"snapshot_manifest_sha256": _digest(manifest_path), "snapshot_files": [row]}
    return path, manifest_path, manifest, audit


def _cursor(driver, unit, monkeypatch):
    directory = driver.c.private_run(unit)
    directory.mkdir(parents=True)
    (directory / "last.pt").write_bytes(b"last artificial bytes")
    (directory / "selected.pt").write_bytes(b"selected artificial bytes")
    model_state = {"synthetic_parameter": [1.0, 2.0]}
    weight_sha = driver.c.old.state_sha(model_state)
    checkpoint = {
        "unit": copy.deepcopy(unit), "lock_sha256": driver.ORIGINAL_LOCK_SHA,
        "epoch": 29, "best_epoch": 29,
        "attempt": {"optimizer_updates": 319, "optimizer_step_attempts": 319,
                    "completed_epochs": 29, "formal_fit_attempts": 1,
                    "completed_formal_fits": 0, "skipped_empty_batches": 0},
        "history": [{"epoch": epoch} for epoch in range(1, 30)],
        "orders": [{"epoch": epoch} for epoch in range(1, 30)],
        "model_state": model_state, "model_state_sha256": weight_sha,
        # Cursor validation inspects membership, not restoration of these states.
        "rng": {"python": "synthetic", "numpy": "synthetic", "torch": "synthetic",
                "shuffle_generator": "synthetic"},
        "optimizer_state": {"state": {index: {"step": 319.0,
            "exp_avg": [0.1], "exp_avg_sq": [0.2]} for index in range(6)}}}
    lock = {"resume_unit": copy.deepcopy(unit), "checkpoint": {
        "last_checkpoint_sha256": _digest(directory / "last.pt"),
        "selected_checkpoint_sha256": _digest(directory / "selected.pt"),
        "epoch": 29, "best_epoch": 29, "optimizer_parameter_states": 6,
        "last_model_state_sha256": weight_sha}}
    monkeypatch.setattr(driver, "verify_recovery_lock", lambda: copy.deepcopy(lock))
    return directory, checkpoint, lock


def _done(driver, unit):
    _write(driver.RECOVERY_LOCK, {"synthetic": "engineering lock"})
    _write(driver.c.receipt_path(unit), {"synthetic": "completed source receipt"})
    value = {"status": "COMPLETE_SAME_FIT_CONTINUATION", "unit": unit,
        "original_lock_sha256": driver.ORIGINAL_LOCK_SHA,
        "engineering_lock_sha256": _digest(driver.RECOVERY_LOCK),
        "source_receipt_sha256": _digest(driver.c.receipt_path(unit)),
        "optimizer_updates_replayed": 0, "new_formal_model_fits": 0,
        "historical_IO_interruptions": 1, "engineering_continuations": 1}
    _write(driver.RECOVERY / "CONTINUATION_DONE.json", value)
    return value


def test_snapshot_rejects_changed_manifest_membership_artifact_and_escape(artificial_driver):
    driver, _, calls = artificial_driver
    path, manifest_path, manifest, audit = _snapshot(driver)
    assert driver.verify_snapshot(audit) == manifest
    with pytest.raises(RuntimeError, match="MANIFEST_CHANGED"):
        driver.verify_snapshot(dict(audit, snapshot_manifest_sha256="wrong"))
    with pytest.raises(RuntimeError, match="MEMBERSHIP_CHANGED"):
        driver.verify_snapshot(dict(audit, snapshot_files=[]))
    path.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="ARTIFACT_CHANGED"):
        driver.verify_snapshot(audit)
    outside = driver.SNAPSHOT.parent / "outside.pt"
    outside.write_bytes(b"must not become a snapshot member")
    escaped = {"snapshot_relative_path": "../outside.pt", "sha256": _digest(outside)}
    changed_manifest = dict(manifest, files=[escaped])
    _write(manifest_path, changed_manifest)
    changed_audit = {"snapshot_manifest_sha256": _digest(manifest_path),
                     "snapshot_files": [escaped]}
    with pytest.raises(RuntimeError, match="ARTIFACT_CHANGED"):
        driver.verify_snapshot(changed_audit)
    assert calls == []


def test_registered_cursor_accepts_six_slots_four_rngs_without_loading_or_step(artificial_driver, monkeypatch):
    driver, unit, calls = artificial_driver
    directory, checkpoint, _ = _cursor(driver, unit, monkeypatch)
    before = copy.deepcopy(checkpoint)
    assert driver.assert_resume_cursor(unit, directory, checkpoint, driver.ORIGINAL_LOCK_SHA) is None
    assert checkpoint == before and calls == []


def test_cursor_rejects_optimization_history_identity_and_weight_changes(artificial_driver, monkeypatch):
    driver, unit, calls = artificial_driver
    directory, checkpoint, _ = _cursor(driver, unit, monkeypatch)
    mutations = [
        lambda cp: cp.update(epoch=30),
        lambda cp: cp.update(unit=dict(unit, seed=3407)),
        lambda cp: cp.update(lock_sha256="changed"),
        lambda cp: cp["attempt"].update(optimizer_updates=318),
        lambda cp: cp["attempt"].update(optimizer_step_attempts=320),
        lambda cp: cp["attempt"].update(completed_epochs=28),
        lambda cp: cp["attempt"].update(formal_fit_attempts=2),
        lambda cp: cp["attempt"].update(completed_formal_fits=1),
        lambda cp: cp["attempt"].update(skipped_empty_batches=1),
        lambda cp: cp["history"][10].update(epoch=10),
        lambda cp: cp["orders"].pop(),
        lambda cp: cp.update(best_epoch=28),
        lambda cp: cp["model_state"].update(synthetic_parameter=[9.0]),
        lambda cp: cp.update(model_state_sha256="changed"),
    ]
    for mutate in mutations:
        changed = copy.deepcopy(checkpoint)
        mutate(changed)
        with pytest.raises(RuntimeError):
            driver.assert_resume_cursor(unit, directory, changed, driver.ORIGINAL_LOCK_SHA)
    with pytest.raises(RuntimeError, match="UNREGISTERED"):
        driver.assert_resume_cursor(dict(unit, seed=3407), directory, checkpoint, driver.ORIGINAL_LOCK_SHA)
    with pytest.raises(RuntimeError, match="UNREGISTERED"):
        driver.assert_resume_cursor(unit, directory, checkpoint, "wrong original lock")
    assert calls == []


def test_cursor_requires_exact_rng_membership_six_slots_and_all_moments(artificial_driver, monkeypatch):
    driver, unit, calls = artificial_driver
    directory, checkpoint, _ = _cursor(driver, unit, monkeypatch)
    mutations = [
        lambda cp: cp["rng"].pop("shuffle_generator"),
        lambda cp: cp["rng"].update(extra_rng="not registered"),
        lambda cp: cp["optimizer_state"]["state"].pop(5),
        lambda cp: cp["optimizer_state"]["state"].update({6: {"step": 319.0}}),
        lambda cp: cp["optimizer_state"]["state"][2].update(step=318.0),
        lambda cp: cp["optimizer_state"]["state"][3].pop("exp_avg"),
        lambda cp: cp["optimizer_state"]["state"][4].pop("exp_avg_sq"),
    ]
    for mutate in mutations:
        changed = copy.deepcopy(checkpoint)
        mutate(changed)
        with pytest.raises(RuntimeError, match="RNGS_REQUIRED|SLOTS_REQUIRED|CURSOR_OR_MOMENT"):
            driver.assert_resume_cursor(unit, directory, changed, driver.ORIGINAL_LOCK_SHA)
    assert calls == []


def test_cursor_blocks_existing_claim_receipt_or_changed_checkpoint_files(artificial_driver, monkeypatch):
    driver, unit, calls = artificial_driver
    directory, checkpoint, _ = _cursor(driver, unit, monkeypatch)
    claim = directory / "ENGINEERING_RESUME_CLAIM.json"
    receipt = driver.c.receipt_path(unit)
    for occupied in (claim, receipt):
        _write(occupied, {"synthetic": "already attempted"})
        with pytest.raises(RuntimeError, match="ALREADY_ATTEMPTED"):
            driver.assert_resume_cursor(unit, directory, checkpoint, driver.ORIGINAL_LOCK_SHA)
        occupied.unlink()
    for artifact in (directory / "last.pt", directory / "selected.pt"):
        original_bytes = artifact.read_bytes()
        artifact.write_bytes(b"changed checkpoint bytes")
        with pytest.raises(RuntimeError, match="NOT_REGISTERED_SNAPSHOT"):
            driver.assert_resume_cursor(unit, directory, checkpoint, driver.ORIGINAL_LOCK_SHA)
        artifact.write_bytes(original_bytes)
    assert calls == []


def test_continuation_delivery_binds_status_unit_locks_receipt_and_no_new_fit(artificial_driver):
    driver, unit, calls = artificial_driver
    done = _done(driver, unit)
    assert driver.verify_continuation_done() == done
    mutations = {"status": "FAILED", "unit": dict(unit, seed=3407),
        "original_lock_sha256": "wrong", "engineering_lock_sha256": "wrong",
        "source_receipt_sha256": "wrong", "optimizer_updates_replayed": 1,
        "new_formal_model_fits": 1, "historical_IO_interruptions": 0,
        "engineering_continuations": 2}
    for key, value in mutations.items():
        _write(driver.RECOVERY / "CONTINUATION_DONE.json", dict(done, **{key: value}))
        with pytest.raises(RuntimeError, match="DELIVERY_CHANGED_OR_UNREGISTERED"):
            driver.verify_continuation_done()
    _write(driver.RECOVERY / "CONTINUATION_DONE.json", done)
    _write(driver.c.receipt_path(unit), {"synthetic": "changed after completion"})
    with pytest.raises(RuntimeError, match="DELIVERY_CHANGED_OR_UNREGISTERED"):
        driver.verify_continuation_done()
    assert calls == []


def test_finalizer_keeps_original_metrics_gate_and_restores_wrappers_on_both_exits(artificial_driver, monkeypatch):
    driver, unit, calls = artificial_driver
    _done(driver, unit)
    finalizer = types.ModuleType("finalize_reference_transfer")
    metrics = {"full": {"mae": 0.01234}, "near": {"mae": 0.005}}
    gate = {"decision": "STOP_STATIC_REFERENCE_TRANSFER", "checks": {"synthetic": False}}
    barrier = {"synthetic": "already published prediction barrier"}
    previous_verify = lambda *args: (barrier, {"completed_formal_fits": 416})
    previous_render = lambda *args: "Original immutable scientific report.\n失败/未启动/fit重试0。\n"
    finalizer.verify_barrier, finalizer.render_report = previous_verify, previous_render

    def fake_finalize():
        verified_barrier, accounting = finalizer.verify_barrier("artificial only")
        return {"metrics": metrics, "gate": gate, "barrier": verified_barrier,
                "accounting": accounting, "report": finalizer.render_report(metrics, gate)}

    finalizer.finalize = fake_finalize
    monkeypatch.setitem(sys.modules, finalizer.__name__, finalizer)
    result = driver.finalize_with_context()
    assert result["metrics"] is metrics and result["gate"] is gate and result["barrier"] is barrier
    assert result["accounting"] == {"completed_formal_fits": 416,
        "historical_IO_interruptions": 1, "engineering_continuations": 1,
        "replayed_optimizer_updates": 0, "prefix_gradient_scalar_coverage_not_saved": True}
    assert result["report"].startswith(previous_render().replace(
        "失败/未启动/fit重试0。", "最终未完成/未启动/fit重试0；历史I/O中断1、同一fit工程续段1。"))
    assert "历史Windows I/O中断1次" in result["report"]
    assert "未实测未中断反事实轨迹逐位一致" in result["report"]
    assert finalizer.verify_barrier is previous_verify and finalizer.render_report is previous_render

    def failing_finalize():
        finalizer.verify_barrier()
        raise RuntimeError("ARTIFICIAL_FINALIZATION_FAILURE")

    finalizer.finalize = failing_finalize
    with pytest.raises(RuntimeError, match="ARTIFICIAL_FINALIZATION_FAILURE"):
        driver.finalize_with_context()
    assert finalizer.verify_barrier is previous_verify and finalizer.render_report is previous_render
    assert calls == []


def test_driver_compiles_without_executing_any_entry_point(artificial_driver):
    driver, _, calls = artificial_driver
    # Only the code under review is read; no source artifacts or entry point run.
    compiled = compile(DRIVER.read_text(encoding="utf-8"), str(DRIVER), "exec")
    assert compiled.co_name == "<module>" and calls == []
    assert callable(driver.plan) and callable(driver.continue_fit) and callable(driver.main)
