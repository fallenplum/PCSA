"""Synthetic runner logic tests, zero actual optimizer.step calls.

The fit-orchestration case explicitly stubs train_batch and disk replay. It is
accounting/selection evidence only, never additional learning qualification.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import run_native_curve_probe_formal as r
from src.models.native_curve_information_probe import NativeCurveInformationProbe


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_sha(model):
    digest_ = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest_.update(name.encode())
        digest_.update(value.detach().numpy().tobytes())
    return digest_.hexdigest()


def test_tie_and_patience():
    best, best_epoch, stale = math.inf, None, 0
    rows = []
    for epoch, score in enumerate([.3, .2] + [.2] * 10, 1):
        selected = r.selection_decision(score, best, best_epoch, stale, epoch)
        best, best_epoch, stale = selected["best_score"], selected["best_epoch"], selected["stale"]
        rows.append(selected)
    assert best_epoch == 2 and stale == 10 and sum(row["improved"] for row in rows) == 2


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -.1, None])
def test_bad_selection(score):
    with pytest.raises(RuntimeError):
        r.selection_decision(score, math.inf, None, 0, 1)


def test_order_and_rng():
    first, second = torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)
    for _ in range(4):
        a, ah = r.epoch_order(first, 19)
        b, bh = r.epoch_order(second, 19)
        assert torch.equal(a, b) and ah == bh
    saved = r.rng_state(first)
    r.checked_rng_restore(saved)
    assert r.nested_equal(saved, r.rng_state(first))


def test_predict_forbids_label_pack():
    with pytest.raises(RuntimeError, match="FORBIDS"):
        r.predict_views(None, {"target": np.zeros(1)}, "F", common=SimpleNamespace())
    with pytest.raises(RuntimeError, match="ONLY_FIT"):
        r.evaluate_source(None, {"role": "source-held-inputs", "target": np.zeros(1), "mask": np.zeros(1)},
                          "F", common=SimpleNamespace())


def test_whitelist():
    values = {"S": np.zeros((1, 100), np.float32), "RAW": np.zeros((1, 100, 2, 3, 150), np.float32),
              "point_valid": np.zeros((1, 100, 2, 150), np.bool_), "z100": np.zeros(1, np.float32),
              "target": np.zeros((1, 5000)), "mask": np.zeros((1, 5000)), "domains": np.array(["x"])}
    prefix = r.prefix_tensors(values)
    assert set(prefix) == {"S", "RAW", "point_valid", "z100"}
    assert all(isinstance(value, torch.Tensor) for value in prefix.values())


def role(name, member):
    return {"S": np.zeros((1, 100), np.float32), "RAW": np.zeros((1, 100, 2, 3, 150), np.float32),
            "point_valid": np.ones((1, 100, 2, 150), np.bool_), "z100": np.zeros(1, np.float32),
            "soh_encoded": np.zeros((1, 100), np.float32), "ids": np.array([member]), "domains": np.array(["d"]),
            "target": np.zeros((1, 5000), np.float32), "mask": np.ones((1, 5000), np.bool_), "role": name}


@pytest.mark.parametrize("fault", ["overlap", "nan", "anchor", "role", "shape"])
def test_bad_source_roles(fault):
    fit, selection = role("source-train", "a"), role("source-val", "b")
    if fault == "overlap":
        selection["ids"][:] = "a"
    elif fault == "nan":
        fit["target"][0, 200] = np.nan
    elif fault == "anchor":
        fit["z100"][:] = .2
    elif fault == "role":
        selection["role"] = "source-held-inputs"
    else:
        selection["target"] = selection["target"][:, :-1]
    with pytest.raises(RuntimeError):
        r.validate_source_roles(fit, selection)


def toy_common(tmp_path):
    c = SimpleNamespace()
    c.PRIVATE, c.PUBLIC = tmp_path / "v", tmp_path / "u"
    c.read = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    c.jwrite, c.sha = write, digest
    c.save_npz = lambda path, **values: np.savez_compressed(path, **values)
    c.private_run = lambda unit: c.PRIVATE / "runs" / unit["unit_id"]
    c.receipt_path = lambda unit: c.PUBLIC / unit["unit_id"] / "source_receipt.json"
    c.CONTRACT = {"test_only": "mock_orchestration_not_learning"}
    c.IO = SimpleNamespace(write_receipt=lambda path: write(path, {"synthetic_test_only": True}))
    c.old = SimpleNamespace(state_sha=state_sha, query_positions=lambda: torch.linspace(100, 4999, 128),
                            query_indices=lambda: torch.linspace(100, 4999, 128).round().long().numpy())
    return c


def test_mock_orchestration(tmp_path, monkeypatch):
    """0 real steps: callbacks simulate bookkeeping, not optimizer execution."""
    c = toy_common(tmp_path)
    unit = {"unit_id": "F001__Z__seed42", "fold_id": "F001", "mode": "Z", "seed": 42, "phase": "P0"}
    lock, lock_sha = {"P0_units": [unit], "P1_conditional_units": [], "input_binding": {}, "source_target_binding": {}}, "a" * 64
    c.verify_lock = lambda: (lock, lock_sha)
    c.assert_phase_authorized = lambda registered, phase: None
    c.load_unit_data = lambda registered, given: (role("source-train", "a"), role("source-val", "b"))
    c.load_held_inputs = lambda registered, given: {key: value for key, value in role("source-held-inputs", "c").items()
                                                  if key not in ("target", "mask")}
    c.build_for_unit = lambda registered, given: NativeCurveInformationProbe(42)
    base = NativeCurveInformationProbe(42)
    c.selected_h = lambda registered, given: {"selected_state_sha256": state_sha(base.base), "selected": {"sha256": "b" * 64}}
    snapshots = {}

    def save_torch(path, payload):
        snapshots[str(path)] = copy.deepcopy(payload)
        path.write_bytes(str(payload.get("epoch", 0)).encode())
    c.save_torch = save_torch
    fake_calls = []

    def fake_train(model, optimizer, prefix, target, valid, mode, before_step, after_step):
        for parameter in r.training.trainable_parameters(model):
            parameter.grad = torch.zeros_like(parameter)
        result = r.training.BatchResult(int(valid.sum()), False, .1, float(valid.sum()) * .1, 0., 1)
        before_step(result)
        # No optimizer.step is called. The test never claims these fake counters
        # establish scientific update/gradient/replay qualification.
        fake_calls.append(mode)
        after_step(result)
        return result
    monkeypatch.setattr(r.training, "train_batch", fake_train)

    def fake_assessed(model, values, mode, *, common):
        summary = {"full": {"mae": .2}}
        return {view: {"queries": np.zeros((1, 128), np.float32), "prediction": np.zeros((1, 5000), np.float32),
                       "summary": summary, "rows": [], "valid": values["mask"]} for view in r.VIEWS}
    monkeypatch.setattr(r, "evaluate_source", fake_assessed)

    def fake_restore(path, expected_sha, label, given, registered_sha, values, directory, attempt, progress, *, common):
        attempt["checkpoint_restore_attempts"] += 1
        attempt["checkpoint_restores_completed"] += 1
        cp = snapshots[str(path)]
        checks = {view: {"synthetic_stub_only": True} for view in r.VIEWS}
        return base, cp, fake_assessed(base, values, "Z", common=c), {
            "status": "PASS", "checks": checks, "model_state_exact": True, "optimizer_state_exact": True,
            "serialized_CPU_RNG_restore_exact": True, "epoch": cp["epoch"]}
    monkeypatch.setattr(r, "_restore_source", fake_restore)

    def fake_held(model, cp, values, given, registered_sha, directory, attempt, progress, *, common):
        attempt["checkpoint_restore_attempts"] += 1
        attempt["checkpoint_restores_completed"] += 1
        (directory / "held_predictions.npz").write_bytes(b"synthetic_not_a_real_prediction")
        write(directory / "held_replay.json", {"status": "PASS", "checks": {"synthetic_stub_only": True},
                                               "saved_target_free_pack_exact": True, "base_state_exact": True})
    monkeypatch.setattr(r, "_save_held", fake_held)
    result = r.train_unit(unit, lock, lock_sha, common=c)
    assert result["completed_epochs"] == 11 and result["selected_epoch"] == 1
    assert result["attempt"]["optimizer_steps"] == len(fake_calls) == 11
    assert result["attempt"]["checkpoint_restores_completed"] == 3
    assert not (c.receipt_path(unit).parent / "PROCESS_EXIT_RECEIPT.json").exists()
    assert not (c.private_run(unit) / "UNIT_PUBLICATION.json").exists()
    with pytest.raises(FileNotFoundError):
        r.checked_receipt(unit, lock_sha, common=c)
    with pytest.raises(RuntimeError, match="NO_AUTOMATIC_RETRY"):
        r.train_unit(unit, lock, lock_sha, common=c)
    assert len(fake_calls) == 11


def test_barrier_incomplete(tmp_path):
    c = toy_common(tmp_path)
    lock = {"P0_units": [], "P1_conditional_units": []}
    c.verify_lock = lambda: (lock, "a" * 64)
    c.assert_phase_authorized = lambda registered, phase: None
    with pytest.raises(RuntimeError, match="EXACT_96"):
        r.completion_barrier(lock, "a" * 64, "P0", common=c)


def test_rng_missing_state():
    with pytest.raises(RuntimeError):
        r.checked_rng_restore({})


@pytest.mark.parametrize("wrong_binding", [False, True])
def test_artificial_disk_restore(tmp_path, wrong_binding):
    """Disk/model logic with manually filled moments, not an optimizer update.

    This does not claim to qualify learning or the original decoder/score: the
    ordinary decoder/score are stubbed while actual native inference is used.
    """
    c = toy_common(tmp_path)
    unit = {"unit_id": "F001__F__seed42", "fold_id": "F001", "mode": "F", "seed": 42, "phase": "P0"}
    lock, lock_sha = {"input_binding": {"a": 1}, "source_target_binding": {"b": 2}}, "a" * 64
    c.verify_lock = lambda: (lock, lock_sha)
    model = NativeCurveInformationProbe(42)
    bound = {"selected_state_sha256": state_sha(model.base)}
    c.selected_h = lambda registered, given: bound
    optimizer = r.training.make_optimizer(model)
    # Explicit artificial state, not the product of a learning step.
    for parameter in r.training.trainable_parameters(model):
        optimizer.state[parameter] = {"step": torch.tensor(1.), "exp_avg": torch.zeros_like(parameter),
                                      "exp_avg_sq": torch.zeros_like(parameter)}
    c.old.dense_from_queries = lambda queries, history: np.concatenate(
        (history, np.repeat(queries[:, :1], 4900, axis=1)), axis=1).astype(np.float32)

    def fake_score(prediction, values):
        valid = values["mask"].copy()
        valid[:, :100] = False
        return {"full": {"mae": .2}}, [], valid
    c.old.score_predictions = fake_score
    values = role("source-val", "a")
    directory = c.private_run(unit)
    directory.mkdir(parents=True)
    assessed = r.evaluate_source(model, values, "F", common=c)
    r.save_evaluation(directory, "selected", values, assessed, common=c)
    checkpoint = {"schema": "NATIVE_CURVE_FORMAL_CHECKPOINT_V1", "unit": unit, "lock_sha256": lock_sha,
        "input_binding": {"a": 9} if wrong_binding else lock["input_binding"],
        "source_target_binding": lock["source_target_binding"], "selected_H_binding": bound,
        "contract": c.CONTRACT, "base_state_sha256": state_sha(model.base), "model_state_sha256": state_sha(model),
        "epoch": 1, "cursor": {"epoch": 1, "epoch_complete": True, "batch_start": 1},
        "orders": [{"rows": 1}], "history": [{}], "attempt": {"optimizer_steps": 1},
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "rng": r.rng_state(torch.Generator().manual_seed(42))}
    path = directory / "selected.pt"
    torch.save(checkpoint, path)
    attempt = {"checkpoint_restore_attempts": 0, "checkpoint_restores_completed": 0}
    if wrong_binding:
        with pytest.raises(RuntimeError, match="FROZEN_SOURCE_BINDING"):
            r._restore_source(path, digest(path), "selected", unit, lock_sha, values, directory, attempt,
                              lambda **position: None, common=c)
    else:
        _, _, _, replay = r._restore_source(path, digest(path), "selected", unit, lock_sha, values, directory,
                                           attempt, lambda **position: None, common=c)
        assert replay["status"] == "PASS" and all(all(view.values()) for view in replay["checks"].values())
        assert replay["additional_optimizer_steps"] == 0
    assert attempt["checkpoint_restore_attempts"] == attempt["checkpoint_restores_completed"] == 1
