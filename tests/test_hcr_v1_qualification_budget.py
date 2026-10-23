"""Synthetic budget/failure bookkeeping only; no real optimizer is created."""
import pytest
from scripts.hcr_v1 import qualify_training as q


def test_exhausted_budget_rejects_before_any_scaler_call(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "PRIVATE", tmp_path)
    counter = q.Counter()
    counter.value["attempts"] = 200
    with pytest.raises(ValueError, match="BUDGET_EXHAUSTED"):
        counter.step(None, None, "synthetic")
    assert counter.value["completed"] == 0


def test_failed_attempt_is_persisted_and_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "PRIVATE", tmp_path)
    counter = q.Counter()
    class FailingScaler:
        def step(self, optimizer):
            raise RuntimeError("synthetic failure")
    with pytest.raises(RuntimeError, match="synthetic failure"):
        counter.step(FailingScaler(), None, "synthetic")
    assert counter.value["attempts"] == counter.value["failed"] == 1
    assert counter.value["completed"] == counter.value["skipped"] == 0
    saved = q.data.json_read(tmp_path / "STEP_LEDGER.json")
    assert saved["events"][0]["status"] == "FAILED"
