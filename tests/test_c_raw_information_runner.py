"""Synthetic tensors/metadata only; optimizer construction is forbidden."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import run_c_raw_information as r


@pytest.fixture(autouse=True)
def no_optimizer(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No actual optimizer may be constructed in this suite")
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)


def values(role, n=2, d=4):
    return dict(role=role, S=np.zeros((n, d), np.float32),
                soh_encoded=np.zeros((n, 100), np.float32), z100=np.ones(n, np.float32),
                target=np.zeros((n, 5000), np.float32), mask=np.ones((n, 5000), bool),
                ids=np.asarray([role+str(i) for i in range(n)], dtype="U32"), domains=np.asarray(["synthetic"]*n))


def test_masked_loss_uses_only_valid_count_and_nan_slots_have_zero_gradient():
    prediction = torch.full((1, 128), float("nan"))
    prediction[0, :2] = torch.tensor([2., 4.])
    prediction.requires_grad_()
    target = torch.full((1, 128), float("nan"))
    target[0, :2] = 1.
    valid = torch.zeros((1, 128), dtype=torch.bool)
    valid[0, :2] = True
    loss, squared_error, count = r.masked_query_mse(prediction, target, valid)
    assert count == 2 and squared_error.item() == 10. and loss.item() == 5.
    loss.backward()
    assert torch.equal(prediction.grad[0, :2], torch.tensor([1., 3.]))
    assert torch.equal(prediction.grad[0, 2:], torch.zeros(126))


def test_empty_and_bad_query_support_fail_closed_without_any_optimizer():
    data = torch.full((2, 128), float("nan"))
    mask = torch.zeros_like(data, dtype=torch.bool)
    assert r.masked_query_mse(data, data, mask) == (None, None, 0)
    mask[0, 0] = True
    with pytest.raises(RuntimeError, match="NONFINITE_SUPPORTED"):
        r.masked_query_mse(data, data, mask)
    with pytest.raises(RuntimeError, match="128_QUERY_MASK"):
        r.masked_query_mse(data, data, mask.float())


def test_source_roles_and_common_feature_support_are_enforced():
    train, validation = values("source-train"), values("source-val", n=1)
    r.validate_source_roles(train, validation)
    for role in ("inner", "outer", "test", "source-train"):
        bad = dict(validation, role=role)
        with pytest.raises(RuntimeError, match="ROLE_REQUIRED"):
            r.validate_source_roles(train, bad)
    with pytest.raises(RuntimeError, match="ROLE_REQUIRED"):
        r.validate_source_roles(validation, train)
    with pytest.raises(RuntimeError, match="WIDTH_CHANGED"):
        r.validate_source_roles(train, values("source-val", d=3))
    bad = copy.deepcopy(validation)
    bad["ids"][0] = train["ids"][0]
    with pytest.raises(RuntimeError, match="OVERLAP"):
        r.validate_source_roles(train, bad)


def test_exact_32_registered_queue_and_duplicate_or_reordered_matrix_rejected():
    units = r.c.units()
    assert len(r.registered_units({"units": units})) == 32
    assert len({u["unit_id"] for u in units}) == 32
    assert {u["group"] for u in units} == {"H", "HM", "HMR", "HMRD"}
    for bad in (units[:-1], units+[units[0]], list(reversed(units)), [units[0]]*32):
        with pytest.raises(RuntimeError, match="32_SOURCE_UNITS"):
            r.registered_units({"units": bad})


def test_all_information_groups_share_row_index_shuffle_for_each_seed():
    for seed in (42, 3407):
        generators = [torch.Generator().manual_seed(seed) for _ in r.c.GROUPS]
        digests = []
        for _ in range(4):
            results = [r.epoch_order(generator, 37) for generator in generators]
            assert all(torch.equal(order, results[0][0]) and digest == results[0][1] for order, digest in results)
            assert sorted(results[0][0].tolist()) == list(range(37))
            digests.append(results[0][1])
        assert len(set(digests)) == 4


def test_partial_and_failed_receipts_never_load_source_or_retry(tmp_path, monkeypatch):
    unit = r.c.units()[0]
    private, public = tmp_path / "private", tmp_path / "public" / "source_receipt.json"
    monkeypatch.setattr(r.c, "private_run", lambda u: private)
    monkeypatch.setattr(r.c, "receipt_path", lambda u: public)
    def forbidden(*args, **kwargs): raise AssertionError("No source/model load is allowed")
    monkeypatch.setattr(r.c, "load_unit_data", forbidden)
    monkeypatch.setattr(r.c, "build_for_unit", forbidden)
    private.mkdir()
    (private / "CLAIM.json").write_text("artificial claimed attempt")
    with pytest.raises(RuntimeError, match="PARTIAL_ATTEMPT"):
        r.train_unit(unit, {"units": r.c.units()}, "synthetic-lock")
    r.c.jwrite(public, dict(status="FAILED", unit=unit, lock_sha256="synthetic-lock"))
    with pytest.raises(RuntimeError, match="NO_AUTOMATIC_RETRY"):
        r.train_unit(unit, {"units": r.c.units()}, "synthetic-lock")


def test_complete_skip_checks_recorded_hashes_without_fitting_or_checkpoint_decode(tmp_path, monkeypatch):
    unit = r.c.units()[0]
    private, public = tmp_path / "private", tmp_path / "public" / "source_receipt.json"
    monkeypatch.setattr(r.c, "private_run", lambda u: private)
    monkeypatch.setattr(r.c, "receipt_path", lambda u: public)
    def forbidden(*args, **kwargs): raise AssertionError("No array/model load or fitting is allowed")
    monkeypatch.setattr(r.c, "load_unit_data", forbidden)
    monkeypatch.setattr(r.c, "build_for_unit", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    private.mkdir()
    names = ("CLAIM.json", "DONE.json", "history.json", "ledger.json", "orders.json", "gradient.json",
             "selected.pt", "last.pt", "replay.json", "validation_predictions_labels_masks.npz", "validation_metrics.json")
    for name in names: (private / name).write_bytes(b"synthetic opaque artifact, not a real model")
    execution = public.parent / "execution_receipt.json"
    r.c.jwrite(execution, dict(status="COMPLETE", unit=unit, lock_sha256="synthetic-lock"))
    receipt = dict(status="COMPLETE", unit=unit, lock_sha256="synthetic-lock",
                   private_artifact_sha256={name:r.c.sha(private/name) for name in names},
                   execution_receipt_sha256=r.c.sha(execution))
    r.c.jwrite(public, receipt)
    (private / "independent_future_review").mkdir()
    assert r.train_unit(unit, {"units":r.c.units()}, "synthetic-lock") == receipt
    (private / "selected.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="ARTIFACT_CHANGED"):
        r.train_unit(unit, {"units":r.c.units()}, "synthetic-lock")


def test_no_command_does_not_train_or_verify_real_lock(monkeypatch, capsys):
    def forbidden(*args, **kwargs): raise AssertionError("Default CLI must be inert")
    monkeypatch.setattr(r, "run", forbidden)
    monkeypatch.setattr(r.c, "verify_lock", forbidden)
    assert r.main([]) == 0
    assert "usage:" in capsys.readouterr().out
