"""Seven artificial/pure contracts; no optimizer construction or step."""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "scripts/autonomous_research_20261020/run_c_v1_l1_baseline.py"
spec = importlib.util.spec_from_file_location("c_v1_l1_baseline", MODULE)
run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run
spec.loader.exec_module(run)


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("ARTIFICIAL_SUITE_MUST_NOT_CONSTRUCT_OR_STEP_OPTIMIZER")
    monkeypatch.setattr(torch.optim.AdamW, "__init__", forbidden)
    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)


def payloads():
    common = {
        "status": run.LOCK_STATUS, "scope": run.SCOPE, "units": run.units(),
        "training_contract": copy.deepcopy(run.TRAINING_CONTRACT),
        "model_initialization": {}, "old_bindings": {}, "source_files": {},
        "source_code_sha256": {}, "environment": {}, "reviewed_implementation_commit": "synthetic",
        "formal_budget": {"new_l1_source_fits": 8, "old_mse_reused": 8},
        "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
        "inner_evaluations_allowed": 0, "outer_evaluations_allowed": 0,
    }
    return copy.deepcopy(common), copy.deepcopy(common)


def test_exact_eight_units_and_only_training_contract_loss_changes():
    assert len(run.units()) == len({u["unit_id"] for u in run.units()}) == 8
    assert all(u["arm"] == "BS_MLP" and u in run.base.formal_units() for u in run.units())
    old, new = dict(run.base.TRAINING_CONTRACT), dict(run.TRAINING_CONTRACT)
    assert old.pop("loss") == "masked_query_MSE_encoded"
    assert new.pop("loss") == "masked_query_L1_encoded"
    assert old == new
    with pytest.raises(RuntimeError, match="UNREGISTERED"):
        run.unit_spec("../../inner")


def test_l1_manual_mask_denominator_and_gradient_without_updates():
    difference = torch.tensor([[2., -4., float("nan")], [0., 1., 7.]], requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, True, False]])
    loss, absolute, count = run.loss_from_difference(difference, valid)
    assert count == 4
    assert absolute.item() == 7.
    assert loss.item() == 1.75
    loss.backward()
    torch.testing.assert_close(difference.grad, torch.tensor([[.25, -.25, 0.], [0., .25, 0.]]))


def test_empty_and_nonfinite_supported_queries_fail_closed():
    with pytest.raises(RuntimeError, match="EMPTY_QUERY"):
        run.loss_from_difference(torch.zeros((1, 2)), torch.zeros((1, 2), dtype=torch.bool))
    with pytest.raises(RuntimeError, match="NONFINITE_SUPPORTED"):
        run.loss_from_difference(torch.tensor([[float("nan")]]), torch.tensor([[True]]))


def test_old_factory_initialization_anchor_and_rng_preserved_on_artificial_input():
    torch.manual_seed(135)
    state = torch.get_rng_state().clone()
    model = run.base.build_model("BS_MLP", 42, .125).eval()
    assert torch.equal(state, torch.get_rng_state())
    same = run.base.build_model("BS_MLP", 42, .125).eval()
    assert run.base.state_sha(model) == run.base.state_sha(same)
    assert sum(p.numel() for p in model.parameters()) == 29440
    x, anchor = torch.zeros((2, 100)), torch.tensor([.2, .3])
    with torch.no_grad():
        first, shifted = model(x, anchor), model(x, anchor + .125)
    assert first.shape == (2, 128) and torch.isfinite(first).all()
    torch.testing.assert_close(shifted - first, torch.full_like(first, .125), atol=6e-8, rtol=0.)


def test_common_epoch_order_and_public_private_source_only_guards():
    history = [{"epoch": 1, "shuffle_order_sha256": "same"}]
    run.assert_common_epoch_order(history, 1, "same")
    with pytest.raises(RuntimeError, match="SHUFFLE_MISMATCH"):
        run.assert_common_epoch_order(history, 1, "different")
    # No fictitious old epoch is required after the old run has stopped.
    run.assert_common_epoch_order(history, 2, "new")
    public, private = payloads()
    run.validate_lock_payload(public, private)
    public["inner_evaluations_allowed"] = 1
    with pytest.raises(RuntimeError, match="SOURCE_ONLY"):
        run.validate_lock_payload(public, private)
    public, private = payloads()
    public["training_contract"]["lr"] = private["training_contract"]["lr"] = .01
    with pytest.raises(RuntimeError, match="ONLY_POINT_LOSS"):
        run.validate_lock_payload(public, private)
    public, private = payloads()
    private["units"] = private["units"][:-1]
    with pytest.raises(RuntimeError, match="PUBLIC_PRIVATE"):
        run.validate_lock_payload(public, private)


def test_claim_and_interrupted_attempt_cannot_automatically_restart(tmp_path):
    private, public = tmp_path / "private", tmp_path / "public"
    unit = run.units()[0]
    directory, _, prior = run.begin_unit(unit, "synthetic-lock", private, public)
    assert prior is None and (directory / "CLAIM.json").is_file()
    with pytest.raises(RuntimeError, match="NO_RETRY"):
        run.begin_unit(unit, "synthetic-lock", private, public)
    assert len(list(directory.glob("CLAIM.json"))) == 1


def test_completed_receipt_checks_opaque_artifacts_without_tensor_or_array_decode(tmp_path, monkeypatch):
    # Keep the artificial root short on Windows; production artifact paths are
    # shorter than pytest's verbose per-test directory plus this unit/file name.
    private, public = tmp_path.parent / "r" / "p", tmp_path.parent / "r" / "u"
    unit = run.units()[0]
    directory = private / unit["unit_id"]
    directory.mkdir(parents=True)
    artifacts = {}
    for name in sorted(run.REQUIRED_NEW_ARTIFACTS):
        p = directory / name
        p.write_bytes(b"synthetic-opaque-bytes-not-a-model-or-an-array")
        artifacts[name] = run.base.sha(p)
    receipt = dict(status="COMPLETE", scope=run.SCOPE, lock_sha256="synthetic-lock", **unit,
                   loss=run.TRAINING_CONTRACT["loss"], private_artifact_sha256=artifacts,
                   checkpoint_replay_max_query_difference=0.)
    run.base.jwrite(public / unit["unit_id"] / "source_receipt.json", receipt)
    def forbidden(*args, **kwargs):
        raise AssertionError("OPAQUE_HASH_CHECK_MUST_NOT_DECODE")
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    assert run.checked_receipt(unit["unit_id"], "synthetic-lock", private, public) == receipt
    (directory / "selected.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="ARTIFACT_CHANGED"):
        run.checked_receipt(unit["unit_id"], "synthetic-lock", private, public)
