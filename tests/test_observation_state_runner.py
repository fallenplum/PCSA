"""Source preparation/loss/gate acceptance on synthetic tensors only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import run_observation_state_audit as run
from scripts.autonomous_research_20261020.observation_state_metrics import compute_rows


def synthetic_row():
    generator = torch.Generator().manual_seed(930)
    return {"curves": torch.randn(100, 4, 300, generator=generator),
            "physical": torch.randn(100, 3, generator=generator),
            "cycle_mask": torch.ones(100, dtype=torch.bool),
            "anchor_soh": torch.tensor(.4), "target": torch.zeros(5000),
            "target_mask": torch.ones(5000, dtype=torch.bool),
            "source_index": torch.tensor(3), "battery_id": "artificial_cell", "dataset": "artificial_domain"}


def test_feature_definition_reference_before_bin_average_and_future_target_independence():
    row = synthetic_row()
    arrays = run.feature_arrays(SimpleNamespace(rows=[row]))
    raw = row["curves"][:, :3].numpy()
    first = raw[:5]
    low, high = np.quantile(first, [.25, .75], axis=0)
    expected_reference = np.minimum(np.maximum(first, low), high).mean(0)
    np.testing.assert_allclose(arrays["reference"][0], expected_reference.reshape(3, 15, 20).mean(-1).reshape(45), atol=1e-6)
    expected_observation = (raw - expected_reference).reshape(100, 3, 15, 20).mean(-1).reshape(100, 45)
    np.testing.assert_allclose(arrays["observations"][0, :, :45], expected_observation, atol=1e-6)
    np.testing.assert_array_equal(arrays["observations"][0, :, 45], row["physical"][:, 0])
    changed = dict(row)
    changed["target"] = row["target"].clone()
    changed["target"][100:] = 912
    other = run.feature_arrays(SimpleNamespace(rows=[changed]))
    for key in ("observations", "reference", "cycle_mask", "anchor"):
        np.testing.assert_array_equal(arrays[key], other[key])
    assert not np.array_equal(arrays["target"], other["target"])


def test_feature_missing_nan_mask_and_no_identity_or_future_fields_in_model_batch():
    row = synthetic_row()
    row["cycle_mask"][[1, 40]] = False
    row["curves"][[1, 40]] = float("nan")
    row["physical"][[1, 40]] = float("nan")
    arrays = run.feature_arrays(SimpleNamespace(rows=[row]))
    assert np.isfinite(arrays["observations"]).all()
    assert np.count_nonzero(arrays["observations"][0, [1, 40]]) == 0
    sample = run.FeatureDataset(arrays)[0]
    assert set(sample) == {"observations", "reference", "cycle_mask", "anchor", "target", "target_mask", "index"}
    assert "ids" not in sample and "domains" not in sample


def test_masked_loss_denominators_and_reference_warmup_guard():
    index = torch.tensor(np.rint(np.linspace(100, 4999, 128)).astype(np.int64))
    query = torch.full((2, 128), 2., requires_grad=True)
    target = torch.full((2, 5000), float("nan"))
    target[:, 100] = 1.
    mask = torch.zeros(2, 5000, dtype=torch.bool)
    mask[:, 100] = True
    aux = torch.ones(2, 100, dtype=torch.bool)
    aux[:, :5] = False
    prior = torch.ones(2, 100, 46, requires_grad=True)
    batch = {"target": target, "target_mask": mask, "observations": torch.zeros(2, 100, 46)}
    total, main, observation = run.losses(query, {"aux_mask": aux, "prior_prediction": prior}, batch, index)
    assert main.item() == 1. and observation.item() == 1.
    assert total.item() == pytest.approx(1.1)
    total.backward()
    assert torch.isfinite(query.grad).all() and torch.isfinite(prior.grad).all()
    poisoned = aux.clone()
    poisoned[:, 2] = True
    with pytest.raises(RuntimeError, match="EARLY_REFERENCE"):
        run.losses(query, {"aux_mask": poisoned, "prior_prediction": prior}, batch, index)
    with pytest.raises(RuntimeError, match="EMPTY_QUERY"):
        run.losses(query, {"aux_mask": aux, "prior_prediction": prior}, batch | {"target_mask": torch.zeros_like(mask)}, index)


def test_inner_outer_roles_rejected_before_any_file_access():
    for role in ("inner", "test", "outer"):
        with pytest.raises(RuntimeError, match="INNER_AND_OUTER_REFUSED"):
            run.load_arrays(run.TASKS[0], role, {})


def test_entire_gate_wiring_and_order_support(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(run, "PUBLIC", tmp_path / "public")
    target = np.zeros((2, 5000), dtype=np.float32)
    mask = np.ones_like(target, dtype=bool)
    for unit in run.units():
        error = .2 if unit["arm"] == "GENERIC" else .1
        rows = compute_rows(target + error, target, mask, ["a", "b"], ["x", "y"])
        run.write_json(run.PRIVATE / "runs" / unit["unit_id"] / "metrics_by_battery.json", rows)
        run.write_json(run.receipt_path(unit), {"status": "COMPLETE", "lock_sha256": "artificial",
                       "optimizer_updates": 0, "training_order_hashes": [{"epoch": 1, "source_order_sha256": "shared"}]})
    result = run.gate("P0", {}, "artificial")
    assert result["status"] == "PASS_QUALIFICATION_ONLY"
    assert all(result["checks"].values())
    assert len(result["comparisons"]) == 4 and result["inner_evaluations"] == 0
    result2 = run.gate("P1", {}, "artificial")
    assert result2["status"] == "PASS_QUALIFICATION_ONLY" and len(result2["comparisons"]) == 8
    failed = run.units()[1]
    wrong_order = run.read_json(run.receipt_path(failed))
    wrong_order["training_order_hashes"][0]["source_order_sha256"] = "different"
    run.write_json(run.receipt_path(failed), wrong_order)
    with pytest.raises(RuntimeError, match="PAIRED_SOURCE_ORDER"):
        run.gate("P0", {}, "artificial")
