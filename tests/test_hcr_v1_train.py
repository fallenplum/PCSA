"""Pure/synthetic trainer guard, weighting and mock-step regressions.

No actual fit, optimizer construction/update, real corpus or weights are used.
"""
from dataclasses import asdict, replace
import inspect
import json

import numpy as np
import pytest
import torch

from scripts.hcr_v1 import train
from scripts.hcr_v1.data import SourceRoles
from scripts.hcr_v1.source_batches import SourceArrays


def synthetic_source():
    rows = (3, 1, 4)
    arrays = SourceArrays(rows, np.zeros((3, 100, 3, 300), dtype=np.float32),
        np.ones((3, 100, 1), dtype=np.float32), np.ones((3, 5000), dtype=np.float32),
        np.ones((3, 5000), dtype=bool), ("b3", "b1", "b4"), ("c", "b", "d"),
        np.full(3, 5000, dtype=np.int64))
    roles = SourceRoles("HUST", (1, 4), (3,), (1, 3, 4),
        ("outer0", "b1", "outer2", "b3", "b4"), ("HUST", "b", "HUST", "c", "d"), "split")
    return arrays, roles


def test_pools_use_global_roles_and_local_battery_major_k():
    arrays, roles = synthetic_source()
    assert np.array_equal(train.source_sample_pool(arrays, roles, "train"), np.arange(100, 300))
    assert np.array_equal(train.source_sample_pool(arrays, roles, "val"), np.arange(100))
    with pytest.raises(ValueError, match="TRAIN_VAL"):
        train.source_sample_pool(arrays, roles, "test")
    with pytest.raises(ValueError, match="MEMBERSHIP"):
        train.source_sample_pool(replace(arrays, rows=(0, 1, 4)), roles, "train")


def test_source_shapes_identity_and_native_consistency_fail_closed():
    arrays, roles = synthetic_source()
    train._validate_source(arrays, roles)
    with pytest.raises(ValueError, match="IDENTITIES"):
        train._validate_source(replace(arrays, names=("outer0", "b1", "b4")), roles)
    with pytest.raises(ValueError, match="CONTIGUOUS"):
        broken = arrays.valid.copy()
        broken[0, 200] = False
        train._validate_source(replace(arrays, valid=broken), roles)


def test_array_fingerprint_changes_for_values_rows_and_identity():
    arrays, _ = synthetic_source()
    original = train.source_arrays_fingerprint(arrays)
    changed = arrays.S.copy()
    changed[0, 0, 0] += .01
    assert original != train.source_arrays_fingerprint(replace(arrays, S=changed))
    assert original != train.source_arrays_fingerprint(replace(arrays, rows=(1, 3, 4)))
    assert original != train.source_arrays_fingerprint(replace(arrays, names=("other", "b1", "b4")))


def test_no_authorization_rejects_before_optimizer_or_model(monkeypatch, tmp_path):
    arrays, roles = synthetic_source()
    def forbidden(*args, **kwargs):
        raise AssertionError("Optimizer/model must not be constructed")
    monkeypatch.setattr(train.torch.optim, "AdamW", forbidden)
    monkeypatch.setattr(train, "HCRModel", forbidden)
    with pytest.raises(ValueError, match="AUTHORIZATION"):
        train.fit_unit(arrays, roles, tmp_path, authorization=None,
                       options=train.TrainingOptions(microbatch=32))
    assert not (tmp_path / "CLAIM.json").exists()


def authorization_fixture(tmp_path):
    arrays, roles = synthetic_source()
    options = train.TrainingOptions(microbatch=32)
    units = [{"unit_id": f"{fold}__{arm}__seed{seed}", "fold": fold, "arm": arm, "seed": seed}
             for fold in train.FOLDS for arm in train.ARMS for seed in train.SEEDS]
    unit = next(item for item in units if item["fold"] == roles.fold)
    lock = {"status": "FROZEN_HCR_P2_SOURCE_ONLY", "base_sha": train.BASE_SHA,
        "p1_status": "PASS", "source_only": True, "outer_allowed": False,
        "max_formal_fits": 20, "runtime": asdict(options), "units": units,
        "source_sha256": {path: train.sha(train.ROOT / path) for path in train.REQUIRED_SOURCE_FILES},
        "split_sha256": {roles.fold: roles.split_sha256}, "corpus_sha256": "0" * 64,
        "source_arrays_sha256": {roles.fold: train.source_arrays_fingerprint(arrays)}}
    path = tmp_path / "synthetic_protocol_lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    authorization = train.FitAuthorization(path, train.sha(path), unit["unit_id"])
    output = train.ROOT / "outputs/hcr_v1/P2" / unit["unit_id"]
    return arrays, roles, options, lock, authorization, output


def test_frozen_matrix_and_in_memory_source_guard_without_fit(tmp_path):
    arrays, roles, options, lock, authorization, output = authorization_fixture(tmp_path)
    checked, unit = train.validate_authorization(arrays, roles, output, authorization, options)
    assert checked == lock and unit["unit_id"] == authorization.unit_id
    changed = arrays.X.copy()
    changed[0, 0, 0, 0] = .1
    with pytest.raises(ValueError, match="IN_MEMORY"):
        train.validate_authorization(replace(arrays, X=changed), roles, output, authorization, options)
    with pytest.raises(ValueError, match="PRIVATE_UNIT_OUTPUT"):
        train.validate_authorization(arrays, roles, tmp_path / "elsewhere", authorization, options)


@pytest.mark.parametrize("mutation,expected", [
    ("p1", "P1_PASS"), ("outer", "P1_PASS"), ("matrix", "20_FIT"), ("runtime", "RUNTIME"),
])
def test_guard_rejects_stage_outer_matrix_or_runtime_changes(tmp_path, mutation, expected):
    arrays, roles, options, lock, authorization, output = authorization_fixture(tmp_path)
    if mutation == "p1":
        lock["p1_status"] = "NOT_RUN"
    elif mutation == "outer":
        lock["outer_allowed"] = True
    elif mutation == "matrix":
        lock["units"] = lock["units"][:-1]
    else:
        lock["runtime"]["microbatch"] = 64
    authorization.protocol_lock_path.write_text(json.dumps(lock), encoding="utf-8")
    authorization = replace(authorization, protocol_lock_sha256=train.sha(authorization.protocol_lock_path))
    with pytest.raises(ValueError, match=expected):
        train.validate_authorization(arrays, roles, output, authorization, options)


def test_unqualified_runtime_has_no_fallback():
    for values in ({"microbatch": 16}, {"microbatch": 32, "effective_batch": 128},
                   {"microbatch": 32, "device": "cpu"}, {"microbatch": 32, "amp_fp16": False},
                   {"microbatch": 32, "query_chunk_size": 500},
                   {"microbatch": 32, "use_checkpoint": False}):
        with pytest.raises(ValueError):
            train.TrainingOptions(**values)


def test_effective_denominators_equal_sum_of_micro_supports():
    arrays, _ = synthetic_source()
    indices = np.array([0, 99, 100, 145, 299], dtype=np.int64)
    full = train._effective_denominators(arrays, indices, mid_layers=2, device="cpu")
    pieces = [train._effective_denominators(arrays, piece, mid_layers=2, device="cpu")
              for piece in (indices[:2], indices[2:])]
    assert full.point_count == sum(item.point_count for item in pieces)
    assert torch.equal(full.delta_counts, sum(item.delta_counts for item in pieces))
    assert full.point_count == sum(5000 - (int(index) % 100 + 1) for index in indices)


def test_pooled_metric_uses_point_counts_not_micro_or_battery_means():
    prediction = torch.tensor([[9.0, 1.1, 1.1, 1.1], [9.0, 9.0, 9.0, .6]])
    target = torch.ones(2, 4)
    valid = torch.ones(2, 4, dtype=torch.bool)
    K = torch.tensor([1, 3])
    full = train._metric_sums(prediction, target, valid, K)
    pieces = sum(train._metric_sums(prediction[i:i+1], target[i:i+1], valid[i:i+1], K[i:i+1])
                 for i in range(2))
    torch.testing.assert_close(full, pieces, rtol=0, atol=0)
    result = train._metrics(full)
    assert result["valid_points"] == result["mape_points"] == 4
    assert result["mae"] == pytest.approx(.175, abs=1e-7)
    assert result["mape_percent"] == pytest.approx(17.5, abs=1e-5)


def test_mape_uses_native_positive_threshold_and_empty_rejects():
    pred = torch.tensor([[0., 1., .3]])
    target = torch.tensor([[1., .001, .2]])
    totals = train._metric_sums(pred, target, torch.ones(1, 3, dtype=torch.bool), torch.tensor([1]))
    assert train._metrics(totals)["mape_points"] == 1
    assert train._metrics(totals)["mape_percent"] == pytest.approx(50., abs=1e-5)
    with pytest.raises(ValueError, match="NONEMPTY"):
        train._metrics(torch.zeros(5, dtype=torch.float64))


def test_mock_grad_scaler_distinguishes_skipped_and_successful_steps():
    class FakeScaler:
        def __init__(self, skipped):
            self.scale = 16.
            self.skipped = skipped
            self.calls = []
        def get_scale(self):
            return self.scale
        def step(self, optimizer):
            self.calls.append(("step", optimizer))
        def update(self):
            self.calls.append(("update",))
            if self.skipped:
                self.scale /= 2
    for skipped in (False, True):
        scaler = FakeScaler(skipped)
        sentinel = object()
        assert train._scaled_optimizer_step(scaler, sentinel) is (not skipped)
        assert scaler.calls == [("step", sentinel), ("update",)]


def test_module_exposes_no_cli_and_no_old_runner_or_loader():
    source = inspect.getsource(train)
    assert "if __name__" not in source
    assert "run_paper_cell" not in source and "data_provider_soh" not in source
    assert "test_loader" not in source and "torch.optim.AdamW" in source
    assert "clip_grad" not in source
