"""Information-boundary and native-label support tests; no efficacy fitting."""
import copy
import json
import numpy as np
import pytest

from scripts.signal_only_4lodo_epo import data


def fixture_inputs():
    raw = np.zeros((100, 2, 3, 150), np.float32)
    raw[:, :, 0] = 3.7
    raw[:, :, 1] = 1.
    raw[:, :, 2] = np.linspace(0, 2, 150)
    return {"RAW": raw, "point_valid": np.ones((100, 2, 150), bool)}


def test_encoder_ignores_soh_metadata_and_future_members():
    a = fixture_inputs()
    x, m = data.signal_inputs(a)
    b = copy.deepcopy(a)
    b.update(soh_input=np.full(100, np.nan), cycle_features="forbidden",
             nominal_capacity=999999., future=np.full((5000, 99), np.inf),
             temperature=-273., dataset_id="target", eol_index=190)
    xx, mm = data.signal_inputs(b)
    assert np.array_equal(x, xx)
    assert np.array_equal(m, mm)


def test_missing_nan_is_masked_before_scaling():
    row = fixture_inputs()
    row["point_valid"][3, 1, 70] = False
    row["RAW"][3, 1, :, 70] = np.nan
    raw, mask = data.signal_inputs(row)
    scale = data.scaler_from_statistics([data.signal_statistics(raw, mask)])
    out = data.standardize(raw, mask, scale)
    assert np.isfinite(out).all()
    assert np.array_equal(out[3, 1, 70], np.zeros(3, np.float32))


def test_observed_nan_rejected():
    row = fixture_inputs(); row["RAW"][1, 0, 0, 10] = np.nan
    with pytest.raises(RuntimeError, match="NONFINITE_OBSERVED_SIGNAL"):
        data.signal_inputs(row)


def test_zero_train_std_is_one_and_unseen_magnitude_not_clipped():
    row = fixture_inputs()
    x, m = data.signal_inputs(row)
    scale = data.scaler_from_statistics([data.signal_statistics(x, m)])
    assert scale["scale"][:2] == [1., 1.]
    assert scale["zero_variance_channels"] == [0, 1]
    test_x = x.copy(); test_x[..., 0] += 10000
    normalized = data.standardize(test_x, m, scale)
    assert np.allclose(normalized[..., 0], 10000)
    assert scale["mean"][0] == pytest.approx(3.7, rel=1e-6)


def test_scaler_is_channel_pooled_not_storage_position_specific():
    x, m = data.signal_inputs(fixture_inputs())
    scale = data.scaler_from_statistics([data.signal_statistics(x, m)])
    assert np.asarray(scale["mean"]).shape == (3,)
    assert scale["point_index_specific"] is False
    perm = np.random.default_rng(19).permutation(150)
    other = data.scaler_from_statistics([data.signal_statistics(x[:, :, perm], m[:, :, perm])])
    assert np.allclose(scale["mean"], other["mean"], rtol=0, atol=1e-14)
    # Reduction order may change FP64's last bits; no point-specific scaler.
    assert np.allclose(scale["scale"], other["scale"], rtol=0, atol=1e-12)


def test_constant_noninteger_source_cannot_create_tiny_scale_by_cancellation():
    values = np.full((100, 2, 150, 3), np.float32(1.234567), np.float32)
    mask = np.ones(values.shape[:-1], bool)
    stats = data.signal_statistics(values, mask)
    scaler = data.scaler_from_statistics([stats] * 99)
    assert scaler["zero_variance_channels"] == [0, 1, 2]
    assert scaler["scale"] == [1., 1., 1.]


def test_parallel_m2_matches_direct_population_variance():
    rng = np.random.default_rng(73)
    a = rng.normal(10000., .002, (5, 7, 3)).astype(np.float64)
    b = rng.normal(10001., .003, (4, 6, 3)).astype(np.float64)
    stats = [data.signal_statistics(x, np.ones(x.shape[:-1], bool)) for x in (a, b)]
    scaler = data.scaler_from_statistics(stats)
    all_x = np.concatenate((a.reshape(-1, 3), b.reshape(-1, 3)))
    assert np.allclose(scaler["mean"], all_x.mean(0), rtol=0, atol=1e-10)
    assert np.allclose(scaler["scale"], all_x.std(0), rtol=0, atol=1e-10)


def test_target_support_projection_changes_only_support_not_labels():
    index = np.full(5000, -1, np.int64)
    index[np.array([0, 2, 99, 101, 105, 109])] = np.arange(6)
    state = np.zeros(5000, np.uint8)
    state[np.array([0, 2, 99, 101, 105, 109])] = [1, 3, 1, 1, 2, 3]
    projected = data.project_capacity_support(index, state)
    assert np.array_equal(projected[:6], [1, 3, 1, 1, 2, 3])
    assert not projected[6:].any()


def test_support_mapping_rejects_duplicate_ordinal_rows():
    index = np.full(5000, -1, np.int64); index[:2] = 0
    with pytest.raises(RuntimeError, match="NOT_UNIQUE"):
        data.project_capacity_support(index, np.ones(5000, np.uint8))


def test_loss_and_score_supports_are_distinct_and_legacy_preserved():
    y = np.ones(5000, np.float32); y[103] = -4.
    original = y.copy()
    old = np.zeros(5000, bool); old[100:106] = True
    state = np.zeros(5000, np.uint8); state[100:106] = [1, 2, 3, 1, 0, 1]
    loss, score, legacy = data.target_masks(y, old, state)
    assert np.array_equal(np.flatnonzero(loss), [100, 103, 105])
    assert np.array_equal(np.flatnonzero(score), [100, 105])
    assert np.array_equal(np.flatnonzero(legacy), [100, 101, 102, 104, 105])
    assert np.array_equal(y, original)


def test_no_target_access_before_seal(tmp_path):
    with pytest.raises(RuntimeError, match="TARGET_LABELS_REQUIRE_SOURCE_SELECTION_SEAL"):
        data.load_role("HUST", "test", output_root=tmp_path, with_labels=True)


def test_invalid_seal_rejected(tmp_path):
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({"status": "ALL_SOURCE_SELECTIONS_SEALED", "phase1_complete": True,
        "ridge_selections_complete": True, "confirmation_decision": "SKIP", "expected_units": ["only_one"],
        "unit_receipts": {"only_one": "a" * 64}}))
    with pytest.raises(RuntimeError, match="INCOMPLETE_SOURCE_SELECTION_SEAL"):
        data._verify_target_seal(seal)


def _make_seal(tmp_path, monkeypatch, decision="SKIP"):
    public = tmp_path / "public"
    lock = tmp_path / "EXPERIMENT_LOCK.json"
    lock.write_text('{"frozen":true}\n')
    monkeypatch.setattr(data.c, "PUBLIC", public)
    monkeypatch.setattr(data.c, "LOCK", lock)
    lock_sha = data.c.sha(lock)
    units = data.c.units(False) + (data.c.units(True) if decision == "RUN" else [])
    receipts = {}
    for unit in units:
        path = public / "fits" / (unit["name"] + ".json")
        data.c.write(path, {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha})
        receipts[unit["name"]] = data.c.sha(path)
    for fold in data.c.FOLDS:
        for family in ("RAW_SUMMARY", "PATH_SUMMARY"):
            name = fold + "_" + family
            path = public / "ridge" / (name + ".json")
            data.c.write(path, {"status": "COMPLETE", "fold": fold, "family": family, "lock_sha256": lock_sha})
            receipts[name] = data.c.sha(path)
    result = {"status": "ALL_SOURCE_SELECTIONS_SEALED", "phase1_complete": True,
              "ridge_selections_complete": True, "confirmation_decision": decision,
              "expected_units": sorted(receipts), "unit_receipts": receipts,
              "experiment_lock_sha256": lock_sha}
    seal = tmp_path / "SEAL.json"
    data.c.write(seal, result)
    return seal, result


def test_exact_twenty_plus_eight_receipt_seal_passes(tmp_path, monkeypatch):
    seal, record = _make_seal(tmp_path, monkeypatch)
    assert len(record["expected_units"]) == 28
    assert data._verify_target_seal(seal) == record


def test_confirmation_requires_all_twentyfour_additional_receipts(tmp_path, monkeypatch):
    seal, record = _make_seal(tmp_path, monkeypatch, decision="RUN")
    assert len(record["expected_units"]) == 52
    data._verify_target_seal(seal)
    record["expected_units"].remove(data.c.units(True)[0]["name"])
    data.c.write(seal, record)
    with pytest.raises(RuntimeError, match="INCOMPLETE_SOURCE_SELECTION_SEAL"):
        data._verify_target_seal(seal)


def test_receipt_modified_after_seal_is_rejected(tmp_path, monkeypatch):
    seal, _ = _make_seal(tmp_path, monkeypatch)
    name = data.c.units(False)[0]["name"]
    data.c.write(data.c.PUBLIC / "fits" / (name + ".json"), {"status": "FAILED"})
    with pytest.raises(RuntimeError, match="SEALED_UNIT_RECEIPT_CHANGED"):
        data._verify_target_seal(seal)


def test_lock_modified_after_seal_is_rejected(tmp_path, monkeypatch):
    seal, _ = _make_seal(tmp_path, monkeypatch)
    data.c.LOCK.write_text('{"different":true}\n')
    with pytest.raises(RuntimeError, match="SOURCE_SELECTION_SEAL_LOCK_CHANGED"):
        data._verify_target_seal(seal)
