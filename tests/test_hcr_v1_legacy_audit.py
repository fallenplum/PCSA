"""Only fabricated exports and metadata; no real cache/checkpoint is read."""
import copy
import io
import zipfile

import numpy as np
import pytest

from scripts.hcr_v1 import legacy_validation_audit as audit


def make_export(path, *, duplicate=False):
    names = np.array(["private_a"] * 100 + ["private_b"] * 100)
    ks = np.tile(np.arange(1, 101, dtype=np.int16), 2)
    pred = np.arange(200, dtype=np.float32)[:, None] * np.ones((1, 5000), dtype=np.float32)
    mask = np.zeros_like(pred, dtype=np.uint8)
    mask[:, 100:203] = 1
    np.savez_compressed(path, file_name=names, context_cycles=ks,
                        prediction_normalized=pred, target_normalized=pred + 1, mask=mask)
    if duplicate:
        with zipfile.ZipFile(path, "a") as archive:
            body = io.BytesIO()
            np.save(body, names, allow_pickle=False)
            archive.writestr("file_name.npy", body.getvalue())
    return pred


def test_queue_first_then_selected_numeric_rows_and_field_boundary(tmp_path):
    path = tmp_path / "fake.npz"
    pred = make_export(path)
    headers = audit.export_headers(path, 200)
    names = audit.selected_rows(path, "file_name", list(range(200)), headers, identity=True)
    ks = audit.selected_rows(path, "context_cycles", list(range(200)), headers, identity=True)
    rows, chosen = audit.qualify_queue(names, ks, ["private_a", "private_b"], ["private_train"], ["private_outer"])
    assert rows == [99, 199] and chosen == ["private_a", "private_b"]
    selected = audit.selected_rows(path, "prediction_normalized", rows, headers, identity=False)
    assert np.array_equal(selected, pred[[99, 199]])
    with pytest.raises(ValueError, match="PHASE"):
        audit.selected_rows(path, "target_normalized", [0], headers, identity=True)
    with pytest.raises(ValueError, match="UNIQUE"):
        audit.selected_rows(path, "mask", [99, 99], headers, identity=False)


def test_queue_missing_duplicate_context_or_train_member_fails_before_scoring():
    names = np.array(["v"] * 100)
    ks = np.arange(1, 101, dtype=np.int16)
    for bad in (np.r_[ks[:-1], 99], np.r_[0, ks[1:]]):
        with pytest.raises(ValueError, match="ALL_K"):
            audit.qualify_queue(names, bad, ["v"], ["t"], ["o"])
    with pytest.raises(ValueError, match="MEMBERSHIP"):
        audit.qualify_queue(np.array(["t"] * 100), ks, ["v"], ["t"], ["o"])
    with pytest.raises(ValueError, match="MEMBERSHIP"):
        audit.qualify_queue(names[:-1], ks[:-1], ["v"], ["t"], ["o"])


def test_duplicate_or_extra_zip_members_and_wrong_shape_fail(tmp_path):
    path = tmp_path / "duplicate.npz"
    with pytest.warns(UserWarning):
        make_export(path, duplicate=True)
    with pytest.raises(ValueError, match="MEMBERS"):
        audit.export_headers(path, 200)
    clean = tmp_path / "clean.npz"
    make_export(clean)
    with pytest.raises(ValueError, match="SHAPE"):
        audit.export_headers(clean, 100)


def test_native_error_decomposition_empty_windows_and_real_tau_grid():
    p = np.zeros(5000, np.float32)
    y = np.zeros(5000, np.float32)
    mask = np.zeros(5000, np.uint8)
    mask[100:102] = 1
    p[100:102] = [1, 3]
    rows = audit.battery_windows(p, y, mask, battery_id="private", domain="d", fold="f", seed=42)
    full = rows[0]
    native_p = (p * np.float32(.2) + np.float32(.8)).astype(np.float64)
    errors = native_p[100:102] - float(np.float32(.8))
    assert full["bias"] == pytest.approx(float(errors.mean()))
    assert full["mse"] == pytest.approx(full["level_mse"] + full["centered_mse"], abs=1e-12)
    assert full["centered_rmse"] == pytest.approx(float(errors.std()))
    far = rows[-1]
    assert far["valid_points"] == 0 and far["mae"] is None
    assert far["requested_tau_stop"] == 4999 and far["available_grid_tau_stop"] == 4900
    mask[100] = 0
    with pytest.raises(ValueError, match="MASK_CONTRACT"):
        audit.battery_windows(p, y, mask, battery_id="x", domain="d", fold="f", seed=42)


def test_mape_denominator_is_distinct_from_mae_and_nan_supported_is_rejected():
    p = np.zeros(5000, np.float32)
    y = np.zeros(5000, np.float32)
    y[100] = -4  # Native zero capacity: no MAPE support, still MAE support.
    mask = np.zeros(5000, np.uint8)
    mask[100:102] = 1
    rows = audit.battery_windows(p, y, mask, battery_id="v", domain="d", fold="f", seed=42)
    assert rows[0]["valid_points"] == 2 and rows[0]["ape_points"] == 1
    assert rows[0]["mae"] > 0 and rows[0]["mape_percent"] == 0
    p[101] = np.nan
    with pytest.raises(ValueError, match="NONFINITE"):
        audit.battery_windows(p, y, mask, battery_id="v", domain="d", fold="f", seed=42)


def test_equal_domain_macro_differs_from_pooled_battery_and_seed_pair_guard():
    records = []
    for seed in (42, 2024):
        for name, domain, amplitude in (("a", "large", 1), ("b", "large", 1), ("c", "small", 3)):
            p = np.ones(5000, np.float32) * amplitude
            m = np.zeros(5000, np.uint8)
            m[100:103] = 1
            records.extend(audit.battery_windows(p, np.zeros(5000, np.float32), m,
                           battery_id=name, domain=domain, fold="f", seed=seed))
    summary = audit.aggregate(records)
    full = next(r for r in summary if r["seed"] == 42 and r["window"] == "full" and r["scope"] == "ALL")
    assert full["mae"] == pytest.approx(.4, abs=1e-7)
    assert full["mae"] != pytest.approx((.2 + .2 + .6) / 3, abs=1e-7)
    assert len(audit.seed_average(records)) == 18
    with pytest.raises(ValueError, match="PAIR"):
        audit.seed_average(records[:-1])


def metadata_fixture():
    split = {"train": ["train"], "val": ["val"], "test": ["outer"]}
    manifest = {"dataset": "HUST", "model": "CPTransformer", "seed": 42,
                "epochs_override_smoke_only": None,
                "locks": {"data_sha256": audit.FOLD_SHA["HUST"], "config_sha256": audit.CONFIG_SHA,
                          "split_sha256": "old_split"}}
    repair = {"type": "legacy_split_rebind", "role_sets_verified": True,
              "legacy_split_sha256": "old_split", "current_split_sha256": "new_split",
              "original_done_sha256": "old_done_hash"}
    done = {"dataset": "HUST", "model": "CPTransformer", "seed": 42,
            "status": "complete", "formal_table_eligible": True,
            "data_sha256": audit.FOLD_SHA["HUST"], "config_sha256": audit.CONFIG_SHA,
            "split_sha256": "new_split", "legacy_split_sha256": "old_split", "provenance_repair": repair}
    selection = {"status": "VALIDATION_LOCKED", "test_accessed": False, "best_epoch": 2,
                 "checkpoint_sha256": "a" * 64}
    args = {"model": "CPTransformer", "dataset": "Li_ion", "input_mode": "current_voltage",
            "pred_len": 5000, "early_cycle_threshold": 100, "context": 100, "d_model": 128,
            "d_ff": 256, "e_layers": 6, "dropout": .2, "batch_size": 512,
            "learning_rate": .00005, "weight_decay": .01, "train_epochs": 250, "patience": 50,
            "seal_test_during_training": True, "split_json_path": "HUST.json", "corpus_path": "HUST.npz"}
    entry = {"stage": "li_lodo", "dataset": "HUST", "model": "CPTransformer", "seed": 42,
             "test_validation_sets_match": True, "validation_count": 1, "test_count": 1,
             "legacy_split_sha256": "old_split", "current_split_sha256": "new_split",
             "repaired_done_sha256": "new_done_hash", "original_done_sha256": "old_done_hash"}
    repair_audit = {"status": "APPLIED", "cells": [entry]}
    backup = {**done, "split_sha256": "old_split"}
    return split, manifest, done, selection, args, repair_audit, backup


def test_rebind_requires_exact_repair_and_original_backup_identity():
    split, manifest, done, selection, args, repair_audit, backup = metadata_fixture()
    def check(a):
        return audit.validate_metadata("HUST", 42, split, manifest, done, selection, args, a,
            split_sha="new_split", done_sha="new_done_hash", backup=backup, backup_sha="old_done_hash")
    assert check(repair_audit)["legacy_split_rebound"]
    bad = copy.deepcopy(repair_audit)
    bad["cells"][0]["test_validation_sets_match"] = False
    with pytest.raises(ValueError, match="REPAIR_IDENTITY"):
        check(bad)
    with pytest.raises(ValueError, match="BACKUP"):
        audit.validate_metadata("HUST", 42, split, manifest, done, selection, args, repair_audit,
            split_sha="new_split", done_sha="new_done_hash", backup=None, backup_sha="old_done_hash")
