"""Synthetic scoring/artifact-chain fixtures only; no real fits or checkpoints.

The .pt fixture is an inert byte string: finalization must hash it, never load
an object. Fabricated 20-fit metadata test guards; they are not research runs.
"""
from copy import deepcopy
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.hcr_v1 import finalize as module


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def mocked_artifacts(root, *, exports=True, padding_nan=False):
    """A complete *mock* ledger and tiny-support 5000-coordinate exports."""
    uid = "PRIVATE_SYNTHETIC_BATTERY_ID"
    folds = {fold: {"source_domains": ["D1"], "validation_cells": [{"battery_id": uid, "domain": "D1"}]}
             for fold in module.FOLDS}
    units = [{"unit_id": f"{arm}_{fold}_{seed}", "arm": arm, "fold": fold, "seed": seed,
              "output": f"outputs/hcr_v1/P2/{arm}_{fold}_{seed}"}
             for arm, fold, seed in product(module.ARMS, module.FOLDS, module.SEEDS)]
    sources = {}
    actual_root = Path(module.__file__).resolve().parents[2]
    for relative in module.REQUIRED_CODE:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((actual_root / relative).read_bytes())
        sources[relative] = digest(path)
    lock = {"status": "FROZEN_HCR_P2_SOURCE_ONLY", "source_only": True, "outer_allowed": False,
            "p1_status": "PASS", "max_formal_fits": 20, "source_sha256": sources,
            "finalization_fold_metadata_sha256": canonical_sha(folds), "units": units,
            "P1_optimizer_steps_spent": 44, "parameter_counts": {arm: 123 for arm in module.ARMS},
            "initial_state_sha256": {str(seed): {arm: "c" * 64 if arm != "A_native_anchor" else "d" * 64
                for arm in module.ARMS} for seed in module.SEEDS},
            "common_history_initial_state_sha256": {str(seed): "b" * 64 for seed in module.SEEDS},
            "runtime": {"microbatch": 32}}
    lock_path = root / "configs/hcr_v1/protocol_lock.json"
    write_json(lock_path, lock)
    lock_hash, receipts = digest(lock_path), {}
    positions = np.arange(5000, dtype=np.int64)
    target = np.linspace(1., .8, 5000, dtype=np.float32)
    target[160:] = float("nan") if padding_nan else 0.
    contexts = np.arange(1, 101, dtype=np.int64)
    y = np.broadcast_to(target, (100, 5000)).copy()
    mask = (positions[None, :] >= contexts[:, None]) & (positions[None, :] < 160)
    for unit in units:
        directory = root / unit["output"]
        directory.mkdir(parents=True)
        checkpoint = directory / "selected_checkpoint.pt"
        checkpoint.write_bytes(b"INERT_NOT_A_TORCH_CHECKPOINT_" + unit["unit_id"].encode())
        checkpoint_hash = digest(checkpoint)
        factor = {"A00": 1., "A10": .96, "A01": .99, "A11": .92, "A_native_anchor": 1.}[unit["arm"]]
        delta = np.float32(.001 * factor)
        anchors = target[contexts - 1]
        prediction = np.broadcast_to(anchors[:, None], (100, 5000)).copy()
        for _ in range(3):
            prediction = prediction + mask.astype(np.float32) * delta
        errors = prediction[mask].astype(np.float64) - y[mask].astype(np.float64)
        truth = y[mask].astype(np.float64)
        selection = {"mape_percent": float(100 * np.mean(np.abs(errors) / truth)),
                     "mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2))),
                     "valid_points": int(mask.sum()), "mape_points": int(mask.sum())}
        export = {"prediction_unit": "native_SOH_float32", "target_unit": "native_SOH_float32",
                  "source_validation_only": True, "outer_numeric_rows": 0,
                  "checkpoint_sha256": checkpoint_hash, "sample_count": 100, "battery_count": 1}
        if exports:
            export_dir = directory / "validation_predictions"
            export_dir.mkdir()
            np.savez_compressed(export_dir / "prediction_arrays.npz", prediction_native=prediction,
                target_native=y, mask=mask.astype(np.uint8), file_name=np.array([uid] * 100),
                canonical_dataset_id=np.array(["D1"] * 100), context_cycles=contexts,
                absolute_index=positions, checkpoint_sha256=np.asarray(checkpoint_hash))
            export["arrays_sha256"] = digest(export_dir / "prediction_arrays.npz")
            write_json(export_dir / "manifest.json", export)
        bridge = unit["arm"] == "A_native_anchor"
        layers = 0 if bridge else 3
        anchor = np.array([target[99]], dtype=np.float32)
        q_before, q_after = [], []
        q = np.broadcast_to(anchor[:, None], (1, 5000)).copy()
        future = (positions[None, :] >= 100) & (positions[None, :] < 160)
        # Internal b has the fixed observation boundary, independent of labels.
        boundary = positions[None, :] >= 100
        for _ in range(layers):
            q_before.append(q.copy())
            q = q + boundary.astype(np.float32) * delta
            q_after.append(q.copy())
        original = prediction[99:100].copy()
        # The prediction outside label support must also match captured q_L.
        if layers:
            original = q.copy()
            prediction[99] = original[0]
            if exports:
                np.savez_compressed(export_dir / "prediction_arrays.npz", prediction_native=prediction,
                    target_native=y, mask=mask.astype(np.uint8), file_name=np.array([uid] * 100),
                    canonical_dataset_id=np.array(["D1"] * 100), context_cycles=contexts,
                    absolute_index=positions, checkpoint_sha256=np.asarray(checkpoint_hash))
                export["arrays_sha256"] = digest(export_dir / "prediction_arrays.npz")
                write_json(export_dir / "manifest.json", export)
        zero_layers = np.empty((1, 0, 5000), dtype=np.float32)
        delta_values = np.full((1, layers, 5000), delta, dtype=np.float32)
        noise = np.array([-.002, .002], dtype=np.float32)
        diagnostic = {"prediction_native": original, "target_native": target[None, :].copy(),
            "label_valid": (positions[None, :] < 160), "future_mask": future,
            "battery_id": np.array([uid]), "domain": np.array(["D1"]),
            "global_rows": np.array([0], dtype=np.int64), "context_cycles": np.array([100], dtype=np.int16),
            "absolute_index": positions, "q_native": np.stack(q_after, 1) if layers else zero_layers.copy(),
            "q_before_native": np.stack(q_before, 1) if layers else zero_layers.copy(),
            "delta_native": delta_values, "G_replayed": delta_values / np.float32(.2 / 3),
            "counterfactual_hidden_rms": np.zeros((1, layers, 5000), dtype=np.float32),
            "noise_prediction_native": original[:, None, :] + noise[None, :, None],
            "noise_native": noise, "original_anchor_native": anchor,
            "noise_anchor_native": anchor[:, None] + noise[None, :],
            "feedback_q_shift_native": np.asarray(.002, dtype=np.float32)}
        capture = {"status": "CAPTURED_FROZEN_SOURCE_VALIDATION_NO_LABEL_SCORING", "K": 100,
            "horizon": 5000, "layers": layers, "bridge": bridge,
            "feedback_mode": "dynamic" if unit["arm"] in ("A10", "A11") else "static",
            "outer_batteries": 0, "source_split_sha256": "synthetic_split",
            "reference_prediction_checked": True, "reference_native_atol": 1e-6,
            "counters": {"future_label_metrics_computed": 0, "optimizer_updates": 0, "weight_deserializations": 0},
            "array_shapes": {key: list(value.shape) for key, value in diagnostic.items()},
            "ordered_identity_sha256": canonical_sha({key: diagnostic[key].tolist() for key in
                ("battery_id", "domain", "global_rows", "context_cycles")})}
        if exports:
            location = directory / "frozen_diagnostics"
            location.mkdir()
            np.savez_compressed(location / "frozen_diagnostics.npz", **diagnostic)
            capture["array_sha256"] = digest(location / "frozen_diagnostics.npz")
            write_json(location / "CAPTURE_DONE.json", capture)
        counters = {"completed_epochs": 51, "attempted_optimizer_updates": 51,
                    "successful_optimizer_updates": 51, "actual_optimizer_step_calls_completed": 51,
                    "grad_scaler_skipped_updates": 0, "microbatch_backwards": 51}
        observations = {} if bridge else {f"blocks.{i}.state_projection.weight":
            {"finite": True, "unscaled_l2": 1., "unscaled_maxabs": .5} for i in range(3)}
        history = [{"epoch": epoch, "validation_all_K": {**selection,
                    "mape_percent": selection["mape_percent"] + (0. if epoch == 1 else 1.)},
                    "sample_order_hash": hashlib.sha256(f"{unit['fold']}:{unit['seed']}:{epoch}".encode()).hexdigest(),
                    "first_effective_batch_state_projection_gradients": deepcopy(observations)}
                   for epoch in range(1, 52)]
        manifest = {"status": module.COMPLETE, "unit": unit, "protocol_lock_sha256": lock_hash,
            "outer_evaluated": False, "outer_loader_constructed": False, "outer_numerical_rows_decoded": 0,
            "K100_gate_evaluated": False, "checkpoint_restore_matches_selection": True,
            "native_SOH_model_and_target": True, "automatic_resume_allowed": False,
            "selected_checkpoint_sha256": checkpoint_hash, "counters": counters, "completed_epochs": 51,
            "best_epoch": 1, "early_stopped": True, "patience_counter": 50, "selection_all_K": selection,
            "validation_export": export, "split_sha256": "synthetic_split", "frozen_diagnostics": capture,
            "parameters": 123, "walltime_seconds": 1., "peak_allocated_bytes": 1234,
            "peak_reserved_bytes": 2345, "runtime": {"microbatch": 32}, "flops_estimate": {"mock": True},
            "initial_state_hash": lock["initial_state_sha256"][str(unit["seed"])][unit["arm"]],
            "common_history_initial_state_hash": lock["common_history_initial_state_sha256"][str(unit["seed"])]}
        write_json(directory / "history.json", history)
        write_json(directory / "run_manifest.json", manifest)
        done = {"status": module.COMPLETE, "unit_id": unit["unit_id"], "protocol_lock_sha256": lock_hash,
                "manifest_sha256": digest(directory / "run_manifest.json"),
                "history_sha256": digest(directory / "history.json"), "checkpoint_sha256": checkpoint_hash,
                "counters": counters}
        write_json(directory / "DONE.json", done)
        receipt = {"status": "COMPLETED_EXTERNAL_PROCESS", "returncode": 0,
                   "unit_id": unit["unit_id"], "output": unit["output"],
                   "protocol_lock_sha256": lock_hash, "done_sha256": digest(directory / "DONE.json")}
        receipts[unit["unit_id"]] = receipt
        write_json(root / "outputs/hcr_v1/P2/receipts" / (unit["unit_id"] + ".json"), receipt)
    barrier_path = root / "results/hcr_v1/P2/TRAINING_COMPLETION.json"
    write_json(barrier_path, {"status": "ALL_20_SOURCE_FITS_COMPLETED_AND_PUBLISHED_BEFORE_K100_GATES",
               "completed": 20, "failed": 0, "not_started": 0,
               "protocol_lock_sha256": lock_hash, "outer_evaluated": False})
    write_json(root / "outputs/hcr_v1/P2/publication/barrier.json", {
        "status": "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED", "commit": "a" * 40,
        "remote_ref_sha": "a" * 40, "branch": "codex/hcr-v1", "remote": "https://github.com/fallenplum/PCSA.git",
        "files": [{"path": "results/hcr_v1/P2/TRAINING_COMPLETION.json", "sha256": digest(barrier_path)}]})
    return lock_path, receipts, folds


def test_vector_and_independent_main_scores_include_bias_centered_shape_and_missing_support():
    prediction = np.array([1., .8, 1.2, .7], dtype=np.float32)
    target = np.array([1., 1., 1., .9], dtype=np.float32)
    mask = np.array([False, True, True, False])
    primary = module._score(prediction, target, mask)
    other = module._independent_score(prediction, target, mask)
    assert primary["support"] == 2
    assert primary["mae"] == pytest.approx(.2)
    assert primary["bias"] == pytest.approx(0., abs=4e-8)
    assert primary["centered_rmse"] == pytest.approx(.2)
    for metric in module.METRICS:
        assert primary[metric] == pytest.approx(other[metric], abs=1e-12, rel=1e-12)
    empty = module._score(prediction, target, np.zeros(4, dtype=bool))
    assert empty["support"] == 0 and all(empty[m] is None for m in module.METRICS)


def test_delta_requires_contiguous_segment_preserves_rebound_and_zero_exact_error():
    target = np.array([1., .9, .8, .85, .95, .97], dtype=np.float32)
    valid = np.array([False, True, True, True, True, True])
    exact = module._delta_score(target, target, valid, 1)
    assert exact[0]["support"] == 4 and exact[1]["support"] == 3
    assert exact[0]["encoded_huber_mean"] == 0. and exact[1]["mae"] == 0.
    valid[3] = False
    pairs = module._continuous_pairs(valid, 2)
    assert not pairs.any()  # endpoints across position 3 do not bridge a gap.
    absent = module._delta_score(target, target, valid, 500)
    assert absent[0]["support"] == 0 and absent[0]["mae"] is None


def test_complete_mock_chain_scores_all20_and_never_publishes_private_ids(tmp_path):
    lock, receipts, folds = mocked_artifacts(tmp_path)
    result = module.finalize(tmp_path, lock, receipts=receipts, folds=folds)
    assert result["public"]["run_accounting"]["completed_formal_fits"] == 20
    assert result["scoring_audit"]["checkpoint_object_deserializations"] == 0
    assert result["scoring_audit"]["maximum_absolute_difference"] < 1e-12
    assert result["public"]["bootstrap_95ci"]["replicates"] == 2000
    assert len(result["public_paths"]) == 8
    assert not any("TRAINING_COMPLETION" in p or "/units/" in p for p in result["public_paths"])
    for relative in result["public_paths"]:
        assert "PRIVATE_SYNTHETIC_BATTERY_ID" not in (tmp_path / relative).read_text(encoding="utf-8")
    assert (tmp_path / "outputs/hcr_v1/P2/finalization/PER_BATTERY_AND_DIAGNOSTIC_RECORDS.json").is_file()
    for name in ("per_battery_per_seed.csv", "paired_gain.csv", "support_counts.csv"):
        assert (tmp_path / "outputs/hcr_v1/P2/finalization" / name).is_file()
    assert result["public"]["run_accounting"]["P1_optimizer_steps_spent"] == 44
    assert any(row["window"] == "tau_2501_4999" and row["mae"] is None
               for row in result["window_aggregates"])


def test_window_with_no_positive_mape_targets_retains_native_errors_and_true_support():
    prediction = np.array([.002, .008], dtype=np.float32)
    target = np.array([.005, .005], dtype=np.float32)
    mask = np.ones(2, dtype=bool)
    primary, independent = module._score(prediction, target, mask), module._independent_score(prediction, target, mask)
    assert primary["support"] == 2 and primary["mape_support"] == 0
    assert primary["mape"] is independent["mape"] is None
    assert primary["mae"] > 0 and primary["rmse"] > 0


def test_nonfinite_gradient_records_are_reported_and_block_stable_without_raising():
    history = [{"first_effective_batch_state_projection_gradients": {"blocks.0.state_projection.weight": value}}
        for value in ({"finite": True, "unscaled_l2": 1., "unscaled_maxabs": .5},
                      {"finite": False, "unscaled_l2": None, "unscaled_maxabs": None}, None)]
    summary, stable = module._gradient_summary(history, False)
    assert not stable
    assert summary[0]["nonfinite_epochs"] == 1 and summary[0]["missing_epochs"] == 1
    assert summary[0]["unscaled_l2_min"] == summary[0]["unscaled_l2_max"] == 1.


def test_identical_nan_target_padding_is_not_future_support_or_a_scoring_failure(tmp_path):
    lock, receipts, folds = mocked_artifacts(tmp_path, padding_nan=True)
    result = module.finalize(tmp_path, lock, receipts=receipts, folds=folds, write_outputs=False)
    assert result["scoring_audit"]["status"] == "PASS_INDEPENDENT_K100_NATIVE_SCORING"
    assert result["public_paths"] == []


@pytest.mark.parametrize("mutation,reason", [("receipt", "EXTERNAL"), ("missing", "20_EXTERNAL"),
    ("checkpoint", "ARTIFACT"), ("barrier", "PUBLICATION"), ("short", "SHORT_FIT")])
def test_completion_guard_fails_before_any_prediction_npz_read(tmp_path, monkeypatch, mutation, reason):
    lock, receipts, folds = mocked_artifacts(tmp_path, exports=False)
    uid = next(iter(receipts))
    directory = tmp_path / receipts[uid]["output"]
    if mutation == "receipt":
        receipts[uid]["returncode"] = 1
    elif mutation == "missing":
        receipts.pop(uid)
    elif mutation == "checkpoint":
        (directory / "selected_checkpoint.pt").write_bytes(b"changed")
    elif mutation == "barrier":
        path = tmp_path / "outputs/hcr_v1/P2/publication/barrier.json"
        value = json.loads(path.read_text())
        value["remote_ref_sha"] = "b" * 40
        write_json(path, value)
    else:
        manifest_path = directory / "run_manifest.json"
        value = json.loads(manifest_path.read_text())
        value["early_stopped"] = False
        write_json(manifest_path, value)
        done_path = directory / "DONE.json"
        done = json.loads(done_path.read_text())
        done["manifest_sha256"] = digest(manifest_path)
        write_json(done_path, done)
        receipts[uid]["done_sha256"] = digest(done_path)
        write_json(tmp_path / "outputs/hcr_v1/P2/receipts" / (uid + ".json"), receipts[uid])
    def forbidden(*args, **kwargs):
        raise AssertionError("np.load called before completion guard passed")
    monkeypatch.setattr(module.np, "load", forbidden)
    with pytest.raises(ValueError, match=reason):
        module.finalize(tmp_path, lock, receipts=receipts, folds=folds, write_outputs=False)


def rebind_mock_completion(root, uid, receipts):
    """Rebind mock hashes so a semantic guard, not a stale-file hash, rejects."""
    directory = root / receipts[uid]["output"]
    manifest = json.loads((directory / "run_manifest.json").read_text())
    done_path = directory / "DONE.json"
    done = json.loads(done_path.read_text())
    done["manifest_sha256"] = digest(directory / "run_manifest.json")
    done["history_sha256"] = digest(directory / "history.json")
    done["counters"] = manifest["counters"]
    write_json(done_path, done)
    receipts[uid]["done_sha256"] = digest(done_path)
    write_json(root / "outputs/hcr_v1/P2/receipts" / (uid + ".json"), receipts[uid])


@pytest.mark.parametrize("mutation", ["initial_state_hash", "common_history_initial_state_hash",
                                     "parameters", "runtime", "sample_order"])
def test_rebound_hashes_cannot_hide_bad_locked_initialization_or_common_epoch_order(
        tmp_path, monkeypatch, mutation):
    lock, receipts, folds = mocked_artifacts(tmp_path, exports=False)
    uid = next(iter(receipts))
    directory = tmp_path / receipts[uid]["output"]
    if mutation == "sample_order":
        path = directory / "history.json"
        value = json.loads(path.read_text())
        value[7]["sample_order_hash"] = "0" * 64
        reason = "COMMON_EPOCH_SAMPLE_ORDER_CHANGED"
    else:
        path = directory / "run_manifest.json"
        value = json.loads(path.read_text())
        value[mutation] = ({"microbatch": 64} if mutation == "runtime" else
                           value[mutation] + 1 if mutation == "parameters" else "f" * 64)
        reason = "FROZEN_INITIALIZATION_PARAMETERS_OR_RUNTIME_CHANGED"
    write_json(path, value)
    rebind_mock_completion(tmp_path, uid, receipts)

    def forbidden(*args, **kwargs):
        raise AssertionError("np.load called before semantic completion guard passed")
    monkeypatch.setattr(module.np, "load", forbidden)
    with pytest.raises(ValueError, match=reason):
        module.finalize(tmp_path, lock, receipts=receipts, folds=folds, write_outputs=False)


def test_common_epoch_order_guard_allows_different_legitimate_early_stop_lengths(tmp_path):
    lock_path, receipts, folds = mocked_artifacts(tmp_path, exports=False)
    uid = next(iter(receipts))
    directory = tmp_path / receipts[uid]["output"]
    history_path, manifest_path = directory / "history.json", directory / "run_manifest.json"
    history = json.loads(history_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    # A tied best selection at epoch 2 resets patience; fifty subsequent bad
    # epochs legitimately stop at 52. Other matched arms stop at 51.
    history[1]["validation_all_K"] = deepcopy(history[0]["validation_all_K"])
    extra = deepcopy(history[-1])
    extra["epoch"] = 52
    extra["sample_order_hash"] = hashlib.sha256(b"not_shared_because_other_arms_stopped").hexdigest()
    history.append(extra)
    manifest["completed_epochs"] = manifest["counters"]["completed_epochs"] = 52
    for key in ("attempted_optimizer_updates", "successful_optimizer_updates",
                "actual_optimizer_step_calls_completed", "microbatch_backwards"):
        manifest["counters"][key] = 52
    manifest["best_epoch"] = 2
    write_json(history_path, history)
    write_json(manifest_path, manifest)
    rebind_mock_completion(tmp_path, uid, receipts)
    _, _, completed = module._completion(tmp_path.resolve(), lock_path, receipts, folds)
    assert len(completed) == 20
    assert sorted({len(item[3]) for item in completed}) == [51, 52]
