"""Capture frozen HCR source-validation sensitivities without label scoring.

This API opens no dataset, prediction export or checkpoint. The caller supplies
the selected model and already qualified source arrays. All label-dependent
diagnostics are deferred to the barrier after all 20 formal units complete.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.hcr_v1.data import SourceRoles
from scripts.hcr_v1.source_batches import SourceArrays
from src.models.hcr_v1.model import HCRBlock, HCRModel


ROOT = Path(__file__).resolve().parents[2]
NOISE_NATIVE = (-.002, .002)
FEEDBACK_SHIFT_NATIVE = .002
REFERENCE_NATIVE_ATOL = 1e-6
STATIC_HIDDEN_RMS_ATOL = 1e-7


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _array(value):
    return value.detach().float().cpu().numpy().copy()


def _validate(model, arrays, roles, options, output_dir, reference):
    _need(isinstance(model, HCRModel) and isinstance(arrays, SourceArrays)
          and isinstance(roles, SourceRoles), "EXACT_HCR_MODEL_SOURCE_ARRAYS_AND_SOURCE_ROLES_REQUIRED")
    _need(len(arrays.rows) == len(set(arrays.rows)) and len(roles.source) == len(set(roles.source))
          and set(arrays.rows) == set(roles.source) == set(roles.train) | set(roles.val)
          and not set(roles.train) & set(roles.val)
          and len(roles.train) == len(set(roles.train)) and len(roles.val) == len(set(roles.val))
          and bool(roles.val), "EXACT_DISJOINT_SOURCE_MEMBERSHIP_REQUIRED")
    _need(len(roles.names) == len(roles.domains)
          and len(roles.names) == len(set(roles.names))
          and all(type(row) is int and 0 <= row < len(roles.names) for row in arrays.rows),
          "SOURCE_GLOBAL_IDENTITY_CHANGED")
    _need(tuple(arrays.names) == tuple(roles.names[row] for row in arrays.rows)
          and tuple(arrays.domains) == tuple(roles.domains[row] for row in arrays.rows)
          and all(domain != roles.fold for domain in arrays.domains), "OUTER_OR_CHANGED_SOURCE_IDENTITY")
    cfg = model.config
    n, horizon = len(arrays.rows), cfg.horizon
    _need(cfg.history_length == 100 and horizon > 100, "K100_FUTURE_GRID_REQUIRED")
    _need(arrays.X.shape == (n, 100, 3, cfg.curve_length)
          and arrays.S.shape == (n, 100, 1)
          and arrays.Y.shape == arrays.valid.shape == (n, horizon)
          and arrays.ends.shape == (n,), "SOURCE_ARRAY_SHAPES_CHANGED")
    _need(all(getattr(arrays, key).dtype == np.float32 for key in ("X", "S", "Y"))
          and arrays.valid.dtype == np.bool_, "NATIVE_FLOAT32_BOOLEAN_SOURCE_ARRAYS_REQUIRED")
    selected = [local for local, global_row in enumerate(arrays.rows) if global_row in set(roles.val)]
    _need(len(selected) == len(roles.val), "COMPLETE_SOURCE_VALIDATION_QUEUE_REQUIRED")
    # These are input/mask qualification checks, not errors against future Y.
    _need(np.isfinite(arrays.X[selected]).all() and np.isfinite(arrays.S[selected]).all(),
          "NONFINITE_SOURCE_VALIDATION_INPUT")
    _need(np.array_equal(arrays.valid[selected], np.arange(horizon)[None, :] < arrays.ends[selected, None])
          and (arrays.ends[selected] > 100).all(), "QUALIFIED_SOURCE_VALIDATION_MASK_REQUIRED")
    _need(type(options.microbatch) is int and options.microbatch > 0
          and type(options.query_chunk_size) is int and options.query_chunk_size > 0
          and type(options.amp_fp16) is bool and type(options.use_checkpoint) is bool,
          "EXPLICIT_FROZEN_CAPTURE_RUNTIME_REQUIRED")
    device = torch.device(options.device)
    actual = next(model.parameters()).device
    _need(actual.type == device.type and (device.index is None or actual.index == device.index),
          "MODEL_DEVICE_DIFFERS_FROM_CAPTURE_RUNTIME")
    _need(not options.amp_fp16 or actual.type == "cuda", "FP16_AUTOCAST_REQUIRES_CUDA_NO_FALLBACK")
    if not model.bridge:
        _need(len(model.blocks) == cfg.depth
              and all(isinstance(block, HCRBlock) and block.mode == model.mode for block in model.blocks),
              "ORIGINAL_HCR_BLOCKS_REQUIRED")
    if reference is not None:
        _need(isinstance(reference, np.ndarray) and reference.shape == (len(selected), horizon)
              and reference.dtype == np.float32 and np.isfinite(reference).all(),
              "ALIGNED_K100_NATIVE_REFERENCE_PREDICTION_REQUIRED")
    output_dir = Path(output_dir)
    resolved = output_dir.resolve()
    if resolved.is_relative_to(ROOT.resolve()):
        _need(not any(resolved.is_relative_to((ROOT / part).resolve()) for part in
                      ("results", "report", "reports", "research", "configs", "src", "scripts", "tests")),
              "PRIVATE_DIAGNOSTIC_OUTPUT_REQUIRED")
    _need(not output_dir.exists(), "DIAGNOSTIC_DIRECTORY_ALREADY_EXISTS_NO_OVERWRITE_OR_RETRY")
    return selected, actual, output_dir


def _autocast(device, options):
    return (torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
            if options.amp_fp16 else torch.autocast(device_type=device.type, enabled=False))


def _inputs(arrays, sample_indices, device):
    # No Y, V, end, domain, or identifier is constructed as a model argument.
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    local_rows, contexts = sample_indices // 100, sample_indices % 100 + 1
    visible = np.arange(100)[None, :] < contexts[:, None]
    X = np.where(visible[:, :, None, None], arrays.X[local_rows], np.float32(0))
    S = np.where(visible[:, :, None], arrays.S[local_rows], np.float32(0))
    return {
        "X": torch.as_tensor(np.ascontiguousarray(X), device=device),
        "S": torch.as_tensor(np.ascontiguousarray(S), device=device),
        "M": torch.as_tensor(visible, dtype=torch.bool, device=device),
        "K": torch.as_tensor(contexts, dtype=torch.int64, device=device),
    }


def _hook(layer, chunks, checks, counters, selected_in_batch):
    def collect(block, arguments, output):
        _need(len(arguments) == 5 and len(output) == 3, "ORIGINAL_BLOCK_FORWARD_CONTRACT_CHANGED")
        hidden, q, anchor, context, boundary = arguments
        next_hidden, next_q, delta = output
        _need(q.shape == next_q.shape == delta.shape == boundary.shape
              and q.ndim == 3 and q.shape[-1] == 1, "HOOK_QUERY_SHAPES_CHANGED")
        _need(q.dtype == next_q.dtype == delta.dtype == torch.float32, "FP32_HEALTH_STATE_REQUIRED")
        _need(torch.equal(next_q, q.float() + boundary.float() * delta), "ACTUAL_Q_DELTA_IDENTITY_FAILED")
        # Same next_hidden and original parameters; this replay creates no new
        # layer/parameter and is not the actual delta capture (which is above).
        counters["G_same_weight_replay_calls"] += 1
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            normalized = F.layer_norm(next_hidden.float(), block.output_norm.normalized_shape,
                block.output_norm.weight.float(), block.output_norm.bias.float(), block.output_norm.eps)
            head = F.linear(normalized, block.update_head.weight.float(), block.update_head.bias.float())
            replayed_delta = (0.2 / block.depth) * head
        error = float((replayed_delta - delta).abs().max())
        _need(error <= 1e-7, "G_REPLAY_DIFFERS_FROM_ACTUAL_DELTA")
        checks["G_delta_replay_max_abs_native"] = max(checks["G_delta_replay_max_abs_native"], error)
        indices = torch.as_tensor(selected_in_batch, dtype=torch.int64, device=hidden.device)
        selected_hidden, selected_q, selected_anchor, selected_context, selected_boundary = [
            value.index_select(0, indices) for value in (hidden, q, anchor, context, boundary)]
        shifted_q = selected_q.float() + selected_boundary.float() * FEEDBACK_SHIFT_NATIVE
        _need(torch.equal(shifted_q[~selected_boundary.bool()], selected_q[~selected_boundary.bool()]),
              "COUNTERFACTUAL_CHANGED_OBSERVED_BOUNDARY")
        # update_hidden has no forward hook: no recursive block collection.
        # Both baselines use the SAME selected-slice batch shape. Comparing the
        # shifted small batch directly with actual full-batch next_hidden would
        # confound q sensitivity with AMP/GEMM batch-shape numerical differences.
        counters["block_counterfactual_baseline_update_hidden_calls"] += 1
        baseline_hidden = block.update_hidden(selected_hidden, selected_q, selected_anchor, selected_context)
        counters["block_counterfactual_update_hidden_calls"] += 1
        shifted_hidden = block.update_hidden(selected_hidden, shifted_q, selected_anchor, selected_context)
        rms = torch.sqrt(torch.mean((shifted_hidden.float() - baseline_hidden.float()).square(), dim=-1))
        baseline_difference = torch.sqrt(torch.mean((baseline_hidden.float()
            - next_hidden.index_select(0, indices).float()).square(), dim=-1))
        checks["counterfactual_baseline_replay_vs_actual_hidden_max_rms"] = max(
            checks["counterfactual_baseline_replay_vs_actual_hidden_max_rms"], float(baseline_difference.max()))
        _need(bool(torch.isfinite(head).all()) and bool(torch.isfinite(delta).all())
              and bool(torch.isfinite(rms).all()), "NONFINITE_FROZEN_INTERNAL_DIAGNOSTIC")
        if block.mode == "static":
            _need(float(rms.max()) <= STATIC_HIDDEN_RMS_ATOL, "STATIC_Q_SHIFT_CHANGED_HIDDEN")
        chunks[layer].append({"q_before_native": _array(selected_q.squeeze(-1)),
                              "q_after_native": _array(next_q.index_select(0, indices).squeeze(-1)),
                              "delta_native": _array(delta.index_select(0, indices).squeeze(-1)),
                              "G_replayed": _array(head.index_select(0, indices).squeeze(-1)),
                              "counterfactual_hidden_rms": _array(rms)})
    return collect


def capture(model, arrays, roles, options, output_dir, *, reference_prediction_native=None):
    """Save fixed K100 source-val predictions and frozen functional diagnostics.

    ``reference_prediction_native``, when given, is the caller's MAIN export's
    K100 prediction in exactly the SourceArrays-local validation order. It is
    checked at the fixed 1e-6 native-SOH tolerance; it is never substituted.
    Original forwards reproduce the main export's entire all-K source-val pool
    and exact microbatch shapes. Only K100 results are saved. Noise forwards use
    the same full batch, change only its K100 rows' S100, and are omitted when a
    batch has no K100 row. No non-K100 prediction or label is saved here.
    Only original/noise predictions and internal sensitivities are captured.
    No target-dependent error, checkpoint selection, threshold or route is fit.
    """
    selected, device, output_dir = _validate(model, arrays, roles, options, output_dir,
                                            reference_prediction_native)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_new(output_dir / "CAPTURE_CLAIM.json", {"status": "CLAIMED_NO_AUTOMATIC_RETRY",
        "K": 100, "source_validation_batteries": len(selected), "outer_allowed": False,
        "original_all_K_forward_sample_rows": 100 * len(selected),
        "noise_forward_sample_row_upper_bound": 200 * len(selected),
        "main_export_all_K_microbatch_shape_replay": True,
        "only_K100_predictions_saved": True, "label_scoring_allowed": False,
        "reference_native_atol": REFERENCE_NATIVE_ATOL, "noise_native": list(NOISE_NATIVE),
        "feedback_q_shift_native": FEEDBACK_SHIFT_NATIVE})
    training_flags = [(module, module.training) for module in model.modules()]
    model.eval()
    layers = 0 if model.bridge else model.config.depth
    horizon = model.config.horizon
    storage = {key: [] for key in ("prediction_native", "q_native", "q_before_native",
               "delta_native", "G_replayed", "counterfactual_hidden_rms",
               "noise_prediction_native", "original_anchor_native", "noise_anchor_native")}
    counters = {"original_model_forward_attempts": 0, "noise_model_forward_attempts": 0,
                "original_model_forwards": 0, "noise_model_forwards": 0,
                "original_forward_sample_rows": 0, "noise_forward_sample_rows": 0,
                "original_K100_rows_saved": 0, "noise_K100_rows_saved": 0,
                "block_counterfactual_baseline_update_hidden_calls": 0,
                "block_counterfactual_update_hidden_calls": 0,
                "G_same_weight_replay_calls": 0, "future_label_metrics_computed": 0,
                "optimizer_updates": 0, "weight_deserializations": 0}
    checks = {"G_delta_replay_max_abs_native": 0.0,
              "counterfactual_baseline_replay_vs_actual_hidden_max_rms": 0.0}
    reference_error = None
    try:
        with torch.inference_mode():
            pool = (np.asarray(selected, dtype=np.int64)[:, None] * 100 +
                    np.arange(100, dtype=np.int64)[None, :]).reshape(-1)
            for start in range(0, len(pool), options.microbatch):
                sample_indices = pool[start:start + options.microbatch]
                selected_in_batch = np.flatnonzero(sample_indices % 100 == 99)
                batch = _inputs(arrays, sample_indices, device)
                chunks = [[] for _ in range(layers)]
                handles = []
                try:
                    if not model.bridge and len(selected_in_batch):
                        for layer, block in enumerate(model.blocks):
                            handles.append(block.register_forward_hook(
                                _hook(layer, chunks, checks, counters, selected_in_batch)))
                    with _autocast(device, options):
                        counters["original_model_forward_attempts"] += 1
                        original = model(**batch, query_chunk_size=options.query_chunk_size,
                                         use_checkpoint=options.use_checkpoint)
                    counters["original_model_forwards"] += 1
                    counters["original_forward_sample_rows"] += len(sample_indices)
                finally:
                    for handle in handles:
                        handle.remove()
                prediction = original["prediction"]
                _need(prediction.shape == (len(sample_indices), horizon)
                      and prediction.dtype == torch.float32 and bool(torch.isfinite(prediction).all()),
                      "FINITE_NATIVE_ORIGINAL_PREDICTION_REQUIRED")
                if not len(selected_in_batch):
                    continue
                indices = torch.as_tensor(selected_in_batch, dtype=torch.int64, device=device)
                storage["prediction_native"].append(_array(prediction.index_select(0, indices)))
                storage["original_anchor_native"].append(_array(original["anchor"].index_select(0, indices)))
                counters["original_K100_rows_saved"] += len(selected_in_batch)
                if model.bridge:
                    for key in ("q_native", "q_before_native", "delta_native", "G_replayed", "counterfactual_hidden_rms"):
                        storage[key].append(np.empty((len(selected_in_batch), 0, horizon), dtype=np.float32))
                else:
                    _need(len(original["intermediates"]) == layers, "ORIGINAL_INTERMEDIATE_LAYER_COUNT_CHANGED")
                    q_native = np.stack([_array(value.index_select(0, indices))
                                         for value in original["intermediates"]], axis=1)
                    _need(q_native.shape == (len(selected_in_batch), layers, horizon), "ORIGINAL_Q_TUPLE_SHAPE_CHANGED")
                    storage["q_native"].append(q_native)
                    for layer in range(layers):
                        expected_chunks = math.ceil(horizon / options.query_chunk_size)
                        _need(len(chunks[layer]) == expected_chunks, "EVERY_ORIGINAL_QUERY_CHUNK_MUST_BE_HOOKED")
                        hooked_q = np.concatenate([part["q_after_native"] for part in chunks[layer]], axis=1)
                        _need(np.array_equal(hooked_q, q_native[:, layer]), "HOOKED_Q_DIFFERS_FROM_ORIGINAL_TUPLE")
                    for key in ("q_before_native", "delta_native", "G_replayed", "counterfactual_hidden_rms"):
                        storage[key].append(np.stack([
                            np.concatenate([part[key] for part in chunks[layer]], axis=1)
                            for layer in range(layers)], axis=1))
                # Hooks are gone: noise forwards do not add internal snapshots
                # or counterfactuals. Only K100 rows' S100 changes; X/M/K and
                # every other row stay fixed at the main export's batch shape.
                noise_predictions, noise_anchors = [], []
                for shift in NOISE_NATIVE:
                    changed = {**batch, "S": batch["S"].clone()}
                    changed["S"][indices, 99, 0] += shift
                    with _autocast(device, options):
                        counters["noise_model_forward_attempts"] += 1
                        noisy = model(**changed, query_chunk_size=options.query_chunk_size,
                                      use_checkpoint=options.use_checkpoint)
                    counters["noise_model_forwards"] += 1
                    counters["noise_forward_sample_rows"] += len(sample_indices)
                    counters["noise_K100_rows_saved"] += len(selected_in_batch)
                    _need(noisy["prediction"].shape == prediction.shape
                          and bool(torch.isfinite(noisy["prediction"]).all()), "NONFINITE_OR_WRONG_NOISE_PREDICTION")
                    noise_predictions.append(_array(noisy["prediction"].index_select(0, indices)))
                    noise_anchors.append(_array(noisy["anchor"].index_select(0, indices)))
                storage["noise_prediction_native"].append(np.stack(noise_predictions, axis=1))
                storage["noise_anchor_native"].append(np.stack(noise_anchors, axis=1))
        saved = {key: np.concatenate(value, axis=0) for key, value in storage.items()}
        if reference_prediction_native is not None:
            reference_error = float(np.max(np.abs(saved["prediction_native"] - reference_prediction_native)))
        positions = np.arange(horizon, dtype=np.int64)
        saved.update(target_native=np.ascontiguousarray(arrays.Y[selected], dtype=np.float32),
                     label_valid=np.ascontiguousarray(arrays.valid[selected], dtype=np.bool_),
                     future_mask=np.ascontiguousarray(arrays.valid[selected] & (positions[None, :] >= 100)),
                     battery_id=np.asarray([arrays.names[i] for i in selected]),
                     domain=np.asarray([arrays.domains[i] for i in selected]),
                     global_rows=np.asarray([arrays.rows[i] for i in selected], dtype=np.int64),
                     context_cycles=np.full(len(selected), 100, dtype=np.int16), absolute_index=positions,
                     noise_native=np.asarray(NOISE_NATIVE, dtype=np.float32),
                     feedback_q_shift_native=np.asarray(FEEDBACK_SHIFT_NATIVE, dtype=np.float32))
        _need(all(not value.dtype.hasobject for value in saved.values()), "NO_PICKLED_DIAGNOSTIC_FIELDS_ALLOWED")
        np.savez_compressed(output_dir / "frozen_diagnostics.npz", **saved)
        _need(reference_error is None or reference_error <= REFERENCE_NATIVE_ATOL,
              "DIAGNOSTIC_PREDICTION_DIFFERS_FROM_MAIN_EXPORT")
        identity = {key: saved[key].tolist() for key in ("battery_id", "domain", "global_rows", "context_cycles")}
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        receipt = {"status": "CAPTURED_FROZEN_SOURCE_VALIDATION_NO_LABEL_SCORING",
            "batteries": len(selected), "K": 100, "horizon": horizon, "layers": layers,
            "bridge": model.bridge, "feedback_mode": model.mode,
            "units": {"prediction_native": "native_SOH", "target_native": "native_SOH",
                      "q_native": "native_SOH", "q_before_native": "native_SOH",
                      "delta_native": "native_SOH_before_boundary_multiplication",
                      "G_replayed": "unscaled_same_weight_update_head_output",
                      "counterfactual_hidden_rms": "RMS_over_hidden_features_per_query"},
            "array_shapes": {key: list(value.shape) for key, value in saved.items()},
            "array_sha256": _sha(output_dir / "frozen_diagnostics.npz"),
            "ordered_identity_sha256": identity_hash,
            "identity_hash_encoding": "UTF8 JSON sort_keys=True separators=(',',':') ensure_ascii=False; battery_id/domain/global_rows/context_cycles lists",
            "source_split_sha256": roles.split_sha256,
            "runtime": {"microbatch": options.microbatch, "query_chunk_size": options.query_chunk_size,
                        "device": str(device), "amp_fp16": options.amp_fp16,
                        "use_checkpoint_requested": options.use_checkpoint,
                        "checkpoint_executed": False},
            "main_export_all_K_batch_shape_replayed": True,
            "non_K100_predictions_saved": 0,
            "checks": checks, "counters": counters,
            "reference_prediction_checked": reference_prediction_native is not None,
            "reference_native_atol": REFERENCE_NATIVE_ATOL, "reference_max_abs_native": reference_error,
            "static_hidden_rms_atol": STATIC_HIDDEN_RMS_ATOL,
            "new_parameters": 0, "outer_batteries": 0,
            "scope": ["Main source-val all-K microbatch shapes replayed; only exact K100 queue saved; no Y/V/end/domain passed forward.",
                      "Actual HCR forward hooks provide delta and q; G is a same-weight FP32 replay, not a new parameter.",
                      "Counterfactual fixes selected block h/a/c/b and uses matched selected-slice baseline/shift hidden replays to avoid batch-shape rounding confounding.",
                      "Noise forwards retain original all-K batch shape, shift only its K100 rows' observed S100 by +/-0.002 native; labels unchanged.",
                      "Bridge has empty internal layer axes; its original final prediction is preserved.",
                      "No label-dependent metrics or model selection before the 20-unit scoring barrier.",
                      "Sensitivity is not a retrained ablation, causal effect, or proof that feedback improves forecasts.",
                      "Capture does not replace the main validation export or authenticate checkpoint selection."]}
        _write_new(output_dir / "CAPTURE_DONE.json", receipt)
        return receipt
    except Exception as error:
        _write_new(output_dir / "CAPTURE_FAILURE.json", {"status": "FAILED_NO_AUTOMATIC_RETRY",
            "exception_type": type(error).__name__, "reason": str(error), "counters": counters,
            "checks": checks, "reference_native_atol": REFERENCE_NATIVE_ATOL,
            "reference_max_abs_native": reference_error,
            "partial_array_sha256": (_sha(output_dir / "frozen_diagnostics.npz")
                if (output_dir / "frozen_diagnostics.npz").is_file() else None)})
        raise
    finally:
        # Preserve mixed per-module train/eval flags without moving or changing
        # parameters, gradients, optimizer state, or the caller's main export.
        for module, flag in training_flags:
            module.training = flag
