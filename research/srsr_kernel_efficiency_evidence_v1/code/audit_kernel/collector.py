"""Capture real selected-model local kernels and quantify their supported changes.

The caller owns checkpoint authentication, physical input/scaler authentication,
source/target access policy, and the prediction-risk archives. This module does
not load labels or select examples using prediction performance.
"""
from __future__ import annotations

import copy
import sys
from unittest.mock import patch

import numpy as np
import torch


RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
SCALES = (0.5, 1.0, 2.0)


def independent_kernel(delta, rate, write, read):
    """Reconstruct K using explicit j-to-t recurrence lengths in NumPy FP64."""
    delta, rate, write, read = (
        np.asarray(value, dtype=np.float64) for value in (delta, rate, write, read)
    )
    count, length, heads = delta.shape
    result = np.zeros((count, heads, length, length), dtype=np.float64)
    for target in range(length):
        for source in range(target + 1):
            decay = np.exp((delta[:, source + 1 : target + 1] * rate).sum(1))
            similarity = (read[:, target] * write[:, source]).sum(-1)
            result[:, :, target, source] = decay * delta[:, source] * similarity[:, None]
    return result


def _kernel_reconstruction(details, observed_y, skip):
    content = details["content"].astype(np.float64).reshape(-1, 15, 4, 16)
    independent = independent_kernel(details["delta"], details["A"], details["B"], details["C"])
    core = np.matmul(independent, content.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    observed_core = observed_y.astype(np.float64) - content * np.asarray(skip, dtype=np.float64)[None, None, :, None]
    absolute = np.abs(core - observed_core)
    return {
        "kernel_numpy_max_absolute_difference": float(np.abs(independent - details["kernel"]).max()),
        "ssd_core_reconstruction_max_absolute_difference": float(absolute.max()),
        "ssd_core_reconstruction_relative_frobenius": float(
            np.linalg.norm(core - observed_core) / (np.linalg.norm(observed_core) + 1e-12)
        ),
        "core_max_absolute_value": float(np.abs(observed_core).max()),
    }


@torch.inference_mode()
def capture_one(network, physical, point_mask, original_scaler, reference_scaler, construct_views, scale=1.0):
    """Capture 8 registered records x 2 phase x 4 heads for one battery.

    Scaling changes only legal physical I and Q points. Mask/phase extraction is
    fixed and source scalers remain frozen. The actual dense_ssd return is
    captured so K reconstruction checks the executed local operator.
    """
    module = sys.modules[network.__class__.__module__]
    common = module.c
    previous_records = getattr(common, "RECORDS", None)
    previous_capture = getattr(network, "capture_selection", False)
    previous_training = network.training
    common.RECORDS = RECORDS
    network.eval()
    x = np.asarray(physical, dtype=np.float32).copy()
    mask = np.asarray(point_mask, dtype=bool)
    if x.ndim == 4:
        x, mask = x[None], mask[None]
    assert x.shape == (1, 100, 2, 150, 3) and mask.shape == x.shape[:-1]
    x[..., 1:3] = np.where(mask[..., None], x[..., 1:3] * np.float32(scale), 0.0)
    raw, reference, information = construct_views(x, mask, original_scaler, reference_scaler)
    device = next(network.parameters()).device
    args = dict(
        raw=torch.as_tensor(raw, dtype=torch.float32, device=device),
        point_mask=torch.as_tensor(mask, dtype=torch.bool, device=device),
        reference=torch.as_tensor(reference, dtype=torch.float32, device=device),
        cutoff=100,
    )
    original_ssd = module.dense_ssd
    ssd_calls = []

    def capture_ssd(content, delta, rate, write, read, skip):
        actual = original_ssd(content, delta, rate, write, read, skip)
        indices = network._capture_indices
        ssd_calls.append((actual[indices].detach().cpu().numpy(), skip.detach().cpu().numpy()))
        return actual

    try:
        network.capture_selection = False
        normal = network(**args)
        network.capture_selection = True
        with patch.object(module, "dense_ssd", capture_ssd):
            result = network(**args)
        details = {
            name: value.detach().cpu().numpy().copy()
            for name, value in network.selection_details.items()
        }
        assert len(ssd_calls) == 1, "EXPECTED_SINGLE_LOCAL_SSD_CALL"
        query_difference = float((normal["queries"] - result["queries"]).abs().max().cpu())
        anchor_difference = float((normal["anchor"] - result["anchor"]).abs().max().cpu())
        reconstruction = _kernel_reconstruction(details, *ssd_calls[0])
        details["queries"] = result["queries"].detach().cpu().numpy()
        details["learned_anchor"] = result["anchor"].detach().cpu().numpy()
        reconstruction.update(
            capture_vs_normal_query_max_absolute_difference=query_difference,
            capture_vs_normal_anchor_max_absolute_difference=anchor_difference,
        )
        return details, information[0], reconstruction
    finally:
        network.capture_selection = previous_capture
        network.train(previous_training)
        if previous_records is None:
            delattr(common, "RECORDS")
        else:
            common.RECORDS = previous_records


def supported_change(before, after, support):
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    support = np.broadcast_to(support, before.shape)
    left = np.where(support, before, 0.0)
    right = np.where(support, after, 0.0)
    norm = float(np.linalg.norm(left))
    absolute = float(np.linalg.norm(right - left))
    return {
        "absolute_frobenius": absolute,
        "relative_frobenius": absolute / (norm + 1e-12),
        "original_frobenius": norm,
        "maximum_absolute_entry": float(np.abs(right - left).max()),
        "supported_entries": int(support.sum()),
        "near_zero_original": norm <= 1e-12,
    }


def cell_features(baseline, interventions):
    """Compute one battery's features using every registered valid record/phase.

    No average kernel across different batteries enters these features.
    """
    valid = np.asarray(baseline["valid"], dtype=bool)
    pair = valid[:, None, :, None] & valid[:, None, None, :]
    kernel = np.asarray(baseline["kernel"], dtype=np.float64)
    causal = np.tri(15, dtype=bool)[None, None]
    supported = pair & causal
    signed = kernel[np.broadcast_to(supported, kernel.shape)]
    absolute_mass = np.where(supported, np.abs(kernel), 0.0)
    source = np.arange(15)[None, None, None, :]
    target = np.arange(15)[None, None, :, None]
    mass = float(absolute_mass.sum())
    result = {
        "supported_record_phases": int(valid.any(-1).sum()),
        "supported_causal_kernel_entries": int(np.broadcast_to(supported, kernel.shape).sum()),
        "kernel_negative_fraction": float((signed < 0).mean()) if len(signed) else None,
        "kernel_absolute_mass": mass,
        "absolute_mass_weighted_lag": float((absolute_mass * (target - source)).sum() / mass) if mass else None,
        "lag_ge5_absolute_mass_fraction": float((absolute_mass * (target - source >= 5)).sum() / mass) if mass else None,
        "scale_changes": {},
    }
    for scale, changed in interventions.items():
        changed_valid = np.asarray(changed["valid"], dtype=bool)
        assert np.array_equal(valid, changed_valid), "SCALE_INTERVENTION_CHANGED_PATCH_MASK"
        branch = {
            name: supported_change(baseline[name], changed[name], valid[..., None])
            for name in ("delta", "B", "C")
        }
        branch["kernel"] = supported_change(kernel, changed["kernel"], pair)
        branch["query_max_absolute_change_encoded"] = float(
            np.abs(np.asarray(changed["queries"], dtype=np.float64) - baseline["queries"]).max()
        )
        result["scale_changes"][str(scale)] = branch
    changes = [result["scale_changes"][str(value)]["kernel"]["relative_frobenius"] for value in (0.5, 2.0)]
    result["kernel_common_scale_sensitivity"] = float(np.mean(changes))
    result["kernel_common_scale_max_absolute_change"] = float(max(
        result["scale_changes"][str(value)]["kernel"]["maximum_absolute_entry"] for value in (0.5, 2.0)
    ))
    return result
