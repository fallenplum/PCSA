"""Independent local-kernel audit using synthetic inputs and untouched model code.

This script performs no optimizer updates and reads no labels or checkpoints.
It verifies the mathematical meaning of captured SRSR kernels separately from
the empirical benefit claim, which needs real selected-model predictions.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numpy_kernel(delta, rate, write, read):
    """Explicit expansion without cumulative matrix broadcasting."""
    n, length, heads = delta.shape
    output = np.zeros((n, heads, length, length), dtype=np.float64)
    for target in range(length):
        for source in range(target + 1):
            log_attenuation = (delta[:, source + 1 : target + 1] * rate).sum(1)
            similarity = (read[:, target] * write[:, source]).sum(-1)
            output[:, :, target, source] = (
                np.exp(log_attenuation) * delta[:, source] * similarity[:, None]
            )
    return output


def maximum_difference(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def run(project: Path, output: Path):
    sys.path.insert(0, str(project))
    from scripts.self_reference_selection.model import SelfReferenceFlow, selection_kernel
    from scripts.self_reference_selection import common
    from scripts.self_reference_selection.views import construct_views, reference_scale
    from scripts.signal_only_4lodo_epo.model import StandardBlock, Frontend
    from src.models.battery_mamba_prefix_future.model import dense_ssd, serial_ssd_reference

    torch.set_num_threads(2)
    torch.manual_seed(20261110)
    generator = np.random.default_rng(20261110)
    rows = []
    for dtype in (torch.float32, torch.float64):
        content = torch.randn(5, 15, 4, 16, dtype=dtype)
        delta = torch.rand(5, 15, 4, dtype=dtype) * 0.2
        rate = -torch.rand(4, dtype=dtype) * 2.0
        write = torch.randn(5, 15, 4, dtype=dtype)
        read = torch.randn(5, 15, 4, dtype=dtype)
        skip = torch.randn(4, dtype=dtype)
        valid = torch.rand(5, 15) > 0.2
        valid[0] = False
        delta = torch.where(valid[..., None], delta, 0.0)
        write = torch.where(valid[..., None], write, 0.0)
        read = torch.where(valid[..., None], read, 0.0)
        kernel = selection_kernel(delta, rate, write, read)
        independent = numpy_kernel(*(value.numpy().astype(np.float64) for value in (delta, rate, write, read)))
        reconstructed = (
            kernel @ content.double().permute(0, 2, 1, 3)
        ).permute(0, 2, 1, 3) + content.double() * skip.double()[None, None, :, None]
        dense = dense_ssd(content, delta, rate, write, read, skip)
        serial = serial_ssd_reference(content, delta, rate, write, read, skip)
        kernel_error = maximum_difference(kernel.numpy(), independent)
        dense_error = maximum_difference(reconstructed.numpy(), dense.numpy())
        serial_error = maximum_difference(reconstructed.numpy(), serial.numpy())
        assert kernel_error < 1e-12
        tolerance = 1e-5 if dtype == torch.float32 else 1e-12
        assert dense_error < tolerance and serial_error < tolerance
        assert (kernel < 0).any()
        assert torch.count_nonzero(torch.triu(kernel, diagonal=1)) == 0
        assert torch.count_nonzero(kernel[0]) == 0
        rows.append({
            "dtype": str(dtype),
            "kernel_numpy_max_absolute_difference": kernel_error,
            "kernel_reconstruction_vs_dense_max_absolute_difference": dense_error,
            "kernel_reconstruction_vs_serial_max_absolute_difference": serial_error,
            "signed_entries_observed": True,
            "strictly_causal_support": True,
            "all_missing_ssm_kernel_exact_zero": True,
        })

    # Exercise the actual local-block method. These are synthetic untrained
    # parameters, so this check says nothing about trained accuracy.
    local = StandardBlock(local=True).eval()
    network = SelfReferenceFlow.__new__(SelfReferenceFlow)
    nn.Module.__init__(network)
    network.local = local
    network.sr_arm = "PM16"
    network.capture_selection = False
    raw_tokens = torch.randn(4, 15, 64)
    ref_tokens = torch.randn(4, 15, 64)
    valid = torch.rand(4, 15) > 0.2
    valid[0] = False
    expected = network.local_block(raw_tokens, ref_tokens, valid)
    network.capture_selection = True
    network._capture_indices = torch.arange(4)
    captured = network.local_block(raw_tokens, ref_tokens, valid)
    assert torch.equal(expected, captured)
    network.sr_arm = "SR-111"
    network.capture_selection = False
    expected = network.local_block(raw_tokens, ref_tokens, valid)
    network.capture_selection = True
    captured = network.local_block(raw_tokens, ref_tokens, valid)
    assert torch.equal(expected, captured)

    # The capture index follows the frontend's B x 100 x 2 flatten order.
    indices = np.arange(3 * 100 * 2).reshape(3, 100, 2)
    for battery in range(3):
        for record in common.RECORDS:
            for phase in range(2):
                assert indices[battery, record - 1, phase] == (battery * 100 + record - 1) * 2 + phase

    # Construct valid physical VIQ, including invalid NaN points and a fallback
    # cell, then check both route-specific invariance and the fallback boundary.
    physical = generator.normal(size=(2, 100, 2, 150, 3)).astype(np.float32) * 0.03
    physical[..., 0] += 3.6
    physical[..., 1] += 1.5
    physical[..., 2] = np.linspace(0, 2, 150, dtype=np.float32)[None, None, None]
    mask = np.ones(physical.shape[:-1], dtype=bool)
    mask[:, 33, :, 20:40] = False
    mask[1, :20] = False
    physical[~mask] = np.nan
    original_scaler = dict(
        schema="CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1",
        fit_role="source_train_only", mean=[3.5, 0.0, 0.0], scale=[1.0, 1.0, 1.0]
    )
    reference_scaler = dict(mean=[0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
    raw, reference, info = construct_views(physical, mask, original_scaler, reference_scaler)
    assert info[0]["valid"] and not info[1]["valid"]
    np.testing.assert_array_equal(raw[1], reference[1])
    changed = physical.copy()
    changed[:, 20:, ..., 2] *= 5.0
    assert reference_scale(changed[0], mask[0]) == reference_scale(physical[0], mask[0])
    frontend = Frontend(raw_patch=True).eval()
    phase_rows = []
    with torch.no_grad():
        raw_tokens, patch_valid = frontend(torch.tensor(raw[:1]), torch.tensor(mask[:1]), None, None)
        ref_tokens, _ = frontend(torch.tensor(reference[:1]), torch.tensor(mask[:1]), None, None)
        raw_tokens = raw_tokens.reshape(-1, 15, 64)
        ref_tokens = ref_tokens.reshape(-1, 15, 64)
        patch_valid = patch_valid.reshape(-1, 15)
        network._capture_indices = torch.tensor([0, 8, 18, 38, 78, 118, 158, 198])
        network.sr_arm = "SR-111"
        network.local_block(raw_tokens, ref_tokens, patch_valid)
        baseline = copy.deepcopy(network.selection_details)
        for scale in (0.5, 2.0):
            altered = physical[:1].copy()
            altered[..., 1:3] *= np.float32(scale)
            new_raw, new_ref, _ = construct_views(altered, mask[:1], original_scaler, reference_scaler)
            new_raw_tokens, _ = frontend(torch.tensor(new_raw), torch.tensor(mask[:1]), None, None)
            new_ref_tokens, _ = frontend(torch.tensor(new_ref), torch.tensor(mask[:1]), None, None)
            network.local_block(new_raw_tokens.reshape(-1, 15, 64), new_ref_tokens.reshape(-1, 15, 64), patch_valid)
            observed = network.selection_details
            errors = {key: maximum_difference(baseline[key].numpy(), observed[key].numpy()) for key in ("delta", "B", "C", "kernel")}
            assert all(value < 1e-7 for value in errors.values())
            assert not torch.equal(baseline["content"], observed["content"])
            phase_rows.append({"scale": scale, "maximum_absolute_differences": errors, "raw_content_changed": True})

    source_files = [
        "scripts/self_reference_selection/model.py",
        "scripts/self_reference_selection/views.py",
        "scripts/signal_only_4lodo_epo/model.py",
        "src/models/battery_mamba_prefix_future/model.py",
    ]
    report = {
        "status": "PASS",
        "optimizer_updates": 0,
        "labels_read": 0,
        "selected_checkpoints_read": 0,
        "synthetic_inputs_only": True,
        "kernel_shape": ["record_phase", 4, 15, 15],
        "B_C_shared_across_heads": True,
        "B_C_state_width": 4,
        "kernel_scope": "post-depthwise-content to pre-gated-normalization SSD output, excluding D skip",
        "PM16_capture_forward_bitwise_equal": True,
        "SR111_capture_forward_bitwise_equal": True,
        "capture_index_matches_battery_record_phase_order": True,
        "numerical_rows": rows,
        "physical_common_scaling_rows": phase_rows,
        "reference_after_slot20_isolation": True,
        "fallback_equals_raw": True,
        "code_sha256": {relative: file_sha(project / relative) for relative in source_files},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "kernel_math_and_capture_acceptance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.project, args.output)
