"""Array contracts only: no repository model imports, data readers, or fitting.

N24 formula transcribed from the pinned public source at lines 68-79:
https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n24_prefix_adaptive_curve_normalization.py
TH1 masking follows run_th1 -> run_t1.CoordinateDataset ->
run_n1a.AttributionDataset, N1A-V4_SOH_RAW (cf=False).
These functions describe current code, not historical execution identity.
"""
from __future__ import annotations

import numpy as np


def n24_position_mean(raw: np.ndarray, valid: np.ndarray) -> np.ndarray:
    valid = np.asarray(valid, dtype=bool).copy()
    if not valid.any():
        valid[:] = True
    return raw[valid, :3, :].mean(axis=(0, 1), keepdims=True)


def n24_transform(raw, valid, source_mean, source_std):
    """Mirror the existing 50/50 transform; this is not a proposed correction."""
    raw = np.asarray(raw, dtype=np.float32)
    mean = np.asarray(source_mean, dtype=np.float32).reshape(1, -1, 1)
    std = np.asarray(source_std, dtype=np.float32).reshape(1, -1, 1)
    adapted = raw.copy()
    adapted[:, :3] = 0.5 * (raw[:, :3] - mean[:, :3]) / std[:, :3] + 0.5 * (
        raw[:, :3] - n24_position_mean(raw, valid)
    ) / std[:, :3]
    adapted[:, 3:] = (raw[:, 3:] - mean[:, 3:]) / std[:, 3:]
    return adapted


def separate_channel_mean(raw, valid):
    """Dimensional reference only; never claimed to have been trained."""
    return raw[np.asarray(valid, dtype=bool), :3, :].mean(axis=(0, 2), keepdims=True)


def soh_only_center(curves, physical, valid):
    """Center only SOH in an explicit [cycle, SOH/CE/EE] array.

    The scalar SOH level is never subtracted from V/I/Q curves or CE/EE.
    This synthetic contract is not a new fitted model or a full RevIN model.
    """
    curve_copy = np.asarray(curves).copy()
    physical_copy = np.asarray(physical).copy()
    level = physical_copy[np.asarray(valid, dtype=bool), 0].mean()
    physical_copy[:, 0] -= level
    return curve_copy, physical_copy, level


def th1_v4_physical(standardized_physical):
    physical = np.asarray(standardized_physical).copy()
    physical[:, 1:] = 0.0
    return physical
