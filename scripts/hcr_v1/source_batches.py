"""HCR source-only tensor preparation; record_end never enters model inputs."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from . import data


@dataclass
class SourceArrays:
    rows: tuple[int, ...]
    X: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    valid: np.ndarray
    names: tuple[str, ...]
    domains: tuple[str, ...]
    ends: np.ndarray


def load_source(corpus, roles, *, rows=None):
    requested = tuple(roles.source if rows is None else rows)
    data.need(requested and set(requested) <= set(roles.source), "SOURCE_ROWS_ONLY")
    data.need(not set(requested).difference(roles.train).difference(roles.val), "TEST_ROLE_NOT_ALLOWED")
    values = {field: data.read_rows(corpus, field, list(requested)) for field in sorted(data.SOURCE_FIELDS)}
    n = len(requested)
    X = values["cycle_curve_data"]
    data.need(X.shape in {(n, 100, 3, 300), (n, 100, 4, 300)}, "ORIGINAL_VIQ_SHAPE_CHANGED")
    X = np.ascontiguousarray(X[:, :, :3], dtype=np.float32)
    cycle_mask = values["cycle_attn_mask"].astype(bool)
    data.need(cycle_mask.shape == (n, 100) and cycle_mask.all(), "COMPLETE_SOURCE_PREFIX_REQUIRED")
    S_encoded = np.asarray(values["soh_input"], dtype=np.float32)
    if S_encoded.shape == (n, 100, 1):
        S_encoded = S_encoded[..., 0]
    Y_encoded = np.asarray(values["soh_trajectory"], dtype=np.float32)
    mask = values["trajectory_mask"]
    data.need(S_encoded.shape == (n, 100) and Y_encoded.shape == mask.shape == (n, 5000),
              "ORIGINAL_SOH_SHAPES_CHANGED")
    data.need(np.isin(mask, (0, 1)).all(), "BINARY_TARGET_MASK_REQUIRED")
    end = np.where(mask, np.arange(5000)[None, :] + 1, 0).max(axis=1)
    stored_expected = (np.arange(5000)[None, :] >= 100) & (np.arange(5000)[None, :] < end[:, None])
    data.need(np.array_equal(mask.astype(bool), stored_expected) and (end > 100).all(),
              "STORED_K100_MASK_CONTRACT_CHANGED")
    # The old adapter reconstructs [K,end) for every K=1..100. Establish the
    # additional early labels using the SAME stored values, without replacing Y.
    data.need(np.isfinite(S_encoded).all() and
              np.array_equal(S_encoded, Y_encoded[:, :100]),
              "EARLY_TARGETS_DIFFER_FROM_OBSERVED_SOH_CANNOT_REUSE_ALL_K_PROTOCOL")
    valid = np.arange(5000)[None, :] < end[:, None]
    data.need(np.isfinite(X).all() and np.isfinite(Y_encoded[valid]).all(),
              "NONFINITE_SOURCE_VALID_VALUES_NO_REPAIR_AUTHORIZED")
    S = (np.float32(.8) + np.float32(.2) * S_encoded).astype(np.float32)
    Y = np.where(valid, np.float32(.8) + np.float32(.2) * Y_encoded, np.float32(0)).astype(np.float32)
    return SourceArrays(requested, X, S[..., None], Y, valid,
                        tuple(roles.names[i] for i in requested), tuple(roles.domains[i] for i in requested), end)


def sample_batch(arrays, sample_indices, *, device="cpu"):
    """Indices enumerate battery-major K=1..100, matching the original adapter."""
    samples = np.asarray(sample_indices, dtype=np.int64)
    data.need(samples.ndim == 1 and len(samples) and (samples >= 0).all() and
              (samples < 100 * len(arrays.rows)).all(), "SAMPLE_INDEX_OUTSIDE_SOURCE")
    batteries = samples // 100
    K = samples % 100 + 1
    M = np.arange(100)[None, :] < K[:, None]
    # Mask before any new encoding/aggregation. The model repeats this guard.
    X = np.where(M[:, :, None, None], arrays.X[batteries], np.float32(0))
    S = np.where(M[:, :, None], arrays.S[batteries], np.float32(0))
    return {
        "X": torch.as_tensor(X, device=device), "S": torch.as_tensor(S, device=device),
        "M": torch.as_tensor(M, dtype=torch.bool, device=device),
        "K": torch.as_tensor(K, dtype=torch.int64, device=device),
        "Y": torch.as_tensor(arrays.Y[batteries], device=device),
        "V": torch.as_tensor(arrays.valid[batteries], dtype=torch.bool, device=device),
        "battery_indices": batteries, "sample_indices": samples,
    }
