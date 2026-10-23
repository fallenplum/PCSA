"""Transform supplied C-native prefix arrays with an already-bound source scaler.

This interface neither loads data nor fits statistics. It returns only the six
array fields consumed by the native-curve probe. Identity and role are validated
by the inherited prefix schema but are never returned as numerical features.
Only source-code SHA reads/imports performed by ``_pure_modules`` are inherited;
the caller remains responsible for binding actual data/scaler provenance before
providing arrays. Native storage bins are not certified physical SOC or clocks.
"""
from __future__ import annotations

from collections.abc import Mapping
import re

import numpy as np

try:
    from . import reference_context_features as reference
except ImportError:  # Direct sibling imports by the existing script runners.
    import reference_context_features as reference


ReferenceContextError = reference.ReferenceContextError
_SCALER_FIELDS = frozenset({
    "fit_role", "train_ids_sha256", "soh_mean", "soh_std", "raw_mean",
    "raw_std", "raw_count", "std_floor", "rules",
})
OUTPUT_FIELDS = ("RAW", "point_valid", "coverage", "S", "soh_encoded", "z100")


def _require(condition, message):
    if not condition:
        raise ReferenceContextError(message)


def _validated_source_scaler(source, upstream):
    """Validate representation only; this cannot establish external provenance."""
    _require(isinstance(source, Mapping) and set(source) == _SCALER_FIELDS,
             "SOURCE_SCALER_EXACT_SCHEMA_REQUIRED")
    digest = source.get("train_ids_sha256")
    _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
             "SOURCE_TRAIN_ID_SHA256_REQUIRED")
    for key in ("soh_mean", "soh_std", "std_floor"):
        value = source[key]
        _require(isinstance(value, (int, float, np.integer, np.floating))
                 and not isinstance(value, (bool, np.bool_)),
                 "SOURCE_SCALER_NUMERIC_SCALARS_REQUIRED")
    try:
        reference._source_scaler_valid(source, upstream)
        # Upstream applies these statistics in float32; finite float64 values
        # that overflow that representation are not a usable supplied scaler.
        with np.errstate(over="ignore", invalid="ignore"):
            means = np.asarray(source["raw_mean"], dtype=np.float32)
            scales = np.asarray(source["raw_std"], dtype=np.float32)
            soh = np.asarray([source["soh_mean"], source["soh_std"]], dtype=np.float32)
        _require(np.isfinite(means).all() and np.isfinite(scales).all()
                 and np.isfinite(soh).all() and (scales > 0).all() and soh[1] > 0,
                 "SOURCE_SCALER_NOT_FINITE_FLOAT32")
    except ReferenceContextError:
        raise
    except (TypeError, ValueError, OverflowError) as error:
        raise ReferenceContextError("INVALID_SOURCE_SCALER_VALUES") from error


def transform_native_prefixes(rows, source_scaler):
    """Return standardized prefix arrays using supplied source-train statistics.

    Accepted records are exactly the inherited 100-record five-field schema.
    RAW[N,100,2,3,150], coverage[N,100,2,15], S[N,100],
    soh_encoded[N,100] and z100[N] are float32; point_valid[N,100,2,150]
    is bool. Masked RAW values are zeroed before and after standardization.
    ``z100`` remains the unchanged encoded record99 capacity state, without
    adding it to a prediction here. All outputs are independent copied arrays.
    """
    prefixes, _ = reference._prefix_rows(rows, fit_only=False)
    upstream, _ = reference._pure_modules()
    _validated_source_scaler(source_scaler, upstream)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        transformed = [upstream.apply_source_scaler(row, source_scaler) for row in prefixes]
    result = {key: np.stack([row[key] for row in transformed]).copy()
              for key in OUTPUT_FIELDS}
    _require(result["point_valid"].dtype == np.bool_, "TRANSFORMED_POINT_MASK_DTYPE")
    _require(all(result[key].dtype == np.float32 and np.isfinite(result[key]).all()
                 for key in OUTPUT_FIELDS if key != "point_valid"),
             "NONFINITE_OR_NONFLOAT32_TRANSFORMED_PREFIX")
    observed = np.broadcast_to(result["point_valid"][:, :, :, None, :], result["RAW"].shape)
    _require((result["RAW"][~observed] == 0).all(), "MASKED_STANDARDIZED_RAW_NOT_ZERO")
    _require(np.array_equal(result["z100"], result["soh_encoded"][:, 99]),
             "TRANSFORMED_ANCHOR_CHANGED")
    return result
