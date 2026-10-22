"""Fold-local C-prefix scaling and the frozen H/M/R400 representation.

Only the five supplied 100-record prefix arrays are inspected. Management
identity/role fields never enter features; all other row values are ignored.
The SHA-bound upstream module is imported for its pure fit/apply functions,
never its preparation program or any data loader. The prior summary helper
computes HMRD internally; only its HMR400 result is retained: D is neither
fitted, returned, nor available as an input in this interface.

Returned features retain all 400 coordinates. Downstream code selects the
HM[:310] or HMR[:400] columns using ``keep``. H is the new fold-local source
SOH standardization and is not standardized a second time. Stored phase-grid
bins are storage coordinates, not physical SOC intervals.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT.parent / "_hcld_observation_dynamics_worktree/scripts/hcld_data.py"
SOURCE_SHA256 = "da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817"
SUMMARY_PATH = Path(__file__).with_name("c_raw_information_features.py")
SUMMARY_SHA256 = "decd8be452e7ac2d10d47f457329b3971d29bbc1c83ca7f980ce350d502a13e0"
GROUP_WIDTHS = {"HM": 310, "HMR": 400}
PREFIX_FIELDS = ("RAW", "point_valid", "coverage", "soh_real", "soh_encoded")
_MODULES = {}


class ReferenceContextError(ValueError):
    """A prefix schema, role, or frozen pure-source identity does not match."""


def _require(condition, message):
    if not condition:
        raise ReferenceContextError(message)


def _verified_module(path, expected_sha, name):
    # Recheck on each public call, even when this module was imported earlier.
    body = Path(path).read_bytes()
    _require(hashlib.sha256(body).hexdigest() == expected_sha,
             "FROZEN_PURE_SOURCE_SHA256_MISMATCH")
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, path)
        _require(spec is not None and spec.loader is not None, "PURE_SOURCE_IMPORT_SPEC")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # Required by the upstream dataclass decorator.
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        _MODULES[name] = module
    return _MODULES[name]


def _pure_modules():
    return (_verified_module(SOURCE_PATH, SOURCE_SHA256, "_reference_context_hcld_pure"),
            _verified_module(SUMMARY_PATH, SUMMARY_SHA256, "_reference_context_summary_pure"))


def _prefix_rows(rows, *, fit_only):
    _require(not isinstance(rows, (str, bytes, Mapping)), "ROWS_MUST_BE_PREFIX_SEQUENCE")
    rows = tuple(rows)
    _require(bool(rows), "NONEMPTY_PREFIX_ROWS_REQUIRED")
    prefixes, identities = [], []
    for row in rows:
        _require(isinstance(row, Mapping), "PREFIX_ROW_MUST_BE_MAPPING")
        identity, role = row.get("battery_id"), row.get("fold_role")
        _require(isinstance(identity, str) and bool(identity), "BATTERY_ID_REQUIRED")
        _require(role in ("fit", "selection", "held"), "UNREGISTERED_FOLD_ROLE")
        _require(not fit_only or role == "fit", "SCALER_REQUIRES_FIT_ROLE_ONLY")
        _require(all(key in row for key in PREFIX_FIELDS), "MISSING_PREFIX_FIELD")
        # No iteration over row.items(), and no access to any future/target key.
        arrays = {key: np.asarray(row[key]) for key in PREFIX_FIELDS}
        raw, point, coverage, real, encoded = (arrays[key] for key in PREFIX_FIELDS)
        _require(raw.shape == (100, 2, 3, 150), "EXPECTED_RAW_100_2_3_150")
        _require(point.shape == (100, 2, 150), "EXPECTED_POINT_VALID_100_2_150")
        _require(coverage.shape == (100, 2, 15), "EXPECTED_COVERAGE_100_2_15")
        _require(real.shape == encoded.shape == (100,), "EXPECTED_CAPACITY_HISTORY_100")
        _require(point.dtype == np.bool_, "EXPECTED_BOOLEAN_POINT_VALID")
        _require(all(arrays[key].dtype == np.float32
                     for key in ("RAW", "coverage", "soh_real", "soh_encoded")),
                 "EXPECTED_EXACT_FLOAT32_PREFIX_ARRAYS")
        # Native record_soh accepts float64 > .01 before casting to float32;
        # a valid value may round down to the float32 threshold. This is not
        # raw-source acceptance: the caller must bind native provenance.
        _require(np.isfinite(real).all() and (real >= np.float32(.01)).all()
                 and np.isfinite(encoded).all(), "INVALID_OBSERVED_CAPACITY_HISTORY")
        exact_encoded = ((real - np.float32(.8)) / np.float32(.2)).astype(np.float32)
        _require(np.array_equal(encoded, exact_encoded), "ENCODED_CAPACITY_AFFINE_MISMATCH")
        exact_coverage = point.reshape(100, 2, 15, 10).mean(-1).astype(np.float32)
        _require(np.array_equal(coverage, exact_coverage), "COVERAGE_POINT_VALID_MISMATCH")
        observed = np.broadcast_to(point[:, :, None, :], raw.shape)
        _require(np.isfinite(raw[observed]).all(), "NONFINITE_OBSERVED_RAW")
        # Mask before calling upstream pure fit/apply: masked NaN is not data.
        arrays["RAW"] = np.where(observed, raw, np.float32(0)).copy()
        for key in PREFIX_FIELDS[1:]:
            arrays[key] = arrays[key].copy()
        prefixes.append(arrays)
        identities.append(identity)
    _require(len(set(identities)) == len(identities), "DUPLICATE_PREFIX_IDENTITY")
    return prefixes, identities


def _source_scaler_valid(source, upstream):
    _require(isinstance(source, Mapping), "SOURCE_SCALER_MAPPING_REQUIRED")
    _require(source.get("fit_role") == "train" and
             source.get("rules") == upstream.C_RULES["version"], "SOURCE_SCALER_RULES_MISMATCH")
    _require(isinstance(source.get("train_ids_sha256"), str) and
             len(source["train_ids_sha256"]) == 64, "SOURCE_TRAIN_ID_HASH_REQUIRED")
    mean = np.asarray(source.get("raw_mean"), dtype=np.float64)
    std = np.asarray(source.get("raw_std"), dtype=np.float64)
    count = np.asarray(source.get("raw_count"))
    _require(mean.shape == std.shape == count.shape == (2, 3), "SOURCE_SCALER_RAW_SHAPE")
    _require(np.isfinite(mean).all() and np.isfinite(std).all() and
             (std >= 1e-6).all() and count.dtype.kind in "iu" and (count >= 0).all(),
             "INVALID_SOURCE_RAW_STATISTICS")
    _require(np.isfinite(source.get("soh_mean", np.nan)) and
             np.isfinite(source.get("soh_std", np.nan)) and source["soh_std"] >= 1e-6
             and source.get("std_floor") == 1e-6, "INVALID_SOURCE_CAPACITY_STATISTICS")


def _raw_hmr(prefixes, source_scaler, upstream, summary):
    standardized = [upstream.apply_source_scaler(row, source_scaler) for row in prefixes]
    values = {key: np.stack([row[key] for row in standardized])
              for key in ("RAW", "point_valid", "coverage", "S", "soh_encoded", "z100")}
    extracted = summary.extract_features(values["RAW"], values["point_valid"],
                                         values["coverage"], values["S"])
    # The old helper also produces D; it is discarded immediately, not fitted.
    hmr = extracted["HMR"].copy()
    return hmr, values


def fit_training_prefixes(rows):
    """Fit only explicitly fit-role prefix rows, with no file or target I/O.

    ``source_scaler`` is the unchanged upstream return value and JSON-safe;
    the other three arrays can be stored together in an NPZ by the caller.
    """
    prefixes, identities = _prefix_rows(rows, fit_only=True)
    upstream, summary = _pure_modules()
    source = upstream.fit_source_scaler(prefixes, identities)
    _source_scaler_valid(source, upstream)
    hmr, _ = _raw_hmr(prefixes, source, upstream, summary)
    mean = hmr.astype(np.float64).mean(0)
    std = hmr.astype(np.float64).std(0)
    keep = std > 1e-8
    mean[:100], std[:100] = 0., 1.
    std[~keep] = 1.
    return {"source_scaler": source, "derived_mean": mean, "derived_std": std, "keep": keep}


def transform_prefixes(rows, scaler):
    """Transform fit/selection/held prefixes using only the already-fit state.

    Shapes/dtypes: S[N,100], features[N,400], soh_encoded[N,100], z100[N],
    all float32. The anchor is the unchanged encoded record99 value. The
    supplied scaler and input arrays are never modified; no labels returned.
    """
    prefixes, _ = _prefix_rows(rows, fit_only=False)
    upstream, summary = _pure_modules()
    _require(isinstance(scaler, Mapping) and set(scaler) == {
        "source_scaler", "derived_mean", "derived_std", "keep"}, "DERIVED_SCALER_SCHEMA")
    _source_scaler_valid(scaler["source_scaler"], upstream)
    mean, std, keep = (np.asarray(scaler[key]) for key in ("derived_mean", "derived_std", "keep"))
    _require(mean.shape == std.shape == keep.shape == (400,), "DERIVED_SCALER_WIDTH_400")
    _require(mean.dtype == std.dtype == np.float64 and keep.dtype == np.bool_,
             "DERIVED_SCALER_EXACT_DTYPES")
    _require(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(),
             "INVALID_DERIVED_STATISTICS")
    _require(np.array_equal(mean[:100], np.zeros(100)) and
             np.array_equal(std[:100], np.ones(100)) and (std[~keep] == 1.).all(),
             "H_MUST_NOT_BE_RESTANDARDIZED")
    hmr, values = _raw_hmr(prefixes, scaler["source_scaler"], upstream, summary)
    with np.errstate(over="ignore", invalid="ignore"):
        features = ((hmr.astype(np.float64) - mean) / std).astype(np.float32)
    _require(np.isfinite(features).all(), "NONFINITE_TRANSFORMED_PREFIX_FEATURES")
    _require(np.array_equal(features[:, :100], values["S"]), "H_HISTORY_CHANGED")
    result = {"S": values["S"].copy(), "features": features,
              "soh_encoded": values["soh_encoded"].copy(), "z100": values["z100"].copy()}
    _require(np.array_equal(result["z100"], result["soh_encoded"][:, 99]), "ANCHOR_CHANGED")
    return result
