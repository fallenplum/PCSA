"""Three source-only Ridge controls under the causal-prefix bridge contract.

Feature/scaler choice is explicit: the common 520 zero-filled SOH/missingness
columns receive one source-train column transform shared by S/A/D. Missing SOH
entries are then reset to zero, while real zero coverage/mask ratios remain
meaningful. The 360 A/D summaries share a single transform fitted on supported
source-train ABS summaries; unsupported summaries are zero AFTER that transform.
There is no per-battery or delta-specific scaling and no alpha-selection logic.

Ridge solves use FP64 and an unpenalized intercept. Queries sharing a training
support mask reuse one centered Gram eigendecomposition for all nine alphas and
all corresponding targets. No-source queries return residual zero, not a label.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json

import numpy as np
import torch

from src.models.causal_delta_bridge import prepare_raw_slots, query_cycles


VARIANTS = ("S", "A", "D")
ALPHA_GRID = (1e-4, 1e-3, 1e-2, .1, 1., 10., 100., 1000., 10000.)
COMMON_DIM = 520
SUMMARY_DIM = 360
FEATURE_SCHEMA = "PCSA_CAUSAL_DELTA_RIDGE_FEATURES_V1"
SCALER_SCHEMA = "PCSA_CAUSAL_DELTA_RIDGE_SHARED_SCALER_V1"
FIT_SCHEMA = "PCSA_CAUSAL_DELTA_RIDGE_ALPHA_GRID_V1"
SCALE_FLOOR = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _binary(value, shape, name):
    array = np.asarray(value)
    require(array.shape == tuple(shape), name + "_SHAPE")
    require(bool(np.all((array == 0) | (array == 1))), name + "_NON_BINARY")
    return array.astype(np.bool_, copy=False)


def _masked_summary(content, common):
    """Fixed cycle blocks and separate 15 bins of 10 points per phase."""
    count = len(content)
    # Keep the channel-major view while summing, then permute only the small
    # summary. This avoids copying a full cohort's RAW to restore phase order.
    blocks = content.reshape(count, 4, 25, 3, 2, 15, 10)
    observed = common.reshape(count, 4, 25, 2, 15, 10)
    supports = observed.sum(axis=(2, 5), dtype=np.int64)
    totals = blocks.sum(axis=(2, 6), dtype=np.float64).transpose(0, 1, 3, 2, 4)
    denominator = np.maximum(supports[:, :, :, None, :], 1)
    values = totals / denominator
    valid = np.broadcast_to(supports[:, :, :, None, :] > 0, values.shape)
    values = np.where(valid, values, 0.)
    return (values.reshape(count, SUMMARY_DIM), valid.reshape(count, SUMMARY_DIM).copy(),
            (supports.astype(np.float64) / 250.).reshape(count, 120))


def extract_features(pack):
    """Read only RAW/S/soh_mask/point_mask/anchor from a source prefix pack.

    Additional pack fields (e.g. cached labels/IDs) are never traversed. SOH is
    already source-standardized, RAW already phase/channel-source-standardized.
    This extraction neither fits a scaler nor consumes any future support.
    """
    require(isinstance(pack, dict), "PREFIX_PACK_DICT_REQUIRED")
    required = ("RAW", "S", "soh_mask", "point_mask", "anchor")
    require(all(name in pack for name in required), "FIVE_EXPLICIT_PREFIX_FIELDS_REQUIRED")
    raw, soh, anchor = (np.asarray(pack[name]) for name in ("RAW", "S", "anchor"))
    require(raw.ndim == 5 and raw.shape[1:] == (100, 2, 3, 150) and len(raw) > 0,
            "RAW_REQUIRES_B_100_2_3_150")
    count = len(raw)
    require(raw.dtype == np.float32 and soh.shape == (count, 100) and
            np.issubdtype(soh.dtype, np.floating), "STANDARDIZED_RAW_FP32_AND_SOH_SHAPE_REQUIRED")
    soh_mask = _binary(pack["soh_mask"], (count, 100), "SOH_MASK")
    point_mask = _binary(pack["point_mask"], (count, 100, 2, 150), "POINT_MASK")
    require(bool(soh_mask[:, 99].all()), "LEGAL_SOH100_REQUIRED")
    require(bool(np.isfinite(soh[soh_mask]).all()), "NONFINITE_SUPPORTED_SOH")
    require(anchor.shape == (count,) and bool(np.isfinite(anchor).all()), "FINITE_PREFIX_ANCHOR_REQUIRED")
    safe_soh = np.where(soh_mask, soh.astype(np.float64), 0.)
    # No actual model forward occurs: these are the same deterministic prefix
    # reference/mask functions used by the N/A/D wrapper. Small fixed extraction
    # batches bound temporary RAW copies without changing any per-cell feature.
    abs_summary = np.empty((count, SUMMARY_DIM), dtype=np.float64)
    delta_summary = np.empty_like(abs_summary)
    supported = np.empty((count, SUMMARY_DIM), dtype=np.bool_)
    ratios = np.empty((count, 120), dtype=np.float64)
    coverage = np.empty((count, 200), dtype=np.float64)
    for start in range(0, count, 32):
        stop = min(start + 32, count)
        raw_tensor = torch.from_numpy(np.ascontiguousarray(raw[start:stop]))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(point_mask[start:stop]))
        with torch.no_grad():
            absolute = prepare_raw_slots(raw_tensor, mask_tensor, "A")
            delta = prepare_raw_slots(raw_tensor, mask_tensor, "D")
        common = absolute["Mstar"].cpu().numpy()
        require(np.array_equal(common, delta["Mstar"].cpu().numpy()), "MATCHED_RAW_SUPPORT_CHANGED")
        aa, vv, rr = _masked_summary(absolute["content"].cpu().numpy(), common)
        dd, delta_valid, delta_ratios = _masked_summary(delta["content"].cpu().numpy(), common)
        require(np.array_equal(vv, delta_valid) and np.array_equal(rr, delta_ratios),
                "MATCHED_RAW_SUMMARY_SUPPORT_CHANGED")
        abs_summary[start:stop], delta_summary[start:stop] = aa, dd
        supported[start:stop], ratios[start:stop] = vv, rr
        coverage[start:stop] = common.reshape(stop - start, 100, 2, 150).mean(
            axis=-1, dtype=np.float64).reshape(stop - start, 200)
    shared = np.concatenate((safe_soh, soh_mask.astype(np.float64), coverage, ratios), axis=1)
    result = dict(schema=FEATURE_SCHEMA, common=shared, absolute=abs_summary,
                  delta=delta_summary, summary_supported=supported,
                  soh_mask=soh_mask.copy(), anchor=anchor.astype(np.float64, copy=True))
    _validate_features(result)
    return result


def _validate_features(features):
    require(isinstance(features, dict) and features.get("schema") == FEATURE_SCHEMA,
            "RIDGE_FEATURE_SCHEMA_REQUIRED")
    fields = ("common", "absolute", "delta", "summary_supported", "soh_mask", "anchor")
    require(all(name in features for name in fields), "COMPLETE_RIDGE_FEATURE_BUNDLE_REQUIRED")
    count = len(features["common"])
    require(count > 0, "NONEMPTY_RIDGE_FEATURES_REQUIRED")
    for name, dim in (("common", COMMON_DIM), ("absolute", SUMMARY_DIM), ("delta", SUMMARY_DIM)):
        array = np.asarray(features[name])
        require(array.shape == (count, dim) and array.dtype == np.float64 and
                bool(np.isfinite(array).all()), "FINITE_FP64_RIDGE_FEATURES_" + name)
    supported = _binary(features["summary_supported"], (count, SUMMARY_DIM), "SUMMARY_SUPPORTED")
    soh_mask = _binary(features["soh_mask"], (count, 100), "FEATURE_SOH_MASK")
    anchor = np.asarray(features["anchor"])
    require(anchor.shape == (count,) and bool(np.isfinite(anchor).all()), "FINITE_FEATURE_ANCHOR_REQUIRED")
    require(bool(np.all(np.asarray(features["absolute"])[~supported] == 0)) and
            bool(np.all(np.asarray(features["delta"])[~supported] == 0)), "UNSUPPORTED_SUMMARIES_MUST_BE_ZERO")
    require(bool(np.all(np.asarray(features["common"])[:, :100][~soh_mask] == 0)),
            "MISSING_SOH_FEATURES_MUST_BE_ZERO")
    return count


def fit_shared_scaler(train_features):
    """Fit once per context, using source-train only; share across S/A/D."""
    count = _validate_features(train_features)
    common = train_features["common"]
    common_mean = common.mean(axis=0, dtype=np.float64)
    common_population_std = common.std(axis=0, ddof=0, dtype=np.float64)
    absolute, support = train_features["absolute"], train_features["summary_supported"]
    observed_count = support.sum(axis=0, dtype=np.int64)
    raw_mean = np.where(support, absolute, 0.).sum(axis=0, dtype=np.float64) / np.maximum(observed_count, 1)
    centered = np.where(support, absolute - raw_mean, 0.)
    raw_population_std = np.sqrt(np.square(centered).sum(axis=0, dtype=np.float64) / np.maximum(observed_count, 1))
    scaler = dict(schema=SCALER_SCHEMA, fit_role="source_train", train_batteries=count,
        common_mean=common_mean, common_scale=np.maximum(common_population_std, SCALE_FLOOR),
        common_population_std=common_population_std, raw_mean=raw_mean,
        raw_scale=np.maximum(raw_population_std, SCALE_FLOOR), raw_population_std=raw_population_std,
        raw_observed_count=observed_count, scale_floor=SCALE_FLOOR,
        common_transform="source_train_zero_filled_columns_then_reset_missing_SOH_only",
        summary_transform="supported_source_train_ABS_fit_shared_by_ABS_and_DELTA")
    _validate_scaler(scaler)
    return scaler


def _validate_scaler(scaler):
    require(isinstance(scaler, dict) and scaler.get("schema") == SCALER_SCHEMA and
            scaler.get("fit_role") == "source_train" and
            type(scaler.get("train_batteries")) is int and scaler["train_batteries"] > 0 and
            scaler.get("scale_floor") == SCALE_FLOOR, "EXACT_SHARED_SOURCE_SCALER_REQUIRED")
    for name, dim in (("common_mean", COMMON_DIM), ("common_scale", COMMON_DIM),
                      ("common_population_std", COMMON_DIM), ("raw_mean", SUMMARY_DIM),
                      ("raw_scale", SUMMARY_DIM), ("raw_population_std", SUMMARY_DIM)):
        array = np.asarray(scaler[name])
        require(array.shape == (dim,) and array.dtype == np.float64 and bool(np.isfinite(array).all()),
                "SCALER_DIMENSION_OR_DTYPE_CHANGED_" + name)
        if name.endswith("scale"):
            require(bool(np.all(array >= SCALE_FLOOR)), "SCALER_BELOW_FIXED_FLOOR")
        if name.endswith("population_std"):
            require(bool(np.all(array >= 0)), "NEGATIVE_POPULATION_STD")
    observed = np.asarray(scaler["raw_observed_count"])
    require(observed.shape == (SUMMARY_DIM,) and np.issubdtype(observed.dtype, np.integer) and
            bool(np.all((observed >= 0) & (observed <= scaler["train_batteries"]))),
            "INVALID_RAW_SOURCE_COUNTS")


def serialize_scaler(scaler):
    _validate_scaler(scaler)
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in scaler.items()}


def deserialize_scaler(value):
    require(isinstance(value, dict), "SERIALIZED_SCALER_DICT_REQUIRED")
    scaler = dict(value)
    for name in ("common_mean", "common_scale", "common_population_std", "raw_mean", "raw_scale", "raw_population_std"):
        scaler[name] = np.asarray(value[name], dtype=np.float64)
    scaler["raw_observed_count"] = np.asarray(value["raw_observed_count"], dtype=np.int64)
    _validate_scaler(scaler)
    return scaler


def scaler_hash(scaler):
    return hashlib.sha256(json.dumps(serialize_scaler(scaler), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def transform_features(features, scaler, variant):
    count = _validate_features(features)
    _validate_scaler(scaler)
    require(variant in VARIANTS, "UNKNOWN_RIDGE_VARIANT")
    common = (features["common"] - scaler["common_mean"]) / scaler["common_scale"]
    common[:, :100] = np.where(features["soh_mask"], common[:, :100], 0.)
    if variant == "S":
        result = common
    else:
        summary = features["absolute" if variant == "A" else "delta"]
        transformed = (summary - scaler["raw_mean"]) / scaler["raw_scale"]
        transformed = np.where(features["summary_supported"], transformed, 0.)
        result = np.concatenate((common, transformed), axis=1)
    require(result.shape == (count, COMMON_DIM if variant == "S" else COMMON_DIM + SUMMARY_DIM)
            and result.dtype == np.float64 and bool(np.isfinite(result).all()), "INVALID_TRANSFORMED_RIDGE_FEATURES")
    return result


def _positive_spectrum(gram):
    values, vectors = np.linalg.eigh((gram + gram.T) * .5)
    tolerance = 1e-9 * max(1., float(np.abs(values).max(initial=0.)))
    require(float(values.min(initial=0.)) >= -tolerance, "NUMERICALLY_INDEFINITE_RIDGE_GRAM")
    return np.maximum(values, 0.), vectors


def fit_alpha_grid(train_features, target_encoded, target_mask, *, variant, scaler):
    """Fit the prescribed nine alphas; caller selects ONE using source-val MAPE.

    Output coefficients [9,128,D] and intercepts [9,128] predict residual to
    the observed encoded anchor. No source-validation or inner data is accepted.
    """
    count = _validate_features(train_features)
    X = transform_features(train_features, scaler, variant)
    target = np.asarray(target_encoded)
    require(target.shape == (count, 5000) and np.issubdtype(target.dtype, np.floating),
            "ENCODED_TARGET_REQUIRES_B_5000")
    valid = _binary(target_mask, (count, 5000), "TRAIN_TARGET_MASK")
    require(bool(np.isfinite(target[valid]).all()), "NONFINITE_SUPPORTED_SOURCE_TARGET")
    cycles = query_cycles().numpy().copy()
    indices = cycles - 1
    support = valid[:, indices]
    selected = np.where(support, target[:, indices].astype(np.float64), 0.)
    anchor = train_features["anchor"]
    response = np.where(support, selected - anchor[:, None], 0.)
    dimensions = X.shape[1]
    coefficients = np.zeros((len(ALPHA_GRID), 128, dimensions), dtype=np.float64)
    intercepts = np.zeros((len(ALPHA_GRID), 128), dtype=np.float64)
    source_support = support.sum(axis=0, dtype=np.int64)
    groups = defaultdict(list)
    for query in range(128):
        groups[support[:, query].tobytes()].append(query)
    diagnostics = []
    for queries in groups.values():
        rows = support[:, queries[0]]
        number = int(rows.sum())
        item = dict(query_indices_in_grid=list(queries), source_batteries=number,
                    support_mask_sha256=hashlib.sha256(rows.tobytes()).hexdigest())
        if number == 0:
            diagnostics.append(dict(item, solver="NO_SOURCE_FIXED_RESIDUAL_ZERO", factorizations=0))
            continue
        xx = X[rows]
        yy = response[np.ix_(rows, queries)]
        x_mean, y_mean = xx.mean(axis=0), yy.mean(axis=0)
        centered_x, centered_y = xx - x_mean, yy - y_mean
        if number == 1:
            intercepts[:, queries] = y_mean
            diagnostics.append(dict(item, solver="ONE_SOURCE_INTERCEPT_ONLY", factorizations=0))
            continue
        if number <= dimensions:
            values, vectors = _positive_spectrum(centered_x @ centered_x.T)
            right = centered_x.T @ vectors
            projected = vectors.T @ centered_y
            solver = "CENTERED_DUAL_EIGH"
            for alpha_id, alpha in enumerate(ALPHA_GRID):
                beta = right @ (projected / (values[:, None] + alpha))
                coefficients[alpha_id, queries, :] = beta.T
                intercepts[alpha_id, queries] = y_mean - x_mean @ beta
        else:
            values, vectors = _positive_spectrum(centered_x.T @ centered_x)
            projected = vectors.T @ (centered_x.T @ centered_y)
            solver = "CENTERED_PRIMAL_EIGH"
            for alpha_id, alpha in enumerate(ALPHA_GRID):
                beta = vectors @ (projected / (values[:, None] + alpha))
                coefficients[alpha_id, queries, :] = beta.T
                intercepts[alpha_id, queries] = y_mean - x_mean @ beta
        diagnostics.append(dict(item, solver=solver, gram_dimension=len(values), factorizations=1,
                                alphas_reusing_factorization=len(ALPHA_GRID)))
    require(bool(np.isfinite(coefficients).all()) and bool(np.isfinite(intercepts).all()),
            "NONFINITE_RIDGE_ALPHA_GRID_FIT")
    result = dict(schema=FIT_SCHEMA, variant=variant, alpha_grid=np.asarray(ALPHA_GRID, dtype=np.float64),
        query_cycles=cycles, query_indices=indices, coefficients=coefficients, intercepts=intercepts,
        source_support=source_support, source_zero_query_count=int(np.sum(source_support == 0)),
        scaler=deserialize_scaler(serialize_scaler(scaler)), shared_scaler_sha256=scaler_hash(scaler),
        solver_groups=diagnostics, source_batteries=count, source_feature_dimension=dimensions,
        factorizations=sum(item["factorizations"] for item in diagnostics),
        alpha_selection="CALLER_SOURCE_VALIDATION_FULL_TRAJECTORY_EQUAL_DOMAIN_MAPE_ONLY")
    return result


def predict_queries(fit, features, alpha):
    require(isinstance(fit, dict) and fit.get("schema") == FIT_SCHEMA and
            fit.get("variant") in VARIANTS and
            np.array_equal(np.asarray(fit["alpha_grid"]), np.asarray(ALPHA_GRID)), "EXACT_RIDGE_FIT_REQUIRED")
    require(not isinstance(alpha, (bool, np.bool_)) and np.isscalar(alpha) and
            bool(np.isfinite(alpha)), "FINITE_GRID_ALPHA_REQUIRED")
    matches = [i for i, value in enumerate(ALPHA_GRID) if float(alpha) == value]
    require(len(matches) == 1, "ALPHA_NOT_IN_FIXED_GRID")
    require(scaler_hash(fit["scaler"]) == fit["shared_scaler_sha256"], "FITTED_SHARED_SCALER_CHANGED")
    X = transform_features(features, fit["scaler"], fit["variant"])
    position = matches[0]
    beta, intercept = np.asarray(fit["coefficients"]), np.asarray(fit["intercepts"])
    require(beta.shape == (len(ALPHA_GRID), 128, X.shape[1]) and
            intercept.shape == (len(ALPHA_GRID), 128) and
            np.array_equal(np.asarray(fit["query_cycles"]), query_cycles().numpy()) and
            np.array_equal(np.asarray(fit["query_indices"]), query_cycles().numpy() - 1),
            "FITTED_RIDGE_DIMENSIONS_OR_QUERY_GRID_CHANGED")
    residual = X @ beta[position].T + intercept[position]
    unsupported = np.asarray(fit["source_support"]) == 0
    require(np.asarray(fit["source_support"]).shape == (128,), "FITTED_SOURCE_SUPPORT_SHAPE_CHANGED")
    require(bool(np.all(beta[:, unsupported] == 0)) and bool(np.all(intercept[:, unsupported] == 0)),
            "NO_SOURCE_QUERY_MUST_HAVE_ZERO_RESIDUAL_PARAMETERS")
    result = residual + features["anchor"][:, None]
    require(result.shape == (len(X), 128) and result.dtype == np.float64 and bool(np.isfinite(result).all()),
            "NONFINITE_RIDGE_QUERY_PREDICTIONS")
    return result
