"""Registered SOH, observable-diagnostic and frozen-probe evaluation.

The functions below never tune model parameters or preprocessing on validation
or target labels. Ridge probes are source-train-only descriptive analyses.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import time

import numpy as np

from . import common as c


WINDOWS = {
    "full": (101, 5000), "near": (101, 200), "mid": (201, 500),
    "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000),
}
COMPARISONS = (("R", "O"), ("R", "F"), ("O_D", "O"),
               ("F_D", "F"), ("R_D", "R"), ("R_D", "O_D"),
               ("R_D", "F_D"), ("R_D", "O"))
DIAGNOSTIC_ANCHORS = np.arange(19, 90)
DIAGNOSTIC_LAGS = (5, 10)


def _mean(values):
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def native_soh(encoded):
    """Replay the certified evaluator's FP32 affine unit conversion."""
    return (np.float32(.8) + np.float32(.2) * np.asarray(encoded, dtype=np.float32)).astype(np.float64)


def dense_from_queries(queries):
    values = np.asarray(queries, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 128 or not np.isfinite(values).all():
        raise ValueError("FINITE_128_QUERY_PREDICTIONS_REQUIRED")
    return np.stack([np.interp(np.arange(1, 5001), c.QUERY, row) for row in values])


def score_soh(prediction, target_encoded, score_mask, domains, ids):
    """Keep every registered battery, including unsupported window rows."""
    prediction = np.asarray(prediction)
    target = np.asarray(target_encoded)
    mask = np.asarray(score_mask)
    domains, ids = np.asarray(domains).astype(str), np.asarray(ids).astype(str)
    if (prediction.shape != target.shape or prediction.shape != mask.shape
            or prediction.ndim != 2 or prediction.shape[1] != 5000
            or mask.dtype != np.bool_ or len(domains) != len(prediction)
            or len(ids) != len(prediction) or len(set(ids)) != len(ids)):
        raise ValueError("REGISTERED_SOH_SCORING_GEOMETRY_REQUIRED")
    if not np.isfinite(prediction).all() or not np.isfinite(target[mask]).all():
        raise ValueError("NONFINITE_SCORED_VALUES")
    native_prediction, native_target = native_soh(prediction), native_soh(target)
    legal = mask & (np.arange(5000)[None] >= 100) & (native_target > .01)
    rows = []
    for window, (first, last) in WINDOWS.items():
        selected = legal.copy()
        selected[:, :first - 1] = False
        selected[:, last:] = False
        for index, name in enumerate(ids):
            support = selected[index]
            row = dict(battery_id=name, domain=str(domains[index]), window=window,
                       points=int(support.sum()), MAPE=None, MAE=None, RMSE=None,
                       signed_bias=None, level_MSE=None, centered_MSE=None)
            if support.any():
                error = native_prediction[index, support] - native_target[index, support]
                bias = float(error.mean())
                row.update(MAPE=float(100 * np.mean(np.abs(error) / native_target[index, support])),
                           MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.square(error).mean())),
                           signed_bias=bias, level_MSE=bias * bias,
                           centered_MSE=float(np.square(error - bias).mean()))
            elif window == "full":
                raise ValueError("EVERY_FROZEN_CELL_NEEDS_FUTURE_SCORING_SUPPORT")
            rows.append(row)
    return aggregate_cells(rows), rows


def aggregate_cells(rows):
    result = {}
    for window in WINDOWS:
        selected = [row for row in rows if row["window"] == window]
        supported = [row for row in selected if row["points"] > 0]
        domains = {}
        for domain in sorted({row["domain"] for row in selected}):
            part = [row for row in supported if row["domain"] == domain]
            domains[domain] = dict(cells=len(part), points=sum(row["points"] for row in part),
                                  **{metric: _mean(row[metric] for row in part)
                                     for metric in ("MAPE", "MAE", "RMSE", "signed_bias")})
        points = sum(row["points"] for row in supported)
        result[window] = dict(
            registered_cells=len(selected), cells=len(supported), points=points,
            source_count=sum(value["cells"] > 0 for value in domains.values()), domains=domains,
            cell_equal={metric: _mean(row[metric] for row in supported)
                        for metric in ("MAPE", "MAE", "RMSE", "signed_bias")},
            domain_equal={metric: _mean(value[metric] for value in domains.values())
                          for metric in ("MAPE", "MAE", "RMSE", "signed_bias")},
            point_MAPE=(sum(row["MAPE"] * row["points"] for row in supported) / points
                        if points else None))
    return result


def anchor_change_decomposition(prediction, predicted_anchor, target_encoded,
                                true_anchor_encoded, score_mask, anchor_valid,
                                domains, ids):
    """Offline additive error identity on legal anchor-supported batteries."""
    prediction, target = native_soh(prediction), native_soh(target_encoded)
    predicted_anchor = native_soh(predicted_anchor).reshape(-1)
    true_anchor = native_soh(true_anchor_encoded).reshape(-1)
    valid_anchor = np.asarray(anchor_valid, dtype=bool).reshape(-1)
    if len(valid_anchor) != len(prediction):
        raise ValueError("MATCHED_LEGAL_ANCHOR_SUPPORT_REQUIRED")
    valid_anchor &= np.isfinite(true_anchor) & np.isfinite(predicted_anchor)
    mask = np.asarray(score_mask, dtype=bool) & (target > .01)
    rows = []
    for window, (first, last) in WINDOWS.items():
        for index in np.flatnonzero(valid_anchor):
            support = mask[index].copy()
            support[:first - 1] = False
            support[last:] = False
            if not support.any():
                continue
            anchor_error = float(predicted_anchor[index] - true_anchor[index])
            change_error = ((prediction[index, support] - predicted_anchor[index])
                            - (target[index, support] - true_anchor[index]))
            total = prediction[index, support] - target[index, support]
            cross = float(2 * anchor_error * change_error.mean())
            total_mse = float(np.square(total).mean())
            change_mse = float(np.square(change_error).mean())
            reconstruction = anchor_error ** 2 + change_mse + cross
            if not np.isclose(total_mse, reconstruction, atol=1e-12, rtol=1e-10):
                raise ValueError("ANCHOR_CHANGE_MSE_IDENTITY_FAILED")
            rows.append(dict(battery_id=str(ids[index]), domain=str(domains[index]),
                window=window, points=int(support.sum()), anchor_error=anchor_error,
                anchor_MAE=abs(anchor_error), anchor_MSE=anchor_error ** 2,
                change_MAE=float(np.abs(change_error).mean()), change_RMSE=float(np.sqrt(change_mse)),
                change_signed_bias=float(change_error.mean()), change_MSE=change_mse,
                MSE_cross_term=cross, trajectory_MSE=total_mse,
                MSE_identity_absolute_difference=abs(total_mse - reconstruction)))
    return rows


def _reduce_masked(values, valid, axis):
    counts = valid.sum(axis)
    reduced = np.where(valid, values, 0.).sum(axis) / np.maximum(counts, 1)
    return reduced, counts > 0


def hierarchical_diagnostic(error, mask):
    """Bin, phase, lag, anchor, then equal supported battery aggregation."""
    error = np.asarray(error, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if error.shape != mask.shape or error.ndim != 5 or error.shape[1:] != (71, 2, 2, 50):
        raise ValueError("CELL_ANCHOR_LAG_PHASE_BIN_GEOMETRY_REQUIRED")
    if not np.isfinite(error[mask]).all():
        raise ValueError("NONFINITE_SUPPORTED_DIAGNOSTIC_ERROR")
    absolute, square, valid = np.abs(error), np.square(error), mask
    for _ in range(4):
        absolute, next_valid = _reduce_masked(absolute, valid, -1)
        square, _ = _reduce_masked(square, valid, -1)
        valid = next_valid
    supported = np.flatnonzero(valid)
    return dict(cells=len(supported), pairs=int(mask.sum()),
        MAE=float(absolute[supported].mean()) if len(supported) else None,
        RMSE=float(np.sqrt(square[supported]).mean()) if len(supported) else None,
        sqrt_mean_cell_MSE=float(np.sqrt(square[supported].mean())) if len(supported) else None,
        per_cell_MAE=absolute, per_cell_RMSE=np.sqrt(square), per_cell_valid=valid,
        weighting="bin_phase_lag_anchor_then_cell_equal;RMSE_is_mean_cell_RMSE")


def local_ols_diagnostic(views):
    """Use actual preceding record indices, without filling missing records."""
    predictions, supports = [], []
    for view in views:
        values = np.asarray(view["bin_features"], dtype=np.float64)[..., 0]
        valid = np.asarray(view["bin_valid"], dtype=bool)
        output = np.zeros((71, 2, 2, 50), dtype=np.float64)
        mask = np.zeros(output.shape, dtype=bool)
        for anchor_index, record in enumerate(DIAGNOSTIC_ANCHORS):
            first = record - 9
            x = np.arange(first, record + 1, dtype=np.float64)[:, None, None]
            present = valid[first:record + 1]
            observed = np.where(present, values[first:record + 1], 0.)
            count = present.sum(0)
            sum_x = np.where(present, x, 0.).sum(0)
            sum_x2 = np.where(present, x * x, 0.).sum(0)
            sum_y = observed.sum(0)
            sum_xy = (observed * x).sum(0)
            denominator = count * sum_x2 - sum_x * sum_x
            good = (count >= 3) & (denominator > 0)
            slope = (count * sum_xy - sum_x * sum_y) / np.where(good, denominator, 1.)
            for lag_index, lag in enumerate(DIAGNOSTIC_LAGS):
                output[anchor_index, lag_index] = np.where(good, lag * slope, 0.)
                mask[anchor_index, lag_index] = good
        predictions.append(output)
        supports.append(mask)
    return np.stack(predictions), np.stack(supports)


def diagnostic_comparison(prediction_standardized, target_raw, target_mask,
                          sigma, *, ols_prediction_raw=None, ols_mask=None):
    prediction = np.asarray(prediction_standardized, dtype=np.float64)
    target = np.asarray(target_raw, dtype=np.float64)
    mask = np.asarray(target_mask, dtype=bool)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(2, 2, 50)
    if prediction.shape != target.shape or mask.shape != target.shape or np.any(sigma <= 0):
        raise ValueError("MATCHED_DIAGNOSTIC_PREDICTIONS_AND_SOURCE_SIGMA_REQUIRED")
    standardized_target = target / sigma[None, None]
    groups = {"all_valid": mask}
    if ols_prediction_raw is not None:
        if ols_mask is None or np.shape(ols_prediction_raw) != target.shape or np.shape(ols_mask) != target.shape:
            raise ValueError("OLS_COMMON_SUPPORT_REQUIRED")
        groups["OLS_common"] = mask & np.asarray(ols_mask, dtype=bool)
    else:
        groups["OLS_common"] = np.zeros(mask.shape, dtype=bool)
    results = {}
    for label, supported in groups.items():
        methods = {"learned": prediction, "zero": np.zeros_like(prediction)}
        if label == "OLS_common" and ols_prediction_raw is not None:
            methods["local_OLS"] = np.asarray(ols_prediction_raw, dtype=np.float64) / sigma[None, None]
        row = {}
        for method, estimate in methods.items():
            standardized = hierarchical_diagnostic(estimate - standardized_target, supported)
            raw = hierarchical_diagnostic((estimate - standardized_target) * sigma[None, None], supported)
            row[method] = dict(standardized=standardized, raw=raw)
        results[label] = row
    counts = mask.sum((0, 1))
    zeros = (mask & (target == 0)).sum((0, 1))
    channel_rows = []
    for lag_index, lag in enumerate(DIAGNOSTIC_LAGS):
        for phase in range(2):
            for bin_id in range(50):
                count = int(counts[lag_index, phase, bin_id])
                channel_rows.append(dict(lag=lag, phase=phase, bin_id=bin_id, pairs=count,
                    cells=int(mask[:, :, lag_index, phase, bin_id].any(1).sum()),
                    zero_target_fraction=(float(zeros[lag_index, phase, bin_id] / count)
                                          if count else None)))
    return dict(comparisons=results, channel_support=channel_rows,
                OLS_unavailable_is_NA=True, target_percentage_error_used=False)


def probe_representations(context):
    encoded = np.asarray(context["e"], dtype=np.float64)
    history = np.asarray(context["h"], dtype=np.float64)
    valid = np.asarray(context["record_valid"], dtype=bool)
    position = np.asarray(context["position"], dtype=np.float64)
    if encoded.shape[1:] != (100, 64) or history.shape != encoded.shape or valid.shape != encoded.shape[:2] or position.shape != (100, 64):
        raise ValueError("FROZEN_RECORD_LEVEL_CONTEXT_REQUIRED")
    cumulative = np.where(valid[..., None], encoded, 0.).cumsum(1)
    mean = cumulative / valid.cumsum(1).clip(min=1)[..., None]
    take = DIAGNOSTIC_ANCHORS
    return {"current": encoded[:, take] + position[take][None],
            "prefix_mean": mean[:, take] + position[take][None],
            "history": history[:, take]}, valid[:, take]


def fit_linear_probe(features, target_standardized, target_mask, record_valid):
    """Exactly sum(w*residual^2)+||beta||^2, sum(w)=1 per output."""
    features = np.asarray(features, dtype=np.float64)
    target = np.asarray(target_standardized, dtype=np.float64).reshape(len(features), 71, 200)
    support = np.asarray(target_mask, dtype=bool).reshape(target.shape)
    record_valid = np.asarray(record_valid, dtype=bool)
    if features.shape[1:] != (71, 64) or record_valid.shape != features.shape[:2]:
        raise ValueError("SOURCE_TRAIN_PROBE_GEOMETRY_REQUIRED")
    if not np.isfinite(features[record_valid]).all() or not np.isfinite(target[support]).all():
        raise ValueError("FINITE_SUPPORTED_SOURCE_PROBE_DATA_REQUIRED")
    feature_rows = features[record_valid]
    if not len(feature_rows):
        raise ValueError("NO_SOURCE_TRAIN_PROBE_FEATURE_SUPPORT")
    mean, std = feature_rows.mean(0), np.maximum(feature_rows.std(0, ddof=0), 1e-6)
    standardized = (features - mean) / std
    coefficients = np.zeros((64, 200), dtype=np.float64)
    intercept = np.zeros(200, dtype=np.float64)
    active = np.zeros(200, dtype=bool)
    pair_counts, cell_counts, weight_sums = [], [], []
    identity = np.eye(64, dtype=np.float64)
    for channel in range(200):
        mask = support[:, :, channel] & record_valid
        per_cell = mask.sum(1)
        cells = int((per_cell > 0).sum())
        pair_counts.append(int(mask.sum()))
        cell_counts.append(cells)
        if cells == 0:
            weight_sums.append(0.)
            continue
        weights = np.broadcast_to(1. / (cells * np.maximum(per_cell, 1))[:, None], mask.shape)[mask]
        x, y = standardized[mask], target[:, :, channel][mask]
        if not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0):
            raise ValueError("PROBE_WEIGHT_NORMALIZATION_FAILED")
        center_x, center_y = (x * weights[:, None]).sum(0), float((y * weights).sum())
        centered_x, centered_y = x - center_x, y - center_y
        beta = np.linalg.solve((centered_x.T * weights) @ centered_x + identity,
                               centered_x.T @ (weights * centered_y))
        coefficients[:, channel] = beta
        intercept[channel] = center_y - center_x @ beta
        active[channel] = True
        weight_sums.append(float(weights.sum()))
    return dict(feature_mean=mean, feature_std=std, coefficients=coefficients,
                intercept=intercept, active=active.reshape(2, 2, 50), alpha=1.,
                intercept_penalized=False, sample_weight_sums=np.asarray(weight_sums),
                fit_pair_counts=np.asarray(pair_counts), fit_cell_counts=np.asarray(cell_counts),
                fit_role="source_train", feature_scaler_ddof=0,
                objective="sum_normalized_cell_equal_weights_squared_residual_plus_alpha_beta_squared")


def predict_linear_probe(probe, features):
    value = ((np.asarray(features, dtype=np.float64) - probe["feature_mean"])
             / probe["feature_std"])
    return (value @ probe["coefficients"] + probe["intercept"]).reshape(len(value), 71, 2, 2, 50)


def summarize_units(unit_rows):
    """Average each fitted seed's battery risks, then domains and seeds."""
    result, domain_seed = {}, []
    for arm in c.ARMS:
        arm_result = {}
        for window in WINDOWS:
            selected = [row for row in unit_rows if row["arm"] == arm and row["window"] == window]
            seed_results = {}
            for seed in c.SEEDS:
                seeded = [row for row in selected if row["seed"] == seed]
                domains = {}
                for domain in c.FOLDS:
                    part = [row for row in seeded if row["domain"] == domain and row["points"] > 0]
                    block = dict(arm=arm, seed=seed, domain=domain, window=window,
                        cells=len(part), points=sum(row["points"] for row in part),
                        **{metric: _mean(row[metric] for row in part) for metric in ("MAPE", "MAE", "RMSE")})
                    domains[domain] = block
                    domain_seed.append(block)
                complete = all(block["MAPE"] is not None for block in domains.values())
                seed_results[str(seed)] = dict(
                    complete_domains=complete,
                    domain_equal={metric: (_mean(block[metric] for block in domains.values()) if complete else None)
                                  for metric in ("MAPE", "MAE", "RMSE")},
                    cell_equal={metric: _mean(row[metric] for row in seeded if row["points"] > 0)
                                for metric in ("MAPE", "MAE", "RMSE")})
            metrics = {}
            for metric in ("MAPE", "MAE", "RMSE"):
                values = [block["domain_equal"][metric] for block in seed_results.values()]
                complete = all(value is not None for value in values)
                metrics[metric] = dict(mean=float(np.mean(values)) if complete else None,
                                       seed_std=float(np.std(values, ddof=1)) if complete else None,
                                       interpretation="fitted_seed_spread_not_confidence_interval")
            arm_result[window] = dict(domain_equal_metrics=metrics, seeds=seed_results,
                cell_equal_metrics={metric: _mean(block["cell_equal"][metric] for block in seed_results.values())
                                    for metric in ("MAPE", "MAE", "RMSE")})
        result[arm] = arm_result
    comparisons = []
    for candidate, control in COMPARISONS:
        for window in WINDOWS:
            candidate_risk = result[candidate][window]["domain_equal_metrics"]["MAPE"]["mean"]
            control_risk = result[control][window]["domain_equal_metrics"]["MAPE"]["mean"]
            comparisons.append(dict(candidate=candidate, control=control, window=window,
                candidate_MAPE=candidate_risk, control_MAPE=control_risk,
                MAPE_improvement_percentage_points=(control_risk - candidate_risk
                    if candidate_risk is not None and control_risk is not None else None),
                relative_MAPE_improvement=((control_risk - candidate_risk) / control_risk
                    if candidate_risk is not None and control_risk is not None and control_risk > 0 else None)))
    return dict(arms=result, domain_seed_rows=domain_seed, comparisons=comparisons,
                primary_aggregation="battery_risk_then_domain_then_fitted_seed_then_four_domains_equal",
                prediction_ensembling=False, confidence_intervals_computed=False)


def paired_comparisons(unit_rows):
    """Retain per-cell counterexamples and enforce identical scoring support."""
    index = {(row["arm"], row["seed"], row["domain"], row["battery_id"], row["window"]): row
             for row in unit_rows}
    if len(index) != len(unit_rows):
        raise ValueError("DUPLICATE_CELL_METRIC_IDENTITY")
    results = []
    for candidate, control in COMPARISONS:
        candidate_rows = [row for row in unit_rows if row["arm"] == candidate]
        control_rows = [row for row in unit_rows if row["arm"] == control]
        candidate_keys = {(row["seed"], row["domain"], row["battery_id"], row["window"]) for row in candidate_rows}
        control_keys = {(row["seed"], row["domain"], row["battery_id"], row["window"]) for row in control_rows}
        if candidate_keys != control_keys:
            raise ValueError("PAIRED_COMPARISON_COHORT_MISMATCH")
        for key in sorted(candidate_keys):
            value, baseline = index[(candidate, *key)], index[(control, *key)]
            if value["points"] != baseline["points"]:
                raise ValueError("PAIRED_COMPARISON_SUPPORT_MISMATCH")
            results.append(dict(candidate=candidate, control=control, seed=key[0], domain=key[1],
                battery_id=key[2], window=key[3], points=value["points"],
                **{metric + "_improvement": (baseline[metric] - value[metric]
                   if value[metric] is not None and baseline[metric] is not None else None)
                   for metric in ("MAPE", "MAE", "RMSE")}))
    return results


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def assert_source_sealed():
    return c.verify_source_seal()


def predict_context(network, pack, *, device="cuda", microbatch=8):
    """One deterministic pass with removable diagnostic and probe outputs."""
    import torch
    from .io import inputs

    network.eval()
    began = time.perf_counter()
    collected = {key: [] for key in ("queries", "anchor", "e", "h", "record_valid")}
    diagnostic, position = [], None
    with torch.no_grad():
        for first in range(0, len(pack["raw"]), microbatch):
            output = network(**inputs(pack, slice(first, first + microbatch), device), return_context=True)
            context = output["context"]
            for key in ("queries", "anchor"):
                collected[key].append(output[key].detach().float().cpu().numpy())
            for key in ("e", "h", "record_valid"):
                collected[key].append(context[key].detach().cpu().numpy())
            current_position = context["position"].detach().float().cpu().numpy()
            if position is not None:
                np.testing.assert_array_equal(position, current_position)
            position = current_position
            if "diagnostic" in output:
                diagnostic.append(output["diagnostic"][:, DIAGNOSTIC_ANCHORS].detach().float().cpu().numpy())
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    result = {key: np.concatenate(values) for key, values in collected.items()}
    result["position"] = position
    result["prediction"] = dense_from_queries(result["queries"])
    if diagnostic:
        result["diagnostic"] = np.concatenate(diagnostic).reshape(-1, 71, 2, 2, 50)
    result["cost"] = dict(cells=len(pack["raw"]), wall_seconds=time.perf_counter() - began,
                          microbatch=microbatch, model_updates=0, mode="deterministic_eval")
    return result


def _public_root():
    return getattr(c, "PUBLIC", c.ROOT / "results/sr111_physical_view_v1")


def _save_arrays(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{key: value for key, value in arrays.items()
                                      if isinstance(value, np.ndarray)})
    temporary.replace(path)


def _without_cell_arrays(value):
    if isinstance(value, dict):
        return {key: _without_cell_arrays(item) for key, item in value.items()
                if not key.startswith("per_cell_")}
    if isinstance(value, list):
        return [_without_cell_arrays(item) for item in value]
    return value


def _observable_diagnostics(pack, registered):
    from . import io, views
    observed, raw_targets, masks = [], [], []
    for name in pack["ids"].astype(str):
        view, _ = io.load_observable(name, registered, construct=False)
        raw, mask = views.diagnostic_targets(view)
        observed.append(view)
        raw_targets.append(raw)
        masks.append(mask)
    mask = np.stack(masks) & pack["diagnostic_active_mask"][None, None]
    np.testing.assert_array_equal(mask, pack["diagnostic_mask"])
    raw = np.stack(raw_targets)
    standardized = np.where(mask, raw / pack["diagnostic_sigma"][None, None], 0.)
    np.testing.assert_allclose(standardized.astype(np.float32), pack["diagnostic_target"],
                               atol=0, rtol=0)
    ols, ols_support = local_ols_diagnostic(observed)
    return dict(raw=raw, mask=mask, ols=ols, ols_support=ols_support)


def _score_context(unit, role, output, pack, private):
    scores, rows = score_soh(output["prediction"], pack["target_encoded"],
                             pack["score_mask"], pack["domains"], pack["ids"])
    from scripts.signal_only_4lodo_epo import metrics as original_metrics
    replay, original_rows = original_metrics.score(
        output["prediction"], pack["target_encoded"], pack["score_mask"],
        pack["domains"], pack["ids"])
    maximum_difference = 0.
    for window in WINDOWS:
        for metric in ("MAPE", "MAE", "RMSE"):
            expected, actual = replay[window][metric], scores[window]["domain_equal"][metric]
            if expected is None or actual is None:
                if expected is not None or actual is not None:
                    raise ValueError("INDEPENDENT_SCORING_MISSING_SUPPORT_MISMATCH")
                continue
            difference = abs(expected - actual)
            maximum_difference = max(maximum_difference, difference)
            if not np.isclose(expected, actual, atol=1e-12, rtol=1e-10):
                raise ValueError("INDEPENDENT_NATIVE_SCORING_MISMATCH")
    original_support = {(row["battery_id"], row["window"]): row["points"] for row in original_rows}
    own_support = {(row["battery_id"], row["window"]): row["points"] for row in rows if row["points"]}
    if original_support != own_support:
        raise ValueError("INDEPENDENT_SCORING_CELL_OR_POINT_SUPPORT_MISMATCH")
    for row in rows:
        row.update(arm=unit["arm"], seed=unit["seed"], fold=unit["fold"], role=role)
    by_id = {str(name): index for index, name in enumerate(pack["ids"])}
    for row in rows:
        index = by_id[row["battery_id"]]
        row["physical_support_any"] = bool(pack["physical_mask"][index].any())
        row["later_supported_records"] = int(pack["physical_mask"][index, 20:].any((1, 2)).sum())
    write_csv(private / (role + "_cells.csv"), rows)
    decomposition = anchor_change_decomposition(
        output["prediction"], output["anchor"], pack["target_encoded"],
        pack["anchor_label_encoded"], pack["score_mask"],
        np.asarray(pack["anchor_capacity_state"]) == 1, pack["domains"], pack["ids"])
    write_csv(private / (role + "_anchor_change.csv"), decomposition)
    fields = {key: value for key, value in output.items() if isinstance(value, np.ndarray)}
    for key in ("ids", "domains", "target_encoded", "score_mask", "loss_mask",
                "anchor_label_encoded", "anchor_capacity_state", "query_records",
                "diagnostic_target", "diagnostic_mask", "diagnostic_sigma",
                "diagnostic_active_mask"):
        if key in pack:
            fields[key] = pack[key]
    path = private / (role + ".npz")
    _save_arrays(path, fields)
    return dict(metrics=scores, archive_sha256=c.sha(path),
                cell_metrics_sha256=c.sha(private / (role + "_cells.csv")),
                anchor_change_sha256=c.sha(private / (role + "_anchor_change.csv")),
                legal_anchor_cells=int((pack["anchor_capacity_state"] == 1).sum()),
                independent_array_recalculation=dict(status="PASS",
                    original_evaluator="signal_only_4lodo_epo.metrics.score",
                    same_cell_window_support=True, maximum_metric_absolute_difference=maximum_difference),
                inference_cost=output["cost"])


def _replay_selected_source(unit, output, fit):
    path = c.PRIVATE / "fits" / unit["name"] / "source_validation.npz"
    if c.sha(path) != fit["source_prediction_sha256"]:
        raise RuntimeError("SELECTED_SOURCE_PREDICTIONS_IDENTITY_CHANGED")
    differences = {}
    with np.load(path, allow_pickle=False) as archive:
        for field, saved in (("queries", "queries"), ("anchor", "learned_anchor"),
                             ("prediction", "prediction")):
            if saved not in archive and field == "anchor":
                saved = "anchor"
            np.testing.assert_allclose(output[field], archive[saved], atol=2e-6, rtol=1e-5)
            differences[field] = float(np.max(np.abs(output[field] - archive[saved])))
    return differences


def _fixed_kernel_examples(network, pack, directory, role, device):
    import torch
    from .io import inputs
    selected = []
    names = pack["ids"].astype(str)
    for domain in sorted(set(pack["domains"].astype(str))):
        members = np.flatnonzero(pack["domains"].astype(str) == domain)
        selected.extend(sorted(members, key=lambda index: hashlib.sha256(
            names[index].encode()).hexdigest())[:3])
    if not selected:
        return dict(cells=0, status="NO_REGISTERED_EXAMPLES")
    network.capture_selection = True
    try:
        with torch.no_grad():
            network(**inputs(pack, np.asarray(selected), device))
        fields = {key: value.detach().cpu().numpy()
                  for key, value in network.selection_details.items()}
    finally:
        network.capture_selection = False
    fields.update(ids=names[selected], domains=pack["domains"][selected],
                  records=np.asarray([1, 5, 10, 20, 40, 60, 80, 100]))
    path = directory / (role + "_fixed_kernel_examples.npz")
    _save_arrays(path, fields)
    return dict(cells=len(selected), archive_sha256=c.sha(path),
                selection="first_three_per_domain_by_SHA256_battery_ID;no_error_based_selection",
                unsupported_phases_preserved=True)


def evaluate_unit(unit, *, device="cuda", microbatch=8):
    """Restore one sealed source selection and perform all registered analyses."""
    import gc
    import torch
    from . import io
    from .train import initialized_model

    if unit not in c.units():
        raise ValueError("EXACT_REGISTERED_EVALUATION_UNIT_REQUIRED")
    lock = c.verify_lock()
    seal = assert_source_sealed()
    public = _public_root() / "evaluation_receipts" / (unit["name"] + ".json")
    private = c.PRIVATE / "evaluations" / unit["name"]
    private.mkdir(parents=True, exist_ok=True)
    if public.is_file():
        old = c.read(public)
        if (old["status"] != "COMPLETE" or old["unit"] != unit
                or old["lock_sha256"] != c.sha(c.REPORT / "EXPERIMENT_LOCK.json")):
            raise RuntimeError("EVALUATION_RECEIPT_IDENTITY_MISMATCH")
        for role in ("source", "target"):
            if c.sha(private / (role + ".npz")) != old["roles"][role]["archive_sha256"]:
                raise RuntimeError("EVALUATION_ARCHIVE_CHANGED")
        return old
    began = time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fit = c.read(_public_root() / "fits" / (unit["name"] + ".json"))
    selected = c.PRIVATE / "fits" / unit["name"] / "selected.pt"
    if fit["status"] != "COMPLETE" or c.sha(selected) != fit["selected_checkpoint_sha256"]:
        raise RuntimeError("CERTIFIED_SELECTED_CHECKPOINT_REQUIRED")
    checkpoint = torch.load(selected, map_location="cpu", weights_only=False)
    if checkpoint["unit"] != unit or checkpoint["state"]["update"] != fit["selected_update"]:
        raise RuntimeError("SELECTED_CHECKPOINT_UNIT_OR_UPDATE_MISMATCH")
    network, metadata = initialized_model(unit, lock)
    network.load_state_dict(checkpoint["model"], strict=True)
    network = network.to(device).eval()
    registered = c.bindings()
    packs = {"source": io.load_data(unit["fold"], "val"),
             "target": io.load_data(unit["fold"], "test")}
    contexts, role_results, diagnostic_data = {}, {}, {}
    source_replay = None
    for role, pack in packs.items():
        output = predict_context(network, pack, device=device, microbatch=microbatch)
        contexts[role] = output
        if role == "source":
            source_replay = _replay_selected_source(unit, output, fit)
        role_results[role] = _score_context(unit, role, output, pack, private)
        role_results[role]["fixed_kernel_examples"] = _fixed_kernel_examples(
            network, pack, private, role, device)
        if unit["arm"].endswith("_D"):
            data = _observable_diagnostics(pack, registered)
            diagnostic_data[role] = data
            diagnostic = diagnostic_comparison(output["diagnostic"], data["raw"], data["mask"],
                pack["diagnostic_sigma"], ols_prediction_raw=data["ols"], ols_mask=data["ols_support"])
            c.write(private / (role + "_diagnostic.json"), diagnostic)
            role_results[role]["diagnostic"] = _without_cell_arrays(diagnostic)
    interventions, probes = {}, {}
    if unit["arm"] == "R_D":
        for intervention in ("all_physical_zero", "numeric_zero_keep_mask"):
            interventions[intervention] = {}
            for role, pack in packs.items():
                altered = dict(pack)
                altered["physical_features"] = np.zeros_like(pack["physical_features"])
                if intervention == "all_physical_zero":
                    altered["physical_mask"] = np.zeros_like(pack["physical_mask"])
                output = predict_context(network, altered, device=device, microbatch=microbatch)
                summary = _score_context(unit, role + "_" + intervention, output, pack, private)
                data = diagnostic_data[role]
                summary["diagnostic"] = _without_cell_arrays(diagnostic_comparison(
                    output["diagnostic"], data["raw"], data["mask"], pack["diagnostic_sigma"],
                    ols_prediction_raw=data["ols"], ols_mask=data["ols_support"]))
                prediction_change = np.abs(native_soh(output["prediction"])
                                           - native_soh(contexts[role]["prediction"]))
                legal = (pack["score_mask"] & (np.arange(5000)[None] >= 100)
                         & (native_soh(pack["target_encoded"]) > .01))
                summary["mean_absolute_native_prediction_change"] = _mean(
                    prediction_change[index, support].mean()
                    for index, support in enumerate(legal) if support.any())
                summary["prediction_change_support"] = dict(
                    cells=int(legal.any(1).sum()), points=int(legal.sum()),
                    aggregation="native_absolute_change_on_original_legal_support_then_equal_cell_mean")
                interventions[intervention][role] = summary
        train = io.load_data(unit["fold"], "train")
        train_context = predict_context(network, train, device=device, microbatch=microbatch)
        source_features, train_record_valid = probe_representations(train_context)
        train_data = _observable_diagnostics(train, registered)
        standardized_target = train_data["raw"] / train["diagnostic_sigma"][None, None]
        for representation in ("current", "prefix_mean", "history"):
            probe_began = time.perf_counter()
            fitted = fit_linear_probe(source_features[representation], standardized_target,
                                      train_data["mask"], train_record_valid)
            path = private / ("probe_" + representation + ".npz")
            _save_arrays(path, fitted)
            outcomes = {}
            for role, pack in packs.items():
                features, _ = probe_representations(contexts[role])
                estimates = predict_linear_probe(fitted, features[representation])
                data = diagnostic_data[role]
                diagnostic = diagnostic_comparison(estimates, data["raw"], data["mask"],
                    pack["diagnostic_sigma"], ols_prediction_raw=data["ols"], ols_mask=data["ols_support"])
                outcomes[role] = _without_cell_arrays(diagnostic)
                _save_arrays(private / (role + "_probe_" + representation + ".npz"),
                             dict(prediction=estimates, target=data["raw"], mask=data["mask"]))
            probes[representation] = dict(status="COMPLETE", fit_role="source_train",
                alpha=1., sample_weights_sum_to_one_per_output=True,
                intercept_penalized=False, train_target_pairs=int(train_data["mask"].sum()),
                train_feature_records=int(train_record_valid.sum()),
                fitted_outputs=int(fitted["active"].sum()), parameter_archive_sha256=c.sha(path),
                wall_seconds=time.perf_counter() - probe_began, evaluations=outcomes,
                additional_deep_model_trainings=0)
        del train, train_context, source_features, train_data
    result = dict(status="COMPLETE", unit=unit, build=metadata,
        lock_sha256=c.sha(c.REPORT / "EXPERIMENT_LOCK.json"),
        source_seal_sha256=c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
        sealed_source_trainings=len(seal["fit_receipt_sha256"]),
        selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
        selected_update=fit["selected_update"], source_selected_prediction_replay=source_replay,
        roles=role_results, interventions=interventions, linear_probes=probes,
        additional_deep_model_updates=0, additional_probe_fits=len(probes),
        target_used_for_selection=False, target_labels_used_for_probe_fit=False,
        wall_seconds=time.perf_counter() - began)
    c.write(public, result)
    del network, packs, contexts, diagnostic_data
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def same_battery_near_far(unit_rows):
    """Use exactly the same batteries for the compared near/far risks."""
    indexed = {(row["arm"], row["seed"], row["domain"], row["battery_id"], row["window"]): row
               for row in unit_rows}
    rows = []
    for seed in c.SEEDS:
        for domain in c.FOLDS:
            names = sorted({row["battery_id"] for row in unit_rows
                            if row["seed"] == seed and row["domain"] == domain})
            for name in names:
                keys = [(arm, seed, domain, name, window)
                        for arm in ("O", "R_D") for window in ("near", "far1000")]
                if not all(key in indexed and indexed[key]["points"] > 0 for key in keys):
                    continue
                values = {key[0] + "_" + key[-1]: indexed[key] for key in keys}
                if any(values["O_" + window]["points"] != values["R_D_" + window]["points"]
                       for window in ("near", "far1000")):
                    raise RuntimeError("PAIRED_NEAR_FAR_SUPPORT_CHANGED")
                near = values["O_near"]["MAE"] - values["R_D_near"]["MAE"]
                far = values["O_far1000"]["MAE"] - values["R_D_far1000"]["MAE"]
                rows.append(dict(seed=seed, domain=domain, battery_id=name,
                    near_MAE_improvement=near, far_MAE_improvement=far,
                    near_points=values["O_near"]["points"], far_points=values["O_far1000"]["points"],
                    both_improved=near > 0 and far > 0, conflicting_directions=near * far < 0))
    aggregate = []
    for seed in c.SEEDS:
        for domain in c.FOLDS:
            part = [row for row in rows if row["seed"] == seed and row["domain"] == domain]
            aggregate.append(dict(seed=seed, domain=domain, cells=len(part),
                near_MAE_improvement=_mean(row["near_MAE_improvement"] for row in part),
                far_MAE_improvement=_mean(row["far_MAE_improvement"] for row in part),
                both_improved_fraction=_mean(row["both_improved"] for row in part),
                conflicting_directions_fraction=_mean(row["conflicting_directions"] for row in part)))
    return aggregate, rows


def research_gate(summary, domain_seed_rows, receipts):
    comparisons = {row["control"]: row for row in summary["comparisons"]
                   if row["candidate"] == "R_D" and row["window"] == "full"}
    checks = {}
    for control, threshold in (("O", .02), ("O_D", .01), ("F_D", .01), ("R", .01)):
        gain = comparisons[control]["relative_MAPE_improvement"]
        checks["relative_improvement_vs_" + control] = dict(value=gain, minimum=threshold,
            passed=gain is not None and gain >= threshold)
    full = [row for row in domain_seed_rows if row["window"] == "full"]
    domain_results = []
    for domain in c.FOLDS:
        baseline = _mean(row["MAPE"] for row in full if row["domain"] == domain and row["arm"] == "O")
        candidate = _mean(row["MAPE"] for row in full if row["domain"] == domain and row["arm"] == "R_D")
        limit = max(.25, baseline * .05) if baseline is not None else None
        domain_results.append(dict(domain=domain, O_MAPE=baseline, R_D_MAPE=candidate,
            improved=(candidate < baseline) if candidate is not None and baseline is not None else None,
            maximum_allowed_regression_percentage_points=limit,
            regression_within_bound=(candidate - baseline <= limit)
                if candidate is not None and baseline is not None else None))
    seeds = []
    for seed in c.SEEDS:
        baseline = summary["arms"]["O"]["full"]["seeds"][str(seed)]["domain_equal"]["MAPE"]
        candidate = summary["arms"]["R_D"]["full"]["seeds"][str(seed)]["domain_equal"]["MAPE"]
        seeds.append(dict(seed=seed, O_MAPE=baseline, R_D_MAPE=candidate,
                          improved=candidate is not None and baseline is not None and candidate < baseline))
    checks["domain_and_seed_consistency"] = dict(domains=domain_results, seeds=seeds,
        minimum_improved_domains=3,
        passed=sum(row["improved"] is True for row in domain_results) >= 3
               and all(row["improved"] for row in seeds))
    checks["domain_regression_bound"] = dict(passed=all(
        row["regression_within_bound"] is True for row in domain_results))
    fold_values = []
    for fold in c.FOLDS:
        seeded = []
        for receipt in receipts:
            unit = receipt["unit"]
            if unit["arm"] != "R_D" or unit["fold"] != fold:
                continue
            common = receipt["roles"]["source"]["diagnostic"]["comparisons"]["OLS_common"]
            seeded.append({key: common.get(key, {}).get("standardized", {}).get("MAE")
                           for key in ("learned", "zero", "local_OLS")})
        complete = len(seeded) == 3 and all(value is not None for row in seeded for value in row.values())
        fold_values.append(dict(fold=fold, complete=complete,
            **{key: _mean(row[key] for row in seeded) if complete else None
               for key in ("learned", "zero", "local_OLS")}))
    complete = all(row["complete"] for row in fold_values)
    average = {key: _mean(row[key] for row in fold_values) if complete else None
               for key in ("learned", "zero", "local_OLS")}
    gains = {key: ((average[key] - average["learned"]) / average[key]
                   if complete and average[key] > 0 else None) for key in ("zero", "local_OLS")}
    checks["source_common_diagnostic_gain"] = dict(
        fold_results=fold_values, fold_equal_standardized_MAE=average,
        relative_improvements=gains, minimum=.05, overlapping_source_contexts=True,
        passed=all(value is not None and value >= .05 for value in gains.values()))
    passed = all(row["passed"] for row in checks.values())
    return dict(status="MEETS_REGISTERED_NEXT_STAGE_CONDITIONS" if passed else "DO_NOT_EXPAND_REGISTERED_MAIN_CANDIDATE",
                passed=passed, checks=checks, new_training_authorized_by_this_result=False,
                thresholds_are_engineering_conditions_not_significance_tests=True)


def _read_cell_csv(path):
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for key in ("seed", "points", "later_supported_records"):
                row[key] = int(row[key])
            for key in ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE"):
                row[key] = float(row[key]) if row[key] else None
            row["physical_support_any"] = row["physical_support_any"] == "True"
            rows.append(row)
    return rows


def finalize():
    """Require every registered unit before publishing the complete main table."""
    c.verify_lock()
    assert_source_sealed()
    receipts, cell_rows = [], []
    for unit in c.units():
        path = _public_root() / "evaluation_receipts" / (unit["name"] + ".json")
        if not path.is_file():
            raise RuntimeError("ALL_72_MAIN_EVALUATIONS_REQUIRED_FOR_FINALIZATION")
        receipt = c.read(path)
        if receipt["status"] != "COMPLETE" or receipt["unit"] != unit:
            raise RuntimeError("FINAL_EVALUATION_RECEIPT_IDENTITY_MISMATCH")
        private = c.PRIVATE / "evaluations" / unit["name"]
        if c.sha(private / "target_cells.csv") != receipt["roles"]["target"]["cell_metrics_sha256"]:
            raise RuntimeError("FINAL_CELL_METRIC_IDENTITY_MISMATCH")
        cell_rows.extend(_read_cell_csv(private / "target_cells.csv"))
        receipts.append(receipt)
    paired = paired_comparisons(cell_rows)
    macro = summarize_units(cell_rows)
    summary = dict(arms=macro["arms"], comparisons=macro["comparisons"],
                   registered_main_units=72, fitted_seeds=list(c.SEEDS),
                   target_domains=list(c.FOLDS), independent_blind_test=False,
                   seed_predictions_ensembled=False, confidence_intervals_computed=False)
    gate = research_gate(summary, macro["domain_seed_rows"], receipts)
    near_far, near_far_cells = same_battery_near_far(cell_rows)
    interaction = {}
    for window in WINDOWS:
        values = {arm: summary["arms"][arm][window]["domain_equal_metrics"]["MAPE"]["mean"]
                  for arm in ("R", "R_D", "F", "F_D")}
        interaction[window] = ((values["R"] - values["R_D"]) - (values["F"] - values["F_D"])
                               if all(value is not None for value in values.values()) else None)
    summary["diagnostic_by_routing_interaction_percentage_points"] = interaction
    summary["research_decision"] = gate
    summary["probe_fits_completed"] = sum(receipt["additional_probe_fits"] for receipt in receipts)
    if summary["probe_fits_completed"] != 36:
        raise RuntimeError("EXACT_36_REGISTERED_FROZEN_PROBE_ANALYSES_REQUIRED")
    summary["evaluation_wall_seconds"] = sum(receipt["wall_seconds"] for receipt in receipts)
    summary["same_battery_near_far"] = near_far
    c.write(c.REPORT / "UNIFIED_RESEARCH_RESULTS.json", summary)
    c.write(c.REPORT / "REGISTERED_NEXT_STAGE_DECISION.json", gate)
    write_csv(_public_root() / "DOMAIN_SEED_WINDOW_METRICS.csv", macro["domain_seed_rows"])
    write_csv(_public_root() / "PREDEFINED_COMPARISONS.csv", macro["comparisons"])
    write_csv(_public_root() / "SAME_BATTERY_NEAR_FAR.csv", near_far)
    write_csv(c.PRIVATE / "ALL_TARGET_CELL_METRICS.csv", cell_rows)
    write_csv(c.PRIVATE / "ALL_TARGET_PAIRED_COMPARISONS.csv", paired)
    write_csv(c.PRIVATE / "ALL_SAME_BATTERY_NEAR_FAR.csv", near_far_cells)
    return summary


def self_check():
    """Small checks for this experiment's exact aggregation and ridge risks."""
    shape = (2, 71, 2, 2, 50)
    error, mask = np.zeros(shape), np.zeros(shape, dtype=bool)
    error[0, 0, 0, 0, :2], mask[0, 0, 0, 0, :2] = 1., True
    error[1], mask[1] = 3., True
    reduced = hierarchical_diagnostic(error, mask)
    np.testing.assert_allclose(reduced["MAE"], 2., atol=0, rtol=0)
    assert hierarchical_diagnostic(error, np.zeros(shape, dtype=bool))["MAE"] is None
    rng = np.random.default_rng(17)
    x = rng.normal(size=(3, 71, 64))
    y = np.zeros((3, 71, 2, 2, 50))
    valid = np.zeros(y.shape, dtype=bool)
    for index, count in enumerate((5, 3, 1)):
        valid[index, :count, 0, 0, 0] = True
    y[:, :5, 0, 0, 0] = x[:, :5, 0] + 2
    fitted = fit_linear_probe(x, y, valid, np.ones((3, 71), dtype=bool))
    assert np.count_nonzero(fitted["active"]) == 1
    np.testing.assert_allclose(fitted["sample_weight_sums"][0], 1., atol=1e-12)
    prediction = predict_linear_probe(fitted, x)
    assert prediction.shape == y.shape and np.isfinite(prediction).all()
    supported = valid.reshape(3, 71, 200)[:, :, 0]
    normalized_x = ((x - fitted["feature_mean"]) / fitted["feature_std"])[supported]
    normalized_y = y.reshape(3, 71, 200)[:, :, 0][supported]
    residual = normalized_x @ fitted["coefficients"][:, 0] + fitted["intercept"][0] - normalized_y
    counts = supported.sum(1)
    weights = np.broadcast_to(1. / (3 * counts)[:, None], supported.shape)[supported]
    np.testing.assert_allclose(np.dot(weights, residual), 0., atol=1e-12)
    np.testing.assert_allclose(normalized_x.T @ (weights * residual)
                               + fitted["coefficients"][:, 0], 0., atol=1e-12)
    zero_score, rows = score_soh(np.zeros((2, 5000)), np.zeros((2, 5000)),
        np.ones((2, 5000), dtype=bool), np.asarray(["HUST", "MATR"]), np.asarray(["a", "b"]))
    assert zero_score["full"]["domain_equal"]["MAPE"] == 0
    assert len(rows) == 12
    observations = np.zeros((100, 2, 50, 2), dtype=np.float64)
    observations[:, 0, 0, 0] = np.arange(100) * .002
    observed = np.zeros((100, 2, 50), dtype=bool)
    observed[[10, 13, 19], 0, 0] = True
    ols, ols_mask = local_ols_diagnostic([dict(bin_features=observations, bin_valid=observed)])
    assert ols_mask[0, 0, :, 0, 0].all()
    np.testing.assert_allclose(ols[0, 0, :, 0, 0], [.01, .02], atol=1e-12)
    decomposition = anchor_change_decomposition(
        np.ones((1, 5000)), np.asarray([.5]), np.zeros((1, 5000)),
        np.zeros(1), np.ones((1, 5000), dtype=bool), np.ones(1, dtype=bool),
        np.asarray(["HUST"]), np.asarray(["synthetic"]))
    assert all(row["MSE_identity_absolute_difference"] < 1e-12 for row in decomposition)
    synthetic_rows = []
    for arm in c.ARMS:
        for seed in c.SEEDS:
            for domain in c.FOLDS:
                for window in WINDOWS:
                    value = 9. if arm == "R_D" else 10.
                    synthetic_rows.append(dict(arm=arm, seed=seed, domain=domain,
                        battery_id=domain + "_synthetic", window=window, points=1,
                        MAPE=value, MAE=value / 100, RMSE=value / 100))
    summaries = summarize_units(synthetic_rows)
    np.testing.assert_allclose(summaries["arms"]["R_D"]["full"]["domain_equal_metrics"]["MAPE"]["mean"], 9.)
    assert len(summaries["domain_seed_rows"]) == 6 * 3 * 4 * 6
    assert len(paired_comparisons(synthetic_rows)) == len(COMPARISONS) * 3 * 4 * 6
    return dict(status="PASS", checks=["hierarchical_cell_equal_not_point_weighted",
        "missing_diagnostic_is_NA", "normalized_weight_ridge_with_intercept",
        "registered_native_units_and_six_windows", "OLS_uses_actual_record_indices",
        "anchor_change_cross_term_identity", "paired_domain_seed_aggregation"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("self-check", "check-source-seal", "unit", "finalize"))
    parser.add_argument("--unit")
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    if options.action == "self-check":
        print(self_check())
    elif options.action == "check-source-seal":
        print(assert_source_sealed()["status"])
    elif options.action == "finalize":
        print(finalize()["research_decision"]["status"])
    else:
        matches = [unit for unit in c.units() if unit["name"] == options.unit]
        if len(matches) != 1:
            raise ValueError("EXACT_REGISTERED_UNIT_NAME_REQUIRED")
        print(evaluate_unit(matches[0], device=options.device)["status"])
