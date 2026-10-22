"""Independent NumPy metrics for one frozen N36 task, without model or file I/O.

Inputs/outputs use encoded SOH unless a field explicitly names real SOH. Errors
are real SOH fractions; MAPE/gains are percent/percentage points. Rows contain
private identities. Aggregates and paired summaries contain domain names only.
This module neither decodes labels independently nor verifies saved artifacts.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

CONTEXT = 100
HORIZON = 5000
TAUS = (50, 100, 200, 400)


class MetricsContractError(ValueError):
    pass


def _names(values: Sequence[Any], n: int, kind: str) -> list[str]:
    if np.asarray(values).shape != (n,):
        raise MetricsContractError(f"INVALID_{kind}_SHAPE")
    names = [str(value) for value in values]
    if any(not name for name in names):
        raise MetricsContractError(f"EMPTY_{kind}")
    return names


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def compute_rows(prediction, target, mask, ids, domains) -> list[dict[str, Any]]:
    """Score each battery; do not mutate inputs or evaluate prefix positions.

    A nonfinite target under a post-prefix declared mask is an error, because
    its real-SOH eligibility cannot be determined. Predictions need be finite
    only on the final score support (mask and real target > .01). Masked NaNs,
    prefix NaNs, and predictions at finite excluded targets are ignored.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    raw_mask = np.asarray(mask)
    if (prediction.ndim != 2 or prediction.shape[1] != HORIZON
            or prediction.shape[0] == 0 or target.shape != prediction.shape
            or raw_mask.shape != prediction.shape):
        raise MetricsContractError("EXPECTED_NONEMPTY_N_BY_5000_ARRAYS")
    if not np.all((raw_mask == 0) | (raw_mask == 1)):
        raise MetricsContractError("NON_BINARY_MASK")
    n = prediction.shape[0]
    names, domain_names = _names(ids, n, "IDS"), _names(domains, n, "DOMAINS")
    if len(set(names)) != n:
        raise MetricsContractError("DUPLICATE_BATTERY_ID_WITHIN_TASK")
    declared = raw_mask.astype(bool, copy=True)
    declared[:, :CONTEXT] = False
    if not np.isfinite(target[declared]).all():
        raise MetricsContractError("NONFINITE_DECLARED_TARGET")
    real = np.zeros_like(target)
    with np.errstate(over="ignore", invalid="ignore"):
        real[declared] = .8 + .2 * target[declared]
    if not np.isfinite(real[declared]).all():
        raise MetricsContractError("NONFINITE_REAL_TARGET")
    valid = declared & (real > .01)
    if not np.isfinite(prediction[valid]).all():
        raise MetricsContractError("NONFINITE_VALID_PREDICTION")
    rows = []
    for i, (uid, domain) in enumerate(zip(names, domain_names)):
        support = valid[i]
        count = int(np.count_nonzero(support))
        if not count:
            raise MetricsContractError("EMPTY_BATTERY_SCORE_SUPPORT")
        with np.errstate(over="ignore", invalid="ignore"):
            error = .2 * (prediction[i, support] - target[i, support])
            squared = np.square(error)
            bias = float(np.mean(error, dtype=np.float64))
            residual = error - bias
            mape = float(np.mean(np.abs(error) / real[i, support], dtype=np.float64) * 100.)
            mae = float(np.mean(np.abs(error), dtype=np.float64))
            mse = float(np.mean(squared, dtype=np.float64))
            residual_mse = float(np.mean(np.square(residual), dtype=np.float64))
        if not np.isfinite([mape, mae, mse, bias, residual_mse, bias * bias]).all():
            raise MetricsContractError("NONFINITE_DERIVED_METRIC")
        row = {"id": uid, "domain": domain, "valid_points": count,
               "valid_support_sha256": _digest(np.packbits(support, bitorder="little")),
               "valid_target_sha256": _digest(target[i, support].astype("<f8")),
               "mape_percent": mape, "mae": mae, "rmse": float(np.sqrt(mse)),
               "bias": bias, "level_mse": bias * bias,
               "residual_mse": residual_mse, "total_mse": mse}
        for tau in TAUS:
            index = CONTEXT - 1 + tau
            present = bool(support[index])
            tau_error = float(.2 * (prediction[i, index] - target[i, index])) if present else None
            row.update({f"tau{tau}_index": index, f"tau{tau}_valid": present,
                        f"tau{tau}_mape_percent": abs(tau_error) / real[i, index] * 100. if present else None,
                        f"tau{tau}_mae": abs(tau_error) if present else None})
        rows.append(row)
    return rows


def _checked_rows(rows) -> list[dict[str, Any]]:
    result = list(rows)
    if not result:
        raise MetricsContractError("EMPTY_ROWS")
    names = [str(row["id"]) for row in result]
    if len(set(names)) != len(names):
        raise MetricsContractError("DUPLICATE_BATTERY_ID_WITHIN_TASK")
    for row in result:
        if not str(row["domain"]) or not str(row["id"]) or row["valid_points"] <= 0:
            raise MetricsContractError("INVALID_ROW_IDENTITY_OR_SUPPORT")
        for key in ("mape_percent", "mae", "rmse", "level_mse", "residual_mse", "total_mse"):
            if not np.isfinite(row[key]) or row[key] < 0:
                raise MetricsContractError("INVALID_ROW_RISK")
        if not np.isfinite(row["bias"]):
            raise MetricsContractError("INVALID_ROW_BIAS")
        for tau in TAUS:
            if row[f"tau{tau}_index"] != CONTEXT - 1 + tau:
                raise MetricsContractError("TAU_IS_NOT_99_PLUS_OFFSET")
            for metric in ("mape_percent", "mae"):
                value = row[f"tau{tau}_{metric}"]
                if row[f"tau{tau}_valid"]:
                    if value is None or not np.isfinite(value) or value < 0:
                        raise MetricsContractError("INVALID_TAU_RISK")
                elif value is not None:
                    raise MetricsContractError("UNSUPPORTED_TAU_HAS_RISK")
    return result


def _mean(values) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64), dtype=np.float64))


def _domain_summary(rows) -> dict[str, Any]:
    out = {"battery_count": len(rows), "valid_point_count": sum(r["valid_points"] for r in rows)}
    for destination, source in (("mape_percent", "mape_percent"), ("mae", "mae"),
                                ("rmse", "rmse"), ("bias", "bias"),
                                ("level_mse", "level_mse"), ("residual_mse", "residual_mse"),
                                ("mse", "total_mse")):
        out[destination] = _mean([row[source] for row in rows])
    for tau in TAUS:
        supported = [row for row in rows if row[f"tau{tau}_valid"]]
        out[f"tau{tau}_support_batteries"] = len(supported)
        for metric in ("mape_percent", "mae"):
            out[f"tau{tau}_{metric}"] = _mean([row[f"tau{tau}_{metric}"] for row in supported]) if supported else None
    return out


def aggregate_rows(rows) -> dict[str, Any]:
    """One task only: mean batteries within domain, then equal domain means.

    RMSE is mean per-battery RMSE, not sqrt of the aggregated MSE. At each
    tau, only supported batteries/domains contribute; zero support gives None.
    No battery identities, individual values, or individual hashes are exposed.
    """
    rows = _checked_rows(rows)
    domains = sorted({str(row["domain"]) for row in rows})
    grouped = {domain: [row for row in rows if row["domain"] == domain] for domain in domains}
    by_domain = {domain: _domain_summary(grouped[domain]) for domain in domains}
    out = {"battery_count": len(rows), "domain_count": len(domains),
           "valid_point_count": sum(row["valid_points"] for row in rows),
           "weighting": "battery_mean_within_domain_then_equal_domain; one_task_only",
           "units": {"mape_percent": "percent", "mae_rmse_bias": "real_SOH_fraction",
                     "mse_level_residual": "real_SOH_fraction_squared", "tau": "record_offset_99_plus_tau"},
           "by_domain": by_domain}
    for key in ("mape_percent", "mae", "rmse", "bias", "level_mse", "residual_mse", "mse"):
        out["primary_mape_percent" if key == "mape_percent" else key] = _mean([value[key] for value in by_domain.values()])
    for tau in TAUS:
        supported = [value for value in by_domain.values() if value[f"tau{tau}_support_batteries"]]
        out[f"tau{tau}_support_domains"] = len(supported)
        out[f"tau{tau}_support_batteries"] = sum(value[f"tau{tau}_support_batteries"] for value in by_domain.values())
        for metric in ("mape_percent", "mae"):
            out[f"tau{tau}_{metric}"] = _mean([value[f"tau{tau}_{metric}"] for value in supported]) if supported else None
    return out


def paired_rows(control, candidate) -> dict[str, Any]:
    """Matched batteries/labels/support; positive gain means candidate improves.

    Strict improvement is per-battery MAPE. Both the domain-equal and pooled
    battery fractions are reported explicitly; ties are not improvements.
    """
    control, candidate = _checked_rows(control), _checked_rows(candidate)
    left = {(row["domain"], row["id"]): row for row in control}
    right = {(row["domain"], row["id"]): row for row in candidate}
    if left.keys() != right.keys():
        raise MetricsContractError("PAIRED_COHORT_MISMATCH")
    domains = sorted({key[0] for key in left})
    by_domain = {}
    all_improved = []
    for domain in domains:
        keys = sorted(key for key in left if key[0] == domain)
        pairs = [(left[key], right[key]) for key in keys]
        for before, after in pairs:
            for field in ("valid_points", "valid_support_sha256", "valid_target_sha256"):
                if before[field] != after[field]:
                    raise MetricsContractError("PAIRED_LABEL_OR_SUPPORT_MISMATCH")
            if any(before[f"tau{tau}_valid"] != after[f"tau{tau}_valid"] for tau in TAUS):
                raise MetricsContractError("PAIRED_TAU_SUPPORT_MISMATCH")
        improved = [after["mape_percent"] < before["mape_percent"] for before, after in pairs]
        all_improved.extend(improved)
        item = {"battery_count": len(pairs), "valid_point_count": sum(before["valid_points"] for before, _ in pairs),
                "improved_battery_count": int(sum(improved)), "battery_improvement_fraction": _mean(improved)}
        for output, metric in (("mape_gain_pp", "mape_percent"), ("mae_gain", "mae"), ("rmse_gain", "rmse")):
            item[output] = _mean([before[metric] - after[metric] for before, after in pairs])
        for tau in TAUS:
            supported = [(before, after) for before, after in pairs if before[f"tau{tau}_valid"]]
            item[f"tau{tau}_support_batteries"] = len(supported)
            for metric, suffix in (("mape_percent", "mape_gain_pp"), ("mae", "mae_gain")):
                item[f"tau{tau}_{suffix}"] = _mean([before[f"tau{tau}_{metric}"] - after[f"tau{tau}_{metric}"] for before, after in supported]) if supported else None
        by_domain[domain] = item
    out = {"battery_count": len(left), "domain_count": len(domains), "by_domain": by_domain,
           "gain_definition": "control_minus_candidate",
           "improvement_definition": "strict_per_battery_MAPE; ties_not_improved",
           "battery_improvement_fraction_domain_equal": _mean([row["battery_improvement_fraction"] for row in by_domain.values()]),
           "battery_improvement_fraction_raw": _mean(all_improved),
           "improved_battery_count_raw": int(sum(all_improved))}
    for key in ("mape_gain_pp", "mae_gain", "rmse_gain"):
        out[key] = _mean([row[key] for row in by_domain.values()])
    for tau in TAUS:
        supported = [row for row in by_domain.values() if row[f"tau{tau}_support_batteries"]]
        out[f"tau{tau}_support_domains"] = len(supported)
        out[f"tau{tau}_support_batteries"] = sum(row[f"tau{tau}_support_batteries"] for row in by_domain.values())
        for suffix in ("mape_gain_pp", "mae_gain"):
            out[f"tau{tau}_{suffix}"] = _mean([row[f"tau{tau}_{suffix}"] for row in supported]) if supported else None
    return out


def independent_recompute(pack: Mapping[str, Any], reference_summary: Mapping[str, Any] | None = None,
                          *, mape_atol: float = 1e-4, soh_atol: float = 1e-7) -> dict[str, Any]:
    """Pure arrays entry; pack keys prediction,target,mask,ids,domains.

    Optional control_prediction enables a paired summary. Optional legacy
    reference_summary compares dataset_macro_mape_percent/mae/rmse only;
    tolerances allow its float32 arithmetic. Other fields are not certified.
    Saved pack is the label source, not independent original-label decoding.
    """
    if not (np.isfinite(mape_atol) and mape_atol >= 0 and np.isfinite(soh_atol) and soh_atol >= 0):
        raise MetricsContractError("INVALID_COMPARISON_TOLERANCE")
    args = [pack[key] for key in ("prediction", "target", "mask", "ids", "domains")]
    rows = compute_rows(*args)
    aggregate = aggregate_rows(rows)
    checks = {}
    if reference_summary is not None:
        for old, new, tolerance in (("dataset_macro_mape_percent", "primary_mape_percent", mape_atol),
                                    ("mae", "mae", soh_atol), ("rmse", "rmse", soh_atol)):
            value = float(reference_summary[old])
            difference = abs(aggregate[new] - value)
            checks[new] = {"passed": bool(np.isfinite(value) and difference <= tolerance),
                           "absolute_difference": difference, "absolute_tolerance": tolerance}
        if not all(item["passed"] for item in checks.values()):
            raise MetricsContractError("LEGACY_SUMMARY_COMPARISON_FAILED")
    output = {"status": "PASS", "aggregate": aggregate, "legacy_comparison": checks,
              "scope": "independent_NumPy_formula; provided_pack_labels; no_file_model_or_original_label_access"}
    if "control_prediction" in pack:
        before = compute_rows(pack["control_prediction"], *args[1:])
        output["paired"] = paired_rows(before, rows)
    return output
