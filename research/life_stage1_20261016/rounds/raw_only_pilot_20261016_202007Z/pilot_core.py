"""Fixed raw-record ratio definitions. No fitted cross-record model."""
import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import math
import numpy as np

UNIT_FIELDS = ("discharge_capacity_unit", "discharge_capacity_units", "capacity_unit", "capacity_units")

def unit_status(mapping):
    evidence = {k: str(mapping[k]) for k in UNIT_FIELDS if k in mapping}
    accepted = {"ah", "a*h", "a.h", "ampere-hour", "ampere-hours", "ampere hour", "ampere hours"}
    valid = all(v.strip().lower() in accepted for v in evidence.values())
    return valid, evidence

def summarize_cycle(cycle, ordinal):
    if not isinstance(cycle, dict):
        raise ValueError("NON_DICTIONARY_RETAINED_RECORD")
    row = {"retained_ordinal": ordinal, "cycle_number": None, "cycle_number_numeric_integer": False,
           "usable": False, "Q": None, "reason": "MISSING_DISCHARGE_CAPACITY_AH"}
    number = cycle.get("cycle_number")
    if isinstance(number, (int, np.integer)) and not isinstance(number, (bool, np.bool_)):
        row.update(cycle_number=int(number), cycle_number_numeric_integer=True)
    elif isinstance(number, (float, np.floating)) and np.isfinite(number):
        row["cycle_number"] = float(number)
        row["cycle_number_numeric_integer"] = float(number).is_integer()
    elif number is not None:
        row["cycle_number_field_type"] = type(number).__name__
    units_ok, evidence = unit_status(cycle)
    row.update(declared_Ah_field_present="discharge_capacity_in_Ah" in cycle,
               explicit_unit_fields=evidence, supplied_unit_unambiguous=units_ok)
    if not units_ok:
        row["reason"] = "CONFLICTING_EXPLICIT_UNIT_METADATA"
        return row
    if "discharge_capacity_in_Ah" not in cycle:
        return row
    try:
        q = np.asarray(cycle["discharge_capacity_in_Ah"], dtype=float)
    except (ValueError, TypeError, OverflowError):
        row["reason"] = "NONNUMERIC_DISCHARGE_CAPACITY_AH"
        return row
    if q.ndim != 1 or len(q) == 0:
        row["reason"] = "EMPTY_OR_NONVECTOR_DISCHARGE_CAPACITY_AH"
        return row
    finite = q[np.isfinite(q)]
    row.update(channel_samples=len(q), finite_samples=len(finite), nonfinite_samples=len(q)-len(finite))
    if len(finite) == 0:
        row["reason"] = "NO_FINITE_DISCHARGE_CAPACITY_AH"
        return row
    maximum = float(finite.max())
    row["Q"] = maximum
    row["usable"] = maximum > 0
    row["reason"] = "OK" if row["usable"] else "NONPOSITIVE_DISCHARGE_CAPACITY_AH"
    return row

def extract_inputs(rows):
    """This function deliberately accesses only positions 1..100."""
    if len(rows) < 100:
        raise ValueError("SHORT_PREFIX")
    first = [rows[i] for i in range(100)]
    if not all(r["usable"] for r in first):
        raise ValueError("INVALID_PREFIX_CAPACITY")
    q100 = first[99]["Q"]
    if not (math.isfinite(q100) and q100 > 0):
        raise ValueError("INVALID_Q100")
    x = np.array([r["Q"] / q100 for r in first], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("NONFINITE_NORMALIZED_PREFIX")
    return x

def extract_target(rows):
    if len(rows) < 200:
        raise ValueError("FEWER_THAN_200_RETAINED_RECORDS")
    if not rows[99]["usable"]:
        raise ValueError("INVALID_Q100")
    if not rows[199]["usable"]:
        raise ValueError("INVALID_Q200")
    y = rows[199]["Q"] / rows[99]["Q"]
    if not math.isfinite(y):
        raise ValueError("NONFINITE_NORMALIZED_TARGET")
    return y

def predictions(x):
    t = np.arange(81, 101, dtype=np.float64)
    last20 = np.asarray(x[80:100], dtype=np.float64)
    centered = t - t.mean()
    slope = float(np.dot(centered, last20 - last20.mean()) / np.dot(centered, centered))
    return {"persistence": 1.0, "linear": float(last20.mean() + slope * (200 - t.mean()))}

def metrics(y, pred):
    err = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return {"n": len(err), "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt(np.square(err).mean())),
            "signed_bias_pred_minus_Y": float(err.mean()), "MAE_capacity_ratio_percentage_points": float(100*np.abs(err).mean())}

def coverage_gate(counts):
    counted = sorted(d for d, n in counts.items() if n >= 5)
    n = sum(counts[d] for d in counted)
    return {"pass": n >= 60 and len(counted) >= 6, "counted_domains": counted,
            "usable_records_in_counted_domains": n, "counted_domain_count": len(counted),
            "minimum_records": 60, "minimum_domains": 6, "minimum_per_domain": 5}

def fixed_pairs(records, group):
    """Records contain stable_id/domain/X only: target Y is not accepted or read."""
    ordered = sorted(records, key=lambda r: r["stable_id"])
    candidates = []
    for i, a in enumerate(ordered):
        for b in ordered[i+1:]:
            distance = float(np.sqrt(np.mean(np.square(np.asarray(a["X"])-np.asarray(b["X"])))))
            if (group == "near" and distance <= 0.01) or (group == "far" and distance >= 0.05):
                candidates.append((distance, a["stable_id"], b["stable_id"], a["domain"] == b["domain"]))
    used = set()
    accepted = []
    for distance, a, b, same in sorted(candidates):
        if a in used or b in used:
            continue
        used.update((a, b))
        accepted.append({"first": a, "second": b, "prefix_RMSE": distance, "same_domain": same})
    return accepted, len(candidates)

def difference_distribution(values):
    a = np.asarray(values, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "min": None, "p25": None, "median": None, "p75": None,
                "p90": None, "p95": None, "max": None, "fraction_abs_deltaY_gt_0_04": None}
    p = np.quantile(a, [0, .25, .5, .75, .9, .95, 1], method="linear")
    return dict(n=len(a), mean=float(a.mean()), min=float(p[0]), p25=float(p[1]), median=float(p[2]),
                p75=float(p[3]), p90=float(p[4]), p95=float(p[5]), max=float(p[6]),
                fraction_abs_deltaY_gt_0_04=float((a > .04).mean()))
