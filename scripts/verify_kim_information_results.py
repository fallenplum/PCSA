"""Independent saved-scoring-array recomputation for Kim information controls.

Only stdlib and NumPy are imported. No production metrics/scorer/trainer,
model load, forward, optimization, original records or individual target
products are used. The saved scored pack is the numerical error source;
this is not a second model implementation or a training replay.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np

WINDOWS = {"full": (0, 20), "near": (0, 2), "middle": (2, 8), "far": (8, 20),
           "prefix_identifiable_1_14": (0, 14), "order_ambiguous_15_20": (14, 20)}
SEEDS = (42, 3407)
INFOS = ("HF", "HP", "HC", "HO")
FAMILIES = ("ET", "MLP")
FUNCTIONS = ("HOLD", "ANCHORED_OLS", "ANCHORED_QUADRATIC")
META_KEYS = ("uid", "group", "fold", "first_category")
RISK_KEYS = ("mae", "mse", "mape", "bias", "level_mse", "residual_mse", "cross_term")
ATOL, RTOL = 1e-10, 1e-9
_BOOT_COUNTS = {}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe(root, relative):
    root, rel = Path(root).resolve(), Path(relative)
    if rel.is_absolute() or ".." in rel.parts or not str(relative):
        raise ValueError("UNSAFE_SAVED_ARTIFACT_PATH")
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError("SAVED_ARTIFACT_ESCAPES_ROOT")
    return path


def error_risks(prediction, target, mask):
    p, y, m = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float), np.asarray(mask)
    if p.shape != y.shape or p.ndim != 2 or p.shape[1] != 20 or m.shape != p.shape or m.dtype != np.bool_:
        raise ValueError("INDEPENDENT_ERROR_ARRAY_SHAPE")
    if not np.isfinite(p[m]).all() or not np.isfinite(y[m]).all() or (y[m] <= 0).any():
        raise ValueError("INDEPENDENT_SUPPORTED_VALUE_INVALID")
    out = {}
    for window, (lo, hi) in WINDOWS.items():
        valid = m[:, lo:hi]
        count = valid.sum(axis=1)
        err = np.zeros(valid.shape, float)
        np.subtract(p[:, lo:hi], y[:, lo:hi], out=err, where=valid)
        den = np.where(count > 0, count, 1)
        bias = err.sum(axis=1) / den
        mse = np.einsum("ij,ij->i", err, err) / den
        mae = np.abs(err).sum(axis=1) / den
        ratio = np.abs(err) / np.where(valid, y[:, lo:hi], 1.)
        mape = 100. * ratio.sum(axis=1) / den
        residual = np.where(valid, err - bias[:, None], 0.)
        row = dict(support=count, shape_support=np.where(count >= 2, count, 0), mae=mae, mse=mse,
                   mape=mape, bias=bias, level_mse=bias ** 2,
                   residual_mse=np.einsum("ij,ij->i", residual, residual) / den,
                   cross_term=2 * bias * residual.sum(axis=1) / den)
        for key in RISK_KEYS:
            supported = count >= (2 if key in ("level_mse", "residual_mse", "cross_term") else 1)
            if not np.isfinite(row[key][supported]).all():
                raise ValueError("INDEPENDENT_NONFINITE_ERROR_ARITHMETIC")
            row[key] = np.where(count >= (2 if key in ("level_mse", "residual_mse", "cross_term") else 1),
                                row[key], np.nan)
        out[window] = row
    return out


def mean_seed_risks(a, b):
    result = {}
    for window in WINDOWS:
        if not np.array_equal(a[window]["support"], b[window]["support"]):
            raise ValueError("INDEPENDENT_SEED_SUPPORT_MISMATCH")
        result[window] = {key: a[window][key].copy() if key in ("support", "shape_support")
                          else (a[window][key] + b[window][key]) / 2 for key in a[window]}
    return result


def finite_mean(values):
    x = np.asarray(values, dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None


class ComparisonAudit:
    def __init__(self, atol=ATOL, rtol=RTOL):
        self.atol, self.rtol = atol, rtol
        self.compared = 0
        self.failures = []
        self.max_absolute_numeric_difference = 0.

    def compare(self, expected, actual, path="public"):
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                self.failures.append({"path": path, "reason": "MAPPING_MISSING"})
                return
            for key, value in expected.items():
                if key not in actual:
                    self.failures.append({"path": path + "/" + key, "reason": "FIELD_MISSING"})
                else:
                    self.compare(value, actual[key], path + "/" + key)
            return
        if isinstance(expected, (list, tuple)):
            if not isinstance(actual, (list, tuple)) or len(expected) != len(actual):
                self.failures.append({"path": path, "reason": "SEQUENCE_LENGTH_MISMATCH"})
                return
            for i, value in enumerate(expected):
                self.compare(value, actual[i], path + f"/{i}")
            return
        self.compared += 1
        if expected is None or isinstance(expected, (bool, str, int)):
            if type(actual) is not type(expected) or actual != expected:
                self.failures.append({"path": path, "reason": "EXACT_VALUE_MISMATCH"})
        else:
            if isinstance(actual, (bool, str)) or actual is None or not np.isfinite(actual):
                self.failures.append({"path": path, "reason": "FINITE_NUMERIC_VALUE_REQUIRED"})
                return
            delta = abs(float(expected) - float(actual))
            self.max_absolute_numeric_difference = max(self.max_absolute_numeric_difference, delta)
            if delta > self.atol + self.rtol * abs(float(expected)):
                self.failures.append({"path": path, "reason": "NUMERIC_TOLERANCE_EXCEEDED"})


def registered_units():
    settings = (("ET", 2024, 5), ("MLP", 42, 3), ("MLP", 3407, 3))
    return [dict(unit=f"U{i + 1:03d}", fold=f, information=info, family=family,
                 seed=seed, expected_fits=nfit)
            for i, (f, info, family, seed, nfit) in enumerate(
                (f, info, family, seed, count) for f in range(3)
                for info in ("HF", "HP", "HC") for family, seed, count in settings)]


def expected_grid_keys():
    return ({f"ET_{info}" for info in INFOS}
            | {f"MLP_{info}_SEED{seed}" for info in INFOS for seed in SEEDS}
            | set(FUNCTIONS))


def checked_cases(cases, *, formal=False):
    if not isinstance(cases, list) or not cases:
        raise ValueError("INDEPENDENT_NONEMPTY_CASE_METADATA_REQUIRED")
    seen, roles = set(), {}
    for c in cases:
        if (not isinstance(c, dict) or any(k not in c for k in META_KEYS)
                or any(not isinstance(c[k], str) or not c[k] for k in ("uid", "group", "first_category"))
                or type(c["fold"]) is not int or c["fold"] not in (0, 1, 2)
                or c["first_category"] not in "LMFH" or len(c["first_category"]) != 1
                or c["uid"] in seen):
            raise ValueError("INDEPENDENT_CASE_METADATA_INVALID")
        seen.add(c["uid"])
        role = (c["fold"], c["first_category"])
        if c["group"] in roles and roles[c["group"]] != role:
            raise ValueError("INDEPENDENT_GROUP_ROLE_CONFLICT")
        roles[c["group"]] = role
    if formal:
        if len(cases) != 72 or len(roles) != 24:
            raise ValueError("INDEPENDENT_COHORT_NOT_72_CELLS_24_GROUPS")
        for group in roles:
            members = [c for c in cases if c["group"] == group]
            if len(members) != 3 or {c.get("rep") for c in members} != {1, 2, 3}:
                raise ValueError("INDEPENDENT_GROUP_NOT_THREE_REPEATS")
        if Counter(c["fold"] for c in cases) != {0: 24, 1: 24, 2: 24}:
            raise ValueError("INDEPENDENT_THREE_FOLD_SUPPORT_MISMATCH")
    return [{k: c[k] for k in META_KEYS} for c in cases]


def labeled(value, window):
    return dict(value, window=window,
                record_slot_bounds_inclusive=[WINDOWS[window][0] + 1, WINDOWS[window][1]])


def public_expected(value):
    """The registered public schema excludes private group/cell record tables."""
    if isinstance(value, dict):
        return {k: public_expected(v) for k, v in value.items()
                if k not in {"by_group", "uid", "support_slots", "target_sha256"}}
    if isinstance(value, list):
        return [public_expected(v) for v in value]
    return value


def aggregate(risks, cases, window, selected=None):
    idx = np.arange(len(cases)) if selected is None else np.asarray(selected, dtype=int)
    data = risks[window]
    groups = []
    for group in sorted({cases[int(i)]["group"] for i in idx}):
        members = [int(i) for i in idx if cases[int(i)]["group"] == group]
        supported = [i for i in members if data["support"][i] > 0]
        shaped = [i for i in members if data["shape_support"][i] > 0]
        row = dict(group=group, fold=cases[members[0]]["fold"], first_category=cases[members[0]]["first_category"],
                   registered_cells=len(members), supported_cells=len(supported),
                   scored_points=int(data["support"][members].sum()), shape_cells=len(shaped),
                   shape_points=int(data["shape_support"][members].sum()))
        row.update({k: finite_mean(data[k][members]) for k in RISK_KEYS})
        row["shape_mse"] = finite_mean(data["mse"][shaped])
        row["rmse"] = None if row["mse"] is None else math.sqrt(row["mse"])
        groups.append(row)

    def gm(key):
        return finite_mean([np.nan if g[key] is None else g[key] for g in groups])

    mse = gm("mse")
    result = dict(unit="Ah", mape_unit="percent", weighting="equal_original_group_mean_of_cell_risks",
                  registered_cells=len(idx), supported_cells=int((data["support"][idx] > 0).sum()),
                  registered_groups=len(groups), supported_groups=sum(g["supported_cells"] > 0 for g in groups),
                  scored_points=int(data["support"][idx].sum()),
                  **{k: gm(k) for k in ("mae", "mse", "mape", "bias")},
                  rmse=None if mse is None else math.sqrt(mse),
                  shape=dict(centering_scope="each_cell_within_this_window_and_seed",
                             window_decompositions_are_not_additive=True,
                             supported_cells=int((data["shape_support"][idx] > 0).sum()),
                             supported_groups=sum(g["shape_cells"] > 0 for g in groups),
                             scored_points=int(data["shape_support"][idx].sum()), mse=gm("shape_mse"),
                             **{k: gm(k) for k in ("level_mse", "residual_mse", "cross_term")}),
                  by_group=groups)
    return labeled(result, window)


def paired(new, base, cases, window, nboot=10000, selected=None):
    if type(nboot) is not int or nboot < 1:
        raise ValueError("INDEPENDENT_BOOTSTRAP_COUNT_INVALID")
    a, b = new[window], base[window]
    if (not np.array_equal(a["support"], b["support"])
            or not np.array_equal(a["shape_support"], b["shape_support"])):
        raise ValueError("INDEPENDENT_PAIRED_SUPPORT_MISMATCH")
    idx = np.arange(len(cases)) if selected is None else np.asarray(selected, dtype=int)
    good = idx[a["support"][idx] > 0]
    rows = []
    for group in sorted({cases[int(i)]["group"] for i in good}):
        members = [int(i) for i in good if cases[int(i)]["group"] == group]
        na, ba = float(a["mae"][members].mean()), float(b["mae"][members].mean())
        rows.append(dict(group=group, new_mae=na, baseline_mae=ba, absolute_gain=ba - na,
                         supported_cells=len(members)))
    na = finite_mean([r["new_mae"] for r in rows])
    ba = finite_mean([r["baseline_mae"] for r in rows])
    gains = np.array([r["absolute_gain"] for r in rows], dtype=float)
    gain = finite_mean(gains)
    ci = None
    if rows:
        key = (len(rows), nboot)
        if key not in _BOOT_COUNTS:
            draws = np.random.default_rng(2024).integers(len(rows), size=(nboot, len(rows)))
            offsets = np.arange(nboot)[:, None] * len(rows)
            _BOOT_COUNTS[key] = np.bincount((draws + offsets).ravel(), minlength=nboot * len(rows)).reshape(nboot, len(rows))
        ci = np.quantile(_BOOT_COUNTS[key] @ gains / len(rows), [.025, .975], method="linear").tolist()
    result = dict(registered_cells=len(idx), paired_cells=len(good), paired_groups=len(rows),
                  scored_points=int(a["support"][good].sum()), new_mae=na, baseline_mae=ba,
                  absolute_gain=gain, relative_gain_percent=None if ba is None or ba == 0 else 100 * gain / ba,
                  improved_cells=int((a["mae"][good] < b["mae"][good]).sum()),
                  worsened_cells=int((a["mae"][good] > b["mae"][good]).sum()),
                  improved_cell_fraction=None if not len(good) else float((a["mae"][good] < b["mae"][good]).mean()),
                  improved_group_fraction=None if not len(rows) else float((gains > 0).mean()),
                  absolute_gain_ci95=ci, bootstrap_seed=2024, bootstrap_resamples=nboot,
                  bootstrap_unit="original_operation_order_group",
                  uncertainty_scope="fixed_predictions_conditional_not_retraining_or_model_selection",
                  by_group=rows,
                  status="NO_SCORING_SUPPORT" if not rows else "INCONCLUSIVE_ZERO_CONTROL_RISK" if ba == 0 else "COMPLETE")
    return labeled(result, window)


def summaries(risks, cases):
    out = dict(windows={w: aggregate(risks, cases, w) for w in WINDOWS})
    for field, label in (("fold", "by_fold"), ("first_category", "by_first_category")):
        out[label] = {str(v): {w: aggregate(risks, cases, w, [i for i, c in enumerate(cases) if c[field] == v])
                             for w in WINDOWS} for v in sorted({c[field] for c in cases})}
    return out


def comparison(new, base, cases, nboot=10000):
    out = dict(windows={w: paired(new, base, cases, w, nboot) for w in WINDOWS})
    for field, label in (("fold", "by_fold"), ("first_category", "by_first_category")):
        out[label] = {str(v): {w: paired(new, base, cases, w, nboot,
                                      [i for i, c in enumerate(cases) if c[field] == v]) for w in WINDOWS}
                      for v in sorted({c[field] for c in cases})}
    return out


def qualification(risks, cases, nboot=10000):
    answer = {}
    for name, newinfo, baseinfo, main in (("future_exposure", "HC", "HP", "full"),
                                        ("ordered_information", "HO", "HC", "order_ambiguous_15_20")):
        flags, details = {}, {}
        for family in FAMILIES:
            pair = comparison(risks[f"{family}_{newinfo}"], risks[f"{family}_{baseinfo}"], cases, nboot)
            details[family] = pair
            pp = pair["windows"][main]
            flags[f"{family}_gain_at_least_5_percent"] = pp["relative_gain_percent"] is not None and pp["relative_gain_percent"] >= 5
            flags[f"{family}_favorable_folds_at_least_two"] = sum(
                p[main]["absolute_gain"] is not None and p[main]["absolute_gain"] > 0
                for p in pair["by_fold"].values()) >= 2
            flags[f"{family}_improved_cells_at_least_55_percent"] = pp["improved_cell_fraction"] is not None and pp["improved_cell_fraction"] >= .55
            flags[f"{family}_group_ci95_lower_positive"] = pp["absolute_gain_ci95"] is not None and pp["absolute_gain_ci95"][0] > 0
            if name == "ordered_information":
                for window, tolerance in (("full", 1.02), ("near", 1.05)):
                    p = pair["windows"][window]
                    flags[f"{family}_{window}_nonworsening"] = p["baseline_mae"] is not None and p["baseline_mae"] > 0 and p["new_mae"] <= tolerance * p["baseline_mae"]
        details["MLP_same_seed"] = {}
        for seed in SEEDS:
            pair = comparison(risks[f"MLP_{newinfo}_SEED{seed}"], risks[f"MLP_{baseinfo}_SEED{seed}"], cases, nboot)
            details["MLP_same_seed"][str(seed)] = pair
            pp = pair["windows"][main]
            flags[f"MLP_seed{seed}_gain_positive"] = pp["absolute_gain"] is not None and pp["absolute_gain"] > 0
            if name == "ordered_information":
                for window, tolerance in (("full", 1.02), ("near", 1.05)):
                    p = pair["windows"][window]
                    flags[f"MLP_seed{seed}_{window}_nonworsening"] = p["baseline_mae"] is not None and p["baseline_mae"] > 0 and p["new_mae"] <= tolerance * p["baseline_mae"]
        answer[name] = dict(decision="RETAIN_INFORMATION_QUESTION_ONLY" if all(flags.values()) else "STOP_CURRENT_INFORMATION_CLAIM",
                            conditions=flags, comparison=details,
                            scope="exposed_development_information_qualification_not_new_network_or_causality")
    return answer


def calculate_expected(grids, target, mask, cases, nboot=10000):
    checked_cases(cases)
    if set(grids) != expected_grid_keys():
        raise ValueError("INDEPENDENT_15_RAW_GRID_SET_REQUIRED")
    if np.asarray(target).shape != (len(cases), 20):
        raise ValueError("INDEPENDENT_REGISTERED_ARRAY_ROWS_MISMATCH")
    risks = {k: error_risks(v, target, mask) for k, v in grids.items()}
    for info in INFOS:
        risks[f"MLP_{info}"] = mean_seed_risks(risks[f"MLP_{info}_SEED42"], risks[f"MLP_{info}_SEED3407"])
    result = dict(metric_unit="Ah", MAPE_unit="percent", bootstrap_resamples=nboot, bootstrap_seed=2024,
                  seed_reduction="mean_cell_risk_not_prediction_ensemble", source_development_labels_previously_exposed=True,
                  models={k: summaries(r, cases) for k, r in risks.items()},
                  information_chain={f"{family}_{a}_vs_{b}": comparison(risks[f"{family}_{a}"], risks[f"{family}_{b}"], cases, nboot)
                                     for family in FAMILIES for a, b in (("HP", "HF"), ("HC", "HP"), ("HO", "HC"))},
                  shared_history_vs_functions={f"{family}_HF_vs_{fn}": comparison(risks[f"{family}_HF"], risks[fn], cases, nboot)
                                               for family in FAMILIES for fn in FUNCTIONS},
                  gates=qualification(risks, cases, nboot),
                  limitations=["record_order_only_not_physical_chronology_or_online",
                               "same_total_parameters_not_same_effective_capacity", "known_plan_scenario_not_unknown_future",
                               "h1_to14_summary_identifies_prefix_order", "h15_to20_different_cells_not_same_state_branch",
                               "fixed_prediction_group_CI_not_retraining_selection_or_independent_test"])
    return public_expected(result), risks


def expected_reused_units():
    return [dict(unit=f"U{fold * 12 + offset:03d}", fold=fold, information="H",
                 family=family, seed=seed, expected_fits=count)
            for fold in range(3)
            for offset, family, seed, count in ((2, "ET", 2024, 5), (3, "MLP", 42, 3), (4, "MLP", 3407, 3))]


def fit_accounting(lock, private_root, public_root, freeze):
    """JSON ledgers only: do not load or rehash model/scaler/array artifacts."""
    p, u = Path(private_root), Path(public_root)
    totals = dict(shared_fit_attempts=0, completed_shared_fits=0, scaler_fits=0,
                  sklearn_fits=0, neural_trainings=0, optimizer_updates=0, completed_epochs=0)
    for unit in registered_units():
        name = unit["unit"]
        directory, public_path = p / "units" / name, u / "units" / (name + ".json")
        receipt, done = read(public_path), read(directory / "DONE.json")
        if ((directory / "FAILURE.json").exists() or done.get("status") != "COMPLETE"
                or receipt.get("status") != "COMPLETE" or done.get("unit_spec") != unit
                or receipt.get("unit_spec") != unit or receipt.get("private_done_sha256") != sha(directory / "DONE.json")
                or receipt.get("private_lock_sha256") != sha(p / "LOCK.json")
                or freeze["unit_receipt_sha256"].get(name) != sha(public_path)
                or freeze["grid_sha256"].get(name) != receipt.get("predictions_sha256")
                or receipt.get("heldout_target_decodes") != 0):
            raise ValueError("INDEPENDENT_NEW_UNIT_COMPLETION_BINDING")
        ledger_path = directory / "FIT_LEDGER.json"
        if done.get("artifacts", {}).get("FIT_LEDGER.json") != sha(ledger_path):
            raise ValueError("INDEPENDENT_NEW_FIT_LEDGER_HASH")
        ledger = read(ledger_path)
        tags = ([f"C{i}_I{j}" for i in range(2) for j in range(2)]
                if unit["family"] == "ET" else ["I0", "I1"]) + ["FINAL"]
        if ([job.get("job") for job in ledger] != tags
                or len(ledger) != unit["expected_fits"]
                or {d.name for d in (directory / "fits").iterdir() if d.is_dir()} != set(tags)):
            raise ValueError("INDEPENDENT_NEW_FIT_JOB_BUDGET")
        updates = epochs = 0
        for job in ledger:
            fit_path = directory / "fits" / job["job"] / "FIT_DONE.json"
            fit = read(fit_path)
            if (job.get("status") != "COMPLETE" or job.get("fit_done_sha256") != sha(fit_path)
                    or job.get("result") != fit or fit.get("family") != unit["family"]
                    or fit.get("information") != unit["information"] or fit.get("seed") != unit["seed"]
                    or fit.get("exact_checkpoint_replay") is not True
                    or fit.get("maximum_replay_difference") != 0
                    or fit.get("scaler_static_information") != "H" or fit.get("query_feature_width") != 133):
                raise ValueError("INDEPENDENT_NEW_FIT_IDENTITY")
            if any(type(fit.get(k)) is not int or fit[k] != 1 for k in
                   ("shared_predictor_fit_attempts", "completed_shared_predictor_fits", "scaler_fits")):
                raise ValueError("INDEPENDENT_NEW_FIT_ONE_ATTEMPT")
            if any(type(fit.get(k)) is not int or fit[k] < 0 for k in ("optimizer_updates", "completed_epochs")):
                raise ValueError("INDEPENDENT_NEW_FIT_UPDATE_COUNT")
            if unit["family"] == "MLP":
                init = lock["initializations"][f"MLP_{unit['seed']}"]
                if (fit.get("parameter_count") != init["parameter_count"]
                        or fit.get("initial_state_sha256") != init["complete_initial_state_sha256"]):
                    raise ValueError("INDEPENDENT_MLP_INITIALIZATION_DRIFT")
            elif fit["optimizer_updates"] != 0 or fit["completed_epochs"] != 0:
                raise ValueError("INDEPENDENT_ET_UPDATE_COUNT")
            cells = 48 if job["job"] == "FINAL" else 24
            if fit.get("fitting_cells") != cells or fit.get("fitting_groups") != cells // 3:
                raise ValueError("INDEPENDENT_NEW_FITTING_SUPPORT")
            totals["shared_fit_attempts"] += 1
            totals["completed_shared_fits"] += 1
            totals["scaler_fits"] += 1
            totals["sklearn_fits" if unit["family"] == "ET" else "neural_trainings"] += 1
            updates += fit["optimizer_updates"]
            epochs += fit["completed_epochs"]
        if any(receipt.get(k) != unit["expected_fits"] for k in
               ("attempted_shared_fits", "completed_shared_fits", "scaler_fits")):
            raise ValueError("INDEPENDENT_NEW_UNIT_FIT_COUNTS")
        if receipt.get("optimizer_updates") != updates or receipt.get("completed_epochs") != epochs:
            raise ValueError("INDEPENDENT_NEW_UNIT_OPTIMIZER_COUNTS")
        totals["optimizer_updates"] += updates
        totals["completed_epochs"] += epochs
    if tuple(totals[k] for k in ("shared_fit_attempts", "completed_shared_fits", "scaler_fits", "sklearn_fits", "neural_trainings")) != (99, 99, 99, 45, 54):
        raise ValueError("INDEPENDENT_TOTAL_99_FIT_BUDGET")
    return totals


def provenance(private_root, public_root, scoring_done_sha256, old_private_root=None, old_public_root=None):
    """JSON and SHA checks precede the single saved-scoring-pack decoding."""
    p, u = Path(private_root), Path(public_root)
    if sha(u / "SCORING_DONE.json") != scoring_done_sha256:
        raise ValueError("EXPLICIT_COMPLETED_SCORING_SHA_REQUIRED")
    score, actual = read(u / "SCORING_DONE.json"), read(u / "INFORMATION_RESULTS.json")
    if (score.get("status") != "COMPLETE_INFORMATION_CONTROL_SCORING"
            or score.get("public_results_sha256") != sha(u / "INFORMATION_RESULTS.json")
            or actual.get("schema") != "KIM_INFORMATION_RESULTS_V1"
            or actual.get("status") != "SCORED_EXPOSED_SOURCE_OOF"):
        raise ValueError("INDEPENDENT_COMPLETED_SCORING_BINDING")
    lock, public, freeze = read(p / "LOCK.json"), read(u / "EXECUTION_LOCK.json"), read(u / "PREDICTION_FREEZE.json")
    units = registered_units()
    names = {x["unit"] for x in units}
    if (lock.get("schema") != "KIM_INFORMATION_CONTROLS_LOCK_V1" or lock.get("units") != units
            or public.get("private_lock_sha256") != sha(p / "LOCK.json")
            or freeze.get("schema") != "KIM_INFORMATION_PREDICTION_FREEZE_V1"
            or freeze.get("status") != "ALL_27_NEW_AND_9_REUSED_GRIDS_FROZEN_NOT_SCORED"
            or freeze.get("completed_shared_fits") != 99 or freeze.get("completed_final_units") != 27
            or freeze.get("reused_final_units") != 9 or freeze.get("heldout_target_decodes_for_scoring") != 0
            or freeze.get("private_lock_sha256") != sha(p / "LOCK.json")
            or freeze.get("public_execution_lock_sha256") != sha(u / "EXECUTION_LOCK.json")
            or set(freeze.get("unit_receipt_sha256", {})) != names or set(freeze.get("grid_sha256", {})) != names
            or freeze.get("reused_ho") != lock.get("reused_ho")):
        raise ValueError("INDEPENDENT_27_NEW_9_REUSED_PREDICTION_BARRIER")
    checked_cases(lock["cases"], formal=True)
    if (read(p / "scoring/DONE.json") != score
            or actual.get("publication") != score.get("publication")
            or actual.get("reused_HO_final_models") != 9):
        raise ValueError("INDEPENDENT_PRIVATE_PUBLIC_SCORING_COMPLETION")
    attest = read(u / "PUBLICATION_ATTESTATION.json")
    publication = score["publication"]
    if (attest.get("schema") != "KIM_INFORMATION_PREDICTION_PUBLICATION_V1"
            or attest.get("status") != "VERIFIED_BARRIER_PUBLICATION"
            or attest.get("remote_url") != "https://github.com/fallenplum/PCSA.git"
            or attest.get("branch") != "codex/autonomous-research-20261020"
            or attest.get("verified_remote_head_at_barrier") != attest.get("barrier_commit")
            or attest.get("prediction_freeze_sha256") != sha(u / "PREDICTION_FREEZE.json")
            or attest.get("execution_lock_sha256") != sha(u / "EXECUTION_LOCK.json")
            or publication.get("barrier_commit") != attest.get("barrier_commit")
            or publication.get("prediction_freeze_sha256") != sha(u / "PREDICTION_FREEZE.json")):
        raise ValueError("INDEPENDENT_SAVED_PUBLICATION_ATTESTATION")
    op = Path(old_private_root) if old_private_root else p.parent / "kim_operation_source_v1/training"
    ou = Path(old_public_root) if old_public_root else u.parent / "kim_operation_source_v1/training"
    for name, field in (("LOCK.json", "old_private_lock_sha256"),):
        if sha(op / name) != lock[field]:
            raise ValueError("INDEPENDENT_OLD_PRIVATE_LOCK_SHA")
    for name, field in (("EXECUTION_LOCK.json", "old_public_lock_sha256"),
                        ("BASELINE_RESULTS.json", "old_results_sha256"),
                        ("SCORING_DONE.json", "old_scoring_done_sha256"),
                        ("FUNCTION_PREDICTION_FREEZE.json", "old_function_freeze_sha256"),
                        ("PREDICTION_FREEZE.json", "old_prediction_freeze_sha256")):
        if sha(ou / name) != lock[field]:
            raise ValueError("INDEPENDENT_OLD_PUBLIC_ARTIFACT_SHA")
    reused = lock["reused_ho"]
    if [item.get("unit_spec") for item in reused] != expected_reused_units():
        raise ValueError("INDEPENDENT_NINE_REUSED_HO_UNITS")
    old_freeze = read(ou / "PREDICTION_FREEZE.json")
    for item in reused:
        unit = item["unit_spec"]
        name = unit["unit"]
        receipt_path = ou / "units" / (name + ".json")
        receipt = read(receipt_path)
        if (sha(receipt_path) != item["receipt_sha256"]
                or old_freeze.get("unit_receipt_sha256", {}).get(name) != sha(receipt_path)
                or receipt.get("unit_spec") != unit or receipt.get("status") != "COMPLETE"
                or receipt.get("predictions_sha256") != item["prediction_sha256"]
                or old_freeze.get("grid_sha256", {}).get(name) != item["prediction_sha256"]):
            raise ValueError("INDEPENDENT_REUSED_HO_RECEIPT_SHA")
    pack_path = p / "scoring/SCORED_PREDICTIONS_LABELS_MASKS.npz"
    if sha(pack_path) != actual.get("private_scored_pack_sha256"):
        raise ValueError("INDEPENDENT_SCORED_PACK_SHA")
    metadata = read(p / "scoring/CELL_METADATA.json")
    if metadata != checked_cases(lock["cases"], formal=True):
        raise ValueError("INDEPENDENT_SCORED_ROW_METADATA")
    accounting = fit_accounting(lock, p, u, freeze)
    if actual.get("formal_fit_accounting") != accounting:
        raise ValueError("INDEPENDENT_PUBLISHED_FIT_ACCOUNTING")
    return lock, actual, accounting, metadata


def saved_arrays(private_root):
    with np.load(Path(private_root) / "scoring/SCORED_PREDICTIONS_LABELS_MASKS.npz", allow_pickle=False) as pack:
        names = expected_grid_keys()
        if set(pack.files) != {"target_Ah", "mask"} | {"prediction_" + k for k in names}:
            raise ValueError("INDEPENDENT_SAVED_SCORING_ARRAY_KEYS")
        target, mask = np.asarray(pack["target_Ah"], dtype=np.float64), np.asarray(pack["mask"])
        grids = {k: np.asarray(pack["prediction_" + k], dtype=np.float64) for k in names}
    if (target.shape != (72, 20) or mask.shape != target.shape or mask.dtype != np.bool_
            or not np.isfinite(target[mask]).all() or (target[mask] <= 0).any()
            or any(v.shape != target.shape or not np.isfinite(v).all() for v in grids.values())):
        raise ValueError("INDEPENDENT_SAVED_ARRAY_SUPPORT_OR_FINITE")
    return grids, target, mask


def verify(private_root, public_root, *, scoring_done_sha256, old_private_root=None, old_public_root=None, output=None):
    p, u = Path(private_root).resolve(), Path(public_root).resolve()
    directory = p / "independent_recomputation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(single_attempt=True, verifier_sha256=sha(__file__), scoring_done_sha256=scoring_done_sha256), stream)
    stage = "COMPLETED_SCORE_AND_PROVENANCE"
    try:
        lock, actual, counts, cases = provenance(p, u, scoring_done_sha256, old_private_root, old_public_root)
        stage = "SAVED_SCORED_ARRAY_DECODING"
        grids, target, mask = saved_arrays(p)
        stage = "INDEPENDENT_NUMPY_RECOMPUTATION"
        expected, risks = calculate_expected(grids, target, mask, cases)
        if set(actual.get("models", {})) != set(expected["models"]):
            raise ValueError("INDEPENDENT_19_MODEL_SET_REQUIRED")
        for section in ("information_chain", "shared_history_vs_functions", "gates"):
            if set(actual.get(section, {})) != set(expected[section]):
                raise ValueError("INDEPENDENT_REGISTERED_COMPARISON_SET")
        expected.update(schema="KIM_INFORMATION_RESULTS_V1", status="SCORED_EXPOSED_SOURCE_OOF",
                        formal_fit_accounting=counts, publication=actual["publication"], reused_HO_final_models=9,
                        new_analytic_estimations=0, new_fits_during_scoring=0,
                        new_model_forwards_during_scoring=0, new_optimizer_updates_during_scoring=0,
                        sealed_or_outer_evaluations=0)
        audit = ComparisonAudit()
        audit.compare(expected, actual)
        identity = [float(np.max(np.abs(v["mse"][good] - v["level_mse"][good]
                                        - v["residual_mse"][good] - v["cross_term"][good])))
                    for windows in risks.values() for v in windows.values()
                    if (good := v["shape_support"] > 0).any()]
        result = dict(schema="KIM_INFORMATION_INDEPENDENT_RECOMPUTATION_V1",
                      status="PASS" if not audit.failures else "FAIL_RECOMPUTATION", atol=ATOL, rtol=RTOL,
                      comparisons=audit.compared, failure_count=len(audit.failures), failures=audit.failures,
                      maximum_absolute_numeric_difference=audit.max_absolute_numeric_difference,
                      maximum_shape_identity_difference=max(identity, default=0),
                      registered_cells=72, original_groups=24, raw_grids=15, evaluated_models=19,
                      windows=list(WINDOWS), new_final_models=27, reused_HO_final_models=9,
                      formal_fit_accounting=counts, new_shared_fits=0, new_analytic_estimations=0,
                      model_forwards=0, optimizer_updates=0, weight_deserializations=0,
                      original_records_decoded=0, individual_target_products_opened=0,
                      saved_scored_pack_used_as_error_source=True, checkpoint_replay_performed=False,
                      remote_publication_reverified=False,
                      scoring_done_sha256=sha(u / "SCORING_DONE.json"), public_results_sha256=sha(u / "INFORMATION_RESULTS.json"),
                      scored_pack_sha256=sha(p / "scoring/SCORED_PREDICTIONS_LABELS_MASKS.npz"),
                      cell_metadata_sha256=sha(p / "scoring/CELL_METADATA.json"),
                      private_lock_sha256=sha(p / "LOCK.json"), execution_lock_sha256=sha(u / "EXECUTION_LOCK.json"),
                      prediction_freeze_sha256=sha(u / "PREDICTION_FREEZE.json"),
                      publication_attestation_sha256=sha(u / "PUBLICATION_ATTESTATION.json"),
                      verifier_sha256=sha(__file__), python=platform.python_version(), numpy=np.__version__,
                      scope="independent_numpy_metrics_on_saved_scored_arrays_not_model_training_or_online_replay")
        stage = "WRITE_COMPLETION"
        destination = Path(output) if output else u / "INDEPENDENT_RECOMPUTATION.json"
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        with (directory / "DONE.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(status=result["status"], public_receipt_sha256=sha(destination)), stream)
        return result
    except Exception as exc:
        with (directory / "FAILURE.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(status="HALT_NO_AUTOMATIC_RETRY", stage=stage,
                           error_class=type(exc).__name__, error=str(exc)), stream, ensure_ascii=False)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--scoring-done-sha256", required=True)
    parser.add_argument("--old-private-root", type=Path)
    parser.add_argument("--old-public-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = verify(args.private_root, args.public_root, scoring_done_sha256=args.scoring_done_sha256,
                    old_private_root=args.old_private_root, old_public_root=args.old_public_root, output=args.output)
    print(json.dumps({k: result[k] for k in ("status", "comparisons", "failure_count", "new_shared_fits", "model_forwards")}))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status="HALT_RECOMPUTATION", error_class=type(exc).__name__)))
        raise SystemExit(1)
