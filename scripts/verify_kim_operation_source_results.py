"""Independent saved-array recomputation: stdlib + NumPy, no production imports.

No model loading/forward or fitting. The explicit scoring-DONE SHA and all local
freeze/receipt/artifact bindings are checked before any numerical NPZ decoding.
Remote publication is not re-queried: its saved attestation is hash-checked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import struct

import numpy as np

WINDOWS = {"full": (0, 20), "near": (0, 2), "middle": (2, 8), "far": (8, 20)}
SEEDS = (42, 3407)
FUNCTIONS = ("HOLD", "ANCHORED_OLS", "ANCHORED_QUADRATIC")
REFERENCES = ("RIDGE_H", "ET_H", "MLP_H", "GRU_H", *FUNCTIONS)
RISK_KEYS = ("mae", "mse", "mape", "bias", "level_mse", "residual_mse", "cross_term")
ATOL, RTOL = 1e-10, 1e-9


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


def raw_key(unit):
    key = unit["family"] + "_" + unit["information"]
    return key + "_SEED" + str(unit["seed"]) if unit["family"] in ("MLP", "GRU") else key


def registered_units():
    settings = (("RIDGE", 2024, 7), ("ET", 2024, 5), ("MLP", 42, 3),
                ("MLP", 3407, 3), ("GRU", 42, 3), ("GRU", 3407, 3))
    return [dict(unit=f"U{i+1:03d}", fold=fold, information=info, family=fam,
                 seed=seed, expected_fits=nfit)
            for i, (fold, info, fam, seed, nfit) in enumerate(
                (f, inf, fam, s, n) for f in range(3) for inf in ("H", "HDI") for fam, s, n in settings)]


def provenance(private_root, public_root, scoring_done_sha256):
    """Only JSON and opaque SHA reads; no NPZ array opened by this function."""
    p, u = Path(private_root), Path(public_root)
    done_path = u / "SCORING_DONE.json"
    if sha(done_path) != scoring_done_sha256:
        raise ValueError("EXPLICIT_COMPLETED_SCORING_SHA_REQUIRED")
    done, results = read(done_path), read(u / "BASELINE_RESULTS.json")
    if (done.get("status") != "COMPLETE_SOURCE_OOF_SCORING"
            or done.get("public_results_sha256") != sha(u / "BASELINE_RESULTS.json")
            or results.get("schema") != "KIM_SOURCE_BASELINE_RESULTS_V1"):
        raise ValueError("COMPLETED_SCORING_RESULTS_BINDING")
    lock, public_lock, freeze = read(p / "LOCK.json"), read(u / "EXECUTION_LOCK.json"), read(u / "PREDICTION_FREEZE.json")
    if (public_lock.get("private_lock_sha256") != sha(p / "LOCK.json")
            or freeze.get("private_lock_sha256") != sha(p / "LOCK.json")
            or freeze.get("public_execution_lock_sha256") != sha(u / "EXECUTION_LOCK.json")
            or freeze.get("status") != "ALL_36_GRIDS_FROZEN_NOT_SCORED"
            or freeze.get("completed_final_units") != 36 or freeze.get("completed_shared_fits") != 144
            or freeze.get("heldout_target_decodes_for_scoring") != 0):
        raise ValueError("ALL_36_LOCAL_PREDICTION_BARRIER_REQUIRED")
    attest = read(u / "PUBLICATION_ATTESTATION.json")
    publication = done.get("publication", {})
    if (attest.get("status") != "VERIFIED_BARRIER_PUBLICATION"
            or attest.get("prediction_freeze_sha256") != sha(u / "PREDICTION_FREEZE.json")
            or attest.get("execution_lock_sha256") != sha(u / "EXECUTION_LOCK.json")
            or publication.get("publication_attestation_sha256") != sha(u / "PUBLICATION_ATTESTATION.json")
            or publication.get("prediction_freeze_sha256") != sha(u / "PREDICTION_FREEZE.json")
            or publication.get("barrier_commit") != attest.get("barrier_commit")):
        raise ValueError("SAVED_PUBLICATION_ATTESTATION_BINDING")
    if lock.get("units") != registered_units():
        raise ValueError("INDEPENDENT_REGISTERED_36_UNIT_LIST_MISMATCH")
    cases = lock["cases"]
    if len(cases) != 72 or len({c["uid"] for c in cases}) != 72 or len({c["group"] for c in cases}) != 24:
        raise ValueError("INDEPENDENT_CASE_COHORT_NOT_72_24")
    for group in {c["group"] for c in cases}:
        rows = [c for c in cases if c["group"] == group]
        if (len(rows) != 3 or len({(c["fold"], c["first_category"], c["order"]) for c in rows}) != 1
                or {c["rep"] for c in rows} != {1, 2, 3}):
            raise ValueError("INDEPENDENT_CASE_GROUP_ROLE_MISMATCH")
    product_root = Path(lock["product_root"])
    if (sha(product_root / "CASES.json") != lock["cases_sha256"]
            or sha(product_root / "PRODUCTS_COMPLETION.json") != lock["completion_sha256"]):
        raise ValueError("SOURCE_PRODUCT_METADATA_HASH_MISMATCH")
    for c in cases:
        for field, checksum in (("prefix_input_path", "input_sha256"), ("target_path", "target_sha256")):
            if sha(safe(product_root, c[field])) != c[checksum]:
                raise ValueError("SOURCE_PRODUCT_OPAQUE_HASH_MISMATCH")
    if set(freeze.get("grid_sha256", {})) != {x["unit"] for x in lock["units"]}:
        raise ValueError("MISSING_OR_EXTRA_FROZEN_GRIDS")
    totals = dict(shared_fit_attempts=0, completed_shared_fits=0, scaler_fits=0,
                  sklearn_fits=0, neural_trainings=0, optimizer_updates=0, completed_epochs=0)
    for unit in lock["units"]:
        name = unit["unit"]
        d, rp = p / "units" / name, u / "units" / (name + ".json")
        receipt, private_done = read(rp), read(d / "DONE.json")
        if ((d / "FAILURE.json").exists() or private_done.get("status") != "COMPLETE"
                or receipt.get("status") != "COMPLETE" or receipt.get("unit_spec") != unit
                or private_done.get("unit_spec") != unit
                or receipt.get("private_done_sha256") != sha(d / "DONE.json")
                or receipt.get("private_lock_sha256") != sha(p / "LOCK.json")
                or freeze["unit_receipt_sha256"].get(name) != sha(rp)
                or freeze["grid_sha256"][name] != sha(d / "PREDICTIONS.npz")
                or receipt.get("predictions_sha256") != sha(d / "PREDICTIONS.npz")):
            raise ValueError("UNIT_COMPLETION_OR_FREEZE_HASH_MISMATCH")
        for rel, expected in private_done["artifacts"].items():
            if sha(safe(d, rel)) != expected:
                raise ValueError("UNIT_SAVED_ARTIFACT_HASH_MISMATCH")
        ledger = read(d / "FIT_LEDGER.json")
        expected_tags = ([f"C{ci}_I{j}" for ci in range(3 if unit["family"] == "RIDGE" else 2) for j in range(2)]
                         if unit["family"] in ("RIDGE", "ET") else ["I0", "I1"]) + ["FINAL"]
        if ([j.get("job") for j in ledger] != expected_tags
                or {x.name for x in (d / "fits").iterdir() if x.is_dir()} != set(expected_tags)
                or len(ledger) != unit["expected_fits"]):
            raise ValueError("INDEPENDENT_FIT_LEDGER_BUDGET_MISMATCH")
        updates = epochs = 0
        for job in ledger:
            fit_path = d / "fits" / job["job"] / "FIT_DONE.json"
            fit = read(fit_path)
            if (job.get("status") != "COMPLETE" or job.get("fit_done_sha256") != sha(fit_path)
                    or job.get("result") != fit or fit.get("family") != unit["family"]
                    or fit.get("information") != unit["information"] or fit.get("seed") != unit["seed"]
                    or fit.get("exact_checkpoint_replay") is not True or fit.get("maximum_replay_difference") != 0.):
                raise ValueError("INDEPENDENT_FIT_IDENTITY_MISMATCH")
            if any(type(fit.get(k)) is not int or fit[k] != 1 for k in
                   ("shared_predictor_fit_attempts", "completed_shared_predictor_fits", "scaler_fits")):
                raise ValueError("INDEPENDENT_PER_FIT_COUNTER_MISMATCH")
            if any(type(fit.get(k)) is not int or fit[k] < 0 for k in ("optimizer_updates", "completed_epochs")):
                raise ValueError("INDEPENDENT_TRAINING_COUNT_INVALID")
            if unit["family"] in ("MLP", "GRU"):
                initial = lock["initializations"][f"{unit['family']}_{unit['seed']}"]
                if (fit.get("parameter_count") != initial["parameter_count"]
                        or fit.get("initial_state_sha256") != initial["complete_initial_state_sha256"]):
                    raise ValueError("INDEPENDENT_NEURAL_INITIALIZATION_DRIFT")
            elif fit["optimizer_updates"] != 0 or fit["completed_epochs"] != 0:
                raise ValueError("INDEPENDENT_CLASSICAL_UPDATE_COUNT_INVALID")
            nfit = 48 if job["job"] == "FINAL" else 24
            if fit.get("fitting_cells") != nfit or fit.get("fitting_groups") != nfit // 3:
                raise ValueError("INDEPENDENT_FIT_CELL_GROUP_SUPPORT_MISMATCH")
            totals["shared_fit_attempts"] += 1
            totals["completed_shared_fits"] += 1
            totals["scaler_fits"] += 1
            totals["neural_trainings" if unit["family"] in ("MLP", "GRU") else "sklearn_fits"] += 1
            updates += fit["optimizer_updates"]
            epochs += fit["completed_epochs"]
        if updates != receipt["optimizer_updates"] or epochs != receipt["completed_epochs"]:
            raise ValueError("INDEPENDENT_UNIT_OPTIMIZER_ACCOUNTING_MISMATCH")
        totals["optimizer_updates"] += updates
        totals["completed_epochs"] += epochs
    if (totals["completed_shared_fits"], totals["sklearn_fits"], totals["neural_trainings"], totals["scaler_fits"]) != (144, 72, 72, 144):
        raise ValueError("INDEPENDENT_TOTAL_FIT_BUDGET_MISMATCH")
    score_dir = p / "scoring"
    private_score_done = read(score_dir / "DONE.json")
    if private_score_done.get("public_results_sha256") != sha(u / "BASELINE_RESULTS.json"):
        raise ValueError("PRIVATE_SCORING_DONE_BINDING")
    for rel, expected in private_score_done["private_outputs"].items():
        if sha(safe(score_dir, rel)) != expected:
            raise ValueError("PRIVATE_SCORING_OUTPUT_HASH_MISMATCH")
    function_freeze = read(u / "FUNCTION_PREDICTION_FREEZE.json")
    if (function_freeze.get("status") != "PREFIX_ONLY_FUNCTION_GRIDS_FROZEN_BEFORE_SCORE_LABELS"
            or function_freeze.get("private_lock_sha256") != sha(p / "LOCK.json")
            or function_freeze.get("function_grid_sha256") != sha(score_dir / "FUNCTION_GRIDS.npz")
            or function_freeze.get("function_ledger_sha256") != sha(score_dir / "FUNCTION_LEDGER.json")
            or function_freeze.get("analytic_estimation_attempts") != 144
            or function_freeze.get("future_labels_used") != 0):
        raise ValueError("PREFIX_FUNCTION_FREEZE_BINDING")
    return lock, results, totals


def saved_arrays(lock, private_root):
    """Assemble the actual per-unit grids and separately saved cell targets."""
    p, cases = Path(private_root), lock["cases"]
    lookup = {c["uid"]: i for i, c in enumerate(cases)}
    grids = {}
    for unit in lock["units"]:
        d = p / "units" / unit["unit"]
        held = read(d / "HELDOUT_CASES.json")
        expected = [{k: c[k] for k in ("uid", "group", "first_category", "fold", "rep", "order")}
                    for c in cases if c["fold"] == unit["fold"]]
        if held != expected:
            raise ValueError("INDEPENDENT_HELDOUT_ROW_MAPPING_MISMATCH")
        with np.load(d / "PREDICTIONS.npz", allow_pickle=False) as pack:
            if set(pack.files) != {"prediction_Ah"}:
                raise ValueError("INDEPENDENT_GRID_KEYS")
            pred = np.asarray(pack["prediction_Ah"], dtype=np.float64)
        if pred.shape != (len(held), 20) or not np.isfinite(pred).all():
            raise ValueError("INDEPENDENT_GRID_SHAPE_OR_VALUES")
        indices = [lookup[c["uid"]] for c in held]
        out = grids.setdefault(raw_key(unit), np.full((len(cases), 20), np.nan))
        if np.isfinite(out[indices]).any():
            raise ValueError("DUPLICATE_INDEPENDENT_OOF_ASSIGNMENT")
        out[indices] = pred
    with np.load(p / "scoring/FUNCTION_GRIDS.npz", allow_pickle=False) as pack:
        if set(pack.files) != set(FUNCTIONS):
            raise ValueError("INDEPENDENT_FUNCTION_GRID_KEYS")
        for name in FUNCTIONS:
            grids[name] = np.asarray(pack[name], dtype=np.float64)
    if any(x.shape != (len(cases), 20) or not np.isfinite(x).all() for x in grids.values()):
        raise ValueError("INDEPENDENT_COMPLETE_OOF_GRID_REQUIRED")
    ys, masks = [], []
    for c in cases:
        with np.load(safe(Path(lock["product_root"]), c["target_path"]), allow_pickle=False) as pack:
            if set(pack.files) != {"capacity_Ah", "mask"}:
                raise ValueError("INDEPENDENT_TARGET_PRODUCT_KEYS")
            yy, mm = np.asarray(pack["capacity_Ah"], dtype=np.float64), np.asarray(pack["mask"])
        if yy.shape != (1, 20) or mm.shape != yy.shape or mm.dtype != np.bool_:
            raise ValueError("INDEPENDENT_TARGET_PRODUCT_SHAPE")
        if not np.isfinite(yy[mm]).all() or (yy[mm] <= 0).any():
            raise ValueError("INDEPENDENT_INVALID_SUPPORTED_TARGET")
        ys.append(yy)
        masks.append(mm)
    return grids, np.concatenate(ys), np.concatenate(masks)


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


def aggregate(risks, cases, window, selected=None):
    selected = np.arange(len(cases)) if selected is None else np.asarray(selected, dtype=int)
    data = risks[window]
    members = defaultdict(list)
    for i in selected:
        members[cases[int(i)]["group"]].append(int(i))
    group_means = {key: [] for key in RISK_KEYS}
    shape_mse, supported_groups, shape_groups = [], 0, 0
    for group in sorted(members):
        idx = np.array(members[group])
        good = idx[data["support"][idx] > 0]
        shaped = idx[data["shape_support"][idx] > 0]
        supported_groups += int(len(good) > 0)
        shape_groups += int(len(shaped) > 0)
        for key in RISK_KEYS:
            group_means[key].append(finite_mean(data[key][idx]))
        shape_mse.append(finite_mean(data["mse"][shaped]))
    def means(key):
        return finite_mean([np.nan if v is None else v for v in group_means[key]])
    mse = means("mse")
    return dict(window=window, unit="Ah", mape_unit="percent",
                registered_cells=len(selected), supported_cells=int((data["support"][selected] > 0).sum()),
                registered_groups=len(members), supported_groups=supported_groups,
                scored_points=int(data["support"][selected].sum()), mae=means("mae"), mse=mse,
                rmse=None if mse is None else math.sqrt(mse), mape=means("mape"), bias=means("bias"),
                shape=dict(supported_cells=int((data["shape_support"][selected] > 0).sum()),
                           supported_groups=shape_groups, scored_points=int(data["shape_support"][selected].sum()),
                           mse=finite_mean([np.nan if v is None else v for v in shape_mse]),
                           level_mse=means("level_mse"), residual_mse=means("residual_mse"), cross_term=means("cross_term")))


_BOOT_COUNTS = {}


def paired(new, base, cases, window, nboot=10000, selected=None):
    a, b = new[window], base[window]
    if not np.array_equal(a["support"], b["support"]):
        raise ValueError("INDEPENDENT_COMPARISON_SUPPORT_MISMATCH")
    idx = np.arange(len(cases)) if selected is None else np.asarray(selected, dtype=int)
    good = idx[a["support"][idx] > 0]
    groups = sorted({cases[int(i)]["group"] for i in good})
    group_new, group_base = [], []
    for group in groups:
        members = [int(i) for i in good if cases[int(i)]["group"] == group]
        group_new.append(float(a["mae"][members].mean()))
        group_base.append(float(b["mae"][members].mean()))
    na, ba = finite_mean(group_new), finite_mean(group_base)
    gains = np.asarray(group_base) - np.asarray(group_new)
    mean_gain = finite_mean(gains)
    ci = None
    if groups:
        key = (len(groups), nboot)
        if key not in _BOOT_COUNTS:
            draws = np.random.default_rng(2024).integers(len(groups), size=(nboot, len(groups)))
            offsets = np.arange(nboot)[:, None] * len(groups)
            counts = np.bincount((draws + offsets).ravel(), minlength=nboot * len(groups)).reshape(nboot, len(groups))
            _BOOT_COUNTS[key] = counts
        samples = _BOOT_COUNTS[key] @ gains / len(groups)
        ci = np.quantile(samples, [.025, .975], method="linear").tolist()
    return dict(window=window, registered_cells=len(idx), paired_cells=len(good), paired_groups=len(groups),
                scored_points=int(a["support"][good].sum()), new_mae=na, baseline_mae=ba,
                absolute_gain=mean_gain, relative_gain_percent=None if ba is None or ba == 0 else 100 * mean_gain / ba,
                improved_cells=int((a["mae"][good] < b["mae"][good]).sum()),
                worsened_cells=int((a["mae"][good] > b["mae"][good]).sum()),
                improved_cell_fraction=None if not len(good) else float((a["mae"][good] < b["mae"][good]).mean()),
                improved_group_fraction=None if not groups else float((gains > 0).mean()),
                absolute_gain_ci95=ci, bootstrap_seed=2024, bootstrap_resamples=nboot)


def summaries(risks, cases):
    out = {"windows": {w: aggregate(risks, cases, w) for w in WINDOWS}}
    for field, label in (("fold", "by_fold"), ("first_category", "by_first_category")):
        out[label] = {str(value): {w: aggregate(risks, cases, w,
                     [i for i, c in enumerate(cases) if c[field] == value]) for w in WINDOWS}
                      for value in sorted({c[field] for c in cases})}
    return out


def comparison(new, base, cases, nboot, strata=False):
    out = {"windows": {w: paired(new, base, cases, w, nboot) for w in WINDOWS}}
    if strata:
        for field, label in (("fold", "by_fold"), ("first_category", "by_first_category")):
            out[label] = {str(value): {w: paired(new, base, cases, w, nboot,
                           [i for i, c in enumerate(cases) if c[field] == value]) for w in WINDOWS}
                          for value in sorted({c[field] for c in cases})}
    return out


def independent_gate(risks, cases, nboot):
    refs = {k: aggregate(risks[k], cases, "full")["mae"] for k in REFERENCES}
    if any(v is None for v in refs.values()):
        raise ValueError("INDEPENDENT_PRIMARY_CONTROL_SUPPORT_MISSING")
    best = min(REFERENCES, key=lambda name: (refs[name], REFERENCES.index(name)))
    main = comparison(risks["GRU_HDI"], risks[best], cases, nboot, True)
    full = main["windows"]["full"]
    conditions = dict(main_relative_gain_at_least_2_percent=None if full["relative_gain_percent"] is None else full["relative_gain_percent"] >= 2,
                      main_favorable_folds_at_least_2_of_3=sum(p["full"]["absolute_gain"] is not None and p["full"]["absolute_gain"] > 0
                                                             for p in main["by_fold"].values()) >= 2,
                      main_improved_cell_fraction_at_least_55_percent=full["improved_cell_fraction"] is not None and full["improved_cell_fraction"] >= .55,
                      main_group_ci95_lower_above_zero=full["absolute_gain_ci95"] is not None and full["absolute_gain_ci95"][0] > 0)
    seeds = {}
    for seed in SEEDS:
        pair = comparison(risks[f"GRU_HDI_SEED{seed}"], risks[f"GRU_H_SEED{seed}"], cases, nboot)
        seeds[str(seed)] = pair
        f, n = pair["windows"]["full"], pair["windows"]["near"]
        conditions[f"seed_{seed}_DI_full_gain_positive"] = f["absolute_gain"] is not None and f["absolute_gain"] > 0
        conditions[f"seed_{seed}_DI_near_worsening_at_most_5_percent"] = (
            None if n["baseline_mae"] is None or n["baseline_mae"] == 0 else n["new_mae"] <= 1.05 * n["baseline_mae"])
    decision = ("PASS_GRU_HDI_MECHANISM_CANDIDATE_ONLY" if all(v is True for v in conditions.values()) else
                "INCONCLUSIVE_ZERO_REFERENCE_RISK" if any(v is None for v in conditions.values()) else "STOP_GRU_HDI_CANDIDATE")
    return dict(decision=decision, conditions=conditions, strongest_H_reference=best,
                H_reference_group_equal_MAE_Ah=refs, main_paired_comparison=main, same_seed_GRU_DI_pairs=seeds)


def calculate_expected(grids, target, mask, cases, units=(), nboot=10000):
    expected_keys = {f"{f}_{i}" + (f"_SEED{s}" if f in ("MLP", "GRU") else "")
                     for f in ("RIDGE", "ET", "MLP", "GRU") for i in ("H", "HDI")
                     for s in (SEEDS if f in ("MLP", "GRU") else (2024,))} | set(FUNCTIONS)
    if set(grids) != expected_keys:
        raise ValueError("INDEPENDENT_15_RAW_GRID_SET_REQUIRED")
    risks = {key: error_risks(value, target, mask) for key, value in grids.items()}
    for family in ("MLP", "GRU"):
        for info in ("H", "HDI"):
            risks[f"{family}_{info}"] = mean_seed_risks(risks[f"{family}_{info}_SEED42"], risks[f"{family}_{info}_SEED3407"])
    result = dict(metric_unit="Ah", MAPE_unit="percent", bootstrap_seed=2024, bootstrap_resamples=nboot,
                  models={key: summaries(value, cases) for key, value in risks.items()},
                  diagnostic_increment={f: comparison(risks[f"{f}_HDI"], risks[f"{f}_H"], cases, nboot, True)
                                        for f in ("RIDGE", "ET", "MLP", "GRU")},
                  same_information_recurrence_vs_direct={f"GRU_{i}_vs_{f}_{i}": comparison(risks[f"GRU_{i}"], risks[f"{f}_{i}"], cases, nboot, True)
                                                         for i in ("H", "HDI") for f in ("MLP", "ET", "RIDGE")},
                  shared_vs_history_function={f"{f}_{i}_vs_{fn}": comparison(risks[f"{f}_{i}"], risks[fn], cases, nboot)
                                              for f in ("RIDGE", "ET", "MLP", "GRU") for i in ("H", "HDI") for fn in FUNCTIONS},
                  gate=independent_gate(risks, cases, nboot),
                  unit_metrics={u["unit"]: {"unit_spec": u, "windows": {
                      w: aggregate(risks[raw_key(u)], cases, w, [i for i, c in enumerate(cases) if c["fold"] == u["fold"]])
                      for w in WINDOWS}} for u in units})
    return result, risks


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


def compare_private_rows(audit, saved, risks, cases, target, mask):
    index = {c["uid"]: i for i, c in enumerate(cases)}
    for name, windows in risks.items():
        for window, values in windows.items():
            rows = saved.get(name, {}).get(window, [])
            if len(rows) != len(cases) or len({r["uid"] for r in rows}) != len(cases):
                raise ValueError("INDEPENDENT_PRIVATE_METRIC_ROWS_MISSING")
            for r in rows:
                if r["uid"] not in index:
                    raise ValueError("INDEPENDENT_PRIVATE_METRIC_COHORT_MISMATCH")
                i = index[r["uid"]]
                lo, hi = WINDOWS[window]
                positions = (np.flatnonzero(mask[i, lo:hi]) + lo + 1).tolist()
                fingerprint = hashlib.sha256(b"".join(struct.pack("<q", s) for s in positions)
                    + b"".join(struct.pack("<d", target[i, s-1]) for s in positions)).hexdigest()
                expected = {key: (None if np.isnan(values[key][i]) else float(values[key][i])) for key in RISK_KEYS}
                expected.update(support=int(values["support"][i]), shape_support=int(values["shape_support"][i]),
                                rmse=None if np.isnan(values["mse"][i]) else math.sqrt(values["mse"][i]),
                                support_slots=positions, target_sha256=fingerprint,
                                group=cases[i]["group"], fold=cases[i]["fold"],
                                first_category=cases[i]["first_category"], window=window, unit="Ah")
                if name in ("MLP_H", "MLP_HDI", "GRU_H", "GRU_HDI"):
                    expected.update(seeds=[42, 3407], seed_count=2)
                # Anonymous array row index only: never emit uid or individual values.
                audit.compare(expected, r, f"private_metrics/{name}/{window}/row{i}")


def verify(private_root, public_root, *, scoring_done_sha256, output=None):
    p, u = Path(private_root).resolve(), Path(public_root).resolve()
    lock, actual, accounting = provenance(p, u, scoring_done_sha256)
    grids, target, mask = saved_arrays(lock, p)
    expected, risks = calculate_expected(grids, target, mask, lock["cases"], lock["units"], nboot=10000)
    if set(actual.get("models", {})) != set(expected["models"]) or set(actual.get("unit_metrics", {})) != set(expected["unit_metrics"]):
        raise ValueError("INDEPENDENT_REGISTERED_PUBLIC_MODEL_OR_UNIT_SET_MISMATCH")
    expected.update(schema="KIM_SOURCE_BASELINE_RESULTS_V1", status="SCORED_SOURCE_OOF",
                    seed_reduction="mean_cell_risk_before_group_aggregation_not_prediction_ensemble",
                    formal_fit_accounting=accounting, scorer_shared_model_fits=0,
                    scorer_model_forwards=0, scorer_optimizer_updates=0, sealed_or_outer_evaluations=0)
    audit = ComparisonAudit()
    audit.compare(expected, actual)
    compare_private_rows(audit, read(p / "scoring/ALL_CELL_METRICS.json"), risks, lock["cases"], target, mask)
    identities = []
    for windows in risks.values():
        for values in windows.values():
            good = values["shape_support"] > 0
            if good.any():
                identities.append(float(np.max(np.abs(values["mse"][good] - values["level_mse"][good]
                    - values["residual_mse"][good] - values["cross_term"][good]))))
    result = dict(status="PASS" if not audit.failures else "FAIL_RECOMPUTATION",
                  schema="KIM_INDEPENDENT_SAVED_ARRAY_RECOMPUTATION_V1", atol=ATOL, rtol=RTOL,
                  comparisons=audit.compared, failure_count=len(audit.failures), failures=audit.failures,
                  maximum_absolute_numeric_difference=audit.max_absolute_numeric_difference,
                  maximum_shape_identity_difference=max(identities, default=0.),
                  registered_cells=len(lock["cases"]), raw_grids=len(grids), evaluated_models=len(risks),
                  windows=list(WINDOWS), final_units=len(lock["units"]), formal_fit_accounting=accounting,
                  scoring_done_sha256=scoring_done_sha256, public_results_sha256=sha(u / "BASELINE_RESULTS.json"),
                  verifier_sha256=sha(__file__), python=platform.python_version(), numpy=np.__version__,
                  new_shared_fits=0, new_analytic_estimations=0, model_forwards=0, optimizer_updates=0,
                  private_scored_pack_used_as_error_source=False,
                  original_sensor_or_diagnostic_records_decoded=0, weight_deserializations=0,
                  opaque_checkpoint_hash_verification=True, remote_publication_reverified=False,
                  scope="saved_per_unit_predictions_and_cell_target_recalculation_not_model_or_online_replay")
    output = u / "INDEPENDENT_RECOMPUTATION.json" if output is None else Path(output)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--scoring-done-sha256", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = verify(args.private_root, args.public_root, scoring_done_sha256=args.scoring_done_sha256, output=args.output)
    print(json.dumps({key: result[key] for key in ("status", "comparisons", "failure_count", "new_shared_fits", "model_forwards")}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "HALT_RECOMPUTATION", "error_class": type(exc).__name__}))
        raise SystemExit(1)
