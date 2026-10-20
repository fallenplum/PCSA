"""Independent NumPy replay of a COMPLETE C-v1 source-only qualification.

Reads saved predictions, receipts and execution ledgers only after the frozen
32-neural/20-Ridge/8-functional completion barrier. Never imports the training
runner or torch; never creates a predictor, fits, forwards, or updates weights.
Dense predictions, targets and battery identities remain in the private cache.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
NEURAL_ARMS = ("BS_MLP", "SOH_TCN", "SOH_TRANSFORMER", "FITS_CORE")
FUNCTIONAL_ARMS = ("ANCHOR_HOLD", "ANCHORED_OLS")
ARMS = (*FUNCTIONAL_ARMS, "RIDGE", *NEURAL_ARMS)
SEEDS = (42, 3407)
ALPHAS = (1e-4, 1e-2, 1., 100., 1e4)
SCOPE = "SUPPLIED_RECORD_CAPACITY_C_V1_SOURCE_ONLY"
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150),
           "100_200": (100, 200), "100_300": (100, 300),
           "100_500": (100, 500), "500_5000": (500, 5000),
           **{f"tau{t}": (99 + t, 100 + t) for t in (50, 100, 200, 400)}}
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse", "residual_mse",
           "cross_term", "negative_prediction_fraction")
PREDICTION_KEYS = {"queries", "prediction", "target", "mask", "original_target_mask",
                   "ids", "domains", "anchor_encoded", "query_positions"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def jwrite(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(clean(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csvwrite(path, rows):
    if not rows:
        raise RuntimeError("EMPTY_REQUIRED_INDEPENDENT_TABLE")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(clean(rows))


def assert_same(actual, expected, context="root", atol=1e-11, rtol=2e-10):
    """Strict structural equality with a small float-only recomputation tolerance."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual) != set(expected):
            raise RuntimeError(f"RECOMPUTATION_KEYS_MISMATCH:{context}")
        for key in actual:
            assert_same(actual[key], expected[key], f"{context}.{key}", atol, rtol)
        return
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            raise RuntimeError(f"RECOMPUTATION_LENGTH_MISMATCH:{context}")
        for index, (a, b) in enumerate(zip(actual, expected)):
            assert_same(a, b, f"{context}[{index}]", atol, rtol)
        return
    if actual is None or expected is None or isinstance(actual, (str, bool)) or isinstance(expected, (str, bool)):
        if actual != expected:
            raise RuntimeError(f"RECOMPUTATION_VALUE_MISMATCH:{context}")
        return
    if isinstance(actual, (int, np.integer)) and isinstance(expected, (int, np.integer)):
        if int(actual) != int(expected):
            raise RuntimeError(f"RECOMPUTATION_COUNT_MISMATCH:{context}")
        return
    if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
        raise RuntimeError(f"NONFINITE_RECOMPUTATION_COMPARISON:{context}")
    if not math.isclose(float(actual), float(expected), rel_tol=rtol, abs_tol=atol):
        raise RuntimeError(f"RECOMPUTATION_NUMBER_MISMATCH:{context}")


def independent_metrics(values):
    """Real-capacity, per-battery MSE identity, then battery/domain equal means.

    Every window uses the same battery's full-future mean error b. Consequently
    MSE_window = b^2 + mean((e-b)^2)_window + 2*b*mean(e-b)_window.
    RMSE is averaged per battery; it is not sqrt of the averaged MSE.
    """
    prediction, target = np.asarray(values["prediction"]), np.asarray(values["target"])
    original = np.asarray(values["original_target_mask"])
    n = len(values["ids"])
    if prediction.shape != (n, 5000) or target.shape != (n, 5000) or original.shape != (n, 5000):
        raise RuntimeError("INVALID_DENSE_VALIDATION_SHAPE")
    if original.dtype != bool or values["mask"].dtype != bool:
        raise RuntimeError("VALIDATION_MASK_MUST_BE_BOOLEAN")
    # Retain registered multiplication at the >.01 support boundary: dividing
    # by five need not give bit-identical floating-point boundary decisions.
    real_target = target.astype(np.float64) * 0.2 + 0.8
    if not np.isfinite(target[original]).all():
        raise RuntimeError("NONFINITE_ORIGINALLY_SUPPORTED_TARGET")
    valid = original & (real_target > 0.01)
    valid[:, :100] = False
    if not np.array_equal(valid, values["mask"]):
        raise RuntimeError("SAVED_SCORING_MASK_DIFFERS_FROM_FROZEN_RULE")
    if not np.isfinite(prediction[valid]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_SAVED_PREDICTION")
    errors = (prediction.astype(np.float64) - target.astype(np.float64)) * 0.2
    rows, max_identity_error = [], 0.0
    for i in range(n):
        full_support = valid[i]
        b = float(np.mean(errors[i, full_support])) if full_support.any() else None
        for horizon, (start, stop) in WINDOWS.items():
            selected = valid[i, start:stop]
            count = int(np.count_nonzero(selected))
            row = {"battery_id": str(values["ids"][i]), "domain": str(values["domains"][i]),
                   "horizon": horizon, "support": count}
            if count:
                error = errors[i, start:stop][selected]
                residual = error - b
                truth = real_target[i, start:stop][selected]
                real_prediction = prediction[i, start:stop][selected].astype(np.float64) * .2 + .8
                mse = float(np.mean(error * error))
                level = b * b
                shape = float(np.mean(residual * residual))
                cross = float(2 * b * np.mean(residual))
                identity_error = abs(mse - level - shape - cross)
                max_identity_error = max(max_identity_error, identity_error)
                if identity_error > 1e-10 * max(1.0, abs(mse), abs(level), abs(shape), abs(cross)):
                    raise RuntimeError("PER_BATTERY_WINDOW_MSE_DECOMPOSITION_FAILED")
                row.update(mape=float(np.mean(np.abs(error) / np.abs(truth))) * 100,
                           mae=float(np.mean(np.abs(error))), rmse=math.sqrt(mse),
                           bias=float(np.mean(error)), mse=mse, level_mse=level,
                           residual_mse=shape, cross_term=cross,
                           negative_prediction_fraction=float(np.mean(real_prediction < 0)))
            rows.append(row)
    summary = {}
    for horizon in WINDOWS:
        present = [r for r in rows if r["horizon"] == horizon and r["support"] > 0]
        domains = {}
        for domain in sorted({r["domain"] for r in present}):
            group = [r for r in present if r["domain"] == domain]
            domains[domain] = {"batteries": len(group), "points": sum(r["support"] for r in group),
                               **{m: float(np.mean([r[m] for r in group])) for m in METRICS}}
        summary[horizon] = {"batteries": len(present), "unsupported_batteries": n - len(present),
                            "points": sum(r["support"] for r in present), "domains": len(domains),
                            "by_domain": domains,
                            **{m: float(np.mean([v[m] for v in domains.values()])) if domains else None
                               for m in METRICS}}
    return summary, rows, valid, max_identity_error


def verify_prediction_archive(values, expected_grid, expected_count):
    if set(values) != PREDICTION_KEYS:
        raise RuntimeError("UNEXPECTED_SAVED_VALIDATION_ARRAYS")
    n = len(values["ids"])
    if n != expected_count or not n or len(set(values["ids"].astype(str))) != n:
        raise RuntimeError("INVALID_SAVED_VALIDATION_COHORT")
    if values["domains"].shape != (n,) or values["anchor_encoded"].shape != (n,):
        raise RuntimeError("INVALID_SAVED_VALIDATION_IDENTITIES_OR_ANCHOR")
    if values["queries"].shape != (n, 128) or not np.isfinite(values["queries"]).all():
        raise RuntimeError("INVALID_SAVED_QUERY_PREDICTION")
    grid = np.asarray(expected_grid, dtype=np.float32)
    if grid.shape != (128,) or not np.array_equal(values["query_positions"], grid):
        raise RuntimeError("SAVED_QUERY_COORDINATES_CHANGED")
    if grid[0] != 100 or grid[-1] != 4999 or not (np.diff(grid) > 0).all():
        raise RuntimeError("INVALID_FROZEN_QUERY_GRID")
    if values["prediction"].shape != (n, 5000) or not np.isfinite(values["prediction"]).all():
        raise RuntimeError("INVALID_SAVED_DENSE_PREDICTION")
    if not np.array_equal(values["prediction"][:, 99], values["anchor_encoded"]):
        raise RuntimeError("SAVED_HISTORY99_IS_NOT_RECIPIENT_ANCHOR")
    # An independently implemented float64 interpolation verifies the runner's
    # float32 interpolation within a stated 8-epsilon arithmetic error bound.
    future = np.arange(100, 5000, dtype=np.float64)
    largest = 0.0
    for i in range(n):
        expected = np.interp(future, grid.astype(np.float64), values["queries"][i].astype(np.float64))
        observed = values["prediction"][i, 100:].astype(np.float64)
        discrepancy = np.abs(observed - expected)
        tolerance = 8 * np.finfo(np.float32).eps * np.maximum(1., np.abs(expected))
        if (discrepancy > tolerance).any():
            raise RuntimeError("SAVED_QUERY_TO_DENSE_INTERPOLATION_MISMATCH")
        largest = max(largest, float(discrepancy.max()))
    return largest


def cohort_hash(values):
    h = hashlib.sha256()
    for name in ("ids", "domains", "target", "original_target_mask", "mask", "anchor_encoded", "query_positions"):
        a = np.ascontiguousarray(values[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def select_ridge(records):
    selected = {}
    for task in TASKS:
        candidates = [r for r in records if r["kind"] == "RIDGE" and r["task"] == task]
        if len(candidates) != 5 or sorted(r["alpha"] for r in candidates) != list(ALPHAS):
            raise RuntimeError("RIDGE_REQUIRES_ALL_FIVE_REGISTERED_ALPHAS_PER_TASK")
        if any(r["summary"]["full"]["mae"] is None for r in candidates):
            raise RuntimeError("RIDGE_SELECTION_WITHOUT_SUPPORTED_MAE")
        selected[task] = min(candidates, key=lambda r: (r["summary"]["full"]["mae"], r["alpha"]))
    return selected


def aggregate_records(records, ridge_selection):
    """Seed mean within task, then equal tasks; deterministic predictions once."""
    eligible = [r for r in records if r["kind"] != "RIDGE"] + list(ridge_selection.values())
    task_rows, seed_rows, overall = [], [], []
    for arm in ARMS:
        group = [r for r in eligible if r["arm"] == arm]
        for horizon in WINDOWS:
            for task in TASKS:
                units = [r for r in group if r["task"] == task]
                expected = 2 if arm in NEURAL_ARMS else 1
                if len(units) != expected:
                    raise RuntimeError("DETERMINISTIC_REPLICATION_OR_NEURAL_SEED_COUNT_CHANGED")
                if arm in NEURAL_ARMS and {r["seed"] for r in units} != set(SEEDS):
                    raise RuntimeError("NEURAL_SEED_IDENTITIES_CHANGED")
                summaries = [r["summary"][horizon] for r in units]
                for s in summaries[1:]:
                    for key in ("batteries", "points", "domains", "unsupported_batteries"):
                        assert_same(s[key], summaries[0][key], f"same_seed_support.{key}")
                task_rows.append(dict(arm=arm, task=task, horizon=horizon, source_units=len(units),
                                      seed_replicates=expected if arm in NEURAL_ARMS else 0,
                                      batteries=summaries[0]["batteries"], points=summaries[0]["points"],
                                      unsupported_batteries=summaries[0]["unsupported_batteries"],
                                      **{m: float(np.mean([s[m] for s in summaries]))
                                         if all(s[m] is not None for s in summaries) else None for m in METRICS}))
            supported = [r for r in task_rows if r["arm"] == arm and r["horizon"] == horizon and r["mae"] is not None]
            overall.append(dict(arm=arm, horizon=horizon, tasks=len(TASKS), supported_tasks=len(supported),
                                source_units=len(group), independent_seed_count=2 if arm in NEURAL_ARMS else 0,
                                **{m: float(np.mean([r[m] for r in supported])) if supported else None for m in METRICS}))
            if arm in NEURAL_ARMS:
                for seed in SEEDS:
                    selected = [r["summary"][horizon] for r in group if r["seed"] == seed]
                    supported_seed = [s for s in selected if s["mae"] is not None]
                    seed_rows.append(dict(arm=arm, seed=seed, horizon=horizon, tasks=len(selected),
                                          supported_tasks=len(supported_seed),
                                          **{m: float(np.mean([s[m] for s in supported_seed]))
                                             if supported_seed else None for m in METRICS}))
    return overall, task_rows, seed_rows


def check_neural_ledger(receipt, history, attempt, train_count):
    """Audit successful updates and skipped empty batches without replaying data."""
    assert_same(attempt, receipt["attempt"], "attempt_receipt")
    if attempt["formal_fit_attempts"] != 1:
        raise RuntimeError("UNREGISTERED_NEURAL_FIT_ATTEMPT_COUNT")
    for key in ("debug_optimizer_updates", "synthetic_optimizer_updates", "automatic_retries"):
        if attempt[key] != 0:
            raise RuntimeError("EXTRA_UPDATES_OR_RETRIES_NOT_ALLOWED")
    epochs = attempt["completed_epochs"]
    if not isinstance(epochs, int) or not 1 <= epochs <= 40 or len(history) != epochs:
        raise RuntimeError("NEURAL_EPOCH_LEDGER_INVALID")
    if [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise RuntimeError("NEURAL_HISTORY_EPOCH_SEQUENCE_CHANGED")
    max_batches = math.ceil(train_count / 32)
    updates = [0] + [int(r["optimizer_updates"]) for r in history]
    increments = np.diff(updates)
    if ((increments < 0) | (increments > max_batches)).any():
        raise RuntimeError("NEURAL_EPOCH_UPDATE_COUNTS_INVALID")
    skipped = int(attempt["skipped_empty_batches"])
    if skipped < 0 or updates[-1] != epochs * max_batches - skipped:
        raise RuntimeError("NEURAL_UPDATE_EMPTY_BATCH_ACCOUNTING_MISMATCH")
    if attempt["optimizer_updates"] != updates[-1] or attempt["optimizer_step_attempts"] != updates[-1]:
        raise RuntimeError("CPU_FP32_STEP_ATTEMPT_ACCOUNTING_MISMATCH")
    scores = [r["source_validation"]["full"]["mae"] for r in history]
    if not all(s is not None and math.isfinite(float(s)) for s in scores):
        raise RuntimeError("NONFINITE_SOURCE_SELECTION_HISTORY")
    selected_epoch = min(range(len(scores)), key=lambda i: (scores[i], i)) + 1
    if receipt["selected_epoch"] != selected_epoch or receipt["completed_epochs"] != epochs:
        raise RuntimeError("SOURCE_MAE_STRICT_FIRST_MINIMUM_CHECKPOINT_MISMATCH")
    assert_same(receipt["source_validation"]["full"]["mae"], scores[selected_epoch - 1], "selected_mae")
    if epochs < 40 and epochs - selected_epoch != 10:
        raise RuntimeError("EARLY_STOP_PATIENCE10_NOT_FOLLOWED")
    for row in history:
        if row["train_query_labels"] <= 0 or not math.isfinite(float(row["train_query_mse_encoded"])):
            raise RuntimeError("INVALID_SOURCE_TRAIN_LOSS_OR_DENOMINATOR")
        if len(row["shuffle_order_sha256"]) != 64:
            raise RuntimeError("MISSING_EPOCH_SHUFFLE_HASH")
    return {"formal_fit_attempts": 1, "optimizer_updates": updates[-1],
            "optimizer_step_attempts": attempt["optimizer_step_attempts"],
            "skipped_empty_batches": skipped, "completed_epochs": epochs,
            "selected_epoch": selected_epoch}


def check_common_epoch_order(neural_histories):
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            group = [v for v in neural_histories if v["task"] == task and v["seed"] == seed]
            if len(group) != 4 or {r["arm"] for r in group} != set(NEURAL_ARMS):
                raise RuntimeError("COMMON_ORDER_REQUIRES_FOUR_ARMS_PER_TASK_SEED")
            common = min(len(g["history"]) for g in group)
            for epoch in range(common):
                hashes = {g["history"][epoch]["shuffle_order_sha256"] for g in group}
                labels = {g["history"][epoch]["train_query_labels"] for g in group}
                if len(hashes) != 1 or len(labels) != 1:
                    raise RuntimeError("COMMON_EPOCH_DATA_ORDER_OR_LOSS_SUPPORT_CHANGED")
            rows.append(dict(task=task, seed=seed, compared_arms=4, common_epochs=common,
                             shuffle_and_supervision_support_match=True))
    return rows


def completion_gate(public, lock_sha):
    path = Path(public) / "SOURCE_COMPLETION.json"
    if not path.is_file():
        raise RuntimeError("ALL_60_SOURCE_UNITS_MUST_COMPLETE_BEFORE_FINALIZATION")
    done = read(path)
    if done.get("status") != "COMPLETE_SOURCE_ONLY_STOP" or done.get("scope") != SCOPE or done.get("lock_sha256") != lock_sha:
        raise RuntimeError("WRONG_SOURCE_COMPLETION_BARRIER")
    expected = {"neural_fits": 32, "closed_form_fits": 20, "functional_evaluations": 8,
                "inner_evaluations": 0, "outer_evaluations": 0}
    for key, number in expected.items():
        if done.get(key) != number:
            raise RuntimeError("SOURCE_COMPLETION_BUDGET_OR_SEALED_EVALUATION_MISMATCH")
    if len(done.get("source_receipt_sha256", {})) != 60:
        raise RuntimeError("SOURCE_COMPLETION_REQUIRES_60_BOUND_RECEIPTS")
    return done


def registered_units(lock):
    expected_neural = [dict(unit_id=f"{task}__{arm}__seed{seed}", arm=arm, task=task, seed=seed)
                       for task in TASKS for seed in SEEDS for arm in NEURAL_ARMS]
    if lock.get("units") != expected_neural:
        raise RuntimeError("FORMAL_SOURCE_NEURAL_REGISTRY_CHANGED")
    units = [dict(kind="NEURAL", **u) for u in expected_neural]
    for task in TASKS:
        for alpha in ALPHAS:
            label = format(alpha, ".6g").replace(".", "p").replace("-", "m")
            units.append(dict(kind="RIDGE", unit_id=f"{task}__RIDGE__alpha{label}",
                              arm="RIDGE", task=task, alpha=alpha))
        for arm in FUNCTIONAL_ARMS:
            units.append(dict(kind="FUNCTIONAL", unit_id=f"{task}__{arm}", arm=arm, task=task))
    return units


def verify_ridge_support(receipt, values, saved, train_count):
    if set(saved) != {"coefficients", "query_train_support", "query_positions", "alpha"}:
        raise RuntimeError("UNEXPECTED_RIDGE_PARAMETER_ARCHIVE")
    support, coefficients = saved["query_train_support"], saved["coefficients"]
    if support.shape != (128,) or not np.issubdtype(support.dtype, np.integer):
        raise RuntimeError("INVALID_RIDGE_QUERY_TRAIN_SUPPORT")
    if coefficients.shape != (128, 101) or not np.isfinite(coefficients).all():
        raise RuntimeError("INVALID_RIDGE_COEFFICIENTS")
    if (support < 0).any() or (support > train_count).any():
        raise RuntimeError("RIDGE_QUERY_SUPPORT_EXCEEDS_SOURCE_TRAIN")
    if not np.array_equal(saved["query_positions"], values["query_positions"]) or float(saved["alpha"]) != receipt["alpha"]:
        raise RuntimeError("RIDGE_GRID_OR_ALPHA_CHANGED")
    zero = support == 0
    if np.count_nonzero(coefficients[zero]) or not np.array_equal(
        values["queries"][:, zero], np.broadcast_to(values["anchor_encoded"][:, None], values["queries"][:, zero].shape)
    ):
        raise RuntimeError("UNSUPPORTED_RIDGE_QUERY_MUST_USE_ZERO_RESIDUAL_ANCHOR")
    if receipt["fitted_query_nodes"] != int((~zero).sum()) or receipt["unsupported_query_nodes"] != int(zero.sum()):
        raise RuntimeError("RIDGE_SUPPORT_RECEIPT_MISMATCH")
    if receipt.get("closed_form_fits") != 1 or receipt.get("optimizer_updates") != 0:
        raise RuntimeError("RIDGE_FIT_BUDGET_MISMATCH")
    return support


def paired_improvements(private_rows, selected_ridge):
    chosen = {r["unit_id"] for r in selected_ridge.values()}
    groups = defaultdict(list)
    for row in private_rows:
        if row["horizon"] == "full" and row["support"] and (row["arm"] != "RIDGE" or row["unit_id"] in chosen):
            groups[(row["task"], row["domain"], row["battery_id"], row["arm"])].append(row)
    per_cell = {}
    for key, rows in groups.items():
        expected = 2 if key[-1] in NEURAL_ARMS else 1
        if len(rows) != expected:
            raise RuntimeError("PAIRED_BATTERY_SEED_COUNT_CHANGED")
        per_cell[key] = {m: float(np.mean([r[m] for r in rows])) for m in ("mae", "mape")}
    buckets = defaultdict(list)
    for (task, domain, battery, arm), metrics in per_cell.items():
        if arm == "BS_MLP":
            continue
        control = per_cell[(task, domain, battery, "BS_MLP")]
        buckets[(task, domain, arm)].append({m: control[m] - metrics[m] for m in ("mae", "mape")})
    return [dict(task=task, domain=domain, arm=arm, comparator="BS_MLP", paired_batteries=len(rows),
                 improved_mae=sum(r["mae"] > 0 for r in rows), improved_mape=sum(r["mape"] > 0 for r in rows),
                 mean_mae_gain=float(np.mean([r["mae"] for r in rows])),
                 mean_mape_gain_pp=float(np.mean([r["mape"] for r in rows])),
                 seed_pairing="mean_within_same_battery_first_deterministic_once")
            for (task, domain, arm), rows in sorted(buckets.items())]


def finalize(root=ROOT):
    root = Path(root).resolve()
    public = root / "results/autonomous_research_20261020/baselines"
    private = root / ".cache/autonomous_research_20261020/baselines"
    report = root / "report/autonomous_research_20261020"
    lock_path = root / "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
    lock, lock_sha = read(lock_path), sha(lock_path)
    # This gate precedes every receipt/prediction/history read in this function.
    done = completion_gate(public, lock_sha)
    if lock.get("scope") != SCOPE or lock.get("status") != "FROZEN_READY_SOURCE_ONLY_CAPACITY_BASELINES":
        raise RuntimeError("UNEXPECTED_C_ONLY_EXECUTION_LOCK")
    if lock.get("arms") != list(NEURAL_ARMS) or lock.get("seeds") != list(SEEDS) or lock.get("ridge_alphas") != list(ALPHAS):
        raise RuntimeError("REGISTERED_ARMS_SEEDS_OR_ALPHAS_CHANGED")
    if lock.get("inner_evaluations_allowed") != 0 or lock.get("outer_evaluations_allowed") != 0:
        raise RuntimeError("SOURCE_ONLY_SCOPE_REQUIRED")
    for name, digest in lock["source_code_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha(path) != digest:
            raise RuntimeError("FROZEN_FINALIZATION_OR_EXPERIMENT_SOURCE_CHANGED")
    units = registered_units(lock)
    if set(done["source_receipt_sha256"]) != {u["unit_id"] for u in units}:
        raise RuntimeError("COMPLETION_REGISTRY_CHANGED")
    if sha(public / "SOURCE_BASELINE_SUMMARY.csv") != done["summary_sha256"]:
        raise RuntimeError("RUNNER_SUMMARY_CHANGED_AFTER_COMPLETION")
    task_entries = {t["name"]: t for t in lock["tasks"]}
    records, private_rows, unit_rows, domain_rows = [], [], [], []
    neural_histories, ledger_rows, ridge_support_rows, validation_support_rows = [], [], [], []
    input_hashes = {"public/SOURCE_BASELINE_SUMMARY.csv": sha(public / "SOURCE_BASELINE_SUMMARY.csv"),
                    "public/RIDGE_SELECTION.json": sha(public / "RIDGE_SELECTION.json")}
    task_cohorts, task_ridge_support = {}, {}
    identity_error = interpolation_error = 0.0
    for unit in units:
        identifier, task = unit["unit_id"], unit["task"]
        receipt_path = public / identifier / "source_receipt.json"
        if sha(receipt_path) != done["source_receipt_sha256"][identifier]:
            raise RuntimeError("COMPLETED_RECEIPT_HASH_CHANGED")
        receipt = read(receipt_path)
        if receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha or receipt.get("scope") != SCOPE:
            raise RuntimeError("INCOMPLETE_OR_STALE_SOURCE_UNIT")
        for key in ("unit_id", "task", "kind", "arm"):
            if receipt.get(key) != unit[key]:
                raise RuntimeError("RECEIPT_UNIT_IDENTITY_MISMATCH")
        if receipt.get("inner_evaluations") != 0 or receipt.get("outer_evaluations") != 0:
            raise RuntimeError("UNAUTHORIZED_EVALUATION_REPORTED")
        directory = private / identifier
        artifacts = receipt.get("private_artifact_sha256", {})
        if not artifacts:
            raise RuntimeError("MISSING_PRIVATE_ARTIFACT_MANIFEST")
        for name, expected in artifacts.items():
            if Path(name).name != name or sha(directory / name) != expected:
                raise RuntimeError("PRIVATE_ARTIFACT_HASH_MISMATCH")
            input_hashes[f"private/{identifier}/{name}"] = expected
        input_hashes[f"public/{identifier}/source_receipt.json"] = sha(receipt_path)
        prefix = "selected_source_val" if unit["kind"] == "NEURAL" else "source_val"
        prediction_name = f"{prefix}_predictions_labels_masks.npz"
        metric_name = f"{prefix}_metrics.json"
        if prediction_name not in artifacts or metric_name not in artifacts:
            raise RuntimeError("VALIDATION_PREDICTION_OR_METRICS_NOT_RECEIPT_BOUND")
        with np.load(directory / prediction_name, allow_pickle=False) as saved:
            values = {name: saved[name].copy() for name in saved.files}
        interpolation_error = max(interpolation_error, verify_prediction_archive(
            values, lock["query_positions"], task_entries[task]["val"]["count"]))
        signature = cohort_hash(values)
        if task in task_cohorts and task_cohorts[task] != signature:
            raise RuntimeError("MODELS_OR_ALPHAS_USE_DIFFERENT_VALIDATION_SUPPORT")
        first_task = task not in task_cohorts
        task_cohorts[task] = signature
        summary, rows, valid, discrepancy = independent_metrics(values)
        identity_error = max(identity_error, discrepancy)
        registered_metrics = read(directory / metric_name)
        assert_same(summary, registered_metrics["summary"], identifier + ".saved_summary")
        assert_same(rows, registered_metrics["cells"], identifier + ".saved_cells")
        assert_same(summary, receipt["source_validation"], identifier + ".receipt_summary")
        meta = {k: unit[k] for k in ("unit_id", "kind", "arm", "task", "seed", "alpha") if k in unit}
        record = dict(**meta, summary=summary)
        records.append(record)
        private_rows.extend({**meta, **r} for r in rows)
        for horizon, s in summary.items():
            unit_rows.append({**meta, "horizon": horizon, **{k: v for k, v in s.items() if k != "by_domain"}})
            for domain, metrics in s["by_domain"].items():
                domain_rows.append({**meta, "horizon": horizon, "domain": domain, **metrics})
        if first_task:
            indices = np.rint(np.linspace(100, 4999, 128, dtype=np.float64)).astype(np.int64)
            for j, index in enumerate(indices):
                validation_support_rows.append(dict(task=task, query=j, record_index=int(index),
                    original_mask_batteries=int(values["original_target_mask"][:, index].sum()),
                    score_mask_batteries=int(valid[:, index].sum()), cohort_batteries=len(values["ids"])))
        if unit["kind"] == "NEURAL":
            for name in ("attempt.json", "history.json", "replay.json", "selected.pt", "last.pt"):
                if name not in artifacts:
                    raise RuntimeError("NEURAL_LEDGER_OR_CHECKPOINT_NOT_BOUND")
            if receipt["seed"] != unit["seed"]:
                raise RuntimeError("NEURAL_SEED_RECEIPT_CHANGED")
            initial = lock["model_initialization"][task][unit["arm"]][str(unit["seed"])]
            if isinstance(initial, dict):
                initial = initial.get("state_sha256", initial.get("sha256"))
            if receipt["initial_state_sha256"] != initial:
                raise RuntimeError("NEURAL_INITIALIZATION_IDENTITY_CHANGED")
            counts = lock["parameter_counts"][unit["arm"]]
            if receipt["trainable_parameters"] != counts["tensor_elements"] or receipt["trainable_real_degrees"] != counts["real_components"]:
                raise RuntimeError("NEURAL_PARAMETER_COUNT_CHANGED")
            attempt, history, replay = read(directory / "attempt.json"), read(directory / "history.json"), read(directory / "replay.json")
            if replay.get("status") != "PASS" or replay.get("max_query_absolute_difference") != 0 or receipt["checkpoint_replay_max_query_difference"] != 0:
                raise RuntimeError("RUNNER_CHECKPOINT_REPLAY_NOT_EXACT")
            if replay["checkpoint_state_sha256"] != receipt["selected_state_sha256"]:
                raise RuntimeError("SELECTED_STATE_REPLAY_IDENTITY_CHANGED")
            assert_same(summary, replay["source_validation"], identifier + ".replay_summary")
            ledger_rows.append({**meta, **check_neural_ledger(receipt, history, attempt, task_entries[task]["train"]["count"])})
            neural_histories.append({**meta, "history": history})
        elif unit["kind"] == "RIDGE":
            if "selected_ridge.npz" not in artifacts or "replay.json" not in artifacts:
                raise RuntimeError("RIDGE_PARAMETERS_OR_REPLAY_NOT_BOUND")
            if receipt["alpha"] != unit["alpha"]:
                raise RuntimeError("RIDGE_ALPHA_RECEIPT_CHANGED")
            with np.load(directory / "selected_ridge.npz", allow_pickle=False) as archive:
                saved_ridge = {name: archive[name].copy() for name in archive.files}
            support = verify_ridge_support(receipt, values, saved_ridge, task_entries[task]["train"]["count"])
            if task in task_ridge_support and not np.array_equal(task_ridge_support[task], support):
                raise RuntimeError("RIDGE_TRAIN_SUPPORT_CHANGED_BETWEEN_ALPHAS")
            task_ridge_support[task] = support.copy()
            replay = read(directory / "replay.json")
            if replay.get("status") != "PASS" or replay.get("max_query_absolute_difference") != 0:
                raise RuntimeError("RIDGE_SAVED_PARAMETER_REPLAY_NOT_EXACT")
            ridge_support_rows.extend(dict(task=task, alpha=unit["alpha"], query=j,
                                            source_train_batteries=int(s), zero_support=bool(s == 0))
                                      for j, s in enumerate(support))
        else:
            if receipt.get("global_fits") != 0 or receipt.get("optimizer_updates") != 0:
                raise RuntimeError("FUNCTIONAL_BASELINE_MUST_NOT_HAVE_GLOBAL_FITS")
    order = check_common_epoch_order(neural_histories)
    selected_ridge = select_ridge(records)
    old_ridge = read(public / "RIDGE_SELECTION.json")
    if old_ridge["lock_sha256"] != lock_sha or old_ridge["total_closed_form_search_fits"] != 20:
        raise RuntimeError("RIDGE_SELECTION_ACCOUNTING_CHANGED")
    for task, selected in selected_ridge.items():
        assert_same(old_ridge["selected"][task], dict(alpha=selected["alpha"], unit_id=selected["unit_id"],
                                                    source_validation=selected["summary"]), "ridge_selection." + task)
    overall, task_rows, seed_rows = aggregate_records(records, selected_ridge)
    with (public / "SOURCE_BASELINE_SUMMARY.csv").open(encoding="utf-8", newline="") as stream:
        previous = {r["arm"]: r for r in csv.DictReader(stream)}
    if set(previous) != set(ARMS):
        raise RuntimeError("RUNNER_SUMMARY_ARMS_CHANGED")
    for row in (r for r in overall if r["horizon"] == "full"):
        for metric in ("mae", "rmse", "mape", "bias", "level_mse", "residual_mse", "negative_prediction_fraction"):
            assert_same(float(previous[row["arm"]][metric]), row[metric], "runner_overall." + row["arm"] + "." + metric)
        if int(previous[row["arm"]]["tasks"]) != 4 or int(previous[row["arm"]]["source_units"]) != row["source_units"]:
            raise RuntimeError("RUNNER_SUMMARY_TASK_OR_SEED_REPLICATION_CHANGED")
    accounting = dict(status="PASS", scope=SCOPE, completed_neural_fits=len(ledger_rows),
        failed_neural_fits=0, not_started_neural_fits=0,
        formal_neural_attempts=sum(r["formal_fit_attempts"] for r in ledger_rows),
        neural_optimizer_updates=sum(r["optimizer_updates"] for r in ledger_rows),
        neural_optimizer_step_attempts=sum(r["optimizer_step_attempts"] for r in ledger_rows),
        skipped_empty_batches=sum(r["skipped_empty_batches"] for r in ledger_rows),
        completed_neural_epochs=sum(r["completed_epochs"] for r in ledger_rows),
        completed_closed_form_fits=20, completed_functional_evaluations=8,
        debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_fit_retries=0,
        finalizer_predictor_fits=0, finalizer_model_forward_calls=0, finalizer_optimizer_updates=0,
        inner_evaluations=0, outer_evaluations=0, common_epoch_order_checks=order,
        ledger_audit_scope="arithmetic_and_recorded_order_hashes_no_training_data_or_optimizer_replay")
    csvwrite(private / "INDEPENDENT_PER_BATTERY_METRICS.csv", private_rows)
    csvwrite(public / "INDEPENDENT_UNIT_METRICS.csv", unit_rows)
    csvwrite(public / "INDEPENDENT_UNIT_DOMAIN_METRICS.csv", domain_rows)
    csvwrite(public / "INDEPENDENT_TASK_METRICS.csv", task_rows)
    csvwrite(public / "INDEPENDENT_SEED_METRICS.csv", seed_rows)
    csvwrite(public / "INDEPENDENT_SUMMARY.csv", overall)
    csvwrite(public / "NEURAL_EXECUTION_LEDGER.csv", ledger_rows)
    csvwrite(public / "RIDGE_QUERY_TRAIN_SUPPORT.csv", ridge_support_rows)
    csvwrite(public / "VALIDATION_QUERY_SUPPORT.csv", validation_support_rows)
    csvwrite(public / "PAIRED_IMPROVEMENT_VS_BS.csv", paired_improvements(private_rows, selected_ridge))
    jwrite(public / "INDEPENDENT_RIDGE_SELECTION.json", dict(status="PASS", lock_sha256=lock_sha,
        evaluated_closed_form_fits=20, selected_predictors=4, tie_rule="equal_domain_source_MAE_then_smaller_alpha",
        selected={task: {k: row[k] for k in ("unit_id", "alpha")} for task, row in selected_ridge.items()}))
    jwrite(public / "EXECUTION_ACCOUNTING.json", accounting)
    report.mkdir(parents=True, exist_ok=True)
    full = {r["arm"]: r for r in overall if r["horizon"] == "full"}
    lines = ["# C-v1 source-only 强基线资格试验结果", "",
        "**本阶段完成同信息的容量历史与直接函数基线资格建立，不是新颖方法验证。** "
        "以下均为既有 source-validation 选模队列风险，不是 inner、outer 或独立泛化成绩。", "",
        "本轮只使用 C-v1 提供记录的容量代理，不读取 RAW；不能跨合同与旧 L 结果排名、"
        "解释旧参考收益，也不能据此否定给定容量历史后的 RAW 条件增量。", "",
        "|模型|真实容量比例 MAE|逐电池 RMSE|MAPE (%)|水平 MSE|去均值残余 MSE|", "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        r = full[arm]
        lines.append(f"|{arm}|{r['mae']:.8f}|{r['rmse']:.8f}|{r['mape']:.6f}|{r['level_mse']:.8g}|{r['residual_mse']:.8g}|")
    lines += ["", "神经模型先在同任务内对种子42/3407平均，再四任务等权；任务内先逐电池、"
        "再域等权。确定性 Ridge/函数预测各保留一份，不复制成两个种子。source任务之间存在队列重叠，"
        "表格不是独立电池证据；未计算置信区间或显著性。", "",
        f"实际完成32次神经训练、20次固定alpha闭式 Ridge拟合、8次无全局训练预测；"
        f"正式神经尝试 {accounting['formal_neural_attempts']}，成功优化器更新 {accounting['neural_optimizer_updates']}，"
        f"空监督batch跳过 {accounting['skipped_empty_batches']}，总epoch {accounting['completed_neural_epochs']}。"
        "失败0、未启动0、真实/人工调试优化更新0。独立复算新增训练、模型forward和优化器更新均0。", "",
        "60份保存验证预测已用独立 NumPy 重算逐电池、域、种子与汇总指标，核对原始mask、"
        "固定阈值、query坐标/插值、零支持回退、checkpoint重放回执及训练记账；"
        "32个神经checkpoint只核对已保存的独立重放证据和文件哈希，本脚本不再次模型forward。", "",
        "b是同一电池全有效未来的平均误差，残余r=e−b；全轨迹MSE=b²+mean(r²)，"
        "各窗口另外保留2b·mean(r)交叉项。b依赖未来标签，只能用于离线误差分解，"
        "不能称部署校准量，也不能转写为MAPE可加归因。完整窗口、τ50/100/200/400、"
        "负预测比例、支持与分域反例均保留在聚合表；τ只表示记录偏移。", "",
        "Ridge每任务按source-validation等域MAE选一个alpha，完全平局取较小alpha；"
        "全部20项原始聚合结果保留，不隐瞒搜索。负容量预测不裁剪。FITS为固定8频率的"
        "FITS-core adaptation，仅future监督；它有3600个复数参数标量，即7200个实数分量，"
        "不是原论文实验协议复现。", "",
        "优势是同信息强函数参考、完整保存预测及独立复算。风险是容量代理与仪器级SOH语义的差别、"
        "重复source开发暴露、容量不同、只含两个训练种子及长尾支持。均值排名不能解释某一模块的纯贡献。", "",
        "**可写：**本 C-v1/source-only/固定预算下各函数类的验证风险与误差分量。"
        "**不可写：**RAW无信息、已解释旧L的收益、获得独立域外泛化、物理机理识别、"
        "或已达到CCF B/A投稿水平。数值复算置信度高；机制与外部泛化判断仍待匹配证据。", "",
        "本阶段止于资格建立，不自动启动新候选、联合微调、额外种子、inner或outer。后续立项必须"
        "针对已观察局限，在同C合同下检验RAW增量，并对主要创新做必要性消融。", ""]
    (report / "BASELINE_RESULTS.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    outputs = [p for p in public.glob("INDEPENDENT_*") if p.is_file()]
    outputs += [public / name for name in ("EXECUTION_ACCOUNTING.json", "NEURAL_EXECUTION_LEDGER.csv",
                 "RIDGE_QUERY_TRAIN_SUPPORT.csv", "VALIDATION_QUERY_SUPPORT.csv", "PAIRED_IMPROVEMENT_VS_BS.csv")]
    outputs += [report / "BASELINE_RESULTS.md"]
    jwrite(public / "RECOMPUTATION.json", dict(status="PASS", scope=SCOPE, lock_sha256=lock_sha,
        source_completion_sha256=sha(public / "SOURCE_COMPLETION.json"), validation_predictions_recomputed=60,
        per_battery_metric_rows=len(private_rows), task_cohort_and_support_sha256=task_cohorts,
        maximum_window_MSE_identity_error=identity_error,
        maximum_independent_interpolation_absolute_difference=interpolation_error,
        interpolation_tolerance="8_float32_epsilon_times_max_1_abs_expected",
        input_sha256=input_hashes, public_output_sha256={p.relative_to(root).as_posix(): sha(p) for p in outputs},
        private_per_battery_metrics_sha256=sha(private / "INDEPENDENT_PER_BATTERY_METRICS.csv"),
        predictor_fits=0, model_forward_calls=0, optimizer_updates=0, inner_evaluations=0, outer_evaluations=0,
        aggregation="per_battery_then_domain_then_seed_within_task_then_equal_tasks_deterministic_once",
        checkpoint_replay_scope="verify_runner_replay_receipts_and_bound_checkpoint_bytes_no_forward"))
    print(json.dumps(dict(status="PASS", recomputed=60, predictor_fits=0,
                          model_forward_calls=0, optimizer_updates=0), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    finalize()
