"""Second NumPy implementation of two-window inner MAE/MAPE/RMSE only.

Read saved, completed inner packs; do not import prior scorers, torch, models,
or training code. This does not repeat the full level/shape decomposition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/autonomous_research_20261020/baseline_inner"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/baseline_inner"
LOCK = ROOT / "configs/AUTONOMOUS_CAPACITY_BASELINE_INNER_LOCK.json"
WINDOWS = {"full": (100, 5000), "near_100_150": (100, 150)}
METRICS = ("mae", "mape", "rmse")
NEURAL = ("BS_MLP", "SOH_TCN", "SOH_TRANSFORMER", "FITS_CORE")
ARMS = (*NEURAL, "RIDGE", "ANCHOR_HOLD", "ANCHORED_OLS")
SEEDS = (42, 3407)
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
KEYS = ("prediction", "target", "original_target_mask", "mask", "ids", "domains")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def score_arrays(values):
    """Compute battery metrics first, domain means second, with no old scorer."""
    prediction, target = values["prediction"], values["target"]
    ids, domains = values["ids"], values["domains"]
    original, saved_support = values["original_target_mask"], values["mask"]
    n = len(ids)
    require(n > 0 and domains.shape == ids.shape == (n,) and len(set(ids.astype(str))) == n,
            "INVALID_PRIMARY_COHORT")
    require(all(values[key].shape == (n, 5000) for key in KEYS[:4]), "INVALID_PRIMARY_ARRAY_SHAPE")
    require(original.dtype == saved_support.dtype == bool, "PRIMARY_BOOLEAN_MASK_REQUIRED")
    require(np.isfinite(target[original]).all(), "PRIMARY_NONFINITE_SUPPORTED_TARGET")
    truth = target.astype(np.float64) * .2 + .8
    support = original & (truth > .01)
    support[:, :100] = False
    require(np.array_equal(support, saved_support), "PRIMARY_SAVED_SUPPORT_RULE_MISMATCH")
    require(np.isfinite(prediction[support]).all(), "PRIMARY_NONFINITE_SUPPORTED_PREDICTION")
    error = (prediction.astype(np.float64) - target.astype(np.float64)) * .2
    summary, by_domain = {}, {}
    for horizon, (start, stop) in WINDOWS.items():
        take = support[:, start:stop]
        counts = np.count_nonzero(take, axis=1)
        cells = []
        for index in range(n):
            if counts[index]:
                selected_error = error[index, start:stop][take[index]]
                selected_truth = truth[index, start:stop][take[index]]
                cells.append({"domain": str(domains[index]), "points": int(counts[index]),
                              "mae": float(np.sum(np.abs(selected_error)) / counts[index]),
                              "mape": float(np.sum(np.abs(selected_error / selected_truth)) / counts[index] * 100),
                              "rmse": math.sqrt(float(np.sum(selected_error ** 2) / counts[index]))})
        group = {}
        for domain in sorted({r["domain"] for r in cells}):
            selected = [r for r in cells if r["domain"] == domain]
            group[domain] = {"batteries": len(selected), "points": sum(r["points"] for r in selected),
                             **{m: float(np.mean([r[m] for r in selected])) for m in METRICS}}
        summary[horizon] = {"batteries": len(cells), "unsupported_batteries": n - len(cells),
                            "points": int(counts.sum()), "domains": len(group),
                            **{m: float(np.mean([r[m] for r in group.values()])) if group else None for m in METRICS}}
        by_domain[horizon] = group
    signature = hashlib.sha256()
    for key in ("ids", "domains", "target", "original_target_mask", "mask"):
        value = np.ascontiguousarray(values[key])
        signature.update(key.encode()); signature.update(str(value.dtype).encode())
        signature.update(str(value.shape).encode()); signature.update(value.tobytes())
    return summary, by_domain, signature.hexdigest()


def mean_metrics(rows):
    return {m: float(np.mean([r[m] for r in rows])) if rows and all(r[m] is not None for r in rows) else None
            for m in METRICS}


def replay():
    output = PUBLIC / "PRIMARY_RECOMPUTATION.json"
    require(not output.exists(), "PRIMARY_RECOMPUTATION_ALREADY_EXISTS")
    done, lock, barrier = read(PUBLIC / "INNER_COMPLETION.json"), read(LOCK), read(PUBLIC / "PREDICTION_COMPLETION.json")
    digest = sha(LOCK)
    require(done.get("status") == "COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP"
            and done.get("lock_sha256") == digest and done.get("prediction_packs") == 44,
            "PRIMARY_COMPLETED_44_PACK_BARRIER_REQUIRED")
    require(all(done.get(k) == 0 for k in ("predictor_fits", "optimizer_updates", "scoring_model_forward_calls", "outer_evaluations")),
            "PRIMARY_COMPLETION_BUDGET_MISMATCH")
    require(barrier.get("status") == "ALL_44_PREFIX_PREDICTIONS_FROZEN" and barrier.get("lock_sha256") == digest
            and done["barrier_sha256"] == sha(PUBLIC / "PREDICTION_COMPLETION.json"), "PRIMARY_BARRIER_IDENTITY_MISMATCH")
    units = lock["units"]
    require(len(units) == 44 and len({u["unit_id"] for u in units}) == 44, "PRIMARY_EXACT_44_REGISTRY_REQUIRED")
    expected = {(arm, task, seed) for task in TASKS for arm in NEURAL for seed in SEEDS}
    require({(u["arm"], u["task"], u["seed"]) for u in units if u["kind"] == "NEURAL"} == expected,
            "PRIMARY_NEURAL_REGISTRY_CHANGED")
    deterministic = [(u["arm"], u["task"]) for u in units if u["kind"] != "NEURAL"]
    require(len(deterministic) == 12 and set(deterministic) == {(a, t) for a in ARMS[4:] for t in TASKS},
            "PRIMARY_DETERMINISTIC_REGISTRY_CHANGED")
    identifiers = {u["unit_id"] for u in units}
    require(set(done["scored_prediction_pack_sha256"]) == set(barrier["receipt_sha256"]) == identifiers,
            "PRIMARY_SAVED_PACK_OR_RECEIPT_SET_CHANGED")
    inputs = {"inner_lock": digest, "inner_completion": sha(PUBLIC / "INNER_COMPLETION.json"),
              "published_prediction_barrier": sha(PUBLIC / "PREDICTION_COMPLETION.json")}
    for relative, expected_hash in done["public_output_sha256"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT) and sha(path) == expected_hash, "PRIMARY_BOUND_PUBLIC_OUTPUT_CHANGED")
        inputs[relative] = expected_hash
    records, cohorts, domain_rows, unit_rows = [], {}, [], []
    for unit in units:
        uid = unit["unit_id"]
        require(Path(uid).name == uid and not any(c in uid for c in ("/", "\\", ":")), "PRIMARY_UNSAFE_UNIT_ID")
        receipt_path = PUBLIC / uid / "prediction_receipt.json"
        require(sha(receipt_path) == barrier["receipt_sha256"][uid], "PRIMARY_PREDICTION_RECEIPT_CHANGED")
        receipt = read(receipt_path)
        require(receipt.get("status") == "COMPLETE" and receipt.get("lock_sha256") == digest and receipt.get("unit") == unit,
                "PRIMARY_COMPLETE_RECEIPT_IDENTITY_MISMATCH")
        path = PRIVATE / uid / "scored_predictions_labels_masks.npz"
        require(sha(path) == done["scored_prediction_pack_sha256"][uid], "PRIMARY_SCORED_PACK_HASH_CHANGED")
        inputs[f"prediction_receipt/{uid}"] = sha(receipt_path)
        inputs[f"private_scored_pack/{uid}"] = sha(path)
        with np.load(path, allow_pickle=False) as archive:
            values = {key: archive[key].copy() for key in KEYS}
        summary, domains, signature = score_arrays(values)
        require(unit["task"] not in cohorts or cohorts[unit["task"]] == signature, "PRIMARY_ARMS_HAVE_DIFFERENT_COHORT_OR_SUPPORT")
        cohorts[unit["task"]] = signature
        records.append({"unit": unit, "summary": summary})
        for horizon in WINDOWS:
            unit_rows.append({"unit_id": uid, "horizon": horizon, **summary[horizon]})
            domain_rows.extend({"unit_id": uid, "horizon": horizon, "domain": domain, **row}
                               for domain, row in domains[horizon].items())
    tasks, seeds, overall = [], [], []
    for arm in ARMS:
        for horizon in WINDOWS:
            for task in TASKS:
                group = [r for r in records if r["unit"]["arm"] == arm and r["unit"]["task"] == task]
                require(len(group) == (2 if arm in NEURAL else 1), "PRIMARY_SEED_REPLICATION_CHANGED")
                summaries = [r["summary"][horizon] for r in group]
                tasks.append({"arm": arm, "task": task, "horizon": horizon, "prediction_units": len(group),
                              "seed_replicates": 2 if arm in NEURAL else 0,
                              **{k: summaries[0][k] for k in ("batteries", "points", "unsupported_batteries")},
                              **mean_metrics(summaries)})
            supported = [r for r in tasks if r["arm"] == arm and r["horizon"] == horizon and r["mae"] is not None]
            overall.append({"arm": arm, "horizon": horizon, "tasks": 4, "supported_tasks": len(supported),
                            "independent_seed_count": 2 if arm in NEURAL else 0,
                            "prediction_units": 8 if arm in NEURAL else 4, **mean_metrics(supported)})
            if arm in NEURAL:
                for seed in SEEDS:
                    selected = [r["summary"][horizon] for r in records if r["unit"]["arm"] == arm and r["unit"]["seed"] == seed]
                    present = [r for r in selected if r["mae"] is not None]
                    seeds.append({"arm": arm, "seed": seed, "horizon": horizon, "tasks": len(selected),
                                  "supported_tasks": len(present), **mean_metrics(present)})
    maximum = {m: 0.0 for m in METRICS}
    comparisons = {}
    for filename, key_fields, independently_computed in (
        ("INNER_UNITS.csv", ("unit_id", "horizon"), unit_rows),
        ("INNER_DOMAINS.csv", ("unit_id", "horizon", "domain"), domain_rows),
        ("INNER_TASKS.csv", ("arm", "task", "horizon"), tasks),
        ("INNER_SEEDS.csv", ("arm", "seed", "horizon"), seeds),
        ("INNER_OVERALL.csv", ("arm", "horizon"), overall),
    ):
        with (PUBLIC / filename).open(encoding="utf-8-sig", newline="") as stream:
            saved = [r for r in csv.DictReader(stream) if r["horizon"] in WINDOWS]
        index = {tuple(str(r[k]) for k in key_fields): r for r in saved}
        require(len(saved) == len(index) == len(independently_computed), "PRIMARY_SUMMARY_ROWS_DUPLICATE_OR_MISSING")
        for row in independently_computed:
            key = tuple(str(row[k]) for k in key_fields)
            require(key in index, "PRIMARY_SUMMARY_ROW_MISSING")
            for field, value in row.items():
                if field in key_fields:
                    continue
                original = index[key][field]
                if field in METRICS:
                    require((value is None) == (original == ""), "PRIMARY_SUMMARY_MISSING_METRIC_MISMATCH")
                    if value is not None:
                        observed = float(original)
                        require(math.isfinite(observed), "PRIMARY_NONFINITE_SAVED_METRIC")
                        maximum[field] = max(maximum[field], abs(value - observed))
                        require(math.isclose(value, observed, abs_tol=1e-12, rel_tol=1e-10), "PRIMARY_NUMERIC_SUMMARY_MISMATCH")
                else:
                    require(int(original) == value, "PRIMARY_SUPPORT_OR_REPLICATION_COUNT_MISMATCH")
        comparisons[filename] = len(saved)
    table_digest = hashlib.sha256(json.dumps(overall, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    report = {"status": "PASS", "scope": "SECOND_NUMPY_IMPLEMENTATION_TWO_WINDOWS_THREE_PRIMARY_METRICS_ONLY",
              "script_sha256": sha(Path(__file__)), "inner_lock_sha256": digest,
              "barrier_publication_commit": done["barrier_publication_commit"],
              "prediction_packs_recomputed": 44, "windows": list(WINDOWS), "metrics": list(METRICS),
              "maximum_absolute_difference": maximum, "absolute_tolerance": 1e-12, "relative_tolerance": 1e-10,
              "summary_rows_verified": comparisons, "task_cohort_and_support_sha256": cohorts,
              "input_sha256": inputs, "recomputed_overall": overall,
              "recomputed_overall_canonical_json_sha256": table_digest,
              "predictor_fits": 0, "model_forward_calls": 0, "optimizer_updates": 0,
              "original_source_stage_replayed": False, "full_shape_decomposition_replayed": False,
              "interpretation": "Already-exposed C-inner descriptive risk only; second implementation of two windows and three primary metrics; no new independent generalization or full shape audit."}
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(output)
    return {"status": "PASS", "packs": 44, "maximum_absolute_difference": maximum,
            "report_sha256": sha(output), "model_forward_calls": 0, "optimizer_updates": 0}


def self_test():
    target = np.zeros((3, 5000), np.float32)
    prediction = np.repeat(np.array([[1], [3], [5]], np.float32), 5000, axis=1)
    original = np.ones((3, 5000), bool)
    support = original.copy(); support[:, :100] = False
    values = dict(prediction=prediction, target=target, original_target_mask=original, mask=support,
                  ids=np.asarray(["synthetic-a", "synthetic-b", "synthetic-c"]), domains=np.asarray(["A", "A", "B"]))
    summary, _, _ = score_arrays(values)
    for row in summary.values():
        require(abs(row["mae"] - .7) < 1e-12 and abs(row["rmse"] - .7) < 1e-12
                and abs(row["mape"] - 87.5) < 1e-12, "SYNTHETIC_DOMAIN_EQUAL_MEAN_FAILED")
    values["mask"] = original
    try:
        score_arrays(values)
    except RuntimeError as error:
        require(str(error) == "PRIMARY_SAVED_SUPPORT_RULE_MISMATCH", "SYNTHETIC_WRONG_FAILURE")
    else:
        raise RuntimeError("SYNTHETIC_SUPPORT_MISMATCH_NOT_REJECTED")
    return {"self_test": "PASS", "artificial_cases": 2, "optimizer_updates": 0, "real_arrays_read": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_test() if args.self_test else replay(), ensure_ascii=False))
