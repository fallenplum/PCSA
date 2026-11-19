"""Independently replay sealed source selection and the historical SOH benchmark."""

import argparse
from collections import defaultdict
import csv
from importlib import import_module
from itertools import product
import math
from pathlib import Path

import numpy as np

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from .source_data import QUERY_RECORDS, VIEW_DATA, verify_source_seal


TAG = "voltage_state_mamba_v1"
REPORT, PRIVATE, PUBLIC = ROOT / "research" / TAG, ROOT / ".cache" / TAG, ROOT / "results" / TAG
LOCK, SEAL, FITS = REPORT / "SOURCE_EXECUTION_LOCK.json", PRIVATE / "SOURCE_SELECTIONS_SEALED.json", PRIVATE / "fits"
METRICS = ("MAPE", "MAE", "RMSE")
WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
SUPPORT_FIELDS = ("ids", "domains", "query_records", "target_encoded", "score_mask",
                  "anchor_label_encoded", "anchor_capacity_state")
EXPECTED = {(fold, seed, arm) for fold in ("ISU_ILCC", "MATR") for seed in (2024, 3407)
            for arm in ("Direct", "FreeVoltage", "Shared", "Unlinked")}
PREFIX = "BENCHMARK_PROTOCOL_"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def benchmark():
    legacy = ROOT.parent / "_signal_only_4lodo_epo_worktree" / "scripts"
    scripts = import_module("scripts")
    if str(legacy) not in scripts.__path__:
        scripts.__path__.append(str(legacy))
    scorer = import_module("scripts.signal_only_4lodo_epo.metrics")
    require(Path(scorer.__file__).resolve() == (legacy / "signal_only_4lodo_epo/metrics.py").resolve(),
            "The historical benchmark scorer resolved from a different worktree")
    return scorer


def archives(path, fields):
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in fields}


def exact_match(a, b):
    return np.array_equal(a, b, equal_nan=np.asarray(a).dtype.kind in "fc")


def source_seal():
    lock_digest = verify_source_seal(SEAL, LOCK, FITS)
    lock, seal = read(LOCK), read(SEAL)
    units = lock["units"]
    keys = {(u["fold"], u["seed"], u["arm"]) for u in units}
    require(keys == EXPECTED and len(units) == len(EXPECTED), "The 16 locked source units changed")
    for name, digest in lock["code"].items():
        require(sha(Path(__file__).parent / name) == digest, "Frozen source code changed")
    upstream = ROOT.parent / "_sr111_publication_10lodo_v4"
    for relative, digest in lock["external_code_sha256"].items():
        require(sha(upstream / relative) == digest, "Frozen upstream source code changed")
    return lock, seal, lock_digest


def score(scorer, prediction, pack, *, include_ids=False):
    return scorer.score(scorer.dense_from_queries(prediction), pack["target_encoded"],
                        pack["score_mask"], pack["domains"], pack["ids"] if include_ids else None)


def source_replay(lock, seal, lock_digest, scorer):
    rows, packs, voltage_visits = [], {}, defaultdict(set)
    for unit in lock["units"]:
        fold, seed, arm, name = (unit[key] for key in ("fold", "seed", "arm", "name"))
        path = FITS / name
        fit, history = read(path / "fit.json"), read(path / "history.json")
        source = path / "source_predictions.npz"
        require(sha(source) == fit["source_predictions_sha256"], f"Source forecast identity changed for {name}")
        require(fit["unit"] == unit, f"Source fit unit changed for {name}")
        if fold not in packs:
            val_path = VIEW_DATA / fold / "val.npz"
            require(sha(val_path) == lock["data"][fold]["val"]["archive_sha256"], "Frozen source validation changed")
            packs[fold] = archives(val_path, SUPPORT_FIELDS)
        pack = packs[fold]
        forecasts = archives(source, ("ids", "queries", "anchor"))
        require(exact_match(forecasts["ids"], pack["ids"]) and exact_match(pack["query_records"], QUERY_RECORDS),
                f"Source battery or query order changed for {name}")
        result = score(scorer, forecasts["queries"], pack)[0]["full"]
        points = int(pack["score_mask"].sum())
        error = abs(result["point_MAPE"] - fit["source_native_point_MAPE"])
        require(result["points"] == points and error < 1e-12, f"Source score replay differs for {name}")
        steps, batch = lock["max_steps"], lock["effective_batch"]
        n = lock["data"][fold]["train"]["cells"]
        require(steps == fit["steps"] and [x["update"] for x in history] == list(range(100, steps + 1, 100)),
                f"Registered validation schedule differs for {name}")
        best, selected_update = float("inf"), None
        for row in history:
            epochs, remainder = divmod(row["update"], math.ceil(n / batch))
            require(row["samples"] == epochs * n + remainder * batch, f"Sample budget differs for {name}")
            mape = row["source_native_point_MAPE"]
            if mape < best - 1e-12:
                best, selected_update = mape, row["update"]
        require(fit["samples"] == history[-1]["samples"] and selected_update == fit["best_update"]
                and abs(best - result["point_MAPE"]) < 1e-10,
                f"Source selection or sample count differs for {name}")
        observed_voltage = fit["voltage_targets_seen"]
        require((observed_voltage == 0) if arm == "Direct" else (observed_voltage > 0),
                f"Unexpected voltage observation budget for {name}")
        if arm != "Direct":
            voltage_visits[fold, seed].add(observed_voltage)
        rows.append(dict(fold=fold, seed=seed, arm=arm, selected_update=selected_update, steps=steps,
                         main_sample_presentations=fit["samples"], auxiliary_sample_presentations=fit["samples"],
                         masked_voltage_target_presentations=observed_voltage, validation_points=points,
                         validation_cells=result["cells"], native_point_weighted_MAPE=result["point_MAPE"],
                         abs_difference_from_fit=error, fit_receipt_sha256=seal["selected"][name]["fit_receipt_sha256"],
                         checkpoint_sha256=seal["selected"][name]["checkpoint_sha256"]))
    require(all(len(values) == 1 for values in voltage_visits.values()), "Matched voltage budgets differ")
    result = dict(status="ALL_SOURCE_REPLAY_VERIFIED", units=len(rows), lock_sha256=lock_digest,
                  source_seal_sha256=sha(SEAL), historical_scorer_sha256=sha(scorer.__file__), rows=rows,
                  independent_replay_model_forwards=0, independent_replay_optimizer_updates=0,
                  target_labels_read_in_source_replay=0, validated_successful_updates=sum(r["steps"] for r in rows),
                  max_abs_source_MAPE_difference=max(r["abs_difference_from_fit"] for r in rows))
    write(REPORT / "INDEPENDENT_SOURCE_REPLAY.json", result)
    return result


def read_complete_target_summary(lock_digest):
    path = PUBLIC / "SUMMARY_RECEIPT.json"
    receipt = read(path)
    require(receipt["status"] == "COMPLETE" and receipt["units"] == len(EXPECTED)
            and receipt["lock_sha256"] == lock_digest and receipt["source_seal_sha256"] == sha(SEAL),
            "Original sealed target scoring has not completed")
    for name, row in receipt["public_files"].items():
        require(sha(PUBLIC / name) == row["sha256"], "Original target public table changed")
    return receipt, sha(path)


def decode_first_cell_risks(prediction, pack, windows):
    """Recompute the frozen summary's FP32 query decode before FP64 interpolation."""
    native = lambda a: (np.float32(.8) + np.float32(.2)*a.astype(np.float32)).astype(np.float64)
    actual, queries = native(pack["target_encoded"]), native(prediction)
    output = []
    for i, name in enumerate(pack["ids"].astype(str)):
        forecast = np.interp(np.arange(1, 5001), pack["query_records"], queries[i])
        for window, (start, stop) in windows.items():
            region = slice(start-1, stop)
            keep = pack["score_mask"][i, region]
            if not keep.any():
                continue
            target = actual[i, region][keep]
            residual = forecast[region][keep] - target
            output.append(dict(battery_id=name, window=window, points=int(keep.sum()),
                               MAPE=float(100*np.mean(np.abs(residual)/target)),
                               MAE=float(np.mean(np.abs(residual))), RMSE=float(np.sqrt(np.mean(residual**2)))))
    return output


def average(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def reduce_rows(rows, group_keys, *, count_cells=False):
    out = []
    for key, members in average(rows, group_keys).items():
        out.append(dict(zip(group_keys, key),
                        cells=len(members) if count_cells else sum(r["cells"] for r in members),
                        points=sum(r["points"] for r in members),
                        **{metric: float(np.mean([r[metric] for r in members])) for metric in METRICS}))
    return out


def complete_rows(rows, fields, expected):
    available = {tuple(row[key] for key in fields) for row in rows}
    missing = (key for key in expected if key not in available)
    return rows + [dict(zip(fields, key), cells=0, points=0, **dict.fromkeys(METRICS)) for key in missing]


def aggregate(rows):
    paired = []
    for key, members in average(rows, ("arm", "fold", "window", "battery_id")).items():
        require({r["seed"] for r in members} == {2024, 3407} and len(members) == 2
                and members[0]["points"] == members[1]["points"], "Target paired seed support differs")
        paired.append(dict(zip(("arm", "fold", "window", "battery_id"), key), points=members[0]["points"],
                           **{metric: float(np.mean([r[metric] for r in members])) for metric in METRICS}))
    folds, seeds, arms = (sorted({key[i] for key in EXPECTED}) for i in range(3))
    seed_fields, fold_fields = ("arm", "fold", "seed", "window"), ("arm", "fold", "window")
    equal_fields, equal_seed_fields = ("arm", "window"), ("arm", "seed", "window")
    by_seed = complete_rows(reduce_rows(rows, seed_fields, count_cells=True), seed_fields,
                            product(arms, folds, seeds, WINDOWS))
    by_fold = complete_rows(reduce_rows(paired, fold_fields, count_cells=True), fold_fields,
                            product(arms, folds, WINDOWS))
    eq_fold = complete_rows(reduce_rows([row for row in by_fold if row["cells"]], equal_fields),
                            equal_fields, product(arms, WINDOWS))
    eq_fold_seed = complete_rows(reduce_rows([row for row in by_seed if row["cells"]], equal_seed_fields),
                                 equal_seed_fields, product(arms, seeds, WINDOWS))
    for row in eq_fold:
        seeds = [r for r in eq_fold_seed if r["arm"] == row["arm"] and r["window"] == row["window"]]
        require(len(seeds) == 2, "Target descriptive seed support differs")
        for metric in METRICS:
            measured = [r[metric] for r in seeds if r[metric] is not None]
            row[f"{metric}_seed_SD"] = float(np.std(measured, ddof=1)) if len(measured) == 2 else None
    return dict(DOMAIN_SEED_METRICS=by_seed, DOMAIN_METRICS=by_fold,
                EQUAL_DOMAIN_METRICS=eq_fold, SEED_EQUAL_DOMAIN_METRICS=eq_fold_seed), paired


def comparisons(standard, paired):
    deltas = []
    for scope, source in (("seed", standard), ("paired_seed_mean", paired)):
        members = average(source, ("fold", "window", "battery_id") + (("seed",) if scope == "seed" else ()))
        for group in members.values():
            arms = {r["arm"]: r for r in group}
            require(len(group) == len(arms) == 4 and len({r["points"] for r in group}) == 1,
                    "Target paired arm support differs")
            shared = arms["Shared"]
            for arm in ("Direct", "FreeVoltage", "Unlinked"):
                identity = {key: shared[key] for key in ("fold", "window", "battery_id", "points")}
                deltas.append(dict(identity, comparator=arm, scope=scope, seed=shared.get("seed"),
                                   **{metric: arms[arm][metric] - shared[metric] for metric in METRICS}))
    all_windows = []
    for key, group in average(deltas, ("comparator", "scope", "fold", "seed", "window")).items():
        all_windows.append(dict(zip(("comparator", "scope", "fold", "seed", "window"), key), cells=len(group),
                                points=sum(r["points"] for r in group),
                                **{k: v for metric in METRICS for k, v in
                                   ((f"{metric}_gain", float(np.mean([r[metric] for r in group]))),
                                    (f"{metric}_improved_cells", sum(r[metric] > 0 for r in group)))}))
    near_tail = defaultdict(list)
    for key, group in average(deltas, ("comparator", "scope", "fold", "seed", "battery_id")).items():
        windows = {r["window"]: r for r in group}
        if "near" in windows and "tail" in windows:
            near_tail[key[:-1]].append((windows["near"], windows["tail"]))
    paired_windows = []
    for key, group in near_tail.items():
        row = dict(zip(("comparator", "scope", "fold", "seed"), key), cells=len(group),
                   near_points=sum(near["points"] for near, _ in group), tail_points=sum(tail["points"] for _, tail in group))
        for metric in METRICS:
            near, tail = np.asarray([(a[metric], b[metric]) for a, b in group]).T
            row.update({f"{metric}_near_gain": float(near.mean()), f"{metric}_tail_gain": float(tail.mean()),
                        f"{metric}_opposite_sign_cells": int(np.sum(near*tail < 0))})
        paired_windows.append(row)
    gains = tuple(f"{metric}_gain" for metric in METRICS)
    improved = tuple(f"{metric}_improved_cells" for metric in METRICS)
    horizon_gains = tuple(f"{metric}_{window}_gain" for metric in METRICS for window in ("near", "tail"))
    reversals = tuple(f"{metric}_opposite_sign_cells" for metric in METRICS)
    return (all_windows + equal_fold_comparisons(all_windows, ("comparator", "scope", "seed", "window"),
                                                gains, ("cells", "points", *improved)),
            paired_windows + equal_fold_comparisons(paired_windows, ("comparator", "scope", "seed"),
                                                    horizon_gains, ("cells", "near_points", "tail_points", *reversals)))


def equal_fold_comparisons(rows, groups, means, totals):
    return [dict(zip(groups, key), fold="equal_domain", domains=len(values),
                 **{name: float(np.mean([r[name] for r in values])) for name in means},
                 **{name: sum(r[name] for r in values) for name in totals})
            for key, values in average(rows, groups).items()]


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def order_differences(historical, decode_first):
    differences = []
    for scope, rows in historical.items():
        field_order = [key for key in ("arm", "fold", "seed", "window") if key in rows[0]]
        with (PUBLIC / f"{scope}.csv").open(encoding="utf-8-sig", newline="") as handle:
            official = {tuple(row[k] for k in field_order): row for row in csv.DictReader(handle)}
        frozen = {tuple(str(row[k]) for k in field_order): row for row in decode_first[scope]}
        require(set(official) == set(frozen), "Frozen target aggregate scope differs")
        for row in rows:
            identity = tuple(str(row[key]) for key in field_order)
            ref, calc = official[identity], frozen[identity]
            require(row["cells"] == calc["cells"] == int(ref["cells"])
                    and ("points" not in ref or row["points"] == calc["points"] == int(ref["points"])),
                    "Frozen target aggregate denominator differs")
            difference = dict(scope=scope, **{k: row[k] for k in field_order})
            for metric in METRICS:
                replay, published = calc[metric], ref[metric]
                require((published == "") if replay is None else (abs(float(published) - replay) < 1e-12),
                        "Frozen target metric independent replay differs")
                difference[f"{metric}_benchmark"] = row[metric]
                difference[f"{metric}_decode_first"] = replay
                difference[f"{metric}_benchmark_minus_decode_first"] = row[metric] - replay if replay is not None else None
            differences.append(difference)
    return differences


def order_sign_changes(rows):
    groups = average(rows, ("scope", "window"))
    changes = dict.fromkeys(METRICS, 0)
    for scope_rows in groups.values():
        scope_groups = average(scope_rows, tuple(k for k in ("fold", "seed") if k in scope_rows[0]))
        for group in scope_groups.values():
            arms = {r["arm"]: r for r in group}
            for arm in ("Direct", "FreeVoltage", "Unlinked"):
                reference, shared = arms[arm], arms["Shared"]
                for metric in METRICS:
                    if reference[f"{metric}_benchmark"] is None:
                        continue
                    orig, frozen = (reference[f"{metric}_{order}"] - shared[f"{metric}_{order}"]
                                    for order in ("benchmark", "decode_first"))
                    changes[metric] += int(np.sign(orig) != np.sign(frozen))
    return changes


def target_replay(lock, seal, lock_digest, scorer):
    summary, summary_digest = read_complete_target_summary(lock_digest)
    official_pred = {record["unit"]: record for record in summary["predictions"]}
    frozen, historical_rows, decode_first_rows = {}, [], []
    for unit in lock["units"]:
        fold, arm, seed, name = (unit[key] for key in ("fold", "arm", "seed", "name"))
        if fold not in frozen:
            role = VIEW_DATA / fold / "test.npz"
            role_receipt = read(role.with_suffix(".json"))
            require(sha(role) == role_receipt["archive_sha256"]
                    and role_receipt["identity"]["split_sha256"] == lock["data"][fold]["train"]["split_sha256"]
                    and role_receipt["identity"]["role"] == "test", "Frozen target support archive changed")
            frozen[fold] = archives(role, SUPPORT_FIELDS)
        path = PRIVATE / "predictions" / (name + ".npz")
        sidecar, digest = read(path.with_suffix(".json")), sha(path)
        require(digest == sidecar["archive_sha256"] == official_pred[name]["archive_sha256"]
                and sidecar["lock_sha256"] == lock_digest
                and sidecar["selected_checkpoint_sha256"] == seal["selected"][name]["checkpoint_sha256"],
                f"Target forecast identity changed for {name}")
        pack = archives(path, (*SUPPORT_FIELDS, "prediction_encoded"))
        require(all(exact_match(pack[k], frozen[fold][k]) for k in SUPPORT_FIELDS)
                and exact_match(pack["query_records"], QUERY_RECORDS),
                f"Registered target scores differ for {name}")
        prediction = pack["prediction_encoded"]
        _, orig = score(scorer, prediction, pack, include_ids=True)
        decoded = decode_first_cell_risks(prediction, pack, scorer.WINDOWS)
        for rows, output in ((orig, historical_rows), (decoded, decode_first_rows)):
            output.extend(dict(row, fold=fold, arm=arm, seed=seed) for row in rows)
    historical, paired = aggregate(historical_rows)
    decode_first, _ = aggregate(decode_first_rows)
    differences = order_differences(historical, decode_first)
    compared, near_tail = comparisons(historical_rows, paired)
    files = dict(historical, SHARED_COMPARISONS=compared, SAME_CELL_NEAR_TAIL=near_tail,
                 SUMMARY_ORDER_DIFFERENCE=differences)
    for scope, rows in files.items():
        write_table(PUBLIC / f"{PREFIX}{scope}.csv", rows)
    results = dict(status="COMPLETE", units=len(lock["units"]), lock_sha256=lock_digest,
                   source_seal_sha256=sha(SEAL), existing_summary_receipt_sha256=summary_digest,
                   historical_scorer_sha256=sha(scorer.__file__), independent_code_sha256=sha(__file__),
                   original_order="interpolate encoded queries in FP64, then decode in FP32 and score in FP64",
                   frozen_summary_order="decode query values in FP32, then interpolate and score in FP64",
                   aggregation="battery risk averaged over fitted seeds, then within-fold battery mean, then fold-equal mean",
                   target_archives_read_only_after_all_sources_sealed_and_existing_summary_complete=True,
                   original_target_outputs_modified=False, model_forwards=0, optimizer_updates=0,
                   max_abs_order_difference={m: max(abs(r[f"{m}_benchmark_minus_decode_first"])
                                                    for r in differences
                                                    if r[f"{m}_benchmark_minus_decode_first"] is not None)
                                             for m in METRICS},
                   shared_comparison_sign_changes_by_order=order_sign_changes(differences),
                   direct_shared_fold_seed=(
                       [r for r in historical["DOMAIN_SEED_METRICS"] if r["arm"] in ("Direct", "Shared")]),
                   equal_domain=historical["EQUAL_DOMAIN_METRICS"],
                   output_sha256={f"{PREFIX}{name}.csv": sha(PUBLIC / f"{PREFIX}{name}.csv") for name in files})
    write(PUBLIC / f"{PREFIX}REPLAY.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "target", "all"))
    args = parser.parse_args()
    lock, seal, lock_digest = source_seal()
    scorer = benchmark()
    if args.phase in ("source", "all"):
        result = source_replay(lock, seal, lock_digest, scorer)
        print(result["status"], result["units"], result["max_abs_source_MAPE_difference"], flush=True)
    if args.phase in ("target", "all"):
        result = target_replay(lock, seal, lock_digest, scorer)
        print(result["status"], result["units"], result["max_abs_order_difference"], flush=True)


if __name__ == "__main__":
    main()
