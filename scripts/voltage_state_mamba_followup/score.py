"""Seal-gated exact benchmark replay for two new arms and two frozen controls.

All targets, cell identifiers and individual diagnostics remain private.
Positive comparison gains mean lower risk for the named new candidate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from itertools import product
import uuid

import numpy as np

from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import QUERY_RECORDS, verify_source_seal
from ..shared_degradation_state_v1.data import ROOT, read, sha


TAG = "voltage_state_mamba_followup_v1"
REPORT = ROOT / "research" / TAG
PRIVATE = ROOT / ".cache" / TAG
PUBLIC = ROOT / "results" / TAG
LOCK = REPORT / "SOURCE_EXECUTION_LOCK.json"
SEAL = PRIVATE / "SOURCE_SELECTIONS_SEALED.json"
NEW_ARMS = ("NoVoltage", "FlexibleQuery")
CONTROLS = ("Shared", "Direct")
ARMS = (*CONTROLS, *NEW_ARMS)
FOLDS = ("ISU_ILCC", "MATR")
SEEDS = (2024, 3407)
METRICS = ("MAPE", "MAE", "RMSE")
WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
SUPPORT_FIELDS = legacy.SUPPORT_FIELDS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def json_write(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def groups(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def mean(values):
    return float(np.mean(values)) if len(values) else None


def reduce_rows(rows, keys, metrics=METRICS, *, per_cell=True):
    return [dict(zip(keys, key), cells=len(members) if per_cell else sum(row["cells"] for row in members),
                 points=sum(row["points"] for row in members),
                 **{metric: mean([row[metric] for row in members]) for metric in metrics})
            for key, members in groups(rows, keys).items()]


def aggregate(rows):
    paired = []
    for key, members in groups(rows, ("arm", "fold", "window", "battery_id")).items():
        require(len(members) == 2 and {row["seed"] for row in members} == set(SEEDS)
                and members[0]["points"] == members[1]["points"], "Two fitted seed supports differ")
        paired.append(dict(zip(("arm", "fold", "window", "battery_id"), key),
                           points=members[0]["points"],
                           **{metric: mean([row[metric] for row in members]) for metric in METRICS}))
    by_seed = reduce_rows(rows, ("arm", "fold", "seed", "window"))
    by_domain = reduce_rows(paired, ("arm", "fold", "window"))
    overall = reduce_rows(by_domain, ("arm", "window"), per_cell=False)
    seed_macro = reduce_rows(by_seed, ("arm", "seed", "window"), per_cell=False)
    for row in overall:
        selected = [item for item in seed_macro if item["arm"] == row["arm"]
                    and item["window"] == row["window"]]
        require(len(selected) == 2, "Missing seed macro")
        row["domains"] = len([item for item in by_domain if item["arm"] == row["arm"]
                              and item["window"] == row["window"]])
        for metric in METRICS:
            row[metric + "_seed_SD"] = float(np.std([item[metric] for item in selected], ddof=1))
    return dict(DOMAIN_SEED_METRICS=by_seed, DOMAIN_METRICS=by_domain,
                EQUAL_DOMAIN_METRICS=overall, SEED_EQUAL_DOMAIN_METRICS=seed_macro), paired


def comparisons(rows, paired):
    differences = []
    for scope, values in (("seed", rows), ("paired_seed_mean", paired)):
        keys = ("fold", "window", "battery_id") + (("seed",) if scope == "seed" else ())
        for members in groups(values, keys).values():
            arms = {row["arm"]: row for row in members}
            require(set(arms) == set(ARMS) and len(members) == 4
                    and len({row["points"] for row in members}) == 1,
                    "Four-arm paired cell support differs")
            for candidate, control in product(NEW_ARMS, CONTROLS):
                new, old = arms[candidate], arms[control]
                differences.append(dict(candidate=candidate, comparator=control, scope=scope,
                                        fold=new["fold"], seed=new.get("seed"), window=new["window"],
                                        battery_id=new["battery_id"], points=new["points"],
                                        **{metric: old[metric] - new[metric] for metric in METRICS}))
    summary = []
    for key, members in groups(differences, ("candidate", "comparator", "scope", "fold", "seed", "window")).items():
        summary.append(dict(zip(("candidate", "comparator", "scope", "fold", "seed", "window"), key),
                            cells=len(members), points=sum(row["points"] for row in members),
                            **{field: value for metric in METRICS for field, value in
                               ((metric + "_gain", mean([row[metric] for row in members])),
                                (metric + "_improved_cells", sum(row[metric] > 0 for row in members)),
                                (metric + "_worsened_cells", sum(row[metric] < 0 for row in members)),
                                (metric + "_tied_cells", sum(row[metric] == 0 for row in members)))}))
    paired_cells = []
    for key, members in groups(differences, ("candidate", "comparator", "scope", "fold", "seed", "battery_id")).items():
        windows = {row["window"]: row for row in members}
        if not {"near", "tail"} <= set(windows):
            continue
        near, tail = windows["near"], windows["tail"]
        paired_cells.append(dict(zip(("candidate", "comparator", "scope", "fold", "seed", "battery_id"), key),
                                 near_points=near["points"], tail_points=tail["points"],
                                 **{field: value for metric in METRICS for field, value in
                                    ((metric + "_near_gain", near[metric]),
                                     (metric + "_tail_gain", tail[metric]),
                                     (metric + "_opposite_sign", int(near[metric]*tail[metric] < 0)),
                                     (metric + "_both_improved", int(near[metric] > 0 and tail[metric] > 0)),
                                     (metric + "_both_worsened", int(near[metric] < 0 and tail[metric] < 0)))}))
    near_tail = []
    for key, members in groups(paired_cells, ("candidate", "comparator", "scope", "fold", "seed")).items():
        near_tail.append(dict(zip(("candidate", "comparator", "scope", "fold", "seed"), key), cells=len(members),
                              near_points=sum(row["near_points"] for row in members),
                              tail_points=sum(row["tail_points"] for row in members),
                              **{field: value for metric in METRICS for field, value in
                                 ((metric + "_near_gain", mean([row[metric + "_near_gain"] for row in members])),
                                  (metric + "_tail_gain", mean([row[metric + "_tail_gain"] for row in members])),
                                  (metric + "_opposite_sign_cells", sum(row[metric + "_opposite_sign"] for row in members)),
                                  (metric + "_both_improved_cells", sum(row[metric + "_both_improved"] for row in members)),
                                  (metric + "_both_worsened_cells", sum(row[metric + "_both_worsened"] for row in members)))}))
    gain_fields = tuple(metric + "_gain" for metric in METRICS)
    count_fields = tuple(metric + "_" + suffix for metric in METRICS
                         for suffix in ("improved_cells", "worsened_cells", "tied_cells"))
    near_gains = tuple(metric + "_" + window + "_gain" for metric in METRICS for window in ("near", "tail"))
    near_counts = tuple(metric + "_" + suffix for metric in METRICS
                        for suffix in ("opposite_sign_cells", "both_improved_cells", "both_worsened_cells"))
    summary += legacy.equal_fold_comparisons(summary, ("candidate", "comparator", "scope", "seed", "window"),
                                              gain_fields, ("cells", "points", *count_fields))
    near_tail += legacy.equal_fold_comparisons(near_tail, ("candidate", "comparator", "scope", "seed"),
                                                near_gains, ("cells", "near_points", "tail_points", *near_counts))
    return summary, near_tail, differences, paired_cells


def native(encoded):
    return (np.float32(.8) + np.float32(.2)*np.asarray(encoded).astype(np.float32)).astype(np.float64)


def anchor_rows(pack, unit):
    count = len(pack["ids"])
    predicted = np.asarray(pack["anchor_encoded"]).reshape(count)
    truth = np.asarray(pack["anchor_label_encoded"]).reshape(count)
    state = np.asarray(pack["anchor_capacity_state"]).reshape(count)
    require(np.isfinite(predicted).all(), "Nonfinite predicted anchor")
    valid = state == 1
    predicted, truth = native(predicted), native(truth)
    require(np.isfinite(truth[valid]).all() and (truth[valid] > .01).all(), "Invalid observed anchor")
    return [dict(arm=unit["arm"], fold=unit["fold"], seed=unit["seed"], battery_id=str(cell),
                 points=1, signed_bias=float(predicted[i]-truth[i]), MAE=float(abs(predicted[i]-truth[i])),
                 MSE=float((predicted[i]-truth[i])**2), MAPE=float(100*abs(predicted[i]-truth[i])/truth[i]))
            for i, cell in enumerate(pack["ids"].astype(str)) if valid[i]]


def anchor_aggregate(rows):
    metrics = ("signed_bias", "MAE", "MSE", "MAPE")
    paired = []
    for key, members in groups(rows, ("arm", "fold", "battery_id")).items():
        require(len(members) == 2 and {row["seed"] for row in members} == set(SEEDS),
                "Anchor paired seed support differs")
        paired.append(dict(zip(("arm", "fold", "battery_id"), key), points=1,
                           **{metric: mean([row[metric] for row in members]) for metric in metrics}))
    domain_seed = reduce_rows(rows, ("arm", "fold", "seed"), metrics)
    domain = reduce_rows(paired, ("arm", "fold"), metrics)
    for row in (*domain_seed, *domain):
        row["RMSE"] = float(np.sqrt(row["MSE"]))
    # Average domain RMSEs, not sqrt of pooled errors from differently sized domains.
    overall = reduce_rows(domain, ("arm",), (*metrics, "RMSE"), per_cell=False)
    return dict(ANCHOR_DOMAIN_SEED=domain_seed, ANCHOR_DOMAIN=domain, ANCHOR_EQUAL_DOMAIN=overall)


def change_rows(pack, unit, scorer):
    """Read out changes on observed-anchor full/tail subsets, without refitting."""
    truth = native(pack["target_encoded"])
    prediction = native(scorer.dense_from_queries(pack["prediction_encoded"]))
    anchor = native(pack["anchor_encoded"]).reshape(-1)
    anchor_truth = native(pack["anchor_label_encoded"]).reshape(-1)
    observed = np.asarray(pack["anchor_capacity_state"]).reshape(-1) == 1
    output = []
    for i, cell in enumerate(pack["ids"].astype(str)):
        if not observed[i]:
            continue
        anchor_error = float(anchor[i]-anchor_truth[i])
        for window in ("full", "tail"):
            left, right = scorer.WINDOWS[window]
            region = slice(left-1, right)
            keep = pack["score_mask"][i, region] & (truth[i, region] > .01)
            if not keep.any():
                continue
            error = prediction[i, region][keep] - truth[i, region][keep]
            delta_error = error - anchor_error
            output.append(dict(arm=unit["arm"], fold=unit["fold"], seed=unit["seed"],
                               battery_id=str(cell), window=window, points=int(keep.sum()),
                               anchor_bias=anchor_error, delta_bias=float(np.mean(delta_error)),
                               trajectory_bias=float(np.mean(error)),
                               delta_MAE=float(np.mean(np.abs(delta_error))),
                               delta_RMSE=float(np.sqrt(np.mean(delta_error**2))),
                               trajectory_MAE=float(np.mean(np.abs(error))),
                               trajectory_RMSE=float(np.sqrt(np.mean(error**2)))))
    return output


def change_aggregate(rows):
    metrics = ("anchor_bias", "delta_bias", "trajectory_bias", "delta_MAE", "delta_RMSE",
               "trajectory_MAE", "trajectory_RMSE")
    paired = []
    for key, members in groups(rows, ("arm", "fold", "window", "battery_id")).items():
        require(len(members) == 2 and {row["seed"] for row in members} == set(SEEDS)
                and members[0]["points"] == members[1]["points"], "Anchor/change paired seed support differs")
        paired.append(dict(zip(("arm", "fold", "window", "battery_id"), key), points=members[0]["points"],
                           **{metric: mean([row[metric] for row in members]) for metric in metrics}))
    domain_seed = reduce_rows(rows, ("arm", "fold", "seed", "window"), metrics)
    domain = reduce_rows(paired, ("arm", "fold", "window"), metrics)
    overall = reduce_rows(domain, ("arm", "window"), metrics, per_cell=False)
    return dict(ANCHOR_AND_CHANGE_DOMAIN_SEED=domain_seed, ANCHOR_AND_CHANGE_DOMAIN=domain,
                ANCHOR_AND_CHANGE_EQUAL_DOMAIN=overall)


def authorize(lock_path=LOCK, seal_path=SEAL, private_root=PRIVATE):
    private_root, lock_path, seal_path = Path(private_root), Path(lock_path), Path(seal_path)
    lock = read(lock_path)
    expected = {(fold, arm, seed) for fold, arm, seed in product(FOLDS, NEW_ARMS, SEEDS)}
    require(len(lock["units"]) == 8 and {(u["fold"], u["arm"], u["seed"]) for u in lock["units"]} == expected,
            "The eight preregistered followup source units changed")
    digest = verify_source_seal(seal_path, lock_path, private_root/"fits")
    for relative, checksum in lock.get("code", {}).items():
        require(sha(ROOT/relative) == checksum, "Locked followup code changed")
    old_lock, old_seal, old_digest = legacy.source_seal()
    old_summary, old_summary_digest = legacy.read_complete_target_summary(old_digest)
    old_replay_path = legacy.PUBLIC/"BENCHMARK_PROTOCOL_REPLAY.json"
    old_replay = read(old_replay_path)
    require(lock["parent_lock_sha256"] == old_digest
            and lock["parent_source_seal_sha256"] == sha(legacy.SEAL)
            and lock["parent_exact_score_sha256"] == sha(old_replay_path)
            and lock["parent_full_score_sha256"] == old_summary_digest,
            "Followup parent source/result identities differ")
    require(old_replay["status"] == "COMPLETE" and old_replay["units"] == 16
            and old_replay["lock_sha256"] == old_digest
            and old_replay["source_seal_sha256"] == sha(legacy.SEAL)
            and old_replay["existing_summary_receipt_sha256"] == old_summary_digest,
            "The completed original exact-score replay changed")
    for relative, checksum in old_replay["output_sha256"].items():
        require(sha(legacy.PUBLIC/relative) == checksum, "Original exact-score public tables changed")
    reused = lock["reused_source_units"]
    names = {u["name"] for u in old_lock["units"] if u["arm"] in CONTROLS}
    require(set(reused) == names and len(names) == 8, "Exactly eight preregistered control fits must be reused")
    for name, identity in reused.items():
        selection = old_seal["selected"][name]
        fit = read(legacy.FITS/name/"fit.json")
        require(identity["checkpoint_sha256"] == selection["checkpoint_sha256"]
                and identity["fit_receipt_sha256"] == selection["fit_receipt_sha256"]
                and identity["source_predictions_sha256"] == fit["source_predictions_sha256"]
                and sha(legacy.FITS/name/"source_predictions.npz") == identity["source_predictions_sha256"],
                "Reused source checkpoint, receipt or selected source prediction changed")
    scorer = legacy.benchmark()
    require(sha(scorer.__file__) == old_replay["historical_scorer_sha256"], "Original exact scorer changed")
    return lock, read(seal_path), digest, old_lock, old_seal, old_digest, old_summary, old_replay_path, scorer


def run(lock_path=LOCK, seal_path=SEAL, private_root=PRIVATE, output_root=PUBLIC):
    private_root, output_root = Path(private_root), Path(output_root)
    (lock, seal, digest, old_lock, old_seal, old_digest, old_summary,
     old_replay_path, scorer) = authorize(lock_path, seal_path, private_root)
    # No target arrays are opened before both complete source seals and the old
    # finished result receipts have passed verification above.
    frozen, risks, anchors, changes, identities = {}, [], [], [], []
    old_pred = {row["unit"]: row for row in old_summary["predictions"]}
    for unit in [u for u in old_lock["units"] if u["arm"] in CONTROLS] + lock["units"]:
        name, arm, fold, seed = (unit[key] for key in ("name", "arm", "fold", "seed"))
        require(name == f"{fold}__{arm}__{seed}", "Unit naming changed")
        reused = arm in CONTROLS
        root = legacy.PRIVATE if reused else private_root
        use_seal, use_lock = (old_seal, old_digest) if reused else (seal, digest)
        archive = root/"predictions"/(name+".npz")
        sidecar = archive.with_suffix(".json")
        receipt, checksum = read(sidecar), sha(archive)
        checkpoint = use_seal["selected"][name]["checkpoint_sha256"]
        require(receipt["archive_sha256"] == checksum and receipt["lock_sha256"] == use_lock
                and receipt["selected_checkpoint_sha256"] == checkpoint,
                "Sealed prediction archive identity changed")
        if reused:
            require(old_pred[name]["archive_sha256"] == checksum, "Reused original prediction changed")
        pack = legacy.archives(archive, (*SUPPORT_FIELDS, "prediction_encoded", "anchor_encoded"))
        if fold not in frozen:
            role = legacy.VIEW_DATA/fold/"test.npz"
            role_receipt = read(role.with_suffix(".json"))
            require(sha(role) == role_receipt["archive_sha256"]
                    and role_receipt["identity"]["split_sha256"] == old_lock["data"][fold]["train"]["split_sha256"]
                    and role_receipt["identity"]["role"] == "test", "Original legal target role changed")
            frozen[fold] = legacy.archives(role, SUPPORT_FIELDS)
        require(all(legacy.exact_match(pack[key], frozen[fold][key]) for key in SUPPORT_FIELDS)
                and legacy.exact_match(pack["query_records"], QUERY_RECORDS),
                "Matched target identities, labels, masks or fixed queries differ")
        _, individual = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        risks.extend(dict(row, fold=fold, seed=seed, arm=arm) for row in individual)
        anchors.extend(anchor_rows(pack, unit))
        changes.extend(change_rows(pack, unit, scorer))
        identities.append(dict(unit=name, reused=reused, archive_sha256=checksum,
                               sidecar_sha256=sha(sidecar), selected_checkpoint_sha256=checkpoint,
                               source_lock_sha256=use_lock, cells=len(pack["ids"])))
    aggregates, paired = aggregate(risks)
    compared, near_tail, cell_comparisons, cell_near_tail = comparisons(risks, paired)
    aggregates.update(CANDIDATE_COMPARISONS=compared, SAME_CELL_NEAR_TAIL=near_tail,
                      **anchor_aggregate(anchors), **change_aggregate(changes))
    private_tables = dict(PER_CELL_METRICS=risks, SEED_AVERAGED_CELL_METRICS=paired,
                          PER_CELL_COMPARISONS=cell_comparisons, PER_CELL_NEAR_TAIL=cell_near_tail,
                          PER_CELL_ANCHOR=anchors, PER_CELL_ANCHOR_AND_CHANGE=changes)
    for name, values in aggregates.items():
        table(output_root/(name+".csv"), values)
    for name, values in private_tables.items():
        table(private_root/"summary"/(name+".csv"), values)
    result = dict(status="COMPLETE", new_source_units=8, reused_source_units=8, evaluated_units=16,
                  arms=list(ARMS), folds=list(FOLDS), seeds=list(SEEDS),
                  source_lock_sha256=digest, source_seal_sha256=sha(seal_path),
                  reused_source_lock_sha256=old_digest, reused_source_seal_sha256=sha(legacy.SEAL),
                  reused_finished_exact_score_receipt_sha256=sha(old_replay_path),
                  historical_scorer_sha256=sha(scorer.__file__), code_sha256=sha(__file__),
                  prediction_archives=identities,
                  public_files={name+".csv": dict(sha256=sha(output_root/(name+".csv")), rows=len(values))
                                for name, values in aggregates.items()},
                  private_files={name+".csv": dict(sha256=sha(private_root/"summary"/(name+".csv")), rows=len(values))
                                 for name, values in private_tables.items()},
                  prediction_order="interpolate encoded fixed queries in FP64, then decode in FP32 and accumulate native errors in FP64",
                  aggregation="within-cell risks averaged across fitted seeds, within-fold battery mean, equal-fold mean",
                  gain_definition="comparator risk minus new candidate risk; positive favors named candidate",
                  near_tail_definition="same batteries with both legal windows; retain fold-specific counts",
                  anchor_definition="observed state==1 only; paired fitted-seed error risks before domain means; RMSE is domain sqrt mean squared anchor error",
                  anchor_comparison_limit="Anchor subset does not restrict the main forecast cohort; changed anchor after joint training is not an isolated calibration experiment",
                  change_definition="full/tail on observed-anchor subset: signed trajectory error = anchor error + predicted-minus-true subsequent change error",
                  unit_note="Native MAE/RMSE are SOH fractions; MAPE and MAPE gain are percent/percentage points",
                  uncertainty="descriptive SD across two fitted seed macro risks; no confidence interval",
                  scientific_limit="Previously exposed two-domain short-budget followup; not ten-domain independent confirmation",
                  model_forwards=0, optimizer_updates=0, bootstrap_replicates=0,
                  all_new_source_selections_verified_before_target_arrays=True,
                  old_results_modified=False)
    json_write(output_root/"SCORING_RECEIPT.json", result)
    return result


def self_test():
    scorer = legacy.benchmark()
    risk_rows = []
    q = np.asarray(QUERY_RECORDS)
    truth = np.full((2, 5000), .5, dtype=np.float32)
    mask = np.ones((2, 5000), dtype=bool)
    mask[:, :100] = False
    mask[1, 1000:] = False
    for fold, arm, seed in product(FOLDS, ARMS, SEEDS):
        values = np.full((2, 128), .5+(0. if arm in NEW_ARMS else .1), dtype=np.float32)
        _, rows = scorer.score(scorer.dense_from_queries(values), truth, mask,
                               np.asarray([fold, fold]), np.asarray(["synthetic_a", "synthetic_b"]))
        risk_rows.extend(dict(row, arm=arm, fold=fold, seed=seed) for row in rows)
    aggregates, paired = aggregate(risk_rows)
    compared, paired_windows, differences, cells = comparisons(risk_rows, paired)
    require(len(aggregates["DOMAIN_SEED_METRICS"]) == 96, "Synthetic six-window table differs")
    require(all(row["MAE_gain"] > 0 for row in compared), "Candidate gain sign differs")
    require(all(row["cells"] == (2 if row["fold"] == "equal_domain" else 1)
                for row in paired_windows), "Same-cell near/tail support differs")
    require(all(row["MAE_opposite_sign_cells"] == 0 for row in paired_windows), "Synthetic horizon sign differs")
    require(len(cells) == 24, "Synthetic near-tail paired cell count differs")
    return dict(status="PASS", synthetic_only=True, real_target_archive_reads=0, model_forwards=0,
                optimizer_updates=0, checks=["exact_historical_scorer", "four_arm_two_seed_pairing",
                                             "six_fixed_windows", "candidate_gain_sign", "same_cell_near_tail"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--seal", type=Path, default=SEAL)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test() if args.self_test else run(args.lock, args.seal, args.private, args.output)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
