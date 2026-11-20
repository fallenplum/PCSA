"""Exact three-arm replay after all eight new source selections are sealed.

FlexibleQuery is reused unchanged. Positive gains favor FlexibleQuery over the
named newly trained voltage-loss ablation. Cell identities remain private.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from ..voltage_state_mamba_followup import score as parent
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import QUERY_RECORDS, verify_source_seal
from ..shared_degradation_state_v1.data import ROOT, read, sha


TAG = "voltage_state_mamba_flex_ablation_v1"
REPORT, PRIVATE, PUBLIC = ROOT/"research"/TAG, ROOT/".cache"/TAG, ROOT/"results"/TAG
LOCK, SEAL = REPORT/"SOURCE_EXECUTION_LOCK.json", PRIVATE/"SOURCE_SELECTIONS_SEALED.json"
NEW_ARMS = ("FlexNoVoltage", "FlexFreeVoltage")
REUSED_ARM = "FlexibleQuery"
ARMS = (REUSED_ARM, *NEW_ARMS)
FOLDS, SEEDS = parent.FOLDS, parent.SEEDS
METRICS, SUPPORT_FIELDS = parent.METRICS, parent.SUPPORT_FIELDS
require, groups, mean = parent.require, parent.groups, parent.mean


def comparisons(rows, paired):
    differences = []
    for scope, values in (("seed", rows), ("paired_seed_mean", paired)):
        keys = ("fold", "window", "battery_id") + (("seed",) if scope == "seed" else ())
        for members in groups(values, keys).values():
            arms = {row["arm"]: row for row in members}
            require(set(arms) == set(ARMS) and len(members) == 3
                    and len({row["points"] for row in members}) == 1,
                    "Three-arm paired cell support differs")
            candidate = arms[REUSED_ARM]
            for comparator in NEW_ARMS:
                control = arms[comparator]
                differences.append(dict(candidate=REUSED_ARM, comparator=comparator, scope=scope,
                                        fold=candidate["fold"], seed=candidate.get("seed"),
                                        window=candidate["window"], battery_id=candidate["battery_id"],
                                        points=candidate["points"],
                                        **{metric: control[metric]-candidate[metric] for metric in METRICS}))
    summarized = []
    for key, members in groups(differences, ("candidate", "comparator", "scope", "fold", "seed", "window")).items():
        result = dict(zip(("candidate", "comparator", "scope", "fold", "seed", "window"), key),
                      cells=len(members), points=sum(row["points"] for row in members))
        for metric in METRICS:
            gains = np.asarray([row[metric] for row in members])
            result.update({metric+"_gain": float(gains.mean()),
                           metric+"_improved_cells": int((gains > 0).sum()),
                           metric+"_worsened_cells": int((gains < 0).sum()),
                           metric+"_tied_cells": int((gains == 0).sum()),
                           metric+"_improved_fraction": float((gains > 0).mean())})
        summarized.append(result)
    paired_cells = []
    for key, members in groups(differences, ("candidate", "comparator", "scope", "fold", "seed", "battery_id")).items():
        windows = {row["window"]: row for row in members}
        if not {"near", "tail"} <= set(windows):
            continue
        near, tail = windows["near"], windows["tail"]
        result = dict(zip(("candidate", "comparator", "scope", "fold", "seed", "battery_id"), key),
                      near_points=near["points"], tail_points=tail["points"])
        for metric in METRICS:
            a, b = near[metric], tail[metric]
            result.update({metric+"_near_gain": a, metric+"_tail_gain": b,
                           metric+"_opposite_sign": int(a*b < 0),
                           metric+"_both_improved": int(a > 0 and b > 0),
                           metric+"_both_worsened": int(a < 0 and b < 0)})
        paired_cells.append(result)
    near_tail = []
    for key, members in groups(paired_cells, ("candidate", "comparator", "scope", "fold", "seed")).items():
        result = dict(zip(("candidate", "comparator", "scope", "fold", "seed"), key), cells=len(members),
                      near_points=sum(row["near_points"] for row in members),
                      tail_points=sum(row["tail_points"] for row in members))
        for metric in METRICS:
            for window in ("near", "tail"):
                result[metric+"_"+window+"_gain"] = mean([row[metric+"_"+window+"_gain"] for row in members])
            for suffix in ("opposite_sign", "both_improved", "both_worsened"):
                result[metric+"_"+suffix+"_cells"] = sum(row[metric+"_"+suffix] for row in members)
        near_tail.append(result)
    gains = tuple(metric+suffix for metric in METRICS for suffix in ("_gain", "_improved_fraction"))
    counts = tuple(metric+"_"+suffix+"_cells" for metric in METRICS
                   for suffix in ("improved", "worsened", "tied"))
    horizon_gains = tuple(metric+"_"+window+"_gain" for metric in METRICS for window in ("near", "tail"))
    horizon_counts = tuple(metric+"_"+suffix+"_cells" for metric in METRICS
                           for suffix in ("opposite_sign", "both_improved", "both_worsened"))
    summarized += legacy.equal_fold_comparisons(summarized, ("candidate", "comparator", "scope", "seed", "window"),
                                                 gains, ("cells", "points", *counts))
    near_tail += legacy.equal_fold_comparisons(near_tail, ("candidate", "comparator", "scope", "seed"),
                                                horizon_gains, ("cells", "near_points", "tail_points", *horizon_counts))
    return summarized, near_tail, differences, paired_cells


def authorize(lock_path=LOCK, seal_path=SEAL, private_root=PRIVATE):
    private_root, lock_path, seal_path = Path(private_root), Path(lock_path), Path(seal_path)
    lock = read(lock_path)
    expected = set(product(FOLDS, NEW_ARMS, SEEDS))
    require(len(lock["units"]) == 8 and {(u["fold"], u["arm"], u["seed"]) for u in lock["units"]} == expected,
            "The eight preregistered new source units changed")
    digest = verify_source_seal(seal_path, lock_path, private_root/"fits")
    for relative, checksum in lock.get("code", {}).items():
        require(sha(Path(__file__).parent/relative) == checksum, "Locked flex ablation code changed")
    (parent_lock, parent_seal, parent_digest, old_lock, old_seal, old_digest,
     old_summary, old_replay_path, scorer) = parent.authorize()
    parent_score_path = parent.PUBLIC/"SCORING_RECEIPT.json"
    parent_score = read(parent_score_path)
    require(lock["parent_followup_lock_sha256"] == parent_digest
            and lock["parent_followup_seal_sha256"] == sha(parent.SEAL)
            and lock["parent_followup_score_sha256"] == sha(parent_score_path),
            "Parent followup source/result binding changed")
    require(parent_score["status"] == "COMPLETE" and parent_score["evaluated_units"] == 16
            and parent_score["source_lock_sha256"] == parent_digest
            and parent_score["source_seal_sha256"] == sha(parent.SEAL)
            and parent_score["historical_scorer_sha256"] == sha(scorer.__file__),
            "Parent completed score identity changed")
    for relative, identity in parent_score["public_files"].items():
        require(sha(parent.PUBLIC/relative) == identity["sha256"], "Parent completed public scores changed")
    reused = lock["reused_source_units"]
    names = {u["name"] for u in parent_lock["units"] if u["arm"] == REUSED_ARM}
    require(set(reused) == names and len(names) == 4, "Exactly four original FlexibleQuery fits must be reused")
    for name, identity in reused.items():
        selected = parent_seal["selected"][name]
        fit = read(parent.PRIVATE/"fits"/name/"fit.json")
        require(identity["checkpoint_sha256"] == selected["checkpoint_sha256"]
                and identity["fit_receipt_sha256"] == selected["fit_receipt_sha256"]
                and identity["source_predictions_sha256"] == fit["source_predictions_sha256"]
                and sha(parent.PRIVATE/"fits"/name/"source_predictions.npz") == identity["source_predictions_sha256"],
                "Reused FlexibleQuery source weights, receipts or predictions changed")
    return lock, read(seal_path), digest, parent_lock, parent_seal, parent_digest, parent_score, old_lock, scorer


def run(lock_path=LOCK, seal_path=SEAL, private_root=PRIVATE, output_root=PUBLIC):
    private_root, output_root = Path(private_root), Path(output_root)
    (lock, seal, digest, parent_lock, parent_seal, parent_digest,
     parent_score, old_lock, scorer) = authorize(lock_path, seal_path, private_root)
    frozen, rows, anchors, changes, identities = {}, [], [], [], []
    old_predictions = {row["unit"]: row for row in parent_score["prediction_archives"]}
    units = [u for u in parent_lock["units"] if u["arm"] == REUSED_ARM] + lock["units"]
    # Target arrays are deliberately opened only after authorization above.
    for unit in units:
        name, fold, arm, seed = (unit[key] for key in ("name", "fold", "arm", "seed"))
        require(name == f"{fold}__{arm}__{seed}", "Prediction unit naming changed")
        reused = arm == REUSED_ARM
        root = parent.PRIVATE if reused else private_root
        use_seal, use_lock = (parent_seal, parent_digest) if reused else (seal, digest)
        archive = root/"predictions"/(name+".npz")
        sidecar = archive.with_suffix(".json")
        receipt, checksum = read(sidecar), sha(archive)
        checkpoint = use_seal["selected"][name]["checkpoint_sha256"]
        require(receipt["archive_sha256"] == checksum and receipt["lock_sha256"] == use_lock
                and receipt["selected_checkpoint_sha256"] == checkpoint, "Sealed forecast archive changed")
        if reused:
            require(checksum == old_predictions[name]["archive_sha256"], "Original FlexibleQuery forecast changed")
        pack = legacy.archives(archive, (*SUPPORT_FIELDS, "prediction_encoded", "anchor_encoded"))
        if fold not in frozen:
            role = legacy.VIEW_DATA/fold/"test.npz"
            role_receipt = read(role.with_suffix(".json"))
            require(sha(role) == role_receipt["archive_sha256"]
                    and role_receipt["identity"]["split_sha256"] == old_lock["data"][fold]["train"]["split_sha256"]
                    and role_receipt["identity"]["role"] == "test", "Original target support changed")
            frozen[fold] = legacy.archives(role, SUPPORT_FIELDS)
        require(all(legacy.exact_match(pack[key], frozen[fold][key]) for key in SUPPORT_FIELDS)
                and legacy.exact_match(pack["query_records"], QUERY_RECORDS),
                "Three-arm target identities, masks, labels or query order differ")
        _, cells = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        rows.extend(dict(row, fold=fold, arm=arm, seed=seed) for row in cells)
        anchors.extend(parent.anchor_rows(pack, unit))
        changes.extend(parent.change_rows(pack, unit, scorer))
        identities.append(dict(unit=name, reused=reused, archive_sha256=checksum,
                               sidecar_sha256=sha(sidecar), selected_checkpoint_sha256=checkpoint,
                               source_lock_sha256=use_lock, cells=len(pack["ids"])))
    aggregates, paired = parent.aggregate(rows)
    compared, near_tail, cell_compared, cell_near_tail = comparisons(rows, paired)
    aggregates.update(FLEXIBLE_QUERY_COMPARISONS=compared, SAME_CELL_NEAR_TAIL=near_tail,
                      **parent.anchor_aggregate(anchors), **parent.change_aggregate(changes))
    private_tables = dict(PER_CELL_METRICS=rows, SEED_AVERAGED_CELL_METRICS=paired,
                          PER_CELL_COMPARISONS=cell_compared, PER_CELL_NEAR_TAIL=cell_near_tail,
                          PER_CELL_ANCHOR=anchors, PER_CELL_ANCHOR_AND_CHANGE=changes)
    for name, values in aggregates.items():
        parent.table(output_root/(name+".csv"), values)
    for name, values in private_tables.items():
        parent.table(private_root/"summary"/(name+".csv"), values)
    result = dict(status="COMPLETE", new_source_units=8, reused_source_units=4, evaluated_units=12,
                  arms=list(ARMS), folds=list(FOLDS), seeds=list(SEEDS),
                  source_lock_sha256=digest, source_seal_sha256=sha(seal_path),
                  parent_followup_lock_sha256=parent_digest, parent_followup_seal_sha256=sha(parent.SEAL),
                  parent_followup_score_sha256=sha(parent.PUBLIC/"SCORING_RECEIPT.json"),
                  historical_scorer_sha256=sha(scorer.__file__), code_sha256=sha(__file__),
                  reused_aggregation_code_sha256=sha(parent.__file__), prediction_archives=identities,
                  public_files={name+".csv": dict(sha256=sha(output_root/(name+".csv")), rows=len(values))
                                for name, values in aggregates.items()},
                  private_files={name+".csv": dict(sha256=sha(private_root/"summary"/(name+".csv")), rows=len(values))
                                 for name, values in private_tables.items()},
                  prediction_order="encoded fixed queries interpolated in FP64; native decode in FP32; accumulate in FP64",
                  aggregation="per-cell fitted-seed risk means, then battery means within domain, then equal-domain mean",
                  gain_definition="new ablation risk minus reused FlexibleQuery risk; positive favors FlexibleQuery",
                  improvement_fraction="domain fractions first; equal_domain averages those fractions; counts are separately summed",
                  near_tail_definition="identical batteries with support in both windows, not separate horizon cohorts",
                  anchor_support="Only observed state==1; never restrict main trajectory cohort",
                  change_definition="observed-anchor full/tail subset: trajectory bias = anchor bias + subsequent-change bias",
                  unit_note="native SOH fraction MAE/RMSE; MAPE percentage and gain percentage points",
                  uncertainty="descriptive fitted two-seed SD only; no confidence interval",
                  scientific_limit="two previously exposed target domains and short budget; no physical causality or full-10LODO claim",
                  model_forwards=0, optimizer_updates=0, bootstrap_replicates=0,
                  all_new_sources_sealed_before_target_arrays=True, old_files_modified=False)
    parent.json_write(output_root/"SCORING_RECEIPT.json", result)
    return result


def self_test():
    scorer = legacy.benchmark()
    target = np.full((2, 5000), .5, dtype=np.float32)
    mask = np.ones((2, 5000), dtype=bool)
    mask[:, :100] = False
    mask[1, 1000:] = False
    rows = []
    for fold, arm, seed in product(FOLDS, ARMS, SEEDS):
        prediction = np.full((2, 128), .5+(0. if arm == REUSED_ARM else .1), dtype=np.float32)
        _, cells = scorer.score(scorer.dense_from_queries(prediction), target, mask,
                               np.asarray([fold, fold]), np.asarray(["synthetic_a", "synthetic_b"]))
        rows.extend(dict(row, fold=fold, arm=arm, seed=seed) for row in cells)
    aggregates, paired = parent.aggregate(rows)
    compared, near_tail, _, cells = comparisons(rows, paired)
    require(len(aggregates["DOMAIN_SEED_METRICS"]) == 72, "Three-arm six-window table size differs")
    require(all(row["MAE_gain"] > 0 and row["MAE_improved_fraction"] == 1. for row in compared),
            "FlexibleQuery improvement sign or fraction differs")
    require(len(cells) == 12 and all(row["cells"] == (2 if row["fold"] == "equal_domain" else 1)
                                    for row in near_tail), "Near/tail same-cell support differs")
    unequal = []
    for arm, fold, seed, window in product(ARMS, FOLDS, SEEDS, parent.WINDOWS):
        count, value = (2, 1.) if fold == "ISU_ILCC" else (1, 5.)
        for cell in range(count):
            unequal.append(dict(arm=arm, fold=fold, seed=seed, window=window,
                                battery_id=str(cell), points=1, MAPE=value, MAE=value, RMSE=value))
    macro, _ = parent.aggregate(unequal)
    require(all(row["MAE"] == 3. for row in macro["EQUAL_DOMAIN_METRICS"]), "Domains were incorrectly cell pooled")
    return dict(status="PASS", synthetic_only=True, real_target_archive_reads=0, model_forwards=0,
                optimizer_updates=0, checks=["exact_historical_scorer", "three_arm_two_seed_pairing",
                                             "six_windows", "gain_favors_FlexibleQuery", "same_cell_near_tail",
                                             "equal_domain_not_pooled_cells"])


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
