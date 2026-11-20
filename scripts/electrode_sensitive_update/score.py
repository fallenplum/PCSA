"""Replay the exact benchmark after all twelve new source selections are sealed."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from ..shared_degradation_state_v1.data import ROOT, read, sha
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import QUERY_RECORDS, load_role, verify_source_seal
from ..voltage_state_mamba_followup import score as parent


TAG = "electrode_sensitive_update_v1"
REPORT, PRIVATE, PUBLIC = ROOT / "research" / TAG, ROOT / ".cache" / TAG, ROOT / "results" / TAG
LOCK, SEAL = REPORT / "SOURCE_EXECUTION_LOCK.json", PRIVATE / "SOURCE_SELECTIONS_SEALED.json"
NEW_ARMS = ("ElectrodeOrdinary", "ElectrodeSensitive", "ElectrodeFree")
REUSED_ARM = "FlexibleQuery"
ARMS = (REUSED_ARM, *NEW_ARMS)
COMPARISONS = (("ElectrodeSensitive", "ElectrodeOrdinary"), ("ElectrodeSensitive", "ElectrodeFree"),
               ("ElectrodeSensitive", REUSED_ARM), ("ElectrodeOrdinary", REUSED_ARM))
FOLDS, SEEDS, METRICS = parent.FOLDS, parent.SEEDS, parent.METRICS
SUPPORT_FIELDS = legacy.SUPPORT_FIELDS
require = parent.require
GROUP = ("candidate", "comparator", "scope", "fold", "seed")


def verify_locked_code(lock, root=ROOT):
    root = Path(root).resolve()
    verified = {}
    for relative, checksum in lock["code"].items():
        supplied = Path(relative)
        path = (root / supplied).resolve()
        require(not supplied.is_absolute() and path.is_relative_to(root), "Locked code must be worktree-relative")
        require(sha(path) == checksum, f"Locked source file changed: {relative}")
        verified[relative] = checksum
    key = Path(__file__).resolve().relative_to(root).as_posix()
    require(key in verified, "The scoring entry point is absent from the source lock")
    return verified


def authorize(lock_path, seal_path, private_root):
    lock = read(lock_path)
    units = lock["units"]
    expected = set(product(FOLDS, NEW_ARMS, SEEDS))
    keys = {(u["fold"], u["arm"], u["seed"]) for u in units}
    require(keys == expected and len(units) == len(expected)
            and all(u["name"] == f"{u['fold']}__{u['arm']}__{u['seed']}" for u in units),
            "The twelve preregistered source units changed")
    verify_locked_code(lock)
    fits = private_root / "fits"
    digest = verify_source_seal(seal_path, lock_path, fits)
    seal = read(seal_path)
    for unit in units:
        path = fits / unit["name"]
        fit = read(path / "fit.json")
        require(fit["unit"] == unit and fit["steps"] == lock["max_steps"]
                and sha(path / "source_predictions.npz") == fit["source_predictions_sha256"],
                "New selected source fit or forecast changed")
    parent_lock, parent_seal, parent_digest, *_, scorer = parent.authorize()
    source_replay = parent.REPORT / "INDEPENDENT_SOURCE_REPLAY.json"
    source = read(source_replay)
    score_path = parent.PUBLIC / "SCORING_RECEIPT.json"
    score = read(score_path)
    seal_digest = sha(parent.SEAL)
    require(lock["parent_followup_lock_sha256"] == parent_digest == source["lock_sha256"] == score["source_lock_sha256"]
            and lock["parent_followup_seal_sha256"] == seal_digest == source["source_seal_sha256"] == score["source_seal_sha256"]
            and lock["parent_followup_source_replay_sha256"] == sha(source_replay)
            and lock["parent_followup_score_sha256"] == sha(score_path)
            and source["status"] == "ALL_SOURCE_REPLAY_VERIFIED" and score["status"] == "COMPLETE"
            and score["evaluated_units"] == 16
            and sha(scorer.__file__) == score["historical_scorer_sha256"] == source["scoring_code_sha256"],
            "The completed FlexibleQuery parent chain changed")
    require(all(lock[k] == parent_lock[k] for k in ("frontends", "data", "cutoffs", "max_steps")),
            "Inherited data or training roles differ")
    for filename, receipt in score["public_files"].items():
        require(sha(parent.PUBLIC / filename) == receipt["sha256"], "A parent published score changed")
    reused = [u for u in parent_lock["units"] if u["arm"] == REUSED_ARM]
    require(len(reused) == 4 and set(lock["reused_source_units"]) == {u["name"] for u in reused},
            "The four registered FlexibleQuery controls changed")
    for unit in reused:
        name = unit["name"]
        identity = lock["reused_source_units"][name]
        directory = parent.PRIVATE / "fits" / name
        fit = read(directory / "fit.json")
        require(all(identity[k] == value for k, value in parent_seal["selected"][name].items())
                and identity["source_predictions_sha256"] == fit["source_predictions_sha256"]
                == sha(directory / "source_predictions.npz"), "A reused source fit or forecast changed")
    return lock, seal, digest, score, scorer, reused, parent_seal


def prediction_artifacts(lock, seal, digest, parent_score, parent_seal, reused, private_root):
    official = {row["unit"]: row for row in parent_score["prediction_archives"]}
    artifacts = []
    for unit in (*reused, *lock["units"]):
        name = unit["name"]
        old = unit["arm"] == REUSED_ARM
        root, selected, use_lock = (parent.PRIVATE, parent_seal, lock["parent_followup_lock_sha256"]) if old else (private_root, seal, digest)
        path = root / "predictions" / (name + ".npz")
        sidecar = path.with_suffix(".json")
        receipt = read(sidecar)
        archive_digest, sidecar_digest = sha(path), sha(sidecar)
        checkpoint = selected["selected"][name]["checkpoint_sha256"]
        require(receipt["archive_sha256"] == archive_digest and receipt["lock_sha256"] == use_lock
                and receipt["selected_checkpoint_sha256"] == checkpoint, "A sealed prediction artifact changed")
        if old:
            known = official[name]
            require(known["archive_sha256"] == archive_digest and known["sidecar_sha256"] == sidecar_digest
                    and known["selected_checkpoint_sha256"] == checkpoint,
                    "A historical FlexibleQuery prediction changed")
        artifacts.append((unit, path, dict(unit=name, reused=old, archive_sha256=archive_digest,
                         sidecar_sha256=sidecar_digest, selected_checkpoint_sha256=checkpoint, source_lock_sha256=use_lock)))
    return artifacts


def paired_gains(rows, paired):
    differences = []
    for scope, values in (("seed", rows), ("paired_seed_mean", paired)):
        keys = ("fold", "window", "battery_id") + (("seed",) if scope == "seed" else ())
        for members in parent.groups(values, keys).values():
            arms = {r["arm"]: r for r in members}
            require(len(members) == len(arms) == len(ARMS) and set(arms) == set(ARMS)
                    and len({r["points"] for r in members}) == 1, "Four-arm target support differs")
            for candidate, comparator in COMPARISONS:
                new, old = arms[candidate], arms[comparator]
                differences.append(dict(candidate=candidate, comparator=comparator, scope=scope,
                                        fold=new["fold"], seed=new.get("seed"), window=new["window"],
                                        battery_id=new["battery_id"], points=new["points"],
                                        **{m: old[m] - new[m] for m in METRICS}))
    compared = []
    for key, entries in parent.groups(differences, (*GROUP, "window")).items():
        record = dict(zip((*GROUP, "window"), key), cells=len(entries), points=sum(r["points"] for r in entries))
        for metric in METRICS:
            values = np.array([r[metric] for r in entries])
            record.update({f"{metric}_gain": float(values.mean()),
                           f"{metric}_improved_fraction": float((values > 0).mean()),
                           f"{metric}_improved_cells": int((values > 0).sum()),
                           f"{metric}_worsened_cells": int((values < 0).sum()),
                           f"{metric}_tied_cells": int((values == 0).sum())})
        compared.append(record)
    near_tail_cells = []
    for key, entries in parent.groups(differences, (*GROUP, "battery_id")).items():
        windows = {r["window"]: r for r in entries}
        if not {"near", "tail"} <= set(windows):
            continue
        near, tail = windows["near"], windows["tail"]
        record = dict(zip((*GROUP, "battery_id"), key), near_points=near["points"], tail_points=tail["points"])
        for metric in METRICS:
            a, b = near[metric], tail[metric]
            record.update({f"{metric}_near_gain": a, f"{metric}_tail_gain": b,
                           f"{metric}_opposite_sign_cells": int(a*b < 0.),
                           f"{metric}_both_improved_cells": int(a > 0. and b > 0.),
                           f"{metric}_both_worsened_cells": int(a < 0. and b < 0.)})
        near_tail_cells.append(record)
    horizon_gains = tuple(f"{m}_{w}_gain" for m in METRICS for w in ("near", "tail"))
    horizon_counts = ("near_points", "tail_points", *(f"{m}_{s}_cells" for m in METRICS
                        for s in ("opposite_sign", "both_improved", "both_worsened")))
    near_tail = [dict(zip(GROUP, key), cells=len(entries),
                      **{field: parent.mean([r[field] for r in entries]) for field in horizon_gains},
                      **{field: sum(r[field] for r in entries) for field in horizon_counts})
                 for key, entries in parent.groups(near_tail_cells, GROUP).items()]
    compare_gains = tuple(f"{m}_{s}" for m in METRICS for s in ("gain", "improved_fraction"))
    compare_counts = tuple(f"{m}_{s}_cells" for m in METRICS for s in ("improved", "worsened", "tied"))
    macro = ("candidate", "comparator", "scope", "seed")
    compared += legacy.equal_fold_comparisons(compared, (*macro, "window"), compare_gains,
                                              ("cells", "points", *compare_counts))
    near_tail += legacy.equal_fold_comparisons(near_tail, macro, horizon_gains, ("cells", *horizon_counts))
    return compared, near_tail, differences, near_tail_cells


def independently_replay(pack, cells, unit, windows):
    """Repeat cell reductions and decompose the trajectory errors on legal anchors."""
    y = parent.native(pack["target_encoded"])
    forecast = np.stack([np.interp(np.arange(1, 5001), QUERY_RECORDS, row) for row in pack["prediction_encoded"]])
    pred = parent.native(forecast)
    a = parent.native(pack["anchor_encoded"]).reshape(-1)
    a_true = parent.native(pack["anchor_label_encoded"]).reshape(-1)
    a_valid = pack["anchor_capacity_state"].reshape(-1) == 1
    by_id_window = {(row["battery_id"], row["window"]): row for row in cells}
    max_delta, checked, changes = 0., 0, []
    support = pack["score_mask"] & (y > .01) & (np.arange(5000)[None] >= 100)
    for index, cell in enumerate(pack["ids"].astype(str)):
        for window, (first, last) in windows.items():
            keep = np.flatnonzero(support[index, first-1:last]) + first - 1
            if not keep.size:
                continue
            residual, truth = pred[index, keep] - y[index, keep], y[index, keep]
            actual = (100.*np.mean(abs(residual) / truth), np.mean(abs(residual)), np.sqrt(np.mean(residual**2)))
            reference = by_id_window[cell, window]
            require(keep.size == reference["points"], "Independent target replay support changed")
            max_delta = max(max_delta, *(abs(value - reference[m]) for value, m in zip(actual, METRICS)))
            checked += 1
            if a_valid[index]:
                anchor_error = float(a[index] - a_true[index])
                change = residual - anchor_error
                changes.append(dict(arm=unit["arm"], fold=unit["fold"], seed=unit["seed"], battery_id=cell,
                                    window=window, points=int(keep.size), anchor_bias=anchor_error,
                                    delta_bias=float(np.mean(change)), trajectory_bias=float(np.mean(residual)),
                                    delta_MAE=float(np.mean(abs(change))), delta_RMSE=float(np.sqrt(np.mean(change**2))),
                                    trajectory_MAE=float(actual[1]), trajectory_RMSE=float(actual[2])))
    require(checked == len(cells) and max_delta < 1e-12, "Independent target replay failed")
    return max_delta, changes


def run(lock_path=LOCK, seal_path=SEAL, private_root=PRIVATE, output_root=PUBLIC):
    lock_path, seal_path, private_root, output_root = map(Path, (lock_path, seal_path, private_root, output_root))
    lock, seal, digest, parent_score, scorer, reused, parent_seal = authorize(lock_path, seal_path, private_root)
    artifacts = prediction_artifacts(lock, seal, digest, parent_score, parent_seal, reused, private_root)
    frozen, rows, anchors, changes, identities, replay_errors = {}, [], [], [], [], []
    # No target arrays are opened until all new source and historical forecast certificates pass.
    for unit, path, identity in artifacts:
        fold, arm, seed = (unit[key] for key in ("fold", "arm", "seed"))
        if fold not in frozen:
            role = load_role(fold, "test", include_physical=False, source_seal=seal_path,
                             lock_path=lock_path, fits_dir=private_root / "fits")
            frozen[fold] = {field: role[field] for field in SUPPORT_FIELDS}
        pack = legacy.archives(path, (*SUPPORT_FIELDS, "prediction_encoded", "anchor_encoded"))
        require(all(legacy.exact_match(pack[k], frozen[fold][k]) for k in SUPPORT_FIELDS)
                and legacy.exact_match(pack["query_records"], QUERY_RECORDS),
                "A target cohort, label, legal mask or query differs from the original support")
        _, cells = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        rows.extend(dict(cell, fold=fold, arm=arm, seed=seed) for cell in cells)
        anchors.extend(parent.anchor_rows(pack, unit))
        error, delta = independently_replay(pack, cells, unit, scorer.WINDOWS)
        replay_errors.append(dict(unit=unit["name"], supported_cell_windows=len(cells), max_absolute_metric_error=error))
        changes.extend(delta)
        identities.append(dict(identity, cells=len(pack["ids"])))
    public, paired = parent.aggregate(rows)
    compared, near_tail, cell_compared, cell_near_tail = paired_gains(rows, paired)
    public.update(CANDIDATE_COMPARISONS=compared, SAME_CELL_NEAR_TAIL=near_tail,
                  **parent.anchor_aggregate(anchors), **parent.change_aggregate(changes))
    private = dict(PER_CELL_METRICS=rows, SEED_AVERAGED_CELL_METRICS=paired, PER_CELL_COMPARISONS=cell_compared,
                   PER_CELL_NEAR_TAIL=cell_near_tail, PER_CELL_ANCHOR=anchors, PER_CELL_ANCHOR_AND_CHANGE=changes)
    output_receipts = []
    for root, tables in ((output_root, public), (private_root / "summary", private)):
        files = {}
        for name, data in tables.items():
            path = root / (name + ".csv")
            parent.table(path, data)
            files[path.name] = dict(sha256=sha(path), rows=len(data))
        output_receipts.append(files)
    result = dict(status="COMPLETE", new_source_units=len(lock["units"]), reused_source_units=len(reused),
                  evaluated_units=len(identities), arms=list(ARMS), comparisons=[list(pair) for pair in COMPARISONS],
                  folds=list(FOLDS), seeds=list(SEEDS), source_lock_sha256=digest, source_seal_sha256=sha(seal_path),
                  code_sha256=sha(__file__), historical_scorer_sha256=sha(scorer.__file__),
                  reused_aggregation_code_sha256=sha(parent.__file__), prediction_archives=identities,
                  public_files=output_receipts[0], private_files=output_receipts[1], windows=scorer.WINDOWS,
                  independent_array_replay=replay_errors,
                  max_independent_array_replay_error=max(x["max_absolute_metric_error"] for x in replay_errors),
                  prediction_order="Interpolate encoded queries in FP64, decode in FP32, and accumulate native errors in FP64.",
                  aggregation="Paired fitted-seed risks per battery, then within-domain battery means and equal-domain mean.",
                  gain_definition="Comparator risk minus candidate risk. Positive means candidate improves.",
                  anchor_support="Directly observed anchor states only. The anchor-based subset leaves main scoring unchanged.",
                  change_definition="Subtract the signed anchor error from the trajectory error on each legal point.",
                  same_cell_horizon_scope="Compare near and tail only on batteries with both legal windows.",
                  uncertainty="Two fitted-seed descriptive SDs. No confidence intervals.",
                  scientific_limit="Historically exposed two-domain short-budget experiment.",
                  all_new_source_selections_verified_before_target_arrays=True, old_files_modified=False,
                  optimizer_updates=0, model_forwards=0, bootstrap_replicates=0,
                  **{key: lock[key] for key in ("parent_followup_lock_sha256", "parent_followup_seal_sha256",
                                               "parent_followup_score_sha256", "parent_followup_source_replay_sha256")})
    parent.json_write(output_root / "SCORING_RECEIPT.json", result)
    return result


def self_test():
    scorer = legacy.benchmark()
    y = np.full((2, 5000), .5, dtype=np.float32)
    mask = np.ones_like(y, dtype=bool)
    mask[:, :100] = False
    mask[1, 1000:] = False
    bias = dict(FlexibleQuery=.2, ElectrodeOrdinary=.1, ElectrodeSensitive=0., ElectrodeFree=.08)
    rows = []
    for fold, arm, seed in product(FOLDS, ARMS, SEEDS):
        pack = dict(ids=np.array(["synthetic_a", "synthetic_b"]), domains=np.array([fold, fold]),
                    target_encoded=y, score_mask=mask, prediction_encoded=np.full((2, 128), .5+bias[arm], np.float32),
                    anchor_encoded=np.full(2, .5+bias[arm], np.float32), anchor_label_encoded=np.full(2, .5, np.float32),
                    anchor_capacity_state=np.array([1, 0]))
        _, cells = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        rows.extend(dict(row, fold=fold, arm=arm, seed=seed) for row in cells)
        error, changes = independently_replay(pack, cells, dict(fold=fold, arm=arm, seed=seed), scorer.WINDOWS)
        require(error < 1e-12 and len(changes) == 6 and all(r["delta_MAE"] < 1e-12 for r in changes),
                "Synthetic source-anchor subtraction or independent scoring changed")
    aggregate, paired = parent.aggregate(rows)
    compared, near_tail, _, cell_near_tail = paired_gains(rows, paired)
    require(len(aggregate["DOMAIN_SEED_METRICS"]) == 96 and all(r["MAE_gain"] > 0 for r in compared),
            "Six-window coverage or candidate sign changed")
    require(len(cell_near_tail) == 24 and all(r["cells"] == (2 if r["fold"] == "equal_domain" else 1) for r in near_tail),
            "Same-battery near/tail pairing changed")
    # Fail closed before any real arrays when the registered source seal is absent.
    require(sha(scorer.__file__) == read(parent.REPORT / "INDEPENDENT_SOURCE_REPLAY.json")["scoring_code_sha256"],
            "The original scoring dependency changed")
    return dict(status="PASS", synthetic_only=True, arrays_from_real_target=0,
                comparisons=len(COMPARISONS), supported_domain_seed_window_rows=96,
                independent_replay=True, optimizer_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--seal", type=Path, default=SEAL)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--output", type=Path, default=PUBLIC)
    args = parser.parse_args()
    result = self_test() if args.self_test else run(args.lock, args.seal, args.private, args.output)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
