"""Exact SOH benchmark replay with a separate audit of target write support."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from ..electrode_sensitive_update import score as electrode
from ..shared_degradation_state_v1.data import ROOT, read, sha
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import QUERY_RECORDS, load_role, verify_source_seal
from ..voltage_state_mamba_followup import score as parent


TAG = "electrode_feasible_update_v1"
RESEARCH, PRIVATE, PUBLIC = ROOT / "research" / TAG, ROOT / ".cache" / TAG, ROOT / "results" / TAG
LOCK, SEAL, GRID = RESEARCH / "SOURCE_EXECUTION_LOCK.json", PRIVATE / "SOURCE_SELECTIONS_SEALED.json", RESEARCH / "SCALAR_SELECTION.json"
REUSED_ARM, SENSITIVE, SCALAR = "FlexibleQuery", "FQFeasibleSensitive", "FQFeasibleScalar"
ARMS = (REUSED_ARM, SENSITIVE, SCALAR)
COMPARISONS = ((SENSITIVE, SCALAR), (SENSITIVE, REUSED_ARM), (SCALAR, REUSED_ARM))
FOLDS, SEEDS, METRICS = parent.FOLDS, parent.SEEDS, parent.METRICS
SUPPORT = ("write_support", "old_write_support")
SUPPORT_FIELDS = legacy.SUPPORT_FIELDS
PREDICTIONS = ("prediction_encoded", "anchor_encoded")
GROUP = ("candidate", "comparator", "scope", "fold", "seed")
STRATA = ("write_supported", "no_write", "pre_calibration_no_write", "retained_support", "recovered_support",
          "lost_support", "never_supported")
TOLERANCE = 1e-12
SCALAR_GRID = (("_005", .05), ("_025", .25), ("_100", 1.))
require = parent.require


def unit_name(fold, arm, seed):
    return f"{fold}__{arm}__{seed}"


def strata_masks(write, old):
    return dict(write_supported=write, no_write=~write, pre_calibration_no_write=~old,
                retained_support=write & old, recovered_support=write & ~old,
                lost_support=~write & old, never_supported=~write & ~old)


def support_from(pack):
    values = tuple(np.asarray(pack[name]) for name in SUPPORT)
    require(all(a.dtype == np.bool_ and a.shape == (len(pack["ids"]),) for a in values),
            "A frozen per-battery write support vector is invalid")
    return values


def verify_zero_drift(new, historical, write, name):
    no_write = ~write
    result = dict(unit=name, cells=len(write), with_legal_write=int(write.sum()),
                  without_legal_write=int(no_write.sum()))
    for key in PREDICTIONS:
        got, old = np.asarray(new[key]), np.asarray(historical[key])
        require(old.shape == got.shape and old.dtype == got.dtype, "Incomparable encoded forecast arrays")
        a, b = got[no_write], old[no_write]
        drift = np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)), initial=0.)
        result[f"{key}_max_absolute_drift"] = float(drift)
        equal = np.array_equal(a, b)
        result[f"{key}_exact_equal"] = bool(equal)
        require(equal, f"Detected nonzero encoded {key} drift for a no-write battery in {name}")
    return result


def gain_rows(rows, paired):
    differences = []
    for scope, values in (("seed", rows), ("paired_seed_mean", paired)):
        keys = ("fold", "window", "battery_id") + (("seed",) if scope == "seed" else ())
        for members in parent.groups(values, keys).values():
            arms = {row["arm"]: row for row in members}
            require(len(members) == len(arms) == len(ARMS) and set(arms) == set(ARMS)
                    and len({r["points"] for r in members}) == 1, "Three-arm cell support differs")
            for a, b in COMPARISONS:
                candidate, comparator = arms[a], arms[b]
                differences.append(dict(candidate=a, comparator=b, scope=scope, fold=candidate["fold"],
                                        seed=candidate.get("seed"), window=candidate["window"],
                                        battery_id=candidate["battery_id"], points=candidate["points"],
                                        **{m: comparator[m]-candidate[m] for m in METRICS}))
    return differences


def summarize_gains(rows):
    out = []
    for key, members in parent.groups(rows, (*GROUP, "window")).items():
        result = dict(zip((*GROUP, "window"), key), cells=len(members), points=sum(r["points"] for r in members))
        for m in METRICS:
            a = np.array([r[m] for r in members])
            result.update({f"{m}_gain": float(a.mean()), f"{m}_improved_cells": int((a > 0).sum()),
                           f"{m}_worsened_cells": int((a < 0).sum()), f"{m}_tied_cells": int((a == 0).sum()),
                           f"{m}_improved_fraction": float((a > 0).mean())})
        out.append(result)
    averages = tuple(f"{m}_{s}" for m in METRICS for s in ("gain", "improved_fraction"))
    counts = tuple(f"{m}_{s}_cells" for m in METRICS for s in ("improved", "worsened", "tied"))
    return out + legacy.equal_fold_comparisons(out, ("candidate", "comparator", "scope", "seed", "window"),
                                                averages, ("cells", "points", *counts))


def near_tail_rows(rows):
    cells = []
    for key, members in parent.groups(rows, (*GROUP, "battery_id")).items():
        windows = {r["window"]: r for r in members}
        if "near" not in windows or "tail" not in windows:
            continue
        near, tail = windows["near"], windows["tail"]
        row = dict(zip((*GROUP, "battery_id"), key), near_points=near["points"], tail_points=tail["points"])
        for m in METRICS:
            a, b = near[m], tail[m]
            row.update({f"{m}_near_gain": a, f"{m}_tail_gain": b, f"{m}_opposite_sign_cells": int(a*b < 0),
                        f"{m}_both_improved_cells": int(a > 0 and b > 0), f"{m}_both_worsened_cells": int(a < 0 and b < 0)})
        cells.append(row)
    averages = tuple(f"{m}_{w}_gain" for m in METRICS for w in ("near", "tail"))
    counts = ("near_points", "tail_points", *(f"{m}_{s}_cells" for m in METRICS
                        for s in ("opposite_sign", "both_improved", "both_worsened")))
    output = [dict(zip(GROUP, key), cells=len(members),
                   **{f: parent.mean([r[f] for r in members]) for f in averages},
                   **{f: sum(r[f] for r in members) for f in counts})
              for key, members in parent.groups(cells, GROUP).items()]
    return (output + legacy.equal_fold_comparisons(output, ("candidate", "comparator", "scope", "seed"),
                                                  averages, ("cells", *counts))), cells


def separated_support(rows, differences, support):
    coverage, stratified, compared = [], [], []
    memberships = {}
    for fold, (names, write, old) in support.items():
        tags = strata_masks(write, old)
        memberships[fold] = {tag: set(names[mask]) for tag, mask in tags.items()}
        coverage.extend(dict(fold=fold, stratum=tag, cells=int(mask.sum()), full_cohort_cells=len(names),
                             fraction=float(mask.mean())) for tag, mask in tags.items())
    for tag in STRATA:
        risk_rows = [r for r in rows if r["battery_id"] in memberships[r["fold"]][tag]]
        delta_rows = [r for r in differences if r["battery_id"] in memberships[r["fold"]][tag]]
        if not risk_rows:
            continue
        aggregates, _ = parent.aggregate(risk_rows)
        stratified.extend(dict(row, stratum=tag, scope=scope) for scope, records in aggregates.items() for row in records)
        compared.extend(dict(row, stratum=tag) for row in summarize_gains(delta_rows))
    return coverage, stratified, compared


def verify_code(lock):
    root = ROOT.resolve()
    for relative, checksum in lock["code"].items():
        item = Path(relative)
        path = (root / item).resolve()
        require(not item.is_absolute() and path.is_relative_to(root) and sha(path) == checksum,
                "An authorized worktree-relative source file changed")
    scorer_key = Path(__file__).resolve().relative_to(root).as_posix()
    require(scorer_key in lock["code"], "The scoring entry point is missing from the lock")


def verify_ordered_units(units, arms):
    expected = set(product(FOLDS, arms, SEEDS))
    keys = {(u["fold"], u["arm"], u["seed"]) for u in units}
    require(keys == expected and len(units) == len(expected)
            and all(u["name"] == unit_name(u["fold"], u["arm"], u["seed"]) for u in units),
            "The registered fold/arm/seed census changed")


def earliest_best(items):
    best = None
    for item in items:
        score = item["source_native_point_MAPE"]
        require(np.isfinite(score), "A nonfinite source selection score cannot enter the grid")
        if best is None or score < best["source_native_point_MAPE"] - TOLERANCE:
            best = item
    return best


def certified_fit(private, unit, digest, source, scorer, lock):
    from torch import load

    directory = private / "fits" / unit["name"]
    fit_path = directory / "fit.json"
    fit = read(fit_path)
    fold, arm, seed = unit["fold"], unit["arm"], unit["seed"]
    parent_name = unit_name(fold, REUSED_ARM, seed)
    parent_fit = read(parent.PRIVATE / "fits" / parent_name / "fit.json")
    prediction_path = directory / "source_predictions.npz"
    checkpoint_digest, prediction_digest = sha(directory / "selected.pt"), sha(prediction_path)
    require(fit["status"] == "COMPLETE" and fit["unit"] == unit and fit["lock_sha256"] == digest
            and fit["steps"] == lock["max_steps"] and fit["selected_checkpoint_sha256"] == checkpoint_digest
            and fit["source_predictions_sha256"] == prediction_digest, "A registered source fit changed")
    history = read(directory / "history.json")
    require([r["update"] for r in history] == lock["checkpoints"] == [0, 100, 200, 300]
            and history[0]["source_native_point_MAPE"] == fit["neutral_source_native_point_MAPE"]
            and fit["parent_checkpoint_sha256"] == lock["reused_source_units"][parent_name]["checkpoint_sha256"]
            and fit["frozen_parent_exact"] is True
            and fit["optimizer_parameter_count"] == fit["parameters_trainable"] == lock["trainable_by_arm"][arm]
            and all(fit[k] == parent_fit[k] for k in ("samples", "steps", "voltage_targets_seen")),
            "Frozen parent, optimizer, neutral candidate or source exposure differs")
    n, batch = lock["data"][fold]["train"]["cells"], lock["effective_batch"]
    for row in history:
        epochs, rest = divmod(row["update"], math.ceil(n / batch))
        require(row["samples"] == epochs*n + rest*batch, "The fixed source batch exposure differs")
    resume_path = directory / "resume.pt"
    resume = load(resume_path, map_location="cpu", weights_only=True)
    adamw_steps = {int(item["step"]) for item in resume["optimizer"]["state"].values()}
    require(resume["unit"] == unit and resume["lock_sha256"] == digest and resume["update"] == fit["steps"]
            and adamw_steps == {fit["steps"]} and resume["samples"] == fit["samples"]
            and resume["voltage_points"] == fit["voltage_targets_seen"] and resume["selected_sha256"] == checkpoint_digest
            and resume["frozen_parent_sha256"] == fit["frozen_parent_sha256"]
            and resume["parent_checkpoint_sha256"] == fit["parent_checkpoint_sha256"],
            "The persisted source optimizer or frozen parent ledger differs")
    best = earliest_best(history)
    forecasts = legacy.archives(prediction_path, ("ids", "queries", "anchor"))
    require(np.array_equal(source["ids"], forecasts["ids"]) and np.isfinite(forecasts["anchor"]).all(),
            "The selected source forecast changed its battery coverage")
    result = legacy.score(scorer, forecasts["queries"], source)[0]["full"]
    error = abs(result["point_MAPE"] - fit["source_native_point_MAPE"])
    require(error < 1e-12 and best["update"] == fit["best_update"]
            and abs(best["source_native_point_MAPE"] - result["point_MAPE"]) < 1e-10,
            "Exact source replay differs from registered selection")
    return dict(unit=unit["name"], checkpoint_sha256=checkpoint_digest, source_predictions_sha256=prediction_digest,
                fit_receipt_sha256=sha(fit_path), source_native_point_MAPE=fit["source_native_point_MAPE"],
                best_update=fit["best_update"], validated_replay_error=error, updates=fit["steps"],
                main_sample_presentations=fit["samples"], auxiliary_sample_presentations=fit["samples"],
                masked_voltage_points=fit["voltage_targets_seen"], optimizer_parameter_count=fit["optimizer_parameter_count"],
                recorded_training_seconds=fit["train_seconds"], resume_checkpoint_sha256=sha(resume_path))


def verify_grid(grid_path, lock, seal, digest, private, scorer):
    grid = read(grid_path)
    choices = grid["choices"]
    candidates = {u["name"]: u for u in lock["fit_units"]}
    selected = [u for u in lock["units"] if u["arm"] == SCALAR]
    ordered_arms = [SCALAR + suffix for suffix, _ in SCALAR_GRID]
    require(grid["status"] == "COMPLETE" and grid["lock_sha256"] == digest and grid["source_only"] is True
            and grid["tie"] == lock["source_validation_tie"] == TOLERANCE and grid["order"] == ordered_arms
            and lock["scalar_grid"] == [dict(arm=arm, strength=value) for arm, (_, value) in zip(ordered_arms, SCALAR_GRID)]
            and set(choices) == {u["name"] for u in selected}, "The pooled source grid is incomplete")
    verified = {}
    for fold in FOLDS:
        val = load_role(fold, "val", include_physical=False)
        require(val["identity"] == lock["data"][fold]["val"], "The source validation role changed")
        for u in lock["fit_units"]:
            if u["fold"] == fold:
                verified[u["name"]] = certified_fit(private, u, digest, val, scorer, lock)
        del val
    for u in selected:
        name, fold, seed = (u[k] for k in ("name", "fold", "seed"))
        choice = choices[name]
        expected = [(unit_name(fold, SCALAR + suffix, seed), value) for suffix, value in SCALAR_GRID]
        require([(r["unit"], r["strength"]) for r in choice["candidates"]] == expected,
                "The source scalar candidates differ from the frozen order or strengths")
        for row in choice["candidates"]:
            recorded = verified[candidates[row["unit"]]["name"]]
            require(all(row[k] == recorded[k] for k in ("checkpoint_sha256", "fit_receipt_sha256",
                         "source_predictions_sha256", "source_native_point_MAPE", "best_update")),
                    "A scalar grid candidate receipt differs from its source artifacts")
        winner = earliest_best(choice["candidates"])
        formal_dir = private / "fits" / name
        formal = read(formal_dir / "fit.json")
        winning_fit = read(private / "fits" / winner["unit"] / "fit.json")
        require(choice["winner"] == formal["selected_candidate"] == winner["unit"]
                and choice["strength"] == formal["strength"] == winner["strength"]
                and formal == dict(winning_fit, unit=u, selected_candidate=winner["unit"], strength=winner["strength"])
                and seal["selected"][name]["checkpoint_sha256"] == winner["checkpoint_sha256"]
                and sha(formal_dir / "source_predictions.npz") == formal["source_predictions_sha256"]
                == winner["source_predictions_sha256"], "The formal scalar fit does not reproduce the selected candidate")
    return [verified[u["name"]] for u in lock["fit_units"]]


def authorize_source(lock_path, seal_path, grid_path, private):
    lock = read(lock_path)
    verify_ordered_units(lock["units"], (SENSITIVE, SCALAR))
    verify_ordered_units(lock["fit_units"], (SENSITIVE, *(SCALAR+s for s, _ in SCALAR_GRID)))
    verify_code(lock)
    digest = verify_source_seal(seal_path, lock_path, private / "fits")
    seal = read(seal_path)
    original, original_seal, parent_hash, *_, scorer = parent.authorize()
    parent_receipt_path = parent.PUBLIC / "SCORING_RECEIPT.json"
    parent_receipt = read(parent_receipt_path)
    independent_path = parent.REPORT / "INDEPENDENT_SOURCE_REPLAY.json"
    independent = read(independent_path)
    require(lock["parent_followup_lock_sha256"] == parent_hash == parent_receipt["source_lock_sha256"] == independent["lock_sha256"]
            and lock["parent_followup_seal_sha256"] == sha(parent.SEAL) == parent_receipt["source_seal_sha256"]
            == independent["source_seal_sha256"]
            and lock["parent_followup_score_sha256"] == sha(parent_receipt_path)
            and lock["parent_followup_source_replay_sha256"] == sha(independent_path)
            and parent_receipt["status"] == "COMPLETE" and parent_receipt["evaluated_units"] == 16
            and independent["status"] == "ALL_SOURCE_REPLAY_VERIFIED"
            and sha(scorer.__file__) == parent_receipt["historical_scorer_sha256"] == independent["scoring_code_sha256"],
            "The historical FlexibleQuery source and scoring chain changed")
    require(all(lock[k] == original[k] for k in ("frontends", "data", "cutoffs", "max_steps"))
            and lock["max_steps"] == 300, "The inherited support or training budget changed")
    reused = [u for u in original["units"] if u["arm"] == REUSED_ARM]
    verify_ordered_units(reused, (REUSED_ARM,))
    require(set(lock["reused_source_units"]) == {u["name"] for u in reused}, "The historical reuse census differs")
    for u in reused:
        name = u["name"]
        folder = parent.PRIVATE / "fits" / name
        fit, bound = read(folder / "fit.json"), lock["reused_source_units"][name]
        require(all(bound[k] == value for k, value in original_seal["selected"][name].items())
                and bound["source_predictions_sha256"] == fit["source_predictions_sha256"]
                == sha(folder / "source_predictions.npz"), "A reused FlexibleQuery source artifact changed")
    audited = verify_grid(grid_path, lock, seal, digest, private, scorer)
    return lock, seal, digest, scorer, parent_receipt, original_seal, reused, audited


def authorize(lock_path, seal_path, grid_path, private):
    lock, seal, digest, scorer, parent_receipt, original_seal, reused, audited = authorize_source(
        lock_path, seal_path, grid_path, private)
    artifacts = electrode.prediction_artifacts(lock, seal, digest, parent_receipt, original_seal, reused, private)
    for unit, path, _ in artifacts:
        if unit["arm"] != REUSED_ARM:
            fit = read(private / "fits" / unit["name"] / "fit.json")
            require(read(path.with_suffix(".json"))["frozen_parent_sha256"] == fit["frozen_parent_sha256"],
                    "The frozen parent identity differs in a sealed prediction")
    return lock, digest, scorer, artifacts, audited


def run(lock_path=LOCK, seal_path=SEAL, grid_path=GRID, private=PRIVATE, public=PUBLIC):
    lock_path, seal_path, grid_path, private, public = map(Path, (lock_path, seal_path, grid_path, private, public))
    lock, digest, scorer, artifacts, audited = authorize(lock_path, seal_path, grid_path, private)
    frozen, historical, support = {}, {}, {}
    rows, anchors, changes, identities, replay, zero_drift = [], [], [], [], [], []
    for unit, path, identity in artifacts:
        fold, arm, seed = (unit[k] for k in ("fold", "arm", "seed"))
        if fold not in frozen:
            role = load_role(fold, "test", include_physical=False, source_seal=seal_path,
                             lock_path=lock_path, fits_dir=private / "fits")
            frozen[fold] = {field: role[field] for field in SUPPORT_FIELDS}
        fields = (*SUPPORT_FIELDS, *PREDICTIONS, *(() if arm == REUSED_ARM else SUPPORT))
        pack = legacy.archives(path, fields)
        require(all(legacy.exact_match(pack[k], frozen[fold][k]) for k in SUPPORT_FIELDS)
                and np.array_equal(pack["query_records"], QUERY_RECORDS), "Frozen target scoring support changed")
        if arm == REUSED_ARM:
            historical[fold,seed] = {k: pack[k] for k in PREDICTIONS}
        else:
            write, old = support_from(pack)
            values = (pack["ids"].astype(str), write, old)
            if fold in support:
                require(all(np.array_equal(a, b) for a, b in zip(values, support[fold])),
                        "Matched target feature support differs by arm or seed")
            else:
                support[fold] = values
            zero_drift.append(verify_zero_drift(pack, historical[fold,seed], write, unit["name"]))
        _, cells = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        rows.extend(dict(r, fold=fold, arm=arm, seed=seed) for r in cells)
        anchors.extend(parent.anchor_rows(pack, unit))
        error, delta = electrode.independently_replay(pack, cells, unit, scorer.WINDOWS)
        changes.extend(delta)
        identities.append(dict(identity, cells=len(pack["ids"])))
        replay.append(dict(unit=unit["name"], supported_cell_windows=len(cells), max_absolute_metric_error=error))
    tables, means = parent.aggregate(rows)
    differences = gain_rows(rows, means)
    near_tail, paired_cells = near_tail_rows(differences)
    coverage, stratified, stratum_gains = separated_support(rows, differences, support)
    tables.update(CANDIDATE_COMPARISONS=summarize_gains(differences), SAME_CELL_NEAR_TAIL=near_tail,
                  WRITE_SUPPORT_COVERAGE=coverage, WRITE_SUPPORT_PERFORMANCE=stratified,
                  WRITE_SUPPORT_COMPARISONS=stratum_gains, NO_WRITE_EXACT_REPLAY=zero_drift,
                  **parent.anchor_aggregate(anchors), **parent.change_aggregate(changes))
    private_tables = dict(PER_CELL_METRICS=rows, SEED_AVERAGED_CELL_METRICS=means, PER_CELL_COMPARISONS=differences,
                          PER_CELL_NEAR_TAIL=paired_cells, PER_CELL_ANCHOR=anchors, PER_CELL_ANCHOR_AND_CHANGE=changes)
    outputs = []
    for root, collection in ((public, tables), (private / "summary", private_tables)):
        recorded = {}
        for key, values in collection.items():
            path = root / f"{key}.csv"
            parent.table(path, values)
            recorded[path.name] = dict(sha256=sha(path), rows=len(values))
        outputs.append(recorded)
    result = dict(status="COMPLETE", evaluated_units=len(identities), reused_source_units=4, new_source_units=8,
                  actual_fitted_units=len(audited), source_lock_sha256=digest, source_seal_sha256=sha(seal_path),
                  verified_source_optimizer_updates=sum(r["updates"] for r in audited),
                  scalar_selection_sha256=sha(grid_path), code_sha256=sha(__file__), historical_scorer_sha256=sha(scorer.__file__),
                  comparison_pairs=[list(pair) for pair in COMPARISONS], prediction_archives=identities,
                  target_array_independent_replay=replay, actual_fitted_source_replay=audited,
                  public_files=outputs[0], private_files=outputs[1], model_forwards=0, optimizer_updates=0,
                  exact_no_write_zero_drift_verified=True, new_target_access_after_all_source_selection=True,
                  prediction_order="FP64 encoded interpolation followed by FP32 native transform and FP64 risk reduction",
                  main_cohort="Original supports and complete frozen target cohort. Availability groups are supplementary.",
                  strata_notes="Recovered means write support under the new coordinates only. Unavailable refers to zero legal write support.",
                  aggregation="Per-cell paired-seed means, within-domain means, then domain-equal means",
                  gain_definition="Comparator minus candidate risk. Positive favors candidate.")
    parent.json_write(public / "SCORING_RECEIPT.json", result)
    return result


def self_test():
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    scorer = legacy.benchmark()
    target = np.full((4, 5000), .5, dtype=np.float32)
    mask = np.ones_like(target, dtype=bool)
    mask[:, :100] = False
    mask[0, 1000:] = False
    names = np.array(["synthetic_a", "synthetic_b", "synthetic_c", "synthetic_d"])
    write, old = np.array([False, True, True, False]), np.array([False, False, True, True])
    base = dict(prediction_encoded=np.full((4, 128), .7, np.float32), anchor_encoded=np.full(4, .7, np.float32))
    rows, supports = [], {}
    for fold, arm, seed in product(FOLDS, ARMS, SEEDS):
        pack = dict(ids=names, domains=np.repeat(fold, len(names)), target_encoded=target, score_mask=mask,
                    write_support=write, old_write_support=old, anchor_label_encoded=np.full(4, .5, np.float32),
                    anchor_capacity_state=np.array([1, 1, 1, 0]), **{k: v.copy() for k, v in base.items()})
        if arm != REUSED_ARM:
            shift = .1 if arm == SCALAR else .2
            pack["prediction_encoded"][write] -= shift
            pack["anchor_encoded"][write] -= shift
            d = verify_zero_drift(pack, base, support_from(pack)[0], arm)
            require(d["without_legal_write"] == 2 and d["prediction_encoded_max_absolute_drift"] == 0.,
                    "No-write identity proof failed")
        _, cells = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        rows.extend(dict(row, fold=fold, arm=arm, seed=seed) for row in cells)
        error, _ = electrode.independently_replay(pack, cells, dict(arm=arm, fold=fold, seed=seed), scorer.WINDOWS)
        require(error < 1e-12, "Independent synthetic metrics changed")
        supports[fold] = names, write, old
    aggregate, paired = parent.aggregate(rows)
    differences = gain_rows(rows, paired)
    coverage, _, strata_gains = separated_support(rows, differences, supports)
    near_tail, _ = near_tail_rows(differences)
    require(len(aggregate["DOMAIN_SEED_METRICS"]) == 72 and len(coverage) == 14,
            "Six-window table or write strata dimensions changed")
    require(all(r["MAE_gain"] == 0. for r in strata_gains if r["stratum"] == "no_write")
            and all(r["MAE_gain"] > 0. for r in strata_gains if r["stratum"] == "recovered_support"),
            "Availability stratification or candidate sign changed")
    require(all(r["cells"] == (6 if r["fold"] == "equal_domain" else 3) for r in near_tail),
            "Near-tail comparisons used disjoint cells")
    altered = {k: v.copy() for k, v in base.items()}
    altered["anchor_encoded"][0] += .01
    try:
        verify_zero_drift(altered, base, write, "synthetic_failed_case")
    except ValueError:
        pass
    else:
        raise AssertionError("A no-write drift went undetected")
    tied = [{"source_native_point_MAPE": 1.0}, {"source_native_point_MAPE": 1.0 - .5*TOLERANCE}]
    require(earliest_best(tied) is tied[0], "Scalar tie did not retain earlier strength")

    def make_units(arms):
        return [dict(fold=f, arm=a, seed=s, name=unit_name(f,a,s)) for f, a, s in product(FOLDS, arms, SEEDS)]

    code = Path(__file__).resolve()
    with TemporaryDirectory(dir=ROOT) as folder:
        p = Path(folder)
        lock, seal = p / "lock.json", p / "seal.json"
        parent.json_write(lock, dict(units=make_units((SENSITIVE, SCALAR)),
                                    fit_units=make_units((SENSITIVE, *(SCALAR+s for s, _ in SCALAR_GRID))),
                                    code={code.relative_to(ROOT.resolve()).as_posix(): sha(code)}))
        parent.json_write(seal, dict(status="ALL_SOURCE_SELECTED", lock_sha256=sha(lock), selected={}))
        with patch("numpy.load", side_effect=AssertionError("An array was opened before the source seal")) as call:
            try:
                run(lock, seal, p / "grid.json", p, p / "results")
            except PermissionError:
                pass
            else:
                raise AssertionError("The scoring gate accepted an incomplete seal")
            require(not call.called and not (p / "results").exists(), "Array or output activity before the source seal")
    return dict(status="PASS", synthetic_only=True, real_target_arrays_read=0, arms=len(ARMS),
                comparison_pairs=len(COMPARISONS), strict_no_write_replay=True, no_partial_seal_access=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--seal", type=Path, default=SEAL)
    parser.add_argument("--grid", type=Path, default=GRID)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    args = parser.parse_args()
    result = self_test() if args.self_test else run(args.lock, args.seal, args.grid, args.private, args.public)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
