"""Replay the exact three-arm benchmark after the four new source fits are sealed."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from ..electrode_feasible_update import score as helpers
from ..electrode_sensitive_update import score as old
from ..shared_degradation_state_v1.data import ROOT, array_sha, read, sha
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import QUERY_RECORDS, load_role, verify_source_seal
from ..voltage_state_mamba_followup import score as parent


TAG = "electrode_feasible_joint_v1"
REPORT, PRIVATE, PUBLIC = ROOT / "research" / TAG, ROOT / ".cache" / TAG, ROOT / "results" / TAG
LOCK, SEAL = REPORT / "SOURCE_EXECUTION_LOCK.json", PRIVATE / "SOURCE_SELECTIONS_SEALED.json"
SCORING_LOCK = REPORT / "SCORING_LOCK.json"
STORAGE_ORDINARY, FEASIBLE, SOFT, FLEXIBLE = "ElectrodeOrdinary", "OrdinaryFeasible", "OrdinarySoft", "FlexibleQuery"
ARMS = (FEASIBLE, SOFT, FLEXIBLE)
COMPARISONS = ((FEASIBLE, SOFT), (FEASIBLE, FLEXIBLE), (SOFT, FLEXIBLE))
FOLDS, SEEDS, METRICS = parent.FOLDS, parent.SEEDS, parent.METRICS
SUPPORT_FIELDS = legacy.SUPPORT_FIELDS
require = parent.require


def paired_gains(rows, paired):
    differences = []
    for scope, values in (("seed", rows), ("paired_seed_mean", paired)):
        keys = ("fold", "window", "battery_id") + (("seed",) if scope == "seed" else ())
        for members in parent.groups(values, keys).values():
            arms = {r["arm"]: r for r in members}
            require(len(members) == len(ARMS) and set(arms) == set(ARMS)
                    and len({r["points"] for r in members}) == 1, "The three-arm battery support differs")
            for a, b in COMPARISONS:
                candidate, comparator = arms[a], arms[b]
                differences.append(dict(candidate=a, comparator=b, scope=scope, fold=candidate["fold"],
                                        seed=candidate.get("seed"), window=candidate["window"],
                                        battery_id=candidate["battery_id"], points=candidate["points"],
                                        **{m: comparator[m] - candidate[m] for m in METRICS}))
    return differences


def verify_code(lock, lock_path, scoring_lock_path=SCORING_LOCK):
    worktree = ROOT.resolve()
    for relative, expected in lock["code"].items():
        supplied = Path(relative)
        path = (worktree / supplied).resolve()
        require(not supplied.is_absolute() and path.is_relative_to(worktree) and sha(path) == expected,
                "A locked worktree-relative implementation file changed")
    scorer_key = Path(__file__).resolve().relative_to(worktree).as_posix()
    if scorer_key in lock["code"]:
        return None
    registration = read(scoring_lock_path)
    require(registration["source_lock_sha256"] == sha(lock_path)
            and registration["score_code_sha256"] == sha(__file__),
            "The separate scoring lock does not bind this scorer and source run")
    return sha(scoring_lock_path)


def source_fit(private, unit, digest, selected, scorer, role):
    name = unit["name"]
    directory = private / "fits" / name
    checkpoint, source, fit_path = directory / "selected.pt", directory / "source_predictions.npz", directory / "fit.json"
    fit = read(fit_path)
    identity = selected["selected"][name]
    require(fit["status"] == "COMPLETE" and fit["unit"] == unit and fit["lock_sha256"] == digest
            and sha(fit_path) == identity["fit_receipt_sha256"]
            and sha(checkpoint) == identity["checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
            and sha(source) == fit["source_predictions_sha256"], "A sealed source forecast or checkpoint changed")
    pred = legacy.archives(source, ("ids", "queries", "anchor"))
    require(np.array_equal(pred["ids"], role["ids"]) and np.isfinite(pred["anchor"]).all(),
            "The source prediction battery order or anchors changed")
    score = legacy.score(scorer, pred["queries"], role)[0]["full"]
    error = abs(score["point_MAPE"]-fit["source_native_point_MAPE"])
    require(error < 1e-12 and score["points"] == int(role["score_mask"].sum()), "Exact source metric replay failed")
    history = read(directory / "history.json")
    require([r["update"] for r in history] == [100, 200, 300], "Source validation schedule changed")
    best = helpers.earliest_best(history)
    require(best["update"] == fit["best_update"] and fit["samples"] == history[-1]["samples"]
            and abs(best["source_native_point_MAPE"] - score["point_MAPE"]) < 1e-10,
            "Recorded source checkpoint was not the locked earliest best")
    return fit, dict(unit=name, **identity, source_predictions_sha256=fit["source_predictions_sha256"],
                     source_native_point_MAPE=score["point_MAPE"], independent_source_MAPE_abs_difference=error,
                     points=score["points"], cells=score["cells"], best_update=fit["best_update"],
                     updates=fit["steps"], samples=fit["samples"], voltage_targets_seen=fit["voltage_targets_seen"])


def artifact(private, unit, arm, source_lock, verified, published=None):
    name = unit["name"]
    archive = private / "predictions" / f"{name}.npz"
    sidecar = archive.with_suffix(".json")
    receipt, archive_sha, sidecar_sha = read(sidecar), sha(archive), sha(sidecar)
    require(receipt["archive_sha256"] == archive_sha and receipt["lock_sha256"] == source_lock
            and receipt["selected_checkpoint_sha256"] == verified["checkpoint_sha256"],
            "A prediction does not match its selected source fit")
    result = dict(unit=name, arm=arm, archive_sha256=archive_sha, sidecar_sha256=sidecar_sha,
                  selected_checkpoint_sha256=verified["checkpoint_sha256"], source_lock_sha256=source_lock,
                  reused=arm != FEASIBLE)
    if published is not None:
        keys = ("unit", "archive_sha256", "sidecar_sha256", "selected_checkpoint_sha256", "source_lock_sha256")
        require(all(result[k] == published[k] for k in keys), "An earlier certified target forecast changed")
    return dict(unit, arm=arm), archive, result


def score_arrays(artifacts, frozen, scorer, write_support):
    rows, anchors, changes, identities, replay = [], [], [], [], []
    for unit, path, identity in artifacts:
        fold, arm, seed = (unit[k] for k in ("fold", "arm", "seed"))
        pack = legacy.archives(path, (*SUPPORT_FIELDS, "prediction_encoded", "anchor_encoded"))
        require(all(legacy.exact_match(pack[k], frozen[fold][k]) for k in SUPPORT_FIELDS)
                and np.array_equal(pack["query_records"], QUERY_RECORDS), "The frozen target scoring support changed")
        _, cells = legacy.score(scorer, pack["prediction_encoded"], pack, include_ids=True)
        rows.extend(dict(cell, fold=fold, arm=arm, seed=seed) for cell in cells)
        anchors.extend(parent.anchor_rows(pack, unit))
        error, delta = old.independently_replay(pack, cells, unit, scorer.WINDOWS)
        changes.extend(delta)
        replay.append(dict(unit=unit["name"], arm=arm, supported_cell_windows=len(cells), maximum_abs_error=error))
        identities.append(dict(identity, cells=len(pack["ids"])))
    tables, paired = parent.aggregate(rows)
    differences = paired_gains(rows, paired)
    near_tail, same_batteries = helpers.near_tail_rows(differences)
    tables.update(CANDIDATE_COMPARISONS=helpers.summarize_gains(differences), SAME_CELL_NEAR_TAIL=near_tail,
                  **parent.anchor_aggregate(anchors), **parent.change_aggregate(changes))
    if write_support:
        coverage, performance, comparison = helpers.separated_support(rows, differences, write_support)
        tables.update(WRITE_SUPPORT_COVERAGE=coverage, WRITE_SUPPORT_PERFORMANCE=performance,
                      WRITE_SUPPORT_COMPARISONS=comparison)
    protected = dict(PER_CELL_METRICS=rows, SEED_AVERAGED_CELL_METRICS=paired, PER_CELL_COMPARISONS=differences,
                     PER_CELL_NEAR_TAIL=same_batteries, PER_CELL_ANCHOR=anchors, PER_CELL_ANCHOR_AND_CHANGE=changes)
    return tables, protected, identities, replay


def authorize(lock_path, seal_path, private):
    lock = read(lock_path)
    helpers.verify_ordered_units(lock["units"], (STORAGE_ORDINARY,))
    scoring_registration = verify_code(lock, lock_path)
    digest = verify_source_seal(seal_path, lock_path, private / "fits")
    new_seal = read(seal_path)
    old_lock, old_seal, old_digest, fq_score, scorer, fq_units, fq_seal = old.authorize(old.LOCK, old.SEAL, old.PRIVATE)
    published_path = old.PUBLIC / "SCORING_RECEIPT.json"
    published = read(published_path)
    require(lock["soft_source_lock_sha256"] == old_digest == published["source_lock_sha256"]
            and lock["soft_source_seal_sha256"] == sha(old.SEAL) == published["source_seal_sha256"]
            and lock["soft_score_sha256"] == sha(published_path)
            and published["status"] == "COMPLETE" and published["evaluated_units"] == 16
            and published["historical_scorer_sha256"] == sha(scorer.__file__), "The original OrdinarySoft identity changed")
    parent_keys = ("parent_followup_lock_sha256", "parent_followup_seal_sha256", "parent_followup_score_sha256",
                   "parent_followup_source_replay_sha256", "reused_source_units", "frontends", "data", "cutoffs",
                   "max_steps", "effective_batch", "microbatch", "optimizer", "source_selection", "aux_weight",
                   "regularity_weight", "voltage_scale")
    require(all(lock[k] == old_lock[k] for k in parent_keys), "The matched parent protocol changed")
    if "voltage_weight_by_arm" in lock:
        require(lock["voltage_weight_by_arm"][STORAGE_ORDINARY] == old_lock["voltage_weight_by_arm"][STORAGE_ORDINARY],
                "Ordinary voltage objective differs")
    for name, bound in published["public_files"].items():
        require(sha(old.PUBLIC / name) == bound["sha256"], "A published historical grid score changed")

    soft_units = [unit for unit in old_lock["units"] if unit["arm"] == STORAGE_ORDINARY]
    helpers.verify_ordered_units(soft_units, (STORAGE_ORDINARY,))
    helpers.verify_ordered_units(fq_units, (FLEXIBLE,))
    require(set(lock["reused_soft_units"]) == {u["name"] for u in soft_units}, "The OrdinarySoft reuse census changed")
    soft_hashes = {row["unit"]: row for row in published["prediction_archives"]}
    fq_hashes = {row["unit"]: row for row in fq_score["prediction_archives"]}
    assets = ((FEASIBLE, lock["units"], private, new_seal, digest, None, None),
              (SOFT, soft_units, old.PRIVATE, old_seal, old_digest, lock["reused_soft_units"], soft_hashes),
              (FLEXIBLE, fq_units, parent.PRIVATE, fq_seal, old_lock["parent_followup_lock_sha256"],
               lock["reused_source_units"], fq_hashes))
    artifacts, audited, old_fits, new_fits = [], [], {}, {}
    for fold in FOLDS:
        val = load_role(fold, "val", include_physical=False)
        require(val["identity"] == lock["data"][fold]["val"], "Frozen source validation support changed")
        for arm, units, root, seal, lock_sha, reuse, hashes in assets:
            for unit in (u for u in units if u["fold"] == fold):
                name = unit["name"]
                fit, verified = source_fit(root, unit, lock_sha, seal, scorer, val)
                if arm == FEASIBLE:
                    new_fits[fold, unit["seed"]] = fit
                if arm == SOFT:
                    old_fits[fold, unit["seed"]] = fit
                if reuse is not None:
                    require(all(verified[k] == value for k, value in reuse[name].items()),
                            "Historical registered source artifacts changed")
                item = artifact(root, unit, arm, lock_sha, verified, None if hashes is None else hashes[name])
                if arm == FLEXIBLE:
                    require(all(item[2][k] == soft_hashes[name][k] for k in ("archive_sha256", "sidecar_sha256",
                                "selected_checkpoint_sha256", "source_lock_sha256")), "FlexibleQuery ancestry disagrees")
                artifacts.append(item)
                audited.append(dict(verified, arm=arm))
        del val
    exposures = ("steps", "samples", "voltage_targets_seen", "parameters_trainable")
    require(all(all(fit[k] == old_fits[key][k] for k in exposures) for key, fit in new_fits.items()),
            "New feasible training exposure or capacity differs from the OrdinarySoft control")
    repaired = {"repaired_source_lock_sha256": helpers.LOCK,
                "repaired_source_observation_sha256": helpers.RESEARCH / "SOURCE_OBSERVATION_CACHES.json",
                "repaired_target_observation_sha256": helpers.RESEARCH / "TARGET_OBSERVATION_CACHES.json"}
    require(all(sha(path) == lock[key] for key, path in repaired.items()), "The repaired observation lineage changed")
    tracked = read(repaired["repaired_target_observation_sha256"])
    require(tracked["status"] == "COMPLETE" and tracked["source_seal_sha256"] == sha(helpers.SEAL)
            and set(tracked["folds"]) == set(FOLDS), "Previous target observation caches are not sealed")
    return lock, digest, scorer, artifacts, audited, tracked["folds"], scoring_registration


def write_availability(fold, role, registered):
    cache = helpers.PRIVATE / "features" / fold / "test" / "full"
    receipt = read(cache / "receipt.json")
    names = role["ids"].astype(str)
    require(receipt == registered and receipt["status"] == "COMPLETE"
            and receipt["identity"]["ordered_cells_sha256"] == array_sha(names)
            and receipt["identity"]["role"] == "test" and receipt["identity"]["fold"] == fold,
            "Feature availability battery order changed")
    valid = role["point_mask"].any(axis=(2, 3))
    arrays = []
    for name, field in (("features.npz", "archive_sha256"), ("soft_features.npz", "soft_archive_sha256")):
        path = cache / name
        require(sha(path) == receipt[field], "The historical feature support archive changed")
        mask = legacy.archives(path, ("electrode_valid",))["electrode_valid"]
        require(mask.shape == valid.shape and mask.dtype == np.bool_, "Feature support shape or type changed")
        arrays.append((mask[:, 20:] & valid[:, 20:]).any(axis=1))
    return names, *arrays


def replay_historical_metrics(rows):
    with (old.PUBLIC / "DOMAIN_SEED_METRICS.csv").open(encoding="utf-8-sig", newline="") as stream:
        prior = {(row["arm"], row["fold"], int(row["seed"]), row["window"]): row for row in csv.DictReader(stream)}
    checked, error = 0, 0.
    for row in rows:
        if row["arm"] == FEASIBLE:
            continue
        storage = STORAGE_ORDINARY if row["arm"] == SOFT else FLEXIBLE
        previous = prior[storage, row["fold"], row["seed"], row["window"]]
        require(all(row[k] == int(previous[k]) for k in ("points", "cells")), "A reused target reduction changed support")
        error = max(error, *(abs(row[k] - float(previous[k])) for k in METRICS))
        checked += 1
    require(checked == 48 and error < 1e-12, "Historical target aggregated risks differ")
    return dict(replayed_domain_seed_window_rows=checked, maximum_abs_error=error)


def run(lock_path=LOCK, seal_path=SEAL, private=PRIVATE, public=PUBLIC):
    lock_path, seal_path, private, public = map(Path, (lock_path, seal_path, private, public))
    lock, digest, scorer, artifacts, source, availability, scoring_registration = authorize(lock_path, seal_path, private)
    frozen, write_support = {}, {}
    for fold in FOLDS:
        role = load_role(fold, "test", include_physical=False, source_seal=seal_path,
                         lock_path=lock_path, fits_dir=private / "fits")
        frozen[fold] = {k: role[k] for k in SUPPORT_FIELDS}
        write_support[fold] = write_availability(fold, role, availability[fold])
    results, protected, identities, target_replay = score_arrays(artifacts, frozen, scorer, write_support)
    historical_replay = replay_historical_metrics(results["DOMAIN_SEED_METRICS"])
    receipts = []
    for root, tables in ((public, results), (private / "summary", protected)):
        files = {}
        for name, rows in tables.items():
            path = root / (name + ".csv")
            parent.table(path, rows)
            files[path.name] = dict(sha256=sha(path), rows=len(rows))
        receipts.append(files)
    result = dict(status="COMPLETE", new_source_units=4, reused_source_units=8, evaluated_units=len(identities),
                  source_lock_sha256=digest, source_seal_sha256=sha(seal_path), code_sha256=sha(__file__),
                  scoring_lock_sha256=scoring_registration,
                  historical_scorer_sha256=sha(scorer.__file__), exact_source_replay=source,
                  exact_target_array_replay=target_replay, reused_target_public_replay=historical_replay,
                  arms=list(ARMS), folds=list(FOLDS), seeds=list(SEEDS), windows=scorer.WINDOWS,
                  prediction_archives=identities, public_files=receipts[0], private_files=receipts[1],
                  comparisons=[list(pair) for pair in COMPARISONS],
                  prediction_order="Interpolate encoded predictions in FP64, decode in FP32, reduce risks in FP64.",
                  aggregation="Paired fitted-seed risks per cell, then within-domain cell means and equal-domain mean.",
                  gain_definition="Comparator risk minus candidate risk. Positive favors candidate.",
                  support_note="The main cohort is frozen. Write support strata use certified features and the observed record mask.",
                  same_cell_scope="Both near and tail must have legal support on the same battery.",
                  anchor_scope="The separately observed-anchor subset is used only for anchor and de-anchored errors.",
                  limits="Two historically exposed domains and two fitted seeds. No confidence intervals.",
                  all_new_source_selections_verified_before_target_arrays=True, model_forwards=0, optimizer_updates=0,
                  **{k: lock[k] for k in ("soft_source_lock_sha256", "soft_source_seal_sha256", "soft_score_sha256",
                                         "repaired_source_lock_sha256", "repaired_source_observation_sha256",
                                         "repaired_target_observation_sha256", "parent_followup_lock_sha256")})
    parent.json_write(public / "SCORING_RECEIPT.json", result)
    return result


def self_test():
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    with TemporaryDirectory(dir=ROOT) as location:
        root = Path(location)
        code = Path(__file__).resolve()
        lock, seal = root / "lock.json", root / "seal.json"
        units = [dict(fold=f, arm=STORAGE_ORDINARY, seed=s, name=helpers.unit_name(f, STORAGE_ORDINARY, s))
                 for f, s in product(FOLDS, SEEDS)]
        parent.json_write(lock, dict(units=units, code={code.relative_to(ROOT.resolve()).as_posix(): sha(code)}))
        parent.json_write(seal, dict(status="ALL_SOURCE_SELECTED", lock_sha256=sha(lock), selected={}))
        with patch("numpy.load", side_effect=AssertionError("Attempt to open a target before the source seal")) as call:
            try:
                run(lock, seal, root, root / "results")
            except PermissionError:
                pass
            else:
                raise AssertionError("Incomplete source seal was accepted")
            require(not call.called and not (root / "results").exists(), "Array or output activity before the source seal")

        separate = root / "scoring_lock.json"
        outside_training = dict(units=units, code={})
        parent.json_write(lock, outside_training)
        parent.json_write(separate, dict(source_lock_sha256=sha(lock), score_code_sha256=sha(code)))
        require(verify_code(outside_training, lock, separate) == sha(separate), "Separate scoring registration failed")
        parent.json_write(separate, dict(source_lock_sha256="unrelated", score_code_sha256=sha(code)))
        try:
            verify_code(outside_training, lock, separate)
        except ValueError:
            pass
        else:
            raise AssertionError("A separate scoring registration from another run was accepted")

        frozen, supports, artifacts = {}, {}, []
        bias = {FEASIBLE: 0., SOFT: .1, FLEXIBLE: .2}
        ids = np.asarray(["synthetic_a", "synthetic_b"])
        y = np.full((2, 5000), .5, dtype=np.float32)
        mask = np.ones_like(y, bool)
        mask[:, :100] = False
        mask[1, 1000:] = False
        for fold, arm, seed in product(FOLDS, ARMS, SEEDS):
            name = helpers.unit_name(fold, arm, seed)
            assert arm in ARMS
            role = dict(ids=ids, domains=np.repeat(fold, 2), target_encoded=y, score_mask=mask,
                        query_records=QUERY_RECORDS, anchor_label_encoded=np.full(2, .5, np.float32),
                        anchor_capacity_state=np.asarray([1, 0], dtype=np.uint8))
            frozen[fold] = role
            supports[fold] = ids, np.asarray([True, True]), np.asarray([False, True])
            path = root / f"{name}.npz"
            np.savez(path, **role, prediction_encoded=np.full((2, 128), .5+bias[arm], np.float32),
                     anchor_encoded=np.full(2, .5+bias[arm], np.float32))
            artifacts.append((dict(name=name, fold=fold, arm=arm, seed=seed), path, dict(unit=name, arm=arm)))
        tables, protected, identities, replay = score_arrays(artifacts, frozen, legacy.benchmark(), supports)
        require(len(tables["DOMAIN_SEED_METRICS"]) == 72 and len(identities) == len(replay) == 12
                and len(tables["WRITE_SUPPORT_COVERAGE"]) == 14, "A scoring or support denominator changed")
        require(all(r["MAE_gain"] > 0 and r["MAE_improved_fraction"] == 1. for r in tables["CANDIDATE_COMPARISONS"]),
                "Paired gain sign or improved fraction changed")
        require(all(r["cells"] == (2 if r["fold"] == "equal_domain" else 1) for r in tables["SAME_CELL_NEAR_TAIL"]),
                "Near and tail were not restricted to the same batteries")
        require(all(r["delta_MAE"] < 1e-12 for r in protected["PER_CELL_ANCHOR_AND_CHANGE"])
                and all("battery_id" not in row for rows in tables.values() for row in rows),
                "The anchor-change identity or public aggregate privacy changed")
    return dict(status="PASS", synthetic_only=True, real_target_arrays_read=0, scored_units=12,
                comparison_pairs=len(COMPARISONS), full_source_seal_required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--seal", type=Path, default=SEAL)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    args = parser.parse_args()
    result = self_test() if args.self_test else run(args.lock, args.seal, args.private, args.public)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
