"""Recompute the selected source scores after the eight new source fits are sealed."""

import argparse
import math

import numpy as np

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import CUTOFFS, QUERY_RECORDS, load_role, verify_source_seal


TAG = "voltage_state_mamba_followup_v1"
PRIVATE, REPORT = ROOT / ".cache" / TAG, ROOT / "research" / TAG
LOCK, SEAL, FITS = REPORT / "SOURCE_EXECUTION_LOCK.json", PRIVATE / "SOURCE_SELECTIONS_SEALED.json", PRIVATE / "fits"
WEIGHTS = {"NoVoltage": 0., "FlexibleQuery": .1}
PARAMETERS = {"NoVoltage": 58671, "FlexibleQuery": 58664}
EXPECTED = {(fold, seed, arm) for fold in ("ISU_ILCC", "MATR") for seed in (2024, 3407) for arm in WEIGHTS}


def protocol():
    lock, digest = read(LOCK), sha(LOCK)
    old, old_seal, old_digest = legacy.source_seal()
    scorer = legacy.benchmark()
    original_source_replay = read(legacy.REPORT / "INDEPENDENT_SOURCE_REPLAY.json")
    keys = {(u["fold"], u["seed"], u["arm"]) for u in lock["units"]}
    fixed = ("frontends", "data", "external_code_sha256", "cutoffs", "effective_batch", "microbatch",
             "optimizer", "source_selection", "aux_weight", "voltage_scale", "regularity_weight")
    legacy.require(keys == EXPECTED and len(lock["units"]) == len(EXPECTED)
                   and lock["max_steps"] == old["max_steps"] == 300
                   and lock["voltage_weight_by_arm"] == WEIGHTS
                   and lock["parent_lock_sha256"] == old_digest
                   and lock["parent_source_seal_sha256"] == sha(legacy.SEAL)
                   and original_source_replay["lock_sha256"] == old_digest
                   and original_source_replay["historical_scorer_sha256"] == sha(scorer.__file__)
                   and all(lock[k] == old[k] for k in fixed), "The locked source protocol differs")
    for relative, checksum in lock["code"].items():
        legacy.require(sha(ROOT / relative) == checksum, "A locked source implementation file changed")
    reused = lock["reused_source_units"]
    expected_reuse = {u["name"] for u in old["units"] if u["arm"] in ("Shared", "Direct")}
    legacy.require(set(reused) == expected_reuse and len(expected_reuse) == 8, "Reused source IDs differ")
    for name, receipt in reused.items():
        old_fit = read(legacy.FITS / name / "fit.json")
        legacy.require(all(receipt[k] == v for k, v in old_seal["selected"][name].items())
                       and receipt["source_predictions_sha256"] == old_fit["source_predictions_sha256"]
                       == sha(legacy.FITS / name / "source_predictions.npz"), "Reused source predictions differ")
    caches = lock["source_token_caches"]
    legacy.require(set(caches) == set(old["frontends"]) and len(caches) == 4, "The registered source caches differ")
    for key, receipt in caches.items():
        archive = legacy.PRIVATE / "tokens" / (key.replace("/", "__") + ".npz")
        legacy.require(receipt["sha256"] == sha(archive) and receipt == read(archive.with_suffix(".json"))
                       and receipt["frontend"] == old["frontends"][key] and receipt["lock_sha256"] == old_digest,
                       "A reused source cache changed")
    return lock, digest, scorer


def source_packs(lock, fold):
    support, val = {}, None
    for role in ("train", "val"):
        pack = load_role(fold, role, include_physical=False)
        legacy.require(pack["identity"] == lock["data"][fold][role]
                       and np.array_equal(pack["query_records"], QUERY_RECORDS), "A source split or query changed")
        support[role] = dict(identity=pack["identity"], anchor_support_by_cutoff=dict(zip(
            map(str, CUTOFFS), pack["anchor_mask"].sum(0).astype(int).tolist())),
            query_loss_points=int(pack["query_loss_mask"].sum()), dense_score_points=int(pack["score_mask"].sum()))
        if role == "val":
            val = {key: pack[key] for key in ("ids", "domains", "target_encoded", "score_mask")}
    return support, val


def audit_unit(lock, digest, scorer, unit, support, pack):
    from torch import load

    fold, seed, arm, name = (unit[k] for k in ("fold", "seed", "arm", "name"))
    root = FITS / name
    history, fit = read(root / "history.json"), read(root / "fit.json")
    archive = root / "source_predictions.npz"
    legacy.require(fit["unit"] == unit and fit["status"] == "COMPLETE" and fit["lock_sha256"] == digest
                   and sha(root / "selected.pt") == fit["selected_checkpoint_sha256"]
                   and sha(archive) == fit["source_predictions_sha256"], f"Source fit identity differs for {name}")
    legacy.require([row["update"] for row in history] == [100, 200, 300]
                   and fit["parameters_trainable"] == PARAMETERS[arm], f"Optimizer schedule or capacity differs for {name}")
    old_root = legacy.FITS / f"{fold}__Shared__{seed}"
    old_fit, old_history = read(old_root / "fit.json"), read(old_root / "history.json")
    n, batch = support["train"]["identity"]["cells"], lock["effective_batch"]
    best, selected = float("inf"), None
    for row, original in zip(history, old_history, strict=True):
        epochs, rest = divmod(row["update"], math.ceil(n / batch))
        legacy.require(row["update"] == original["update"] and row["samples"] == original["samples"] == epochs*n+rest*batch,
                       f"Source battery presentations differ at update {row['update']} for {name}")
        if row["source_native_point_MAPE"] < best - 1e-12:
            best, selected = row["source_native_point_MAPE"], row["update"]
    legacy.require(fit["steps"] == old_fit["steps"] == 300 and fit["samples"] == old_fit["samples"] == history[-1]["samples"]
                   and fit["voltage_targets_seen"] == old_fit["voltage_targets_seen"] > 0
                   and fit["diagnostics"]["voltage"]["valid_points"] == old_fit["diagnostics"]["voltage"]["valid_points"],
                   f"Source sample or voltage presentation counts differ for {name}")
    resume_path = root / "resume.pt"
    resume = load(resume_path, map_location="cpu", weights_only=True)
    steps = {int(state["step"]) for state in resume["optimizer"]["state"].values()}
    legacy.require(resume["lock_sha256"] == digest and resume["update"] == 300 and steps == {300}
                   and resume["samples"] == fit["samples"] and resume["voltage_points"] == fit["voltage_targets_seen"]
                   and resume["best_update"] == selected, f"Serialized optimizer ledger differs for {name}")
    forecast = legacy.archives(archive, ("ids", "queries", "anchor"))
    legacy.require(np.array_equal(forecast["ids"], pack["ids"]) and forecast["anchor"].shape == (len(pack["ids"]),)
                   and np.isfinite(forecast["anchor"]).all(), f"Selected source forecast coverage differs for {name}")
    score = legacy.score(scorer, forecast["queries"], pack)[0]["full"]
    error = abs(score["point_MAPE"] - fit["source_native_point_MAPE"])
    legacy.require(score["points"] == support["val"]["dense_score_points"] and error < 1e-12
                   and selected == fit["best_update"] and abs(best - score["point_MAPE"]) < 1e-10,
                   f"Historical source scoring replay differs for {name}")
    return dict(fold=fold, seed=seed, arm=arm, updates=fit["steps"], best_update=selected,
                cells=score["cells"], points=score["points"], native_point_weighted_MAPE=score["point_MAPE"],
                abs_delta_from_fit=error, checkpoint_sha256=fit["selected_checkpoint_sha256"],
                fit_receipt_sha256=sha(root / "fit.json"), resume_checkpoint_sha256=sha(resume_path),
                source_forecast_sha256=fit["source_predictions_sha256"],
                same_seed_Shared_point_weighted_MAPE=old_fit["source_native_point_MAPE"],
                main_sample_presentations=fit["samples"], auxiliary_sample_presentations=fit["samples"],
                computed_masked_voltage_points=fit["voltage_targets_seen"], voltage_objective_weight=WEIGHTS[arm],
                voltage_points_with_nonzero_objective_weight=(fit["voltage_targets_seen"] if WEIGHTS[arm] else 0),
                source_validation_masked_voltage_points=fit["diagnostics"]["voltage"]["valid_points"])


def run(*, snapshot=False):
    lock, digest, scorer = protocol()
    if not snapshot:
        legacy.require(verify_source_seal(SEAL, LOCK, FITS) == digest, "The complete source seal differs")
    rows, supports, validation = [], {}, {}
    for unit in lock["units"]:
        fold, name = unit["fold"], unit["name"]
        if snapshot and not (FITS / name / "fit.json").is_file():
            continue
        if fold not in supports:
            supports[fold], validation[fold] = source_packs(lock, fold)
        rows.append(audit_unit(lock, digest, scorer, unit, supports[fold], validation[fold]))
    print(f"Exact source replay passed for {len(rows)}/{len(EXPECTED)} units", flush=True)
    if snapshot:
        for row in rows:
            print(row["fold"], row["seed"], row["arm"], row["native_point_weighted_MAPE"], flush=True)
        return
    result = dict(status="ALL_SOURCE_REPLAY_VERIFIED", audited_unit_count=len(rows), lock_sha256=digest,
                  source_seal_sha256=sha(SEAL), original_source_seal_sha256=lock["parent_source_seal_sha256"],
                  scoring_code_sha256=sha(scorer.__file__), audit_code_sha256=sha(__file__), source_support=supports,
                  verified_updates=sum(row["updates"] for row in rows), rows=rows,
                  max_abs_source_MAPE_difference=max(row["abs_delta_from_fit"] for row in rows),
                  any_target_arrays_read=False, model_forwards=0, optimizer_updates=0,
                  voltage_scope="Matched computed point counts with Shared. NoVoltage uses coefficient zero.")
    write(REPORT / "INDEPENDENT_SOURCE_REPLAY.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true", help="Verify finished receipts without writing output")
    run(snapshot=parser.parse_args().snapshot)
