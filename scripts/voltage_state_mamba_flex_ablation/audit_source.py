"""Replay sealed source predictions against the original exact SOH scorer."""

import argparse
import hashlib

import numpy as np

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba.source_data import verify_source_seal
from ..voltage_state_mamba_followup import audit_source as parent


TAG = "voltage_state_mamba_flex_ablation_v1"
PRIVATE, REPORT = ROOT / ".cache" / TAG, ROOT / "research" / TAG
LOCK, SEAL, FITS = REPORT / "SOURCE_EXECUTION_LOCK.json", PRIVATE / "SOURCE_SELECTIONS_SEALED.json", PRIVATE / "fits"
WEIGHTS = {"FlexNoVoltage": 0., "FlexFreeVoltage": .1}
PARAMETERS = {"FlexNoVoltage": 58664, "FlexFreeVoltage": 58862}
FOLDS, SEEDS = ("ISU_ILCC", "MATR"), (2024, 3407)
EXPECTED = {(fold, seed, arm) for fold in FOLDS for seed in SEEDS for arm in WEIGHTS}


def parent_identity():
    lock, digest, scorer = parent.protocol()
    legacy.require(verify_source_seal(parent.SEAL, parent.LOCK, parent.FITS) == digest,
                   "The parent source seal changed")
    seal = read(parent.SEAL)
    replay = parent.REPORT / "INDEPENDENT_SOURCE_REPLAY.json"
    replayed = read(replay)
    legacy.require(replayed["status"] == "ALL_SOURCE_REPLAY_VERIFIED" and replayed["audited_unit_count"] == 8
                   and replayed["lock_sha256"] == digest and replayed["source_seal_sha256"] == sha(parent.SEAL)
                   and replayed["scoring_code_sha256"] == sha(scorer.__file__), "The parent exact source replay changed")
    identities, units = {}, {}
    for unit in lock["units"]:
        if unit["arm"] != "FlexibleQuery":
            continue
        name = unit["name"]
        fit = read(parent.FITS / name / "fit.json")
        prediction = parent.FITS / name / "source_predictions.npz"
        legacy.require(sha(prediction) == fit["source_predictions_sha256"], "A parent source forecast changed")
        identities[name] = dict(seal["selected"][name], source_predictions_sha256=sha(prediction))
        units[unit["fold"], unit["seed"]] = unit
    legacy.require(set(units) == {(f, s) for f in FOLDS for s in SEEDS}, "Four matched parent units required")
    chain = dict(parent_followup_lock_sha256=digest, parent_followup_seal_sha256=sha(parent.SEAL),
                 parent_followup_source_replay_sha256=sha(replay),
                 parent_followup_score_sha256=sha(ROOT / "results" / parent.TAG / "SCORING_RECEIPT.json"))
    return lock, scorer, chain, identities, units


def protocol():
    lock, digest = read(LOCK), sha(LOCK)
    prior, scorer, chain, reused, parent_units = parent_identity()
    inherited = ("frontends", "data", "external_code_sha256", "source_token_caches", "max_steps", "cutoffs",
                 "effective_batch", "microbatch", "optimizer", "source_selection", "aux_weight",
                 "voltage_scale", "regularity_weight")
    keys = {(u["fold"], u["seed"], u["arm"]) for u in lock["units"]}
    legacy.require(keys == EXPECTED and len(lock["units"]) == len(EXPECTED)
                   and lock["reused_source_units"] == reused and lock["voltage_weight_by_arm"] == WEIGHTS
                   and lock["parameters_trainable_by_arm"] == PARAMETERS
                   and all(u["name"] == f"{u['fold']}__{u['arm']}__{u['seed']}" for u in lock["units"])
                   and all(lock[k] == v for k, v in chain.items())
                   and all(lock[k] == prior[k] for k in inherited) and lock["max_steps"] == 300,
                   "The two-arm source protocol differs")
    for relative, checksum in lock["code"].items():
        legacy.require(sha(ROOT / relative) == checksum, "A locked implementation file changed")
    return lock, digest, scorer, prior, chain, parent_units


def audit_fit(unit, reference, lock, digest, scorer, validation, parent_score):
    from torch import load

    fold, seed, arm, name = (unit[k] for k in ("fold", "seed", "arm", "name"))
    current, previous = FITS / name, parent.FITS / reference["name"]
    fit, old_fit = read(current / "fit.json"), read(previous / "fit.json")
    history, old_history = read(current / "history.json"), read(previous / "history.json")
    archive = current / "source_predictions.npz"
    legacy.require(fit["status"] == "COMPLETE" and fit["unit"] == unit and fit["lock_sha256"] == digest
                   and fit["source_predictions_sha256"] == sha(archive)
                   and fit["selected_checkpoint_sha256"] == sha(current / "selected.pt"),
                   f"New selected source artifacts differ for {name}")
    legacy.require(fit["steps"] == old_fit["steps"] == lock["max_steps"] == 300
                   and fit["parameters_trainable"] == PARAMETERS[arm]
                   and [r["update"] for r in history] == [100, 200, 300]
                   and [(r["update"], r["samples"]) for r in history]
                   == [(r["update"], r["samples"]) for r in old_history]
                   and fit["samples"] == old_fit["samples"] == history[-1]["samples"]
                   and fit["voltage_targets_seen"] == old_fit["voltage_targets_seen"] > 0
                   and fit["diagnostics"]["voltage"]["valid_points"] == old_fit["diagnostics"]["voltage"]["valid_points"],
                   f"New source training or voltage exposure differs for {name}")
    best, update = float("inf"), None
    for row in history:
        if row["source_native_point_MAPE"] < best - 1e-12:
            best, update = row["source_native_point_MAPE"], row["update"]
    resume_path = current / "resume.pt"
    resume = load(resume_path, map_location="cpu", weights_only=True)
    adamw_steps = {int(state["step"]) for state in resume["optimizer"]["state"].values()}
    legacy.require(resume["lock_sha256"] == digest and resume["update"] == 300 and adamw_steps == {300}
                   and resume["best_update"] == fit["best_update"] == update and resume["samples"] == fit["samples"]
                   and resume["voltage_points"] == fit["voltage_targets_seen"], f"AdamW ledger differs for {name}")
    forecasts = legacy.archives(archive, ("ids", "queries", "anchor"))
    legacy.require(np.array_equal(forecasts["ids"], validation["ids"])
                   and forecasts["anchor"].shape == (len(validation["ids"]),) and np.isfinite(forecasts["anchor"]).all(),
                   f"Source validation forecast support differs for {name}")
    actual = legacy.score(scorer, forecasts["queries"], validation)[0]["full"]
    error = abs(actual["point_MAPE"] - fit["source_native_point_MAPE"])
    legacy.require(actual["cells"] == parent_score["cells"] and actual["points"] == parent_score["points"]
                   and error < 1e-12 and abs(actual["point_MAPE"] - best) < 1e-10,
                   f"Historical source scorer differs for {name}")
    return dict(fold=fold, seed=int(seed), arm=arm, updates=fit["steps"], best_update=update,
                cells=actual["cells"], points=actual["points"], native_point_weighted_MAPE=actual["point_MAPE"],
                abs_delta_from_fit=error, parent_flexible_query_point_MAPE=parent_score["native_point_weighted_MAPE"],
                main_sample_presentations=fit["samples"], auxiliary_sample_presentations=fit["samples"],
                computed_masked_voltage_points=fit["voltage_targets_seen"], voltage_objective_weight=WEIGHTS[arm],
                voltage_points_with_nonzero_objective_weight=(fit["voltage_targets_seen"] if WEIGHTS[arm] else 0),
                source_validation_masked_voltage_points=fit["diagnostics"]["voltage"]["valid_points"],
                parameters_trainable=fit["parameters_trainable"], resume_checkpoint_sha256=sha(resume_path),
                checkpoint_sha256=fit["selected_checkpoint_sha256"], fit_receipt_sha256=sha(current / "fit.json"),
                source_forecast_sha256=fit["source_predictions_sha256"])


def batch_order_digest(seed, cells, batch_size, updates):
    chunks = (cells + batch_size - 1) // batch_size
    digest = hashlib.sha256()
    for epoch in range((updates + chunks - 1) // chunks):
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 20261030])).permutation(cells)
        count = min(chunks, updates - epoch * chunks)
        for position in range(count):
            block = order[position*batch_size:(position+1)*batch_size].astype("<i8")
            digest.update(len(block).to_bytes(4, "little"))
            digest.update(block.tobytes())
    return digest.hexdigest()


def add_compute_and_voltage(row, fit_path, lock):
    fit = read(fit_path)
    voltage = fit["diagnostics"]["voltage"]
    duration = fit["train_seconds"]
    legacy.require(np.isfinite(duration) and duration > 0 and voltage["valid_points"] > 0
                   and np.isfinite([voltage["MAE_mV"], voltage["RMSE_mV"]]).all(),
                   "Malformed source training cost or masked voltage diagnostic")
    return dict(row, recorded_training_seconds=duration, masked_voltage_validation=voltage,
                batch_order_sha256=batch_order_digest(row["seed"], lock["data"][row["fold"]]["train"]["cells"],
                                                     lock["effective_batch"], lock["max_steps"]))


def summarize(new, reused):
    output = []
    for fits, scope in ((new, "new"), (reused, "reused")):
        for (arm, fold), group in legacy.average(fits, ("arm", "fold")).items():
            legacy.require({member["seed"] for member in group} == set(SEEDS) and len(group) == len(SEEDS),
                           "A source arm-fold summary is missing a fitted seed")
            diagnostics = [member["masked_voltage_validation"] for member in group]
            legacy.require(len({d["valid_points"] for d in diagnostics}) == 1, "Seed-wise voltage support differs")
            output.append(dict(scope=scope, arm=arm, fold=fold,
                               source_native_point_MAPE_seed_mean=float(np.mean([m["native_point_weighted_MAPE"] for m in group])),
                               masked_voltage_MAE_mV_seed_mean=float(np.mean([d["MAE_mV"] for d in diagnostics])),
                               masked_voltage_RMSE_mV_seed_mean=float(np.mean([d["RMSE_mV"] for d in diagnostics])),
                               masked_voltage_validation_points_per_seed=diagnostics[0]["valid_points"],
                               recorded_training_seconds_sum=sum(m["recorded_training_seconds"] for m in group),
                               fitted_updates_sum=sum(m["updates"] for m in group),
                               new_updates_sum=sum(m["updates"] for m in group) if scope == "new" else 0,
                               best_updates={str(m["seed"]): m["best_update"] for m in group}))
    return output


def run(*, snapshot=False):
    lock, digest, scorer, prior, chain, parent_units = protocol()
    if not snapshot:
        legacy.require(verify_source_seal(SEAL, LOCK, FITS) == digest, "The eight new source units are not sealed")
    support, validation, parent_rows, rows = {}, {}, {}, []
    for unit in lock["units"]:
        fold, seed, name = (unit[k] for k in ("fold", "seed", "name"))
        if snapshot and not (FITS / name / "fit.json").is_file():
            continue
        if fold not in support:
            support[fold], validation[fold] = parent.source_packs(lock, fold)
        key = fold, seed
        if key not in parent_rows:
            checked = parent.audit_unit(prior, chain["parent_followup_lock_sha256"], scorer,
                                        parent_units[key], support[fold], validation[fold])
            parent_rows[key] = add_compute_and_voltage(checked, parent.FITS / parent_units[key]["name"] / "fit.json", prior)
        checked = audit_fit(unit, parent_units[key], lock, digest, scorer, validation[fold], parent_rows[key])
        checked = add_compute_and_voltage(checked, FITS / name / "fit.json", lock)
        legacy.require(checked["batch_order_sha256"] == parent_rows[key]["batch_order_sha256"],
                       "A new unit has a different registered batch schedule")
        rows.append(checked)
    print(f"Exact source replay passed for {len(rows)}/8 new units and {len(parent_rows)}/4 reused units", flush=True)
    if snapshot:
        return
    result = dict(status="ALL_SOURCE_REPLAY_VERIFIED", audited_unit_count=len(rows), audited_reused_units=len(parent_rows),
                  lock_sha256=digest, source_seal_sha256=sha(SEAL), **chain, scoring_code_sha256=sha(scorer.__file__),
                  audit_code_sha256=sha(__file__), source_support=support, rows=rows,
                  reused_rows=list(parent_rows.values()), source_summary_by_arm_fold=summarize(rows, list(parent_rows.values())),
                  verified_updates=sum(row["updates"] for row in rows),
                  max_abs_source_MAPE_difference=max(row["abs_delta_from_fit"] for row in rows),
                  any_target_arrays_read=False, model_forwards=0, optimizer_updates=0,
                  registered_batch_digest="SHA-256 of length-prefixed little-endian int64 ordered source-train rows for 300 FAIR batches",
                  recorded_training_time_scope="Per-fit loop through final scheduled validation. Token and geometry creation and final selected-checkpoint diagnostics are outside this timer.",
                  voltage_scope="Computed masked voltage supports match FlexibleQuery. FlexNoVoltage uses coefficient zero.")
    write(REPORT / "INDEPENDENT_SOURCE_REPLAY.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true", help="Verify finished receipts without writing output")
    run(snapshot=parser.parse_args().snapshot)
