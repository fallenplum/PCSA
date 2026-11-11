"""Independent source replay and all120-source-sealed target evaluation."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c
from . import train as training
from .model import initialized_model
from .acceptance import validate_receipt
from scripts.viq10lodo_baseline_repair import io
from scripts.viq10lodo_baseline_repair.evaluate import (cohort_checks, independent_score, load_archive)
from scripts.mamba_flow_fair_confirmation.replay import Checks, interpolate
from scripts.signal_only_4lodo_epo.train import state_hash


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fit_receipt(unit, verified_lock_sha=None):
    if verified_lock_sha is None:
        c.verify_lock()
        verified_lock_sha = c.sha(c.lock_path())
    path = c.PUBLIC / "fits" / (unit["name"] + ".json")
    receipt = c.read(path)
    c.require(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit
              and receipt.get("new_fit") is True and receipt.get("target_scored") is False
              and receipt.get("source_only") is True and receipt.get("global_denominator_preserved") is True
              and receipt.get("lock_sha256") == verified_lock_sha
              and receipt.get("configuration") == c.configuration(unit["arm"])
              and receipt.get("update0_eligible") is False and receipt.get("selected_update", 0) > 0,
              "SOURCE_ADAPT_COMPLETED_FIT_IDENTITY_REQUIRED")
    acceptance = c.read(c.PUBLIC / "acceptance" / (unit["arm"] + ".json"))
    validate_receipt(acceptance, unit["arm"], receipt["lock_sha256"])
    return receipt


def selected_payload(unit, receipt):
    """Authenticate an original full checkpoint or a separately bound thin asset."""
    root = c.PRIVATE / "fits" / unit["name"]
    bindings_path = c.PRIVATE / "EVALUATION_MODEL_BINDINGS.json"
    bindings = c.read(bindings_path) if bindings_path.is_file() else {}
    bindings = bindings.get("units", bindings)
    if unit["name"] in bindings:
        entry = bindings[unit["name"]]
        relative = Path(entry["model_only_relative_path"])
        path = (c.PRIVATE / relative).resolve()
        c.require(not relative.is_absolute() and path.is_relative_to(c.PRIVATE.resolve())
                  and entry["selected_checkpoint_sha256"] == receipt["selected_checkpoint_sha256"]
                  and c.sha(path) == entry["model_only_sha256"], "MODEL_ONLY_ASSET_BINDING_CHANGED")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        c.require(saved.get("original_selected_checkpoint_sha256") == receipt["selected_checkpoint_sha256"]
                  and saved.get("model_state_sha256") == state_hash(saved["model"]),
                  "MODEL_ONLY_STATE_OR_ORIGINAL_CHECKPOINT_IDENTITY_CHANGED")
        identity = dict(kind="model_only", artifact_sha256=entry["model_only_sha256"],
                        binding_entry_sha256=canonical_sha(entry),
                        original_selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"])
    else:
        path = root / "selected.pt"
        c.require(c.sha(path) == receipt["selected_checkpoint_sha256"], "ORIGINAL_SELECTED_CHECKPOINT_SHA_CHANGED")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        identity = dict(kind="full_original_selected", artifact_sha256=receipt["selected_checkpoint_sha256"],
                        original_selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"])
    c.require(saved["unit"] == unit and saved["lock_sha256"] == receipt["lock_sha256"]
              and saved["initial_state_sha256"] == receipt["initial_state_sha256"]
              and saved["configuration"] == receipt["configuration"]
              and saved["state"]["epoch"] == receipt["selected_epoch"]
              and saved["state"]["update"] == receipt["selected_update"], "SELECTED_PAYLOAD_COORDINATES_CHANGED")
    identity["model_state_sha256"] = state_hash(saved["model"])
    return saved, identity


def replay_steps(root, unit, receipt, pack, checks):
    files = sorted((root / "steps").glob("update_*.json"))
    c.require(len(files) == receipt["successful_updates"] == receipt["attempts"], "LOGICAL_STEP_LEDGER_COUNT_CHANGED")
    config = receipt["configuration"]
    arrays = training.source_arrays(pack, unit["arm"])
    count, epoch, cursor, samples = len(pack["raw"]), 0, 0, 0
    order, checkpoints = None, {}
    sums, counts = dict(query=0.0, anchor=0.0), dict(query=0, anchor=0)
    for update, path in enumerate(files, 1):
        c.require(path.name == "update_" + str(update).zfill(7) + ".json", "LOGICAL_STEP_SEQUENCE_GAP")
        row = c.read(path)
        if row["epoch"] != epoch:
            c.require(row["epoch"] == epoch + 1 and (epoch == 0 or cursor == count), "SOURCE_SHUFFLE_EPOCH_OR_CURSOR_CHANGED")
            epoch, cursor = row["epoch"], 0
            order = np.random.default_rng(np.random.SeedSequence(
                [unit["seed"], epoch, config["epoch_shuffle_seed_suffix"]])).permutation(count)
        batch = order[cursor:cursor + config["effective_batch"]]
        c.require(len(batch) > 0 and row["status"] == "COMPLETE"
                  and row["physical_optimizer_step_success"] is True and row["gradient_finite"] is True
                  and row["native_auxiliary_objectives"] == [], "REGISTERED_FINITE_NATIVE_UPDATE_REQUIRED")
        denominator = training.batch_denominators(arrays, batch)
        cursor += len(batch)
        samples += len(batch)
        expected = dict(unit_name=unit["name"], epoch=epoch, update=update, attempt=update,
                        cursor_after=cursor, samples=len(batch), denominators=denominator,
                        loss_counts=denominator, target_scored=False,
                        forward_microbatches=math.ceil(len(batch) / config["microbatch"]))
        checks.compare({key: row[key] for key in expected}, expected, unit["name"] + "/logical_step")
        for key in sums:
            c.require(math.isfinite(row["loss_sums"][key]) and row["loss_sums"][key] >= 0, "NONFINITE_LOGICAL_STEP_LOSS_SUM")
            sums[key] += row["loss_sums"][key]
            counts[key] += row["loss_counts"][key]
        if update % config["validation_interval"] == 0:
            checkpoints[update] = dict(epoch=epoch, attempt=update, sample_presentations=samples,
                **{key + "_sum": value for key, value in sums.items()},
                **{key + "_count": value for key, value in counts.items()})
            sums, counts = dict(query=0.0, anchor=0.0), dict(query=0, anchor=0)
    checks.compare(epoch, receipt["epochs_completed"], "logical_final_epoch")
    checks.compare(training.physical_work(root), receipt["physical_work"], "retained_physical_work_accounting")
    return checkpoints, dict(logical_updates=len(files), sample_presentations=samples,
        gradient_intents_required=False, ledger_scope="committed logical steps and reconstructed source shuffle/support")


def replay_history(root, unit, receipt, pack, checks, step_checkpoints):
    c.require(c.sha(root / "history.json") == receipt["history_sha256"], "VALIDATION_HISTORY_SHA_CHANGED")
    history = c.read(root / "history.json")
    config = receipt["configuration"]
    c.require(len(history) == receipt["validations_completed"] and bool(history), "ALL_VALIDATION_CANDIDATES_REQUIRED")
    best, selected_update, selected_epoch, stale, stopped = None, None, None, 0, False
    for number, row in enumerate(history, 1):
        update = number * config["validation_interval"]
        c.require(not stopped and row["validation_index"] == number and row["update"] == update
                  and update <= config["max_successful_updates"], "VALIDATION_BUDGET_OR_ORDER_CHANGED")
        checks.compare({key: row[key] for key in step_checkpoints[update]}, step_checkpoints[update], "validation_logical_support")
        relative = Path(row["compact_validation_path"])
        path = (root / relative).resolve()
        c.require(not relative.is_absolute() and path.is_relative_to(root.resolve())
                  and c.sha(path) == row["compact_validation_sha256"], "SOURCE_CANDIDATE_IDENTITY_CHANGED")
        archive = load_archive(path)
        c.require(set(archive) == {"queries", "learned_anchor"}, "COMPACT_SOURCE_CANDIDATE_FIELDS_CHANGED")
        archive.update(prediction=interpolate(archive["queries"]), **{key: pack[key] for key in io.ARCHIVE_FIELDS})
        cohort_checks(archive, pack)
        scores, _ = independent_score(archive, checks, unit["name"] + "/candidate_" + str(update))
        checks.compare(scores, row["source_validation"], "native_source_candidate_scores")
        value = scores["full"]["point_MAPE"]
        improved = best is None or value < best - config["selection_tie_tolerance"]
        if improved:
            best, selected_update, selected_epoch, stale = value, update, row["epoch"], 0
        elif update > config["patience_reset_through_update"]:
            stale += 1
        else:
            stale = 0
        checks.compare(dict(selected=improved, best_update=selected_update, best_epoch=selected_epoch, stale=stale),
                       {key: row[key] for key in ("selected", "best_update", "best_epoch", "stale")}, "source_checkpoint_selection")
        checks.compare(row["learning_rate_next_update"], [config["learning_rate"]], "constant_learning_rate")
        stopped = (update >= config["earliest_stopping_update"] and stale >= config["patience"]
                   or update >= config["max_successful_updates"])
    c.require(stopped and selected_update > 0, "HISTORY_HAS_NO_REGISTERED_TERMINATION")
    checks.compare(selected_update, receipt["selected_update"], "selected_update")
    checks.compare(selected_epoch, receipt["selected_epoch"], "selected_epoch")
    checks.compare(history[-1]["update"], receipt["successful_updates"], "final_logical_update")
    checks.compare(best, receipt["source_validation"]["full"]["point_MAPE"], "selected_source_value")
    expected_stop = "PATIENCE" if stale >= config["patience"] else "SUCCESSFUL_UPDATE_CAP"
    checks.compare(expected_stop, receipt["stop_reason"], "registered_stop_reason")
    return len(history)


def verified_source_replay(unit, receipt):
    path = c.PUBLIC / "source_replay_receipts" / (unit["name"] + ".json")
    replay = c.read(path)
    archive = c.PRIVATE / "evaluations" / unit["name"] / "source.npz"
    c.require(replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("unit") == unit
              and replay.get("target_scored") is False and replay.get("target_used_for_selection") is False
              and replay.get("new_optimizer_updates") == 0 and replay.get("independent_checks", 0) > 0
              and replay.get("evaluator_sha256") == c.sha(Path(__file__))
              and replay.get("lock_sha256") == receipt["lock_sha256"]
              and replay.get("fit_receipt_sha256") == c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json"))
              and replay.get("selected_checkpoint_sha256") == receipt["selected_checkpoint_sha256"]
              and replay.get("validation_candidates_replayed") == receipt["validations_completed"]
              and replay["logical_step_ledger"]["logical_updates"] == receipt["successful_updates"]
              and replay.get("maximum_restored_all_prediction_encoded_difference", math.inf) <= 1e-10
              and c.sha(archive) == replay["outputs"]["source"]["archive_sha256"], "ALL_CANDIDATE_SOURCE_REPLAY_NOT_CERTIFIED")
    return replay, c.sha(path)


def source_seal_units():
    c.verify_lock()
    lock_sha = c.sha(c.lock_path())
    units = c.units()
    c.require(len(units) == 120, "EXACT120_SOURCE_UNITS_REQUIRED")
    result = {}
    for unit in units:
        receipt = fit_receipt(unit, verified_lock_sha=lock_sha)
        replay, replay_sha = verified_source_replay(unit, receipt)
        result[unit["name"]] = dict(fit_receipt_sha256=c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")),
            source_replay_receipt_sha256=replay_sha, selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"],
            selected_model_state_sha256=replay["selected_model_state_sha256"],
            source_archive_sha256=replay["outputs"]["source"]["archive_sha256"],
            validation_candidates_replayed=receipt["validations_completed"])
    return result


def seal_all_source():
    with c.process_lock(c.PRIVATE / "locks" / "source_seal.lock"):
        rows = source_seal_units()
        seal = dict(status="ALL_120_SOURCE_SELECTED", lock_sha256=c.sha(c.lock_path()), units=rows,
                    evaluator_sha256=c.sha(Path(__file__)), target_scored=False, new_optimizer_updates=0,
                    acceptance_receipt_sha256={arm: c.sha(c.PUBLIC / "acceptance" / (arm + ".json")) for arm in c.ARMS})
        path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
        if path.is_file():
            c.require(c.read(path) == seal, "EXISTING_120_SOURCE_SEAL_CHANGED")
        else:
            c.write(path, seal)
        return seal


def verify_all_source_gate():
    path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal = c.read(path)
    c.require(seal.get("status") == "ALL_120_SOURCE_SELECTED" and seal.get("target_scored") is False
              and seal.get("new_optimizer_updates") == 0 and seal.get("lock_sha256") == c.sha(c.lock_path())
              and seal.get("evaluator_sha256") == c.sha(Path(__file__))
              and seal["acceptance_receipt_sha256"] ==
                  {arm: c.sha(c.PUBLIC / "acceptance" / (arm + ".json")) for arm in c.ARMS}
              and seal["units"] == source_seal_units(), "ALL120_SOURCE_SELECTIONS_AND_REPLAYS_REQUIRED_BEFORE_TARGET")
    return c.sha(path)


def archive_output(path, output, pack):
    c.require(path.resolve().is_relative_to(c.PRIVATE.resolve()), "THIS_STAGE_PRIVATE_ARCHIVE_REQUIRED")
    np.testing.assert_array_equal(output["prediction"], interpolate(output["queries"]))
    c.save_npz(path, **output, **{key: pack[key] for key in io.ARCHIVE_FIELDS})


def eval_one(unit, device="cuda", source_only=False):
    with c.process_lock(c.PRIVATE / "evaluation_locks" / (unit["name"] + ".lock")):
        seal_sha = None if source_only else verify_all_source_gate()
        receipt = fit_receipt(unit)
        root = c.PRIVATE / "fits" / unit["name"]
        checks, started = Checks(), time.perf_counter()
        source = c.load_source(unit["fold"], "val")
        train = c.load_source(unit["fold"], "train")
        checkpoints, ledger = replay_steps(root, unit, receipt, train, checks)
        del train
        candidates = replay_history(root, unit, receipt, source, checks, checkpoints)
        expected_path = root / "source_validation.npz"
        c.require(c.sha(expected_path) == receipt["validation_archive_sha256"], "ORIGINAL_SELECTED_SOURCE_ARCHIVE_CHANGED")
        expected = load_archive(expected_path)
        cohort_checks(expected, source)
        network, metadata = initialized_model(unit)
        c.require(metadata["initial_state_sha256"] == receipt["initial_state_sha256"], "FRESH_CANONICAL_INITIALIZATION_CHANGED")
        saved, selected_identity = selected_payload(unit, receipt)
        network.load_state_dict(saved["model"], strict=True)
        selected_state_sha = state_hash(network.state_dict())
        del saved
        network.to(device).eval()
        restored = io.predict(network, source, device, receipt["configuration"]["microbatch"])
        maximum = 0.0
        for key in ("queries", "learned_anchor", "prediction"):
            difference = float(np.max(np.abs(expected[key] - restored[key])))
            maximum = max(maximum, difference)
            c.require(math.isfinite(difference) and difference <= 1e-10, "SAME_FP32_SOURCE_FRESH_RESTORE_FAILED_" + key)
        c.require(state_hash(network.state_dict()) == selected_state_sha, "SOURCE_INFERENCE_MUTATED_SELECTED_STATE")
        restored_archive = dict(restored, **{key: source[key] for key in io.ARCHIVE_FIELDS})
        source_scores, _ = independent_score(restored_archive, checks, unit["name"] + "/fresh_source")
        checks.compare(source_scores, receipt["source_validation"], "selected_source_restore_score")
        roles = [("source", source, restored)]
        if not source_only:
            replay, _ = verified_source_replay(unit, receipt)
            c.require(replay["selected_model_state_sha256"] == selected_state_sha, "TARGET_SELECTED_STATE_DIFFERS_FROM_SEALED_SOURCE")
            c.require(verify_all_source_gate() == seal_sha, "SOURCE_SEAL_CHANGED_BEFORE_TARGET_INPUT_ACCESS")
            target = c.old.load_data(unit["fold"], "test", include_reference=False,
                                     include_capacity_state=False, include_aux_life=False)
            roles.append(("target", target, io.predict(network, target, device, receipt["configuration"]["microbatch"])))
        outputs = {}
        for role, pack, output in roles:
            path = c.PRIVATE / "evaluations" / unit["name"] / (role + ".npz")
            if path.is_file():
                existing = load_archive(path)
                cohort_checks(existing, pack)
                for key in ("queries", "learned_anchor", "prediction"):
                    np.testing.assert_array_equal(existing[key], output[key])
            else:
                archive_output(path, output, pack)
            archive = load_archive(path)
            cohort_checks(archive, pack)
            scores, cells = independent_score(archive, checks, unit["name"] + "/" + role)
            c.write(c.PRIVATE / "evaluations" / unit["name"] / (role + "_cells.json"), cells)
            outputs[role] = dict(scoring=scores, cells=len(pack["ids"]), archive_sha256=c.sha(path),
                scaler_sha256=str(pack["scaler_sha256"]),
                query_records_sha256=hashlib.sha256(np.ascontiguousarray(pack["query_records"]).tobytes()).hexdigest())
        c.require(state_hash(network.state_dict()) == selected_state_sha, "EVALUATION_MUTATED_SELECTED_STATE")
        result = dict(status="COMPLETE_SOURCE_ONLY" if source_only else "COMPLETE", unit=unit,
            lock_sha256=receipt["lock_sha256"], fit_receipt_sha256=c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")),
            selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"], selected_model_state_sha256=selected_state_sha,
            initial_state_sha256=metadata["initial_state_sha256"], selected_evaluation_asset=selected_identity,
            evaluator_sha256=c.sha(Path(__file__)), source_selection_seal_sha256=seal_sha,
            validation_candidates_replayed=candidates, logical_step_ledger=ledger, outputs=outputs,
            maximum_restored_all_prediction_encoded_difference=maximum, independent_checks=checks.count,
            maximum_scoring_difference=checks.maximum_absolute_difference, target_scored=not source_only,
            target_used_for_selection=False, new_optimizer_updates=0, seconds=time.perf_counter() - started)
        folder = "source_replay_receipts" if source_only else "evaluation_receipts"
        destination = c.PUBLIC / folder / (unit["name"] + ".json")
        if destination.is_file():
            prior = c.read(destination)
            c.require(prior["selected_model_state_sha256"] == selected_state_sha
                      and all(prior["outputs"][role]["archive_sha256"] == values["archive_sha256"]
                              for role, values in outputs.items()), "REPEATED_EVALUATION_IDENTITY_CHANGED")
            c.write(c.PRIVATE / "evaluations" / unit["name"] / ("previous_receipt_" + str(time.time_ns()) + ".json"), prior)
        c.write(destination, result)
        del network, source, expected, restored, roles
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=c.ARMS)
    parser.add_argument("--fold", choices=c.FOLDS)
    parser.add_argument("--seed", type=int, choices=c.SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--seal-source", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.seal_source:
        print("ALL_SOURCE_SEALED", len(seal_all_source()["units"]), flush=True)
        return
    selected = [unit for unit in c.units() if (args.arm is None or unit["arm"] == args.arm)
                and (args.fold is None or unit["fold"] == args.fold)
                and (args.seed is None or unit["seed"] == args.seed)]
    for unit in selected:
        result = eval_one(unit, args.device, args.source_only)
        print("SOURCE_ADAPT_EVALUATION", unit["name"], result["status"], flush=True)


if __name__ == "__main__":
    main()
