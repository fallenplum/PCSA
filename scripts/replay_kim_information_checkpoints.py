"""Restore 27 new + 9 reused final predictors after the information barrier.

No fits, scaler fits, optimizer, or target-file opens. The ordinary runner's
verified_lock/verify_complete also hash TARGETS bytes, so this replay instead
audits their input/implementation/receipt/barrier bindings without dereferencing
target_path. Target identities are inherited declarations, not rechecked here.
This is persisted-artifact replay of the same algorithms, not an independent
model implementation or reproduction of training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import kim_information_features as features
import kim_operation_baseline_core as core
import replay_kim_operation_final_checkpoints as legacy_replay
import run_kim_information_controls as runner


REPO = Path(__file__).resolve().parents[1]
ATOL, RTOL = legacy_replay.ATOL, legacy_replay.RTOL
sha, read, write_new = legacy_replay.sha, legacy_replay.read, legacy_replay.write_new
safe = legacy_replay.safe
load_cached_inputs, load_grid, compare = (
    legacy_replay.load_cached_inputs, legacy_replay.load_grid, legacy_replay.compare)


def expected_identity():
    """Code-only check; deliberately not runner.verified_lock (target hashing)."""
    return runner.identity()


def legacy_roots():
    return runner.OLD_PRIVATE, runner.OLD_PUBLIC


def _check_source_identity(identity, required):
    if not isinstance(identity, dict) or not required.issubset(identity):
        raise ValueError("REPLAY_IMPLEMENTATION_IDENTITY_MISSING")
    for relative, expected in identity.items():
        if sha(safe(REPO, relative)) != expected:
            raise ValueError("REPLAY_IMPLEMENTATION_IDENTITY_DRIFT")


def _audit_unit(unit, private_root, public_root, cases, source, information,
                grid_sha256, receipt_sha256):
    """All unit paths are target-refused before the legacy receipt verifier."""
    directory = private_root / "units" / unit["unit"]
    done_path = directory / "DONE.json"
    receipt_path = public_root / "units" / (unit["unit"] + ".json")
    done, receipt = read(done_path), read(receipt_path)
    for relative in done.get("artifacts", {}):
        safe(directory, relative)  # Refuse even opaque access to TARGETS.
    if (done.get("unit_spec") != unit or receipt.get("unit_spec") != unit
            or done.get("heldout_target_decodes") != 0
            or done.get("prediction_cells") != 24 or done.get("prediction_slots") != 20):
        raise ValueError("REPLAY_UNIT_ROLE_OR_IDENTITY_DRIFT")
    # This verifier only opens unit receipts/artifacts/fit ledgers, not products.
    runner.verify_completed(unit, private_root, public_root)
    if sha(receipt_path) != receipt_sha256:
        raise ValueError("REPLAY_PUBLISHED_UNIT_RECEIPT_DRIFT")
    if receipt["predictions_sha256"] != grid_sha256:
        raise ValueError("REPLAY_PUBLISHED_GRID_DRIFT")
    model_file = "MODEL.pt" if unit["family"] == "MLP" else "MODEL.joblib"
    required = ["HELDOUT_CASES.json", "PREDICTIONS.npz", "fits/FINAL/FIT_DONE.json",
                "fits/FINAL/SCALER.json", "fits/FINAL/PREDICTIONS.npz", "fits/FINAL/" + model_file]
    artifacts = {}
    for relative in required:
        actual = sha(safe(directory, relative))
        if done.get("artifacts", {}).get(relative) != actual:
            raise ValueError("REPLAY_FINAL_ARTIFACT_BINDING")
        artifacts[relative] = actual
    final = read(directory / "fits/FINAL/FIT_DONE.json")
    if (any(final.get(k) != unit[k] for k in ("family", "information", "seed"))
            or final.get("fitting_cells") != 48
            or any(final.get(k) != 1 for k in
                   ("scaler_fits", "shared_predictor_fit_attempts", "completed_shared_predictor_fits"))):
        raise ValueError("REPLAY_FINAL_FIT_IDENTITY")
    for filename in ("SCALER.json", "PREDICTIONS.npz", model_file):
        if final.get("artifacts", {}).get(filename) != artifacts["fits/FINAL/" + filename]:
            raise ValueError("REPLAY_FINAL_FIT_ARTIFACT_BINDING")
    held = [c for c in cases if c["fold"] == unit["fold"]]
    if read(directory / "HELDOUT_CASES.json") != [
            {k: c[k] for k in ("uid", "group", "first_category", "fold", "rep", "order")} for c in held]:
        raise ValueError("REPLAY_HELDOUT_ROW_IDENTITY_DRIFT")
    return dict(name=("NEW_" if source == "NEW" else "REUSED_HO_") + unit["unit"],
                unit=unit, source=source, information=information, directory=directory,
                held=held, fitting_ids=[c["uid"] for c in cases if c["fold"] != unit["fold"]],
                model_file=model_file, selected_epoch=final.get("best_epoch"), artifacts=artifacts,
                done_sha256=sha(done_path), receipt_sha256=sha(receipt_path))


def audit_barrier(private_root, public_root):
    """Metadata/input audit equivalent in scope; never rehash target bytes."""
    private_root, public_root = Path(private_root), Path(public_root)
    lock_path, public_path = private_root / "LOCK.json", public_root / "EXECUTION_LOCK.json"
    freeze_path, attest_path = public_root / "PREDICTION_FREEZE.json", public_root / "PUBLICATION_ATTESTATION.json"
    lock, public, freeze, attest = map(read, (lock_path, public_path, freeze_path, attest_path))
    if (lock.get("schema") != "KIM_INFORMATION_CONTROLS_LOCK_V1"
            or lock.get("identity") != expected_identity()
            or public.get("identity") != lock["identity"]
            or public.get("private_lock_sha256") != sha(lock_path)
            or freeze.get("private_lock_sha256") != sha(lock_path)
            or freeze.get("public_execution_lock_sha256") != sha(public_path)
            or freeze.get("schema") != "KIM_INFORMATION_PREDICTION_FREEZE_V1"
            or freeze.get("status") != "ALL_27_NEW_AND_9_REUSED_GRIDS_FROZEN_NOT_SCORED"
            or freeze.get("completed_shared_fits") != 99
            or freeze.get("completed_final_units") != 27 or freeze.get("reused_final_units") != 9
            or freeze.get("heldout_target_decodes_for_scoring") != 0):
        raise ValueError("REPLAY_ALL_27_NEW_AND_9_REUSED_BARRIER_REQUIRED")
    _check_source_identity(lock["identity"], {
        "scripts/kim_information_features.py", "scripts/kim_information_training.py"})
    barrier = attest.get("barrier_commit")
    if (attest.get("schema") != "KIM_INFORMATION_PREDICTION_PUBLICATION_V1"
            or attest.get("status") != "VERIFIED_BARRIER_PUBLICATION"
            or attest.get("remote_url") != legacy_replay.REMOTE
            or attest.get("branch") != legacy_replay.BRANCH
            or not isinstance(barrier, str) or not re.fullmatch("[0-9a-f]{40}", barrier)
            or attest.get("verified_remote_head_at_barrier") != barrier
            or attest.get("prediction_freeze_sha256") != sha(freeze_path)
            or attest.get("execution_lock_sha256") != sha(public_path)):
        raise ValueError("REPLAY_PUBLICATION_ATTESTATION_BINDING")
    units = runner.make_units()
    if lock.get("units") != units or public.get("units") != units:
        raise ValueError("REPLAY_REGISTERED_NEW_UNIT_LIST_DRIFT")
    names = {u["unit"] for u in units}
    if (set(freeze.get("grid_sha256", {})) != names
            or set(freeze.get("unit_receipt_sha256", {})) != names):
        raise ValueError("REPLAY_COMPLETE_NEW_BARRIER_HASH_LIST_REQUIRED")
    old_private, old_public = legacy_roots()
    previous = read(old_private / "LOCK.json")
    previous_public = read(old_public / "EXECUTION_LOCK.json")
    old_hash_paths = {
        "old_private_lock_sha256": old_private / "LOCK.json",
        "old_public_lock_sha256": old_public / "EXECUTION_LOCK.json",
        "old_results_sha256": old_public / "BASELINE_RESULTS.json",
        "old_scoring_done_sha256": old_public / "SCORING_DONE.json",
        "old_function_freeze_sha256": old_public / "FUNCTION_PREDICTION_FREEZE.json",
        "old_prediction_freeze_sha256": old_public / "PREDICTION_FREEZE.json",
    }
    if (any(lock.get(key) != sha(path) for key, path in old_hash_paths.items())
            or previous_public.get("private_lock_sha256") != sha(old_private / "LOCK.json")
            or lock.get("old_identity") != previous.get("identity")
            or previous.get("units") != legacy_replay.registered_units()
            or any(lock.get(key) != previous.get(key) for key in
                   ("product_root", "cases", "cases_sha256", "completion_sha256",
                    "outer_group_folds", "inner_group_folds", "neural_fit_parameters"))):
        raise ValueError("REPLAY_OLD_SOURCE_IDENTITY_DRIFT")
    _check_source_identity(previous["identity"], {
        "scripts/kim_operation_baseline_core.py", "scripts/kim_operation_training.py"})
    environment = runner.old.execution_environment()
    for declared in (lock.get("execution_environment", {}), previous.get("execution_environment", {})):
        if any(declared.get(key) != environment[key] for key in ("python", "torch", "numpy", "sklearn")):
            raise ValueError("REPLAY_SOFTWARE_ENVIRONMENT_DRIFT")
    cases = lock["cases"]
    if (len(cases) != 72 or len({c["uid"] for c in cases}) != 72
            or Counter(c["fold"] for c in cases) != {0: 24, 1: 24, 2: 24}):
        raise ValueError("REPLAY_SOURCE_CASE_METADATA_DRIFT")
    product_root = Path(lock["product_root"])
    if (sha(product_root / "CASES.json") != lock["cases_sha256"]
            or sha(product_root / "PRODUCTS_COMPLETION.json") != lock["completion_sha256"]):
        raise ValueError("REPLAY_SOURCE_METADATA_HASH_DRIFT")
    for case in cases:
        # target_path/target_sha256 are intentionally never dereferenced.
        if sha(safe(product_root, case["prefix_input_path"])) != case["input_sha256"]:
            raise ValueError("REPLAY_SOURCE_INPUT_HASH_DRIFT")
    contexts, completed_fits = [], 0
    for unit in units:
        context = _audit_unit(unit, private_root, public_root, cases, "NEW", unit["information"],
                              freeze["grid_sha256"].get(unit["unit"]),
                              freeze["unit_receipt_sha256"].get(unit["unit"]))
        contexts.append(context)
        completed_fits += read(context["directory"] / "DONE.json")["completed_shared_fits"]
    if completed_fits != 99:
        raise ValueError("REPLAY_99_COMPLETED_FIT_ACCOUNTING")
    reused, old_freeze = [], read(old_public / "PREDICTION_FREEZE.json")
    if (old_freeze.get("private_lock_sha256") != sha(old_private / "LOCK.json")
            or old_freeze.get("public_execution_lock_sha256") != sha(old_public / "EXECUTION_LOCK.json")
            or old_freeze.get("status") != "ALL_36_GRIDS_FROZEN_NOT_SCORED"
            or old_freeze.get("completed_final_units") != 36
            or old_freeze.get("completed_shared_fits") != 144):
        raise ValueError("REPLAY_OLD_PREDICTION_BARRIER_DRIFT")
    for unit in runner.reused_specs(previous):
        name = unit["unit"]
        context = _audit_unit(unit, old_private, old_public, cases, "REUSED_HO", "HO",
                              old_freeze["grid_sha256"].get(name),
                              old_freeze["unit_receipt_sha256"].get(name))
        contexts.append(context)
        reused.append(dict(unit_spec=unit, receipt_sha256=context["receipt_sha256"],
                           prediction_sha256=context["artifacts"]["PREDICTIONS.npz"]))
    if lock.get("reused_ho") != reused or freeze.get("reused_ho") != reused:
        raise ValueError("REPLAY_REUSED_HO_IDENTITY_DRIFT")
    if len(contexts) != 36 or Counter(c["unit"]["family"] for c in contexts) != {"ET": 12, "MLP": 24}:
        raise ValueError("REPLAY_36_MODEL_REGISTRATION")
    binding = dict(private_lock_sha256=sha(lock_path), public_execution_lock_sha256=sha(public_path),
                   prediction_freeze_sha256=sha(freeze_path), publication_attestation_sha256=sha(attest_path),
                   old_private_lock_sha256=sha(old_private / "LOCK.json"), barrier_commit=barrier,
                   target_hashes_rechecked=False, remote_publication_reverified=False)
    return product_root, contexts, binding


def restore_predict(context, inputs):
    """One prediction from fresh persisted scaler/model, never fit/optimizer."""
    import joblib
    import torch
    from threadpoolctl import threadpool_limits

    unit, information = context["unit"], context["information"]
    directory = context["directory"] / "fits/FINAL"
    torch.set_num_threads(1)
    scaler = core.PrefixScaler.from_dict(read(directory / "SCALER.json"))
    membership = hashlib.sha256(json.dumps(sorted(context["fitting_ids"]), ensure_ascii=False,
                                           separators=(",", ":")).encode("utf-8")).hexdigest()
    if scaler.n_fit_cells_ != 48 or scaler.fit_cell_ids_sha256_ != membership:
        raise ValueError("RESTORED_SCALER_FITTING_MEMBERSHIP_DRIFT")
    static = scaler.transform_static(inputs, information="H")
    anchor = core.anchor_scaled(inputs)
    with threadpool_limits(limits=1):
        if unit["family"] == "MLP":
            checkpoint = torch.load(directory / "MODEL.pt", map_location="cpu", weights_only=True)
            if (checkpoint.get("family") != "MLP" or checkpoint.get("seed") != unit["seed"]
                    or checkpoint.get("epoch") != context["selected_epoch"]
                    or (context["source"] == "NEW" and checkpoint.get("information") != information)
                    or (context["source"] == "REUSED_HO" and unit["information"] != "H")):
                raise ValueError("RESTORED_NEURAL_CHECKPOINT_METADATA")
            model = features.build_model(seed=unit["seed"], information=information).cpu()
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.eval()
            with torch.inference_mode():
                output = model(torch.tensor(static, dtype=torch.float32),
                               torch.tensor(inputs.future_plan, dtype=torch.long),
                               torch.tensor(anchor, dtype=torch.float32))
            prediction = output.detach().cpu().numpy().astype(np.float64) * 3.2
        elif unit["family"] == "ET":
            query = np.asarray(features.build_query_features(static, inputs.future_plan, information), dtype=np.float64)
            model = joblib.load(directory / "MODEL.joblib")
            residual = model.predict(query.reshape(-1, query.shape[-1])).reshape(24, 20)
            prediction = (np.asarray(anchor, dtype=np.float64)[:, None] + residual) * 3.2
        else:
            raise ValueError("UNREGISTERED_REPLAY_MODEL_FAMILY")
    if prediction.shape != (24, 20) or not np.isfinite(prediction).all():
        raise ValueError("RESTORED_PREDICTION_SHAPE_OR_VALUE")
    return prediction


def run_replay(private_root, public_root, replay_private=None, replay_public=None):
    product_root, contexts, binding = audit_barrier(private_root, public_root)
    replay_private = Path(replay_private) if replay_private is not None else Path(private_root) / "persisted_final_replay"
    replay_public = Path(replay_public) if replay_public is not None else Path(public_root) / "PERSISTED_FINAL_CHECKPOINT_REPLAY.json"
    if replay_public.exists():
        raise FileExistsError("REPLAY_PUBLIC_OUTPUT_ALREADY_EXISTS")
    replay_private.mkdir(parents=True, exist_ok=True)
    replay_public.parent.mkdir(parents=True, exist_ok=True)
    write_new(replay_private / "CLAIM.json", dict(single_attempt=True, script_sha256=sha(__file__), **binding))
    rows, restore_attempts, successful_predictor_calls = [], 0, 0
    name, stage = None, "BEFORE_FIRST_UNIT"
    try:
        for context in contexts:
            name, stage = context["name"], "LOAD_CACHED_INPUTS"
            destination = replay_private / name
            destination.mkdir()
            inputs = load_cached_inputs(context["held"], product_root)
            stage = "RESTORE_PERSISTED_SCALER_AND_MODEL"
            restore_attempts += 1
            prediction = restore_predict(context, inputs)
            successful_predictor_calls += 1
            stage = "COMPARE_BOTH_FROZEN_GRIDS"
            final = load_grid(context["directory"] / "fits/FINAL/PREDICTIONS.npz")
            unit = load_grid(context["directory"] / "PREDICTIONS.npz")
            if not np.array_equal(final, unit):
                raise ValueError("FINAL_AND_UNIT_FROZEN_GRIDS_DISAGREE")
            final_check, unit_check = compare(prediction, final), compare(prediction, unit)
            np.savez_compressed(destination / "REPLAY_PREDICTIONS.npz", prediction_Ah=prediction)
            receipt = dict(source=context["source"], information=context["information"], unit_spec=context["unit"],
                           final_grid_comparison=final_check, unit_grid_comparison=unit_check,
                           artifact_sha256=context["artifacts"], unit_done_sha256=context["done_sha256"],
                           public_unit_receipt_sha256=context["receipt_sha256"],
                           input_product_sha256={c["uid"]: c["input_sha256"] for c in context["held"]},
                           replay_grid_sha256=sha(destination / "REPLAY_PREDICTIONS.npz"),
                           persisted_scaler_restores=1, predictor_calls=1, scaler_fits=0, shared_fits=0,
                           optimizer_updates=0, target_files_opened=0, target_hashes_rechecked=False)
            write_new(destination / "REPLAY.json", receipt)
            rows.append(dict(unit=name, source=context["source"], family=context["unit"]["family"],
                             exact_equal=final_check["exact_equal"] and unit_check["exact_equal"],
                             maximum_absolute_difference=max(final_check["maximum_absolute_difference"], unit_check["maximum_absolute_difference"]),
                             passed=final_check["passed"] and unit_check["passed"],
                             private_receipt_sha256=sha(destination / "REPLAY.json")))
            if not rows[-1]["passed"]:
                raise ValueError("PERSISTED_END_TO_END_REPLAY_TOLERANCE_MISMATCH")
        if (len(rows) != 36 or Counter(r["family"] for r in rows) != {"ET": 12, "MLP": 24}
                or Counter(r["source"] for r in rows) != {"NEW": 27, "REUSED_HO": 9}):
            raise ValueError("REPLAY_PREDICTOR_CALL_ACCOUNTING")
        write_new(replay_private / "COMPLETE.json", dict(status="PASS", units=rows, **binding))
        result = dict(status="PASS_PERSISTED_FINAL_CHECKPOINT_REPLAY", final_models_replayed=36,
                      new_final_models_replayed=27, reused_HO_models_replayed=9, persisted_scalers_restored=36,
                      predictor_calls=36, neural_forward_calls=24, sklearn_predict_calls=12,
                      exact_equal_units=sum(r["exact_equal"] for r in rows),
                      maximum_absolute_difference=max(r["maximum_absolute_difference"] for r in rows),
                      atol=ATOL, rtol=RTOL, scaler_fits=0, shared_fits=0, optimizer_updates=0,
                      target_files_opened=0, target_decodes=0,
                      private_unit_receipt_sha256={r["unit"]: r["private_receipt_sha256"] for r in rows},
                      private_completion_sha256=sha(replay_private / "COMPLETE.json"), script_sha256=sha(__file__),
                      scope="same frozen feature/model algorithms with persisted scalers and models; not independent model implementation or training reproduction; target identities inherited without rehashing",
                      **binding)
        write_new(replay_public, result)
        return result
    except Exception as exc:
        write_new(replay_private / "FAILURE.json", dict(error_class=type(exc).__name__, error=str(exc),
                  unit=name, stage=stage, saved_replay_receipts=len(rows), completed_units=rows,
                  persisted_restore_function_attempts=restore_attempts,
                  successful_predictor_calls=successful_predictor_calls, scaler_fits=0, shared_fits=0,
                  optimizer_updates=0, target_files_opened=0, target_hashes_rechecked=False))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, default=runner.DEFAULT_PRIVATE)
    parser.add_argument("--public-root", type=Path, default=runner.DEFAULT_PUBLIC)
    parser.add_argument("--replay-private", type=Path)
    parser.add_argument("--replay-public", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_replay(args.private_root, args.public_root, args.replay_private, args.replay_public)))
