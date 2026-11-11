"""Uniform, source-sealed FP64 evaluation of the thirty original Samba models."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

import reference_fp64 as reference
from scripts.viq10lodo_baseline_repair import common as old
from scripts.viq10lodo_baseline_repair import io
from scripts.viq10lodo_baseline_repair.evaluate import cohort_checks, independent_score, load_archive
from scripts.mamba_flow_fair_confirmation.replay import Checks, interpolate
from scripts.signal_only_4lodo_epo.train import state_hash


CODE_ROOT = Path(__file__).resolve().parent
STAGE = "dataset_metadata_baseline_closure_v1_samba_fp64"
PUBLIC = old.ROOT / "results" / STAGE
PRIVATE = Path(os.environ.get("PCSA_SAMBA_FP64_PRIVATE_ROOT",
                             str(old.ROOT / ".cache/dataset_metadata_baseline_closure_v1/AUX/Samba_FP64")))
RULE_PATH = CODE_ROOT / "NUMERICAL_RULE_V1.json"
WORKER_FILES = ("runtime.py", "run_unit.py", "seal_source.py")
read, write, sha = old.read, old.write, old.sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def units():
    return [unit for unit in old.units() if unit["arm"] == "SambaMixer-VIQ"]


def code_hashes():
    return {name: sha(CODE_ROOT / name) for name in WORKER_FILES}


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def verify_rule(expected_sha):
    require(sha(RULE_PATH) == expected_sha, "FROZEN_FP64_RULE_SHA_CHANGED")
    rule = read(RULE_PATH)
    require(rule["rule_id"] == reference.RULE_ID and rule["arm"] == "SambaMixer-VIQ"
            and rule["selected_models"] == len(units()) == 30
            and rule["folds"] == list(old.FOLDS) and rule["seeds"] == list(old.SEEDS)
            and rule["new_optimizer_updates"] == rule["new_training_jobs"] == 0
            and rule["fixed_execution"]["microbatch"] == 2,
            "REGISTERED_UNIFORM_30_MODEL_RULE_REQUIRED")
    for name, digest in rule["code_sha256"].items():
        require((CODE_ROOT / name).resolve().is_relative_to(CODE_ROOT)
                and sha(CODE_ROOT / name) == digest, "FP64_RULE_BOUND_CODE_CHANGED_" + name)
    for name, digest in rule["acceptance_receipt_sha256"].items():
        require(sha(CODE_ROOT / name) == digest, "FP64_SYNTHETIC_ACCEPTANCE_RECEIPT_CHANGED")
        require(read(CODE_ROOT / name)["status"] == "PASS_SYNTHETIC_ONLY", "FP64_SYNTHETIC_ACCEPTANCE_NOT_PASSED")
    return rule


def check_gpu_acceptance(value):
    require(value.get("status") == "PASS_SYNTHETIC_ONLY"
            and str(value.get("device", "")).startswith("cuda")
            and value.get("full_registered_architecture_checked") is True
            and value.get("training_jobs") == value.get("optimizer_updates") == 0
            and value.get("real_source_inputs_opened") == value.get("target_inputs_opened")
                == value.get("target_labels_opened") == 0
            and bool(value.get("checks"))
            and value.get("identity", {}).get("parameter_values_preserved_exactly") is True,
            "SYNTHETIC_LINUX_GPU_FULL_ARCHITECTURE_ACCEPTANCE_REQUIRED")


def assert_eligible():
    if list((PUBLIC / "failures").glob("*.json")):
        raise FloatingPointError("UNIFORM_SAMBA_ARM_FAILED_ELIGIBLE_FALSE")


def prepare(expected_rule_sha, gpu_acceptance, original_source_seal):
    """Create one metadata-only execution lock before any new source prediction."""
    rule = verify_rule(expected_rule_sha)
    acceptance = read(gpu_acceptance)
    check_gpu_acceptance(acceptance)
    old.verify_lock("SambaMixer-VIQ")
    original = old.verify_source_seal()
    require(sha(original_source_seal) == sha(old.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json")
            and read(original_source_seal) == original and len(original["units"]) == 210,
            "ORIGINAL_COMPLETE_210_SOURCE_SEAL_REQUIRED")
    selected, source_data = {}, {}
    for unit in units():
        name = unit["name"]
        fit_path = old.PUBLIC / "fits" / (name + ".json")
        fit = read(fit_path)
        require(fit["status"] == "COMPLETE" and fit["unit"] == unit and fit["target_scored"] is False
                and fit["selected_update"] > 0 and fit["configuration"]["microbatch"] == 2
                and sha(fit_path) == original["units"][name]["receipt_sha256"], "ORIGINAL_SOURCE_SELECTED_FIT_CHANGED")
        root = old.PRIVATE / "fits" / name
        require(sha(root / "selected.pt") == fit["selected_checkpoint_sha256"]
                and sha(root / "source_validation.npz") == fit["validation_archive_sha256"],
                "ORIGINAL_SELECTED_OR_SOURCE_ARRAY_CHANGED")
        selected[name] = dict(fit_receipt_sha256=sha(fit_path),
                              selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                              selected_epoch=fit["selected_epoch"], selected_update=fit["selected_update"],
                              initial_state_sha256=fit["initial_state_sha256"],
                              original_source_archive_sha256=fit["validation_archive_sha256"])
        directory = old.base.PRIVATE / "data/folds" / unit["fold"]
        source_data[unit["fold"]] = {name: sha(directory / name)
                                    for name in ("roles.json", "scaler.json", "val.json")}
    copied_gpu = PUBLIC / "acceptance/FP64_SYNTHETIC_GPU.json"
    copied_gpu.parent.mkdir(parents=True, exist_ok=True)
    payload = Path(gpu_acceptance).read_bytes()
    if copied_gpu.exists():
        require(copied_gpu.read_bytes() == payload, "EXISTING_FP64_GPU_ACCEPTANCE_CHANGED")
    else:
        copied_gpu.write_bytes(payload)
    copied_seal = PRIVATE / "ORIGINAL_SOURCE_SELECTIONS_SEALED.json"
    copied_seal.parent.mkdir(parents=True, exist_ok=True)
    seal_payload = Path(original_source_seal).read_bytes()
    if copied_seal.exists():
        require(copied_seal.read_bytes() == seal_payload, "EXISTING_ORIGINAL_SOURCE_SEAL_CHANGED")
    else:
        copied_seal.write_bytes(seal_payload)
    lock = dict(status="FP64_SOURCE_EXECUTION_LOCKED", rule_id=rule["rule_id"],
                rule_sha256=expected_rule_sha, units=units(), selected_models=selected,
                old_arm_lock_sha256=sha(old.arm_lock_path("SambaMixer-VIQ")),
                original_source_seal_sha256=sha(copied_seal),
                gpu_acceptance_sha256=sha(copied_gpu), worker_code_sha256=code_hashes(),
                source_data_sha256=source_data, target_artifacts_opened=False,
                new_training_jobs=0, new_optimizer_updates=0,
                target_release="all30_FP64_source_sealed_and_all120_adapted_source_sealed")
    path = PUBLIC / "EXECUTION_LOCK.json"
    if path.exists():
        require(read(path) == lock, "EXISTING_FP64_EXECUTION_LOCK_CHANGED")
    else:
        write(path, lock)
    verify_execution()
    return lock


def verify_execution():
    assert_eligible()
    lock = read(PUBLIC / "EXECUTION_LOCK.json")
    require(lock["status"] == "FP64_SOURCE_EXECUTION_LOCKED" and lock["units"] == units()
            and lock["worker_code_sha256"] == code_hashes(), "FP64_EXECUTION_IDENTITY_CHANGED")
    verify_rule(lock["rule_sha256"])
    old.verify_lock("SambaMixer-VIQ")
    require(lock["old_arm_lock_sha256"] == sha(old.arm_lock_path("SambaMixer-VIQ"))
            and lock["original_source_seal_sha256"] == sha(PRIVATE / "ORIGINAL_SOURCE_SELECTIONS_SEALED.json")
            and lock["gpu_acceptance_sha256"] == sha(PUBLIC / "acceptance/FP64_SYNTHETIC_GPU.json"),
            "FP64_BOUND_SOURCE_OR_GPU_ACCEPTANCE_CHANGED")
    check_gpu_acceptance(read(PUBLIC / "acceptance/FP64_SYNTHETIC_GPU.json"))
    for fold, fields in lock["source_data_sha256"].items():
        directory = old.base.PRIVATE / "data/folds" / fold
        require(all(sha(directory / name) == value for name, value in fields.items()), "FP64_SOURCE_DATA_PROVENANCE_CHANGED")
    for name, item in lock["selected_models"].items():
        require(sha(old.PUBLIC / "fits" / (name + ".json")) == item["fit_receipt_sha256"],
                "FP64_ORIGINAL_FIT_RECEIPT_CHANGED")
    return lock


def selected_model(unit, lock, device):
    import importlib
    item = lock["selected_models"][unit["name"]]
    fit = read(old.PUBLIC / "fits" / (unit["name"] + ".json"))
    path = old.PRIVATE / "fits" / unit["name"] / "selected.pt"
    require(sha(path) == item["selected_checkpoint_sha256"], "FP64_ORIGINAL_SELECTED_FILE_CHANGED")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    require(saved["unit"] == unit and saved["configuration"] == fit["configuration"]
            and saved["lock_sha256"] == fit["lock_sha256"] == lock["old_arm_lock_sha256"]
            and saved["initial_state_sha256"] == item["initial_state_sha256"]
            and saved["state"]["update"] == item["selected_update"]
            and saved["state"]["epoch"] == item["selected_epoch"], "FP64_ORIGINAL_SELECTED_PAYLOAD_CHANGED")
    official = importlib.import_module("scripts.viq10lodo_baseline_repair.official_models")
    model = official.build("SambaMixer-VIQ", backend="official_ref")
    model.arm = unit["arm"]
    model.load_state_dict(saved["model"], strict=True)
    standard_sha = state_hash(model.state_dict())
    del saved
    model.to(device).eval()
    identity = reference.install_fp64_reference(model)
    identity["original_FP32_standard_state_sha256"] = standard_sha
    identity["selected_checkpoint_sha256"] = item["selected_checkpoint_sha256"]
    return model, identity, path


@torch.inference_mode()
def predict(model, pack, device):
    require(np.array_equal(pack["query_records"], old.QUERY), "FP64_FIXED_QUERY_GRID_CHANGED")
    query, anchor = [], []
    for start in range(0, len(pack["raw"]), 2):
        assert_eligible()
        arguments = io.inputs(pack, slice(start, start + 2), device)
        result = reference.predict_native_fp64(model, **arguments, cutoff=100)
        require(result["queries"].shape == (len(arguments["raw"]), 128)
                and result["anchor"].shape == (len(arguments["raw"]),), "FP64_NATIVE_OUTPUT_GEOMETRY_CHANGED")
        q, a = io.encoded_predictions(result["queries"], result["anchor"])
        require(bool(torch.isfinite(q).all() and torch.isfinite(a).all()), "FP64_NONFINITE_ENCODED_OUTPUT")
        query.append(q.cpu().numpy().astype(np.float64))
        anchor.append(a.cpu().numpy().astype(np.float64))
    q = np.concatenate(query)
    return {"queries": q, "learned_anchor": np.concatenate(anchor), "prediction": interpolate(q)}


def archive_output(path, output, pack):
    require(path.resolve().is_relative_to(PRIVATE.resolve()), "FP64_PRIVATE_ARCHIVE_REQUIRED")
    old.save_npz(path, **output, **{key: pack[key] for key in io.ARCHIVE_FIELDS})


def source_difference(output, previous):
    result = {}
    for key in ("queries", "learned_anchor", "prediction"):
        difference = np.abs(output[key] - previous[key])
        result[key] = dict(maximum_absolute_encoded=float(difference.max()),
                           mean_absolute_encoded=float(difference.mean()),
                           maximum_absolute_decoded_native=float(difference.max() * 0.2))
    return result


def verify_completed(unit, phase, lock):
    path = PUBLIC / (phase + "_receipts") / (unit["name"] + ".json")
    receipt = read(path)
    item = lock["selected_models"][unit["name"]]
    require(receipt["status"] == ("SOURCE_COMPLETE" if phase == "source" else "TARGET_COMPLETE")
            and receipt["unit"] == unit and receipt["phase"] == phase
            and receipt["rule_sha256"] == lock["rule_sha256"]
            and receipt["execution_lock_sha256"] == sha(PUBLIC / "EXECUTION_LOCK.json")
            and receipt["selected_checkpoint_sha256"] == item["selected_checkpoint_sha256"]
            and receipt["original_fit_receipt_sha256"] == item["fit_receipt_sha256"]
            and receipt["worker_code_sha256"] == lock["worker_code_sha256"]
            and receipt["new_optimizer_updates"] == 0 and receipt["independent_checks"] > 0
            and receipt["all_registered_outputs_finite"] is True
            and receipt["target_scored"] is (phase == "target"), "FP64_COMPLETED_RECEIPT_IDENTITY_CHANGED")
    archive = PRIVATE / "evaluations" / unit["name"] / (phase + ".npz")
    require(sha(archive) == receipt["archive_sha256"], "FP64_COMPLETED_ARRAY_SHA_CHANGED")
    return receipt, sha(path)


def source_seal_units(lock):
    result = {}
    for unit in units():
        receipt, digest = verify_completed(unit, "source", lock)
        result[unit["name"]] = dict(receipt_sha256=digest, archive_sha256=receipt["archive_sha256"],
                                     selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"],
                                     selected_FP32_state_value_sha256=receipt["model_identity"]["original_FP32_state_value_sha256"])
    return result


def seal_all_source():
    with old.process_lock(PRIVATE / "locks/source_seal.lock"):
        lock = verify_execution()
        seal = dict(status="ALL_30_SOURCE_FP64_EVALUATIONS_SEALED", rule_sha256=lock["rule_sha256"],
                    execution_lock_sha256=sha(PUBLIC / "EXECUTION_LOCK.json"), units=source_seal_units(lock),
                    target_scored=False, original_checkpoints_reselected=False, new_optimizer_updates=0)
        path = PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
        if path.exists():
            require(read(path) == seal, "EXISTING_30_SOURCE_FP64_SEAL_CHANGED")
        else:
            write(path, seal)
        return seal


def verify_target_gate(lock):
    seal_path = PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal = read(seal_path)
    require(seal["status"] == "ALL_30_SOURCE_FP64_EVALUATIONS_SEALED"
            and seal["rule_sha256"] == lock["rule_sha256"]
            and seal["execution_lock_sha256"] == sha(PUBLIC / "EXECUTION_LOCK.json")
            and seal["target_scored"] is False and seal["units"] == source_seal_units(lock),
            "ALL30_FP64_SOURCE_EVALUATIONS_REQUIRED_BEFORE_TARGET")
    from scripts.viq10lodo_source_adaptation.evaluate import verify_all_source_gate
    adapted_sha = verify_all_source_gate()
    return {"samba30_source_seal_sha256": sha(seal_path), "adapted120_source_seal_sha256": adapted_sha}


def run_unit(unit, phase, device="cuda:0"):
    require(unit in units() and phase in ("source", "target"), "REGISTERED_SAMBA_UNIT_AND_PHASE_REQUIRED")
    with old.process_lock(PRIVATE / "locks" / (unit["name"] + "__" + phase + ".lock")):
        lock = verify_execution()
        gates = None if phase == "source" else verify_target_gate(lock)
        path = PUBLIC / (phase + "_receipts") / (unit["name"] + ".json")
        if path.exists():
            return verify_completed(unit, phase, lock)[0]
        began = time.perf_counter()
        model = None
        try:
            pack = old.load_data(unit["fold"], "val" if phase == "source" else "test",
                                 include_reference=False, include_capacity_state=False, include_aux_life=False)
            model, identity, original_selected = selected_model(unit, lock, device)
            value_sha = reference.state_value_sha256(model)
            rng_cpu = torch.get_rng_state().clone()
            rng_cuda = torch.cuda.get_rng_state(device).clone() if torch.device(device).type == "cuda" else None
            if str(device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(torch.device(device))
            output = predict(model, pack, device)
            require(reference.state_value_sha256(model) == value_sha
                    and torch.equal(torch.get_rng_state(), rng_cpu), "FP64_INFERENCE_CHANGED_STATE_OR_CPU_RNG")
            if rng_cuda is not None:
                require(torch.equal(torch.cuda.get_rng_state(device), rng_cuda), "FP64_INFERENCE_CHANGED_CUDA_RNG")
            require(sha(original_selected) == lock["selected_models"][unit["name"]]["selected_checkpoint_sha256"],
                    "FP64_INFERENCE_CHANGED_ORIGINAL_SELECTED_FILE")
            archive = dict(output, **{key: pack[key] for key in io.ARCHIVE_FIELDS})
            checks = Checks()
            cohort_checks(archive, pack)
            scores, cells = independent_score(archive, checks, unit["name"] + "/FP64/" + phase)
            difference = None
            if phase == "source":
                original_path = old.PRIVATE / "fits" / unit["name"] / "source_validation.npz"
                require(sha(original_path) == lock["selected_models"][unit["name"]]["original_source_archive_sha256"],
                        "ORIGINAL_FP32_SOURCE_ARRAY_CHANGED")
                previous = load_archive(original_path)
                cohort_checks(previous, pack)
                previous_scores, _ = independent_score(previous, checks, unit["name"] + "/original_FP32/source")
                original_fit = read(old.PUBLIC / "fits" / (unit["name"] + ".json"))
                checks.compare(previous_scores, original_fit["source_validation"], "original_FP32_source_score_restored")
                difference = {"prediction_difference": source_difference(output, previous),
                              "original_FP32_scoring": previous_scores,
                              "source_native_point_MAPE_change": scores["full"]["point_MAPE"] - previous_scores["full"]["point_MAPE"],
                              "used_for_numerical_or_checkpoint_selection": False}
            destination = PRIVATE / "evaluations" / unit["name"] / (phase + ".npz")
            if destination.exists():
                existing = load_archive(destination)
                cohort_checks(existing, pack)
                for key in output:
                    np.testing.assert_array_equal(existing[key], output[key])
            else:
                archive_output(destination, output, pack)
            write(destination.with_name(phase + "_cells.json"), cells)
            receipt = dict(status="SOURCE_COMPLETE" if phase == "source" else "TARGET_COMPLETE", unit=unit,
                phase=phase, rule_id=reference.RULE_ID, rule_sha256=lock["rule_sha256"],
                execution_lock_sha256=sha(PUBLIC / "EXECUTION_LOCK.json"), worker_code_sha256=lock["worker_code_sha256"],
                selected_checkpoint_sha256=lock["selected_models"][unit["name"]]["selected_checkpoint_sha256"],
                original_fit_receipt_sha256=lock["selected_models"][unit["name"]]["fit_receipt_sha256"],
                model_identity=identity, scoring=scores, cells=len(pack["ids"]), archive_sha256=sha(destination),
                private_archive_relative_path=destination.relative_to(PRIVATE).as_posix(), source_FP32_difference=difference,
                target_release_seals=gates, all_registered_outputs_finite=True, microbatch=2,
                model_input_keys=["raw", "point_mask"], cutoff=100, compute_dtype="FP64", native_public_output_dtype="FP32",
                encoded_conversion_count=1, model_state_unchanged=True, selected_file_unchanged=True, rng_unchanged=True,
                independent_checks=checks.count, maximum_scoring_difference=checks.maximum_absolute_difference,
                target_scored=phase == "target", target_used_for_selection=False, original_checkpoints_reselected=False,
                new_optimizer_updates=0, new_training_jobs=0, eligible_for_main_table=False,
                seconds=time.perf_counter() - began, environment=dict(torch=str(torch.__version__),
                    cuda=torch.version.cuda, device=device,
                    peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if str(device).startswith("cuda") else None))
            write(path, receipt)
            return receipt
        except BaseException as error:
            cancelled = str(error) == "UNIFORM_SAMBA_ARM_FAILED_ELIGIBLE_FALSE"
            numerical = not cancelled and (isinstance(error, FloatingPointError) or "NONFINITE" in str(error).upper())
            failure = dict(status="FAILED", eligible_for_main_table=False, unit=unit, phase=phase,
                           numerical_nonfinite=numerical, cancelled_due_to_prior_arm_failure=cancelled,
                           error_type=type(error).__name__, error=str(error),
                           traceback=traceback.format_exc(), rule_sha256=lock["rule_sha256"],
                           execution_lock_sha256=sha(PUBLIC / "EXECUTION_LOCK.json"),
                           new_optimizer_updates=0, new_training_jobs=0,
                           target_scored=False, completed_target_scoring=False, source_or_target_reselected=False)
            incident = PRIVATE / "incidents" / (unit["name"] + "__" + phase + "__" + str(time.time_ns()) + ".json")
            write(incident, failure)
            if numerical:
                write(PUBLIC / "failures" / incident.name, {key: value for key, value in failure.items() if key != "traceback"})
            raise
        finally:
            del model
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()


def matrix_metadata():
    failures = [read(path) for path in sorted((PUBLIC / "failures").glob("*.json"))]
    lock = read(PUBLIC / "EXECUTION_LOCK.json")
    complete = {phase: {} for phase in ("source", "target")}
    for phase in complete:
        for unit in units():
            if (PUBLIC / (phase + "_receipts") / (unit["name"] + ".json")).exists():
                receipt, digest = verify_completed(unit, phase, lock)
                complete[phase][unit["name"]] = {"receipt_sha256": digest,
                    "archive_sha256": receipt["archive_sha256"], "scoring": receipt["scoring"]}
    eligible = not failures and len(complete["source"]) == len(complete["target"]) == 30
    result = dict(status="FAILED" if failures else "COMPLETE" if eligible else "IN_PROGRESS",
                  eligible_for_main_table=eligible, rule_id=reference.RULE_ID, rule_sha256=lock["rule_sha256"],
                  source_units_complete=len(complete["source"]), target_units_complete=len(complete["target"]),
                  original_selected_models=30, original_checkpoints_reselected=False,
                  new_training_jobs=0, new_optimizer_updates=0, units=complete, failures=failures)
    write(PUBLIC / "MATRIX_METADATA.json", result)
    return result
