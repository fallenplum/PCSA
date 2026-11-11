"""Metadata-only authentication for the final adapted and FP64 Samba arrays.

These checks hash prediction files without opening their NPZ members. Array
geometry, labels, masks, scalers and numerical scores are checked by scoring.py
after the source release gates have passed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


V1_STAGE = "viq_only_10lodo_source_adaptation_v1"
TIME_STAGE = "viq_only_10lodo_time_batched_v2"
MERGED_STAGE = "viq_only_10lodo_merged_source_adaptation_v2"
SAMBA_STAGE = "dataset_metadata_baseline_closure_v1_samba_fp64"
ADAPTED_ARMS = ("CPMLP-VIQ", "S-Mamba-VIQ", "PatchTST-VIQ", "TimeMixerPP-VIQ")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def entry(path):
    path = Path(path).resolve(strict=True)
    require(path.is_file(), "FINAL_METADATA_FILE_REQUIRED")
    return {"path": str(path), "sha256": sha(path)}


def authenticated(record, base):
    path = Path(record["path"])
    path = (path if path.is_absolute() else Path(base) / path).resolve(strict=True)
    require(path.is_file() and sha(path) == record["sha256"], "FINAL_CHAIN_SHA_CHANGED")
    return path


def read_entry(record, base):
    return read_json(authenticated(record, base))


def validate_merged_seal(seal, merged_lock_sha, v1_lock_sha, time_lock_sha):
    require(
        seal.get("status") == "ALL_90_V1_30_TIME_V2_SOURCE_SELECTED"
        and seal.get("target_scored") is False
        and seal.get("new_optimizer_updates") == 0
        and seal.get("source_units") == 120
        and seal.get("source_v1_units") == 90
        and seal.get("source_time_v2_units") == 30
        and seal.get("merged_matrix_lock_sha256") == merged_lock_sha
        and seal.get("v1_lock_sha256") == v1_lock_sha
        and seal.get("time_v2_lock_sha256") == time_lock_sha,
        "FINAL_ALL90_V1_30_TIME_SOURCE_GATE_REQUIRED",
    )
    rows = seal.get("units", {})
    require(
        len(rows) == 120
        and sum(row.get("execution_stage") == V1_STAGE for row in rows.values()) == 90
        and sum(row.get("execution_stage") == TIME_STAGE for row in rows.values()) == 30,
        "FINAL_SOURCE_STAGE_SUPPORT_CHANGED",
    )
    return rows


def validate_adapted_chain(chain, receipt, unit, base):
    """Authenticate one adapted target against the complete source seal."""
    seal = read_entry(chain["merged_source_seal"], base)
    lock = read_entry(chain["merged_lock"], base)
    v1_lock = read_entry(chain["v1_lock"], base)
    time_lock = read_entry(chain["time_lock"], base)
    require(lock.get("status") == "MERGED_90_V1_30_TIME_V2_LOCKED", "FINAL_MERGED_LOCK_REQUIRED")
    require(v1_lock.get("status") == "SOURCE_ADAPTATION_LOCKED", "FINAL_V1_LOCK_REQUIRED")
    require(time_lock.get("status") == "TIME_BATCHED_V2_LOCKED", "FINAL_TIME_V2_LOCK_REQUIRED")
    require(
        lock.get("v1_lock_sha256") == chain["v1_lock"]["sha256"]
        and lock.get("time_v2_lock_sha256") == chain["time_lock"]["sha256"],
        "FINAL_MERGED_COMPONENT_LOCK_CHANGED",
    )
    rows = validate_merged_seal(seal, chain["merged_lock"]["sha256"], chain["v1_lock"]["sha256"], chain["time_lock"]["sha256"])
    identity = receipt.get("unit", {})
    name, arm = identity.get("name"), identity.get("arm")
    require(arm in ADAPTED_ARMS and name in rows, "FINAL_ADAPTED_UNIT_UNREGISTERED")
    require(identity.get("fold") == unit["fold"] and int(identity.get("seed", -1)) == int(unit["seed"]), "FINAL_ADAPTED_COORDINATES_CHANGED")
    stage = TIME_STAGE if arm == "TimeMixerPP-VIQ" else V1_STAGE
    row = rows[name]
    registrations = lock.get("registrations", [])
    require(
        len(registrations) == 120
        and sum(item.get("unit") == identity and item.get("execution_stage") == stage for item in registrations) == 1,
        "FINAL_ADAPTED_REGISTRATION_CHANGED",
    )
    fit = read_entry(chain["fit_receipt"], base)
    replay = read_entry(chain["source_replay_receipt"], base)
    own_lock = chain["time_lock"] if stage == TIME_STAGE else chain["v1_lock"]
    require(
        row.get("execution_stage") == stage
        and row.get("lock_sha256") == own_lock["sha256"]
        and row.get("fit_receipt_sha256") == chain["fit_receipt"]["sha256"]
        and row.get("source_replay_receipt_sha256") == chain["source_replay_receipt"]["sha256"],
        "FINAL_SOURCE_CHAIN_ROW_CHANGED",
    )
    require(
        fit.get("status") == "COMPLETE" and fit.get("unit") == identity
        and fit.get("new_fit") is True and fit.get("source_only") is True
        and fit.get("target_scored") is False and fit.get("update0_eligible") is False
        and fit.get("selected_update", 0) > 0 and fit.get("global_denominator_preserved") is True
        and fit.get("lock_sha256") == own_lock["sha256"],
        "FINAL_SOURCE_FIT_IDENTITY_CHANGED",
    )
    require(
        replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("unit") == identity
        and replay.get("target_scored") is False and replay.get("target_used_for_selection") is False
        and replay.get("new_optimizer_updates") == 0 and replay.get("independent_checks", 0) > 0
        and replay.get("fit_receipt_sha256") == chain["fit_receipt"]["sha256"]
        and replay.get("lock_sha256") == own_lock["sha256"]
        and replay.get("validation_candidates_replayed") == fit.get("validations_completed")
        and replay.get("maximum_restored_all_prediction_encoded_difference", float("inf")) <= 1e-10,
        "FINAL_SOURCE_REPLAY_NOT_CERTIFIED",
    )
    require(
        receipt.get("status") == "COMPLETE" and receipt.get("target_scored") is True
        and receipt.get("target_used_for_selection") is False
        and receipt.get("new_optimizer_updates") == 0
        and receipt.get("execution_stage") == stage
        and receipt.get("source_selection_seal_sha256") == chain["merged_source_seal"]["sha256"]
        and receipt.get("merged_source_matrix_lock_sha256") == chain["merged_lock"]["sha256"]
        and receipt.get("merged_evaluation_adapter_sha256") == seal.get("merged_evaluator_sha256")
        and receipt.get("lock_sha256") == own_lock["sha256"]
        and receipt.get("fit_receipt_sha256") == chain["fit_receipt"]["sha256"],
        "FINAL_ADAPTED_TARGET_RELEASE_CHANGED",
    )
    for key in ("selected_checkpoint_sha256", "selected_model_state_sha256"):
        require(valid_sha(row.get(key)) and row.get(key) == replay.get(key) == receipt.get(key), "FINAL_SOURCE_TARGET_SELECTED_IDENTITY_CHANGED")
    require(
        fit.get("selected_checkpoint_sha256") == receipt.get("selected_checkpoint_sha256")
        and valid_sha(fit.get("initial_state_sha256"))
        and fit.get("initial_state_sha256") == receipt.get("initial_state_sha256")
        and receipt.get("evaluator_sha256") == replay.get("evaluator_sha256") == row.get("source_evaluator_sha256")
        and receipt.get("outputs", {}).get("source", {}).get("archive_sha256") == row.get("source_archive_sha256")
        and replay.get("outputs", {}).get("source", {}).get("archive_sha256") == row.get("source_archive_sha256"),
        "FINAL_ADAPTED_SOURCE_PREDICTION_OR_INITIALIZATION_CHANGED",
    )
    if stage == TIME_STAGE:
        require(
            receipt.get("execution_adapter_sha256") == replay.get("execution_adapter_sha256") == row.get("source_execution_adapter_sha256")
            and isinstance(receipt.get("execution_adapter_sha256"), str)
            and fit.get("build", {}).get("training_period_routing") == "official_batch_mean_per_microbatch8",
            "FINAL_TIME_V2_ADAPTER_CHANGED",
        )
    return stage


def adaptation_context(metadata_root):
    """Read and validate all120 source metadata before reading target receipts."""
    root = Path(metadata_root).resolve(strict=True)
    chain = {
        "merged_source_seal": entry(root / "results" / MERGED_STAGE / "ALL_SOURCE_SELECTIONS_SEALED.json"),
        "merged_lock": entry(root / "report" / MERGED_STAGE / "EXPERIMENT_LOCK.json"),
        "v1_lock": entry(root / "report" / V1_STAGE / "EXPERIMENT_LOCK.json"),
        "time_lock": entry(root / "report" / TIME_STAGE / "EXPERIMENT_LOCK.json"),
    }
    seal = read_json(chain["merged_source_seal"]["path"])
    rows = validate_merged_seal(seal, chain["merged_lock"]["sha256"], chain["v1_lock"]["sha256"], chain["time_lock"]["sha256"])
    lock = read_json(chain["merged_lock"]["path"])
    registrations = lock.get("registrations", [])
    require(len(registrations) == 120 and len({item["unit"]["name"] for item in registrations}) == 120, "FINAL_EXACT120_REGISTRATIONS_REQUIRED")
    contexts = []
    for registration in registrations:
        identity, stage = registration["unit"], registration["execution_stage"]
        expected_stage = TIME_STAGE if identity["arm"] == "TimeMixerPP-VIQ" else V1_STAGE
        require(stage == expected_stage and identity["name"] in rows, "FINAL_SOURCE_REGISTRATION_STAGE_CHANGED")
        source_chain = dict(chain, fit_receipt=entry(root / "results" / stage / "fits" / (identity["name"] + ".json")),
                            source_replay_receipt=entry(root / "results" / stage / "source_replay_receipts" / (identity["name"] + ".json")))
        row = rows[identity["name"]]
        require(source_chain["fit_receipt"]["sha256"] == row["fit_receipt_sha256"]
                and source_chain["source_replay_receipt"]["sha256"] == row["source_replay_receipt_sha256"], "FINAL_ALL120_SOURCE_RECEIPTS_CHANGED")
        fit = read_json(source_chain["fit_receipt"]["path"])
        replay = read_json(source_chain["source_replay_receipt"]["path"])
        require(fit.get("status") == "COMPLETE" and fit.get("unit") == identity and fit.get("target_scored") is False
                and replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("unit") == identity
                and replay.get("target_scored") is False and replay.get("target_used_for_selection") is False
                and replay.get("independent_checks", 0) > 0, "FINAL_ALL120_SOURCE_STATUS_INCOMPLETE")
        contexts.append(dict(unit=identity, execution_stage=stage, chain=source_chain,
                             target_receipt_path=root / "results" / stage / "evaluation_receipts" / (identity["name"] + ".json")))
    return contexts


def validate_samba_chain(chain, receipt, unit, base):
    """Check original FP64 receipts directly, preserving their native schema."""
    lock = read_entry(chain["execution_lock"], base)
    seal = read_entry(chain["source_seal"], base)
    adapter = read_entry(chain["target_gate_adapter"], base)
    matrix = read_entry(chain["matrix_metadata"], base)
    source = read_entry(chain["source_receipt"], base)
    merged = read_entry(chain["merged_source_seal"], base)
    identity = receipt.get("unit", {})
    name = identity.get("name")
    require(lock.get("status") == "FP64_SOURCE_EXECUTION_LOCKED" and len(lock.get("units", [])) == 30,
            "FINAL_SAMBA_UNIFORM_EXECUTION_LOCK_REQUIRED")
    require(identity.get("arm") == "SambaMixer-VIQ" and identity.get("fold") == unit["fold"]
            and int(identity.get("seed", -1)) == int(unit["seed"]), "FINAL_SAMBA_COORDINATES_CHANGED")
    require(matrix.get("status") == "COMPLETE" and matrix.get("eligible_for_main_table") is True
            and matrix.get("source_units_complete") == 30 and matrix.get("target_units_complete") == 30
            and len(matrix.get("units", {}).get("source", {})) == 30
            and len(matrix.get("units", {}).get("target", {})) == 30
            and matrix.get("new_optimizer_updates") == 0 and not matrix.get("failures"), "FINAL_SAMBA_FULL30_ACCEPTANCE_REQUIRED")
    require(seal.get("status") == "ALL_30_SOURCE_FP64_EVALUATIONS_SEALED"
            and seal.get("target_scored") is False and len(seal.get("units", {})) == 30
            and seal.get("execution_lock_sha256") == chain["execution_lock"]["sha256"], "FINAL_SAMBA_SOURCE_SEAL_CHANGED")
    require(adapter.get("status") == "MERGED_SOURCE_GATE_ADAPTER_LOCKED"
            and adapter.get("original_FP64_execution_lock_sha256") == chain["execution_lock"]["sha256"]
            and adapter.get("original_samba30_source_seal_sha256") == chain["source_seal"]["sha256"]
            and adapter.get("merged_matrix_lock_sha256") == merged.get("merged_matrix_lock_sha256"), "FINAL_SAMBA_TARGET_GATE_ADAPTER_CHANGED")
    require(receipt.get("status") == "TARGET_COMPLETE" and receipt.get("phase") == "target"
            and receipt.get("target_scored") is True and receipt.get("target_used_for_selection") is False
            and receipt.get("all_registered_outputs_finite") is True and receipt.get("independent_checks", 0) > 0
            and receipt.get("new_optimizer_updates") == 0 and receipt.get("new_training_jobs") == 0
            and receipt.get("original_checkpoints_reselected") is False
            and receipt.get("model_state_unchanged") is True and receipt.get("selected_file_unchanged") is True
            and receipt.get("rng_unchanged") is True and receipt.get("encoded_conversion_count") == 1
            and receipt.get("compute_dtype") == "FP64" and receipt.get("native_public_output_dtype") == "FP32"
            and receipt.get("execution_lock_sha256") == chain["execution_lock"]["sha256"]
            and receipt.get("rule_sha256") == lock.get("rule_sha256") == matrix.get("rule_sha256")
            and receipt.get("worker_code_sha256") == lock.get("worker_code_sha256")
            and receipt.get("merged_target_gate_adapter_sha256") == chain["target_gate_adapter"]["sha256"]
            and receipt.get("merged_target_launcher_sha256") == adapter.get("adapter_sha256"), "FINAL_SAMBA_TARGET_ALGORITHM_CHANGED")
    require(receipt.get("target_release_seals", {}).get("samba30_source_seal_sha256") == chain["source_seal"]["sha256"]
            and receipt.get("target_release_seals", {}).get("adapted120_source_seal_sha256") == chain["merged_source_seal"]["sha256"], "FINAL_SAMBA_MERGED_RELEASE_SEALS_CHANGED")
    require(source.get("status") == "SOURCE_COMPLETE" and source.get("unit") == identity
            and source.get("target_scored") is False and source.get("new_optimizer_updates") == 0
            and source.get("all_registered_outputs_finite") is True
            and source.get("execution_lock_sha256") == chain["execution_lock"]["sha256"]
            and source.get("rule_sha256") == receipt.get("rule_sha256")
            and source.get("selected_checkpoint_sha256") == receipt.get("selected_checkpoint_sha256"), "FINAL_SAMBA_SOURCE_MODEL_CHANGED")
    row = seal["units"].get(name, {})
    selected = lock.get("selected_models", {}).get(name, {})
    require(row.get("receipt_sha256") == chain["source_receipt"]["sha256"]
            and row.get("archive_sha256") == source.get("archive_sha256")
            and row.get("selected_checkpoint_sha256") == receipt.get("selected_checkpoint_sha256") == selected.get("selected_checkpoint_sha256")
            and receipt.get("original_fit_receipt_sha256") == selected.get("fit_receipt_sha256"), "FINAL_SAMBA_SOURCE_CHECKPOINT_BINDING_CHANGED")
    require(matrix.get("units", {}).get("source", {}).get(name, {}).get("receipt_sha256") == chain["source_receipt"]["sha256"]
            and matrix.get("units", {}).get("target", {}).get(name, {}).get("receipt_sha256") == unit["receipt"]["sha256"]
            and matrix.get("units", {}).get("target", {}).get(name, {}).get("archive_sha256") == receipt.get("archive_sha256"), "FINAL_SAMBA_MATRIX_RECEIPT_BINDING_CHANGED")
    return receipt["rule_sha256"]
