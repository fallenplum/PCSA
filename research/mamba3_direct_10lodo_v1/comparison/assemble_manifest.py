"""Bind the completed Direct experiment to the authenticated 360-unit pool.

Only metadata and file digests are read here. Prediction arrays are decoded by
the independently tested scoring program after this manifest is assembled.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re


ARM = "Mamba3-Direct"
STAGE = "viq_only_10lodo_mamba3_direct_v1"
DOMAINS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)
BASE_SHA = "3a55f4f8b3e74a7606dde035f167cd7a099269ed0d86b6e1b1f85106c6db132f"
LOCK_SHA = "f5bb9922d098a999552d8de6bbf631c8cbd936235df526782a75090d6cb790b3"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def entry(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=sha(path))


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def save(path, payload):
    path = Path(path)
    data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, "EXISTING_COMPARISON_IDENTITY_DIFFERS")
        return
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_context(project, expected_lock_sha=LOCK_SHA):
    """Verify all thirty selections before opening any target receipt."""
    project = Path(project).resolve(strict=True)
    public = project / "results" / STAGE
    lock_path = project / "report" / STAGE / "EXPERIMENT_LOCK.json"
    require(sha(lock_path) == expected_lock_sha, "FROZEN_DIRECT_LOCK_CHANGED")
    lock = read(lock_path)
    require(lock["status"] == "IMMUTABLE_SOURCE_TRAIN_LOCK" and lock["new_fits"] == 30,
            "DIRECT_SOURCE_REGISTRATION_CHANGED")
    units = lock["units"]
    expected = {(domain, seed) for domain in DOMAINS for seed in SEEDS}
    require(len(units) == 30 and len({row["name"] for row in units}) == 30
            and {(row["fold"], row["seed"]) for row in units} == expected
            and all(row["arm"] == ARM and row["action"] == "new_train" for row in units),
            "EXACT_THIRTY_DIRECT_UNITS_REQUIRED")
    configuration = lock["configuration"]
    require(configuration["max_successful_updates"] == 4000
            and configuration["batch_size"] == 32 and configuration["microbatch"] == 8
            and configuration["auxiliary_cutoffs"] == [40, 60, 80]
            and configuration["auxiliary_cutoff_weight"] == 0.25
            and configuration["initial_state_eligible_for_selection"] is False,
            "DIRECT_TRAINING_CONTRACT_CHANGED")
    seal_path = public / "SOURCE_SELECTIONS_SEALED.json"
    seal = read(seal_path)
    require(seal["status"] == "ALL_30_SOURCE_SELECTIONS_AND_REPLAYS_SEALED"
            and seal["lock_sha256"] == expected_lock_sha
            and seal["target_scored"] is False and seal["target_used_for_selection"] is False,
            "COMPLETE_SOURCE_ONLY_DIRECT_SEAL_REQUIRED")
    names = {row["name"] for row in units}
    require(set(seal["fit_receipt_sha256"]) == set(seal["source_replay_sha256"]) == names,
            "DIRECT_SOURCE_SEAL_COORDINATES_CHANGED")
    contexts = []
    for unit in units:
        name = unit["name"]
        fit_path = public / "fits" / (name + ".json")
        replay_path = public / "source_replay_receipts" / (name + ".json")
        require(sha(fit_path) == seal["fit_receipt_sha256"][name]
                and sha(replay_path) == seal["source_replay_sha256"][name],
                "DIRECT_SOURCE_RECEIPT_IDENTITY_CHANGED")
        fit, replay = read(fit_path), read(replay_path)
        require(fit["status"] == "COMPLETE" and replay["status"] == "COMPLETE_SOURCE_ONLY"
                and fit["unit"] == replay["unit"] == unit
                and fit["lock_sha256"] == replay["lock_sha256"] == expected_lock_sha
                and fit["configuration"] == configuration,
                "DIRECT_SOURCE_EXECUTION_DIFFERS_FROM_LOCK")
        updates = fit["successful_updates"]
        require(2500 <= updates <= 4000 and updates % 100 == 0
                and 0 < fit["selected_update"] <= updates
                and fit["validation_count"] == updates // 100
                and replay["validation_candidates_replayed"] == fit["validation_count"]
                and (fit["cap_reached"] or fit["patience_reached"]),
                "DIRECT_BUDGET_OR_SELECTION_REPLAY_INCOMPLETE")
        initial = lock["initializations"][ARM + "/" + str(unit["seed"])]
        build = fit["build"]
        for key in ("initial_state_sha256", "common_state_sha256", "authenticated_Mamba3_Flow_initial_state_sha256"):
            require(valid_digest(initial[key]) and initial[key] == build[key], "DIRECT_INITIALIZATION_IDENTITY_CHANGED")
        require(build["parameters"] == build["active_parameters"] == 177109
                and build["direct_head_parameters"] == 16512
                and build["pretrained_selected_weights_loaded"] is False
                and build["observed_soh_input"] is False and build["metadata_input"] is False,
                "DIRECT_ARCHITECTURE_OR_INFORMATION_BUDGET_CHANGED")
        require(replay["fit_receipt_sha256"] == sha(fit_path)
                and replay["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                and replay["selected_update"] == fit["selected_update"]
                and replay["target_scored"] is False and replay["target_used_for_selection"] is False
                and replay["new_optimizer_updates"] == 0
                and valid_digest(replay["selected_model_state_sha256"]),
                "DIRECT_SOURCE_SELECTION_CHAIN_BROKEN")
        source_path = project / ".cache" / STAGE / "evaluations" / name / "source.npz"
        require(sha(source_path) == replay["outputs"]["source"]["archive_sha256"],
                "DIRECT_SOURCE_ARRAY_IDENTITY_CHANGED")
        contexts.append(dict(unit=unit, fit=fit, fit_path=fit_path, replay=replay, replay_path=replay_path))
    require(sum(row["fit"]["successful_updates"] for row in contexts) <= 120000,
            "DIRECT_TOTAL_UPDATE_BUDGET_EXCEEDED")
    return lock_path, seal_path, contexts


def assemble(base_manifest, direct_project, expected_base_sha=BASE_SHA, expected_lock_sha=LOCK_SHA):
    base_manifest = Path(base_manifest).resolve(strict=True)
    require(sha(base_manifest) == expected_base_sha, "CERTIFIED_360_POOL_CHANGED")
    base = read(base_manifest)
    require(tuple(base["domains"]) == DOMAINS and tuple(base["seeds"]) == SEEDS
            and base["final_candidate_pool_sealed"] is True,
            "FROZEN_TEN_DOMAIN_PROTOCOL_CHANGED")
    complete = [row for row in base["models"] if row["status"] == "CERTIFIED_COMPLETE"]
    require(len(complete) == 12 and sum(len(row["units"]) for row in complete) == 360
            and ARM not in {row["name"] for row in base["models"]},
            "TWELVE_COMPLETE_HISTORICAL_MODELS_REQUIRED")
    lock_path, seal_path, contexts = source_context(direct_project, expected_lock_sha)
    project = Path(direct_project).resolve(strict=True)
    public = project / "results" / STAGE
    seal_sha = sha(seal_path)
    algorithm = "authenticated_official_Mamba3_SISO_Direct128_v1_lock_" + expected_lock_sha
    new_units = []
    for context in contexts:
        unit, fit, replay = context["unit"], context["fit"], context["replay"]
        receipt_path = public / "evaluation_receipts" / (unit["name"] + ".json")
        receipt = read(receipt_path)
        require(receipt["status"] == "COMPLETE" and receipt["unit"] == unit
                and receipt["target_used_for_selection"] is False
                and receipt["new_optimizer_updates"] == 0
                and receipt["source_selection_seal_sha256"] == seal_sha
                and receipt["lock_sha256"] == expected_lock_sha,
                "DIRECT_TARGET_GATE_OR_UNIT_CHANGED")
        require(receipt["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                and receipt["selected_update"] == fit["selected_update"]
                and receipt["selected_model_state_sha256"] == replay["selected_model_state_sha256"],
                "DIRECT_SOURCE_SELECTED_TARGET_MODEL_DIFFERS")
        archive_path = project / ".cache" / STAGE / "evaluations" / unit["name"] / "target.npz"
        archive = entry(archive_path)
        require(archive["sha256"] == receipt["outputs"]["target"]["archive_sha256"],
                "DIRECT_TARGET_ARRAY_IDENTITY_CHANGED")
        new_units.append(dict(fold=unit["fold"], seed=unit["seed"],
            algorithm_identity=algorithm, archive=archive, receipt=entry(receipt_path),
            output_role="target", receipt_risk_schema="direct_native_metrics_v1",
            source_selection_seal=entry(seal_path),
            fit_receipt=entry(context["fit_path"])))
    final = deepcopy(base)
    if "final_assembly" in final:
        final["prior_assembly"] = final.pop("final_assembly")
    final["models"].append(dict(name=ARM, role="baseline", status="CERTIFIED_COMPLETE",
        algorithm_identity=algorithm, units=new_units,
        protocol="Original Mamba3 history and learned anchor, direct fixed128 residual, original BOTH supervision"))
    final["final_assembly"] = dict(status="THIRTY_DIRECT_SOURCE_SELECTED_TARGETS_BOUND",
        registered_new_fits=30, new_evaluated_units=30, complete_models=13, total_evaluated_units=390,
        original_360_manifest=entry(base_manifest), direct_lock=entry(lock_path),
        direct_source_seal=entry(seal_path), new_optimizer_updates_performed_by_assembly=0,
        arrays_decoded_by_assembly=0,
        final_figures_policy="SR111 and five lowest full ten-domain equal-weight MAPE among complete baselines",
        scientific_boundaries=["Historical target exposure and seed postselection remain.",
            "Direct has 13760 more parameters than Mamba3-Flow.",
            "Direct residuals have no cutoff-zero or initial-slope constraint.",
            "Samba uniform numerical failure remains excluded."])
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--direct-project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    final = assemble(arguments.base_manifest, arguments.direct_project)
    save(arguments.output, final)
    print(json.dumps(dict(status=final["final_assembly"]["status"],
        complete_models=13, units=390, arrays_decoded=0, manifest_sha256=sha(arguments.output))))


if __name__ == "__main__":
    main()
