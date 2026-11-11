"""Compose240 historical and150 newly evaluated units without loading arrays.

Use only after the merged source gate and the uniform Samba FP64 matrix are
complete. New adapted units replace their historical native-budget units.
The latter are retained in a separate comparison manifest.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from final_identity import (
    ADAPTED_ARMS,
    SAMBA_STAGE,
    adaptation_context,
    entry,
    read_json,
    require,
    sha,
    validate_adapted_chain,
    validate_samba_chain,
)
from scoring import DOMAINS, SEEDS, verify_samba_numerical_certificate, write_json


REUSED_MODELS = (
    "SR-111", "Mamba3-Flow", "Vanilla-Mamba2-Flow", "BatteryMFormer-VIQ",
    "IC2ML-VIQ", "MambaSL-VIQ", "iTransformer-VIQ", "RUL-Mamba-VIQ",
)


def identity(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def absolute_artifacts(value, base):
    if isinstance(value, dict):
        result = {key: absolute_artifacts(item, base) for key, item in value.items()}
        if isinstance(result.get("path"), str) and "sha256" in result:
            path = Path(result["path"])
            result["path"] = str((path if path.is_absolute() else base / path).resolve(strict=True))
        return result
    if isinstance(value, list):
        return [absolute_artifacts(item, base) for item in value]
    return value


def full_matrix(units):
    return len(units) == 30 and {(item["fold"], int(item["seed"])) for item in units} == {
        (domain, seed) for domain in DOMAINS for seed in SEEDS
    }


def model_record(name, units, protocol):
    require(full_matrix(units), "FINAL_COMPLETE30_MODEL_REQUIRED_" + name)
    algorithm = identity(dict(model=name, protocol=protocol))
    return dict(name=name, role="main" if name == "SR-111" else "baseline", status="CERTIFIED_COMPLETE",
                algorithm_identity=algorithm, identity_scope=protocol,
                units=[dict(row, algorithm_identity=algorithm) for row in units])


def new_adapted_models(contexts, evaluations_root):
    grouped = {arm: [] for arm in ADAPTED_ARMS}
    for context in contexts:
        unit = context["unit"]
        receipt_path = context["target_receipt_path"]
        receipt = read_json(receipt_path)
        row = dict(fold=unit["fold"], seed=int(unit["seed"]), receipt=entry(receipt_path), output_role="target",
                   source_adaptation_chain=context["chain"], execution_stage=context["execution_stage"])
        validate_adapted_chain(context["chain"], receipt, row, receipt_path.parent)
        archive_path = Path(evaluations_root) / unit["name"] / "target.npz"
        row["archive"] = entry(archive_path)
        require(row["archive"]["sha256"] == receipt["outputs"]["target"]["archive_sha256"], "FINAL_ADAPTED_ARRAY_SHA_CHANGED")
        row["lock_sha256"] = receipt["lock_sha256"]
        grouped[unit["arm"]].append(row)
    return [model_record(arm, units, dict(kind="uniform_source_adaptation",
               execution_stage=units[0]["execution_stage"],
               merged_lock_sha256=units[0]["source_adaptation_chain"]["merged_lock"]["sha256"],
               update0_eligible=False)) for arm, units in grouped.items()]


def samba_model(public_root, evaluations_root, merged_chain, certificate_path):
    public_root = Path(public_root).resolve(strict=True)
    matrix_path = public_root / "MATRIX_METADATA.json"
    matrix = read_json(matrix_path)
    if matrix.get("status") == "FAILED":
        failures = matrix.get("failures", [])
        require(matrix.get("eligible_for_main_table") is False and failures
                and matrix.get("new_optimizer_updates") == 0
                and any(item.get("numerical_nonfinite") is True for item in failures),
                "FINAL_SAMBA_FAILED_MATRIX_REQUIRES_NUMERICAL_EVIDENCE")
        return dict(name="SambaMixer-VIQ", role="baseline", status="EXCLUDED_UNIFORM_NUMERICAL_FAILURE",
                    algorithm_identity=identity(dict(model="SambaMixer-VIQ", rule_sha256=matrix.get("rule_sha256"))),
                    units=[], exclusion_evidence=dict(matrix_metadata=entry(matrix_path),
                        successful_source_units=matrix.get("source_units_complete", 0),
                        successful_target_units=matrix.get("target_units_complete", 0),
                        failed_evaluations=len(failures), included_arrays=0,
                        reason="uniform FP64 arm excluded after numerical failure; no retry or partial ranking"))
    require(matrix.get("status") == "COMPLETE" and matrix.get("eligible_for_main_table") is True
            and matrix.get("source_units_complete") == matrix.get("target_units_complete") == 30
            and not matrix.get("failures"), "FINAL_SAMBA_FULL30_MATRIX_REQUIRED")
    require(not list((public_root / "failures").glob("*.json")), "FINAL_SAMBA_FAILURES_PRESENT")
    common = dict(merged_chain, execution_lock=entry(public_root / "EXECUTION_LOCK.json"),
                  source_seal=entry(public_root / "ALL_SOURCE_SELECTIONS_SEALED.json"),
                  target_gate_adapter=entry(public_root / "MERGED_TARGET_GATE_ADAPTER.json"),
                  matrix_metadata=entry(matrix_path))
    rows = []
    for name, expected in sorted(matrix.get("units", {}).get("target", {}).items()):
        receipt_path = public_root / "target_receipts" / (name + ".json")
        receipt = read_json(receipt_path)
        unit = receipt.get("unit", {})
        row = dict(fold=unit["fold"], seed=int(unit["seed"]), receipt=entry(receipt_path), output_role="target",
                   samba_fp64_chain=dict(common, source_receipt=entry(public_root / "source_receipts" / (name + ".json"))))
        require(row["receipt"]["sha256"] == expected.get("receipt_sha256"), "FINAL_SAMBA_TARGET_RECEIPT_CHANGED")
        validate_samba_chain(row["samba_fp64_chain"], receipt, row, receipt_path.parent)
        row["archive"] = entry(Path(evaluations_root) / name / "target.npz")
        require(row["archive"]["sha256"] == receipt.get("archive_sha256") == expected.get("archive_sha256"), "FINAL_SAMBA_ARRAY_SHA_CHANGED")
        rows.append(row)
    require(full_matrix(rows), "FINAL_SAMBA_EXACT30_COORDINATES_REQUIRED")
    rule_sha = read_json(common["execution_lock"]["path"])["rule_sha256"]
    certificate = dict(status="PASS", certification_scope="completed uniform FP64 execution metadata and file hashes; numerical replay remains scoring.py",
        target_evaluation_receipt_sha256={read_json(row["receipt"]["path"])["unit"]["name"]: row["receipt"]["sha256"] for row in rows},
        numerical_algorithm_sha256=rule_sha, matrix_metadata=common["matrix_metadata"],
        execution_lock=common["execution_lock"], target_used_for_selection=False,
        arrays_decoded=0, optimizer_updates=0)
    if Path(certificate_path).exists():
        require(read_json(certificate_path) == certificate, "EXISTING_FINAL_SAMBA_CERTIFICATE_CHANGED")
    else:
        write_json(certificate_path, certificate)
    verified = verify_samba_numerical_certificate(certificate, rows)
    model = model_record("SambaMixer-VIQ", rows, dict(kind="uniform_FP64_inference_over_original_source_selected_weights", numerical_algorithm_sha256=verified))
    model.update(numerical_compat_identity=verified, numerical_compat_certificate=entry(certificate_path))
    for row in model["units"]:
        row["numerical_compat_identity"] = verified
    return model


def build(existing_manifest, metadata_root, evaluations_root, samba_public_root, samba_evaluations_root, samba_certificate):
    # All source metadata are authenticated before any new target receipt or
    # prediction file is touched. NPZ members are never decoded in this tool.
    contexts = adaptation_context(metadata_root)
    existing_path = Path(existing_manifest).resolve(strict=True)
    existing = absolute_artifacts(read_json(existing_path), existing_path.parent)
    require(tuple(existing.get("domains", [])) == DOMAINS and tuple(existing.get("seeds", [])) == SEEDS, "FINAL_FROZEN_TASK_MATRIX_CHANGED")
    old = {model["name"]: model for model in existing["models"]}
    reused = []
    for name in REUSED_MODELS:
        require(name in old and old[name].get("status") == "CERTIFIED_COMPLETE" and full_matrix(old[name]["units"]), "FINAL_HISTORICAL30_NOT_CERTIFIED_" + name)
        reused.append(deepcopy(old[name]))
    adapted = new_adapted_models(contexts, evaluations_root)
    merged_chain = {key: value for key, value in contexts[0]["chain"].items() if key not in ("fit_receipt", "source_replay_receipt")}
    samba = samba_model(samba_public_root, samba_evaluations_root, merged_chain, samba_certificate)
    samba_eligible = samba["status"] == "CERTIFIED_COMPLETE"
    included_units = 390 if samba_eligible else 360
    final = {key: deepcopy(existing[key]) for key in ("schema_version", "domains", "seeds", "cohort_manifest", "source_query_support")}
    final.update(final_candidate_pool_sealed=True, models=reused + adapted + [samba],
        pending_artifacts=[], target_arrays_decoded=0, training_updates=0,
        final_assembly=dict(historical_reused_units=240, newly_adapted_units=120, new_uniform_Samba_units=30,
            registered_units=390, total_units=included_units, included_Samba_units=30 if samba_eligible else 0,
            registered_target_matrix_complete=samba_eligible, original_native_budget_units_replaced=120,
            baseline_selection="five lowest ten-domain equal-weight MAPE among all complete eligible final baselines after scoring",
            model_selection_did_not_use_target_performance=True, existing_manifest=entry(existing_path)))
    require(len(final["models"]) == 13 and sum(len(model["units"]) for model in final["models"]) == included_units, "FINAL_REGISTERED_MODEL_SUPPORT_CHANGED")
    historical = {key: deepcopy(existing[key]) for key in ("schema_version", "domains", "seeds", "cohort_manifest", "source_query_support")}
    historical_models = [deepcopy(old["SR-111"])]
    for name in ADAPTED_ARMS:
        require(name in old and old[name].get("status") == "CERTIFIED_COMPLETE" and full_matrix(old[name]["units"]), "HISTORICAL_NATIVE_BUDGET30_MISSING_" + name)
        historical_models.append(deepcopy(old[name]))
    historical.update(final_candidate_pool_sealed=False, models=historical_models, pending_artifacts=[],
        comparison_scope="historical native-budget controls, kept separate from the final adapted ranking",
        target_arrays_decoded=0, training_updates=0)
    return final, historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-manifest", type=Path, required=True)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--adaptation-evaluations-root", type=Path, required=True)
    parser.add_argument("--samba-public-root", type=Path)
    parser.add_argument("--samba-evaluations-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-budget-output", type=Path, required=True)
    parser.add_argument("--samba-certificate-output", type=Path, required=True)
    args = parser.parse_args()
    final, historical = build(args.existing_manifest, args.metadata_root, args.adaptation_evaluations_root,
        args.samba_public_root or args.metadata_root / "results" / SAMBA_STAGE,
        args.samba_evaluations_root, args.samba_certificate_output)
    write_json(args.output, final)
    write_json(args.historical_budget_output, historical)
    print(json.dumps(dict(status="FINAL_METADATA_MANIFEST_ASSEMBLED_ARRAYS_NOT_DECODED", models=13,
                         units=final["final_assembly"]["total_units"],
                         registered_target_matrix_complete=final["final_assembly"]["registered_target_matrix_complete"],
                         final_manifest_sha256=sha(args.output), historical_manifest_sha256=sha(args.historical_budget_output))))


if __name__ == "__main__":
    main()
