"""Freeze the independent formal probe matrix; metadata/byte hashes only.

This program never loads arrays/checkpoints, fits statistics, trains, scores,
publishes or starts another process. It records P1 as conditional, not runnable
alongside P0. The already completed read and synthetic qualifications are never
executed or charged again.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from scripts.autonomous_research_20261020 import native_curve_probe_common as c


def _background_unit(fold, group, seed):
    base = {key: fold[key] for key in ("fold_id", "task", "held_domain")}
    if group == "RIDGE":
        return {**base, "unit_id": f"{fold['fold_id']}__RIDGE_GRID", "kind": "RIDGE_GRID", "group": "H"}
    c.need(group in ("H", "H_STRONG") and seed in c.SEEDS, "PREDECLARED_BACKGROUND_GROUP_AND_SEED_REQUIRED")
    return {**base, "seed": seed, "kind": "MLP", "group": group,
            "unit_id": f"{fold['fold_id']}__{group}__seed{seed}"}


def background_binding(manifest):
    """Freeze receipt-declared old references without reading background packs."""
    entry = manifest["metadata_bindings"]["old_barrier"]
    path = c.inputs._exact(entry, c.inputs.OLD_PUBLIC / "SOURCE_COMPLETION.json")
    c.need(c.sha(path) == entry["sha256"], "OLD_BACKGROUND_SOURCE_BARRIER_CHANGED")
    barrier = c.read(path)
    c.need(barrier.get("status") == "COMPLETE_288_UNITS_416_FITS_UNSCORED" and
           barrier.get("lock_sha256") == c.inputs.OLD_LOCK_SHA256 and barrier.get("completed_units") == 288 and
           barrier.get("completed_formal_fits") == 416, "OLD_BACKGROUND_SOURCE_BARRIER_INCOMPLETE")
    rows = {row["unit"]["unit_id"]: row for row in barrier["units"]}
    c.need(len(rows) == len(barrier["units"]) == 288, "OLD_BACKGROUND_SOURCE_UNITS_DUPLICATED_OR_MISSING")
    records = []
    for fold in manifest["folds"]:
        groups = [(group, seed) for seed in c.SEEDS for group in ("H", "H_STRONG")] + [("RIDGE", None)]
        for group, seed in groups:
            unit = _background_unit(fold, group, seed)
            registered = rows[unit["unit_id"]]
            c.need(registered["unit"] == unit, "OLD_BACKGROUND_UNIT_NOT_IN_ORIGINAL_BARRIER")
            receipt_path = c.inputs.OLD_PUBLIC / unit["unit_id"] / "source_receipt.json"
            receipt_entry = c.artifact_reference(receipt_path, registered["source_receipt_sha256"], check_bytes=True)
            receipt = c.read(receipt_path)
            c.need(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit and
                   receipt.get("lock_sha256") == c.inputs.OLD_LOCK_SHA256, "OLD_BACKGROUND_SOURCE_RECEIPT_CHANGED")
            artifacts = receipt["private_artifact_sha256"]
            c.need(artifacts["held_predictions.npz"] == registered["held_prediction_sha256"], "OLD_BACKGROUND_PREDICTION_NOT_PREDECLARED")
            directory = c.inputs.OLD_PRIVATE / "runs" / unit["unit_id"]
            selected = "selected_ridge.npz" if group == "RIDGE" else "selected.pt"
            record = {**{key: fold[key] for key in ("fold_id", "task", "held_domain")}, "group": group,
                "seed": seed, "unit": unit, "source_receipt": receipt_entry,
                "held_prediction": c.artifact_reference(directory / "held_predictions.npz", artifacts["held_predictions.npz"]),
                "selected_checkpoint": c.artifact_reference(directory / selected, artifacts[selected])}
            if group == "RIDGE":
                c.need(receipt["selected_alpha"] in c.old.RIDGE_ALPHAS, "PRESELECTED_RIDGE_ALPHA_CHANGED")
                record.update(selected_alpha=receipt["selected_alpha"],
                    Ridge_selection=c.artifact_reference(directory / "grid_selection.json", artifacts["grid_selection.json"]))
            records.append(record)
    c.need(len(records) == 160 and len({(row["fold_id"], row["group"], row["seed"]) for row in records}) == 160,
           "EXACT_PREDECLARED_160_BACKGROUND_RECORDS_REQUIRED")
    return {"old_lock_sha256": c.inputs.OLD_LOCK_SHA256,
            "old_label_manifest_sha256": manifest["metadata_bindings"]["old_label_manifest"]["sha256"],
            "old_source_barrier": entry, "records": records,
            "plan_background_numeric_decodes": 0, "plan_background_weights_or_prediction_byte_hashes": 0}


def collect_bindings():
    manifest, artifacts, binding = c._input_state()
    # A single qualified pack, 32 original source scalers/keep archives and
    # 64 selected-H files are hashed as bytes, never decoded here.
    c.need(c.sha(c.inputs._exact(artifacts["native_pack"], c.PRIVATE / "native_prefixes.npz")) == binding["native_pack_sha256"],
           "QUALIFIED_GLOBAL_NATIVE_PACK_BYTES_CHANGED")
    for fold in manifest["folds"]:
        for key, filename in (("source_scaler", "source_scaler.json"), ("derived_keep", "derived_scaler.npz")):
            entry = fold[key]
            path = c.inputs._exact(entry, c.inputs.QUAL_PRIVATE / "data" / fold["fold_id"] / filename)
            c.need(c.sha(path) == entry["sha256"], "QUALIFIED_ORIGINAL_SCALER_BYTES_CHANGED")
    selected = c._selected_map(manifest, artifacts)
    for item in selected.values():
        path = c.inputs._exact(item["selected"], c.inputs.OLD_PRIVATE / "runs" / item["unit"]["unit_id"] / "selected.pt")
        c.need(c.sha(path) == item["selected"]["sha256"], "QUALIFIED_SELECTED_H_BYTES_CHANGED")
    return manifest, binding, selected, c.source_target_binding(manifest, check_bytes=True), background_binding(manifest)


def plan():
    c.need(not c.LOCK.exists(), "EXISTING_FORMAL_EXECUTION_LOCK_DO_NOT_OVERWRITE")
    c.check_acceptance()
    frozen = c.identity()
    qualified_synthetic = c.verify_synthetic_qualification()
    manifest, binding, selected, supervision, background = collect_bindings()
    p0, p1 = c.units((42,), folds=manifest["folds"]), c.units((3407,), folds=manifest["folds"])
    c.need(len(p0) == len(p1) == 96 and c.identity() == frozen, "FORMAL_IDENTITY_OR_MATRIX_CHANGED_DURING_PLAN")
    lock = {"schema": "NATIVE_CURVE_PROBE_EXECUTION_LOCK_V1", "status": c.LOCK_STATUS,
        "identity": frozen, "contract": c.CONTRACT, "gate_spec": c.GATE_SPEC,
        "input_binding": binding, "selected_H": selected, "source_target_binding": supervision,
        "background_binding": background, "synthetic_qualification": qualified_synthetic,
        "folds": [c.inputs._fold_public(fold) for fold in manifest["folds"]],
        "P0_units": p0, "P1_conditional_units": p1,
        "P1_initially_authorized": False, "P0_main_candidate": "F", "publications_required_per_formal_unit": True,
        "actual_exit_zero_required_per_formal_unit": True,
        "new_phase_barrier_required_before_any_held_label_decode": True,
        "historical_development_exposure_retained": True, "outer_sealed": True,
        "plan_numeric_array_decodes": 0, "plan_checkpoint_deserializations": 0,
        "plan_statistic_fits": 0, "new_formal_fits_completed": 0,
        "new_optimizer_steps_during_plan": 0, "prior_synthetic_optimizer_steps_spent": 8,
        "scientific_scope": "ordinary-CNN information baseline qualification, not a novel mechanism or physical-state identification"}
    c.jwrite(c.LOCK, lock)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan",))
    args = parser.parse_args()
    result = plan()
    print(json.dumps({"status": result["status"], "P0_units": len(result["P0_units"]),
                      "P1_conditional_units": len(result["P1_conditional_units"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
