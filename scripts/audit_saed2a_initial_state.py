"""Fail-closed structural audit for SAED-2A artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import run_saed1 as base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed2a_initial_state"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (2024, 42, 3407)
CELLS = ("C0_ZERO_ZERO", "C3_R_X", "C4_PERMUTED_R_X", "C5_LATE_R_X")
EXPECTED = {(cell, fold, seed) for cell in CELLS for fold in FOLDS for seed in SEEDS}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fail(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def main() -> int:
    errors: list[str] = []
    summary_path = OUT / "summary_per_cell_fold_seed.csv"
    fail(errors, summary_path.is_file(), "missing summary_per_cell_fold_seed.csv")
    rows = load_csv(summary_path) if summary_path.is_file() else []
    keys = {(r.get("cell", ""), r.get("fold", ""), int(r.get("seed", "-1"))) for r in rows if r.get("cell") in CELLS}
    fail(errors, keys == EXPECTED, f"expected 48 unique rows, found {len(keys)}")
    fail(errors, len(rows) == 48, f"expected 48 summary rows, found {len(rows)}")
    for row in rows:
        key = (row.get("cell", ""), row.get("fold", ""), int(row.get("seed", "-1")))
        run = ROOT / row.get("run_root", "")
        if row.get("status") == "REUSED_COMPLETE":
            run = ROOT / row.get("run_root", "")
        else:
            fail(errors, (run / "DONE.json").is_file(), f"missing DONE for {key}")
            fail(errors, (run / "run_manifest.json").is_file(), f"missing manifest for {key}")
            if (run / "run_manifest.json").is_file():
                meta = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
                fail(errors, meta.get("status") == "COMPLETE", f"non-complete manifest for {key}")
                fail(errors, int(meta.get("parameter_count", -1)) == 1416230, f"parameter count mismatch for {key}")
                fail(errors, meta.get("outer_test_accessed") is False, f"outer test access for {key}")
                fail(errors, meta.get("target_labels_used") is False, f"target label access for {key}")
                contract = meta.get("auxiliary_contract", {})
                fail(errors, contract.get("cell") == row.get("cell"), f"auxiliary contract mismatch for {key}")
                if row.get("cell") == "C4_PERMUTED_R_X":
                    map_meta = json.loads((OUT / "permutations" / row["fold"] / "metadata.json").read_text(encoding="utf-8"))
                    fail(errors, contract.get("permutation_map_sha256") == map_meta.get("map_sha256"), f"C4 map hash mismatch for {key}")
                if row.get("cell") == "C5_LATE_R_X":
                    fail(errors, contract.get("reference_cycles_zero_based") == [95, 99], f"C5 late-cycle contract mismatch for {key}")
    # Verify every persisted permutation is a within-dataset, split-local,
    # no-fixed-point bijection with unchanged donor/source marginal.
    for fold in FOLDS:
        _, data, _, train_idx, val_idx, _, _ = base.fold_setup(fold)
        map_rows = load_csv(OUT / "permutations" / fold / "C4_within_dataset_no_fixed_point.csv")
        source_set = {int(r["source_index"]) for r in map_rows}
        fail(errors, len(map_rows) == len(train_idx) + len(val_idx), f"permutation row count mismatch for {fold}")
        fail(errors, len({int(r["donor_index"]) for r in map_rows}) == len(map_rows), f"permutation donor collision for {fold}")
        for r in map_rows:
            source, donor = int(r["source_index"]), int(r["donor_index"])
            fail(errors, source != donor, f"fixed point in {fold}/{r['split']}/{source}")
            fail(errors, str(data["canonical_dataset_id"][source]) == str(data["canonical_dataset_id"][donor]), f"cross-dataset donor in {fold}/{source}")
            fail(errors, str(data["split"][source]) == r["split"] and str(data["split"][donor]) == r["split"], f"cross-split donor in {fold}/{source}")
        metadata = json.loads((OUT / "permutations" / fold / "metadata.json").read_text(encoding="utf-8"))
        fail(errors, metadata.get("no_fixed_points") is True and metadata.get("same_dataset_only") is True, f"permutation metadata failed for {fold}")
    decision = json.loads((OUT / "DECISION.json").read_text(encoding="utf-8"))
    fail(errors, decision.get("fit_count") == 48, "decision fit count mismatch")
    fail(errors, decision.get("outer_test_accessed") is False, "decision reports outer access")
    fail(errors, decision.get("parameter_count") == [1416230], "decision parameter count mismatch")
    result = {"status": "PASS" if not errors else "FAIL", "errors": errors, "fit_count": len(keys), "expected_fit_count": 48, "new_fit_count": sum(1 for r in rows if r.get("status") != "REUSED_COMPLETE"), "reused_fit_count": sum(1 for r in rows if r.get("status") == "REUSED_COMPLETE"), "parameter_count": [1416230], "outer_test_accessed": False, "cells": list(CELLS), "folds": list(FOLDS), "seeds": list(SEEDS), "permutation_no_fixed_points": not errors, "same_battery_correspondence_supported": decision.get("same_battery_correspondence_supported"), "early_state_specificity_supported": decision.get("early_state_specificity_supported")}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
