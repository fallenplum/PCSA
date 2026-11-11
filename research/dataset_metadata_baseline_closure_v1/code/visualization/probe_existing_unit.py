"""Limited real-array acceptance, without claiming full-matrix completion."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run_visualization import verify_receipt_risks
from scoring import (
    authenticated_path,
    load_native,
    read_json,
    require,
    score_unit,
    write_json,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    model = next(m for m in manifest["models"] if m["name"] == args.model)
    unit = next(
        u for u in model["units"] if u["fold"] == args.fold and u["seed"] == args.seed
    )
    receipt_path = authenticated_path(unit["receipt"], args.manifest.parent)
    array_path = authenticated_path(unit["archive"], args.manifest.parent)
    receipt = read_json(receipt_path)
    require(
        receipt["status"] == "COMPLETE"
        and receipt["target_used_for_selection"] is False,
        "TARGET_RECEIPT_NOT_CERTIFIED",
    )
    require(
        receipt["outputs"][unit["output_role"]]["archive_sha256"]
        == unit["archive"]["sha256"],
        "TARGET_ARRAY_BINDING_CHANGED",
    )
    certificate_path = authenticated_path(
        unit["source_selection_certificate"], args.manifest.parent
    )
    certificate = read_json(certificate_path)
    require(
        certificate["all_included_arrays_verified"] is True
        and unit["receipt"]["sha256"]
        in certificate["target_evaluation_receipt_sha256"].values(),
        "EXISTING_SOURCE_TARGET_CERTIFICATE_NOT_BOUND",
    )
    cohort = read_json(
        authenticated_path(manifest["cohort_manifest"], args.manifest.parent)
    )["cells"]
    ids = sorted(name for name, row in cohort.items() if row["domain"] == args.fold)
    support = read_json(
        authenticated_path(manifest["source_query_support"], args.manifest.parent)
    )
    source_max = next(
        r["roles"]["train"]["max_supported_query"]
        for r in support["folds"]
        if r["fold"] == args.fold
    )
    unit = dict(unit, archive_path=str(array_path), receipt_path=str(receipt_path))
    data = load_native(unit, ids)
    rows, components = score_unit(data, args.model, args.fold, args.seed, source_max)
    maxdiff = verify_receipt_risks(unit, rows, data)
    mainrows = [r for r in rows if r["window"] == "full"]
    output = dict(
        status="LIMITED_REAL_UNIT_REPLAY_PASS_NOT_FULL_MATRIX",
        model=args.model,
        fold=args.fold,
        seed=args.seed,
        target_cells=len(ids),
        maximum_metric_difference=maxdiff,
        MAPE=float(np.mean([r["MAPE"] for r in mainrows])),
        MAE=float(np.mean([r["MAE"] for r in mainrows])),
        RMSE=float(np.mean([r["RMSE"] for r in mainrows])),
        certified_anchor_cells=len([r for r in components if r["window"] == "full"]),
        source_max_supported_query=source_max,
        training_updates=0,
        individual_values_published=False,
    )
    write_json(args.output, output)
    print(output)


if __name__ == "__main__":
    main()
