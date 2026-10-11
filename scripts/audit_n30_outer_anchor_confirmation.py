"""Independent artifact audit for N30 outer anchor confirmation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LOCK_PATH = ROOT / "configs" / "N30_OUTER_ANCHOR_CONFIRMATION_LOCK.json"
OUT = ROOT / "results" / "n30_outer_anchor_confirmation"
FOLDS = ["CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR"]
SEEDS = [42, 2024, 3407]
CELLS = ["ABS_DIRECT", "ANCHOR_DIRECT"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    errors: list[str] = []
    lock = read_json(LOCK_PATH)
    rows: list[dict[str, Any]] = []
    expected = {(cell, fold, seed) for cell in CELLS for fold in FOLDS for seed in SEEDS}
    for cell, fold, seed in sorted(expected):
        root = OUT / cell / fold / f"seed{seed}"
        manifest_path = root / "run_manifest.json"
        order_path = root / "training_order_hashes.json"
        metric_path = root / "validation_metrics.json"
        test_path = root / "test_metrics.json"
        if not all(path.is_file() for path in (manifest_path, order_path, metric_path, test_path, root / "test_per_battery.csv")):
            errors.append(f"missing artifact {cell}/{fold}/seed{seed}")
            continue
        manifest = read_json(manifest_path)
        metric = read_json(metric_path)
        test_metric = read_json(test_path)
        if manifest.get("status") != "COMPLETE":
            errors.append(f"incomplete manifest {cell}/{fold}/seed{seed}")
        if manifest.get("outer_test_accessed") is not True:
            errors.append(f"outer test not marked exactly once {cell}/{fold}/seed{seed}")
        if manifest.get("checkpoint_artifact_retained") is not False:
            errors.append(f"checkpoint policy violation {cell}/{fold}/seed{seed}")
        if manifest.get("parameter_count") != 807652:
            errors.append(f"parameter mismatch {cell}/{fold}/seed{seed}: {manifest.get('parameter_count')}")
        if not np.isfinite(float(metric["dataset_macro_mape_percent"])) or not np.isfinite(float(test_metric["dataset_macro_mape_percent"])):
            errors.append(f"nonfinite metric {cell}/{fold}/seed{seed}")
        rows.append({"cell": cell, "fold": fold, "seed": seed, "initial_model_state_hash": manifest.get("initial_model_state_hash"), "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "validation_mape": float(metric["dataset_macro_mape_percent"]), "test_mape": float(test_metric["dataset_macro_mape_percent"])})
    if len(rows) != len(expected):
        errors.append(f"fit count {len(rows)} != {len(expected)}")
    by_pair: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_pair.setdefault((row["fold"], row["seed"]), {})[row["cell"]] = row
    pair_checks = []
    for key, group in sorted(by_pair.items()):
        ok = set(group) == set(CELLS) and group.get("ABS_DIRECT", {}).get("initial_model_state_hash") == group.get("ANCHOR_DIRECT", {}).get("initial_model_state_hash")
        if not ok:
            errors.append(f"initial hash mismatch {key}")
        orders = []
        for cell in CELLS:
            order = read_json(OUT / cell / key[0] / f"seed{key[1]}" / "training_order_hashes.json") if (OUT / cell / key[0] / f"seed{key[1]}" / "training_order_hashes.json").is_file() else {}
            orders.append(order.get("epochs", []))
        # Early stopping can select different epochs.  The required control
        # is identical order on every epoch both cells actually ran, i.e. the
        # common prefix, rather than equal history length.
        common = min((len(order) for order in orders), default=0)
        order_ok = len(orders) == 2 and common > 0 and orders[0][:common] == orders[1][:common]
        if not order_ok:
            errors.append(f"training order mismatch {key}")
        pair_checks.append({"fold": key[0], "seed": key[1], "initial_hash_match": ok, "training_order_match": order_ok, "common_epoch_count": common, "abs_epoch_count": len(orders[0]) if orders else 0, "anchor_epoch_count": len(orders[1]) if len(orders) > 1 else 0})
    write_csv = lambda path, data: path.write_text("fold,seed,initial_hash_match,training_order_match\n" + "\n".join(f"{r['fold']},{r['seed']},{str(r['initial_hash_match']).lower()},{str(r['training_order_match']).lower()}" for r in data) + "\n", encoding="utf-8")
    write_csv(OUT / "pair_protocol_audit.csv", pair_checks)
    comparison_path = OUT / "ANCHOR_VS_ABS_COMPARISON.json"
    if not comparison_path.is_file():
        errors.append("missing comparison")
    else:
        comparison = read_json(comparison_path)
        gate = comparison.get("promotion_gate", {})
        if comparison.get("dataset_count") != 10:
            errors.append(f"dataset count {comparison.get('dataset_count')} != 10")
        if not np.isfinite(float(comparison.get("mean_gain_pp"))):
            errors.append("nonfinite mean gain")
        if int(comparison.get("positive_datasets", -1)) < 0:
            errors.append("invalid positive dataset count")
        if gate.get("mean_gain_positive") is not bool(float(comparison.get("mean_gain_pp")) > 0.0):
            errors.append("promotion gate inconsistent with mean gain")
    audit = {
        "status": "PASS" if not errors else "FAIL",
        "protocol": lock.get("protocol"),
        "fit_count": len(rows),
        "expected_fit_count": len(expected),
        "pair_count": len(pair_checks),
        "all_outer_test_accessed": bool(rows) and all((OUT / row["cell"] / row["fold"] / f"seed{row['seed']}" / "test_per_battery.csv").is_file() for row in rows),
        "checkpoint_artifacts_retained": any(path.suffix in {".pt", ".pth", ".ckpt"} for path in OUT.rglob("*")),
        "errors": errors,
        "lock_sha256": sha256_file(LOCK_PATH),
        "runner_sha256": sha256_file(ROOT / "scripts" / "run_n30_outer_anchor_confirmation.py"),
    }
    (OUT / "N30_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
