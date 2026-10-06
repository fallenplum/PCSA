"""Fail-closed audit for the SAED1 C0-C3 matched ablation."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
import run_saed1_causal_ablation as run
import run_saed1 as base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed1_causal"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("C0_ZERO_ZERO", "C1_R_ZERO", "C2_ZERO_X", "C3_R_X")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    required = ("run_manifest.json", "DONE.json", "training_history.csv", "training_order_hashes.json", "validation_metrics.json", "validation_per_battery.csv", "source_domain_risk.csv", "validation_predictions.npz")
    rows = []
    for cell in CELLS:
        for fold in FOLDS:
            path = OUT / cell / fold / "seed2024"
            checks = {name: (path / name).is_file() for name in required}
            manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8")) if checks["run_manifest.json"] else {}
            rows.append({"cell":cell,"fold":fold,"status":manifest.get("status"),"done":manifest.get("done_marker"),"required_all":all(checks.values()),"parameter_count":manifest.get("parameter_count"),"initial_hash":manifest.get("initial_model_state_hash"),"base_hash":manifest.get("a0_base_state_hash"),"outer_test_accessed":manifest.get("outer_test_accessed"),"manifest_sha256":sha256_file(path/"run_manifest.json") if checks["run_manifest.json"] else ""})
    parameter_ok = {r["parameter_count"] for r in rows} == {1416230}
    init_ok = len({r["initial_hash"] for r in rows}) == 1
    base_ok = len({r["base_hash"] for r in rows}) == 1
    completion_ok = len(rows) == 16 and all(r["status"] == "COMPLETE" and r["done"] == "COMPLETE" and r["required_all"] for r in rows)
    protocol_ok = all(r["outer_test_accessed"] is False for r in rows)
    order_hashes = {}
    for fold in FOLDS:
        values = []
        for cell in CELLS:
            payload = json.loads((OUT / cell / fold / "seed2024/training_order_hashes.json").read_text(encoding="utf-8"))
            values.append([entry.get("source_order_sha256") for entry in payload.get("epochs", [])])
        common = min(len(value) for value in values)
        order_hashes[fold] = {"common_prefix_epochs": common, "same": len({tuple(value[:common]) for value in values}) == 1, "lengths": [len(value) for value in values]}
    order_ok = all(value["same"] for value in order_hashes.values())

    # Input tensor contract on one source and one validation row per fold.
    input_checks = []
    for fold in FOLDS:
        _corpus, data, _split, train, val, stats, global_ref = base.fold_setup(fold)
        indices = np.concatenate([train[:1], val[:1]])
        datasets = {cell: run.CausalDataset(data, indices, stats, global_ref, cell) for cell in CELLS}
        for j in range(len(indices)):
            c0, c1, c2, c3 = [datasets[cell][j] for cell in CELLS]
            input_checks.append({"fold":fold,"row":int(indices[j]),"c0_phenotype_zero":bool(torch.all(c0["phenotype_input"] == 0)),"c0_evolution_zero":bool(torch.all(c0["evolution_input"] == 0)),"c1_phenotype_nonzero":bool(torch.any(c1["phenotype_input"] != 0)),"c1_evolution_zero":bool(torch.all(c1["evolution_input"] == 0)),"c2_phenotype_zero":bool(torch.all(c2["phenotype_input"] == 0)),"c2_evolution_nonzero":bool(torch.any(c2["evolution_input"] != 0)),"c3_phenotype_nonzero":bool(torch.any(c3["phenotype_input"] != 0)),"c3_evolution_nonzero":bool(torch.any(c3["evolution_input"] != 0)),"base_curves_same":bool(torch.equal(c0["curves"],c3["curves"])),"base_physical_same":bool(torch.equal(c0["physical"],c3["physical"]))})
    input_ok = all(all(value for key,value in row.items() if key not in ("fold","row")) for row in input_checks)
    result = {"status":"PASS" if parameter_ok and init_ok and base_ok and completion_ok and protocol_ok and input_ok and order_ok else "FAIL","fit_count":len(rows),"parameter_count_ok":parameter_ok,"initial_hash_same":init_ok,"base_hash_same":base_ok,"completion_ok":completion_ok,"outer_test_accessed_ok":protocol_ok,"input_contract_ok":input_ok,"training_order_same_by_fold":order_hashes,"training_order_ok":order_ok,"rows":rows,"input_checks":input_checks}
    (ROOT / "audit/SAED1_CAUSAL_AUDIT.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","fit_count","parameter_count_ok","initial_hash_same","base_hash_same","completion_ok","outer_test_accessed_ok","input_contract_ok","training_order_ok")},ensure_ascii=False,indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
