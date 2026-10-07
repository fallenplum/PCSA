"""Recover existing T1 selected predictions; fail closed on exact provenance.

This is deterministic replay to an already locked selected epoch, not a new
experiment or budget extension. No model checkpoint is written.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1

OUT = ROOT / "results/f0_strong_baseline_failure/recovery"
LOCK = ROOT / "configs/F0_STRONG_BASELINE_FAILURE_MODE_LOCK.json"
LAST: dict = {}


def original_root(fold: str, seed: int) -> Path:
    name = "t1_target_coordinate_matched" if seed == 2024 else "t1_multiseed_within_domain"
    return ROOT / "results" / name / "A1_true_anchor" / fold / f"seed{seed}"


def evaluate_collect(model, loader, device, cell):
    # Same validation iterator, forward operations and metric implementation
    # as T1. Extra iteration would consume DataLoader RNG and is forbidden.
    model.eval()
    rows, predictions, ids, domains, queries = [], [], [], [], []
    with torch.no_grad():
        for raw in loader:
            batch = t1.n1a.batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            q = t1.final_queries(output.trajectory_queries, batch.get("anchor_soh"), cell)
            full = t1.n1a.interpolate_queries(q.float(), model.query_positions.float(), t1.HORIZON)
            p = full.cpu().numpy()
            rows.extend(t1.n1.metric_rows(p, batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            predictions.append(p)
            queries.append(q.cpu().numpy())
            ids.extend(batch["battery_id"])
            domains.extend(batch["dataset"])
    by_dataset = [float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == d])) for d in sorted({r["dataset"] for r in rows})]
    metric = {"battery_count": len(rows), "dataset_count": len(by_dataset), "dataset_macro_mape_percent": float(np.mean(by_dataset)), "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])), "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows]))}
    for h in (50, 100, 200):
        metric[f"tau{h}_mape_percent"] = float(np.nanmean([r[f"tau{h}_mape_percent"] for r in rows]))
    LAST.clear()
    LAST.update(prediction_encoded=np.concatenate(predictions), absolute_query_encoded=np.concatenate(queries), query_positions=model.query_positions.cpu().numpy(), battery_id=np.asarray(ids), dataset=np.asarray(domains))
    return rows, metric


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def recover(fold, seed, device):
    prior = original_root(fold, seed)
    m = json.loads((prior / "run_manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "COMPLETE" or m["outer_test_accessed"]:
        raise RuntimeError("Original run is not an eligible completed source-validation run")
    dest = OUT / "A1_true_anchor" / fold / f"seed{seed}"
    gate_path = dest / "RECOVERY_GATE.json"
    if gate_path.is_file():
        old = json.loads(gate_path.read_text(encoding="utf-8"))
        if old["status"] == "PASS" and (dest / "selected_predictions.npz").is_file() and t1.sha256_file(dest / "selected_predictions.npz") == old["prediction_sha256"]:
            print(json.dumps({"stage": "F0_RECOVERY_REUSE", "fold": fold, "seed": seed}), flush=True)
            return old
    t1.evaluate_cell = evaluate_collect
    r = t1.train_cell(fold, "A1_true_anchor", seed, device, OUT, epochs_override=int(m["best_epoch"]))
    original_rows = {x["battery_id"]: x for x in read_csv(prior / "validation_per_battery.csv")}
    new_rows = read_csv(dest / "validation_per_battery.csv")
    discrepancy = max(abs(float(x["mape_percent"]) - float(original_rows[x["battery_id"]]["mape_percent"])) for x in new_rows)
    metric_original = json.loads((prior / "validation_metrics.json").read_text(encoding="utf-8"))["dataset_macro_mape_percent"]
    orders0 = json.loads((prior / "training_order_hashes.json").read_text(encoding="utf-8"))["epochs"][:int(m["best_epoch"])]
    orders1 = json.loads((dest / "training_order_hashes.json").read_text(encoding="utf-8"))["epochs"]
    checks = {
        "initial_state_hash_exact": r["initial_model_state_hash"] == m["initial_model_state_hash"],
        "selected_state_hash_exact": r["selected_model_state_hash"] == m["selected_model_state_hash"],
        "selected_epoch_exact": r["best_epoch"] == m["best_epoch"],
        "training_order_hashes_exact": orders0 == orders1,
        "validation_batteries_exact": set(original_rows) == {x["battery_id"] for x in new_rows},
        "per_battery_mape_exact_within_tolerance": discrepancy <= 1e-8,
        "aggregate_mape_exact_within_tolerance": abs(r["dataset_macro_mape_percent"] - metric_original) <= 1e-8,
    }
    gate = {"status": "PASS" if all(checks.values()) else "FAIL", "fold": fold, "seed": seed, "checks": checks, "max_battery_difference_pp": discrepancy, "selected_state_hash": r["selected_model_state_hash"], "original_selected_state_hash": m["selected_model_state_hash"], "original_run": str(prior.relative_to(ROOT)), "original_manifest_sha256": t1.sha256_file(prior / "run_manifest.json"), "lock_sha256": t1.sha256_file(LOCK), "recovery_runner_sha256": t1.sha256_file(Path(__file__)), "replayed_epochs": m["best_epoch"], "original_epochs_ran": m["epochs_ran"], "outer_test_evaluated": False, "checkpoint_retained": False}
    if gate["status"] == "PASS":
        np.savez_compressed(dest / "selected_predictions.npz", **LAST)
        gate["prediction_sha256"] = t1.sha256_file(dest / "selected_predictions.npz")
    t1.write_json(gate_path, gate)
    print(json.dumps({"stage": "F0_RECOVERY_GATE", **gate}), flush=True)
    if gate["status"] != "PASS":
        raise RuntimeError(f"Recovery identity failed: {fold}/{seed}")
    return gate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="+", default=list(t1.FOLDS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 3407])
    a = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gates = [recover(f, s, device) for f in a.folds for s in a.seeds]
    t1.write_json(OUT / "RECOVERY_COMPLETION.json", {"status": "PASS" if all(g["status"] == "PASS" for g in gates) else "FAIL", "count": len(gates), "gates": gates})


if __name__ == "__main__":
    main()
