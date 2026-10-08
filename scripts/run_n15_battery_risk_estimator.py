"""N15 loss-reduction control; reuses the locked N14 absolute-prefix H0.

Only the prediction loss reduction changes. All source task construction,
normalization, Dataset, forward graph, data order and selection metrics are
the same as N14 I0. No target rows, checkpoints or dense predictions survive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n14_source_holdout_coordinates as n14

shared, n1, n1a, n6 = n14.shared, n14.n1, n14.n1a, n14.n6
LOCK_PATH = ROOT / "configs" / "N15_BATTERY_RISK_ESTIMATOR_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
LOCK_HASH = shared.sha256_file(LOCK_PATH)
SCRIPT_HASH = shared.sha256_file(Path(__file__))
PARENT_SCRIPT_HASH = shared.sha256_file(ROOT / "scripts" / "run_n14_source_holdout_coordinates.py")
OUT = ROOT / "results" / "n15_battery_risk_estimator"
CELL = "R1_BATTERY_MEAN_MSE"
BASE_CELL = "I0_ABSOLUTE_PREFIX"


def battery_mean_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(pred.dtype)
    point_error = (pred - target).square() * weight
    count = weight.sum(dim=-1)
    valid = count > 0
    if not bool(valid.any()):
        raise RuntimeError("batch has no future-query supervision")
    loss_i = point_error.sum(dim=-1) / count.clamp_min(1.0)
    return loss_i[valid].mean()


def baseline_manifest(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / BASE_CELL / n14.task_name(task) / f"seed{seed}" / "run_manifest.json"
    base = json.loads(path.read_text())
    if base["status"] != "COMPLETE" or base["runner_sha256"] != PARENT_SCRIPT_HASH or base["lock_sha256"] != n14.LOCK_HASH:
        raise RuntimeError(f"baseline is not the locked completed N14 I0: {path}")
    return base, path


def fit(task: dict[str, str], seed: int, device: torch.device, out: Path, epochs: int = 40) -> dict[str, Any]:
    name = n14.task_name(task)
    base, base_path = baseline_manifest(task, seed)
    run = out / CELL / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        if old["status"] == "COMPLETE":
            if old["runner_sha256"] != SCRIPT_HASH or old["lock_sha256"] != LOCK_HASH:
                raise RuntimeError("completed result has stale provenance")
            return old["summary_row"]
    shared.set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus = n14.load_task(task)
    cache_key = (task["outer_fold"], task["inner_holdout"])
    if cache_key not in n14.STATS_CACHE:
        n14.STATS_CACHE[cache_key] = n1.fit_stats(data, train_idx)
    stats = n14.STATS_CACHE[cache_key]
    train_loader = DataLoader(n14.CoordinateDataset(data, train_idx, stats, BASE_CELL), batch_size=32, shuffle=True,
                              num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(n14.CoordinateDataset(data, val_idx, stats, BASE_CELL), batch_size=32, shuffle=False, num_workers=0)
    model = n14.CoordinateModel(BASE_CELL, device)
    initial_hash = shared.tensor_state_hash(model.base)
    matches = {
        "initial_core": initial_hash == base["initial_core_hash"],
        "train_ids": n14.id_hash(data, train_idx) == base["train_id_sha256"],
        "selection_ids": n14.id_hash(data, val_idx) == base["selection_id_sha256"],
        "inner_ids": n14.id_hash(data, inner_idx) == base["inner_holdout_id_sha256"],
        "normalization": {k: v.tolist() for k, v in stats.items()} == base["normalization_statistics"],
        "parameters": sum(p.numel() for p in model.parameters()) == base["parameter_count"] == LOCK["parameters"],
    }
    if not all(matches.values()):
        raise RuntimeError(f"matched control failed: {matches}")
    if str(corpus) not in n14.CORPUS_HASH_CACHE:
        n14.CORPUS_HASH_CACHE[str(corpus)] = shared.sha256_file(corpus)
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": CELL, "task": task, "seed": seed,
                "runner_sha256": SCRIPT_HASH, "parent_runner_sha256": PARENT_SCRIPT_HASH, "lock_sha256": LOCK_HASH,
                "corpus_sha256": n14.CORPUS_HASH_CACHE[str(corpus)], "initial_core_hash": initial_hash,
                "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"), "matching_gates": matches,
                "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
                "source_train_count": len(train_idx), "source_val_count": len(val_idx), "inner_holdout_count": len(inner_idx),
                "loss": LOCK["candidate_loss"], "parameter_count": LOCK["parameters"], "checkpoint_retained": False,
                "started_at": time.time()}
    shared.write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    best_value, best_epoch, stale, best_state = math.inf, -1, 0, None
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                loss = battery_mean_loss(shared.final_queries(raw_q, batch["anchor_soh"]), target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), opt["gradient_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        _, metrics, _ = shared.evaluate(model, val_loader, device)
        current = metrics["dataset_macro_mape_percent"]
        if not np.isfinite(current):
            raise RuntimeError("nonfinite selection risk")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics})
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 10 == 0 or epoch == 1:
            print(json.dumps({"stage": "N15", "task": name, "seed": seed, "epoch": epoch, "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= opt["patience"]:
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    selected_hash = shared.tensor_state_hash(model)
    val_rows, val_metric, _ = shared.evaluate(model, val_loader, device)
    risk_rows, risk = shared.source_profile(val_rows)
    inner_loader = DataLoader(n14.CoordinateDataset(data, inner_idx, stats, BASE_CELL), batch_size=32, shuffle=False, num_workers=0)
    inner_rows, inner_metric, _ = shared.evaluate(model, inner_loader, device)
    row = {"cell": CELL, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
           "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"],
           "baseline_inner_holdout_mape_percent": base["summary_row"]["inner_holdout_mape_percent"],
           "gain_pp": base["summary_row"]["inner_holdout_mape_percent"] - inner_metric["dataset_macro_mape_percent"],
           "best_epoch": best_epoch, "epochs_ran": len(history), "initial_core_hash": initial_hash, "wall_time_seconds": time.time() - started}
    shared.write_csv(run / "training_history.csv", history)
    shared.write_csv(run / "source_validation_per_battery.csv", val_rows)
    shared.write_csv(run / "inner_holdout_per_battery.csv", inner_rows)
    shared.write_csv(run / "source_domain_risk.csv", risk_rows)
    shared.write_json(run / "source_validation_metrics.json", val_metric)
    shared.write_json(run / "inner_holdout_metrics.json", inner_metric)
    shared.write_json(run / "source_risk_profile.json", risk)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "selected_model_sha256": selected_hash,
                     "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time()})
    shared.write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N15_FIT_COMPLETE", **row}), flush=True)
    return row


def aggregate(rows: list[dict[str, Any]]) -> None:
    shared.write_csv(OUT / "summary_per_task_seed.csv", rows)
    task_gains = {n14.task_name(task): float(np.mean([r["gain_pp"] for r in rows if r["task"] == n14.task_name(task)])) for task in LOCK["development_tasks"]}
    seed_gains = {str(seed): float(np.mean([r["gain_pp"] for r in rows if r["seed"] == seed])) for seed in LOCK["seeds"]}
    gain = float(np.mean([r["gain_pp"] for r in rows]))
    passed = len(rows) == 12 and gain >= 0.03 and sum(v > 0 for v in task_gains.values()) >= 3 and all(v > 0 for v in seed_gains.values()) and sum(r["gain_pp"] > 0 for r in rows) >= 9 and min(task_gains.values()) >= -0.15
    decision = {"status": "PROMOTE_BATTERY_RISK_SCREEN" if passed else "STOP_BATTERY_RISK_NO_STABLE_GAIN",
                "mean_gain_pp": gain, "positive_pairs": sum(r["gain_pp"] > 0 for r in rows),
                "positive_task_means": sum(v > 0 for v in task_gains.values()), "positive_seed_means": sum(v > 0 for v in seed_gains.values()),
                "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains,
                "baseline_mean_inner_mape_percent": float(np.mean([r["baseline_inner_holdout_mape_percent"] for r in rows])),
                "candidate_mean_inner_mape_percent": float(np.mean([r["inner_holdout_mape_percent"] for r in rows])),
                "novel_final_architecture_established": False}
    shared.write_json(OUT / "DECISION.json", decision)
    shared.write_json(OUT / "COMPLETION.json", {"status": "COMPLETE", "expected_new_fits": 12, "completed_new_fits": len(rows),
                                                "baseline_fits_reused": 12, "protocol": LOCK["protocol"], "outer_target_accessed": False,
                                                "checkpoint_retained": False, "decision": decision["status"]})
    print(json.dumps(decision), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        cache = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n15_smoke_", dir=cache) as temp:
            out = Path(temp).resolve()
            if not out.is_relative_to(cache):
                raise RuntimeError("temporary output escaped cache")
            fit(LOCK["development_tasks"][0], LOCK["seeds"][0], device, out, epochs=2)
            print(json.dumps({"smoke": "PASS", "outputs_deleted_on_exit": True, "outer_target_accessed": False}), flush=True)
    else:
        # Require all reused controls before any formal fitting.
        for task in LOCK["development_tasks"]:
            for seed in LOCK["seeds"]:
                baseline_manifest(task, seed)
        rows = [fit(task, seed, device, OUT) for task in LOCK["development_tasks"] for seed in LOCK["seeds"]]
        aggregate(rows)


if __name__ == "__main__":
    main()
