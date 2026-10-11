"""N29: fixed variance-audit anchor-scale screen on nested unseen domains.

The candidate keeps H0's exact network and parameter count.  It changes only
the state-relative coordinate used by the direct head from
S_t-S_K (lambda=1) to S_t-lambda*S_K with a pre-registered lambda=1.15.
Encoded SOH uses S=0.8+0.2*y, so the encoded residual target is
y_t-lambda*y_K-(lambda-1)*4 and the final encoded prediction is
delta+lambda*y_K+(lambda-1)*4.  Lambda was fixed from the earlier T0R
source-train-only audit before this screen and is never selected on the inner
holdout.
"""
from __future__ import annotations

import argparse
import csv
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n1_candidate_screen as n1
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n14_source_holdout_coordinates as n14

LOCK_PATH = ROOT / "configs" / "N29_VARIANCE_OPTIMAL_ANCHOR_SCREEN_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
SCRIPT_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT = ROOT / "results" / "n29_variance_optimal_anchor_screen"
TASKS = tuple(LOCK["development_tasks"])
SEED = int(LOCK["screen_seed"])
LAMBDA = float(LOCK["lambda"])
OFFSET = 4.0


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


class LambdaModel(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.base = n7.build_base(device)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward_delta(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        return self.base(curves, physical, cycle_mask).trajectory_queries


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def final_queries(delta: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return delta + LAMBDA * anchor.to(delta.dtype).unsqueeze(-1) + (LAMBDA - 1.0) * OFFSET


def evaluate(model: LambdaModel, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval(); rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = n1a.interpolate_queries(final_queries(delta, batch["anchor_soh"]), model.query_positions.float(), n6.HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    if not rows:
        raise RuntimeError("empty evaluation")
    domains = sorted({str(r["dataset"]) for r in rows})
    means = [float(np.mean([float(r["mape_percent"]) for r in rows if str(r["dataset"]) == domain])) for domain in domains]
    metric = {"battery_count": len(rows), "dataset_count": len(domains), "dataset_macro_mape_percent": float(np.mean(means)), "battery_macro_mape_percent": float(np.mean([float(r["mape_percent"]) for r in rows])), "mae": float(np.mean([float(r["mae"]) for r in rows])), "rmse": float(np.mean([float(r["rmse"]) for r in rows])), "tau50_mape_percent": float(np.nanmean([float(r["tau50_mape_percent"]) for r in rows])), "tau100_mape_percent": float(np.nanmean([float(r["tau100_mape_percent"]) for r in rows])), "tau200_mape_percent": float(np.nanmean([float(r["tau200_mape_percent"]) for r in rows]))}
    return rows, metric


def fit(task: dict[str, str], device: torch.device, out_root: Path, epochs: int | None = None) -> dict[str, Any]:
    name = task_name(task); run = out_root / "I1_LAMBDA_115" / name / f"seed{SEED}"; manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_HASH and old.get("runner_sha256") == SCRIPT_HASH:
            print(json.dumps({"reused": True, "task": name, "seed": SEED}), flush=True); return old["summary_row"]
        raise RuntimeError(f"stale artifact: {run}")
    n14.shared.set_seed(SEED)
    data, train_idx, val_idx, inner_idx, corpus_path = n14.load_task(task)
    key = (task["outer_fold"], task["inner_holdout"]); stats = n14.STATS_CACHE[key] if key in n14.STATS_CACHE else n1.fit_stats(data, train_idx); n14.STATS_CACHE[key] = stats
    train_ds = n14.CoordinateDataset(data, train_idx, stats, "I0_ABSOLUTE_PREFIX"); val_ds = n14.CoordinateDataset(data, val_idx, stats, "I0_ABSOLUTE_PREFIX"); inner_ds = n14.CoordinateDataset(data, inner_idx, stats, "I0_ABSOLUTE_PREFIX")
    opt_cfg = LOCK["optimizer"]
    train_loader = DataLoader(train_ds, batch_size=int(opt_cfg["batch_size"]), shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=int(opt_cfg["batch_size"]), shuffle=False, num_workers=0)
    model = LambdaModel(device); initial_hash = n14.shared.tensor_state_hash(model); parameter_count = int(sum(p.numel() for p in model.parameters()))
    if parameter_count != int(LOCK["parameter_count"]): raise RuntimeError("parameter mismatch")
    baseline_path = n14.OUT / "I0_ABSOLUTE_PREFIX" / name / f"seed{SEED}" / "run_manifest.json"
    if not baseline_path.is_file() or json.loads(baseline_path.read_text(encoding="utf-8")).get("status") != "COMPLETE": raise RuntimeError(f"missing H0 reuse artifact: {baseline_path}")
    run.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": "I1_LAMBDA_115", "task": task, "seed": SEED, "lambda": LAMBDA, "lock_sha256": LOCK_HASH, "runner_sha256": SCRIPT_HASH, "parent_n14_lock_sha256": n14.LOCK_HASH, "parent_n14_runner_sha256": n14.SCRIPT_HASH, "baseline_manifest": str(baseline_path.relative_to(ROOT)).replace("\\", "/"), "corpus_sha256": sha256_file(corpus_path), "initial_model_state_hash": initial_hash, "parameter_count": parameter_count, "source_train_count": len(train_idx), "source_val_count": len(val_idx), "inner_holdout_count": len(inner_idx), "outer_test_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False, "target_domain_labels_used": False, "checkpoint_artifact_retained": False, "dense_prediction_arrays_retained": False, "started_at": time.time(), "hyperparameters": opt_cfg}
    write_json(manifest_path, manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["learning_rate"]), weight_decay=float(opt_cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    run_epochs = int(epochs if epochs is not None else opt_cfg["epochs"]); patience = min(int(opt_cfg["patience"]), run_epochs); best = math.inf; best_epoch = -1; stale = 0; best_state = None; history = []; started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train(); losses = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"]); target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                anchor = batch["anchor_soh"].to(delta.dtype).unsqueeze(-1); target_residual = target_q - LAMBDA * anchor - (LAMBDA - 1.0) * OFFSET; loss = masked_mse(delta, target_residual, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["gradient_clip_norm"])); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        _, val_metric = evaluate(model, val_loader, device); current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metric})
        if current < best: best, best_epoch, stale, best_state = current, epoch, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: stale += 1
        if epoch == 1 or epoch % 5 == 0: print(json.dumps({"stage": "N29", "task": name, "seed": SEED, "epoch": epoch, "source_val_mape": current, "best_epoch": best_epoch}), flush=True)
        if stale >= patience: break
    if best_state is None: raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True); selected_hash = n14.shared.tensor_state_hash(model); val_rows, val_metric = evaluate(model, val_loader, device)
    inner_loader = DataLoader(inner_ds, batch_size=int(opt_cfg["batch_size"]), shuffle=False, num_workers=0); inner_rows, inner_metric = evaluate(model, inner_loader, device)
    row = {"cell": "I1_LAMBDA_115", "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": SEED, "lambda": LAMBDA, "source_val_mape_percent": float(val_metric["dataset_macro_mape_percent"]), "inner_holdout_mape_percent": float(inner_metric["dataset_macro_mape_percent"]), "inner_holdout_battery_count": int(inner_metric["battery_count"]), "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": parameter_count, "initial_model_state_hash": initial_hash, "selected_model_state_hash": selected_hash, "wall_time_seconds": time.time() - started}
    write_csv(run / "training_history.csv", history); write_csv(run / "source_validation_per_battery.csv", val_rows); write_csv(run / "inner_holdout_per_battery.csv", inner_rows); write_json(run / "source_validation_metrics.json", val_metric); write_json(run / "inner_holdout_metrics.json", inner_metric)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_source_validation_mape_percent": best, "selected_model_state_hash": selected_hash, "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time(), "wall_time_seconds": time.time() - started}); write_json(manifest_path, manifest); print(json.dumps({"stage": "N29_FIT_COMPLETE", **row}, ensure_ascii=False), flush=True); return row


def aggregate(out_root: Path) -> dict[str, Any]:
    rows = []
    for task in TASKS:
        p = out_root / "I1_LAMBDA_115" / task_name(task) / f"seed{SEED}" / "run_manifest.json"
        if p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("status") == "COMPLETE": rows.append(json.loads(p.read_text(encoding="utf-8"))["summary_row"])
    write_csv(out_root / "summary_per_task.csv", rows)
    gains = []; baseline_rows = []
    for task in TASKS:
        base_path = n14.OUT / "I0_ABSOLUTE_PREFIX" / task_name(task) / f"seed{SEED}" / "run_manifest.json"; base = json.loads(base_path.read_text(encoding="utf-8"))["summary_row"]; baseline_rows.append(base)
        cand = next((r for r in rows if r["task"] == task_name(task)), None)
        if cand is not None: gains.append(float(base["inner_holdout_mape_percent"]) - float(cand["inner_holdout_mape_percent"]))
    mean_gain = float(np.mean(gains)) if gains else None; positive_tasks = int(sum(g > 0 for g in gains)); gate = LOCK["screen_gate"]; passed = bool(gains and mean_gain >= float(gate["mean_gain_pp_min"]) and positive_tasks >= int(gate["positive_tasks_min"]))
    decision = {"status": "RUN_N29_MULTI_SEED_CONFIRMATION" if passed else "STOP_N29_LAMBDA_SCREEN", "mean_inner_gain_pp": mean_gain, "positive_tasks": positive_tasks, "task_gains_pp": {task_name(t): gains[i] for i, t in enumerate(TASKS) if i < len(gains)}, "lambda": LAMBDA, "screen_pass": passed, "outer_test_accessed": False, "final_architecture_established": False}
    write_json(out_root / "DECISION.json", decision); completion = {"status": "COMPLETE" if len(rows) == len(TASKS) else "PARTIAL", "expected_fits": len(TASKS), "completed_fits": len(rows), "protocol": LOCK["protocol"], "outer_test_accessed": False, "decision": decision["status"]}; write_json(out_root / "COMPLETION.json", completion); return completion


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true"); parser.add_argument("--epochs", type=int, default=None); args = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_float32_matmul_precision("high")
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="n29_smoke_", dir=(ROOT / "cache").resolve()) as temp:
            fit(TASKS[0], device, Path(temp).resolve(), epochs=2); print(json.dumps({"smoke": "PASS", "temporary_outputs_deleted_on_exit": True, "outer_test_accessed": False}), flush=True)
        return 0
    for task in TASKS:
        fit(task, device, OUT, epochs=args.epochs); write_json(OUT / "PROGRESS.json", {"completed_fits": len(list(OUT.rglob("inner_holdout_metrics.json"))), "last_task": task_name(task), "seed": SEED})
    print(json.dumps(aggregate(OUT), ensure_ascii=False)); return 0


if __name__ == "__main__": raise SystemExit(main())
