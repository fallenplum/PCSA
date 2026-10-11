"""N28: fixed-cutoff MAST1D consistency on source-internal unseen domains.

The only changed ingredient versus the exact D0 direct anchored baseline is a
pre-registered cross-anchor consistency term.  Both cells use the same
four-cutoff expansion, grouped batch order, H0 initialization, optimizer and
source-validation selection.  Outer-test batteries and inner-holdout labels
are removed before training; the inner holdout is evaluated once after model
selection.  Checkpoints and dense arrays are never retained.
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_mast1_multi_anchor_transition as mast1
import run_n14_source_holdout_coordinates as n14
import run_n6_factorized_decoder as n6
import run_n1a_input_attribution as n1a

LOCK_PATH = ROOT / "configs" / "N28_MAST1D_CONSISTENCY_UNSEEN_SCREEN_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
SCRIPT_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT = ROOT / "results" / "n28_mast1d_consistency_unseen_screen"
TASKS = tuple(LOCK["development_tasks"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
CELLS = tuple(LOCK["cells"])
CUToffs = tuple(int(x) for x in LOCK["cutoffs"])
PAIRS = tuple(tuple(int(x) for x in pair) for pair in LOCK["consistency_pairs"])
WEIGHT = float(LOCK["consistency_weight"])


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
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def consistency_loss(delta: torch.Tensor, anchor: torch.Tensor, mask_q: torch.Tensor) -> torch.Tensor:
    """Compute six path-consistency residuals within each grouped battery batch."""
    groups = delta.shape[0] // len(CUToffs)
    if groups == 0:
        return delta.new_zeros(())
    delta = delta[: groups * len(CUToffs)].reshape(groups, len(CUToffs), -1)
    anchor = anchor[: groups * len(CUToffs)].reshape(groups, len(CUToffs))
    mask_q = mask_q[: groups * len(CUToffs)].reshape(groups, len(CUToffs), -1)
    index = {cutoff: i for i, cutoff in enumerate(CUToffs)}
    terms = []
    for ka, kb in PAIRS:
        ia, ib = index[ka], index[kb]
        transition = anchor[:, ib] - anchor[:, ia]
        residual = delta[:, ia] - transition.unsqueeze(-1) - delta[:, ib]
        pair_mask = mask_q[:, ia] & mask_q[:, ib]
        terms.append(masked_mse(residual, torch.zeros_like(residual), pair_mask))
    return torch.stack(terms).mean() if terms else delta.new_zeros(())


def load_stats(task: dict[str, str], data: dict[str, np.ndarray], train_idx: np.ndarray) -> dict[str, np.ndarray]:
    key = (task["outer_fold"], task["inner_holdout"])
    if key not in n14.STATS_CACHE:
        n14.STATS_CACHE[key] = n14.n1.fit_stats(data, train_idx)
    return n14.STATS_CACHE[key]


def metric_with_rows(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate using the exact MAST1 fixed query grid and cutoff macro metric."""
    model.eval()
    rows: list[dict[str, Any]] = []
    qpos = model.query_positions.float()
    with torch.no_grad():
        for raw in loader:
            batch = mast1.batch_to_device(raw, device)
            delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"], batch["cutoff"])
            pred_q = delta + batch["anchor_soh"].to(delta.dtype).unsqueeze(-1)
            full = n1a.interpolate_queries(pred_q.float(), qpos, mast1.HORIZON)
            metric_rows = mast1.n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"])
            for item, cutoff in zip(metric_rows, batch["cutoff"].cpu().tolist()):
                item["cutoff"] = int(cutoff)
            rows.extend(metric_rows)
    if not rows:
        raise RuntimeError("empty evaluation")
    cutoff_means: dict[int, float] = {}
    for cutoff in CUToffs:
        domains = sorted({str(r["dataset"]) for r in rows if int(r["cutoff"]) == cutoff})
        if not domains:
            continue
        cutoff_means[cutoff] = float(np.mean([np.mean([float(r["mape_percent"]) for r in rows if int(r["cutoff"]) == cutoff and str(r["dataset"]) == domain]) for domain in domains]))
    metric = {
        "battery_count": len(rows),
        "cutoff_count": len(cutoff_means),
        "dataset_macro_mape_percent": float(np.mean(list(cutoff_means.values()))),
        "cutoff_macro_mape_percent": float(np.mean(list(cutoff_means.values()))),
        "battery_macro_mape_percent": float(np.mean([float(r["mape_percent"]) for r in rows])),
        "mae": float(np.mean([float(r["mae"]) for r in rows])),
        "rmse": float(np.mean([float(r["rmse"]) for r in rows])),
        "tau50_mape_percent": float(np.nanmean([float(r["tau50_mape_percent"]) for r in rows])),
        "tau100_mape_percent": float(np.nanmean([float(r["tau100_mape_percent"]) for r in rows])),
        "tau200_mape_percent": float(np.nanmean([float(r["tau200_mape_percent"]) for r in rows])),
        "cutoff_metrics": {str(k): v for k, v in sorted(cutoff_means.items())},
    }
    return rows, metric


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    values = np.asarray([np.mean(v) for _, v in sorted(grouped.items())], dtype=np.float64)
    return {"domain_count": int(len(values)), "domain_risk_std_percent": float(values.std()), "domain_risk_max_percent": float(values.max()), "domain_risk_min_percent": float(values.min())}


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out_root: Path, epochs: int | None = None) -> dict[str, Any]:
    name = task_name(task)
    run = out_root / cell / name / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_HASH and old.get("runner_sha256") == SCRIPT_HASH:
            print(json.dumps({"reused": True, "cell": cell, "task": name, "seed": seed}), flush=True)
            return old["summary_row"]
        raise RuntimeError(f"stale artifact at {run}")
    mast1.set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus_path = n14.load_task(task)
    stats = load_stats(task, data, train_idx)
    train_ds = mast1.MultiAnchorDataset(data, train_idx, stats)
    val_ds = mast1.MultiAnchorDataset(data, val_idx, stats)
    inner_ds = mast1.MultiAnchorDataset(data, inner_idx, stats)
    train_loader = DataLoader(train_ds, batch_sampler=mast1.GroupBatchSampler(len(train_idx), int(LOCK["optimizer"]["batch_groups"]), seed), num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=mast1.GroupBatchSampler(len(val_idx), int(LOCK["optimizer"]["batch_groups"]), seed + 10000), num_workers=0)
    model_cell = "D0_direct_anchored" if cell == "I0_D0_DIRECT" else "D3_direct_anchored_consistency"
    model = mast1.build_model(model_cell, device)
    initial_hash = mast1.tensor_state_hash(model)
    parameters = int(sum(p.numel() for p in model.parameters()))
    if parameters != int(LOCK["parameter_count_all_cells"]):
        raise RuntimeError(f"parameter mismatch: {parameters}")
    run.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed,
        "lock_sha256": LOCK_HASH, "runner_sha256": SCRIPT_HASH,
        "parent_mast1_runner_sha256": sha256_file(ROOT / "scripts" / "run_mast1_multi_anchor_transition.py"),
        "parent_n14_lock_sha256": n14.LOCK_HASH, "parent_n14_runner_sha256": n14.SCRIPT_HASH,
        "corpus_sha256": sha256_file(corpus_path), "initial_model_state_hash": initial_hash,
        "parameter_count": parameters, "train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "inner_holdout_count": int(len(inner_idx)),
        "outer_test_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
        "target_domain_labels_used": False, "future_labels_used_in_consistency_loss": False,
        "checkpoint_artifact_retained": False, "dense_prediction_arrays_retained": False, "started_at": time.time(),
        "hyperparameters": LOCK["optimizer"], "consistency_weight": WEIGHT if cell == "I1_D3_CONSISTENCY" else 0.0,
    }
    write_json(manifest_path, manifest)
    opt_cfg = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["learning_rate"]), weight_decay=float(opt_cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    run_epochs = int(epochs if epochs is not None else opt_cfg["epochs"])
    patience = min(int(opt_cfg["patience"]), run_epochs)
    best_value, best_epoch, stale, best_state = math.inf, -1, 0, None
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train(); train_loss = []; train_mse = []; train_cons = []
        for raw in train_loader:
            batch = mast1.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"], batch["cutoff"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                pred_q = delta + batch["anchor_soh"].to(delta.dtype).unsqueeze(-1)
                mse = masked_mse(pred_q, target_q, mask_q)
                trans = consistency_loss(delta, batch["anchor_soh"], mask_q) if cell == "I1_D3_CONSISTENCY" else delta.new_zeros(())
                loss = mse + WEIGHT * trans
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["gradient_clip_norm"]))
            scaler.step(optimizer); scaler.update()
            train_loss.append(float(loss.detach().cpu())); train_mse.append(float(mse.detach().cpu())); train_cons.append(float(trans.detach().cpu()))
        _, val_metric = metric_with_rows(model, val_loader, device)
        current = float(val_metric["dataset_macro_mape_percent"])
        if not np.isfinite(current):
            raise RuntimeError(f"nonfinite source validation metric at {name}/{cell}/{seed}")
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_loss)), "train_mse": float(np.mean(train_mse)), "train_consistency": float(np.mean(train_cons)), **val_metric})
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps({"stage": "N28", "cell": cell, "task": name, "seed": seed, "epoch": epoch, "source_val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True)
    selected_hash = mast1.tensor_state_hash(model)
    val_rows, val_metric = metric_with_rows(model, val_loader, device)
    inner_loader = DataLoader(inner_ds, batch_sampler=mast1.GroupBatchSampler(len(inner_idx), int(opt_cfg["batch_groups"]), seed + 20000), num_workers=0)
    inner_rows, inner_metric = metric_with_rows(model, inner_loader, device)
    row = {"cell": cell, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
           "source_val_mape_percent": float(val_metric["dataset_macro_mape_percent"]), "inner_holdout_mape_percent": float(inner_metric["dataset_macro_mape_percent"]),
           "inner_holdout_battery_count": int(inner_metric["battery_count"]), "best_epoch": best_epoch, "epochs_ran": len(history),
           "parameter_count": parameters, "initial_model_state_hash": initial_hash, "selected_model_state_hash": selected_hash, "wall_time_seconds": time.time() - started}
    write_csv(run / "training_history.csv", history); write_csv(run / "source_validation_per_battery.csv", val_rows); write_csv(run / "inner_holdout_per_battery.csv", inner_rows)
    write_json(run / "source_validation_metrics.json", val_metric); write_json(run / "inner_holdout_metrics.json", inner_metric); write_json(run / "source_risk_profile.json", risk_profile(val_rows)); write_json(run / "inner_risk_profile.json", risk_profile(inner_rows))
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_source_validation_mape_percent": best_value, "selected_model_state_hash": selected_hash, "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(manifest_path, manifest)
    print(json.dumps({"stage": "N28_FIT_COMPLETE", **row}, ensure_ascii=False), flush=True)
    return row


def aggregate(out_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for cell in CELLS:
        for task in TASKS:
            for seed in SEEDS:
                path = out_root / cell / task_name(task) / f"seed{seed}" / "run_manifest.json"
                if path.is_file():
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    if manifest.get("status") == "COMPLETE":
                        rows.append(manifest["summary_row"])
    write_csv(out_root / "summary_per_task_seed.csv", rows)
    by = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}
    complete = len(rows) == len(CELLS) * len(TASKS) * len(SEEDS)
    if not complete:
        completion = {"status": "PARTIAL", "expected_fits": len(CELLS) * len(TASKS) * len(SEEDS), "completed_fits": len(rows), "protocol": LOCK["protocol"], "outer_test_accessed": False}
        write_json(out_root / "COMPLETION.json", completion); return completion
    baseline = "I0_D0_DIRECT"; candidate = "I1_D3_CONSISTENCY"
    gains = [float(by[(baseline, task_name(t), s)]["inner_holdout_mape_percent"]) - float(by[(candidate, task_name(t), s)]["inner_holdout_mape_percent"]) for t in TASKS for s in SEEDS]
    task_gains = {task_name(t): float(np.mean([by[(baseline, task_name(t), s)]["inner_holdout_mape_percent"] - by[(candidate, task_name(t), s)]["inner_holdout_mape_percent"] for s in SEEDS])) for t in TASKS}
    seed_gains = {str(s): float(np.mean([by[(baseline, task_name(t), s)]["inner_holdout_mape_percent"] - by[(candidate, task_name(t), s)]["inner_holdout_mape_percent"] for t in TASKS])) for s in SEEDS}
    gate = LOCK["promotion_gate"]
    screen_pass = bool(np.mean(gains) >= float(gate["mechanism_screen_mean_gain_pp_min"]) and sum(g > 0 for g in gains) >= int(gate["positive_pairs_min"]) and sum(g > 0 for g in task_gains.values()) >= int(gate["positive_task_means_min"]) and sum(g > 0 for g in seed_gains.values()) >= int(gate["positive_seed_means_min"]))
    summary = []
    for cell in CELLS:
        rr = [r for r in rows if r["cell"] == cell]
        summary.append({"cell": cell, "mean_inner_holdout_mape_percent": float(np.mean([r["inner_holdout_mape_percent"] for r in rr])), "std_inner_holdout_mape_percent": float(np.std([r["inner_holdout_mape_percent"] for r in rr])), "mean_source_val_mape_percent": float(np.mean([r["source_val_mape_percent"] for r in rr])), "parameter_count": rr[0]["parameter_count"]})
    write_csv(out_root / "summary_by_cell.csv", summary)
    decision = {"status": "PROMOTE_MAST1D_TO_OUTER_CONFIRMATION" if screen_pass else "STOP_MAST1D_CONSISTENCY_NO_STABLE_UNSEEN_GAIN", "mean_inner_gain_pp": float(np.mean(gains)), "positive_pairs": int(sum(g > 0 for g in gains)), "positive_task_means": int(sum(g > 0 for g in task_gains.values())), "positive_seed_means": int(sum(g > 0 for g in seed_gains.values())), "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains, "mechanism_screen_pass": screen_pass, "strong_confirmation_not_claimed": True, "novel_final_architecture_established": False}
    write_json(out_root / "DECISION.json", decision)
    completion = {"status": "COMPLETE", "expected_fits": len(CELLS) * len(TASKS) * len(SEEDS), "completed_fits": len(rows), "protocol": LOCK["protocol"], "outer_target_accessed": False, "checkpoints_retained": False, "decision": decision["status"]}
    write_json(out_root / "COMPLETION.json", completion)
    return completion


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if args.smoke:
        cache_root = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n28_smoke_", dir=cache_root) as temp:
            temp_out = Path(temp).resolve()
            rows = [fit(TASKS[0], SEEDS[0], cell, device, temp_out, epochs=2) for cell in CELLS]
            if len(set(row["initial_model_state_hash"] for row in rows)) != 1:
                raise RuntimeError("smoke initial hashes differ")
            print(json.dumps({"smoke": "PASS", "matching_initial_hashes": True, "temporary_outputs_deleted_on_exit": True, "outer_test_accessed": False}, ensure_ascii=False), flush=True)
        return 0
    for cell in CELLS:
        for task in TASKS:
            for seed in SEEDS:
                fit(task, seed, cell, device, OUT, epochs=args.epochs)
                write_json(OUT / "PROGRESS.json", {"completed_fits": len(list(OUT.rglob("inner_holdout_metrics.json"))), "last_cell": cell, "last_task": task_name(task), "last_seed": seed})
    print(json.dumps(aggregate(OUT), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
