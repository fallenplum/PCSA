"""N32 local-cycle attribution experiment.

Stages are intentionally ordered: ``p0`` performs only source-train input
audits, ``p1`` performs the locked single-seed screen, and ``p2`` is allowed
only when the saved P1 decision opens a pre-registered candidate.  No dense
predictions or checkpoints are written to the repository.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n14_source_holdout_coordinates as n14
import run_n13_outer_lodo as shared
from src.models.n32_local_cycle import N32LocalCycleModel


LOCK_PATH = ROOT / "configs" / "N32_LOCAL_CYCLE_ATTRIBUTION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n32_local_cycle"
P0_OUT = OUT / "P0"
TASKS = tuple(LOCK["tasks"])
CELLS = tuple(LOCK["cells"])
SEEDS = tuple(int(v) for v in LOCK["seeds"])
P1_SEED = int(LOCK["p1_seed"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
QUERY_COUNT = int(LOCK["query_count"])
QUERY_INDICES = np.asarray(n6.QUERY_INDICES, dtype=np.int64)
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOCK_SHA = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("status\nEMPTY\n", encoding="utf-8-sig")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tensor_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def core_hash(base: nn.Module) -> str:
    digest = hashlib.sha256()
    prefixes = ("cycle_encoder", "position", "history_blocks", "history_norm", "direct_head", "query_positions")
    for name, value in sorted(base.state_dict().items()):
        if name.startswith(prefixes):
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


class N32Dataset(n1a.AttributionDataset):
    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        if not bool(row["cycle_mask"][99]):
            raise RuntimeError("N32 requires an observable SOH100 anchor")
        row["anchor_soh"] = row["soh_prefix"][99].clone()
        row["source_index"] = torch.tensor(int(self.indices[item]), dtype=torch.long)
        return row


def metric_rows_with_horizons(prediction: np.ndarray, target: np.ndarray, target_mask: np.ndarray, battery_ids: list[str], datasets: list[str]) -> list[dict[str, Any]]:
    real_target = target * 0.2 + 0.8
    error = (prediction - target) * 0.2
    valid = target_mask.astype(bool) & (real_target > 0.01)
    rows: list[dict[str, Any]] = []
    windows = ((100, 150), (100, 200), (100, 300), (100, 500), (500, 5000))
    for i, battery in enumerate(battery_ids):
        mask = valid[i]
        if not mask.any():
            continue
        relative = np.abs(error[i, mask]) / np.clip(real_target[i, mask], 0.01, None)
        row: dict[str, Any] = {
            "dataset": datasets[i], "battery_id": battery, "context_cycles": CONTEXT,
            "valid_points": int(mask.sum()), "mape_percent": float(relative.mean() * 100.0),
            "mae": float(np.abs(error[i, mask]).mean()), "rmse": float(np.sqrt(np.square(error[i, mask]).mean())),
            "bias_encoded": float((prediction[i, mask] - target[i, mask]).mean()),
        }
        for tau in (50, 100, 200, 400):
            position = CONTEXT + tau
            ok = position < target.shape[1] and bool(valid[i, position])
            row[f"tau{tau}_mape_percent"] = float(abs(error[i, position]) / max(float(real_target[i, position]), 0.01) * 100.0) if ok else float("nan")
            row[f"tau{tau}_valid"] = int(ok)
        for start, end in windows:
            left, right = max(start, 0), min(end, target.shape[1])
            wmask = valid[i, left:right]
            key = f"window_{start}_{end}"
            row[f"{key}_valid_points"] = int(wmask.sum())
            if wmask.any():
                vals = np.abs(error[i, left:right][wmask]) / np.clip(real_target[i, left:right][wmask], 0.01, None)
                row[f"{key}_mape_percent"] = float(vals.mean() * 100.0)
            else:
                row[f"{key}_mape_percent"] = float("nan")
        rows.append(row)
    return rows


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("empty metric rows")
    domains = sorted({str(row["dataset"]) for row in rows})
    domain_means = [float(np.mean([float(row["mape_percent"]) for row in rows if str(row["dataset"]) == d])) for d in domains]
    out: dict[str, Any] = {
        "battery_count": len(rows), "dataset_count": len(domains),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
        "battery_macro_mape_percent": float(np.mean([float(r["mape_percent"]) for r in rows])),
        "mae": float(np.mean([float(r["mae"]) for r in rows])),
        "rmse": float(np.mean([float(r["rmse"]) for r in rows])),
        "signed_bias_encoded": float(np.mean([float(r["bias_encoded"]) for r in rows])),
    }
    for tau in (50, 100, 200, 400):
        values = [float(r[f"tau{tau}_mape_percent"]) for r in rows if np.isfinite(float(r[f"tau{tau}_mape_percent"]))]
        out[f"tau{tau}_mape_percent"] = float(np.mean(values)) if values else float("nan")
        out[f"tau{tau}_valid_battery_count"] = len(values)
    for start, end in ((100, 150), (100, 200), (100, 300), (100, 500), (500, 5000)):
        key = f"window_{start}_{end}"
        values = [float(r[f"{key}_mape_percent"]) for r in rows if np.isfinite(float(r[f"{key}_mape_percent"]))]
        out[f"{key}_mape_percent"] = float(np.mean(values)) if values else float("nan")
        out[f"{key}_valid_battery_count"] = len(values)
        out[f"{key}_valid_points"] = int(sum(int(r[f"{key}_valid_points"]) for r in rows))
    return out


def source_risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": d, "battery_count": len(v), "risk_mape_percent": float(np.mean(v))} for d, v in sorted(grouped.items())]
    values = np.asarray([r["risk_mape_percent"] for r in risk_rows], dtype=float)
    return risk_rows, {"domain_risk_std_percent": float(np.std(values)), "domain_risk_max_percent": float(np.max(values)), "domain_risk_min_percent": float(np.min(values)), "worst_domain": risk_rows[int(np.argmax(values))]["domain"]}


def evaluate(model: N32LocalCycleModel, loader: DataLoader, device: torch.device, access_label: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    diag_values: list[dict[str, float]] = []
    with torch.no_grad():
        for raw in loader:
            batch = batch_to_device(raw, device)
            queries, diagnostics = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            if not torch.isfinite(queries).all():
                raise RuntimeError(f"nonfinite predictions in {access_label}")
            full = n1a.interpolate_queries(queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(metric_rows_with_horizons(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            diag_values.append({k: float(v) for k, v in diagnostics.items() if isinstance(v, (int, float))})
    metric = metric_summary(rows)
    diagnostics = {"access_label": access_label, "finite_predictions": True}
    if diag_values:
        for key in sorted({k for d in diag_values for k in d}):
            values = [d[key] for d in diag_values if key in d and np.isfinite(d[key])]
            if values:
                diagnostics[key] = float(np.mean(values))
    return rows, metric, diagnostics


def split_audit(task: dict[str, str], data: dict[str, np.ndarray], train: np.ndarray, val: np.ndarray, inner: np.ndarray) -> dict[str, Any]:
    split = data["split"].astype(str); domains = data["canonical_dataset_id"].astype(str)
    if np.any(split == "test") or np.any(domains == task["outer_fold"]):
        raise RuntimeError("outer target survived N32 pruning")
    groups = {k: set(str(v) for v in data["file_name"][idx]) for k, idx in {"train": train, "val": val, "inner": inner}.items()}
    if groups["train"] & groups["val"] or groups["train"] & groups["inner"] or groups["val"] & groups["inner"]:
        raise RuntimeError("N32 battery ID overlap")
    return {"outer_target_accessed": False, "test_rows_after_pruning": int(np.sum(split == "test")), "outer_domain_rows_after_pruning": int(np.sum(domains == task["outer_fold"])), "counts": {k: len(v) for k, v in groups.items()}, "train_id_sha256": hashlib.sha256("\n".join(sorted(groups["train"])).encode()).hexdigest(), "val_id_sha256": hashlib.sha256("\n".join(sorted(groups["val"])).encode()).hexdigest(), "inner_id_sha256": hashlib.sha256("\n".join(sorted(groups["inner"])).encode()).hexdigest()}


def train_fit(task: dict[str, str], seed: int, cell: str, device: torch.device, epochs: int | None = None, stage: str = "P1") -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus_path = n14.load_task(task)
    audit = split_audit(task, data, train_idx, val_idx, inner_idx)
    stats = n1.fit_stats(data, train_idx)
    train_ds = N32Dataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = N32Dataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    batch_size = int(LOCK["optimizer"]["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    base = n7.build_base(device)
    model = N32LocalCycleModel(cell, base).to(device)
    shared_hash = core_hash(model.base)
    params = int(sum(p.numel() for p in model.parameters()))
    active = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    task_dir = OUT / stage / cell / task_name(task) / f"seed{seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = task_dir / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_SHA and old.get("runner_sha256") == SCRIPT_SHA:
            return old["summary_row"]
        if old.get("status") == "COMPLETE":
            raise RuntimeError(f"stale N32 artifact at {task_dir}")
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "stage": stage, "cell": cell, "task": task, "seed": seed, "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA, "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(), "split_audit": audit, "shared_core_initial_hash": shared_hash, "parameter_count_total": params, "active_parameter_count": active, "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_selection": False, "checkpoint_artifact_retained": False, "started_at": time.time()}
    write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt["learning_rate"]), weight_decay=float(opt["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    qidx = torch.as_tensor(QUERY_INDICES, dtype=torch.long, device=device)
    max_epochs = int(epochs if epochs is not None else opt["epochs"]); patience = min(int(opt["patience"]), max_epochs)
    best_value, best_epoch, stale = math.inf, -1, 0; best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []; grad_rows: list[dict[str, Any]] = []
    started = time.time(); peak_mem = 0
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, max_epochs + 1):
        model.train(); epoch_indices: list[int] = []; losses: list[float] = []
        for raw in train_loader:
            batch = batch_to_device(raw, device); epoch_indices.extend(int(v) for v in batch["source_index"].cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                queries, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                loss = n6.masked_loss(queries, target_q, mask_q)
            if not torch.isfinite(loss): raise RuntimeError(f"nonfinite training loss in {cell}/{task_name(task)}/{seed}")
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            branch_norm = 0.0
            if cell != "B0_SADT":
                for name, p in model.named_parameters():
                    if name.endswith("output_projection.weight") and p.grad is not None:
                        branch_norm += float(p.grad.detach().float().norm().cpu())
            grad_rows.append({"epoch": epoch, "local_output_projection_grad_norm": branch_norm})
            nn.utils.clip_grad_norm_(model.parameters(), float(opt["gradient_clip_norm"]))
            scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(epoch_indices, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(epoch_indices)})
        _, val_metric, val_diag = evaluate(model, val_loader, device, "source_validation")
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metric, **{f"diag_{k}": v for k, v in val_diag.items() if isinstance(v, (int, float))}})
        if device.type == "cuda": peak_mem = max(peak_mem, int(torch.cuda.max_memory_allocated(device)))
        print(json.dumps({"stage": "N32_" + stage, "cell": cell, "task": task_name(task), "seed": seed, "epoch": epoch, "source_val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience: break
    if best_state is None: raise RuntimeError("N32 has no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, val_diag = evaluate(model, val_loader, device, "source_validation_selected")
    risk_rows, risk = source_risk(val_rows)
    inner_ds = N32Dataset(data, inner_idx, stats, "N1A-V4_SOH_RAW")
    inner_loader = DataLoader(inner_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    inner_rows, inner_metric, inner_diag = evaluate(model, inner_loader, device, "inner_holdout_one_shot")
    selected_hash = tensor_hash(model)
    row = {"cell": cell, "task": task_name(task), "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed, "status": "COMPLETE", "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"], "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count_total": params, "active_parameter_count": active, "shared_core_initial_hash": shared_hash, "selected_model_state_sha256": selected_hash, "wall_time_seconds": time.time() - started, "peak_gpu_memory_bytes": peak_mem, "branch_grad_nonzero_steps": int(sum(r["local_output_projection_grad_norm"] > 1e-12 for r in grad_rows)), "branch_grad_max": float(max((r["local_output_projection_grad_norm"] for r in grad_rows), default=0.0))}
    write_csv(task_dir / "training_history.csv", history); write_json(task_dir / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
    write_csv(task_dir / "source_validation_per_battery.csv", val_rows); write_csv(task_dir / "inner_holdout_per_battery.csv", inner_rows); write_csv(task_dir / "source_domain_risk.csv", risk_rows); write_csv(task_dir / "branch_gradient_audit.csv", grad_rows)
    write_json(task_dir / "source_validation_metrics.json", val_metric); write_json(task_dir / "inner_holdout_metrics.json", inner_metric); write_json(task_dir / "source_risk_profile.json", risk); write_json(task_dir / "branch_diagnostics.json", {"source_validation": val_diag, "inner_holdout": inner_diag, "selected_state": {"cell": cell}})
    manifest.update({"status": "COMPLETE", "summary_row": row, "best_epoch": best_epoch, "epochs_ran": len(history), "selected_model_state_sha256": selected_hash, "inner_holdout_evaluated_after_selection": True, "finished_at": time.time()})
    write_json(manifest_path, manifest)
    return row


def compare(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    a = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == left}
    b = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == right}
    pairs = [{"task": t, "seed": s, "gain_pp": a[(t, s)] - b[(t, s)]} for t, s in sorted(set(a) & set(b))]
    task_gains = {t: float(np.mean([p["gain_pp"] for p in pairs if p["task"] == t])) for t in sorted({p["task"] for p in pairs})}
    return {"left": left, "right": right, "pair_count": len(pairs), "mean_gain_pp": float(np.mean([p["gain_pp"] for p in pairs])) if pairs else None, "positive_pairs": int(sum(p["gain_pp"] > 0 for p in pairs)), "task_mean_gain_pp": task_gains, "positive_tasks": int(sum(v > 0 for v in task_gains.values())), "worst_task_gain_pp": float(min(task_gains.values())) if task_gains else None, "pairs": pairs}


def aggregate_p1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    p1 = OUT / "P1"; p1.mkdir(parents=True, exist_ok=True)
    write_csv(p1 / "per_task_seed.csv", rows)
    summary: list[dict[str, Any]] = []
    for cell in CELLS:
        vals = [float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == cell]
        summary.append({"cell": cell, "fits": len(vals), "inner_holdout_macro_mape_percent": float(np.mean(vals)) if vals else None, "parameter_count_total": next((r["parameter_count_total"] for r in rows if r["cell"] == cell), None), "active_parameter_count": next((r["active_parameter_count"] for r in rows if r["cell"] == cell), None)})
    write_csv(OUT / "summary_by_cell.csv", summary)
    comparisons = []
    for left, right in (("B0_SADT", "C1_ABS_K1"), ("C1_ABS_K1", "C2_ABS_K5"), ("C1_ABS_K1", "C3_DELTA_K1"), ("C3_DELTA_K1", "C4_DELTA_K5"), ("C2_ABS_K5", "C4_DELTA_K5"), ("B0_SADT", "C2_ABS_K5"), ("B0_SADT", "C4_DELTA_K5")):
        comparisons.append(compare(rows, left, right))
    write_csv(OUT / "paired_effects.csv", [p for c in comparisons for p in c["pairs"]])
    by_cell = {s["cell"]: s["inner_holdout_macro_mape_percent"] for s in summary}
    def find(left: str, right: str) -> dict[str, Any]: return next(c for c in comparisons if c["left"] == left and c["right"] == right)
    c4 = find("B0_SADT", "C4_DELTA_K5"); c4c2 = find("C2_ABS_K5", "C4_DELTA_K5"); c4c3 = find("C3_DELTA_K1", "C4_DELTA_K5")
    c2 = find("B0_SADT", "C2_ABS_K5"); c2c1 = find("C1_ABS_K1", "C2_ABS_K5")
    c4_pass = c4["mean_gain_pp"] is not None and c4["mean_gain_pp"] >= 0.05 and c4["positive_tasks"] >= 3 and c4c2["mean_gain_pp"] >= 0.02 and c4c2["positive_tasks"] >= 3 and c4c3["mean_gain_pp"] >= 0.02 and c4c3["positive_tasks"] >= 3 and min(c4["worst_task_gain_pp"], c4c2["worst_task_gain_pp"], c4c3["worst_task_gain_pp"]) >= -0.15
    c2_pass = c2["mean_gain_pp"] is not None and c2["mean_gain_pp"] >= 0.05 and c2["positive_tasks"] >= 3 and c2c1["mean_gain_pp"] >= 0.02 and c2c1["positive_tasks"] >= 3 and min(c2["worst_task_gain_pp"], c2c1["worst_task_gain_pp"]) >= -0.15
    status = "DELTA_TEMPORAL_P1_PASS" if c4_pass else "ABS_LOCAL_TEMPORAL_P1_PASS" if c2_pass else "N32_STOP_AFTER_P1"
    decision = {"status": status, "p1_seed": P1_SEED, "fits": len(rows), "expected_fits": 20, "comparisons": [{k: v for k, v in c.items() if k != "pairs"} for c in comparisons], "c4_gate_pass": bool(c4_pass), "c2_gate_pass": bool(c2_pass), "outer_target_accessed": False, "p2_allowed": bool(c4_pass or c2_pass)}
    write_json(OUT / "N32_P1_DECISION.json", decision)
    write_csv(OUT / "per_horizon.csv", horizon_rows_from_runs("P1")); write_csv(OUT / "per_source_domain.csv", source_domain_rows_from_runs("P1")); write_csv(OUT / "per_battery.csv", battery_rows_from_runs("P1"))
    return decision


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file(): return []
    with path.open(encoding="utf-8-sig", newline="") as h: return list(csv.DictReader(h))


def horizon_rows_from_runs(stage: str) -> list[dict[str, Any]]:
    rows = []
    for path in (OUT / stage).glob("*/outer_*/*/seed*/inner_holdout_per_battery.csv"):
        cell, task, seed = path.relative_to(OUT / stage).parts[:3]
        for row in _read_csv(path):
            item = {"cell": cell, "task": task, "seed": seed, "dataset": row.get("dataset"), "battery_id": row.get("battery_id")}
            for key in row:
                if key.startswith("tau") or key.startswith("window_"): item[key] = row[key]
            rows.append(item)
    return rows


def source_domain_rows_from_runs(stage: str) -> list[dict[str, Any]]:
    rows = []
    for path in (OUT / stage).glob("*/outer_*/*/seed*/source_domain_risk.csv"):
        cell, task, seed = path.relative_to(OUT / stage).parts[:3]
        for row in _read_csv(path): rows.append({"cell": cell, "task": task, "seed": seed, **row})
    return rows


def battery_rows_from_runs(stage: str) -> list[dict[str, Any]]:
    rows = []
    for path in (OUT / stage).glob("*/outer_*/*/seed*/inner_holdout_per_battery.csv"):
        cell, task, seed = path.relative_to(OUT / stage).parts[:3]
        for row in _read_csv(path): rows.append({"cell": cell, "task": task, "seed": seed, **row})
    return rows


def run_p1(args: argparse.Namespace, device: torch.device) -> int:
    rows: list[dict[str, Any]] = []
    selected_tasks = [t for t in TASKS if task_name(t) in set(args.tasks)]
    selected_cells = [c for c in CELLS if c in set(args.cells)]
    for cell in selected_cells:
        for task in selected_tasks:
            for seed in (P1_SEED,):
                rows.append(train_fit(task, seed, cell, device, args.epochs, "P1"))
    if len(rows) == len(CELLS) * len(TASKS): aggregate_p1(rows)
    write_json(OUT / "P1_COMPLETION.json", {"status": "COMPLETE" if len(rows) == 20 else "PARTIAL", "fits": len(rows), "expected_fits": 20, "outer_target_accessed": False, "checkpoint_artifacts_retained": False})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["p1"], default="p1")
    parser.add_argument("--cells", nargs="*", default=list(CELLS))
    parser.add_argument("--tasks", nargs="*", default=[task_name(t) for t in TASKS])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "ENVIRONMENT.json", {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device), "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA})
    return run_p1(args, device)


if __name__ == "__main__":
    raise SystemExit(main())

