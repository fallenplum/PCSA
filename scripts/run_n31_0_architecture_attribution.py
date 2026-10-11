"""N31.0 source-internal architecture attribution screen.

This runner never materializes the outer target domain.  It reuses N14's
source/inner split construction and N30's SADT coordinate, stores only small
metrics/manifests, and keeps selected weights in memory for one-shot evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
from src.models.n31_state_memory_dynamics import N31StateMemoryDynamicsModel


LOCK_PATH = ROOT / "configs" / "N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n31_0_architecture_attribution"
SMOKE_OUT = ROOT / "results" / "n31_0_architecture_attribution_smoke"
CELLS = tuple(LOCK["cells"])
TASKS = tuple(LOCK["tasks"])
SEEDS = tuple(int(v) for v in LOCK["seeds"])
SCREEN_SEED = int(LOCK["screen_seed"])
HORIZON = int(LOCK["horizon"])
QUERY_COUNT = int(LOCK["query_count"])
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


def tensor_hash(module: nn.Module, prefixes: tuple[str, ...] | None = None) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if prefixes and not name.startswith(prefixes):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def shared_core_hash(base: nn.Module) -> str:
    """Hash only components shared by every N31 cell.

    M1/M1C intentionally remove the unused Transformer history blocks.  The
    comparison therefore excludes that replacement scope while retaining the
    raw cycle encoder, position, normalization and direct head.
    """
    return tensor_hash(base, ("position", "cycle_encoder", "history_norm", "direct_head"))


def active_forward_parameter_count(model: N31StateMemoryDynamicsModel) -> int:
    """Count parameters on paths used by the selected cell at inference."""
    names = dict(model.named_parameters())
    if model.cell == "C0_SADT" or model.cell.startswith("D"):
        prefixes = ("base.position", "base.cycle_encoder", "base.history_blocks", "base.history_norm", "base.direct_head")
        count = sum(p.numel() for name, p in names.items() if name.startswith(prefixes))
        if model.cell.startswith("D"):
            count += sum(p.numel() for name, p in names.items() if name.startswith("dynamics."))
        return int(count)
    if model.cell in {"M1_XLSTM", "M1C_GRU"}:
        prefixes = ("base.position", "base.cycle_encoder", "base.history_norm", "base.direct_head", "history_memory.")
        return int(sum(p.numel() for name, p in names.items() if name.startswith(prefixes)))
    prefixes = ("base.position", "base.cycle_encoder", "base.history_blocks", "base.history_norm", "base.direct_head", "history_memory.", "memory_norm.", "memory_projection.", "alpha")
    return int(sum(p.numel() for name, p in names.items() if name.startswith(prefixes)))


def trainable_parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class N31Dataset(n1a.AttributionDataset):
    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        if not bool(row["cycle_mask"][99]):
            raise RuntimeError("latest SOH anchor is not observable")
        row["anchor_soh"] = row["soh_prefix"][99].clone()
        row["source_index"] = torch.tensor(int(self.indices[item]), dtype=torch.long)
        return row


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def query_targets(target: torch.Tensor, target_mask: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return target[:, indices], target_mask[:, indices]


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("empty metric rows")
    domains = sorted({str(row["dataset"]) for row in rows})
    domain_means = [float(np.mean([float(row["mape_percent"]) for row in rows if str(row["dataset"]) == d])) for d in domains]
    return {
        "battery_count": len(rows),
        "dataset_count": len(domains),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
        "battery_macro_mape_percent": float(np.mean([float(row["mape_percent"]) for row in rows])),
        "mae": float(np.mean([float(row["mae"]) for row in rows])),
        "rmse": float(np.mean([float(row["rmse"]) for row in rows])),
        "tau50_mape_percent": float(np.nanmean([float(row["tau50_mape_percent"]) for row in rows])),
        "tau100_mape_percent": float(np.nanmean([float(row["tau100_mape_percent"]) for row in rows])),
        "tau200_mape_percent": float(np.nanmean([float(row["tau200_mape_percent"]) for row in rows])),
        "tau400_mape_percent": float(np.nanmean([float(row.get("tau400_mape_percent", np.nan)) for row in rows])),
        "tau400_valid_battery_count": int(sum(np.isfinite(float(row.get("tau400_mape_percent", np.nan))) for row in rows)),
    }


def source_risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": d, "battery_count": len(v), "risk_mape_percent": float(np.mean(v))} for d, v in sorted(grouped.items())]
    values = np.asarray([row["risk_mape_percent"] for row in risk_rows], dtype=float)
    return risk_rows, {
        "source_domain_risk_std_percent": float(np.std(values)),
        "source_domain_risk_max_percent": float(np.max(values)),
        "source_domain_risk_min_percent": float(np.min(values)),
        "worst_domain": risk_rows[int(np.argmax(values))]["domain"],
    }


def evaluate(model: N31StateMemoryDynamicsModel, loader: DataLoader, device: torch.device, access_label: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    ode_nfe: list[int] = []
    correction_abs: list[float] = []
    finite = True
    with torch.no_grad():
        for raw in loader:
            batch = batch_to_device(raw, device)
            queries, diagnostics = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            if not torch.isfinite(queries).all():
                finite = False
            full = n1a.interpolate_queries(queries.float(), model.base.query_positions.float(), HORIZON)
            batch_rows = n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"])
            # Preserve the repository metric contract and add one pre-registered
            # long-horizon checkpoint without storing dense predictions.
            full_np = full.cpu().numpy(); target_np = batch["target"].cpu().numpy(); mask_np = batch["target_mask"].cpu().numpy().astype(bool)
            batch_id_to_index = {str(battery_id): index for index, battery_id in enumerate(batch["battery_id"])}
            for row in batch_rows:
                row_idx = batch_id_to_index[str(row["battery_id"])]
                pos = 100 + 400
                real_target = target_np[row_idx, pos] * 0.2 + 0.8 if pos < target_np.shape[1] else np.nan
                valid = bool(pos < target_np.shape[1] and mask_np[row_idx, pos] and real_target > 0.01)
                row["tau400_mape_percent"] = float(abs((full_np[row_idx, pos] - target_np[row_idx, pos]) * 0.2) / max(float(real_target), 0.01) * 100.0) if valid else float("nan")
            rows.extend(batch_rows)
            if diagnostics.get("ode_nfe"):
                ode_nfe.append(int(diagnostics["ode_nfe"]))
            if diagnostics.get("correction_abs_mean") is not None:
                correction_abs.append(float(diagnostics["correction_abs_mean"]))
    if not finite:
        raise RuntimeError(f"nonfinite predictions in {access_label}")
    metric = metric_summary(rows)
    diagnostics = {
        "access_label": access_label,
        "finite_predictions": finite,
        "ode_nfe_mean": float(np.mean(ode_nfe)) if ode_nfe else 0.0,
        "correction_abs_mean_encoded": float(np.mean(correction_abs)) if correction_abs else 0.0,
    }
    return rows, metric, diagnostics


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def split_audit(task: dict[str, str], data: dict[str, np.ndarray], train: np.ndarray, val: np.ndarray, inner: np.ndarray) -> dict[str, Any]:
    split = data["split"].astype(str)
    domains = data["canonical_dataset_id"].astype(str)
    if np.any(split == "test") or np.any(domains == task["outer_fold"]):
        raise RuntimeError("outer target survived N31 source pruning")
    ids = {"train": set(str(x) for x in data["file_name"][train]), "val": set(str(x) for x in data["file_name"][val]), "inner": set(str(x) for x in data["file_name"][inner])}
    if ids["train"] & ids["val"] or ids["train"] & ids["inner"] or ids["val"] & ids["inner"]:
        raise RuntimeError("N31 split battery ID overlap")
    return {"outer_target_accessed": False, "test_rows_after_pruning": int(np.sum(split == "test")), "outer_domain_rows_after_pruning": int(np.sum(domains == task["outer_fold"])), "train_id_sha256": hashlib.sha256("\n".join(sorted(ids["train"])).encode()).hexdigest(), "val_id_sha256": hashlib.sha256("\n".join(sorted(ids["val"])).encode()).hexdigest(), "inner_id_sha256": hashlib.sha256("\n".join(sorted(ids["inner"])).encode()).hexdigest(), "counts": {k: len(v) for k, v in ids.items()}}


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out_root: Path, epochs: int | None, smoke: bool = False) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, inner_idx, corpus_path = n14.load_task(task)
    audit = split_audit(task, data, train_idx, val_idx, inner_idx)
    stats = n1.fit_stats(data, train_idx)
    train_ds = N31Dataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = N31Dataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(LOCK["optimizer"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    base = n7.build_base(device)
    # M1/M1C are true history replacements.  Remove the original Transformer
    # blocks before wrapping so they are neither optimized nor counted as an
    # inactive parameter reserve.
    if cell in {"M1_XLSTM", "M1C_GRU"}:
        base.history_blocks = nn.ModuleList([])
    model = N31StateMemoryDynamicsModel(cell, base).to(device)
    shared_hash = shared_core_hash(model.base)
    parameters = int(sum(p.numel() for p in model.parameters()))
    trainable_parameters = trainable_parameter_count(model)
    active_parameters = active_forward_parameter_count(model)
    run_root = out_root / cell / task_name(task) / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest_path = run_root / "run_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_SHA and old.get("runner_sha256") == SCRIPT_SHA:
            return old["summary_row"]
        if old.get("status") == "BLOCKED_ENV" and cell in {"M1_XLSTM", "M2_TXLSTM"}:
            return old["summary_row"]
        if old.get("status") in {"COMPLETE", "BLOCKED_ENV"}:
            raise RuntimeError(f"stale N31 result at {run_root}")
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "task": task, "seed": seed, "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA, "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(), "split_audit": audit, "shared_core_initial_hash": shared_hash, "parameter_count_total": parameters, "parameter_count_trainable": trainable_parameters, "parameter_count_active_forward": active_parameters, "history_replacement": cell in {"M1_XLSTM", "M1C_GRU"}, "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_selection": False, "checkpoint_artifact_retained": False, "started_at": time.time()}
    write_json(manifest_path, manifest)
    opt = LOCK["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt["learning_rate"]), weight_decay=float(opt["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    max_epochs = int(epochs if epochs is not None else opt["epochs"])
    patience = min(int(opt["patience"]), max_epochs)
    best_value, best_epoch, stale = math.inf, -1, 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    dynamics_grad_norms: list[float] = []
    started = time.time()
    peak_mem = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_indices: list[int] = []
        losses: list[float] = []
        for raw in train_loader:
            batch = batch_to_device(raw, device)
            epoch_indices.extend(int(x) for x in batch["source_index"].cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda" and not cell == "D1_NODE"):
                queries, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target_q, mask_q = query_targets(batch["target"], batch["target_mask"], query_indices)
                loss = n6.masked_loss(queries, target_q, mask_q)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite training loss in {cell}/{task_name(task)}/seed{seed}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if cell.startswith("D"):
                grad_sq = 0.0
                for name, parameter in model.named_parameters():
                    if name.startswith("dynamics.") and parameter.grad is not None:
                        grad_sq += float(parameter.grad.detach().float().square().sum().cpu())
                dynamics_grad_norms.append(float(math.sqrt(grad_sq)))
            nn.utils.clip_grad_norm_(model.parameters(), float(opt["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(epoch_indices, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(epoch_indices)})
        _, val_metric, val_diag = evaluate(model, val_loader, device, "source_validation")
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **val_metric, **{f"diag_{k}": v for k, v in val_diag.items() if isinstance(v, (int, float, bool))}})
        if device.type == "cuda":
            peak_mem = max(peak_mem, int(torch.cuda.max_memory_allocated(device)))
        print(json.dumps({"stage": "N31_S1", "cell": cell, "task": task_name(task), "seed": seed, "epoch": epoch, "source_val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_value:
            best_value, best_epoch, stale = current, epoch, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("N31 has no selected state")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, val_diag = evaluate(model, val_loader, device, "source_validation_selected")
    risk_rows, risk = source_risk(val_rows)
    inner_rows: list[dict[str, Any]] = []
    inner_metric: dict[str, Any] = {}
    if not smoke:
        inner_ds = N31Dataset(data, inner_idx, stats, "N1A-V4_SOH_RAW")
        inner_loader = DataLoader(inner_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        inner_rows, inner_metric, inner_diag = evaluate(model, inner_loader, device, "inner_holdout_one_shot")
    selected_hash = tensor_hash(model)
    row = {"cell": cell, "task": task_name(task), "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed, "status": "COMPLETE", "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric.get("dataset_macro_mape_percent"), "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count_total": parameters, "parameter_count_trainable": trainable_parameters, "parameter_count_active_forward": active_parameters, "shared_core_initial_hash": shared_hash, "selected_model_state_sha256": selected_hash, "wall_time_seconds": time.time() - started, "peak_gpu_memory_bytes": peak_mem, "outer_target_accessed": False, "ode_nfe": val_diag.get("ode_nfe_mean", 0.0), "dynamics_grad_norm_max": float(max(dynamics_grad_norms)) if dynamics_grad_norms else 0.0, "dynamics_grad_nonzero_steps": int(sum(value > 1e-12 for value in dynamics_grad_norms))}
    write_csv(run_root / "training_history.csv", history)
    write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
    write_csv(run_root / "source_validation_per_battery.csv", val_rows)
    write_csv(run_root / "source_domain_risk.csv", risk_rows)
    write_json(run_root / "source_validation_metrics.json", val_metric)
    write_json(run_root / "source_risk_profile.json", risk)
    if not smoke:
        write_csv(run_root / "inner_holdout_per_battery.csv", inner_rows)
        write_json(run_root / "inner_holdout_metrics.json", inner_metric)
    manifest.update({"status": "COMPLETE", "summary_row": row, "best_epoch": best_epoch, "epochs_ran": len(history), "selected_model_state_sha256": selected_hash, "inner_holdout_evaluated_after_selection": not smoke, "inner_holdout_used_for_training": False, "inner_holdout_used_for_selection": False, "peak_gpu_memory_bytes": peak_mem, "finished_at": time.time()})
    write_json(manifest_path, manifest)
    return row


def compare(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    a = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == left}
    b = {(r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == right}
    pairs = [{"task": t, "seed": s, "gain_pp": a[(t, s)] - b[(t, s)]} for t, s in sorted(set(a) & set(b))]
    task_gains = {t: float(np.mean([p["gain_pp"] for p in pairs if p["task"] == t])) for t in sorted({p["task"] for p in pairs})}
    seed_gains = {str(s): float(np.mean([p["gain_pp"] for p in pairs if p["seed"] == s])) for s in sorted({p["seed"] for p in pairs})}
    return {"left": left, "right": right, "pair_count": len(pairs), "mean_gain_pp": float(np.mean([p["gain_pp"] for p in pairs])) if pairs else None, "positive_pairs": int(sum(p["gain_pp"] > 0 for p in pairs)), "task_mean_gain_pp": task_gains, "positive_tasks": int(sum(v > 0 for v in task_gains.values())), "seed_mean_gain_pp": seed_gains, "positive_seeds": int(sum(v > 0 for v in seed_gains.values())), "worst_task_gain_pp": float(min(task_gains.values())) if task_gains else None, "pairs": pairs}


def gate(c: dict[str, Any]) -> bool:
    return bool(c["mean_gain_pp"] is not None and c["mean_gain_pp"] >= float(LOCK["promotion_gate_screen"]["mean_gain_pp_min"]) and c["positive_tasks"] >= int(LOCK["promotion_gate_screen"]["positive_tasks_min"]) and c["worst_task_gain_pp"] >= float(LOCK["promotion_gate_screen"]["worst_task_gain_pp_min"]))


def aggregate_screen(rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    write_csv(out / "summary_per_task_seed.csv", rows)
    comparisons: list[dict[str, Any]] = []
    for cell in CELLS[1:]:
        controls = {"M1_XLSTM": ["C0_SADT", "M1C_GRU"], "M2_TXLSTM": ["C0_SADT", "M2C_TCONV"], "D1_NODE": ["C0_SADT", "D2_MLP", "D3_SMOOTH"]}.get(cell, ["C0_SADT"])
        for control in controls:
            item = compare(rows, control, cell); item["screening_pass"] = gate(item); comparisons.append(item)
    write_csv(out / "paired_comparisons.csv", [p for c in comparisons for p in c["pairs"]] if comparisons else [])
    summary = []
    for cell in CELLS:
        values = [float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == cell and r["inner_holdout_mape_percent"] is not None]
        summary.append({"cell": cell, "fits": len(values), "inner_holdout_macro_mape_percent": float(np.mean(values)) if values else None, "parameter_count_total": next((r["parameter_count_total"] for r in rows if r["cell"] == cell), None)})
    write_csv(out / "screening_summary.csv", summary)
    passes = {cell: all(c["screening_pass"] for c in comparisons if c["right"] == cell) for cell in ("M1_XLSTM", "M2_TXLSTM", "D1_NODE")}
    if not comparisons or not all(len(c["pairs"]) == 4 for c in comparisons):
        status = "INCONCLUSIVE"
    elif not any(passes.values()):
        status = "NO_GO"
    elif passes["M1_XLSTM"] and not passes["D1_NODE"]:
        status = "MEMORY_ONLY_PROMISING"
    elif passes["D1_NODE"] and not passes["M1_XLSTM"]:
        status = "DYNAMICS_ONLY_PROMISING"
    else:
        status = "BOTH_INDEPENDENTLY_PROMISING"
    decision = {"status": status, "screening_pass_by_hypothesis": passes, "comparisons": [{k: v for k, v in c.items() if k != "pairs"} for c in comparisons], "outer_target_accessed": False, "s2_allowed": bool(any(passes.values()))}
    write_json(out / "N31_0_DECISION.json", decision)
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["screen", "confirm", "all"], default="screen")
    parser.add_argument("--cells", nargs="*", choices=CELLS, default=list(CELLS))
    parser.add_argument("--tasks", nargs="*", default=[task_name(t) for t in TASKS])
    parser.add_argument("--seeds", nargs="*", type=int, choices=SEEDS, default=[SCREEN_SEED])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    out = SMOKE_OUT if args.smoke else OUT
    if args.smoke and out.exists():
        import shutil; shutil.rmtree(out)
    selected_tasks = [t for t in TASKS if task_name(t) in set(args.tasks)]
    selected_cells = list(args.cells)
    selected_seeds = list(args.seeds)
    if args.smoke:
        # Exercise every implementation path once; smoke artifacts are removed
        # immediately after the in-memory result is printed.
        selected_tasks, selected_cells, selected_seeds = [TASKS[0]], list(CELLS), [SCREEN_SEED]
    rows: list[dict[str, Any]] = []
    for cell in selected_cells:
        for task in selected_tasks:
            for seed in selected_seeds:
                try:
                    rows.append(fit(task, seed, cell, device, out, 2 if args.smoke else args.epochs, smoke=args.smoke))
                except ImportError as exc:
                    if cell in {"M1_XLSTM", "M2_TXLSTM"}:
                        root = out / cell / task_name(task) / f"seed{seed}"; root.mkdir(parents=True, exist_ok=True)
                        row = {"cell": cell, "task": task_name(task), "seed": seed, "status": "BLOCKED_ENV", "error": repr(exc), "outer_target_accessed": False, "inner_holdout_mape_percent": None}
                        write_json(root / "run_manifest.json", {"status": "BLOCKED_ENV", "summary_row": row, "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA, "outer_target_accessed": False})
                        rows.append(row)
                    else:
                        raise
    if args.smoke:
        print(json.dumps({"status": "SMOKE_PASS", "rows": rows}, ensure_ascii=False), flush=True)
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        return 0
    write_json(out / "ENVIRONMENT.json", {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device), "lock_sha256": LOCK_SHA, "runner_sha256": SCRIPT_SHA})
    write_json(out / "INPUT_SPLIT_AUDIT.json", {"status": "PASS", "tasks": list(TASKS), "outer_target_accessed": False})
    decision = aggregate_screen(rows, out) if args.stage in {"screen", "all"} else json.loads((out / "N31_0_DECISION.json").read_text())
    if args.stage in {"confirm", "all"} and not args.smoke:
        allowed = [c for c, passed in decision.get("screening_pass_by_hypothesis", {}).items() if passed]
        confirm_cells = set(["C0_SADT"])
        for candidate in allowed:
            confirm_cells.update({"M1_XLSTM", "M1C_GRU"} if candidate == "M1_XLSTM" else {"M2_TXLSTM", "M2C_TCONV"} if candidate == "M2_TXLSTM" else {"D1_NODE", "D2_MLP", "D3_SMOOTH"})
        confirm_rows: list[dict[str, Any]] = []
        for cell in sorted(confirm_cells):
            for task in TASKS:
                for seed in (42, 3407):
                    confirm_rows.append(fit(task, seed, cell, device, out, args.epochs, smoke=False))
        all_rows = rows + confirm_rows
        write_csv(out / "confirmation_summary.csv", confirm_rows)
        write_csv(out / "per_task_seed.csv", all_rows)
        decision["confirmation_completed_fits"] = len(confirm_rows)
        decision["confirmation_allowed_hypotheses"] = allowed
        decision["s2_status"] = "COMPLETED_SCREEN_SELECTED" if allowed else "NOT_ALLOWED"
        write_json(out / "N31_0_DECISION.json", decision)
    write_json(out / "COMPLETION.json", {"status": "PARTIAL_SCREEN" if args.stage == "screen" else "COMPLETE", "screen_fits": len(rows), "expected_screen_fits": len(selected_cells) * len(selected_tasks) * len(selected_seeds), "outer_target_accessed": False, "checkpoint_artifacts_retained": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

