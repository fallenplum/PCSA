"""T2R baseline-preserving correction-branch repair.

The B0 path is invoked through the unmodified N1-C0 model. R1/R2 add only
alpha * delta to its trajectory residual. ``alpha`` starts at exactly zero,
and both correction cells use the same branch; R1 feeds E_s(0), R2 feeds the
same-battery encoded SOH_K. No checkpoint is retained.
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
import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7

FOLDS = tuple(t1.FOLDS)
SEED = 2024
CELLS = ("R0_current_A1", "R1_history_horizon_residual_field", "R2_state_conditioned_residual_field")
OUT = ROOT / "results/t2r_baseline_preserving_correction"
LOCK = ROOT / "configs/T2R_BASELINE_PRESERVING_CORRECTION_LOCK.json"
PRIOR = ROOT / "results/t1_target_coordinate_matched/A1_true_anchor"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CorrectionField(nn.Module):
    """Shared R1/R2 branch; only the state input differs."""

    def __init__(self, base_model: nn.Module, use_state: bool, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.use_state = use_state
        self.width = 64
        d_model = int(base_model.time_embedding[0].out_features)
        self.history_embedding = nn.Sequential(nn.Linear(d_model, self.width), nn.GELU(), nn.Linear(self.width, self.width))
        self.horizon_embedding = nn.Sequential(nn.Linear(2, self.width), nn.GELU(), nn.Linear(self.width, self.width))
        self.state_embedding = nn.Sequential(nn.Linear(1, self.width), nn.GELU(), nn.Linear(self.width, self.width))
        self.film = nn.Sequential(nn.Linear(2 * self.width, self.width), nn.GELU(), nn.Linear(self.width, 2 * self.width))
        self.delta_head = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        positions = base_model.query_positions.detach().float()
        scaled = positions / float(max(int(base_model.horizon) - 1, 1))
        self.register_buffer("time_features", torch.stack([scaled, scaled.square()], dim=-1), persistent=True)

    def forward(self, history: torch.Tensor, anchor: torch.Tensor, cycle_mask: torch.Tensor | None) -> torch.Tensor:
        if cycle_mask is None:
            pooled = history.mean(dim=1)
        else:
            weights = cycle_mask.to(history.dtype).unsqueeze(-1)
            pooled = (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        e_p = self.history_embedding(pooled)
        e_h = self.horizon_embedding(self.time_features).unsqueeze(0).expand(history.shape[0], -1, -1)
        state_input = anchor if self.use_state else torch.zeros_like(anchor)
        e_s = self.state_embedding(state_input.to(e_h.dtype).reshape(history.shape[0], 1)).unsqueeze(1)
        gamma, beta = self.film(torch.cat([e_h, e_s.expand(-1, e_h.shape[1], -1)], dim=-1)).chunk(2, dim=-1)
        z = torch.tanh(gamma) * e_p.unsqueeze(1) + beta
        return self.delta_head(z).squeeze(-1)


class T2RModel(nn.Module):
    def __init__(self, mode: str, device: torch.device) -> None:
        super().__init__()
        if mode not in CELLS[1:]:
            raise ValueError(mode)
        self.mode = mode
        self.base = n7.build_base(device)
        self.correction = CorrectionField(self.base, mode == "R2_state_conditioned_residual_field", int(n6.DIRECT_CONFIG["hidden_dim"]), float(n6.DIRECT_CONFIG["dropout"]))
        self.alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.query_positions = self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_output = self.base(curves, physical, cycle_mask)
        delta = self.correction(base_output.history, anchor, cycle_mask)
        return base_output.trajectory_queries + self.alpha * delta, delta


def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(pred.dtype)
    return ((pred - target).square() * weight).sum() / weight.sum().clamp_min(1.0)


def evaluate(model: T2RModel, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval(); rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            corrected, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            queries = (corrected + batch["anchor_soh"].to(corrected.dtype).unsqueeze(-1)).float()
            full = n1a.interpolate_queries(queries, model.query_positions.float(), n6.HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    if not rows:
        raise RuntimeError("validation produced no rows")
    by_dataset = [float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == name])) for name in sorted({r["dataset"] for r in rows})]
    metric = {"battery_count": len(rows), "dataset_count": len(by_dataset), "dataset_macro_mape_percent": float(np.mean(by_dataset)), "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])), "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows])), "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])), "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])), "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows]))}
    return rows, metric


def source_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": d, "battery_count": len(v), "risk_mape_percent": float(np.mean(v))} for d, v in sorted(by_domain.items())]
    risks = np.asarray([r["risk_mape_percent"] for r in risk_rows], dtype=float); order = np.argsort(risks)[::-1]; q = max(1, int(math.ceil(len(risks) / 4.0)))
    return risk_rows, {"source_validation_domain_count": len(risks), "dataset_macro_mape_percent": float(np.mean(risks)), "source_domain_risk_std_percent": float(np.std(risks)), "source_domain_risk_max_percent": float(np.max(risks)), "source_domain_risk_min_percent": float(np.min(risks)), "worst_quartile_mean_mape_percent": float(np.mean(risks[order[:q]])), "worst_domain": risk_rows[int(order[0])]["domain"]}


def train_cell(fold: str, mode: str, device: torch.device) -> dict[str, Any]:
    # Reset twice so the reference B0 base and the R model have identical base initialization.
    set_seed(SEED); reference_base = n7.build_base(device).eval(); reference_hash = tensor_state_hash(reference_base)
    set_seed(SEED); model = T2RModel(mode, device).to(device); model_base_hash = tensor_state_hash(model.base); model.eval()
    data, train_idx, val_idx, split_path = t1.load_fold(fold); stats = n1.fit_stats(data, train_idx)
    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy()); val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED)); val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    with torch.no_grad():
        first = n1a.batch_to_device(next(iter(val_loader)), device); ref_out = reference_base(first["curves"], first["physical"], first["cycle_mask"]).trajectory_queries; r_out, initial_delta = model(first["curves"], first["physical"], first["cycle_mask"], first["anchor_soh"]); initial_output_diff = float(torch.max(torch.abs(r_out - ref_out)).item()); initial_alpha = float(model.alpha.detach().cpu()); initial_delta_norm = float(initial_delta.abs().mean().cpu())
    del reference_base
    if reference_hash != model_base_hash or initial_alpha != 0.0 or initial_output_diff != 0.0: raise RuntimeError(f"baseline-preserving initialization failed for {mode}/{fold}")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY); scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_root = OUT / mode / fold / "seed2024"; run_root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "RUNNING", "protocol": "T2R_BASELINE_PRESERVING_STATE_CONDITIONED_RESIDUAL_FIELD", "cell": mode, "fold": fold, "seed": SEED, "backbone": "N1-C0 GlobalConv + 4-layer Transformer", "input_variant": t1.INPUT_VARIANT, "immutable_main_path": "base_model.forward -> D0(masked_mean(history)) -> encoded SOH_K + r0", "correction_branch": "R1/R2 shared E_p/E_h/E_s/FiLM/delta_head; R1 feeds E_s(0), R2 feeds E_s(same-battery encoded SOH_K)", "state_input": "E_s(0)" if mode == "R1_history_horizon_residual_field" else "E_s(same-battery encoded SOH_K)", "alpha_initial": initial_alpha, "initial_output_max_abs_diff_vs_reference_base": initial_output_diff, "initial_delta_abs_mean": initial_delta_norm, "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "split_sha256": t1.sha256_file(split_path), "lock_sha256": sha256_file(LOCK), "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": n6.EPOCHS, "patience": n6.PATIENCE, "gradient_clip_norm": n6.GRAD_CLIP}, "base_initial_model_state_hash": model_base_hash, "initial_model_state_hash": tensor_state_hash(model), "base_parameter_count": int(sum(p.numel() for p in model.base.parameters())), "total_parameter_count": int(sum(p.numel() for p in model.parameters())), "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False, "started_at": time.time()}; write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf; best_epoch = -1; stale = 0; best_state: dict[str, torch.Tensor] | None = None; history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []; started = time.time()
    for epoch in range(1, n6.EPOCHS + 1):
        model.train(); train_loss = 0.0; batches = 0; order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist()); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                corrected, delta = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"]); target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices); pred_q = corrected + batch["anchor_soh"].to(corrected.dtype).unsqueeze(-1); loss = masked_loss(pred_q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP); scaler.step(optimizer); scaler.update(); train_loss += float(loss.detach().cpu()); batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)}); _, val_metric = evaluate(model, val_loader, device); current = float(val_metric["dataset_macro_mape_percent"]); history.append({"cell": mode, "fold": fold, "seed": SEED, "epoch": epoch, "train_loss": train_loss / max(batches, 1), "alpha": float(model.alpha.detach().cpu()), **val_metric}); print(json.dumps({"stage": "T2R", "cell": mode, "fold": fold, "epoch": epoch, "val_mape": current, "alpha": float(model.alpha.detach().cpu()), "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric: best_metric = current; best_epoch = epoch; stale = 0; best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= n6.PATIENCE: break
    if best_state is None: raise RuntimeError(f"no selected state for {mode}/{fold}")
    model.load_state_dict(best_state, strict=True); val_rows, val_metric = evaluate(model, val_loader, device); risk_rows, risk = source_profile(val_rows); write_csv(run_root / "training_history.csv", history); write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": SEED}); write_csv(run_root / "validation_per_battery.csv", val_rows); write_csv(run_root / "source_domain_risk.csv", risk_rows); write_json(run_root / "validation_metrics.json", val_metric); write_json(run_root / "risk_profile.json", risk); manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "alpha_selected": float(model.alpha.detach().cpu()), "selected_model_state_hash": tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started}); write_json(run_root / "run_manifest.json", manifest)
    return {"cell": mode, "fold": fold, "seed": SEED, "status": "COMPLETE", **val_metric, **risk, "best_epoch": best_epoch, "epochs_ran": len(history), "alpha_selected": float(model.alpha.detach().cpu()), "base_initial_model_state_hash": model_base_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def reuse_r0() -> list[dict[str, Any]]:
    rows = []
    for fold in FOLDS:
        run = PRIOR / fold / "seed2024"; manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8")); rows.append({"cell": "R0_current_A1", "fold": fold, "seed": SEED, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "alpha_selected": 0.0, "base_initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def rows_from_outputs() -> list[dict[str, Any]]:
    rows = reuse_r0()
    for mode in CELLS[1:]:
        for fold in FOLDS:
            run = OUT / mode / fold / "seed2024"; manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8")); rows.append({"cell": mode, "fold": fold, "seed": SEED, "status": manifest["status"], **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "alpha_selected": manifest["alpha_selected"], "base_initial_model_state_hash": manifest["base_initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_fold.csv", rows); summaries = []
    for cell in CELLS:
        vals = [r for r in rows if r["cell"] == cell]; summaries.append({"cell": cell, "fold_count": len(vals), "mean_dataset_macro_mape_percent": float(np.mean([r["dataset_macro_mape_percent"] for r in vals])), "mean_source_domain_risk_std_percent": float(np.mean([r["source_domain_risk_std_percent"] for r in vals])), "mean_source_domain_risk_max_percent": float(np.mean([r["source_domain_risk_max_percent"] for r in vals])), "mean_alpha_selected": float(np.mean([r["alpha_selected"] for r in vals])), "outer_test_accessed": any(r["outer_test_accessed"] for r in vals)})
    write_csv(OUT / "summary_by_cell.csv", summaries); r0, r1, r2 = (next(x for x in summaries if x["cell"] == c) for c in CELLS); decision = {"r0_mean_mape": r0["mean_dataset_macro_mape_percent"], "r1_mean_mape": r1["mean_dataset_macro_mape_percent"], "r2_mean_mape": r2["mean_dataset_macro_mape_percent"], "r1_gain_pp_vs_r0": r0["mean_dataset_macro_mape_percent"] - r1["mean_dataset_macro_mape_percent"], "r2_gain_pp_vs_r0": r0["mean_dataset_macro_mape_percent"] - r2["mean_dataset_macro_mape_percent"], "r2_gain_pp_vs_r1": r1["mean_dataset_macro_mape_percent"] - r2["mean_dataset_macro_mape_percent"], "r1_beats_r0": r1["mean_dataset_macro_mape_percent"] < r0["mean_dataset_macro_mape_percent"], "r2_beats_r0": r2["mean_dataset_macro_mape_percent"] < r0["mean_dataset_macro_mape_percent"], "r2_beats_r1": r2["mean_dataset_macro_mape_percent"] < r1["mean_dataset_macro_mape_percent"], "status": "R2_STATE_CONDITIONING_SUPPORTED" if r2["mean_dataset_macro_mape_percent"] < r0["mean_dataset_macro_mape_percent"] and r2["mean_dataset_macro_mape_percent"] < r1["mean_dataset_macro_mape_percent"] else ("R1_CORRECTION_ONLY_SUPPORTED" if r1["mean_dataset_macro_mape_percent"] < r0["mean_dataset_macro_mape_percent"] else "NO_CORRECTION_GAIN")}; write_json(OUT / "T2R_DECISION.json", decision); completion = {"status": "COMPLETE" if len(rows) == 12 and all(r["status"] in {"COMPLETE", "REUSED_COMPLETE"} for r in rows) else "INCOMPLETE", "protocol": "T2R_BASELINE_PRESERVING_STATE_CONDITIONED_RESIDUAL_FIELD", "folds": list(FOLDS), "seed": SEED, "cells": list(CELLS), "row_count": len(rows), "new_fit_count": 8, "reused_fit_count": 4, "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "decision": decision["status"]}; write_json(OUT / "T2R_COMPLETION.json", completion); return completion


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--aggregate-only", action="store_true"); args = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.aggregate_only: print(json.dumps(aggregate(rows_from_outputs()), ensure_ascii=False, indent=2)); return 0
    rows = reuse_r0()
    for mode in CELLS[1:]:
        for fold in FOLDS: rows.append(train_cell(fold, mode, device))
    print(json.dumps(aggregate(rows), ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
