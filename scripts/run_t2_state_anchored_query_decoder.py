"""T2 matched State-Anchored Query Decoder screening.

B0 reuses the completed T1 seed-2024 A1 artifacts. B1 and B2 train only the
new decoder on the same RAW+SOH backbone and source-validation protocol:

* B1: horizon/state FiLM query -> residual head, no token-level history readout;
* B2: the same query -> history cross-attention -> residual head.

No checkpoints are retained and no outer-test rows are indexed.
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
CELLS = ("B0_current_A1", "B1_state_conditioned_query", "B2_state_query_history_cross_attention")
OUT = ROOT / "results/t2_state_anchored_query_decoder"
LOCK = ROOT / "configs/T2_STATE_ANCHORED_QUERY_DECODER_LOCK.json"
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


class StateAnchoredDecoder(nn.Module):
    """Lightweight state/horizon query decoder used by B1 and B2."""

    def __init__(self, base_model: nn.Module, mode: str, hidden_dim: int, dropout: float, n_heads: int) -> None:
        super().__init__()
        if mode not in {"B1_state_conditioned_query", "B2_state_query_history_cross_attention"}:
            raise ValueError(mode)
        self.mode = mode
        d_model = int(base_model.time_embedding[0].out_features)
        self.d_model = d_model
        self.horizon_embedding = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.state_embedding = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.film = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model))
        if mode == "B2_state_query_history_cross_attention":
            self.cross_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.cross_norm = nn.LayerNorm(d_model)
        else:
            self.cross_attention = None
            self.cross_norm = nn.Identity()
        self.residual_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        positions = base_model.query_positions.detach().float()
        scaled = positions / float(max(int(base_model.horizon) - 1, 1))
        self.register_buffer("time_features", torch.stack([scaled, scaled.square()], dim=-1), persistent=True)

    def make_query(self, anchor: torch.Tensor) -> torch.Tensor:
        batch = anchor.shape[0]
        horizon = self.horizon_embedding(self.time_features).unsqueeze(0).expand(batch, -1, -1)
        state = self.state_embedding(anchor.to(horizon.dtype).reshape(batch, 1)).unsqueeze(1)
        pair = torch.cat([horizon, state.expand(-1, horizon.shape[1], -1)], dim=-1)
        gamma, beta = self.film(pair).chunk(2, dim=-1)
        return horizon + state + torch.tanh(gamma) * horizon + beta

    def forward(self, history: torch.Tensor, anchor: torch.Tensor, cycle_mask: torch.Tensor | None) -> torch.Tensor:
        query = self.make_query(anchor)
        if self.mode == "B2_state_query_history_cross_attention":
            padding = None if cycle_mask is None else ~cycle_mask.bool()
            attended, _ = self.cross_attention(query, history, history, key_padding_mask=padding, need_weights=False)
            query = self.cross_norm(query + attended)
        return self.residual_head(query).squeeze(-1)


class T2Model(nn.Module):
    def __init__(self, mode: str, device: torch.device) -> None:
        super().__init__()
        self.mode = mode
        self.base = n7.build_base(device)
        self.decoder = StateAnchoredDecoder(self.base, mode, int(n6.DIRECT_CONFIG["hidden_dim"]), float(n6.DIRECT_CONFIG["dropout"]), int(n6.DIRECT_CONFIG["n_heads"]))
        self.query_positions = self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        output = self.base(curves, physical, cycle_mask)
        return self.decoder(output.history, anchor, cycle_mask)


def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(pred.dtype)
    return ((pred - target).square() * weight).sum() / weight.sum().clamp_min(1.0)


def evaluate_t2(model: T2Model, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            residual = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            queries = (residual + batch["anchor_soh"].to(residual.dtype).unsqueeze(-1)).float()
            full = n1a.interpolate_queries(queries, model.query_positions.float(), n6.HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    if not rows:
        raise RuntimeError("validation produced no rows")
    by_dataset = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name])) for name in sorted({row["dataset"] for row in rows})]
    metric = {
        "battery_count": len(rows), "dataset_count": len(by_dataset),
        "dataset_macro_mape_percent": float(np.mean(by_dataset)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])), "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
    }
    return rows, metric


def source_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": d, "battery_count": len(v), "risk_mape_percent": float(np.mean(v))} for d, v in sorted(by_domain.items())]
    risks = np.asarray([r["risk_mape_percent"] for r in risk_rows], dtype=float)
    order = np.argsort(risks)[::-1]
    q = max(1, int(math.ceil(len(risks) / 4.0)))
    return risk_rows, {"source_validation_domain_count": len(risks), "dataset_macro_mape_percent": float(np.mean(risks)), "source_domain_risk_std_percent": float(np.std(risks)), "source_domain_risk_max_percent": float(np.max(risks)), "source_domain_risk_min_percent": float(np.min(risks)), "worst_quartile_mean_mape_percent": float(np.mean(risks[order[:q]])), "worst_domain": risk_rows[int(order[0])]["domain"]}


def train_cell(fold: str, mode: str, device: torch.device) -> dict[str, Any]:
    set_seed(SEED)
    data, train_idx, val_idx, split_path = t1.load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = T2Model(mode, device).to(device)
    base_hash = tensor_state_hash(model.base)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_root = OUT / mode / fold / f"seed{SEED}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "RUNNING", "protocol": "T2_STATE_ANCHORED_QUERY_DECODER_SCREENING", "cell": mode, "fold": fold, "seed": SEED, "backbone": "N1-C0 GlobalConv + 4-layer Transformer", "input_variant": t1.INPUT_VARIANT, "coordinate": "same-battery encoded SOH_K + learned residual", "decoder": {"B1_state_conditioned_query": "horizon + state + FiLM interaction -> residual head", "B2_state_query_history_cross_attention": "B1 query -> MultiheadAttention(query, history, history) -> residual head"}[mode], "history_usage": "no token-level history readout" if mode.startswith("B1") else "history cross-attention", "loss": "masked query MSE after adding same-battery encoded SOH_K", "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx)), "split_sha256": t1.sha256_file(split_path), "lock_sha256": sha256_file(LOCK), "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": n6.EPOCHS, "patience": n6.PATIENCE, "gradient_clip_norm": n6.GRAD_CLIP}, "base_initial_model_state_hash": base_hash, "initial_model_state_hash": tensor_state_hash(model), "base_parameter_count": int(sum(p.numel() for p in model.base.parameters())), "total_parameter_count": int(sum(p.numel() for p in model.parameters())), "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False, "started_at": time.time()}
    write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf; best_epoch = -1; stale = 0; best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []; started = time.time()
    for epoch in range(1, n6.EPOCHS + 1):
        model.train(); train_loss = 0.0; batches = 0; order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                residual = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = residual + batch["anchor_soh"].to(residual.dtype).unsqueeze(-1)
                loss = masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP); scaler.step(optimizer); scaler.update()
            train_loss += float(loss.detach().cpu()); batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)})
        _, val_metric = evaluate_t2(model, val_loader, device); current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"cell": mode, "fold": fold, "seed": SEED, "epoch": epoch, "train_loss": train_loss / max(batches, 1), **val_metric})
        print(json.dumps({"stage": "T2", "cell": mode, "fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current; best_epoch = epoch; stale = 0; best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= n6.PATIENCE: break
    if best_state is None: raise RuntimeError(f"no selected state: {mode}/{fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = evaluate_t2(model, val_loader, device); risk_rows, risk = source_profile(val_rows)
    write_csv(run_root / "training_history.csv", history); write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": SEED}); write_csv(run_root / "validation_per_battery.csv", val_rows); write_csv(run_root / "source_domain_risk.csv", risk_rows); write_json(run_root / "validation_metrics.json", val_metric); write_json(run_root / "risk_profile.json", risk)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": mode, "fold": fold, "seed": SEED, "status": "COMPLETE", **val_metric, **risk, "best_epoch": best_epoch, "epochs_ran": len(history), "base_initial_model_state_hash": base_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def reuse_b0() -> list[dict[str, Any]]:
    rows = []
    for fold in FOLDS:
        run = PRIOR / fold / f"seed{SEED}"
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8"))
        rows.append({"cell": "B0_current_A1", "fold": fold, "seed": SEED, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "base_initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def rows_from_outputs() -> list[dict[str, Any]]:
    rows = reuse_b0()
    for mode in CELLS[1:]:
        for fold in FOLDS:
            run = OUT / mode / fold / f"seed{SEED}"; manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8")); metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8")); risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8"))
            rows.append({"cell": mode, "fold": fold, "seed": SEED, "status": manifest["status"], **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "base_initial_model_state_hash": manifest["base_initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_fold.csv", rows)
    summaries = []
    for cell in CELLS:
        values = [r for r in rows if r["cell"] == cell]
        summaries.append({"cell": cell, "fold_count": len(values), "mean_dataset_macro_mape_percent": float(np.mean([r["dataset_macro_mape_percent"] for r in values])), "mean_source_domain_risk_std_percent": float(np.mean([r["source_domain_risk_std_percent"] for r in values])), "mean_source_domain_risk_max_percent": float(np.mean([r["source_domain_risk_max_percent"] for r in values])), "outer_test_accessed": any(r["outer_test_accessed"] for r in values)})
    write_csv(OUT / "summary_by_cell.csv", summaries)
    b0, b1, b2 = (next(r for r in summaries if r["cell"] == c) for c in CELLS)
    decision = {"b0_mean_mape": b0["mean_dataset_macro_mape_percent"], "b1_mean_mape": b1["mean_dataset_macro_mape_percent"], "b2_mean_mape": b2["mean_dataset_macro_mape_percent"], "b1_gain_pp_vs_b0": b0["mean_dataset_macro_mape_percent"] - b1["mean_dataset_macro_mape_percent"], "b2_gain_pp_vs_b0": b0["mean_dataset_macro_mape_percent"] - b2["mean_dataset_macro_mape_percent"], "b2_gain_pp_vs_b1": b1["mean_dataset_macro_mape_percent"] - b2["mean_dataset_macro_mape_percent"], "b1_beats_b0": b1["mean_dataset_macro_mape_percent"] < b0["mean_dataset_macro_mape_percent"], "b2_beats_b0": b2["mean_dataset_macro_mape_percent"] < b0["mean_dataset_macro_mape_percent"], "b2_beats_b1": b2["mean_dataset_macro_mape_percent"] < b1["mean_dataset_macro_mape_percent"], "status": "B2_INDEPENDENT_GAIN_SUPPORTED" if b2["mean_dataset_macro_mape_percent"] < b0["mean_dataset_macro_mape_percent"] and b2["mean_dataset_macro_mape_percent"] < b1["mean_dataset_macro_mape_percent"] else ("B1_ONLY_SUPPORTED" if b1["mean_dataset_macro_mape_percent"] < b0["mean_dataset_macro_mape_percent"] else "NO_DECODER_GAIN")}
    write_json(OUT / "T2_DECISION.json", decision)
    completion = {"status": "COMPLETE" if len(rows) == 12 and all(r["status"] in {"COMPLETE", "REUSED_COMPLETE"} for r in rows) else "INCOMPLETE", "protocol": "T2_STATE_ANCHORED_QUERY_DECODER_SCREENING", "folds": list(FOLDS), "seed": SEED, "cells": list(CELLS), "row_count": len(rows), "new_fit_count": 8, "reused_fit_count": 4, "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "decision": decision["status"]}
    write_json(OUT / "T2_COMPLETION.json", completion)
    return completion


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--aggregate-only", action="store_true"); args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.aggregate_only:
        print(json.dumps(aggregate(rows_from_outputs()), ensure_ascii=False, indent=2)); return 0
    rows = reuse_b0()
    for mode in CELLS[1:]:
        for fold in FOLDS:
            rows.append(train_cell(fold, mode, device))
    print(json.dumps(aggregate(rows), ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
