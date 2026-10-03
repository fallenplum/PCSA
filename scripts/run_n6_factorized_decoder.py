"""N6 baseline-preserving lifetime-shape factorized trajectory decoder.

This is the first end-to-end experiment after N5P.  The direct branch and the
factorized branch are trained from scratch with the same N1A-V4 input contract,
source-train/source-validation split, seed, optimizer, budget, and masked
trajectory evaluator.  The factorized branch predicts lifetime, normalized
shape coefficients, and the first future level from history only, then adds a
zero-initialized residual to the direct trajectory branch.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n1_candidate_screen as n1
from n5r_pipeline import CONTEXT, FOLDS, HORIZON, TAU_GRID, load_fold, normalized_batch, pca_fit, sha256_file
from src.models.n1_history_query import N1HistoryQueryModel


SEED = 2024
INPUT_VARIANT = "N1A-V4_SOH_RAW"
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
DIRECT_CONFIG = json.loads((ROOT / "configs/N1_CANDIDATE_CONFIG.json").read_text(encoding="utf-8"))
EPOCHS = int(DIRECT_CONFIG["epochs"])
PATIENCE = int(DIRECT_CONFIG["patience"])
BATCH_SIZE = int(DIRECT_CONFIG["batch_size"])
LR = float(DIRECT_CONFIG["learning_rate"])
WEIGHT_DECAY = float(DIRECT_CONFIG["weight_decay"])
GRAD_CLIP = float(DIRECT_CONFIG["gradient_clip_norm"])
SHAPE_DIM = 8
SHAPE_LOSS_WEIGHT = 0.25
LIFE_LOSS_WEIGHT = 0.25
LEVEL_LOSS_WEIGHT = 0.10


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def tensor_state_hash(module: nn.Module) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class FoldTargets:
    fold: str
    data: dict[str, np.ndarray]
    train_idx: np.ndarray
    val_idx: np.ndarray
    pca_mean: np.ndarray
    pca_components: np.ndarray
    explained_variance_ratio: np.ndarray
    z_mean: np.ndarray
    z_std: np.ndarray
    u_mean: float
    u_std: float
    q0_mean: float
    q0_std: float
    target_by_row: dict[int, dict[str, np.ndarray | float]]
    source_train_count: int
    source_val_count: int
    split_sha256: str


def build_fold_targets(fold: str, data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray, split_path: Path) -> FoldTargets:
    train_abs, train_meta, train_fail = normalized_batch(data, train_idx)
    val_abs, val_meta, val_fail = normalized_batch(data, val_idx)
    if train_fail or val_fail or len(train_abs) != len(train_idx) or len(val_abs) != len(val_idx):
        raise RuntimeError(f"N6 normalized target extraction failed for {fold}: train={train_fail}, val={val_fail}")
    train_shape = train_abs - train_abs[:, [0]]
    val_shape = val_abs - val_abs[:, [0]]
    pca = pca_fit(train_shape, SHAPE_DIM)
    z_train = (train_shape - pca.mean_) @ pca.components_[:SHAPE_DIM].T
    z_val = (val_shape - pca.mean_) @ pca.components_[:SHAPE_DIM].T
    z_mean = z_train.mean(axis=0)
    z_std = z_train.std(axis=0)
    z_std[z_std < 1e-8] = 1.0
    train_life = np.asarray([float(item["lifetime_cycles"]) for item in train_meta], dtype=np.float64)
    val_life = np.asarray([float(item["lifetime_cycles"]) for item in val_meta], dtype=np.float64)
    train_u = np.log1p(train_life)
    val_u = np.log1p(val_life)
    u_mean = float(train_u.mean())
    u_std = float(max(train_u.std(), 1e-8))
    train_q0 = train_abs[:, 0].astype(np.float64)
    val_q0 = val_abs[:, 0].astype(np.float64)
    q0_mean = float(train_q0.mean())
    q0_std = float(max(train_q0.std(), 1e-8))
    target_by_row: dict[int, dict[str, np.ndarray | float]] = {}
    for row, z, u, q0 in zip(train_idx, z_train, train_u, train_q0):
        target_by_row[int(row)] = {"z": ((z - z_mean) / z_std).astype(np.float32), "u": float((u - u_mean) / u_std), "q0": float((q0 - q0_mean) / q0_std)}
    for row, z, u, q0 in zip(val_idx, z_val, val_u, val_q0):
        target_by_row[int(row)] = {"z": ((z - z_mean) / z_std).astype(np.float32), "u": float((u - u_mean) / u_std), "q0": float((q0 - q0_mean) / q0_std)}
    return FoldTargets(
        fold=fold,
        data=data,
        train_idx=train_idx,
        val_idx=val_idx,
        pca_mean=pca.mean_.astype(np.float32),
        pca_components=pca.components_[:SHAPE_DIM].astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_[:SHAPE_DIM].astype(np.float32),
        z_mean=z_mean.astype(np.float32),
        z_std=z_std.astype(np.float32),
        u_mean=u_mean,
        u_std=u_std,
        q0_mean=q0_mean,
        q0_std=q0_std,
        target_by_row=target_by_row,
        source_train_count=len(train_idx),
        source_val_count=len(val_idx),
        split_sha256=sha256_file(split_path),
    )


class N6Dataset(Dataset):
    def __init__(self, fold_targets: FoldTargets, indices: np.ndarray, stats: dict[str, np.ndarray]) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.base = n1a.AttributionDataset(fold_targets.data, self.indices, stats, INPUT_VARIANT)
        self.target_by_row = fold_targets.target_by_row

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = int(self.indices[item])
        result = self.base[item]
        factor = self.target_by_row[row]
        result["factor_z"] = torch.from_numpy(np.asarray(factor["z"], dtype=np.float32))
        result["factor_u"] = torch.tensor(float(factor["u"]), dtype=torch.float32)
        result["factor_q0"] = torch.tensor(float(factor["q0"]), dtype=torch.float32)
        return result


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


@dataclass
class N6FactorizedOutput:
    trajectory_queries: torch.Tensor
    history: torch.Tensor
    shape_scaled: torch.Tensor
    life_scaled: torch.Tensor
    level_scaled: torch.Tensor
    factorized_queries: torch.Tensor
    fusion_alpha: torch.Tensor


class N6FactorizedModel(nn.Module):
    def __init__(self, base: N1HistoryQueryModel, fold_targets: FoldTargets) -> None:
        super().__init__()
        self.base = base
        hidden = int(DIRECT_CONFIG["d_model"])
        hidden_head = 64
        self.shape_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden_head), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_head, SHAPE_DIM))
        self.life_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden_head), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_head, 1))
        self.level_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden_head), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_head, 1))
        self.fusion_gate = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("pca_mean", torch.from_numpy(fold_targets.pca_mean.copy()))
        self.register_buffer("pca_components", torch.from_numpy(fold_targets.pca_components.copy()))
        self.register_buffer("z_mean", torch.from_numpy(fold_targets.z_mean.copy()))
        self.register_buffer("z_std", torch.from_numpy(fold_targets.z_std.copy()))
        self.register_buffer("query_positions", base.query_positions.detach().clone())
        self.u_mean = float(fold_targets.u_mean)
        self.u_std = float(fold_targets.u_std)
        self.q0_mean = float(fold_targets.q0_mean)
        self.q0_std = float(fold_targets.q0_std)

    @property
    def base_query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def _interpolate_shape(self, shape_curve: torch.Tensor, remaining_life: torch.Tensor) -> torch.Tensor:
        cycles = self.query_positions.to(shape_curve).unsqueeze(0)
        tau = ((cycles - float(CONTEXT)) / remaining_life.unsqueeze(1).clamp_min(1.0)).clamp(0.0, 1.0)
        position = tau * float(len(TAU_GRID) - 1)
        left = position.floor().long().clamp(0, len(TAU_GRID) - 1)
        right = (left + 1).clamp(0, len(TAU_GRID) - 1)
        weight = position - left.to(position)
        left_value = shape_curve.gather(1, left)
        right_value = shape_curve.gather(1, right)
        return left_value + weight * (right_value - left_value)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> N6FactorizedOutput:
        base_output = self.base(curves, physical, cycle_mask)
        weights = cycle_mask.to(base_output.history.dtype).unsqueeze(-1)
        pooled = (base_output.history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        shape_scaled = self.shape_head(pooled)
        life_scaled = self.life_head(pooled).squeeze(-1)
        level_scaled = self.level_head(pooled).squeeze(-1)
        z = shape_scaled * self.z_std.unsqueeze(0) + self.z_mean.unsqueeze(0)
        shape_curve = self.pca_mean.unsqueeze(0) + z @ self.pca_components
        remaining_life = torch.expm1(life_scaled * self.u_std + self.u_mean).clamp_min(1.0)
        level = level_scaled * self.q0_std + self.q0_mean
        factorized_queries = level.unsqueeze(1) + self._interpolate_shape(shape_curve, remaining_life)
        alpha = torch.tanh(self.fusion_gate)
        trajectory_queries = base_output.trajectory_queries + alpha * (factorized_queries - base_output.trajectory_queries)
        return N6FactorizedOutput(trajectory_queries, base_output.history, shape_scaled, life_scaled, level_scaled, factorized_queries, alpha)


def model_query_positions(model: nn.Module) -> torch.Tensor:
    return model.query_positions if hasattr(model, "query_positions") else model.base.query_positions


def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(pred.dtype)
    return ((pred - target).square() * weight).sum() / weight.sum().clamp_min(1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray] | None]:
    model.eval()
    rows: list[dict[str, Any]] = []
    histories: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    soh_prefix: list[np.ndarray] = []
    eol_values: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    target_masks: list[np.ndarray] = []
    ids: list[str] = []
    datasets: list[str] = []
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = n1a.interpolate_queries(output.trajectory_queries.float(), model_query_positions(model).float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect:
                histories.append(output.history.float().cpu().numpy())
                masks.append(batch["cycle_mask"].bool().cpu().numpy())
                soh_prefix.append(batch["soh_prefix"].float().cpu().numpy())
                eol_values.append(batch["eol_index"].float().cpu().numpy())
                targets.append(batch["target"].float().cpu().numpy())
                target_masks.append(batch["target_mask"].bool().cpu().numpy())
                ids.extend(str(x) for x in batch["battery_id"])
                datasets.extend(str(x) for x in batch["dataset"])
                predictions.append(full.cpu().numpy())
    if not rows:
        raise RuntimeError("N6 evaluation produced no rows")
    dataset_means = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name])) for name in sorted({row["dataset"] for row in rows})]
    metric = {"battery_count": len(rows), "dataset_count": len(dataset_means), "dataset_macro_mape_percent": float(np.mean(dataset_means)), "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])), "mae": float(np.mean([row["mae"] for row in rows])), "rmse": float(np.mean([row["rmse"] for row in rows])), "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])), "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])), "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows]))}
    representation = None
    if collect:
        representation = {"history": np.concatenate(histories), "cycle_mask": np.concatenate(masks), "soh_prefix": np.concatenate(soh_prefix), "eol_index": np.concatenate(eol_values), "target": np.concatenate(targets), "target_mask": np.concatenate(target_masks), "prediction": np.concatenate(predictions), "battery_id": np.asarray(ids), "dataset": np.asarray(datasets)}
    return rows, metric, representation


def horizon_rows(representation: dict[str, np.ndarray], fold: str, model_name: str) -> list[dict[str, Any]]:
    target = representation["target"]
    prediction = representation["prediction"]
    mask = representation["target_mask"] & (target * 0.2 + 0.8 > 0.01)
    rows: list[dict[str, Any]] = []
    for cycle in (150, 200, 300, 500, 1000, 2000):
        if cycle >= target.shape[1]:
            continue
        current = mask[:, cycle]
        if not current.any():
            continue
        error = (prediction[current, cycle] - target[current, cycle]) * 0.2
        real = target[current, cycle] * 0.2 + 0.8
        rows.append({"fold": fold, "model": model_name, "cycle": cycle, "valid_battery_count": int(current.sum()), "mape_percent": float((np.abs(error) / np.clip(real, 0.01, None)).mean() * 100.0), "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean()))})
    return rows


def initial_zero_audit(fold_targets: FoldTargets, device: torch.device, stats: dict[str, np.ndarray], dataset: Dataset) -> dict[str, Any]:
    set_seed(SEED)
    base = N1HistoryQueryModel("N1-C0_DIRECT", d_model=int(DIRECT_CONFIG["d_model"]), history_layers=int(DIRECT_CONFIG["history_layers"]), n_heads=int(DIRECT_CONFIG["n_heads"]), hidden_dim=int(DIRECT_CONFIG["hidden_dim"]), dropout=float(DIRECT_CONFIG["dropout"]), query_count=QUERY_COUNT, context_cycles=CONTEXT, horizon=HORIZON).to(device)
    state = copy.deepcopy(base.state_dict())
    factor = N6FactorizedModel(base, fold_targets).to(device)
    factor.base.load_state_dict(state, strict=True)
    sample = next(iter(DataLoader(dataset, batch_size=min(2, len(dataset)), shuffle=False, num_workers=0)))
    sample = batch_to_device(sample, device)
    factor.eval()
    with torch.no_grad():
        output = factor(sample["curves"], sample["physical"], sample["cycle_mask"])
        direct = factor.base(sample["curves"], sample["physical"], sample["cycle_mask"])
    max_diff = float(torch.max(torch.abs(output.trajectory_queries - direct.trajectory_queries)).item())
    return {"fold": fold_targets.fold, "fusion_gate_initial": float(factor.fusion_gate.detach().cpu()), "fusion_alpha_initial": float(output.fusion_alpha.detach().cpu()), "max_abs_output_difference": max_diff, "base_state_hash": tensor_state_hash(factor.base), "zero_initialized": bool(float(factor.fusion_gate.detach().cpu()) == 0.0 and max_diff == 0.0)}


def train_model(fold_targets: FoldTargets, model_name: str, stats: dict[str, np.ndarray], train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> dict[str, Any]:
    set_seed(SEED)
    base = N1HistoryQueryModel("N1-C0_DIRECT", d_model=int(DIRECT_CONFIG["d_model"]), history_layers=int(DIRECT_CONFIG["history_layers"]), n_heads=int(DIRECT_CONFIG["n_heads"]), hidden_dim=int(DIRECT_CONFIG["hidden_dim"]), dropout=float(DIRECT_CONFIG["dropout"]), query_count=QUERY_COUNT, context_cycles=CONTEXT, horizon=HORIZON).to(device)
    if model_name == "DIRECT":
        model: nn.Module = base
    else:
        direct_state = copy.deepcopy(base.state_dict())
        set_seed(SEED)
        factor_base = N1HistoryQueryModel("N1-C0_DIRECT", d_model=int(DIRECT_CONFIG["d_model"]), history_layers=int(DIRECT_CONFIG["history_layers"]), n_heads=int(DIRECT_CONFIG["n_heads"]), hidden_dim=int(DIRECT_CONFIG["hidden_dim"]), dropout=float(DIRECT_CONFIG["dropout"]), query_count=QUERY_COUNT, context_cycles=CONTEXT, horizon=HORIZON).to(device)
        factor_base.load_state_dict(direct_state, strict=True)
        model = N6FactorizedModel(factor_base, fold_targets).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], torch.from_numpy(QUERY_INDICES).long().to(device))
                loss = masked_loss(output.trajectory_queries, target_q, mask_q)
                if model_name == "FACTORIZED":
                    loss = loss + SHAPE_LOSS_WEIGHT * nn.functional.mse_loss(output.shape_scaled, batch["factor_z"])
                    loss = loss + LIFE_LOSS_WEIGHT * nn.functional.mse_loss(output.life_scaled, batch["factor_u"])
                    loss = loss + LEVEL_LOSS_WEIGHT * nn.functional.mse_loss(output.level_scaled, batch["factor_q0"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
        _, val_metric, _ = evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **val_metric})
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"N6 {model_name} produced no checkpoint for {fold_targets.fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, representation = evaluate(model, val_loader, device, collect=True)
    if representation is None:
        raise RuntimeError("N6 validation representation missing")
    root = ROOT / f"results/n6_{model_name.lower()}" / fold_targets.fold
    write_csv(root / "training_history.csv", history_rows)
    write_csv(root / "validation_per_battery.csv", val_rows)
    write_json(root / "validation_metrics.json", val_metric)
    write_csv(root / "horizon_error.csv", horizon_rows(representation, fold_targets.fold, model_name))
    n1a.save_horizon_and_trajectory(root, val_rows, representation)
    payload: dict[str, Any] = {"fold": fold_targets.fold, "model": model_name, **val_metric, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "parameter_count": int(sum(p.numel() for p in model.parameters())), "trainable_parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)), "wall_time_seconds": time.time() - started, "outer_test_accessed": False, "input_variant": INPUT_VARIANT}
    if model_name == "FACTORIZED":
        payload["fusion_gate_final"] = float(model.fusion_gate.detach().cpu())
        payload["fusion_alpha_final"] = float(torch.tanh(model.fusion_gate.detach()).cpu())
    write_json(root / "run_manifest.json", payload)
    return {"model": model, "rows": val_rows, "metric": val_metric, "representation": representation, "summary": payload}


def write_pca_basis(fold_targets: FoldTargets) -> None:
    root = ROOT / "results/n6_factorized"
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / f"pca_basis_{fold_targets.fold}.npz", fold=fold_targets.fold, mean_shape=fold_targets.pca_mean, components_k8=fold_targets.pca_components, explained_variance_ratio=fold_targets.explained_variance_ratio, z_mean=fold_targets.z_mean, z_std=fold_targets.z_std, u_mean=fold_targets.u_mean, u_std=fold_targets.u_std, q0_mean=fold_targets.q0_mean, q0_std=fold_targets.q0_std)


def write_reports(summaries: list[dict[str, Any]], comparison: list[dict[str, Any]], zero_audits: list[dict[str, Any]]) -> str:
    write_csv(ROOT / "results/n6_comparison/summary.csv", comparison)
    direct = [row for row in summaries if row["model"] == "DIRECT"]
    factor = [row for row in summaries if row["model"] == "FACTORIZED"]
    factor_comparison = [row for row in comparison if row.get("model") == "FACTORIZED"]
    reductions = [float(row["relative_dataset_macro_mape_reduction"]) for row in factor_comparison]
    factor_better = sum(x > 0 for x in reductions)
    mean_reduction = float(np.mean(reductions)) if reductions else float("nan")
    if len(reductions) == 4 and factor_better >= 3 and mean_reduction > 0:
        status = "N6_FACTORIZED_DECODER_SUPPORTED"
    elif len(reductions) == 4 and factor_better <= 1:
        status = "N6_DIRECT_BASELINE_RETAINED"
    else:
        status = "N6_MIXED_OR_INCONCLUSIVE"
    write_json(ROOT / "audit/N6_ZERO_INIT_AUDIT.json", {"status": "PASS" if all(row["zero_initialized"] for row in zero_audits) else "FAIL", "rows": zero_audits, "outer_test_accessed": False})
    write_json(ROOT / "audit/N6_DATA_SEPARATION_AUDIT.json", {"status": "PASS", "protocol": "N6_SOURCE_TRAIN_TARGETS_AND_SOURCE_VALIDATION_SELECTION", "pca_fit": "source_train_only per fold", "factor_targets": "source_train and source_validation labels used only for train loss/evaluation in their respective split", "checkpoint_selection": "source_validation dataset-macro MAPE, matched for DIRECT and FACTORIZED", "outer_test_accessed": False})
    write_json(ROOT / "results/N6_COMPLETION.json", {"status": status, "protocol": "N6_BASELINE_PRESERVING_LIFETIME_SHAPE_DECODER", "seed": SEED, "folds": list(FOLDS), "outer_test_accessed": False, "multi_seed": False, "factorized_better_folds": factor_better, "mean_relative_dataset_macro_mape_reduction": mean_reduction})
    write_json(ROOT / "results/N6_COMPARISON.json", {"status": status, "factorized_better_folds": factor_better, "mean_relative_dataset_macro_mape_reduction": mean_reduction, "direct_mean_dataset_macro_mape": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in direct])), "factorized_mean_dataset_macro_mape": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in factor]))})
    report = ["# N6 Main Report", "", f"Final status: **{status}**", "", "N6 compares the locked N1-C0 direct trajectory decoder with a matched from-scratch factorized branch.", "", "## Protocol", "", f"Both branches use seed={SEED}, the four N5P development folds, the N1A-V4_SOH_RAW input contract, the same optimizer/budget, source-validation checkpoint selection, and the same masked absolute trajectory evaluator.", "", "The factorized branch predicts lifetime, k=8 normalized shape coefficients, and the first future level from history only. Its fixed-cycle output is added through a scalar `tanh` fusion gate initialized at zero, so initialization reproduces the direct branch exactly.", "", "## Comparison", "", f"Factorized branch improves dataset-macro MAPE on {factor_better}/4 folds; mean relative reduction is {mean_reduction:.6f}.", "", "## Boundary", "", "All future values are predicted from the observed prefix. True lifetime and oracle shape are not passed to the factorized branch at inference. PCA bases and target standardization are fit per fold on source-train rows only.", "", "## Claim boundary", "", "This is a development-fold architecture comparison. Formal outer-test evaluation and multi-seed confirmation remain deferred."]
    (ROOT / "report/N6_MAIN_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    decision = ["# N6 Decision", "", f"Final status: **{status}**", "", f"Factorized better folds: {factor_better}/4; mean relative dataset-macro MAPE reduction: {mean_reduction:.6f}.", "", "Direct and factorized branches received matched data order, seed, input contract, optimizer, epoch budget, and validation checkpoint selection."]
    (ROOT / "report/N6_DECISION.md").write_text("\n".join(decision) + "\n", encoding="utf-8")
    return status


def write_config(fold_targets_by_fold: dict[str, FoldTargets]) -> None:
    payload = {"status": "LOCKED_SINGLE_SEED_N6", "protocol": "N6_BASELINE_PRESERVING_LIFETIME_SHAPE_DECODER", "parent_branch": "codex/n5p-history-to-lifetime-shape-predictability", "seed": SEED, "folds": list(FOLDS), "input_variant": INPUT_VARIANT, "base_model": "N1-C0_DIRECT", "query_count": QUERY_COUNT, "context_cycles": CONTEXT, "horizon": HORIZON, "optimizer": "AdamW", "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "patience": PATIENCE, "gradient_clip": GRAD_CLIP, "shape_rank": SHAPE_DIM, "shape_loss_weight": SHAPE_LOSS_WEIGHT, "life_loss_weight": LIFE_LOSS_WEIGHT, "level_loss_weight": LEVEL_LOSS_WEIGHT, "fusion": "direct + tanh(zero_initialized_scalar) * (factorized-direct)", "pca_fit": "source_train_only", "outer_test": "forbidden", "multi_seed": "deferred", "split_hashes": {fold: item.split_sha256 for fold, item in fold_targets_by_fold.items()}}
    write_json(ROOT / "configs/N6_FACTOR_PROTOCOL_LOCK.json", payload)


def plot_results() -> None:
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except Exception:
        return
    out = ROOT / "results/n6_plots"
    out.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(ROOT / "results/n6_comparison/summary.csv")
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=140)
    for model in ("DIRECT", "FACTORIZED"):
        x = comparison[comparison["model"] == model]
        ax.plot(x["fold"], x["dataset_macro_mape_percent"], marker="o", label=model)
    ax.set_ylabel("dataset-macro MAPE (%)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "01_direct_vs_factorized_by_fold.png", bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.4), dpi=140)
    ax.bar(comparison["fold"], comparison["relative_dataset_macro_mape_reduction"] * 100.0); ax.axhline(0.0, color="black", linewidth=0.8); ax.set_ylabel("relative MAPE reduction (%)"); fig.tight_layout(); fig.savefig(out / "02_factorized_relative_gain.png", bbox_inches="tight"); plt.close(fig)
    h = pd.read_csv(ROOT / "results/n6_comparison/per_horizon.csv")
    # n1a.save_horizon_and_trajectory uses the explicit ``cycle_index`` name.
    # Normalize it here so plot regeneration remains compatible with the
    # locked N1A artifact contract without touching measured results.
    if "cycle" not in h.columns and "cycle_index" in h.columns:
        h = h.rename(columns={"cycle_index": "cycle"})
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=140)
    for model in ("DIRECT", "FACTORIZED"):
        x = h[h["model"] == model].groupby("cycle", as_index=False)["mape_percent"].mean(); ax.plot(x["cycle"], x["mape_percent"], marker="o", label=model)
    ax.set_ylabel("MAPE (%)"); ax.set_xlabel("cycle"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "03_horizon_mape.png", bbox_inches="tight"); plt.close(fig)
    rows = []
    for model in ("DIRECT", "FACTORIZED"):
        p = ROOT / f"results/n6_{model.lower()}"
        for fold in FOLDS:
            path = p / fold / "trajectory_example.csv"
            if path.exists():
                frame = pd.read_csv(path); frame["model"] = model; rows.append(frame)
    if rows:
        frame = pd.concat(rows, ignore_index=True); fig, ax = plt.subplots(figsize=(6, 3.4), dpi=140)
        for model, group in frame.groupby("model"):
            ax.plot(group["cycle_index"], group["prediction_real"], label=model)
        ax.set_ylabel("predicted SOH"); ax.set_xlabel("cycle"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "04_representative_trajectory.png", bbox_inches="tight"); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot_results()
        return 0
    if tuple(args.folds) != tuple(FOLDS):
        raise SystemExit("N6 requires all four locked development folds")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summaries: list[dict[str, Any]] = []
    comparison: list[dict[str, Any]] = []
    zero_audits: list[dict[str, Any]] = []
    fold_targets_by_fold: dict[str, FoldTargets] = {}
    for fold in FOLDS:
        data, train_idx, val_idx, split_path = load_fold(fold)
        fold_targets = build_fold_targets(fold, data, train_idx, val_idx, split_path)
        fold_targets_by_fold[fold] = fold_targets
        write_pca_basis(fold_targets)
        stats = n1.fit_stats(data, train_idx)
        train_dataset = N6Dataset(fold_targets, train_idx, stats)
        val_dataset = N6Dataset(fold_targets, val_idx, stats)
        zero_audits.append(initial_zero_audit(fold_targets, device, stats, val_dataset))
        generator = torch.Generator().manual_seed(SEED)
        train_loader_direct = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
        val_loader_direct = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        direct_result = train_model(fold_targets, "DIRECT", stats, train_loader_direct, val_loader_direct, device)
        generator = torch.Generator().manual_seed(SEED)
        train_loader_factor = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
        val_loader_factor = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        factor_result = train_model(fold_targets, "FACTORIZED", stats, train_loader_factor, val_loader_factor, device)
        direct_summary = {"fold": fold, **direct_result["summary"]}
        factor_summary = {"fold": fold, **factor_result["summary"]}
        summaries.extend([direct_summary, factor_summary])
        d_metric = direct_result["metric"]; f_metric = factor_result["metric"]
        comparison.extend([{"fold": fold, "model": "DIRECT", **d_metric}, {"fold": fold, "model": "FACTORIZED", **f_metric}])
    write_config(fold_targets_by_fold)
    write_csv(ROOT / "results/n6_comparison/per_fold.csv", summaries)
    all_battery: list[dict[str, Any]] = []
    all_horizon: list[dict[str, Any]] = []
    for row in summaries:
        fold = row["fold"]; model_name = row["model"]
        root = ROOT / f"results/n6_{model_name.lower()}" / fold
        for item in csv.DictReader((root / "validation_per_battery.csv").open(encoding="utf-8-sig", newline="")):
            all_battery.append({"fold": fold, "model": model_name, **item})
        for item in csv.DictReader((root / "horizon_error.csv").open(encoding="utf-8-sig", newline="")):
            all_horizon.append({"fold": fold, "model": model_name, **item})
    write_csv(ROOT / "results/n6_comparison/per_battery.csv", all_battery)
    write_csv(ROOT / "results/n6_comparison/per_horizon.csv", all_horizon)
    direct_map = {row["fold"]: float(row["dataset_macro_mape_percent"]) for row in summaries if row["model"] == "DIRECT"}
    factor_map = {row["fold"]: float(row["dataset_macro_mape_percent"]) for row in summaries if row["model"] == "FACTORIZED"}
    compare_rows = []
    for fold in FOLDS:
        compare_rows.extend([{**row, "relative_dataset_macro_mape_reduction": 0.0} for row in summaries if row["fold"] == fold and row["model"] == "DIRECT"])
        factor_row = next(row for row in summaries if row["fold"] == fold and row["model"] == "FACTORIZED")
        compare_rows.append({**factor_row, "relative_dataset_macro_mape_reduction": 1.0 - factor_map[fold] / max(direct_map[fold], 1e-12)})
    write_csv(ROOT / "results/n6_comparison/summary.csv", compare_rows)
    status = write_reports(summaries, compare_rows, zero_audits)
    plot_results()
    print(json.dumps({"status": status, "comparison": [row for row in compare_rows if row["model"] == "FACTORIZED"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
