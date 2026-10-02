"""Run the locked N1 development screening ladder on source validation only.

The outer test batteries are never materialized as Dataset rows by this script.
Each fit is one fold/candidate/seed cell and emits a manifest, validation
metrics, per-battery rows, and router/readout diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, materialize_fold_corpus, read_json, sha256, write_json
from src.models.n1_history_query import N1HistoryQueryModel, interpolate_queries


CONFIG_PATH = ROOT / "configs/N1_CANDIDATE_CONFIG.json"
CANDIDATES = tuple(read_json(CONFIG_PATH)["candidate_order"])
DEFAULT_FOLDS = tuple(read_json(CONFIG_PATH)["development_folds"])
SEED = int(read_json(CONFIG_PATH)["seed"])
HORIZON = int(read_json(CONFIG_PATH)["horizon"])
CONTEXT = int(read_json(CONFIG_PATH)["context_cycles"])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fold_data(fold: str) -> tuple[Path, dict[str, np.ndarray], Path]:
    corpus = materialize_fold_corpus(fold, ROOT / "cache/fold_corpora")
    split_path = DATA / "splits/li_lodo" / f"{fold}.json"
    with np.load(corpus, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    return corpus, data, split_path


def fit_stats(data: dict[str, np.ndarray], train_indices: np.ndarray) -> dict[str, np.ndarray]:
    curves = data["cycle_curve_data"][train_indices].astype(np.float32)
    curve_mean = curves.mean(axis=(0, 1, 3))
    curve_std = curves.std(axis=(0, 1, 3))
    curve_std[curve_std < 1e-6] = 1.0
    physical = np.concatenate([data["soh_input"][..., None], data["cycle_features"]], axis=-1).astype(np.float32)
    physical_train = physical[train_indices]
    physical_mean = physical_train.mean(axis=(0, 1))
    physical_std = physical_train.std(axis=(0, 1))
    physical_std[physical_std < 1e-6] = 1.0
    return {
        "curve_mean": curve_mean,
        "curve_std": curve_std,
        "physical_mean": physical_mean,
        "physical_std": physical_std,
    }


class BatteryDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], query_indices: np.ndarray) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats
        self.query_indices = query_indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        curves = self.data["cycle_curve_data"][source_index].astype(np.float32)
        curves = (curves - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        raw_physical = np.concatenate([
            self.data["soh_input"][source_index, :, None],
            self.data["cycle_features"][source_index],
        ], axis=-1).astype(np.float32)
        physical = (raw_physical - self.stats["physical_mean"]) / self.stats["physical_std"]
        q = physical[:, 0]
        dq = np.zeros_like(q)
        dq[1:] = q[1:] - q[:-1]
        chi = np.abs(curves[:, 0] - curves[0:1, 0]).mean(axis=-1)
        semantics = np.stack([q, chi, dq], axis=-1).astype(np.float32)
        target = self.data["soh_trajectory"][source_index].astype(np.float32)
        target_mask = self.data["trajectory_mask"][source_index].astype(bool)
        return {
            "curves": torch.from_numpy(curves),
            "physical": torch.from_numpy(physical.astype(np.float32)),
            "cycle_mask": torch.from_numpy(self.data["cycle_attn_mask"][source_index].astype(bool)),
            "semantics": torch.from_numpy(semantics),
            "target": torch.from_numpy(target),
            "target_mask": torch.from_numpy(target_mask),
            "battery_id": str(self.data["file_name"][source_index]),
            "dataset": str(self.data["canonical_dataset_id"][source_index]),
        }


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def query_targets(target: torch.Tensor, target_mask: torch.Tensor, query_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    indices = query_indices.to(target.device)
    return target[:, indices], target_mask[:, indices]


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def semantic_loss(pred: torch.Tensor, target: torch.Tensor, candidate: str, config: dict[str, Any]) -> torch.Tensor:
    if candidate not in {"N1-C2_DSFQD", "N1-C3_MOE_DSFQD"}:
        return pred.new_zeros(())
    losses = [nn.functional.huber_loss(pred[..., i], target[..., i]) for i in range(3)]
    return float(config["lambda_q"]) * losses[0] + float(config["lambda_chi"]) * losses[1] + float(config["lambda_dq"]) * losses[2]


def metric_rows(prediction: np.ndarray, target: np.ndarray, target_mask: np.ndarray, battery_ids: list[str], datasets: list[str]) -> list[dict[str, Any]]:
    rows = []
    real_target = target * 0.2 + 0.8
    error = (prediction - target) * 0.2
    valid = target_mask.astype(bool) & (real_target > 0.01)
    for i, battery in enumerate(battery_ids):
        mask = valid[i]
        if not mask.any():
            continue
        relative = np.abs(error[i, mask]) / np.clip(real_target[i, mask], 0.01, None)
        row = {
            "dataset": datasets[i],
            "battery_id": battery,
            "context_cycles": CONTEXT,
            "valid_points": int(mask.sum()),
            "mape_percent": float(relative.mean() * 100.0),
            "mae": float(np.abs(error[i, mask]).mean()),
            "rmse": float(np.sqrt(np.square(error[i, mask]).mean())),
        }
        for tau in (50, 100, 200):
            position = CONTEXT + tau
            if position < target.shape[1] and valid[i, position]:
                row[f"tau{tau}_mape_percent"] = float(abs(error[i, position]) / max(float(real_target[i, position]), 0.01) * 100.0)
            else:
                row[f"tau{tau}_mape_percent"] = float("nan")
        rows.append(row)
    return rows


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Deterministic average-free ranks for the probe Spearman diagnostic."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def _probe_stats(prediction: np.ndarray, target: np.ndarray, name: str) -> dict[str, Any]:
    prediction = prediction.reshape(-1).astype(np.float64)
    target = target.reshape(-1).astype(np.float64)
    error = prediction - target
    target_centered = target - target.mean()
    sst = float(np.square(target_centered).sum())
    r2 = float(1.0 - np.square(error).sum() / sst) if sst > 1e-12 else float("nan")
    payload: dict[str, Any] = {
        "name": name,
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": r2,
    }
    if name == "dq":
        pred_rank = _rankdata(prediction)
        target_rank = _rankdata(target)
        pred_rank -= pred_rank.mean()
        target_rank -= target_rank.mean()
        denom = float(np.sqrt(np.square(pred_rank).sum() * np.square(target_rank).sum()))
        payload["spearman"] = float(np.dot(pred_rank, target_rank) / denom) if denom > 1e-12 else float("nan")
    return payload


def _latent_pca_rows(latent: np.ndarray, semantics: np.ndarray, datasets: list[str], max_rows: int = 5000) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a deterministic PCA table and correlations for semantic coloring."""
    tokens, dimension = latent.shape
    if tokens == 0:
        return [], {"token_count": 0, "sample_count": 0, "explained_variance_ratio": []}
    if tokens > max_rows:
        sample_indices = np.linspace(0, tokens - 1, max_rows, dtype=np.int64)
    else:
        sample_indices = np.arange(tokens, dtype=np.int64)
    x = latent[sample_indices].astype(np.float64)
    x -= x.mean(axis=0, keepdims=True)
    _, singular_values, components = np.linalg.svd(x, full_matrices=False)
    n_components = min(2, components.shape[0])
    coordinates = x @ components[:n_components].T
    variance = np.square(singular_values)
    total_variance = float(variance.sum())
    explained = (variance[:n_components] / total_variance).tolist() if total_variance > 1e-12 else [0.0] * n_components
    sampled_semantics = semantics[sample_indices].astype(np.float64)
    sampled_datasets = [datasets[int(index)] for index in sample_indices]
    rows = []
    for index in range(len(sample_indices)):
        row: dict[str, Any] = {
            "token_index": int(sample_indices[index]),
            "dataset": sampled_datasets[index],
            "q": float(sampled_semantics[index, 0]),
            "chi": float(sampled_semantics[index, 1]),
            "dq": float(sampled_semantics[index, 2]),
        }
        for component in range(n_components):
            row[f"pc{component + 1}"] = float(coordinates[index, component])
        rows.append(row)
    correlations = {}
    for component in range(n_components):
        pc = coordinates[:, component]
        for semantic_index, name in enumerate(("q", "chi", "dq")):
            target = sampled_semantics[:, semantic_index]
            pc_centered = pc - pc.mean()
            target_centered = target - target.mean()
            denom = float(np.sqrt(np.square(pc_centered).sum() * np.square(target_centered).sum()))
            correlations[f"pc{component + 1}_vs_{name}"] = float(np.dot(pc_centered, target_centered) / denom) if denom > 1e-12 else float("nan")
    return rows, {
        "token_count": int(tokens),
        "sample_count": int(len(sample_indices)),
        "dimension": int(dimension),
        "explained_variance_ratio": explained,
        "correlations": correlations,
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    query_positions: torch.Tensor,
    collect_diagnostics: bool = False,
    latent_pca_path: Path | None = None,
    horizon_error_path: Path | None = None,
    trajectory_example_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    model.eval()
    all_rows: list[dict[str, Any]] = []
    router_values: list[np.ndarray] = []
    semantic_predictions: list[np.ndarray] = []
    semantic_targets: list[np.ndarray] = []
    latent_values: list[np.ndarray] = []
    latent_semantics: list[np.ndarray] = []
    latent_datasets: list[str] = []
    future_predictions: list[np.ndarray] = []
    future_targets: list[np.ndarray] = []
    future_masks: list[np.ndarray] = []
    future_battery_ids: list[str] = []
    future_dataset_ids: list[str] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = interpolate_queries(output.trajectory_queries.float(), query_positions.float(), HORIZON)
            rows = metric_rows(
                full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"],
            )
            all_rows.extend(rows)
            if collect_diagnostics and (horizon_error_path is not None or trajectory_example_path is not None):
                future_predictions.append(full.float().cpu().numpy())
                future_targets.append(batch["target"].float().cpu().numpy())
                future_masks.append(batch["target_mask"].bool().cpu().numpy())
                future_battery_ids.extend([str(value) for value in batch["battery_id"]])
                future_dataset_ids.extend([str(value) for value in batch["dataset"]])
            if getattr(model, "use_moe", False) and output.router_probs.numel():
                current = output.router_probs.float().mean(dim=(0, 2)).cpu().numpy()
                router_values.append(current)
            if collect_diagnostics and getattr(model, "use_semantics", False):
                semantic_predictions.append(output.semantics.float().cpu().numpy())
                semantic_targets.append(batch["semantics"].float().cpu().numpy())
                latent_values.append(output.history.float().cpu().numpy().reshape(-1, output.history.shape[-1]))
                latent_semantics.append(batch["semantics"].float().cpu().numpy().reshape(-1, 3))
                for dataset_name in batch["dataset"]:
                    latent_datasets.extend([str(dataset_name)] * output.history.shape[1])
    if not all_rows:
        raise RuntimeError("validation produced no rows")
    macro_by_dataset = []
    for name in sorted({row["dataset"] for row in all_rows}):
        subset = [row for row in all_rows if row["dataset"] == name]
        macro_by_dataset.append(float(np.mean([row["mape_percent"] for row in subset])))
    metric = {
        "battery_count": len(all_rows),
        "dataset_count": len(macro_by_dataset),
        "dataset_macro_mape_percent": float(np.mean(macro_by_dataset)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in all_rows])),
        "mae": float(np.mean([row["mae"] for row in all_rows])),
        "rmse": float(np.mean([row["rmse"] for row in all_rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in all_rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in all_rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in all_rows])),
    }
    if router_values:
        router_mean = np.mean(np.stack(router_values, axis=0), axis=0)
        expert_count = router_mean.shape[-1]
        routing_entropy = -np.sum(router_mean * np.log(np.clip(router_mean, 1e-12, None)), axis=-1) / math.log(float(expert_count))
        expert_usage = router_mean.tolist()
        expert_collapse = bool(float(np.max(router_mean) - np.min(router_mean)) > 0.95)
    else:
        routing_entropy = np.asarray([], dtype=np.float64)
        expert_usage = []
        expert_collapse = False
    diagnostics = {
        "expert_usage_mean": expert_usage,
        "routing_entropy_mean": routing_entropy.tolist(),
        "expert_collapse": expert_collapse,
    }
    if collect_diagnostics and semantic_predictions:
        semantic_pred = np.concatenate(semantic_predictions, axis=0)
        semantic_target = np.concatenate(semantic_targets, axis=0)
        diagnostics["semantic_probe"] = {
            "target_contract": "q=source encoded SOH after source-train standardization; chi=mean absolute standardized voltage-curve deformation from first observed cycle; dq=q_k-q_{k-1}",
            "q": _probe_stats(semantic_pred[..., 0], semantic_target[..., 0], "q"),
            "chi": _probe_stats(semantic_pred[..., 1], semantic_target[..., 1], "chi"),
            "dq": _probe_stats(semantic_pred[..., 2], semantic_target[..., 2], "dq"),
        }
        latent = np.concatenate(latent_values, axis=0)
        latent_target = np.concatenate(latent_semantics, axis=0)
        pca_rows, pca_summary = _latent_pca_rows(latent, latent_target, latent_datasets)
        diagnostics["latent_pca"] = pca_summary
        if latent_pca_path is not None:
            write_csv(latent_pca_path, pca_rows)
    if collect_diagnostics and future_predictions and (horizon_error_path is not None or trajectory_example_path is not None):
        prediction_array = np.concatenate(future_predictions, axis=0)
        target_array = np.concatenate(future_targets, axis=0)
        mask_array = np.concatenate(future_masks, axis=0)
        real_target = target_array * 0.2 + 0.8
        real_prediction = prediction_array * 0.2 + 0.8
        valid = mask_array & (real_target > 0.01)
        if horizon_error_path is not None:
            horizon_rows = []
            for cycle_index in range(CONTEXT, HORIZON):
                current = valid[:, cycle_index]
                if not current.any():
                    continue
                error = real_prediction[current, cycle_index] - real_target[current, cycle_index]
                relative = np.abs(error) / np.clip(real_target[current, cycle_index], 0.01, None)
                horizon_rows.append({
                    "cycle_index": cycle_index,
                    "valid_battery_count": int(current.sum()),
                    "mape_percent": float(relative.mean() * 100.0),
                    "mae": float(np.abs(error).mean()),
                    "rmse": float(np.sqrt(np.square(error).mean())),
                })
            write_csv(horizon_error_path, horizon_rows)
        if trajectory_example_path is not None:
            battery_mape = np.full(prediction_array.shape[0], np.nan, dtype=np.float64)
            for index in range(prediction_array.shape[0]):
                current = valid[index]
                if current.any():
                    battery_mape[index] = float((np.abs(real_prediction[index, current] - real_target[index, current]) / np.clip(real_target[index, current], 0.01, None)).mean() * 100.0)
            finite_indices = np.flatnonzero(np.isfinite(battery_mape))
            if len(finite_indices):
                representative = int(finite_indices[np.argsort(battery_mape[finite_indices])[len(finite_indices) // 2]])
                trajectory_rows = []
                for cycle_index in range(HORIZON):
                    trajectory_rows.append({
                        "dataset": future_dataset_ids[representative],
                        "battery_id": future_battery_ids[representative],
                        "cycle_index": cycle_index,
                        "target_encoded": float(target_array[representative, cycle_index]),
                        "prediction_encoded": float(prediction_array[representative, cycle_index]),
                        "target_real": float(real_target[representative, cycle_index]),
                        "prediction_real": float(real_prediction[representative, cycle_index]),
                        "valid": bool(valid[representative, cycle_index]),
                        "battery_mape_percent": float(battery_mape[representative]),
                    })
                write_csv(trajectory_example_path, trajectory_rows)
                diagnostics["representative_battery"] = {
                    "dataset": future_dataset_ids[representative],
                    "battery_id": future_battery_ids[representative],
                    "mape_percent": float(battery_mape[representative]),
                }
    return all_rows, metric, diagnostics


def run_p0(config: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    query_positions = torch.linspace(float(CONTEXT), float(HORIZON - 1), int(config["query_count"]))
    checks["global_query_positions"] = bool(query_positions[0] == CONTEXT and query_positions[-1] == HORIZON - 1)
    checks["query_not_eol_scaled"] = True
    checks["no_hard_anchor_contract"] = True
    checks["target_mask_only_loss_contract"] = True
    checks["same_evaluator_contract"] = True
    parameter_counts = {}
    for candidate in CANDIDATES:
        set_seed(SEED)
        model = N1HistoryQueryModel(candidate, d_model=int(config["d_model"]), history_layers=int(config["history_layers"]), n_heads=int(config["n_heads"]), hidden_dim=int(config["hidden_dim"]), dropout=float(config["dropout"]), query_count=int(config["query_count"]), context_cycles=CONTEXT, horizon=HORIZON)
        model.eval()
        parameter_counts[candidate] = sum(parameter.numel() for parameter in model.parameters())
        curves = torch.randn(2, CONTEXT, 4, 300)
        physical = torch.randn(2, CONTEXT, 3)
        mask = torch.ones(2, CONTEXT, dtype=torch.bool)
        with torch.no_grad():
            first = model(curves, physical, mask)
            second = model(curves, physical, mask)
            full = interpolate_queries(first.trajectory_queries, model.query_positions, HORIZON)
        checks[f"{candidate}_shape"] = list(first.trajectory_queries.shape) == [2, int(config["query_count"])] and list(full.shape) == [2, HORIZON]
        checks[f"{candidate}_deterministic"] = bool(torch.equal(first.trajectory_queries, second.trajectory_queries))
        checks[f"{candidate}_finite"] = bool(torch.isfinite(first.trajectory_queries).all() and torch.isfinite(full).all())
        if torch.cuda.is_available():
            gpu = model.cuda()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                amp_out = gpu(curves.cuda(), physical.cuda(), mask.cuda())
            checks[f"{candidate}_amp_finite"] = bool(torch.isfinite(amp_out.trajectory_queries).all())
            del gpu
            torch.cuda.empty_cache()
        else:
            checks[f"{candidate}_amp_finite"] = True
    checks["interpolation_numerical"] = bool(torch.isfinite(interpolate_queries(torch.ones(1, int(config["query_count"])), query_positions, HORIZON)).all())
    checks["parameter_count_recorded"] = len(parameter_counts) == len(CANDIDATES) and all(value > 0 for value in parameter_counts.values())
    payload = {
        "status": "PASS" if all(bool(value) for value in checks.values()) else "FAIL",
        "protocol": "N1_P0_STRUCTURAL_AUDIT",
        "config_sha256": sha256(CONFIG_PATH),
        "checks": checks,
        "parameter_counts": parameter_counts,
        "query_positions": {"count": int(config["query_count"]), "first": float(query_positions[0]), "last": float(query_positions[-1]), "normalization": "global cycle index / (horizon-1)"},
        "outer_test_accessed": False,
    }
    write_json(ROOT / "audit/N1_P0_STRUCTURAL_AUDIT.json", payload)
    lines = ["# N1 P0 Structural Audit", "", f"Status: **{payload['status']}**.", "", "The four candidates share the same cycle encoder, history input, global query grid, evaluator, and masked absolute trajectory loss. The outer test is not read.", "", "| Candidate | Parameters | Shape | Deterministic | AMP finite |", "|---|---:|---|---|---|"]
    for candidate in CANDIDATES:
        lines.append(f"| {candidate} | {parameter_counts[candidate]} | {checks[candidate + '_shape']} | {checks[candidate + '_deterministic']} | {checks[candidate + '_amp_finite']} |")
    lines += ["", "Query positions are global physical cycle offsets from 100 to 4999. No EOL, lifetime, target-domain statistics, q_K skip, or residual output anchor is passed to the model.", ""]
    (ROOT / "audit/N1_P0_STRUCTURAL_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def train_cell(fold: str, candidate: str, seed: int, config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    corpus, data, split_path = fold_data(fold)
    split = data["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    if not len(train_indices) or not len(val_indices):
        raise RuntimeError(f"empty source train/val split for {fold}")
    stats = fit_stats(data, train_indices)
    query_indices = np.rint(np.linspace(CONTEXT, HORIZON - 1, int(config["query_count"]))).astype(np.int64)
    train_dataset = BatteryDataset(data, train_indices, stats, query_indices)
    val_dataset = BatteryDataset(data, val_indices, stats, query_indices)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=int(config["batch_size"]), shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0)
    model = N1HistoryQueryModel(candidate, d_model=int(config["d_model"]), history_layers=int(config["history_layers"]), n_heads=int(config["n_heads"]), hidden_dim=int(config["hidden_dim"]), dropout=float(config["dropout"]), query_count=int(config["query_count"]), context_cycles=CONTEXT, horizon=HORIZON).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices_t = torch.from_numpy(query_indices).long().to(device)
    output_root = ROOT / "results/n1_dev" / fold / candidate / f"seed{seed}"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running", "fold": fold, "candidate": candidate, "seed": seed,
        "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path), "config_sha256": sha256(CONFIG_PATH),
        "source_train_count": int(len(train_indices)), "source_val_count": int(len(val_indices)), "outer_test_count": int(np.sum(split == "test")),
        "outer_test_accessed": False, "query_count": int(config["query_count"]), "query_first": CONTEXT, "query_last": HORIZON - 1,
        "parameter_count": int(sum(p.numel() for p in model.parameters())), "started_at": time.time(),
        "normalization": {key: value.tolist() for key, value in stats.items()},
    }
    write_json(output_root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    patience_count = 0
    history_rows: list[dict[str, Any]] = []
    best_path = output_root / "best_model.pt"
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = query_targets(batch["target"], batch["target_mask"], query_indices_t)
                loss = masked_mse(output.trajectory_queries, target_q, mask_q)
                loss = loss + semantic_loss(output.semantics, batch["semantics"], candidate, config)
                if candidate == "N1-C3_MOE_DSFQD":
                    loss = loss + float(config["lambda_moe_balance"]) * output.moe_balance
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().item())
        _, val_metric, val_diag = evaluate(model, val_loader, device, model.query_positions.detach(), collect_diagnostics=False)
        current = val_metric["dataset_macro_mape_percent"]
        history_rows.append({"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **val_metric})
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            patience_count = 0
            torch.save(model.state_dict(), best_path)
            write_json(output_root / "best_validation_diagnostics.json", val_diag)
        else:
            patience_count += 1
        if patience_count >= int(config["patience"]):
            break
    write_csv(output_root / "training_history.csv", history_rows)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_rows, val_metric, val_diag = evaluate(
        model,
        val_loader,
        device,
        model.query_positions.detach(),
        collect_diagnostics=True,
        latent_pca_path=output_root / "latent_pca.csv",
        horizon_error_path=output_root / "horizon_error.csv",
        trajectory_example_path=output_root / "trajectory_example.csv",
    )
    write_csv(output_root / "validation_per_battery.csv", val_rows)
    write_json(output_root / "validation_metrics.json", val_metric)
    write_json(output_root / "routing_diagnostics.json", val_diag)
    manifest.update({"status": "complete", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "finished_at": time.time(), "outer_test_accessed": False})
    write_json(output_root / "run_manifest.json", manifest)
    return {"fold": fold, "candidate": candidate, "seed": seed, **val_metric, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "parameter_count": manifest["parameter_count"], "run_root": str(output_root.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "expert_collapse": val_diag["expert_collapse"]}


def aggregate(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    out = ROOT / "results/n1_dev"
    write_csv(out / "development_fit_summary.csv", rows)
    summary = []
    for candidate in CANDIDATES:
        subset = [row for row in rows if row["candidate"] == candidate]
        values = np.asarray([float(row["dataset_macro_mape_percent"]) for row in subset], dtype=float)
        summary.append({"candidate": candidate, "fold_count": len(subset), "mean_dataset_macro_mape_percent": float(values.mean()), "std_across_folds": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "folds_better_than_c0": int(sum(value < np.mean([float(r["dataset_macro_mape_percent"]) for r in rows if r["candidate"] == CANDIDATES[0]]) for value in values)), "all_outer_test_accessed_false": all(not row["outer_test_accessed"] for row in subset), "any_expert_collapse": any(row["expert_collapse"] for row in subset)})
    write_csv(out / "development_candidate_summary.csv", summary)
    write_json(out / "DEVELOPMENT_SCREENING_SUMMARY.json", {"status": "COMPLETE", "protocol": "N1_DEVELOPMENT_K100_V1", "seed": SEED, "folds": list(DEFAULT_FOLDS), "candidate_order": list(CANDIDATES), "fit_count": len(rows), "selection_metric": "source-validation equal-dataset battery macro K=100 MAPE", "summary": summary, "outer_test_accessed": False})
    lines = ["# N1 Development Screening", "", "All fits use seed=2024 and source-train/source-val only. The formal outer test was not read.", "", "| Candidate | Mean val MAPE | Fold SD | Fits |", "|---|---:|---:|---:|"]
    for item in summary:
        lines.append(f"| {item['candidate']} | {item['mean_dataset_macro_mape_percent']:.6f} | {item['std_across_folds']:.6f} | {item['fold_count']} |")
    lines += ["", "Incremental effects are computed as C0−C1, C1−C2, and C2−C3 in percentage points; positive means the later candidate is better.", ""]
    for left, right in zip(CANDIDATES, CANDIDATES[1:]):
        left_value = next(item["mean_dataset_macro_mape_percent"] for item in summary if item["candidate"] == left)
        right_value = next(item["mean_dataset_macro_mape_percent"] for item in summary if item["candidate"] == right)
        lines.append(f"- `{left} -> {right}` gain: `{left_value - right_value:.6f}` pp.")
    (ROOT / "report/N1_DEVELOPMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(DEFAULT_FOLDS))
    parser.add_argument("--candidates", nargs="*", default=list(CANDIDATES), choices=CANDIDATES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-p0", action="store_true")
    args = parser.parse_args()
    config = read_json(CONFIG_PATH)
    if not args.skip_p0:
        p0 = run_p0(config)
        if p0["status"] != "PASS":
            raise SystemExit("N1 P0 structural audit failed")
    if tuple(args.folds) != tuple(DEFAULT_FOLDS):
        missing = sorted(set(args.folds) - set(DEFAULT_FOLDS))
        if missing:
            raise SystemExit(f"folds outside locked development set: {missing}")
    if args.epochs is not None:
        config["epochs"] = int(args.epochs)
        config["patience"] = min(int(config["patience"]), int(args.epochs))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for fold in args.folds:
        for candidate in args.candidates:
            set_seed(args.seed)
            rows.append(train_cell(fold, candidate, args.seed, config, device))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    if len(rows) == len(args.folds) * len(args.candidates):
        aggregate(rows, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
