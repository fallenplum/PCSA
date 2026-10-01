"""Run B5 P2 matched development screening for one fold and one locked init.

The script intentionally requires --skip-test. It follows the B0 training
contract, adds only the prompt-defined trainable spline basis, and keeps all
outer-test rows sealed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.predictive_subspace.predictive_factorization import CONTROL_POINTS, HMAX, K, RANK, sha256, summarize_subspace
from src.analysis.predictive_subspace.spline_basis import build_cubic_spline_matrix
from src.analysis.target_geometry.geometry_metrics import fit_coefficients
from src.models.b5_pafsd import PredictabilityAlignedFunctionalDecoder


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
INITS = ("init1_b4_projection", "init2_deterministic_random")
SEED = 2024
PROTOCOL = "B5_PAFSD_V1_P2"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts" / "no_lora" / "seed42"
B0_ROOT = ROOT / "results" / "rde_b1_dev" / "B0"
B4_ROOT = ROOT / "results" / "b4_lrfd_dev" / "B4"
B4_GEOMETRY_ROOT = ROOT / "results" / "b4_target_geometry"
P1_ROOT = ROOT / "results" / "b5_predictive_subspace"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", required=True)
    parser.add_argument("--p1-fold-root", required=True)
    parser.add_argument("--mean-residual-path", default="")
    parser.add_argument("--b4-basis-path", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--init", choices=INITS, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--trajectory-baseline", choices=("none", "last_soh"), default="last_soh")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--selection-metric", default="context_100_mape_percent")
    parser.add_argument("--amp", choices=("on", "off"), default="on")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--deterministic-strict", action="store_true")
    return parser.parse_args()


def configure_deterministic_strict() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return sha256_bytes(f"{array.dtype.str}|{array.shape}".encode() + b"\0" + array.tobytes())


def state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")


class PrefixDataset(Dataset):
    """B0 prefix expansion and target-mask contract."""

    def __init__(self, battery_indices, features, cycle_mask, trajectory, trajectory_mask, soh_input):
        self.battery_indices = battery_indices
        self.features = features
        self.cycle_mask = cycle_mask
        self.trajectory = trajectory
        self.trajectory_mask = trajectory_mask
        self.soh_input = soh_input

    def __len__(self) -> int:
        return len(self.battery_indices) * K

    def __getitem__(self, index: int):
        local_battery = index // K
        context = index % K + 1
        battery = int(self.battery_indices[local_battery])
        prefix_mask = self.cycle_mask[battery].copy()
        prefix_mask[context:] = False
        stored_target_mask = self.trajectory_mask[battery]
        valid_target_indices = np.flatnonzero(stored_target_mask)
        if not len(valid_target_indices):
            raise ValueError(f"battery {battery} has no valid target")
        eol_cycle = int(valid_target_indices[-1]) + 1
        target_mask = np.zeros_like(stored_target_mask)
        if context < eol_cycle:
            target_mask[context:eol_cycle] = True
        return (
            torch.from_numpy(self.features[battery]),
            torch.from_numpy(prefix_mask),
            torch.from_numpy(self.trajectory[battery]),
            torch.from_numpy(target_mask),
            torch.tensor(self.soh_input[battery, context - 1], dtype=torch.float32),
            torch.tensor(index, dtype=torch.long),
        )


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f32 = mask.to(dtype=torch.float32)
    return ((prediction.float() - target.float()).square() * mask_f32).sum() / mask_f32.sum().clamp_min(1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool) -> dict[str, float]:
    model.eval()
    total_abs = total_sq = total_pct = total_norm_sq = 0.0
    count = 0
    context_sum: dict[int, float] = {}
    context_count: dict[int, int] = {}
    with torch.no_grad():
        for features, cycle_mask, target, target_mask, baseline, _ in loader:
            features = features.to(device, non_blocking=True)
            cycle_mask = cycle_mask.to(device, non_blocking=True).bool()
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(features, cycle_mask, trajectory_baseline=(baseline if model.use_trajectory_baseline else None))
            valid_prediction = prediction.float()[target_mask]
            valid_target = target.float()[target_mask]
            difference = (valid_prediction - valid_target) * 0.2
            target_real = valid_target * 0.2 + 0.8
            total_norm_sq += float((valid_prediction - valid_target).square().sum())
            total_abs += float(difference.abs().sum())
            total_sq += float(difference.square().sum())
            total_pct += float((difference.abs() / target_real.clamp_min(0.01)).sum())
            count += int(valid_target.numel())
            context_cycle = target_mask.float().argmax(dim=1)
            for context_zero in context_cycle.unique():
                group = context_cycle == context_zero
                values = ((prediction.float() - target.float()) * 0.2).abs()[group]
                values = values[target_mask[group]]
                target_values = target.float()[group][target_mask[group]]
                values = values / (target_values * 0.2 + 0.8).clamp_min(0.01)
                context = int(context_zero)
                context_sum[context] = context_sum.get(context, 0.0) + float(values.sum())
                context_count[context] = context_count.get(context, 0) + int(values.numel())
    return {
        "loss": total_norm_sq / max(1, count),
        "mape_percent": 100.0 * total_pct / max(1, count),
        "mae": total_abs / max(1, count),
        "rmse": math.sqrt(total_sq / max(1, count)),
        **{
            f"context_{context}_mape_percent": 100.0 * value / max(1, context_count[context])
            for context, value in context_sum.items()
        },
    }


def evaluate_mean_basis(mean_residual: np.ndarray, loader: DataLoader, device: torch.device) -> dict[str, float]:
    total_abs = total_sq = total_pct = total_norm_sq = 0.0
    count = 0
    mean_tensor = torch.from_numpy(mean_residual.astype(np.float32)).to(device)
    with torch.no_grad():
        for _features, _cycle_mask, target, target_mask, baseline, _ in loader:
            target = target.to(device).float()
            target_mask = target_mask.to(device).bool()
            baseline = baseline.to(device).float()
            prediction = mean_tensor.unsqueeze(0) + baseline.unsqueeze(1)
            valid_prediction = prediction[target_mask]
            valid_target = target[target_mask]
            difference = (valid_prediction - valid_target) * 0.2
            target_real = valid_target * 0.2 + 0.8
            total_norm_sq += float((valid_prediction - valid_target).square().sum())
            total_abs += float(difference.abs().sum())
            total_sq += float(difference.square().sum())
            total_pct += float((difference.abs() / target_real.clamp_min(0.01)).sum())
            count += int(valid_target.numel())
    return {
        "loss": total_norm_sq / max(1, count),
        "mape_percent": 100.0 * total_pct / max(1, count),
        "mae": total_abs / max(1, count),
        "rmse": math.sqrt(total_sq / max(1, count)),
    }


def collect_diagnostics(
    model: PredictabilityAlignedFunctionalDecoder,
    loader: DataLoader,
    mean_residual: np.ndarray,
    b4_basis: np.ndarray,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, Any]:
    model.eval()
    predicted_chunks: list[np.ndarray] = []
    all_prediction_chunks: list[np.ndarray] = []
    horizon_abs = np.zeros(HMAX, dtype=np.float64)
    horizon_count = np.zeros(HMAX, dtype=np.int64)
    per_battery: list[dict[str, Any]] = []
    with torch.no_grad():
        for features, cycle_mask, target, target_mask, baseline, sample_index in loader:
            features = features.to(device, non_blocking=True)
            cycle_mask = cycle_mask.to(device, non_blocking=True).bool()
            target_device = target.to(device, non_blocking=True).float()
            target_mask_device = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                coefficients = model.predict_coefficients(features, cycle_mask).float()
                prediction = model(features, cycle_mask, trajectory_baseline=(baseline if model.use_trajectory_baseline else None)).float()
            predicted_chunks.append(coefficients.cpu().numpy())
            all_prediction_chunks.append(prediction.cpu().numpy())
            errors = ((prediction - target_device) * 0.2).abs().cpu().numpy()
            masks = target_mask_device.cpu().numpy().astype(bool)
            for row, sample in enumerate(sample_index.cpu().numpy()):
                local_battery = int(sample) // K
                valid = masks[row]
                horizon_abs[valid] += errors[row, valid]
                horizon_count[valid] += 1
                valid_target = target_device[row].cpu().numpy()[valid]
                valid_pred = prediction[row].cpu().numpy()[valid]
                denom = np.maximum(valid_target * 0.2 + 0.8, 0.01)
                per_battery.append(
                    {
                        "local_validation_battery": local_battery,
                        "mape_percent": float(100.0 * np.mean(np.abs((valid_pred - valid_target) * 0.2) / denom)),
                        "valid_points": int(valid.sum()),
                    }
                )
    predicted = np.concatenate(predicted_chunks, axis=0)
    predictions = np.concatenate(all_prediction_chunks, axis=0)
    basis = model.basis_functions().detach().cpu().numpy().astype(np.float32)
    oracle_coefficients = []
    for row_prediction, row_mask in zip(predictions - np.asarray([0.0]), np.zeros((0, HMAX), dtype=bool)):
        del row_prediction, row_mask
    # The context-100 loader is ordered by validation battery; recover oracle
    # coefficients from its first (and only) row per battery below in caller.
    return {
        "predicted_coefficients": predicted,
        "predictions": predictions,
        "basis": basis,
        "horizon_mae_actual_soh": np.divide(horizon_abs, horizon_count, out=np.zeros_like(horizon_abs), where=horizon_count > 0),
        "horizon_count": horizon_count,
        "per_battery": per_battery,
        "scope": "validation_context100_coefficient_diagnostics",
        "oracle_scope": "ORACLE_TARGET_SPACE_ONLY_NOT_DEPLOYMENT_INPUT",
        "subspace_vs_b4": summarize_subspace(b4_basis, basis),
    }


def add_oracle_diagnostics(
    diagnostics: dict[str, Any],
    loader: DataLoader,
    val_trajectory: np.ndarray,
    val_mask: np.ndarray,
    val_anchor: np.ndarray,
    mean_residual: np.ndarray,
    basis: np.ndarray,
) -> None:
    oracle = fit_coefficients(
        val_trajectory - val_anchor[:, None],
        val_mask,
        mean_residual,
        basis,
        ridge=1e-6,
    ).astype(np.float32)
    predicted = diagnostics["predicted_coefficients"]
    pearson: list[float] = []
    spearman: list[float] = []
    for index in range(RANK):
        if np.std(predicted[:, index]) == 0 or np.std(oracle[:, index]) == 0:
            pearson.append(float("nan"))
            spearman.append(float("nan"))
        else:
            pearson.append(float(pearsonr(predicted[:, index], oracle[:, index]).statistic))
            spearman.append(float(spearmanr(predicted[:, index], oracle[:, index]).statistic))
    diagnostics["oracle_coefficients"] = oracle
    diagnostics["pearson_by_coefficient"] = pearson
    diagnostics["spearman_by_coefficient"] = spearman
    diagnostics["predictable_coefficient_count_pearson_ge_0_3"] = int(sum(np.isfinite(pearson) & (np.asarray(pearson) >= 0.3)))
    diagnostics["predictable_coefficient_count_spearman_ge_0_3"] = int(sum(np.isfinite(spearman) & (np.asarray(spearman) >= 0.3)))


def main() -> int:
    args = parse_args()
    if args.seed != SEED or args.fold not in FOLDS:
        raise SystemExit("B5 P2 locks folds HUST/ISU_ILCC/RWTH/MATR and seed=2024")
    if args.init not in INITS:
        raise SystemExit("unknown B5 initialization")
    if not args.skip_test:
        raise SystemExit("B5 P2 requires --skip-test so outer test stays sealed")
    if args.deterministic_strict:
        configure_deterministic_strict()
    set_seed(args.seed)
    feature_path = Path(args.feature_path).resolve()
    p1_fold_root = Path(args.p1_fold_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    data = np.load(feature_path, allow_pickle=False)
    features = data["moirai_cycle_features"]
    split = data["split"]
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    trajectory = data["soh_trajectory"].astype(np.float32)
    trajectory_mask = data["trajectory_mask"].astype(bool)
    soh_input = data["soh_input"].astype(np.float32)
    train_dataset = PrefixDataset(train_indices, features, cycle_mask, trajectory, trajectory_mask, soh_input)
    val_dataset = PrefixDataset(val_indices, features, cycle_mask, trajectory, trajectory_mask, soh_input)
    val_context100_indices = np.arange(len(val_dataset) // K, dtype=np.int64) * K + (K - 1)
    generator = torch.Generator().manual_seed(SEED)
    loaders = {
        "train": DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0),
        "val": DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0),
        "val_context100": DataLoader(
            Subset(val_dataset, val_context100_indices.tolist()),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        ),
    }

    mean_residual_path = Path(args.mean_residual_path).resolve() if args.mean_residual_path else B4_GEOMETRY_ROOT / args.fold / "mean_residual.npy"
    b4_basis_path = Path(args.b4_basis_path).resolve() if args.b4_basis_path else B4_GEOMETRY_ROOT / args.fold / "basis.npy"
    mean_residual = np.load(mean_residual_path).astype(np.float32)
    b4_basis = np.load(b4_basis_path).astype(np.float32)
    p1_arrays = np.load(p1_fold_root / "p1_arrays.npz", allow_pickle=False)
    spline_matrix = torch.from_numpy(build_cubic_spline_matrix(HMAX, CONTROL_POINTS))
    controls_key = "init1_controls" if args.init == "init1_b4_projection" else "init2_controls"
    if controls_key in p1_arrays.files:
        controls = p1_arrays[controls_key].astype(np.float32)
    else:
        basis_key = "init1_basis" if args.init == "init1_b4_projection" else "init2_basis"
        controls = np.linalg.lstsq(
            spline_matrix.numpy().astype(np.float64),
            p1_arrays[basis_key].astype(np.float64).T,
            rcond=None,
        )[0].T.astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PredictabilityAlignedFunctionalDecoder(
        moirai_dim=features.shape[-1],
        spline_matrix=spline_matrix,
        hidden_dim=128,
        horizon=HMAX,
        rank=RANK,
        temporal_layers=2,
        n_heads=4,
        dropout=args.dropout,
        mean_residual=torch.from_numpy(mean_residual),
    ).to(device)
    model.functional_basis.control_points.data.copy_(torch.from_numpy(controls).to(device))
    model.use_trajectory_baseline = args.trajectory_baseline == "last_soh"
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable_count > 550000:
        raise RuntimeError(f"B5 trainable parameter target exceeded: {trainable_count}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    amp_enabled = device.type == "cuda" and args.amp == "on"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    fingerprint_path = output_root / "training_fingerprint.json"
    rng = torch.get_rng_state().numpy().tobytes()
    fingerprint = {
        "protocol": PROTOCOL,
        "seed": SEED,
        "fold": args.fold,
        "init": args.init,
        "amp": args.amp,
        "deterministic_strict": args.deterministic_strict,
        "basis_init": "p1_source_train_only",
        "initial_state_hash": state_sha256(model),
        "initial_rng_hash": sha256_bytes(rng),
    }
    write_json(fingerprint_path, fingerprint)
    manifest = {
        "status": "running",
        "protocol": PROTOCOL,
        "fold": args.fold,
        "seed": SEED,
        "init": args.init,
        "feature_sha256": sha256(feature_path),
        "p1_fold_root": str(p1_fold_root),
        "basis_parameterization": "trainable_absolute_horizon_cubic_bspline",
        "basis_rank": RANK,
        "control_points": CONTROL_POINTS,
        "basis_joint_finetune": True,
        "basis_scope": "source_train_p1_initialization",
        "mean_residual_path": str(mean_residual_path),
        "b4_basis_path": str(b4_basis_path),
        "train_count": len(train_indices),
        "validation_count": len(val_indices),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_model_parameters": trainable_count,
        "selection_metric": args.selection_metric,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "epochs": args.epochs,
        "patience": args.patience,
        "dropout": args.dropout,
        "trajectory_baseline": args.trajectory_baseline,
        "amp": args.amp,
        "orth_weight": 1e-3,
        "smooth_weight": 1e-4,
        "outer_test": "sealed",
        "oracle_coefficients_used_for_training": False,
    }
    write_json(output_root / "run_manifest.json", manifest)

    best_value = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    stale = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    epoch_seconds: list[float] = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_sum = 0.0
        train_batches = 0
        for batch_features, batch_mask, target, target_mask, baseline, _ in loaders["train"]:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True).bool()
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(batch_features, batch_mask, trajectory_baseline=(baseline if model.use_trajectory_baseline else None))
            trajectory_loss = masked_mse(prediction, target, target_mask)
            basis = model.basis_functions().float()
            identity = torch.eye(RANK, dtype=torch.float32, device=device)
            orth_loss = (basis @ basis.T - identity).square().sum()
            smooth_loss = torch.diff(basis, n=2, dim=1).square().mean()
            loss = trajectory_loss + 1e-3 * orth_loss + 1e-4 * smooth_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite B5 loss at epoch {epoch}")
            if fingerprint.get("first_forward_loss") is None:
                fingerprint["first_forward_loss"] = float(loss.detach().cpu())
                fingerprint["first_forward_prediction_hash"] = tensor_sha256(prediction)
                write_json(fingerprint_path, fingerprint)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.detach().cpu())
            train_batches += 1
        metrics = evaluate(model, loaders["val_context100"], device, amp_enabled)
        epoch_seconds.append(time.perf_counter() - epoch_start)
        row = {
            "epoch": epoch,
            "train_loss": train_sum / max(1, train_batches),
            **{f"val_{key}": value for key, value in metrics.items()},
            "seconds": epoch_seconds[-1],
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        selection = float(metrics[args.selection_metric])
        if selection < best_value:
            best_value = selection
            best_epoch = epoch
            best_metrics = dict(metrics)
            stale = 0
            torch.save(model.state_dict(), output_root / "best_model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break

    history_fields = sorted({key for row in history for key in row})
    with (output_root / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(history)
    model.load_state_dict(torch.load(output_root / "best_model.pt", map_location=device, weights_only=True))
    full_val = evaluate(model, loaders["val"], device, amp_enabled)
    mean_metrics = evaluate_mean_basis(mean_residual, loaders["val_context100"], device)
    diagnostics = collect_diagnostics(model, loaders["val_context100"], mean_residual, b4_basis, device, amp_enabled)
    val_target = trajectory[val_indices]
    val_mask = trajectory_mask[val_indices]
    val_anchor = soh_input[val_indices, K - 1]
    add_oracle_diagnostics(
        diagnostics,
        loaders["val_context100"],
        val_target,
        val_mask,
        val_anchor,
        mean_residual,
        diagnostics["basis"],
    )
    diagnostic_arrays = {
        key: diagnostics.pop(key)
        for key in (
            "predicted_coefficients",
            "oracle_coefficients",
            "predictions",
            "basis",
            "horizon_mae_actual_soh",
            "horizon_count",
        )
    }
    np.savez_compressed(output_root / "diagnostics_arrays.npz", **diagnostic_arrays)
    write_json(output_root / "diagnostics.json", diagnostics)
    write_json(output_root / "mean_control_summary.json", mean_metrics)
    with (output_root / "per_battery_validation_mape.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["local_validation_battery", "b5_mape_percent"])
        for item in diagnostics["per_battery"]:
            writer.writerow([item["local_validation_battery"], item["mape_percent"]])

    summary = {
        "model": "b5_pafsd_rank8",
        "protocol": PROTOCOL,
        "fold": args.fold,
        "seed": SEED,
        "init": args.init,
        "rank": RANK,
        "control_points": CONTROL_POINTS,
        "basis_parameterization": "trainable_absolute_horizon_cubic_bspline",
        "basis_joint_finetune": True,
        "basis_scope": "source_train_p1_initialization",
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "val_mape_percent": full_val.get("mape_percent"),
        "val_k100_mape_percent": best_metrics.get("context_100_mape_percent"),
        "val_k10_mape_percent": full_val.get("context_10_mape_percent"),
        "val_k25_mape_percent": full_val.get("context_25_mape_percent"),
        "val_k50_mape_percent": full_val.get("context_50_mape_percent"),
        "val_mae": full_val.get("mae"),
        "val_rmse": full_val.get("rmse"),
        "val_k100_battery_equal_mape_percent": float(np.mean([item["mape_percent"] for item in diagnostics["per_battery"]])),
        "mean_control_val_k100_mape_percent": mean_metrics.get("mape_percent"),
        "train_loss_at_best": next((row["train_loss"] for row in history if row["epoch"] == best_epoch), None),
        "test_status": "sealed_not_evaluated",
        "outer_test": "sealed",
        "test_metrics": None,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_model_parameters": trainable_count,
        "b0_trainable_model_parameters": 493824,
        "delta_trainable_parameters": trainable_count - 493824,
        "seconds": time.perf_counter() - started,
        "seconds_per_epoch_mean": float(np.mean(epoch_seconds)),
        "minutes_fit": (time.perf_counter() - started) / 60.0,
        "peak_vram_mb": (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else None,
        "oracle_coefficients_used_for_training": False,
        "diagnostics": {
            "scope": diagnostics["scope"],
            "oracle_scope": diagnostics["oracle_scope"],
            "pearson_by_coefficient": diagnostics["pearson_by_coefficient"],
            "spearman_by_coefficient": diagnostics["spearman_by_coefficient"],
            "predictable_coefficient_count_pearson_ge_0_3": diagnostics["predictable_coefficient_count_pearson_ge_0_3"],
            "predictable_coefficient_count_spearman_ge_0_3": diagnostics["predictable_coefficient_count_spearman_ge_0_3"],
            "basis_subspace_vs_b4": diagnostics["subspace_vs_b4"],
        },
    }
    write_json(output_root / "summary.json", summary)
    manifest.update(status="complete", best_epoch=best_epoch, seconds=summary["seconds"], peak_vram_mb=summary["peak_vram_mb"])
    write_json(output_root / "run_manifest.json", manifest)
    fingerprint.update(final_state_hash=state_sha256(model), best_epoch=best_epoch, summary=summary)
    write_json(fingerprint_path, fingerprint)
    print(json.dumps(jsonable(summary), indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
