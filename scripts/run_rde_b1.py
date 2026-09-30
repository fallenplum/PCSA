"""Train one B1 RDE fit with validation-only checkpoint selection.

This runner mirrors the locked B0 training contract.  With ``--skip-test``
the outer split is never evaluated; formal evaluation is performed by the
separate one-shot evaluator after a validation lock has been written.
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
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.rde_b1 import RDEAnchoredTrajectoryModel, trainable_parameter_count  # noqa: E402


PROTOCOL = "B1_RDE_MOIRAI_ANCHOR_V1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trajectory-baseline", choices=("none", "last_soh"), required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--anchor-count", type=int, default=128)
    parser.add_argument("--temporal-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--selection-metric",
        choices=("mape_percent", "context_100_mape_percent"),
        default="context_100_mape_percent",
    )
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--deterministic-strict", action="store_true")
    parser.add_argument("--amp", choices=("on", "off"), default="on")
    parser.add_argument("--training-fingerprint-path", default="")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    header = f"{array.dtype.str}|{array.shape}".encode("utf-8")
    return sha256_bytes(header + b"\0" + array.tobytes())


def state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(module.state_dict().items()):
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RDEPrefixDataset(Dataset):
    def __init__(
        self,
        battery_indices: np.ndarray,
        moirai_features: np.ndarray,
        cycle_mask: np.ndarray,
        trajectory: np.ndarray,
        trajectory_mask: np.ndarray,
        soh_input: np.ndarray,
    ) -> None:
        self.battery_indices = battery_indices
        self.moirai_features = moirai_features
        self.cycle_mask = cycle_mask
        self.trajectory = trajectory
        self.trajectory_mask = trajectory_mask
        self.soh_input = soh_input

    def __len__(self) -> int:
        return len(self.battery_indices) * 100

    def __getitem__(self, index: int):
        local_battery = index // 100
        context = index % 100 + 1
        battery = int(self.battery_indices[local_battery])
        prefix_mask = self.cycle_mask[battery].copy()
        prefix_mask[context:] = False
        stored_target_mask = self.trajectory_mask[battery]
        valid_target_indices = np.flatnonzero(stored_target_mask)
        if not len(valid_target_indices):
            raise ValueError(f"Battery {battery} has no valid target")
        eol_cycle = int(valid_target_indices[-1]) + 1
        target_mask = np.zeros_like(stored_target_mask)
        if context < eol_cycle:
            target_mask[context:eol_cycle] = True
        return (
            torch.from_numpy(self.moirai_features[battery]),
            torch.from_numpy(prefix_mask),
            torch.from_numpy(self.trajectory[battery]),
            torch.from_numpy(target_mask),
            torch.tensor(self.soh_input[battery, context - 1], dtype=torch.float32),
            torch.tensor(index, dtype=torch.long),
        )


def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked loss with an explicit float32 denominator under AMP."""

    prediction_f32 = prediction.float()
    target_f32 = target.float()
    mask_f32 = mask.to(dtype=torch.float32)
    return ((prediction_f32 - target_f32).square() * mask_f32).sum() / mask_f32.sum().clamp_min(1.0)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
    model.eval()
    absolute_sum = 0.0
    squared_sum = 0.0
    percentage_sum = 0.0
    normalized_squared_sum = 0.0
    count = 0
    context_sum: dict[int, float] = {}
    context_count: dict[int, int] = {}
    with torch.no_grad():
        for moirai, cycle_mask, target, target_mask, baseline, _ in loader:
            moirai = moirai.to(device, non_blocking=True)
            cycle_mask = cycle_mask.to(device, non_blocking=True).bool()
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                prediction = model(
                    moirai,
                    cycle_mask,
                    trajectory_baseline=(baseline if model.use_trajectory_baseline else None),
                )
            prediction_f32 = prediction.float()
            target_f32 = target.float()
            valid_prediction = prediction_f32[target_mask]
            valid_target = target_f32[target_mask]
            difference = (valid_prediction - valid_target) * 0.2
            target_real = valid_target * 0.2 + 0.8
            normalized_squared_sum += float((valid_prediction - valid_target).square().sum())
            absolute_sum += float(difference.abs().sum())
            squared_sum += float(difference.square().sum())
            percentage_sum += float((difference.abs() / target_real.clamp_min(0.01)).sum())
            count += valid_target.numel()
            context_cycle = target_mask.float().argmax(dim=1)
            for context_zero in context_cycle.unique():
                context = int(context_zero)
                sample_mask = context_cycle == context_zero
                values = ((prediction_f32 - target_f32) * 0.2).abs()[sample_mask]
                values = values[target_mask[sample_mask]]
                target_values = target_f32[sample_mask][target_mask[sample_mask]]
                values = values / (target_values * 0.2 + 0.8).clamp_min(0.01)
                context_sum[context] = context_sum.get(context, 0.0) + float(values.sum())
                context_count[context] = context_count.get(context, 0) + values.numel()
    return {
        "loss": normalized_squared_sum / max(1, count),
        "mape_percent": 100.0 * percentage_sum / max(1, count),
        "mae": absolute_sum / max(1, count),
        "rmse": math.sqrt(squared_sum / max(1, count)),
        **{
            f"context_{context}_mape_percent": 100.0 * value / max(1, context_count[context])
            for context, value in context_sum.items()
        },
    }


def collect_diagnostics(
    model: RDEAnchoredTrajectoryModel,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    with torch.no_grad():
        for moirai, cycle_mask, _target, _target_mask, baseline, _ in loader:
            moirai = moirai.to(device, non_blocking=True)
            cycle_mask = cycle_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                _ = model(
                    moirai,
                    cycle_mask,
                    trajectory_baseline=(baseline if model.use_trajectory_baseline else None),
                )
            diagnostics = model.pop_diagnostics() or {}
            visible_weight = max(1.0, float(diagnostics.get("visible_count", 1.0)))
            for key, value in diagnostics.items():
                if key.startswith("valid_scale_count_") or key == "visible_count":
                    continue
                sums[key] = sums.get(key, 0.0) + value * visible_weight
                weights[key] = weights.get(key, 0.0) + visible_weight
    return {key: sums[key] / max(1e-12, weights[key]) for key in sorted(sums)}


def main() -> int:
    args = parse_args()
    if args.deterministic_strict:
        configure_deterministic_strict()
    set_seed(args.seed)
    feature_path = Path(args.feature_path).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    fingerprint_path = (
        Path(args.training_fingerprint_path).resolve()
        if args.training_fingerprint_path
        else None
    )
    if fingerprint_path is not None:
        fingerprint_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(feature_path, allow_pickle=False)
    feature_key = "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"
    split = data["split"]
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    test_indices = np.flatnonzero(split == "test")
    moirai_features = data[feature_key]
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    trajectory = data["soh_trajectory"].astype(np.float32)
    trajectory_mask = data["trajectory_mask"].astype(bool)
    soh_input = data["soh_input"].astype(np.float32)
    generator = torch.Generator().manual_seed(args.seed)
    train_dataset = RDEPrefixDataset(
        train_indices, moirai_features, cycle_mask, trajectory, trajectory_mask, soh_input
    )
    val_dataset = RDEPrefixDataset(
        val_indices, moirai_features, cycle_mask, trajectory, trajectory_mask, soh_input
    )
    test_dataset = RDEPrefixDataset(
        test_indices, moirai_features, cycle_mask, trajectory, trajectory_mask, soh_input
    )
    loaders = {
        "train": DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0),
        "val": DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0),
        "test": DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RDEAnchoredTrajectoryModel(
        moirai_dim=moirai_features.shape[-1],
        hidden_dim=args.hidden_dim,
        horizon=5000,
        anchor_count=args.anchor_count,
        temporal_layers=args.temporal_layers,
        n_heads=4,
        dropout=args.dropout,
        scale_attention_dim=32,
        eps=1e-5,
    ).to(device)
    model.use_trajectory_baseline = args.trajectory_baseline == "last_soh"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    amp_enabled = device.type == "cuda" and args.amp == "on"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    fingerprint: dict[str, Any] | None = None
    if fingerprint_path is not None:
        rng = torch.get_rng_state().numpy().tobytes()
        if torch.cuda.is_available():
            rng += b"".join(state.cpu().numpy().tobytes() for state in torch.cuda.get_rng_state_all())
        fingerprint = {
            "protocol": PROTOCOL,
            "seed": args.seed,
            "amp": args.amp,
            "deterministic_strict": bool(args.deterministic_strict),
            "initial_state_hash": state_sha256(model),
            "initial_rng_hash": sha256_bytes(rng),
            "first_forward_loss": None,
            "first_forward_prediction_hash": None,
        }
        fingerprint_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = trainable_parameter_count(model)
    if trainable_count > 750_000:
        raise RuntimeError(f"B1 parameter budget exceeded: {trainable_count}")
    manifest = {
        "status": "running",
        "protocol": PROTOCOL,
        "feature_path": str(feature_path),
        "feature_sha256": sha256(feature_path),
        "source_hashes": {
            "rde_model.py": sha256(PROJECT_ROOT / "src/models/rde_b1/model.py"),
            "runner.py": sha256(Path(__file__).resolve()),
        },
        "fold_split_counts": {"train": len(train_indices), "val": len(val_indices), "test": len(test_indices)},
        "prefix_samples": {"train": len(train_dataset), "val": len(val_dataset), "test": len(test_dataset)},
        "model_parameters": parameter_count,
        "trainable_model_parameters": trainable_count,
        "hidden_dim": args.hidden_dim,
        "anchor_count": args.anchor_count,
        "temporal_layers": args.temporal_layers,
        "temporal_heads": 4,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "patience": args.patience,
        "trajectory_baseline": args.trajectory_baseline,
        "anchor_source": "current_visible_soh" if args.trajectory_baseline == "last_soh" else None,
        "rde": {
            "scales": [1, 5, 20],
            "scale_attention_dim": 32,
            "prefix_normalization_eps": 1e-5,
            "position_embedding": "same_b0_after_rde_fusion",
            "fusion": "u=normalized_state+sigmoid(linear([state;dynamics]))*dynamics",
        },
        "inputs": ["frozen_moirai_cycle_features", "visible_cycle_mask", "current_visible_soh_anchor"],
        "forbidden_inputs": [
            "physical_descriptors", "CE_EE_handcrafted_descriptors", "old_ODS_state", "pattern_summary",
            "StagePyramid", "old_PCSA_latent_delta", "population_prior", "DualCoordinate_gate",
            "domain_id", "chemistry_id", "protocol_id", "manufacturer_metadata", "target_domain_metadata",
            "MMD", "DANN_GRL", "expert_bank", "router", "memory_prototype", "pseudo_unseen_meta_training",
            "auxiliary_loss", "Battery-LoRA",
        ],
        "selection_metric": args.selection_metric,
        "outer_test": "sealed" if args.skip_test else "not_sealed",
    }
    (output_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    best_value = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    stale = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        train_batches = 0
        for moirai, cycle_mask_batch, target, target_mask, baseline, _ in loaders["train"]:
            moirai = moirai.to(device, non_blocking=True)
            cycle_mask_batch = cycle_mask_batch.to(device, non_blocking=True).bool()
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(
                    moirai,
                    cycle_mask_batch,
                    trajectory_baseline=(baseline if model.use_trajectory_baseline else None),
                )
                loss = masked_mse(prediction, target, target_mask)
            if fingerprint is not None and epoch == 1 and train_batches == 0:
                fingerprint["first_forward_loss"] = float(loss.detach().cpu())
                fingerprint["first_forward_prediction_hash"] = tensor_sha256(prediction)
                fingerprint_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.detach().cpu())
            train_batches += 1
        metrics = evaluate(model, loaders["val"], device, amp_enabled)
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_sum / max(1, train_batches),
            **{f"val_{key}": value for key, value in metrics.items()},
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
    diagnostics = collect_diagnostics(model, loaders["val"], device, amp_enabled)
    (output_root / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    test_metrics: dict[str, float] | None = None
    if not args.skip_test:
        test_metrics = evaluate(model, loaders["test"], device, amp_enabled)
    summary = {
        "model": "rde_b1_anchored" if args.trajectory_baseline == "last_soh" else "rde_b1_absolute",
        "protocol": PROTOCOL,
        "seed": args.seed,
        "trajectory_baseline": args.trajectory_baseline,
        "anchor_source": "current_visible_soh" if args.trajectory_baseline == "last_soh" else None,
        "best_epoch": best_epoch,
        "total_epochs": len(history),
        "val_mape_percent": best_metrics.get("mape_percent"),
        "val_k10_mape_percent": best_metrics.get("context_10_mape_percent"),
        "val_k25_mape_percent": best_metrics.get("context_25_mape_percent"),
        "val_k50_mape_percent": best_metrics.get("context_50_mape_percent"),
        "val_k100_mape_percent": best_metrics.get("context_100_mape_percent"),
        "val_mae": best_metrics.get("mae"),
        "val_rmse": best_metrics.get("rmse"),
        "train_loss_at_best": next((row["train_loss"] for row in history if row["epoch"] == best_epoch), None),
        "test_status": "sealed_not_evaluated" if args.skip_test else "evaluated",
        "test_metrics": test_metrics,
        "model_parameters": parameter_count,
        "trainable_model_parameters": trainable_count,
        "outer_test": "sealed" if args.skip_test else "open",
        "diagnostics": diagnostics,
        "seconds": time.perf_counter() - started,
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest.update(status="complete", seconds=summary["seconds"], best_epoch=best_epoch)
    (output_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if fingerprint is not None:
        fingerprint["final_state_hash"] = state_sha256(model)
        fingerprint["best_epoch"] = best_epoch
        fingerprint["summary"] = summary
        fingerprint_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

