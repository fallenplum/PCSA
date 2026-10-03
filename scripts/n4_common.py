from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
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
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json, sha256, write_json
from src.models.n1_history_query import interpolate_queries
from src.models.n4_readout import build_n4_model

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
SIDE_MODULE_SEED = 3411
HORIZON = 5000
CONTEXT = 100
QUERY_COUNT = 128
VARIANTS = ("N4-R0_MEAN", "N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config() -> dict[str, Any]:
    return read_json(ROOT / "configs/N4_READOUT_LOCK.json")


def fold_data(fold: str):
    corpus, data, split_path = n1a.n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    stats = n1a.n1.fit_stats(data, train_idx)
    return corpus, data, split_path, train_idx, val_idx, stats


def make_loaders(fold: str):
    corpus, data, split_path, train_idx, val_idx, stats = fold_data(fold)
    train_ds = n1a.AttributionDataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = n1a.AttributionDataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    train_eval_loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    return corpus, data, split_path, train_idx, val_idx, stats, train_loader, train_eval_loader, val_loader


def load_model(variant: str, checkpoint: Path, config: dict[str, Any], device: torch.device):
    # Side-module construction is isolated from the locked core. The core is
    # then replaced by the exact H0 checkpoint before the training RNG reset.
    torch.manual_seed(SIDE_MODULE_SEED)
    model = build_n4_model(variant, config).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    missing, unexpected = model.core.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"H0 checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model = model.to(device)
    return model


def move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def _pack_batches(batches: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not batches:
        raise RuntimeError("empty evaluation")
    numeric = {}
    for key in ("history", "s_global", "s_50", "s_25", "s_k", "residual", "readout", "target", "target_mask", "prediction"):
        numeric[key] = np.concatenate([batch[key] for batch in batches], axis=0)
    numeric["battery_id"] = np.asarray(sum((batch["battery_id"] for batch in batches), []))
    numeric["dataset"] = np.asarray(sum((batch["dataset"] for batch in batches), []))
    return numeric


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False,
             component_mask: str | None = None):
    model.eval()
    rows: list[dict[str, Any]] = []
    batches: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = move(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"], component_mask=component_mask)
            full = interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1a.n1.metric_rows(
                full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(),
                batch["battery_id"], batch["dataset"],
            ))
            if collect:
                batches.append({
                    "history": output.history.float().cpu().numpy(),
                    "s_global": output.s_global.float().cpu().numpy(),
                    "s_50": output.s_50.float().cpu().numpy(),
                    "s_25": output.s_25.float().cpu().numpy(),
                    "s_k": output.s_k.float().cpu().numpy(),
                    "residual": output.residual.float().cpu().numpy(),
                    "readout": output.readout.float().cpu().numpy(),
                    "target": batch["target"].float().cpu().numpy(),
                    "target_mask": batch["target_mask"].bool().cpu().numpy(),
                    "prediction": full.cpu().numpy(),
                    "battery_id": [str(x) for x in batch["battery_id"]],
                    "dataset": [str(x) for x in batch["dataset"]],
                })
    dataset_means = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name]))
                     for name in sorted({row["dataset"] for row in rows})]
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(dataset_means),
        "dataset_macro_mape_percent": float(np.mean(dataset_means)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
    }
    return rows, metric, (_pack_batches(batches) if collect else None)


def save_prediction_artifacts(root: Path, rows: list[dict[str, Any]], packed: dict[str, np.ndarray]) -> None:
    n1a.save_horizon_and_trajectory(root, rows, {
        "target": packed["target"],
        "prediction": packed["prediction"],
        "target_mask": packed["target_mask"],
        "battery_id": packed["battery_id"],
        "dataset": packed["dataset"],
    })
    write_csv(root / "validation_per_battery.csv", rows)


def norm_rows(variant: str, fold: str, packed: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    global_summary = packed["s_global"]
    residual = packed["residual"]
    def norm(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x, axis=1)
    def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        denom = np.maximum(norm(a) * norm(b), 1e-12)
        return np.sum(a * b, axis=1) / denom
    rep = []
    for name, value in (("s_50", packed["s_50"]), ("s_25", packed["s_25"]), ("s_k", packed["s_k"])):
        delta = value - global_summary
        rep.append({
            "variant": variant, "fold": fold, "seed": SEED, "summary": name,
            "mean_norm": float(norm(delta).mean()), "std_norm": float(norm(delta).std()),
            "mean_cosine_to_global": float(cosine(value, global_summary).mean()),
            "std_cosine_to_global": float(cosine(value, global_summary).std()),
        })
    d50, d25, dk = packed["s_50"] - global_summary, packed["s_25"] - global_summary, packed["s_k"] - global_summary
    rep.extend([
        {"variant": variant, "fold": fold, "seed": SEED, "summary": "d_50", "mean_norm": float(norm(d50).mean()), "std_norm": float(norm(d50).std()), "mean_cosine_to_global": "", "std_cosine_to_global": ""},
        {"variant": variant, "fold": fold, "seed": SEED, "summary": "d_25", "mean_norm": float(norm(d25).mean()), "std_norm": float(norm(d25).std()), "mean_cosine_to_global": "", "std_cosine_to_global": ""},
        {"variant": variant, "fold": fold, "seed": SEED, "summary": "d_k", "mean_norm": float(norm(dk).mean()), "std_norm": float(norm(dk).std()), "mean_cosine_to_global": "", "std_cosine_to_global": ""},
        {"variant": variant, "fold": fold, "seed": SEED, "summary": "cosine_d50_d25", "mean_norm": float(cosine(d50, d25).mean()), "std_norm": float(cosine(d50, d25).std()), "mean_cosine_to_global": "", "std_cosine_to_global": ""},
        {"variant": variant, "fold": fold, "seed": SEED, "summary": "cosine_d25_dk", "mean_norm": float(cosine(d25, dk).mean()), "std_norm": float(cosine(d25, dk).std()), "mean_cosine_to_global": "", "std_cosine_to_global": ""},
    ])
    residual_rows = []
    for idx, battery in enumerate(packed["battery_id"]):
        g = global_summary[idx]
        r = residual[idx]
        residual_rows.append({
            "variant": variant, "fold": fold, "seed": SEED,
            "battery_id": str(battery), "dataset": str(packed["dataset"][idx]),
            "s_global_norm": float(np.linalg.norm(g)), "residual_norm": float(np.linalg.norm(r)),
            "residual_ratio": float(np.linalg.norm(r) / max(np.linalg.norm(g), 1e-12)),
            "cosine_global_residual": float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12)),
        })
    return rep, residual_rows


def core_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name in sorted(model.core_state()):
        digest.update(name.encode())
        digest.update(model.core_state()[name].numpy().tobytes())
    return digest.hexdigest()


def copy_locked_r0(root: Path) -> list[dict[str, Any]]:
    source_root = root / "results/n3_dev/N3-H0_TRANSFORMER"
    target_root = root / "results/n4_dev/N4-R0_MEAN"
    rows = []
    for fold in FOLDS:
        source = source_root / fold / f"seed{SEED}"
        target = target_root / fold / f"seed{SEED}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ("validation_metrics.json", "validation_per_battery.csv", "horizon_error.csv", "trajectory_example.csv", "training_history.csv"):
            if (source / name).is_file():
                shutil.copy2(source / name, target / name)
        metric = read_json(source / "validation_metrics.json")
        source_manifest = source / "run_manifest.json"
        manifest = {
            "status": "REUSED_LOCKED_H0",
            "variant": "N4-R0_MEAN", "fold": fold, "seed": SEED,
            "source_run": str(source.relative_to(root)).replace("\\", "/"),
            "source_manifest_sha256": sha256(source_manifest),
            "outer_test_accessed": False,
        }
        if source_manifest.is_file():
            src = read_json(source_manifest)
            for key in ("total_instantiated_parameters", "trainable_parameters", "active_forward_path_parameters", "best_epoch", "epochs_ran", "wall_time_seconds", "peak_vram_mb"):
                if key in src:
                    manifest[key] = src[key]
        write_json(target / "run_manifest.json", manifest)
        rows.append({"variant": "N4-R0_MEAN", "fold": fold, "seed": SEED, "status": "REUSED_LOCKED_H0", **metric,
                     "active_forward_path_parameters": manifest.get("active_forward_path_parameters", ""),
                     "total_instantiated_parameters": manifest.get("total_instantiated_parameters", ""),
                     "trainable_parameters": manifest.get("trainable_parameters", ""),
                     "best_epoch": manifest.get("best_epoch", ""), "epochs_ran": manifest.get("epochs_ran", ""),
                     "wall_time_seconds": manifest.get("wall_time_seconds", ""), "peak_vram_mb": manifest.get("peak_vram_mb", ""),
                     "outer_test_accessed": False,
                     "run_root": str(target.relative_to(root)).replace("\\", "/")})
    return rows
