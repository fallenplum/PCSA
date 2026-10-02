"""Run the single-seed N1A C0 input attribution matrix.

The script keeps the N1-C0 graph and optimizer contract unchanged.  Ablations
zero already-standardized modalities while preserving all tensor dimensions;
the normalized within-cycle coordinate channel is retained in every variant.
Only source-train/source-validation batteries are materialized.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
from paper_bdtf.core import ROOT, read_json, sha256, write_json
from src.models.n1_history_query import N1HistoryQueryModel, interpolate_queries


CONFIG_PATH = ROOT / "configs/N1_CANDIDATE_CONFIG.json"
DEFAULT_FOLDS = tuple(read_json(CONFIG_PATH)["development_folds"])
DEFAULT_SEED = int(read_json(CONFIG_PATH)["seed"])
CONTEXT = int(read_json(CONFIG_PATH)["context_cycles"])
HORIZON = int(read_json(CONFIG_PATH)["horizon"])
VARIANTS = ("N1A-V0_FULL", "N1A-V1_SOH_ONLY", "N1A-V2_RAW_ONLY", "N1A-V3_SOH_CF", "N1A-V4_SOH_RAW")
PROBE_VARIANTS = {"N1A-V0_FULL", "N1A-V1_SOH_ONLY", "N1A-V4_SOH_RAW"}
LOCKED_C0 = {
    "HUST": 1.5881485441,
    "ISU_ILCC": 1.8876677413,
    "RWTH": 2.0711669688,
    "MATR": 1.8588859196,
}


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


def variant_contract(name: str) -> dict[str, Any]:
    contracts = {
        "N1A-V0_FULL": {"raw": True, "q": True, "cf": True, "inputs": "RAW + COORD + Q + CF"},
        "N1A-V1_SOH_ONLY": {"raw": False, "q": True, "cf": False, "inputs": "COORD + Q"},
        "N1A-V2_RAW_ONLY": {"raw": True, "q": False, "cf": False, "inputs": "RAW + COORD"},
        "N1A-V3_SOH_CF": {"raw": False, "q": True, "cf": True, "inputs": "COORD + Q + CF"},
        "N1A-V4_SOH_RAW": {"raw": True, "q": True, "cf": False, "inputs": "RAW + COORD + Q"},
    }
    if name not in contracts:
        raise ValueError(f"unknown N1A variant: {name}")
    return contracts[name]


class AttributionDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], variant: str) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats
        self.variant = variant
        self.contract = variant_contract(variant)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        curves = self.data["cycle_curve_data"][source_index].astype(np.float32, copy=True)
        curves = (curves - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        if not self.contract["raw"]:
            curves[:, :3, :] = 0.0
        raw_physical = np.concatenate([
            self.data["soh_input"][source_index, :, None],
            self.data["cycle_features"][source_index],
        ], axis=-1).astype(np.float32)
        physical = (raw_physical - self.stats["physical_mean"]) / self.stats["physical_std"]
        if not self.contract["q"]:
            physical[:, 0] = 0.0
        if not self.contract["cf"]:
            physical[:, 1:] = 0.0
        return {
            "curves": torch.from_numpy(curves),
            "physical": torch.from_numpy(physical.astype(np.float32)),
            "cycle_mask": torch.from_numpy(self.data["cycle_attn_mask"][source_index].astype(bool)),
            "target": torch.from_numpy(self.data["soh_trajectory"][source_index].astype(np.float32)),
            "target_mask": torch.from_numpy(self.data["trajectory_mask"][source_index].astype(bool)),
            "soh_prefix": torch.from_numpy(self.data["soh_input"][source_index].astype(np.float32)),
            "eol_index": torch.tensor(float(self.data["eol_index"][source_index]), dtype=torch.float32),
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


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, np.ndarray] | None]:
    model.eval()
    rows: list[dict[str, Any]] = []
    latent_history: list[np.ndarray] = []
    cycle_masks: list[np.ndarray] = []
    soh_prefix: list[np.ndarray] = []
    eol_values: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    target_masks: list[np.ndarray] = []
    battery_ids: list[str] = []
    datasets: list[str] = []
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect:
                latent_history.append(output.history.float().cpu().numpy())
                cycle_masks.append(batch["cycle_mask"].bool().cpu().numpy())
                soh_prefix.append(batch["soh_prefix"].float().cpu().numpy())
                eol_values.append(batch["eol_index"].float().cpu().numpy())
                targets.append(batch["target"].float().cpu().numpy())
                target_masks.append(batch["target_mask"].bool().cpu().numpy())
                battery_ids.extend(str(x) for x in batch["battery_id"])
                datasets.extend(str(x) for x in batch["dataset"])
                predictions.append(full.cpu().numpy())
    if not rows:
        raise RuntimeError("validation produced no rows")
    dataset_means = []
    for name in sorted({row["dataset"] for row in rows}):
        dataset_means.append(float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == name])))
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
    diagnostics: dict[str, Any] = {"active_forward_path": "cycle_encoder + position + history_blocks + history_norm + direct_head", "router": "not instantiated in N1-C0"}
    representation = None
    if collect:
        representation = {
            "history": np.concatenate(latent_history, axis=0),
            "cycle_mask": np.concatenate(cycle_masks, axis=0),
            "soh_prefix": np.concatenate(soh_prefix, axis=0),
            "eol_index": np.concatenate(eol_values, axis=0),
            "target": np.concatenate(targets, axis=0),
            "target_mask": np.concatenate(target_masks, axis=0),
            "prediction": np.concatenate(predictions, axis=0),
            "battery_id": np.asarray(battery_ids),
            "dataset": np.asarray(datasets),
        }
    return rows, metric, diagnostics, representation


def save_horizon_and_trajectory(root: Path, rows: list[dict[str, Any]], representation: dict[str, np.ndarray]) -> None:
    target = representation["target"]
    prediction = representation["prediction"]
    mask = representation["target_mask"] & (target * 0.2 + 0.8 > 0.01)
    horizon_rows = []
    for cycle_index in range(CONTEXT, HORIZON):
        current = mask[:, cycle_index]
        if not current.any():
            continue
        err = (prediction[current, cycle_index] - target[current, cycle_index]) * 0.2
        real = target[current, cycle_index] * 0.2 + 0.8
        horizon_rows.append({"cycle_index": cycle_index, "valid_battery_count": int(current.sum()), "mape_percent": float((np.abs(err) / np.clip(real, 0.01, None)).mean() * 100.0), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(np.square(err).mean()))})
    write_csv(root / "horizon_error.csv", horizon_rows)
    battery_mape = np.full(target.shape[0], np.nan)
    for i in range(target.shape[0]):
        current = mask[i]
        if current.any():
            real = target[i, current] * 0.2 + 0.8
            pred = prediction[i, current] * 0.2 + 0.8
            battery_mape[i] = float((np.abs(pred - real) / np.clip(real, 0.01, None)).mean() * 100.0)
    valid_indices = np.flatnonzero(np.isfinite(battery_mape))
    if len(valid_indices):
        idx = int(valid_indices[np.argsort(battery_mape[valid_indices])[len(valid_indices) // 2]])
        trajectory_rows = []
        for cycle_index in range(HORIZON):
            trajectory_rows.append({"dataset": str(representation["dataset"][idx]), "battery_id": str(representation["battery_id"][idx]), "cycle_index": cycle_index, "target_encoded": float(target[idx, cycle_index]), "prediction_encoded": float(prediction[idx, cycle_index]), "target_real": float(target[idx, cycle_index] * 0.2 + 0.8), "prediction_real": float(prediction[idx, cycle_index] * 0.2 + 0.8), "valid": bool(mask[idx, cycle_index]), "battery_mape_percent": float(battery_mape[idx])})
        write_csv(root / "trajectory_example.csv", trajectory_rows)


def train_cell(fold: str, variant: str, seed: int, config: dict[str, Any], device: torch.device, epochs: int | None = None) -> dict[str, Any]:
    corpus, data, split_path = n1.fold_data(fold)
    split = data["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    if not len(train_indices) or not len(val_indices):
        raise RuntimeError(f"empty source train/val split for {fold}")
    stats = n1.fit_stats(data, train_indices)
    query_indices = np.rint(np.linspace(CONTEXT, HORIZON - 1, int(config["query_count"]))).astype(np.int64)
    train_dataset = AttributionDataset(data, train_indices, stats, variant)
    val_dataset = AttributionDataset(data, val_indices, stats, variant)
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(config["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    train_eval_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = N1HistoryQueryModel("N1-C0_DIRECT", d_model=int(config["d_model"]), history_layers=int(config["history_layers"]), n_heads=int(config["n_heads"]), hidden_dim=int(config["hidden_dim"]), dropout=float(config["dropout"]), query_count=int(config["query_count"]), context_cycles=CONTEXT, horizon=HORIZON).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices_t = torch.from_numpy(query_indices).long().to(device)
    output_root = ROOT / "results/n1a_input_attribution" / variant / fold / f"seed{seed}"
    output_root.mkdir(parents=True, exist_ok=True)
    total_parameters = int(sum(p.numel() for p in model.parameters()))
    active_prefixes = ("cycle_encoder", "position", "history_blocks", "history_norm", "direct_head")
    active_parameters = int(sum(p.numel() for name, p in model.named_parameters() if name.startswith(active_prefixes)))
    run_epochs = int(epochs if epochs is not None else config["epochs"])
    run_patience = min(int(config["patience"]), run_epochs)
    manifest = {"status": "running", "fold": fold, "variant": variant, "seed": seed, "variant_contract": variant_contract(variant), "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path), "config_sha256": sha256(CONFIG_PATH), "source_train_count": int(len(train_indices)), "source_val_count": int(len(val_indices)), "outer_test_count": int(np.sum(split == "test")), "outer_test_accessed": False, "query_count": int(config["query_count"]), "query_first": CONTEXT, "query_last": HORIZON - 1, "total_instantiated_parameters": total_parameters, "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)), "active_forward_path_parameters": active_parameters, "started_at": time.time(), "device": str(device), "hyperparameters": {"d_model": int(config["d_model"]), "history_layers": int(config["history_layers"]), "n_heads": int(config["n_heads"]), "hidden_dim": int(config["hidden_dim"]), "dropout": float(config["dropout"]), "batch_size": batch_size, "learning_rate": float(config["learning_rate"]), "weight_decay": float(config["weight_decay"]), "epochs": run_epochs, "patience": run_patience, "gradient_clip_norm": float(config["gradient_clip_norm"])}}
    write_json(output_root / "run_manifest.json", manifest)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    best_metric = math.inf
    best_epoch = -1
    patience_count = 0
    history_rows: list[dict[str, Any]] = []
    best_path = output_root / "best_model.pt"
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = query_targets(batch["target"], batch["target_mask"], query_indices_t)
                loss = masked_mse(output.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().item())
        _, val_metric, _, _ = evaluate(model, val_loader, device, collect=False)
        current = val_metric["dataset_macro_mape_percent"]
        history_rows.append({"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **val_metric})
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            patience_count = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_count += 1
        print(json.dumps({"fold": fold, "variant": variant, "seed": seed, "epoch": epoch, "val_dataset_macro_mape_percent": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if patience_count >= run_patience:
            break
    write_csv(output_root / "training_history.csv", history_rows)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_rows, val_metric, diagnostics, val_repr = evaluate(model, val_loader, device, collect=True)
    write_csv(output_root / "validation_per_battery.csv", val_rows)
    write_json(output_root / "validation_metrics.json", val_metric)
    write_json(output_root / "routing_diagnostics.json", diagnostics)
    if val_repr is None:
        raise RuntimeError("missing validation representation")
    save_horizon_and_trajectory(output_root, val_rows, val_repr)
    if variant in PROBE_VARIANTS:
        _, _, _, train_repr = evaluate(model, train_eval_loader, device, collect=True)
        if train_repr is None:
            raise RuntimeError("missing train representation")
        rep_path = output_root / "latent_representation.npz"
        np.savez_compressed(rep_path, train_history=train_repr["history"], train_cycle_mask=train_repr["cycle_mask"], train_soh_prefix=train_repr["soh_prefix"], train_eol_index=train_repr["eol_index"], train_target=train_repr["target"], train_target_mask=train_repr["target_mask"], train_battery_id=train_repr["battery_id"], train_dataset=train_repr["dataset"], val_history=val_repr["history"], val_cycle_mask=val_repr["cycle_mask"], val_soh_prefix=val_repr["soh_prefix"], val_eol_index=val_repr["eol_index"], val_target=val_repr["target"], val_target_mask=val_repr["target_mask"], val_prediction=val_repr["prediction"], val_battery_id=val_repr["battery_id"], val_dataset=val_repr["dataset"])
        manifest["latent_representation_path"] = str(rep_path.relative_to(ROOT)).replace("\\", "/")
    peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else None
    manifest.update({"status": "complete", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "finished_at": time.time(), "wall_time_seconds": time.time() - started, "peak_vram_mb": peak_vram, "outer_test_accessed": False})
    write_json(output_root / "run_manifest.json", manifest)
    return {"fold": fold, "variant": variant, "seed": seed, **val_metric, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "total_instantiated_parameters": total_parameters, "trainable_parameters": manifest["trainable_parameters"], "active_forward_path_parameters": active_parameters, "wall_time_seconds": manifest["wall_time_seconds"], "peak_vram_mb": peak_vram, "run_root": str(output_root.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False}


def aggregate(config: dict[str, Any], seed: int) -> dict[str, Any]:
    root = ROOT / "results/n1a_input_attribution"
    rows: list[dict[str, Any]] = []
    per_battery: list[dict[str, Any]] = []
    missing = []
    for variant in VARIANTS:
        for fold in DEFAULT_FOLDS:
            run_root = root / variant / fold / f"seed{seed}"
            manifest_path = run_root / "run_manifest.json"
            metrics_path = run_root / "validation_metrics.json"
            battery_path = run_root / "validation_per_battery.csv"
            if not manifest_path.is_file() or not metrics_path.is_file() or not battery_path.is_file() or read_json(manifest_path).get("status") != "complete":
                missing.append(f"{variant}/{fold}")
                continue
            manifest = read_json(manifest_path)
            metrics = read_json(metrics_path)
            row = {"variant": variant, "fold": fold, "seed": seed, **metrics, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "wall_time_seconds": manifest["wall_time_seconds"], "peak_vram_mb": manifest["peak_vram_mb"], "outer_test_accessed": manifest["outer_test_accessed"], "total_instantiated_parameters": manifest["total_instantiated_parameters"], "trainable_parameters": manifest["trainable_parameters"], "active_forward_path_parameters": manifest["active_forward_path_parameters"], "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}
            rows.append(row)
            with battery_path.open(encoding="utf-8-sig", newline="") as handle:
                for battery_row in csv.DictReader(handle):
                    per_battery.append({"variant": variant, "fold": fold, "seed": seed, **battery_row})
    if missing:
        raise RuntimeError(f"missing incomplete cells: {missing}")
    write_csv(root / "summary.csv", rows)
    write_csv(root / "per_battery.csv", per_battery)
    means = {}
    folds = {}
    for variant in VARIANTS:
        values = {row["fold"]: float(row["dataset_macro_mape_percent"]) for row in rows if row["variant"] == variant}
        folds[variant] = values
        means[variant] = float(np.mean(list(values.values())))
    contrasts = []
    def contrast(name: str, left: str, right: str) -> None:
        values = {fold: folds[left][fold] - folds[right][fold] for fold in DEFAULT_FOLDS}
        contrasts.append({"contrast": name, "left": left, "right": right, "mean_gain_pp": float(np.mean(list(values.values()))), "positive_folds": int(sum(value > 0 for value in values.values())), "fold_gains_pp": json.dumps(values, sort_keys=True)})
    contrast("RAW|Q", "N1A-V1_SOH_ONLY", "N1A-V4_SOH_RAW")
    contrast("CF|Q", "N1A-V1_SOH_ONLY", "N1A-V3_SOH_CF")
    contrast("CF|Q,RAW", "N1A-V4_SOH_RAW", "N1A-V0_FULL")
    contrast("RAW|Q,CF", "N1A-V3_SOH_CF", "N1A-V0_FULL")
    contrast("Q|RAW", "N1A-V2_RAW_ONLY", "N1A-V4_SOH_RAW")
    contrast("V0_vs_best_V3_V4", "N1A-V0_FULL", "N1A-V3_SOH_CF" if means["N1A-V3_SOH_CF"] < means["N1A-V4_SOH_RAW"] else "N1A-V4_SOH_RAW")
    write_csv(root / "contrasts.csv", contrasts)
    v0_folds = folds["N1A-V0_FULL"]
    errors = {fold: float(v0_folds[fold] - LOCKED_C0[fold]) for fold in DEFAULT_FOLDS}
    gate = {"status": "PASS" if max(abs(value) for value in errors.values()) <= 1e-5 else "FAIL", "reference": LOCKED_C0, "observed": v0_folds, "difference_pp": errors, "max_abs_difference_pp": max(abs(value) for value in errors.values()), "tolerance_pp": 1e-5, "interpretation": "V0 is a fresh N1-C0 retraining under the locked source-validation protocol."}
    write_json(root / "N1A_REPRODUCTION_GATE.json", gate)
    skipped = {"status": "SKIPPED", "reason": "Primary single-seed N1A matrix is completed first; multi-seed confirmatory work is deferred per user instruction.", "gate_to_revisit": "Run seeds 42, 2024, 3407 only if the single-seed RAW gate is met and explicitly continued."}
    (ROOT / "results/n1a_confirmatory").mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "results/n1a_confirmatory/SKIPPED.json", skipped)
    return {"rows": len(rows), "means": means, "contrasts": contrasts, "reproduction_gate": gate}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(DEFAULT_FOLDS))
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if tuple(args.folds) == tuple(DEFAULT_FOLDS) and tuple(args.variants) == tuple(VARIANTS):
        pass
    else:
        bad = sorted(set(args.folds) - set(DEFAULT_FOLDS))
        if bad:
            raise SystemExit(f"folds outside locked development set: {bad}")
    config = read_json(CONFIG_PATH)
    if args.aggregate_only:
        print(json.dumps(aggregate(config, args.seed), ensure_ascii=False, indent=2))
        return 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for fold in args.folds:
        for variant in args.variants:
            set_seed(args.seed)
            rows.append(train_cell(fold, variant, args.seed, config, device, args.epochs))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
