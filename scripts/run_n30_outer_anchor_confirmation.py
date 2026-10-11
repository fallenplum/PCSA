"""N30: exact outer LODO confirmation of the H0 state-anchor coordinate.

The two cells use the same H0 model, optimizer, seed, source split, loader
order and validation-selection rule.  Only the output coordinate differs.
Target-fold rows are touched once, after source-validation selection, and no
checkpoint or dense prediction array is retained.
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
import run_n13_outer_lodo as outer
import run_n13_trend_conditioned_correction as n13
from paper_bdtf.core import DATA

LOCK_PATH = ROOT / "configs" / "N30_OUTER_ANCHOR_CONFIRMATION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n30_outer_anchor_confirmation"
SMOKE_OUT = ROOT / "results" / "n30_outer_anchor_confirmation_smoke"
FOLDS = tuple(str(v) for v in LOCK["folds"])
SEEDS = tuple(int(v) for v in LOCK["seeds"])
CELLS = tuple(str(v) for v in LOCK["cells"])
HORIZON = int(LOCK["horizon"])
QUERY_COUNT = int(LOCK["query_count"])


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY"}]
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_ints(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes(order="C")).hexdigest()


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


class H0CoordinateModel(nn.Module):
    def __init__(self, cell: str, device: torch.device) -> None:
        super().__init__()
        if cell not in CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = n7.build_base(device)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        return self.base(curves, physical, cycle_mask).trajectory_queries


def evaluate(model: H0CoordinateModel, loader: DataLoader, device: torch.device, access_label: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            raw_queries = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            if model.cell == "ANCHOR_DIRECT":
                queries = raw_queries + batch["anchor_soh"].to(raw_queries.dtype).unsqueeze(-1)
            else:
                queries = raw_queries
            full = n1a.interpolate_queries(queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    if not rows:
        raise RuntimeError(f"{access_label} evaluation produced no rows")
    domain_means = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == domain])) for domain in sorted({row["dataset"] for row in rows})]
    metric = {
        "access_label": access_label,
        "battery_count": len(rows),
        "dataset_count": len(domain_means),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
    }
    return rows, metric


def source_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(groups.items())]
    values = np.asarray([row["risk_mape_percent"] for row in risk], dtype=float)
    order = np.argsort(values)[::-1]
    q = max(1, int(math.ceil(len(values) / 4)))
    return risk, {
        "source_domain_risk_std_percent": float(np.std(values)),
        "source_domain_risk_max_percent": float(np.max(values)),
        "source_domain_risk_min_percent": float(np.min(values)),
        "worst_quartile_mean_mape_percent": float(np.mean(values[order[:q]])),
        "worst_domain": risk[int(order[0])]["domain"],
    }


def train_fit(fold: str, seed: int, cell: str, device: torch.device, out_root: Path, epochs: int | None, access_test: bool) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, test_idx, split_path = outer.load_outer_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = n13.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = n13.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(LOCK["optimizer"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = H0CoordinateModel(cell, device)
    initial_hash = tensor_state_hash(model)
    run_epochs = int(epochs if epochs is not None else LOCK["optimizer"]["epochs"])
    patience = min(int(LOCK["optimizer"]["patience"]), run_epochs)
    root = out_root / cell / fold / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": LOCK["protocol"],
        "cell": cell,
        "fold": fold,
        "seed": seed,
        "coordinate": LOCK["coordinate"]["absolute" if cell == "ABS_DIRECT" else "anchor"],
        "backbone": LOCK["backbone"],
        "input_variant": LOCK["input_variant"],
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "target_test_count": int(len(test_idx)),
        "outer_test_accessed": False,
        "target_domain_labels_used_during_training": False,
        "split_sha256": sha256_file(split_path),
        "corpus_sha256": sha256_file(ROOT / "cache" / "fold_corpora" / f"{fold}.npz"),
        "lock_sha256": sha256_file(LOCK_PATH),
        "initial_model_state_hash": initial_hash,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "checkpoint_artifact_retained": False,
        "hyperparameters": LOCK["optimizer"],
        "started_at": time.time(),
    }
    write_json(root / "run_manifest.json", manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(LOCK["optimizer"]["learning_rate"]), weight_decay=float(LOCK["optimizer"]["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        loss_sum = 0.0
        batches = 0
        epoch_order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            epoch_order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_queries = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                if cell == "ANCHOR_DIRECT":
                    predicted_q = raw_queries + batch["anchor_soh"].to(raw_queries.dtype).unsqueeze(-1)
                else:
                    predicted_q = raw_queries
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                loss = n6.masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(LOCK["optimizer"]["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu())
            batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": sha256_ints(np.asarray(epoch_order, dtype=np.int64)), "sample_count": len(epoch_order)})
        _, metric = evaluate(model, val_loader, device, "source_validation")
        current = float(metric["dataset_macro_mape_percent"])
        history.append({"cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": loss_sum / max(1, batches), **metric})
        print(json.dumps({"stage": "N30_OUTER", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"no selected state for {cell}/{fold}/seed{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = evaluate(model, val_loader, device, "source_validation_selected")
    risk_rows, risk = source_profile(val_rows)
    write_csv(root / "training_history.csv", history)
    write_json(root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
    write_csv(root / "validation_per_battery.csv", val_rows)
    write_csv(root / "source_domain_risk.csv", risk_rows)
    write_json(root / "validation_metrics.json", val_metric)
    write_json(root / "risk_profile.json", risk)
    test_metric: dict[str, Any] | None = None
    if access_test:
        test_ds = n13.CoordinateDataset(data, test_idx, stats, test_idx.copy())
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        test_rows, test_metric = evaluate(model, test_loader, device, "outer_target_one_shot")
        for row in test_rows:
            row.update({"model": cell, "fold": fold, "seed": seed, "context_cycles": int(LOCK["context_cycles"])})
        write_csv(root / "test_per_battery.csv", test_rows)
        write_json(root / "test_metrics.json", test_metric)
        manifest["outer_test_accessed"] = True
    manifest.update({
        "status": "COMPLETE",
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "selected_model_state_hash": tensor_state_hash(model),
        "checkpoint_artifact_retained": False,
        "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
    })
    write_json(root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", "validation_dataset_macro_mape_percent": val_metric["dataset_macro_mape_percent"], "test_dataset_macro_mape_percent": None if test_metric is None else test_metric["dataset_macro_mape_percent"], "best_epoch": best_epoch, "epochs_ran": len(history), "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "parameter_count": manifest["parameter_count"], "outer_test_accessed": bool(access_test), "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "training_order_hashes": order_hashes}


def bootstrap_ci(values: np.ndarray, seed: int = 20261011, repeats: int = 10000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def aggregate(rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    write_csv(out_root / "summary_per_fold_seed.csv", rows)
    test_rows: list[dict[str, Any]] = []
    for row in rows:
        path = ROOT / str(row["run_root"]) / "test_per_battery.csv"
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as handle:
                test_rows.extend(dict(item) for item in csv.DictReader(handle))
    if not test_rows:
        completion = {"status": "PARTIAL_NO_TEST", "protocol": LOCK["protocol"], "outer_test_accessed": False}
        write_json(out_root / "N30_COMPLETION.json", completion)
        return completion
    write_csv(out_root / "test_per_battery_all.csv", test_rows)
    for row in test_rows:
        row["mape_percent"] = float(row["mape_percent"])
        row["seed"] = int(row["seed"])
    by_battery: dict[tuple[str, str, str], list[float]] = {}
    for row in test_rows:
        by_battery.setdefault((str(row["model"]), str(row["dataset"]), str(row["battery_id"])), []).append(float(row["mape_percent"]))
    battery_rows = [{"model": model, "dataset": dataset, "battery_id": battery, "seed_mean_mape_percent": float(np.mean(values)), "seed_count": len(values)} for (model, dataset, battery), values in sorted(by_battery.items())]
    write_csv(out_root / "test_per_battery_seed_averaged.csv", battery_rows)
    by_dataset: dict[tuple[str, str], list[float]] = {}
    for row in battery_rows:
        by_dataset.setdefault((row["model"], row["dataset"]), []).append(float(row["seed_mean_mape_percent"]))
    dataset_rows = [{"model": model, "dataset": dataset, "battery_count": len(values), "battery_mean_mape_percent": float(np.mean(values))} for (model, dataset), values in sorted(by_dataset.items())]
    write_csv(out_root / "test_per_dataset_seed_averaged.csv", dataset_rows)
    summary: list[dict[str, Any]] = []
    for cell in CELLS:
        values = np.asarray([float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == cell], dtype=float)
        low, high = bootstrap_ci(values) if len(values) else (float("nan"), float("nan"))
        summary.append({"model": cell, "dataset_count": len(values), "equal_dataset_macro_mape_percent": float(np.mean(values)) if len(values) else float("nan"), "bootstrap95_low": low, "bootstrap95_high": high})
    write_csv(out_root / "summary_by_model.csv", summary)
    absolute = {row["dataset"]: float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == "ABS_DIRECT"}
    anchor = {row["dataset"]: float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == "ANCHOR_DIRECT"}
    names = sorted(set(absolute) & set(anchor))
    gains = np.asarray([absolute[name] - anchor[name] for name in names], dtype=float)
    low, high = bootstrap_ci(gains, seed=20261012) if len(gains) else (float("nan"), float("nan"))
    comparison = {"baseline": "ABS_DIRECT", "candidate": "ANCHOR_DIRECT", "dataset_count": len(names), "mean_gain_pp": float(np.mean(gains)) if len(gains) else float("nan"), "bootstrap95_low": low, "bootstrap95_high": high, "positive_datasets": int(np.sum(gains > 0)), "dataset_gain_pp": {name: float(absolute[name] - anchor[name]) for name in names}, "promotion_gate": {"mean_gain_positive": bool(len(gains) and np.mean(gains) > float(LOCK["promotion_gate"]["anchor_mean_gain_pp_gt"])), "positive_dataset_count": int(np.sum(gains > 0)), "positive_dataset_count_min": int(LOCK["promotion_gate"]["anchor_positive_dataset_count_min"]), "bootstrap_lower_positive": bool(len(gains) and low > float(LOCK["promotion_gate"]["bootstrap95_gain_lower_gt"]))}}
    write_json(out_root / "ANCHOR_VS_ABS_COMPARISON.json", comparison)
    complete = {"status": "COMPLETE", "protocol": LOCK["protocol"], "cells": list(CELLS), "folds": list(FOLDS), "seeds": list(SEEDS), "expected_fits": len(CELLS) * len(FOLDS) * len(SEEDS), "completed_fits": len(rows), "outer_test_accessed": True, "checkpoint_artifacts_retained": False}
    write_json(out_root / "N30_COMPLETION.json", complete)
    return complete


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--cells", nargs="*", default=list(CELLS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not set(args.folds).issubset(set(FOLDS)) or not set(args.seeds).issubset(set(SEEDS)) or not set(args.cells).issubset(set(CELLS)):
        raise SystemExit("invalid folds, seeds or cells")
    out_root = SMOKE_OUT if args.smoke else OUT
    if args.smoke and out_root.exists():
        import shutil
        shutil.rmtree(out_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    folds = [args.folds[0]] if args.smoke else list(args.folds)
    seeds = [args.seeds[0]] if args.smoke else list(args.seeds)
    cells = [args.cells[0]] if args.smoke else list(args.cells)
    rows: list[dict[str, Any]] = []
    for cell in cells:
        for fold in folds:
            for seed in seeds:
                rows.append(train_fit(fold, seed, cell, device, out_root, 2 if args.smoke else args.epochs, access_test=not args.smoke))
    if args.smoke:
        write_json(out_root / "SMOKE_COMPLETION.json", {"status": "PASS", "rows": rows, "outer_test_accessed": False})
    else:
        aggregate(rows, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
