"""One-shot outer LODO evaluation for the locked N13 SATF candidate.

Only source train/validation rows are visible during fitting and checkpoint
selection.  The target-fold test rows are materialized exactly once after the
selected in-memory state is restored.  No checkpoint or prediction array is
retained after a fit; auditable per-battery metric rows are retained.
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n1_candidate_screen as n1
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n13_trend_conditioned_correction as n13
from paper_bdtf.core import DATA


LOCK_PATH = ROOT / "configs" / "N13_OUTER_LODO_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n13_outer_lodo"
SMOKE_OUT = ROOT / "results" / "n13_outer_lodo_smoke"
FOLDS = tuple(str(value) for value in LOCK["folds"])
SEEDS = tuple(int(value) for value in LOCK["seeds"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
QUERY_COUNT = int(LOCK["query_count"])
CELLS = ("H0_DIRECT", "SATF_TREND")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def load_outer_fold(fold: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, Path]:
    corpus = ROOT / "cache" / "fold_corpora" / f"{fold}.npz"
    split_path = DATA / "splits" / "li_lodo" / f"{fold}.json"
    if not corpus.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"missing locked LODO corpus/split for {fold}")
    with np.load(corpus, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    test_idx = np.flatnonzero(split == "test")
    if not len(train_idx) or not len(val_idx) or not len(test_idx):
        raise RuntimeError(f"incomplete locked split for {fold}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    return data, train_idx, val_idx, test_idx, split_path


class OuterModel(nn.Module):
    """Exact H0 core plus the pre-registered SATF correction field."""

    def __init__(self, cell: str, device: torch.device) -> None:
        super().__init__()
        if cell not in CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = n7.build_base(device)
        if cell == "SATF_TREND":
            self.correction: nn.Module = n13.TrendCorrection(
                hidden_dim=int(LOCK["correction"]["hidden_dim"]),
                dropout=float(LOCK["correction"]["dropout"]),
            ).to(device)
        else:
            self.correction = nn.Identity()
        self.register_buffer("query_tau", torch.linspace(0.0, 1.0, QUERY_COUNT), persistent=False)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def slope_features(self, soh_prefix: torch.Tensor) -> torch.Tensor:
        def fit(start: int, stop: int) -> torch.Tensor:
            y = soh_prefix[:, start:stop].float()
            x = torch.arange(stop - start, device=y.device, dtype=y.dtype)
            x = x - x.mean()
            return ((y - y.mean(dim=1, keepdim=True)) * x.unsqueeze(0)).sum(dim=1) / (x.square().sum() + 1e-8)

        recent = fit(80, 100)
        medium = fit(50, 100)
        previous = fit(60, 80)
        return torch.stack([recent * 1000.0, medium * 1000.0, (recent - previous) * 1000.0], dim=-1)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, soh_prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base_output = self.base(curves, physical, cycle_mask)
        if self.cell == "H0_DIRECT":
            return base_output.trajectory_queries, torch.zeros_like(base_output.trajectory_queries)
        batch = curves.shape[0]
        tau = self.query_tau.to(device=curves.device, dtype=curves.dtype).view(1, QUERY_COUNT).expand(batch, -1)
        slope = self.slope_features(soh_prefix).to(dtype=curves.dtype)
        slope_query = slope.unsqueeze(1).expand(-1, QUERY_COUNT, -1)
        tau_features = torch.stack([tau, tau.square()], dim=-1)
        features = torch.cat([slope_query, tau_features], dim=-1)
        correction = self.correction(features.reshape(batch * QUERY_COUNT, -1)).reshape(batch, QUERY_COUNT)
        return base_output.trajectory_queries + correction, correction


def final_queries(raw_queries: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1)


def evaluate(model: OuterModel, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    correction_values: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            raw_queries, correction = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
            queries = final_queries(raw_queries, batch["anchor_soh"])
            full = n1a.interpolate_queries(queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            correction_values.append(correction.float().cpu().numpy())
    if not rows:
        raise RuntimeError("evaluation produced no metric rows")
    domains = sorted({str(row["dataset"]) for row in rows})
    domain_means = [float(np.mean([row["mape_percent"] for row in rows if str(row["dataset"]) == domain])) for domain in domains]
    metric = {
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
    correction_array = np.concatenate(correction_values, axis=0)
    diagnostics = {
        "cell": model.cell,
        "correction_abs_mean_encoded": float(np.mean(np.abs(correction_array))),
        "correction_abs_max_encoded": float(np.max(np.abs(correction_array))),
        "correction_mean_by_query_encoded": np.mean(correction_array, axis=0).astype(float).tolist(),
        "correction_std_by_query_encoded": np.std(correction_array, axis=0).astype(float).tolist(),
    }
    return rows, metric, diagnostics


def source_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(groups.items())]
    values = np.asarray([float(row["risk_mape_percent"]) for row in risk], dtype=float)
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
    data, train_idx, val_idx, test_idx, split_path = load_outer_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = n13.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = n13.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=int(LOCK["optimizer"]["batch_size"]), shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=int(LOCK["optimizer"]["batch_size"]), shuffle=False, num_workers=0)
    model = OuterModel(cell, device)
    base_hash = tensor_state_hash(model.base)
    raw = next(iter(val_loader))
    batch = n1a.batch_to_device(raw, device)
    model.eval()
    with torch.no_grad():
        candidate0, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
        core0 = model.base(batch["curves"], batch["physical"], batch["cycle_mask"]).trajectory_queries
    zero_start_diff = float(torch.max(torch.abs(candidate0 - core0)).item())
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
        "backbone": LOCK["backbone"],
        "input_variant": LOCK["input_variant"],
        "anchor": LOCK["anchor"],
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "target_test_count": int(len(test_idx)),
        "outer_test_accessed": False,
        "target_domain_labels_used_during_training": False,
        "split_sha256": sha256_file(split_path),
        "corpus_sha256": sha256_file(ROOT / "cache" / "fold_corpora" / f"{fold}.npz"),
        "lock_sha256": sha256_file(LOCK_PATH),
        "initial_core_hash": base_hash,
        "zero_start_max_abs_diff": zero_start_diff,
        "parameter_count_total": int(sum(parameter.numel() for parameter in model.parameters())),
        "parameter_count_base": int(sum(parameter.numel() for parameter in model.base.parameters())),
        "parameter_count_correction": int(sum(parameter.numel() for parameter in model.correction.parameters())),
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
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        for raw_batch in train_loader:
            batch = n1a.batch_to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                raw_queries, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = final_queries(raw_queries, batch["anchor_soh"])
                loss = n6.masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(LOCK["optimizer"]["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
            batches += 1
        _, metric, _ = evaluate(model, val_loader, device)
        current = float(metric["dataset_macro_mape_percent"])
        history.append({"cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": train_loss / max(batches, 1), **metric})
        print(json.dumps({"stage": "N13_OUTER", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"no selected state at {fold}/{seed}/{cell}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, diagnostics = evaluate(model, val_loader, device)
    risk_rows, risk = source_profile(val_rows)
    write_csv(root / "training_history.csv", history)
    write_csv(root / "validation_per_battery.csv", val_rows)
    write_csv(root / "source_domain_risk.csv", risk_rows)
    write_json(root / "validation_metrics.json", val_metric)
    write_json(root / "risk_profile.json", risk)
    test_metric: dict[str, Any] | None = None
    test_rows: list[dict[str, Any]] = []
    if access_test:
        test_ds = n13.CoordinateDataset(data, test_idx, stats, test_idx.copy())
        test_loader = DataLoader(test_ds, batch_size=int(LOCK["optimizer"]["batch_size"]), shuffle=False, num_workers=0)
        test_rows, test_metric, test_diag = evaluate(model, test_loader, device)
        for row in test_rows:
            row.update({"model": cell, "fold": fold, "seed": seed, "context_cycles": CONTEXT})
        write_csv(root / "test_per_battery.csv", test_rows)
        write_json(root / "test_metrics.json", test_metric)
        diagnostics["test_correction_abs_mean_encoded"] = test_diag["correction_abs_mean_encoded"]
        manifest["outer_test_accessed"] = True
    diagnostics.update({"selected_model_state_hash": tensor_state_hash(model), "base_selected_state_hash": tensor_state_hash(model.base), "zero_start_max_abs_diff": zero_start_diff, "retained_prediction_arrays": False})
    write_json(root / "decoder_diagnostics.json", diagnostics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "base_selected_state_hash": tensor_state_hash(model.base), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", "validation_dataset_macro_mape_percent": val_metric["dataset_macro_mape_percent"], "validation_battery_macro_mape_percent": val_metric["battery_macro_mape_percent"], "test_dataset_macro_mape_percent": None if test_metric is None else test_metric["dataset_macro_mape_percent"], "test_battery_macro_mape_percent": None if test_metric is None else test_metric["battery_macro_mape_percent"], "test_battery_count": 0 if test_metric is None else test_metric["battery_count"], "best_epoch": best_epoch, "epochs_ran": len(history), "initial_core_hash": base_hash, "zero_start_max_abs_diff": zero_start_diff, "parameter_count_total": manifest["parameter_count_total"], "run_root": str(root.relative_to(ROOT)).replace("\\", "/")}


def bootstrap_ci(values: np.ndarray, seed: int = 20261008, repeats: int = 10000) -> tuple[float, float]:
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
        completion = {"status": "PARTIAL_NO_TEST", "protocol": LOCK["protocol"], "cells": sorted({row["cell"] for row in rows}), "folds": sorted({row["fold"] for row in rows}), "seeds": sorted({int(row["seed"]) for row in rows}), "outer_test_accessed": False}
        write_json(out_root / "N13_OUTER_COMPLETION.json", completion)
        return completion
    write_csv(out_root / "test_per_battery_all.csv", test_rows)
    for row in test_rows:
        row["mape_percent"] = float(row["mape_percent"])
        row["seed"] = int(row["seed"])
    # First average seeds per battery, then batteries within each target domain.
    by_battery: dict[tuple[str, str, str], list[float]] = {}
    for row in test_rows:
        key = (str(row["model"]), str(row["dataset"]), str(row["battery_id"]))
        by_battery.setdefault(key, []).append(float(row["mape_percent"]))
    battery_rows = [{"model": model, "dataset": dataset, "battery_id": battery, "seed_mean_mape_percent": float(np.mean(values)), "seed_count": len(values)} for (model, dataset, battery), values in sorted(by_battery.items())]
    write_csv(out_root / "test_per_battery_seed_averaged.csv", battery_rows)
    by_dataset: dict[tuple[str, str], list[float]] = {}
    for row in battery_rows:
        by_dataset.setdefault((row["model"], row["dataset"]), []).append(float(row["seed_mean_mape_percent"]))
    dataset_rows = [{"model": model, "dataset": dataset, "battery_count": len(values), "battery_mean_mape_percent": float(np.mean(values))} for (model, dataset), values in sorted(by_dataset.items())]
    write_csv(out_root / "test_per_dataset_seed_averaged.csv", dataset_rows)
    summaries: list[dict[str, Any]] = []
    for cell in CELLS:
        values = np.asarray([float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == cell], dtype=float)
        low, high = bootstrap_ci(values) if len(values) else (float("nan"), float("nan"))
        summaries.append({"model": cell, "dataset_count": len(values), "equal_dataset_macro_mape_percent": float(np.mean(values)) if len(values) else float("nan"), "bootstrap95_low": low, "bootstrap95_high": high})
    write_csv(out_root / "summary_by_model.csv", summaries)
    h0 = {row["dataset"]: float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == "H0_DIRECT"}
    satf = {row["dataset"]: float(row["battery_mean_mape_percent"]) for row in dataset_rows if row["model"] == "SATF_TREND"}
    gains = np.asarray([h0[name] - satf[name] for name in sorted(h0) if name in satf], dtype=float)
    if len(gains):
        low, high = bootstrap_ci(gains, seed=20261009)
        comparison = {"baseline": "H0_DIRECT", "candidate": "SATF_TREND", "dataset_count": len(gains), "mean_gain_pp": float(np.mean(gains)), "bootstrap95_low": low, "bootstrap95_high": high, "positive_datasets": int(np.sum(gains > 0)), "dataset_gain_pp": {name: float(h0[name] - satf[name]) for name in sorted(h0) if name in satf}}
    else:
        comparison = {"status": "NO_PAIRED_DATA"}
    write_json(out_root / "SATF_VS_H0_COMPARISON.json", comparison)
    complete = len({(row["cell"], row["fold"], int(row["seed"])) for row in rows}) == len(CELLS) * len(FOLDS) * len(SEEDS)
    completion = {"status": "COMPLETE" if complete else "PARTIAL", "protocol": LOCK["protocol"], "cells": list(CELLS), "folds": list(FOLDS), "seeds": list(SEEDS), "outer_test_accessed": True, "checkpoint_artifacts_retained": False, "expected_fits": len(CELLS) * len(FOLDS) * len(SEEDS), "completed_fits": len(rows)}
    write_json(out_root / "N13_OUTER_COMPLETION.json", completion)
    return completion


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
    rows = [train_fit(fold, seed, cell, device, out_root, 2 if args.smoke else args.epochs, access_test=not args.smoke) for cell in cells for fold in folds for seed in seeds]
    if args.smoke:
        write_json(out_root / "SMOKE_COMPLETION.json", {"status": "PASS", "rows": rows, "outer_test_accessed": False})
    else:
        aggregate(rows, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
