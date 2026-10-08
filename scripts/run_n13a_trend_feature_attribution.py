"""N13A baseline-preserving trend feature attribution.

The H0 forecasting path is instantiated exactly and remains the main path.
R1/R2 add only a small query-conditioned residual whose last layer is zero
initialized, so the initial candidate output is exactly H0.  R1 receives the
same horizon features but has observable slope features zeroed; R2 receives
three source-observable SOH slope statistics.  Both use the same optimizer,
loader order, source-validation selection and true same-battery anchor.
This follow-up changes only which observable SOH trend channels are active:
R3 uses the 50-cycle slope only, while R4 uses recent and 50-cycle slopes.
The complete three-channel R2 result is reused from N13 and is not retrained.
No checkpoints or prediction arrays are retained.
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
import run_t1_target_coordinate_matched as t1
from n5r_pipeline import FOLDS, load_fold

LOCK_PATH = ROOT / "configs" / "N13A_TREND_FEATURE_ATTRIBUTION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n13a_trend_feature_attribution"
SMOKE_OUT = ROOT / "results" / "n13a_trend_feature_attribution_smoke"
FOLDS = tuple(LOCK["folds"])
SEEDS = tuple(int(value) for value in LOCK["seeds"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
QUERY_COUNT = int(LOCK["query_count"])
CELLS = ("R3_SLOPE50_ONLY", "R4_SLOPE50_PLUS_RECENT")
H0_SUMMARY = ROOT / "results" / "saed3r_h1d0_parammatch_multiseed" / "summary_per_cell_fold_seed.csv"


class TrendCorrection(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.output(self.body(features)).squeeze(-1)


class N13Model(nn.Module):
    def __init__(self, cell: str, device: torch.device) -> None:
        super().__init__()
        if cell not in CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = n7.build_base(device)
        self.correction = TrendCorrection(hidden_dim=int(LOCK["correction"]["hidden_dim"]), dropout=float(LOCK["correction"]["dropout"])).to(device)
        self.register_buffer("query_tau", torch.linspace(0.0, 1.0, QUERY_COUNT), persistent=False)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def slope_features(self, soh_prefix: torch.Tensor) -> torch.Tensor:
        # Input is encoded SOH.  A fixed x1000 scale makes the small per-cycle
        # slopes numerically visible while preserving an auditable transform.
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
        batch = curves.shape[0]
        tau = self.query_tau.to(device=curves.device, dtype=curves.dtype).view(1, QUERY_COUNT).expand(batch, -1)
        slope = self.slope_features(soh_prefix).to(dtype=curves.dtype)
        if self.cell == "R3_SLOPE50_ONLY":
            slope = torch.stack([torch.zeros_like(slope[:, 0]), slope[:, 1], torch.zeros_like(slope[:, 2])], dim=-1)
        elif self.cell == "R4_SLOPE50_PLUS_RECENT":
            slope = torch.stack([slope[:, 0], slope[:, 1], torch.zeros_like(slope[:, 2])], dim=-1)
        elif self.cell == "R1_GENERIC_CORRECTION":
            slope = torch.zeros_like(slope)
        slope_query = slope.unsqueeze(1).expand(-1, QUERY_COUNT, -1)
        tau_features = torch.stack([tau, tau.square()], dim=-1)
        features = torch.cat([slope_query, tau_features], dim=-1)
        correction = self.correction(features.reshape(batch * QUERY_COUNT, -1)).reshape(batch, QUERY_COUNT)
        return base_output.trajectory_queries + correction, correction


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


class CoordinateDataset(t1.CoordinateDataset):
    pass


def final_queries(raw_queries: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    return raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1)


def evaluate(model: N13Model, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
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
    correction_array = np.concatenate(correction_values, axis=0) if correction_values else np.zeros((0, QUERY_COUNT), dtype=np.float32)
    diagnostics = {
        "cell": model.cell,
        "correction_abs_mean_encoded": float(np.mean(np.abs(correction_array))) if correction_array.size else 0.0,
        "correction_abs_max_encoded": float(np.max(np.abs(correction_array))) if correction_array.size else 0.0,
        "correction_mean_by_query_encoded": np.mean(correction_array, axis=0).astype(float).tolist() if correction_array.size else [],
        "correction_std_by_query_encoded": np.std(correction_array, axis=0).astype(float).tolist() if correction_array.size else [],
    }
    return rows, metric, diagnostics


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


def h0_lookup() -> dict[tuple[str, int], dict[str, str]]:
    with H0_SUMMARY.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {(str(row["fold"]), int(row["seed"])): row for row in rows if row.get("cell") == "H0D0"}


def train_fit(fold: str, seed: int, cell: str, device: torch.device, out_root: Path, epochs: int | None) -> dict[str, Any]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = CoordinateDataset(data, val_idx, stats, val_idx.copy())
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = N13Model(cell, device)
    base_hash = tensor_state_hash(model.base)
    prior = h0_lookup()[(fold, seed)]
    if base_hash != str(prior["initial_model_state_hash"]):
        raise RuntimeError(f"H0 core initial hash mismatch at {fold}/{seed}: {base_hash} != {prior['initial_model_state_hash']}")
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
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(LOCK_PATH),
        "initial_core_hash": base_hash,
        "h0_initial_core_hash": str(prior["initial_model_state_hash"]),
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
        _, metric, _diag = evaluate(model, val_loader, device)
        current = float(metric["dataset_macro_mape_percent"])
        history.append({"cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "train_loss": train_loss / max(batches, 1), **metric})
        print(json.dumps({"stage": "N13A", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
    rows, metric, diagnostics = evaluate(model, val_loader, device)
    risk_rows, risk = source_profile(rows)
    write_csv(root / "training_history.csv", history)
    write_csv(root / "validation_per_battery.csv", rows)
    write_csv(root / "source_domain_risk.csv", risk_rows)
    write_json(root / "validation_metrics.json", metric)
    write_json(root / "risk_profile.json", risk)
    diagnostics.update({"selected_model_state_hash": tensor_state_hash(model), "base_selected_state_hash": tensor_state_hash(model.base), "zero_start_max_abs_diff": zero_start_diff, "retained_prediction_arrays": False})
    write_json(root / "decoder_diagnostics.json", diagnostics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "base_selected_state_hash": tensor_state_hash(model.base), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", **metric, **risk, "best_epoch": best_epoch, "epochs_ran": len(history), "initial_core_hash": base_hash, "zero_start_max_abs_diff": zero_start_diff, "parameter_count_total": manifest["parameter_count_total"], "run_root": str(root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    write_csv(out_root / "summary_per_fold_seed.csv", rows)
    h0 = h0_lookup()
    summaries: list[dict[str, Any]] = []
    for cell in CELLS:
        current = [row for row in rows if row["cell"] == cell]
        summaries.append({"cell": cell, "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in current])), "mean_source_domain_risk_std_percent": float(np.mean([float(row["source_domain_risk_std_percent"]) for row in current])), "mean_zero_start_max_abs_diff": float(np.max([float(row["zero_start_max_abs_diff"]) for row in current])), "parameter_count_total": int(current[0]["parameter_count_total"])})
    write_csv(out_root / "summary_by_cell.csv", summaries)
    contrasts: list[dict[str, Any]] = []
    for cell in CELLS:
        gains = []
        fold_gains: dict[str, float] = {}
        seed_gains: dict[str, float] = {}
        for row in [row for row in rows if row["cell"] == cell]:
            baseline = float(h0[(str(row["fold"]), int(row["seed"]))]["dataset_macro_mape_percent"])
            gains.append(baseline - float(row["dataset_macro_mape_percent"]))
        for fold in FOLDS:
            fold_gains[fold] = float(np.mean([float(h0[(fold, seed)]["dataset_macro_mape_percent"]) - float(next(row for row in rows if row["cell"] == cell and row["fold"] == fold and int(row["seed"]) == seed)["dataset_macro_mape_percent"]) for seed in SEEDS]))
        for seed in SEEDS:
            seed_gains[str(seed)] = float(np.mean([float(h0[(fold, seed)]["dataset_macro_mape_percent"]) - float(next(row for row in rows if row["cell"] == cell and row["fold"] == fold and int(row["seed"]) == seed)["dataset_macro_mape_percent"]) for fold in FOLDS]))
        contrasts.append({"cell": cell, "mean_gain_pp_vs_h0": float(np.mean(gains)), "std_gain_pp": float(np.std(gains, ddof=1)), "positive_pairs": int(sum(value > 0 for value in gains)), "positive_fold_means": int(sum(value > 0 for value in fold_gains.values())), "positive_seed_means": int(sum(value > 0 for value in seed_gains.values())), "fold_mean_gain_pp": fold_gains, "seed_mean_gain_pp": seed_gains, "all_initial_core_hash_exact": bool(all(float(row["zero_start_max_abs_diff"]) <= 1e-7 for row in rows if row["cell"] == cell))})
    write_json(out_root / "contrast_summary.json", {"cells": contrasts})
    slope50 = next(item for item in contrasts if item["cell"] == "R3_SLOPE50_ONLY")
    slope50_recent = next(item for item in contrasts if item["cell"] == "R4_SLOPE50_PLUS_RECENT")
    decision = {
        "status": "COMPLETE",
        "rule": LOCK["promotion_gate"],
        "slope50_only": slope50,
        "slope50_plus_recent": slope50_recent,
        "selected_cell_by_mean_gain": max(contrasts, key=lambda item: float(item["mean_gain_pp_vs_h0"]))["cell"],
    }
    write_json(out_root / "N13_DECISION.json", decision)
    completion = {"status": "COMPLETE", "protocol": LOCK["protocol"], "folds": list(FOLDS), "seeds": list(SEEDS), "cells": list(CELLS), "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "decision": decision["status"]}
    write_json(out_root / "N13_COMPLETION.json", completion)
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
        raise SystemExit("invalid folds/seeds/cells")
    out_root = SMOKE_OUT if args.smoke else OUT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = [args.folds[0]] if args.smoke else args.folds
    seeds = [args.seeds[0]] if args.smoke else args.seeds
    cells = [args.cells[0]] if args.smoke else args.cells
    rows = [train_fit(fold, seed, cell, device, out_root, 2 if args.smoke else args.epochs) for cell in cells for fold in folds for seed in seeds]
    if args.smoke:
        write_json(out_root / "SMOKE_COMPLETION.json", {"status": "PASS", "rows": rows, "outer_test_accessed": False})
    else:
        aggregate(rows, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
