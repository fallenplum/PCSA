"""Run the predeclared electrochemical degradation-dynamics audit.

R0 is the completed T1 true-anchor baseline and is reused.  R1 is the only
new trainable cell: within-cycle curve regions -> two mechanism-oriented
cross-cycle streams -> a shared state-anchored degradation-rate operator.
The first invocation is a four-fold seed-2024 screen; later seeds are only
run after the recorded screen gate passes.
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
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_saed0 as saed0
from src.models.saed3_electrochemical_dynamics import SAED3ElectrochemicalDynamicsModel

CONFIG_PATH = ROOT / "configs/SAED3_ELECTROCHEMICAL_DYNAMICS_LOCK.json"
OUT = ROOT / "results/saed3_electrochemical_dynamics"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
SCREEN_SEED = 2024
CELL = "R1_ELECTROCHEMICAL_DYNAMICS"
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    if not fields:
        fields = ["status"]
        rows = [{"status": "EMPTY_RESULT"}]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes(order="C")).hexdigest()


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


def metric_eval(model: SAED3ElectrochemicalDynamicsModel, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval()
    rows: list[dict[str, Any]] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    ids: list[str] = []
    datasets: list[str] = []
    rate_values: list[np.ndarray] = []
    router_values: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch = saed0.batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            full = n1.interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            rate_values.append(output.rate_queries.float().cpu().numpy())
            router_values.append(output.mechanism_weights.float().mean(dim=(1, 2)).cpu().numpy())
            if collect:
                predictions.append(full.cpu().numpy())
                targets.append(batch["target"].cpu().numpy())
                masks.append(batch["target_mask"].cpu().numpy())
                ids.extend(str(value) for value in batch["battery_id"])
                datasets.extend(str(value) for value in batch["dataset"])
    if not rows:
        raise RuntimeError("empty validation rows")
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domain_rows = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(grouped.items())]
    domain_values = np.asarray([row["risk_mape_percent"] for row in domain_rows], dtype=np.float64)
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(domain_rows),
        "dataset_macro_mape_percent": float(domain_values.mean()),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
        "source_domain_risk_std_percent": float(domain_values.std()),
        "source_domain_risk_max_percent": float(domain_values.max()),
        "source_domain_risk_min_percent": float(domain_values.min()),
    }
    mechanism = np.concatenate(router_values, axis=0)
    rates = np.concatenate(rate_values, axis=0)
    diagnostics = {
        "mean_thermodynamic_router_mass": float(mechanism[:, 0].mean()),
        "mean_kinetic_router_mass": float(mechanism[:, 1].mean()),
        "router_mass_std": float(mechanism[:, 1].std()),
        "mean_encoded_rate_per_cycle": float(rates.mean()),
        "max_encoded_rate_per_cycle": float(rates.max()),
        "rate_finite": bool(np.isfinite(rates).all()),
    }
    representation = None
    if collect:
        representation = {
            "prediction": np.concatenate(predictions),
            "target": np.concatenate(targets),
            "target_mask": np.concatenate(masks),
            "battery_id": np.asarray(ids),
            "dataset": np.asarray(datasets),
        }
    return rows, domain_rows, metric, diagnostics, representation


def train_cell(fold: str, seed: int, device: torch.device, epochs_override: int | None = None, selected_model_callback: Any | None = None) -> dict[str, Any]:
    set_seed(seed)
    corpus, data, split_path, train_idx, val_idx, stats, _global_reference = saed0.fold_setup(fold)
    train_ds = saed0.SAEDDataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = saed0.SAEDDataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = SAED3ElectrochemicalDynamicsModel(context_cycles=CONTEXT, horizon=HORIZON, query_count=QUERY_COUNT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else 40)
    patience = min(10, run_epochs)
    output = OUT / CELL / fold / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": "SAED3_ELECTROCHEMICAL_DEGRADATION_DYNAMICS_AUDIT",
        "cell": CELL,
        "fold": fold,
        "seed": seed,
        "architecture": "within-cycle local curve regions + two cross-cycle mechanism streams + shared state-anchored rate/integration operator",
        "input_variant": "N1A-V4_SOH_RAW",
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")),
        "outer_test_accessed": False,
        "target_labels_used": False,
        "eol_or_lifetime_input": False,
        "future_soh_input": False,
        "target_domain_statistics": False,
        "dataset_id_input": False,
        "corpus_sha256": file_sha256(corpus),
        "split_sha256": file_sha256(split_path),
        "lock_sha256": file_sha256(CONFIG_PATH),
        "optimizer": {"family": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": 1.0},
        "query_positions": {"count": QUERY_COUNT, "first": CONTEXT, "last": HORIZON - 1, "normalization": "global physical cycle index"},
        "rate_contract": {"rate_scale_encoded_soh_per_cycle": 0.002, "initial_logit_bias": -4.0, "integration_boundary": "trajectory_queries[:,0] == anchor_soh"},
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "initial_model_state_hash": tensor_state_hash(model),
        "device": str(device),
        "started_at": time.time(),
    }
    write_json(output / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        total_loss = 0.0
        order: list[int] = []
        for raw in train_loader:
            batch = saed0.batch_to_device(raw, device)
            order.extend(int(value) for value in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target, mask = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                loss = saed0.masked_mse(out.trajectory_queries, target, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
        orders.append({"epoch": epoch, "source_order_sha256": array_sha256(np.asarray(order, dtype=np.int64)), "sample_count": len(order)})
        _, _, val_metric, diagnostics, _ = metric_eval(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": total_loss / max(len(train_loader), 1), **val_metric, **diagnostics})
        print(json.dumps({"stage": "SAED3", "cell": CELL, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"no selected state for {CELL}/{fold}/seed{seed}")
    model.load_state_dict(best_state, strict=True)
    if selected_model_callback is not None:
        selected_model_callback(model=model, data=data, train_idx=train_idx, val_idx=val_idx, stats=stats, train_ds=train_ds, val_ds=val_ds, train_loader=train_loader, val_loader=val_loader, device=device, fold=fold, seed=seed, best_epoch=best_epoch, selected_metric=best_metric, initial_model_state_hash=manifest["initial_model_state_hash"])
    rows, domain_rows, val_metric, diagnostics, representation = metric_eval(model, val_loader, device, collect=True)
    write_csv(output / "training_history.csv", history)
    write_json(output / "training_order_hashes.json", {"epochs": orders, "loader_seed": seed})
    write_csv(output / "validation_per_battery.csv", rows)
    write_csv(output / "source_domain_risk.csv", domain_rows)
    write_json(output / "validation_metrics.json", val_metric)
    write_json(output / "dynamics_diagnostics.json", diagnostics)
    if representation is None:
        raise RuntimeError("missing validation predictions")
    np.savez_compressed(output / "validation_predictions.npz", **representation)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(output / "run_manifest.json", manifest)
    return {"cell": CELL, "fold": fold, "seed": seed, **val_metric, **diagnostics, "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": manifest["parameter_count"], "wall_time_seconds": manifest["wall_time_seconds"], "run_root": str(output.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": False}


def load_existing_row(fold: str, seed: int) -> dict[str, Any]:
    row = saed0.load_a0_row(fold, seed)
    row["cell"] = "R0_A0_ANCHOR_BASE"
    row["reused_from_protocol"] = "T1_TARGET_COORDINATE_MATCHED_SCREENING"
    return row


def aggregate(rows: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row["cell"]), []).append(row)
    summary = []
    for cell in ("R0_A0_ANCHOR_BASE", CELL):
        values = by_cell.get(cell, [])
        summary.append({
            "cell": cell,
            "seed_count": len(set(int(value["seed"]) for value in values)),
            "fold_seed_count": len(values),
            "mean_dataset_macro_mape_percent": float(np.mean([float(value["dataset_macro_mape_percent"]) for value in values])) if values else float("nan"),
            "mean_source_domain_risk_std_percent": float(np.mean([float(value.get("source_domain_risk_std_percent", np.nan)) for value in values])) if values else float("nan"),
            "outer_test_accessed": bool(any(bool(value.get("outer_test_accessed", False)) for value in values)),
        })
    write_csv(OUT / "summary_by_cell.csv", summary)
    contrasts = []
    for seed in seeds:
        baseline = {str(value["fold"]): float(value["dataset_macro_mape_percent"]) for value in by_cell.get("R0_A0_ANCHOR_BASE", []) if int(value["seed"]) == seed}
        dynamic = {str(value["fold"]): float(value["dataset_macro_mape_percent"]) for value in by_cell.get(CELL, []) if int(value["seed"]) == seed}
        if set(baseline) == set(FOLDS) and set(dynamic) == set(FOLDS):
            deltas = {fold: dynamic[fold] - baseline[fold] for fold in FOLDS}
            contrasts.append({"seed": seed, "mean_gain_pp_dynamic_vs_r0": float(np.mean([-value for value in deltas.values()])), "positive_folds": int(sum(value < 0 for value in deltas.values())), "fold_delta_pp_dynamic_minus_r0": deltas})
    write_json(OUT / "contrasts_vs_r0.json", contrasts)
    screen = {"status": "INCOMPLETE", "screen_seed": SCREEN_SEED, "rule": "mean gain >=0.03 pp, positive >=3/4 folds, no regression >0.10 pp"}
    current = next((item for item in contrasts if int(item["seed"]) == SCREEN_SEED), None)
    if current is not None:
        gains = [-float(value) for value in current["fold_delta_pp_dynamic_minus_r0"].values()]
        screen.update({"status": "PASS" if float(np.mean(gains)) >= 0.03 and sum(value > 0 for value in gains) >= 3 and min(gains) >= -0.10 else "FAIL", "mean_gain_pp": float(np.mean(gains)), "positive_folds": int(sum(value > 0 for value in gains)), "fold_gains_pp": current["fold_delta_pp_dynamic_minus_r0"], "minimum_gain_pp": float(min(gains))})
    write_json(OUT / "SAED3_SCREEN_GATE.json", screen)
    completion = {"status": "COMPLETE" if current is not None else "INCOMPLETE", "protocol": "SAED3_ELECTROCHEMICAL_DEGRADATION_DYNAMICS_AUDIT", "seeds": seeds, "folds": list(FOLDS), "cells": ["R0_A0_ANCHOR_BASE", CELL], "outer_test_accessed": False, "screen_gate": screen["status"]}
    write_json(OUT / "SAED3_COMPLETION.json", completion)
    return {"summary": summary, "contrasts": contrasts, "screen": screen, "completion": completion}


def structural_audit() -> dict[str, Any]:
    set_seed(2024)
    model = SAED3ElectrochemicalDynamicsModel()
    curves = torch.randn(2, CONTEXT, 4, 300)
    physical = torch.randn(2, CONTEXT, 3)
    mask = torch.ones(2, CONTEXT, dtype=torch.bool)
    anchor = torch.tensor([0.8, 0.95])
    with torch.no_grad():
        output = model(curves, physical, mask, anchor)
    first_error = float(torch.max(torch.abs(output.trajectory_queries[:, 0] - anchor)))
    payload = {
        "status": "PASS" if list(output.trajectory_queries.shape) == [2, QUERY_COUNT] and torch.isfinite(output.trajectory_queries).all() and torch.isfinite(output.rate_queries).all() and first_error <= 1e-7 else "FAIL",
        "protocol": "SAED3_ELECTROCHEMICAL_DEGRADATION_DYNAMICS_AUDIT",
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "trajectory_shape": list(output.trajectory_queries.shape),
        "rate_shape": list(output.rate_queries.shape),
        "mechanism_shape": list(output.mechanism_weights.shape),
        "anchor_boundary_max_abs_error": first_error,
        "finite_output": bool(torch.isfinite(output.trajectory_queries).all() and torch.isfinite(output.rate_queries).all()),
        "outer_test_accessed": False,
    }
    write_json(ROOT / "audit/SAED3_STRUCTURAL_AUDIT.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--seed", type=int, default=SCREEN_SEED)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    audit = structural_audit()
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if args.audit_only:
        return 0 if audit["status"] == "PASS" else 1
    if args.seed not in SEEDS or not args.folds or not set(args.folds).issubset(set(FOLDS)):
        raise SystemExit(f"seed must be in {SEEDS}; folds must be a non-empty subset of {FOLDS}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [load_existing_row(fold, args.seed) for fold in args.folds]
    for fold in args.folds:
        run_root = OUT / CELL / fold / f"seed{args.seed}"
        manifest_path = run_root / "run_manifest.json"
        metric_path = run_root / "validation_metrics.json"
        if manifest_path.is_file() and metric_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")).get("status") == "COMPLETE":
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            rows.append({"cell": CELL, "fold": fold, "seed": args.seed, **metric, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": True})
        else:
            rows.append(train_cell(fold, args.seed, device, args.epochs))
    result = aggregate(rows, [args.seed])
    print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
