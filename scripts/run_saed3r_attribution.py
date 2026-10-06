"""Run the predeclared SAED3 H/D attribution matrix.

H0 is the locked N1-C0 Transformer history path and H1 is the new
within-cycle/cross-cycle dual-axis history encoder.  D0 is the original direct
anchored readout.  D1 is a signed dynamics readout with cumulative irreversible
loss plus bounded local recovery.  R0/H0D0 is reused from the completed T1
true-anchor results; the other three cells are trained on source validation
only for the seed-2024 screen.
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
from src.models.saed3_electrochemical_dynamics import AttributionModel

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
SCREEN_SEED = 2024
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
CELLS = ("H0D0", "H1D0", "H0D1", "H1D1")
TRAIN_CELLS = ("H1D0", "H0D1", "H1D1")
OUT = ROOT / "results/saed3r_attribution"
LOCK = ROOT / "configs/SAED3R_2X2_ATTRIBUTION_LOCK.json"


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


def active_parameter_count(model: AttributionModel) -> int:
    """Count unique trainable graph parameters; base N1 extras are dead in H1."""
    if model.history in {"H0", "H0PM"}:
        modules = [model.base.cycle_encoder, model.base.history_blocks, model.base.history_norm, model.base.position, model.base.direct_head]
        if model.history == "H0PM":
            modules.append(model.h0_capacity_adapter)
    else:
        modules = [model.h1_encoder, model.direct_head]
    if model.decoder == "D1":
        modules.append(model.future_decoder)
    parameters: list[nn.Parameter] = []
    for module in modules:
        if module is None:
            continue
        if isinstance(module, nn.Parameter):
            parameters.append(module)
        else:
            parameters.extend(list(module.parameters()))
    return int(sum(parameter.numel() for parameter in {id(parameter): parameter for parameter in parameters}.values()))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metric_eval(model: AttributionModel, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval()
    rows: list[dict[str, Any]] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    ids: list[str] = []
    datasets: list[str] = []
    router_masses: list[np.ndarray] = []
    irreversible: list[np.ndarray] = []
    recovery: list[np.ndarray] = []
    with torch.no_grad():
        for raw in loader:
            batch = saed0.batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
            query_positions = model.future_decoder.query_positions if model.decoder == "D1" else model.base.query_positions
            full = n1.interpolate_queries(output.trajectory_queries.float(), query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if output.mechanism_weights is not None:
                router_masses.append(output.mechanism_weights.float().mean(dim=(1, 2)).cpu().numpy())
            if output.irreversible_rate is not None:
                irreversible.append(output.irreversible_rate.float().cpu().numpy())
                recovery.append(output.recovery.float().cpu().numpy())
            if collect:
                predictions.append(full.cpu().numpy())
                targets.append(batch["target"].cpu().numpy())
                masks.append(batch["target_mask"].cpu().numpy())
                ids.extend(str(value) for value in batch["battery_id"])
                datasets.extend(str(value) for value in batch["dataset"])
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domains = [{"domain": name, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for name, values in sorted(grouped.items())]
    domain_values = np.asarray([row["risk_mape_percent"] for row in domains], dtype=np.float64)
    metric = {
        "battery_count": len(rows),
        "dataset_count": len(domains),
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
    diagnostics: dict[str, Any] = {}
    if router_masses:
        router = np.concatenate(router_masses, axis=0)
        diagnostics.update({"mean_thermodynamic_router_mass": float(router[:, 0].mean()), "mean_kinetic_router_mass": float(router[:, 1].mean()), "router_mass_std": float(router[:, 1].std())})
    if irreversible:
        irr = np.concatenate(irreversible, axis=0)
        rec = np.concatenate(recovery, axis=0)
        diagnostics.update({"mean_irreversible_rate": float(irr.mean()), "max_irreversible_rate": float(irr.max()), "mean_recovery": float(rec.mean()), "max_abs_recovery": float(np.abs(rec).max()), "signed_decoder_finite": bool(np.isfinite(irr).all() and np.isfinite(rec).all())})
    representation = None
    if collect:
        representation = {"prediction": np.concatenate(predictions), "target": np.concatenate(targets), "target_mask": np.concatenate(masks), "battery_id": np.asarray(ids), "dataset": np.asarray(datasets)}
    return rows, domains, metric, diagnostics, representation


def load_r0(fold: str, seed: int) -> dict[str, Any]:
    row = saed0.load_a0_row(fold, seed)
    row["cell"] = "H0D0"
    row["history"] = "H0_original_transformer"
    row["decoder"] = "D0_direct_anchor"
    return row


def train_cell(fold: str, cell: str, seed: int, device: torch.device, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    history, decoder = cell[:2], cell[2:]
    corpus, data, split_path, train_idx, val_idx, stats, _global = saed0.fold_setup(fold)
    train_ds = saed0.SAEDDataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = saed0.SAEDDataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = AttributionModel(history, decoder, context_cycles=CONTEXT, horizon=HORIZON, query_count=QUERY_COUNT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else 40)
    patience = min(10, run_epochs)
    output = OUT / cell / fold / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": "SAED3R_2X2_HISTORY_DECODER_ATTRIBUTION",
        "cell": cell,
        "history_encoder": {"H0": "N1-C0 GlobalConv + 4-layer Transformer", "H1": "within-cycle local curve regions + dual cross-cycle mechanism streams"}[history],
        "future_decoder": {"D0": "direct anchored trajectory head", "D1": "signed irreversible-loss + bounded-recovery dynamics"}[decoder],
        "fold": fold,
        "seed": seed,
        "input_variant": "N1A-V4_SOH_RAW",
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")),
        "outer_test_accessed": False,
        "target_labels_used": True,
        "source_validation_labels_used": True,
        "target_domain_labels_used": False,
        "eol_or_lifetime_input": False,
        "future_soh_input": False,
        "target_domain_statistics": False,
        "dataset_id_input": False,
        "corpus_sha256": file_sha256(corpus),
        "split_sha256": file_sha256(split_path),
        "lock_sha256": file_sha256(LOCK),
        "optimizer": {"family": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": 1.0},
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "active_parameter_count": active_parameter_count(model),
        "initial_model_state_hash": tensor_state_hash(model),
        "base_n1_initial_model_state_hash": tensor_state_hash(model.base),
        "direct_head_initial_hash": tensor_state_hash(model.direct_head),
        "h1_encoder_initial_hash": tensor_state_hash(model.h1_encoder) if model.h1_encoder is not None else None,
        "d1_decoder_initial_hash": tensor_state_hash(model.future_decoder) if model.future_decoder is not None else None,
        "matching_contract": {
            "h0d0_exact_n1_path": history == "H0" and decoder == "D0",
            "same_h1_initialization_across_decoders": "fixed isolated seed 170911",
            "same_d1_initialization_across_encoders": "fixed isolated seed 170912",
            "d0_direct_head_source": "exact N1-C0 direct_head for H0; copied exact weights for H1",
            "d1_first_query_cycle": 101,
            "d1_integration_boundary_cycle": 100,
            "d1_recovery": "epsilon*tanh(raw recovery), epsilon=0.05 encoded SOH; no horizon ramp",
        },
        "device": str(device),
        "started_at": time.time(),
    }
    write_json(output / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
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
                output_batch = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["anchor_soh"])
                target, mask = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                loss = saed0.masked_mse(output_batch.trajectory_queries, target, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
        order_hashes.append({"epoch": epoch, "source_order_sha256": array_sha256(np.asarray(order, dtype=np.int64)), "sample_count": len(order)})
        _, _, val_metric, diagnostics, _ = metric_eval(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"epoch": epoch, "train_loss": total_loss / max(len(train_loader), 1), **val_metric, **diagnostics})
        print(json.dumps({"stage": "SAED3-2x2", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
    rows, domains, val_metric, diagnostics, representation = metric_eval(model, val_loader, device, collect=True)
    write_csv(output / "training_history.csv", history_rows)
    write_json(output / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed})
    write_csv(output / "validation_per_battery.csv", rows)
    write_csv(output / "source_domain_risk.csv", domains)
    write_json(output / "validation_metrics.json", val_metric)
    write_json(output / "decoder_diagnostics.json", diagnostics)
    if representation is None:
        raise RuntimeError("missing validation predictions")
    # Validation predictions are used in-memory for metrics only; retaining
    # full [battery, 5000] arrays is unnecessary for this attribution audit.
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "validation_predictions_retained": False, "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(output / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, **val_metric, **diagnostics, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "parameter_count": manifest["parameter_count"], "wall_time_seconds": manifest["wall_time_seconds"], "run_root": str(output.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": False}


def aggregate(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row["cell"]), []).append(row)
    summary: list[dict[str, Any]] = []
    for cell in CELLS:
        values = by_cell.get(cell, [])
        summary.append({"cell": cell, "seed": seed, "fold_count": len(values), "mean_dataset_macro_mape_percent": float(np.mean([float(value["dataset_macro_mape_percent"]) for value in values])) if values else float("nan"), "mean_source_domain_risk_std_percent": float(np.mean([float(value.get("source_domain_risk_std_percent", np.nan)) for value in values])) if values else float("nan"), "outer_test_accessed": bool(any(bool(value.get("outer_test_accessed", False)) for value in values))})
    write_csv(OUT / "summary_by_cell.csv", summary)
    baseline = {str(value["fold"]): float(value["dataset_macro_mape_percent"]) for value in by_cell.get("H0D0", [])}
    contrasts: list[dict[str, Any]] = []
    for cell in ("H1D0", "H0D1", "H1D1"):
        current = {str(value["fold"]): float(value["dataset_macro_mape_percent"]) for value in by_cell.get(cell, [])}
        if set(current) == set(FOLDS) and set(baseline) == set(FOLDS):
            delta = {fold: current[fold] - baseline[fold] for fold in FOLDS}
            contrasts.append({"cell": cell, "mean_gain_pp_vs_h0d0": float(np.mean([-value for value in delta.values()])), "positive_folds_vs_h0d0": int(sum(value < 0 for value in delta.values())), "fold_delta_pp_current_minus_h0d0": delta})
    write_json(OUT / "contrasts_vs_h0d0.json", contrasts)
    h1d0 = next((item for item in contrasts if item["cell"] == "H1D0"), None)
    h0d1 = next((item for item in contrasts if item["cell"] == "H0D1"), None)
    h1d1 = next((item for item in contrasts if item["cell"] == "H1D1"), None)
    decision = {
        "status": "COMPLETE" if len(contrasts) == 3 else "INCOMPLETE",
        "encoder_question": "H1D0 versus H0D0",
        "decoder_question": "H0D1 versus H0D0",
        "full_combination": "H1D1",
        "contrasts": {"H1D0": h1d0, "H0D1": h0d1, "H1D1": h1d1},
        "interpretation": "lower dataset-macro MAPE is better; no promotion gate is applied before the matched attribution is observed",
        "outer_test_accessed": False,
    }
    write_json(OUT / "SAED3R_ATTRIBUTION_DECISION.json", decision)
    write_json(OUT / "SAED3R_ATTRIBUTION_COMPLETION.json", {"status": decision["status"], "protocol": "SAED3R_2X2_HISTORY_DECODER_ATTRIBUTION", "seed": seed, "folds": list(FOLDS), "cells": list(CELLS), "outer_test_accessed": False})
    return {"summary": summary, "contrasts": contrasts, "decision": decision}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--cells", nargs="*", default=list(TRAIN_CELLS))
    parser.add_argument("--seed", type=int, default=SCREEN_SEED)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    if args.seed not in SEEDS or not args.folds or not set(args.folds).issubset(set(FOLDS)) or not args.cells or not set(args.cells).issubset(set(TRAIN_CELLS)):
        raise SystemExit(f"seed must be in {SEEDS}; folds subset {FOLDS}; train cells subset {TRAIN_CELLS}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [load_r0(fold, args.seed) for fold in args.folds]
    for cell in args.cells:
        for fold in args.folds:
            root = OUT / cell / fold / f"seed{args.seed}"
            manifest_path = root / "run_manifest.json"
            metric_path = root / "validation_metrics.json"
            meta = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            reusable = (
                manifest_path.is_file() and metric_path.is_file()
                and meta.get("status") == "COMPLETE"
                and meta.get("protocol") == "SAED3R_2X2_HISTORY_DECODER_ATTRIBUTION"
                and meta.get("lock_sha256") == file_sha256(LOCK)
                and int(meta.get("optimizer", {}).get("epochs", -1)) == 40
            )
            if reusable:
                metric = json.loads(metric_path.read_text(encoding="utf-8"))
                rows.append({"cell": cell, "fold": fold, "seed": args.seed, **metric, "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": True})
            else:
                rows.append(train_cell(fold, cell, args.seed, device, args.epochs))
    result = aggregate(rows, args.seed)
    print(json.dumps(result["decision"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
