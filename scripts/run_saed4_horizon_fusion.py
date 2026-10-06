"""Run the locked SAED-4 global/local horizon-fusion attribution matrix.

The matrix is deliberately small and auditable: F0 is a summary-only generic
capacity control, F1 adds the electrochemical local encoder with a static gate,
and F2 uses the same local encoder with a horizon-conditioned gate.  All cells
have the same active parameter count and use the same direct anchored decoder.
No checkpoints or prediction arrays are written.
"""
from __future__ import annotations

import argparse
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
import run_n1a_input_attribution as n1a
import run_saed0 as saed0
import run_saed3r_attribution as parent
from src.models.saed4_horizon_fusion.model import (
    SAED4HorizonFusionModel,
    active_parameter_count,
    component_hash,
)

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
CELLS = ("F0", "F1", "F2")
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
OUT = ROOT / "results/saed4_horizon_fusion"
LOCK = ROOT / "configs/SAED4_HORIZON_ADAPTIVE_GLOBAL_LOCAL_FUSION_LOCK.json"
PROTOCOL = "SAED4_HORIZON_ADAPTIVE_GLOBAL_LOCAL_FUSION"
ACTIVE_PARAMETER_COUNT = 1_480_452


def write_json(path: Path, payload: Any) -> None:
    parent.write_json(path, payload)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    parent.write_csv(path, rows, fields)


def trainable_parameter_names(model: nn.Module) -> list[str]:
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def structural_probe() -> dict[str, Any]:
    """Verify parameter and static/adaptive gate contracts without labels."""
    models = {cell: SAED4HorizonFusionModel(cell) for cell in CELLS}
    counts = {cell: active_parameter_count(model) for cell, model in models.items()}
    local_counts = {cell: int(sum(p.numel() for p in model.local_encoder.parameters())) for cell, model in models.items()}
    fusion_hashes = {cell: component_hash(model.fusion) for cell, model in models.items()}
    decoder_hashes = {cell: component_hash(model.direct_decoder) for cell, model in models.items()}
    local_hashes = {cell: component_hash(model.local_encoder) for cell, model in models.items()}
    probe = torch.randn(2, 100, 4, 300)
    physical = torch.randn(2, 100, 3)
    mask = torch.ones(2, 100, dtype=torch.bool)
    anchor = torch.full((2,), 0.9)
    gate_stats: dict[str, Any] = {}
    with torch.no_grad():
        for cell, model in models.items():
            output = model(probe, physical, mask, anchor)
            query_std = output.fusion_gate.std(dim=1).max().item()
            gate_stats[cell] = {
                "trajectory_shape": list(output.trajectory_queries.shape),
                "fusion_gate_shape": list(output.fusion_gate.shape),
                "query_axis_gate_std_max": float(query_std),
                "finite": bool(torch.isfinite(output.trajectory_queries).all() and torch.isfinite(output.fusion_gate).all()),
            }
    result = {
        "protocol": PROTOCOL,
        "status": "PASS" if all(value == ACTIVE_PARAMETER_COUNT for value in counts.values()) else "FAIL",
        "active_parameter_count": counts,
        "expected_active_parameter_count": ACTIVE_PARAMETER_COUNT,
        "local_or_generic_parameter_count": local_counts,
        "fusion_hashes": fusion_hashes,
        "decoder_hashes": decoder_hashes,
        "local_hashes": local_hashes,
        "shared_fusion_decoder_initialization": len(set(fusion_hashes.values())) == 1 and len(set(decoder_hashes.values())) == 1,
        "shared_f1_f2_local_initialization": local_hashes["F1"] == local_hashes["F2"],
        "f0_generic_is_distinct": local_hashes["F0"] != local_hashes["F1"],
        "f1_static_gate_query_axis_constant": gate_stats["F1"]["query_axis_gate_std_max"] < 1e-6,
        "f2_adaptive_gate_has_query_variation": gate_stats["F2"]["query_axis_gate_std_max"] > 1e-8,
        "gate_stats": gate_stats,
    }
    result["status"] = "PASS" if all(
        [
            result["status"] == "PASS",
            result["shared_fusion_decoder_initialization"],
            result["shared_f1_f2_local_initialization"],
            result["f0_generic_is_distinct"],
            result["f1_static_gate_query_axis_constant"],
            result["f2_adaptive_gate_has_query_variation"],
            all(item["finite"] for item in gate_stats.values()),
        ]
    ) else "FAIL"
    write_json(OUT / "SAED4_STRUCTURAL_AUDIT.json", result)
    return result


def set_seed(seed: int) -> None:
    parent.set_seed(seed)


def train_cell(fold: str, cell: str, seed: int, device: torch.device, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    corpus, data, split_path, train_idx, val_idx, stats, _global = saed0.fold_setup(fold)
    train_ds = saed0.SAEDDataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = saed0.SAEDDataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = SAED4HorizonFusionModel(cell, context_cycles=CONTEXT, horizon=HORIZON, query_count=QUERY_COUNT).to(device)
    if active_parameter_count(model) != ACTIVE_PARAMETER_COUNT:
        raise AssertionError(f"active parameter mismatch for {cell}: {active_parameter_count(model)}")
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else 40)
    patience = min(10, run_epochs)
    output = OUT / cell / fold / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    all_param_count = int(sum(parameter.numel() for parameter in model.parameters()))
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": PROTOCOL,
        "cell": cell,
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
        "corpus_sha256": parent.file_sha256(corpus),
        "split_sha256": parent.file_sha256(split_path),
        "lock_sha256": parent.file_sha256(LOCK),
        "optimizer": {"family": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": 1.0},
        "parameter_count": all_param_count,
        "active_parameter_count": active_parameter_count(model),
        "trainable_parameter_names_sha256": parent.array_sha256(np.asarray(trainable_parameter_names(model), dtype="U")),
        "initial_model_state_hash": parent.tensor_state_hash(model),
        "initial_global_hash": component_hash(model.base),
        "initial_local_or_generic_hash": component_hash(model.local_encoder),
        "initial_fusion_hash": component_hash(model.fusion),
        "initial_direct_decoder_hash": component_hash(model.direct_decoder),
        "matching_contract": {
            "same_active_parameter_count": ACTIVE_PARAMETER_COUNT,
            "f0_reads_only_h0_summary": cell == "F0",
            "f1_static_fusion": cell == "F1",
            "f2_horizon_conditioned_fusion": cell == "F2",
            "same_f1_f2_local_initialization": "fixed isolated seed 170911",
            "same_fusion_decoder_initialization": "fixed isolated seed 170914",
            "direct_anchor": "SOH_100 + direct residual D(z_h,h)",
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
            nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
        order_hashes.append({"epoch": epoch, "source_order_sha256": parent.array_sha256(np.asarray(order, dtype=np.int64)), "sample_count": len(order)})
        _, _, val_metric, diagnostics, _ = parent.metric_eval(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"epoch": epoch, "train_loss": total_loss / max(len(train_loader), 1), **val_metric, **diagnostics})
        print(json.dumps({"stage": "SAED4", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
    rows, domains, val_metric, diagnostics, representation = parent.metric_eval(model, val_loader, device, collect=True)
    write_csv(output / "training_history.csv", history_rows)
    write_json(output / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed})
    write_csv(output / "validation_per_battery.csv", rows)
    write_csv(output / "source_domain_risk.csv", domains)
    write_json(output / "validation_metrics.json", val_metric)
    write_json(output / "decoder_diagnostics.json", diagnostics)
    if representation is None:
        raise RuntimeError("missing validation predictions")
    # The representation is used for in-memory metric aggregation only.  No
    # prediction arrays or checkpoints are retained on disk.
    manifest.update({
        "status": "COMPLETE",
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "selected_model_state_hash": parent.tensor_state_hash(model),
        "validation_predictions_retained": False,
        "checkpoint_retained": False,
        "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
    })
    write_json(output / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, **val_metric, **diagnostics, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "parameter_count": manifest["parameter_count"], "active_parameter_count": manifest["active_parameter_count"], "wall_time_seconds": manifest["wall_time_seconds"], "run_root": str(output.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": False}


def load_completed_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in CELLS:
        for fold in FOLDS:
            for seed in SEEDS:
                root = OUT / cell / fold / f"seed{seed}"
                manifest_path = root / "run_manifest.json"
                metric_path = root / "validation_metrics.json"
                if not manifest_path.is_file() or not metric_path.is_file():
                    continue
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("status") != "COMPLETE":
                    continue
                metric = json.loads(metric_path.read_text(encoding="utf-8"))
                rows.append({"cell": cell, "fold": fold, "seed": seed, **metric, "active_parameter_count": manifest.get("active_parameter_count"), "run_root": str(root.relative_to(ROOT)).replace("\\", "/"), "outer_test_accessed": False, "reused": True})
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: (str(row["cell"]), int(row["seed"]), str(row["fold"])))
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    by_cell_seed: list[dict[str, Any]] = []
    for cell in CELLS:
        for seed in SEEDS:
            values = [row for row in rows if row["cell"] == cell and int(row["seed"]) == seed]
            by_cell_seed.append({
                "cell": cell,
                "seed": seed,
                "fold_count": len(values),
                "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in values])) if values else float("nan"),
                "mean_source_domain_risk_std_percent": float(np.mean([float(row.get("source_domain_risk_std_percent", np.nan)) for row in values])) if values else float("nan"),
                "outer_test_accessed": bool(any(bool(row.get("outer_test_accessed", False)) for row in values)),
            })
    write_csv(OUT / "summary_by_cell_seed.csv", by_cell_seed)
    across: list[dict[str, Any]] = []
    for cell in CELLS:
        values = [item for item in by_cell_seed if item["cell"] == cell]
        across.append({
            "cell": cell,
            "seed_count": len(values),
            "mean_of_seed_means_dataset_macro_mape_percent": float(np.mean([item["mean_dataset_macro_mape_percent"] for item in values])) if values else float("nan"),
            "seed_std_dataset_macro_mape_percent": float(np.std([item["mean_dataset_macro_mape_percent"] for item in values])) if values else float("nan"),
            "positive_fold_count_not_applicable": "see contrasts",
            "outer_test_accessed": bool(any(item["outer_test_accessed"] for item in values)),
        })
    write_csv(OUT / "summary_across_seeds.csv", across)
    contrasts: list[dict[str, Any]] = []
    for left, right in (("F2", "F0"), ("F2", "F1"), ("F1", "F0")):
        for seed in SEEDS:
            lmap = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == left and int(row["seed"]) == seed}
            rmap = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == right and int(row["seed"]) == seed}
            if set(lmap) != set(FOLDS) or set(rmap) != set(FOLDS):
                continue
            delta = {fold: lmap[fold] - rmap[fold] for fold in FOLDS}
            contrasts.append({"left_cell": left, "right_cell": right, "seed": seed, "mean_gain_pp_left_vs_right": float(np.mean([-value for value in delta.values()])), "positive_fold_count": int(sum(value < 0 for value in delta.values())), "fold_delta_pp_left_minus_right": delta})
    write_csv(OUT / "contrasts_by_seed.csv", contrasts)
    summary_contrasts: dict[str, Any] = {}
    for left, right in (("F2", "F0"), ("F2", "F1"), ("F1", "F0")):
        values = [row for row in contrasts if row["left_cell"] == left and row["right_cell"] == right]
        summary_contrasts[f"{left}_vs_{right}"] = {
            "seed_count": len(values),
            "mean_gain_pp_across_seed_means": float(np.mean([row["mean_gain_pp_left_vs_right"] for row in values])) if values else float("nan"),
            "positive_seed_count": int(sum(row["mean_gain_pp_left_vs_right"] > 0 for row in values)),
            "positive_fold_count_total": int(sum(row["positive_fold_count"] for row in values)),
        }
    decision = {
        "status": "COMPLETE" if len(rows) == len(CELLS) * len(FOLDS) * len(SEEDS) and len(contrasts) == 9 else "INCOMPLETE",
        "protocol": PROTOCOL,
        "key_comparison": "F2 versus F0: adaptive global-local fusion versus generic matched capacity",
        "contrasts": summary_contrasts,
        "cell_means": across,
        "interpretation": "lower source-validation dataset-macro MAPE is better; positive gain means the left cell is lower than the right cell",
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
    }
    write_json(OUT / "SAED4_DECISION.json", decision)
    write_json(OUT / "SAED4_COMPLETION.json", {"status": decision["status"], "protocol": PROTOCOL, "folds": list(FOLDS), "seeds": list(SEEDS), "cells": list(CELLS), "fit_count": len(rows), "outer_test_accessed": False, "checkpoint_retained": False})
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--cells", nargs="*", default=list(CELLS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)) or not args.cells or not set(args.cells).issubset(set(CELLS)) or not args.seeds or not set(args.seeds).issubset(set(SEEDS)):
        raise SystemExit(f"folds subset {FOLDS}; cells subset {CELLS}; seeds subset {SEEDS}")
    OUT.mkdir(parents=True, exist_ok=True)
    probe = structural_probe()
    if args.probe_only:
        print(json.dumps(probe, ensure_ascii=False, indent=2), flush=True)
        return 0 if probe["status"] == "PASS" else 1
    if probe["status"] != "PASS":
        raise SystemExit("SAED4 structural probe failed; no training started")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        for cell in args.cells:
            for fold in args.folds:
                root = OUT / cell / fold / f"seed{seed}"
                manifest_path = root / "run_manifest.json"
                metric_path = root / "validation_metrics.json"
                reusable = False
                if manifest_path.is_file() and metric_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    reusable = (
                        manifest.get("status") == "COMPLETE"
                        and manifest.get("protocol") == PROTOCOL
                        and manifest.get("lock_sha256") == parent.file_sha256(LOCK)
                        and int(manifest.get("optimizer", {}).get("epochs", -1)) == int(args.epochs if args.epochs is not None else 40)
                        and int(manifest.get("active_parameter_count", -1)) == ACTIVE_PARAMETER_COUNT
                    )
                if reusable:
                    print(json.dumps({"stage": "SAED4", "cell": cell, "fold": fold, "seed": seed, "status": "REUSE_COMPLETE"}, ensure_ascii=False), flush=True)
                else:
                    train_cell(fold, cell, seed, device, args.epochs)
    rows = load_completed_rows()
    decision = aggregate(rows)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    return 0 if decision["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
