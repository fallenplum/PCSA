"""N6 follow-up ablation: auxiliary supervision versus learned fusion.

R0/R2 are the completed N6 direct/factorized cells.  This script runs the
missing R1 cell and the matched-restart S1/S2 cells.  S0 is the locked N4R
matched H0 restart result and is referenced without duplicating its artifacts.
"""
from __future__ import annotations

import copy
import csv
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
import run_n6_factorized_decoder as n6
import n4r_common as n4r


ABLATION_ROOT = ROOT / "results/n6_ablation"
R1_CELL = "R1_DIRECT_AUX"
S1_CELL = "S1_RESTART_AUX"
S2_CELL = "S2_RESTART_AUX_FUSION"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_from_scratch_factor(fold_targets: n6.FoldTargets, device: torch.device) -> n6.N6FactorizedModel:
    n6.set_seed(n6.SEED)
    base = n6.N1HistoryQueryModel(
        "N1-C0_DIRECT",
        d_model=int(n6.DIRECT_CONFIG["d_model"]),
        history_layers=int(n6.DIRECT_CONFIG["history_layers"]),
        n_heads=int(n6.DIRECT_CONFIG["n_heads"]),
        hidden_dim=int(n6.DIRECT_CONFIG["hidden_dim"]),
        dropout=float(n6.DIRECT_CONFIG["dropout"]),
        query_count=n6.QUERY_COUNT,
        context_cycles=n6.CONTEXT,
        horizon=n6.HORIZON,
    ).to(device)
    direct_state = copy.deepcopy(base.state_dict())
    n6.set_seed(n6.SEED)
    factor_base = n6.N1HistoryQueryModel(
        "N1-C0_DIRECT",
        d_model=int(n6.DIRECT_CONFIG["d_model"]),
        history_layers=int(n6.DIRECT_CONFIG["history_layers"]),
        n_heads=int(n6.DIRECT_CONFIG["n_heads"]),
        hidden_dim=int(n6.DIRECT_CONFIG["hidden_dim"]),
        dropout=float(n6.DIRECT_CONFIG["dropout"]),
        query_count=n6.QUERY_COUNT,
        context_cycles=n6.CONTEXT,
        horizon=n6.HORIZON,
    ).to(device)
    factor_base.load_state_dict(direct_state, strict=True)
    return n6.N6FactorizedModel(factor_base, fold_targets).to(device)


def build_restart_factor(fold: str, fold_targets: n6.FoldTargets, device: torch.device) -> tuple[n6.N6FactorizedModel, Path]:
    cfg = n4r.config()
    base, checkpoint, _ = n4r.load_checkpoint("N4-R0_MEAN", fold, cfg, device)
    return n6.N6FactorizedModel(base, fold_targets).to(device), checkpoint


def initial_equivalence(model: n6.N6FactorizedModel, dataset: n6.Dataset, device: torch.device, cell: str, fold: str) -> dict[str, Any]:
    model.eval()
    loader = DataLoader(dataset, batch_size=min(2, len(dataset)), shuffle=False, num_workers=0)
    batch = n6.batch_to_device(next(iter(loader)), device)
    with torch.no_grad():
        factor_output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
        base_output = model.base(batch["curves"], batch["physical"], batch["cycle_mask"])
    max_diff = float(torch.max(torch.abs(factor_output.trajectory_queries - base_output.trajectory_queries)).item())
    gate = float(model.fusion_gate.detach().cpu())
    return {
        "cell": cell,
        "fold": fold,
        "fusion_gate_initial": gate,
        "fusion_alpha_initial": float(torch.tanh(model.fusion_gate.detach()).cpu()),
        "max_abs_trajectory_difference_vs_base": max_diff,
        "zero_initialized": bool(gate == 0.0 and max_diff <= 1e-7),
    }


def train_augmented(
    model: n6.N6FactorizedModel,
    fold_targets: n6.FoldTargets,
    cell: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    start_kind: str,
    checkpoint: Path | None,
    fusion_trainable: bool,
) -> dict[str, Any]:
    if not fusion_trainable:
        model.fusion_gate.requires_grad_(False)
        model.fusion_gate.data.zero_()
    else:
        model.fusion_gate.requires_grad_(True)
    n6.set_seed(n6.SEED)
    train_loader.generator.manual_seed(n6.SEED)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=n6.LR,
        weight_decay=n6.WEIGHT_DECAY,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, n6.EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for raw in train_loader:
            batch = n6.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n6.n1a.query_targets(
                    batch["target"], batch["target_mask"], torch.from_numpy(n6.QUERY_INDICES).long().to(device)
                )
                loss = n6.masked_loss(output.trajectory_queries, target_q, mask_q)
                loss = loss + n6.SHAPE_LOSS_WEIGHT * nn.functional.mse_loss(output.shape_scaled, batch["factor_z"])
                loss = loss + n6.LIFE_LOSS_WEIGHT * nn.functional.mse_loss(output.life_scaled, batch["factor_u"])
                loss = loss + n6.LEVEL_LOSS_WEIGHT * nn.functional.mse_loss(output.level_scaled, batch["factor_q0"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
        _, val_metric, _ = n6.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **val_metric})
        print(json.dumps({"cell": cell, "fold": fold_targets.fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= n6.PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"no best checkpoint for {cell}/{fold_targets.fold}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, representation = n6.evaluate(model, val_loader, device, collect=True)
    if representation is None:
        raise RuntimeError("missing validation representation")
    root = ABLATION_ROOT / cell / fold_targets.fold / f"seed{n6.SEED}"
    n6.write_csv(root / "training_history.csv", history)
    n6.write_csv(root / "validation_per_battery.csv", val_rows)
    n6.write_json(root / "validation_metrics.json", val_metric)
    n6.write_csv(root / "horizon_error.csv", n6.horizon_rows(representation, fold_targets.fold, cell))
    n6.n1a.save_horizon_and_trajectory(root, val_rows, representation)
    manifest = {
        "status": "COMPLETE",
        "cell": cell,
        "fold": fold_targets.fold,
        "seed": n6.SEED,
        "start_kind": start_kind,
        "checkpoint_path": str(checkpoint) if checkpoint else None,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "trainable_parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "wall_time_seconds": time.time() - started,
        "outer_test_accessed": False,
        "input_variant": n6.INPUT_VARIANT,
        "auxiliary_supervision": True,
        "fusion_trainable": fusion_trainable,
        "fusion_gate_final": float(model.fusion_gate.detach().cpu()),
        "fusion_alpha_final": float(torch.tanh(model.fusion_gate.detach()).cpu()),
    }
    n6.write_json(root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold_targets.fold, "seed": n6.SEED, "status": "COMPLETE", **val_metric, "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": manifest["parameter_count"], "trainable_parameter_count": manifest["trainable_parameter_count"], "wall_time_seconds": manifest["wall_time_seconds"], "outer_test_accessed": False, "input_variant": n6.INPUT_VARIANT, "fusion_alpha_final": manifest["fusion_alpha_final"], "run_root": str(root.relative_to(ROOT)).replace("\\", "/")}


def existing_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n6_summary = read_csv(ROOT / "results/n6_comparison/summary.csv")
    for row in n6_summary:
        cell = "R0_DIRECT" if row["model"] == "DIRECT" else "R2_AUX_FUSION"
        rows.append({"track": "R", "cell": cell, "fold": row["fold"], "status": "COMPLETE", "seed": 2024, "dataset_macro_mape_percent": float(row["dataset_macro_mape_percent"]), "battery_macro_mape_percent": float(row["battery_macro_mape_percent"]), "mae": float(row["mae"]), "rmse": float(row["rmse"]), "best_epoch": row["best_epoch"], "epochs_ran": row["epochs_ran"], "parameter_count": row["parameter_count"], "outer_test_accessed": False, "input_variant": row["input_variant"], "fusion_alpha_final": float(row["fusion_alpha_final"]) if row.get("fusion_alpha_final") else 0.0, "artifact_ref": f"results/n6_{'direct' if cell.startswith('R0') else 'factorized'}/{row['fold']}"})
    n4_summary = read_csv(ROOT / "results/n4r_checkpoint_start/summary.csv")
    for row in n4_summary:
        if row["cell"] != "N4R-C1_H0_RESTART_FT":
            continue
        rows.append({"track": "S", "cell": "S0_RESTART_H0", "fold": row["fold"], "status": "COMPLETE", "seed": 2024, "dataset_macro_mape_percent": float(row["dataset_macro_mape_percent"]), "battery_macro_mape_percent": float(row["battery_macro_mape_percent"]), "mae": float(row["mae"]), "rmse": float(row["rmse"]), "best_epoch": row["best_epoch"], "epochs_ran": row["epochs_ran"], "parameter_count": row["total_instantiated_parameters"], "outer_test_accessed": False, "input_variant": "N1A-V4_SOH_RAW", "fusion_alpha_final": 0.0, "artifact_ref": row["run_root"]})
    return rows


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    existing = existing_rows()
    new_rows: list[dict[str, Any]] = []
    equivalence: list[dict[str, Any]] = []
    split_hashes: dict[str, str] = {}
    for fold in n6.FOLDS:
        data, train_idx, val_idx, split_path = n6.load_fold(fold)
        targets = n6.build_fold_targets(fold, data, train_idx, val_idx, split_path)
        split_hashes[fold] = targets.split_sha256
        stats = n6.n1.fit_stats(data, train_idx)
        train_ds = n6.N6Dataset(targets, train_idx, stats)
        val_ds = n6.N6Dataset(targets, val_idx, stats)
        train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(n6.SEED))
        val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)

        r1 = build_from_scratch_factor(targets, device)
        equivalence.append(initial_equivalence(r1, val_ds, device, R1_CELL, fold))
        new_rows.append({"track": "R", **train_augmented(r1, targets, R1_CELL, train_loader, val_loader, device, "from_scratch_N1-C0", None, False)})
        del r1
        if device.type == "cuda":
            torch.cuda.empty_cache()

        s1, checkpoint = build_restart_factor(fold, targets, device)
        equivalence.append(initial_equivalence(s1, val_ds, device, S1_CELL, fold))
        new_rows.append({"track": "S", **train_augmented(s1, targets, S1_CELL, train_loader, val_loader, device, "N4R_matched_restart_H0", checkpoint, False)})
        del s1
        if device.type == "cuda":
            torch.cuda.empty_cache()

        s2, checkpoint = build_restart_factor(fold, targets, device)
        equivalence.append(initial_equivalence(s2, val_ds, device, S2_CELL, fold))
        new_rows.append({"track": "S", **train_augmented(s2, targets, S2_CELL, train_loader, val_loader, device, "N4R_matched_restart_H0", checkpoint, True)})
        del s2
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_rows = existing + new_rows
    n6.write_csv(ABLATION_ROOT / "per_fold.csv", all_rows)
    means: list[dict[str, Any]] = []
    for cell in sorted({str(row["cell"]) for row in all_rows}):
        subset = [row for row in all_rows if row["cell"] == cell]
        means.append({"track": subset[0]["track"], "cell": cell, "fold_count": len(subset), "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in subset])), "mean_mae": float(np.mean([float(row["mae"]) for row in subset])), "mean_rmse": float(np.mean([float(row["rmse"]) for row in subset])), "outer_test_accessed": False})
    n6.write_csv(ABLATION_ROOT / "comparison_summary.csv", means)
    zero_status = all(row["zero_initialized"] for row in equivalence)
    write_json(ROOT / "audit/N6_ABLATION_INITIAL_EQUIVALENCE.json", {"status": "PASS" if zero_status else "FAIL", "rows": equivalence, "outer_test_accessed": False})
    (ROOT / "audit/N6_ABLATION_INITIAL_EQUIVALENCE.md").write_text("# N6 Ablation Initial Equivalence\n\nStatus: **" + ("PASS" if zero_status else "FAIL") + "**\n\n" + "\n".join(f"- {x['cell']} / {x['fold']}: max trajectory difference {x['max_abs_trajectory_difference_vs_base']:.3g}, zero initialized={x['zero_initialized']}" for x in equivalence) + "\n", encoding="utf-8")
    protocol = {"status": "PASS", "protocol": "N6_R0_R1_R2_AND_S0_S1_S2_ABLATION", "seed": 2024, "folds": list(n6.FOLDS), "r0": "existing N6 direct from scratch", "r1": "same N1-C0 from scratch plus auxiliary losses, fusion fixed alpha=0", "r2": "existing N6 auxiliary supervision plus learned fusion", "s0": "existing N4R matched restart H0", "s1": "N4R matched restart H0 plus auxiliary losses, fusion fixed alpha=0", "s2": "N4R matched restart H0 plus auxiliary losses and learned fusion", "input_variant": n6.INPUT_VARIANT, "same_validation_selection": True, "pca_fit": "source_train_only per fold", "oracle_inputs_at_inference": False, "outer_test_accessed": False, "multi_seed": False, "split_hashes": split_hashes}
    write_json(ROOT / "audit/N6_ABLATION_PROTOCOL.json", protocol)
    write_json(ROOT / "configs/N6_ABLATION_LOCK.json", protocol)
    direct = {row["fold"]: float(row["dataset_macro_mape_percent"]) for row in all_rows if row["cell"] == "R0_DIRECT"}
    report = ["# N6 R/S Ablation Report", "", "Protocol: single seed 2024, four development folds, N1A-V4_SOH_RAW, source-validation dataset-macro MAPE selection, no outer test.", "", "## Cells", "", "| Track | Cell | Mean dataset-macro MAPE (%) | Relative to R0 |"]
    for row in means:
        cell_rows = [item for item in all_rows if item["cell"] == row["cell"]]
        rel = 1.0 - float(row["mean_dataset_macro_mape_percent"]) / float(np.mean(list(direct.values())))
        report.append(f"| {row['track']} | {row['cell']} | {row['mean_dataset_macro_mape_percent']:.6f} | {rel:+.4%} |")
    report.extend(["", "R1 isolates auxiliary supervision with fusion alpha fixed at zero. R2 is the existing N6 learned-fusion cell. S0 is the existing N4R matched-restart H0 result; S1 and S2 use the same restart initialization and budget.", "", "## Boundary", "", "This is a single-seed development-fold ablation. It does not establish multi-seed stability or outer-test generalization."])
    (ROOT / "report/N6_ABLATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "new_rows": len(new_rows), "initial_equivalence": "PASS" if zero_status else "FAIL", "means": means}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
