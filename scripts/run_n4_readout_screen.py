from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
from paper_bdtf.core import read_json, sha256, write_json
from run_n4_component_attribution import collect_component_attribution
from n4_common import (
    CONTEXT, FOLDS, HORIZON, QUERY_COUNT, SEED, VARIANTS, copy_locked_r0, core_hash,
    evaluate, load_config, load_model, make_loaders, masked_mse, norm_rows, save_prediction_artifacts,
    set_seed, write_csv,
)


def metric_mean(rows: list[dict[str, Any]], variant: str, fold: str) -> float:
    for row in rows:
        if row["variant"] == variant and row["fold"] == fold:
            return float(row["dataset_macro_mape_percent"])
    raise KeyError((variant, fold))


def active_parameter_count(model: nn.Module) -> int:
    prefixes = ("core.cycle_encoder", "core.position", "core.history_blocks", "core.history_norm", "core.direct_head", "adapter")
    return int(sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith(prefixes)))


def train_cell(variant: str, fold: str, config: dict[str, Any], checkpoint: Path, device: torch.device,
               epochs: int | None, component_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    corpus, data, split_path, train_idx, val_idx, stats, train_loader, train_eval_loader, val_loader = make_loaders(fold)
    model = load_model(variant, checkpoint, config, device)
    # The core was loaded from the same H0 checkpoint for every candidate.
    set_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_idx = torch.from_numpy(np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)).long().to(device)
    root = ROOT / "results/n4_dev" / variant / fold / f"seed{SEED}"
    root.mkdir(parents=True, exist_ok=True)
    total_params = int(sum(parameter.numel() for parameter in model.parameters()))
    active_params = active_parameter_count(model)
    manifest = {
        "status": "running", "variant": variant, "fold": fold, "seed": SEED,
        "side_module_seed": 3411, "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path),
        "config_sha256": sha256(ROOT / "configs/N4_READOUT_LOCK.json"), "outer_test_accessed": False,
        "total_instantiated_parameters": total_params, "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "active_forward_path_parameters": active_params, "additional_active_parameters_over_r0": active_params - 690784,
        "device": str(device), "core_state_hash": core_hash(model), "started_at": time.time(),
    }
    write_json(root / "run_manifest.json", manifest)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_metric = math.inf
    best_epoch = -1
    patience = 0
    history_rows: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    run_epochs = int(epochs or 40)
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        loss_sum = 0.0
        for raw in train_loader:
            batch = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in raw.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                loss = masked_mse(output.trajectory_queries, batch["target"][:, query_idx], batch["target_mask"][:, query_idx])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        _, validation_metric, _ = evaluate(model, val_loader, device, collect=False)
        current = validation_metric["dataset_macro_mape_percent"]
        history_rows.append({"epoch": epoch, "train_loss": loss_sum / max(len(train_loader), 1), **validation_metric})
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            patience = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            patience += 1
        print(json.dumps({"variant": variant, "fold": fold, "epoch": epoch, "val_dataset_macro_mape_percent": current, "best_epoch": best_epoch}), flush=True)
        if patience >= 10:
            break
    if best_state is None:
        raise RuntimeError(f"no best state for {variant}/{fold}")
    write_csv(root / "training_history.csv", history_rows)
    model.load_state_dict(best_state, strict=True)
    validation_rows, metric, packed = evaluate(model, val_loader, device, collect=True)
    if packed is None:
        raise RuntimeError("missing validation representation")
    save_prediction_artifacts(root, validation_rows, packed)
    write_json(root / "validation_metrics.json", metric)
    representation_rows, residual_rows = norm_rows(variant, fold, packed)
    if variant == "N4-R3_RECENT_GLOBAL_CONTRAST":
        component_summary, component_battery = collect_component_attribution(model, val_loader, device, fold, component_root)
    else:
        component_summary, component_battery = [], []
    peak_vram = int(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else None
    manifest.update({
        "status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history_rows),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "finished_at": time.time(), "wall_time_seconds": time.time() - started, "peak_vram_mb": peak_vram,
    })
    write_json(root / "run_manifest.json", manifest)
    # No checkpoint or latent NPZ is retained: best_state is released after this cell.
    del best_state, model
    row = {"variant": variant, "fold": fold, "seed": SEED, "status": "COMPLETE", **metric,
           "best_epoch": best_epoch, "epochs_ran": len(history_rows), "wall_time_seconds": manifest["wall_time_seconds"],
           "peak_vram_mb": peak_vram, "total_instantiated_parameters": total_params,
           "trainable_parameters": manifest["trainable_parameters"], "active_forward_path_parameters": active_params,
           "additional_active_parameters_over_r0": active_params - 690784,
           "outer_test_accessed": False, "run_root": str(root.relative_to(ROOT)).replace("\\", "/")}
    return row, representation_rows, residual_rows, component_summary, component_battery


def aggregate(rows: list[dict[str, Any]], representation_rows: list[dict[str, Any]], residual_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]], component_battery_rows: list[dict[str, Any]]) -> None:
    result_root = ROOT / "results/n4_dev"
    write_csv(result_root / "summary.csv", rows)
    per_battery = []
    per_horizon = []
    for row in rows:
        root = ROOT / row["run_root"]
        battery_path = root / "validation_per_battery.csv"
        horizon_path = root / "horizon_error.csv"
        if battery_path.is_file():
            import csv
            with battery_path.open(encoding="utf-8-sig", newline="") as handle:
                for item in csv.DictReader(handle):
                    per_battery.append({"variant": row["variant"], "fold": row["fold"], "seed": row["seed"], **item})
        if horizon_path.is_file():
            import csv
            with horizon_path.open(encoding="utf-8-sig", newline="") as handle:
                for item in csv.DictReader(handle):
                    per_horizon.append({"variant": row["variant"], "fold": row["fold"], "seed": row["seed"], **item})
    write_csv(result_root / "per_battery.csv", per_battery)
    write_csv(result_root / "per_horizon.csv", per_horizon)
    pairs = (
        ("R0_to_R1", "N4-R0_MEAN", "N4-R1_GLOBAL_CTRL"),
        ("R1_to_R2", "N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY"),
        ("R0_to_R2", "N4-R0_MEAN", "N4-R2_RECENT_SUMMARY"),
        ("R2_to_R3", "N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST"),
        ("R1_to_R3", "N4-R1_GLOBAL_CTRL", "N4-R3_RECENT_GLOBAL_CONTRAST"),
        ("R0_to_R3", "N4-R0_MEAN", "N4-R3_RECENT_GLOBAL_CONTRAST"),
    )
    effects = []
    for name, left, right in pairs:
        gains = {fold: metric_mean(rows, left, fold) - metric_mean(rows, right, fold) for fold in FOLDS}
        effects.append({"contrast": name, "left": left, "right": right,
                        "mean_gain_pp": float(np.mean(list(gains.values()))),
                        "positive_folds": int(sum(value > 0 for value in gains.values())),
                        "fold_gains_pp": json.dumps(gains, sort_keys=True)})
    write_csv(result_root / "incremental_effects.csv", effects)
    efficiency = []
    for variant in VARIANTS:
        subset = [row for row in rows if row["variant"] == variant]
        reference = subset[0]
        mean_mape = float(np.mean([float(row["dataset_macro_mape_percent"]) for row in subset]))
        mean_gain = float(np.mean([metric_mean(rows, "N4-R0_MEAN", fold) - metric_mean(rows, variant, fold) for fold in FOLDS])) if variant != "N4-R0_MEAN" else 0.0
        added = float(reference.get("additional_active_parameters_over_r0", 0) or 0)
        efficiency.append({"variant": variant, "mean_mape_percent": mean_mape,
                          "total_instantiated_parameters": reference.get("total_instantiated_parameters", ""),
                          "trainable_parameters": reference.get("trainable_parameters", ""),
                          "active_forward_path_parameters": reference.get("active_forward_path_parameters", ""),
                          "additional_active_parameters_over_r0": reference.get("additional_active_parameters_over_r0", 0),
                          "mean_wall_time_seconds": float(np.mean([float(row.get("wall_time_seconds", 0)) for row in subset])),
                          "mean_peak_vram_mb": float(np.mean([float(row.get("peak_vram_mb", 0)) for row in subset])),
                          "gain_per_10k_added_active_parameters": "" if variant == "N4-R0_MEAN" or added <= 0 else mean_gain / added * 10000.0})
    write_csv(result_root / "parameter_efficiency.csv", efficiency)
    write_csv(ROOT / "results/n4_readout/representation_statistics.csv", representation_rows)
    write_csv(ROOT / "results/n4_readout/residual_statistics.csv", residual_rows)
    write_csv(ROOT / "results/n4_component_attribution/summary.csv", component_rows)
    write_csv(ROOT / "results/n4_component_attribution/per_battery.csv", component_battery_rows)
    effects_by_name = {row["contrast"]: row for row in effects}
    r1 = effects_by_name["R0_to_R1"]; r2 = effects_by_name["R1_to_R2"]; r3 = effects_by_name["R2_to_R3"]
    promotion = [row for row in effects if row["contrast"] in ("R0_to_R1", "R0_to_R2", "R0_to_R3") and row["mean_gain_pp"] > 0 and row["positive_folds"] >= 3]
    r0_to_r2 = effects_by_name["R0_to_R2"]
    r0_to_r3 = effects_by_name["R0_to_R3"]
    if r2["mean_gain_pp"] > 0 and r2["positive_folds"] >= 3 and r0_to_r2["mean_gain_pp"] > 0 and r0_to_r2["positive_folds"] >= 3:
        status = "N4_RECENT_SUMMARY_SUPPORTED"
    elif r3["mean_gain_pp"] > 0 and r3["positive_folds"] >= 3 and r0_to_r3["mean_gain_pp"] > 0 and r0_to_r3["positive_folds"] >= 3:
        status = "N4_RECENT_GLOBAL_CONTRAST_SUPPORTED"
    elif r1["mean_gain_pp"] > 0 and r1["positive_folds"] >= 3:
        status = "N4_EXTRA_CAPACITY_ONLY"
    elif not promotion:
        status = "N4_MEAN_POOLING_REMAINS_BEST"
    else:
        status = "N4_LOCAL_GAIN_ONLY"
    completion = {"status": "COMPLETE", "final_status": status, "seed": SEED, "folds": list(FOLDS),
                  "variants": list(VARIANTS), "outer_test_accessed": False, "p0_status": read_json(ROOT / "audit/N4_P0_STRUCTURAL_AUDIT.json")["status"],
                  "initial_function_equivalence": read_json(ROOT / "audit/N4_INITIAL_FUNCTION_EQUIVALENCE.json")["status"],
                  "gates": {"capacity_control": r1, "recent_history": r2, "recent_global_contrast": r3},
                  "promotion_contrasts": promotion}
    write_json(result_root / "N4_COMPLETION.json", completion)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT.parent / "battery-tsfm-bdtf-paper/results/n1a_input_attribution/N1A-V4_SOH_RAW")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fold", choices=FOLDS, default=None)
    args = parser.parse_args()
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audit = read_json(ROOT / "audit/N4_P0_STRUCTURAL_AUDIT.json")
    equivalence = read_json(ROOT / "audit/N4_INITIAL_FUNCTION_EQUIVALENCE.json")
    if audit["status"] != "PASS" or equivalence["status"] != "PASS":
        raise SystemExit("N4_INVALID_PROTOCOL: P0 structural or initial equivalence audit failed")
    selected_folds = (args.fold,) if args.fold else FOLDS
    rows = copy_locked_r0(ROOT)
    representation_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    component_battery_rows: list[dict[str, Any]] = []
    # R0 representations are evaluated from the same locked checkpoints; its
    # metrics themselves are reused from N3 rather than retrained.
    for fold in selected_folds:
        checkpoint = args.checkpoint_root / fold / f"seed{SEED}" / "best_model.pt"
        _, _, _, _, _, _, _, _, val_loader = make_loaders(fold)
        r0_model = load_model("N4-R0_MEAN", checkpoint, config, device).eval()
        _, _, packed = evaluate(r0_model, val_loader, device, collect=True)
        rep, resid = norm_rows("N4-R0_MEAN", fold, packed)
        representation_rows.extend(rep); residual_rows.extend(resid)
        del r0_model
    # R1/R2/R3 are trained independently from the exact same H0 checkpoint.
    for fold in selected_folds:
        checkpoint = args.checkpoint_root / fold / f"seed{SEED}" / "best_model.pt"
        for variant in VARIANTS[1:]:
            row, rep, resid, component_summary, component_battery = train_cell(variant, fold, config, checkpoint, device, args.epochs, ROOT / "results/n4_component_attribution")
            rows.append(row); representation_rows.extend(rep); residual_rows.extend(resid)
            if variant == "N4-R3_RECENT_GLOBAL_CONTRAST":
                component_rows.extend(component_summary)
                component_battery_rows.extend(component_battery)
    if len(selected_folds) != len(FOLDS):
        print(json.dumps({"status": "PARTIAL", "folds_completed": list(selected_folds)}, ensure_ascii=False))
        return 0
    # Component helper writes per-fold files; preserve all rows across folds.
    aggregate(rows, representation_rows, residual_rows, component_rows, component_battery_rows)
    print(json.dumps({"status": "COMPLETE", "rows": len(rows), "device": str(device)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
