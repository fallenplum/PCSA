"""Run the H1D0 parameter-match control and multi-seed confirmation.

The original H0D0 seed-42/2024/3407 results are reused from the locked T1
true-anchor artifacts.  H1D0 is reused for seed 2024 from the SAED3R screen
and retrained for seeds 42 and 3407.  The new H0PM-D0 control is trained for
all three seeds.  It adds exactly 97,986 zero-start generic parameters to the
original H0 pooled summary, without adding a new input stream or target.
"""
from __future__ import annotations

import argparse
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
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import _bootstrap  # noqa: F401
import run_saed3r_attribution as parent
import run_n1a_input_attribution as n1a
import run_saed0 as saed0
from src.models.saed3_electrochemical_dynamics import AttributionModel

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
CELLS = ("H0D0", "H0PM_D0", "H1D0")
TRAIN_CELLS = ("H0PM_D0", "H1D0")
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
OUT = ROOT / "results/saed3r_h1d0_parammatch_multiseed"
LOCK = ROOT / "configs/SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED_LOCK.json"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(parent.json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    parent.write_csv(path, rows, fields)


def lock_hash() -> str:
    return parent.file_sha256(LOCK)


def baseline_root(fold: str, seed: int) -> Path:
    if seed == 2024:
        return ROOT / "results/t1_target_coordinate_matched/A1_true_anchor" / fold / f"seed{seed}"
    return ROOT / "results/t1_multiseed_within_domain/A1_true_anchor" / fold / f"seed{seed}"


def load_metric_row(cell: str, fold: str, seed: int, root: Path, *, reused_from: str) -> dict[str, Any]:
    manifest_path = root / "run_manifest.json"
    metric_path = root / "validation_metrics.json"
    if not manifest_path.is_file() or not metric_path.is_file():
        raise FileNotFoundError(f"missing completed source artifact: {root}")
    manifest = parent.json.loads(manifest_path.read_text(encoding="utf-8"))
    metric = parent.json.loads(metric_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or bool(manifest.get("outer_test_accessed", True)):
        raise RuntimeError(f"source artifact is not complete or touched outer test: {root}")
    return {
        "cell": cell,
        "fold": fold,
        "seed": seed,
        **metric,
        "parameter_count": manifest.get("parameter_count"),
        "active_parameter_count": manifest.get("active_parameter_count", manifest.get("parameter_count")),
        "best_epoch": manifest.get("best_epoch"),
        "epochs_ran": manifest.get("epochs_ran"),
        "initial_model_state_hash": manifest.get("initial_model_state_hash"),
        "selected_model_state_hash": manifest.get("selected_model_state_hash"),
        "initial_output_max_abs_diff_vs_h0d0": manifest.get("initial_output_max_abs_diff_vs_h0d0", 0.0),
        "run_root": str(root.relative_to(ROOT)).replace("\\", "/"),
        "reused": True,
        "reused_from": reused_from,
        "outer_test_accessed": False,
    }


def load_h0d0(fold: str, seed: int) -> dict[str, Any]:
    return load_metric_row("H0D0", fold, seed, baseline_root(fold, seed), reused_from="T1_A1_true_anchor")


def load_existing_h1d0(fold: str, seed: int) -> dict[str, Any]:
    root = ROOT / "results/saed3r_attribution/H1D0" / fold / f"seed{seed}"
    return load_metric_row("H1D0", fold, seed, root, reused_from="SAED3R_seed2024_screen")


def train_cell(fold: str, cell: str, seed: int, device: torch.device) -> dict[str, Any]:
    if cell not in TRAIN_CELLS:
        raise ValueError(cell)
    parent.set_seed(seed)
    corpus, data, split_path, train_idx, val_idx, stats, _global = saed0.fold_setup(fold)
    train_ds = saed0.SAEDDataset(data, train_idx, stats, "N1A-V4_SOH_RAW")
    val_ds = saed0.SAEDDataset(data, val_idx, stats, "N1A-V4_SOH_RAW")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    history = "H0PM" if cell == "H0PM_D0" else "H1"
    model = AttributionModel(history, "D0", context_cycles=CONTEXT, horizon=HORIZON, query_count=QUERY_COUNT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    output = OUT / cell / fold / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    active = parent.active_parameter_count(model)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": "SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED",
        "parent_protocol": "SAED3R_2X2_HISTORY_DECODER_ATTRIBUTION",
        "cell": cell,
        "history_encoder": "original H0 Transformer + generic zero-start capacity adapter" if history == "H0PM" else "SAED3 within-cycle local curve regions + dual cross-cycle mechanism streams",
        "future_decoder": "original direct anchored trajectory head",
        "fold": fold,
        "seed": seed,
        "input_variant": "N1A-V4_SOH_RAW",
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")),
        "outer_test_accessed": False,
        "target_labels_used": False,
        "source_validation_labels_used": True,
        "target_domain_labels_used": False,
        "eol_or_lifetime_input": False,
        "future_soh_input": False,
        "target_domain_statistics": False,
        "dataset_id_input": False,
        "corpus_sha256": parent.file_sha256(corpus),
        "split_sha256": parent.file_sha256(split_path),
        "lock_sha256": lock_hash(),
        "optimizer": {"family": "AdamW", "learning_rate": 3e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": 40, "patience": 10, "gradient_clip_norm": 1.0},
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "active_parameter_count": active,
        "initial_model_state_hash": parent.tensor_state_hash(model),
        "base_n1_initial_model_state_hash": parent.tensor_state_hash(model.base),
        "direct_head_initial_hash": parent.tensor_state_hash(model.direct_head),
        "h1_encoder_initial_hash": parent.tensor_state_hash(model.h1_encoder) if model.h1_encoder is not None else None,
        "capacity_adapter_initial_hash": parent.tensor_state_hash(model.h0_capacity_adapter) if model.h0_capacity_adapter is not None else None,
        "matching_contract": {
            "h0d0_active_parameter_count": 690784,
            "h1d0_active_parameter_count": 788770,
            "h0pm_active_parameter_count": active if history == "H0PM" else None,
            "capacity_adapter_extra_parameter_count": 97986 if history == "H0PM" else 0,
            "capacity_adapter_reads_only_h0_summary": history == "H0PM",
            "capacity_adapter_initial_output_zero": None,
            "h1_initialization": "fixed isolated seed 170911" if history == "H1" else None,
            "d0_direct_head_source": "exact N1-C0 direct_head",
        },
        "device": str(device),
        "started_at": time.time(),
    }
    if history == "H0PM":
        model.eval()
        with torch.no_grad():
            raw = next(iter(val_loader))
            batch = saed0.batch_to_device(raw, device)
            base_summary = model.h0_encoder(batch["curves"], batch["physical"], batch["cycle_mask"])
            matched_summary = model.h0_capacity_adapter(base_summary)
            base_trajectory = model.direct_head(base_summary) + batch["anchor_soh"].to(base_summary.dtype).unsqueeze(-1)
            matched_trajectory = model.direct_head(matched_summary) + batch["anchor_soh"].to(base_summary.dtype).unsqueeze(-1)
            initial_diff = float((matched_trajectory - base_trajectory).abs().max().cpu())
        model.train()
        manifest["matching_contract"]["capacity_adapter_initial_output_zero"] = initial_diff == 0.0
        manifest["initial_output_max_abs_diff_vs_h0d0"] = initial_diff
        if initial_diff != 0.0:
            raise RuntimeError(f"H0PM zero-start contract failed: diff={initial_diff}")
    parent.write_json(output / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    order_hashes: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, 41):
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
        order_hashes.append({"epoch": epoch, "source_order_sha256": parent.array_sha256(np.asarray(order, dtype=np.int64)), "sample_count": len(order)})
        _, _, val_metric, diagnostics, _ = parent.metric_eval(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"epoch": epoch, "train_loss": total_loss / max(len(train_loader), 1), **val_metric, **diagnostics})
        print(parent.json.dumps({"stage": "SAED3R-H1D0-PM", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    if best_state is None:
        raise RuntimeError(f"no selected state for {cell}/{fold}/seed{seed}")
    model.load_state_dict(best_state, strict=True)
    rows, domains, val_metric, diagnostics, representation = parent.metric_eval(model, val_loader, device, collect=True)
    if representation is None:
        raise RuntimeError("missing validation predictions")
    write_csv(output / "training_history.csv", history_rows)
    parent.write_json(output / "training_order_hashes.json", {"epochs": order_hashes, "loader_seed": seed})
    write_csv(output / "validation_per_battery.csv", rows)
    write_csv(output / "source_domain_risk.csv", domains)
    parent.write_json(output / "validation_metrics.json", val_metric)
    parent.write_json(output / "decoder_diagnostics.json", diagnostics)
    manifest.update({
        "status": "COMPLETE",
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "selected_model_state_hash": parent.tensor_state_hash(model),
        "validation_predictions_retained": False,
        "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
    })
    parent.write_json(output / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, **val_metric, **diagnostics, "parameter_count": manifest["parameter_count"], "active_parameter_count": active, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "wall_time_seconds": manifest["wall_time_seconds"], "initial_output_max_abs_diff_vs_h0d0": manifest.get("initial_output_max_abs_diff_vs_h0d0", 0.0), "run_root": str(output.relative_to(ROOT)).replace("\\", "/"), "reused": False, "reused_from": None, "outer_test_accessed": False}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_cell_fold_seed.csv", rows)
    by_cell_seed: list[dict[str, Any]] = []
    for cell in CELLS:
        for seed in SEEDS:
            values = [row for row in rows if row["cell"] == cell and int(row["seed"]) == seed]
            if len(values) != len(FOLDS):
                raise RuntimeError(f"incomplete rows for {cell}/seed{seed}: {len(values)}")
            metrics = np.asarray([float(row["dataset_macro_mape_percent"]) for row in values], dtype=np.float64)
            by_cell_seed.append({"cell": cell, "seed": seed, "fold_count": len(values), "mean_dataset_macro_mape_percent": float(metrics.mean()), "std_fold_dataset_macro_mape_percent": float(metrics.std()), "min_fold_dataset_macro_mape_percent": float(metrics.min()), "max_fold_dataset_macro_mape_percent": float(metrics.max()), "positive_fold_count_vs_h0d0": None, "outer_test_accessed": False})
    write_csv(OUT / "summary_by_cell_seed.csv", by_cell_seed)
    baseline = {(int(row["seed"]), str(row["fold"])): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == "H0D0"}
    contrasts: list[dict[str, Any]] = []
    for seed in SEEDS:
        h0 = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == "H0D0" and int(row["seed"]) == seed}
        pm = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == "H0PM_D0" and int(row["seed"]) == seed}
        h1 = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in rows if row["cell"] == "H1D0" and int(row["seed"]) == seed}
        for left, right, label in ((h0, pm, "H0PM_D0_vs_H0D0"), (h0, h1, "H1D0_vs_H0D0"), (pm, h1, "H1D0_vs_H0PM_D0")):
            delta = {fold: right[fold] - left[fold] for fold in FOLDS}
            gains = [-value for value in delta.values()]
            contrasts.append({"seed": seed, "contrast": label, "mean_gain_pp": float(np.mean(gains)), "positive_fold_count": int(sum(value > 0 for value in gains)), "fold_delta_pp_right_minus_left": delta})
    write_csv(OUT / "contrasts_by_seed.csv", contrasts)
    across: list[dict[str, Any]] = []
    for cell in CELLS:
        values = np.asarray([row["mean_dataset_macro_mape_percent"] for row in by_cell_seed if row["cell"] == cell], dtype=np.float64)
        across.append({"cell": cell, "seed_count": len(values), "mean_across_seed_means_mape_percent": float(values.mean()), "std_across_seed_means_mape_percent": float(values.std(ddof=1)), "min_seed_mean_mape_percent": float(values.min()), "max_seed_mean_mape_percent": float(values.max()), "outer_test_accessed": False})
    write_csv(OUT / "summary_across_seeds.csv", across)
    h1_h0 = [row for row in contrasts if row["contrast"] == "H1D0_vs_H0D0"]
    h1_pm = [row for row in contrasts if row["contrast"] == "H1D0_vs_H0PM_D0"]
    pm_h0 = [row for row in contrasts if row["contrast"] == "H0PM_D0_vs_H0D0"]
    decision = {
        "status": "COMPLETE",
        "protocol": "SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED",
        "h0d0_source_reused": True,
        "seeds": list(SEEDS),
        "folds": list(FOLDS),
        "active_parameter_counts": {"H0D0": 690784, "H0PM_D0": 788770, "H1D0": 788770},
        "h0pm_initial_output_max_abs_diff_all_runs": float(max(float(row.get("initial_output_max_abs_diff_vs_h0d0", 0.0)) for row in rows if row["cell"] == "H0PM_D0")),
        "h1_vs_h0d0_mean_gain_across_seeds_pp": float(np.mean([row["mean_gain_pp"] for row in h1_h0])),
        "h1_vs_h0pm_mean_gain_across_seeds_pp": float(np.mean([row["mean_gain_pp"] for row in h1_pm])),
        "h0pm_vs_h0d0_mean_gain_across_seeds_pp": float(np.mean([row["mean_gain_pp"] for row in pm_h0])),
        "h1d0_seed_positive_count_vs_h0d0": int(sum(row["mean_gain_pp"] > 0 for row in h1_h0)),
        "h1d0_seed_positive_count_vs_h0pm": int(sum(row["mean_gain_pp"] > 0 for row in h1_pm)),
        "h0pm_seed_positive_count_vs_h0d0": int(sum(row["mean_gain_pp"] > 0 for row in pm_h0)),
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "interpretation": "H1D0 is mechanism-supported only if it remains positive against the active-parameter-matched generic H0PM control; this is a descriptive multi-seed audit, not an outer-LODO claim.",
    }
    write_json(OUT / "SAED3R_H1D0_PARAMETER_MATCHED_DECISION.json", decision)
    write_json(OUT / "SAED3R_H1D0_PARAMETER_MATCHED_COMPLETION.json", {"status": "COMPLETE", "protocol": decision["protocol"], "seeds": list(SEEDS), "folds": list(FOLDS), "cells": list(CELLS), "new_h1d0_fit_count": 8, "new_h0pm_fit_count": 12, "outer_test_accessed": False, "checkpoint_artifacts_retained": False})
    return {"decision": decision, "across": across, "contrasts": contrasts}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--cells", nargs="*", default=list(TRAIN_CELLS))
    args = parser.parse_args()
    if tuple(args.seeds) != SEEDS or tuple(args.folds) != FOLDS or not set(args.cells).issubset(set(TRAIN_CELLS)) or not args.cells:
        raise SystemExit(f"locked seeds={SEEDS}, folds={FOLDS}, train cells subset={TRAIN_CELLS}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            rows.append(load_h0d0(fold, seed))
    for cell in args.cells:
        for fold in FOLDS:
            for seed in SEEDS:
                if cell == "H1D0" and seed == 2024:
                    rows.append(load_existing_h1d0(fold, seed))
                    continue
                root = OUT / cell / fold / f"seed{seed}"
                manifest_path = root / "run_manifest.json"
                metric_path = root / "validation_metrics.json"
                meta = parent.json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
                reusable = manifest_path.is_file() and metric_path.is_file() and meta.get("status") == "COMPLETE" and meta.get("protocol") == "SAED3R_H1D0_PARAMETER_MATCHED_MULTI_SEED" and meta.get("lock_sha256") == lock_hash() and int(meta.get("optimizer", {}).get("epochs", -1)) == 40 and int(meta.get("active_parameter_count", -1)) == (788770 if cell in {"H0PM_D0", "H1D0"} else -2)
                if reusable:
                    rows.append(load_metric_row(cell, fold, seed, root, reused_from="same_protocol_complete"))
                else:
                    rows.append(train_cell(fold, cell, seed, device))
    result = summarize(rows)
    print(parent.json.dumps(result["decision"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
