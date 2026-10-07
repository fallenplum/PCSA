"""N11 matched multi-seed revalidation of the recent/global history readout.

The H0 backbone, data contract, optimizer, source-validation selection and
direct trajectory head stay fixed.  R1/R2/R3 only add the preregistered
zero-output 512->64->128 readout adapter.  No checkpoints or prediction
arrays are retained.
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
from src.models.n4_readout import LockedTransformerReadout, compute_history_summaries


LOCK_PATH = ROOT / "configs" / "N11_RECENT_GLOBAL_READOUT_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "results" / "n11_recent_global_readout"
FOLDS = tuple(LOCK["folds"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
VARIANTS = ("N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST")
CELL_NAMES = {"N4-R1_GLOBAL_CTRL": "R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY": "R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST": "R3_RECENT_GLOBAL_CONTRAST"}
INPUT_VARIANT = "N1A-V4_SOH_RAW"
CONTEXT = int(LOCK["parameters"]["context_cycles"])
HORIZON = int(LOCK["parameters"]["horizon"])
QUERY_COUNT = int(LOCK["parameters"]["query_count"])
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
BATCH_SIZE = int(LOCK["optimizer"]["batch_size"])
LR = float(LOCK["optimizer"]["learning_rate"])
WEIGHT_DECAY = float(LOCK["optimizer"]["weight_decay"])
EPOCHS = int(LOCK["optimizer"]["epochs"])
PATIENCE = int(LOCK["optimizer"]["patience"])
GRAD_CLIP = float(LOCK["optimizer"]["gradient_clip_norm"])
H0_SUMMARY = ROOT / "results" / "saed3r_h1d0_parammatch_multiseed" / "summary_per_cell_fold_seed.csv"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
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
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def core_parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.core.parameters()))


def total_parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def make_loaders(fold: str, seed: int):
    corpus, data, split_path = n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    stats = n1.fit_stats(data, train_idx)
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return corpus, data, split_path, train_idx, val_idx, stats, train_loader, val_loader


def build_model(variant: str, device: torch.device) -> LockedTransformerReadout:
    return LockedTransformerReadout(
        variant,
        d_model=int(LOCK["parameters"]["d_model"]),
        dropout=0.1,
        context_cycles=CONTEXT,
        horizon=HORIZON,
        query_count=QUERY_COUNT,
    ).to(device)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval()
    rows: list[dict[str, Any]] = []
    packed: dict[str, list[np.ndarray]] = {key: [] for key in ("target", "target_mask", "prediction", "battery_id", "dataset")}
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = n1.interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect:
                packed["target"].append(batch["target"].float().cpu().numpy())
                packed["target_mask"].append(batch["target_mask"].bool().cpu().numpy())
                packed["prediction"].append(full.cpu().numpy())
                packed["battery_id"].extend(str(x) for x in batch["battery_id"])
                packed["dataset"].extend(str(x) for x in batch["dataset"])
    datasets = sorted({row["dataset"] for row in rows})
    dataset_means = [float(np.mean([row["mape_percent"] for row in rows if row["dataset"] == domain])) for domain in datasets]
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
    if collect:
        packed_out = {
            "target": np.concatenate(packed["target"], axis=0),
            "target_mask": np.concatenate(packed["target_mask"], axis=0),
            "prediction": np.concatenate(packed["prediction"], axis=0),
            "battery_id": np.asarray(packed["battery_id"]),
            "dataset": np.asarray(packed["dataset"]),
        }
    else:
        packed_out = None
    return rows, metric, packed_out


def source_domain_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risk_rows = [{"domain": domain, "battery_count": len(values), "risk_mape_percent": float(np.mean(values))} for domain, values in sorted(by_domain.items())]
    values = [row["risk_mape_percent"] for row in risk_rows]
    risk = {
        "source_domain_risk_std_percent": float(np.std(values)) if values else float("nan"),
        "source_domain_risk_max_percent": float(np.max(values)) if values else float("nan"),
        "source_domain_risk_min_percent": float(np.min(values)) if values else float("nan"),
        "source_domain_count": len(values),
    }
    return risk_rows, risk


def save_validation(root: Path, rows: list[dict[str, Any]], metric: dict[str, Any], risk_rows: list[dict[str, Any]], risk: dict[str, Any]) -> None:
    write_csv(root / "validation_per_battery.csv", rows)
    write_csv(root / "source_domain_risk.csv", risk_rows)
    write_json(root / "validation_metrics.json", metric)
    write_json(root / "risk_profile.json", risk)


def initial_equivalence(model: LockedTransformerReadout, loader: DataLoader, device: torch.device) -> float:
    raw = next(iter(loader))
    batch = move_batch(raw, device)
    model.eval()
    with torch.no_grad():
        candidate = model(batch["curves"], batch["physical"], batch["cycle_mask"]).trajectory_queries
        core = model.core(batch["curves"], batch["physical"], batch["cycle_mask"]).trajectory_queries
    return float(torch.max(torch.abs(candidate - core)).item())


def train_fit(fold: str, seed: int, variant: str, device: torch.device, run_epochs: int, run_patience: int) -> dict[str, Any]:
    set_seed(seed)
    corpus, data, split_path, train_idx, val_idx, stats, train_loader, val_loader = make_loaders(fold, seed)
    model = build_model(variant, device)
    initial_core_hash = tensor_hash(model.core)
    h0_rows = [r for r in read_csv(H0_SUMMARY) if r.get("cell") == "H0D0" and r.get("fold") == fold and int(r.get("seed", -1)) == seed]
    if len(h0_rows) != 1:
        raise RuntimeError(f"missing unique H0 row for {fold}/{seed}")
    h0_initial_hash = h0_rows[0]["initial_model_state_hash"]
    if initial_core_hash != h0_initial_hash:
        raise RuntimeError(f"initial core hash mismatch at {fold}/{seed}: {initial_core_hash} != {h0_initial_hash}")
    diff = initial_equivalence(model, val_loader, device)
    if diff > 1e-7:
        raise RuntimeError(f"zero-start equivalence failed at {fold}/{seed}/{variant}: {diff}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_idx = torch.from_numpy(QUERY_INDICES).long().to(device)
    run_root = OUT / CELL_NAMES[variant] / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": LOCK["protocol"],
        "cell": CELL_NAMES[variant],
        "variant": variant,
        "fold": fold,
        "seed": seed,
        "input_variant": INPUT_VARIANT,
        "architecture": LOCK["architecture"],
        "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(LOCK_PATH),
        "initial_model_state_hash": initial_core_hash,
        "h0_initial_model_state_hash": h0_initial_hash,
        "initial_output_max_abs_diff_vs_core": diff,
        "parameter_count": total_parameter_count(model),
        "core_parameter_count": core_parameter_count(model),
        "adapter_parameter_count": total_parameter_count(model) - core_parameter_count(model),
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "checkpoint_artifact_retained": False,
        "optimizer": LOCK["optimizer"],
        "started_at": time.time(),
    }
    write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_loss = 0.0
        for raw in train_loader:
            batch = move_batch(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_idx)
                loss = masked_mse(output.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
        _, validation_metric, _ = evaluate(model, val_loader, device, collect=False)
        current = float(validation_metric["dataset_macro_mape_percent"])
        history.append({"cell": CELL_NAMES[variant], "fold": fold, "seed": seed, "epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **validation_metric})
        print(json.dumps({"cell": CELL_NAMES[variant], "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= run_patience:
                break
    if best_state is None:
        raise RuntimeError(f"no selected state at {fold}/{seed}/{variant}")
    model.load_state_dict(best_state, strict=True)
    validation_rows, metric, packed = evaluate(model, val_loader, device, collect=True)
    risk_rows, risk = source_domain_profile(validation_rows)
    save_validation(run_root, validation_rows, metric, risk_rows, risk)
    write_csv(run_root / "training_history.csv", history)
    write_json(run_root / "diagnostics.json", {
        "variant": variant,
        "readout": variant,
        "selected_adapter_zero_start_diff": diff,
        "selected_model_state_hash": tensor_hash(model),
        "retained_prediction_arrays": False,
    })
    manifest.update({
        "status": "COMPLETE",
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "selected_model_state_hash": tensor_hash(model),
        "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
    })
    write_json(run_root / "run_manifest.json", manifest)
    return {
        "cell": CELL_NAMES[variant],
        "variant": variant,
        "fold": fold,
        "seed": seed,
        "status": "COMPLETE",
        **metric,
        **risk,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "parameter_count": total_parameter_count(model),
        "core_parameter_count": core_parameter_count(model),
        "adapter_parameter_count": total_parameter_count(model) - core_parameter_count(model),
        "initial_model_state_hash": initial_core_hash,
        "selected_model_state_hash": tensor_hash(model),
        "initial_output_max_abs_diff_vs_core": diff,
        "outer_test_accessed": False,
        "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/"),
    }


def load_h0_rows() -> list[dict[str, Any]]:
    rows = [r for r in read_csv(H0_SUMMARY) if r.get("cell") == "H0D0"]
    expected = {(fold, seed) for fold in FOLDS for seed in SEEDS}
    found = {(r.get("fold"), int(r.get("seed", -1))) for r in rows}
    if found != expected:
        raise RuntimeError(f"H0 pair coverage mismatch: {sorted(found ^ expected)}")
    output = []
    for row in rows:
        output.append({"cell": "R0_H0_REUSE", "variant": "H0D0", "fold": row["fold"], "seed": int(row["seed"]), "status": "REUSED_COMPLETE", **{key: row[key] for key in ("battery_count", "dataset_count", "dataset_macro_mape_percent", "battery_macro_mape_percent", "mae", "rmse", "tau50_mape_percent", "tau100_mape_percent", "tau200_mape_percent", "parameter_count", "initial_model_state_hash", "selected_model_state_hash", "outer_test_accessed", "run_root")}, "core_parameter_count": row["parameter_count"], "adapter_parameter_count": 0, "initial_output_max_abs_diff_vs_core": 0.0})
    return output


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_fold_seed.csv", rows)
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["cell"]), int(row["seed"])), []).append(row)
    summaries = []
    for (cell, seed), values in sorted(grouped.items()):
        summaries.append({
            "cell": cell,
            "seed": seed,
            "fold_count": len(values),
            "mean_dataset_macro_mape_percent": float(np.mean([float(v["dataset_macro_mape_percent"]) for v in values])),
            "mean_source_domain_risk_std_percent": float(np.mean([float(v.get("source_domain_risk_std_percent", "nan")) for v in values if str(v.get("source_domain_risk_std_percent", "nan")) != "nan"])),
            "outer_test_accessed": any(bool(v["outer_test_accessed"]) for v in values),
        })
    write_csv(OUT / "summary_by_cell_seed.csv", summaries)
    cells = ["R0_H0_REUSE", "R1_GLOBAL_CTRL", "R2_RECENT_SUMMARY", "R3_RECENT_GLOBAL_CONTRAST"]
    across = []
    for cell in cells:
        values = [x for x in summaries if x["cell"] == cell]
        means = [float(x["mean_dataset_macro_mape_percent"]) for x in values]
        across.append({"cell": cell, "seed_count": len(values), "mean_over_seeds_dataset_macro_mape_percent": float(np.mean(means)), "std_over_seeds_dataset_macro_mape_percent": float(np.std(means)), "outer_test_accessed": any(bool(x["outer_test_accessed"]) for x in values)})
    write_csv(OUT / "summary_across_seeds.csv", across)
    base = {(int(r["seed"]), r["fold"]): r for r in rows if r["cell"] == "R0_H0_REUSE"}
    paired = []
    for row in rows:
        if row["cell"] == "R0_H0_REUSE":
            continue
        b = base[(int(row["seed"]), row["fold"])]
        paired.append({"cell": row["cell"], "fold": row["fold"], "seed": int(row["seed"]), "h0_mape_percent": float(b["dataset_macro_mape_percent"]), "candidate_mape_percent": float(row["dataset_macro_mape_percent"]), "gain_pp": float(b["dataset_macro_mape_percent"]) - float(row["dataset_macro_mape_percent"]), "initial_hash_match": row["initial_model_state_hash"] == b["initial_model_state_hash"], "zero_start_diff": float(row["initial_output_max_abs_diff_vs_core"])})
    write_csv(OUT / "paired_contrasts.csv", paired)
    contrast_summary = []
    for cell in cells[1:]:
        values = [x for x in paired if x["cell"] == cell]
        gains = [float(x["gain_pp"]) for x in values]
        by_seed = {seed: [x for x in values if int(x["seed"]) == seed] for seed in SEEDS}
        by_fold = {fold: [x for x in values if x["fold"] == fold] for fold in FOLDS}
        contrast_summary.append({"cell": cell, "n": len(values), "mean_gain_pp": float(np.mean(gains)), "std_gain_pp": float(np.std(gains, ddof=1)), "positive_pairs": int(sum(x > 0 for x in gains)), "positive_seed_means": int(sum(np.mean([float(x["gain_pp"]) for x in rows_]) > 0 for rows_ in by_seed.values())), "positive_fold_means": int(sum(np.mean([float(x["gain_pp"]) for x in rows_]) > 0 for rows_ in by_fold.values())), "seed_mean_gain_pp": {str(seed): float(np.mean([float(x["gain_pp"]) for x in by_seed[seed]])) for seed in SEEDS}, "fold_mean_gain_pp": {fold: float(np.mean([float(x["gain_pp"]) for x in by_fold[fold]])) for fold in FOLDS}, "all_initial_hash_match": all(bool(x["initial_hash_match"]) for x in values), "max_zero_start_diff": float(max(x["zero_start_diff"] for x in values))})
    write_json(OUT / "contrast_summary.json", {"cells": contrast_summary})
    gates = {}
    for item in contrast_summary:
        gates[item["cell"]] = {
            "mean_gain_at_least_0.03": item["mean_gain_pp"] >= 0.03,
            "positive_pairs_at_least_9": item["positive_pairs"] >= 9,
            "positive_seed_means_at_least_2": item["positive_seed_means"] >= 2,
            "positive_fold_means_at_least_3": item["positive_fold_means"] >= 3,
            "initial_hash_and_zero_start_pass": item["all_initial_hash_match"] and item["max_zero_start_diff"] <= 1e-7,
        }
    r1 = next(x for x in contrast_summary if x["cell"] == "R1_GLOBAL_CTRL")
    r2 = next(x for x in contrast_summary if x["cell"] == "R2_RECENT_SUMMARY")
    r3 = next(x for x in contrast_summary if x["cell"] == "R3_RECENT_GLOBAL_CONTRAST")
    promotion = bool(gates["R2_RECENT_SUMMARY"]["mean_gain_at_least_0.03"] and gates["R2_RECENT_SUMMARY"]["positive_pairs_at_least_9"] and gates["R2_RECENT_SUMMARY"]["positive_seed_means_at_least_2"] and gates["R2_RECENT_SUMMARY"]["positive_fold_means_at_least_3"] and r2["mean_gain_pp"] > r1["mean_gain_pp"])
    completion = {"status": "COMPLETE" if len(rows) == 48 and all(row["status"] in {"COMPLETE", "REUSED_COMPLETE"} for row in rows) else "INCOMPLETE", "protocol": LOCK["protocol"], "folds": list(FOLDS), "seeds": list(SEEDS), "cells": cells, "row_count": len(rows), "new_fit_count": 36, "reused_fit_count": 12, "outer_test_accessed": False, "checkpoint_artifacts_retained": False, "gates": gates, "promotion_gate_pass": promotion, "decision": "N11_RECENT_SUMMARY_PROMOTED_TO_NEXT_STAGE" if promotion else "N11_READOUT_SCREEN_FAILED_PROMOTION"}
    write_json(OUT / "N11_COMPLETION.json", completion)
    return completion


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fold", choices=FOLDS, default=None)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_folds = (args.fold,) if args.fold else FOLDS
    selected_seeds = (args.seed,) if args.seed else SEEDS
    run_epochs = int(args.epochs or (2 if args.smoke else EPOCHS))
    run_patience = int(args.patience or (2 if args.smoke else PATIENCE))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        fold, seed = selected_folds[0], selected_seeds[0]
        result = train_fit(fold, seed, VARIANTS[0], device, run_epochs, run_patience)
        smoke = {"status": "PASS", "protocol": LOCK["protocol"], "fold": fold, "seed": seed, "device": str(device), "result": result}
        write_json(OUT / "SMOKE.json", smoke)
        print(json.dumps(smoke, ensure_ascii=False, indent=2))
        return 0
    rows = load_h0_rows() if not (args.fold or args.seed) else [r for r in load_h0_rows() if r["fold"] in selected_folds and int(r["seed"]) in selected_seeds]
    for seed in selected_seeds:
        for fold in selected_folds:
            for variant in VARIANTS:
                target = OUT / CELL_NAMES[variant] / fold / f"seed{seed}" / "run_manifest.json"
                if target.is_file():
                    manifest = json.loads(target.read_text(encoding="utf-8"))
                    if manifest.get("status") == "COMPLETE":
                        metrics = json.loads(target.parent.joinpath("validation_metrics.json").read_text(encoding="utf-8"))
                        risk = json.loads(target.parent.joinpath("risk_profile.json").read_text(encoding="utf-8"))
                        rows.append({"cell": CELL_NAMES[variant], "variant": variant, "fold": fold, "seed": seed, "status": "COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "parameter_count": manifest["parameter_count"], "core_parameter_count": manifest["core_parameter_count"], "adapter_parameter_count": manifest["adapter_parameter_count"], "initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "initial_output_max_abs_diff_vs_core": manifest["initial_output_max_abs_diff_vs_core"], "outer_test_accessed": False, "run_root": str(target.parent.relative_to(ROOT)).replace("\\", "/")})
                        continue
                rows.append(train_fit(fold, seed, variant, device, run_epochs, run_patience))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if args.fold or args.seed:
        write_csv(OUT / "partial_summary_per_fold_seed.csv", rows)
        print(json.dumps({"status": "PARTIAL", "rows": len(rows), "folds": list(selected_folds), "seeds": list(selected_seeds)}, ensure_ascii=False))
        return 0
    completion = aggregate(rows)
    print(json.dumps(completion, ensure_ascii=False, indent=2))
    return 0 if completion["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
