"""N8A source-domain CORAL alignment screening.

This runner keeps the locked N1-C0 direct forecasting graph and changes only
the training objective.  For every LODO fold, the held-out domain is never
indexed by a Dataset.  CORAL is computed between source-domain groups in each
source-train batch from the masked mean history representation.

The four preregistered cells are D0 (lambda=0), 0.01, 0.1 and 1.0.  A
source-validation checkpoint is selected exactly as in the direct baseline;
validation is never used by the alignment term.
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
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
from n5r_pipeline import FOLDS, load_fold


SEED = 2024
INPUT_VARIANT = "N1A-V4_SOH_RAW"
LAMBDAS = (0.0, 0.01, 0.1, 1.0)
FORMAL_OUT = ROOT / "results/n8a_coral"
SMOKE_OUT = ROOT / "results/n8a_coral_smoke"


def set_seed(seed: int = SEED) -> None:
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lambda_label(value: float) -> str:
    if value == 0.0:
        return "D0_lambda_0"
    return "D" + str(LAMBDAS.index(value)) + "_lambda_" + str(value).replace(".", "p")


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def coral_loss(z: torch.Tensor, domains: list[str] | tuple[str, ...]) -> tuple[torch.Tensor, int, int]:
    """Pairwise covariance CORAL over source domains present in one batch.

    Domain groups with one sample cannot provide a covariance and are skipped.
    The denominator follows the preregistered 1/(4 d^2) convention.
    """
    z = z.float()
    unique = sorted(set(str(value) for value in domains))
    covariances: list[torch.Tensor] = []
    used_domains = 0
    for name in unique:
        indices = [index for index, value in enumerate(domains) if str(value) == name]
        if len(indices) < 2:
            continue
        current = z[torch.as_tensor(indices, device=z.device)]
        centered = current - current.mean(dim=0, keepdim=True)
        covariance = centered.transpose(0, 1).matmul(centered) / float(len(indices) - 1)
        covariances.append(covariance)
        used_domains += 1
    if len(covariances) < 2:
        return z.new_zeros(()), used_domains, 0
    dimension = z.shape[-1]
    values: list[torch.Tensor] = []
    for left in range(len(covariances)):
        for right in range(left + 1, len(covariances)):
            values.append((covariances[left] - covariances[right]).square().sum() / float(4 * dimension * dimension))
    return torch.stack(values).mean(), used_domains, len(values)


def pooled_history(history: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
    weights = cycle_mask.to(history.dtype).unsqueeze(-1)
    return (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def source_domain_manifest(data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray, fold: str) -> dict[str, Any]:
    split = data["split"].astype(str)
    train_domains = sorted(set(str(value) for value in data["canonical_dataset_id"][train_idx]))
    val_domains = sorted(set(str(value) for value in data["canonical_dataset_id"][val_idx]))
    test_idx = np.flatnonzero(split == "test")
    test_domains = sorted(set(str(value) for value in data["canonical_dataset_id"][test_idx]))
    return {
        "fold": fold,
        "train_domain_counts": {name: int(np.sum(data["canonical_dataset_id"][train_idx].astype(str) == name)) for name in train_domains},
        "val_domain_counts": {name: int(np.sum(data["canonical_dataset_id"][val_idx].astype(str) == name)) for name in val_domains},
        "outer_test_domain_counts": {name: int(np.sum(data["canonical_dataset_id"][test_idx].astype(str) == name)) for name in test_domains},
        "held_out_target_domain": fold,
        "held_out_domain_absent_from_source_train": fold not in train_domains,
        "held_out_domain_absent_from_source_val": fold not in val_domains,
        "source_train_domain_count": len(train_domains),
        "source_val_domain_count": len(val_domains),
        "outer_test_accessed": False,
    }


def build_model(device: torch.device) -> nn.Module:
    return n7.build_base(device)


def train_cell(
    fold: str,
    lambda_coral: float,
    seed: int,
    device: torch.device,
    output_root: Path,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    # Reset both model initialization and DataLoader order for every cell.
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
    batch_size = n6.BATCH_SIZE
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = build_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_epochs = int(epochs_override if epochs_override is not None else n6.EPOCHS)
    patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    cell = lambda_label(lambda_coral)
    run_root = output_root / cell / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    domain_audit = source_domain_manifest(data, train_idx, val_idx, fold)
    total_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    manifest = {
        "status": "RUNNING",
        "protocol": "N8A_SOURCE_DOMAIN_ALIGNMENT_SCREENING",
        "cell": cell,
        "fold": fold,
        "seed": seed,
        "lambda_coral": float(lambda_coral),
        "input_variant": INPUT_VARIANT,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer",
        "decoder": "direct trajectory decoder",
        "alignment_representation": "masked mean of history tokens (100 observed cycles, d=128)",
        "alignment_formula": "mean pairwise ||Ca-Cb||_F^2 / (4*d^2), source-train batch groups only",
        "alignment_scope": "source_train_only",
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")),
        "outer_test_accessed": False,
        "split_sha256": sha256_file(split_path),
        "config_sha256": sha256_file(ROOT / "configs/N1_CANDIDATE_CONFIG.json"),
        "hyperparameters": {"batch_size": batch_size, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": n6.GRAD_CLIP, "d_model": int(n6.DIRECT_CONFIG["d_model"]), "history_layers": int(n6.DIRECT_CONFIG["history_layers"]), "n_heads": int(n6.DIRECT_CONFIG["n_heads"]), "hidden_dim": int(n6.DIRECT_CONFIG["hidden_dim"]), "dropout": float(n6.DIRECT_CONFIG["dropout"])},
        "domain_audit": domain_audit,
        "total_parameters": total_parameters,
        "started_at": time.time(),
        "device": str(device),
    }
    write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, run_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        prediction_loss_sum = 0.0
        alignment_loss_sum = 0.0
        alignment_pairs = 0
        alignment_batches = 0
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                prediction_loss = n6.masked_loss(output.trajectory_queries, target_q, mask_q)
            z = pooled_history(output.history.float(), batch["cycle_mask"])
            alignment, used_domains, pairs = coral_loss(z, list(batch["dataset"]))
            loss = prediction_loss.float() + float(lambda_coral) * alignment
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.detach().cpu())
            prediction_loss_sum += float(prediction_loss.detach().cpu())
            if pairs:
                alignment_loss_sum += float(alignment.detach().cpu())
                alignment_pairs += pairs
                alignment_batches += 1
        _, val_metric, _, _ = n1a.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"cell": cell, "fold": fold, "lambda_coral": lambda_coral, "epoch": epoch, "train_loss": train_loss_sum / max(len(train_loader), 1), "prediction_loss": prediction_loss_sum / max(len(train_loader), 1), "coral_loss": alignment_loss_sum / max(alignment_batches, 1), "coral_pair_count": alignment_pairs, "coral_batch_count": alignment_batches, **val_metric})
        print(json.dumps({"stage": "N8A", "cell": cell, "fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"N8A did not produce a best state: {cell}/{fold}")
    model.load_state_dict(best_state, strict=True)
    checkpoint_path = run_root / "best_model.pt"
    torch.save(model.state_dict(), checkpoint_path)
    val_rows, val_metric, diagnostics, representation = n1a.evaluate(model, val_loader, device, collect=True)
    if representation is None:
        raise RuntimeError(f"N8A missing validation representation: {cell}/{fold}")
    write_csv(run_root / "training_history.csv", history_rows)
    write_csv(run_root / "validation_per_battery.csv", val_rows)
    write_json(run_root / "validation_metrics.json", val_metric)
    write_json(run_root / "routing_diagnostics.json", diagnostics)
    n1a.save_horizon_and_trajectory(run_root, val_rows, representation)
    np.savez_compressed(run_root / "validation_representation.npz", history=representation["history"], cycle_mask=representation["cycle_mask"], target=representation["target"], target_mask=representation["target_mask"], prediction=representation["prediction"], battery_id=representation["battery_id"], dataset=representation["dataset"])
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history_rows), "best_validation_dataset_macro_mape_percent": best_metric, "finished_at": time.time(), "wall_time_seconds": time.time() - started, "selected_checkpoint": str(checkpoint_path.relative_to(ROOT)).replace("\\", "/"), "selected_checkpoint_sha256": sha256_file(checkpoint_path), "selected_model_state_hash": tensor_state_hash(model), "outer_test_accessed": False})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "lambda_coral": float(lambda_coral), "status": "COMPLETE", **val_metric, "best_epoch": best_epoch, "epochs_ran": len(history_rows), "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/"), "selected_checkpoint_sha256": manifest["selected_checkpoint_sha256"]}


def aggregate(rows: list[dict[str, Any]], output_root: Path, seed: int) -> dict[str, Any]:
    write_csv(output_root / "summary_per_fold.csv", rows)
    summary: list[dict[str, Any]] = []
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row["cell"]), []).append(row)
    d0 = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell.get(lambda_label(0.0), [])}
    contrasts: list[dict[str, Any]] = []
    for cell in [lambda_label(value) for value in LAMBDAS]:
        values = {str(row["fold"]): float(row["dataset_macro_mape_percent"]) for row in by_cell.get(cell, [])}
        gains = {fold: d0[fold] - value for fold, value in values.items()} if cell != lambda_label(0.0) else {fold: 0.0 for fold in d0}
        summary.append({"cell": cell, "lambda_coral": float(next(value for value in LAMBDAS if lambda_label(value) == cell)), "fold_count": len(values), "mean_dataset_macro_mape_percent": float(np.mean(list(values.values()))) if values else float("nan"), "positive_folds_vs_D0": int(sum(value > 0 for value in gains.values())), "mean_gain_pp_vs_D0": float(np.mean(list(gains.values()))) if gains else float("nan"), "fold_gains_pp": json.dumps(gains, sort_keys=True), "seed": seed})
        if cell != lambda_label(0.0):
            contrasts.append({"cell": cell, "lambda_coral": float(next(value for value in LAMBDAS if lambda_label(value) == cell)), "positive_folds": int(sum(value > 0 for value in gains.values())), "mean_gain_pp": float(np.mean(list(gains.values()))), "fold_gains_pp": json.dumps(gains, sort_keys=True)})
    write_csv(output_root / "summary_by_cell.csv", summary)
    write_csv(output_root / "contrasts_vs_D0.csv", contrasts)
    eligible = [row for row in summary if row["cell"] != lambda_label(0.0) and int(row["positive_folds_vs_D0"]) >= 3]
    status = "N8A_CORAL_SCREEN_SUPPORTED" if eligible else "N8A_CORAL_ALIGNMENT_STOP"
    completion = {"status": status, "protocol": "N8A_SOURCE_DOMAIN_ALIGNMENT_SCREENING", "seed": seed, "folds": list(FOLDS), "cells": [lambda_label(value) for value in LAMBDAS], "positive_fold_rule": ">=3/4 folds positive vs D0", "eligible_coral_cells": eligible, "mmd_dann_followup": "ELIGIBLE" if eligible else "STOP", "outer_test_accessed": False}
    write_json(output_root / "N8A_COMPLETION.json", completion)
    return {"status": status, "summary": summary, "contrasts": contrasts}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--lambdas", nargs="*", type=float, default=list(LAMBDAS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)):
        raise SystemExit(f"folds must be a non-empty subset of {FOLDS}")
    if not args.lambdas or any(value not in LAMBDAS for value in args.lambdas):
        raise SystemExit(f"lambdas must be a subset of preregistered values {LAMBDAS}")
    output_root = SMOKE_OUT if args.smoke else FORMAL_OUT
    if args.smoke:
        args.folds = [args.folds[0]]
        args.lambdas = [args.lambdas[0]]
    epochs = 2 if args.smoke else args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    for fold in args.folds:
        for value in args.lambdas:
            rows.append(train_cell(fold, float(value), args.seed, device, output_root, epochs))
    if not args.smoke and set(args.folds) == set(FOLDS) and set(args.lambdas) == set(LAMBDAS):
        result = aggregate(rows, output_root, args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    else:
        write_csv(output_root / "smoke_summary.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
