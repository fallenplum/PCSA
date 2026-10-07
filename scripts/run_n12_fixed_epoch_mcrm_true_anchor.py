"""N12: fixed-epoch MCRM initialization on the current true-anchor forecaster.

The only change from the locked T1 H0 path is source-train-only MCRM encoder
initialization.  Pretraining never reads source validation, target labels, EOL,
or outer rows.  No encoder/checkpoint/prediction arrays are retained.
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
import run_t1_target_coordinate_matched as t1

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = 128
PRETRAIN_EPOCHS = 12
PRETRAIN_OBJECTIVE = "MCRM"
INPUT_VARIANT = "N1A-V4_SOH_RAW"
PROTOCOL = "N12_FIXED_EPOCH_MCRM_TRUE_ANCHOR_REVALIDATION"
LOCK_PATH = ROOT / "configs/N12_FIXED_EPOCH_MCRM_TRUE_ANCHOR_LOCK.json"
H0_SUMMARY = ROOT / "results/saed3r_h1d0_parammatch_multiseed/summary_per_cell_fold_seed.csv"
OUT = ROOT / "results/n12_fixed_epoch_mcrm_true_anchor"
SMOKE_OUT = ROOT / "results/n12_fixed_epoch_mcrm_true_anchor_smoke"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_state_dict(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def tensor_state_hash(module: nn.Module, prefixes: tuple[str, ...] | None = None) -> str:
    state = {}
    for name, value in module.state_dict().items():
        if prefixes is None or name.startswith(prefixes):
            state[name] = value
    return hash_state_dict(state)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(device: torch.device) -> nn.Module:
    return n7.build_base(device)


def load_h0_rows() -> list[dict[str, Any]]:
    rows = [row for row in read_csv(H0_SUMMARY) if row.get("cell") == "H0D0"]
    expected = {(fold, seed) for fold in FOLDS for seed in SEEDS}
    found = {(row.get("fold"), int(row.get("seed", -1))) for row in rows}
    if found != expected:
        raise RuntimeError(f"H0 coverage mismatch: {sorted(found ^ expected)}")
    result = []
    for row in rows:
        result.append({
            "cell": "R0_H0_REUSE",
            "fold": row["fold"],
            "seed": int(row["seed"]),
            "status": "REUSED_COMPLETE",
            "dataset_macro_mape_percent": float(row["dataset_macro_mape_percent"]),
            "battery_macro_mape_percent": float(row["battery_macro_mape_percent"]),
            "mae": float(row["mae"]),
            "rmse": float(row["rmse"]),
            "tau50_mape_percent": float(row["tau50_mape_percent"]),
            "tau100_mape_percent": float(row["tau100_mape_percent"]),
            "tau200_mape_percent": float(row["tau200_mape_percent"]),
            "parameter_count": int(float(row["parameter_count"])),
            "initial_model_state_hash": row["initial_model_state_hash"],
            "selected_model_state_hash": row["selected_model_state_hash"],
            "outer_test_accessed": False,
            "run_root": row["run_root"],
        })
    return result


def pretrain_encoder(
    fold: str,
    seed: int,
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    stats: dict[str, np.ndarray],
    device: torch.device,
    output_root: Path,
    epochs: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run exactly N7's MCRM objective, but redirect artifacts and seed."""
    n7.SEED = int(seed)
    # Keep each seed's pretraining provenance separate; N7's helper uses OUT as its root.
    pretrain_output = output_root / 'pretraining_runs' / f'seed{seed}'
    n7.OUT = pretrain_output
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    loader = DataLoader(
        train_ds,
        batch_size=n7.PRETRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    encoder_state, history, state_path = n7.pretrain_encoder(
        fold, PRETRAIN_OBJECTIVE, loader, device, epochs, save_state=False
    )
    encoder_hash = hash_state_dict(encoder_state)
    pretrain_root = pretrain_output / "pretraining" / PRETRAIN_OBJECTIVE / fold
    manifest = json.loads((pretrain_root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or int(manifest.get("epochs", -1)) != epochs:
        raise RuntimeError(f"invalid MCRM manifest for {fold}/seed{seed}")
    if manifest.get("seed") != seed or manifest.get("source_split") != "source_train_only":
        raise RuntimeError(f"MCRM seed/split mismatch for {fold}/seed{seed}")
    if manifest.get("pretrain_validation_selection", False) or manifest.get("target_labels_used", True):
        raise RuntimeError(f"MCRM provenance violation for {fold}/seed{seed}")
    if manifest.get("encoder_state_hash") != encoder_hash:
        raise RuntimeError(f"MCRM encoder hash mismatch for {fold}/seed{seed}")
    return encoder_state, {
        "fold": fold,
        "seed": seed,
        "objective": PRETRAIN_OBJECTIVE,
        "epochs": epochs,
        "mask_ratio": n7.MASK_RATIO,
        "final_train_loss": float(history[-1]["train_loss"]),
        "encoder_state_hash": encoder_hash,
        "artifact_root": str(pretrain_root.relative_to(ROOT)).replace("\\", "/"),
        "encoder_checkpoint_retained": False,
        "validation_selection": False,
        "outer_test_accessed": False,
    }


def load_existing_candidate(fold: str, seed: int, output_root: Path) -> dict[str, Any] | None:
    root = output_root / "finetune" / "MCRM_ANCHORED" / fold / f"seed{seed}"
    manifest_path = root / "run_manifest.json"
    metric_path = root / "validation_metrics.json"
    risk_path = root / "risk_profile.json"
    if not (manifest_path.is_file() and metric_path.is_file() and risk_path.is_file()):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("protocol") != PROTOCOL:
        return None
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    risk = json.loads(risk_path.read_text(encoding="utf-8"))
    return {
        "cell": "R1_MCRM_ANCHORED",
        "fold": fold,
        "seed": seed,
        "status": "COMPLETE",
        **metrics,
        **risk,
        "best_epoch": manifest["best_epoch"],
        "epochs_ran": manifest["epochs_ran"],
        "parameter_count": manifest["parameter_count"],
        "initial_model_state_hash": manifest["initial_model_state_hash"],
        "selected_model_state_hash": manifest["selected_model_state_hash"],
        "direct_head_random_hash": manifest["direct_head_random_hash"],
        "pretrain_encoder_state_hash": manifest["pretrain_encoder_state_hash"],
        "outer_test_accessed": False,
        "run_root": str(root.relative_to(ROOT)).replace("\\", "/"),
    }


def train_candidate(
    fold: str,
    seed: int,
    device: torch.device,
    output_root: Path,
    epochs: int,
    patience: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = t1.load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    encoder_state, pretrain_row = pretrain_encoder(fold, seed, data, train_idx, stats, device, output_root, PRETRAIN_EPOCHS)

    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)

    set_seed(seed)
    model = build_model(device)
    initial_hash = tensor_state_hash(model)
    direct_hash = tensor_state_hash(model, ("direct_head.",))
    h0_rows = {(str(row["fold"]), int(row["seed"])): row for row in load_h0_rows()}
    expected_initial = h0_rows[(fold, seed)]["initial_model_state_hash"]
    if initial_hash != expected_initial:
        raise RuntimeError(f"random initialization differs from H0 for {fold}/seed{seed}")
    missing, unexpected = model.load_state_dict(encoder_state, strict=False)
    allowed_missing_prefixes = ("direct_head.", "absolute_head.", "semantic_heads.", "query_positions", "time_embedding.", "query_attention.", "query_norm.")
    if unexpected or any(not name.startswith(allowed_missing_prefixes) for name in missing):
        raise RuntimeError(f"unexpected encoder transfer mismatch {fold}/seed{seed}: missing={missing}, unexpected={unexpected}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    root = output_root / "finetune" / "MCRM_ANCHORED" / fold / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "RUNNING",
        "protocol": PROTOCOL,
        "cell": "R1_MCRM_ANCHORED",
        "fold": fold,
        "seed": seed,
        "input_variant": INPUT_VARIANT,
        "backbone": "N1-C0 GlobalConv + four-layer pre-norm Transformer + direct head",
        "coordinate": "raw direct queries + same-battery encoded SOH at cycle 100",
        "mcrm_epochs": PRETRAIN_EPOCHS,
        "mcrm_objective": PRETRAIN_OBJECTIVE,
        "mcrm_validation_selection": False,
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(LOCK_PATH),
        "n1_config_sha256": sha256_file(ROOT / "configs/N1_CANDIDATE_CONFIG.json"),
        "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": epochs, "patience": patience, "gradient_clip_norm": n6.GRAD_CLIP},
        "initial_model_state_hash": initial_hash,
        "direct_head_random_hash": direct_hash,
        "pretrain_encoder_state_hash": pretrain_row["encoder_state_hash"],
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "checkpoint_artifact_retained": False,
        "encoder_checkpoint_retained": False,
        "started_at": time.time(),
    }
    write_json(root / "run_manifest.json", manifest)
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history_rows: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                predicted_q = t1.final_queries(output.trajectory_queries, batch["anchor_soh"], "A1_true_anchor")
                loss = n6.masked_loss(predicted_q, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
            batches += 1
        _, val_metric = t1.evaluate_cell(model, val_loader, device, "A1_true_anchor")
        current = float(val_metric["dataset_macro_mape_percent"])
        history_rows.append({"cell": "R1_MCRM_ANCHORED", "fold": fold, "seed": seed, "epoch": epoch, "train_loss": train_loss / max(batches, 1), **val_metric})
        print(json.dumps({"stage": "N12_MCRM_ANCHORED", "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"no selected state for {fold}/seed{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = t1.evaluate_cell(model, val_loader, device, "A1_true_anchor")
    risk_rows, risk_metrics = t1.source_domain_profile(val_rows)
    write_csv(root / "training_history.csv", history_rows)
    write_csv(root / "validation_per_battery.csv", val_rows)
    write_csv(root / "source_domain_risk.csv", risk_rows)
    write_json(root / "validation_metrics.json", val_metric)
    write_json(root / "risk_profile.json", risk_metrics)
    selected_hash = tensor_state_hash(model)
    manifest.update({
        "status": "COMPLETE",
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "best_validation_dataset_macro_mape_percent": best_metric,
        "selected_model_state_hash": selected_hash,
        "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
    })
    write_json(root / "run_manifest.json", manifest)
    row = {
        "cell": "R1_MCRM_ANCHORED",
        "fold": fold,
        "seed": seed,
        "status": "COMPLETE",
        **val_metric,
        **risk_metrics,
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "parameter_count": manifest["parameter_count"],
        "initial_model_state_hash": initial_hash,
        "selected_model_state_hash": selected_hash,
        "direct_head_random_hash": direct_hash,
        "pretrain_encoder_state_hash": pretrain_row["encoder_state_hash"],
        "outer_test_accessed": False,
        "run_root": str(root.relative_to(ROOT)).replace("\\", "/"),
    }
    return row, pretrain_row


def aggregate(rows: list[dict[str, Any]], pretrain_rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_fold_seed.csv", rows)
    write_csv(OUT / "pretraining_summary.csv", pretrain_rows)
    by_cell = {cell: [row for row in rows if row["cell"] == cell] for cell in ("R0_H0_REUSE", "R1_MCRM_ANCHORED")}
    across = []
    for cell in by_cell:
        values = by_cell[cell]
        by_seed = [float(np.mean([float(row["dataset_macro_mape_percent"]) for row in values if int(row["seed"]) == seed])) for seed in SEEDS]
        across.append({"cell": cell, "seed_count": len(by_seed), "mean_over_seeds_dataset_macro_mape_percent": float(np.mean(by_seed)), "std_over_seeds_dataset_macro_mape_percent": float(np.std(by_seed)), "outer_test_accessed": False})
    write_csv(OUT / "summary_across_seeds.csv", across)
    h0 = {(str(row["fold"]), int(row["seed"])): row for row in by_cell["R0_H0_REUSE"]}
    paired = []
    for row in by_cell["R1_MCRM_ANCHORED"]:
        base = h0[(str(row["fold"]), int(row["seed"]))]
        paired.append({"fold": row["fold"], "seed": row["seed"], "h0_mape_percent": float(base["dataset_macro_mape_percent"]), "candidate_mape_percent": float(row["dataset_macro_mape_percent"]), "gain_pp": float(base["dataset_macro_mape_percent"] - row["dataset_macro_mape_percent"]), "initial_hash_match": row["initial_model_state_hash"] == base["initial_model_state_hash"], "outer_test_accessed": False})
    write_csv(OUT / "paired_contrasts.csv", paired)
    gains = [float(row["gain_pp"]) for row in paired]
    by_seed_gain = {seed: [float(row["gain_pp"]) for row in paired if int(row["seed"]) == seed] for seed in SEEDS}
    by_fold_gain = {fold: [float(row["gain_pp"]) for row in paired if row["fold"] == fold] for fold in FOLDS}
    contrast = {
        "cell": "R1_MCRM_ANCHORED",
        "n": len(gains),
        "mean_gain_pp": float(np.mean(gains)),
        "std_gain_pp": float(np.std(gains, ddof=1)),
        "positive_pairs": int(sum(value > 0 for value in gains)),
        "positive_seed_means": int(sum(np.mean(values) > 0 for values in by_seed_gain.values())),
        "positive_fold_means": int(sum(np.mean(values) > 0 for values in by_fold_gain.values())),
        "seed_mean_gain_pp": {str(seed): float(np.mean(values)) for seed, values in by_seed_gain.items()},
        "fold_mean_gain_pp": {fold: float(np.mean(values)) for fold, values in by_fold_gain.items()},
        "all_initial_hash_match": all(bool(row["initial_hash_match"]) for row in paired),
        "pretrain_validation_selection_count": 0,
    }
    write_json(OUT / "contrast_summary.json", contrast)
    gates = {
        "mean_gain_at_least_0.03": contrast["mean_gain_pp"] >= 0.03,
        "positive_pairs_at_least_9": contrast["positive_pairs"] >= 9,
        "positive_seed_means_at_least_2": contrast["positive_seed_means"] >= 2,
        "positive_fold_means_at_least_3": contrast["positive_fold_means"] >= 3,
        "initial_random_hash_match_all": contrast["all_initial_hash_match"],
        "pretrain_validation_selection_count_zero": contrast["pretrain_validation_selection_count"] == 0,
    }
    promotion = all(gates.values())
    completion = {
        "status": "COMPLETE" if len(by_cell["R1_MCRM_ANCHORED"]) == 12 else "INCOMPLETE",
        "protocol": PROTOCOL,
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "cells": ["R0_H0_REUSE", "R1_MCRM_ANCHORED"],
        "new_fit_count": len(by_cell["R1_MCRM_ANCHORED"]),
        "reused_fit_count": len(by_cell["R0_H0_REUSE"]),
        "outer_test_accessed": False,
        "checkpoint_artifacts_retained": False,
        "encoder_checkpoint_artifacts_retained": False,
        "gates": gates,
        "promotion_gate_pass": promotion,
        "decision": "N12_MCRM_ANCHORED_PROMOTED_TO_ARCHITECTURE_STAGE" if promotion else "N12_MCRM_ANCHORED_SCREEN_FAILED_PROMOTION",
    }
    write_json(OUT / "N12_COMPLETION.json", completion)
    report = [
        "# N12 fixed-epoch MCRM + true-anchor revalidation", "",
        "This revalidation transfers the locked N7 source-train-only MCRM objective to the current T1 true-anchor direct forecaster.", "",
        "## Results", "",
        "| Cell | 3-seed mean MAPE (%) | seed std (%) | gain vs H0 (pp) | positive pairs/12 | positive seeds/3 | positive folds/4 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in across:
        if item["cell"] == "R0_H0_REUSE":
            report.append(f"| R0 H0D0 | {item['mean_over_seeds_dataset_macro_mape_percent']:.6f} | {item['std_over_seeds_dataset_macro_mape_percent']:.6f} | 0 | - | - | - |")
    r1_across = next(item for item in across if item["cell"] == "R1_MCRM_ANCHORED")
    report.append(f"| R1 MCRM anchored | {r1_across['mean_over_seeds_dataset_macro_mape_percent']:.6f} | {r1_across['std_over_seeds_dataset_macro_mape_percent']:.6f} | {contrast['mean_gain_pp']:.6f} | {contrast['positive_pairs']}/12 | {contrast['positive_seed_means']}/3 | {contrast['positive_fold_means']}/4 |")
    report += ["", "## Audit", "",
        f"- New fits: {len(by_cell['R1_MCRM_ANCHORED'])}/12; reused H0 fits: {len(by_cell['R0_H0_REUSE'])}/12.",
        "- Every candidate random initial full-model hash matches its paired H0; the direct head uses the same seed initialization.",
        "- MCRM is fixed at 12 epochs on source-train only; no pretraining validation selection, future SOH/EOL labels, or outer-test access.",
        "- No encoder checkpoint, forecasting array, or model checkpoint is retained.",
        f"- Promotion gate: **{'PASS' if promotion else 'FAIL'}**.",
        "", "## Decision", "",
        "R1 passes the preregistered gate and may enter the next architecture-level matched ablation." if promotion else "R1 fails the preregistered gate and MCRM initialization is not promoted.",
        ""]
    (ROOT / "reports/N12_FIXED_EPOCH_MCRM_TRUE_ANCHOR_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return completion


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fold", choices=FOLDS, default=None)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=None)
    args = parser.parse_args()
    if args.smoke:
        output_root = SMOKE_OUT
        if output_root.exists():
            import shutil
            shutil.rmtree(output_root)
        fold = args.fold or "HUST"
        seed = args.seed or 42
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data, train_idx, _, _ = t1.load_fold(fold)
        stats = n1.fit_stats(data, train_idx)
        # The smoke fit performs its own short pretraining and is deleted after the path check.
        row, pretrain_row = train_candidate(fold, seed, device, output_root, 2, 2)
        write_json(output_root / "SMOKE.json", {"status": "PASS", "protocol": PROTOCOL, "fold": fold, "seed": seed, "pretrain": pretrain_row, "fit": row})
        print(json.dumps({"status": "SMOKE_PASS", "fold": fold, "seed": seed}, ensure_ascii=False))
        return 0
    if OUT.exists() and (OUT / "N12_COMPLETION.json").is_file():
        raise RuntimeError("formal N12 output already exists; refusing overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h0_rows = load_h0_rows()
    rows = list(h0_rows)
    pretrain_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for fold in FOLDS:
            existing = load_existing_candidate(fold, seed, OUT)
            if existing is not None:
                rows.append(existing)
                continue
            candidate, pretrain_row = train_candidate(fold, seed, device, OUT, 40, 10)
            rows.append(candidate)
            pretrain_rows.append(pretrain_row)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len([row for row in rows if row["cell"] == "R1_MCRM_ANCHORED"]) != 12:
        write_csv(OUT / "partial_summary_per_fold_seed.csv", rows)
        raise RuntimeError("N12 incomplete; formal completion not written")
    # Existing complete candidates may have pretraining summaries; recover them.
    if not pretrain_rows:
        for seed in SEEDS:
            for fold in FOLDS:
                path = OUT / "pretraining_runs" / f"seed{seed}" / "pretraining" / PRETRAIN_OBJECTIVE / fold / "run_manifest.json"
                if path.is_file():
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    pretrain_rows.append({"fold": fold, "seed": seed, "objective": PRETRAIN_OBJECTIVE, "epochs": manifest.get("epochs"), "mask_ratio": manifest.get("mask_ratio"), "encoder_state_hash": manifest.get("encoder_state_hash"), "artifact_root": str(path.parent.relative_to(ROOT)).replace("\\", "/"), "encoder_checkpoint_retained": False, "validation_selection": False, "outer_test_accessed": False})
    completion = aggregate(rows, pretrain_rows)
    print(json.dumps(completion, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
