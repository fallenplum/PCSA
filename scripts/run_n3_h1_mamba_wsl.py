"""Run the single-seed N3-H1 Mamba2 history-backbone experiment in WSL."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import run_n3_backbone_screen as base
from src.models.n3_history import build_n3_model

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "N3-H1_MAMBA2"
SEED = 2024
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")


def history_parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("mamba")))


def train_fold(fold: str, device: torch.device, epochs: int) -> dict[str, Any]:
    corpus, data, split_path = base.n1a.n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    stats = base.n1a.n1.fit_stats(data, train_idx)
    train_ds = base.dataset_for(data, train_idx, stats)
    val_ds = base.dataset_for(data, val_idx, stats)
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    train_eval = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)

    base.set_seed(SEED)
    model = build_n3_model(VARIANT, base.LOCK).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    root = ROOT / "results/n3_dev" / VARIANT / fold / f"seed{SEED}"
    root.mkdir(parents=True, exist_ok=True)
    total = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    hist = history_parameter_count(model)
    manifest = {
        "status": "running", "variant": VARIANT, "fold": fold, "seed": SEED,
        "corpus_sha256": base.sha256(corpus), "split_sha256": base.sha256(split_path),
        "config_sha256": base.sha256(ROOT / "configs/N3_BACKBONE_LOCK.json"),
        "outer_test_accessed": False, "total_instantiated_parameters": total,
        "trainable_parameters": trainable, "active_forward_path_parameters": trainable,
        "history_backbone_parameters": hist, "history_backbone": "official mamba_ssm Block wrapping Mamba2 x4",
        "residual_normalization": "official Block residual carry and MixerModel final LayerNorm",
        "dropout_on_mixer_output": True,
        "position_embedding_used": False, "device": str(device), "started_at": time.time(),
    }
    base.write_json(root / "run_manifest.json", manifest)

    query_idx = torch.from_numpy(
        np.rint(np.linspace(base.CONTEXT, base.HORIZON - 1, base.QCOUNT)).astype(np.int64)
    ).long().to(device)
    best = math.inf
    best_epoch = -1
    wait = 0
    history: list[dict[str, Any]] = []
    best_path = root / "best_model.pt"
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for raw in train_loader:
            batch = base.move(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                loss = base.masked_mse(
                    output.trajectory_queries,
                    batch["target"][:, query_idx],
                    batch["target_mask"][:, query_idx],
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        _, metric, _ = base.evaluate(model, val_loader, device, False)
        current = metric["dataset_macro_mape_percent"]
        history.append({"epoch": epoch, "train_loss": loss_sum / max(len(train_loader), 1), **metric})
        if current < best:
            best = current
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), best_path)
        else:
            wait += 1
        print(json.dumps({"fold": fold, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}), flush=True)
        if wait >= 10:
            break

    base.write_csv(root / "training_history.csv", history)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_rows, metric, val_batches = base.evaluate(model, val_loader, device, True)
    train_rows, _, train_batches = base.evaluate(model, train_eval, device, True)
    base.write_csv(root / "validation_per_battery.csv", val_rows)
    base.write_json(root / "validation_metrics.json", metric)
    base.n1a.save_horizon_and_trajectory(root, val_rows, base.pack_repr(val_batches))
    base.save_repr(root / "latent_representation.npz", {
        **{("train_" + k): v for k, v in base.pack_repr(train_batches).items()},
        **{("val_" + k): v for k, v in base.pack_repr(val_batches).items()},
    })
    manifest.update({
        "status": "complete", "best_epoch": best_epoch, "epochs_ran": len(history),
        "best_validation_dataset_macro_mape_percent": best, "finished_at": time.time(),
        "wall_time_seconds": time.time() - started,
        "peak_vram_mb": int(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else None,
    })
    base.write_json(root / "run_manifest.json", manifest)
    return {
        "variant": VARIANT, "fold": fold, "seed": SEED, "status": "COMPLETE", **metric,
        "best_epoch": best_epoch, "epochs_ran": len(history),
        "wall_time_seconds": manifest["wall_time_seconds"], "peak_vram_mb": manifest["peak_vram_mb"],
        "total_instantiated_parameters": total, "trainable_parameters": trainable,
        "active_forward_path_parameters": trainable, "history_backbone_parameters": hist,
        "outer_test_accessed": False, "run_root": str(root.relative_to(ROOT)).replace("\\", "/"),
    }


def sequence_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize ordered history outputs without persisting exploratory tensors."""
    out: list[dict[str, Any]] = []
    for row in rows:
        root = ROOT / row["run_root"]
        with np.load(root / "latent_representation.npz", allow_pickle=False) as payload:
            history = payload["val_history"].astype(np.float64)
            mask = payload["val_cycle_mask"].astype(bool)
        norms = np.linalg.norm(history, axis=2)
        diffs = np.linalg.norm(np.diff(history, axis=1), axis=2)
        for cycle in range(history.shape[1]):
            valid = mask[:, cycle]
            if not valid.any():
                continue
            out.append({
                "variant": VARIANT, "fold": row["fold"], "seed": SEED, "cycle": cycle + 1,
                "valid_samples": int(valid.sum()), "mean_history_norm": float(norms[valid, cycle].mean()),
                "mean_adjacent_delta": float(diffs[valid, cycle - 1].mean()) if cycle > 0 else "",
            })
    return out


def aggregate(rows: list[dict[str, Any]]) -> None:
    root = ROOT / "results/n3_dev"
    base.write_csv(root / "N3-H1_MAMBA2_summary.csv", rows)
    h0 = {
        r["fold"]: float(r["dataset_macro_mape_percent"])
        for r in csv.DictReader((root / "summary.csv").open(encoding="utf-8-sig"))
        if r["variant"] == "N3-H0_TRANSFORMER"
    }
    gains = {r["fold"]: h0[r["fold"]] - float(r["dataset_macro_mape_percent"]) for r in rows}
    mean_mape = float(np.mean([float(r["dataset_macro_mape_percent"]) for r in rows]))
    mean_gain = float(np.mean(list(gains.values())))
    base.write_csv(root / "N3-H1_MAMBA2_incremental_effects.csv", [{
        "contrast": "H0_to_H1", "left": "N3-H0_TRANSFORMER", "right": VARIANT,
        "mean_gain_pp": mean_gain, "positive_folds": int(sum(v > 0 for v in gains.values())),
        "fold_gains_pp": json.dumps(gains, sort_keys=True),
    }])
    base.write_csv(root / "N3-H1_MAMBA2_parameter_efficiency.csv", [{
        "variant": "N3-H0_TRANSFORMER", "mean_mape": float(np.mean(list(h0.values()))),
        "active_parameters": 690784, "history_backbone_parameters": 542976,
    }, {
        "variant": VARIANT, "mean_mape": mean_mape,
        "active_parameters": rows[0]["active_forward_path_parameters"],
        "history_backbone_parameters": rows[0]["history_backbone_parameters"],
    }])
    seq = sequence_rows(rows)
    base.write_csv(ROOT / "results/n3_mamba/sequence_statistics.csv", seq)
    base.write_json(ROOT / "results/n3_mamba/N3_H1_COMPLETION.json", {
        "status": "COMPLETE", "variant": VARIANT, "seed": SEED, "folds": list(FOLDS),
        "outer_test_accessed": False, "mean_mape": mean_mape, "mean_gain_h0_to_h1_pp": mean_gain,
        "positive_folds": int(sum(v > 0 for v in gains.values())),
        "h0_mean_mape": float(np.mean(list(h0.values()))),
        "history_parameter_target": {"h0": 542976, "h1_mamba2": rows[0]["history_backbone_parameters"]},
        "mamba_environment": base.audit_mamba_environment(),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.aggregate_only:
        rows = []
        for fold in FOLDS:
            root = ROOT / "results/n3_dev" / VARIANT / fold / f"seed{SEED}"
            manifest = base.read_json(root / "run_manifest.json")
            metric = base.read_json(root / "validation_metrics.json")
            rows.append({
                "variant": VARIANT, "fold": fold, "seed": SEED, "status": "COMPLETE", **metric,
                "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"],
                "wall_time_seconds": manifest["wall_time_seconds"], "peak_vram_mb": manifest["peak_vram_mb"],
                "total_instantiated_parameters": manifest["total_instantiated_parameters"],
                "trainable_parameters": manifest["trainable_parameters"],
                "active_forward_path_parameters": manifest["active_forward_path_parameters"],
                "history_backbone_parameters": manifest["history_backbone_parameters"],
                "outer_test_accessed": False, "run_root": str(root.relative_to(ROOT)).replace("\\", "/"),
            })
    else:
        rows = [train_fold(fold, device, args.epochs) for fold in FOLDS]
    aggregate(rows)
    print(json.dumps({"status": "COMPLETE", "variant": VARIANT, "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
