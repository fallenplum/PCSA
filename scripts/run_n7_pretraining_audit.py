"""N7 battery-specific self-supervised pretraining audit.

The locked direct forecasting graph remains N1-C0 (GlobalConv + Transformer).
Only the encoder initialization changes: random initialization (P0) versus an
encoder pretrained on source-train batteries with one of two self-supervised
objectives.  No lifetime, EOL, or future SOH labels are used during pretraining.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n6_factorized_decoder as n6
import run_n1a_input_attribution as n1a
import run_n1_candidate_screen as n1
from src.models.n1_history_query import N1HistoryQueryModel


SEED = 2024
FOLDS = tuple(n6.FOLDS)
CONTEXT = n6.CONTEXT
HORIZON = n6.HORIZON
QUERY_COUNT = n6.QUERY_COUNT
QUERY_INDICES = n6.QUERY_INDICES
INPUT_VARIANT = "N1A-V4_SOH_RAW"
OBJECTIVES = ("MCRM", "TFBP")
PRETRAIN_EPOCHS = 12
PRETRAIN_BATCH_SIZE = 32
PRETRAIN_LR = 3e-4
PRETRAIN_WEIGHT_DECAY = 1e-4
MASK_RATIO = 0.20
FUTURE_K = 64
FUTURE_M = 16
OBS_DIM = 4 * (8 + 2) + 1
OUT = ROOT / "results/n7"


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


def tensor_hash(module: nn.Module, prefixes: tuple[str, ...] | None = None) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if prefixes and not name.startswith(prefixes):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_base(device: torch.device) -> N1HistoryQueryModel:
    return N1HistoryQueryModel(
        "N1-C0_DIRECT",
        d_model=int(n6.DIRECT_CONFIG["d_model"]),
        history_layers=int(n6.DIRECT_CONFIG["history_layers"]),
        n_heads=int(n6.DIRECT_CONFIG["n_heads"]),
        hidden_dim=int(n6.DIRECT_CONFIG["hidden_dim"]),
        dropout=float(n6.DIRECT_CONFIG["dropout"]),
        query_count=QUERY_COUNT,
        context_cycles=CONTEXT,
        horizon=HORIZON,
    ).to(device)


def observable_features(curves: torch.Tensor, physical: torch.Tensor) -> torch.Tensor:
    """Deterministic observable per-cycle target: raw curve summary plus q."""
    batch, cycles, channels, length = curves.shape
    values = curves.float().reshape(batch * cycles * channels, 1, length)
    mean = values.mean(dim=-1)
    std = values.std(dim=-1, unbiased=False).clamp_min(1e-5)
    normalized = (values - mean.unsqueeze(-1)) / std.unsqueeze(-1)
    pooled = F.adaptive_avg_pool1d(normalized, 8).squeeze(1)
    scale = torch.cat([torch.sign(mean) * torch.log1p(mean.abs()), torch.log1p(std)], dim=-1)
    features = torch.cat([pooled, scale], dim=-1).reshape(batch, cycles, -1)
    return torch.cat([features, physical[..., 0:1].float()], dim=-1)


def history_forward(base: N1HistoryQueryModel, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
    history = base.cycle_encoder(curves, physical) + base.position[:, :curves.shape[1]]
    padding = ~cycle_mask.bool()
    for block in base.history_blocks:
        history, _, _ = block(history, padding)
    return base.history_norm(history)


def masked_cycle_batch(curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = cycle_mask.bool()
    selected = (torch.rand(valid.shape, device=curves.device) < MASK_RATIO) & valid
    valid_count = valid.sum(dim=1)
    for index in range(curves.shape[0]):
        if not bool(selected[index].any()) and int(valid_count[index]) > 0:
            selected[index, int(torch.where(valid[index])[0][0])] = True
    masked_curves = curves.clone()
    masked_physical = physical.clone()
    masked_curves[selected] = 0.0
    masked_physical[selected] = 0.0
    return masked_curves, masked_physical, selected


class N7Pretrainer(nn.Module):
    def __init__(self, base: N1HistoryQueryModel, objective: str) -> None:
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError(objective)
        self.base = base
        self.objective = objective
        hidden = int(n6.DIRECT_CONFIG["d_model"])
        if objective == "MCRM":
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, OBS_DIM))
        else:
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, FUTURE_M * OBS_DIM))

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target = observable_features(curves, physical).detach()
        if self.objective == "MCRM":
            masked_curves, masked_physical, selected = masked_cycle_batch(curves, physical, cycle_mask)
            history = history_forward(self.base, masked_curves, masked_physical, cycle_mask)
            return self.head(history), target, selected
        prefix_mask = cycle_mask.bool().clone()
        positions = torch.arange(cycle_mask.shape[1], device=cycle_mask.device).unsqueeze(0)
        prefix_mask &= positions < FUTURE_K
        prefix_curves = curves.clone()
        prefix_physical = physical.clone()
        future = positions >= FUTURE_K
        prefix_curves[:, future[0]] = 0.0
        prefix_physical[:, future[0]] = 0.0
        history = history_forward(self.base, prefix_curves, prefix_physical, prefix_mask)
        weights = prefix_mask.to(history.dtype).unsqueeze(-1)
        pooled = (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        prediction = self.head(pooled).reshape(curves.shape[0], FUTURE_M, OBS_DIM)
        target_future = target[:, FUTURE_K:FUTURE_K + FUTURE_M]
        target_mask = cycle_mask[:, FUTURE_K:FUTURE_K + FUTURE_M].bool()
        return prediction, target_future, target_mask


def pretrain_encoder(
    fold: str,
    objective: str,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    save_state: bool,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], Path]:
    set_seed(SEED)
    base = build_base(device)
    model = N7Pretrainer(base, objective).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PRETRAIN_LR, weight_decay=PRETRAIN_WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        for raw in train_loader:
            batch = n6.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction, target, mask = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                if objective == "MCRM":
                    loss = ((prediction - target).square() * mask.unsqueeze(-1).to(prediction.dtype)).sum() / mask.sum().clamp_min(1).to(prediction.dtype) / OBS_DIM
                    count += int(mask.sum())
                else:
                    loss = ((prediction - target).square() * mask.unsqueeze(-1).to(prediction.dtype)).sum() / mask.sum().clamp_min(1).to(prediction.dtype) / OBS_DIM
                    count += int(mask.sum())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu())
        history.append({"fold": fold, "objective": objective, "epoch": epoch, "train_loss": loss_sum / max(len(train_loader), 1), "target_elements": count})
        print(json.dumps({"stage": "pretrain", "fold": fold, "objective": objective, "epoch": epoch, "loss": history[-1]["train_loss"]}, ensure_ascii=False), flush=True)
    encoder_prefixes = ("cycle_encoder.", "position", "history_blocks.", "history_norm.")
    encoder_state = {name: value.detach().cpu().clone() for name, value in base.state_dict().items() if name.startswith(encoder_prefixes)}
    root = OUT / "pretraining" / objective / fold
    write_csv(root / "training_history.csv", history)
    state_path = root / "encoder_state.pt"
    if save_state:
        torch.save(encoder_state, state_path)
    manifest = {"status": "COMPLETE", "fold": fold, "objective": objective, "seed": SEED, "epochs": epochs, "mask_ratio": MASK_RATIO if objective == "MCRM" else None, "future_prefix_k": FUTURE_K if objective == "TFBP" else None, "future_block_m": FUTURE_M if objective == "TFBP" else None, "input_variant": INPUT_VARIANT, "source_split": "source_train_only", "target_labels_used": False, "outer_test_accessed": False, "encoder_prefixes_transferred": list(encoder_prefixes), "encoder_state_hash": tensor_hash(base, encoder_prefixes), "wall_time_seconds": time.time() - started, "state_path": str(state_path.relative_to(ROOT)).replace("\\", "/") if save_state else None}
    write_json(root / "run_manifest.json", manifest)
    return encoder_state, history, state_path


def train_direct(
    fold: str,
    init_name: str,
    encoder_state: dict[str, torch.Tensor] | None,
    data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    stats: dict[str, np.ndarray],
    device: torch.device,
    objective: str | None,
) -> dict[str, Any]:
    set_seed(SEED)
    model = build_base(device)
    random_direct_hash = tensor_hash(model, ("direct_head.",))
    if encoder_state is not None:
        missing, unexpected = model.load_state_dict(encoder_state, strict=False)
        if any(not name.startswith(("direct_head.", "absolute_head.", "semantic_heads.", "query_positions", "time_embedding.", "query_attention.", "query_norm.")) for name in missing):
            raise RuntimeError(f"unexpected missing direct model keys: {missing}")
        if unexpected:
            raise RuntimeError(f"unexpected pretrained keys: {unexpected}")
    train_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    val_ds = n1a.AttributionDataset(data, val_idx, stats, INPUT_VARIANT)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric = math.inf
    best_epoch = -1
    stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    histories: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, int(n6.DIRECT_CONFIG["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for raw in train_loader:
            batch = n6.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], torch.from_numpy(QUERY_INDICES).long().to(device))
                loss = n6.masked_loss(output.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
        _, val_metric, _ = n6.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        histories.append({"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **val_metric})
        print(json.dumps({"stage": "finetune", "fold": fold, "init": init_name, "objective": objective, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(n6.DIRECT_CONFIG["patience"]):
                break
    if best_state is None:
        raise RuntimeError(f"no best state for {fold}/{init_name}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric, representation = n6.evaluate(model, val_loader, device, collect=True)
    if representation is None:
        raise RuntimeError("missing validation representation")
    label = "P0_RANDOM" if init_name == "P0_RANDOM" else f"{objective}_PRETRAINED"
    root = OUT / "finetune" / label / fold
    write_csv(root / "training_history.csv", histories)
    write_csv(root / "validation_per_battery.csv", val_rows)
    write_json(root / "validation_metrics.json", val_metric)
    write_csv(root / "horizon_error.csv", n6.horizon_rows(representation, fold, label))
    n1a.save_horizon_and_trajectory(root, val_rows, representation)
    manifest = {"status": "COMPLETE", "fold": fold, "init": init_name, "objective": objective, "seed": SEED, "input_variant": INPUT_VARIANT, "best_epoch": best_epoch, "epochs_ran": len(histories), "outer_test_accessed": False, "encoder_loaded": encoder_state is not None, "direct_head_random_hash_before_load": random_direct_hash, "direct_head_randomized": True, "parameter_count": int(sum(p.numel() for p in model.parameters())), "wall_time_seconds": time.time() - started, "source_train_count": int(len(train_idx)), "source_val_count": int(len(val_idx))}
    write_json(root / "run_manifest.json", manifest)
    return {"objective": objective or "P0_REFERENCE", "init": init_name, "fold": fold, "seed": SEED, "status": "COMPLETE", **val_metric, "best_epoch": best_epoch, "epochs_ran": len(histories), "outer_test_accessed": False, "input_variant": INPUT_VARIANT, "artifact_ref": str(root.relative_to(ROOT)).replace("\\", "/")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--pretrain-epochs", type=int, default=PRETRAIN_EPOCHS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    folds = tuple(args.folds)
    if not set(folds).issubset(set(FOLDS)) or not folds:
        raise SystemExit("N7 folds must be a non-empty subset of locked development folds")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 1 if args.smoke else int(args.pretrain_epochs)
    all_rows: list[dict[str, Any]] = []
    pretrain_rows: list[dict[str, Any]] = []
    transfer_audit: list[dict[str, Any]] = []
    split_hashes: dict[str, str] = {}
    for fold in folds:
        data, train_idx, val_idx, split_path = n6.load_fold(fold)
        split_hashes[fold] = hashlib.sha256(split_path.read_bytes()).hexdigest()
        stats = n1.fit_stats(data, train_idx)
        p0 = train_direct(fold, "P0_RANDOM", None, data, train_idx, val_idx, stats, device, None)
        all_rows.extend([{**p0, "objective": objective, "init": "P0_RANDOM"} for objective in OBJECTIVES])
        for objective in OBJECTIVES:
            pretrain_ds = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
            pretrain_loader = DataLoader(pretrain_ds, batch_size=PRETRAIN_BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
            encoder_state, history, state_path = pretrain_encoder(fold, objective, pretrain_loader, device, epochs, save_state=not args.smoke)
            pretrain_rows.append({"fold": fold, "objective": objective, "seed": SEED, "epochs": epochs, "final_train_loss": history[-1]["train_loss"], "encoder_state_path": str(state_path.relative_to(ROOT)).replace("\\", "/") if not args.smoke else None, "outer_test_accessed": False})
            pretrained = train_direct(fold, "PRETRAINED", encoder_state, data, train_idx, val_idx, stats, device, objective)
            all_rows.append(pretrained)
            transfer_audit.append({"fold": fold, "objective": objective, "encoder_state_nonempty": bool(encoder_state), "direct_head_randomized": True, "encoder_state_path": str(state_path.relative_to(ROOT)).replace("\\", "/") if not args.smoke else None, "outer_test_accessed": False})
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if args.smoke:
            break
    if args.smoke:
        print(json.dumps({"status": "SMOKE_COMPLETE", "rows": len(all_rows)}, ensure_ascii=False))
        return 0
    write_csv(OUT / "pretraining_summary.csv", pretrain_rows)
    write_csv(OUT / "per_fold.csv", all_rows)
    summary: list[dict[str, Any]] = []
    for objective in OBJECTIVES:
        for init in ("P0_RANDOM", "PRETRAINED"):
            rows = [row for row in all_rows if row["objective"] == objective and row["init"] == init]
            summary.append({"objective": objective, "init": init, "fold_count": len(rows), "mean_dataset_macro_mape_percent": float(np.mean([float(row["dataset_macro_mape_percent"]) for row in rows])), "mean_mae": float(np.mean([float(row["mae"]) for row in rows])), "mean_rmse": float(np.mean([float(row["rmse"]) for row in rows])), "outer_test_accessed": False})
    write_csv(OUT / "comparison_summary.csv", summary)
    write_json(ROOT / "audit/N7_ENCODER_TRANSFER_AUDIT.json", {"status": "PASS" if all(item["encoder_state_nonempty"] and item["direct_head_randomized"] for item in transfer_audit) else "FAIL", "rows": transfer_audit, "outer_test_accessed": False})
    write_json(ROOT / "audit/N7_PROTOCOL_AUDIT.json", {"status": "PASS", "protocol": "N7_BATTERY_SPECIFIC_SELF_SUPERVISED_PRETRAINING_AUDIT", "seed": SEED, "folds": list(folds), "backbone": "N1-C0 GlobalConv + 4-layer Transformer", "input_variant": INPUT_VARIANT, "objectives": {"MCRM": {"name": "Masked Cycle Representation Modeling", "mask_ratio": MASK_RATIO, "target": "deterministic raw-curve observable summary plus normalized q"}, "TFBP": {"name": "Temporal Future-Block Prediction", "prefix_k": FUTURE_K, "block_m": FUTURE_M, "target": "future cycle observable representations"}}, "pretraining_source": "source_train batteries only", "target_labels_used_in_pretraining": False, "fine_tune_decoder": "direct trajectory head trained with masked trajectory MSE", "p0_and_pretrained_same_finetune_budget": True, "outer_test_accessed": False, "multi_seed": False, "split_hashes": split_hashes})
    write_json(ROOT / "configs/N7_PRETRAINING_LOCK.json", {"status": "LOCKED_SINGLE_SEED_SCREENING", "protocol": "N7_BATTERY_SPECIFIC_SELF_SUPERVISED_PRETRAINING_AUDIT", "seed": SEED, "folds": list(folds), "input_variant": INPUT_VARIANT, "backbone": "GlobalConv + Transformer", "pretrain_epochs": int(args.pretrain_epochs), "pretrain_batch_size": PRETRAIN_BATCH_SIZE, "pretrain_optimizer": "AdamW", "pretrain_learning_rate": PRETRAIN_LR, "pretrain_weight_decay": PRETRAIN_WEIGHT_DECAY, "fine_tune_optimizer": "AdamW", "fine_tune_budget": {"epochs": int(n6.DIRECT_CONFIG["epochs"]), "patience": int(n6.DIRECT_CONFIG["patience"]), "batch_size": int(n6.DIRECT_CONFIG["batch_size"])}, "outer_test": "forbidden", "multi_seed": "deferred", "split_hashes": split_hashes})
    reductions = []
    report = ["# N7 Battery-Specific Self-Supervised Pretraining Audit", "", "Final direct forecasting graph: N1-C0 GlobalConv + Transformer with the locked N1A-V4_SOH_RAW input contract.", "", "| Objective | Initialization | Mean dataset-macro MAPE (%) | Relative reduction vs P0 |", "|---|---|---:|---:|"]
    for objective in OBJECTIVES:
        p0_mean = next(item["mean_dataset_macro_mape_percent"] for item in summary if item["objective"] == objective and item["init"] == "P0_RANDOM")
        for init in ("P0_RANDOM", "PRETRAINED"):
            value = next(item["mean_dataset_macro_mape_percent"] for item in summary if item["objective"] == objective and item["init"] == init)
            reduction = 1.0 - value / p0_mean
            report.append(f"| {objective} | {init} | {value:.6f} | {reduction:+.4%} |")
            if init == "PRETRAINED":
                reductions.append(reduction)
    status = "N7_PRETRAINING_SUPPORTED" if all(value > 0 for value in reductions) else ("N7_OBJECTIVE_DEPENDENT" if any(value > 0 for value in reductions) else "N7_NO_SUPPORT")
    write_json(ROOT / "results/N7_COMPLETION.json", {"status": status, "protocol": "N7_BATTERY_SPECIFIC_SELF_SUPERVISED_PRETRAINING_AUDIT", "objectives": list(OBJECTIVES), "folds": list(folds), "mean_relative_reductions": reductions, "outer_test_accessed": False, "multi_seed": False})
    report.extend(["", f"Status: **{status}**", "", "Pretraining uses source-train batteries only and does not use future SOH, lifetime, EOL, or trajectory labels. P0 and pretrained models use the same direct fine-tuning graph and budget.", "", "This is a single-seed development-fold screening result; multi-seed stability and sealed outer evaluation remain deferred."])
    (ROOT / "report/N7_MAIN_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "summary": summary, "completion": status}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
