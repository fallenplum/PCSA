"""Train the first matched Multi-Anchor State Transition Network cells.

The experiment keeps the locked N1-C0 history encoder and varies only the
state-relative readout: direct anchored, fixed anchored basis, and the same
basis with cross-anchor consistency.  Every sample is expanded to the four
observed cutoffs, and the grouped sampler keeps all four cutoffs of one battery
in the same batch so the consistency term never needs future labels.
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
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7

# The experiment worktree stores code and cached fold corpora, while the
# canonical corpus and split manifests remain in the primary checkout.
PRIMARY_DATA = ROOT.parent / "battery-tsfm-bdtf-paper" / "data" / "paper_canonical_data_v1"
if PRIMARY_DATA.is_dir():
    import paper_bdtf.core as _paper_core

    _paper_core.DATA = PRIMARY_DATA
    n1.DATA = PRIMARY_DATA


FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("D0_direct_anchored", "D1_anchored_basis", "D2_anchored_basis_consistency")
EXTRA_CELLS = ("D3_direct_anchored_consistency",)
ALL_CELLS = CELLS + EXTRA_CELLS
CUTOFFS = (25, 50, 75, 100)
PAIRS = ((25, 50), (25, 75), (25, 100), (50, 75), (50, 100), (75, 100))
CONTEXT = 100
HORIZON = 5000
QUERY_COUNT = int(n6.QUERY_COUNT)
QUERY_INDICES = n6.QUERY_INDICES
BASIS_RANK = 4
CONSISTENCY_WEIGHT = 0.1
BATCH_GROUPS = 8
EPOCHS = int(n6.EPOCHS)
PATIENCE = int(n6.PATIENCE)
LR = float(n6.LR)
WEIGHT_DECAY = float(n6.WEIGHT_DECAY)
GRAD_CLIP = float(n6.GRAD_CLIP)
INPUT_VARIANT = "N1A-V4_SOH_RAW"
LOCK = ROOT / "configs/MAST1_MULTI_ANCHOR_TRANSITION_LOCK.json"
OUT = ROOT / "results/mast1_multi_anchor_transition"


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
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MultiAnchorDataset(Dataset):
    """Four deterministic cutoff views per source row."""

    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray]) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.base = n1a.AttributionDataset(data, np.repeat(self.indices, len(CUTOFFS)), stats, INPUT_VARIANT)
        self.data = data

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = self.base[item]
        cutoff = int(CUTOFFS[item % len(CUTOFFS)])
        observed = row["cycle_mask"].bool()
        positions = torch.arange(observed.shape[0], dtype=torch.long)
        prefix = positions < cutoff
        mask = observed & prefix
        row["curves"] = row["curves"].clone()
        row["physical"] = row["physical"].clone()
        row["curves"][~mask] = 0.0
        row["physical"][~mask] = 0.0
        row["cycle_mask"] = mask
        row["anchor_soh"] = row["soh_prefix"][cutoff - 1].clone()
        row["cutoff"] = torch.tensor(cutoff, dtype=torch.long)
        row["group_index"] = torch.tensor(item // len(CUTOFFS), dtype=torch.long)
        row["source_index"] = torch.tensor(int(self.base.indices[item]), dtype=torch.long)
        return row


class GroupBatchSampler(Sampler[list[int]]):
    def __init__(self, n_groups: int, groups_per_batch: int, seed: int) -> None:
        self.n_groups = int(n_groups)
        self.groups_per_batch = int(groups_per_batch)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self) -> Iterable[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(self.n_groups)
        for start in range(0, self.n_groups, self.groups_per_batch):
            batch: list[int] = []
            for group in order[start:start + self.groups_per_batch]:
                base = int(group) * len(CUTOFFS)
                batch.extend(base + offset for offset in range(len(CUTOFFS)))
            yield batch

    def __len__(self) -> int:
        return int(math.ceil(self.n_groups / self.groups_per_batch))


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def encode_history(base: nn.Module, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    history = base.cycle_encoder(curves, physical) + base.position[:, :curves.shape[1]]
    padding = ~cycle_mask.bool()
    for block in base.history_blocks:
        history, _, _ = block(history, padding)
    history = base.history_norm(history)
    weights = cycle_mask.to(history.dtype).unsqueeze(-1)
    pooled = (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    return history, pooled


class DirectMAST(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.base = n7.build_base(device)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward_delta(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
        del cutoff
        return self.base(curves, physical, cycle_mask).trajectory_queries


class BasisMAST(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.base = n7.build_base(device)
        # The unused N1-C0 direct head is removed.  The basis head is sized to
        # within 52 parameters of the removed direct head.
        del self.base.direct_head
        hidden = 496
        self.coefficient_head = nn.Sequential(
            nn.LayerNorm(int(n6.DIRECT_CONFIG["d_model"])),
            nn.Linear(int(n6.DIRECT_CONFIG["d_model"]), hidden),
            nn.GELU(),
            nn.Dropout(float(n6.DIRECT_CONFIG["dropout"])),
            nn.Linear(hidden, BASIS_RANK),
        )

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward_delta(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
        _, pooled = encode_history(self.base, curves, physical, cycle_mask)
        coefficients = self.coefficient_head(pooled)
        positions = self.query_positions.to(device=pooled.device, dtype=pooled.dtype).unsqueeze(0)
        k = cutoff.to(pooled.dtype).unsqueeze(1)
        u = ((positions - k) / (float(HORIZON - 1) - k).clamp_min(1.0)).clamp_min(0.0).clamp_max(1.0)
        basis = torch.stack([u.pow(power) for power in range(1, BASIS_RANK + 1)], dim=-1)
        return (coefficients.unsqueeze(1) * basis).sum(dim=-1)


def build_model(cell: str, device: torch.device) -> nn.Module:
    if cell in {"D0_direct_anchored", "D3_direct_anchored_consistency"}:
        return DirectMAST(device).to(device)
    if cell in {"D1_anchored_basis", "D2_anchored_basis_consistency"}:
        return BasisMAST(device).to(device)
    raise ValueError(cell)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def consistency_loss(delta: torch.Tensor, anchor: torch.Tensor, cutoff: torch.Tensor, target_mask: torch.Tensor, query_indices: torch.Tensor) -> torch.Tensor:
    groups = delta.shape[0] // len(CUTOFFS)
    if groups == 0:
        return delta.new_zeros(())
    delta = delta[:groups * len(CUTOFFS)].reshape(groups, len(CUTOFFS), -1)
    anchor = anchor[:groups * len(CUTOFFS)].reshape(groups, len(CUTOFFS))
    target_mask = target_mask[:groups * len(CUTOFFS)].reshape(groups, len(CUTOFFS), -1)
    losses = []
    index = {cutoff: i for i, cutoff in enumerate(CUTOFFS)}
    for ka, kb in PAIRS:
        ia, ib = index[ka], index[kb]
        transition = anchor[:, ib] - anchor[:, ia]
        residual = delta[:, ia] - transition.unsqueeze(-1) - delta[:, ib]
        mask = target_mask[:, ia] & target_mask[:, ib]
        losses.append(masked_mse(residual, torch.zeros_like(residual), mask))
    return torch.stack(losses).mean() if losses else delta.new_zeros(())


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    query_positions = model.query_positions.float()
    with torch.no_grad():
        for raw in loader:
            batch = batch_to_device(raw, device)
            delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"], batch["cutoff"])
            pred_queries = delta + batch["anchor_soh"].to(delta.dtype).unsqueeze(-1)
            full = n1a.interpolate_queries(pred_queries.float(), query_positions, HORIZON)
            metric_rows = n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"])
            for metric_row, cutoff in zip(metric_rows, batch["cutoff"].cpu().tolist()):
                metric_row["cutoff"] = int(cutoff)
            rows.extend(metric_rows)
    if not rows:
        raise RuntimeError("MAST validation produced no rows")
    by_cutoff: dict[int, dict[str, list[float]]] = {}
    for row in rows:
        by_cutoff.setdefault(int(row["cutoff"]), {}).setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    cutoff_metrics = {}
    for cutoff, domains in sorted(by_cutoff.items()):
        cutoff_metrics[str(cutoff)] = float(np.mean([np.mean(values) for values in domains.values()]))
    metric = {
        "battery_count": len(rows),
        "cutoff_count": len(cutoff_metrics),
        "dataset_macro_mape_percent": float(np.mean(list(cutoff_metrics.values()))),
        "cutoff_macro_mape_percent": float(np.mean(list(cutoff_metrics.values()))),
        "battery_macro_mape_percent": float(np.mean([row["mape_percent"] for row in rows])),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "tau50_mape_percent": float(np.nanmean([row["tau50_mape_percent"] for row in rows])),
        "tau100_mape_percent": float(np.nanmean([row["tau100_mape_percent"] for row in rows])),
        "tau200_mape_percent": float(np.nanmean([row["tau200_mape_percent"] for row in rows])),
        "cutoff_metrics": cutoff_metrics,
    }
    return rows, metric


def risk_profile(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values: dict[str, list[float]] = {}
    for row in rows:
        values.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    risks = np.asarray([np.mean(v) for _, v in sorted(values.items())], dtype=np.float64)
    return {
        "source_validation_domain_count": int(len(risks)),
        "source_domain_risk_std_percent": float(risks.std()),
        "source_domain_risk_max_percent": float(risks.max()),
        "source_domain_risk_min_percent": float(risks.min()),
    }


def train_cell(
    fold: str,
    cell: str,
    seed: int,
    device: torch.device,
    output_root: Path,
    epochs: int | None = None,
    post_select_callback: Any = None,
    lock_path: Path = LOCK,
    protocol: str = "MAST1_MULTI_ANCHOR_STATE_TRANSITION",
) -> dict[str, Any]:
    set_seed(seed)
    _, data, split_path = n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    stats = n1.fit_stats(data, train_idx)
    train_ds = MultiAnchorDataset(data, train_idx, stats)
    val_ds = MultiAnchorDataset(data, val_idx, stats)
    train_loader = DataLoader(train_ds, batch_sampler=GroupBatchSampler(len(train_idx), BATCH_GROUPS, seed), num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=GroupBatchSampler(len(val_idx), BATCH_GROUPS, seed + 10000), num_workers=0)
    model = build_model(cell, device)
    initial_hash = tensor_state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(QUERY_INDICES).long().to(device)
    run_epochs = int(epochs if epochs is not None else EPOCHS)
    patience = min(PATIENCE, run_epochs)
    run_root = output_root / cell / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": protocol,
        "cell": cell,
        "fold": fold,
        "seed": seed,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer",
        "cutoffs": list(CUTOFFS),
        "coordinate": "encoded SOH anchor + state-relative transition delta",
        "input_variant": INPUT_VARIANT,
        "loss": "masked query MSE; D2/D3 add cross-anchor consistency",
        "consistency_weight": CONSISTENCY_WEIGHT if cell in {"D2_anchored_basis_consistency", "D3_direct_anchored_consistency"} else 0.0,
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "future_labels_used_in_consistency_loss": False,
        "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(lock_path),
        "hyperparameters": {"batch_groups": BATCH_GROUPS, "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "epochs": run_epochs, "patience": patience, "gradient_clip_norm": GRAD_CLIP, "basis_rank": BASIS_RANK},
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "trainable_parameter_count": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "initial_model_state_hash": initial_hash,
        "checkpoint_artifact_retained": False,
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
        loss_sum = 0.0
        mse_sum = 0.0
        consistency_sum = 0.0
        batches = 0
        for raw in train_loader:
            batch = batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                delta = model.forward_delta(batch["curves"], batch["physical"], batch["cycle_mask"], batch["cutoff"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                pred_q = delta + batch["anchor_soh"].to(delta.dtype).unsqueeze(-1)
                mse = masked_mse(pred_q, target_q, mask_q)
                trans = consistency_loss(delta, batch["anchor_soh"], batch["cutoff"], mask_q, query_indices) if cell in {"D2_anchored_basis_consistency", "D3_direct_anchored_consistency"} else delta.new_zeros(())
                loss = mse + CONSISTENCY_WEIGHT * trans
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu())
            mse_sum += float(mse.detach().cpu())
            consistency_sum += float(trans.detach().cpu())
            batches += 1
        _, val_metric = evaluate(model, val_loader, device)
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": loss_sum / max(batches, 1), "train_mse": mse_sum / max(batches, 1), "train_consistency": consistency_sum / max(batches, 1), **val_metric})
        print(json.dumps({"stage": "MAST1", "cell": cell, "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"MAST1 produced no selected state for {fold}/{cell}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = evaluate(model, val_loader, device)
    risk = risk_profile(val_rows)
    if post_select_callback is not None:
        post_select_callback(
            fold=fold,
            cell=cell,
            seed=seed,
            model=model,
            val_loader=val_loader,
            device=device,
            selected_model_state_hash=tensor_state_hash(model),
            val_metric=val_metric,
        )
    write_csv(run_root / "training_history.csv", history)
    write_csv(run_root / "validation_per_battery.csv", val_rows)
    write_json(run_root / "validation_metrics.json", val_metric)
    write_json(run_root / "risk_profile.json", risk)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": cell, "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk, "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": manifest["parameter_count"], "trainable_parameter_count": manifest["trainable_parameter_count"], "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def aggregate(rows: list[dict[str, Any]], output_root: Path, seed: int) -> dict[str, Any]:
    write_csv(output_root / "summary_per_fold.csv", rows)
    summary = []
    for cell in CELLS:
        values = [row for row in rows if row["cell"] == cell]
        summary.append({"cell": cell, "seed": seed, "fold_count": len(values), "mean_dataset_macro_mape_percent": float(np.mean([float(v["dataset_macro_mape_percent"]) for v in values])) if values else None, "std_fold_dataset_macro_mape_percent": float(np.std([float(v["dataset_macro_mape_percent"]) for v in values])) if values else None, "mean_source_domain_risk_std_percent": float(np.mean([float(v["source_domain_risk_std_percent"]) for v in values])) if values else None, "parameter_count": sorted({int(v["parameter_count"]) for v in values}), "outer_test_accessed": any(bool(v["outer_test_accessed"]) for v in values)})
    write_csv(output_root / "summary_by_cell.csv", summary)
    d0 = next((x for x in summary if x["cell"] == "D0_direct_anchored"), None)
    contrasts = []
    if d0:
        for item in summary:
            if item["cell"] != "D0_direct_anchored" and item["mean_dataset_macro_mape_percent"] is not None:
                contrasts.append({"cell": item["cell"], "mean_gain_pp_vs_D0": float(d0["mean_dataset_macro_mape_percent"] - item["mean_dataset_macro_mape_percent"])})
    write_json(output_root / "contrasts_vs_D0.json", contrasts)
    completion = {"status": "COMPLETE" if len(rows) == len(FOLDS) * len(CELLS) else "INCOMPLETE", "protocol": "MAST1_MULTI_ANCHOR_STATE_TRANSITION", "seed": seed, "folds": list(FOLDS), "cells": list(CELLS), "row_count": len(rows), "outer_test_accessed": False, "contrasts_vs_D0": contrasts}
    write_json(output_root / "MAST1_COMPLETION.json", completion)
    return completion


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", choices=FOLDS, action="append")
    parser.add_argument("--cell", choices=ALL_CELLS, action="append")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    folds = tuple(args.fold) if args.fold else FOLDS
    cells = tuple(args.cell) if args.cell else CELLS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for fold in folds:
        for cell in cells:
            run_root = output_root / cell / fold / f"seed{args.seed}"
            if (run_root / "run_manifest.json").is_file():
                try:
                    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
                    if manifest.get("status") == "COMPLETE":
                        metrics = json.loads((run_root / "validation_metrics.json").read_text(encoding="utf-8"))
                        risk = json.loads((run_root / "risk_profile.json").read_text(encoding="utf-8"))
                        rows.append({"cell": cell, "fold": fold, "seed": args.seed, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "parameter_count": manifest["parameter_count"], "trainable_parameter_count": manifest["trainable_parameter_count"], "initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")})
                        print(json.dumps({"stage": "MAST1", "action": "REUSE", "cell": cell, "fold": fold, "seed": args.seed}, ensure_ascii=False), flush=True)
                        continue
                except Exception:
                    pass
            rows.append(train_cell(fold, cell, args.seed, device, output_root, args.epochs))
    aggregate(rows, output_root, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
