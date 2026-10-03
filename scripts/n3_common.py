from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from src.models.n1_history_query import interpolate_queries
from src.models.n1_history_query.model import N1HistoryQueryModel
from src.models.n3_history import build_n3_model

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
HORIZON = 5000


def load_fold(fold: str):
    corpus, data, _ = n1a.n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    stats = n1a.n1.fit_stats(data, train_idx)
    return corpus, data, stats, train_idx, val_idx


def val_loader(data: dict[str, np.ndarray], stats: dict[str, np.ndarray], indices: np.ndarray) -> DataLoader:
    return DataLoader(n1a.AttributionDataset(data, indices, stats, "N1A-V4_SOH_RAW"), batch_size=32, shuffle=False, num_workers=0)


def load_model(variant: str, fold: str, device: torch.device):
    config = __import__("json").loads((ROOT / "configs/N3_BACKBONE_LOCK.json").read_text(encoding="utf-8"))
    if variant == "N3-H0_TRANSFORMER":
        # H0 is the locked N1A-V4/S0 checkpoint.  Its unused query/semantic
        # modules remain in the state dict, so load the original full graph
        # and expose the N3-compatible variant label to diagnostics.
        model = N1HistoryQueryModel(
            "N1-C0_DIRECT", d_model=int(config["d_model"]),
            history_layers=int(config["history_layers"]),
            n_heads=int(config["n_heads"]), hidden_dim=int(config["hidden_dim"]),
            dropout=float(config["dropout"]), query_count=int(config["query_count"]),
            context_cycles=int(config["context_cycles"]), horizon=int(config["horizon"]),
        )
        model.variant = variant
        path = ROOT / "results/n1a_input_attribution/N1A-V4_SOH_RAW" / fold / f"seed{SEED}" / "best_model.pt"
    else:
        model = build_n3_model(variant, config)
        path = ROOT / "results/n3_dev" / variant / fold / f"seed{SEED}" / "best_model.pt"
    model = model.to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def encode(model, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    return model.cycle_encoder(batch["curves"], batch["physical"])


def history_from_embeddings(model, encoded: torch.Tensor, cycle_mask: torch.Tensor | None = None, mode: str = "normal", permutation: np.ndarray | None = None):
    if model.variant == "N3-H1_MAMBA2":
        # H1 deliberately has no learned position embedding.  The ordered
        # sequence itself is the only temporal input to the actual Mamba2.
        if mode in {"normal", "no_position"}:
            history_input = encoded
        elif mode in {"reverse_content_fixed_position", "reverse_content_and_position"}:
            history_input = encoded.flip(1)
        elif mode in {"shuffle_content_fixed_position", "shuffle_content_and_position"}:
            idx = torch.as_tensor(permutation, device=encoded.device)
            history_input = encoded[:, idx]
        else:
            raise ValueError(mode)
        return model.mamba(history_input, cycle_mask)

    position = model.position[:, :encoded.shape[1]]
    if mode == "normal":
        history_input = encoded + position
    elif mode == "reverse_content_fixed_position":
        history_input = encoded.flip(1) + position
    elif mode == "reverse_content_and_position":
        history_input = (encoded + position).flip(1)
    elif mode == "shuffle_content_fixed_position":
        idx = torch.as_tensor(permutation, device=encoded.device)
        history_input = encoded[:, idx] + position
    elif mode == "shuffle_content_and_position":
        idx = torch.as_tensor(permutation, device=encoded.device)
        history_input = (encoded + position)[:, idx]
    elif mode == "no_position":
        history_input = encoded
    else:
        raise ValueError(mode)
    if model.variant == "N3-H0_TRANSFORMER":
        padding = None if cycle_mask is None else ~cycle_mask.bool()
        history = history_input
        for block in model.history_blocks:
            history, _, _ = block(history, padding)
        return model.history_norm(history)
    return model.multiscale(history_input, cycle_mask)


def predict_from_history(model, history: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> torch.Tensor:
    if cycle_mask is None:
        pooled = history.mean(dim=1)
    else:
        weights = cycle_mask.to(history.dtype).unsqueeze(-1)
        pooled = (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    return model.direct_head(pooled)


def metric_rows(model, rows_out: list[dict], full: torch.Tensor, batch: dict[str, Any]):
    rows_out.extend(n1a.n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))


def full_trajectory(model, anchors: torch.Tensor) -> torch.Tensor:
    return interpolate_queries(anchors.float(), model.query_positions.float(), HORIZON)

