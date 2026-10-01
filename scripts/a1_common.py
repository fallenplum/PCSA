"""Shared A1 data preparation and metrics; only source train/validation rows are loaded."""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

FOLDS = ["HUST", "ISU_ILCC", "RWTH", "MATR"]
CONFIRM_FOLDS = ["CALCE", "MICH", "SNL", "Stanford_2", "Tongji", "UL_PUR"]
K = 100
HMAX = 5000
ANCHORS = 128
SEED = 2024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def strict_json(path: Path, obj: Any) -> None:
    def clean(x: Any) -> Any:
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, np.ndarray):
            return [clean(v) for v in x.tolist()]
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


@dataclass
class BatteryRecord:
    fold: str
    split: str
    dataset: str
    battery_id: str
    q: np.ndarray
    chi: np.ndarray
    chi_valid: np.ndarray
    ee: np.ndarray
    ee_valid: np.ndarray
    trajectory: np.ndarray
    trajectory_mask: np.ndarray


def _record_from_npz(fold: str, path: Path, allowed_splits: tuple[str, ...] = ("train", "val")) -> list[BatteryRecord]:
    z = np.load(path, allow_pickle=False)
    split = z["split"].astype(str)
    records: list[BatteryRecord] = []
    curves = z["cycle_curve_data"].astype(np.float32)
    cycle_mask = z["cycle_attn_mask"].astype(bool)
    q_all = z["soh_input"].astype(np.float32)
    ee_all = z["cycle_features"][..., 1].astype(np.float32)
    for i in np.flatnonzero(np.isin(split, allowed_splits)):
        if str(z["chemistry"][i]) != "Li-ion":
            raise RuntimeError(f"{fold}/{i}: non-Li-ion row")
        valid_cycles = np.flatnonzero(cycle_mask[i] & np.all(np.isfinite(curves[i]), axis=(1, 2)))
        if len(valid_cycles) < 5:
            raise RuntimeError(f"{fold}/{i}: fewer than five valid cycles for X1 reference")
        ref = np.median(curves[i, valid_cycles[:5], 0, :].astype(np.float64), axis=0)
        chi = np.full(K, np.nan, dtype=np.float32)
        for t in valid_cycles:
            if t >= K:
                continue
            chi[t] = np.float32(np.mean(np.abs(curves[i, t, 0, :].astype(np.float64) - ref)))
        # A0's median_first5 policy masks the five cycles used to form the reference.
        chi_valid = cycle_mask[i, :K] & np.isfinite(chi)
        chi_valid[:5] = False
        ee = ee_all[i, :K].copy()
        ee_valid = cycle_mask[i, :K] & np.isfinite(ee) & (ee != 0)
        records.append(BatteryRecord(
            fold=fold,
            split=str(split[i]),
            dataset=str(z["canonical_dataset_id"][i]),
            battery_id=str(z["battery_id"][i]),
            q=q_all[i, :K].copy(),
            chi=chi,
            chi_valid=chi_valid,
            ee=ee,
            ee_valid=ee_valid,
            trajectory=z["soh_trajectory"][i].astype(np.float32).copy(),
            trajectory_mask=z["trajectory_mask"][i].astype(bool).copy(),
        ))
    return records


def load_records(source_root: Path, fold: str, confirm: bool = False) -> list[BatteryRecord]:
    path = source_root / "cache" / "fold_corpora" / f"{fold}.npz"
    if not path.exists():
        path = source_root / "data" / "paper_canonical_data_v1" / f"{fold}.npz"
    return _record_from_npz(fold, path)


def fit_stats(train_records: list[BatteryRecord]) -> dict[str, float]:
    chi = np.concatenate([r.chi[r.chi_valid] for r in train_records if r.chi_valid.any()])
    ee = np.concatenate([r.ee[r.ee_valid] for r in train_records if r.ee_valid.any()])
    stats = {
        "chi_mean": float(np.mean(chi)), "chi_std": float(np.std(chi)),
        "ee_mean": float(np.mean(ee)), "ee_std": float(np.std(ee)),
        "fit_scope": "source-train-only",
    }
    if stats["chi_std"] < 1e-8 or stats["ee_std"] < 1e-8:
        raise RuntimeError(f"normalization std < 1e-8: {stats}")
    return stats


def tensors(records: list[BatteryRecord], stats: dict[str, float]) -> dict[str, torch.Tensor]:
    q, chi, chi_m, ee, ee_m, traj, traj_m = [], [], [], [], [], [], []
    for r in records:
        q.append(r.q.astype(np.float32))
        chi_arr = np.zeros(K, np.float32)
        chi_arr[r.chi_valid] = (r.chi[r.chi_valid] - stats["chi_mean"]) / stats["chi_std"]
        chi.append(chi_arr)
        chi_m.append(r.chi_valid.astype(np.float32))
        ee_arr = np.zeros(K, np.float32)
        ee_arr[r.ee_valid] = (r.ee[r.ee_valid] - stats["ee_mean"]) / stats["ee_std"]
        ee.append(ee_arr)
        ee_m.append(r.ee_valid.astype(np.float32))
        traj.append(r.trajectory.astype(np.float32))
        traj_m.append(r.trajectory_mask.astype(np.float32))
    p = np.linspace(0.0, 1.0, K, dtype=np.float32)
    return {
        "q": torch.from_numpy(np.stack(q)), "chi": torch.from_numpy(np.stack(chi)),
        "chi_mask": torch.from_numpy(np.stack(chi_m)), "ee": torch.from_numpy(np.stack(ee)),
        "ee_mask": torch.from_numpy(np.stack(ee_m)), "trajectory": torch.from_numpy(np.stack(traj)),
        "trajectory_mask": torch.from_numpy(np.stack(traj_m)), "position": torch.from_numpy(np.broadcast_to(p, (len(records), K)).copy()),
    }


class TensorBatteryDataset(Dataset):
    def __init__(self, data: dict[str, torch.Tensor], indices: np.ndarray):
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        i = int(self.indices[idx])
        return {k: v[i] for k, v in self.data.items()}


def batch_inputs(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    q = batch["q"].to(device)
    chi = batch["chi"].to(device)
    p = batch["position"].to(device)
    obs = torch.stack([q, chi, p], dim=-1)
    ee = batch["ee"].to(device)
    ee_m = batch["ee_mask"].to(device)
    context = torch.stack([ee, ee_m, p], dim=-1)
    return obs, context


def physical_mape(pred_q: np.ndarray, target_q: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool)
    if not valid.any():
        return float("nan")
    pred = 0.8 + 0.2 * np.asarray(pred_q, dtype=np.float64)
    target = 0.8 + 0.2 * np.asarray(target_q, dtype=np.float64)
    return float(np.mean(np.abs((pred[valid] - target[valid]) / np.maximum(np.abs(target[valid]), 1e-6))) * 100.0)


def interpolate_target_anchors(target: np.ndarray, anchors: int = ANCHORS) -> np.ndarray:
    positions = np.linspace(0.0, len(target) - 1, anchors)
    return np.interp(positions, np.arange(len(target)), target).astype(np.float32)
