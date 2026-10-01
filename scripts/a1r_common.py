"""A1R data and metric helpers built on the locked A0 loader."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from a1_common import ANCHORS, FOLDS, HMAX, K, SEED, BatteryRecord, TensorBatteryDataset, batch_inputs, fit_stats, load_records, physical_mape, seed_everything, strict_json, tensors

N_FUTURE = HMAX - K


def fit_rate_scales(train_records: list[BatteryRecord], stats: dict[str, float]) -> dict[str, Any]:
    qd, cd = [], []
    for r in train_records:
        q = r.q.astype(np.float64)
        qvalid = np.isfinite(q[:-1]) & np.isfinite(q[1:])
        qd.extend(np.abs(np.diff(q)[qvalid]))
        cvalid = r.chi_valid.copy()
        cstd = np.full_like(r.chi, np.nan, dtype=np.float64)
        cstd[cvalid] = (r.chi[cvalid] - stats["chi_mean"]) / stats["chi_std"]
        idx = np.flatnonzero(cvalid[:-1] & cvalid[1:])
        cd.extend(np.abs(cstd[idx + 1] - cstd[idx]))
    q_p95 = float(np.percentile(np.asarray(qd), 95))
    chi_p95 = float(np.percentile(np.asarray(cd), 95))
    return {"q_rate_p95": q_p95, "chi_rate_p95": chi_p95, "q_rate_scale": max(q_p95, 1e-5), "chi_rate_scale": max(chi_p95, 1e-4), "fit_scope": "source-train-only"}


def future_batch(batch: dict[str, torch.Tensor], device: torch.device):
    obs, context = batch_inputs(batch, device)
    target = batch["trajectory"][:, K:HMAX].to(device)
    mask = batch["trajectory_mask"][:, K:HMAX].to(device).bool()
    return obs, context, target, mask


def battery_equal_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    vals = []
    for i in range(pred.shape[0]):
        m = mask[i]
        vals.append(((pred[i][m] - target[i][m]).float() ** 2).mean() if m.any() else pred.new_zeros(()))
    return torch.stack(vals).mean()


def last_valid_chi(obs: torch.Tensor, chi_mask: torch.Tensor) -> torch.Tensor:
    if not chi_mask.bool().any(dim=1).all():
        raise ValueError("A1R requires at least one valid prefix chi per battery")
    positions = torch.arange(obs.shape[1], device=obs.device).expand(obs.shape[0], -1)
    idx = positions.masked_fill(~chi_mask.bool(), -1).max(dim=1).values
    return obs[torch.arange(obs.shape[0], device=obs.device), idx, 1]


def physical_mape_future(pred_q: np.ndarray, rec: BatteryRecord) -> float:
    return physical_mape(np.concatenate([np.full(K, np.nan), pred_q]), rec.trajectory, np.concatenate([np.zeros(K, dtype=bool), rec.trajectory_mask[K:HMAX]]))
