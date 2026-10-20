"""Input-only features and matched capacity readouts for the Kim source contract.

q_history is Ah; di is mV. No feature/scaler function accepts future capacity.
Models return capacity / 3.2, including the observed Q4 anchor exactly once.
The runner supplies only fitting-side cells to PrefixScaler.fit and records roles.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

Q_SCALE = 3.2
N_HISTORY = 5
N_DI = 10
N_PAST = 4
N_FUTURE = 20
N_CLASSES = 4
STATIC_DIM = 46
QUERY_DIM = 133
RIDGE_DIM = 1378


def _mask(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != shape or not np.isin(arr, (0, 1)).all():
        raise ValueError(f"INVALID_{name.upper()}_MASK")
    return arr.astype(bool, copy=True)


def _plan(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != shape or not np.isin(arr, np.arange(N_CLASSES)).all():
        raise ValueError(f"INVALID_{name.upper()}")
    return arr.astype(np.int64, copy=True)


@dataclass(frozen=True)
class PrefixInputs:
    q_history: np.ndarray
    q_mask: np.ndarray
    di: np.ndarray
    di_mask: np.ndarray
    past_plan: np.ndarray
    future_plan: np.ndarray

    def __post_init__(self) -> None:
        q = np.array(self.q_history, dtype=np.float64, copy=True)
        if q.ndim != 2 or q.shape[1] != N_HISTORY or q.shape[0] == 0:
            raise ValueError("INVALID_Q_HISTORY_SHAPE")
        n = q.shape[0]
        qm = _mask(self.q_mask, (n, N_HISTORY), "q")
        di = np.array(self.di, dtype=np.float64, copy=True)
        dm = _mask(self.di_mask, (n, N_DI), "di")
        if di.shape != (n, N_DI):
            raise ValueError("INVALID_DI_SHAPE")
        if not np.isfinite(q[qm]).all() or (q[qm] <= 0).any():
            raise ValueError("INVALID_OBSERVED_CAPACITY")
        if not qm[:, -1].all():
            raise ValueError("CURRENT_ANCHOR_REQUIRED")
        if not np.isfinite(di[dm]).all():
            raise ValueError("INVALID_OBSERVED_DI")
        pp = _plan(self.past_plan, (n, N_PAST), "past_plan")
        fp = _plan(self.future_plan, (n, N_FUTURE), "future_plan")
        # Missing numerical storage is not a signal after preprocessing.
        q[~qm] = 0.0
        di[~dm] = 0.0
        for name, arr in (("q_history", q), ("q_mask", qm), ("di", di),
                          ("di_mask", dm), ("past_plan", pp), ("future_plan", fp)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    @property
    def n_cells(self) -> int:
        return int(self.q_history.shape[0])

    def subset(self, indices: Sequence[int]) -> "PrefixInputs":
        idx = np.asarray(indices)
        if idx.ndim != 1 or idx.size == 0 or idx.dtype.kind not in "iu":
            raise ValueError("INVALID_CELL_SUBSET")
        if (idx < 0).any() or (idx >= self.n_cells).any() or len(np.unique(idx)) != len(idx):
            raise ValueError("INVALID_OR_DUPLICATE_CELL_SUBSET")
        return PrefixInputs(**{name: getattr(self, name)[idx] for name in
                               ("q_history", "q_mask", "di", "di_mask", "past_plan", "future_plan")})


def anchor_scaled(inputs: PrefixInputs) -> np.ndarray:
    """Observed Q4 / 3.2. This is not the standardized q feature."""
    return (inputs.q_history[:, -1] / Q_SCALE).astype(np.float32)


class PrefixScaler:
    """Columnwise masked population moments, one row per fitting-side cell.

    cell_ids are used only to reject duplicate fitting rows and hash membership;
    they never become deployment features. The runner enforces fold ownership.
    """

    @classmethod
    def fit(cls, inputs: PrefixInputs, *, cell_ids: Sequence[str]) -> "PrefixScaler":
        self = cls()
        keys = [str(x) for x in cell_ids]
        if len(keys) != inputs.n_cells or any(not x for x in keys) or len(set(keys)) != len(keys):
            raise ValueError("ONE_ROW_PER_UNIQUE_FITTING_CELL_REQUIRED")
        values = np.concatenate((inputs.q_history / Q_SCALE, inputs.di), axis=1)
        masks = np.concatenate((inputs.q_mask, inputs.di_mask), axis=1)
        counts = masks.sum(axis=0, dtype=np.int64)
        sums = np.where(masks, values, 0.0).sum(axis=0)
        means = np.divide(sums, counts, out=np.zeros(N_HISTORY + N_DI), where=counts > 0)
        deviations = np.where(masks, values - means, 0.0)
        variances = np.divide((deviations ** 2).sum(axis=0), counts,
                              out=np.zeros(N_HISTORY + N_DI), where=counts > 0)
        scales = np.sqrt(variances)
        scales[scales == 0] = 1.0
        if not np.isfinite(means).all() or not np.isfinite(scales).all():
            raise ValueError("NONFINITE_FITTING_MOMENTS")
        self.means_ = means
        self.scales_ = scales
        self.counts_ = counts
        self.n_fit_cells_ = inputs.n_cells
        self.fit_cell_ids_sha256_ = hashlib.sha256(
            json.dumps(sorted(keys), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "means_"):
            raise ValueError("SCALER_NOT_FITTED")

    def transform_static(self, inputs: PrefixInputs, information: str = "HDI") -> np.ndarray:
        self._check_fitted()
        if information not in ("H", "HDI"):
            raise ValueError("INFORMATION_MUST_BE_H_OR_HDI")
        q = (inputs.q_history / Q_SCALE - self.means_[:N_HISTORY]) / self.scales_[:N_HISTORY]
        di = (inputs.di - self.means_[N_HISTORY:]) / self.scales_[N_HISTORY:]
        q = np.where(inputs.q_mask, q, 0.0)
        di = np.where(inputs.di_mask, di, 0.0)
        if information == "H":
            di = np.zeros_like(di)
        pp = np.eye(N_CLASSES, dtype=np.float64)[inputs.past_plan].reshape(inputs.n_cells, -1)
        static = np.concatenate((q, inputs.q_mask, di, inputs.di_mask, pp), axis=1)
        if static.shape[1] != STATIC_DIM or not np.isfinite(static).all():
            raise ValueError("INVALID_STANDARDIZED_STATIC")
        return static.astype(np.float32)

    def to_state(self) -> dict[str, Any]:
        self._check_fitted()
        return {"schema": "KIM_PREFIX_SCALER_V1", "q_scale": Q_SCALE,
                "means": self.means_.tolist(), "scales": self.scales_.tolist(),
                "counts": self.counts_.tolist(), "n_fit_cells": self.n_fit_cells_,
                "fit_cell_ids_sha256": self.fit_cell_ids_sha256_}

    def to_dict(self) -> dict[str, Any]:
        return self.to_state()

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "PrefixScaler":
        return cls.from_state(state)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "PrefixScaler":
        if state.get("schema") != "KIM_PREFIX_SCALER_V1" or state.get("q_scale") != Q_SCALE:
            raise ValueError("INVALID_SCALER_IDENTITY")
        result = cls()
        result.means_ = np.asarray(state["means"], dtype=np.float64)
        result.scales_ = np.asarray(state["scales"], dtype=np.float64)
        raw_counts = np.asarray(state["counts"])
        result.n_fit_cells_ = int(state["n_fit_cells"])
        if any(x.shape != (N_HISTORY + N_DI,) for x in
               (result.means_, result.scales_, raw_counts)):
            raise ValueError("INVALID_SCALER_SHAPE")
        if (not np.isfinite(result.means_).all() or not np.isfinite(result.scales_).all()
                or (result.scales_ <= 0).any() or result.n_fit_cells_ < 1
                or not np.isfinite(raw_counts).all() or (raw_counts < 0).any()
                or (raw_counts > result.n_fit_cells_).any()
                or not np.equal(raw_counts, np.floor(raw_counts)).all()):
            raise ValueError("INVALID_SCALER_VALUES")
        result.counts_ = raw_counts.astype(np.int64)
        result.fit_cell_ids_sha256_ = str(state["fit_cell_ids_sha256"])
        if len(result.fit_cell_ids_sha256_) != 64 or any(
                x not in "0123456789abcdef" for x in result.fit_cell_ids_sha256_):
            raise ValueError("INVALID_SCALER_MEMBERSHIP_HASH")
        return result


def _numpy_feature_inputs(static: Any, future_plan: Any) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(static, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != STATIC_DIM or not np.isfinite(x).all():
        raise ValueError("INVALID_STATIC_FEATURES")
    return x, _plan(future_plan, (x.shape[0], N_FUTURE), "future_plan")


def query_basis_numpy() -> np.ndarray:
    h = np.arange(1, N_FUTURE + 1, dtype=np.float64) / N_FUTURE
    return np.stack((h, np.sqrt(h), h ** 2), axis=-1).astype(np.float32)


def build_query_features(static: np.ndarray, future_plan: np.ndarray) -> np.ndarray:
    """N x query20 x 133; a query sees no future instruction after itself."""
    x, plan = _numpy_feature_inputs(static, future_plan)
    onehot = np.eye(N_CLASSES, dtype=np.float32)[plan]
    support = np.tril(np.ones((N_FUTURE, N_FUTURE), dtype=np.float32))
    ordered = (onehot[:, None] * support[None, :, :, None]).reshape(x.shape[0], N_FUTURE, -1)
    counts = np.cumsum(onehot, axis=1) / N_FUTURE
    h = np.broadcast_to(query_basis_numpy(), (x.shape[0], N_FUTURE, 3))
    return np.concatenate((np.broadcast_to(x[:, None], (x.shape[0], N_FUTURE, STATIC_DIM)),
                           ordered, counts, h), axis=-1).astype(np.float32)


def build_ridge_features(static: np.ndarray, future_plan: np.ndarray) -> np.ndarray:
    """133 legal base features plus 15 numerical x (h3 + ordered80)."""
    x, _ = _numpy_feature_inputs(static, future_plan)
    base = build_query_features(x, future_plan)
    numeric = np.concatenate((x[:, :5], x[:, 10:20]), axis=-1)
    basis = np.concatenate((base[:, :, -3:], base[:, :, STATIC_DIM:STATIC_DIM + 80]), axis=-1)
    interactions = (numeric[:, None, :, None] * basis[:, :, None, :]).reshape(
        x.shape[0], N_FUTURE, -1)
    return np.concatenate((base, interactions), axis=-1).astype(np.float32)


def _torch_feature_inputs(static: torch.Tensor, future_plan: torch.Tensor) -> torch.Tensor:
    if (static.ndim != 2 or static.shape[1] != STATIC_DIM or not torch.isfinite(static).all()
            or future_plan.shape != (static.shape[0], N_FUTURE)):
        raise ValueError("INVALID_MODEL_FEATURE_SHAPE_OR_VALUE")
    if future_plan.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("PLAN_REQUIRES_INTEGER_CATEGORIES")
    if ((future_plan < 0) | (future_plan >= N_CLASSES)).any():
        raise ValueError("INVALID_MODEL_PLAN_CATEGORY")
    return future_plan.to(device=static.device, dtype=torch.long)


def _torch_query_parts(static: torch.Tensor, plan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    onehot = F.one_hot(plan, N_CLASSES).to(dtype=static.dtype)
    h = torch.arange(1, N_FUTURE + 1, device=static.device, dtype=static.dtype) / N_FUTURE
    hb = torch.stack((h, h.sqrt(), h.square()), dim=-1).expand(static.shape[0], -1, -1)
    counts = onehot.cumsum(dim=1) / N_FUTURE
    support = torch.ones((N_FUTURE, N_FUTURE), device=static.device, dtype=static.dtype).tril()
    ordered = (onehot[:, None] * support[None, :, :, None]).reshape(static.shape[0], N_FUTURE, -1)
    return ordered, counts, hb


def _add_anchor_once(residual: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    if anchor.ndim != 1 or anchor.shape[0] != residual.shape[0]:
        raise ValueError("ANCHOR_REQUIRES_ONE_VALUE_PER_CELL")
    if not torch.isfinite(anchor).all() or (anchor <= 0).any():
        raise ValueError("INVALID_MODEL_ANCHOR")
    return residual + anchor[:, None]


class QueryMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(QUERY_DIM, 173), nn.ReLU(),
                                    nn.Linear(173, 173), nn.ReLU())
        self.head = nn.Linear(173, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def residuals(self, static: torch.Tensor, future_plan: torch.Tensor) -> torch.Tensor:
        plan = _torch_feature_inputs(static, future_plan)
        ordered, counts, h = _torch_query_parts(static, plan)
        x = torch.cat((static[:, None].expand(-1, N_FUTURE, -1), ordered, counts, h), dim=-1)
        return self.head(self.hidden(x)).squeeze(-1)

    def forward(self, static: torch.Tensor, future_plan: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return _add_anchor_once(self.residuals(static, future_plan), anchor)


class CausalGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.initial = nn.Sequential(nn.Linear(STATIC_DIM, 64), nn.ReLU(), nn.Linear(64, 128))
        self.embedding = nn.Embedding(N_CLASSES, 16)
        self.gru = nn.GRU(23, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def residuals(self, static: torch.Tensor, future_plan: torch.Tensor) -> torch.Tensor:
        plan = _torch_feature_inputs(static, future_plan)
        _, counts, h = _torch_query_parts(static, plan)
        token = torch.cat((self.embedding(plan), h, counts), dim=-1)
        # Batch-major 128 = [layer0 64, layer1 64], not reshape(2, batch, 64).
        initial = self.initial(static).reshape(static.shape[0], 2, 64).transpose(0, 1).contiguous()
        hidden, _ = self.gru(token, initial)
        return self.head(hidden).squeeze(-1)

    def forward(self, static: torch.Tensor, future_plan: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return _add_anchor_once(self.residuals(static, future_plan), anchor)


def build_model(family: str, seed: int) -> nn.Module:
    """Same family/seed => complete identical state, independent of caller RNG."""
    names = {"MLP": QueryMLP, "GRU": CausalGRU}
    if family not in names:
        raise ValueError("MODEL_FAMILY_MUST_BE_MLP_OR_GRU")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return names[family]()


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def state_dict_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)],
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def predict_capacity_ah(model: nn.Module, static: np.ndarray, future_plan: np.ndarray,
                        anchors: np.ndarray) -> np.ndarray:
    """Forward already includes anchor; only multiply by 3.2 here."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pred = model(torch.tensor(static, dtype=torch.float32, device=device),
                         torch.tensor(future_plan, dtype=torch.long, device=device),
                         torch.tensor(anchors, dtype=torch.float32, device=device))
        return pred.cpu().numpy() * Q_SCALE
    finally:
        model.train(was_training)
