"""Source-only direct baselines on already processed arrays; no dataset/scaler IO.

Targets and predictions are residuals (Q_mAh - observed_anchor_mAh) / 35.
This module never adds the anchor or fits an input/target scaler. Each fit call is
one registered model fit. Candidate selection across inner folds is the caller's
responsibility; only MLP epoch selection uses the supplied source validation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
import torch
from torch import nn


NOMINAL_MAH = 35.0
RIDGE_ALPHAS = (0.1, 10.0, 1000.0)
ET_MIN_LEAVES = (1, 3)
MLP_SEEDS = (42, 3407)


@dataclass(frozen=True)
class FitSpec:
    family: str
    seed: int = 2024
    alpha: float | None = None
    min_leaf: int | None = None
    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"

    def validate(self) -> None:
        if self.family not in ("RIDGE", "ET", "MLP"):
            raise ValueError("unknown registered family")
        if self.family == "RIDGE" and (self.alpha not in RIDGE_ALPHAS or self.min_leaf is not None):
            raise ValueError("Ridge requires one of the three registered alphas")
        if self.family == "ET" and (self.min_leaf not in ET_MIN_LEAVES or self.alpha is not None or self.seed != 2024):
            raise ValueError("ET requires registered leaf size and seed 2024")
        if self.family == "MLP" and (self.seed not in MLP_SEEDS or self.alpha is not None or self.min_leaf is not None):
            raise ValueError("MLP requires registered seed and no sklearn candidate")
        if not 1 <= self.max_epochs <= 100 or not 1 <= self.patience <= 10 or self.batch_size < 1:
            raise ValueError("invalid epoch, patience, or batch bound")
        if self.learning_rate != 1e-3 or self.weight_decay != 1e-4:
            raise ValueError("optimizer settings differ from the registered core")
        if self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("only explicit CPU or CUDA devices are supported")


@dataclass(frozen=True)
class ValidationData:
    X: np.ndarray
    y: np.ndarray
    cell_indices: np.ndarray


@dataclass
class FittedModel:
    model: Any
    metadata: dict


def _cells(cell_indices: np.ndarray, n: int) -> np.ndarray:
    cells = np.asarray(cell_indices)
    if cells.ndim != 1 or len(cells) != n or cells.dtype.kind not in "iu" or np.any(cells < 0):
        raise ValueError("cell_indices must be one-dimensional nonnegative integers")
    return cells.astype(np.int64, copy=False)


def _xy(X: np.ndarray, y: np.ndarray, cell_indices: np.ndarray) -> tuple:
    x = np.asarray(X, dtype=np.float32)
    target = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1 or target.shape != (x.shape[0],):
        raise ValueError("expected nonempty X[N,D] and y[N]")
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("processed inputs and supervised targets must be finite")
    return x, target, _cells(cell_indices, len(target))


def cell_row_weights(cell_indices: np.ndarray) -> np.ndarray:
    """Mean-one weights: mean(w * error**2) equals macro-cell MSE.

    Sklearn receives these same mean-one weights. Ridge consequently minimizes
    N * macro-cell MSE + alpha * ||coef||^2, its native weighted-sum convention.
    These supervision denominators are never exposed as predictor features.
    """
    cells = _cells(cell_indices, len(cell_indices))
    if len(cells) == 0:
        raise ValueError("no supervised rows")
    unique, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    return len(cells) / (len(unique) * counts[inverse].astype(np.float64))


def macro_cell_mae(y: np.ndarray, pred: np.ndarray, cell_indices: np.ndarray) -> float:
    """MAE in actual mAh; anchors cancel between predicted/true residuals."""
    truth, estimate = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if truth.ndim != 1 or estimate.shape != truth.shape or not len(truth):
        raise ValueError("risk requires aligned nonempty one-dimensional arrays")
    if not np.isfinite(truth).all() or not np.isfinite(estimate).all():
        raise ValueError("nonfinite risk input")
    cells = _cells(cell_indices, len(truth))
    errors = np.abs(estimate - truth) * NOMINAL_MAH
    return float(np.mean([errors[cells == c].mean() for c in np.unique(cells)]))


def weighted_batch_mse(error: torch.Tensor, global_row_weights: torch.Tensor) -> torch.Tensor:
    """Use the batch mean of globally scaled weights, never their batch sum."""
    if error.ndim != 1 or error.shape != global_row_weights.shape or not error.numel():
        raise ValueError("aligned nonempty one-dimensional batch required")
    return (global_row_weights * error.square()).mean()


def ceil_median_epoch(inner_best_epochs: list[int] | tuple[int, int]) -> int:
    if len(inner_best_epochs) != 2 or any(type(e) is not int or not 1 <= e <= 100 for e in inner_best_epochs):
        raise ValueError("exactly two valid source-inner epoch counts required")
    return (sum(inner_best_epochs) + 1) // 2


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.GELU(),
                                 nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X).squeeze(-1)


def make_mlp(input_dim: int, seed: int) -> ResidualMLP:
    if input_dim < 1 or seed not in MLP_SEEDS:
        raise ValueError("invalid MLP width or seed")
    # Local construction leaves the caller's global CPU RNG unchanged.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ResidualMLP(input_dim)


def state_dict_sha256(model_or_state: nn.Module | dict) -> str:
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode() + b"\0" + value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def _predict(model: Any, family: str, X: np.ndarray) -> np.ndarray:
    if family != "MLP":
        return np.asarray(model.predict(np.asarray(X, dtype=np.float64)), dtype=np.float64)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        # Explicit copy also accepts immutable source arrays without aliasing warnings.
        tensor = torch.tensor(np.array(X, dtype=np.float32, copy=True), device=device)
        return model(tensor).cpu().numpy().astype(np.float64)


def fit_model(spec: FitSpec, X: np.ndarray, y: np.ndarray, cell_indices: np.ndarray,
              validation: ValidationData | None = None, fixed_epochs: int | None = None) -> FittedModel:
    """One model fit, with caller-controlled source roles and no hidden refits.

    MLP inner fits supply validation and no fixed_epochs; final refits supply
    fixed_epochs and no validation. Train/validation cells must be disjoint.
    CPU/FP32 is the default; explicit CUDA has no CPU fallback.
    """
    spec.validate()
    x, target, cells = _xy(X, y, cell_indices)
    valid = None
    if validation is not None:
        valid = _xy(validation.X, validation.y, validation.cell_indices)
        if valid[0].shape[1] != x.shape[1] or np.intersect1d(cells, valid[2]).size:
            raise ValueError("validation width mismatch or training/validation cell overlap")
    if spec.family == "MLP":
        if (valid is None) == (fixed_epochs is None):
            raise ValueError("MLP requires validation XOR fixed_epochs")
        if fixed_epochs is not None and (type(fixed_epochs) is not int or not 1 <= fixed_epochs <= spec.max_epochs):
            raise ValueError("invalid final refit epoch count")
    elif fixed_epochs is not None:
        raise ValueError("sklearn fits do not accept epoch budgets")

    weights = cell_row_weights(cells)
    meta = {"schema": "EIS_DIRECT_FITTED_MODEL_V1", "spec": asdict(spec), "input_dim": x.shape[1],
            "target": "(Q_mAh-observed_anchor_mAh)/35", "nominal_mAh": NOMINAL_MAH,
            "input_scaler_fits": 0, "anchor_additions_in_core": 0, "logical_model_fits": 1,
            "training_rows": len(x), "training_cells": len(np.unique(cells)),
            "validation_rows": 0 if valid is None else len(valid[0]),
            "validation_cells": 0 if valid is None else len(np.unique(valid[2])),
            "row_weight_sum": float(weights.sum()), "row_weight_min": float(weights.min()),
            "row_weight_max": float(weights.max()), "history": [], "selected_epoch": 0,
            "epochs_run": 0, "optimizer_updates": 0, "validation_mae_mAh": None}
    if spec.family != "MLP":
        model = (Ridge(alpha=spec.alpha, fit_intercept=True, solver="cholesky") if spec.family == "RIDGE" else
                 ExtraTreesRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=spec.min_leaf,
                                     n_jobs=1, random_state=2024))
        model.fit(np.asarray(x, dtype=np.float64), target, sample_weight=weights)
        if valid is not None:
            meta["validation_mae_mAh"] = macro_cell_mae(valid[1], _predict(model, spec.family, valid[0]), valid[2])
        meta["selected_by"] = "caller_registered_candidate_no_internal_refit"
        return FittedModel(model, meta)

    device = torch.device(spec.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("registered CUDA device unavailable; no fallback")
    model = make_mlp(x.shape[1], spec.seed).to(device)
    meta["initial_state_sha256"] = state_dict_sha256(model)
    tx = torch.tensor(np.array(x, copy=True), dtype=torch.float32, device=device)
    ty = torch.tensor(target.copy(), dtype=torch.float32, device=device)
    tw = torch.tensor(weights.copy(), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    best_score, best_state, waiting = math.inf, None, 0
    epochs = spec.max_epochs if fixed_epochs is None else fixed_epochs
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        weighted_online_sum = 0.0
        for start in range(0, len(x), spec.batch_size):
            ids = order[start:start + spec.batch_size].to(device)
            error = model(tx[ids]) - ty[ids]
            loss = weighted_batch_mse(error, tw[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss; no retry")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            meta["optimizer_updates"] += 1
            weighted_online_sum += float((tw[ids] * error.detach().square()).sum().cpu())
        score = None if valid is None else macro_cell_mae(valid[1], _predict(model, "MLP", valid[0]), valid[2])
        meta["history"].append({"epoch": epoch, "training_online_weighted_mse_encoded": weighted_online_sum / len(x),
                                "training_rows_denominator": len(x), "validation_macro_mae_mAh": score,
                                "optimizer_updates_cumulative": meta["optimizer_updates"],
                                "shuffle_order_sha256": hashlib.sha256(order.numpy().tobytes()).hexdigest()})
        meta["epochs_run"] = epoch
        if valid is None or score < best_score:
            best_score = score if score is not None else math.inf
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            meta["selected_epoch"] = epoch
            meta["validation_mae_mAh"] = score
            waiting = 0
        else:
            waiting += 1
        if valid is not None and waiting >= spec.patience:
            break
    model.load_state_dict(best_state, strict=True)
    model.eval()
    meta["selected_state_sha256"] = state_dict_sha256(model)
    meta["selected_by"] = "earliest_best_source_validation_macro_mae" if valid is not None else "fixed_epochs_no_validation"
    meta["parameter_count"] = sum(p.numel() for p in model.parameters())
    return FittedModel(model, meta)


def predict_model(fitted: FittedModel, X: np.ndarray) -> np.ndarray:
    x = np.asarray(X, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != fitted.metadata["input_dim"] or not np.isfinite(x).all():
        raise ValueError("prediction feature shape or finiteness mismatch")
    result = np.empty(0, dtype=np.float64) if not len(x) else _predict(fitted.model, fitted.metadata["spec"]["family"], x)
    if result.shape != (len(x),) or not np.isfinite(result).all():
        raise FloatingPointError("invalid predicted residuals")
    return result


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model(fitted: FittedModel, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    meta = deepcopy(fitted.metadata)
    family = meta["spec"]["family"]
    if family == "MLP":
        model_file = "MODEL.pt"
        state = {key: value.detach().cpu().clone() for key, value in fitted.model.state_dict().items()}
        if state_dict_sha256(state) != meta["selected_state_sha256"]:
            raise ValueError("selected model state changed before save")
        torch.save({"state_dict": state, "metadata": meta}, directory / model_file)
    else:
        model_file = "MODEL.joblib"
        joblib.dump({"estimator": fitted.model, "metadata": meta}, directory / model_file)
    (directory / "MODEL_METADATA.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    manifest = {"schema": "EIS_DIRECT_MODEL_ARTIFACTS_V1", "model_file": model_file,
                "model_sha256": _sha(directory / model_file),
                "metadata_sha256": _sha(directory / "MODEL_METADATA.json")}
    (directory / "MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def load_model(directory: Path, device: str = "cpu") -> FittedModel:
    """Restore a trusted private artifact after its enclosing run receipt is checked."""
    manifest = json.loads((directory / "MODEL_MANIFEST.json").read_bytes())
    name = manifest["model_file"]
    if name not in ("MODEL.pt", "MODEL.joblib") or _sha(directory / name) != manifest["model_sha256"]:
        raise ValueError("model artifact identity mismatch")
    if _sha(directory / "MODEL_METADATA.json") != manifest["metadata_sha256"]:
        raise ValueError("model metadata identity mismatch")
    meta = json.loads((directory / "MODEL_METADATA.json").read_bytes())
    FitSpec(**meta["spec"]).validate()
    if name == "MODEL.pt":
        payload = torch.load(directory / name, map_location="cpu", weights_only=True)
        if payload["metadata"] != meta or meta["spec"]["family"] != "MLP":
            raise ValueError("checkpoint metadata mismatch")
        model = make_mlp(meta["input_dim"], meta["spec"]["seed"])
        model.load_state_dict(payload["state_dict"], strict=True)
        if state_dict_sha256(model) != meta["selected_state_sha256"]:
            raise ValueError("checkpoint state mismatch")
        model.to(torch.device(device)).eval()
    else:
        payload = joblib.load(directory / name)
        if payload["metadata"] != meta or meta["spec"]["family"] == "MLP":
            raise ValueError("estimator metadata mismatch")
        model = payload["estimator"]
    return FittedModel(model, meta)
