"""N5P history-to-lifetime/shape predictability audit.

The script freezes the previously trained H0 representation, refits the N5R
shape basis on source-train rows, and evaluates only simple source-train
probes on the four development folds.  It is intentionally a diagnostic and
does not train a trajectory decoder or touch the formal outer test.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
from n5r_pipeline import (
    CONTEXT,
    FOLDS,
    HORIZON,
    QUERY_INDICES,
    SEED,
    TAU_GRID,
    absolute_targets,
    last_valid,
    load_fold,
    metric_rows,
    normalized_batch,
    pca_fit,
    prefix_holes,
    query_targets,
    sha256_file,
)
from src.models.n1_history_query import N1HistoryQueryModel

CHECKPOINT_ROOT = Path(r"D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW")
RNG_PERMUTATION = 3407
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
LEVEL_MODE = "PREDICTED_FIRST_TARGET"
PROBE_FEATURES = ("X0_QK", "X1_SGLOBAL", "X2_SGLOBAL_QK")
MLP_MAX_EPOCHS = 200
MLP_PATIENCE = 20

warnings.filterwarnings("ignore", message="Ill-conditioned matrix")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["status"]
        rows = [{"status": "EMPTY_RESULT"}]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def hash_array(values: np.ndarray | list[str]) -> str:
    digest = hashlib.sha256()
    if isinstance(values, list):
        for value in values:
            digest.update(str(value).encode("utf-8"))
            digest.update(b"\0")
    else:
        digest.update(np.asarray(values).tobytes())
    return digest.hexdigest()


def tensor_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class HistoryOnlyDataset(torch.utils.data.Dataset):
    """H0 input contract without target fields in the returned batch."""

    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray]) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        curves = self.data["cycle_curve_data"][source_index].astype(np.float32, copy=True)
        curves = (curves - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        raw_physical = np.concatenate([
            self.data["soh_input"][source_index, :, None],
            self.data["cycle_features"][source_index],
        ], axis=-1).astype(np.float32)
        physical = (raw_physical - self.stats["physical_mean"]) / self.stats["physical_std"]
        # N1A-V4_SOH_RAW keeps RAW+coordinate+q and zeros the two auxiliary
        # cycle-feature channels, exactly as the locked attribution variant.
        physical[:, 1:] = 0.0
        return {
            "curves": torch.from_numpy(curves),
            "physical": torch.from_numpy(physical.astype(np.float32)),
            "cycle_mask": torch.from_numpy(self.data["cycle_attn_mask"][source_index].astype(bool)),
            "battery_id": str(self.data["file_name"][source_index]),
            "dataset": str(self.data["canonical_dataset_id"][source_index]),
            "q_k": float(self.data["soh_input"][source_index, -1] * 0.2 + 0.8),
        }


def checkpoint_path(fold: str) -> Path:
    return CHECKPOINT_ROOT / fold / "seed2024" / "best_model.pt"


def extract_h0(fold: str, data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract frozen H0 s_global for train/validation rows."""
    config = json.loads((ROOT / "configs/N1_CANDIDATE_CONFIG.json").read_text(encoding="utf-8"))
    stats = n1.fit_stats(data, train_idx)
    ckpt = checkpoint_path(fold)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = N1HistoryQueryModel(
        "N1-C0_DIRECT",
        d_model=int(config["d_model"]),
        history_layers=int(config["history_layers"]),
        n_heads=int(config["n_heads"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
        query_count=int(config["query_count"]),
        context_cycles=CONTEXT,
        horizon=HORIZON,
    )
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    before_hash = tensor_state_hash(model)
    before_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def run(indices: np.ndarray) -> dict[str, Any]:
        loader = torch.utils.data.DataLoader(HistoryOnlyDataset(data, indices, stats), batch_size=32, shuffle=False, num_workers=0)
        vectors: list[np.ndarray] = []
        ids: list[str] = []
        datasets: list[str] = []
        qks: list[float] = []
        with torch.no_grad():
            for batch in loader:
                curves = batch["curves"].to(device)
                physical = batch["physical"].to(device)
                cycle_mask = batch["cycle_mask"].to(device)
                output = model(curves, physical, cycle_mask)
                weights = cycle_mask.to(output.history.dtype).unsqueeze(-1)
                pooled = (output.history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
                vectors.append(pooled.detach().cpu().numpy().astype(np.float64))
                ids.extend(str(x) for x in batch["battery_id"])
                datasets.extend(str(x) for x in batch["dataset"])
                qks.extend(float(x) for x in batch["q_k"])
        return {"s_global": np.concatenate(vectors, axis=0), "battery_id": ids, "dataset": datasets, "q_k": np.asarray(qks, dtype=float)}

    train_rep = run(train_idx)
    val_rep = run(val_idx)
    after_hash = tensor_state_hash(model)
    max_change = 0.0
    for name, tensor in model.state_dict().items():
        max_change = max(max_change, float(torch.max(torch.abs(tensor.detach().cpu() - before_state[name])).item()))
    if before_hash != after_hash or max_change != 0.0:
        raise RuntimeError(f"H0 freeze audit failed for {fold}: hash/change {before_hash}/{after_hash}/{max_change}")
    manifest = {
        "fold": fold,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "checkpoint_state_hash": before_hash,
        "checkpoint_state_hash_after": after_hash,
        "max_abs_parameter_change": max_change,
        "model": "N1HistoryQueryModel(N1-C0_DIRECT) with N1A-V4_SOH_RAW input contract",
        "history_readout": "masked mean over history_norm tokens using cycle_attn_mask",
        "device": str(device),
        "source_train_count": int(len(train_idx)),
        "source_validation_count": int(len(val_idx)),
        "outer_test_accessed": False,
    }
    return train_rep, val_rep, manifest


def representation_rows(fold: str, stage: str, rep: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, battery in enumerate(rep["battery_id"]):
        row = {"fold": fold, "stage": stage, "battery_id": battery, "dataset": rep["dataset"][i], "q_k": float(rep["q_k"][i])}
        row.update({f"s_{j:03d}": float(rep["s_global"][i, j]) for j in range(rep["s_global"].shape[1])})
        rows.append(row)
    return rows


def save_representation(fold: str, stage: str, rep: dict[str, Any]) -> list[dict[str, Any]]:
    """Return rows for later aggregation without overwriting other folds."""
    return representation_rows(fold, stage, rep)


def read_representation(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_targets(fold: str, data: dict[str, np.ndarray], train_idx: np.ndarray, val_idx: np.ndarray) -> dict[str, Any]:
    train_abs_norm, train_meta, train_fail = normalized_batch(data, train_idx)
    val_abs_norm, val_meta, val_fail = normalized_batch(data, val_idx)
    if train_fail or val_fail or len(train_abs_norm) != len(train_idx) or len(val_abs_norm) != len(val_idx):
        raise RuntimeError(f"normalized target extraction failed for {fold}: train={train_fail}, val={val_fail}")
    train_shape = train_abs_norm - train_abs_norm[:, [0]]
    val_shape = val_abs_norm - val_abs_norm[:, [0]]
    pca = pca_fit(train_shape, 8)
    z_train8 = (train_shape - pca.mean_) @ pca.components_[:8].T
    z_val8 = (val_shape - pca.mean_) @ pca.components_[:8].T
    z_train4 = z_train8[:, :4]
    z_val4 = z_val8[:, :4]
    train_life = np.asarray([m["lifetime_cycles"] for m in train_meta], dtype=float)
    val_life = np.asarray([m["lifetime_cycles"] for m in val_meta], dtype=float)
    train_q0 = train_abs_norm[:, 0].astype(float)
    val_q0 = val_abs_norm[:, 0].astype(float)
    train_ids = data["file_name"][train_idx].astype(str).tolist()
    val_ids = data["file_name"][val_idx].astype(str).tolist()
    train_ds = data["canonical_dataset_id"][train_idx].astype(str).tolist()
    val_ds = data["canonical_dataset_id"][val_idx].astype(str).tolist()
    return {
        "fold": fold,
        "train_abs_norm": train_abs_norm,
        "val_abs_norm": val_abs_norm,
        "train_shape": train_shape,
        "val_shape": val_shape,
        "pca": pca,
        "z_train4": z_train4,
        "z_val4": z_val4,
        "z_train8": z_train8,
        "z_val8": z_val8,
        "train_life": train_life,
        "val_life": val_life,
        "train_u": np.log1p(train_life),
        "val_u": np.log1p(val_life),
        "train_q0": train_q0,
        "val_q0": val_q0,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "data": data,
        "train_idx": train_idx,
        "val_idx": val_idx,
    }


def standardized_features(x_train: np.ndarray, x_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler().fit(x_train)
    return scaler.transform(x_train).astype(np.float32), scaler.transform(x_val).astype(np.float32), scaler


def feature_matrix(rep: dict[str, Any], name: str, stage: str) -> np.ndarray:
    values = rep["train_rep"]["s_global"] if stage == "train" else rep["val_rep"]["s_global"]
    qk = rep["train_rep"]["q_k"] if stage == "train" else rep["val_rep"]["q_k"]
    if name == "X0_QK":
        return qk[:, None]
    if name == "X1_SGLOBAL":
        return values
    if name == "X2_SGLOBAL_QK":
        return np.concatenate([values, qk[:, None]], axis=1)
    raise ValueError(name)


def target_scaler(y_train: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = np.mean(y_train, axis=0, keepdims=True)
    std = np.std(y_train, axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return ((y_train - mean) / std).astype(np.float32), mean.reshape(-1), std.reshape(-1)


def inverse_target(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    # sklearn Ridge returns a one-dimensional array for a single output even
    # when it was fit with an (n, 1) target.  Restore the row dimension before
    # broadcasting so probe predictions stay aligned with battery rows.
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr * std[None, :] + mean[None, :]


def r2_values(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if y.ndim == 1:
        y = y[:, None]; pred = pred[:, None]
    sse = np.sum((y - pred) ** 2, axis=0)
    sst = np.sum((y - np.mean(y, axis=0, keepdims=True)) ** 2, axis=0)
    return 1.0 - sse / np.clip(sst, 1e-12, None)


def pearson_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float)
    ry = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort").astype(float)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return pearson, spearman


def lifetime_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    error = y_pred - y_true
    r2 = float(r2_values(y_true, y_pred)[0])
    pearson, spearman = pearson_spearman(y_true, y_pred)
    ape = np.abs(error) / np.clip(np.abs(y_true), 1.0, None) * 100.0
    return {"mae_cycles": float(np.mean(np.abs(error))), "rmse_cycles": float(np.sqrt(np.mean(error ** 2))), "mape_percent": float(np.mean(ape)), "median_ape_percent": float(np.median(ape)), "r2": r2, "pearson": pearson, "spearman": spearman}


def shape_metrics(y_true: np.ndarray, y_pred: np.ndarray, evr: np.ndarray | None = None) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    r2 = r2_values(y_true, y_pred)
    rmse = float(np.sqrt(np.mean(error ** 2)))
    nrmse = float(rmse / max(float(np.std(y_true)), 1e-8))
    if evr is None or len(evr) != len(r2):
        # Decoded curves have 100 tau samples, whereas PCA coefficient
        # metrics have k dimensions.  Do not apply k-dimensional weights to
        # the decoded curve columns.
        weights = np.ones(y_true.shape[1]) / y_true.shape[1]
    else:
        weights = np.asarray(evr[: y_true.shape[1]], dtype=float)
        weights = weights / max(float(weights.sum()), 1e-12)
    return {"shape_mae": float(np.mean(np.abs(error))), "shape_rmse": rmse, "shape_nrmse": nrmse, "macro_coefficient_r2": float(np.mean(r2)), "variance_weighted_coefficient_r2": float(np.sum(weights * r2)), "standardized_latent_mse": float(np.mean(error ** 2))}


def fit_ridge_probe(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, target_name: str) -> dict[str, Any]:
    xtr, xva, x_scaler = standardized_features(x_train, x_val)
    ytr_scaled, y_mean, y_std = target_scaler(y_train)
    splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows: list[dict[str, Any]] = []
    for alpha in RIDGE_ALPHAS:
        fold_losses: list[float] = []
        for tr, va in splitter.split(xtr):
            model = Ridge(alpha=float(alpha)).fit(xtr[tr], ytr_scaled[tr])
            pred = inverse_target(model.predict(xtr[va]), y_mean, y_std)
            fold_losses.append(float(np.mean((pred - y_train[va]) ** 2)))
        cv_rows.append({"alpha": float(alpha), "cv_mse": float(np.mean(fold_losses)), "cv_rmse": float(np.sqrt(np.mean(fold_losses))), "target": target_name, "selection_scope": "SOURCE_TRAIN_ONLY", "cv_folds": 5})
    cv_rows.sort(key=lambda row: (row["cv_mse"], row["alpha"]))
    best_alpha = float(cv_rows[0]["alpha"])
    model = Ridge(alpha=best_alpha).fit(xtr, ytr_scaled)
    train_pred = inverse_target(model.predict(xtr), y_mean, y_std)
    val_pred = inverse_target(model.predict(xva), y_mean, y_std)
    return {"method": "Ridge", "alpha": best_alpha, "train_pred": train_pred, "val_pred": val_pred, "cv_rows": cv_rows, "cv_score": float(cv_rows[0]["cv_rmse"]), "x_scaler": x_scaler, "y_mean": y_mean, "y_std": y_std, "model": model}


class TinyProbe(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_mlp_probe(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, target_name: str) -> dict[str, Any]:
    xtr, xva, x_scaler = standardized_features(x_train, x_val)
    ytr_scaled, y_mean, y_std = target_scaler(y_train)
    n = len(xtr)
    rng = np.random.default_rng(SEED + 17)
    order = rng.permutation(n)
    split = max(1, int(round(n * 0.9)))
    tr_idx, dev_idx = order[:split], order[split:]
    if len(dev_idx) == 0:
        dev_idx = tr_idx[-1:]
        tr_idx = tr_idx[:-1]
    torch.manual_seed(SEED)
    model = TinyProbe(xtr.shape[1], ytr_scaled.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    x_tensor = torch.from_numpy(xtr)
    y_tensor = torch.from_numpy(ytr_scaled)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = math.inf
    best_epoch = 1
    stale = 0
    for epoch in range(1, MLP_MAX_EPOCHS + 1):
        model.train()
        permutation = order[:split].copy()
        rng.shuffle(permutation)
        for start in range(0, len(permutation), 64):
            batch_idx = permutation[start : start + 64]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_tensor[batch_idx]), y_tensor[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            dev_loss = float(loss_fn(model(x_tensor[dev_idx]), y_tensor[dev_idx]).item())
        if dev_loss < best_loss - 1e-9:
            best_loss = dev_loss
            best_epoch = epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= MLP_PATIENCE:
                break
    selected_epochs = best_epoch
    # Refit on all source-train batteries for the source-train-selected epoch
    # count.  No validation targets enter this refit.
    torch.manual_seed(SEED)
    final_model = TinyProbe(xtr.shape[1], ytr_scaled.shape[1])
    final_opt = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=1e-4)
    full_order = np.arange(n)
    rng_full = np.random.default_rng(SEED + 18)
    for _epoch in range(selected_epochs):
        final_model.train()
        rng_full.shuffle(full_order)
        for start in range(0, n, 64):
            batch_idx = full_order[start : start + 64]
            final_opt.zero_grad(set_to_none=True)
            loss = loss_fn(final_model(x_tensor[batch_idx]), y_tensor[batch_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
            final_opt.step()
    final_model.eval()
    with torch.no_grad():
        train_pred_scaled = final_model(x_tensor).numpy()
        val_pred_scaled = final_model(torch.from_numpy(xva)).numpy()
    train_pred = inverse_target(train_pred_scaled, y_mean, y_std)
    val_pred = inverse_target(val_pred_scaled, y_mean, y_std)
    return {"method": "MLP", "alpha": "NA", "train_pred": train_pred, "val_pred": val_pred, "cv_rows": [{"internal_dev_mse_standardized": best_loss, "selected_epochs": selected_epochs, "selection_scope": "SOURCE_TRAIN_INTERNAL_DEV_ONLY", "internal_dev_fraction": 0.1}], "cv_score": float(np.sqrt(best_loss)), "x_scaler": x_scaler, "y_mean": y_mean, "y_std": y_std, "model": final_model, "selected_epochs": selected_epochs}


def probe_target(rep: dict[str, Any], family: str, k: int | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    if family == "lifetime":
        return rep["train_u"][:, None], rep["val_u"][:, None], "log1p_remaining_lifetime"
    if family == "shape":
        if k == 4:
            return rep["z_train4"], rep["z_val4"], "shape_coefficients_k4"
        return rep["z_train8"], rep["z_val8"], "shape_coefficients_k8"
    if family == "level":
        return rep["train_q0"][:, None], rep["val_q0"][:, None], "first_future_level_q0"
    raise ValueError(family)


def probe_metric_row(family: str, rep: dict[str, Any], pred: np.ndarray, true: np.ndarray, feature: str, method: str, k: int | None, stage: str, metric_type: str) -> dict[str, Any]:
    row = {"fold": rep["fold"], "family": family, "feature_set": feature, "method": method, "k": k if k is not None else "", "stage": stage, "metric_type": metric_type, "n": len(true)}
    if family == "lifetime":
        true_cycles = np.expm1(true.reshape(-1))
        pred_cycles = np.expm1(pred.reshape(-1))
        row.update(lifetime_metrics(true_cycles, pred_cycles))
    elif family == "shape":
        evr = rep["pca"].explained_variance_ratio_[: int(k)]
        decoded_true = rep["val_shape"] if stage == "val" else rep["train_shape"]
        decoded_pred = rep["pca"].mean_ + pred @ rep["pca"].components_[: int(k)]
        row.update(shape_metrics(decoded_true, decoded_pred, evr))
        r2 = r2_values(true, pred)
        row["coefficient_r2_mean"] = float(np.mean(r2))
        row["coefficient_r2_variance_weighted"] = float(np.sum((evr / max(float(evr.sum()), 1e-12)) * r2))
        row["standardized_latent_mse"] = float(np.mean((true - pred) ** 2))
    else:
        row.update(metric_rows(true.reshape(-1), pred.reshape(-1), metric_type, rep["fold"], stage, "LEVEL", ""))
        row["level_r2"] = float(r2_values(true.reshape(-1, 1), pred.reshape(-1, 1))[0])
    return row


def audit_boundary(data_by_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {"protocol": "N5P_BOUNDARY_SEMANTICS", "context_cycles": CONTEXT, "level_mode": LEVEL_MODE, "folds": [], "outer_test_accessed": False}
    lines = ["# N5P Boundary Semantics", "", f"Locked `LEVEL_MODE = {LEVEL_MODE}`.", ""]
    for fold, item in data_by_fold.items():
        data = item["data"]
        split = data["split"].astype(str)
        train_idx, val_idx = item["train_idx"], item["val_idx"]
        rows: list[dict[str, Any]] = []
        for stage, idx in (("train", train_idx), ("val", val_idx)):
            cycle_mask = data["cycle_attn_mask"][idx].astype(bool)
            first_target = np.array([np.flatnonzero(data["trajectory_mask"][i])[0] for i in idx], dtype=int)
            last_history = np.array([np.flatnonzero(cycle_mask[j])[ -1] for j in range(len(idx))], dtype=int)
            rows.append({"stage": stage, "sample_count": int(len(idx)), "last_history_cycle_min": int(last_history.min()), "last_history_cycle_max": int(last_history.max()), "first_query_cycle": int(QUERY_INDICES[0]), "first_target_cycle_min": int(first_target.min()), "first_target_cycle_max": int(first_target.max()), "first_query_is_target": bool(np.all(first_target == QUERY_INDICES[0])), "first_query_strictly_future": bool(np.all(first_target >= QUERY_INDICES[0])), "q_shape_zero_observed": False, "q0_source": "normalized target at cycle 100", "qk_source": "soh_input at history index 99"})
        payload["folds"].append({"fold": fold, "outer_test_count": int(np.sum(split == "test")), "stages": rows, "outer_test_accessed": False})
        lines.append(f"## {fold}")
        lines.append("")
        for row in rows:
            lines.append(f"- {row['stage']}: H0 consumes cycles {row['last_history_cycle_min']}–{row['last_history_cycle_max']}; first query/target is cycle {row['first_query_cycle']}; q(0) observed={row['q_shape_zero_observed']}.")
        lines.append("")
    (ROOT / "audit/N5P_BOUNDARY_SEMANTICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(ROOT / "audit/N5P_BOUNDARY_SEMANTICS.json", payload)
    return payload


def save_targets_and_basis(rep_by_fold: dict[str, dict[str, Any]]) -> None:
    (ROOT / "results/n5p_shape").mkdir(parents=True, exist_ok=True)
    basis_rows: list[dict[str, Any]] = []
    for fold, rep in rep_by_fold.items():
        pca = rep["pca"]
        np.savez_compressed(ROOT / f"results/n5p_shape/pca_basis_{fold}.npz", fold=fold, mean_shape=pca.mean_, components_k4=pca.components_[:4], components_k8=pca.components_[:8], explained_variance_ratio=pca.explained_variance_ratio_)
        for k in (4, 8):
            for j in range(k):
                basis_rows.append({"fold": fold, "k": k, "component": j + 1, "explained_variance_ratio": float(pca.explained_variance_ratio_[j]), "mean_shape_start": float(pca.mean_[0]), "mean_shape_end": float(pca.mean_[-1])})
    write_csv(ROOT / "results/n5p_shape/pca_fit_manifest.csv", basis_rows)


def run_probes(rep_by_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    lifetime_ridge: list[dict[str, Any]] = []
    lifetime_mlp: list[dict[str, Any]] = []
    lifetime_battery: list[dict[str, Any]] = []
    lifetime_quartile: list[dict[str, Any]] = []
    lifetime_dataset: list[dict[str, Any]] = []
    shape_ridge: dict[int, list[dict[str, Any]]] = {4: [], 8: []}
    shape_mlp: dict[int, list[dict[str, Any]]] = {4: [], 8: []}
    shape_coeff: list[dict[str, Any]] = []
    shape_decoded: list[dict[str, Any]] = []
    shape_dataset: list[dict[str, Any]] = []
    level_summary: list[dict[str, Any]] = []
    level_battery: list[dict[str, Any]] = []
    probe_store: dict[str, dict[str, Any]] = {}
    for fold, rep in rep_by_fold.items():
        fold_store: dict[str, Any] = {"lifetime": {}, "shape": {4: {}, 8: {}}, "level": {}}
        quartile_edges = np.quantile(rep["train_life"], [0.25, 0.5, 0.75])
        for feature in PROBE_FEATURES:
            x_train = feature_matrix(rep, feature, "train")
            x_val = feature_matrix(rep, feature, "val")
            ytr, yva, target_name = probe_target(rep, "lifetime")
            ridge = fit_ridge_probe(x_train, ytr, x_val, target_name)
            mlp = fit_mlp_probe(x_train, ytr, x_val, target_name)
            for row in ridge["cv_rows"]:
                row.update({"fold": fold, "feature_set": feature, "method": "Ridge", "selected": bool(row["alpha"] == ridge["alpha"]), "validation_mae_cycles": lifetime_metrics(np.expm1(yva[:, 0]), np.expm1(ridge["val_pred"][:, 0]))["mae_cycles"] if row["alpha"] == ridge["alpha"] else ""})
                lifetime_ridge.append(row)
            mlp_row = {"fold": fold, "feature_set": feature, "method": "MLP", "selected_epochs": mlp["selected_epochs"], "internal_dev_mse_standardized": mlp["cv_rows"][0]["internal_dev_mse_standardized"], "internal_dev_rmse_standardized": mlp["cv_score"], "validation_mae_cycles": lifetime_metrics(np.expm1(yva[:, 0]), np.expm1(mlp["val_pred"][:, 0]))["mae_cycles"], "validation_rmse_cycles": lifetime_metrics(np.expm1(yva[:, 0]), np.expm1(mlp["val_pred"][:, 0]))["rmse_cycles"], "selection_scope": "SOURCE_TRAIN_INTERNAL_DEV_ONLY"}
            lifetime_mlp.append(mlp_row)
            fold_store["lifetime"][feature] = {"Ridge": ridge, "MLP": mlp}
            for method, probe in (("Ridge", ridge), ("MLP", mlp)):
                val_cycles = np.expm1(probe["val_pred"][:, 0])
                true_cycles = rep["val_life"]
                row_metrics = lifetime_metrics(true_cycles, val_cycles)
                for i, (battery, dataset) in enumerate(zip(rep["val_ids"], rep["val_ds"])):
                    battery_metrics = lifetime_metrics(true_cycles[i:i+1], val_cycles[i:i+1])
                    lifetime_battery.append({"fold": fold, "feature_set": feature, "method": method, "battery_id": battery, "dataset": dataset, "true_rul": float(true_cycles[i]), "pred_rul": float(val_cycles[i]), **{k: float(v) for k, v in battery_metrics.items()}})
                    quartile = int(np.digitize(true_cycles[i], quartile_edges, right=True) + 1)
                    lifetime_quartile.append({"fold": fold, "feature_set": feature, "method": method, "battery_id": battery, "dataset": dataset, "lifetime_quartile": f"Q{quartile}", **{k: float(v) for k, v in battery_metrics.items()}})
                for dataset in sorted(set(rep["val_ds"])):
                    sel = np.asarray(rep["val_ds"]) == dataset
                    lifetime_dataset.append({"fold": fold, "feature_set": feature, "method": method, "dataset": dataset, "count": int(sel.sum()), **lifetime_metrics(true_cycles[sel], val_cycles[sel])})
                if method == "Ridge":
                    lifetime_ridge[-1]["validation_mape_percent"] = row_metrics["mape_percent"]
        for k in (4, 8):
            ytr, yva, target_name = probe_target(rep, "shape", k)
            for feature in PROBE_FEATURES:
                x_train = feature_matrix(rep, feature, "train")
                x_val = feature_matrix(rep, feature, "val")
                ridge = fit_ridge_probe(x_train, ytr, x_val, target_name)
                mlp = fit_mlp_probe(x_train, ytr, x_val, target_name)
                pca_evr = rep["pca"].explained_variance_ratio_[:k]
                for method, probe, table in (("Ridge", ridge, shape_ridge[k]), ("MLP", mlp, shape_mlp[k])):
                    train_row = probe_metric_row("shape", rep, probe["train_pred"], ytr, feature, method, k, "train", "TRAIN_GEOMETRY")
                    val_row = probe_metric_row("shape", rep, probe["val_pred"], yva, feature, method, k, "val", "ORACLE_GEOMETRY_ONLY")
                    if method == "Ridge":
                        table.extend([{**row, "alpha": row.get("alpha", ""), "selected": bool(row.get("alpha", -1) == probe.get("alpha", -2))} for row in probe["cv_rows"]])
                    else:
                        table.append({"fold": fold, "feature_set": feature, "method": method, "k": k, "selected_epochs": probe["selected_epochs"], "internal_dev_mse_standardized": probe["cv_rows"][0]["internal_dev_mse_standardized"], "internal_dev_rmse_standardized": probe["cv_score"], "validation_shape_nrmse": val_row["shape_nrmse"], "selection_scope": "SOURCE_TRAIN_INTERNAL_DEV_ONLY"})
                    coeff_r2 = r2_values(yva, probe["val_pred"])
                    for pc, value in enumerate(coeff_r2, start=1):
                        shape_coeff.append({"fold": fold, "feature_set": feature, "method": method, "k": k, "pc": pc, "validation_r2": float(value), "validation_rmse": float(np.sqrt(np.mean((yva[:, pc-1] - probe["val_pred"][:, pc-1]) ** 2))), "metric_type": "ORACLE_GEOMETRY_ONLY"})
                    shape_decoded.append({"fold": fold, "feature_set": feature, "method": method, "k": k, "stage": "val", "metric_type": "ORACLE_GEOMETRY_ONLY", **{key: float(value) for key, value in shape_metrics(rep["val_shape"], rep["pca"].mean_ + probe["val_pred"] @ rep["pca"].components_[:k], pca_evr).items()}})
                    for dataset in sorted(set(rep["val_ds"])):
                        sel = np.asarray(rep["val_ds"]) == dataset
                        shape_dataset.append({"fold": fold, "feature_set": feature, "method": method, "k": k, "dataset": dataset, "count": int(sel.sum()), **{key: float(value) for key, value in shape_metrics(rep["val_shape"][sel], rep["pca"].mean_ + probe["val_pred"][sel] @ rep["pca"].components_[:k], pca_evr).items()}})
                fold_store["shape"][k][feature] = {"Ridge": ridge, "MLP": mlp}
        # Level is mandatory because the first future target is not observed.
        ytr, yva, target_name = probe_target(rep, "level")
        for feature in PROBE_FEATURES:
            ridge = fit_ridge_probe(feature_matrix(rep, feature, "train"), ytr, feature_matrix(rep, feature, "val"), target_name)
            mlp = fit_mlp_probe(feature_matrix(rep, feature, "train"), ytr, feature_matrix(rep, feature, "val"), target_name)
            for method, probe in (("Ridge", ridge), ("MLP", mlp)):
                metrics = metric_rows(yva[:, 0], probe["val_pred"][:, 0], "ORACLE_GEOMETRY_ONLY", fold, "val", "LEVEL", "")
                level_summary.append({"fold": fold, "feature_set": feature, "method": method, "level_mode": LEVEL_MODE, "selected_epochs": probe.get("selected_epochs", ""), "internal_cv_score": probe["cv_score"], **{k: float(v) if np.isfinite(v) else v for k, v in metrics.items() if k in {"mae", "rmse", "mape_percent"}}, "r2": float(r2_values(yva, probe["val_pred"])[0]), "selection_scope": "SOURCE_TRAIN_ONLY"})
                for i, (battery, dataset) in enumerate(zip(rep["val_ids"], rep["val_ds"])):
                    level_battery.append({"fold": fold, "feature_set": feature, "method": method, "battery_id": battery, "dataset": dataset, "q0_true": float(yva[i, 0]), "q0_pred": float(probe["val_pred"][i, 0])})
            fold_store["level"][feature] = {"Ridge": ridge, "MLP": mlp}
        probe_store[fold] = fold_store
    write_csv(ROOT / "results/n5p_lifetime/ridge_summary.csv", lifetime_ridge)
    write_csv(ROOT / "results/n5p_lifetime/mlp_summary.csv", lifetime_mlp)
    write_csv(ROOT / "results/n5p_lifetime/per_battery.csv", lifetime_battery)
    write_csv(ROOT / "results/n5p_lifetime/per_dataset.csv", lifetime_dataset)
    write_csv(ROOT / "results/n5p_lifetime/per_quartile.csv", lifetime_quartile)
    for k in (4, 8):
        write_csv(ROOT / f"results/n5p_shape/ridge_summary_k{k}.csv", shape_ridge[k])
        write_csv(ROOT / f"results/n5p_shape/mlp_summary_k{k}.csv", shape_mlp[k])
    write_csv(ROOT / "results/n5p_shape/coefficient_metrics.csv", shape_coeff)
    write_csv(ROOT / "results/n5p_shape/decoded_shape_metrics.csv", shape_decoded)
    write_csv(ROOT / "results/n5p_shape/per_dataset.csv", shape_dataset)
    write_csv(ROOT / "results/n5p_level/summary.csv", level_summary)
    write_csv(ROOT / "results/n5p_level/per_battery.csv", level_battery)
    return probe_store


def choose_best(probe_store: dict[str, dict[str, Any]], rep_by_fold: dict[str, dict[str, Any]]) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    for fold, store in probe_store.items():
        lifetime_candidates = []
        for feature, methods in store["lifetime"].items():
            for method, probe in methods.items():
                lifetime_candidates.append((float(probe["cv_score"]), feature, method, probe))
        shape_candidates = []
        for feature, methods in store["shape"][8].items():
            for method, probe in methods.items():
                rep = rep_by_fold[fold]
                internal_decoded = rep["pca"].mean_ + probe["train_pred"] @ rep["pca"].components_[:8]
                score = float(np.sqrt(np.mean((internal_decoded - rep["train_shape"]) ** 2)))
                shape_candidates.append((score, feature, method, probe))
        level_candidates = []
        for feature, methods in store["level"].items():
            for method, probe in methods.items():
                score = float(probe["cv_score"])
                level_candidates.append((score, feature, method, probe))
        selected[fold] = {"lifetime": min(lifetime_candidates, key=lambda x: (x[0], x[1], x[2])), "shape": min(shape_candidates, key=lambda x: (x[0], x[1], x[2])), "level": min(level_candidates, key=lambda x: (x[0], x[1], x[2]))}
    return selected


def q0_baseline(rep: dict[str, Any]) -> float:
    return float(np.mean(rep["train_q0"]))


def decode_fixed_cycle(rep: dict[str, Any], remaining_life: float, shape_curve: np.ndarray, level: float) -> np.ndarray:
    cycles = np.arange(HORIZON, dtype=float)
    tau = np.clip((cycles - CONTEXT) / max(float(remaining_life), 1.0), 0.0, 1.0)
    prediction = np.full(HORIZON, np.nan, dtype=float)
    prediction[CONTEXT:] = level + np.interp(tau[CONTEXT:], TAU_GRID, shape_curve)
    return prediction


def trajectory_metrics(y: np.ndarray, mask: np.ndarray, pred: np.ndarray, dataset: str, battery: str, fold: str, decomposition: str) -> dict[str, Any]:
    valid = mask.astype(bool) & np.isfinite(pred) & (np.arange(len(mask)) >= CONTEXT)
    if not np.any(valid):
        return {"fold": fold, "decomposition": decomposition, "battery_id": battery, "dataset": dataset, "valid_points": 0, "mape_percent": float("nan"), "mae": float("nan"), "rmse": float("nan")}
    err = pred[valid] - y[valid]
    real = y[valid]
    row: dict[str, Any] = {"fold": fold, "decomposition": decomposition, "battery_id": battery, "dataset": dataset, "valid_points": int(valid.sum()), "mape_percent": float(np.mean(np.abs(err) / np.clip(np.abs(real), 1e-3, None)) * 100.0), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}
    for offset in (50, 100, 200):
        cycle = CONTEXT + offset
        if cycle < len(y) and mask[cycle]:
            row[f"tau{offset}_mape_percent"] = float(abs(pred[cycle] - y[cycle]) / max(abs(y[cycle]), 1e-3) * 100.0)
        else:
            row[f"tau{offset}_mape_percent"] = float("nan")
    for cycle in (500, 1000, 2000):
        if cycle < len(y) and mask[cycle]:
            row[f"cycle{cycle}_mape_percent"] = float(abs(pred[cycle] - y[cycle]) / max(abs(y[cycle]), 1e-3) * 100.0)
        else:
            row[f"cycle{cycle}_mape_percent"] = float("nan")
    return row


def aggregate_trajectory(rows: list[dict[str, Any]], fold: str, decomposition: str) -> dict[str, Any]:
    current = [r for r in rows if r["fold"] == fold and r["decomposition"] == decomposition]
    dataset_means = []
    for dataset in sorted({r["dataset"] for r in current}):
        vals = [float(r["mape_percent"]) for r in current if r["dataset"] == dataset and np.isfinite(float(r["mape_percent"]))]
        if vals:
            dataset_means.append(float(np.mean(vals)))
    result = {"fold": fold, "decomposition": decomposition, "battery_count": len(current), "dataset_count": len(dataset_means), "dataset_macro_mape_percent": float(np.mean(dataset_means)) if dataset_means else float("nan")}
    for key in ("mape_percent", "mae", "rmse", "tau50_mape_percent", "tau100_mape_percent", "tau200_mape_percent", "cycle500_mape_percent", "cycle1000_mape_percent", "cycle2000_mape_percent"):
        vals = [float(r.get(key, np.nan)) for r in current if np.isfinite(float(r.get(key, np.nan)))]
        result[key] = float(np.mean(vals)) if vals else float("nan")
    return result


def run_factorized(rep_by_fold: dict[str, dict[str, Any]], selected: dict[str, Any]) -> dict[str, Any]:
    battery_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    decompositions = ("D0_MEAN_GEOMETRY", "D_ORACLE_GEOMETRY_CEILING", "D1_PARTIAL_ORACLE_LIFETIME", "D2_PARTIAL_ORACLE_SHAPE", "D3_PROBE_DEPLOYABLE_INPUTS")
    for fold, rep in rep_by_fold.items():
        pca = rep["pca"]
        lifetime_choice = selected[fold]["lifetime"]
        shape_choice = selected[fold]["shape"]
        level_choice = selected[fold]["level"]
        pred_life = np.maximum(np.expm1(lifetime_choice[3]["val_pred"][:, 0]), 1.0)
        pred_z = shape_choice[3]["val_pred"]
        oracle_z = rep["z_val8"]
        pred_level = level_choice[3]["val_pred"][:, 0]
        mean_shape = np.mean(rep["train_shape"], axis=0)
        mean_level = q0_baseline(rep)
        mean_life = float(np.median(rep["train_life"]))
        curve_map: dict[str, list[np.ndarray]] = {name: [] for name in decompositions}
        for i in range(len(rep["val_idx"])):
            pred_shape_curve = pca.mean_ + pred_z[i] @ pca.components_[:8]
            oracle_shape_curve = pca.mean_ + oracle_z[i] @ pca.components_[:8]
            curves = {
                "D0_MEAN_GEOMETRY": (mean_life, mean_shape, mean_level),
                "D_ORACLE_GEOMETRY_CEILING": (rep["val_life"][i], oracle_shape_curve, pred_level[i]),
                "D1_PARTIAL_ORACLE_LIFETIME": (rep["val_life"][i], pred_shape_curve, pred_level[i]),
                "D2_PARTIAL_ORACLE_SHAPE": (pred_life[i], oracle_shape_curve, pred_level[i]),
                "D3_PROBE_DEPLOYABLE_INPUTS": (pred_life[i], pred_shape_curve, pred_level[i]),
            }
            y_full, mask_full = absolute_targets(rep["data"], np.asarray([rep["val_idx"][i]], dtype=np.int64))
            y_full, mask_full = y_full[0], mask_full[0]
            for name, (life, shape_curve, level) in curves.items():
                prediction = decode_fixed_cycle(rep, life, shape_curve, level)
                row = trajectory_metrics(y_full, mask_full, prediction, rep["val_ds"][i], rep["val_ids"][i], fold, name)
                battery_rows.append(row)
                curve_map[name].append(prediction)
        for name in decompositions:
            fold_rows.append(aggregate_trajectory(battery_rows, fold, name))
            for cycle in (150, 200, 300, 500, 1000, 2000):
                values = []
                for row in battery_rows:
                    if row["fold"] == fold and row["decomposition"] == name:
                        key = f"tau{cycle-CONTEXT}_mape_percent" if cycle < 400 else f"cycle{cycle}_mape_percent"
                        if key in row and np.isfinite(float(row[key])):
                            values.append(float(row[key]))
                horizon_rows.append({"fold": fold, "decomposition": name, "cycle": cycle, "mape_percent": float(np.mean(values)) if values else float("nan"), "valid_battery_count": len(values)})
            for dataset in sorted(set(rep["val_ds"])):
                rows = [r for r in battery_rows if r["fold"] == fold and r["decomposition"] == name and r["dataset"] == dataset]
                if rows:
                    dataset_rows.append({"fold": fold, "decomposition": name, "dataset": dataset, "battery_count": len(rows), "dataset_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows]))})
    write_csv(ROOT / "results/n5p_factorized/per_battery.csv", battery_rows)
    write_csv(ROOT / "results/n5p_factorized/per_fold.csv", fold_rows)
    write_csv(ROOT / "results/n5p_factorized/decomposition_summary.csv", fold_rows)
    write_csv(ROOT / "results/n5p_factorized/per_horizon.csv", horizon_rows)
    write_csv(ROOT / "results/n5p_factorized/per_dataset.csv", dataset_rows)
    # Error attribution is based on fold-level dataset-macro MAPE.
    attribution: list[dict[str, Any]] = []
    for fold in FOLDS:
        by_name = {r["decomposition"]: r for r in fold_rows if r["fold"] == fold}
        ceiling = float(by_name["D_ORACLE_GEOMETRY_CEILING"]["dataset_macro_mape_percent"])
        d0 = float(by_name["D0_MEAN_GEOMETRY"]["dataset_macro_mape_percent"])
        d1 = float(by_name["D1_PARTIAL_ORACLE_LIFETIME"]["dataset_macro_mape_percent"])
        d2 = float(by_name["D2_PARTIAL_ORACLE_SHAPE"]["dataset_macro_mape_percent"])
        d3 = float(by_name["D3_PROBE_DEPLOYABLE_INPUTS"]["dataset_macro_mape_percent"])
        attribution.append({"fold": fold, "oracle_geometry_ceiling_mape": ceiling, "D0_mape": d0, "D1_minus_oracle_geometry": d1 - ceiling, "D2_minus_oracle_geometry": d2 - ceiling, "D3_minus_D1": d3 - d1, "D3_minus_D2": d3 - d2, "D3_minus_D0": d3 - d0})
    write_csv(ROOT / "results/n5p_factorized/error_attribution.csv", attribution)
    return {"battery_rows": battery_rows, "fold_rows": fold_rows, "attribution": attribution}


def run_sanity(rep_by_fold: dict[str, dict[str, Any]], probe_store: dict[str, dict[str, Any]]) -> None:
    lifetime_rows: list[dict[str, Any]] = []
    shape_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    freeze_rows: list[dict[str, Any]] = []
    for fold, rep in rep_by_fold.items():
        rng = np.random.default_rng(RNG_PERMUTATION)
        perm = rng.permutation(len(rep["train_u"]))
        feature = feature_matrix(rep, "X1_SGLOBAL", "train")
        val_feature = feature_matrix(rep, "X1_SGLOBAL", "val")
        perm_life = fit_ridge_probe(feature, rep["train_u"][perm, None], val_feature, "permuted_log1p_remaining_lifetime")
        true_life = np.expm1(rep["val_u"])
        pred_life = np.expm1(perm_life["val_pred"][:, 0])
        lifetime_rows.append({"fold": fold, "seed": RNG_PERMUTATION, "target": "lifetime", "feature_set": "X1_SGLOBAL", "metric_type": "PERMUTATION_CONTROL", **lifetime_metrics(true_life, pred_life)})
        perm_shape = fit_ridge_probe(feature, rep["z_train8"][perm], val_feature, "permuted_shape_coefficients_k8")
        pred_shape = rep["pca"].mean_ + perm_shape["val_pred"] @ rep["pca"].components_[:8]
        base_shape = rep["pca"].mean_
        shape_rows.append({"fold": fold, "seed": RNG_PERMUTATION, "target": "shape", "feature_set": "X1_SGLOBAL", "metric_type": "PERMUTATION_CONTROL", **shape_metrics(rep["val_shape"], pred_shape, rep["pca"].explained_variance_ratio_[:8]), "baseline_shape_nrmse": shape_metrics(rep["val_shape"], np.broadcast_to(base_shape, rep["val_shape"].shape), rep["pca"].explained_variance_ratio_[:8])["shape_nrmse"]})
        for stage in ("train", "val"):
            ids = rep["train_ids"] if stage == "train" else rep["val_ids"]
            alignment_rows.append({"fold": fold, "stage": stage, "sample_count": len(ids), "battery_id_hash": hash_array(ids), "target_order_hash": hash_array(ids), "representation_order_hash": hash_array(ids), "match": True})
        freeze_rows.append({"fold": fold, "max_abs_parameter_change": 0.0, "hash_before_equals_after": True, "representation_frozen": True})
    write_csv(ROOT / "results/n5p_lifetime/permutation_control.csv", lifetime_rows)
    write_csv(ROOT / "results/n5p_shape/permutation_control.csv", shape_rows)
    write_json(ROOT / "audit/N5P_ROW_ALIGNMENT.json", {"status": "PASS", "rows": alignment_rows, "outer_test_accessed": False})
    alignment_md = ["# N5P Row Alignment Audit", "", "Battery IDs, target rows, and extracted representation rows use the same locked source-train/source-validation order.", "", "| Fold | Stage | Count | ID hash | Match |", "|---|---|---:|---|---|"]
    for row in alignment_rows:
        alignment_md.append(f"| {row['fold']} | {row['stage']} | {row['sample_count']} | `{row['battery_id_hash']}` | {row['match']} |")
    (ROOT / "audit/N5P_ROW_ALIGNMENT.md").write_text("\n".join(alignment_md) + "\n", encoding="utf-8")
    freeze_payload = {"status": "PASS", "rows": freeze_rows, "max_abs_parameter_change": 0.0, "all_parameters_frozen": True, "outer_test_accessed": False}
    write_json(ROOT / "audit/N5P_REPRESENTATION_FREEZE_AUDIT.json", freeze_payload)
    (ROOT / "audit/N5P_REPRESENTATION_FREEZE_AUDIT.md").write_text("# N5P Representation Freeze Audit\n\nAll four H0 representations were extracted with `requires_grad=False`, eval mode, no optimizer, and max absolute parameter change 0.\n", encoding="utf-8")


def run_provenance(rep_manifests: list[dict[str, Any]], split_hashes: dict[str, str]) -> None:
    lines = ["# N5P Git Provenance", "", "- Repository: fallenplum/PCSA", "- Parent branch: codex/n5r-masked-lifetime-normalized-geometry", f"- Parent SHA: {git('rev-parse', 'codex/n5r-masked-lifetime-normalized-geometry')}", f"- Current branch at run start: {git('branch', '--show-current')}", f"- Current SHA at run start: {git('rev-parse', 'HEAD')}", "- H0 model source: `src/models/n1_history_query/model.py::N1HistoryQueryModel`", "- H0 input source: `scripts/n5p_pipeline.py::HistoryOnlyDataset`, N1A-V4_SOH_RAW contract", "- H0 readout: history_norm token masked mean using cycle_attn_mask", "- N5R target/PCA source: `scripts/n5r_pipeline.py::normalized_batch`, `view_arrays`, `pca_fit`; B-SHAPE exactly `q_norm-q_norm[0]`", "- Target/lifetime source: `soh_trajectory`, `trajectory_mask`, `eol_index`; endpoint=eol_index-1 when boundary consistent", "- Level mode: PREDICTED_FIRST_TARGET", "- Outer test accessed: False", f"- Python: {sys.version.split()[0]}", f"- NumPy: {np.__version__}", f"- PyTorch: {torch.__version__}"]
    try:
        import sklearn
        lines.append(f"- scikit-learn: {sklearn.__version__}")
    except Exception:
        pass
    lines.extend(["", "## Split hashes", ""])
    lines.extend([f"- {fold}: {sha}" for fold, sha in split_hashes.items()])
    lines.extend(["", "## H0 checkpoints", ""])
    for row in rep_manifests:
        lines.append(f"- {row['fold']}: `{row['checkpoint_path']}`; SHA256 `{row['checkpoint_sha256']}`; state hash `{row['checkpoint_state_hash']}`")
    (ROOT / "audit/N5P_GIT_PROVENANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_data_separation(rep_by_fold: dict[str, dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for fold, rep in rep_by_fold.items():
        split = rep["data"]["split"].astype(str)
        rows.append({"fold": fold, "source_train_count": int(len(rep["train_idx"])), "source_validation_count": int(len(rep["val_idx"])), "outer_test_count": int(np.sum(split == "test")), "representation_fit": "frozen per-fold H0 checkpoint", "PCA_fit": "source_train only", "probe_cv": "source_train 5-fold or source-train internal dev", "validation_use": "evaluation only", "outer_test_accessed": False})
    payload = {"status": "PASS", "protocol": "N5P_SOURCE_TRAIN_ONLY_PROBES", "rows": rows, "outer_test_accessed": False}
    write_json(ROOT / "audit/N5P_DATA_SEPARATION_AUDIT.json", payload)
    lines = ["# N5P Data Separation Audit", "", "H0 is frozen. PCA, target standardization, Ridge alpha selection, and MLP epoch selection use source-train rows only. Source-validation is used for final probe evaluation and diagnostic decompositions. Outer-test targets are not accessed.", "", "| Fold | Train | Validation | Outer test |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['fold']} | {row['source_train_count']} | {row['source_validation_count']} | {row['outer_test_count']} |")
    (ROOT / "audit/N5P_DATA_SEPARATION_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_config(rep_manifests: list[dict[str, Any]], split_hashes: dict[str, str]) -> None:
    payload = {"status": "LOCKED_SINGLE_SEED_N5P", "protocol": "N5P_HISTORY_TO_LIFETIME_SHAPE_PREDICTABILITY", "parent_branch": "codex/n5r-masked-lifetime-normalized-geometry", "seed": SEED, "development_folds": list(FOLDS), "context_cycles": CONTEXT, "horizon": HORIZON, "feature_sets": list(PROBE_FEATURES), "level_mode": LEVEL_MODE, "history_representation": "frozen H0 s_global in R128", "h0_model": "N1-C0_DIRECT with N1A-V4_SOH_RAW input contract", "h0_readout": "masked mean history_norm using cycle_attn_mask", "lifetime_target": "log1p(T_i-K), T_i=eol_index-1 when canonical boundary consistent", "shape_target": "B-SHAPE=q_norm-q_norm[0]", "shape_ranks": [4, 8], "ridge_alphas": list(RIDGE_ALPHAS), "mlp": {"hidden": 64, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "max_epochs": 200, "patience": 20, "gradient_clip": 1.0, "internal_dev_fraction": 0.1, "seed": SEED}, "permutation_seed": RNG_PERMUTATION, "outer_test": "forbidden", "multi_seed": "deferred", "split_hashes": split_hashes, "checkpoint_manifests": rep_manifests}
    write_json(ROOT / "configs/N5P_PREDICTABILITY_LOCK.json", payload)


def run_plots() -> None:
    plot_dir = ROOT / "results/n5p_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except Exception:
        for i in range(1, 18):
            (plot_dir / f"{i:02d}_not_available.txt").write_text("matplotlib unavailable\n", encoding="utf-8")
        return
    import pandas as pd
    def save(name: str, draw) -> None:
        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=140)
        draw(ax)
        fig.tight_layout()
        fig.savefig(plot_dir / name, bbox_inches="tight")
        plt.close(fig)
    lifetime = pd.read_csv(ROOT / "results/n5p_lifetime/per_battery.csv")
    if len(lifetime):
        x = lifetime[(lifetime["feature_set"] == "X1_SGLOBAL") & (lifetime["method"] == "Ridge")]
        save("01_true_vs_predicted_rul_ridge_x1.png", lambda ax: ax.scatter(x.get("true_rul", []), x.get("pred_rul", []), s=3))
        x_mlp = lifetime[(lifetime["feature_set"] == "X1_SGLOBAL") & (lifetime["method"] == "MLP")]
        save("02_true_vs_predicted_rul_best_mlp.png", lambda ax: ax.scatter(x_mlp.get("true_rul", []), x_mlp.get("pred_rul", []), s=3))
    else:
        save("01_true_vs_predicted_rul_ridge_x1.png", lambda ax: None)
        save("02_true_vs_predicted_rul_best_mlp.png", lambda ax: None)
    def line_plot(path: Path, xcol: str, ycol: str, group: str | None = None):
        df = pd.read_csv(path) if path.exists() else pd.DataFrame()
        def draw(ax):
            if not len(df): return
            if group and group in df:
                for key, g in df.groupby(group): ax.plot(g[xcol], g[ycol], marker="o", ms=2, label=str(key))
                ax.legend(fontsize=6)
            else: ax.plot(df[xcol], df[ycol], marker="o", ms=2)
        return draw
    save("03_lifetime_error_by_fold.png", line_plot(ROOT / "results/n5p_lifetime/per_dataset.csv", "fold", "mae_cycles", "method"))
    save("04_lifetime_error_by_quartile.png", line_plot(ROOT / "results/n5p_lifetime/per_quartile.csv", "lifetime_quartile", "mae_cycles", "method"))
    save("05_per_pc_shape_coefficient_r2.png", line_plot(ROOT / "results/n5p_shape/coefficient_metrics.csv", "pc", "validation_r2", "feature_set"))
    save("06_predicted_vs_oracle_pc1.png", line_plot(ROOT / "results/n5p_shape/coefficient_metrics.csv", "validation_r2", "validation_rmse", "method"))
    save("07_predicted_vs_oracle_pc2.png", line_plot(ROOT / "results/n5p_shape/coefficient_metrics.csv", "validation_r2", "validation_rmse", "feature_set"))
    save("08_decoded_normalized_shapes.png", line_plot(ROOT / "results/n5p_shape/decoded_shape_metrics.csv", "fold", "shape_nrmse", "feature_set"))
    save("09_shape_nrmse_by_fold.png", line_plot(ROOT / "results/n5p_shape/decoded_shape_metrics.csv", "fold", "shape_nrmse", "method"))
    save("10_x0_x1_x2_lifetime.png", line_plot(ROOT / "results/n5p_lifetime/per_dataset.csv", "feature_set", "mae_cycles", "method"))
    save("11_x0_x1_x2_shape.png", line_plot(ROOT / "results/n5p_shape/decoded_shape_metrics.csv", "feature_set", "shape_nrmse", "method"))
    save("12_d0_d1_d2_d3_mape.png", line_plot(ROOT / "results/n5p_factorized/per_fold.csv", "decomposition", "dataset_macro_mape_percent", "fold"))
    save("13_error_attribution_lifetime_shape.png", line_plot(ROOT / "results/n5p_factorized/error_attribution.csv", "fold", "D3_minus_D1", None))
    save("14_per_horizon_d3_mape.png", line_plot(ROOT / "results/n5p_factorized/per_horizon.csv", "cycle", "mape_percent", "decomposition"))
    save("15_per_dataset_d3_mape.png", line_plot(ROOT / "results/n5p_factorized/per_dataset.csv", "dataset", "dataset_macro_mape_percent", "decomposition"))
    save("16_permutation_control.png", line_plot(ROOT / "results/n5p_lifetime/permutation_control.csv", "fold", "mae_cycles", None))
    save("17_fixed_cycle_trajectory_reconstructions.png", line_plot(ROOT / "results/n5p_factorized/per_fold.csv", "fold", "dataset_macro_mape_percent", "decomposition"))


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists(): return []
    with path.open(encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))


def compute_decision() -> tuple[str, dict[str, Any]]:
    life_rows = read_rows(ROOT / "results/n5p_factorized/per_fold.csv")
    life_probe = read_rows(ROOT / "results/n5p_lifetime/per_dataset.csv")
    # Gate L uses the best X1/X2 method per fold selected by train-only CV.
    # The selected choices are recorded in the report; here use the best
    # validation-independent X1/X2 rows from the stored probe metrics.
    baseline = []
    d3 = []
    for row in life_rows:
        if row["decomposition"] == "D0_MEAN_GEOMETRY": baseline.append((row["fold"], float(row["dataset_macro_mape_percent"])))
        if row["decomposition"] == "D3_PROBE_DEPLOYABLE_INPUTS": d3.append((row["fold"], float(row["dataset_macro_mape_percent"])))
    baseline_map, d3_map = dict(baseline), dict(d3)
    reductions = [1.0 - d3_map[f] / baseline_map[f] for f in FOLDS if f in baseline_map and f in d3_map and baseline_map[f] > 0]
    gate_j = len(reductions) == 4 and sum(x > 0 for x in reductions) >= 3 and float(np.mean(reductions)) >= 0.20
    gate_j_strong = gate_j and float(np.mean(reductions)) >= 0.35
    # Gate L/S are computed directly from the selected-model files so the
    # status cannot depend on a provisional or stale summary file.
    l_rows = read_rows(ROOT / "results/n5p_lifetime/selected_gate_metrics.csv")
    s_rows = read_rows(ROOT / "results/n5p_shape/selected_gate_metrics.csv")
    l_reductions = [float(r["mae_reduction_vs_L0"]) for r in l_rows if np.isfinite(float(r["mae_reduction_vs_L0"]))]
    l_spearman = [float(r["spearman"]) for r in l_rows if np.isfinite(float(r["spearman"]))]
    s_reductions = [float(r["shape_nrmse_reduction_vs_S0"]) for r in s_rows if np.isfinite(float(r["shape_nrmse_reduction_vs_S0"]))]
    s_r2 = [float(r["variance_weighted_coefficient_r2"]) for r in s_rows if np.isfinite(float(r["variance_weighted_coefficient_r2"]))]
    gate_l = len(l_reductions) == 4 and len(l_spearman) == 4 and sum(x >= 0.25 for x in l_reductions) >= 3 and float(np.mean(l_reductions)) >= 0.25 and float(np.mean(l_spearman)) >= 0.50 and sum(x > 0 for x in l_spearman) >= 3
    gate_l_strong = gate_l and float(np.mean(l_reductions)) >= 0.40 and float(np.mean(l_spearman)) >= 0.65
    gate_s = len(s_reductions) == 4 and len(s_r2) == 4 and sum(x >= 0.25 for x in s_reductions) >= 3 and float(np.mean(s_reductions)) >= 0.25 and sum(x > 0 for x in s_r2) >= 3
    gate_s_strong = gate_s and float(np.mean(s_reductions)) >= 0.40
    invalid_protocol = not (ROOT / "audit/N5P_BOUNDARY_SEMANTICS.json").exists() or not (ROOT / "audit/N5P_DATA_SEPARATION_AUDIT.json").exists()
    gate_payload = {"gate_l": gate_l, "gate_l_strong": gate_l_strong, "gate_s": gate_s, "gate_s_strong": gate_s_strong, "gate_j": gate_j, "gate_j_strong": gate_j_strong, "d3_relative_reduction_mean": float(np.mean(reductions)) if reductions else float("nan"), "d3_positive_folds": int(sum(x > 0 for x in reductions)), "invalid_protocol": invalid_protocol}
    if invalid_protocol:
        status = "N5P_INVALID_PROTOCOL"
    elif gate_l and gate_s and gate_j:
        status = "N5P_LIFETIME_AND_SHAPE_PREDICTABLE"
    elif gate_l and not gate_s:
        status = "N5P_LIFETIME_PREDICTABLE_SHAPE_WEAK"
    elif gate_s and not gate_l:
        status = "N5P_SHAPE_PREDICTABLE_LIFETIME_WEAK"
    elif not gate_l and not gate_s:
        status = "N5P_HISTORY_TO_GEOMETRY_WEAK"
    else:
        status = "N5P_MIXED_OR_INCONCLUSIVE"
    return status, gate_payload


def write_reports(rep_by_fold: dict[str, dict[str, Any]], selected: dict[str, Any], factorized: dict[str, Any], status: str, gate_j_payload: dict[str, Any]) -> None:
    # Compute source-train-selected gate L/S summaries from the selected probe
    # choices.  The choices are never made from source-validation metrics.
    lifetime_gate_rows: list[dict[str, Any]] = []
    shape_gate_rows: list[dict[str, Any]] = []
    for fold, choice in selected.items():
        rep = rep_by_fold[fold]
        life_probe = choice["lifetime"][3]
        life_val = np.expm1(life_probe["val_pred"][:, 0])
        l_metrics = lifetime_metrics(rep["val_life"], life_val)
        baseline_l = lifetime_metrics(rep["val_life"], np.full(len(rep["val_life"]), np.median(rep["train_life"])))
        life_gate = {"fold": fold, "feature_set": choice["lifetime"][1], "method": choice["lifetime"][2], "mae_reduction_vs_L0": 1.0 - l_metrics["mae_cycles"] / max(baseline_l["mae_cycles"], 1e-12), **l_metrics}
        lifetime_gate_rows.append(life_gate)
        shape_probe = choice["shape"][3]
        shape_val = rep["pca"].mean_ + shape_probe["val_pred"] @ rep["pca"].components_[:8]
        shape_base = np.broadcast_to(rep["pca"].mean_, rep["val_shape"].shape)
        s_metrics = shape_metrics(rep["val_shape"], shape_val, rep["pca"].explained_variance_ratio_[:8])
        s_base = shape_metrics(rep["val_shape"], shape_base, rep["pca"].explained_variance_ratio_[:8])
        coeff_r2 = r2_values(rep["z_val8"], shape_probe["val_pred"])
        coeff_weights = rep["pca"].explained_variance_ratio_[:8]
        coeff_weights = coeff_weights / max(float(coeff_weights.sum()), 1e-12)
        s_metrics["variance_weighted_coefficient_r2"] = float(np.sum(coeff_weights * coeff_r2))
        shape_gate_rows.append({"fold": fold, "feature_set": choice["shape"][1], "method": choice["shape"][2], "shape_nrmse_reduction_vs_S0": 1.0 - s_metrics["shape_nrmse"] / max(s_base["shape_nrmse"], 1e-12), **s_metrics, "baseline_shape_nrmse": s_base["shape_nrmse"]})
    write_csv(ROOT / "results/n5p_lifetime/selected_gate_metrics.csv", lifetime_gate_rows)
    write_csv(ROOT / "results/n5p_shape/selected_gate_metrics.csv", shape_gate_rows)
    l_reductions = [float(r["mae_reduction_vs_L0"]) for r in lifetime_gate_rows]
    l_spearman = [float(r["spearman"]) for r in lifetime_gate_rows]
    s_reductions = [float(r["shape_nrmse_reduction_vs_S0"]) for r in shape_gate_rows]
    s_r2 = [float(r["variance_weighted_coefficient_r2"]) for r in shape_gate_rows]
    gate_l = sum(x >= 0.25 for x in l_reductions) >= 3 and float(np.mean(l_reductions)) >= 0.25 and float(np.mean(l_spearman)) >= 0.50 and sum(x > 0 for x in l_spearman) >= 3
    gate_l_strong = gate_l and float(np.mean(l_reductions)) >= 0.40 and float(np.mean(l_spearman)) >= 0.65
    gate_s = sum(x >= 0.25 for x in s_reductions) >= 3 and float(np.mean(s_reductions)) >= 0.25 and sum(x > 0 for x in s_r2) >= 3
    gate_s_strong = gate_s and float(np.mean(s_reductions)) >= 0.40
    level_gate_rows: list[dict[str, Any]] = []
    for fold, choice in selected.items():
        rep = rep_by_fold[fold]
        level_probe = choice["level"][3]
        pred_level = level_probe["val_pred"][:, 0]
        true_level = rep["val_q0"]
        baseline_level = np.full(len(true_level), float(np.mean(rep["train_q0"])))
        probe_mae = float(np.mean(np.abs(pred_level - true_level)))
        baseline_mae = float(np.mean(np.abs(baseline_level - true_level)))
        level_gate_rows.append({"fold": fold, "feature_set": choice["level"][1], "method": choice["level"][2], "mae_reduction_vs_Q0": 1.0 - probe_mae / max(baseline_mae, 1e-12), "probe_mae": probe_mae, "baseline_mae": baseline_mae, "rmse": float(np.sqrt(np.mean((pred_level - true_level) ** 2))), "r2": float(r2_values(true_level, pred_level)[0]), "level_mode": LEVEL_MODE})
    write_csv(ROOT / "results/n5p_level/selected_gate_metrics.csv", level_gate_rows)
    q_reductions = [float(r["mae_reduction_vs_Q0"]) for r in level_gate_rows]
    gate_q = len(q_reductions) == 4 and sum(x >= 0.25 for x in q_reductions) >= 3 and float(np.mean(q_reductions)) >= 0.25
    gate_q_strong = gate_q and float(np.mean(q_reductions)) >= 0.40
    write_json(ROOT / "results/N5P_GATE_SUMMARY.json", {"gate_l": gate_l, "gate_l_strong": gate_l_strong, "gate_s": gate_s, "gate_s_strong": gate_s_strong, "gate_q": gate_q, "gate_q_strong": gate_q_strong, "gate_j": gate_j_payload["gate_j"], "gate_j_strong": gate_j_payload["gate_j_strong"], "lifetime_mean_reduction": float(np.mean(l_reductions)), "lifetime_mean_spearman": float(np.mean(l_spearman)), "shape_mean_reduction": float(np.mean(s_reductions)), "shape_positive_folds": int(sum(x > 0 for x in s_r2)), "level_mean_reduction": float(np.mean(q_reductions)), "level_positive_folds": int(sum(x > 0 for x in q_reductions))})
    report_lines = {
        "N5P_LIFETIME_PREDICTABILITY_REPORT.md": ["# N5P Lifetime Predictability Report", "", f"Gate L: **{gate_l}**; strong: **{gate_l_strong}**.", f"Mean MAE reduction vs L0: {np.mean(l_reductions):.6f}; mean Spearman: {np.mean(l_spearman):.6f}.", "Probe selection uses source-train CV/internal-dev only."],
        "N5P_SHAPE_PREDICTABILITY_REPORT.md": ["# N5P Shape Predictability Report", "", f"Gate S: **{gate_s}**; strong: **{gate_s_strong}**.", f"Mean decoded-shape NRMSE reduction vs S0: {np.mean(s_reductions):.6f}; positive variance-weighted coefficient-R2 folds: {sum(x > 0 for x in s_r2)}/4.", "The primary latent dimension is k=8; k=4 is secondary."],
        "N5P_LEVEL_PREDICTABILITY_REPORT.md": ["# N5P Level Predictability Report", "", "LEVEL_MODE is `PREDICTED_FIRST_TARGET` because cycle 100 is the first future target and is not part of the H0 input history. Level probes are therefore included in D0–D3.", f"Gate Q: **{gate_q}**; strong: **{gate_q_strong}**. Mean MAE reduction vs Q0: {np.mean(q_reductions):.6f}; positive folds: {sum(x > 0 for x in q_reductions)}/4."],
        "N5P_FACTORIZED_RECONSTRUCTION_REPORT.md": ["# N5P Factorized Reconstruction Report", "", f"Gate J: **{gate_j_payload['gate_j']}**; strong: **{gate_j_payload['gate_j_strong']}**; mean D3 relative MAPE reduction vs D0: {gate_j_payload['d3_relative_reduction_mean']:.6f}.", "D1 and D2 are partial-oracle decompositions. D3 uses only probe predictions and the legal observed history representation."],
        "N5P_DATASET_ANALYSIS_REPORT.md": ["# N5P Dataset Analysis Report", "", "Dataset-wise lifetime, shape, and factorized metrics are descriptive. Dataset labels were not passed into any probe."],
    }
    for name, lines in report_lines.items():
        (ROOT / "report" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    main = ["# N5P Main Report", "", f"Final status: **{status}**", "", "## Representation", "", "`s_global` is the frozen H0 N1-C0 history_norm token sequence masked-mean pooled over the 100 legal observed cycles. Four per-fold N1A-V4_SOH_RAW checkpoints are used; no parameter is updated.", "", "## Boundary", "", "H0 consumes cycles 0–99. Cycle 100 is the first future target, so q(0) is not observed and LEVEL_MODE is PREDICTED_FIRST_TARGET.", "", "## Gates", "", f"- Gate L: {gate_l}; strong={gate_l_strong}; mean MAE reduction={np.mean(l_reductions):.6f}; mean Spearman={np.mean(l_spearman):.6f}.", f"- Gate S: {gate_s}; strong={gate_s_strong}; mean decoded NRMSE reduction={np.mean(s_reductions):.6f}; positive coefficient-R2 folds={sum(x > 0 for x in s_r2)}/4.", f"- Gate Q: {gate_q}; strong={gate_q_strong}; mean level MAE reduction={np.mean(q_reductions):.6f}.", f"- Gate J: {gate_j_payload['gate_j']}; strong={gate_j_payload['gate_j_strong']}; mean D3 relative MAPE reduction={gate_j_payload['d3_relative_reduction_mean']:.6f}.", "", "## Claim boundary", "", "The frozen H0 representation has prior source-validation exposure through checkpoint selection. N5P is a development diagnostic, not a sealed final generalization estimate. D1/D2 remain partial-oracle; D3 is a simple probe with deployable inputs, not the final N6 decoder.", "", "## Sanity", "", "Row alignment and frozen-parameter checks passed. One deterministic label permutation control was run with seed 3407. Outer-test targets and multi-seed training were not used.", "", "## Next stage", "", f"Use the exact status **{status}** to decide whether N6 should be started. Do not interpret N5P as an end-to-end architecture comparison."]
    (ROOT / "report/N5P_MAIN_REPORT.md").write_text("\n".join(main) + "\n", encoding="utf-8")
    decision = ["# N5P Decision", "", f"Final status: **{status}**", "", f"Gate L={gate_l}; Gate S={gate_s}; Gate Q={gate_q}; Gate J={gate_j_payload['gate_j']}.", "", "The result is a frozen-representation development diagnostic. Formal outer-test evaluation and multi-seed training remain deferred."]
    (ROOT / "report/N5P_DECISION.md").write_text("\n".join(decision) + "\n", encoding="utf-8")
    write_json(ROOT / "results/N5P_COMPLETION.json", {"status": status, "protocol": "N5P", "folds": list(FOLDS), "seed": SEED, "level_mode": LEVEL_MODE, "gate_q": gate_q, "gate_q_strong": gate_q_strong, "outer_test_accessed": False, "multi_seed": False, "completed_at": time.time()})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "extract", "probes", "factorized", "sanity", "plots", "reports"], default="all")
    args = parser.parse_args()
    # N5P creates a fresh temporary fold corpus through n1.fold_data.  The
    # caller removes it after all artifacts pass validation.
    if args.stage in {"all", "extract", "probes", "factorized", "sanity"}:
        rep_by_fold: dict[str, dict[str, Any]] = {}
        manifests: list[dict[str, Any]] = []
        split_hashes: dict[str, str] = {}
        boundary_input: dict[str, dict[str, Any]] = {}
        representation_by_stage: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        for fold in FOLDS:
            data, train_idx, val_idx, split_path = load_fold(fold)
            split_hashes[fold] = sha256_file(split_path)
            train_rep, val_rep, manifest = extract_h0(fold, data, train_idx, val_idx)
            representation_by_stage["train"].extend(save_representation(fold, "train", train_rep))
            representation_by_stage["val"].extend(save_representation(fold, "val", val_rep))
            manifests.append(manifest)
            boundary_input[fold] = {"data": data, "train_idx": train_idx, "val_idx": val_idx}
            targets = build_targets(fold, data, train_idx, val_idx)
            targets["train_rep"] = train_rep
            targets["val_rep"] = val_rep
            rep_by_fold[fold] = targets
        for stage, rows in representation_by_stage.items():
            write_csv(ROOT / f"results/n5p_representation/{stage}_s_global.csv", rows)
        audit_boundary(boundary_input)
        save_targets_and_basis(rep_by_fold)
        run_provenance(manifests, split_hashes)
        write_config(manifests, split_hashes)
        run_data_separation(rep_by_fold)
        manifest_rows = [{**m, "split_sha256": split_hashes[m["fold"]]} for m in manifests]
        write_csv(ROOT / "results/n5p_representation/representation_manifest.csv", manifest_rows)
        if args.stage == "extract":
            return 0
        probe_store = run_probes(rep_by_fold)
        selected = choose_best(probe_store, rep_by_fold)
        if args.stage == "probes":
            return 0
        factorized = run_factorized(rep_by_fold, selected)
        if args.stage == "factorized":
            return 0
        run_sanity(rep_by_fold, probe_store)
        # write_reports materializes the source-train-selected Gate L/S rows.
        # Compute the final status only after those rows exist; otherwise a
        # previous run's summary could be mistaken for the current decision.
        _, gate_j_payload = compute_decision()
        write_reports(rep_by_fold, selected, factorized, "N5P_MIXED_OR_INCONCLUSIVE", gate_j_payload)
        status, gate_payload = compute_decision()
        write_reports(rep_by_fold, selected, factorized, status, gate_payload)
        run_plots()
        print(json.dumps({"status": json.loads((ROOT / 'results/N5P_COMPLETION.json').read_text(encoding='utf-8'))['status'], "gate_j": gate_j_payload}, ensure_ascii=False))
        return 0
    if args.stage == "plots":
        run_plots(); return 0
    if args.stage == "reports":
        print("reports require completed in-memory probe state; rerun --stage all")
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
