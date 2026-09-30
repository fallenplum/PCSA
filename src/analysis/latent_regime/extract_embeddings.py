"""Extract R0/R1/R2 representations without touching outer-test labels."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .trajectory_geometry import interpolate_normalized, mape_percent


CANONICAL_FOLDS = (
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
)
P1_FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
K = 100
TRAJECTORY_POINTS = 64


@dataclass
class FoldData:
    fold: str
    feature_path: str
    feature_sha256: str
    checkpoint_path: str
    checkpoint_sha256: str
    source_rows: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    dataset: np.ndarray
    battery_id: np.ndarray
    representations: dict[str, np.ndarray]
    future_trajectories: np.ndarray
    future_soh: list[np.ndarray]
    anchors: np.ndarray
    descriptors: list[dict[str, Any]]
    b0_val_mape: np.ndarray
    split_counts: dict[str, int]
    test_count: int
    pca_info: dict[str, Any]

    @property
    def train_rows(self) -> np.ndarray:
        return self.source_rows[self.train_mask]

    @property
    def val_rows(self) -> np.ndarray:
        return self.source_rows[self.val_mask]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fit_pca(train: np.ndarray, values: np.ndarray, components: int) -> tuple[np.ndarray, dict[str, Any]]:
    train64 = np.asarray(train, dtype=np.float64)
    values64 = np.asarray(values, dtype=np.float64)
    mean = train64.mean(axis=0)
    centered = train64 - mean
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    count = min(int(components), vectors.shape[0], vectors.shape[1])
    basis = vectors[:count]
    transformed = ((values64 - mean) @ basis.T).astype(np.float32)
    variance = singular[:count] ** 2
    denominator = max(1, train64.shape[0] - 1)
    total = float(np.sum(singular**2) / denominator)
    explained = (variance / denominator).tolist()
    return transformed, {
        "fit_rows": int(train.shape[0]),
        "input_dim": int(train.shape[1]),
        "output_dim": int(count),
        "explained_variance_ratio_sum": float(sum(explained) / total) if total > 0 else 0.0,
    }


def _trajectory_and_descriptors(
    trajectory: np.ndarray,
    trajectory_mask: np.ndarray,
    soh_input: np.ndarray,
    row: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    valid = np.asarray(trajectory_mask[row], dtype=bool)
    future_indices = np.flatnonzero(valid)
    future_indices = future_indices[future_indices >= K]
    if future_indices.size == 0:
        raise RuntimeError(f"Battery row {row} has no future points after K={K}")
    anchor = float(soh_input[row, K - 1])
    residual = np.asarray(trajectory[row, future_indices], dtype=np.float64) - anchor
    normalized = interpolate_normalized(residual, TRAJECTORY_POINTS)
    coordinate = np.linspace(0.0, 1.0, residual.size)

    def segment_slope(start: float, end: float) -> float:
        left = max(0, int(np.floor(start * (residual.size - 1))))
        right = min(residual.size - 1, int(np.ceil(end * (residual.size - 1))))
        if right <= left:
            return 0.0
        return float((residual[right] - residual[left]) / max(coordinate[right] - coordinate[left], 1e-12))

    differences = np.diff(residual)
    second = np.diff(residual, n=2)
    descriptors = {
        "remaining_horizon_length": int(residual.size),
        "end_residual": float(residual[-1]),
        "early_future_slope": segment_slope(0.0, 1.0 / 3.0),
        "mid_future_slope": segment_slope(1.0 / 3.0, 2.0 / 3.0),
        "late_future_slope": segment_slope(2.0 / 3.0, 1.0),
        "global_curvature": float(np.mean(np.abs(second))) if second.size else 0.0,
        "monotonicity_fraction": float(np.mean(differences <= 0.0)) if differences.size else 1.0,
        "recovery_fraction": float(np.mean(differences > 0.0)) if differences.size else 0.0,
    }
    return normalized.astype(np.float32), descriptors


def _predecoder_representation(model: torch.nn.Module, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Extract exactly the B0 pooled representation before the anchor MLP."""

    tokens = model.moirai_projection(features.float())
    tokens = tokens + model.cycle_position[:, : tokens.shape[1]]
    tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    tokens = model.temporal_encoder(tokens, src_key_padding_mask=~mask)
    tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    denominator = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return tokens.sum(dim=1) / denominator.to(tokens)


def _load_b0(
    checkpoint_path: Path,
    feature_dim: int,
    device: torch.device,
) -> torch.nn.Module:
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.models.pcsa_minimality_r4 import MinimalAnchoredTrajectoryModel

    model = MinimalAnchoredTrajectoryModel(
        moirai_dim=feature_dim,
        hidden_dim=128,
        horizon=5000,
        anchor_count=128,
        temporal_layers=2,
        n_heads=4,
        dropout=0.2,
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def extract_fold(
    feature_root: Path,
    checkpoint_root: Path,
    fold: str,
    *,
    device: str = "cpu",
    batch_size: int = 64,
) -> FoldData:
    """Extract only source train/validation rows for one outer fold."""

    feature_path = feature_root / fold / "features" / "moirai_features.npz"
    manifest_path = feature_path.with_suffix(".manifest.json")
    checkpoint_path = checkpoint_root / fold / "seed2024" / "best_model.pt"
    summary_path = checkpoint_path.parent / "summary.json"
    if not feature_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing feature cache or manifest for {fold}: {feature_path}")
    if not checkpoint_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Missing source-side B0 checkpoint for {fold}: {checkpoint_path}")
    manifest = _read_json(manifest_path)
    summary = _read_json(summary_path)
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Feature cache is not complete: {feature_path}")
    if manifest.get("model") != "Salesforce/moirai-moe-1.0-R-small":
        raise RuntimeError(f"Unexpected frozen backbone in {manifest_path}")
    if manifest.get("battery_lora") is not None or manifest.get("random_init_control") is not None:
        raise RuntimeError(f"Feature cache failed No-LoRA audit: {manifest_path}")
    if summary.get("test_status") != "sealed_not_evaluated" or summary.get("outer_test") != "sealed":
        raise RuntimeError(f"B0 checkpoint is not validation-only sealed: {summary_path}")

    data = np.load(feature_path, allow_pickle=False)
    required = {
        "split",
        "file_name",
        "cycle_attn_mask",
        "moirai_cycle_features",
        "soh_input",
        "soh_trajectory",
        "trajectory_mask",
        "canonical_dataset_id",
    }
    missing = sorted(required.difference(data.files))
    if missing:
        raise RuntimeError(f"{feature_path} missing keys: {missing}")
    split = data["split"].astype(str)
    split_counts = {name: int(np.sum(split == name)) for name in np.unique(split)}
    train_rows = np.flatnonzero(split == "train")
    val_rows = np.flatnonzero(split == "val")
    test_rows = np.flatnonzero(split == "test")
    source_rows = np.concatenate([train_rows, val_rows])
    source_train_mask = np.zeros(source_rows.size, dtype=bool)
    source_train_mask[: train_rows.size] = True
    source_val_mask = ~source_train_mask
    if np.intersect1d(source_rows, test_rows).size:
        raise RuntimeError("Source rows overlap outer-test rows")

    features = data["moirai_cycle_features"].astype(np.float32)
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    soh_input = data["soh_input"].astype(np.float32)
    trajectory = data["soh_trajectory"].astype(np.float32)
    trajectory_mask = data["trajectory_mask"].astype(bool)
    dataset = data["canonical_dataset_id"].astype(str)[source_rows]
    battery_id = np.asarray([str(value) for value in data["file_name"][source_rows]], dtype=str)

    # R0 uses only the visible prefix.  R1 uses only frozen Moirai tokens.
    visible = cycle_mask[source_rows, :K]
    anchor = soh_input[source_rows, K - 1]
    r0 = (soh_input[source_rows, :K] - anchor[:, None]) * visible
    moirai = features[source_rows, :K]
    r1_raw = (moirai * visible[..., None]).sum(axis=1) / np.maximum(visible.sum(axis=1, keepdims=True), 1)
    r1, pca_info = _fit_pca(r1_raw[source_train_mask], r1_raw, 128)

    torch_device = torch.device(device)
    torch.set_grad_enabled(False)
    model = _load_b0(checkpoint_path, features.shape[-1], torch_device)
    r2_chunks: list[np.ndarray] = []
    prediction_chunks: list[np.ndarray] = []
    for start in range(0, source_rows.size, batch_size):
        local = slice(start, min(source_rows.size, start + batch_size))
        rows = source_rows[local]
        feature_tensor = torch.from_numpy(features[rows, :K]).to(torch_device)
        mask_tensor = torch.from_numpy(cycle_mask[rows, :K]).to(torch_device)
        baseline_tensor = torch.from_numpy(soh_input[rows, K - 1]).to(torch_device)
        pooled = _predecoder_representation(model, feature_tensor, mask_tensor)
        prediction = model(feature_tensor, mask_tensor, trajectory_baseline=baseline_tensor)
        r2_chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
        prediction_chunks.append(prediction.detach().cpu().numpy().astype(np.float32))
    r2 = np.concatenate(r2_chunks, axis=0)
    predictions = np.concatenate(prediction_chunks, axis=0)

    future: list[np.ndarray] = []
    future_soh: list[np.ndarray] = []
    anchors: list[float] = []
    descriptors: list[dict[str, Any]] = []
    b0_val_mape = np.full(source_rows.size, np.nan, dtype=np.float64)
    for local_index, row in enumerate(source_rows.tolist()):
        curve, descriptor = _trajectory_and_descriptors(trajectory, trajectory_mask, soh_input, row)
        future.append(curve)
        valid = np.flatnonzero(trajectory_mask[row])
        valid = valid[valid >= K]
        future_soh.append(np.asarray(trajectory[row, valid], dtype=np.float32))
        anchors.append(float(soh_input[row, K - 1]))
        descriptors.append(descriptor)
        if source_val_mask[local_index]:
            valid = np.flatnonzero(trajectory_mask[row])
            valid = valid[valid >= K]
            target = trajectory[row, valid]
            pred = predictions[local_index, valid]
            b0_val_mape[local_index] = mape_percent(pred, target)

    return FoldData(
        fold=fold,
        feature_path=str(feature_path),
        feature_sha256=sha256(feature_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=sha256(checkpoint_path),
        source_rows=source_rows,
        train_mask=source_train_mask,
        val_mask=source_val_mask,
        dataset=dataset,
        battery_id=battery_id,
        representations={"R0": r0.astype(np.float32), "R1": r1, "R2": r2},
        future_trajectories=np.stack(future).astype(np.float32),
        future_soh=future_soh,
        anchors=np.asarray(anchors, dtype=np.float32),
        descriptors=descriptors,
        b0_val_mape=b0_val_mape,
        split_counts=split_counts,
        test_count=int(test_rows.size),
        pca_info=pca_info,
    )
