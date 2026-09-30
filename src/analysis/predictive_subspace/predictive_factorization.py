"""B5 P1 predictability-aligned functional factorization.

All fitting functions accept source-train arrays explicitly.  Validation
future labels are only passed to metric/diagnostic helpers after fitting and
are never used to update the predictive basis or coefficient predictor.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.target_geometry.geometry_metrics import fit_coefficients, trajectory_metrics  # noqa: E402
from src.models.pcsa_minimality_r4.model import MinimalAnchoredTrajectoryModel  # noqa: E402
from .spline_basis import build_cubic_spline_matrix  # noqa: E402
from .subspace_metrics import basis_smoothness, principal_angle_summary  # noqa: E402


K = 100
HMAX = 5000
RANK = 8
CONTROL_POINTS = 64
RIDGE = 1e-3
PREDICTIVE_STEPS = 800
PREDICTIVE_LR = 2e-2
ORTH_WEIGHT = 1e-3
SMOOTH_WEIGHT = 1e-4
W_L2_WEIGHT = 1e-4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _predecoder_representation(model: torch.nn.Module, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact B0 projection, 2-layer encoder, and masked mean pooling."""

    tokens = model.moirai_projection(features.float())
    tokens = tokens + model.cycle_position[:, : tokens.shape[1]]
    tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    tokens = model.temporal_encoder(tokens, src_key_padding_mask=~mask)
    tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
    denominator = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return tokens.sum(dim=1) / denominator.to(tokens)


def extract_b0_prefix_embeddings(
    feature_path: Path,
    checkpoint_path: Path,
    source_rows: np.ndarray,
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """Extract one frozen B0 pooled representation per source battery at K=100."""

    data = np.load(feature_path, allow_pickle=False)
    features = data["moirai_cycle_features"].astype(np.float32)
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    torch_device = torch.device(device)
    model = MinimalAnchoredTrajectoryModel(
        moirai_dim=int(features.shape[-1]),
        hidden_dim=128,
        horizon=HMAX,
        anchor_count=128,
        temporal_layers=2,
        n_heads=4,
        dropout=0.2,
    ).to(torch_device)
    state = torch.load(checkpoint_path, map_location=torch_device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(source_rows), batch_size):
            rows = source_rows[start : start + batch_size]
            x = torch.from_numpy(features[rows, :K]).to(torch_device)
            mask = torch.from_numpy(cycle_mask[rows, :K]).to(torch_device)
            chunks.append(_predecoder_representation(model, x, mask).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 128), dtype=np.float32)


def ridge_predictor(h_train: np.ndarray, targets: np.ndarray, ridge: float = RIDGE) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``c = h W + b`` with a fixed ridge penalty on W only."""

    h = np.asarray(h_train, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    design = np.concatenate([h, np.ones((h.shape[0], 1), dtype=np.float64)], axis=1)
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(ridge)
    penalty[-1, -1] = 0.0
    solution = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return solution[:-1].astype(np.float32), solution[-1].astype(np.float32)


def predict_coefficients(h: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (np.asarray(h, dtype=np.float32) @ np.asarray(weight, dtype=np.float32) + np.asarray(bias, dtype=np.float32)).astype(np.float32)


def _masked_mse_torch(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f32 = mask.to(dtype=torch.float32)
    return ((prediction.float() - target.float()).square() * mask_f32).sum() / mask_f32.sum().clamp_min(1.0)


def _oracle_coefficients(residual: np.ndarray, mask: np.ndarray, mean_residual: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return fit_coefficients(residual, mask, mean_residual, basis, ridge=1e-6).astype(np.float32)


def _project_basis_to_spline(b4_basis: np.ndarray, spline_matrix: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(spline_matrix.astype(np.float64), np.asarray(b4_basis, dtype=np.float64).T, rcond=None)
    return coefficients.T.astype(np.float32)


def _normalize_control_points(control_points: np.ndarray, spline_matrix: np.ndarray) -> np.ndarray:
    functions = control_points @ spline_matrix.T
    norms = np.linalg.norm(functions, axis=1, keepdims=True)
    return (control_points / np.maximum(norms, 1e-8)).astype(np.float32)


def make_init_control_points(
    b4_basis: np.ndarray,
    spline_matrix: np.ndarray,
    init_name: str,
    seed: int,
) -> np.ndarray:
    """Return one of the prompt-locked B4-projection/random spline inits."""

    if init_name == "init1_b4_projection":
        return _normalize_control_points(_project_basis_to_spline(b4_basis, spline_matrix), spline_matrix)
    if init_name != "init2_deterministic_random":
        raise ValueError(f"unknown init {init_name}")
    rng = np.random.default_rng(int(seed))
    raw = rng.normal(0.0, 1.0, size=(CONTROL_POINTS, RANK)).astype(np.float64)
    q, _ = np.linalg.qr(raw, mode="reduced")
    # Rows are deterministic, mutually orthogonal in control-point space;
    # normalize after evaluating the actual spline functions.
    return _normalize_control_points((q.T * 0.02).astype(np.float32), spline_matrix)


def _fit_predictor_initialization(
    h_train: np.ndarray,
    residual_train: np.ndarray,
    mask_train: np.ndarray,
    mean_residual: np.ndarray,
    initial_basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    oracle = _oracle_coefficients(residual_train, mask_train, mean_residual, initial_basis)
    return ridge_predictor(h_train, oracle, ridge=RIDGE)


def fit_predictive_subspace(
    h_train: np.ndarray,
    residual_train: np.ndarray,
    mask_train: np.ndarray,
    mean_residual: np.ndarray,
    b4_basis: np.ndarray,
    *,
    init_name: str,
    seed: int,
    steps: int = PREDICTIVE_STEPS,
    learning_rate: float = PREDICTIVE_LR,
    device: str = "cpu",
) -> dict[str, Any]:
    """Jointly optimize W, b, and spline control points on source-train only."""

    spline_matrix_np = build_cubic_spline_matrix(HMAX, CONTROL_POINTS)
    controls_np = make_init_control_points(b4_basis, spline_matrix_np, init_name, seed)
    initial_basis = controls_np @ spline_matrix_np.T
    weight_np, bias_np = _fit_predictor_initialization(h_train, residual_train, mask_train, mean_residual, initial_basis)

    torch_device = torch.device(device)
    spline_matrix = torch.from_numpy(spline_matrix_np).to(torch_device)
    h = torch.from_numpy(np.asarray(h_train, dtype=np.float32)).to(torch_device)
    target = torch.from_numpy(np.asarray(residual_train, dtype=np.float32)).to(torch_device)
    mask = torch.from_numpy(np.asarray(mask_train, dtype=bool)).to(torch_device)
    mean = torch.from_numpy(np.asarray(mean_residual, dtype=np.float32)).to(torch_device)
    weight = torch.nn.Parameter(torch.from_numpy(weight_np.copy()).to(torch_device))
    bias = torch.nn.Parameter(torch.from_numpy(bias_np.copy()).to(torch_device))
    controls = torch.nn.Parameter(torch.from_numpy(controls_np.copy()).to(torch_device))
    optimizer = torch.optim.Adam([weight, bias, controls], lr=float(learning_rate))
    d2 = torch.zeros(HMAX - 2, HMAX, dtype=torch.float32, device=torch_device)
    rows = torch.arange(HMAX - 2, device=torch_device)
    d2[rows, rows] = 1.0
    d2[rows, rows + 1] = -2.0
    d2[rows, rows + 2] = 1.0

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    for step in range(1, int(steps) + 1):
        optimizer.zero_grad(set_to_none=True)
        basis = controls @ spline_matrix.T
        coefficients = h @ weight + bias
        prediction = mean.unsqueeze(0) + coefficients @ basis
        pred_loss = _masked_mse_torch(prediction, target, mask)
        gram = basis @ basis.T
        orth_loss = (gram - torch.eye(RANK, dtype=torch.float32, device=torch_device)).square().sum()
        smooth_loss = (basis @ d2.T).square().mean()
        w_l2 = weight.square().mean()
        loss = pred_loss + ORTH_WEIGHT * orth_loss + SMOOTH_WEIGHT * smooth_loss + W_L2_WEIGHT * w_l2
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{init_name} produced non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([weight, bias, controls], max_norm=10.0)
        optimizer.step()
        scalar = float(loss.detach().cpu())
        if scalar < best_loss:
            best_loss = scalar
            best_state = {"weight": weight.detach().clone(), "bias": bias.detach().clone(), "controls": controls.detach().clone()}
        if step == 1 or step % 100 == 0 or step == steps:
            history.append({"step": float(step), "loss": scalar, "pred_loss": float(pred_loss.detach().cpu()), "orth_loss": float(orth_loss.detach().cpu()), "smooth_loss": float(smooth_loss.detach().cpu())})
    if best_state is None:
        raise RuntimeError("predictive subspace optimizer did not produce a state")
    weight = best_state["weight"]
    bias = best_state["bias"]
    controls = best_state["controls"]
    basis = (controls @ spline_matrix.T).detach().cpu().numpy().astype(np.float32)
    weight_np = weight.detach().cpu().numpy().astype(np.float32)
    bias_np = bias.detach().cpu().numpy().astype(np.float32)
    return {
        "init_name": init_name,
        "controls": controls.detach().cpu().numpy().astype(np.float32),
        "basis": basis,
        "weight": weight_np,
        "bias": bias_np,
        "history": history,
        "best_loss": best_loss,
        "config": {
            "rank": RANK,
            "control_points": CONTROL_POINTS,
            "steps": int(steps),
            "learning_rate": float(learning_rate),
            "ridge": RIDGE,
            "orth_weight": ORTH_WEIGHT,
            "smooth_weight": SMOOTH_WEIGHT,
            "w_l2_weight": W_L2_WEIGHT,
            "basis_parameterization": "fixed_absolute_horizon_cubic_bspline",
        },
    }


def score_predictions(
    residual: np.ndarray,
    trajectory: np.ndarray,
    mask: np.ndarray,
    anchor: np.ndarray,
    mean_residual: np.ndarray,
    basis: np.ndarray,
    coefficients: np.ndarray,
) -> dict[str, Any]:
    prediction = anchor[:, None] + mean_residual[None, :] + coefficients @ basis
    metrics = trajectory_metrics(trajectory, prediction, mask)
    return {"metrics": metrics, "prediction": prediction.astype(np.float32)}


def coefficient_diagnostics(
    predicted: np.ndarray,
    residual: np.ndarray,
    mask: np.ndarray,
    mean_residual: np.ndarray,
    basis: np.ndarray,
) -> dict[str, Any]:
    oracle = _oracle_coefficients(residual, mask, mean_residual, basis)
    pearson: list[float] = []
    spearman: list[float] = []
    for index in range(RANK):
        if np.std(predicted[:, index]) == 0 or np.std(oracle[:, index]) == 0:
            pearson.append(float("nan"))
            spearman.append(float("nan"))
        else:
            pearson.append(float(pearsonr(predicted[:, index], oracle[:, index]).statistic))
            spearman.append(float(spearmanr(predicted[:, index], oracle[:, index]).statistic))
    return {
        "oracle_coefficients": oracle,
        "pearson_by_coefficient": pearson,
        "spearman_by_coefficient": spearman,
        "predictable_coefficient_count_pearson_ge_0_3": int(sum(np.isfinite(pearson) & (np.asarray(pearson) >= 0.3))),
        "predictable_coefficient_count_spearman_ge_0_3": int(sum(np.isfinite(spearman) & (np.asarray(spearman) >= 0.3))),
    }


def summarize_subspace(b4_basis: np.ndarray, predictive_basis: np.ndarray) -> dict[str, Any]:
    return {
        **principal_angle_summary(b4_basis, predictive_basis),
        "b4_smoothness": basis_smoothness(b4_basis),
        "predictive_smoothness": basis_smoothness(predictive_basis),
    }
