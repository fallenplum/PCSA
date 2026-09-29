from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter  # noqa: E402


FEATURE_PATH = (
    PROJECT_ROOT
    / "experiments/moirai_battery_pretrain_v1"
    / "seed2021_moirai_cycle_features.npz"
)
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments/moirai_battery_adapter_v1/frozen_probe_seed2021"
)


class PrefixDataset(Dataset):
    def __init__(
        self,
        battery_indices: np.ndarray,
        moirai_features: np.ndarray,
        physical_features: np.ndarray,
        cycle_mask: np.ndarray,
        trajectory: np.ndarray,
        trajectory_mask: np.ndarray,
        family_id: np.ndarray,
        soh_baseline: np.ndarray,
    ) -> None:
        self.battery_indices = battery_indices
        self.moirai_features = moirai_features
        self.physical_features = physical_features
        self.cycle_mask = cycle_mask
        self.trajectory = trajectory
        self.trajectory_mask = trajectory_mask
        self.family_id = family_id
        self.soh_baseline = soh_baseline

    def __len__(self) -> int:
        return len(self.battery_indices) * 100

    def __getitem__(self, index: int):
        local_battery = index // 100
        context = index % 100 + 1
        battery = int(self.battery_indices[local_battery])
        prefix_mask = self.cycle_mask[battery].copy()
        prefix_mask[context:] = False
        stored_target_mask = self.trajectory_mask[battery]
        valid_target_indices = np.flatnonzero(stored_target_mask)
        if not len(valid_target_indices):
            raise ValueError(f"Battery {battery} has no valid trajectory target")
        eol_cycle = int(valid_target_indices[-1]) + 1
        target_mask = np.zeros_like(stored_target_mask)
        target_mask[context:eol_cycle] = True
        return (
            torch.from_numpy(self.moirai_features[battery]),
            torch.from_numpy(self.physical_features[battery]),
            torch.from_numpy(prefix_mask),
            torch.from_numpy(self.trajectory[battery]),
            torch.from_numpy(target_mask),
            torch.tensor(self.family_id[battery], dtype=torch.long),
            torch.tensor(
                self.soh_baseline[battery, context - 1],
                dtype=torch.float32,
            ),
        )


class FingerprintPrefixDataset(PrefixDataset):
    """Prefix dataset that appends the exact local sample index to each item.

    The index is used only by the reproducibility gate.  The ordinary probe
    path keeps the original seven-tensor batch contract unchanged.
    """

    def __getitem__(self, index: int):
        return (*super().__getitem__(index), torch.tensor(index, dtype=torch.long))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", default=str(FEATURE_PATH))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--anchor-count", type=int, default=128)
    parser.add_argument("--temporal-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--selection-metric",
        choices=(
            "mape_percent",
            "family_macro_mape_percent",
            "context_100_mape_percent",
        ),
        default="mape_percent",
    )
    parser.add_argument(
        "--trajectory-baseline",
        choices=("none", "last_soh", "train_mean"),
        default="none",
    )
    parser.add_argument(
        "--adapter-variant",
        choices=(
            "legacy",
            "feature_matched_generic",
            "stage_conditioned",
            "stage_conditioned_summary",
            "stage_conditioned_pattern",
            "stage_conditioned_prototype",
        ),
        default="legacy",
    )
    parser.add_argument(
        "--trajectory-decoder",
        choices=(
            "anchor_mlp",
            "future_query",
            "shape_scale",
            "dual_coordinate",
        ),
        default="anchor_mlp",
    )
    parser.add_argument("--trajectory-decoder-layers", type=int, default=2)
    parser.add_argument(
        "--functional-ablation",
        choices=(
            "none",
            "no_pattern",
            "no_stage",
            "absolute_only",
            "relative_only",
            "no_anchor",
        ),
        default="none",
    )
    parser.add_argument(
        "--pattern-mode",
        choices=("on", "off"),
        default="on",
        help="Whether visible-prefix pattern enters conditioned state and fusion.",
    )
    parser.add_argument(
        "--state-modulation-scope",
        choices=("none", "attention", "ffn", "both"),
        default="both",
    )
    parser.add_argument(
        "--use-state-summary",
        dest="use_state_summary",
        action="store_true",
        help="Enable the state-summary fusion branch.",
    )
    parser.add_argument(
        "--no-state-summary",
        dest="use_state_summary",
        action="store_false",
        help="Bypass the state-summary fusion branch while retaining its slot.",
    )
    parser.set_defaults(use_state_summary=None)
    parser.add_argument(
        "--state-feature-mask",
        default="1,1,1,1,1,1,1,1,1,1,1",
        help="Comma-separated 11D boolean mask (0/1).",
    )
    parser.add_argument(
        "--state-mode",
        choices=("true", "off", "mean", "shuffled"),
        default="true",
    )
    parser.add_argument(
        "--state-summary-mode",
        choices=("true", "off", "mean", "shuffled"),
        default=None,
    )
    parser.add_argument(
        "--no-state-summary-slot",
        action="store_true",
        help="Remove the summary token slot; use for the primary no-summary comparison.",
    )
    parser.add_argument(
        "--stage-pooling",
        choices=("pyramid", "mean"),
        default="pyramid",
        help="Stage token aggregation used by the adapter.",
    )
    parser.add_argument(
        "--latent-delta-mode",
        choices=("absolute", "first", "previous", "both"),
        default="both",
        help="Latent token construction audited by the F9 exploratory branch.",
    )
    parser.add_argument(
        "--first-delta-mode",
        choices=(
            "true",
            "train_mean",
            "zero",
            "global_mean",
            "time_permuted_mean",
            "aligned_frozen_mean",
        ),
        default="true",
        help="Cumulative latent delta source for the matched R5 audit.",
    )
    parser.add_argument(
        "--previous-delta-mode",
        choices=(
            "true",
            "train_mean",
            "zero",
            "global_mean",
            "time_permuted_mean",
            "aligned_frozen_mean",
        ),
        default="true",
        help="Local latent delta source for the matched R5 audit.",
    )
    parser.add_argument("--eol-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--token-normalization",
        choices=("none", "prefix_revin"),
        default="none",
    )
    parser.add_argument("--descriptor-loss-weight", type=float, default=0.0)
    parser.add_argument("--prototype-loss-weight", type=float, default=0.0)
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--base-learning-rate-scale", type=float, default=1.0)
    parser.add_argument("--prototype-warmup-epochs", type=int, default=0)
    parser.add_argument("--base-anchor-weight", type=float, default=0.0)
    parser.add_argument(
        "--family-loss-mode",
        choices=("micro", "group_dro"),
        default="micro",
    )
    parser.add_argument("--group-dro-eta", type=float, default=0.2)
    parser.add_argument(
        "--split-override-path",
        default="",
        help=(
            "Optional JSON containing train_indices, val_indices, and "
            "test_indices. Used for battery-exclusive cross-fitting."
        ),
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not evaluate the test split; use while the outer split is sealed.",
    )
    parser.add_argument(
        "--training-fingerprint-path",
        default="",
        help="Write the R1 training fingerprint JSON to this path.",
    )
    parser.add_argument(
        "--deterministic-strict",
        action="store_true",
        help="Enable the prompt-defined strict deterministic CUDA mode.",
    )
    parser.add_argument(
        "--amp",
        choices=("on", "off"),
        default="on",
        help="Enable CUDA autocast/GradScaler (the historical default is on).",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    header = f"{array.dtype.str}|{array.shape}".encode("utf-8")
    return sha256_bytes(header + b"\0" + array.tobytes())


def combined_tensor_sha256(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(bytes.fromhex(tensor_sha256(value)))
    return digest.hexdigest()


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        array = tensor.numpy()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(array.dtype.str).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


def model_state_sha256(model: nn.Module, trainable_only: bool = False) -> str:
    state: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        state[name] = parameter
    return state_dict_sha256(state)


def configure_deterministic_strict() -> None:
    """Apply R2 strict settings before the first CUDA operation.

    There is deliberately no fallback: an unsupported deterministic operation
    must fail loudly and be recorded by the outer runner.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def runtime_fingerprint(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    cuda = torch.cuda
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": bool(cuda.is_available()),
        "gpu_name": cuda.get_device_name(0) if cuda.is_available() else None,
        "gpu_count": int(cuda.device_count()),
        "device": str(device),
        "driver_version": getattr(cuda, "get_device_capability", lambda *_: None)(0)
        if cuda.is_available()
        else None,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_strict": bool(args.deterministic_strict),
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_matmul_allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        "amp": args.amp,
    }


def source_train_state_profile(
    model: MoiraiBatteryAdapter,
    physical: np.ndarray,
    cycle_mask: np.ndarray,
    train_indices: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Build [K, t, 11] profiles from source-train visible prefixes only."""
    with torch.no_grad():
        physical_tensor = torch.from_numpy(physical[train_indices]).to(device)
        mask_tensor = torch.from_numpy(cycle_mask[train_indices]).to(device)
        profiles = []
        for context in range(1, physical_tensor.shape[1] + 1):
            visible = mask_tensor.clone()
            visible[:, context:] = False
            states = model.degradation_state(physical_tensor, visible)
            weights = visible.unsqueeze(-1).to(states)
            profiles.append(
                states.mul(weights).sum(dim=0)
                / weights.sum(dim=0).clamp_min(1.0)
            )
    return torch.stack(profiles, dim=0)


def source_train_latent_delta_profiles(
    model: MoiraiBatteryAdapter,
    moirai_features: np.ndarray,
    cycle_mask: np.ndarray,
    train_indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [K, t, hidden] mean delta controls from source-train batteries.

    The latent token is the frozen-backbone projection used by the structural
    NoExplicitODS reference. Profiles are recomputed from source-train-only
    batteries whenever the trainable projection changes (once per epoch).
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        tokens = model.moirai_projection(
            torch.from_numpy(moirai_features[train_indices]).to(device).float()
        )
        masks = torch.from_numpy(cycle_mask[train_indices]).to(device).bool()
        tokens = tokens.masked_fill(~masks.unsqueeze(-1), 0.0)
        first = tokens[:, :1].expand_as(tokens)
        previous = torch.cat([tokens[:, :1], tokens[:, :-1]], dim=1)
        first_delta = tokens - first
        previous_delta = tokens - previous
        profiles_first = []
        profiles_previous = []
        positions = torch.arange(tokens.shape[1], device=device).view(1, -1)
        for context in range(1, tokens.shape[1] + 1):
            visible = masks & (positions < context)
            weights = visible.unsqueeze(-1).to(tokens)
            profiles_first.append(
                first_delta.mul(weights).sum(dim=0)
                / weights.sum(dim=0).clamp_min(1.0)
            )
            profiles_previous.append(
                previous_delta.mul(weights).sum(dim=0)
                / weights.sum(dim=0).clamp_min(1.0)
            )
        first_profile = torch.stack(profiles_first, dim=0).detach().cpu()
        previous_profile = torch.stack(profiles_previous, dim=0).detach().cpu()
    model.train(was_training)
    return first_profile, previous_profile


def population_profile_control(
    profile: torch.Tensor,
    mode: str,
    *,
    permutation_seed: int = 20260928,
) -> torch.Tensor:
    """Apply an R3 population-profile control without changing tensor width.

    ``profile`` is the source-train-only aligned [K, T, H] control.  Every
    control keeps the exact [K, T, H] shape used by the 384-wide projection.
    The permutation is deterministic and shared by cumulative/local profiles.
    """
    if mode in {"train_mean", "aligned_frozen_mean"}:
        return profile
    if mode == "zero":
        return torch.zeros_like(profile)
    if mode == "global_mean":
        positions = torch.arange(profile.shape[1], device=profile.device)
        contexts = torch.arange(profile.shape[0], device=profile.device)
        visible = positions.unsqueeze(0) <= contexts.unsqueeze(1)
        values = profile[visible]
        mean = values.mean(dim=0)
        return mean.view(1, 1, -1).expand_as(profile).clone()
    if mode == "time_permuted_mean":
        result = profile.detach().clone().cpu()
        generator = np.random.default_rng(permutation_seed)
        for context in range(result.shape[0]):
            permutation = generator.permutation(context + 1)
            result[context, : context + 1] = result[context, permutation]
        return result.to(profile.device)
    raise ValueError(f"Unknown population profile mode: {mode}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    # Accumulate in float32 even when AMP autocast is active.  With the
    # R4 batch/horizon (512 x 5000), a float16 mask sum exceeds 65504 and
    # becomes inf, which silently turns a finite loss into zero.
    squared = (prediction.float() - target.float()).square()
    mask_f32 = mask.to(dtype=torch.float32)
    return (squared * mask_f32).sum() / mask_f32.sum().clamp_min(1.0)


def per_sample_masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    squared = (prediction.float() - target.float()).square()
    mask_f32 = mask.to(dtype=torch.float32)
    return (squared * mask_f32).sum(dim=1) / mask_f32.sum(dim=1).clamp_min(1.0)


def target_eol_from_mask(mask: torch.Tensor) -> torch.Tensor:
    indices = torch.arange(mask.shape[1], device=mask.device)
    return (mask.long() * indices.unsqueeze(0)).amax(dim=1).float() + 1.0


def trajectory_descriptor_targets(
    trajectory: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    eol = target_eol_from_mask(mask)
    relative_positions = trajectory.new_tensor([0.25, 0.50, 0.75])
    sample_indices = torch.floor(
        (eol.unsqueeze(1) - 1.0) * relative_positions
    ).long()
    shape_values = trajectory.gather(1, sample_indices)
    log_life = torch.log1p(eol) / math.log1p(5000.0)
    return torch.cat([log_life.unsqueeze(1), shape_values], dim=1)


def prototype_stage_targets(
    trajectory: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    eol = target_eol_from_mask(mask)
    relative_positions = trajectory.new_tensor(
        [0.05, 0.25, 0.50, 0.75, 0.95]
    )
    sample_indices = torch.floor(
        (eol.unsqueeze(1) - 1.0) * relative_positions
    ).long()
    return trajectory.gather(1, sample_indices), mask.any(dim=1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    include_context_metrics: bool = False,
    amp_enabled: bool | None = None,
) -> dict[str, float]:
    model.eval()
    normalized_squared_sum = 0.0
    absolute_sum = 0.0
    squared_sum = 0.0
    percentage_sum = 0.0
    count = 0
    family_percentage_sum: dict[int, float] = {}
    family_count: dict[int, int] = {}
    context_percentage_sum: dict[int, float] = {}
    context_count: dict[int, int] = {}
    family_gate_sum: dict[int, float] = {}
    family_gate_count: dict[int, int] = {}
    context_gate_sum: dict[int, float] = {}
    context_gate_count: dict[int, int] = {}
    eol_absolute_sum = 0.0
    eol_count = 0
    coordinate_gate_sum = 0.0
    coordinate_gate_count = 0
    prototype_gate_sum = 0.0
    prototype_gate_count = 0
    prototype_attention_entropy_sum = 0.0
    prototype_attention_entropy_count = 0
    fusion_gate_sum = 0.0
    fusion_gate_count = 0
    fusion_residual_absolute_sum = 0.0
    fusion_residual_count = 0
    with torch.no_grad():
        for (
            moirai,
            physical,
            cycle_mask,
            target,
            target_mask,
            family_id,
            trajectory_baseline,
        ) in loader:
            moirai = moirai.to(device, non_blocking=True)
            physical = physical.to(device, non_blocking=True)
            cycle_mask = cycle_mask.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            trajectory_baseline = trajectory_baseline.to(
                device,
                non_blocking=True,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda" if amp_enabled is None else amp_enabled),
            ):
                prediction = model(
                    moirai,
                    physical,
                    cycle_mask,
                    trajectory_baseline=(
                        trajectory_baseline
                        if getattr(model, "use_trajectory_baseline", False)
                        else None
                    ),
                )
            valid_prediction = prediction[target_mask].float()
            valid_target = target[target_mask].float()
            difference = (valid_prediction - valid_target) * 0.2
            target_real = valid_target * 0.2 + 0.8
            full_difference = (
                prediction.float() - target.float()
            ) * 0.2
            full_target_real = target.float() * 0.2 + 0.8
            normalized_squared_sum += float(
                (valid_prediction - valid_target).square().sum()
            )
            absolute_sum += float(difference.abs().sum())
            squared_sum += float(difference.square().sum())
            percentage_sum += float(
                (difference.abs() / target_real.clamp_min(0.01)).sum()
            )
            count += valid_target.numel()
            if getattr(model, "last_life_prediction", None) is not None:
                target_eol = target_eol_from_mask(target_mask)
                eol_absolute_sum += float(
                    (model.last_life_prediction.float() - target_eol)
                    .abs()
                    .sum()
                )
                eol_count += len(target_eol)
            coordinate_gate = getattr(model, "last_coordinate_gate", None)
            if coordinate_gate is not None:
                gate_values = coordinate_gate[target_mask]
                coordinate_gate_sum += float(gate_values.float().sum())
                coordinate_gate_count += gate_values.numel()
            prototype_gate = getattr(model, "last_prototype_gate", None)
            if prototype_gate is not None:
                prototype_gate_sum += float(prototype_gate.float().sum())
                prototype_gate_count += prototype_gate.numel()
            prototype_attention = getattr(
                model,
                "last_prototype_attention",
                None,
            )
            if prototype_attention is not None:
                probability = prototype_attention.float().clamp_min(1e-8)
                entropy = -(probability * probability.log()).sum(dim=-1)
                normalizer = math.log(max(2, probability.shape[-1]))
                prototype_attention_entropy_sum += float(
                    (entropy / normalizer).sum()
                )
                prototype_attention_entropy_count += entropy.numel()
            fusion_gate = getattr(model, "last_fusion_gate", None)
            if fusion_gate is not None:
                fusion_gate_sum += float(fusion_gate.float().sum())
                fusion_gate_count += fusion_gate.numel()
            fusion_residual = getattr(model, "last_fusion_residual", None)
            if fusion_residual is not None:
                residual_values = fusion_residual[target_mask]
                fusion_residual_absolute_sum += float(
                    residual_values.float().abs().sum()
                )
                fusion_residual_count += residual_values.numel()
            batch_percentage = (
                full_difference.abs()
                / full_target_real.clamp_min(0.01)
            )
            for family in family_id.unique():
                family_value = int(family)
                sample_mask = family_id == family
                family_target_mask = target_mask[sample_mask]
                values = batch_percentage[sample_mask][family_target_mask]
                family_percentage_sum[family_value] = (
                    family_percentage_sum.get(family_value, 0.0)
                    + float(values.sum())
                )
                family_count[family_value] = (
                    family_count.get(family_value, 0) + values.numel()
                )
                if include_context_metrics and coordinate_gate is not None:
                    gate_values = coordinate_gate[sample_mask][
                        family_target_mask
                    ]
                    family_gate_sum[family_value] = (
                        family_gate_sum.get(family_value, 0.0)
                        + float(gate_values.float().sum())
                    )
                    family_gate_count[family_value] = (
                        family_gate_count.get(family_value, 0)
                        + gate_values.numel()
                    )
            if include_context_metrics:
                context_cycle = target_mask.float().argmax(dim=1)
                for context in context_cycle.unique():
                    context_value = int(context)
                    sample_mask = context_cycle == context
                    context_target_mask = target_mask[sample_mask]
                    values = batch_percentage[sample_mask][
                        context_target_mask
                    ]
                    context_percentage_sum[context_value] = (
                        context_percentage_sum.get(context_value, 0.0)
                        + float(values.sum())
                    )
                    context_count[context_value] = (
                        context_count.get(context_value, 0) + values.numel()
                    )
                    if coordinate_gate is not None:
                        gate_values = coordinate_gate[sample_mask][
                            context_target_mask
                        ]
                        context_gate_sum[context_value] = (
                            context_gate_sum.get(context_value, 0.0)
                            + float(gate_values.float().sum())
                        )
                        context_gate_count[context_value] = (
                            context_gate_count.get(context_value, 0)
                            + gate_values.numel()
                        )
    family_mapes = [
        100.0 * family_percentage_sum[family] / family_count[family]
        for family in family_count
        if family_count[family] > 0
    ]
    metrics = {
        "loss": normalized_squared_sum / max(1, count),
        "mape_percent": 100.0 * percentage_sum / max(1, count),
        "family_macro_mape_percent": float(np.mean(family_mapes)),
        "mae": absolute_sum / max(1, count),
        "rmse": math.sqrt(squared_sum / max(1, count)),
    }
    for family, family_count_value in family_count.items():
        metrics[f"family_{family}_mape_percent"] = (
            100.0
            * family_percentage_sum[family]
            / max(1, family_count_value)
        )
    for context, context_count_value in context_count.items():
        metrics[f"context_{context}_mape_percent"] = (
            100.0
            * context_percentage_sum[context]
            / max(1, context_count_value)
        )
    for family, family_gate_count_value in family_gate_count.items():
        metrics[f"family_{family}_coordinate_residual_gate_mean"] = (
            family_gate_sum[family] / max(1, family_gate_count_value)
        )
    for context, context_gate_count_value in context_gate_count.items():
        metrics[f"context_{context}_coordinate_residual_gate_mean"] = (
            context_gate_sum[context] / max(1, context_gate_count_value)
        )
    if eol_count:
        metrics["eol_mae_cycles"] = eol_absolute_sum / eol_count
    if coordinate_gate_count:
        metrics["coordinate_residual_gate_mean"] = (
            coordinate_gate_sum / coordinate_gate_count
        )
    if prototype_gate_count:
        metrics["prototype_residual_gate_mean"] = (
            prototype_gate_sum / prototype_gate_count
        )
    if prototype_attention_entropy_count:
        metrics["prototype_attention_normalized_entropy"] = (
            prototype_attention_entropy_sum
            / prototype_attention_entropy_count
        )
    if fusion_gate_count:
        metrics["fusion_gate_mean"] = fusion_gate_sum / fusion_gate_count
    if fusion_residual_count:
        metrics["fusion_residual_abs_mean"] = (
            fusion_residual_absolute_sum / fusion_residual_count
        )
    return metrics


def main() -> int:
    args = parse_args()
    if args.deterministic_strict:
        configure_deterministic_strict()
    state_feature_mask = tuple(
        bool(int(value)) for value in args.state_feature_mask.split(",")
    )
    if len(state_feature_mask) != 11:
        raise ValueError("--state-feature-mask must contain 11 comma-separated values")
    set_seed(args.seed)
    feature_path = Path(args.feature_path)
    if not feature_path.is_absolute():
        feature_path = PROJECT_ROOT / feature_path
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    fingerprint_path = (
        Path(args.training_fingerprint_path)
        if args.training_fingerprint_path
        else None
    )
    if fingerprint_path is not None and not fingerprint_path.is_absolute():
        fingerprint_path = PROJECT_ROOT / fingerprint_path
    if fingerprint_path is not None:
        fingerprint_path.parent.mkdir(parents=True, exist_ok=True)
    fingerprinting = fingerprint_path is not None
    data = np.load(feature_path, allow_pickle=False)
    feature_key = (
        "backbone_cycle_features"
        if "backbone_cycle_features" in data.files
        else "moirai_cycle_features"
    )
    backbone_name = (
        str(data["backbone_name"].item())
        if "backbone_name" in data.files
        else "moirai-moe"
    )
    backbone_parameters = (
        int(data["backbone_parameters"].item())
        if "backbone_parameters" in data.files
        else 117025800
    )
    split = data["split"]
    family_names = (
        data["canonical_dataset_id"].astype(str)
        if "canonical_dataset_id" in data.files
        else np.asarray([name.split("_", 1)[0] for name in data["file_name"]])
    )
    unique_families = sorted(set(family_names.tolist()))
    family_to_id = {
        family: index for index, family in enumerate(unique_families)
    }
    family_id = np.asarray(
        [family_to_id[family] for family in family_names],
        dtype=np.int64,
    )
    split_override_path = (
        Path(args.split_override_path) if args.split_override_path else None
    )
    split_override: dict[str, Any] | None = None
    if split_override_path is not None:
        if not split_override_path.is_absolute():
            split_override_path = PROJECT_ROOT / split_override_path
        split_override = json.loads(
            split_override_path.read_text(encoding="utf-8-sig")
        )
        train_indices = np.asarray(
            split_override["train_indices"], dtype=np.int64
        )
        val_indices = np.asarray(
            split_override["val_indices"], dtype=np.int64
        )
        test_indices = np.asarray(
            split_override["test_indices"], dtype=np.int64
        )
        selected = np.concatenate(
            [train_indices, val_indices, test_indices]
        )
        if (
            len(np.unique(selected)) != len(selected)
            or selected.min(initial=0) < 0
            or selected.max(initial=0) >= len(split)
        ):
            raise ValueError(
                "Split override indices must be unique, disjoint, and in range"
            )
        if not all(split[index] == "train" for index in selected):
            raise ValueError(
                "Cross-fit split override may only use base training batteries"
            )
    else:
        train_indices = np.flatnonzero(split == "train")
        val_indices = np.flatnonzero(split == "val")
        test_indices = np.flatnonzero(split == "test")
    moirai_features = data[feature_key]
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    raw_physical = np.concatenate(
        [
            data["soh_input"][..., None],
            data["cycle_features"],
        ],
        axis=-1,
    ).astype(np.float32)
    soh_baseline = raw_physical[..., 0].copy()
    soh_baseline_profile: np.ndarray | None = None
    if args.trajectory_baseline == "train_mean":
        train_mask = cycle_mask[train_indices]
        train_soh = raw_physical[train_indices, :, 0]
        train_weights = train_mask.astype(np.float32)
        soh_baseline_profile = (
            (train_soh * train_weights).sum(axis=0)
            / train_weights.sum(axis=0).clip(min=1.0)
        ).astype(np.float32)
        soh_baseline = np.broadcast_to(
            soh_baseline_profile[None, :],
            raw_physical[..., 0].shape,
        ).copy()
    train_valid = raw_physical[train_indices][cycle_mask[train_indices]]
    physical_mean = train_valid.mean(axis=0)
    physical_std = train_valid.std(axis=0)
    physical_std[physical_std < 1e-6] = 1.0
    physical = (raw_physical - physical_mean) / physical_std
    physical[~cycle_mask] = 0.0

    dataset_args = (
        moirai_features,
        physical,
        cycle_mask,
        data["soh_trajectory"],
        data["trajectory_mask"].astype(bool),
        family_id,
        soh_baseline,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_dataset_class = (
        FingerprintPrefixDataset if fingerprinting else PrefixDataset
    )
    loaders = {
        "train": DataLoader(
            train_dataset_class(train_indices, *dataset_args),
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        ),
        "val": DataLoader(
            PrefixDataset(val_indices, *dataset_args),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        ),
        "test": DataLoader(
            PrefixDataset(test_indices, *dataset_args),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        ),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoiraiBatteryAdapter(
        moirai_dim=moirai_features.shape[-1],
        physical_dim=physical.shape[-1],
        hidden_dim=args.hidden_dim,
        horizon=5000,
        anchor_count=args.anchor_count,
        pyramid_bins=(1, 4, 8),
        temporal_layers=args.temporal_layers,
        n_heads=4,
        dropout=args.dropout,
        residual_zero_init=args.trajectory_baseline != "none",
        adapter_variant=args.adapter_variant,
        trajectory_decoder=args.trajectory_decoder,
        trajectory_decoder_layers=args.trajectory_decoder_layers,
        token_normalization=args.token_normalization,
        descriptor_auxiliary=args.descriptor_loss_weight > 0.0,
        pattern_mode=args.pattern_mode,
        state_modulation_scope=args.state_modulation_scope,
        use_state_summary=args.use_state_summary,
        state_feature_mask=state_feature_mask,
        state_mode=args.state_mode,
        state_summary_mode=args.state_summary_mode,
        state_summary_slot=(False if args.no_state_summary_slot else None),
        stage_pooling=args.stage_pooling,
        latent_delta_mode=args.latent_delta_mode,
        first_delta_mode=args.first_delta_mode,
        previous_delta_mode=args.previous_delta_mode,
    ).to(device)
    latent_delta_profile_updates = 0
    latent_delta_profile_hashes: dict[str, str | None] = {
        "first": None,
        "previous": None,
    }

    population_modes = {
        "train_mean",
        "zero",
        "global_mean",
        "time_permuted_mean",
        "aligned_frozen_mean",
    }

    def refresh_latent_delta_profiles() -> None:
        nonlocal latent_delta_profile_updates
        if args.latent_delta_mode not in {"first", "previous", "both"}:
            return
        if (
            args.first_delta_mode not in population_modes
            and args.previous_delta_mode not in population_modes
        ):
            return
        if (
            latent_delta_profile_updates > 0
            and args.first_delta_mode == "aligned_frozen_mean"
            and args.previous_delta_mode == "aligned_frozen_mean"
        ):
            return
        first_profile, previous_profile = source_train_latent_delta_profiles(
            model,
            moirai_features,
            cycle_mask,
            train_indices,
            device,
        )
        first_profile = population_profile_control(first_profile, args.first_delta_mode)
        previous_profile = population_profile_control(previous_profile, args.previous_delta_mode)
        model.set_latent_delta_profiles(first_profile, previous_profile)
        latent_delta_profile_updates += 1
        if args.first_delta_mode in population_modes:
            latent_delta_profile_hashes["first"] = tensor_sha256(first_profile)
        if args.previous_delta_mode in population_modes:
            latent_delta_profile_hashes["previous"] = tensor_sha256(previous_profile)
    if args.state_mode == "mean" or args.state_summary_mode == "mean":
        model.set_state_profile(
            source_train_state_profile(
                model,
                physical,
                cycle_mask,
                train_indices,
                device,
            )
        )
    init_checkpoint = Path(args.init_checkpoint) if args.init_checkpoint else None
    if init_checkpoint is not None:
        if not init_checkpoint.is_absolute():
            init_checkpoint = PROJECT_ROOT / init_checkpoint
        incompatible = model.load_state_dict(
            torch.load(
                init_checkpoint,
                map_location=device,
                weights_only=True,
            ),
            strict=False,
        )
        unexpected = list(incompatible.unexpected_keys)
        missing = list(incompatible.missing_keys)
        if unexpected:
            raise RuntimeError(
                f"Unexpected warm-start keys: {unexpected[:10]}"
            )
        if any(
            not key.startswith("prototype_query.")
            for key in missing
        ):
            raise RuntimeError(
                f"Non-prototype warm-start keys are missing: {missing[:10]}"
            )
    model.configure_functional_ablation(args.functional_ablation)
    frozen_parameter_names = {
        name for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    model.use_trajectory_baseline = (
        args.trajectory_baseline == "last_soh"
        or args.trajectory_decoder == "dual_coordinate"
    )
    prototype_parameters = []
    base_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("prototype_query."):
            prototype_parameters.append(parameter)
        else:
            base_parameters.append(parameter)
    optimizer_groups = [
        {
            "params": base_parameters,
            "lr": args.learning_rate * args.base_learning_rate_scale,
        }
    ]
    if prototype_parameters:
        optimizer_groups.append(
            {
                "params": prototype_parameters,
                "lr": args.learning_rate,
            }
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    base_anchor = (
        {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if not name.startswith("prototype_query.")
        }
        if init_checkpoint is not None and args.base_anchor_weight > 0.0
        else {}
    )
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and args.amp == "on",
    )
    amp_enabled = device.type == "cuda" and args.amp == "on"
    fingerprint: dict[str, Any] | None = None

    def write_fingerprint() -> None:
        if fingerprint_path is not None and fingerprint is not None:
            fingerprint_path.write_text(
                json.dumps(fingerprint, indent=2),
                encoding="utf-8",
            )

    if fingerprinting:
        cuda_rng = []
        if torch.cuda.is_available():
            cuda_rng = [
                state.detach().cpu().numpy().tobytes()
                for state in torch.cuda.get_rng_state_all()
            ]
        rng_payload = torch.get_rng_state().numpy().tobytes() + b"".join(cuda_rng)
        fingerprint = {
            "protocol": "PCSA_TRAINING_REPRODUCIBILITY_R2_R1",
            "seed": args.seed,
            "amp": args.amp,
            "deterministic_strict": bool(args.deterministic_strict),
            "runtime": runtime_fingerprint(args, device),
            "initialization_hash": state_dict_sha256(dict(model.state_dict())),
            "initial_trainable_state_hash": model_state_sha256(
                model, trainable_only=True
            ),
            "initial_rng_state_hash": sha256_bytes(rng_payload),
            "train_index_order_hash": sha256_bytes(
                np.ascontiguousarray(train_indices, dtype=np.int64).tobytes()
            ),
            "first_epoch_sampler_order_hash": None,
            "first_epoch_sampler_order_count": 0,
            "first_five_batch_hashes": [],
            "first_forward_prediction_hash": None,
            "first_forward_loss": None,
            "post_first_step_parameter_hash": None,
            "fingerprint_path": str(fingerprint_path),
        }
        write_fingerprint()
    try:
        feature_path_for_manifest = str(
            feature_path.relative_to(PROJECT_ROOT)
        ).replace("\\", "/")
    except ValueError:
        feature_path_for_manifest = str(feature_path)
    manifest = {
        "status": "running",
        "feature_path": feature_path_for_manifest,
        "feature_sha256": sha256(feature_path),
        "source_hashes": {
            "model.py": sha256(
                PROJECT_ROOT / "src/models/moirai_battery_adapter/model.py"
            ),
            "probe.py": sha256(Path(__file__).resolve()),
            "runner.py": sha256(
                PROJECT_ROOT / "scripts/run_pcsa_core_mechanism_v1.py"
            ),
        },
        "split_counts": {
            "train": len(train_indices),
            "val": len(val_indices),
            "test": len(test_indices),
        },
        "split_override": (
            {
                "path": str(
                    split_override_path.relative_to(PROJECT_ROOT)
                ).replace("\\", "/"),
                "sha256": sha256(split_override_path),
                "metadata": {
                    key: value
                    for key, value in split_override.items()
                    if key
                    not in {
                        "train_indices",
                        "val_indices",
                        "test_indices",
                    }
                },
            }
            if split_override_path is not None and split_override is not None
            else None
        ),
        "prefix_samples": {
            "train": len(loaders["train"].dataset),
            "val": len(loaders["val"].dataset),
            "test": len(loaders["test"].dataset),
        },
        "model_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "trainable_model_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "feature_key": feature_key,
        "backbone_name": backbone_name,
        "frozen_backbone_parameters": backbone_parameters,
        "frozen_moirai_parameters": (
            backbone_parameters if backbone_name == "moirai-moe" else None
        ),
        "physical_features": ["soh", "coulombic_efficiency", "energy_efficiency"],
        "physical_mean": physical_mean.tolist(),
        "physical_std": physical_std.tolist(),
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "hidden_dim": args.hidden_dim,
        "anchor_count": args.anchor_count,
        "temporal_layers": args.temporal_layers,
        "dropout": args.dropout,
        "selection_metric": args.selection_metric,
        "trajectory_baseline": args.trajectory_baseline,
        "trajectory_baseline_profile_source": (
            "source_train_only_per_context"
            if soh_baseline_profile is not None
            else "observed_prefix_last_soh"
            if args.trajectory_baseline == "last_soh"
            else None
        ),
        "trajectory_baseline_profile": (
            soh_baseline_profile.tolist()
            if soh_baseline_profile is not None
            else None
        ),
        "adapter_variant": args.adapter_variant,
        "trajectory_decoder": args.trajectory_decoder,
        "trajectory_decoder_layers": args.trajectory_decoder_layers,
        "functional_ablation": args.functional_ablation,
        "pattern_mode": args.pattern_mode,
        "state_modulation_scope": args.state_modulation_scope,
        "state_mode": args.state_mode,
        "state_summary_mode": model.state_summary_mode,
        "stage_pooling": model.stage_pooling,
        "latent_delta_mode": model.latent_delta_mode,
        "first_delta_mode": model.first_delta_mode,
        "previous_delta_mode": model.previous_delta_mode,
        "delta_projection_input_width": model.delta_projection[0].normalized_shape[0],
        "latent_delta_profile_source": (
            "source_train_only_per_context"
            if args.first_delta_mode != "true"
            or args.previous_delta_mode != "true"
            else None
        ),
        "latent_delta_profile_train_count": (
            int(len(train_indices))
            if args.first_delta_mode != "true"
            or args.previous_delta_mode != "true"
            else None
        ),
        "latent_delta_profile_refresh_policy": (
            "frozen_epoch0"
            if args.first_delta_mode == "aligned_frozen_mean"
            and args.previous_delta_mode == "aligned_frozen_mean"
            else "dynamic_each_epoch"
            if args.first_delta_mode != "true"
            or args.previous_delta_mode != "true"
            else None
        ),
        "latent_delta_profile_permutation_seed": (
            20260928
            if args.first_delta_mode == "time_permuted_mean"
            or args.previous_delta_mode == "time_permuted_mean"
            else None
        ),
        "conditioned_state_dim": model._conditioned_state_dim,
        "state_profile_source": (
            "source_train_only" if model.state_profile is not None else None
        ),
        "state_profile_train_count": (
            int(len(train_indices)) if model.state_profile is not None else None
        ),
        "state_profile_shape": (
            list(model.state_profile.shape) if model.state_profile is not None else None
        ),
        "use_state_summary": model.use_state_summary,
        "state_summary_slot": model.state_summary_slot,
        "state_feature_mask": list(state_feature_mask),
        "decoder_baseline_mode": (
            "zero_disabled_anchor"
            if args.functional_ablation == "no_anchor"
            else args.trajectory_baseline
        ),
        "current_state_feature_retained": True,
        "eol_loss_weight": args.eol_loss_weight,
        "token_normalization": args.token_normalization,
        "descriptor_loss_weight": args.descriptor_loss_weight,
        "prototype_loss_weight": args.prototype_loss_weight,
        "init_checkpoint": (
            str(init_checkpoint.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if init_checkpoint is not None
            else None
        ),
        "base_learning_rate_scale": args.base_learning_rate_scale,
        "prototype_warmup_epochs": args.prototype_warmup_epochs,
        "base_anchor_weight": args.base_anchor_weight,
        "family_loss_mode": args.family_loss_mode,
        "group_dro_eta": args.group_dro_eta,
        "amp": args.amp,
        "deterministic_strict": bool(args.deterministic_strict),
        "training_fingerprint_path": (
            str(fingerprint_path) if fingerprint_path is not None else None
        ),
        "target_mask_protocol": "reconstructed_per_prefix_context_to_eol_v2",
        "families": unique_families,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.strip(),
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    refresh_latent_delta_profiles()
    manifest["latent_delta_profile_updates"] = latent_delta_profile_updates
    manifest["latent_delta_profile_hashes"] = dict(latent_delta_profile_hashes)
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    history = []
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    group_weights = torch.ones(
        len(unique_families),
        device=device,
    ) / len(unique_families)
    best_group_weights = group_weights.detach().cpu().clone()
    if init_checkpoint is not None:
        initial_metrics = evaluate(
            model,
            loaders["val"],
            device,
            include_context_metrics=True,
            amp_enabled=amp_enabled,
        )
        initial_row: dict[str, Any] = {
            "epoch": 0,
            "train_loss": 0.0,
            **{
                f"val_{key}": value
                for key, value in initial_metrics.items()
            },
        }
        history.append(initial_row)
        best_val = initial_metrics[args.selection_metric]
        torch.save(model.state_dict(), output_root / "best_model.pt")
        print(json.dumps(initial_row), flush=True)
    for epoch in range(1, args.epochs + 1):
        base_trainable = epoch > args.prototype_warmup_epochs
        for name, parameter in model.named_parameters():
            parameter.requires_grad = (
                name.startswith("prototype_query.")
                or (base_trainable and name not in frozen_parameter_names)
            )
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        epoch_family_loss_sum = torch.zeros_like(group_weights)
        epoch_family_count = torch.zeros_like(group_weights)
        first_epoch_sampler_order: list[int] = []
        for raw_batch in loaders["train"]:
            if fingerprinting:
                (
                    moirai,
                    physical_batch,
                    prefix_mask,
                    target,
                    target_mask,
                    family_batch,
                    trajectory_baseline,
                    sample_indices,
                ) = raw_batch
                if epoch == 1:
                    first_epoch_sampler_order.extend(
                        int(value) for value in sample_indices.tolist()
                    )
            else:
                (
                    moirai,
                    physical_batch,
                    prefix_mask,
                    target,
                    target_mask,
                    family_batch,
                    trajectory_baseline,
                ) = raw_batch
            if (
                fingerprinting
                and epoch == 1
                and train_batches < 5
                and fingerprint is not None
            ):
                fingerprint["first_five_batch_hashes"].append(
                    {
                        "batch_index": train_batches,
                        "input_hash": combined_tensor_sha256(
                            moirai,
                            physical_batch,
                            prefix_mask,
                            family_batch,
                            trajectory_baseline,
                        ),
                        "target_hash": combined_tensor_sha256(
                            target,
                            target_mask,
                        ),
                        "sample_index_hash": tensor_sha256(sample_indices),
                    }
                )
            moirai = moirai.to(device, non_blocking=True)
            physical_batch = physical_batch.to(device, non_blocking=True)
            prefix_mask = prefix_mask.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True)
            family_batch = family_batch.to(device, non_blocking=True)
            trajectory_baseline = trajectory_baseline.to(
                device,
                non_blocking=True,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                prediction = model(
                    moirai,
                    physical_batch,
                    prefix_mask,
                    trajectory_baseline=(
                        trajectory_baseline
                        if model.use_trajectory_baseline
                        else None
                    ),
                )
                if args.family_loss_mode == "micro":
                    loss = masked_mse(prediction, target, target_mask)
                else:
                    sample_loss = per_sample_masked_mse(
                        prediction,
                        target,
                        target_mask,
                    )
                    present_families = family_batch.unique()
                    family_losses = torch.stack(
                        [
                            sample_loss[family_batch == family].mean()
                            for family in present_families
                        ]
                    )
                    with torch.no_grad():
                        epoch_family_loss_sum.index_add_(
                            0,
                            family_batch,
                            sample_loss.detach().float(),
                        )
                        epoch_family_count.index_add_(
                            0,
                            family_batch,
                            torch.ones_like(sample_loss, dtype=torch.float32),
                        )
                    present_weights = group_weights[present_families]
                    present_weights = (
                        present_weights / present_weights.sum()
                    ).to(family_losses)
                    loss = (present_weights * family_losses).sum()
                if (
                    args.eol_loss_weight > 0.0
                    and model.last_life_prediction is not None
                ):
                    target_eol = target_eol_from_mask(target_mask)
                    predicted_log_life = torch.log1p(
                        model.last_life_prediction
                    ) / math.log1p(5000.0)
                    target_log_life = torch.log1p(
                        target_eol
                    ) / math.log1p(5000.0)
                    eol_loss = torch.nn.functional.smooth_l1_loss(
                        predicted_log_life,
                        target_log_life,
                    )
                    loss = loss + args.eol_loss_weight * eol_loss
                if (
                    args.descriptor_loss_weight > 0.0
                    and model.last_descriptor_prediction is not None
                ):
                    descriptor_target = trajectory_descriptor_targets(
                        target,
                        target_mask.bool(),
                    )
                    descriptor_loss = torch.nn.functional.smooth_l1_loss(
                        model.last_descriptor_prediction,
                        descriptor_target,
                    )
                    loss = (
                        loss
                        + args.descriptor_loss_weight * descriptor_loss
                    )
                if (
                    args.prototype_loss_weight > 0.0
                    and model.last_prototype_prediction is not None
                ):
                    prototype_target, valid_prototype = (
                        prototype_stage_targets(
                            target,
                            target_mask.bool(),
                        )
                    )
                    if valid_prototype.any():
                        prototype_loss = torch.nn.functional.smooth_l1_loss(
                            model.last_prototype_prediction[valid_prototype],
                            prototype_target[valid_prototype],
                        )
                        loss = (
                            loss
                            + args.prototype_loss_weight * prototype_loss
                        )
                if base_anchor and base_trainable:
                    anchor_loss = torch.stack(
                        [
                            (parameter - base_anchor[name]).square().mean()
                            for name, parameter in model.named_parameters()
                            if name in base_anchor and parameter.requires_grad
                        ]
                    ).mean()
                    loss = loss + args.base_anchor_weight * anchor_loss
                if (
                    fingerprinting
                    and epoch == 1
                    and train_batches == 0
                    and fingerprint is not None
                    and fingerprint["first_forward_prediction_hash"] is None
                ):
                    fingerprint["first_forward_prediction_hash"] = tensor_sha256(
                        prediction
                    )
                    fingerprint["first_forward_loss"] = float(loss.detach().cpu())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if (
                fingerprinting
                and epoch == 1
                and train_batches == 0
                and fingerprint is not None
            ):
                fingerprint["post_first_step_parameter_hash"] = model_state_sha256(
                    model, trainable_only=True
                )
                write_fingerprint()
            train_loss_sum += float(loss)
            train_batches += 1
        if fingerprinting and epoch == 1 and fingerprint is not None:
            sampler_array = np.asarray(first_epoch_sampler_order, dtype=np.int64)
            fingerprint["first_epoch_sampler_order_hash"] = sha256_bytes(
                sampler_array.tobytes()
            )
            fingerprint["first_epoch_sampler_order_count"] = int(len(sampler_array))
            write_fingerprint()
        refresh_latent_delta_profiles()
        manifest["latent_delta_profile_updates"] = latent_delta_profile_updates
        manifest["latent_delta_profile_hashes"] = dict(latent_delta_profile_hashes)
        (output_root / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        if args.family_loss_mode == "group_dro":
            with torch.no_grad():
                seen_families = epoch_family_count > 0
                epoch_family_losses = (
                    epoch_family_loss_sum[seen_families]
                    / epoch_family_count[seen_families]
                )
                relative_losses = (
                    epoch_family_losses
                    / epoch_family_losses.mean().clamp_min(1e-8)
                )
                centered_losses = (relative_losses - 1.0).clamp(-2.0, 2.0)
                group_weights[seen_families] *= torch.exp(
                    args.group_dro_eta * centered_losses
                )
                group_weights /= group_weights.sum()
        val_metrics = evaluate(
            model,
            loaders["val"],
            device,
            include_context_metrics=True,
            amp_enabled=amp_enabled,
        )
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(1, train_batches),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        if args.family_loss_mode == "group_dro":
            row.update(
                {
                    f"group_weight_{family}": float(
                        group_weights[family_index]
                    )
                    for family_index, family in enumerate(unique_families)
                }
            )
        history.append(row)
        print(json.dumps(row), flush=True)
        selection_value = val_metrics[args.selection_metric]
        if selection_value <= best_val:
            best_val = selection_value
            best_epoch = epoch
            stale = 0
            best_group_weights = group_weights.detach().cpu().clone()
            torch.save(model.state_dict(), output_root / "best_model.pt")
        else:
            stale += 1
        if stale >= args.patience:
            break

    seconds = time.perf_counter() - started
    model.load_state_dict(
        torch.load(
            output_root / "best_model.pt",
            map_location=device,
            weights_only=True,
        )
    )
    refresh_latent_delta_profiles()
    manifest["latent_delta_profile_updates"] = latent_delta_profile_updates
    manifest["latent_delta_profile_hashes"] = dict(latent_delta_profile_hashes)
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    test_metrics = (
        None
        if args.skip_test
        else evaluate(
            model,
            loaders["test"],
            device,
            include_context_metrics=True,
            amp_enabled=amp_enabled,
        )
    )
    best_row = next(
        row for row in history if int(row["epoch"]) == best_epoch
    )
    with (output_root / "training_history.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "model": (
            f"{backbone_name}_{args.adapter_variant}_{args.trajectory_decoder}"
            "_physics_pyramid_adapter"
        ),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "total_epochs": int(history[-1]["epoch"]),
        "val_mape_percent": best_row["val_mape_percent"],
        "val_family_macro_mape_percent": best_row[
            "val_family_macro_mape_percent"
        ],
        "val_mae": best_row["val_mae"],
        "val_rmse": best_row["val_rmse"],
        "val_k10_mape_percent": best_row.get("val_context_10_mape_percent"),
        "val_k25_mape_percent": best_row.get("val_context_25_mape_percent"),
        "val_k50_mape_percent": best_row.get("val_context_50_mape_percent"),
        "val_k100_mape_percent": best_row.get("val_context_100_mape_percent"),
        "test_mape_percent": (
            None if test_metrics is None else test_metrics["mape_percent"]
        ),
        "test_family_macro_mape_percent": (
            None
            if test_metrics is None
            else test_metrics["family_macro_mape_percent"]
        ),
        "test_mae": None if test_metrics is None else test_metrics["mae"],
        "test_rmse": None if test_metrics is None else test_metrics["rmse"],
        "test_k10_mape_percent": (
            None if test_metrics is None else test_metrics.get("context_10_mape_percent")
        ),
        "test_k25_mape_percent": (
            None if test_metrics is None else test_metrics.get("context_25_mape_percent")
        ),
        "test_k50_mape_percent": (
            None if test_metrics is None else test_metrics.get("context_50_mape_percent")
        ),
        "test_k100_mape_percent": (
            None if test_metrics is None else test_metrics.get("context_100_mape_percent")
        ),
        "cpmlp_same_budget_test_mape_percent": 2.33,
        "cpmlp_full_test_mape_percent": 2.395482547581196,
        "beats_cpmlp_full_test": (
            test_metrics is not None
            and test_metrics["mape_percent"] < 2.395482547581196
        ),
        "selection_metric": args.selection_metric,
        "latent_delta_mode": args.latent_delta_mode,
        "first_delta_mode": args.first_delta_mode,
        "previous_delta_mode": args.previous_delta_mode,
        "delta_projection_input_width": int(
            model.delta_projection[0].normalized_shape[0]
        ),
        "latent_delta_profile_updates": latent_delta_profile_updates,
        "latent_delta_profile_hashes": dict(latent_delta_profile_hashes),
        "test_status": "sealed_not_evaluated" if args.skip_test else "evaluated",
        "seconds": seconds,
    }
    if args.family_loss_mode == "group_dro":
        summary["best_group_weights"] = {
            family: float(best_group_weights[index])
            for index, family in enumerate(unique_families)
        }
        summary["final_group_weights"] = {
            family: float(group_weights[index])
            for index, family in enumerate(unique_families)
        }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    if fingerprinting and fingerprint is not None:
        fingerprint.update(
            {
                "epoch_history": history,
                "best_epoch": best_epoch,
                "best_checkpoint_sha256": sha256(output_root / "best_model.pt"),
                "final_summary": summary,
            }
        )
        write_fingerprint()
    manifest.update(status="complete", seconds=seconds, summary=summary)
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
