from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
        choices=("none", "last_soh"),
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
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    squared = (prediction - target).square() * mask.to(prediction)
    return squared.sum() / mask.sum().clamp_min(1).to(prediction)


def per_sample_masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    squared = (prediction - target).square() * mask.to(prediction)
    return squared.sum(dim=1) / mask.sum(dim=1).clamp_min(1).to(prediction)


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
                enabled=device.type == "cuda",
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
        raw_physical[..., 0],
    )
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        "train": DataLoader(
            PrefixDataset(train_indices, *dataset_args),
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
    ).to(device)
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
        enabled=device.type == "cuda",
    )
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
        "hidden_dim": args.hidden_dim,
        "anchor_count": args.anchor_count,
        "temporal_layers": args.temporal_layers,
        "dropout": args.dropout,
        "selection_metric": args.selection_metric,
        "trajectory_baseline": args.trajectory_baseline,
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
        "delta_projection_input_width": model.delta_projection[0].normalized_shape[0],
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
        for (
            moirai,
            physical_batch,
            prefix_mask,
            target,
            target_mask,
            family_batch,
            trajectory_baseline,
        ) in loaders["train"]:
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
                enabled=device.type == "cuda",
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
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss)
            train_batches += 1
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
    test_metrics = (
        None
        if args.skip_test
        else evaluate(
            model,
            loaders["test"],
            device,
            include_context_metrics=True,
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
    manifest.update(status="complete", seconds=seconds, summary=summary)
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

