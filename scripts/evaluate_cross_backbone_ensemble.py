from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_moirai_battery_adapter_probe import PrefixDataset  # noqa: E402
from src.models.moirai_battery_adapter import MoiraiBatteryAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-paths", nargs="+", required=True)
    parser.add_argument("--run-roots", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def feature_key(data: np.lib.npyio.NpzFile) -> str:
    return (
        "backbone_cycle_features"
        if "backbone_cycle_features" in data.files
        else "moirai_cycle_features"
    )


def load_model(
    data: np.lib.npyio.NpzFile,
    run_root: Path,
    device: torch.device,
) -> MoiraiBatteryAdapter:
    manifest = json.loads(
        (run_root / "run_manifest.json").read_text(encoding="utf-8-sig")
    )
    model = MoiraiBatteryAdapter(
        moirai_dim=data[feature_key(data)].shape[-1],
        physical_dim=3,
        hidden_dim=int(manifest["hidden_dim"]),
        horizon=5000,
        anchor_count=int(manifest["anchor_count"]),
        pyramid_bins=(1, 4, 8),
        temporal_layers=int(manifest["temporal_layers"]),
        n_heads=4,
        dropout=float(manifest["dropout"]),
        adapter_variant=str(manifest["adapter_variant"]),
        trajectory_decoder=str(
            manifest.get("trajectory_decoder", "anchor_mlp")
        ),
        trajectory_decoder_layers=int(
            manifest.get("trajectory_decoder_layers", 2)
        ),
        token_normalization=str(
            manifest.get("token_normalization", "none")
        ),
        descriptor_auxiliary=(
            float(manifest.get("descriptor_loss_weight", 0.0)) > 0.0
        ),
    ).to(device)
    model.load_state_dict(
        torch.load(
            run_root / "best_model.pt",
            map_location=device,
            weights_only=True,
        )
    )
    model.configure_functional_ablation(
        str(manifest.get("functional_ablation", "none"))
    )
    model.use_trajectory_baseline = (
        str(manifest.get("trajectory_baseline", "none")) == "last_soh"
        or str(manifest.get("trajectory_decoder", "anchor_mlp"))
        == "dual_coordinate"
    )
    return model.eval()


def evaluate_ensemble(
    models: list[MoiraiBatteryAdapter],
    loaders: list[DataLoader],
    weights: list[float],
    device: torch.device,
    battery_indices: np.ndarray,
    file_names: np.ndarray,
    family_names: np.ndarray,
    family_id_to_name: dict[int, str],
) -> tuple[
    dict[str, float],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    absolute_sum = 0.0
    squared_sum = 0.0
    percentage_sum = 0.0
    count = 0
    family_sum: dict[int, float] = {}
    family_count: dict[int, int] = {}
    context_sum: dict[int, float] = {}
    context_count: dict[int, int] = {}
    cell_sum: dict[int, float] = {}
    cell_count: dict[int, int] = {}
    sample_offset = 0
    with torch.inference_mode():
        for batches in zip(*loaders):
            predictions = []
            reference = batches[0]
            for model, batch in zip(models, batches):
                (
                    features,
                    physical,
                    cycle_mask,
                    target,
                    target_mask,
                    _,
                    baseline,
                ) = batch
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    prediction = model(
                        features.to(device),
                        physical.to(device),
                        cycle_mask.to(device),
                        trajectory_baseline=(
                            baseline.to(device)
                            if model.use_trajectory_baseline
                            else None
                        ),
                    )
                predictions.append(prediction.float())
            prediction = sum(
                weight * value
                for weight, value in zip(weights, predictions)
            )
            target = reference[3].to(device).float()
            target_mask = reference[4].to(device).bool()
            family_id = reference[5]
            difference = (prediction - target) * 0.2
            target_real = target * 0.2 + 0.8
            percentage = difference.abs() / target_real.clamp_min(0.01)
            valid_difference = difference[target_mask]
            absolute_sum += float(valid_difference.abs().sum())
            squared_sum += float(valid_difference.square().sum())
            percentage_sum += float(percentage[target_mask].sum())
            count += int(target_mask.sum())
            batch_size = target.shape[0]
            sample_indices = np.arange(
                sample_offset,
                sample_offset + batch_size,
            )
            global_batteries = battery_indices[sample_indices // 100]
            sample_offset += batch_size
            sample_sum = (
                percentage.masked_fill(~target_mask, 0.0)
                .sum(dim=1)
                .cpu()
                .numpy()
            )
            sample_count = target_mask.sum(dim=1).cpu().numpy()
            for battery, value_sum, value_count in zip(
                global_batteries,
                sample_sum,
                sample_count,
            ):
                battery_value = int(battery)
                cell_sum[battery_value] = (
                    cell_sum.get(battery_value, 0.0) + float(value_sum)
                )
                cell_count[battery_value] = (
                    cell_count.get(battery_value, 0) + int(value_count)
                )
            for family in family_id.unique():
                family_value = int(family)
                sample_mask = family_id == family
                values = percentage[sample_mask.to(device)][
                    target_mask[sample_mask.to(device)]
                ]
                family_sum[family_value] = (
                    family_sum.get(family_value, 0.0) + float(values.sum())
                )
                family_count[family_value] = (
                    family_count.get(family_value, 0) + values.numel()
                )
            context_cycle = target_mask.float().argmax(dim=1)
            for context in context_cycle.unique():
                context_value = int(context)
                sample_mask = context_cycle == context
                values = percentage[sample_mask][target_mask[sample_mask]]
                context_sum[context_value] = (
                    context_sum.get(context_value, 0.0) + float(values.sum())
                )
                context_count[context_value] = (
                    context_count.get(context_value, 0) + values.numel()
                )
    family_mapes = [
        100.0 * family_sum[key] / family_count[key]
        for key in family_count
    ]
    metrics = {
        "mape_percent": 100.0 * percentage_sum / count,
        "family_macro_mape_percent": float(np.mean(family_mapes)),
        "mae": absolute_sum / count,
        "rmse": math.sqrt(squared_sum / count),
    }
    for key in family_count:
        metrics[f"family_{key}_mape_percent"] = (
            100.0 * family_sum[key] / family_count[key]
        )
    for key in context_count:
        metrics[f"context_{key}_mape_percent"] = (
            100.0 * context_sum[key] / context_count[key]
        )
    cell_rows = [
        {
            "battery_index": battery,
            "file_name": str(file_names[battery]),
            "family": str(family_names[battery]),
            "mape_percent": 100.0 * cell_sum[battery] / cell_count[battery],
            "valid_points": cell_count[battery],
        }
        for battery in sorted(cell_count)
    ]
    family_rows = [
        {
            "family_id": key,
            "family": family_id_to_name[key],
            "mape_percent": 100.0 * family_sum[key] / family_count[key],
            "valid_points": family_count[key],
        }
        for key in sorted(family_count)
    ]
    context_rows = [
        {
            "context_cycles": key,
            "mape_percent": 100.0 * context_sum[key] / context_count[key],
            "valid_points": context_count[key],
        }
        for key in sorted(context_count)
    ]
    return metrics, cell_rows, family_rows, context_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    member_count = len(args.feature_paths)
    if member_count < 2:
        raise ValueError("At least two backbone members are required")
    if len(args.run_roots) != member_count:
        raise ValueError("feature-paths and run-roots must have equal lengths")
    if len(args.weights) != member_count:
        raise ValueError("One weight is required for each backbone member")
    feature_paths = [PROJECT_ROOT / value for value in args.feature_paths]
    run_roots = [PROJECT_ROOT / value for value in args.run_roots]
    output_root = PROJECT_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    data = [np.load(path, allow_pickle=False) for path in feature_paths]
    alignment_keys = (
        "file_name",
        "split",
        "cycle_attn_mask",
        "soh_input",
        "cycle_features",
        "soh_trajectory",
        "trajectory_mask",
    )
    for member_index, item in enumerate(data[1:], start=1):
        for key in alignment_keys:
            np.testing.assert_array_equal(
                data[0][key],
                item[key],
                err_msg=f"{key} mismatch for member {member_index}",
            )

    family_names = (
        data[0]["canonical_dataset_id"].astype(str)
        if "canonical_dataset_id" in data[0]
        else np.asarray([name.split("_", 1)[0] for name in data[0]["file_name"]])
    )
    family_to_id = {
        family: index
        for index, family in enumerate(sorted(set(family_names.tolist())))
    }
    family_id_to_name = {
        index: family for family, index in family_to_id.items()
    }
    family_id = np.asarray(
        [family_to_id[family] for family in family_names],
        dtype=np.int64,
    )
    cycle_mask = data[0]["cycle_attn_mask"].astype(bool)
    raw_physical = np.concatenate(
        [data[0]["soh_input"][..., None], data[0]["cycle_features"]],
        axis=-1,
    ).astype(np.float32)
    train_indices = np.flatnonzero(data[0]["split"] == "train")
    train_valid = raw_physical[train_indices][cycle_mask[train_indices]]
    physical_mean = train_valid.mean(axis=0)
    physical_std = train_valid.std(axis=0)
    physical_std[physical_std < 1e-6] = 1.0
    physical = (raw_physical - physical_mean) / physical_std
    physical[~cycle_mask] = 0.0

    weights = np.asarray(args.weights, dtype=np.float64)
    weights = (weights / weights.sum()).tolist()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        load_model(item, run_root, device)
        for item, run_root in zip(data, run_roots)
    ]
    metrics = {}
    for split_name in ("val", "test"):
        indices = np.flatnonzero(data[0]["split"] == split_name)
        loaders = [
            DataLoader(
                PrefixDataset(
                    indices,
                    item[feature_key(item)],
                    physical,
                    cycle_mask,
                    item["soh_trajectory"],
                    item["trajectory_mask"].astype(bool),
                    family_id,
                    raw_physical[..., 0],
                ),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
            )
            for item in data
        ]
        (
            metrics[split_name],
            cell_rows,
            family_rows,
            context_rows,
        ) = evaluate_ensemble(
            models,
            loaders,
            weights,
            device,
            indices,
            data[0]["file_name"],
            family_names,
            family_id_to_name,
        )
        write_csv(output_root / f"{split_name}_per_cell.csv", cell_rows)
        write_csv(output_root / f"{split_name}_per_family.csv", family_rows)
        write_csv(output_root / f"{split_name}_per_context.csv", context_rows)
    result = {
        "model": "cross_backbone_fixed_weight_ensemble",
        "feature_paths": args.feature_paths,
        "run_roots": args.run_roots,
        "weights": weights,
        "val": metrics["val"],
        "test": metrics["test"],
    }
    (output_root / "summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
