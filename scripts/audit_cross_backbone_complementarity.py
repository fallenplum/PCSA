from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_cross_backbone_ensemble import (  # noqa: E402
    feature_key,
    load_model,
)
from scripts.run_moirai_battery_adapter_probe import PrefixDataset  # noqa: E402


ALIGNMENT_KEYS = (
    "file_name",
    "split",
    "cycle_attn_mask",
    "soh_input",
    "cycle_features",
    "soh_trajectory",
    "trajectory_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit aligned cross-backbone ensemble complementarity."
    )
    parser.add_argument("--feature-paths", nargs="+", required=True)
    parser.add_argument("--run-roots", nargs="+", required=True)
    parser.add_argument("--member-names", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--save-ensemble-predictions",
        action="store_true",
        help="Save normalized fixed-ensemble trajectories as float16 NPY files.",
    )
    parser.add_argument(
        "--save-member-residuals",
        action="store_true",
        help=(
            "Save only valid normalized percentage residuals for convex "
            "hypothesis-pool fitting."
        ),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("val", "test"),
        help="Evaluate only the named splits; use val alone before weights lock.",
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def count_future_points(
    data: np.lib.npyio.NpzFile,
    indices: np.ndarray,
) -> int:
    trajectory = data["soh_trajectory"]
    stored_mask = data["trajectory_mask"].astype(bool)
    total = 0
    for battery in indices:
        valid_indices = np.flatnonzero(stored_mask[battery])
        if not len(valid_indices):
            raise ValueError(f"Battery {battery} has no valid trajectory target")
        eol = int(valid_indices[-1]) + 1
        target_real = trajectory[battery, :eol] * 0.2 + 0.8
        positions = np.arange(eol)
        for context in range(1, 101):
            total += int(((positions >= context) & (target_real > 0.01)).sum())
    return total


def verify_alignment(
    data: list[np.lib.npyio.NpzFile],
) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for key in ALIGNMENT_KEYS:
        reference = data[0][key]
        member_equal = []
        maximum_difference = 0.0
        for index, item in enumerate(data[1:], start=1):
            candidate = item[key]
            equal = bool(np.array_equal(reference, candidate))
            member_equal.append(equal)
            if reference.shape == candidate.shape and reference.dtype.kind in "fiu":
                maximum_difference = max(
                    maximum_difference,
                    float(
                        np.max(
                            np.abs(
                                reference.astype(np.float64)
                                - candidate.astype(np.float64)
                            )
                        )
                    ),
                )
            if not equal:
                raise ValueError(f"{key} mismatch for member {index}")
        report[key] = {
            "shape": list(reference.shape),
            "dtype": str(reference.dtype),
            "all_members_equal": all(member_equal),
            "max_abs_difference": maximum_difference,
        }
    return report


def verify_prefix_isolation(
    models: list[torch.nn.Module],
    features: list[np.ndarray],
    physical: np.ndarray,
    cycle_mask: np.ndarray,
    baseline: np.ndarray,
    battery: int,
    context: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    visible_mask = cycle_mask[battery : battery + 1].copy()
    visible_mask[:, context:] = False
    mask_tensor = torch.from_numpy(visible_mask).to(device)
    original_physical = torch.from_numpy(
        physical[battery : battery + 1]
    ).to(device)
    altered_physical = original_physical.clone()
    altered_physical[:, context:] = 123.0
    baseline_tensor = torch.tensor(
        [baseline[battery, context - 1]],
        dtype=torch.float32,
        device=device,
    )
    rows = []
    with torch.inference_mode():
        for index, (model, values) in enumerate(zip(models, features)):
            original = torch.from_numpy(values[battery : battery + 1]).to(device)
            altered = original.clone()
            altered[:, context:] = 123.0
            prediction = model(
                original,
                original_physical,
                mask_tensor,
                trajectory_baseline=(
                    baseline_tensor if model.use_trajectory_baseline else None
                ),
            )
            perturbed = model(
                altered,
                altered_physical,
                mask_tensor,
                trajectory_baseline=(
                    baseline_tensor if model.use_trajectory_baseline else None
                ),
            )
            rows.append(
                {
                    "member_index": index,
                    "max_abs_prediction_difference": float(
                        (prediction - perturbed).abs().max().cpu()
                    ),
                }
            )
    return rows


def evaluate_split(
    split_name: str,
    models: list[torch.nn.Module],
    data: list[np.lib.npyio.NpzFile],
    physical: np.ndarray,
    cycle_mask: np.ndarray,
    family_id: np.ndarray,
    family_names: np.ndarray,
    member_names: list[str],
    weights: np.ndarray,
    batch_size: int,
    device: torch.device,
    prediction_path: Path | None = None,
    residual_path: Path | None = None,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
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
                data[0]["soh_input"],
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        for item in data
    ]
    member_count = len(models)
    method_names = [*member_names, "fixed_ensemble"]
    method_count = len(method_names)
    total_abs = np.zeros(method_count, dtype=np.float64)
    total_signed = np.zeros(method_count, dtype=np.float64)
    total_count = 0
    weighted_member_abs = 0.0
    point_oracle_abs = 0.0
    prefix_oracle_abs = 0.0
    prefix_oracle_count = 0
    pair_opposite = np.zeros((member_count, member_count), dtype=np.float64)
    pair_count = np.zeros((member_count, member_count), dtype=np.float64)
    sample_mape: list[np.ndarray] = []
    sample_signed: list[np.ndarray] = []
    sample_ensemble_mape: list[np.ndarray] = []
    sample_weighted_mape: list[np.ndarray] = []
    group_abs: dict[str, dict[int, np.ndarray]] = {
        "cell": defaultdict(lambda: np.zeros(method_count)),
        "family": defaultdict(lambda: np.zeros(method_count)),
        "context": defaultdict(lambda: np.zeros(method_count)),
    }
    group_count: dict[str, dict[int, int]] = {
        "cell": defaultdict(int),
        "family": defaultdict(int),
        "context": defaultdict(int),
    }
    sample_offset = 0
    prediction_memmap = None
    residual_memmap = None
    residual_offset = 0
    expected_prefixes = len(indices) * 100
    if prediction_path is not None:
        prediction_memmap = np.lib.format.open_memmap(
            prediction_path,
            mode="w+",
            dtype=np.float16,
            shape=(expected_prefixes, int(data[0]["soh_trajectory"].shape[1])),
        )
    if residual_path is not None:
        residual_memmap = np.lib.format.open_memmap(
            residual_path,
            mode="w+",
            dtype=np.float16,
            shape=(count_future_points(data[0], indices), member_count),
        )

    with torch.inference_mode():
        for batches in zip(*loaders):
            predictions = []
            reference = batches[0]
            for model, batch in zip(models, batches):
                features, physical_batch, prefix_mask, *_, baseline = batch
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    prediction = model(
                        features.to(device),
                        physical_batch.to(device),
                        prefix_mask.to(device),
                        trajectory_baseline=(
                            baseline.to(device)
                            if model.use_trajectory_baseline
                            else None
                        ),
                    )
                predictions.append(prediction.float())
            stacked = torch.stack(predictions, dim=1)
            ensemble_prediction = torch.einsum(
                "m,bmh->bh",
                torch.from_numpy(weights).to(device, dtype=stacked.dtype),
                stacked,
            )
            target = reference[3].to(device).float()
            target_real = target * 0.2 + 0.8
            mask = reference[4].to(device).bool() & (target_real > 0.01)
            residual = (
                (stacked - target.unsqueeze(1))
                * 0.2
                / target_real.unsqueeze(1).clamp_min(0.01)
            )
            if residual_memmap is not None:
                valid_residual = residual.permute(0, 2, 1)[mask]
                batch_valid_count = len(valid_residual)
                residual_memmap[
                    residual_offset : residual_offset + batch_valid_count
                ] = valid_residual.cpu().numpy().astype(np.float16)
                residual_offset += batch_valid_count
            ensemble_residual = torch.einsum(
                "m,bmh->bh",
                torch.from_numpy(weights).to(device, dtype=residual.dtype),
                residual,
            )
            if prediction_memmap is not None:
                batch_count = len(ensemble_prediction)
                prediction_memmap[
                    sample_offset : sample_offset + batch_count
                ] = ensemble_prediction.cpu().numpy().astype(np.float16)
            all_residual = torch.cat(
                [residual, ensemble_residual.unsqueeze(1)],
                dim=1,
            )
            valid = mask.unsqueeze(1)
            batch_abs = (
                all_residual.abs().masked_fill(~valid, 0.0).sum(dim=(0, 2))
            )
            batch_signed = all_residual.masked_fill(~valid, 0.0).sum(dim=(0, 2))
            total_abs += batch_abs.cpu().numpy()
            total_signed += batch_signed.cpu().numpy()
            valid_points = int(mask.sum())
            total_count += valid_points
            weighted_member_abs += float(
                (
                    residual.abs()
                    * torch.from_numpy(weights).to(
                        device,
                        dtype=residual.dtype,
                    )[None, :, None]
                )
                .masked_fill(~valid, 0.0)
                .sum()
            )
            point_oracle_abs += float(
                residual.abs().amin(dim=1)[mask].sum()
            )
            per_sample_count = mask.sum(dim=1)
            per_sample_abs = (
                all_residual.abs().masked_fill(~valid, 0.0).sum(dim=2)
            )
            per_sample_signed = all_residual.masked_fill(~valid, 0.0).sum(dim=2)
            per_sample_mape = per_sample_abs / per_sample_count[:, None]
            per_sample_signed = per_sample_signed / per_sample_count[:, None]
            prefix_best = per_sample_abs[:, :member_count].amin(dim=1)
            prefix_oracle_abs += float(prefix_best.sum())
            prefix_oracle_count += int(per_sample_count.sum())
            sample_mape.append(per_sample_mape[:, :member_count].cpu().numpy())
            sample_signed.append(
                per_sample_signed[:, :member_count].cpu().numpy()
            )
            sample_ensemble_mape.append(
                per_sample_mape[:, -1].cpu().numpy()
            )
            sample_weighted_mape.append(
                (
                    per_sample_mape[:, :member_count]
                    * torch.from_numpy(weights).to(
                        device,
                        dtype=per_sample_mape.dtype,
                    )
                )
                .sum(dim=1)
                .cpu()
                .numpy()
            )
            for left in range(member_count):
                for right in range(left + 1, member_count):
                    pair_opposite[left, right] += float(
                        (
                            (residual[:, left] * residual[:, right] < 0)
                            & mask
                        ).sum()
                    )
                    pair_count[left, right] += valid_points

            batch_size_actual = target.shape[0]
            linear_index = np.arange(
                sample_offset,
                sample_offset + batch_size_actual,
            )
            batteries = indices[linear_index // 100]
            contexts = linear_index % 100 + 1
            families = family_id[batteries]
            sample_offset += batch_size_actual
            sample_abs_numpy = per_sample_abs.cpu().numpy()
            sample_count_numpy = per_sample_count.cpu().numpy()
            for group_name, keys in (
                ("cell", batteries),
                ("family", families),
                ("context", contexts),
            ):
                for key, values, count in zip(
                    keys,
                    sample_abs_numpy,
                    sample_count_numpy,
                ):
                    group_abs[group_name][int(key)] += values
                    group_count[group_name][int(key)] += int(count)

    if prediction_memmap is not None:
        prediction_memmap.flush()
        del prediction_memmap
        if sample_offset != expected_prefixes:
            raise RuntimeError(
                f"Ensemble prediction export length mismatch: "
                f"{sample_offset} != {expected_prefixes}"
            )
    if residual_memmap is not None:
        expected_residuals = len(residual_memmap)
        residual_memmap.flush()
        del residual_memmap
        if residual_offset != expected_residuals:
            raise RuntimeError(
                f"Member residual export length mismatch: "
                f"{residual_offset} != {expected_residuals}"
            )

    sample_mape_array = np.concatenate(sample_mape)
    sample_signed_array = np.concatenate(sample_signed)
    ensemble_sample = np.concatenate(sample_ensemble_mape)
    weighted_sample = np.concatenate(sample_weighted_mape)
    method_mape = 100.0 * total_abs / total_count
    member_best = float(method_mape[:member_count].min())
    cell_member_oracle_abs = 0.0
    cell_member_oracle_macro = []
    for battery, values in group_abs["cell"].items():
        count = group_count["cell"][battery]
        best = float(values[:member_count].min())
        cell_member_oracle_abs += best
        cell_member_oracle_macro.append(100.0 * best / count)

    pair_rows = []
    for left in range(member_count):
        for right in range(left + 1, member_count):
            pair_rows.append(
                {
                    "left": member_names[left],
                    "right": member_names[right],
                    "prefix_signed_error_correlation": safe_correlation(
                        sample_signed_array[:, left],
                        sample_signed_array[:, right],
                    ),
                    "prefix_absolute_error_correlation": safe_correlation(
                        sample_mape_array[:, left],
                        sample_mape_array[:, right],
                    ),
                    "trajectory_point_opposite_sign_fraction": (
                        pair_opposite[left, right]
                        / pair_count[left, right]
                    ),
                }
            )

    metrics = {
        "valid_trajectory_points": total_count,
        "prefix_samples": len(ensemble_sample),
        "method_mape_percent": {
            name: float(value)
            for name, value in zip(method_names, method_mape)
        },
        "method_mean_signed_percentage_error": {
            name: float(100.0 * value / total_count)
            for name, value in zip(method_names, total_signed)
        },
        "battery_macro_mape_percent": {
            name: float(
                np.mean(
                    [
                        100.0 * values[index] / group_count["cell"][battery]
                        for battery, values in group_abs["cell"].items()
                    ]
                )
            )
            for index, name in enumerate(method_names)
        },
        "weighted_member_mape_percent": (
            100.0 * weighted_member_abs / total_count
        ),
        "ensemble_error_cancellation_percent": (
            100.0 * (weighted_member_abs - total_abs[-1]) / weighted_member_abs
        ),
        "ensemble_relative_gain_vs_best_global_member_percent": (
            100.0 * (member_best - method_mape[-1]) / member_best
        ),
        "ensemble_prefix_win_rate_vs_each_member": {
            name: float(np.mean(ensemble_sample < sample_mape_array[:, index]))
            for index, name in enumerate(member_names)
        },
        "ensemble_prefix_win_rate_vs_hindsight_best_member": float(
            np.mean(ensemble_sample < sample_mape_array.min(axis=1))
        ),
        "oracle_mape_percent": {
            "point_member_oracle": 100.0 * point_oracle_abs / total_count,
            "prefix_member_oracle": 100.0
            * prefix_oracle_abs
            / prefix_oracle_count,
            "cell_member_oracle_micro": 100.0
            * cell_member_oracle_abs
            / total_count,
            "cell_member_oracle_macro": float(
                np.mean(cell_member_oracle_macro)
            ),
        },
        "prefix_disagreement_gain_correlation": safe_correlation(
            sample_mape_array.std(axis=1),
            weighted_sample - ensemble_sample,
        ),
    }

    cell_rows = []
    for battery, values in sorted(group_abs["cell"].items()):
        count = group_count["cell"][battery]
        row: dict[str, Any] = {
            "battery_index": battery,
            "file_name": str(data[0]["file_name"][battery]),
            "family": str(family_names[battery]),
            "valid_points": count,
        }
        row.update(
            {
                f"{name}_mape_percent": 100.0 * values[index] / count
                for index, name in enumerate(method_names)
            }
        )
        row["best_member"] = member_names[
            int(np.argmin(values[:member_count]))
        ]
        cell_rows.append(row)

    family_rows = []
    for family, values in sorted(group_abs["family"].items()):
        count = group_count["family"][family]
        row = {
            "family_id": family,
            "family": str(family_names[np.flatnonzero(family_id == family)[0]]),
            "valid_points": count,
        }
        row.update(
            {
                f"{name}_mape_percent": 100.0 * values[index] / count
                for index, name in enumerate(method_names)
            }
        )
        family_rows.append(row)

    context_rows = []
    for context, values in sorted(group_abs["context"].items()):
        count = group_count["context"][context]
        row = {"context_cycles": context, "valid_points": count}
        row.update(
            {
                f"{name}_mape_percent": 100.0 * values[index] / count
                for index, name in enumerate(method_names)
            }
        )
        context_rows.append(row)
    return metrics, cell_rows, family_rows, context_rows, pair_rows


def main() -> int:
    args = parse_args()
    member_count = len(args.feature_paths)
    if not (
        member_count
        == len(args.run_roots)
        == len(args.member_names)
        == len(args.weights)
    ):
        raise ValueError("All member argument lists must have equal lengths")
    output_root = PROJECT_ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    data = [
        np.load(PROJECT_ROOT / value, allow_pickle=False)
        for value in args.feature_paths
    ]
    alignment = verify_alignment(data)
    weights = np.asarray(args.weights, dtype=np.float64)
    weights /= weights.sum()
    cycle_mask = data[0]["cycle_attn_mask"].astype(bool)
    raw_physical = np.concatenate(
        [data[0]["soh_input"][..., None], data[0]["cycle_features"]],
        axis=-1,
    ).astype(np.float32)
    train_indices = np.flatnonzero(data[0]["split"] == "train")
    train_values = raw_physical[train_indices][cycle_mask[train_indices]]
    physical_mean = train_values.mean(axis=0)
    physical_std = train_values.std(axis=0)
    physical_std[physical_std < 1e-6] = 1.0
    physical = (raw_physical - physical_mean) / physical_std
    physical[~cycle_mask] = 0.0
    family_names = (
        data[0]["canonical_dataset_id"].astype(str)
        if "canonical_dataset_id" in data[0]
        else np.asarray([name.split("_", 1)[0] for name in data[0]["file_name"]])
    )
    families = sorted(set(family_names.tolist()))
    family_to_id = {name: index for index, name in enumerate(families)}
    family_id = np.asarray(
        [family_to_id[name] for name in family_names],
        dtype=np.int64,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        load_model(item, PROJECT_ROOT / root, device)
        for item, root in zip(data, args.run_roots)
    ]
    isolation_split = args.splits[0]
    isolation_battery = int(
        np.flatnonzero(data[0]["split"] == isolation_split)[0]
    )
    prefix_isolation = verify_prefix_isolation(
        models,
        [item[feature_key(item)] for item in data],
        physical,
        cycle_mask,
        data[0]["soh_input"],
        isolation_battery,
        context=25,
        device=device,
    )
    for row, name in zip(prefix_isolation, args.member_names):
        row["member"] = name

    split_results = {}
    for split_name in args.splits:
        metrics, cell_rows, family_rows, context_rows, pair_rows = (
            evaluate_split(
                split_name,
                models,
                data,
                physical,
                cycle_mask,
                family_id,
                family_names,
                args.member_names,
                weights,
                args.batch_size,
                device,
                (
                    output_root
                    / f"{split_name}_ensemble_predictions_float16.npy"
                    if args.save_ensemble_predictions
                    else None
                ),
                (
                    output_root / f"{split_name}_member_residuals_float16.npy"
                    if args.save_member_residuals
                    else None
                ),
            )
        )
        split_results[split_name] = metrics
        write_csv(output_root / f"{split_name}_per_cell.csv", cell_rows)
        write_csv(output_root / f"{split_name}_per_family.csv", family_rows)
        write_csv(output_root / f"{split_name}_per_context.csv", context_rows)
        if pair_rows:
            write_csv(output_root / f"{split_name}_pairwise.csv", pair_rows)
    result = {
        "experiment": "cross_backbone_complementarity_audit_v1",
        "member_names": args.member_names,
        "weights": weights.tolist(),
        "feature_paths": args.feature_paths,
        "run_roots": args.run_roots,
        "alignment": alignment,
        "prefix_isolation": prefix_isolation,
        "metric_definition": (
            "point-weighted MAPE over every future SOH trajectory point for "
            "100 prefixes per battery, excluding real SOH <= 0.01 to match "
            "official calculate_masked_metrics; this is not EOL or RUL MAPE"
        ),
        "evaluated_splits": list(args.splits),
        "train": split_results.get("train"),
        "val": split_results.get("val"),
        "test": split_results.get("test"),
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else None
        ),
        "ensemble_prediction_exports": (
            {
                split_name: f"{split_name}_ensemble_predictions_float16.npy"
                for split_name in args.splits
            }
            if args.save_ensemble_predictions
            else None
        ),
        "member_residual_exports": (
            {
                split_name: f"{split_name}_member_residuals_float16.npy"
                for split_name in args.splits
            }
            if args.save_member_residuals
            else None
        ),
    }
    (output_root / "summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
