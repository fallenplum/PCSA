"""Evaluate one trained Minimal-REL-TRUE cell on its sealed outer test set.

Training and checkpoint selection are completed by the formal matrix runner
with ``--skip-test``.  This script is invoked only after a validation lock has
been written, so the test labels are consumed in a separate one-shot step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_pcsa_minimal_model_r4 import (  # noqa: E402
    MinimalAnchoredTrajectoryModel,
    configure_deterministic_strict,
    set_seed,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--model-root",
        default="",
        help="Existing sealed cell containing best_model.pt and VALIDATION_LOCK.json",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--deterministic-strict", action="store_true")
    parser.add_argument("--amp", choices=("on", "off"), default="on")
    return parser.parse_args()


class MinimalK100Dataset(Dataset):
    """One sealed K=100 prefix per held-out battery.

    The primary paper metric is defined per battery.  Keeping one row per
    battery here prevents the previous evaluator from silently weighting a
    battery by its number of future SOH points.
    """

    def __init__(
        self,
        battery_indices: np.ndarray,
        moirai_features: np.ndarray,
        cycle_mask: np.ndarray,
        trajectory: np.ndarray,
        trajectory_mask: np.ndarray,
        soh_input: np.ndarray,
    ) -> None:
        self.battery_indices = battery_indices.astype(np.int64, copy=False)
        self.moirai_features = moirai_features
        self.cycle_mask = cycle_mask
        self.trajectory = trajectory
        self.trajectory_mask = trajectory_mask
        self.soh_input = soh_input

    def __len__(self) -> int:
        return int(len(self.battery_indices))

    def __getitem__(self, index: int):
        battery = int(self.battery_indices[index])
        context = 100
        prefix_mask = self.cycle_mask[battery].copy()
        prefix_mask[context:] = False
        stored_target_mask = self.trajectory_mask[battery]
        valid_target_indices = np.flatnonzero(stored_target_mask)
        if not len(valid_target_indices):
            raise ValueError(f"Battery {battery} has no valid target")
        eol_cycle = int(valid_target_indices[-1]) + 1
        target_mask = np.zeros_like(stored_target_mask)
        if context < eol_cycle:
            target_mask[context:eol_cycle] = True
        return (
            torch.from_numpy(self.moirai_features[battery]),
            torch.from_numpy(prefix_mask),
            torch.from_numpy(self.trajectory[battery]),
            torch.from_numpy(target_mask),
            torch.tensor(self.soh_input[battery, context - 1], dtype=torch.float32),
            torch.tensor(battery, dtype=torch.long),
        )


def evaluate_k100_per_battery(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    file_names: np.ndarray,
    dataset_ids: np.ndarray,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Return point diagnostic plus the paper's per-battery K=100 records."""

    model.eval()
    point_percentage_sum = 0.0
    point_count = 0
    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for moirai, cycle_mask, target, target_mask, baseline, battery_index in loader:
            moirai = moirai.to(device, non_blocking=True)
            cycle_mask = cycle_mask.to(device, non_blocking=True).bool()
            target = target.to(device, non_blocking=True)
            target_mask = target_mask.to(device, non_blocking=True).bool()
            baseline = baseline.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                prediction = model(
                    moirai,
                    cycle_mask,
                    trajectory_baseline=baseline,
                )
            prediction_f32 = prediction.float()
            target_f32 = target.float()
            for row_index, battery_tensor in enumerate(battery_index):
                mask = target_mask[row_index]
                values = (prediction_f32[row_index] - target_f32[row_index]) * 0.2
                target_real = target_f32[row_index] * 0.2 + 0.8
                values = (values.abs() / target_real.clamp_min(0.01))[mask]
                if values.numel() == 0:
                    raise ValueError(f"Battery {int(battery_tensor)} has no K=100 future points")
                battery_mape = 100.0 * float(values.mean())
                point_percentage_sum += float(values.sum())
                point_count += int(values.numel())
                battery = int(battery_tensor)
                rows.append(
                    {
                        "battery_index": battery,
                        "file_name": str(file_names[battery]),
                        "canonical_dataset_id": str(dataset_ids[battery]),
                        "future_points": int(values.numel()),
                        "k100_mape_percent": battery_mape,
                    }
                )
    if not rows:
        raise ValueError("No held-out batteries were evaluated")
    return (
        {
            "k100_point_weighted_mape_percent": 100.0 * point_percentage_sum / max(1, point_count),
            "k100_per_battery_macro_mape_percent": float(
                np.mean([float(row["k100_mape_percent"]) for row in rows])
            ),
            "k100_future_points": point_count,
        },
        rows,
    )


def main() -> int:
    args = parse_args()
    if args.deterministic_strict:
        configure_deterministic_strict()
    set_seed(args.seed)

    feature_path = Path(args.feature_path).resolve()
    output_root = Path(args.output_root).resolve()
    model_root = Path(args.model_root).resolve() if args.model_root else output_root
    output_root.mkdir(parents=True, exist_ok=True)
    best_model = model_root / "best_model.pt"
    lock = model_root / "VALIDATION_LOCK.json"
    if not lock.is_file():
        raise RuntimeError(f"Validation lock is missing: {lock}")
    if not best_model.is_file():
        raise RuntimeError(f"Best checkpoint is missing: {best_model}")

    data = np.load(feature_path, allow_pickle=False)
    feature_key = (
        "backbone_cycle_features"
        if "backbone_cycle_features" in data.files
        else "moirai_cycle_features"
    )
    split = data["split"]
    test_indices = np.flatnonzero(split == "test")
    moirai_features = data[feature_key]
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    trajectory = data["soh_trajectory"].astype(np.float32)
    trajectory_mask = data["trajectory_mask"].astype(bool)
    soh_input = data["soh_input"].astype(np.float32)
    file_names = data["file_name"]
    dataset_ids = data["canonical_dataset_id"]
    dataset = MinimalK100Dataset(
        test_indices,
        moirai_features,
        cycle_mask,
        trajectory,
        trajectory_mask,
        soh_input,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MinimalAnchoredTrajectoryModel(
        moirai_dim=moirai_features.shape[-1],
        hidden_dim=128,
        horizon=5000,
        anchor_count=128,
        temporal_layers=2,
        n_heads=4,
        dropout=0.2,
    ).to(device)
    model.use_trajectory_baseline = True
    state = torch.load(best_model, map_location=device, weights_only=True)
    model.load_state_dict(state)
    metrics, battery_metrics = evaluate_k100_per_battery(
        model,
        loader,
        device,
        amp_enabled=device.type == "cuda" and args.amp == "on",
        file_names=file_names,
        dataset_ids=dataset_ids,
    )
    payload = {
        "status": "complete",
        "protocol": "PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1",
        "seed": args.seed,
        "feature_path": str(feature_path),
        "feature_sha256": sha256(feature_path),
        "best_model_sha256": sha256(best_model),
        "test_batteries": int(len(test_indices)),
        "test_prefix_samples": int(len(dataset)),
        "context_cycles": 100,
        "metric_definition": (
            "per-battery MAPE over future SOH trajectory slice [100:eol), "
            "then seed-average per battery, dataset mean, and equal-weight 10-dataset macro"
        ),
        "test_metrics": metrics,
        "battery_metrics": battery_metrics,
        "test_status": "metric_recomputed_posthoc_from_existing_sealed_checkpoint",
        "outer_test": "recomputed_from_existing_sealed_checkpoint_after_validation_lock",
    }
    (output_root / "outer_test_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
