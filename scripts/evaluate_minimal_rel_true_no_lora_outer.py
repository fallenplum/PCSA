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
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_pcsa_minimal_model_r4 import (  # noqa: E402
    MinimalPrefixDataset,
    MinimalAnchoredTrajectoryModel,
    configure_deterministic_strict,
    evaluate,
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
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--deterministic-strict", action="store_true")
    parser.add_argument("--amp", choices=("on", "off"), default="on")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.deterministic_strict:
        configure_deterministic_strict()
    set_seed(args.seed)

    feature_path = Path(args.feature_path).resolve()
    output_root = Path(args.output_root).resolve()
    best_model = output_root / "best_model.pt"
    lock = output_root / "VALIDATION_LOCK.json"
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
    dataset = MinimalPrefixDataset(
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
    metrics = evaluate(
        model,
        loader,
        device,
        amp_enabled=device.type == "cuda" and args.amp == "on",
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
        "test_metrics": metrics,
        "test_status": "evaluated_once_after_validation_lock",
        "outer_test": "opened_after_validation_lock",
    }
    (output_root / "outer_test_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
