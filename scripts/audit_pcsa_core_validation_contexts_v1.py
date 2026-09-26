"""Re-evaluate sealed-development validation checkpoints at K=10/25/50/100.

This is validation-only: it never opens the outer test loader and writes a
small JSON next to each completed development fit. It also repairs metrics for
fits started before the probe gained explicit context columns.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_moirai_battery_adapter_probe import PrefixDataset, evaluate  # noqa: E402
from src.models.moirai_battery_adapter import MoiraiBatteryAdapter  # noqa: E402


def evaluate_one(run_root: Path) -> dict:
    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Run is not complete: {run_root}")
    feature_path = Path(manifest["feature_path"])
    if not feature_path.is_absolute():
        feature_path = ROOT / feature_path
    data = np.load(feature_path, allow_pickle=False)
    feature_key = "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"
    families = data["canonical_dataset_id"].astype(str)
    family_to_id = {name: i for i, name in enumerate(sorted(set(families.tolist())))}
    family_id = np.asarray([family_to_id[name] for name in families], dtype=np.int64)
    split = data["split"]
    train_indices = np.flatnonzero(split == "train")
    val_indices = np.flatnonzero(split == "val")
    raw_physical = np.concatenate([data["soh_input"][..., None], data["cycle_features"]], axis=-1).astype(np.float32)
    mask = data["cycle_attn_mask"].astype(bool)
    train_valid = raw_physical[train_indices][mask[train_indices]]
    mean = train_valid.mean(axis=0)
    std = train_valid.std(axis=0)
    std[std < 1e-6] = 1.0
    physical = (raw_physical - mean) / std
    physical[~mask] = 0.0
    args = manifest
    model = MoiraiBatteryAdapter(
        moirai_dim=data[feature_key].shape[-1],
        physical_dim=physical.shape[-1],
        hidden_dim=int(args["hidden_dim"]),
        horizon=5000,
        anchor_count=int(args["anchor_count"]),
        pyramid_bins=(1, 4, 8),
        temporal_layers=int(args["temporal_layers"]),
        n_heads=4,
        dropout=float(args["dropout"]),
        residual_zero_init=args["trajectory_baseline"] != "none",
        adapter_variant=args["adapter_variant"],
        trajectory_decoder=args["trajectory_decoder"],
        trajectory_decoder_layers=int(args["trajectory_decoder_layers"]),
        token_normalization=args["token_normalization"],
        descriptor_auxiliary=float(args["descriptor_loss_weight"]) > 0.0,
        pattern_mode=args.get("pattern_mode", "on"),
        state_modulation_scope=args.get("state_modulation_scope", "both"),
        use_state_summary=args.get("use_state_summary"),
        state_feature_mask=tuple(args.get("state_feature_mask", [True] * 11)),
        state_mode=args.get("state_mode", "true"),
        state_summary_mode=args.get("state_summary_mode"),
        state_summary_slot=args.get("state_summary_slot"),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(run_root / "best_model.pt", map_location=device, weights_only=True))
    model.to(device)
    if args.get("state_profile_source") == "source_train_only":
        from scripts.run_moirai_battery_adapter_probe import source_train_state_profile
        model.set_state_profile(
            source_train_state_profile(model, physical, mask, train_indices, device)
        )
    model.use_trajectory_baseline = args["trajectory_baseline"] == "last_soh" or args["trajectory_decoder"] == "dual_coordinate"
    dataset_args = (
        data[feature_key], physical, mask, data["soh_trajectory"],
        data["trajectory_mask"].astype(bool), family_id, raw_physical[..., 0],
    )
    loader = DataLoader(PrefixDataset(val_indices, *dataset_args), batch_size=int(args["batch_size"]), shuffle=False, num_workers=0)
    metrics = evaluate(model, loader, device, include_context_metrics=True)
    selected = {f"k{k}_mape_percent": metrics.get(f"context_{k}_mape_percent") for k in (10, 25, 50, 100)}
    selected["all_contexts_mape_percent"] = metrics.get("mape_percent")
    selected["val_family_macro_mape_percent"] = metrics.get("family_macro_mape_percent")
    selected["feature_sha256"] = manifest["feature_sha256"]
    selected["run_root"] = str(run_root.relative_to(ROOT)).replace("\\", "/")
    (run_root / "validation_context_metrics.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(json.dumps(selected), flush=True)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", nargs="*")
    parser.add_argument("--dev-root", default="results/pcsa_core_mechanism_v1/dev")
    args = parser.parse_args()
    roots = [ROOT / value for value in args.run_root] if args.run_root else [p.parent for p in (ROOT / args.dev_root).glob("*/*/seed2024/run_manifest.json")]
    for root in roots:
        evaluate_one(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
