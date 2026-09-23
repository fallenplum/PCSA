from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.daprformer.moirai_encoder import (  # noqa: E402
    MoiraiFrozenFeatureExtractor,
)
from src.models.moirai_battery_adapter import (  # noqa: E402
    add_conditioned_residual_lora_to_moirai,
    apply_lora_to_moirai,
    curve_response_condition,
    load_conditioned_residual_lora_state_dict,
    load_lora_state_dict,
    set_conditioned_lora_context,
)

EXPERIMENT_ROOT = (
    PROJECT_ROOT / "experiments/moirai_battery_pretrain_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        default=str(EXPERIMENT_ROOT / "seed2021_unique_batteries.npz"),
    )
    parser.add_argument(
        "--output",
        default=str(EXPERIMENT_ROOT / "seed2021_moirai_cycle_features.npz"),
    )
    parser.add_argument(
        "--model",
        default="Salesforce/moirai-moe-1.0-R-small",
    )
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-cycles", type=int, default=0)
    parser.add_argument("--lora-checkpoint", default="")
    parser.add_argument(
        "--randomize-backbone-seed",
        type=int,
        default=-1,
        help=(
            "Reset the loaded Moirai architecture deterministically for a "
            "matched-capacity random-initialization control. Disabled at -1."
        ),
    )
    parser.add_argument(
        "--reuse-source-features",
        default="",
        help="Copy matching batteries from an existing feature NPZ.",
    )
    parser.add_argument(
        "--extract-split",
        choices=("all", "train", "val", "test"),
        default="all",
        help="Encode one split while retaining zero-filled corpus-shaped output.",
    )
    parser.add_argument(
        "--normalization-manifest",
        default="",
        help=(
            "Reuse curve-channel mean/std from a previously locked source feature "
            "manifest. This prevents target-domain normalization estimation during "
            "zero-shot evaluation."
        ),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backbone_checkpoint_audit(model_name: str) -> dict[str, object]:
    """Hash the local Hugging Face snapshot used by the frozen backbone."""
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        hub_root = Path(hub_cache)
    else:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub_root = hf_home / "hub"
    snapshots = hub_root / f"models--{model_name.replace('/', '--')}" / "snapshots"
    candidates = []
    if snapshots.is_dir():
        for snapshot in sorted(path for path in snapshots.iterdir() if path.is_dir()):
            files = sorted(
                path for path in snapshot.rglob("*")
                if path.is_file() and path.suffix.lower() in {".safetensors", ".bin", ".pt", ".json"}
            )
            if any(path.suffix.lower() in {".safetensors", ".bin", ".pt"} for path in files):
                candidates.append((snapshot, files))
    if len(candidates) != 1:
        return {
            "status": "unresolved",
            "repository": model_name,
            "snapshot_root": str(snapshots),
            "candidate_count": len(candidates),
            "reason": "expected exactly one local model snapshot with checkpoint weights",
        }
    snapshot, files = candidates[0]
    rows = []
    aggregate = hashlib.sha256()
    for path in files:
        entry = {
            "path": path.relative_to(snapshot).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        rows.append(entry)
        aggregate.update(entry["path"].encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(entry["size_bytes"]).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(entry["sha256"].encode("ascii"))
        aggregate.update(b"\n")
    return {
        "status": "resolved",
        "repository": model_name,
        "revision": snapshot.name,
        "files": rows,
        "aggregate_sha256": aggregate.hexdigest(),
        "hash_scope": "checkpoint weights and JSON configuration files in the resolved local snapshot",
    }


def main() -> int:
    args = parse_args()
    corpus_path = Path(args.corpus)
    if not corpus_path.is_absolute():
        corpus_path = PROJECT_ROOT / corpus_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corpus = np.load(corpus_path, allow_pickle=False)
    split = corpus["split"]
    extraction_split = (
        corpus["extraction_split"]
        if "extraction_split" in corpus.files
        else split
    )
    cycle_mask = corpus["cycle_attn_mask"].astype(bool)
    curves = corpus["cycle_curve_data"][:, :, :3].transpose(0, 1, 3, 2)
    curves = curves.astype(np.float32)
    observed = np.broadcast_to(
        cycle_mask[:, :, None, None],
        curves.shape,
    ).copy()
    normalization_manifest = None
    if args.normalization_manifest:
        normalization_path = Path(args.normalization_manifest)
        if not normalization_path.is_absolute():
            normalization_path = PROJECT_ROOT / normalization_path
        normalization_manifest = json.loads(
            normalization_path.read_text(encoding="utf-8")
        )
        means = np.asarray(
            normalization_manifest["train_channel_means"], dtype=np.float32
        )
        stds = np.asarray(
            normalization_manifest["train_channel_stds"], dtype=np.float32
        )
        if means.shape != (curves.shape[-1],) or stds.shape != means.shape:
            raise ValueError(
                "Normalization manifest channel statistics do not match corpus curves"
            )
        if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
            raise ValueError("Normalization manifest contains invalid channel statistics")
    else:
        train_indices = np.flatnonzero(extraction_split == "train")
        means = np.zeros(curves.shape[-1], dtype=np.float32)
        stds = np.ones(curves.shape[-1], dtype=np.float32)
        for channel in range(curves.shape[-1]):
            selected = curves[train_indices, ..., channel][
                observed[train_indices, ..., channel]
            ]
            if selected.size:
                means[channel] = float(selected.mean())
                standard_deviation = float(selected.std())
                if standard_deviation > 1e-6:
                    stds[channel] = standard_deviation
    values = (
        curves - means.reshape(1, 1, 1, -1)
    ) / stds.reshape(1, 1, 1, -1)
    values[~observed] = 0.0
    battery_indices, cycle_indices = np.nonzero(cycle_mask)
    if args.extract_split != "all":
        keep = extraction_split[battery_indices] == args.extract_split
        battery_indices = battery_indices[keep]
        cycle_indices = cycle_indices[keep]
    if args.max_cycles > 0:
        battery_indices = battery_indices[: args.max_cycles]
        cycle_indices = cycle_indices[: args.max_cycles]
    selected_values = values[battery_indices, cycle_indices]
    selected_observed = observed[battery_indices, cycle_indices]
    del values, observed, curves

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = MoiraiFrozenFeatureExtractor(
        model_name=args.model,
        patch_size=args.patch_size,
        device=device,
        local_files_only=True,
    )
    # The NoLoRA ablation is a frozen pretrained-backbone control.  Check the
    # actual module graph and parameter flags before extracting any features;
    # a silently attached adapter would invalidate the matched comparison.
    no_lora_module_names = [
        name for name, module in extractor.module.named_modules()
        if "lora" in name.lower() or "lora" in module.__class__.__name__.lower()
    ]
    no_lora_trainable_parameters = sum(
        parameter.numel()
        for parameter in extractor.module.parameters()
        if parameter.requires_grad
    )
    if not args.lora_checkpoint and no_lora_module_names:
        raise RuntimeError(
            "NoLoRA extraction found LoRA modules: "
            f"{no_lora_module_names[:10]}"
        )
    if not args.lora_checkpoint and no_lora_trainable_parameters:
        raise RuntimeError(
            "NoLoRA extraction found trainable backbone parameters: "
            f"{no_lora_trainable_parameters}"
        )
    random_init_manifest = None
    if args.randomize_backbone_seed >= 0:
        if args.lora_checkpoint:
            raise ValueError(
                "--randomize-backbone-seed cannot be combined with a LoRA checkpoint"
            )
        torch.manual_seed(args.randomize_backbone_seed)
        torch.cuda.manual_seed_all(args.randomize_backbone_seed)
        reset_modules = 0
        for child in extractor.module.modules():
            reset_parameters = getattr(child, "reset_parameters", None)
            if callable(reset_parameters):
                reset_parameters()
                reset_modules += 1
        extractor.module.to(device).eval()
        random_init_manifest = {
            "enabled": True,
            "seed": args.randomize_backbone_seed,
            "reset_modules": reset_modules,
            "scope": "matched Moirai architecture with reset weights; frozen feature control",
        }
    lora_manifest = None
    if args.lora_checkpoint:
        lora_path = Path(args.lora_checkpoint)
        if not lora_path.is_absolute():
            lora_path = PROJECT_ROOT / lora_path
        checkpoint = torch.load(
            lora_path,
            map_location=device,
            weights_only=False,
        )
        conditioned_config = checkpoint.get("conditioned_residual_config")
        if conditioned_config is None:
            config = checkpoint["lora_config"]
            replaced = apply_lora_to_moirai(
                extractor.module,
                rank=int(config["rank"]),
                alpha=float(config["alpha"]),
                dropout=float(config["dropout"]),
                target_names=config["target_names"],
            )
            load_lora_state_dict(
                extractor.module,
                checkpoint["lora_state"],
            )
        else:
            config = conditioned_config["base_lora_config"]
            replaced = apply_lora_to_moirai(
                extractor.module,
                rank=int(config["rank"]),
                alpha=float(config["alpha"]),
                dropout=float(config["dropout"]),
                target_names=config["target_names"],
            )
            add_conditioned_residual_lora_to_moirai(
                extractor.module,
                residual_rank=int(conditioned_config["residual_rank"]),
                residual_alpha=float(conditioned_config["residual_alpha"]),
                dropout=float(conditioned_config["dropout"]),
                condition_dim=int(conditioned_config["condition_dim"]),
                condition_hidden_dim=int(
                    conditioned_config["condition_hidden_dim"]
                ),
            )
            load_conditioned_residual_lora_state_dict(
                extractor.module,
                checkpoint["conditioned_residual_state"],
            )
        extractor.module.to(device).eval()
        lora_manifest = {
            "checkpoint": str(
                lora_path.relative_to(PROJECT_ROOT)
            ).replace("\\", "/"),
            "checkpoint_sha256": sha256(lora_path),
            "config": config,
            "conditioned_residual_config": conditioned_config,
            "targets": replaced,
        }
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(selected_values),
            torch.from_numpy(selected_observed),
            torch.from_numpy(cycle_indices.astype(np.float32) / 99.0),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    started = time.perf_counter()
    extracted = []
    with torch.no_grad():
        for batch_index, (
            batch_values,
            batch_observed,
            batch_position,
        ) in enumerate(loader):
            batch_values = batch_values.to(device)
            if (
                lora_manifest is not None
                and lora_manifest["conditioned_residual_config"] is not None
            ):
                condition = curve_response_condition(
                    batch_values,
                    batch_position.to(device),
                )
                if (
                    lora_manifest["conditioned_residual_config"][
                        "condition_mode"
                    ]
                    == "position_only"
                ):
                    condition = torch.cat(
                        [
                            torch.zeros_like(condition[..., :-1]),
                            condition[..., -1:],
                        ],
                        dim=-1,
                    )
                set_conditioned_lora_context(extractor.module, condition)
            try:
                features = extractor._encode_batch(
                    batch_values,
                    batch_observed.to(device),
                )
            finally:
                if (
                    lora_manifest is not None
                    and lora_manifest["conditioned_residual_config"] is not None
                ):
                    set_conditioned_lora_context(extractor.module, None)
            extracted.append(features.cpu().to(torch.float16).numpy())
            if (batch_index + 1) % 100 == 0:
                print(
                    f"encoded {min((batch_index + 1) * args.batch_size, len(selected_values))}"
                    f"/{len(selected_values)} cycles",
                    flush=True,
                )
    seconds = time.perf_counter() - started
    selected_features = np.concatenate(extracted, axis=0)
    feature_tensor = np.zeros(
        (
            len(cycle_mask),
            cycle_mask.shape[1],
            selected_features.shape[-1],
        ),
        dtype=np.float16,
    )
    feature_tensor[battery_indices, cycle_indices] = selected_features
    reused_manifest = None
    if args.reuse_source_features:
        reused_path = Path(args.reuse_source_features)
        if not reused_path.is_absolute():
            reused_path = PROJECT_ROOT / reused_path
        reused = np.load(reused_path, allow_pickle=False)
        reused_names = {
            str(name): index
            for index, name in enumerate(reused["file_name"].astype(str))
        }
        reused_tensor = reused["moirai_cycle_features"]
        copied = 0
        for target_index, name in enumerate(corpus["file_name"].astype(str)):
            source_index = reused_names.get(name)
            if source_index is None:
                continue
            feature_tensor[target_index] = reused_tensor[source_index]
            copied += 1
        reused_manifest = {
            "path": str(reused_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256(reused_path),
            "copied_batteries": copied,
        }
    extra_keys = {}
    for key in (
        "eol_threshold",
        "farasis_cell_id",
        "cell_type",
        "group_index",
        "input_eligible",
        "temperature_c",
        "condition_id",
        "target_domain",
        "canonical_dataset_id",
        "chemistry",
        "source_prefix",
    ):
        if key in corpus.files:
            extra_keys[key] = corpus[key]
    np.savez_compressed(
        output_path,
        split=split,
        file_name=corpus["file_name"],
        cycle_attn_mask=cycle_mask,
        moirai_cycle_features=feature_tensor,
        soh_input=corpus["soh_input"],
        cycle_features=corpus["cycle_features"],
        soh_trajectory=corpus["soh_trajectory"],
        trajectory_mask=corpus["trajectory_mask"],
        eol_index=corpus["eol_index"],
        nominal_capacity=corpus["nominal_capacity"],
        **extra_keys,
    )
    manifest = {
        "status": "complete",
        "corpus": str(corpus_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "corpus_sha256": sha256(corpus_path),
        "output": str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "output_sha256": sha256(output_path),
        "model": args.model,
        "backbone_checkpoint_audit": backbone_checkpoint_audit(args.model),
        "model_parameters": sum(
            parameter.numel()
            for parameter in extractor.module.parameters()
        ),
        "backbone_parameter_audit": {
            "total_parameters": sum(
                parameter.numel() for parameter in extractor.module.parameters()
            ),
            "trainable_parameters": no_lora_trainable_parameters,
            "lora_module_names": no_lora_module_names,
            "asserted_frozen": not bool(args.lora_checkpoint)
            and no_lora_trainable_parameters == 0,
        },
        "patch_size": args.patch_size,
        "feature_dim": extractor.feature_dim,
        "selected_cycles": len(selected_values),
        "extract_split": args.extract_split,
        "total_valid_cycles": int(cycle_mask.sum()),
        "batch_size": args.batch_size,
        "seconds": seconds,
        "device": str(device),
        "train_channel_means": means.tolist(),
        "train_channel_stds": stds.tolist(),
        "normalization": (
            {
                "mode": "reused_source_manifest",
                "source_manifest": str(normalization_path),
                "source_manifest_sha256": sha256(normalization_path),
            }
            if normalization_manifest is not None
            else {"mode": "computed_from_corpus_train_split"}
        ),
        "frozen_backbone": True,
        "battery_lora": lora_manifest,
        "random_init_control": random_init_manifest,
        "reused_source_features": reused_manifest,
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
