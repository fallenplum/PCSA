from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from torch.utils.data import DataLoader, Dataset
from uni2ts.common.torch_util import packed_causal_attention_mask
from uni2ts.model.moirai_moe import MoiraiMoEModule


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.moirai_battery_adapter import (  # noqa: E402
    apply_lora_to_moirai,
    lora_state_dict,
    trainable_parameter_count,
)


DEFAULT_CORPUS = (
    PROJECT_ROOT
    / "experiments/moirai_battery_pretrain_v1"
    / "seed2021_unique_batteries.npz"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "experiments/moirai_battery_pretrain_v1"
    / "lora_qv_r8_seed2021"
)


class AdjacentCycleDataset(Dataset):
    def __init__(
        self,
        curves: np.ndarray,
        physical: np.ndarray,
        battery_indices: np.ndarray,
        cycle_indices: np.ndarray,
        curve_mean: np.ndarray,
        curve_std: np.ndarray,
        velocity_targets: np.ndarray | None = None,
    ) -> None:
        self.curves = curves
        self.physical = physical
        self.battery_indices = battery_indices
        self.cycle_indices = cycle_indices
        self.curve_mean = curve_mean
        self.curve_std = curve_std
        self.velocity_targets = velocity_targets

    def __len__(self) -> int:
        return len(self.battery_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        battery = int(self.battery_indices[index])
        cycle = int(self.cycle_indices[index])
        curve = self.curves[battery, cycle, :3].T.astype(
            np.float32,
            copy=True,
        )
        curve = (curve - self.curve_mean) / self.curve_std
        if self.velocity_targets is None:
            velocity = self.physical[battery, cycle + 1] - self.physical[
                battery,
                cycle,
            ]
        else:
            velocity = self.velocity_targets[index]
        return torch.from_numpy(curve), torch.from_numpy(velocity.copy())


class BatteryDomainPretrainer(nn.Module):
    def __init__(
        self,
        module: MoiraiMoEModule,
        patch_size: int,
        mask_ratio: float,
    ) -> None:
        super().__init__()
        self.module = module
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.reconstruction_head = nn.Linear(module.d_model, self.patch_size)
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(module.d_model),
            nn.Linear(module.d_model, module.d_model // 2),
            nn.GELU(),
            nn.Linear(module.d_model // 2, 3),
        )

    def forward(
        self,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, time_steps, channels = values.shape
        pad = (-time_steps) % self.patch_size
        if pad:
            values = F.pad(values, (0, 0, 0, pad), value=0.0)
            time_steps = values.shape[1]
        token_steps = time_steps // self.patch_size
        target = rearrange(
            values,
            "b (seq p) c -> b (c seq) p",
            p=self.patch_size,
        )
        observed = torch.ones_like(target, dtype=torch.bool)
        if pad:
            valid_points = torch.ones(
                (batch, time_steps, channels),
                dtype=torch.bool,
                device=values.device,
            )
            valid_points[:, -pad:] = False
            observed = rearrange(
                valid_points,
                "b (seq p) c -> b (c seq) p",
                p=self.patch_size,
            )
        sample_id = repeat(
            torch.ones(
                (batch, token_steps),
                dtype=torch.long,
                device=values.device,
            ),
            "b seq -> b (c seq)",
            c=channels,
        )
        time_id = repeat(
            torch.arange(
                token_steps,
                dtype=torch.long,
                device=values.device,
            ),
            "seq -> b c seq",
            b=batch,
            c=channels,
        ).reshape(batch, channels * token_steps)
        variate_id = repeat(
            torch.arange(channels, dtype=torch.long, device=values.device),
            "c -> b c seq",
            b=batch,
            seq=token_steps,
        ).reshape(batch, channels * token_steps)
        patch_size = torch.full_like(sample_id, fill_value=self.patch_size)
        loc, scale = self.module.scaler(
            target,
            observed,
            sample_id,
            variate_id,
        )
        scaled_target = (target - loc) / scale
        token_mask = torch.rand(
            scaled_target.shape[:2],
            device=values.device,
        ) < self.mask_ratio
        token_mask[:, 0] = True
        masked_input = scaled_target.masked_fill(
            token_mask.unsqueeze(-1),
            0.0,
        )
        representations = F.silu(
            self.module.in_proj(masked_input, patch_size)
        )
        representations = self.module.feat_proj(
            representations,
            patch_size,
        )
        representations = representations + self.module.res_proj(
            masked_input,
            patch_size,
        )
        encoded = self.module.encoder(
            representations,
            packed_causal_attention_mask(sample_id, time_id),
            time_id=time_id,
            var_id=variate_id,
        )
        reconstruction = self.reconstruction_head(encoded)
        visible = (~token_mask).to(encoded.dtype)
        pooled = (encoded * visible.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / visible.sum(dim=1, keepdim=True).clamp_min(1.0)
        velocity = self.velocity_head(pooled)
        return reconstruction, scaled_target, token_mask, velocity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--model",
        default="Salesforce/moirai-moe-1.0-R-small",
    )
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--mask-ratio", type=float, default=0.30)
    parser.add_argument("--velocity-weight", type=float, default=0.20)
    parser.add_argument(
        "--shuffle-velocity-targets",
        action="store_true",
        help=(
            "Deterministically permute adjacent-cycle velocity targets within "
            "the training split while preserving curves, sample count, and steps."
        ),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    corpus_path = Path(args.corpus)
    if not corpus_path.is_absolute():
        corpus_path = PROJECT_ROOT / corpus_path
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    data = np.load(corpus_path, allow_pickle=False)
    split = data["split"]
    train_batteries = np.flatnonzero(split == "train")
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    curves = data["cycle_curve_data"]
    raw_physical = np.concatenate(
        [
            data["soh_input"][..., None],
            data["cycle_features"],
        ],
        axis=-1,
    ).astype(np.float32)

    train_curve = curves[train_batteries, :, :3].transpose(0, 1, 3, 2)
    train_valid = np.broadcast_to(
        cycle_mask[train_batteries, :, None, None],
        train_curve.shape,
    )
    curve_mean = np.zeros(3, dtype=np.float32)
    curve_std = np.ones(3, dtype=np.float32)
    for channel in range(3):
        selected = train_curve[..., channel][
            train_valid[..., channel]
        ].astype(np.float32)
        curve_mean[channel] = float(selected.mean())
        standard_deviation = float(selected.std())
        curve_std[channel] = max(standard_deviation, 1e-6)
    del train_curve, train_valid

    physical_valid = raw_physical[train_batteries][cycle_mask[train_batteries]]
    physical_mean = physical_valid.mean(axis=0)
    physical_std = physical_valid.std(axis=0)
    physical_std[physical_std < 1e-6] = 1.0
    physical = (raw_physical - physical_mean) / physical_std
    physical[~cycle_mask] = 0.0
    pair_batteries = []
    pair_cycles = []
    for battery in train_batteries:
        valid_pairs = cycle_mask[battery, :-1] & cycle_mask[battery, 1:]
        cycles = np.flatnonzero(valid_pairs)
        pair_batteries.extend([int(battery)] * len(cycles))
        pair_cycles.extend(cycles.tolist())
    pair_batteries_array = np.asarray(pair_batteries, dtype=np.int64)
    pair_cycles_array = np.asarray(pair_cycles, dtype=np.int64)
    velocity_targets = None
    velocity_target_permutation_sha256 = None
    if args.shuffle_velocity_targets:
        velocity_targets = (
            physical[pair_batteries_array, pair_cycles_array + 1]
            - physical[pair_batteries_array, pair_cycles_array]
        ).astype(np.float32)
        permutation = np.random.default_rng(args.seed + 99173).permutation(
            len(velocity_targets)
        )
        velocity_targets = velocity_targets[permutation]
        velocity_target_permutation_sha256 = hashlib.sha256(
            permutation.astype(np.int64, copy=False).tobytes()
        ).hexdigest()
    dataset = AdjacentCycleDataset(
        curves=curves,
        physical=physical,
        battery_indices=pair_batteries_array,
        cycle_indices=pair_cycles_array,
        curve_mean=curve_mean,
        curve_std=curve_std,
        velocity_targets=velocity_targets,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = MoiraiMoEModule.from_pretrained(
        args.model,
        local_files_only=True,
    )
    replaced = apply_lora_to_moirai(
        module,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.lora_dropout,
    )
    model = BatteryDomainPretrainer(
        module=module,
        patch_size=args.patch_size,
        mask_ratio=args.mask_ratio,
    ).to(device)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda",
    )
    manifest: dict[str, Any] = {
        "status": "running",
        "corpus": str(corpus_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "corpus_sha256": sha256(corpus_path),
        "model": args.model,
        "seed": args.seed,
        "train_split_only": True,
        "train_batteries": len(train_batteries),
        "adjacent_cycle_pairs": len(dataset),
        "patch_size": args.patch_size,
        "mask_ratio": args.mask_ratio,
        "velocity_weight": args.velocity_weight,
        "shuffle_velocity_targets": args.shuffle_velocity_targets,
        "velocity_target_permutation_sha256": (
            velocity_target_permutation_sha256
        ),
        "lora": {
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": args.lora_dropout,
            "targets": replaced,
            "trainable_backbone_parameters": trainable_parameter_count(module),
        },
        "total_trainable_parameters": sum(
            parameter.numel() for parameter in trainable_parameters
        ),
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "effective_batch_size": (
            args.batch_size * args.gradient_accumulation
        ),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "curve_mean": curve_mean.tolist(),
        "curve_std": curve_std.tolist(),
        "physical_mean": physical_mean.tolist(),
        "physical_std": physical_std.tolist(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.strip(),
        "device": str(device),
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    history = []
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    optimizer_steps = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_index, (values, velocity_target) in enumerate(loader, 1):
            values = values.to(device, non_blocking=True)
            velocity_target = velocity_target.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                reconstruction, target, mask, velocity = model(values)
                reconstruction_loss = F.smooth_l1_loss(
                    reconstruction[mask],
                    target[mask],
                )
                velocity_loss = F.smooth_l1_loss(
                    velocity,
                    velocity_target,
                )
                loss = (
                    reconstruction_loss
                    + args.velocity_weight * velocity_loss
                )
                scaled_loss = loss / args.gradient_accumulation
            scaler.scale(scaled_loss).backward()
            global_step += 1
            should_step = (
                global_step % args.gradient_accumulation == 0
                or batch_index == len(loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "optimizer_step": optimizer_steps,
                "total_loss": float(loss.detach()),
                "reconstruction_loss": float(
                    reconstruction_loss.detach()
                ),
                "velocity_loss": float(velocity_loss.detach()),
                "seconds": time.perf_counter() - started,
            }
            history.append(row)
            if global_step == 1 or global_step % 20 == 0:
                print(json.dumps(row), flush=True)
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop = True
                break
        if stop:
            break

    seconds = time.perf_counter() - started
    checkpoint_path = output_root / "lora_checkpoint.pt"
    torch.save(
        {
            "lora_state": lora_state_dict(module),
            "lora_config": {
                "rank": args.rank,
                "alpha": args.alpha,
                "dropout": args.lora_dropout,
                "target_names": ["q_proj", "v_proj"],
            },
            "pretraining_config": vars(args),
            "curve_mean": curve_mean,
            "curve_std": curve_std,
            "physical_mean": physical_mean,
            "physical_std": physical_std,
        },
        checkpoint_path,
    )
    with (output_root / "training_history.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    tail = history[-min(20, len(history)) :]
    summary = {
        "status": "complete",
        "global_steps": global_step,
        "optimizer_steps": optimizer_steps,
        "seconds": seconds,
        "steps_per_second": global_step / max(seconds, 1e-9),
        "tail_total_loss": float(
            np.mean([row["total_loss"] for row in tail])
        ),
        "tail_reconstruction_loss": float(
            np.mean([row["reconstruction_loss"] for row in tail])
        ),
        "tail_velocity_loss": float(
            np.mean([row["velocity_loss"] for row in tail])
        ),
        "checkpoint": str(
            checkpoint_path.relative_to(PROJECT_ROOT)
        ).replace("\\", "/"),
        "checkpoint_sha256": sha256(checkpoint_path),
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated() / 1024**2
            if device.type == "cuda"
            else 0.0
        ),
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    manifest.update(summary)
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
