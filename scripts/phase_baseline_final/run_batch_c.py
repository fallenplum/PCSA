#!/usr/bin/env python3
"""Phase Baselines-9 Fix & Extension — Stage 2A: Batch C (DLinear P0 + ConvTimeNet P1).

Strict Protocol:
  - Uses official BatteryMFormer repo models/DLinear.py & models/ConvTimeNet.py
    and official train_dlinear.sh / train_convtimenet.sh hyperparameters.
  - BatteryLife V10, Liion_split_seed2024 (Train_578 -> VAL_183), test_accessed = False.
  - S in {10, 25, 50, 100}, seed in {42, 2024}, RTX A6000.
  - Post-training c > S Gaussian-noise causality assertion (< 1e-6) required.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

import scripts.phase_baselines_9.run_baselines_9 as b9
from scripts.phase6.common import resolve_and_verify_device

BATCH_C_MODELS = ("DLinear", "ConvTimeNet")


def get_batch_c_hyperparams(model_name: str, seed: int) -> SimpleNamespace:
    base = dict(
        model=model_name,
        seed=seed,
        task_name="soh_forecast",
        input_mode="current_voltage",
        seq_len=1,
        pred_len=b9.PRED_LEN,
        early_cycle_threshold=b9.EARLY_CYCLE_THRESHOLD,
        charge_discharge_length=300,
        eol_threshold=b9.EOL_THRESHOLD,
        enc_in=3,
        dec_in=3,
        c_out=1,
        d_model=128,
        n_heads=4,
        e_layers=4,
        d_layers=2,
        d_ff=256,
        dropout=0.2,
        activation="gelu",
        factor=1,
        output_attention=False,
        embed="timeF",
        freq="h",
        use_norm=True,
        moving_avg=25,
        batch_size=512,
        grad_accum=1,
        weight_decay=0.01,
        train_epochs=250,
        patience=50,
        lradj="constant",
        warmup_epochs=5,
        grad_clip=1.0,
        lambda_mono=0.0,
        lambda_smooth=0.0,
    )
    if model_name == "DLinear":
        # Official train_dlinear.sh: lr=1e-4, bs=512, epochs=250, patience=50, wd=0.01, lradj=constant
        base.update(learning_rate=1e-4, batch_size=512, grad_accum=1)
    elif model_name == "ConvTimeNet":
        # Official train_convtimenet.sh: lr=5e-5, bs=512, epochs=250, patience=50, wd=0.01, lradj=constant
        base.update(learning_rate=5e-5, batch_size=512, grad_accum=1)
    else:
        raise ValueError(f"Unsupported Batch C model: {model_name}")
    return SimpleNamespace(**base)


def build_batch_c_instance(model_name: str, cfg: SimpleNamespace, bmf_repo_dir: Path) -> Tuple[torch.nn.Module, int, int]:
    if str(bmf_repo_dir) not in sys.path:
        sys.path.insert(0, str(bmf_repo_dir))
    if model_name == "DLinear":
        from models import DLinear  # type: ignore
        model = DLinear.Model(cfg)
    elif model_name == "ConvTimeNet":
        from models import ConvTimeNet  # type: ignore
        model = ConvTimeNet.Model(cfg)
    else:
        raise ValueError(f"Unsupported Batch C model: {model_name}")
    total_p = sum(p.numel() for p in model.parameters())
    return model, int(total_p), int(total_p)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Baselines-9 Fix & Extension: Batch C Runner")
    ap.add_argument("--model", type=str, required=True, choices=list(BATCH_C_MODELS))
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--bmf-repo-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/third_party/batterymformer_official")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--bmf-cache-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/bmf_v10_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_final")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    # Patch b9 hooks cleanly for Batch C models
    b9.ALL_NEW_MODELS = BATCH_C_MODELS
    b9.get_model_hyperparams = get_batch_c_hyperparams
    b9.build_model_instance = build_batch_c_instance

    data = b9._load_v10_data(args)
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[Batch-C] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}, model={args.model}", flush=True)
    b9.run_train_model(args, data, device)


if __name__ == "__main__":
    main()
