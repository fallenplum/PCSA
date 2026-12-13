#!/usr/bin/env python3
"""Phase Baseline-PINN-LiPM: Official LiPM (LiPM-Scratch & LiPM-TrainOnly).

Directly reuses official JuRenGithub/LiPM (commit 0c0acba145c9fbe6b65d1f4699d671eca1142a9f)
battery_model.py & iTransformer.py with ZERO edits to official backbone code:
  - Preserves IrregularRoPE, iBlock local irregular-patch encoder, and cross-patch TransformerBlock.
  - Official setting_2 (d_model=256, n_head=8, n_layer=6, emb_dim=256, down_dim=256, down_n_head=8).
  - Pretraining (--mode pretrain): STRICTLY Train_578 cycles c=1..100 ONLY using official
    BatteryNet.forward() (MMAE + CIR objectives, weight_MAE=1.0, weight_Q=1.0). ZERO external weights!
  - Downstream (--mode finetune --variant scratch|trainonly):
      * Calls net.backbone(vc, t, tm, pm) directly (avoiding official get_emb() no_grad/detach trap)
        and verifies non-zero gradients flow into backbone parameters.
      * Identical encoder config, compact B3 spline trajectory head (~125K params, ~2.3% of total),
        causal 17-d condition + anchor a_S fusion, and optimizer/scheduler for Scratch & TrainOnly.
      * Strict c > S Gaussian-noise perturbation causality assertion (< 1e-6).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import random
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
from scripts.phase_q1.run_phase_q1 import SEEDS, evaluate_predictions_full

M_CYCLES_MAX = 16  # Evenly-spaced valid cycles <= S (lossless for S=10, dense for S=25/50/100)
PATCH_NUM = 16
PATCH_LEN = 64
D_HEAD_BASIS = 36


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_lipm_config() -> SimpleNamespace:
    """Official LiPM setting_2 configuration (d_model=256, n_head=8, n_layer=6)."""
    cfg = SimpleNamespace(
        task="ir_pretrain",
        d_model=256,
        emb_dim=256,
        n_head=8,
        n_layer=6,
        q_k_dim=32,   # d_model // n_head
        v_dim=32,     # d_model // n_head
        dp=0.1,
        n_var=2,
        norm="rsm",
        pre_norm=1,
        patch_len=PATCH_LEN,
        patch_num=PATCH_NUM,
        patch_stride=-1,
        channel_ratio=0.3,
        patch_ratio=0.3,
        weight_MAE=1.0,
        weight_Q=1.0,
        down_dim=256,
        down_n_head=8,
        max_iter=50000,
    )
    return cfg


def _select_causal_cycles(cyc_valid_row: np.ndarray, S: int, m_max: int = M_CYCLES_MAX) -> Tuple[np.ndarray, int]:
    """Deterministically select up to m_max evenly-spaced valid cycles strictly in [0, S-1]."""
    idx = np.nonzero(cyc_valid_row[:S])[0]
    n_v = int(idx.size)
    out = np.zeros(m_max, dtype=np.int64)
    if n_v == 0:
        return out, 0
    if n_v <= m_max:
        out[:n_v] = idx
        return out, n_v
    sel = idx[np.linspace(0, n_v - 1, m_max).round().astype(np.int64)]
    out[:] = sel
    return out, m_max


class LiPMPretrainCycleDataset(Dataset):
    """Official LiPM MMAE + CIR pretraining dataset: strictly Train_578 cycles c=1..100 ONLY."""

    def __init__(
        self,
        vc: np.ndarray,        # [N, 100, 16, 64, 2]
        qdqc: np.ndarray,      # [N, 100, 16, 64, 2]
        t: np.ndarray,         # [N, 100, 16, 64]
        tm: np.ndarray,        # [N, 100, 16, 64]
        pm: np.ndarray,        # [N, 100, 16]
        cyc_valid: np.ndarray, # [N, 100]
        vc_mean: np.ndarray,
        vc_std: np.ndarray,
    ) -> None:
        self.vc = vc
        self.qdqc = qdqc
        self.t = t
        self.tm = tm
        self.pm = pm
        self.vc_mean = vc_mean.astype(np.float32).reshape(1, 1, 2)
        self.vc_std = vc_std.astype(np.float32).reshape(1, 1, 2)
        self.items: List[Tuple[int, int]] = []
        N, C = cyc_valid.shape
        for i in range(N):
            for c in range(C):
                if cyc_valid[i, c] and pm[i, c].any():
                    self.items.append((i, c))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        i, c = self.items[idx]
        tm_raw = self.tm[i, c].astype(np.int64)                  # [16, 64]
        pm_raw = self.pm[i, c].astype(np.int64)                  # [16]
        tm_f = tm_raw[:, :, None].astype(np.float32)
        vc_c = (((self.vc[i, c].astype(np.float32) - self.vc_mean) / self.vc_std) * tm_f).astype(np.float32)
        vc_c = np.clip(vc_c, -10.0, 10.0)
        q_c = (self.qdqc[i, c].astype(np.float32) * tm_f).astype(np.float32)
        t_raw = self.t[i, c].astype(np.float32)

        # Official Basic_ir prepends emb_token time=0 and mask=1 at dim=1
        t_full = np.concatenate([np.zeros((PATCH_NUM, 1), dtype=np.float32), t_raw], axis=1)
        tm_full = np.concatenate([np.ones((PATCH_NUM, 1), dtype=np.int64), tm_raw], axis=1)
        return (
            torch.from_numpy(vc_c),
            torch.from_numpy(q_c),
            torch.from_numpy(t_full),
            torch.from_numpy(tm_full),
            torch.from_numpy(pm_raw),
        )


class LiPMTrajectoryDataset(Dataset):
    """Downstream early-cycle trajectory dataset for S in {10, 25, 50, 100}."""

    def __init__(
        self,
        vc: np.ndarray,
        t: np.ndarray,
        tm: np.ndarray,
        pm: np.ndarray,
        cyc_valid: np.ndarray,
        vc_mean: np.ndarray,
        vc_std: np.ndarray,
        z_static_13d: np.ndarray,
        anchor: np.ndarray,         # [N, 4]
        soh_target: np.ndarray,     # [N, 5000]
        soh_valid: np.ndarray,      # [N, 5000]
        eol_cyc: np.ndarray,        # [N]
    ) -> None:
        self.vc = vc
        self.t = t
        self.tm = tm
        self.pm = pm
        self.cyc_valid = cyc_valid
        self.vc_mean = vc_mean.astype(np.float32).reshape(1, 1, 1, 2)
        self.vc_std = vc_std.astype(np.float32).reshape(1, 1, 1, 2)
        self.z_static = z_static_13d.astype(np.float32)
        self.anchor = anchor.astype(np.float32)
        self.soh_target = soh_target.astype(np.float32)
        self.soh_valid = soh_valid.astype(bool)
        self.eol_cyc = eol_cyc.astype(np.int64)
        self.pairs = [(i, si) for i in range(vc.shape[0]) for si in range(len(PREFIX_GRID))]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        i, si = self.pairs[idx]
        S = int(PREFIX_GRID[si])
        sel, n_v = _select_causal_cycles(self.cyc_valid[i], S, M_CYCLES_MAX)

        vc_m = np.zeros((M_CYCLES_MAX, PATCH_NUM, PATCH_LEN, 2), dtype=np.float32)
        t_m = np.zeros((M_CYCLES_MAX, PATCH_NUM, PATCH_LEN + 1), dtype=np.float32)
        tm_m = np.zeros((M_CYCLES_MAX, PATCH_NUM, PATCH_LEN + 1), dtype=np.int64)
        tm_m[:, :, 0] = 1
        pm_m = np.zeros((M_CYCLES_MAX, PATCH_NUM), dtype=np.int64)
        cmask = np.zeros((M_CYCLES_MAX,), dtype=np.float32)

        if n_v > 0:
            c_idx = sel[:n_v]
            tm_raw = self.tm[i, c_idx].astype(np.int64)
            pm_raw = self.pm[i, c_idx].astype(np.int64)
            vc_raw = ((self.vc[i, c_idx].astype(np.float32) - self.vc_mean) / self.vc_std) * tm_raw[:, :, :, None]
            vc_m[:n_v] = np.clip(vc_raw, -10.0, 10.0)
            t_m[:n_v, :, 1:] = self.t[i, c_idx].astype(np.float32)
            tm_m[:n_v, :, 1:] = tm_raw
            pm_m[:n_v] = pm_raw
            cmask[:n_v] = 1.0

        # Causal 15-d metadata: 13-d static condition + anchor a_S + log(S/100)
        a_s = float(self.anchor[i, si])
        meta_15 = np.concatenate([
            self.z_static[i],
            np.array([a_s, math.log(float(S)) / math.log(100.0)], dtype=np.float32),
        ], axis=0)

        # Future delta SOH target [MAX_TARGET_LEN]
        T_full = self.soh_target.shape[1]
        eol_i = int(min(self.eol_cyc[i], T_full))
        rem = min(MAX_TARGET_LEN, max(eol_i - S, 0))
        d_tgt = np.zeros((MAX_TARGET_LEN,), dtype=np.float32)
        d_mask = np.zeros((MAX_TARGET_LEN,), dtype=np.float32)
        if rem > 0:
            vm = self.soh_valid[i, S : S + rem]
            d_tgt[:rem] = np.where(vm, self.soh_target[i, S : S + rem] - a_s, 0.0)
            d_mask[:rem] = vm.astype(np.float32)

        return (
            torch.from_numpy(vc_m),
            torch.from_numpy(t_m),
            torch.from_numpy(tm_m),
            torch.from_numpy(pm_m),
            torch.from_numpy(cmask),
            torch.from_numpy(meta_15),
            torch.from_numpy(d_tgt),
            torch.from_numpy(d_mask),
        )


class LiPMTrajectoryForecaster(nn.Module):
    """Official LiPM iTransformer backbone + compact smooth B3 trajectory head (~125K head params)."""

    def __init__(self, backbone: nn.Module, emb_dim: int, m_b3: np.ndarray, meta_dim: int = 15) -> None:
        super().__init__()
        self.backbone = backbone
        self.emb_dim = emb_dim
        self.cyc_attn = nn.Linear(emb_dim, 1)
        self.head_proj = nn.Sequential(
            nn.Linear(3 * emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        n_knots = int(m_b3.shape[0])
        self.traj_mlp = nn.Sequential(
            nn.Linear(128 + meta_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_knots),
        )
        self.register_buffer("m_b3", torch.from_numpy(m_b3.astype(np.float32)))  # [36, MAX_TARGET_LEN]

    def forward(
        self,
        vc: torch.Tensor,     # [B, M, 16, 64, 2]
        t: torch.Tensor,      # [B, M, 16, 65]
        tm: torch.Tensor,     # [B, M, 16, 65]
        pm: torch.Tensor,     # [B, M, 16]
        cmask: torch.Tensor,  # [B, M]
        meta: torch.Tensor,   # [B, 15]
    ) -> torch.Tensor:
        B, M = vc.shape[0], vc.shape[1]
        # Pack ONLY valid cycles for fast, zero-padding-contamination backbone forward!
        valid_flat = cmask.reshape(-1) > 0.5
        z_cyc = torch.zeros((B * M, self.emb_dim), device=vc.device, dtype=torch.float32)
        if valid_flat.any():
            vc_v = vc.reshape(B * M, PATCH_NUM, PATCH_LEN, 2)[valid_flat]
            t_v = t.reshape(B * M, PATCH_NUM, PATCH_LEN + 1)[valid_flat]
            tm_v = tm.reshape(B * M, PATCH_NUM, PATCH_LEN + 1)[valid_flat]
            pm_v = pm.reshape(B * M, PATCH_NUM)[valid_flat]

            # DIRECTLY call self.backbone (NEVER get_emb() which uses no_grad/detach!)
            h_p = self.backbone(vc_v, t_v, tm_v, pm_v).float()  # [N_v, 16, emb_dim]
            pm_f = pm_v.float().unsqueeze(-1)
            z_v = (h_p * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp_min(1.0)
            z_cyc[valid_flat] = z_v

        z_cyc = z_cyc.view(B, M, self.emb_dim)
        # Masked attention pooling across valid prefix cycles
        logits = self.cyc_attn(z_cyc).squeeze(-1)
        logits = logits.masked_fill(cmask < 0.5, -1e9)
        w = torch.softmax(logits, dim=-1) * cmask
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        z_pool = torch.bmm(w.unsqueeze(1), z_cyc).squeeze(1)

        # First & last valid cycle embeddings (strictly causal <= S)
        z_first = z_cyc[:, 0, :]
        last_idx = (cmask.sum(dim=1).long() - 1).clamp(min=0, max=M - 1)
        z_last = z_cyc[torch.arange(B, device=vc.device), last_idx]
        z_diff = z_last - z_first

        h = self.head_proj(torch.cat([z_pool, z_last, z_diff], dim=-1))
        coeff = self.traj_mlp(torch.cat([h, meta], dim=-1))  # [B, 36]
        delta_pred = torch.matmul(coeff, self.m_b3)  # [B, MAX_TARGET_LEN]
        return delta_pred


def _cell_equal_masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sq = ((pred - target) ** 2) * mask
    cnt = mask.sum(dim=1)
    valid = cnt > 0.5
    if not valid.any():
        return sq.sum() * 0.0
    per_row = sq[valid].sum(dim=1) / cnt[valid]
    return per_row.mean()


def run_pretrain(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    if str(args.lipm_repo_dir) not in sys.path:
        sys.path.insert(0, str(args.lipm_repo_dir))
    from LiPM.battery_model import BatteryNet  # type: ignore

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    pre_ds = LiPMPretrainCycleDataset(
        data["tr_vc"], data["tr_qdqc"], data["tr_t"], data["tr_tm"], data["tr_pm"],
        data["tr_cv"], data["vc_mean"], data["vc_std"],
    )
    print(f"[LiPM-Pretrain] Train_578 ONLY valid cycles (c=1..100): {len(pre_ds)} (ZERO VAL/Test access)", flush=True)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        ckpt_path = runs_dir / f"LiPM_TrainOnly_pretrain_s{sd}.pt"
        log_path = runs_dir / f"LiPM_TrainOnly_pretrain_s{sd}_log.json"
        if args.skip_existing and ckpt_path.exists() and log_path.exists():
            print(f"[SKIP] LiPM pretrain s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        cfg = get_lipm_config()
        net = BatteryNet(cfg).to(device)
        tot_p = int(sum(p.numel() for p in net.parameters()))
        bb_p = int(sum(p.numel() for p in net.backbone.parameters()))
        print(f"\n=== Pretraining LiPM-TrainOnly (seed={sd}) | total={tot_p:,} (backbone={bb_p:,}) | ep={args.pretrain_epochs} ===", flush=True)

        loader = DataLoader(pre_ds, batch_size=args.pretrain_bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(net.parameters(), lr=args.pretrain_lr, weight_decay=1e-3, betas=(0.9, 0.95))
        total_steps = args.pretrain_epochs * len(loader)
        warmup_steps = max(1, int(0.05 * total_steps))

        def _lr_fn(st: int) -> float:
            if st < warmup_steps:
                return float(st + 1) / warmup_steps
            prog = (st - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        history: List[Dict[str, Any]] = []

        for ep in range(1, args.pretrain_epochs + 1):
            net.train()
            tot_l = mmae_l = cir_l = 0.0
            nb = 0
            for batch in loader:
                batch_g = [x.to(device, non_blocking=True) for x in batch]
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, ldict = net(batch_g)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot_l += float(ldict["total"])
                mmae_l += float(ldict["MMAE_mse"])
                cir_l += float(ldict["CIR_mse"])
                nb += 1

            rec = {
                "epoch": ep,
                "total_loss": round(tot_l / max(nb, 1), 6),
                "MMAE_mse": round(mmae_l / max(nb, 1), 6),
                "CIR_mse": round(cir_l / max(nb, 1), 6),
            }
            history.append(rec)
            if ep == 1 or ep % 5 == 0 or ep == args.pretrain_epochs:
                print(f"  [LiPM-Pre s={sd} ep={ep:2d}/{args.pretrain_epochs}] total={rec['total_loss']:.5f} | MMAE_mse={rec['MMAE_mse']:.5f} | CIR_mse={rec['CIR_mse']:.5f}", flush=True)

        pre_sec = time.perf_counter() - t0
        peak_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
        torch.save({
            "seed": sd,
            "official_commit": "0c0acba145c9fbe6b65d1f4699d671eca1142a9f",
            "config": vars(cfg),
            "backbone_state_dict": {k: v.detach().cpu().clone() for k, v in net.backbone.state_dict().items()},
            "train_ordered_id_sha256": data["tr_sha"],
            "test_accessed": False,
        }, ckpt_path)
        write_strict_json(log_path, {
            "stage": "LiPM-TrainOnly Pretrain (MMAE + CIR)",
            "seed": sd,
            "train_cycles_count": len(pre_ds),
            "pretrain_total_params": tot_p,
            "backbone_params": bb_p,
            "epochs": args.pretrain_epochs,
            "batch_size": args.pretrain_bs,
            "lr": args.pretrain_lr,
            "pretrain_sec": round(pre_sec, 2),
            "peak_vram_gb": round(peak_gb, 3),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "test_accessed": False,
            "history": history,
        })
        print(f"  [DONE LiPM-Pre s={sd}] time={pre_sec:.1f}s | VRAM={peak_gb:.2f}GB | ckpt={ckpt_path.name}", flush=True)


@torch.no_grad()
def predict_lipm_val(
    model: LiPMTrajectoryForecaster,
    val_ds: LiPMTrajectoryDataset,
    n_val: int,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    model.eval()
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    # Warmup
    for batch in loader:
        vc, t, tm, pm, cm, meta, _, _ = [x.to(device, non_blocking=True) for x in batch]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(vc, t, tm, pm, cm, meta)
        break
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    outs = []
    for batch in loader:
        vc, t, tm, pm, cm, meta, _, _ = [x.to(device, non_blocking=True) for x in batch]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(vc, t, tm, pm, cm, meta)
        outs.append(out.float().cpu().numpy())
    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    delta_pred = np.concatenate(outs, axis=0).reshape(n_val, len(PREFIX_GRID), MAX_TARGET_LEN).astype(np.float32)
    return delta_pred, inf_ms, inf_vram


def check_lipm_causality(
    model: LiPMTrajectoryForecaster,
    data: Dict[str, Any],
    device: torch.device,
) -> float:
    """Perturb all cycles c > S with Gaussian noise in VAL_183 raw patches; assert max|diff| < 1e-6."""
    model.eval()
    rng = np.random.default_rng(7777)
    max_diff = 0.0
    n_sub = 24
    va_sp = data["va_sp"]

    for si, S in enumerate(PREFIX_GRID):
        vc_orig = data["va_vc"][:n_sub].copy()
        vc_pert = vc_orig.copy()
        vc_pert[:, S:, :, :, :] = rng.normal(0.0, 5.0, size=vc_pert[:, S:, :, :, :].shape).astype(np.float16)

        ds_o = LiPMTrajectoryDataset(
            vc_orig, data["va_t"][:n_sub], data["va_tm"][:n_sub], data["va_pm"][:n_sub], data["va_cv"][:n_sub],
            data["vc_mean"], data["vc_std"], data["z_va_st"][:n_sub], data["anchor_va"][:n_sub],
            va_sp["soh_target"].numpy()[:n_sub], va_sp["soh_label_valid"].numpy()[:n_sub],
            va_sp["eol_cycle_number"].numpy()[:n_sub],
        )
        ds_p = LiPMTrajectoryDataset(
            vc_pert, data["va_t"][:n_sub], data["va_tm"][:n_sub], data["va_pm"][:n_sub], data["va_cv"][:n_sub],
            data["vc_mean"], data["vc_std"], data["z_va_st"][:n_sub], data["anchor_va"][:n_sub],
            va_sp["soh_target"].numpy()[:n_sub], va_sp["soh_label_valid"].numpy()[:n_sub],
            va_sp["eol_cycle_number"].numpy()[:n_sub],
        )
        # Filter to exact prefix index si
        idx_s = [k for k, (_, s_idx) in enumerate(ds_o.pairs) if s_idx == si]
        with torch.no_grad():
            bo = [torch.stack([ds_o[k][j] for k in idx_s], dim=0).to(device) for j in range(6)]
            bp = [torch.stack([ds_p[k][j] for k in idx_s], dim=0).to(device) for j in range(6)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yo = model(*bo).float()
                yp = model(*bp).float()
            d = float((yo - yp).abs().max().item())
            max_diff = max(max_diff, d)
    assert max_diff < 1e-6, f"LiPM causality FAILED: max_diff={max_diff}"
    return max_diff


def run_finetune(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    if str(args.lipm_repo_dir) not in sys.path:
        sys.path.insert(0, str(args.lipm_repo_dir))
    from LiPM.iTransformer import iTransformer  # type: ignore

    variant_name = "LiPM_Scratch" if args.variant == "scratch" else "LiPM_TrainOnly"
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    tr_sp, va_sp = data["tr_sp"], data["va_sp"]

    tr_ds = LiPMTrajectoryDataset(
        data["tr_vc"], data["tr_t"], data["tr_tm"], data["tr_pm"], data["tr_cv"],
        data["vc_mean"], data["vc_std"], data["z_tr_st"], data["anchor_tr"],
        tr_sp["soh_target"].numpy(), tr_sp["soh_label_valid"].numpy(), tr_sp["eol_cycle_number"].numpy(),
    )
    va_ds = LiPMTrajectoryDataset(
        data["va_vc"], data["va_t"], data["va_tm"], data["va_pm"], data["va_cv"],
        data["vc_mean"], data["vc_std"], data["z_va_st"], data["anchor_va"],
        va_sp["soh_target"].numpy(), va_sp["soh_label_valid"].numpy(), va_sp["eol_cycle_number"].numpy(),
    )

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"{variant_name}_s{sd}_val_{data['va_tag']}.npz"
        ckpt_path = runs_dir / f"{variant_name}_s{sd}_ckpt.pt"
        log_path = runs_dir / f"{variant_name}_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] {variant_name} s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        cfg = get_lipm_config()
        backbone = iTransformer(cfg)
        pretrain_ckpt_sha = None
        if args.variant == "trainonly":
            pre_path = runs_dir / f"LiPM_TrainOnly_pretrain_s{sd}.pt"
            assert pre_path.exists(), f"Missing TrainOnly pretrain ckpt: {pre_path}"
            pre_obj = torch.load(pre_path, map_location="cpu", weights_only=False)
            assert pre_obj["test_accessed"] is False
            assert pre_obj["train_ordered_id_sha256"] == data["tr_sha"]
            backbone.load_state_dict(pre_obj["backbone_state_dict"], strict=True)
            pretrain_ckpt_sha = _sha256_file(pre_path)

        model = LiPMTrajectoryForecaster(backbone, emb_dim=cfg.emb_dim, m_b3=data["m_b3"], meta_dim=15).to(device)
        total_p = int(sum(p.numel() for p in model.parameters()))
        bb_p = int(sum(p.numel() for p in model.backbone.parameters()))
        head_p = total_p - bb_p

        # Stage 0 mini-batch gate: verify non-zero gradient flows into LiPM backbone + VRAM check
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        b0 = next(iter(tr_loader))
        vc, t, tm, pm, cm, meta, d_tgt, d_mask = [x.to(device) for x in b0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred0 = model(vc, t, tm, pm, cm, meta)
            loss0 = _cell_equal_masked_mse(pred0.float(), d_tgt, d_mask)
        model.zero_grad()
        loss0.backward()
        bb_gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in model.backbone.parameters() if p.grad is not None)).item())
        hd_gn = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for n, p in model.named_parameters() if not n.startswith("backbone.") and p.grad is not None)).item())
        sb_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
        assert math.isfinite(bb_gn) and bb_gn > 0.0, f"LiPM backbone grad zero/invalid! bb_gn={bb_gn}"
        assert math.isfinite(hd_gn) and hd_gn > 0.0, f"LiPM head grad zero/invalid! hd_gn={hd_gn}"
        model.zero_grad()
        print(
            f"\n=== Training {variant_name} (seed={sd}) | total={total_p:,} (backbone={bb_p:,}, head={head_p:,} [{100.0*head_p/total_p:.2f}%]) | "
            f"Stage0 gate PASS: bb_gn={bb_gn:.5f}, hd_gn={hd_gn:.5f}, 1-batch VRAM={sb_vram_gb:.2f}GB ===",
            flush=True,
        )

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        total_steps = args.epochs * len(tr_loader)
        warmup_steps = max(1, int(0.05 * total_steps))

        def _lr_fn(st: int) -> float:
            if st < warmup_steps:
                return float(st + 1) / warmup_steps
            prog = (st - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)

        best_val_mse = float("inf")
        best_ep = 0
        best_state = None
        pat = 0
        history: List[Dict[str, Any]] = []

        torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss_s = bb_gn_s = 0.0
            nb = 0
            for batch in tr_loader:
                vc, t, tm, pm, cm, meta, d_tgt, d_mask = [x.to(device, non_blocking=True) for x in batch]
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(vc, t, tm, pm, cm, meta)
                    loss = _cell_equal_masked_mse(pred.float(), d_tgt, d_mask)
                loss.backward()
                gn_b = float(torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in model.backbone.parameters() if p.grad is not None)).item())
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tr_loss_s += float(loss.item())
                bb_gn_s += gn_b
                nb += 1

            val_delta, _, _ = predict_lipm_val(model, va_ds, len(va_sp["file_name"]), device)
            ev_ep = evaluate_predictions_full({SEEDS[0]: val_delta, SEEDS[1]: val_delta}, va_sp, data["anchor_va"])
            val_cell_mse = float(ev_ep["pooled_by_seed"][sd]["overall"]["cell_change_mse"])
            val_mape = float(ev_ep["pooled_by_seed"][sd]["overall"]["point_mape_pct"])

            rec = {
                "epoch": ep,
                "train_loss": round(tr_loss_s / max(nb, 1), 7),
                "backbone_grad_norm": round(bb_gn_s / max(nb, 1), 5),
                "val_cell_chg_mse": round(val_cell_mse, 7),
                "val_point_mape_pct": round(val_mape, 4),
            }
            history.append(rec)

            if val_cell_mse < best_val_mse:
                best_val_mse = val_cell_mse
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1

            if ep == 1 or ep % 5 == 0 or pat == args.patience or ep == args.epochs:
                print(
                    f"  [{variant_name} s={sd} ep={ep:2d}/{args.epochs}] tr={rec['train_loss']:.6f} | "
                    f"bb_gn={rec['backbone_grad_norm']:.4f} | val_mse={val_cell_mse:.7f} (best={best_val_mse:.7f} @ep{best_ep}) | "
                    f"val_mape={val_mape:.4f}% pat={pat}/{args.patience}",
                    flush=True,
                )
            if pat >= args.patience:
                break

        train_sec = time.perf_counter() - t_start
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        assert best_state is not None
        model.load_state_dict(best_state)
        delta_pred, inf_ms, inf_vram_mb = predict_lipm_val(model, va_ds, len(va_sp["file_name"]), device)
        ev = evaluate_predictions_full({SEEDS[0]: delta_pred, SEEDS[1]: delta_pred}, va_sp, data["anchor_va"])
        ov = ev["pooled_by_seed"][sd]["overall"]
        mds = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]

        causal_diff = check_lipm_causality(model, data, device)
        print(f"  [CAUSAL GATE PASS] {variant_name} s={sd}: max|diff|={causal_diff:.2e}", flush=True)

        torch.save({
            "model": variant_name,
            "seed": sd,
            "official_commit": "0c0acba145c9fbe6b65d1f4699d671eca1142a9f",
            "config": vars(cfg),
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "state_dict": best_state,
            "pretrain_ckpt_sha256": pretrain_ckpt_sha,
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "test_accessed": False,
        }, ckpt_path)
        raw_soh = (delta_pred + data["anchor_va"][:, :, None].astype(np.float32)).astype(np.float32)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)

        write_strict_json(log_path, {
            "model": variant_name,
            "seed": sd,
            "official_repo": "https://github.com/JuRenGithub/LiPM",
            "official_commit": "0c0acba145c9fbe6b65d1f4699d671eca1142a9f",
            "total_params": total_p,
            "active_params": total_p,
            "backbone_params": bb_p,
            "head_params": head_p,
            "head_param_ratio_pct": round(100.0 * head_p / total_p, 2),
            "head_fuses_anchor_and_condition": True,
            "pretrain_ckpt_sha256": pretrain_ckpt_sha,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "batch_size": args.batch_size,
            "lr": args.lr,
            "single_batch_vram_gb": round(sb_vram_gb, 3),
            "train_sec": round(train_sec, 2),
            "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_total_ms": round(inf_ms, 2),
            "val_infer_peak_vram_mb": round(inf_vram_mb, 2),
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "backbone_grad_norm_init": round(bb_gn, 6),
            "causal_max_diff": causal_diff,
            "causal_status": "PASS",
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False,
            "history": history,
        })
        print(
            f"  [DONE {variant_name} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | best_ep={best_ep}/{len(history)} | "
            f"time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB | inf={inf_ms:.1f}ms",
            flush=True,
        )


def _load_data(args: argparse.Namespace) -> Dict[str, Any]:
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])

    z = np.load(args.lipm_cache, allow_pickle=False)
    assert bool(z["test_accessed"][0]) is False
    assert str(z["train_ordered_id_sha256"][0]) == tr_sha
    assert str(z["val_ordered_id_sha256"][0]) == va_sha

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    z_tr_raw = np.asarray(ext_tr["z_by_S"][10], dtype=np.float64)
    z_va_raw = np.asarray(ext_va["z_by_S"][10], dtype=np.float64)
    sc_z = StandardScaler().fit(np.nan_to_num(z_tr_raw, nan=0.0))
    z_tr_st = np.clip(sc_z.transform(np.nan_to_num(z_tr_raw, nan=0.0)), -5.0, 5.0).astype(np.float32)
    z_va_st = np.clip(sc_z.transform(np.nan_to_num(z_va_raw, nan=0.0)), -5.0, 5.0).astype(np.float32)

    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)

    return {
        "tr_sp": tr_sp,
        "va_sp": va_sp,
        "tr_sha": tr_sha,
        "va_sha": va_sha,
        "va_tag": va_sha[:12],
        "anchor_tr": anchor_tr,
        "anchor_va": anchor_va,
        "m_b3": np.asarray(build_raw_r3_and_seq(bundle)["M_B3"], dtype=np.float32),
        "z_tr_st": z_tr_st,
        "z_va_st": z_va_st,
        "vc_mean": z["vc_mean"].astype(np.float32),
        "vc_std": z["vc_std"].astype(np.float32),
        "tr_vc": z["train_vc"],
        "tr_qdqc": z["train_qdqc"],
        "tr_t": z["train_t"],
        "tr_tm": z["train_t_mask"],
        "tr_pm": z["train_p_mask"],
        "tr_cv": z["train_cyc_valid"].astype(bool),
        "va_vc": z["val_vc"],
        "va_t": z["val_t"],
        "va_tm": z["val_t_mask"],
        "va_pm": z["val_p_mask"],
        "va_cv": z["val_cyc_valid"].astype(bool),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="LiPM Pretrain (TrainOnly) & Finetune (Scratch / TrainOnly)")
    ap.add_argument("--mode", type=str, required=True, choices=["pretrain", "finetune"])
    ap.add_argument("--variant", type=str, default="scratch", choices=["scratch", "trainonly"])
    ap.add_argument("--lipm-repo-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/third_party/lipm_official")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--lipm-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/lipm_ir_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_pinn_lipm")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--pretrain-bs", type=int, default=256)
    ap.add_argument("--pretrain-lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[LiPM {args.mode}/{args.variant}] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}", flush=True)
    data = _load_data(args)
    if args.mode == "pretrain":
        run_pretrain(args, data, device)
    else:
        run_finetune(args, data, device)


if __name__ == "__main__":
    main()
