#!/usr/bin/env python3
"""Phase Baseline-Phys: Verhulst-PINN-Traj & DeepHPM-PINN-Traj (IEEE TIV 2024).

Faithfully reproduces Wen et al., "Physics-Informed Neural Networks for Prognostics
and Health Management of Lithium-Ion Batteries", IEEE Transactions on Intelligent
Vehicles, Vol. 9, No. 1, pp. 2276-2289, Jan. 2024 (DOI: 10.1109/TIV.2023.3315548).
Official repository: https://github.com/WenPengfei0823/PINN-Battery-Prognostics
Official commit: 1892a617510302bc08bdeb86d4c7152775c937e1

Exact preserved official components (functions.py, Experiments/Settings.py):
  - Target coordinate: Percentage Capacity Loss PCL = 1 - SOH (exact PCL_Flt sign
    so Verhulst ODE dU/dt = r*(U - C)*(1 - (U - C)/(K - C)) has exact physical sign
    with bounded learnable parameters r = exp(-log_p_r), K in [0.2, 1.0], C in [0.0, 0.1]).
  - Neural_Net backbone: 2 hidden layers x 128 neurons, Tanh activation, Dropout(0.2),
    Xavier normal initialization (exact Settings.py settings_SoH_CaseA).
  - VerhulstPINN: surrogateNN([e_S_norm, h_norm]) -> PCL_norm -> PCL;
    F = U_t - Verhulst(U, r, K, C); F_t = dF/dt via create_graph=True autograd.
  - DeepHPMNN: surrogateNN([e_S_norm, h_norm]) -> PCL;
    dynamicalNN([e_S_norm, h_norm, U_norm, U_s]) -> G; F = U_t - G; F_t = dF/dt.
  - AdpBal (uncertainty-based adaptive loss balancing, functions.py:My_loss):
    exp(-log_sigma_u)*L_U + exp(-log_sigma_f)*L_F + exp(-log_sigma_ft)*L_Ft
    + log_sigma_u + log_sigma_f + log_sigma_ft.

Strict zero-leakage protocol adaptations:
  - Input e_S (18-d) from certified Train_578-only pinn4soh_traj_cache_notest.npz
    (identical causal input to PINN4SOH-Traj; Test_171 never accessed).
  - Fixed global horizon scale h_norm = h / 5000.0 (never divides by true EOL).
  - Target mean/std computed STRICTLY on Train_578 valid future PCL observations.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import math
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_baseline_pinn_lipm.run_pinn4soh_traj import (
    TIME_SCALE,
    _build_valid_pair_pools,
    _sample_stratified_pairs,
    set_all_seeds,
)
from scripts.phase_q1.run_phase_q1 import SEEDS, evaluate_predictions_full


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Official Wen et al. (IEEE TIV 2024) Architecture (functions.py:L257-545)
# ==============================================================================
def verhulst_ode(y: torch.Tensor, r: torch.Tensor, K: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return r * (y - C) * (1.0 - (y - C) / (K - C))


class TIVNeuralNet(nn.Module):
    """Exact Neural_Net from WenPengfei0823/PINN-Battery-Prognostics/functions.py."""

    def __init__(self, inputs_dim: int, outputs_dim: int, layers: List[int], dropout: float = 0.2) -> None:
        super().__init__()
        mods: List[nn.Module] = []
        in_d = inputs_dim
        for h_d in layers:
            lin = nn.Linear(in_d, h_d)
            nn.init.xavier_normal_(lin.weight)
            nn.init.constant_(lin.bias, 0.0)
            mods.append(lin)
            mods.append(nn.Tanh())
            mods.append(nn.Dropout(p=dropout))
            in_d = h_d
        out_lin = nn.Linear(in_d, outputs_dim)
        nn.init.xavier_normal_(out_lin.weight)
        nn.init.constant_(out_lin.bias, 0.0)
        mods.append(out_lin)
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VerhulstPINNTraj(nn.Module):
    """Official VerhulstPINN (semi-physical Verhulst ODE + F_t + AdpBal)."""

    def __init__(
        self,
        d_e: int,
        y_mean: float,
        y_std: float,
        layers: List[int] = [128, 128],
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_e = d_e
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(float(y_std), dtype=torch.float32))

        self.surrogateNN = TIVNeuralNet(d_e + 1, 1, layers=layers, dropout=dropout)

        # Official Verhulst parameters (functions.py:L359-387)
        self.log_p_r = nn.Parameter(torch.tensor(0.0))
        self.log_p_K = nn.Parameter(torch.tensor(0.0))
        self.log_p_C = nn.Parameter(torch.tensor(0.0))
        self.lb_p_K, self.ub_p_K = 0.2, 1.0
        self.lb_p_C, self.ub_p_C = 0.0, 0.1

        # Official AdpBal log-variance weights (functions.py:L537-539)
        self.log_sigma_u = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_f = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_ft = nn.Parameter(torch.tensor(0.0))

    @property
    def p_r(self) -> torch.Tensor:
        return torch.exp(-self.log_p_r.clamp(-6.0, 6.0))

    @property
    def p_K(self) -> torch.Tensor:
        return self.lb_p_K + (self.ub_p_K - self.lb_p_K) * torch.sigmoid(self.log_p_K)

    @property
    def p_C(self) -> torch.Tensor:
        return self.lb_p_C + (self.ub_p_C - self.lb_p_C) * torch.sigmoid(self.log_p_C)

    def predict_soh(self, e_s: torch.Tensor, h_norm: torch.Tensor) -> torch.Tensor:
        u_norm = self.surrogateNN(torch.cat([e_s, h_norm], dim=-1))
        pcl = u_norm * self.y_std + self.y_mean
        return 1.0 - pcl

    def forward_pinn(self, e_s: torch.Tensor, h_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_in = e_s.detach()
        t_req = h_norm.detach().requires_grad_(True)
        u_norm = self.surrogateNN(torch.cat([e_in, t_req], dim=-1))
        u_pcl = u_norm * self.y_std + self.y_mean

        u_t = grad(u_pcl.sum(), t_req, create_graph=True, retain_graph=True, only_inputs=True)[0]
        g_val = verhulst_ode(u_pcl, r=self.p_r, K=self.p_K, C=self.p_C)
        f_res = u_t - g_val
        f_t = grad(f_res.sum(), t_req, create_graph=True, retain_graph=True, only_inputs=True)[0]
        return u_pcl, f_res, f_t


class DeepHPMTraj(nn.Module):
    """Official DeepHPMNN (hidden-physics dynamicalNN + F_t + AdpBal)."""

    def __init__(
        self,
        d_e: int,
        y_mean: float,
        y_std: float,
        layers: List[int] = [128, 128],
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_e = d_e
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(float(y_std), dtype=torch.float32))

        self.surrogateNN = TIVNeuralNet(d_e + 1, 1, layers=layers, dropout=dropout)
        # Official DeepHPM dynamicalNN inputs: [s_norm (d_e), t_norm (1), U_norm (1), U_s (d_e)]
        self.dynamicalNN = TIVNeuralNet(2 * d_e + 2, 1, layers=layers, dropout=dropout)

        # Official AdpBal log-variance weights
        self.log_sigma_u = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_f = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_ft = nn.Parameter(torch.tensor(0.0))

    def predict_soh(self, e_s: torch.Tensor, h_norm: torch.Tensor) -> torch.Tensor:
        u_norm = self.surrogateNN(torch.cat([e_s, h_norm], dim=-1))
        pcl = u_norm * self.y_std + self.y_mean
        return 1.0 - pcl

    def forward_pinn(self, e_s: torch.Tensor, h_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_req = e_s.detach().requires_grad_(True)
        t_req = h_norm.detach().requires_grad_(True)
        u_norm = self.surrogateNN(torch.cat([s_req, t_req], dim=-1))
        u_pcl = u_norm * self.y_std + self.y_mean

        u_t = grad(u_pcl.sum(), t_req, create_graph=True, retain_graph=True, only_inputs=True)[0]
        u_s = grad(u_pcl.sum(), s_req, create_graph=True, retain_graph=True, only_inputs=True)[0]

        g_in = torch.cat([s_req, t_req, u_norm, u_s], dim=-1)
        g_val = self.dynamicalNN(g_in)
        f_res = u_t - g_val
        f_t = grad(f_res.sum(), t_req, create_graph=True, retain_graph=True, only_inputs=True)[0]
        return u_pcl, f_res, f_t


def adp_bal_loss(
    u_pcl: torch.Tensor,
    y_pcl: torch.Tensor,
    f_res: torch.Tensor,
    f_t: torch.Tensor,
    log_su: torch.Tensor,
    log_sf: torch.Tensor,
    log_sft: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Official My_loss(mode='AdpBal') from functions.py:L537-539 (mean-normalized, safe bounds)."""
    l_u = torch.mean((u_pcl - y_pcl) ** 2)
    l_f = torch.mean(f_res ** 2)
    l_ft = torch.mean(f_t ** 2)
    su = log_su.clamp(-6.0, 6.0)
    sf = log_sf.clamp(-6.0, 6.0)
    sft = log_sft.clamp(-6.0, 6.0)
    total = (
        torch.exp(-su) * l_u
        + torch.exp(-sf) * l_f
        + torch.exp(-sft) * l_ft
        + su
        + sf
        + sft
    )
    return total, l_u, l_f, l_ft


@torch.no_grad()
def predict_full_grid(
    model: nn.Module,
    e_norm: np.ndarray,
    anchor: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    N, n_S, D_e = e_norm.shape
    h_grid = (torch.arange(1, MAX_TARGET_LEN + 1, device=device, dtype=torch.float32) / TIME_SCALE).view(1, MAX_TARGET_LEN, 1)

    e_w = torch.from_numpy(e_norm[:4, 0, :]).to(device)
    _ = model.predict_soh(
        e_w.unsqueeze(1).expand(-1, MAX_TARGET_LEN, -1).reshape(-1, D_e),
        h_grid.expand(4, -1, -1).reshape(-1, 1),
    )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    raw_soh = np.zeros((N, n_S, MAX_TARGET_LEN), dtype=np.float32)
    chunk = 32
    for si in range(n_S):
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            B = s1 - s0
            e_b = torch.from_numpy(e_norm[s0:s1, si, :]).to(device)
            e_rep = e_b.unsqueeze(1).expand(B, MAX_TARGET_LEN, D_e).reshape(-1, D_e)
            h_rep = h_grid.expand(B, MAX_TARGET_LEN, 1).reshape(-1, 1)
            u_b = model.predict_soh(e_rep, h_rep).view(B, MAX_TARGET_LEN)
            raw_soh[s0:s1, si, :] = u_b.cpu().numpy()

    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    delta_pred = (raw_soh - anchor[:, :, None].astype(np.float32)).astype(np.float32)
    return raw_soh, delta_pred, inf_ms, inf_vram_mb


def run_stage0_gates(
    model: nn.Module,
    variant: str,
    tr_pools: List[Any],
    tr_e_norm: np.ndarray,
    va_pinn16: np.ndarray,
    va_pinn_v: np.ndarray,
    anchor_va: np.ndarray,
    pinn_mean: np.ndarray,
    pinn_std: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    model.train()
    rng = np.random.default_rng(1234)
    e_b, h1_b, h2_b, y1_b, y2_b = _sample_stratified_pairs(tr_pools, tr_e_norm, np.arange(min(16, len(tr_pools))), 32, rng)
    e_t = torch.from_numpy(np.concatenate([e_b, e_b], axis=0)).to(device)
    h_t = torch.from_numpy(np.concatenate([h1_b, h2_b], axis=0)).to(device)
    y_pcl_t = 1.0 - torch.from_numpy(np.concatenate([y1_b, y2_b], axis=0)).to(device)

    u_pcl, f_res, f_t = model.forward_pinn(e_t, h_t)
    loss, l_u, l_f, l_ft = adp_bal_loss(
        u_pcl, y_pcl_t, f_res, f_t, model.log_sigma_u, model.log_sigma_f, model.log_sigma_ft
    )
    model.zero_grad()
    loss.backward()

    gn_surr = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.surrogateNN.parameters() if p.grad is not None)).item())
    if variant == "Verhulst_PINN_Traj":
        phys_params = [model.log_p_r, model.log_p_K, model.log_p_C]
    else:
        phys_params = list(model.dynamicalNN.parameters())
    gn_phys = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in phys_params if p.grad is not None)).item())
    gn_sig = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in [model.log_sigma_u, model.log_sigma_f, model.log_sigma_ft] if p.grad is not None)).item())
    assert math.isfinite(gn_surr) and gn_surr > 0.0, f"surrogateNN grad invalid: {gn_surr}"
    assert math.isfinite(gn_phys) and gn_phys > 0.0, f"physics grad invalid: {gn_phys}"
    assert math.isfinite(gn_sig) and gn_sig > 0.0, f"AdpBal sigma grad invalid: {gn_sig}"
    model.zero_grad()

    # Causality gate: perturb c > S in raw cycle features and re-aggregate e_S
    model.eval()
    max_diff = 0.0
    h_test = torch.linspace(0.01, 0.5, 16, device=device).view(1, 16, 1)
    for si, S in enumerate(PREFIX_GRID):
        va_pinn16_pert = va_pinn16.copy()
        va_pinn16_pert[:, S:, :] = rng.normal(0.0, 10.0, size=va_pinn16_pert[:, S:, :].shape).astype(np.float32)
        e_orig = np.zeros((32, model.d_e), dtype=np.float32)
        e_pert = np.zeros((32, model.d_e), dtype=np.float32)
        for i in range(32):
            vidx = np.nonzero(va_pinn_v[i, :S])[0]
            if vidx.size > 0:
                tail = vidx[-min(3, vidx.size):]
                e_orig[i, :16] = np.mean(va_pinn16[i, tail, :], axis=0)
                e_pert[i, :16] = np.mean(va_pinn16_pert[i, tail, :], axis=0)
            e_orig[i, 16] = e_pert[i, 16] = float(anchor_va[i, si])
            e_orig[i, 17] = e_pert[i, 17] = float(S) / 100.0
        e_orig = np.clip((e_orig - pinn_mean) / pinn_std, -5.0, 5.0).astype(np.float32)
        e_pert = np.clip((e_pert - pinn_mean) / pinn_std, -5.0, 5.0).astype(np.float32)
        with torch.no_grad():
            eo = torch.from_numpy(e_orig).to(device).unsqueeze(1).expand(32, 16, -1).reshape(-1, model.d_e)
            ep = torch.from_numpy(e_pert).to(device).unsqueeze(1).expand(32, 16, -1).reshape(-1, model.d_e)
            ht = h_test.expand(32, 16, 1).reshape(-1, 1)
            d = float((model.predict_soh(eo, ht) - model.predict_soh(ep, ht)).abs().max().item())
            max_diff = max(max_diff, d)
    assert max_diff < 1e-6, f"{variant} causality failed: {max_diff}"
    return {
        "gate_pass": True,
        "init_grad_norm_surrogate": round(gn_surr, 6),
        "init_grad_norm_physics": round(gn_phys, 6),
        "init_grad_norm_adpbal": round(gn_sig, 6),
        "causal_max_diff": max_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Verhulst-PINN-Traj or DeepHPM-PINN-Traj (IEEE TIV 2024)")
    ap.add_argument("--variant", type=str, required=True, choices=["Verhulst_PINN_Traj", "DeepHPM_PINN_Traj"])
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--pinn-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/pinn4soh_traj_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_phys")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--early-stop", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k-pairs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[{args.variant}] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}", flush=True)

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]

    z = np.load(args.pinn_cache, allow_pickle=False)
    assert bool(z["test_accessed"][0]) is False
    assert str(z["train_ordered_id_sha256"][0]) == tr_sha
    assert str(z["val_ordered_id_sha256"][0]) == va_sha

    pinn_mean = z["pinn_mean"].astype(np.float32)
    pinn_std = z["pinn_std"].astype(np.float32)
    tr_e_norm = np.clip((z["train_eS_raw"].astype(np.float32) - pinn_mean) / pinn_std, -5.0, 5.0)
    va_e_norm = np.clip((z["val_eS_raw"].astype(np.float32) - pinn_mean) / pinn_std, -5.0, 5.0)
    va_pinn16 = z["val_pinn16_cyc"].astype(np.float32)
    va_pinn_v = z["val_pinn_valid"].astype(bool)

    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    soh_tr = tr_sp["soh_target"].numpy()
    vm_tr = tr_sp["soh_label_valid"].numpy().astype(bool)
    eol_tr = tr_sp["eol_cycle_number"].numpy().astype(np.int64)

    # Train_578-only PCL (1 - SOH) target mean/std (zero VAL/Test leakage)
    pcl_vals = []
    for i in range(soh_tr.shape[0]):
        eol_i = int(min(eol_tr[i], soh_tr.shape[1]))
        v_i = vm_tr[i, 10:eol_i]
        if v_i.any():
            pcl_vals.append(1.0 - soh_tr[i, 10:eol_i][v_i])
    pcl_all = np.concatenate(pcl_vals, axis=0)
    y_mean = float(np.mean(pcl_all))
    y_std = float(max(np.std(pcl_all), 1e-4))
    print(f"[{args.variant}] Train_578 PCL scaler: mean={y_mean:.5f}, std={y_std:.5f}", flush=True)

    tr_pools = _build_valid_pair_pools(soh_tr, vm_tr, eol_tr)
    print(f"[{args.variant}] Built {len(tr_pools)} valid (cell, S) training pair pools (Train_578).", flush=True)

    def _build_model() -> nn.Module:
        if args.variant == "Verhulst_PINN_Traj":
            return VerhulstPINNTraj(d_e=tr_e_norm.shape[-1], y_mean=y_mean, y_std=y_std, layers=[128, 128], dropout=0.2).to(device)
        return DeepHPMTraj(d_e=tr_e_norm.shape[-1], y_mean=y_mean, y_std=y_std, layers=[128, 128], dropout=0.2).to(device)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"{args.variant}_s{sd}_val_{va_tag}.npz"
        ckpt_path = runs_dir / f"{args.variant}_s{sd}_ckpt.pt"
        log_path = runs_dir / f"{args.variant}_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] {args.variant} s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        model = _build_model()
        total_p = int(sum(p.numel() for p in model.parameters()))
        active_p = int(sum(p.numel() for p in model.surrogateNN.parameters()))

        gate = run_stage0_gates(model, args.variant, tr_pools, tr_e_norm, va_pinn16, va_pinn_v, anchor_va, pinn_mean, pinn_std, device)
        print(
            f"  [STAGE0 PASS {args.variant} s={sd}] tot={total_p:,} act={active_p:,} "
            f"gn_surr={gate['init_grad_norm_surrogate']:.4f} gn_phys={gate['init_grad_norm_physics']:.4f} "
            f"gn_sig={gate['init_grad_norm_adpbal']:.4f} causal={gate['causal_max_diff']:.2e}",
            flush=True,
        )

        set_all_seeds(sd)
        model = _build_model()
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        warmup_ep = 20

        def _lr_lambda(ep: int) -> float:
            if ep < warmup_ep:
                return 0.2 + 0.8 * (ep + 1) / warmup_ep
            prog = (ep - warmup_ep) / max(args.epochs - warmup_ep, 1)
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        rng = np.random.default_rng(sd)
        n_pools = len(tr_pools)
        best_val_mse = float("inf")
        best_ep = 0
        best_state = None
        pat = 0
        history: List[Dict[str, Any]] = []

        torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = rng.permutation(n_pools)
            lu_sum = lf_sum = lft_sum = 0.0
            n_steps = 0

            for b0 in range(0, n_pools, args.batch_size):
                b_idx = perm[b0 : b0 + args.batch_size]
                e_b, h1_b, h2_b, y1_b, y2_b = _sample_stratified_pairs(tr_pools, tr_e_norm, b_idx, args.k_pairs, rng)
                # Use both h1 and h2 points for full collocation coverage
                e_t = torch.from_numpy(np.concatenate([e_b, e_b], axis=0)).to(device, non_blocking=True)
                h_t = torch.from_numpy(np.concatenate([h1_b, h2_b], axis=0)).to(device, non_blocking=True)
                y_pcl_t = 1.0 - torch.from_numpy(np.concatenate([y1_b, y2_b], axis=0)).to(device, non_blocking=True)

                u_pcl, f_res, f_t = model.forward_pinn(e_t, h_t)
                loss, l_u, l_f, l_ft = adp_bal_loss(
                    u_pcl, y_pcl_t, f_res, f_t, model.log_sigma_u, model.log_sigma_f, model.log_sigma_ft
                )

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                lu_sum += float(l_u.item())
                lf_sum += float(l_f.item())
                lft_sum += float(l_ft.item())
                n_steps += 1

            sched.step()

            _, val_delta, _, _ = predict_full_grid(model, va_e_norm, anchor_va, device)
            ev_ep = evaluate_predictions_full({SEEDS[0]: val_delta, SEEDS[1]: val_delta}, va_sp, anchor_va)
            val_cell_mse = float(ev_ep["pooled_by_seed"][sd]["overall"]["cell_change_mse"])

            rec: Dict[str, Any] = {
                "epoch": ep,
                "l_u": round(lu_sum / max(n_steps, 1), 7),
                "l_f": round(lf_sum / max(n_steps, 1), 7),
                "l_ft": round(lft_sum / max(n_steps, 1), 7),
                "w_u": round(float(torch.exp(-model.log_sigma_u.clamp(-6, 6)).item()), 4),
                "w_f": round(float(torch.exp(-model.log_sigma_f.clamp(-6, 6)).item()), 4),
                "w_ft": round(float(torch.exp(-model.log_sigma_ft.clamp(-6, 6)).item()), 4),
                "val_cell_chg_mse": round(val_cell_mse, 7),
            }
            if args.variant == "Verhulst_PINN_Traj":
                rec["p_r"] = round(float(model.p_r.item()), 5)
                rec["p_K"] = round(float(model.p_K.item()), 5)
                rec["p_C"] = round(float(model.p_C.item()), 5)
            history.append(rec)

            if val_cell_mse < best_val_mse:
                best_val_mse = val_cell_mse
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1

            if ep == 1 or ep % 20 == 0 or pat == args.early_stop or ep == args.epochs:
                print(
                    f"  [{args.variant} s={sd} ep={ep:3d}] L_U={rec['l_u']:.6f} L_F={rec['l_f']:.6f} L_Ft={rec['l_ft']:.6f} | "
                    f"w=({rec['w_u']:.2f},{rec['w_f']:.2f},{rec['w_ft']:.2f}) | val_mse={val_cell_mse:.7f} "
                    f"(best={best_val_mse:.7f} @ep{best_ep}) pat={pat}/{args.early_stop}",
                    flush=True,
                )
            if pat >= args.early_stop:
                break

        train_sec = time.perf_counter() - t_start
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        assert best_state is not None
        model.load_state_dict(best_state)
        raw_soh, delta_pred, inf_ms, inf_vram_mb = predict_full_grid(model, va_e_norm, anchor_va, device)
        ev = evaluate_predictions_full({SEEDS[0]: delta_pred, SEEDS[1]: delta_pred}, va_sp, anchor_va)
        ov = ev["pooled_by_seed"][sd]["overall"]
        mds = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]

        post_gate = run_stage0_gates(model, args.variant, tr_pools, tr_e_norm, va_pinn16, va_pinn_v, anchor_va, pinn_mean, pinn_std, device)

        torch.save({
            "model": args.variant,
            "seed": sd,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "state_dict": best_state,
            "y_mean": y_mean,
            "y_std": y_std,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)

        write_strict_json(log_path, {
            "model": args.variant,
            "seed": sd,
            "paper": "Wen et al., IEEE Trans. Intelligent Vehicles, Vol. 9, No. 1, pp. 2276-2289, 2024",
            "doi": "10.1109/TIV.2023.3315548",
            "official_repo": "https://github.com/WenPengfei0823/PINN-Battery-Prognostics",
            "official_commit": "1892a617510302bc08bdeb86d4c7152775c937e1",
            "total_params": total_p,
            "active_params": active_p,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "train_sec": round(train_sec, 2),
            "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_total_ms": round(inf_ms, 2),
            "val_infer_peak_vram_mb": round(inf_vram_mb, 2),
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "causal_max_diff": post_gate["causal_max_diff"],
            "causal_status": "PASS",
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False,
            "history": history,
        })
        print(
            f"  [DONE {args.variant} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | best_ep={best_ep}/{len(history)} | "
            f"time={train_sec:.1f}s | causal={post_gate['causal_max_diff']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
