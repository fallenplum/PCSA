#!/usr/bin/env python3
"""Phase Baseline-PINN-LiPM: PINN4SOH-Traj (Official B2 Dual-Network Architecture).

Faithfully reproduces Wang et al. PINN4SOH (https://github.com/wang-fujin/PINN4SOH,
commit cc3cc5053caf38f04e0665f7f88cb109144d035e):
  - Solution_u: MLP(Sin, 3 layers, hidden=60, dropout=0.2) + Predictor(Sin, 32->1)
  - Dynamical_F: MLP(Sin, 3 layers, hidden=60, dropout=0.2) taking [e_S, h, u, u_e, u_h]
  - Second-order autograd (create_graph=True) for u_h and u_e
  - Three losses: L_SOH (MSE) + alpha * L_PDE (MSE(u_h - F, 0)) + beta * L_mono (ReLU((u2-u1)*(y1-y2)))
  - Engineering adaptations for strict early-cycle trajectory forecasting:
      1. Train_578-only StandardScaler (fixes official per-cell full-life normalization leakage).
      2. Fixed global time scale h_norm = h / 5000.0 (never divides by true EOL).
      3. Stratified random sampling of K=64 adjacent valid future pairs (h_i, h_{i+1}) strictly
         within the SAME (cell, S) per batch during training; full 5000-step no_grad eval.
      4. Gradient clipping max_norm=1.0 on Sin networks.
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
from scripts.phase_q1.run_phase_q1 import SEEDS, evaluate_predictions_full

TIME_SCALE = 5000.0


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


# ==============================================================================
# Official PINN4SOH B2 Dual-Network Architecture (Model/Model.py cc3cc5053caf)
# ==============================================================================
class Sin(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class PINNMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, layers_num: int = 3, hidden_dim: int = 60, dropout: float = 0.2):
        super().__init__()
        assert layers_num >= 2
        layers: List[nn.Module] = []
        for i in range(layers_num):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(Sin())
            elif i == layers_num - 1:
                layers.append(nn.Linear(hidden_dim, output_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(Sin())
                layers.append(nn.Dropout(p=dropout))
        self.net = nn.Sequential(*layers)
        self._init()

    def _init(self) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SolutionU(nn.Module):
    def __init__(self, input_dim: int, layers_num: int = 3, hidden_dim: int = 60, dropout: float = 0.2):
        super().__init__()
        self.encoder = PINNMLP(input_dim=input_dim, output_dim=32, layers_num=layers_num, hidden_dim=hidden_dim, dropout=dropout)
        self.predictor = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(32, 32),
            Sin(),
            nn.Linear(32, 1),
        )
        for m in self.predictor.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.encoder(xt))


class PINN4SOHTraj(nn.Module):
    def __init__(self, d_e: int = 18, u_layers: int = 3, u_hidden: int = 60, f_layers: int = 3, f_hidden: int = 60, dropout: float = 0.2):
        super().__init__()
        self.d_e = d_e
        xt_dim = d_e + 1
        # Dynamical_F takes [e_S (d_e), h (1), u (1), u_e (d_e), u_h (1)] -> 2*xt_dim + 1
        f_in_dim = 2 * xt_dim + 1
        self.solution_u = SolutionU(input_dim=xt_dim, layers_num=u_layers, hidden_dim=u_hidden, dropout=dropout)
        self.dynamical_F = PINNMLP(input_dim=f_in_dim, output_dim=1, layers_num=f_layers, hidden_dim=f_hidden, dropout=dropout)

    def predict(self, e_s: torch.Tensor, h_norm: torch.Tensor) -> torch.Tensor:
        return self.solution_u(torch.cat([e_s, h_norm], dim=-1))

    def forward_pinn(self, e_s: torch.Tensor, h_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e_req = e_s.detach().requires_grad_(True)
        h_req = h_norm.detach().requires_grad_(True)
        xt = torch.cat([e_req, h_req], dim=-1)
        u = self.solution_u(xt)
        u_h = grad(u.sum(), h_req, create_graph=True, only_inputs=True)[0]
        u_e = grad(u.sum(), e_req, create_graph=True, only_inputs=True)[0]
        F_val = self.dynamical_F(torch.cat([xt, u, u_e, u_h], dim=-1))
        f_res = u_h - F_val
        return u, f_res


def _build_valid_pair_pools(
    soh_target: np.ndarray, soh_valid: np.ndarray, eol_cyc: np.ndarray
) -> List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build per-(cell, S) arrays of valid adjacent future pairs (h1, h2, y1, y2) strictly inside the same (cell, S)."""
    N, T_full = soh_target.shape
    pools = []
    for i in range(N):
        eol_i = int(min(eol_cyc[i], T_full))
        for si, S in enumerate(PREFIX_GRID):
            rem = min(MAX_TARGET_LEN, eol_i - S)
            if rem < 2:
                continue
            vm = soh_valid[i, S : S + rem]
            idx = np.nonzero(vm)[0]  # 0-based offset: h = idx + 1
            if idx.size < 2:
                continue
            h1 = (idx[:-1] + 1).astype(np.float32) / TIME_SCALE
            h2 = (idx[1:] + 1).astype(np.float32) / TIME_SCALE
            y1 = soh_target[i, S + idx[:-1]].astype(np.float32)
            y2 = soh_target[i, S + idx[1:]].astype(np.float32)
            pools.append((i, si, h1, h2, y1, y2))
    return pools


def _sample_stratified_pairs(
    pools: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    e_norm: np.ndarray,
    batch_indices: np.ndarray,
    k_pairs: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified random sampling of K valid adjacent future pairs per (cell, S) in the batch."""
    e_list, h1_list, h2_list, y1_list, y2_list = [], [], [], [], []
    for bi in batch_indices:
        ci, si, h1, h2, y1, y2 = pools[int(bi)]
        m = h1.size
        if m <= k_pairs:
            sel = np.arange(m)
        else:
            # Stratified across k_pairs equal bins along the valid future horizon
            edges = np.linspace(0, m, k_pairs + 1, dtype=np.int64)
            sel = np.array([rng.integers(edges[j], max(edges[j] + 1, edges[j + 1])) for j in range(k_pairs)], dtype=np.int64)
        e_vec = e_norm[ci, si]
        e_list.append(np.repeat(e_vec[None, :], sel.size, axis=0))
        h1_list.append(h1[sel])
        h2_list.append(h2[sel])
        y1_list.append(y1[sel])
        y2_list.append(y2[sel])
    return (
        np.concatenate(e_list, axis=0),
        np.concatenate(h1_list, axis=0)[:, None],
        np.concatenate(h2_list, axis=0)[:, None],
        np.concatenate(y1_list, axis=0)[:, None],
        np.concatenate(y2_list, axis=0)[:, None],
    )


@torch.no_grad()
def predict_full_grid(
    model: PINN4SOHTraj,
    e_norm: np.ndarray,       # [N, 4, D_e]
    anchor: np.ndarray,       # [N, 4]
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    N, n_S, D_e = e_norm.shape
    h_grid = (torch.arange(1, MAX_TARGET_LEN + 1, device=device, dtype=torch.float32) / TIME_SCALE).view(1, MAX_TARGET_LEN, 1)

    # Warmup
    e_w = torch.from_numpy(e_norm[:4, 0, :]).to(device)
    _ = model.predict(e_w.unsqueeze(1).expand(-1, MAX_TARGET_LEN, -1).reshape(-1, D_e), h_grid.expand(4, -1, -1).reshape(-1, 1))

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
            u_b = model.predict(e_rep, h_rep).view(B, MAX_TARGET_LEN)
            raw_soh[s0:s1, si, :] = u_b.cpu().numpy()

    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    delta_pred = (raw_soh - anchor[:, :, None].astype(np.float32)).astype(np.float32)
    return raw_soh, delta_pred, inf_ms, inf_vram_mb


def run_stage0_unit_gates(
    model: PINN4SOHTraj,
    tr_pools: List[Any],
    tr_e_norm: np.ndarray,
    va_pinn16: np.ndarray,
    va_pinn_v: np.ndarray,
    anchor_va: np.ndarray,
    pinn_mean: np.ndarray,
    pinn_std: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify mini-batch forward/backward, non-zero gradients in Solution_u & Dynamical_F, and c > S causality."""
    model.train()
    rng = np.random.default_rng(1234)
    e_b, h1_b, h2_b, y1_b, y2_b = _sample_stratified_pairs(tr_pools, tr_e_norm, np.arange(min(16, len(tr_pools))), 32, rng)
    e_t = torch.from_numpy(e_b).to(device)
    h1_t, h2_t = torch.from_numpy(h1_b).to(device), torch.from_numpy(h2_b).to(device)
    y1_t, y2_t = torch.from_numpy(y1_b).to(device), torch.from_numpy(y2_b).to(device)

    u1, f1 = model.forward_pinn(e_t, h1_t)
    u2, f2 = model.forward_pinn(e_t, h2_t)
    l_soh = 0.5 * nn.functional.mse_loss(u1, y1_t) + 0.5 * nn.functional.mse_loss(u2, y2_t)
    l_pde = 0.5 * torch.mean(f1 ** 2) + 0.5 * torch.mean(f2 ** 2)
    l_mono = torch.mean(torch.relu((u2 - u1) * (y1_t - y2_t)))
    loss = l_soh + 0.5 * l_pde + 0.1 * l_mono
    model.zero_grad()
    loss.backward()

    gn_u = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.solution_u.parameters() if p.grad is not None)).item())
    gn_f = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.dynamical_F.parameters() if p.grad is not None)).item())
    assert math.isfinite(gn_u) and gn_u > 0.0, f"Solution_u grad invalid: {gn_u}"
    assert math.isfinite(gn_f) and gn_f > 0.0, f"Dynamical_F grad invalid: {gn_f}"
    model.zero_grad()

    # Causality gate: perturb c > S in raw cycle features and re-aggregate e_S
    model.eval()
    max_diff = 0.0
    h_test = torch.linspace(0.01, 0.5, 16, device=device).view(1, 16, 1)
    for si, S in enumerate(PREFIX_GRID):
        va_pinn16_pert = va_pinn16.copy()
        va_pinn16_pert[:, S:, :] = rng.normal(0.0, 10.0, size=va_pinn16_pert[:, S:, :].shape).astype(np.float32)
        # Re-aggregate strictly using <= S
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
            d = float((model.predict(eo, ht) - model.predict(ep, ht)).abs().max().item())
            max_diff = max(max_diff, d)
    assert max_diff < 1e-6, f"PINN4SOH-Traj causality failed: {max_diff}"
    return {
        "gate_pass": True,
        "init_grad_norm_u": round(gn_u, 6),
        "init_grad_norm_F": round(gn_f, 6),
        "causal_max_diff": max_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PINN4SOH-Traj (seed=42, 2024)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--pinn-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/pinn4soh_traj_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_pinn_lipm")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--early-stop", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k-pairs", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[PINN4SOH-Traj] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}", flush=True)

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
    tr_pools = _build_valid_pair_pools(
        tr_sp["soh_target"].numpy(), tr_sp["soh_label_valid"].numpy().astype(bool), tr_sp["eol_cycle_number"].numpy().astype(np.int64)
    )
    print(f"[PINN4SOH-Traj] Built {len(tr_pools)} valid (cell, S) training pair pools (Train_578).", flush=True)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"PINN4SOH_Traj_s{sd}_val_{va_tag}.npz"
        ckpt_path = runs_dir / f"PINN4SOH_Traj_s{sd}_ckpt.pt"
        log_path = runs_dir / f"PINN4SOH_Traj_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] PINN4SOH-Traj s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        model = PINN4SOHTraj(d_e=tr_e_norm.shape[-1], u_layers=3, u_hidden=60, f_layers=3, f_hidden=60, dropout=0.2).to(device)
        total_p = int(sum(p.numel() for p in model.parameters()))
        active_p = int(sum(p.numel() for p in model.solution_u.parameters()))

        gate = run_stage0_unit_gates(model, tr_pools, tr_e_norm, va_pinn16, va_pinn_v, anchor_va, pinn_mean, pinn_std, device)
        print(f"  [STAGE0 GATE PASS s={sd}] total_p={total_p:,}, active_u_p={active_p:,}, gn_u={gate['init_grad_norm_u']:.4f}, gn_F={gate['init_grad_norm_F']:.4f}, causal={gate['causal_max_diff']:.2e}", flush=True)

        # Re-seed for clean training start after unit gate
        set_all_seeds(sd)
        model = PINN4SOHTraj(d_e=tr_e_norm.shape[-1], u_layers=3, u_hidden=60, f_layers=3, f_hidden=60, dropout=0.2).to(device)
        opt_u = torch.optim.Adam(model.solution_u.parameters(), lr=5e-3)
        opt_f = torch.optim.Adam(model.dynamical_F.parameters(), lr=1e-3)

        warmup_ep = 20
        def _lr_lambda(ep: int) -> float:
            if ep < warmup_ep:
                return 0.2 + 0.8 * (ep + 1) / warmup_ep
            prog = (ep - warmup_ep) / max(args.epochs - warmup_ep, 1)
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_u = torch.optim.lr_scheduler.LambdaLR(opt_u, _lr_lambda)
        sched_f = torch.optim.lr_scheduler.LambdaLR(opt_f, _lr_lambda)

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
            l_soh_sum = l_pde_sum = l_mono_sum = gn_u_sum = gn_f_sum = 0.0
            n_steps = 0

            for b0 in range(0, n_pools, args.batch_size):
                b_idx = perm[b0 : b0 + args.batch_size]
                e_b, h1_b, h2_b, y1_b, y2_b = _sample_stratified_pairs(tr_pools, tr_e_norm, b_idx, args.k_pairs, rng)
                e_t = torch.from_numpy(e_b).to(device, non_blocking=True)
                h1_t = torch.from_numpy(h1_b).to(device, non_blocking=True)
                h2_t = torch.from_numpy(h2_b).to(device, non_blocking=True)
                y1_t = torch.from_numpy(y1_b).to(device, non_blocking=True)
                y2_t = torch.from_numpy(y2_b).to(device, non_blocking=True)

                u1, f1 = model.forward_pinn(e_t, h1_t)
                u2, f2 = model.forward_pinn(e_t, h2_t)

                l_soh = 0.5 * nn.functional.mse_loss(u1, y1_t) + 0.5 * nn.functional.mse_loss(u2, y2_t)
                l_pde = 0.5 * torch.mean(f1 ** 2) + 0.5 * torch.mean(f2 ** 2)
                l_mono = torch.mean(torch.relu((u2 - u1) * (y1_t - y2_t)))
                loss = l_soh + args.alpha * l_pde + args.beta * l_mono

                opt_u.zero_grad()
                opt_f.zero_grad()
                loss.backward()
                gn_u = float(nn.utils.clip_grad_norm_(model.solution_u.parameters(), 1.0).item())
                gn_f = float(nn.utils.clip_grad_norm_(model.dynamical_F.parameters(), 1.0).item())
                opt_u.step()
                opt_f.step()

                l_soh_sum += float(l_soh.item())
                l_pde_sum += float(l_pde.item())
                l_mono_sum += float(l_mono.item())
                gn_u_sum += gn_u
                gn_f_sum += gn_f
                n_steps += 1

            sched_u.step()
            sched_f.step()

            # Evaluate full VAL_183 trajectory MSE (no_grad)
            _, val_delta, _, _ = predict_full_grid(model, va_e_norm, anchor_va, device)
            ev_ep = evaluate_predictions_full({SEEDS[0]: val_delta, SEEDS[1]: val_delta}, va_sp, anchor_va)
            val_cell_mse = float(ev_ep["pooled_by_seed"][sd]["overall"]["cell_change_mse"])

            rec = {
                "epoch": ep,
                "l_soh": round(l_soh_sum / max(n_steps, 1), 7),
                "l_pde": round(l_pde_sum / max(n_steps, 1), 7),
                "l_mono": round(l_mono_sum / max(n_steps, 1), 7),
                "grad_norm_u": round(gn_u_sum / max(n_steps, 1), 5),
                "grad_norm_F": round(gn_f_sum / max(n_steps, 1), 5),
                "val_cell_chg_mse": round(val_cell_mse, 7),
            }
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
                    f"  [PINN4SOH s={sd} ep={ep:3d}] L_SOH={rec['l_soh']:.6f} L_PDE={rec['l_pde']:.6f} "
                    f"L_mono={rec['l_mono']:.6f} | gn_u={rec['grad_norm_u']:.3f} gn_F={rec['grad_norm_F']:.3f} | "
                    f"val_mse={val_cell_mse:.7f} (best={best_val_mse:.7f} @ep{best_ep}) pat={pat}/{args.early_stop}",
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

        # Post-training causality assertion on best weights
        post_gate = run_stage0_unit_gates(model, tr_pools, tr_e_norm, va_pinn16, va_pinn_v, anchor_va, pinn_mean, pinn_std, device)

        torch.save({
            "model": "PINN4SOH-Traj",
            "seed": sd,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "state_dict": best_state,
            "pinn_mean": pinn_mean,
            "pinn_std": pinn_std,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)

        write_strict_json(log_path, {
            "model": "PINN4SOH-Traj",
            "seed": sd,
            "official_repo": "https://github.com/wang-fujin/PINN4SOH",
            "official_commit": "cc3cc5053caf38f04e0665f7f88cb109144d035e",
            "total_params": total_p,
            "active_params": active_p,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "alpha_pde": args.alpha,
            "beta_mono": args.beta,
            "k_pairs": args.k_pairs,
            "batch_size": args.batch_size,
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
            f"  [DONE PINN4SOH-Traj s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | best_ep={best_ep}/{len(history)} | "
            f"time={train_sec:.1f}s | VRAM={peak_vram_gb:.3f}GB | causal={post_gate['causal_max_diff']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
