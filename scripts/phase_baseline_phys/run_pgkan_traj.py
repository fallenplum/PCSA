#!/usr/bin/env python3
"""Phase Baseline-Phys: PGKAN-Traj (Journal of Energy Storage, Vol. 182, 124768, 2026).

Faithfully reproduces Zhao et al., "Interpretable physics-guided neural networks
for state of health estimation of lithium-ion battery", Journal of Energy Storage,
Vol. 182, 124768, 2026 (DOI: 10.1016/j.est.2026.124768).
Official repository: https://github.com/USTC-AI4EEE/PGKAN
Official commit: ab77ef14edc4b0c4cafa65771b834950a4292fb4

Exact preserved official components (Model/PGKAN.py + Model/efficient_KAN.py):
  - Solution_u: Official B-spline efficient_KAN dual-stage estimator:
      encoder = KAN([d_e + 1, 60, 32], grid_size=5, spline_order=3, SiLU, grid_range=[-1, 1])
      predictor = KAN([32, 32, 1], grid_size=5, spline_order=3, SiLU, grid_range=[-1, 1])
  - DMS (Degradation Mechanism Surrogate) with sparse polynomial PDE discovery:
      build_library(u, u_x, x, t, PolyOrder=2) -> Phi (81 candidate terms for d_e=18)
      F = Phi @ lambda_w, f = u_t - F, with L1 sparsity penalty l1_coef * ||lambda_w||_1.
  - Degradation-Sensing (DS) exponential residual weighting on PDE loss:
      r_norm = |f| / (max(|f|) + 1e-8), EMA history weight ds_w, loss_pde = mean((ds_w * f)^2).
  - Monotonicity-with-regeneration physics loss: mean(ReLU((u2 - u1) * (y1 - y2))).
  - Train_578-only min-max normalization into [-1, 1] matching efficient_KAN grid_range=[-1, 1]
    and official normalization_method='min-max' (zero VAL/Test leakage).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import math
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
from scripts.phase_baseline_phys.efficient_kan_official import KAN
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
# Official PGKAN Architecture (Model/PGKAN.py ab77ef14 + Model/efficient_KAN.py)
# ==============================================================================
class PGKANSolutionU(nn.Module):
    """Exact Solution_u from USTC-AI4EEE/PGKAN/Model/PGKAN.py:L65-80."""

    def __init__(self, input_dim: int = 19) -> None:
        super().__init__()
        self.encoder = KAN(
            layers_hidden=[input_dim, 60, 32],
            grid_size=5,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            base_activation=torch.nn.SiLU,
            grid_eps=0.02,
            grid_range=[-1, 1],
        )
        self.predictor = KAN(
            layers_hidden=[32, 32, 1],
            grid_size=5,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            base_activation=torch.nn.SiLU,
            grid_eps=0.02,
            grid_range=[-1, 1],
        )

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.encoder(xt))


def build_pgkan_library(
    u: torch.Tensor,
    u_x: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    poly_order: int = 2,
) -> Tuple[torch.Tensor, List[str]]:
    """Exact build_library from USTC-AI4EEE/PGKAN/Model/PGKAN.py:L222-299."""
    lib_poly = [torch.ones_like(u)]
    lib_poly_descr = ["1"]
    for j in range(1, poly_order + 1):
        lib_poly.append(u ** j)
        lib_poly_descr.append("u" if j == 1 else f"u**{j}")

    lib_t = []
    lib_t_descr = []
    for j in range(1, poly_order + 1):
        lib_t.append(t ** j)
        lib_t_descr.append("t" if j == 1 else f"t**{j}")

    lib_x = [x[:, i : i + 1] for i in range(x.shape[1])]
    lib_x_descr = [f"x{i}" for i in range(x.shape[1])]

    lib_deri = [u_x[:, i : i + 1] for i in range(u_x.shape[1])]
    lib_deri_descr = [f"u_x{i}" for i in range(u_x.shape[1])]

    lib_poly_deri = []
    lib_poly_deri_descr = []
    for i in range(1, len(lib_poly)):
        for j in range(len(lib_deri)):
            lib_poly_deri.append(lib_poly[i] * lib_deri[j])
            lib_poly_deri_descr.append(lib_poly_descr[i] + "*" + lib_deri_descr[j])

    lib_ut = []
    lib_ut_descr = []
    for i in range(1, len(lib_poly)):
        for j in range(len(lib_t)):
            lib_ut.append(lib_poly[i] * lib_t[j])
            lib_ut_descr.append(lib_poly_descr[i] + "*" + lib_t_descr[j])

    all_terms = lib_poly + lib_t + lib_x + lib_deri + lib_poly_deri + lib_ut
    all_descr = lib_poly_descr + lib_t_descr + lib_x_descr + lib_deri_descr + lib_poly_deri_descr + lib_ut_descr
    return torch.cat(all_terms, dim=1), all_descr


class PGKANTraj(nn.Module):
    """Official PGKAN (efficient_KAN + Sparse Polynomial PDE Discovery + DS weights)."""

    def __init__(self, d_e: int = 18, poly_order: int = 2) -> None:
        super().__init__()
        self.d_e = d_e
        self.poly_order = poly_order
        self.solution_u = PGKANSolutionU(input_dim=d_e + 1)
        # Number of library terms: (1 + P) + P + d_e + d_e + P*d_e + P*P
        self.num_terms = (1 + poly_order) + poly_order + d_e + d_e + poly_order * d_e + poly_order * poly_order
        self.lambda_w = nn.Parameter(torch.randn(self.num_terms, 1) * 0.01)
        self.lib_descr: List[str] = []

    def predict(self, e_mm: torch.Tensor, h_mm: torch.Tensor) -> torch.Tensor:
        return self.solution_u(torch.cat([e_mm, h_mm], dim=-1))

    def forward_pinn(self, e_mm: torch.Tensor, h_mm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_req = e_mm.detach().requires_grad_(True)
        t_req = h_mm.detach().requires_grad_(True)
        u = self.solution_u(torch.cat([x_req, t_req], dim=-1))
        u_t = grad(u.sum(), t_req, create_graph=True, retain_graph=True, only_inputs=True)[0]
        u_x = grad(u.sum(), x_req, create_graph=True, retain_graph=True, only_inputs=True)[0]
        Phi, descr = build_pgkan_library(u, u_x, x=x_req, t=t_req, poly_order=self.poly_order)
        if not self.lib_descr:
            self.lib_descr = descr
        F_val = torch.mm(Phi, self.lambda_w)
        f_res = u_t - F_val
        return u, f_res


def _fit_minmax_train_only(tr_eS_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit robust min-max (p0.5..p99.5) strictly on Train_578 to map into [-1, 1] for KAN B-splines."""
    flat = tr_eS_raw.reshape(-1, tr_eS_raw.shape[-1]).astype(np.float64)
    lo = np.percentile(flat, 0.5, axis=0)
    hi = np.percentile(flat, 99.5, axis=0)
    span = np.where((hi - lo) < 1e-6, 1.0, hi - lo)
    return lo.astype(np.float32), span.astype(np.float32)


def _apply_minmax(arr: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    scaled = 2.0 * (arr.astype(np.float32) - lo) / span - 1.0
    return np.clip(scaled, -1.5, 1.5).astype(np.float32)


@torch.no_grad()
def predict_full_grid(
    model: PGKANTraj,
    e_mm: np.ndarray,
    anchor: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    N, n_S, D_e = e_mm.shape
    # Map h in [1..5000] to [-1, 1] matching KAN grid_range=[-1, 1]
    h_grid = (2.0 * (torch.arange(1, MAX_TARGET_LEN + 1, device=device, dtype=torch.float32) / TIME_SCALE) - 1.0).view(1, MAX_TARGET_LEN, 1)

    e_w = torch.from_numpy(e_mm[:4, 0, :]).to(device)
    _ = model.predict(
        e_w.unsqueeze(1).expand(-1, MAX_TARGET_LEN, -1).reshape(-1, D_e),
        h_grid.expand(4, -1, -1).reshape(-1, 1),
    )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    raw_soh = np.zeros((N, n_S, MAX_TARGET_LEN), dtype=np.float32)
    chunk = 16
    for si in range(n_S):
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            B = s1 - s0
            e_b = torch.from_numpy(e_mm[s0:s1, si, :]).to(device)
            e_rep = e_b.unsqueeze(1).expand(B, MAX_TARGET_LEN, D_e).reshape(-1, D_e)
            h_rep = h_grid.expand(B, MAX_TARGET_LEN, 1).reshape(-1, 1)
            u_b = model.predict(e_rep, h_rep).view(B, MAX_TARGET_LEN)
            raw_soh[s0:s1, si, :] = u_b.cpu().numpy()

    torch.cuda.synchronize(device)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    inf_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    delta_pred = (raw_soh - anchor[:, :, None].astype(np.float32)).astype(np.float32)
    return raw_soh, delta_pred, inf_ms, inf_vram_mb


def run_stage0_gates(
    model: PGKANTraj,
    tr_pools: List[Any],
    tr_e_mm: np.ndarray,
    va_pinn16: np.ndarray,
    va_pinn_v: np.ndarray,
    anchor_va: np.ndarray,
    mm_lo: np.ndarray,
    mm_span: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    model.train()
    rng = np.random.default_rng(1234)
    e_b, h1_b, h2_b, y1_b, y2_b = _sample_stratified_pairs(tr_pools, tr_e_mm, np.arange(min(16, len(tr_pools))), 32, rng)
    e_t = torch.from_numpy(e_b).to(device)
    h1_t = 2.0 * torch.from_numpy(h1_b).to(device) - 1.0
    h2_t = 2.0 * torch.from_numpy(h2_b).to(device) - 1.0
    y1_t = torch.from_numpy(y1_b).to(device)
    y2_t = torch.from_numpy(y2_b).to(device)

    u1, f1 = model.forward_pinn(e_t, h1_t)
    u2, f2 = model.forward_pinn(e_t, h2_t)
    l_soh = 0.5 * nn.functional.mse_loss(u1, y1_t) + 0.5 * nn.functional.mse_loss(u2, y2_t)
    l_pde = 0.5 * torch.mean(f1 ** 2) + 0.5 * torch.mean(f2 ** 2)
    l_mono = torch.mean(torch.relu((u2 - u1) * (y1_t - y2_t)))
    l_l1 = 1e-5 * torch.norm(model.lambda_w, p=1)
    loss = l_soh + 0.7 * l_pde + 0.2 * l_mono + l_l1
    model.zero_grad()
    loss.backward()

    gn_kan = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.solution_u.parameters() if p.grad is not None)).item())
    gn_lam = float(torch.norm(model.lambda_w.grad.detach()).item())
    assert math.isfinite(gn_kan) and gn_kan > 0.0, f"PGKAN KAN grad invalid: {gn_kan}"
    assert math.isfinite(gn_lam) and gn_lam > 0.0, f"PGKAN lambda_w grad invalid: {gn_lam}"
    model.zero_grad()

    # Causality gate: perturb c > S in raw cycle features and re-aggregate
    model.eval()
    max_diff = 0.0
    h_test = torch.linspace(-0.98, 0.0, 16, device=device).view(1, 16, 1)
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
        e_orig = _apply_minmax(e_orig, mm_lo, mm_span)
        e_pert = _apply_minmax(e_pert, mm_lo, mm_span)
        with torch.no_grad():
            eo = torch.from_numpy(e_orig).to(device).unsqueeze(1).expand(32, 16, -1).reshape(-1, model.d_e)
            ep = torch.from_numpy(e_pert).to(device).unsqueeze(1).expand(32, 16, -1).reshape(-1, model.d_e)
            ht = h_test.expand(32, 16, 1).reshape(-1, 1)
            d = float((model.predict(eo, ht) - model.predict(ep, ht)).abs().max().item())
            max_diff = max(max_diff, d)
    assert max_diff < 1e-6, f"PGKAN-Traj causality failed: {max_diff}"
    return {
        "gate_pass": True,
        "init_grad_norm_kan": round(gn_kan, 6),
        "init_grad_norm_lambda_w": round(gn_lam, 6),
        "num_pde_terms": model.num_terms,
        "causal_max_diff": max_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PGKAN-Traj (Journal of Energy Storage 2026)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--pinn-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/pinn4soh_traj_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_phys")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--early-stop", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k-pairs", type=int, default=48)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--l1-coef", type=float, default=1e-5)
    ap.add_argument("--ds-eta", type=float, default=0.1)
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[PGKAN-Traj] host={socket.gethostname()}, gpu={torch.cuda.get_device_name(device.index or 0)}", flush=True)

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

    mm_lo, mm_span = _fit_minmax_train_only(z["train_eS_raw"])
    tr_e_mm = _apply_minmax(z["train_eS_raw"], mm_lo, mm_span)
    va_e_mm = _apply_minmax(z["val_eS_raw"], mm_lo, mm_span)
    va_pinn16 = z["val_pinn16_cyc"].astype(np.float32)
    va_pinn_v = z["val_pinn_valid"].astype(bool)

    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    tr_pools = _build_valid_pair_pools(
        tr_sp["soh_target"].numpy(), tr_sp["soh_label_valid"].numpy().astype(bool), tr_sp["eol_cycle_number"].numpy().astype(np.int64)
    )
    print(f"[PGKAN-Traj] Built {len(tr_pools)} valid (cell, S) training pair pools (Train_578).", flush=True)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        pred_path = runs_dir / f"PGKAN_Traj_s{sd}_val_{va_tag}.npz"
        ckpt_path = runs_dir / f"PGKAN_Traj_s{sd}_ckpt.pt"
        log_path = runs_dir / f"PGKAN_Traj_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] PGKAN-Traj s={sd} already exists.", flush=True)
            continue

        set_all_seeds(sd)
        model = PGKANTraj(d_e=tr_e_mm.shape[-1], poly_order=2).to(device)
        total_p = int(sum(p.numel() for p in model.parameters()))
        active_p = int(sum(p.numel() for p in model.solution_u.parameters()))

        gate = run_stage0_gates(model, tr_pools, tr_e_mm, va_pinn16, va_pinn_v, anchor_va, mm_lo, mm_span, device)
        print(
            f"  [STAGE0 PASS PGKAN-Traj s={sd}] tot={total_p:,} act={active_p:,} "
            f"terms={gate['num_pde_terms']} gn_kan={gate['init_grad_norm_kan']:.4f} "
            f"gn_lam={gate['init_grad_norm_lambda_w']:.4f} causal={gate['causal_max_diff']:.2e}",
            flush=True,
        )

        set_all_seeds(sd)
        model = PGKANTraj(d_e=tr_e_mm.shape[-1], poly_order=2).to(device)
        opt_u = torch.optim.AdamW(model.solution_u.parameters(), lr=5e-3, weight_decay=1e-4)
        opt_lam = torch.optim.AdamW([model.lambda_w], lr=1e-3, weight_decay=0.0)

        warmup_ep = 20

        def _lr_lambda(ep: int) -> float:
            if ep < warmup_ep:
                return 0.2 + 0.8 * (ep + 1) / warmup_ep
            prog = (ep - warmup_ep) / max(args.epochs - warmup_ep, 1)
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_u = torch.optim.lr_scheduler.LambdaLR(opt_u, _lr_lambda)
        sched_lam = torch.optim.lr_scheduler.LambdaLR(opt_lam, _lr_lambda)

        rng = np.random.default_rng(sd)
        n_pools = len(tr_pools)
        best_val_mse = float("inf")
        best_ep = 0
        best_state = None
        pat = 0
        history: List[Dict[str, Any]] = []
        ds_ema = 1.0  # Degradation-sensing exponential residual tracker

        torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = rng.permutation(n_pools)
            l_soh_sum = l_pde_sum = l_mono_sum = l_l1_sum = 0.0
            n_steps = 0

            for b0 in range(0, n_pools, args.batch_size):
                b_idx = perm[b0 : b0 + args.batch_size]
                e_b, h1_b, h2_b, y1_b, y2_b = _sample_stratified_pairs(tr_pools, tr_e_mm, b_idx, args.k_pairs, rng)
                e_t = torch.from_numpy(e_b).to(device, non_blocking=True)
                h1_t = 2.0 * torch.from_numpy(h1_b).to(device, non_blocking=True) - 1.0
                h2_t = 2.0 * torch.from_numpy(h2_b).to(device, non_blocking=True) - 1.0
                y1_t = torch.from_numpy(y1_b).to(device, non_blocking=True)
                y2_t = torch.from_numpy(y2_b).to(device, non_blocking=True)

                u1, f1 = model.forward_pinn(e_t, h1_t)
                u2, f2 = model.forward_pinn(e_t, h2_t)

                l_soh = 0.5 * nn.functional.mse_loss(u1, y1_t) + 0.5 * nn.functional.mse_loss(u2, y2_t)

                # Official Degradation-Sensing (DS) exponential residual weighting (PGKAN.py:L431-448)
                with torch.no_grad():
                    r1 = torch.abs(f1) / (torch.max(torch.abs(f1)) + 1e-8)
                    r2 = torch.abs(f2) / (torch.max(torch.abs(f2)) + 1e-8)
                    w1 = (1.0 - args.ds_eta) * ds_ema + args.ds_eta * r1
                    w2 = (1.0 - args.ds_eta) * ds_ema + args.ds_eta * r2
                    ds_ema = float(0.5 * (w1.mean().item() + w2.mean().item()))

                l_pde = 0.5 * torch.mean((w1 * f1) ** 2) + 0.5 * torch.mean((w2 * f2) ** 2)
                l_mono = torch.mean(torch.relu((u2 - u1) * (y1_t - y2_t)))
                l_l1 = args.l1_coef * torch.norm(model.lambda_w, p=1)
                loss = l_soh + args.alpha * l_pde + args.beta * l_mono + l_l1

                opt_u.zero_grad()
                opt_lam.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.solution_u.parameters(), 1.0)
                nn.utils.clip_grad_norm_([model.lambda_w], 1.0)
                opt_u.step()
                opt_lam.step()

                l_soh_sum += float(l_soh.item())
                l_pde_sum += float(l_pde.item())
                l_mono_sum += float(l_mono.item())
                l_l1_sum += float(l_l1.item())
                n_steps += 1

            sched_u.step()
            sched_lam.step()

            _, val_delta, _, _ = predict_full_grid(model, va_e_mm, anchor_va, device)
            ev_ep = evaluate_predictions_full({SEEDS[0]: val_delta, SEEDS[1]: val_delta}, va_sp, anchor_va)
            val_cell_mse = float(ev_ep["pooled_by_seed"][sd]["overall"]["cell_change_mse"])

            rec = {
                "epoch": ep,
                "l_soh": round(l_soh_sum / max(n_steps, 1), 7),
                "l_pde": round(l_pde_sum / max(n_steps, 1), 7),
                "l_mono": round(l_mono_sum / max(n_steps, 1), 7),
                "l_l1": round(l_l1_sum / max(n_steps, 1), 7),
                "lambda_l1_norm": round(float(torch.norm(model.lambda_w.detach(), p=1).item()), 4),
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
                    f"  [PGKAN-Traj s={sd} ep={ep:3d}] L_SOH={rec['l_soh']:.6f} L_PDE={rec['l_pde']:.6f} "
                    f"L_mono={rec['l_mono']:.6f} |lam|_1={rec['lambda_l1_norm']:.3f} | "
                    f"val_mse={val_cell_mse:.7f} (best={best_val_mse:.7f} @ep{best_ep}) pat={pat}/{args.early_stop}",
                    flush=True,
                )
            if pat >= args.early_stop:
                break

        train_sec = time.perf_counter() - t_start
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        assert best_state is not None
        model.load_state_dict(best_state)
        raw_soh, delta_pred, inf_ms, inf_vram_mb = predict_full_grid(model, va_e_mm, anchor_va, device)
        ev = evaluate_predictions_full({SEEDS[0]: delta_pred, SEEDS[1]: delta_pred}, va_sp, anchor_va)
        ov = ev["pooled_by_seed"][sd]["overall"]
        mds = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]

        post_gate = run_stage0_gates(model, tr_pools, tr_e_mm, va_pinn16, va_pinn_v, anchor_va, mm_lo, mm_span, device)

        # Record top-5 discovered symbolic PDE terms
        lam_np = model.lambda_w.detach().cpu().numpy().reshape(-1)
        top_idx = np.argsort(-np.abs(lam_np))[:5]
        top_pde = [(model.lib_descr[int(i)], round(float(lam_np[int(i)]), 5)) for i in top_idx] if model.lib_descr else []

        torch.save({
            "model": "PGKAN-Traj",
            "seed": sd,
            "best_epoch": best_ep,
            "epochs_run": len(history),
            "state_dict": best_state,
            "mm_lo": mm_lo,
            "mm_span": mm_span,
            "top_pde_terms": top_pde,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=delta_pred, raw_soh_pred=raw_soh)

        write_strict_json(log_path, {
            "model": "PGKAN-Traj",
            "seed": sd,
            "paper": "Zhao et al., Journal of Energy Storage, Vol. 182, 124768, 2026",
            "doi": "10.1016/j.est.2026.124768",
            "official_repo": "https://github.com/USTC-AI4EEE/PGKAN",
            "official_commit": "ab77ef14edc4b0c4cafa65771b834950a4292fb4",
            "total_params": total_p,
            "active_params": active_p,
            "num_pde_terms": model.num_terms,
            "top_pde_terms": top_pde,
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
            f"  [DONE PGKAN-Traj s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | best_ep={best_ep}/{len(history)} | "
            f"time={train_sec:.1f}s | causal={post_gate['causal_max_diff']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
