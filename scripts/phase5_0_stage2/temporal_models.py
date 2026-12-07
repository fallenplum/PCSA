"""Phase 5-0 Stage 2 Core Module:
1. Cached 98-step causal state sequence loader (v_3..v_100, stored in scratch outside git).
2. Phase A CPU capacity controls: C2-EndpointRepeat (11,052 params) & C1-Wide (78->96->36, 11,076 params).
3. Phase B GPU formal models: C2-GPU (11,052 params), C3 DenseMamba2+MeanPool (11,024 params),
   and C4 independently trained intermediate-shuffled negative control (11,024 params).
4. Fixed-horizon decomposition supporting both EXCL_STANFORD2_RWTH and EXCL_HUST_ISU_ILCC sensitivities.
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from scripts.phase3x.x3m_meta_attribution import MLP_LR, MLP_STEPS, MLP_WEIGHT_DECAY
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID
from scripts.phase4_2.initial_vs_latest import EXCL_STANFORD2_RWTH
from scripts.phase5_0.causal_seq_models import (
    C2SeqPoolNet,
    D_SEQ,
    H_PHI,
    extract_causal_state_sequence_v3_100,
)
from src.models.battery_mamba_prefix_future.model import DenseMamba2, isolated_cpu_seed

SCRATCH_SEQ_CACHE = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase5_0_seq_v3_100.npz"
)
EXCL_HUST_ISU_ILCC: Tuple[str, ...] = ("HUST", "ISU_ILCC")

CPU_CONTROL_ARMS: Tuple[str, ...] = ("C2", "C2-EndpointRepeat", "C1-Wide")
GPU_FORMAL_ARMS: Tuple[str, ...] = ("C2-GPU", "C3", "C4")


# ---------------------------------------------------------------------------
# 1. Scratch Cache for Strictly Causal 98-Step State Sequences
# ---------------------------------------------------------------------------

def load_or_extract_causal_seq_cache(
    tr_sp: Dict[str, Any],
    va_sp: Dict[str, Any],
    cache_path: Path = SCRATCH_SEQ_CACHE,
) -> Dict[str, np.ndarray]:
    """Load cached v_3..v_100 [N, 98, 24] sequences or extract & save once to scratch."""
    if cache_path.exists():
        d = np.load(cache_path)
        V_seq_tr = d["V_seq_tr"]
        V_val_tr = d["V_val_tr"]
        V_seq_va = d["V_seq_va"]
        V_val_va = d["V_val_va"]
        assert V_seq_tr.shape == (int(tr_sp["R"].shape[0]), 98, 24)
        assert V_seq_va.shape == (int(va_sp["R"].shape[0]), 98, 24)
        return {
            "V_seq_tr": V_seq_tr,
            "V_val_tr": V_val_tr,
            "V_seq_va": V_seq_va,
            "V_val_va": V_val_va,
        }

    V_seq_tr, V_val_tr = extract_causal_state_sequence_v3_100(tr_sp)
    V_seq_va, V_val_va = extract_causal_state_sequence_v3_100(va_sp)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        V_seq_tr=V_seq_tr,
        V_val_tr=V_val_tr,
        V_seq_va=V_seq_va,
        V_val_va=V_val_va,
    )
    return {
        "V_seq_tr": V_seq_tr,
        "V_val_tr": V_val_tr,
        "V_seq_va": V_seq_va,
        "V_val_va": V_val_va,
    }


# ---------------------------------------------------------------------------
# 2. C2-EndpointRepeat (CPU Capacity Control, Identical Architecture to C2)
# ---------------------------------------------------------------------------

def build_endpoint_repeat_prefix(
    X_seq: np.ndarray,  # [N, 98, 24]
    mask: np.ndarray,   # [N, 98]
    S: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct length-(S-2) sequence repeating ONLY Initial (v_3) & Latest (v_S).

    Zero intermediate observations (indices 1..S-4) are read or exposed.
    """
    L_S = S - 2
    assert L_S >= 2
    n_init = L_S // 2
    n_late = L_S - n_init
    x_init = np.repeat(X_seq[:, 0:1, :], n_init, axis=1)
    x_late = np.repeat(X_seq[:, L_S - 1 : L_S, :], n_late, axis=1)
    m_init = np.repeat(mask[:, 0:1], n_init, axis=1)
    m_late = np.repeat(mask[:, L_S - 1 : L_S], n_late, axis=1)
    return np.concatenate([x_init, x_late], axis=1), np.concatenate([m_init, m_late], axis=1)


def fit_predict_c2_endpoint_repeat_bmm(
    X_c1_tr: np.ndarray,
    X_seq_tr: np.ndarray,
    mask_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_c1_ev_by_S: Dict[int, np.ndarray],
    X_seq_ev: np.ndarray,
    mask_ev: np.ndarray,
    *,
    hidden_dim: int = 64,
    weight_decay: float = MLP_WEIGHT_DECAY,
    lr: float = MLP_LR,
    steps: int = MLP_STEPS,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Train exact C2SeqPoolNet on endpoint-repeated sequence (v_3, v_S only -> zero intermediate steps)."""
    K = gram_tr["r"].shape[1]
    X_c1_tr_t = torch.from_numpy(X_c1_tr.astype(np.float32))
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    # Extract ONLY endpoint tokens t=3 (idx 0) and t=S (idx S-3) — exact algebraic equivalence to L_S repeat!
    end_idx = [0] + [S - 3 for S in PREFIX_GRID]
    X_end_tr = torch.from_numpy(X_seq_tr[:, end_idx, :].astype(np.float32))  # [N_tr, 5, 24]
    m_end_tr = torch.from_numpy(mask_tr[:, end_idx].astype(np.float32))      # [N_tr, 5]

    with isolated_cpu_seed(seed):
        net = C2SeqPoolNet(d_c1=X_c1_tr.shape[1], d_step=24, d_seq=D_SEQ, h_phi=H_PHI, hidden_dim=hidden_dim, k_knots=K)

    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t0 = time.perf_counter()
    net.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        Z_end = net.encode_seq_steps(X_end_tr)  # [N_tr, 5, 16]
        h_parts = []
        for idx_s, S in enumerate(PREFIX_GRID):
            L_S = S - 2
            n_init = L_S // 2
            n_late = L_S - n_init
            mi = float(n_init) * m_end_tr[:, 0:1]
            ml = float(n_late) * m_end_tr[:, 1 + idx_s : 2 + idx_s]
            denom = (mi + ml).clamp_min(1.0)
            pooled = (mi * Z_end[:, 0, :] + ml * Z_end[:, 1 + idx_s, :]) / denom
            h_parts.append(net.seq_norm(pooled) / math.sqrt(float(D_SEQ)))
        h_stack = torch.cat(h_parts, dim=0)
        kn = net.head(torch.cat([X_c1_tr_t, h_stack], dim=1))
        quad = (kn.unsqueeze(1) @ G_t @ kn.unsqueeze(2)).sum() * scale
        lin = -2.0 * (kn * r_t).sum() * scale
        loss = quad + lin + c_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    net.eval()
    X_end_ev = torch.from_numpy(X_seq_ev[:, end_idx, :].astype(np.float32))
    m_end_ev = torch.from_numpy(mask_ev[:, end_idx].astype(np.float32))
    n_ev = X_seq_ev.shape[0]
    preds: Dict[int, np.ndarray] = {}
    h_ev_e: List[float] = []

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        Z_ev = net.encode_seq_steps(X_end_ev)
        for idx_s, S in enumerate(PREFIX_GRID):
            L_S = S - 2
            n_init = L_S // 2
            n_late = L_S - n_init
            mi = float(n_init) * m_end_ev[:, 0:1]
            ml = float(n_late) * m_end_ev[:, 1 + idx_s : 2 + idx_s]
            denom = (mi + ml).clamp_min(1.0)
            pooled = (mi * Z_ev[:, 0, :] + ml * Z_ev[:, 1 + idx_s, :]) / denom
            h_s = net.seq_norm(pooled) / math.sqrt(float(D_SEQ))
            h_ev_e.append(float((h_s * h_s).sum(dim=1).mean().item()))
            x_c1_t = torch.from_numpy(X_c1_ev_by_S[S].astype(np.float32))
            preds[S] = net.head(torch.cat([x_c1_t, h_s], dim=1)).numpy().astype(np.float64)
    infer_s = time.perf_counter() - t_inf0

    meta = {
        "n_params": int(n_params),
        "train_time_s": float(train_s),
        "infer_time_ms_per_cell_prefix": 1000.0 * float(infer_s) / max(n_ev * len(PREFIX_GRID), 1),
        "h_seq_energy": float(np.mean(h_ev_e)),
    }
    return preds, meta


# ---------------------------------------------------------------------------
# 3. GPU Native DenseMamba2 + Masked Mean Pooling (C3 / C4) & Strict FP32
# ---------------------------------------------------------------------------

def configure_strict_fp32_device(device_str: str = "cuda") -> torch.device:
    dev = torch.device(device_str)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but not available!"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return dev


class C3MambaPoolNet(nn.Module):
    """C1 (78d) + native DenseMamba2(d_model=16, d_state=8, headdim=8) + masked mean pool (16d) -> 94->64->36.

    Note: Uses dense O(L^2) causal SSD kernel (src.models.battery_mamba_prefix_future.DenseMamba2)
    with completely unmodified internal delta/A/B/C parameterization; NOT an official fused CUDA kernel.
    """

    def __init__(self, d_c1: int = 78, d_step: int = 24, d_seq: int = D_SEQ, hidden_dim: int = 64, k_knots: int = 36) -> None:
        super().__init__()
        self.d_seq = int(d_seq)
        self.seq_in = nn.Sequential(
            nn.Linear(d_step, d_seq),
            nn.LayerNorm(d_seq),
        )
        self.mamba = DenseMamba2(d_model=d_seq, d_state=8, d_conv=4, expand=2, headdim=8)
        self.seq_norm = nn.LayerNorm(d_seq)
        self.head = nn.Sequential(
            nn.Linear(d_c1 + d_seq, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, k_knots),
        )
        with torch.no_grad():
            nn.init.normal_(self.head[-1].weight, std=1e-3)
            self.head[-1].bias.zero_()

    def forward_at_S(self, x_c1: torch.Tensor, x_seq_prefix: torch.Tensor, mask_prefix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_p = self.mamba(self.seq_in(x_seq_prefix))  # [N, L_S, d_seq]
        m = mask_prefix.to(z_p.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        pooled = (z_p * m).sum(dim=1) / denom
        h_s = self.seq_norm(pooled) / math.sqrt(float(self.d_seq))
        kn = self.head(torch.cat([x_c1, h_s], dim=1))
        return kn, h_s


def build_c4_shuffled_seq_by_S(
    X_seq: np.ndarray,      # [N, 98, 24]
    mask: np.ndarray,       # [N, 98]
    cell_ids: Sequence[str],
    seed: int,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Deterministically shuffle ONLY intermediate tokens 1..L_S-2 per (cell, S, seed); keep v_3 & v_S fixed."""
    n = X_seq.shape[0]
    assert len(cell_ids) == n
    out_x: Dict[int, np.ndarray] = {}
    out_m: Dict[int, np.ndarray] = {}
    for S in PREFIX_GRID:
        L_S = S - 2
        xs = np.array(X_seq[:, :L_S, :], dtype=np.float64, copy=True)
        ms = np.array(mask[:, :L_S], dtype=bool, copy=True)
        if L_S >= 4:
            L_mid = L_S - 2
            id_mid = np.arange(1, L_S - 1)
            for i in range(n):
                h_seed = int.from_bytes(
                    hashlib.sha256(f"C4_SHUFFLE/{seed}/{cell_ids[i]}/{S}".encode("utf-8")).digest()[:8],
                    "big",
                )
                rng = np.random.Generator(np.random.PCG64(h_seed))
                perm = rng.permutation(L_mid) + 1
                if np.array_equal(perm, id_mid):
                    perm[0], perm[1] = perm[1], perm[0]
                xs[i, 1 : L_S - 1, :] = xs[i, perm, :]
                ms[i, 1 : L_S - 1] = ms[i, perm]
        out_x[S] = xs
        out_m[S] = ms
    return out_x, out_m


def slice_causal_seq_by_S(
    X_seq: np.ndarray,
    mask: np.ndarray,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    return (
        {S: X_seq[:, : S - 2, :] for S in PREFIX_GRID},
        {S: mask[:, : S - 2] for S in PREFIX_GRID},
    )


def fit_predict_seq_arm_gpu(
    arm: str,
    X_c1_tr: np.ndarray,
    X_seq_tr_by_S: Dict[int, np.ndarray],
    mask_tr_by_S: Dict[int, np.ndarray],
    gram_tr: Dict[str, Any],
    X_c1_ev_by_S: Dict[int, np.ndarray],
    X_seq_ev_by_S: Dict[int, np.ndarray],
    mask_ev_by_S: Dict[int, np.ndarray],
    *,
    device: torch.device,
    hidden_dim: int = 64,
    weight_decay: float = MLP_WEIGHT_DECAY,
    lr: float = MLP_LR,
    steps: int = MLP_STEPS,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Train C2-GPU, C3, or C4 under strictly identical device, FP32 precision, loop structure, and optimizer."""
    assert arm in GPU_FORMAL_ARMS, arm
    K = gram_tr["r"].shape[1]
    n_tr = X_seq_tr_by_S[PREFIX_GRID[0]].shape[0]
    n_ev = X_seq_ev_by_S[PREFIX_GRID[0]].shape[0]

    X_c1_tr_t = torch.from_numpy(X_c1_tr.astype(np.float32)).to(device)
    X_seq_tr_t = {S: torch.from_numpy(X_seq_tr_by_S[S].astype(np.float32)).to(device) for S in PREFIX_GRID}
    m_tr_t = {S: torch.from_numpy(mask_tr_by_S[S]).to(device) for S in PREFIX_GRID}

    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32)).to(device)
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32)).to(device)
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    # Always initialize weights on CPU with isolated_cpu_seed BEFORE .to(device) for strict CPU/GPU parity!
    with isolated_cpu_seed(seed):
        if arm == "C2-GPU":
            net: nn.Module = C2SeqPoolNet(d_c1=X_c1_tr.shape[1], d_step=24, d_seq=D_SEQ, h_phi=H_PHI, hidden_dim=hidden_dim, k_knots=K)
        else:
            net = C3MambaPoolNet(d_c1=X_c1_tr.shape[1], d_step=24, d_seq=D_SEQ, hidden_dim=hidden_dim, k_knots=K)
    net = net.to(device)

    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    net.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        kn_parts = []
        for idx_s, S in enumerate(PREFIX_GRID):
            x_c1_s = X_c1_tr_t[idx_s * n_tr : (idx_s + 1) * n_tr]
            if arm == "C2-GPU":
                kn_s = net.forward_at_S(x_c1_s, X_seq_tr_t[S], m_tr_t[S])
            else:
                kn_s, _ = net.forward_at_S(x_c1_s, X_seq_tr_t[S], m_tr_t[S])
            kn_parts.append(kn_s)
        kn = torch.cat(kn_parts, dim=0)
        quad = (kn.unsqueeze(1) @ G_t @ kn.unsqueeze(2)).sum() * scale
        lin = -2.0 * (kn * r_t).sum() * scale
        loss = quad + lin + c_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0

    net.eval()
    preds: Dict[int, np.ndarray] = {}
    h_ev_e: List[float] = []
    X_c1_ev_t = {S: torch.from_numpy(X_c1_ev_by_S[S].astype(np.float32)).to(device) for S in PREFIX_GRID}
    X_seq_ev_t = {S: torch.from_numpy(X_seq_ev_by_S[S].astype(np.float32)).to(device) for S in PREFIX_GRID}
    m_ev_t = {S: torch.from_numpy(mask_ev_by_S[S]).to(device) for S in PREFIX_GRID}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for S in PREFIX_GRID:
            if arm == "C2-GPU":
                z_p = net.encode_seq_steps(X_seq_ev_t[S])
                h_s = net.pool_prefix(z_p, m_ev_t[S])
                kn_s = net.head(torch.cat([X_c1_ev_t[S], h_s], dim=1))
            else:
                kn_s, h_s = net.forward_at_S(X_c1_ev_t[S], X_seq_ev_t[S], m_ev_t[S])
            h_ev_e.append(float((h_s * h_s).sum(dim=1).mean().item()))
            preds[S] = kn_s.detach().cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_s = time.perf_counter() - t_inf0

    meta = {
        "n_params": int(n_params),
        "train_time_s": float(train_s),
        "infer_time_ms_per_cell_prefix": 1000.0 * float(infer_s) / max(n_ev * len(PREFIX_GRID), 1),
        "peak_vram_mb": float(peak_vram_mb),
        "h_seq_energy": float(np.mean(h_ev_e)),
    }
    return preds, meta


# ---------------------------------------------------------------------------
# 4. Fixed-Horizon Decomposition with Dual Sensitivity Subsets
# ---------------------------------------------------------------------------

def run_stage2_horizon_decomposition(
    tr_sp: Dict[str, Any],
    clusters_tr: np.ndarray,
    lodo_oof_delta: Dict[Tuple[str, int, int], np.ndarray],
    arms: Sequence[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy()
    eol_all = tr_sp["eol_cycle_number"].numpy()
    ds_arr = np.asarray(tr_sp["dataset"])
    n_tr = len(ds_arr)

    subsets = (
        ("ALL_VALID_DS", ()),
        ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH),
        ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC),
    )

    for S in PREFIX_GRID:
        targets: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for h in (100, 500, 1000):
            c = S + h
            if c <= y_all.shape[1]:
                valid_h = (c <= eol_all) & lv_all[:, S - 1] & lv_all[:, c - 1]
                y_true_h = np.where(valid_h, y_all[:, c - 1] - y_all[:, S - 1], np.nan)
            else:
                valid_h = np.zeros(n_tr, dtype=bool)
                y_true_h = np.full(n_tr, np.nan, dtype=np.float64)
            targets.append((f"h={h}", valid_h, y_true_h))

        valid_all = np.zeros(n_tr, dtype=bool)
        y_true_all = np.full(n_tr, np.nan, dtype=np.float64)
        fut_c_by_i: List[Optional[np.ndarray]] = [None] * n_tr
        for i in range(n_tr):
            eol_i = int(eol_all[i])
            vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
            fut_c = vc[vc > S]
            if len(fut_c) > 0 and bool(lv_all[i, S - 1]):
                valid_all[i] = True
                y_true_all[i] = float(np.mean(y_all[i, fut_c - 1] - y_all[i, S - 1]))
                fut_c_by_i[i] = fut_c
        targets.append(("ALL_FUTURE", valid_all, y_true_all))

        for h_lbl, valid_m, y_true in targets:
            for arm in arms:
                d_mean = 0.5 * (lodo_oof_delta[(arm, 42, S)] + lodo_oof_delta[(arm, 2024, S)])
                if h_lbl.startswith("h="):
                    h_val = int(h_lbl.split("=")[1])
                    y_pred = np.where(valid_m, d_mean[:, h_val - 1], np.nan)
                else:
                    y_pred = np.full(n_tr, np.nan, dtype=np.float64)
                    for i in range(n_tr):
                        if valid_m[i]:
                            fut_c = fut_c_by_i[i]
                            y_pred[i] = float(np.mean(d_mean[i, fut_c - S - 1]))

                for sub_lbl, excl in subsets:
                    sub_mask = valid_m & (~np.isin(ds_arr, list(excl)))
                    n_val = int(np.sum(sub_mask))
                    if n_val == 0:
                        continue
                    n_clust = int(len(set(clusters_tr[sub_mask].tolist())))
                    val_ds = sorted(set(ds_arr[sub_mask].tolist()))

                    yp_s, yt_s = y_pred[sub_mask], y_true[sub_mask]
                    tot_mse = float(np.mean((yp_s - yt_s) ** 2))
                    btw_sq, wth_sq = 0.0, 0.0
                    rhos: List[float] = []
                    rho_wts: List[int] = []
                    for d in val_ds:
                        m_d = sub_mask & (ds_arr == d)
                        n_d = int(np.sum(m_d))
                        pd_a, td_a = y_pred[m_d], y_true[m_d]
                        b_d = float(np.mean(pd_a) - np.mean(td_a))
                        w_d = (pd_a - np.mean(pd_a)) - (td_a - np.mean(td_a))
                        btw_sq += n_d * (b_d * b_d)
                        wth_sq += float(np.sum(w_d * w_d))
                        if n_d >= 5 and np.std(pd_a) > 1e-12 and np.std(td_a) > 1e-12:
                            rho_d = float(spearmanr(pd_a, td_a).statistic)
                            if math.isfinite(rho_d):
                                rhos.append(rho_d)
                                rho_wts.append(n_d)

                    btw_mse = btw_sq / float(n_val)
                    wth_mse = wth_sq / float(n_val)
                    assert abs((btw_mse + wth_mse) - tot_mse) < 1e-10
                    rho_macro = float(np.mean(rhos)) if rhos else float("nan")
                    rho_wt = float(np.average(rhos, weights=rho_wts)) if rhos else float("nan")

                    rows.append({
                        "subset": sub_lbl,
                        "S": S,
                        "horizon": h_lbl,
                        "arm": arm,
                        "n_valid_cells": n_val,
                        "n_valid_clusters": n_clust,
                        "n_valid_datasets": len(val_ds),
                        "total_chg_mse": round(tot_mse, 7),
                        "between_bias_mse": round(btw_mse, 7),
                        "within_demeaned_mse": round(wth_mse, 7),
                        "between_share_pct": round(100.0 * btw_mse / max(tot_mse, 1e-12), 2),
                        "within_spearman_macro": round(rho_macro, 4) if math.isfinite(rho_macro) else float("nan"),
                        "within_spearman_cell_wt": round(rho_wt, 4) if math.isfinite(rho_wt) else float("nan"),
                    })
    return rows
