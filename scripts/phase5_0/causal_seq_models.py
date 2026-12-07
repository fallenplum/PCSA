"""Phase 5-0 Stage 1 Core Module:
1. Strictly causal 98-step state sequence extraction v_t = [t-2, t] for t in 3..100 (24d Voltage/relative-SOC ICA).
2. Train-fold-only sequence standardization & prefix truncation t <= S.
3. Parameter-matched C2SeqPoolNet (d_seq=16, H_phi=34, 11,052 params vs proposed C3 DenseMamba2 11,024 params).
4. Timed trainers for C0 (R2), C1 (R3), C2, plus fixed-horizon (h=100, 500, 1000) decomposition.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from scripts.phase3x.x3m_meta_attribution import MLP_LR, MLP_STEPS, MLP_WEIGHT_DECAY
from scripts.phase4_0.causal_multiprefix_features import PREFIX_GRID
from scripts.phase4_2.initial_vs_latest import EXCL_STANFORD2_RWTH
from scripts.phase4_3.state_prior_closure import extract_window_volt_ica_24d
from src.models.battery_mamba_prefix_future.model import DenseMamba2, isolated_cpu_seed

STAGE1_ARMS: Tuple[str, ...] = ("C0", "C1", "C2")
STAGE1_ARM_DESC: Dict[str, str] = {
    "C0": "R2 Latest (S-2..S)",
    "C1": "R3 Initial+Latest (1..3 & S-2..S)",
    "C2": "C1 + Full Seq Mean-Pool (v_3..v_S)",
}
STAGE1_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("C2 vs C0", "C0", "C2"),
    ("C2 vs C1", "C1", "C2"),
    ("C1 vs C0", "C0", "C1"),
)

D_SEQ = 16
H_PHI = 34


# ---------------------------------------------------------------------------
# 1. Strictly Causal 98-Step State Sequence Extraction (t = 3..100)
# ---------------------------------------------------------------------------

def extract_causal_state_sequence_v3_100(
    split_data: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract causal 24d state sequence v_t = [t-2, t] for t=3..100 (98 steps).

    Zero access to cycles > 100 or labels (soh_target, soh_label_valid, eol_cycle_number).
    Step index k = t - 3 corresponds to cutoff t; hence cutoff S uses slice :S-2 (t <= S).
    """
    n = int(split_data["R"].shape[0])
    V_seq = np.full((n, 98, 24), np.nan, dtype=np.float64)
    for t in range(3, 101):
        V_seq[:, t - 3, :] = extract_window_volt_ica_24d(split_data, t - 3, t)
    V_valid = np.any(np.isfinite(V_seq), axis=2)
    return V_seq, V_valid


def fit_transform_seq_v3_100(
    V_seq_tr: np.ndarray,
    V_valid_tr: np.ndarray,
    V_seq_ev: np.ndarray,
    V_valid_ev: np.ndarray,
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit imputation medians & z-normalization strictly on tr_idx over t in 3..100; scale by 1/sqrt(24)."""
    n_tr = V_seq_tr.shape[0]
    n_ev = V_seq_ev.shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    at = np.array(V_seq_tr[tr_sel], dtype=np.float64, copy=True)  # [N_tr, 98, 24]
    mt = np.array(V_valid_tr[tr_sel], dtype=bool, copy=True)
    ae = np.array(V_seq_ev[ev_sel], dtype=np.float64, copy=True)
    me = np.array(V_valid_ev[ev_sel], dtype=bool, copy=True)

    flat_tr = at.reshape(-1, 24)
    med = np.zeros(24, dtype=np.float64)
    for j in range(24):
        fin = np.isfinite(flat_tr[:, j])
        med[j] = float(np.median(flat_tr[fin, j])) if np.any(fin) else 0.0
        at[:, :, j] = np.where(np.isfinite(at[:, :, j]), at[:, :, j], med[j])
        ae[:, :, j] = np.where(np.isfinite(ae[:, :, j]), ae[:, :, j], med[j])

    flat_imp = at.reshape(-1, 24)
    mu = np.mean(flat_imp, axis=0)
    sd = np.std(flat_imp, axis=0)
    fac = 1.0 / math.sqrt(24.0)

    X_tr = np.zeros_like(at)
    X_ev = np.zeros_like(ae)
    for j in range(24):
        if sd[j] > 1e-8:
            X_tr[:, :, j] = ((at[:, :, j] - mu[j]) / sd[j]) * fac
            X_ev[:, :, j] = ((ae[:, :, j] - mu[j]) / sd[j]) * fac

    X_tr = np.where(mt[:, :, None], X_tr, 0.0)
    X_ev = np.where(me[:, :, None], X_ev, 0.0)
    return X_tr, mt, X_ev, me


# ---------------------------------------------------------------------------
# 2. C2SeqPoolNet & Future C3 Parameter Spec Verification
# ---------------------------------------------------------------------------

class C2SeqPoolNet(nn.Module):
    """C1 (78d) + shared per-timestep MLP + causal masked mean pool (16d) -> 94d -> 64 -> 36 knots."""

    def __init__(self, d_c1: int = 78, d_step: int = 24, d_seq: int = D_SEQ, h_phi: int = H_PHI, hidden_dim: int = 64, k_knots: int = 36) -> None:
        super().__init__()
        self.d_seq = int(d_seq)
        self.phi = nn.Sequential(
            nn.Linear(d_step, h_phi),
            nn.GELU(),
            nn.Linear(h_phi, h_phi),
            nn.GELU(),
            nn.Linear(h_phi, d_seq),
        )
        self.seq_norm = nn.LayerNorm(d_seq)
        self.head = nn.Sequential(
            nn.Linear(d_c1 + d_seq, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, k_knots),
        )
        with torch.no_grad():
            nn.init.normal_(self.head[-1].weight, std=1e-3)
            self.head[-1].bias.zero_()

    def encode_seq_steps(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.phi(x_seq)

    def pool_prefix(self, z_prefix: torch.Tensor, mask_prefix: torch.Tensor) -> torch.Tensor:
        m = mask_prefix.to(z_prefix.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        pooled = (z_prefix * m).sum(dim=1) / denom
        return self.seq_norm(pooled) / math.sqrt(float(self.d_seq))

    def forward_at_S(self, x_c1: torch.Tensor, x_seq_prefix: torch.Tensor, mask_prefix: torch.Tensor) -> torch.Tensor:
        z_p = self.encode_seq_steps(x_seq_prefix)
        h_s = self.pool_prefix(z_p, mask_prefix)
        return self.head(torch.cat([x_c1, h_s], dim=1))


def count_future_c3_mamba_params() -> Dict[str, int]:
    """Exact architectural parameter count of Stage-2 native C3 DenseMamba2 (NOT trained in Stage 1)."""
    c3_enc = nn.Sequential(
        nn.Linear(24, D_SEQ),
        nn.LayerNorm(D_SEQ),
        DenseMamba2(d_model=D_SEQ, d_state=8, d_conv=4, expand=2, headdim=8),
        nn.LayerNorm(D_SEQ),
    )
    c3_head = nn.Sequential(nn.Linear(78 + D_SEQ, 64), nn.GELU(), nn.Linear(64, 36))
    p_enc = sum(p.numel() for p in c3_enc.parameters())
    p_head = sum(p.numel() for p in c3_head.parameters())

    c2_tmp = C2SeqPoolNet()
    p_c2_enc = sum(p.numel() for p in c2_tmp.phi.parameters()) + sum(p.numel() for p in c2_tmp.seq_norm.parameters())
    p_c2_head = sum(p.numel() for p in c2_tmp.head.parameters())
    return {
        "c0_r2_params": 78 * 64 + 64 + 64 * 36 + 36,
        "c1_r3_params": 78 * 64 + 64 + 64 * 36 + 36,
        "c2_seq_enc_params": p_c2_enc,
        "c2_head_params": p_c2_head,
        "c2_total_params": p_c2_enc + p_c2_head,
        "c3_mamba_enc_params": p_enc,
        "c3_head_params": p_head,
        "c3_total_params": p_enc + p_head,
    }


# ---------------------------------------------------------------------------
# 3. Timed Trainers for C0, C1 & C2 (Identical Seed/Loss/Schedule)
# ---------------------------------------------------------------------------

def fit_predict_shallow_mlp_bmm_timed(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev_by_S: Dict[int, np.ndarray],
    *,
    hidden_dim: int = 64,
    weight_decay: float = MLP_WEIGHT_DECAY,
    lr: float = MLP_LR,
    steps: int = MLP_STEPS,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Bit-identical to fit_predict_shallow_mlp_bmm with wall-clock timing & param logging."""
    D = X_tr.shape[1]
    K = gram_tr["r"].shape[1]
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    with isolated_cpu_seed(seed):
        net = nn.Sequential(nn.Linear(D, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, K))
        with torch.no_grad():
            nn.init.normal_(net[-1].weight, std=1e-3)
            net[-1].bias.zero_()

    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t0 = time.perf_counter()
    net.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        kn = net(X_tr_t)
        quad = (kn.unsqueeze(1) @ G_t @ kn.unsqueeze(2)).sum() * scale
        lin = -2.0 * (kn * r_t).sum() * scale
        loss = quad + lin + c_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    net.eval()
    X_ev_st = np.concatenate([X_ev_by_S[S] for S in PREFIX_GRID], axis=0)
    n_ev = X_ev_by_S[PREFIX_GRID[0]].shape[0]
    X_ev_t = torch.from_numpy(X_ev_st.astype(np.float32))
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        k_st = net(X_ev_t).numpy().astype(np.float64)
    infer_s = time.perf_counter() - t_inf0

    preds = {S: k_st[idx_s * n_ev : (idx_s + 1) * n_ev] for idx_s, S in enumerate(PREFIX_GRID)}
    meta = {
        "n_params": int(n_params),
        "train_time_s": float(train_s),
        "infer_time_ms_per_cell_prefix": 1000.0 * float(infer_s) / max(len(X_ev_st), 1),
        "h_seq_energy": 0.0,
    }
    return preds, meta


def fit_predict_c2_bmm(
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
    """Train C2SeqPoolNet with exact shared Gram loss & causal S-truncated evaluation."""
    K = gram_tr["r"].shape[1]
    X_c1_tr_t = torch.from_numpy(X_c1_tr.astype(np.float32))
    X_seq_tr_t = torch.from_numpy(X_seq_tr.astype(np.float32))
    mask_tr_t = torch.from_numpy(mask_tr)
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    with isolated_cpu_seed(seed):
        net = C2SeqPoolNet(d_c1=X_c1_tr.shape[1], d_step=24, d_seq=D_SEQ, h_phi=H_PHI, hidden_dim=hidden_dim, k_knots=K)

    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    t0 = time.perf_counter()
    net.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        # Compute phi ONCE over t=3..100, then strictly causal-pool per prefix S in {10,25,50,100}
        Z_all = net.encode_seq_steps(X_seq_tr_t)  # [N_tr, 98, 16]
        h_parts = [net.pool_prefix(Z_all[:, : S - 2, :], mask_tr_t[:, : S - 2]) for S in PREFIX_GRID]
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
    X_seq_ev_t = torch.from_numpy(X_seq_ev.astype(np.float32))
    mask_ev_t = torch.from_numpy(mask_ev)
    n_ev = X_seq_ev.shape[0]
    preds: Dict[int, np.ndarray] = {}
    h_ev_e: List[float] = []

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for S in PREFIX_GRID:
            L_S = S - 2
            x_c1_t = torch.from_numpy(X_c1_ev_by_S[S].astype(np.float32))
            # Strictly truncate eval sequence input to cycles <= S (L_S steps)!
            z_p = net.encode_seq_steps(X_seq_ev_t[:, :L_S, :])
            h_s = net.pool_prefix(z_p, mask_ev_t[:, :L_S])
            h_ev_e.append(float((h_s * h_s).sum(dim=1).mean().item()))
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
# 4. Fixed-Horizon (h=100, 500, 1000) & ALL_FUTURE Decomposition
# ---------------------------------------------------------------------------

def run_phase5_0_horizon_decomposition(
    tr_sp: Dict[str, Any],
    clusters_tr: np.ndarray,
    lodo_oof_delta: Dict[Tuple[str, int, int], np.ndarray],
    unique_tr_ds: List[str],
) -> List[Dict[str, Any]]:
    """Compute fixed-horizon (h=100, 500, 1000) & ALL_FUTURE between/within-domain metrics for C0, C1, C2."""
    rows: List[Dict[str, Any]] = []
    y_all = tr_sp["soh_target"].numpy().astype(np.float64)
    lv_all = tr_sp["soh_label_valid"].numpy()
    eol_all = tr_sp["eol_cycle_number"].numpy()
    ds_arr = np.asarray(tr_sp["dataset"])
    n_tr = len(ds_arr)
    excl_set = set(EXCL_STANFORD2_RWTH)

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
            for arm in STAGE1_ARMS:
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

                for sub_lbl, excl in (("ALL_VALID_DS", ()), ("EXCL_STANFORD2_RWTH", excl_set)):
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
