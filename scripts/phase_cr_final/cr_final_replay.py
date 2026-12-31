"""Single-pass GPU frozen Layer-0 replay for native pointwise projections Tk, T4-Recent, T-Rand4, and true H_ref*mu."""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np


def replay_layer0_hc_batch_torch(
    x_h: Any,          # [N, L, H=8, P=16]
    B: Any,            # [N, L, D=16]
    C: Any,            # [N, L, D=16]
    d: Any,            # [N, L, H=8] (softplus(dt_raw + dt_bias))
    A: Any,            # [H=8] (-exp(A_log))
    weights: Any,      # [N, 5, L] float64
    P_all: Any,        # [4, 5, 8, 16, 16] float64 (T1,2,4,8,16, Rand4_0,1,2)
) -> Dict[str, Any]:
    """Exact FP64 ring-buffer scan accumulating outer products H_t * C_t^T & (H_t - Old_4) * C_t^T,
    then contracting with all 8 projectors per (S, phase) on GPU.

    Returns CPU-ready compact float32/float64 tensors:
      - T_cyc:     [N, 4, 5, 8, 128]   (proj_idx: 0..4=T1,2,4,8,16; 5..7=T-Rand4_0,1,2)
      - T4rec_cyc: [N, 4, 5, 128]      (Recent lag 0..3 projected by P_4)
      - H_bar:     [N, 5, 8, 16, 16]   (exact <H_t>_p for H_ref_mu & dH_full cross-check)
    """
    import torch

    x_d = x_h.double()
    B_d = B.double()
    C_d = C.double()
    d_d = d.double()
    A_d = A.double()
    w_d = weights.double()
    N, L, H, P = x_d.shape
    D = B_d.shape[-1]
    P_ph = w_d.shape[1]
    dev = x_d.device

    k_max = 4
    log_alpha = d_d * A_d.view(1, 1, H)
    log_cs = torch.zeros((N, L + 1, H), dtype=torch.float64, device=dev)
    log_cs[:, 1:, :] = torch.cumsum(log_alpha, dim=1)

    H_state = torch.zeros((N, H, P, D), dtype=torch.float64, device=dev)
    ring = torch.zeros((k_max, N, H, P, D), dtype=torch.float64, device=dev)

    # Outer product accumulators: [N, P_ph, H, P, D, E] where d indexes H state dim, e indexes C dim
    HC_bar = torch.zeros((N, P_ph, H, P, D, D), dtype=torch.float64, device=dev)
    HC_rec_bar = torch.zeros((N, P_ph, H, P, D, D), dtype=torch.float64, device=dev)
    H_bar = torch.zeros((N, P_ph, H, P, D), dtype=torch.float64, device=dev)

    for t in range(L):
        old4 = None
        if t >= 4:
            ld = log_cs[:, t + 1, :] - log_cs[:, t - 3, :]  # sum_{i=t-3}^t log_alpha[i] <= 0
            old4 = torch.exp(ld).view(N, H, 1, 1) * ring[(t - 4) % k_max]

        alpha_t = torch.exp(log_alpha[:, t, :]).view(N, H, 1, 1)
        dx_t = d_d[:, t, :].unsqueeze(-1) * x_d[:, t, :, :]
        B_t = B_d[:, t, :]
        C_t = C_d[:, t, :]
        H_state = alpha_t * H_state + dx_t.unsqueeze(-1) * B_t.view(N, 1, 1, D)
        ring[t % k_max].copy_(H_state)

        wt = w_d[:, :, t]
        if bool((wt != 0.0).any().item()):
            H_rec = H_state if old4 is None else (H_state - old4)
            # Expand wt [N, P_ph, 1, 1, 1]
            H_bar += wt.view(N, P_ph, 1, 1, 1) * H_state.unsqueeze(1)
            # HC_t [N, H, P, D, D] = H_state[..., :, None] * C_t[:, None, None, None, :]
            HC_t = H_state.unsqueeze(-1) * C_t.view(N, 1, 1, 1, D)
            HC_rec_t = H_rec.unsqueeze(-1) * C_t.view(N, 1, 1, 1, D)
            w6 = wt.view(N, P_ph, 1, 1, 1, 1)
            HC_bar += w6 * HC_t.unsqueeze(1)
            HC_rec_bar += w6 * HC_rec_t.unsqueeze(1)

    # Contract HC_bar [N, 5, 128, 256] with P_all [4, 5, 8, 256] -> T_cyc [N, 4, 5, 8, 128]
    # Note: sum_{d,e} HC_bar[n, p, h, o, d, e] * P[s, p, j, d, e]
    P_flat = P_all.reshape(4, P_ph, 8, D * D)
    T_cyc = torch.zeros((N, 4, P_ph, 8, H * P), dtype=torch.float64, device=dev)
    T4rec_cyc = torch.zeros((N, 4, P_ph, H * P), dtype=torch.float64, device=dev)
    for p_i in range(P_ph):
        hc_p = HC_bar[:, p_i].reshape(N, H * P, D * D)
        hcr_p = HC_rec_bar[:, p_i].reshape(N, H * P, D * D)
        for si in range(4):
            # [N, 128, 256] @ [256, 8] -> [N, 128, 8] -> transpose -> [N, 8, 128]
            T_cyc[:, si, p_i] = torch.matmul(hc_p, P_flat[si, p_i].transpose(0, 1)).transpose(1, 2)
            # j == 2 is P_4
            T4rec_cyc[:, si, p_i] = torch.matmul(hcr_p, P_flat[si, p_i, 2])

    return {
        "T_cyc": T_cyc,
        "T4rec_cyc": T4rec_cyc,
        "H_bar": H_bar,
    }


def explicit_pointwise_proj_ref_np(
    X: np.ndarray,        # [L, H, P]
    B: np.ndarray,        # [L, D]
    C: np.ndarray,        # [L, D]
    d: np.ndarray,        # [L, H]
    A: np.ndarray,        # [H]
    w_phase: np.ndarray,  # [L]
    proj: np.ndarray,     # [D, D]
    valid_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent step-by-step NumPy verifier for D-phase average of H_t(P C_t) and (H_t - Old_4)(P C_t)."""
    from scripts.phase_cr_probe.cr_scan import numpy_scan_three_ways

    res = numpy_scan_three_ways(X, B, C, d, A, valid_len, k_list=(4,))
    Cp = C @ proj.T  # [L, D]
    y_full = np.einsum("l,lhpd,ld->hp", w_phase, res["H_ring"], Cp)
    y_rec = np.einsum("l,lhpd,ld->hp", w_phase, res["H_ring"] - res["Old_ring"][4], Cp)
    return y_full.reshape(-1), y_rec.reshape(-1)


def reduce_replay_to_re(
    T_cyc_buf: np.ndarray,      # [n_needed, 4, 5, 8, 128]
    T4rec_buf: np.ndarray,      # [n_needed, 4, 5, 128]
    H_bar_buf: np.ndarray,      # [n_needed, 5, 8, 16, 16]
    cyc_pos_map: np.ndarray,    # [578, 100]
    R_idx: np.ndarray,          # [578, 4, 5, 3]
    E_idx: np.ndarray,          # [578, 4, 5, 3]
    avail_re: np.ndarray,       # [578, 4, 5] bool
    mu_all: np.ndarray,         # [4, 5, 16] float64 (fold-isolated fit q_global)
) -> Dict[str, np.ndarray]:
    """Reduce unique-cycle replay buffers into per-(cell, S, phase) D(Z) = mean_E - mean_R and H_ref_mu."""
    T_diff = np.zeros((578, 4, 5, 8, 128), dtype=np.float32)
    T4rec_diff = np.zeros((578, 4, 5, 128), dtype=np.float32)
    dH_chk = np.zeros((578, 4, 5, 8, 16, 16), dtype=np.float32)
    H_ref_mu = np.zeros((578, 4, 512), dtype=np.float32)

    for i in range(578):
        for si in range(4):
            h_ref_parts = []
            for p_i in range(5):
                if not avail_re[i, si, p_i]:
                    if p_i < 4:
                        h_ref_parts.append(np.zeros(128, dtype=np.float64))
                    continue
                ri = cyc_pos_map[i, R_idx[i, si, p_i]]
                ei = cyc_pos_map[i, E_idx[i, si, p_i]]
                tr = T_cyc_buf[ri, si, p_i].astype(np.float64).mean(axis=0)
                te = T_cyc_buf[ei, si, p_i].astype(np.float64).mean(axis=0)
                T_diff[i, si, p_i] = (te - tr).astype(np.float32)
                rr = T4rec_buf[ri, si, p_i].astype(np.float64).mean(axis=0)
                re = T4rec_buf[ei, si, p_i].astype(np.float64).mean(axis=0)
                T4rec_diff[i, si, p_i] = (re - rr).astype(np.float32)
                hr = H_bar_buf[ri, p_i].astype(np.float64).mean(axis=0)
                he = H_bar_buf[ei, p_i].astype(np.float64).mean(axis=0)
                dH_chk[i, si, p_i] = (he - hr).astype(np.float32)
                if p_i < 4:
                    h_ref_parts.append(np.einsum("hod,d->ho", hr, mu_all[si, p_i]).reshape(128))
            H_ref_mu[i, si] = np.concatenate(h_ref_parts, axis=0).astype(np.float32)

    return {
        "T_diff": T_diff,
        "T4rec_diff": T4rec_diff,
        "dH_chk": dH_chk,
        "H_ref_mu": H_ref_mu,
    }
