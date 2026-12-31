"""Pure-math Layer-0 native Mamba2 scan restoration, rolling-window memory split, and phase summaries.

Equations strictly mirror native A0 (use_phys_time=False, ngroups=1, d_conv=4):
    A = -exp(A_log)                          [H]
    d_t = softplus(dt_raw_t + dt_bias)       [N, L, H]
    alpha_t = exp(A * d_t)                   [N, L, H]
    W_t = d_t * X_t B_t^T                    [N, L, H, P, D]
    H_t = alpha_t H_{t-1} + W_t              [N, L, H, P, D]
    Y_t = H_t C_t                            [N, L, H, P]

Rolling-window exact decomposition (NO division by tiny cumulative products; FP64 ring buffer + log-decay sums):
    Old_K(t) = 0                                         if t < K
             = exp(sum_{i=t-K+1}^t A * d_i) * H_{t-K}   otherwise
    Recent = H - Old_4     (write lag 0..3)
    Mid    = Old_4 - Old_7 (write lag 4..6)
    Older  = Old_7         (write lag >= 7)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PHASE_NAMES: Tuple[str, ...] = ("R1", "R2", "R3", "R4", "R2_chg")
MAIN_PHASE_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
R2C_PHASE_INDICES: Tuple[int, ...] = (0, 4, 2, 3)
N_PHASES = len(PHASE_NAMES)
K_DECOMP_LIST: Tuple[int, ...] = (4, 7, 16, 32)


def compute_phase_weights_np(
    step_id: np.ndarray,  # [N, L] uint8/int (0=chg, 1=rest, 2=dis, 3=pad)
    z_raw: np.ndarray,    # [N, L] float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Compute exact 5-phase readout weights [R1, R2, R3, R4, R2_chg] matching V5b IntraMambaNet._readout_4_regions."""
    N, L = step_id.shape
    weights = np.zeros((N, N_PHASES, L), dtype=np.float64)
    pvalid = np.zeros((N, N_PHASES), dtype=bool)
    r4_fallback = np.zeros(N, dtype=bool)
    r2_landing = np.zeros(N, dtype=np.int8)   # 0=missing, 1=step0_chg, 2=rest_before_dis, 3=rest_after_dis, 4=rest_no_dis
    order_cat = np.zeros(N, dtype=np.int8)    # 0=empty, 1=chg_first, 2=dis_first, 3=interleaved, 4=chg_only, 5=dis_only, 6=rest_only
    has_internal_hole = np.zeros(N, dtype=bool)

    m_valid = step_id < 3
    m_chg = step_id == 0
    m_rst = step_id == 1
    m_cr = m_chg | m_rst
    m_dis = step_id == 2
    m_tail = m_dis & (z_raw <= 0.20 + 1e-6)

    for i in range(N):
        v_idx = np.flatnonzero(m_valid[i])
        if v_idx.size == 0:
            continue
        if v_idx[-1] != v_idx.size - 1:
            has_internal_hole[i] = True

        c_idx = np.flatnonzero(m_chg[i])
        d_idx = np.flatnonzero(m_dis[i])
        if c_idx.size > 0 and d_idx.size > 0:
            if c_idx[-1] < d_idx[0]:
                order_cat[i] = 1  # chg_first
            elif d_idx[-1] < c_idx[0]:
                order_cat[i] = 2  # dis_first
            else:
                order_cat[i] = 3  # interleaved
        elif c_idx.size > 0:
            order_cat[i] = 4      # chg_only
        elif d_idx.size > 0:
            order_cat[i] = 5      # dis_only
        else:
            order_cat[i] = 6      # rest_only

        # R1: charge mean (step == 0)
        if c_idx.size > 0:
            weights[i, 0, c_idx] = 1.0 / float(c_idx.size)
            pvalid[i, 0] = True

        # R2: last token with step in {0, 1}
        cr_idx = np.flatnonzero(m_cr[i])
        if cr_idx.size > 0:
            idx2 = int(cr_idx[-1])
            weights[i, 1, idx2] = 1.0
            pvalid[i, 1] = True
            if step_id[i, idx2] == 0:
                r2_landing[i] = 1
            elif d_idx.size == 0:
                r2_landing[i] = 4
            elif idx2 < int(d_idx[0]):
                r2_landing[i] = 2
            else:
                r2_landing[i] = 3

        # R3: discharge mean (step == 2)
        if d_idx.size > 0:
            weights[i, 2, d_idx] = 1.0 / float(d_idx.size)
            pvalid[i, 2] = True

            # R4: discharge tail z <= 0.20 + 1e-6, fallback to last step == 2
            t_idx = np.flatnonzero(m_tail[i])
            if t_idx.size > 0:
                weights[i, 3, t_idx] = 1.0 / float(t_idx.size)
            else:
                weights[i, 3, int(d_idx[-1])] = 1.0
                r4_fallback[i] = True
            pvalid[i, 3] = True

        # R2_chg (sensitivity): last true charge token (step == 0)
        if c_idx.size > 0:
            weights[i, 4, int(c_idx[-1])] = 1.0
            pvalid[i, 4] = True

    diag = {
        "r4_fallback": r4_fallback,
        "r2_landing": r2_landing,
        "order_cat": order_cat,
        "has_internal_hole": has_internal_hole,
    }
    return weights, pvalid, diag


def extract_layer0_pre_scan_tensors(
    model: Any,
    pt_in: Any,      # torch.Tensor [N, L, 14]
    step_id: Any,    # torch.Tensor [N, L]
) -> Dict[str, Any]:
    """Run V5bNet input proj + Layer 0 pre-scan ops (exact A0 parity) and return scan inputs & metadata."""
    import torch
    import torch.nn.functional as F
    from einops import rearrange

    valid_mask = step_id < 3
    m = valid_mask.to(pt_in.dtype).unsqueeze(-1)  # [N, L, 1]
    h0 = F.gelu(model.in_norm(model.in_proj(pt_in * m))) * m

    layer0 = model.cycle_backbone.layers[0]
    m2 = layer0.mamba2
    assert int(m2.headdim) == 16 and int(m2.d_state) == 16 and int(m2.ngroups) == 1 and int(m2.nheads) == 8, (
        f"Unexpected Mamba2 shape: nheads={m2.nheads}, headdim={m2.headdim}, d_state={m2.d_state}, ngroups={m2.ngroups}"
    )
    assert int(m2.d_conv) == 4, f"Unexpected d_conv={m2.d_conv}"
    assert not bool(getattr(layer0, "use_phys_time", False)), "Layer 0 must have use_phys_time=False for native A0"

    u = layer0.pre_norm(h0) * m
    zxbcdt = m2.in_proj(u) * m
    z, xBC, dt_raw = torch.split(
        zxbcdt,
        [m2.d_ssm, m2.d_ssm + 2 * m2.ngroups * m2.d_state, m2.nheads],
        dim=-1,
    )
    xBC_masked = xBC * m
    d_conv = int(m2.d_conv)
    xBC_t = F.pad(xBC_masked.transpose(1, 2), (d_conv - 1, 0))
    xBC_conv = F.conv1d(xBC_t, m2.conv1d.weight, bias=m2.conv1d.bias, padding=0, groups=xBC_masked.shape[-1])
    xBC_act = m2.act(xBC_conv.transpose(1, 2)) * m

    x_ssm, B_ssm, C_ssm = torch.split(
        xBC_act,
        [m2.d_ssm, m2.ngroups * m2.d_state, m2.ngroups * m2.d_state],
        dim=-1,
    )
    x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=m2.headdim)
    B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=m2.ngroups)
    C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=m2.ngroups)
    dt_in = dt_raw * m
    A_fp64 = -torch.exp(m2.A_log.double())  # [H], strictly negative
    d_fp64 = F.softplus(dt_in.double() + m2.dt_bias.double().view(1, 1, -1))  # [N, L, H]

    return {
        "h0": h0,
        "valid_mask": valid_mask,
        "x_h": x_h,
        "B_g": B_g,
        "C_g": C_g,
        "dt_in": dt_in,
        "dt_bias": m2.dt_bias,
        "A_log": m2.A_log,
        "A_fp64": A_fp64,
        "d_fp64": d_fp64,
        "chunk_size": int(m2.chunk_size),
    }


def layer0_scan_summarize_torch(
    x_h: Any,              # [N, L, H, P] torch tensor
    B: Any,                # [N, L, D] torch tensor (squeezed ngroups=1)
    C: Any,                # [N, L, D] torch tensor (squeezed ngroups=1)
    d: Any,                # [N, L, H] torch tensor (softplus(dt_raw + dt_bias))
    A: Any,                # [H] torch tensor (-exp(A_log))
    weights: Any,          # [N, P_ph, L] float64 torch tensor
    k_list: Sequence[int] = K_DECOMP_LIST,
    *,
    return_seq_y: bool = False,
) -> Dict[str, Any]:
    """Exact FP64 rolling-window ring-buffer scan & per-phase accumulator (GPU or CPU).

    Never divides by tiny cumulative products: uses exact log-decay sum sum_{i=t-K+1}^t (A * d_i) <= 0.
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

    k_tuple = tuple(int(k) for k in k_list)
    k_max = max(k_tuple)
    # Precompute log_alpha[n, t, h] = A[h] * d[n, t, h] <= 0
    log_alpha = d_d * A_d.view(1, 1, H)
    # Exact prefix sum of log_alpha so sum_{i=t-K+1}^t log_alpha[i] = cs[t] - cs[t-K] (with cs[-1] = 0)
    log_cs = torch.zeros((N, L + 1, H), dtype=torch.float64, device=dev)
    log_cs[:, 1:, :] = torch.cumsum(log_alpha, dim=1)

    H_state = torch.zeros((N, H, P, D), dtype=torch.float64, device=dev)
    # Ring buffer stores H_t (for t >= 0); index slot = t % k_max holds H_t before overwrite at t + k_max
    ring = torch.zeros((k_max, N, H, P, D), dtype=torch.float64, device=dev)

    C_bar = torch.zeros((N, P_ph, D), dtype=torch.float64, device=dev)
    H_bar = torch.zeros((N, P_ph, H, P, D), dtype=torch.float64, device=dev)
    Y_native_bar = torch.zeros((N, P_ph, H, P), dtype=torch.float64, device=dev)
    Y_old7_native_bar = torch.zeros((N, P_ph, H, P), dtype=torch.float64, device=dev)
    H_old_bar = {k: torch.zeros((N, P_ph, H, P, D), dtype=torch.float64, device=dev) for k in k_tuple}
    H_sq_bar = torch.zeros((N, P_ph), dtype=torch.float64, device=dev)
    Old7_sq_bar = torch.zeros((N, P_ph), dtype=torch.float64, device=dev)
    Y_seq = torch.zeros((N, L, H, P), dtype=torch.float64, device=dev) if return_seq_y else None

    for t in range(L):
        # Compute Old_K(t) BEFORE overwriting ring slots with H_t (slots hold H_{t-k_max} .. H_{t-1})
        old_t: Dict[int, Any] = {}
        for k in k_tuple:
            if t >= k:
                # sum_{i=t-k+1}^t log_alpha[i] = log_cs[t+1] - log_cs[t-k+1]
                ld = log_cs[:, t + 1, :] - log_cs[:, t - k + 1, :]  # <= 0
                decay_k = torch.exp(ld).view(N, H, 1, 1)
                old_t[k] = decay_k * ring[(t - k) % k_max]

        alpha_t = torch.exp(log_alpha[:, t, :]).view(N, H, 1, 1)
        dx_t = d_d[:, t, :].unsqueeze(-1) * x_d[:, t, :, :]      # [N, H, P]
        B_t = B_d[:, t, :]                                      # [N, D]
        C_t = C_d[:, t, :]                                      # [N, D]
        H_state = alpha_t * H_state + dx_t.unsqueeze(-1) * B_t.view(N, 1, 1, D)

        # Store H_t into ring buffer AFTER computing Old_K(t) (note: for k == k_max, (t-k)%k == t%k!)
        ring[t % k_max].copy_(H_state)

        Y_t = torch.einsum("nhpd,nd->nhp", H_state, C_t)
        if Y_seq is not None:
            Y_seq[:, t, :, :] = Y_t

        wt = w_d[:, :, t]  # [N, P_ph]
        if bool((wt != 0.0).any().item()):
            C_bar += wt.unsqueeze(-1) * C_t.unsqueeze(1)
            H_bar += wt.view(N, P_ph, 1, 1, 1) * H_state.unsqueeze(1)
            Y_native_bar += wt.view(N, P_ph, 1, 1) * Y_t.unsqueeze(1)
            H_sq_bar += wt * H_state.square().sum(dim=(1, 2, 3)).unsqueeze(1)
            for k in k_tuple:
                if t >= k:
                    ok = old_t[k]
                    H_old_bar[k] += wt.view(N, P_ph, 1, 1, 1) * ok.unsqueeze(1)
                    if k == 7:
                        y_o7 = torch.einsum("nhpd,nd->nhp", ok, C_t)
                        Y_old7_native_bar += wt.view(N, P_ph, 1, 1) * y_o7.unsqueeze(1)
                        Old7_sq_bar += wt * ok.square().sum(dim=(1, 2, 3)).unsqueeze(1)

    out: Dict[str, Any] = {
        "C_bar": C_bar,
        "H_bar": H_bar,
        "Y_native_bar": Y_native_bar,
        "Y_old7_native_bar": Y_old7_native_bar,
        "H_old_bar": H_old_bar,
        "H_sq_bar": H_sq_bar,
        "Old7_sq_bar": Old7_sq_bar,
    }
    if Y_seq is not None:
        out["Y_seq"] = Y_seq
    return out


def compute_re_cycle_indices_np(
    cyc_valid: np.ndarray,    # [N, 100] bool
    phase_valid: np.ndarray,  # [N, 100, N_PHASES] bool
    prefixes: Sequence[int] = (10, 25, 50, 100),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return R_idx [N,4,P,3], E_idx [N,4,P,3], avail [N,4,P] strictly non-overlapping inside c <= S."""
    N, S_max, P_ph = phase_valid.shape
    n_p = len(prefixes)
    R_idx = np.full((N, n_p, P_ph, 3), -1, dtype=np.int16)
    E_idx = np.full((N, n_p, P_ph, 3), -1, dtype=np.int16)
    avail = np.zeros((N, n_p, P_ph), dtype=bool)
    for i in range(N):
        cv = cyc_valid[i]
        for si, S in enumerate(prefixes):
            for p in range(P_ph):
                vc = np.flatnonzero(cv[:S] & phase_valid[i, :S, p])
                if vc.size >= 6:
                    r = vc[:3]
                    e = vc[3:][-3:]
                    assert int(r[-1]) < int(e[0]) and int(e[-1]) < S
                    R_idx[i, si, p] = r
                    E_idx[i, si, p] = e
                    avail[i, si, p] = True
    return R_idx, E_idx, avail


def numpy_scan_three_ways(
    X: np.ndarray,           # [L, H, P] float64
    B: np.ndarray,           # [L, D] float64
    C: np.ndarray,           # [L, D] float64
    d: np.ndarray,           # [L, H] float64
    A: np.ndarray,           # [H] float64 (< 0)
    valid_len: int,
    k_list: Sequence[int] = (4, 7, 16, 32),
) -> Dict[str, Any]:
    """Independent pure-NumPy 3-way verifier: (1) loop recurrence, (2) explicit lower-tri sum, (3) ring buffer."""
    L, H, P = X.shape
    D = B.shape[1]
    lv = int(valid_len)
    mask = np.arange(L) < lv
    Xm = np.where(mask[:, None, None], X, 0.0)
    Bm = np.where(mask[:, None], B, 0.0)
    Cm = np.where(mask[:, None], C, 0.0)
    dm = np.where(mask[:, None], d, 0.0)

    log_a = dm * A[None, :]  # [L, H]
    alpha = np.exp(log_a)
    W = dm[:, :, None, None] * Xm[:, :, :, None] * Bm[:, None, None, :]  # [L, H, P, D]

    # 1) Direct loop recurrence
    H_loop = np.zeros((L, H, P, D), dtype=np.float64)
    prev = np.zeros((H, P, D), dtype=np.float64)
    for t in range(L):
        cur = alpha[t, :, None, None] * prev + W[t]
        H_loop[t] = cur
        prev = cur
    Y_loop = np.einsum("lhpd,ld->lhp", H_loop, Cm)

    # 2) Explicit lower-triangular weighted sum: H_t = sum_{s<=t} exp(sum_{i=s+1}^t log_a[i]) W_s
    log_cs = np.zeros((L + 1, H), dtype=np.float64)
    log_cs[1:] = np.cumsum(log_a, axis=0)
    H_tri = np.zeros((L, H, P, D), dtype=np.float64)
    Old_tri: Dict[int, np.ndarray] = {int(k): np.zeros((L, H, P, D), dtype=np.float64) for k in k_list}
    for t in range(L):
        for s in range(t + 1):
            w_ts = np.exp(log_cs[t + 1] - log_cs[s + 1])[:, None, None]
            contrib = w_ts * W[s]
            H_tri[t] += contrib
            lag = t - s
            for k in k_list:
                if lag >= int(k):
                    Old_tri[int(k)][t] += contrib
    Y_tri = np.einsum("lhpd,ld->lhp", H_tri, Cm)

    # 3) Ring buffer (exact same logic as layer0_scan_summarize_torch)
    k_max = max(int(k) for k in k_list)
    ring = np.zeros((k_max, H, P, D), dtype=np.float64)
    H_ring = np.zeros((L, H, P, D), dtype=np.float64)
    Old_ring: Dict[int, np.ndarray] = {int(k): np.zeros((L, H, P, D), dtype=np.float64) for k in k_list}
    st = np.zeros((H, P, D), dtype=np.float64)
    for t in range(L):
        for k in k_list:
            ki = int(k)
            if t >= ki:
                dec = np.exp(log_cs[t + 1] - log_cs[t - ki + 1])[:, None, None]
                Old_ring[ki][t] = dec * ring[(t - ki) % k_max]
        st = alpha[t, :, None, None] * st + W[t]
        ring[t % k_max] = st
        H_ring[t] = st
    Y_ring = np.einsum("lhpd,ld->lhp", H_ring, Cm)

    return {
        "H_loop": H_loop, "Y_loop": Y_loop,
        "H_tri": H_tri, "Y_tri": Y_tri, "Old_tri": Old_tri,
        "H_ring": H_ring, "Y_ring": Y_ring, "Old_ring": Old_ring,
    }
