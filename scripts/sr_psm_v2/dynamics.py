"""Module 3: Autonomous Degradation Dynamics with Semi-Analytic Substep Integration."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from . import common as c

FUTURE_MAX_CYCLE = 5000
PARAM_OUT_DIM = 5 + 2 * c.STATE_Z_DIM  # r_b(1), a(1), D_c(1), w(1), gamma(1), Lambda(16), beta(16) = 37


def build_integration_mesh(
    cutoff: int,
    query_records: np.ndarray,
    max_substep_cycles: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct sorted integration step sizes ds and node indices hitting all query_records.

    Starting at cycle = cutoff (s = 0), every gap larger than ``max_substep_cycles`` is
    uniformly subdivided so all integration substeps satisfy ``ds <= max_substep_cycles / 1000``.
    """
    if max_substep_cycles < 1:
        raise ValueError(f"max_substep_cycles must be >= 1, got {max_substep_cycles}")
    q_int = sorted(set(int(x) for x in query_records.tolist()))
    anchors = [int(cutoff)] + [x for x in q_int if x > int(cutoff)]
    if anchors[-1] < FUTURE_MAX_CYCLE:
        anchors.append(FUTURE_MAX_CYCLE)

    nodes: List[float] = [float(anchors[0])]
    for left, right in zip(anchors[:-1], anchors[1:]):
        span = float(right - left)
        n_sub = max(1, int(math.ceil(span / float(max_substep_cycles))))
        for step_i in range(1, n_sub + 1):
            nodes.append(float(left) + span * float(step_i) / float(n_sub))

    nodes_arr = np.asarray(nodes, dtype=np.float64)
    ds = np.diff(nodes_arr) / 1000.0

    q_node_idx = np.zeros((len(query_records),), dtype=np.int64)
    for i, q_cyc in enumerate(query_records.tolist()):
        if int(q_cyc) <= int(cutoff):
            q_node_idx[i] = 0
        else:
            matches = np.flatnonzero(np.isclose(nodes_arr, float(q_cyc), atol=1e-9, rtol=0.0))
            if matches.size == 0:
                raise RuntimeError(f"Query coordinate {q_cyc} missing from integration mesh for cutoff={cutoff}")
            q_node_idx[i] = int(matches[0])
    return ds.astype(np.float32), q_node_idx


@torch.jit.script
def _fast_ode_fwd_nb(
    D0: torch.Tensor,
    r0: torch.Tensor,
    r_b: torch.Tensor,
    a: torch.Tensor,
    D_c: torch.Tensor,
    w: torch.Tensor,
    bz_nb: torch.Tensor,
    exp_g_nb: torch.Tensor,
    phi_g_nb: torch.Tensor,
    ds: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contiguous [N_steps, B] forward ODE recurrence executed in compiled TorchScript."""
    B = D0.shape[0]
    n_steps = ds.shape[0]
    D = D0
    r = r0
    inv_w = 1.0 / w
    D_nodes = torch.empty((n_steps + 1, B), device=D0.device, dtype=D0.dtype)
    r_nodes = torch.empty((n_steps + 1, B), device=D0.device, dtype=D0.dtype)
    sig_nodes = torch.empty((n_steps + 1, B), device=D0.device, dtype=D0.dtype)
    R_nodes = torch.empty((n_steps + 1, B), device=D0.device, dtype=D0.dtype)
    D_nodes[0] = D
    r_nodes[0] = r
    for i in range(n_steps):
        sig_i = torch.sigmoid((D - D_c) * inv_w + bz_nb[i])
        R_n = r_b + a * sig_i
        sig_nodes[i] = sig_i
        R_nodes[i] = R_n
        dsi = ds[i]
        diff = r - R_n
        D = D + R_n * dsi + diff * phi_g_nb[i]
        r = R_n + diff * exp_g_nb[i]
        D_nodes[i + 1] = D
        r_nodes[i + 1] = r
    sig_last = torch.sigmoid((D - D_c) * inv_w + bz_nb[n_steps])
    sig_nodes[n_steps] = sig_last
    R_nodes[n_steps] = r_b + a * sig_last
    return D_nodes, r_nodes, sig_nodes, R_nodes


@torch.jit.script
def _fast_ode_bwd_nb(
    gD_q_bn: torch.Tensor,
    gr_q_bn: torch.Tensor,
    gR_q_bn: torch.Tensor,
    qidx: torch.Tensor,
    D_nodes: torch.Tensor,
    r_nodes: torch.Tensor,
    sig_nodes: torch.Tensor,
    R_nodes: torch.Tensor,
    a: torch.Tensor,
    D_c: torch.Tensor,
    w: torch.Tensor,
    exp_g_nb: torch.Tensor,
    phi_g_nb: torch.Tensor,
    ds: torch.Tensor,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact discrete reverse-mode adjoint of _fast_ode_fwd_nb (zero autograd tape overhead)."""
    n_steps = ds.shape[0]
    B = D_nodes.shape[1]
    gD_nodes = torch.zeros_like(D_nodes)
    gr_nodes = torch.zeros_like(r_nodes)
    gR_nodes = torch.zeros_like(R_nodes)
    gD_nodes.index_add_(0, qidx, gD_q_bn.transpose(0, 1))
    gr_nodes.index_add_(0, qidx, gr_q_bn.transpose(0, 1))
    gR_nodes.index_add_(0, qidx, gR_q_bn.transpose(0, 1))

    inv_w = 1.0 / w
    inv_w2 = inv_w * inv_w

    gbz_nb = torch.zeros((n_steps + 1, B), device=D_nodes.device, dtype=D_nodes.dtype)
    gexp_nb = torch.zeros((n_steps, B), device=D_nodes.device, dtype=D_nodes.dtype)
    gphi_nb = torch.zeros((n_steps, B), device=D_nodes.device, dtype=D_nodes.dtype)

    sig_last = sig_nodes[n_steps]
    gR_last = gR_nodes[n_steps]
    g_rb = gR_last.clone()
    g_a = gR_last * sig_last
    gu_last = gR_last * a * sig_last * (1.0 - sig_last)
    g_Dc = -gu_last * inv_w
    g_w = -gu_last * (D_nodes[n_steps] - D_c) * inv_w2
    gbz_nb[n_steps] = gu_last

    gD = gD_nodes[n_steps] + gu_last * inv_w
    gr = gr_nodes[n_steps].clone()

    for i in range(n_steps - 1, -1, -1):
        dsi = ds[i]
        phi_i = phi_g_nb[i]
        exp_i = exp_g_nb[i]
        diff = r_nodes[i] - R_nodes[i]
        gphi_nb[i] = gD * diff
        gexp_nb[i] = gr * diff

        gR_i = gR_nodes[i] + gD * (dsi - phi_i) + gr * (1.0 - exp_i)
        gr_prev = gr_nodes[i] + gD * phi_i + gr * exp_i

        sig_i = sig_nodes[i]
        g_rb = g_rb + gR_i
        g_a = g_a + gR_i * sig_i
        gu_i = gR_i * a * sig_i * (1.0 - sig_i)
        g_Dc = g_Dc - gu_i * inv_w
        g_w = g_w - gu_i * (D_nodes[i] - D_c) * inv_w2
        gbz_nb[i] = gu_i
        gD_prev = gD_nodes[i] + gD + gu_i * inv_w

        gD = gD_prev
        gr = gr_prev

    return gD, gr, g_rb, g_a, g_Dc, g_w, gbz_nb, gexp_nb, gphi_nb


class _AutonomousODEAdjointFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        D0: torch.Tensor,
        r0: torch.Tensor,
        r_b: torch.Tensor,
        a: torch.Tensor,
        D_c: torch.Tensor,
        w: torch.Tensor,
        bz_nb: torch.Tensor,
        exp_g_nb: torch.Tensor,
        phi_g_nb: torch.Tensor,
        ds_cpu: torch.Tensor,
        qidx_cpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_dev = D0.device
        # Run sequential scalar recurrence on CPU to avoid Windows WDDM CUDA kernel-launch overhead
        D0_c = D0.detach().cpu()
        r0_c = r0.detach().cpu()
        rb_c = r_b.detach().cpu()
        a_c = a.detach().cpu()
        Dc_c = D_c.detach().cpu()
        w_c = w.detach().cpu()
        bz_c = bz_nb.detach().cpu()
        eg_c = exp_g_nb.detach().cpu()
        pg_c = phi_g_nb.detach().cpu()
        ds_c = ds_cpu if not ds_cpu.is_cuda else ds_cpu.detach().cpu()
        qidx_c = qidx_cpu if not qidx_cpu.is_cuda else qidx_cpu.detach().cpu()

        D_nodes, r_nodes, sig_nodes, R_nodes = _fast_ode_fwd_nb(
            D0_c, r0_c, rb_c, a_c, Dc_c, w_c, bz_c, eg_c, pg_c, ds_c
        )
        ctx.orig_dev = orig_dev
        ctx.save_for_backward(D_nodes, r_nodes, sig_nodes, R_nodes, a_c, Dc_c, w_c, eg_c, pg_c, ds_c, qidx_c)
        D_q = D_nodes.index_select(0, qidx_c).transpose(0, 1).contiguous().to(device=orig_dev)
        r_q = r_nodes.index_select(0, qidx_c).transpose(0, 1).contiguous().to(device=orig_dev)
        R_q = R_nodes.index_select(0, qidx_c).transpose(0, 1).contiguous().to(device=orig_dev)
        return D_q, r_q, R_q

    @staticmethod
    def backward(ctx: Any, gD_q: torch.Tensor, gr_q: torch.Tensor, gR_q: torch.Tensor):
        orig_dev = ctx.orig_dev
        D_nodes, r_nodes, sig_nodes, R_nodes, a_c, Dc_c, w_c, eg_c, pg_c, ds_c, qidx_c = ctx.saved_tensors
        gD, gr, g_rb, g_a, g_Dc, g_w, gbz_nb, gexp_nb, gphi_nb = _fast_ode_bwd_nb(
            gD_q.detach().cpu().contiguous(),
            gr_q.detach().cpu().contiguous(),
            gR_q.detach().cpu().contiguous(),
            qidx_c,
            D_nodes,
            r_nodes,
            sig_nodes,
            R_nodes,
            a_c,
            Dc_c,
            w_c,
            eg_c,
            pg_c,
            ds_c,
        )
        return (
            gD.to(device=orig_dev),
            gr.to(device=orig_dev),
            g_rb.to(device=orig_dev),
            g_a.to(device=orig_dev),
            g_Dc.to(device=orig_dev),
            g_w.to(device=orig_dev),
            gbz_nb.to(device=orig_dev),
            gexp_nb.to(device=orig_dev),
            gphi_nb.to(device=orig_dev),
            None,
            None,
        )


def integrate_autonomous_ode_script(
    D0: torch.Tensor,
    r0: torch.Tensor,
    z0: torch.Tensor,
    r_b: torch.Tensor,
    a: torch.Tensor,
    D_c: torch.Tensor,
    w: torch.Tensor,
    gamma: torch.Tensor,
    Lambda: torch.Tensor,
    beta: torch.Tensor,
    ds: torch.Tensor,
    query_node_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Semi-analytic Euler-frozen-rate integration of autonomous degradation ODE.

    Precomputes exact analytic ``z(s)`` and ``exp(-gamma*ds), -expm1(-gamma*ds)/gamma`` on
    device, then executes the 2-state ``(D, r)`` recurrence with exact discrete adjoint.
    """
    s_nodes = torch.cat((torch.zeros(1, device=ds.device, dtype=ds.dtype), torch.cumsum(ds, dim=0)), dim=0)
    # Vectorized z(s) shape: [N+1, B, 16]
    z_nb = torch.exp(-s_nodes.view(-1, 1, 1) * Lambda.unsqueeze(0)) * z0.unsqueeze(0)
    bz_nb = (beta.unsqueeze(0) * torch.tanh(z_nb)).sum(dim=-1)  # [N+1, B]
    arg_g = -gamma.unsqueeze(0) * ds.unsqueeze(1)  # [N, B]
    exp_g_nb = torch.exp(arg_g)
    phi_g_nb = -torch.expm1(arg_g) / gamma.unsqueeze(0)
    return _AutonomousODEAdjointFn.apply(
        D0, r0, r_b, a, D_c, w, bz_nb, exp_g_nb, phi_g_nb, ds, query_node_idx
    )


class AutonomousDegradationDynamics(nn.Module):
    """Module 3: Unified autonomous degradation dynamics for V2-C1 (a=0) and V2-C2 (a>=0)."""

    def __init__(
        self,
        *,
        enable_damage_feedback: bool,
        max_substep_cycles: int = c.DEFAULT_MAX_SUBSTEP_CYCLES,
        init_seed: int = 2024,
    ) -> None:
        super().__init__()
        self.enable_damage_feedback = bool(enable_damage_feedback)
        self.max_substep_cycles = int(max_substep_cycles)
        self.init_seed = int(init_seed)

        self.param_mlp = nn.Sequential(
            nn.Linear(c.STATE_TOTAL_DIM + 128, 64),
            nn.SiLU(),
            nn.Linear(64, PARAM_OUT_DIM),
        )
        m_r3._init_sequential(self.param_mlp, self.init_seed, "v2_dyn.param_mlp")

        query_records = m_r3.QUERY_RECORDS_NP
        self.register_buffer("query_records", torch.tensor(query_records, dtype=torch.float32), persistent=True)
        self._cpu_meshes: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for cutoff in c.CUTOFFS:
            ds_np, idx_np = build_integration_mesh(cutoff, query_records, self.max_substep_cycles)
            ds_t = torch.from_numpy(ds_np)
            idx_t = torch.from_numpy(idx_np)
            self.register_buffer(f"ds_k{cutoff}", ds_t, persistent=False)
            self.register_buffer(f"qidx_k{cutoff}", idx_t, persistent=False)
            self._cpu_meshes[cutoff] = (ds_t.clone(), idx_t.clone())

    @staticmethod
    def map_initial_rate(r_K: torch.Tensor) -> torch.Tensor:
        """Explicit bounded non-negative mapping from early macroscopic rate r_K to future r(0)."""
        return c.R0_MAX * torch.tanh(F.softplus(r_K, beta=c.R0_SOFTPLUS_BETA) / c.R0_MAX)

    def predict_ode_parameters(
        self,
        h_K: torch.Tensor,
        early_summary: torch.Tensor,
        *,
        override_a_zero: bool = False,
        override_beta_zero: bool = False,
    ) -> Dict[str, torch.Tensor]:
        inp = torch.cat((h_K, early_summary), dim=-1)
        raw = self.param_mlp(inp)

        r_b = c.RB_MAX * torch.sigmoid(raw[:, 0])
        if (not self.enable_damage_feedback) or override_a_zero:
            a = torch.zeros_like(r_b)
            D_c = torch.full_like(r_b, 0.5 * (c.DC_MIN + c.DC_MAX))
            w = torch.full_like(r_b, 0.5 * (c.W_MIN + c.W_MAX))
            beta = torch.zeros((h_K.shape[0], c.STATE_Z_DIM), device=h_K.device, dtype=h_K.dtype)
        else:
            a = c.A_MAX * torch.sigmoid(raw[:, 1])
            D_c = c.DC_MIN + (c.DC_MAX - c.DC_MIN) * torch.sigmoid(raw[:, 2])
            w = c.W_MIN + (c.W_MAX - c.W_MIN) * torch.sigmoid(raw[:, 3])
            beta = c.DYN_BETA_MAX * torch.tanh(raw[:, 5 + c.STATE_Z_DIM : 5 + 2 * c.STATE_Z_DIM])

        if override_beta_zero and self.enable_damage_feedback and (not override_a_zero):
            beta = torch.zeros_like(beta)

        gamma = c.DYN_GAMMA_MIN + (c.DYN_GAMMA_MAX - c.DYN_GAMMA_MIN) * torch.sigmoid(raw[:, 4])
        Lambda = c.DYN_LAM_MIN + (c.DYN_LAM_MAX - c.DYN_LAM_MIN) * torch.sigmoid(raw[:, 5 : 5 + c.STATE_Z_DIM])

        return {
            "r_b": r_b,
            "a": a,
            "D_c": D_c,
            "w": w,
            "gamma": gamma,
            "Lambda": Lambda,
            "beta": beta,
        }

    def forward(
        self,
        h_K: torch.Tensor,
        early_summary: torch.Tensor,
        anchor_native: torch.Tensor,
        cutoff: int,
        *,
        override_a_zero: bool = False,
        override_beta_zero: bool = False,
        custom_max_substep_cycles: int | None = None,
    ) -> Dict[str, torch.Tensor]:
        if cutoff not in c.CUTOFFS:
            raise ValueError(f"cutoff must be one of {c.CUTOFFS}, got {cutoff}")

        ode_p = self.predict_ode_parameters(
            h_K,
            early_summary,
            override_a_zero=override_a_zero,
            override_beta_zero=override_beta_zero,
        )
        r_K = h_K[:, 1]
        z_K = h_K[:, 2:]
        D0 = torch.zeros_like(r_K)
        r0 = self.map_initial_rate(r_K)
        z0 = z_K

        if custom_max_substep_cycles is None:
            ds = getattr(self, f"ds_k{cutoff}")
            qidx = self._cpu_meshes[cutoff][1]
        else:
            ds_np, idx_np = build_integration_mesh(cutoff, m_r3.QUERY_RECORDS_NP, int(custom_max_substep_cycles))
            ds = torch.from_numpy(ds_np).to(device=h_K.device, dtype=h_K.dtype)
            qidx = torch.from_numpy(idx_np)

        D_q, r_q, R_q = integrate_autonomous_ode_script(
            D0,
            r0,
            z0,
            ode_p["r_b"],
            ode_p["a"],
            ode_p["D_c"],
            ode_p["w"],
            ode_p["gamma"],
            ode_p["Lambda"],
            ode_p["beta"],
            ds,
            qidx,
        )

        soh_native_q = anchor_native.unsqueeze(-1) * torch.exp(-D_q)
        queries_encoded = (soh_native_q - c.NATIVE_SOH_OFFSET) / c.NATIVE_SOH_SCALE

        return {
            "D_queries": D_q,
            "r_queries": r_q,
            "R_queries": R_q,
            "soh_native_queries": soh_native_q,
            "queries": queries_encoded,
            "D0": D0,
            "r0": r0,
            "ode_params": ode_p,
        }
