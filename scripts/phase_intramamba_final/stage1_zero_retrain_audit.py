#!/usr/bin/env python3
"""Phase IntraMamba-Final Stage 1: Zero-Retraining Failure Attribution on Frozen A0-A3.

Verifies frozen checkpoint inference matches historical VAL_183 predictions, then executes:
  1.1 A3 MacroDS Reversal Attribution (per-cell, per-domain, per-seed, CALCE/HUST/Tongji deep dive)
  1.2 Linear Physical Polarization vs Nonlinear Residual Contribution (frozen A3 pure-excitation aux)
  1.3 Physics-Time Step Failure Attribution (A2/A3 layer/head stats + 2x2 fixed-weight intervention)
  1.4 Single-Cycle Order Sensitivity (A1/A3 within-step interior permutation, 5 seeds, per-seed metrics)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Clean lightgbm stub
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types

    _lgbm_stub = _types.ModuleType("lightgbm")

    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
from scripts.phase_intramamba.intramamba_models import (
    DT_EFF_MAX,
    DT_REF_SEC,
    INTRA_ARMS,
    make_intramamba_model,
)
from scripts.phase_intramamba.run_phase_intramamba import (
    _build_batch_tensors,
    _eval_split_predictions_and_aux,
    _load_intramamba_cache,
    _to_dev_split,
)
from scripts.phase_q1.qemamba_models import assemble_macro_features, fit_apply_macro_standardizer
from scripts.phase_q1.run_phase_q1 import SEEDS, _write_csv, evaluate_predictions_full
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

PERM_SEEDS = (101, 102, 103, 104, 105)


def _load_frozen_model(arm: str, seed: int, runs_dir: Path, device: torch.device) -> torch.nn.Module:
    ckpt_path = runs_dir / f"{arm}_s{seed}_ckpt.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = make_intramamba_model(arm).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def _per_cell_prefix_metrics(
    delta_pred: np.ndarray,
    va_sp: Dict[str, Any],
    anchor_va: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute exact per-cell, per-prefix [N, 4] Cell Change MSE and Point MAPE."""
    y_all = np.asarray(va_sp["soh_target"], dtype=np.float64)
    vm_all = np.asarray(va_sp["soh_label_valid"], dtype=bool)
    N = y_all.shape[0]
    cell_mse = np.full((N, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    cell_mape = np.full((N, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    cell_bias = np.full((N, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    n_valid_pts = np.zeros((N, len(PREFIX_GRID)), dtype=np.int64)

    for si, S in enumerate(PREFIX_GRID):
        a_S = anchor_va[:, si]  # [N]
        for i in range(N):
            rem = min(MAX_TARGET_LEN, y_all.shape[1] - S)
            if rem <= 0:
                continue
            vm = vm_all[i, S : S + rem]
            if not np.any(vm):
                continue
            y_true = y_all[i, S : S + rem][vm]
            y_pred = a_S[i] + delta_pred[i, si, :rem][vm].astype(np.float64)
            err = y_pred - y_true
            cell_mse[i, si] = float(np.mean(err ** 2))
            cell_mape[i, si] = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
            cell_bias[i, si] = float(np.mean(err))
            n_valid_pts[i, si] = int(np.sum(vm))
    return {
        "cell_mse": cell_mse,
        "cell_mape": cell_mape,
        "cell_bias": cell_bias,
        "n_valid_pts": n_valid_pts,
    }


def _layer_forward_custom(
    layer: Any,
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    dt_sec: torch.Tensor,
    *,
    zoh_on: bool = True,
    collect_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Exact replica of PhysicsTimeZOHMamba2Layer.forward with configurable ZOH and stats extraction."""
    m = valid_mask.to(x.dtype).unsqueeze(-1)
    u = layer.pre_norm(x) * m
    m2 = layer.mamba2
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
    A = -torch.exp(m2.A_log.float())  # [nheads]

    stats: Optional[Dict[str, torch.Tensor]] = None
    if layer.use_phys_time:
        dt_soft = F.softplus(dt_raw.float() + m2.dt_bias.float().view(1, 1, -1))
        dt_eff = (m.float() * (dt_sec.float() / DT_REF_SEC).unsqueeze(-1) * dt_soft).clamp(0.0, DT_EFF_MAX)
        u_zoh = (dt_eff * (-A).view(1, 1, -1)).clamp_min(0.0)
        zoh_scale = torch.where(
            u_zoh > 1e-5,
            -torch.expm1(-u_zoh) / u_zoh.clamp_min(1e-5),
            1.0 - 0.5 * u_zoh,
        )
        if collect_stats:
            stats = {
                "dt_eff": dt_eff.detach(),          # [N, L, H]
                "abs_a_dt": u_zoh.detach(),         # [N, L, H]
                "mem_ret": torch.exp(-u_zoh).detach(),
                "zoh_scale": zoh_scale.detach(),
            }
        x_scan = x_h * zoh_scale.unsqueeze(-1).to(x_h.dtype) if zoh_on else x_h
        y_scan = mamba_chunk_scan_combined(
            x_scan,
            dt_eff.to(x_h.dtype),
            A,
            B_g,
            C_g,
            chunk_size=m2.chunk_size,
            D=None,
            z=None,
            dt_bias=None,
            dt_softplus=False,
        )
    else:
        dt_in = dt_raw * m
        y_scan = mamba_chunk_scan_combined(
            x_h,
            dt_in,
            A,
            B_g,
            C_g,
            chunk_size=m2.chunk_size,
            D=None,
            z=None,
            dt_bias=m2.dt_bias,
            dt_softplus=True,
        )

    if m2.D_has_hdim:
        D_term = rearrange(m2.D, "(h p) -> h p", p=m2.headdim).view(1, 1, m2.nheads, m2.headdim) * x_h
    else:
        D_term = m2.D.view(1, 1, m2.nheads, 1) * x_h
    y_h = (y_scan + D_term) * m.unsqueeze(-1)
    y_flat = rearrange(y_h, "b l h p -> b l (h p)")
    z_masked = z * m
    y_normed = m2.norm(y_flat, z_masked) if m2.rmsnorm else y_flat * F.silu(z_masked)
    out = m2.out_proj(y_normed) * m
    return (x + out) * m, stats


def _eval_with_dt_zoh_intervention(
    model: Any,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    dt_mode: str,   # "real" | "const_preserve_zero" | "const_all_valid"
    zoh_on: bool,
    const_dt_sec: float,
) -> np.ndarray:
    """Evaluate frozen A2/A3 under exact 2x2 + historical dt/ZOH interventions."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    deltas = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    chunk_ev = 64

    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                # Always build batch with real dt_raw so input feature log1p(dt_raw/10) stays UNCHANGED
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S, const_dt_sec=None)
                dt_raw = bt["dt_sec"]
                valid_m = bt["step_id"] < 3
                if dt_mode == "real":
                    dt_use = dt_raw
                elif dt_mode == "const_preserve_zero":
                    dt_use = torch.where(valid_m & (dt_raw > 0.0), float(const_dt_sec), 0.0)
                elif dt_mode == "const_all_valid":
                    dt_use = torch.where(valid_m, float(const_dt_sec), 0.0)
                else:
                    raise ValueError(f"Unknown dt_mode={dt_mode}")

                # Inline forward_b3_knots using _layer_forward_custom
                B_sz, S_max, L, _ = bt["pt_in"].shape
                cyc_idx = torch.arange(1, S_max + 1, device=device).unsqueeze(0)
                causal_mask = bt["cyc_valid"] & (cyc_idx <= s_len.view(B_sz, 1))
                act_b, act_c = torch.nonzero(causal_mask, as_tuple=True)
                pt_act = bt["pt_in"][act_b, act_c]
                dt_act = dt_use[act_b, act_c]
                st_act = bt["step_id"][act_b, act_c]
                z_act = bt["z_raw"][act_b, act_c]
                bp_act = bt["bypass"][act_b, act_c]

                max_nv = int((st_act < 3).sum(dim=1).max().item())
                L_trim = min(L, max(64, ((max_nv + 63) // 64) * 64))
                pt_act = pt_act[:, :L_trim, :]
                dt_act = dt_act[:, :L_trim]
                st_act = st_act[:, :L_trim]
                z_act = z_act[:, :L_trim]

                vm_act = st_act < 3
                m_f = vm_act.to(pt_act.dtype).unsqueeze(-1)
                h = F.gelu(model.in_norm(model.in_proj(pt_act * m_f))) * m_f
                for layer in model.cycle_backbone.layers:
                    h, _ = _layer_forward_custom(layer, h, vm_act, dt_act, zoh_on=zoh_on, collect_stats=False)
                h = h * m_f
                r_feats, r_flags = model._readout_4_regions(h, st_act, z_act)
                cyc_lat = model.cyc_fuse(torch.cat([r_feats, r_flags, bp_act], dim=-1))

                grid = torch.zeros((B_sz, S_max, cyc_lat.shape[-1]), dtype=cyc_lat.dtype, device=device)
                grid[act_b, act_c] = cyc_lat
                cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)
                cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
                m_ref = causal_mask & (cyc_idx <= 3)
                cnt_ref = m_ref.sum(dim=1).to(cyc_lat.dtype).unsqueeze(-1)
                sum_ref = (grid * m_ref.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1)
                c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot
                c_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)
                last_idx = torch.where(causal_mask, cyc_idx - 1, -1).argmax(dim=1).clamp_min(0)
                c_end = grid.gather(1, last_idx.view(B_sz, 1, 1).expand(B_sz, 1, cyc_lat.shape[-1])).squeeze(1)
                rk = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1
                half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2
                m_first = causal_mask & (rk < half_pt)
                m_second = causal_mask & (rk >= half_pt)
                c_h1 = (grid * m_first.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
                c_h2 = (grid * m_second.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
                has_both = (m_first.any(dim=1) & m_second.any(dim=1)).to(cyc_lat.dtype).unsqueeze(-1)
                c_half_diff = (c_h2 - c_h1) * has_both
                h_mac = model.macro_enc(bt["x_macro"])
                h_fin = model.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
                kn = model.b3_head(h_fin)
                deltas[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)
    return deltas


def _permute_within_step_interior(sp_cpu: Dict[str, torch.Tensor], perm_seed: int) -> Dict[str, torch.Tensor]:
    """Keep step boundaries & first/last token of each step fixed; jointly permute interior tokens."""
    rng = np.random.default_rng(perm_seed)
    x9 = sp_cpu["x9"].numpy().copy()
    dt = sp_cpu["dt_sec"].numpy().copy()
    st = sp_cpu["step_id"].numpy().copy()
    cv = sp_cpu["cyc_valid"].numpy()

    N, S, L = st.shape
    for i in range(N):
        for c in range(S):
            if not cv[i, c]:
                continue
            row_st = st[i, c]
            nv = int(np.sum(row_st < 3))
            if nv < 4:
                continue
            pos = 0
            while pos < nv:
                cur_s = int(row_st[pos])
                end = pos + 1
                while end < nv and int(row_st[end]) == cur_s:
                    end += 1
                # Segment [pos, end): keep pos and end-1 fixed, permute [pos+1, end-1)
                seg_len = end - pos
                if seg_len >= 4:
                    idx = np.arange(pos + 1, end - 1)
                    perm_idx = rng.permutation(idx)
                    x9[i, c, idx] = x9[i, c, perm_idx]
                    dt[i, c, idx] = dt[i, c, perm_idx]
                    st[i, c, idx] = st[i, c, perm_idx]
                pos = end

    return {
        "x9": torch.from_numpy(x9),
        "dt_sec": torch.from_numpy(dt),
        "step_id": torch.from_numpy(st),
        "cyc_valid": sp_cpu["cyc_valid"].clone(),
        "u_init_valid": sp_cpu["u_init_valid"].clone(),
        "bypass": sp_cpu["bypass"].clone(),
    }


def _basis_cond_per_cell(sp_cpu: Dict[str, torch.Tensor]) -> np.ndarray:
    """Compute per-cell median condition number of 5-basis [i, q1..q4] across valid active tokens."""
    x9 = sp_cpu["x9"].numpy().astype(np.float64)
    st = sp_cpu["step_id"].numpy()
    cv = sp_cpu["cyc_valid"].numpy()
    N = x9.shape[0]
    out = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        conds = []
        for c in range(x9.shape[1]):
            if not cv[i, c]:
                continue
            m = (st[i, c] == 0) | (st[i, c] == 2)
            if int(np.sum(m)) < 10:
                continue
            B = np.concatenate([x9[i, c, m, 0:1], x9[i, c, m, 5:9]], axis=-1)
            if not np.all(np.isfinite(B)):
                continue
            s = np.linalg.svd(B, compute_uv=False)
            if s.size >= 5 and s[-1] > 1e-12:
                conds.append(float(s[0] / s[-1]))
        if conds:
            out[i] = float(np.median(conds))
    return out


def _aux_decomposition_for_model(
    model: Any,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    ds_names: List[str],
    device: torch.device,
) -> Dict[str, Any]:
    """Run frozen A3 pure-excitation aux forward on all valid cycles c=1..100 and decompose linear vs nonlinear."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    chunk = 32

    # Accumulators for active supervised points (step in {0,2}, |i|>=0.05, u_valid)
    all_eta_obs: List[np.ndarray] = []
    all_eta_lin: List[np.ndarray] = []
    all_eta_nl: List[np.ndarray] = []
    all_step: List[np.ndarray] = []
    all_cell: List[np.ndarray] = []

    # Unsupervised rest points (step == 1, u_valid)
    rest_obs: List[np.ndarray] = []
    rest_lin: List[np.ndarray] = []
    rest_nl: List[np.ndarray] = []
    rest_cell: List[np.ndarray] = []

    # Per-cycle R_0..R_4 for active cycles (with cell_id and cycle_id)
    r_rows: List[np.ndarray] = []
    r_cell_ids: List[np.ndarray] = []
    r_cyc_ids: List[np.ndarray] = []

    with torch.no_grad():
        for st_i in range(0, n, chunk):
            ed_i = min(n, st_i + chunk)
            ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
            si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
            bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
            act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
            if act_b.numel() == 0:
                continue
            st_act = bt["step_id"][act_b, act_c]
            max_nv = int((st_act < 3).sum(dim=1).max().item())
            L_trim = min(int(st_act.shape[1]), max(64, ((max_nv + 63) // 64) * 64))

            pt_act = bt["pt_in"][act_b, act_c, :L_trim].clone()
            pt_act[:, :, 1] = 0.0
            pt_act[:, :, 13] = 0.0
            dt_act = bt["dt_sec"][act_b, act_c, :L_trim]
            st_trim = st_act[:, :L_trim]
            z_act = bt["z_raw"][act_b, act_c, :L_trim]
            iq_act = bt["iq_raw"][act_b, act_c, :L_trim]
            eta_raw = bt["eta_raw"][act_b, act_c, :L_trim]
            u_val = bt["u_valid"][act_b].unsqueeze(1) & (st_trim < 3)

            h_aux, r_aux, _ = model.encode_cycles_packed(pt_act, dt_act, st_trim, z_act)
            R_coeffs = 0.5 * F.softplus(model.aux_r_head(r_aux))  # [N_act, 5]
            eps_k = 0.10 * torch.tanh(model.aux_eps_head(h_aux).squeeze(-1))  # [N_act, L_trim]
            eta_lin = torch.sum(R_coeffs.unsqueeze(1) * iq_act, dim=-1)

            glob_cell = (act_b + st_i).unsqueeze(1).expand_as(st_trim)
            i_raw = iq_act[:, :, 0]

            sup_m = u_val & ((st_trim == 0) | (st_trim == 2)) & (i_raw.abs() >= 0.05) & torch.isfinite(eta_raw)
            if sup_m.any():
                all_eta_obs.append(eta_raw[sup_m].cpu().numpy().astype(np.float64))
                all_eta_lin.append(eta_lin[sup_m].cpu().numpy().astype(np.float64))
                all_eta_nl.append(eps_k[sup_m].cpu().numpy().astype(np.float64))
                all_step.append(st_trim[sup_m].cpu().numpy().astype(np.int8))
                all_cell.append(glob_cell[sup_m].cpu().numpy().astype(np.int32))

            rest_m = u_val & (st_trim == 1) & torch.isfinite(eta_raw)
            if rest_m.any():
                rest_obs.append(eta_raw[rest_m].cpu().numpy().astype(np.float64))
                rest_lin.append(eta_lin[rest_m].cpu().numpy().astype(np.float64))
                rest_nl.append(eps_k[rest_m].cpu().numpy().astype(np.float64))
                rest_cell.append(glob_cell[rest_m].cpu().numpy().astype(np.int32))

            r_rows.append(R_coeffs.cpu().numpy().astype(np.float64))
            r_cell_ids.append((act_b + st_i).cpu().numpy().astype(np.int32))
            r_cyc_ids.append(act_c.cpu().numpy().astype(np.int32))

    obs = np.concatenate(all_eta_obs)
    lin = np.concatenate(all_eta_lin)
    nl = np.concatenate(all_eta_nl)
    pred = lin + nl
    stp = np.concatenate(all_step)
    cid = np.concatenate(all_cell)
    R_all = np.concatenate(r_rows, axis=0)
    R_cid = np.concatenate(r_cell_ids)
    R_cyc = np.concatenate(r_cyc_ids)

    def _stats_block(o: np.ndarray, l: np.ndarray, n_: np.ndarray) -> Dict[str, float]:
        p = l + n_
        return {
            "n_pts": int(o.size),
            "obs_rms_mv": float(np.sqrt(np.mean(o ** 2)) * 1000.0),
            "lin_rms_mv": float(np.sqrt(np.mean(l ** 2)) * 1000.0),
            "nl_rms_mv": float(np.sqrt(np.mean(n_ ** 2)) * 1000.0),
            "lin_mae_mv": float(np.mean(np.abs(l)) * 1000.0),
            "nl_mae_mv": float(np.mean(np.abs(n_)) * 1000.0),
            "e_lin_sq_v2": float(np.mean(l ** 2)),
            "e_nl_sq_v2": float(np.mean(n_ ** 2)),
            "e_cross_2lin_nl_v2": float(2.0 * np.mean(l * n_)),
            "e_pred_sq_v2": float(np.mean(p ** 2)),
            "rmse_full_mv": float(np.sqrt(np.mean((p - o) ** 2)) * 1000.0),
            "rmse_linear_only_mv": float(np.sqrt(np.mean((l - o) ** 2)) * 1000.0),
            "rmse_nonlinear_only_mv": float(np.sqrt(np.mean((n_ - o) ** 2)) * 1000.0),
            "rmse_zero_mv": float(np.sqrt(np.mean(o ** 2)) * 1000.0),
            "nl_sat_ge95mv_pct": float(np.mean(np.abs(n_) >= 0.095) * 100.0),
            "nl_sat_ge99mv_pct": float(np.mean(np.abs(n_) >= 0.099) * 1000.0 / 10.0),
        }

    overall = _stats_block(obs, lin, nl)

    # Cell-equal metrics
    cell_vrmse = np.full(n, np.nan, dtype=np.float64)
    cell_lin_rmse = np.full(n, np.nan, dtype=np.float64)
    cell_nl_rmse = np.full(n, np.nan, dtype=np.float64)
    cell_sat95 = np.full(n, np.nan, dtype=np.float64)
    cell_lin_e = np.full(n, np.nan, dtype=np.float64)
    cell_nl_e = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        m = cid == i
        if np.any(m):
            cell_vrmse[i] = float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2)) * 1000.0)
            cell_lin_rmse[i] = float(np.sqrt(np.mean((lin[m] - obs[m]) ** 2)) * 1000.0)
            cell_nl_rmse[i] = float(np.sqrt(np.mean((nl[m] - obs[m]) ** 2)) * 1000.0)
            cell_sat95[i] = float(np.mean(np.abs(nl[m]) >= 0.095) * 100.0)
            cell_lin_e[i] = float(np.mean(lin[m] ** 2))
            cell_nl_e[i] = float(np.mean(nl[m] ** 2))

    cell_equal = {
        "n_cells_valid": int(np.sum(np.isfinite(cell_vrmse))),
        "rmse_full_mv": float(np.nanmean(cell_vrmse)),
        "rmse_linear_only_mv": float(np.nanmean(cell_lin_rmse)),
        "rmse_nonlinear_only_mv": float(np.nanmean(cell_nl_rmse)),
        "nl_sat_ge95mv_pct": float(np.nanmean(cell_sat95)),
        "e_lin_sq_v2": float(np.nanmean(cell_lin_e)),
        "e_nl_sq_v2": float(np.nanmean(cell_nl_e)),
    }

    by_step = {
        "charge": _stats_block(obs[stp == 0], lin[stp == 0], nl[stp == 0]),
        "discharge": _stats_block(obs[stp == 2], lin[stp == 2], nl[stp == 2]),
    }

    ds_arr = np.array(ds_names)
    pt_ds = ds_arr[cid]
    by_ds: Dict[str, Dict[str, float]] = {}
    for d in sorted(set(ds_names)):
        m = pt_ds == d
        if np.any(m):
            by_ds[d] = _stats_block(obs[m], lin[m], nl[m])

    rest_block: Dict[str, float] = {}
    if rest_obs:
        ro = np.concatenate(rest_obs)
        rl = np.concatenate(rest_lin)
        rn = np.concatenate(rest_nl)
        rest_block = _stats_block(ro, rl, rn)

    return {
        "overall_point_weighted": overall,
        "overall_cell_equal": cell_equal,
        "by_step": by_step,
        "by_dataset": by_ds,
        "unsupervised_rest": rest_block,
        "cell_vrmse_mv": cell_vrmse,
        "R_all": R_all,
        "R_cid": R_cid,
        "R_cyc": R_cyc,
    }


def _collect_phystime_stats(
    model: Any,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    ds_names: List[str],
    device: torch.device,
) -> Dict[str, Any]:
    """Collect per-domain, per-layer, per-head dt_eff, |A|*dt_eff, exp(A*dt_eff), zoh_scale, clip & zero rates."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    chunk = 32
    ds_list = sorted(set(ds_names))
    ds_to_idx = {d: idx for idx, d in enumerate(ds_list)}
    cell_ds_idx = np.array([ds_to_idx[d] for d in ds_names], dtype=np.int32)

    # Store flattened valid-token arrays per layer [N_tok, H] + token metadata
    lay_dt_eff: List[List[np.ndarray]] = [[], []]
    lay_abs_a_dt: List[List[np.ndarray]] = [[], []]
    lay_mem_ret: List[List[np.ndarray]] = [[], []]
    lay_zoh: List[List[np.ndarray]] = [[], []]
    tok_raw_dt: List[np.ndarray] = []
    tok_is_pos0: List[np.ndarray] = []
    tok_ds: List[np.ndarray] = []

    with torch.no_grad():
        for st_i in range(0, n, chunk):
            ed_i = min(n, st_i + chunk)
            ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
            si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
            bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
            act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
            if act_b.numel() == 0:
                continue
            st_act = bt["step_id"][act_b, act_c]
            max_nv = int((st_act < 3).sum(dim=1).max().item())
            L_trim = min(int(st_act.shape[1]), max(64, ((max_nv + 63) // 64) * 64))
            pt_act = bt["pt_in"][act_b, act_c, :L_trim]
            dt_act = bt["dt_sec"][act_b, act_c, :L_trim]
            st_trim = st_act[:, :L_trim]
            vm_act = st_trim < 3
            m_f = vm_act.to(pt_act.dtype).unsqueeze(-1)
            h = F.gelu(model.in_norm(model.in_proj(pt_act * m_f))) * m_f

            pos_grid = torch.arange(L_trim, device=device).unsqueeze(0).expand_as(st_trim)
            glob_cell = (act_b + st_i).cpu().numpy()
            ds_cyc = torch.from_numpy(cell_ds_idx[glob_cell]).to(device).unsqueeze(1).expand_as(st_trim)

            tok_raw_dt.append(dt_act[vm_act].cpu().numpy().astype(np.float32))
            tok_is_pos0.append((pos_grid[vm_act] == 0).cpu().numpy().astype(bool))
            tok_ds.append(ds_cyc[vm_act].cpu().numpy().astype(np.int32))

            for l_idx, layer in enumerate(model.cycle_backbone.layers):
                h, st_dict = _layer_forward_custom(layer, h, vm_act, dt_act, zoh_on=True, collect_stats=True)
                assert st_dict is not None
                lay_dt_eff[l_idx].append(st_dict["dt_eff"][vm_act].cpu().numpy().astype(np.float32))
                lay_abs_a_dt[l_idx].append(st_dict["abs_a_dt"][vm_act].cpu().numpy().astype(np.float32))
                lay_mem_ret[l_idx].append(st_dict["mem_ret"][vm_act].cpu().numpy().astype(np.float32))
                lay_zoh[l_idx].append(st_dict["zoh_scale"][vm_act].cpu().numpy().astype(np.float32))

    raw_dt = np.concatenate(tok_raw_dt)
    is_pos0 = np.concatenate(tok_is_pos0)
    ds_tok = np.concatenate(tok_ds)
    dt_eff_all = [np.concatenate(lay_dt_eff[l], axis=0) for l in range(2)]
    abs_a_dt_all = [np.concatenate(lay_abs_a_dt[l], axis=0) for l in range(2)]
    mem_ret_all = [np.concatenate(lay_mem_ret[l], axis=0) for l in range(2)]
    zoh_all = [np.concatenate(lay_zoh[l], axis=0) for l in range(2)]

    def _summarize_slice(mask: np.ndarray, l_idx: int, h_slice: Optional[int] = None) -> Dict[str, float]:
        rd = raw_dt[mask]
        p0 = is_pos0[mask]
        de = dt_eff_all[l_idx][mask, h_slice] if h_slice is not None else dt_eff_all[l_idx][mask].reshape(-1)
        ad = abs_a_dt_all[l_idx][mask, h_slice] if h_slice is not None else abs_a_dt_all[l_idx][mask].reshape(-1)
        mr = mem_ret_all[l_idx][mask, h_slice] if h_slice is not None else mem_ret_all[l_idx][mask].reshape(-1)
        zh = zoh_all[l_idx][mask, h_slice] if h_slice is not None else zoh_all[l_idx][mask].reshape(-1)
        return {
            "n_tokens": int(rd.size),
            "raw_dt_p10": float(np.percentile(rd, 10)),
            "raw_dt_p50": float(np.percentile(rd, 50)),
            "raw_dt_p90": float(np.percentile(rd, 90)),
            "raw_dt_mean": float(np.mean(rd)),
            "zero_dt_total_pct": float(np.mean(rd == 0.0) * 100.0),
            "zero_dt_pos0_pct": float(np.mean((rd == 0.0) & p0) * 100.0),
            "zero_dt_dup_or_disc_pct": float(np.mean((rd == 0.0) & (~p0)) * 100.0),
            "dt_eff_p10": float(np.percentile(de, 10)),
            "dt_eff_p50": float(np.percentile(de, 50)),
            "dt_eff_p90": float(np.percentile(de, 90)),
            "dt_eff_clip50_pct": float(np.mean(de >= DT_EFF_MAX - 1e-3) * 100.0),
            "abs_a_dt_p50": float(np.percentile(ad, 50)),
            "abs_a_dt_p90": float(np.percentile(ad, 90)),
            "mem_ret_p10": float(np.percentile(mr, 10)),
            "mem_ret_p50": float(np.percentile(mr, 50)),
            "mem_ret_p90": float(np.percentile(mr, 90)),
            "mem_ret_lt001_pct": float(np.mean(mr < 0.01) * 100.0),
            "zoh_p10": float(np.percentile(zh, 10)),
            "zoh_p50": float(np.percentile(zh, 50)),
            "zoh_p90": float(np.percentile(zh, 90)),
            "zoh_lt005_pct": float(np.mean(zh < 0.05) * 100.0),
            "zoh_lt001_pct": float(np.mean(zh < 0.01) * 100.0),
        }

    all_m = np.ones(raw_dt.shape[0], dtype=bool)
    per_layer_head = []
    for l_idx in range(2):
        n_h = dt_eff_all[l_idx].shape[1]
        for h_idx in range(n_h):
            row = {"layer": l_idx, "head": h_idx}
            row.update(_summarize_slice(all_m, l_idx, h_idx))
            per_layer_head.append(row)

    per_domain_layer = []
    for d_idx, d_name in enumerate(ds_list):
        dm = ds_tok == d_idx
        for l_idx in range(2):
            row = {"dataset": d_name, "layer": l_idx}
            row.update(_summarize_slice(dm, l_idx, None))
            per_domain_layer.append(row)

    overall_layers = [
        {"layer": l_idx, **_summarize_slice(all_m, l_idx, None)} for l_idx in range(2)
    ]

    return {
        "overall_layers": overall_layers,
        "per_layer_head": per_layer_head,
        "per_domain_layer": per_domain_layer,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase IntraMamba-Final Stage 1: Zero-Retraining Diagnostics")
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--meta", type=str, required=True)
    ap.add_argument("--temp", type=str, required=True)
    ap.add_argument("--intramamba-npz", type=str, required=True)
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_strict_fp32_determinism()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[Stage 1] Running on {torch.cuda.get_device_name(device.index or 0)}")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])
    N_va = len(fn_va)

    cache = _load_intramamba_cache(Path(args.intramamba_npz), tr_sha, va_sha)
    global_dt_med = cache["global_dt_med_sec"]

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    macro_tr_raw = assemble_macro_features(ext_tr, bundle["raw_r3_tr"])
    macro_va_raw = assemble_macro_features(ext_va, bundle["raw_r3_va"])
    _, ev_macro_t = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw)
    ev_macro_dev = ev_macro_t.to(device)
    ev_dev = _to_dev_split(cache["ev"], device)
    stats_dev = {
        k: cache[k].to(device) for k in ("x10_med", "x10_scale", "bypass_med", "bypass_scale")
    }
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    M_B3_dev = torch.from_numpy(build_b3_interp_matrix_fp64().astype(np.float32)).to(device)

    # =========================================================================
    # 0. Verify Frozen Inference Parity vs Historical Saved Predictions + Latency
    # =========================================================================
    print("\n=== Stage 1.0: Frozen Checkpoint Verification & Inference Latency ===")
    preds: Dict[str, Dict[int, np.ndarray]] = {}
    verify_rows: List[Dict[str, Any]] = []
    models_cache: Dict[Tuple[str, int], torch.nn.Module] = {}

    for arm in INTRA_ARMS:
        preds[arm] = {}
        for sd in SEEDS:
            m = _load_frozen_model(arm, sd, runs_dir, device)
            models_cache[(arm, sd)] = m
            # Warmup pass (excludes Triton JIT / CUDA allocator overhead)
            _eval_split_predictions_and_aux(m, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
            # Timed inference on VAL_183
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t_inf0 = time.perf_counter()
            re_pred, _ = _eval_split_predictions_and_aux(m, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
            torch.cuda.synchronize(device)
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            inf_peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

            hist_npz = np.load(runs_dir / f"{arm}_s{sd}_val_{va_tag}.npz", allow_pickle=False)
            hist_pred = hist_npz["delta_pred"].astype(np.float32)
            max_diff = float(np.max(np.abs(re_pred - hist_pred)))
            assert max_diff < 5e-5, f"Frozen parity FAILED for {arm} s={sd}: max_diff={max_diff}"
            preds[arm][sd] = hist_pred
            n_params_all = sum(p.numel() for p in m.parameters())
            n_params_aux = sum(p.numel() for n_, p in m.named_parameters() if n_.startswith("aux_"))
            verify_rows.append({
                "arm": arm,
                "seed": sd,
                "max_abs_diff_vs_saved": max_diff,
                "train_params": int(n_params_all),
                "infer_params": int(n_params_all - n_params_aux),
                "val_infer_total_ms": round(inf_ms, 2),
                "val_infer_ms_per_cell_prefix": round(inf_ms / (N_va * len(PREFIX_GRID)), 4),
                "val_infer_peak_vram_mb": round(inf_peak_mb, 2),
            })
            print(f"  [PASS] {arm} s={sd}: max|diff|={max_diff:.2e}, infer={inf_ms:.1f}ms, VRAM={inf_peak_mb:.1f}MB")

    _write_csv(out_dir / "stage1_0_frozen_verification.csv", verify_rows)

    # =========================================================================
    # 1.2 Linear Physical Polarization vs Nonlinear Residual (run before 1.1 so cell vRMSE is available)
    # =========================================================================
    print("\n=== Stage 1.2: Frozen A3 Linear Polarization vs Nonlinear Residual ===")
    aux_by_seed: Dict[int, Dict[str, Any]] = {}
    for sd in SEEDS:
        aux_by_seed[sd] = _aux_decomposition_for_model(
            models_cache[("A3", sd)], ev_dev, ev_macro_dev, stats_dev, ds_va, device
        )
        ov = aux_by_seed[sd]["overall_point_weighted"]
        print(
            f"  [A3 s={sd}] Full={ov['rmse_full_mv']:.2f}mV | LinOnly={ov['rmse_linear_only_mv']:.2f}mV | "
            f"NLOnly={ov['rmse_nonlinear_only_mv']:.2f}mV | Zero={ov['rmse_zero_mv']:.2f}mV | "
            f"Sat95={ov['nl_sat_ge95mv_pct']:.2f}%"
        )

    # Cross-seed R_0..R_4 stability & pairwise correlations
    R42 = aux_by_seed[42]["R_all"]
    R2024 = aux_by_seed[2024]["R_all"]
    assert np.array_equal(aux_by_seed[42]["R_cid"], aux_by_seed[2024]["R_cid"])
    assert np.array_equal(aux_by_seed[42]["R_cyc"], aux_by_seed[2024]["R_cyc"])
    r_names = ["R0_ohmic", "R1_10s", "R2_45s", "R3_180s", "R4_900s"]
    r_stats_rows = []
    for k, rn in enumerate(r_names):
        r_pear = float(pearsonr(R42[:, k], R2024[:, k])[0])
        r_spear = float(spearmanr(R42[:, k], R2024[:, k])[0])
        for sd, R_mat in ((42, R42), (2024, R2024)):
            v = R_mat[:, k]
            r_stats_rows.append({
                "coeff": rn,
                "seed": sd,
                "mean_v_per_c": round(float(np.mean(v)), 5),
                "std_v_per_c": round(float(np.std(v)), 5),
                "p10": round(float(np.percentile(v, 10)), 5),
                "p50": round(float(np.percentile(v, 50)), 5),
                "p90": round(float(np.percentile(v, 90)), 5),
                "cross_seed_pearson": round(r_pear, 4),
                "cross_seed_spearman": round(r_spear, 4),
            })
    _write_csv(out_dir / "stage1_2_r_coeff_stats.csv", r_stats_rows)

    r_corr_42 = np.corrcoef(R42, rowvar=False)
    r_corr_2024 = np.corrcoef(R2024, rowvar=False)

    # Write Stage 1.2 summary & per-dataset CSV
    s12_summary_rows = []
    for sd in SEEDS:
        for scope, blk in [
            ("point_weighted_active", aux_by_seed[sd]["overall_point_weighted"]),
            ("charge_active", aux_by_seed[sd]["by_step"]["charge"]),
            ("discharge_active", aux_by_seed[sd]["by_step"]["discharge"]),
            ("unsupervised_rest", aux_by_seed[sd]["unsupervised_rest"]),
        ]:
            if blk:
                s12_summary_rows.append({"seed": sd, "scope": scope, **blk})
    _write_csv(out_dir / "stage1_2_aux_decomposition.csv", s12_summary_rows)

    s12_ds_rows = []
    for d in sorted(set(ds_va)):
        for sd in SEEDS:
            if d in aux_by_seed[sd]["by_dataset"]:
                s12_ds_rows.append({"dataset": d, "seed": sd, **aux_by_seed[sd]["by_dataset"][d]})
    _write_csv(out_dir / "stage1_2_aux_by_dataset.csv", s12_ds_rows)

    cell_aux_vrmse_mean = 0.5 * (aux_by_seed[42]["cell_vrmse_mv"] + aux_by_seed[2024]["cell_vrmse_mv"])

    # =========================================================================
    # 1.1 A3 MacroDS Reversal Attribution
    # =========================================================================
    print("\n=== Stage 1.1: A3 MacroDS Reversal Attribution ===")
    cell_metrics: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {
        arm: {sd: _per_cell_prefix_metrics(preds[arm][sd], va_sp, anchor_va) for sd in SEEDS}
        for arm in INTRA_ARMS
    }

    # Per-cell mean over 4 prefixes & 2 seeds
    cell_mean_mse: Dict[str, np.ndarray] = {}
    for arm in INTRA_ARMS:
        arr = np.stack([np.nanmean(cell_metrics[arm][sd]["cell_mse"], axis=1) for sd in SEEDS], axis=0)
        cell_mean_mse[arm] = np.mean(arr, axis=0)  # [183]

    # Per-cell raw dt median & basis condition number
    dt_va_np = cache["ev"]["dt_sec"].numpy()
    st_va_np = cache["ev"]["step_id"].numpy()
    cell_dt_med = np.array([
        float(np.median(dt_va_np[i][st_va_np[i] < 3])) if np.any(st_va_np[i] < 3) else np.nan
        for i in range(N_va)
    ], dtype=np.float64)
    cell_cond = _basis_cond_per_cell(cache["ev"])

    # Per-domain contribution to global cell-weighted MSE vs MacroDS MSE
    ds_list = sorted(set(ds_va))
    n_ds = len(ds_list)
    s11_domain_rows = []
    for d in ds_list:
        idx = [i for i, x in enumerate(ds_va) if x == d]
        nd = len(idx)
        w_global = nd / float(N_va)
        w_macro = 1.0 / float(n_ds)
        m_a1 = float(np.mean(cell_mean_mse["A1"][idx]))
        m_a2 = float(np.mean(cell_mean_mse["A2"][idx]))
        m_a3 = float(np.mean(cell_mean_mse["A3"][idx]))
        d32 = m_a3 - m_a2
        d31 = m_a3 - m_a1
        # Per-seed domain MSE for A2/A3
        m_a2_42 = float(np.mean(np.nanmean(cell_metrics["A2"][42]["cell_mse"][idx], axis=1)))
        m_a2_2024 = float(np.mean(np.nanmean(cell_metrics["A2"][2024]["cell_mse"][idx], axis=1)))
        m_a3_42 = float(np.mean(np.nanmean(cell_metrics["A3"][42]["cell_mse"][idx], axis=1)))
        m_a3_2024 = float(np.mean(np.nanmean(cell_metrics["A3"][2024]["cell_mse"][idx], axis=1)))
        s11_domain_rows.append({
            "dataset": d,
            "n_cells": nd,
            "w_global": round(w_global, 5),
            "w_macro": round(w_macro, 5),
            "A1_mse": m_a1,
            "A2_mse": m_a2,
            "A3_mse": m_a3,
            "A2_s42": m_a2_42,
            "A2_s2024": m_a2_2024,
            "A3_s42": m_a3_42,
            "A3_s2024": m_a3_2024,
            "delta_A3_minus_A2": d32,
            "delta_A3_minus_A1": d31,
            "contrib_global_A3_vs_A2": w_global * d32,
            "contrib_macro_A3_vs_A2": w_macro * d32,
            "contrib_global_A3_vs_A1": w_global * d31,
            "contrib_macro_A3_vs_A1": w_macro * d31,
            "aux_vrmse_mv": float(np.nanmean(cell_aux_vrmse_mean[idx])),
            "raw_dt_med_sec": float(np.nanmedian(cell_dt_med[idx])),
            "basis_cond_med": float(np.nanmedian(cell_cond[idx])),
        })
    _write_csv(out_dir / "stage1_1_domain_contributions.csv", s11_domain_rows)

    # Per-cell decomposition CSV (all 183 cells)
    s11_cell_rows = []
    for i in range(N_va):
        row = {
            "cell_idx": i,
            "dataset": ds_va[i],
            "file_name": fn_va[i],
            "eol": int(va_sp["eol_cycle_number"][i]) if "eol_cycle_number" in va_sp else -1,
            "A1_mse": float(cell_mean_mse["A1"][i]),
            "A2_mse": float(cell_mean_mse["A2"][i]),
            "A3_mse": float(cell_mean_mse["A3"][i]),
            "d_A3_A2": float(cell_mean_mse["A3"][i] - cell_mean_mse["A2"][i]),
            "d_A3_A1": float(cell_mean_mse["A3"][i] - cell_mean_mse["A1"][i]),
            "A3_s42_mse": float(np.nanmean(cell_metrics["A3"][42]["cell_mse"][i])),
            "A3_s2024_mse": float(np.nanmean(cell_metrics["A3"][2024]["cell_mse"][i])),
            "A2_s42_mse": float(np.nanmean(cell_metrics["A2"][42]["cell_mse"][i])),
            "A2_s2024_mse": float(np.nanmean(cell_metrics["A2"][2024]["cell_mse"][i])),
            "aux_vrmse_mv": float(cell_aux_vrmse_mean[i]),
            "raw_dt_med_sec": float(cell_dt_med[i]),
            "basis_cond": float(cell_cond[i]),
        }
        for si, S in enumerate(PREFIX_GRID):
            row[f"A2_S{S}"] = 0.5 * (float(cell_metrics["A2"][42]["cell_mse"][i, si]) + float(cell_metrics["A2"][2024]["cell_mse"][i, si]))
            row[f"A3_S{S}"] = 0.5 * (float(cell_metrics["A3"][42]["cell_mse"][i, si]) + float(cell_metrics["A3"][2024]["cell_mse"][i, si]))
        s11_cell_rows.append(row)
    _write_csv(out_dir / "stage1_1_per_cell_decomposition.csv", s11_cell_rows)

    # Focus deep dive on CALCE (all 4 cells), HUST, Tongji: prefix, stage (early/mid/late), trajectory shape
    y_all_va = np.asarray(va_sp["soh_target"], dtype=np.float64)
    vm_all_va = np.asarray(va_sp["soh_label_valid"], dtype=bool)
    focus_rows = []
    for i in range(N_va):
        if ds_va[i] not in ("CALCE", "HUST", "Tongji"):
            continue
        for si, S in enumerate(PREFIX_GRID):
            rem = min(MAX_TARGET_LEN, y_all_va.shape[1] - S)
            vm = vm_all_va[i, S : S + rem]
            if not np.any(vm):
                continue
            y_true = y_all_va[i, S : S + rem][vm]
            t_rel = np.nonzero(vm)[0] + 1
            n_t = y_true.size
            # Split into early/mid/late thirds of observed future trajectory
            q1, q2 = n_t // 3, (2 * n_t) // 3
            for arm in ("A1", "A2", "A3"):
                for sd in SEEDS:
                    y_pred_full = anchor_va[i, si] + preds[arm][sd][i, si, :rem].astype(np.float64)
                    y_pred = y_pred_full[vm]
                    err = y_pred - y_true
                    mse_early = float(np.mean(err[: max(q1, 1)] ** 2))
                    mse_mid = float(np.mean(err[q1: max(q2, q1 + 1)] ** 2))
                    mse_late = float(np.mean(err[q2:] ** 2))
                    slopes = np.diff(y_pred_full[: int(t_rel[-1])]) if t_rel[-1] > 1 else np.array([0.0])
                    focus_rows.append({
                        "dataset": ds_va[i],
                        "file_name": fn_va[i],
                        "S": S,
                        "arm": arm,
                        "seed": sd,
                        "n_fut": int(n_t),
                        "max_h": int(t_rel[-1]),
                        "mse_all": float(np.mean(err ** 2)),
                        "bias_all": float(np.mean(err)),
                        "mse_early": mse_early,
                        "mse_mid": mse_mid,
                        "mse_late": mse_late,
                        "pred_min": float(np.min(y_pred)),
                        "pred_max": float(np.max(y_pred)),
                        "pred_end": float(y_pred[-1]),
                        "true_end": float(y_true[-1]),
                        "max_abs_slope_per_cyc": float(np.max(np.abs(slopes))),
                    })
    _write_csv(out_dir / "stage1_1_focus_calce_hust_tongji.csv", focus_rows)

    # Fixed horizon bias vs within-domain MSE for A1/A2/A3
    s11_hz_rows = []
    anc_by_S = {S: anchor_va[:, si] for si, S in enumerate(PREFIX_GRID)}
    for arm in ("A1", "A2", "A3"):
        hz_by_seed = {}
        for sd in SEEDS:
            d_by_S = {S: preds[arm][sd][:, si, :] for si, S in enumerate(PREFIX_GRID)}
            rows_sd = compute_fixed_horizon_metrics(va_sp, d_by_S, anc_by_S, arm=arm)
            hz_by_seed[sd] = {(r["S"], r["horizon"], r["subset"]): r for r in rows_sd if r["subset"] == "ALL_VALID_DS"}
        for key, r42 in hz_by_seed[42].items():
            r24 = hz_by_seed[2024][key]
            s11_hz_rows.append({
                "arm": arm,
                "S": r42["S"],
                "horizon": r42["horizon"],
                "n_cells": int(r42["n_valid_cells"]),
                "total_mse": 0.5 * (float(r42["total_mse"]) + float(r24["total_mse"])),
                "between_bias_mse": 0.5 * (float(r42["between_bias_mse"]) + float(r24["between_bias_mse"])),
                "within_mse": 0.5 * (float(r42["within_demeaned_mse"]) + float(r24["within_demeaned_mse"])),
                "within_spearman": 0.5 * (float(r42["within_spearman_macro"]) + float(r24["within_spearman_macro"])),
            })
    _write_csv(out_dir / "stage1_1_horizon_bias_within.csv", s11_hz_rows)

    # Correlation between A3-A2 degradation and aux vRMSE / dt / basis cond (cell & domain level)
    d32_cell = cell_mean_mse["A3"] - cell_mean_mse["A2"]
    s11_corr = {}
    for label, x_arr in [
        ("aux_vrmse_mv", cell_aux_vrmse_mean),
        ("raw_dt_med_sec", cell_dt_med),
        ("basis_cond", cell_cond),
    ]:
        ok = np.isfinite(x_arr) & np.isfinite(d32_cell)
        s11_corr[f"cell_spearman_d32_vs_{label}"] = float(spearmanr(x_arr[ok], d32_cell[ok])[0])
        s11_corr[f"cell_pearson_d32_vs_{label}"] = float(pearsonr(x_arr[ok], d32_cell[ok])[0])
    dom_d32 = np.array([r["delta_A3_minus_A2"] for r in s11_domain_rows])
    for key in ("aux_vrmse_mv", "raw_dt_med_sec", "basis_cond_med"):
        xv = np.array([r[key] for r in s11_domain_rows])
        s11_corr[f"domain_spearman_d32_vs_{key}"] = float(spearmanr(xv, dom_d32)[0])

    # =========================================================================
    # 1.3 Physics-Time Step Failure Attribution (A2 & A3)
    # =========================================================================
    print("\n=== Stage 1.3: Physics-Time Step Stats & 2x2 Intervention (A2, A3) ===")
    phystime_stats: Dict[str, Any] = {}
    s13_layer_head_rows = []
    s13_domain_layer_rows = []
    for arm in ("A2", "A3"):
        for sd in SEEDS:
            st_obj = _collect_phystime_stats(models_cache[(arm, sd)], ev_dev, ev_macro_dev, stats_dev, ds_va, device)
            phystime_stats[f"{arm}_s{sd}"] = st_obj["overall_layers"]
            for r in st_obj["per_layer_head"]:
                s13_layer_head_rows.append({"arm": arm, "seed": sd, **r})
            for r in st_obj["per_domain_layer"]:
                s13_domain_layer_rows.append({"arm": arm, "seed": sd, **r})
            for ol in st_obj["overall_layers"]:
                print(
                    f"  [{arm} s={sd} L{ol['layer']}] dt_eff p50={ol['dt_eff_p50']:.2f} clip50={ol['dt_eff_clip50_pct']:.2f}% | "
                    f"mem_ret p50={ol['mem_ret_p50']:.4f} (<0.01:{ol['mem_ret_lt001_pct']:.1f}%) | "
                    f"zoh p50={ol['zoh_p50']:.4f} (<0.05:{ol['zoh_lt005_pct']:.1f}%) | zero_dt={ol['zero_dt_total_pct']:.2f}%"
                )
    _write_csv(out_dir / "stage1_3_phystime_layer_head_stats.csv", s13_layer_head_rows)
    _write_csv(out_dir / "stage1_3_phystime_domain_stats.csv", s13_domain_layer_rows)

    # 2x2 fixed-weight intervention + historical all-valid-flattened
    interventions = [
        ("real_zoh_on", "real", True),
        ("real_zoh_off", "real", False),
        ("const_keep0_zoh_on", "const_preserve_zero", True),
        ("const_keep0_zoh_off", "const_preserve_zero", False),
        ("const_allvalid_zoh_on", "const_all_valid", True),
    ]
    s13_int_rows = []
    s13_int_ds_rows = []
    s13_int_boot_rows = []

    for arm in ("A2", "A3"):
        int_preds: Dict[str, Dict[int, np.ndarray]] = {}
        int_cell_mses: Dict[str, Dict[int, np.ndarray]] = {}
        for cond_name, dt_mode, zoh_on in interventions:
            int_preds[cond_name] = {}
            int_cell_mses[cond_name] = {}
            for sd in SEEDS:
                dp = _eval_with_dt_zoh_intervention(
                    models_cache[(arm, sd)],
                    ev_dev,
                    ev_macro_dev,
                    stats_dev,
                    M_B3_dev,
                    device,
                    dt_mode=dt_mode,
                    zoh_on=zoh_on,
                    const_dt_sec=global_dt_med,
                )
                int_preds[cond_name][sd] = dp
                cm = _per_cell_prefix_metrics(dp, va_sp, anchor_va)["cell_mse"]
                int_cell_mses[cond_name][sd] = np.nanmean(cm, axis=1)

            ev_full = evaluate_predictions_full(int_preds[cond_name], va_sp, anchor_va)
            for sd in SEEDS:
                p_sd = ev_full["pooled_by_seed"][sd]
                ov_sd = p_sd["overall"]
                ds_eq = summarize_dataset_equal(p_sd)
                row = {
                    "arm": arm,
                    "condition": cond_name,
                    "dt_mode": dt_mode,
                    "zoh_on": zoh_on,
                    "seed": sd,
                    "cell_chg_mse": float(ov_sd["cell_change_mse"]),
                    "point_mse": float(ov_sd["point_change_mse"]),
                    "point_mape": float(ov_sd["point_mape_pct"]),
                    "macro_ds_mse": float(ds_eq["macro_ds_cell_chg_mse"]),
                }
                for S in PREFIX_GRID:
                    row[f"S{S}_cell_mse"] = float(ev_full["evals_by_seed"][sd][S]["overall"]["cell_change_mse"])
                s13_int_rows.append(row)
                for d, d_val in p_sd["by_dataset"].items():
                    s13_int_ds_rows.append({
                        "arm": arm,
                        "condition": cond_name,
                        "seed": sd,
                        "dataset": d,
                        "cell_chg_mse": float(d_val["cell_change_mse"]),
                        "point_mape": float(d_val["point_mape_pct"]),
                    })

            # Verify real_zoh_on matches saved baseline
            if cond_name == "real_zoh_on":
                for sd in SEEDS:
                    diff_base = float(np.max(np.abs(int_preds[cond_name][sd] - preds[arm][sd])))
                    assert diff_base < 5e-5, f"Intervention baseline mismatch {arm} s={sd}: {diff_base}"

        # Paired Cluster Bootstrap vs real_zoh_on (2-seed cell average, clustered by aging_condition_id)
        ac_va = va_sp["aging_condition_id"].numpy()
        base_vec = 0.5 * (int_cell_mses["real_zoh_on"][42] + int_cell_mses["real_zoh_on"][2024])
        for cond_name, _, _ in interventions[1:]:
            cand_vec = 0.5 * (int_cell_mses[cond_name][42] + int_cell_mses[cond_name][2024])
            bs = paired_cluster_bootstrap(base_vec, cand_vec, ac_va, n_boot=10000, seed=2026)
            s13_int_boot_rows.append({
                "arm": arm,
                "comparison": f"{cond_name} vs real_zoh_on",
                "base_mse": round(float(bs["a1_mean"]), 7),
                "cand_mse": round(float(bs["arm_mean"]), 7),
                "paired_diff_base_minus_cand": round(float(bs["paired_diff_mean"]), 7),
                "rel_imp_pct": round(float(bs["rel_imp_pct"]), 3),
                "ci95_rel_lo_pct": round(float(bs["rel_ci_95_lo_pct"]), 3),
                "ci95_rel_hi_pct": round(float(bs["rel_ci_95_hi_pct"]), 3),
                "prob_positive_pct": round(float(bs["prob_positive_pct"]), 2),
                "improved_cell_pct": round(float(bs["improved_cell_pct"]), 2),
            })
            print(
                f"  [2x2 {arm}] {cond_name:22s}: {bs['arm_mean']:.6f} vs {bs['a1_mean']:.6f} "
                f"(rel={bs['rel_imp_pct']:+.2f}%, CI=[{bs['rel_ci_95_lo_pct']:+.2f}%, {bs['rel_ci_95_hi_pct']:+.2f}%])"
            )

    _write_csv(out_dir / "stage1_3_intervention_2x2.csv", s13_int_rows)
    _write_csv(out_dir / "stage1_3_intervention_by_dataset.csv", s13_int_ds_rows)
    _write_csv(out_dir / "stage1_3_intervention_bootstrap.csv", s13_int_boot_rows)

    # =========================================================================
    # 1.4 Single-Cycle Order Sensitivity (A1, A3, 5 fixed seeds, per-seed metrics)
    # =========================================================================
    print("\n=== Stage 1.4: Single-Cycle Within-Step Interior Order Sensitivity (A1, A3) ===")
    s14_rows = []
    base_eval_s14 = {arm: evaluate_predictions_full(preds[arm], va_sp, anchor_va) for arm in ("A1", "A3")}
    for p_seed in PERM_SEEDS:
        sp_perm_cpu = _permute_within_step_interior(cache["ev"], p_seed)
        sp_perm_dev = _to_dev_split(sp_perm_cpu, device)
        for arm in ("A1", "A3"):
            dp_pair = {}
            for sd in SEEDS:
                dp_p, _ = _eval_split_predictions_and_aux(
                    models_cache[(arm, sd)], sp_perm_dev, ev_macro_dev, stats_dev, M_B3_dev, device
                )
                dp_pair[sd] = dp_p
            ev_p_full = evaluate_predictions_full(dp_pair, va_sp, anchor_va)
            for sd in SEEDS:
                p_p = ev_p_full["pooled_by_seed"][sd]
                p_b = base_eval_s14[arm]["pooled_by_seed"][sd]
                ov_p, ov_b = p_p["overall"], p_b["overall"]
                ds_eq_p = summarize_dataset_equal(p_p)
                ds_eq_b = summarize_dataset_equal(p_b)
                s14_rows.append({
                    "arm": arm,
                    "model_seed": sd,
                    "perm_seed": p_seed,
                    "orig_cell_chg_mse": float(ov_b["cell_change_mse"]),
                    "perm_cell_chg_mse": float(ov_p["cell_change_mse"]),
                    "delta_cell_chg_mse": float(ov_p["cell_change_mse"] - ov_b["cell_change_mse"]),
                    "orig_point_mape": float(ov_b["point_mape_pct"]),
                    "perm_point_mape": float(ov_p["point_mape_pct"]),
                    "orig_macro_ds_mse": float(ds_eq_b["macro_ds_cell_chg_mse"]),
                    "perm_macro_ds_mse": float(ds_eq_p["macro_ds_cell_chg_mse"]),
                    "delta_macro_ds_mse": float(ds_eq_p["macro_ds_cell_chg_mse"] - ds_eq_b["macro_ds_cell_chg_mse"]),
                })
        del sp_perm_dev
        torch.cuda.empty_cache()

    _write_csv(out_dir / "stage1_4_order_sensitivity.csv", s14_rows)
    for arm in ("A1", "A3"):
        sub = [r for r in s14_rows if r["arm"] == arm]
        orig_m = float(np.mean([r["orig_cell_chg_mse"] for r in sub]))
        perm_m = float(np.mean([r["perm_cell_chg_mse"] for r in sub]))
        perm_s = float(np.std([r["perm_cell_chg_mse"] for r in sub]))
        d_m = float(np.mean([r["delta_cell_chg_mse"] for r in sub]))
        print(f"  [Order {arm}] orig={orig_m:.6f}, perm={perm_m:.6f} +/- {perm_s:.6f} (delta={d_m:+.6f})")

    # Save compact Stage 1 master JSON
    write_strict_json(
        out_dir / "stage1_diagnostics_summary.json",
        {
            "test_accessed": False,
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "global_dt_med_sec": global_dt_med,
            "stage1_0_verification": verify_rows,
            "stage1_1_correlations": s11_corr,
            "stage1_2_r_corr_seed42": r_corr_42.tolist(),
            "stage1_2_r_corr_seed2024": r_corr_2024.tolist(),
            "stage1_2_cell_equal": {str(sd): aux_by_seed[sd]["overall_cell_equal"] for sd in SEEDS},
            "stage1_3_phystime_overall": phystime_stats,
            "stage1_3_bootstrap": s13_int_boot_rows,
            "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        },
    )
    print(f"\n[STAGE1_DONE] Completed in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
