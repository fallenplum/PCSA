#!/usr/bin/env python3
"""Phase PHY-Audit: Zero-Retraining Failure Attribution on M0..M4 (ad48a14).

Strict Redlines:
  - Zero retraining, zero new models, zero hyperparameter search.
  - Strictly eval() + torch.no_grad() on existing checkpoints (M0..M4_s{42,2024}_ckpt.pt).
  - ZERO access to sealed Test_171 (test_accessed == False verified on all inputs).

Four Required Diagnostics -> reports/phase_phy_audit/:
  1. audit1_signal_fidelity.csv & audit1_eol_spearman.csv:
       R* vs R_hat absolute, within-cell demeaned, dR(3->25/25->100/3->100), direction agreement,
       amplitude attenuation, and within-condition EOL Spearman (DQ-Corrected & Original).
  2. audit2_rstar_substitution.csv & audit2_feature_shift.csv:
       Frozen M2/M3/M4 downstream R_hat -> analytical R* substitution (explicitly marked frozen input intervention).
  3. audit3_branch_decomposition.csv:
       Exact pre-clipping MSE decomposition MSE(full) - MSE(ref) = 2E[e_ref * r] + E[r^2] separating
       joint-training base-stream drift from added path-sequence & phys-agg branch residuals.
  4. audit4_order_and_dt.csv & audit4_dt_by_dataset.csv:
       Corrected 5-permutation mean +- std (evaluating metrics PER permutation first, zero Jensen bias),
       actual Softplus dt step ratios, and representation/prediction shift under dt toggle.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import math
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Stub optional lightgbm cleanly for server env parity
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types

    _lgbm_stub = _types.ModuleType("lightgbm")

    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed in this environment")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
from scripts.phase_phy_mamba.phy_mamba_models import (
    D_JOINT_CYCLE,
    D_PHYS_CH,
    D_PHYS_STREAM,
    PHY_ARMS,
    PhyMambaNet,
    make_phy_mamba_model,
)
from scripts.phase_phy_mamba.run_phase_phy_mamba import _load_phys_cache, _to_dev_phys
from scripts.phase_q1.qemamba_models import N_REGIONS, assemble_macro_features, fit_apply_macro_standardizer
from scripts.phase_q1.run_phase_q1 import SEEDS, _write_csv, evaluate_predictions_full
from scripts.phase_q2.run_phase_q2 import _to_dev_q2, prepare_q2_variant_tensors

FOCUS_DATASETS = ("ALL", "MATR", "HUST", "Stanford_2", "ISU_ILCC", "Tongji", "SNL", "CALCE", "RWTH", "MICH", "UL_PUR")


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 5 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan")
    return float(pearsonr(x[m], y[m])[0])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 5 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan")
    return float(spearmanr(x[m], y[m]).statistic)


def _compute_clipped_r_star(
    v_obs: np.ndarray,
    i_c: np.ndarray,
    u_init: np.ndarray,
    pm: np.ndarray,
    rm: np.ndarray,
    r_min: float,
    r_max: float,
) -> np.ndarray:
    """Strictly causal closed-form OLS R* [N, 100, 16] clipped to [r_min, r_max], 0 where ~rm."""
    num = np.sum((v_obs - u_init) * i_c * pm, axis=-1, dtype=np.float64)
    den = np.sum((i_c ** 2) * pm, axis=-1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_raw = np.where(rm & (den > 1e-8), num / np.maximum(den, 1e-12), 0.0)
    return np.where(rm, np.clip(r_raw, r_min, r_max), 0.0).astype(np.float32)


def _load_ckpt_model(ckpt_path: Path, device: torch.device) -> PhyMambaNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = make_phy_mamba_model(
        ck["arm"],
        r_min=float(ck["r_min"]),
        r_max=float(ck["r_max"]),
        r_med_init=float(ck["r_med_train"]),
        phys_med_br=ck["phys_med_br"],
        phys_scale_br=ck["phys_scale_br"],
    ).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


@torch.no_grad()
def _forward_audit_batch(
    model: PhyMambaNet,
    dev_q2: Dict[str, torch.Tensor],
    dev_phy: Optional[Dict[str, torch.Tensor]],
    ci: torch.Tensor,
    si: torch.Tensor,
    s_max: int,
    *,
    override_r_hat: Optional[torch.Tensor] = None,  # [B, s_max, 16]
    close_seq: bool = False,
    close_phys_agg: bool = False,
    close_all_added: bool = False,
    disable_phys_dt: bool = False,
    perm_mid_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Unified frozen forward pass supporting R* substitution, branch zeroing, and M3 dt/order hooks."""
    base_out = model._run_base_stream(
        dev_q2["wave"][ci, :s_max],
        dev_q2["wmask"][ci, :s_max],
        dev_q2["cmask"][ci, :s_max],
        dev_q2["seg_cov"][ci, :s_max],
        dev_q2["p"][ci, :s_max],
        dev_q2["dp"][ci, :s_max],
        dev_q2["g_rel"][ci, :s_max],
        dev_q2["p_ref"][ci],
        dev_q2["pref_valid"][ci],
        dev_q2["macro"][ci, si],
        None,
    )
    h_base = base_out["h_base"]
    if model.arm == "M0":
        return {"knots": model.base.b3_head(h_base), "h_base": h_base}

    B = h_base.shape[0]
    R_hat: Optional[torch.Tensor] = None
    phys_seq_4: Optional[torch.Tensor] = None
    rm_m: Optional[torch.Tensor] = None
    pt_m: Optional[torch.Tensor] = None
    h_phys_agg: Optional[torch.Tensor] = None

    if model.use_phys:
        assert dev_phy is not None
        v_obs_s = dev_phy["v_obs"][ci, :s_max]
        i_c_s = dev_phy["i_c"][ci, :s_max]
        u_init_s = dev_phy["u_init"][ci, :s_max]
        pm_s = dev_phy["pm"][ci, :s_max]
        rm_s = dev_phy["rm"][ci, :s_max]
        causal_win = base_out["causal_win"]
        pt_m = pm_s & causal_win.unsqueeze(-1)
        rm_m = rm_s & causal_win

        R_hat = override_r_hat if override_r_hat is not None else model.phys_head(base_out["z_abs"])
        R_zero = torch.where(rm_m, R_hat, 0.0)
        n_ref = min(3, R_zero.shape[1])
        rm_ref = rm_m[:, :n_ref, :]
        r_ref_valid = rm_ref.any(dim=1)
        ref_cnt = rm_ref.to(R_hat.dtype).sum(dim=1).clamp_min(1.0)
        r_ref = torch.where(r_ref_valid, R_zero[:, :n_ref].sum(dim=1) / ref_cnt, 0.0)
        dR = torch.where(rm_m & r_ref_valid.unsqueeze(1), R_zero - r_ref.unsqueeze(1), 0.0)

        pt_f = pt_m.to(R_hat.dtype)
        pt_cnt = pt_f.sum(dim=-1).clamp_min(1.0)
        mean_i = (i_c_s * pt_f).sum(dim=-1) / pt_cnt
        pol_v = R_zero * mean_i
        v_res_mean = ((v_obs_s - (u_init_s + R_hat.unsqueeze(-1) * i_c_s)) * pt_f).sum(dim=-1) / pt_cnt

        raw_4 = torch.stack([R_zero, dR, pol_v, v_res_mean], dim=-1)
        std_4 = 5.0 * torch.tanh(
            (raw_4 - model.phys_med_16.view(1, 1, N_REGIONS, D_PHYS_CH))
            / (5.0 * model.phys_scale_16.view(1, 1, N_REGIONS, D_PHYS_CH))
        )
        std_4 = torch.where(rm_m.unsqueeze(-1), std_4, 0.0)
        dr_clean = torch.where(rm_m & r_ref_valid.unsqueeze(1), std_4[..., 1], 0.0)
        phys_seq_4 = torch.stack([std_4[..., 0], dr_clean, std_4[..., 2], std_4[..., 3]], dim=-1)
        h_phys_agg = model.phys_agg(phys_seq_4, rm_m, base_out["s_denom"])
        if close_phys_agg:
            h_phys_agg = torch.zeros_like(h_phys_agg)

    h_seq_mean: Optional[torch.Tensor] = None
    dt_telemetry: Optional[Dict[str, torch.Tensor]] = None

    if model.use_joint_seq:
        wm_c = base_out["wave_mask_s"]
        cm_c = base_out["cap_mask_s"]
        reg_parts = [
            base_out["seq_z"],
            base_out["dp_clean"].unsqueeze(-1),
            base_out["g_rel_clean"].unsqueeze(-1),
            wm_c.to(h_base.dtype).unsqueeze(-1),
            cm_c.to(h_base.dtype).unsqueeze(-1),
        ]
        cyc_phys_10: Optional[torch.Tensor] = None
        if model.use_phys:
            assert phys_seq_4 is not None and rm_m is not None
            reg_parts.extend([phys_seq_4, rm_m.to(h_base.dtype).unsqueeze(-1)])
            rm_chg = rm_m[:, :, :8].to(h_base.dtype)
            rm_dis = rm_m[:, :, 8:].to(h_base.dtype)
            chg_v = rm_m[:, :, :8].any(dim=-1).to(h_base.dtype)
            dis_v = rm_m[:, :, 8:].any(dim=-1).to(h_base.dtype)
            chg_m4 = (phys_seq_4[:, :, :8, :] * rm_chg.unsqueeze(-1)).sum(dim=2) / rm_chg.sum(dim=2, keepdim=True).clamp_min(1.0)
            dis_m4 = (phys_seq_4[:, :, 8:, :] * rm_dis.unsqueeze(-1)).sum(dim=2) / rm_dis.sum(dim=2, keepdim=True).clamp_min(1.0)
            cyc_phys_10 = torch.cat(
                [chg_m4 * chg_v.unsqueeze(-1), dis_m4 * dis_v.unsqueeze(-1), chg_v.unsqueeze(-1), dis_v.unsqueeze(-1)],
                dim=-1,
            )

        reg_in = torch.cat(reg_parts, dim=-1)
        reg_lat = torch.where(cm_c.unsqueeze(-1), model.joint_reg_proj(reg_in), 0.0)
        cyc_feat = reg_lat.reshape(B, s_max, D_JOINT_CYCLE)
        cyc_valid = cm_c.any(dim=-1)

        packed_j, packed_p, n_val_act, act_b, _ = PhyMambaNet._compact_pack_joint_cycles(cyc_feat, cyc_valid, cyc_phys_10)

        if perm_mid_seed is not None and act_b.numel() > 0:
            gen = torch.Generator(device="cpu").manual_seed(int(perm_mid_seed))
            packed_j = packed_j.clone()
            if packed_p is not None:
                packed_p = packed_p.clone()
            for ri in range(act_b.shape[0]):
                nv = int(n_val_act[ri].item())
                if nv >= 4:
                    p_idx = torch.randperm(nv - 2, generator=gen, device="cpu").to(packed_j.device) + 1
                    packed_j[ri, 1 : nv - 1] = packed_j[ri, p_idx]
                    if packed_p is not None:
                        packed_p[ri, 1 : nv - 1] = packed_p[ri, p_idx]

        h_seq_flat = torch.zeros((B, D_PHYS_STREAM), dtype=h_base.dtype, device=h_base.device)
        if act_b.numel() > 0:
            u_seq = model.joint_cyc_norm(model.joint_cyc_proj(packed_j))
            u_norm = model.seq_norm(u_seq)
            L_pack = u_seq.shape[1]
            valid_pack = torch.arange(L_pack, device=u_seq.device).unsqueeze(0) < n_val_act.unsqueeze(1)
            t_out, dt_delta = model.temporal_block(
                u_norm,
                packed_p,
                valid_pack,
                enable_phys_dt=(model.use_phys_dt and not disable_phys_dt),
            )
            u_upd = torch.where(valid_pack.unsqueeze(-1), u_seq + model.seq_drop(t_out), 0.0)
            h_mean = u_upd.sum(dim=1) / n_val_act.to(u_upd.dtype).clamp_min(1.0).unsqueeze(-1)
            h_seq_flat[act_b] = h_mean

            if model.arm == "M3" and (not disable_phys_dt) and packed_p is not None and dt_delta is not None:
                assert model.temporal_block.mamba2.dt_limit == (0.0, float("inf"))
                nh = model.temporal_block.mamba2.nheads
                dt_logits = model.temporal_block.mamba2.in_proj(u_norm)[..., -nh:]
                dt_bias = model.temporal_block.mamba2.dt_bias.view(1, 1, nh)
                dt_base = F.softplus(dt_logits + dt_bias)
                dt_mod = F.softplus(dt_logits + dt_delta + dt_bias)
                step_ratio = dt_mod / dt_base.clamp_min(1e-8)
                dt_telemetry = {
                    "act_b": act_b,
                    "valid_pack": valid_pack,
                    "dt_delta": dt_delta,
                    "step_ratio": step_ratio,
                }
        h_seq_mean = torch.zeros_like(h_seq_flat) if close_seq else h_seq_flat

    if close_all_added:
        h_fuse = torch.zeros_like(h_base)
    elif model.arm == "M1":
        h_fuse = model.delta_fuse(h_seq_mean)
    elif model.arm == "M2":
        h_fuse = model.delta_fuse(h_phys_agg)
    else:
        h_fuse = model.delta_fuse(torch.cat([h_seq_mean, h_phys_agg], dim=-1))

    knots = model.base.b3_head(h_base + h_fuse)
    return {
        "knots": knots,
        "h_base": h_base,
        "h_fuse": h_fuse,
        "h_seq_mean": h_seq_mean,
        "h_phys_agg": h_phys_agg,
        "R_hat": R_hat,
        "phys_seq_4": phys_seq_4,
        "rm_m": rm_m,
        "dt_telemetry": dt_telemetry,
    }


@torch.no_grad()
def _predict_full_val(
    model: PhyMambaNet,
    ev_q2: Dict[str, torch.Tensor],
    ev_ph: Optional[Dict[str, torch.Tensor]],
    M_B3_dev: torch.Tensor,
    n_ev: int,
    *,
    r_star_ev: Optional[torch.Tensor] = None,
    close_seq: bool = False,
    close_phys_agg: bool = False,
    close_all_added: bool = False,
    disable_phys_dt: bool = False,
    perm_mid_seed: Optional[int] = None,
) -> np.ndarray:
    deltas = np.zeros((n_ev, 4, MAX_TARGET_LEN), dtype=np.float32)
    ci_ev = torch.arange(n_ev, dtype=torch.long, device=M_B3_dev.device)
    for si_i, S in enumerate(PREFIX_GRID):
        si_ev = torch.full((n_ev,), si_i, dtype=torch.long, device=M_B3_dev.device)
        r_ov = r_star_ev[:, :S] if r_star_ev is not None else None
        out = _forward_audit_batch(
            model, ev_q2, ev_ph, ci_ev, si_ev, S,
            override_r_hat=r_ov,
            close_seq=close_seq,
            close_phys_agg=close_phys_agg,
            close_all_added=close_all_added,
            disable_phys_dt=disable_phys_dt,
            perm_mid_seed=perm_mid_seed,
        )
        deltas[:, si_i, :] = (out["knots"] @ M_B3_dev).cpu().numpy().astype(np.float32)
    return deltas


@torch.no_grad()
def _extract_rhat_and_phys4(
    model: PhyMambaNet,
    dev_q2: Dict[str, torch.Tensor],
    dev_phy: Dict[str, torch.Tensor],
    n_cells: int,
    override_r: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    bs = 64
    r_list, p4_list, hagg_list, rm_list = [], [], [], []
    for st in range(0, n_cells, bs):
        ed = min(st + bs, n_cells)
        ci = torch.arange(st, ed, dtype=torch.long, device=dev_q2["wave"].device)
        si = torch.full((ed - st,), 3, dtype=torch.long, device=dev_q2["wave"].device)
        r_ov = override_r[ci, :100] if override_r is not None else None
        out = _forward_audit_batch(model, dev_q2, dev_phy, ci, si, 100, override_r_hat=r_ov)
        r_list.append(out["R_hat"].cpu().numpy())
        p4_list.append(out["phys_seq_4"].cpu().numpy())
        hagg_list.append(out["h_phys_agg"].cpu().numpy())
        rm_list.append(out["rm_m"].cpu().numpy())
    return {
        "r_hat": np.concatenate(r_list, axis=0),     # [N, 100, 16]
        "phys_4": np.concatenate(p4_list, axis=0),   # [N, 100, 16, 4]
        "h_agg": np.concatenate(hagg_list, axis=0),  # [N, 32]
        "rm": np.concatenate(rm_list, axis=0),       # [N, 100, 16]
    }


def _cycle_median_r(r_mat: np.ndarray, rm_mat: np.ndarray) -> np.ndarray:
    """[N, 100, 16] -> [N, 100] NaN where no valid region."""
    n = r_mat.shape[0]
    out = np.full((n, 100), np.nan, dtype=np.float64)
    for i in range(n):
        for c in range(100):
            m = rm_mat[i, c]
            if np.any(m):
                out[i, c] = float(np.median(r_mat[i, c, m]))
    return out


def _pick_milestone(arr2d: np.ndarray, cell_i: int, m_target: int) -> float:
    if math.isfinite(arr2d[cell_i, m_target - 1]):
        return float(arr2d[cell_i, m_target - 1])
    for d in (1, 2):
        for c_cand in (m_target - d, m_target + d):
            if 1 <= c_cand <= 100 and math.isfinite(arr2d[cell_i, c_cand - 1]):
                return float(arr2d[cell_i, c_cand - 1])
    return float("nan")


def run_diagnostic_1(
    r_star_tr: np.ndarray,
    rm_tr: np.ndarray,
    r_star_val: np.ndarray,
    rm_val: np.ndarray,
    r_hat_cache: Dict[Tuple[str, int, str], np.ndarray],  # (arm, seed, split) -> [N, 100, 16]
    tr_meta: Dict[str, Any],
    va_meta: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Diagnostic 1: Physical signal fidelity & within-condition EOL Spearman (DQ-Corrected & Original)."""
    fid_rows: List[Dict[str, Any]] = []
    eol_rows: List[Dict[str, Any]] = []

    splits = {
        "train": (r_star_tr, rm_tr, tr_meta),
        "val": (r_star_val, rm_val, va_meta),
    }

    rstar_cyc_map = {
        sp: _cycle_median_r(rs, rm)
        for sp, (rs, rm, _) in splits.items()
    }

    # Precompute cycle-level predictions and 2-seed means for M2, M3, M4
    rcyc_preds: Dict[Tuple[str, str, str], np.ndarray] = {}  # (arm, seed_lbl, split) -> [N, 100]
    rreg_preds: Dict[Tuple[str, str, str], np.ndarray] = {}
    for arm in ("M2", "M3", "M4"):
        for sp in ("train", "val"):
            r42 = r_hat_cache[(arm, 42, sp)]
            r24 = r_hat_cache[(arm, 2024, sp)]
            rm = splits[sp][1]
            rreg_preds[(arm, "42", sp)] = r42
            rreg_preds[(arm, "2024", sp)] = r24
            rreg_preds[(arm, "MEAN_2SEED", sp)] = 0.5 * (r42 + r24)
            rcyc_preds[(arm, "42", sp)] = _cycle_median_r(r42, rm)
            rcyc_preds[(arm, "2024", sp)] = _cycle_median_r(r24, rm)
            rcyc_preds[(arm, "MEAN_2SEED", sp)] = 0.5 * (
                rcyc_preds[(arm, "42", sp)] + rcyc_preds[(arm, "2024", sp)]
            )

    # 1A. Signal fidelity table (absolute, demeaned within-cell, dR(3->25), dR(25->100), dR(3->100))
    for sp, (rs_reg, rm_reg, sp_m) in splits.items():
        rs_cyc = rstar_cyc_map[sp]
        dss = sp_m["dataset"]
        ds_list = ["ALL"] + sorted(set(dss))
        n_c = rs_cyc.shape[0]

        # Precompute R* increments & demeaned
        rs_mean_cell = np.nanmean(rs_cyc, axis=1, keepdims=True)
        rs_dm = rs_cyc - rs_mean_cell
        rs_m3 = np.array([_pick_milestone(rs_cyc, i, 3) for i in range(n_c)], dtype=np.float64)
        rs_m25 = np.array([_pick_milestone(rs_cyc, i, 25) for i in range(n_c)], dtype=np.float64)
        rs_m100 = np.array([_pick_milestone(rs_cyc, i, 100) for i in range(n_c)], dtype=np.float64)
        rs_d3_25 = rs_m25 - rs_m3
        rs_d25_100 = rs_m100 - rs_m25
        rs_d3_100 = rs_m100 - rs_m3

        for arm in ("M2", "M3", "M4"):
            for sd_lbl in ("42", "2024", "MEAN_2SEED"):
                rh_reg = rreg_preds[(arm, sd_lbl, sp)]
                rh_cyc = rcyc_preds[(arm, sd_lbl, sp)]
                rh_mean_cell = np.nanmean(rh_cyc, axis=1, keepdims=True)
                rh_dm = rh_cyc - rh_mean_cell
                rh_m3 = np.array([_pick_milestone(rh_cyc, i, 3) for i in range(n_c)], dtype=np.float64)
                rh_m25 = np.array([_pick_milestone(rh_cyc, i, 25) for i in range(n_c)], dtype=np.float64)
                rh_m100 = np.array([_pick_milestone(rh_cyc, i, 100) for i in range(n_c)], dtype=np.float64)
                rh_d3_25 = rh_m25 - rh_m3
                rh_d25_100 = rh_m100 - rh_m25
                rh_d3_100 = rh_m100 - rh_m3

                for ds in ds_list:
                    cm = np.ones(n_c, dtype=bool) if ds == "ALL" else np.array([d == ds for d in dss], dtype=bool)
                    # Region-level absolute
                    rm_sub = rm_reg[cm]
                    rs_v = rs_reg[cm][rm_sub].astype(np.float64)
                    rh_v = rh_reg[cm][rm_sub].astype(np.float64)
                    # Cycle-level absolute & demeaned
                    fin_cyc = np.isfinite(rs_cyc[cm]) & np.isfinite(rh_cyc[cm])
                    rs_c_v = rs_cyc[cm][fin_cyc]
                    rh_c_v = rh_cyc[cm][fin_cyc]
                    rs_dm_v = rs_dm[cm][fin_cyc]
                    rh_dm_v = rh_dm[cm][fin_cyc]

                    per_cell_r: List[float] = []
                    for ci in np.flatnonzero(cm):
                        mc = np.isfinite(rs_cyc[ci]) & np.isfinite(rh_cyc[ci])
                        if int(np.sum(mc)) >= 10:
                            pr = _safe_pearson(rh_cyc[ci, mc], rs_cyc[ci, mc])
                            if math.isfinite(pr):
                                per_cell_r.append(pr)

                    dm_std_ratio = (
                        float(np.std(rh_dm_v) / max(np.std(rs_dm_v), 1e-12))
                        if rs_dm_v.size >= 5
                        else float("nan")
                    )
                    dm_slope = (
                        float(np.cov(rh_dm_v, rs_dm_v)[0, 1] / max(np.var(rs_dm_v), 1e-12))
                        if rs_dm_v.size >= 5 and np.var(rs_dm_v) > 1e-12
                        else float("nan")
                    )

                    def _inc_stats(dh: np.ndarray, ds_r: np.ndarray) -> Dict[str, Any]:
                        m = np.isfinite(dh[cm]) & np.isfinite(ds_r[cm])
                        if int(np.sum(m)) < 3:
                            return {"n": int(np.sum(m)), "r": "", "rho": "", "dir_pct": "", "std_ratio": "", "med_abs_ratio": ""}
                        x = dh[cm][m]
                        y = ds_r[cm][m]
                        nz = np.abs(y) > 1e-8
                        dir_pct = round(float(np.mean(np.sign(x[nz]) == np.sign(y[nz])) * 100.0), 2) if np.any(nz) else ""
                        st_rat = round(float(np.std(x) / max(np.std(y), 1e-12)), 4) if np.std(y) > 1e-12 else ""
                        med_y = float(np.median(np.abs(y)))
                        med_rat = round(float(np.median(np.abs(x)) / max(med_y, 1e-12)), 4) if med_y > 1e-12 else ""
                        pr_v = _safe_pearson(x, y)
                        sp_v = _safe_spearman(x, y)
                        return {
                            "n": int(np.sum(m)),
                            "r": round(pr_v, 4) if math.isfinite(pr_v) else "",
                            "rho": round(sp_v, 4) if math.isfinite(sp_v) else "",
                            "dir_pct": dir_pct,
                            "std_ratio": st_rat,
                            "med_abs_ratio": med_rat,
                        }

                    s3_25 = _inc_stats(rh_d3_25, rs_d3_25)
                    s25_100 = _inc_stats(rh_d25_100, rs_d25_100)
                    s3_100 = _inc_stats(rh_d3_100, rs_d3_100)

                    fid_rows.append({
                        "split": sp,
                        "arm": arm,
                        "seed": sd_lbl,
                        "dataset": ds,
                        "n_cells": int(np.sum(cm)),
                        "reg_abs_pearson": round(_safe_pearson(rh_v, rs_v), 4) if math.isfinite(_safe_pearson(rh_v, rs_v)) else "",
                        "reg_abs_spearman": round(_safe_spearman(rh_v, rs_v), 4) if math.isfinite(_safe_spearman(rh_v, rs_v)) else "",
                        "reg_abs_mae_vc": round(float(np.mean(np.abs(rh_v - rs_v))), 5) if rh_v.size > 0 else "",
                        "cyc_abs_pearson": round(_safe_pearson(rh_c_v, rs_c_v), 4) if math.isfinite(_safe_pearson(rh_c_v, rs_c_v)) else "",
                        "cyc_abs_std_ratio": round(float(np.std(rh_c_v) / max(np.std(rs_c_v), 1e-12)), 4) if np.std(rs_c_v) > 1e-12 else "",
                        "dm_pooled_pearson": round(_safe_pearson(rh_dm_v, rs_dm_v), 4) if math.isfinite(_safe_pearson(rh_dm_v, rs_dm_v)) else "",
                        "dm_pooled_spearman": round(_safe_spearman(rh_dm_v, rs_dm_v), 4) if math.isfinite(_safe_spearman(rh_dm_v, rs_dm_v)) else "",
                        "dm_per_cell_mean_r": round(float(np.mean(per_cell_r)), 4) if per_cell_r else "",
                        "dm_amp_std_ratio": round(dm_std_ratio, 4) if math.isfinite(dm_std_ratio) else "",
                        "dm_amp_slope": round(dm_slope, 4) if math.isfinite(dm_slope) else "",
                        "dR_3_25_pearson": s3_25["r"],
                        "dR_3_25_spearman": s3_25["rho"],
                        "dR_3_25_dir_agree_pct": s3_25["dir_pct"],
                        "dR_3_25_amp_std_ratio": s3_25["std_ratio"],
                        "dR_3_25_amp_med_ratio": s3_25["med_abs_ratio"],
                        "dR_25_100_pearson": s25_100["r"],
                        "dR_25_100_spearman": s25_100["rho"],
                        "dR_25_100_dir_agree_pct": s25_100["dir_pct"],
                        "dR_25_100_amp_std_ratio": s25_100["std_ratio"],
                        "dR_25_100_amp_med_ratio": s25_100["med_abs_ratio"],
                        "dR_3_100_pearson": s3_100["r"],
                        "dR_3_100_spearman": s3_100["rho"],
                        "dR_3_100_dir_agree_pct": s3_100["dir_pct"],
                        "dR_3_100_amp_std_ratio": s3_100["std_ratio"],
                        "dR_3_100_amp_med_ratio": s3_100["med_abs_ratio"],
                    })

    # 1B. Within-condition & per-dataset EOL Spearman under DQ-Corrected (rc_dq, post_gap_dq) vs Original EOL
    for sp, (_, _, sp_m) in splits.items():
        dss = sp_m["dataset"]
        conds = sp_m["aging_condition_id"]
        n_c = len(dss)
        calibers = [
            ("DQ_Corrected_Strict", sp_m["eol_dq"], ~sp_m["rc_dq"]),
            ("DQ_Corrected_PostGap", sp_m["eol_post_gap_dq"], (~sp_m["rc_dq"]) | sp_m["is_abn_term"]),
            ("Original_V10", sp_m["eol_orig"], ~sp_m["rc_orig"]),
        ]
        sources = [("R_star_OLS", "NA", rstar_cyc_map[sp])]
        for arm in ("M2", "M3", "M4"):
            for sd_lbl in ("42", "2024", "MEAN_2SEED"):
                sources.append((arm, sd_lbl, rcyc_preds[(arm, sd_lbl, sp)]))

        for cal_name, eol_vec, true_mask in calibers:
            eol_f = eol_vec.astype(np.float64)
            # Determine within-condition groups >= 5 True-EOL cells
            cond_ids_ge5 = []
            for cid in sorted(set(int(c) for c in conds[true_mask])):
                if int(np.sum(true_mask & (conds == cid))) >= 5:
                    cond_ids_ge5.append(cid)

            for src_name, sd_lbl, r_cyc in sources:
                m3_v = np.array([_pick_milestone(r_cyc, i, 3) for i in range(n_c)], dtype=np.float64)
                m25_v = np.array([_pick_milestone(r_cyc, i, 25) for i in range(n_c)], dtype=np.float64)
                m100_v = np.array([_pick_milestone(r_cyc, i, 100) for i in range(n_c)], dtype=np.float64)
                feats = {
                    "dR_3_100": m100_v - m3_v,
                    "dR_25_100": m100_v - m25_v,
                    "dR_3_25": m25_v - m3_v,
                    "R_100": m100_v,
                }

                # Within-condition macro & weighted mean on train/val
                if cond_ids_ge5:
                    row_wc: Dict[str, Any] = {
                        "split": sp,
                        "eol_caliber": cal_name,
                        "scope": f"WITHIN_COND_GE5 ({len(cond_ids_ge5)} conds)",
                        "source": src_name,
                        "seed": sd_lbl,
                        "n_true_eol": int(sum(int(np.sum(true_mask & (conds == cid))) for cid in cond_ids_ge5)),
                    }
                    for fname, fvec in feats.items():
                        rhos, wts = [], []
                        for cid in cond_ids_ge5:
                            mc = true_mask & (conds == cid) & np.isfinite(fvec)
                            if int(np.sum(mc)) >= 5:
                                sr = _safe_spearman(fvec[mc], eol_f[mc])
                                if math.isfinite(sr):
                                    rhos.append(sr)
                                    wts.append(int(np.sum(mc)))
                        row_wc[f"{fname}_macro_rho"] = round(float(np.mean(rhos)), 4) if rhos else ""
                        row_wc[f"{fname}_weighted_rho"] = round(float(np.average(rhos, weights=wts)), 4) if rhos else ""
                    eol_rows.append(row_wc)

                # Per-dataset + ALL True-EOL
                for ds in ["ALL"] + sorted(set(dss)):
                    cm = np.ones(n_c, dtype=bool) if ds == "ALL" else np.array([d == ds for d in dss], dtype=bool)
                    tm = cm & true_mask
                    row_ds: Dict[str, Any] = {
                        "split": sp,
                        "eol_caliber": cal_name,
                        "scope": f"DATASET_{ds}",
                        "source": src_name,
                        "seed": sd_lbl,
                        "n_true_eol": int(np.sum(tm)),
                    }
                    for fname, fvec in feats.items():
                        sr = _safe_spearman(fvec[tm], eol_f[tm]) if int(np.sum(tm)) >= 5 else float("nan")
                        row_ds[f"{fname}_macro_rho"] = round(sr, 4) if math.isfinite(sr) else ""
                        row_ds[f"{fname}_weighted_rho"] = ""
                    eol_rows.append(row_ds)

    return fid_rows, eol_rows


def _eval_and_rows(
    label: str,
    intervention_note: str,
    preds_by_seed: Dict[int, np.ndarray],
    val_split: Dict[str, Any],
    a_va: np.ndarray,
    val_ds_names: List[str],
) -> List[Dict[str, Any]]:
    ev = evaluate_predictions_full(preds_by_seed, val_split, a_va)
    rows: List[Dict[str, Any]] = []
    for sd_lbl, p_ev, m_ev in (
        ("42", ev["pooled_by_seed"][42], ev["mae_pooled_by_seed"][42]),
        ("2024", ev["pooled_by_seed"][2024], ev["mae_pooled_by_seed"][2024]),
        ("MEAN_2SEED", ev["pooled_mean"], ev["mae_mean"]),
    ):
        ov = p_ev["overall"]
        mc = summarize_dataset_equal(p_ev)
        rows.append({
            "variant": label,
            "note": intervention_note,
            "seed": sd_lbl,
            "dataset": "ALL",
            "n_cells": ov["n_valid_cells"],
            "point_mae": round(m_ev["point_mae"], 6),
            "cell_mae": round(m_ev["cell_mae"], 6),
            "point_mape_pct": round(ov["point_mape_pct"], 5),
            "cell_mape_pct": round(ov["cell_mape_pct"], 5),
            "point_change_mse": round(ov["point_change_mse"], 7),
            "cell_change_mse": round(ov["cell_change_mse"], 7),
            "ds_macro_cell_chg_mse": round(mc["macro_ds_cell_chg_mse"], 7),
        })
    for ds in val_ds_names:
        d_p = ev["pooled_mean"]["by_dataset"][ds]
        d_m = ev["mae_mean"]["by_dataset"][ds]
        rows.append({
            "variant": label,
            "note": intervention_note,
            "seed": "MEAN_2SEED",
            "dataset": ds,
            "n_cells": d_p["n_cells"],
            "point_mae": round(d_m["point_mae"], 6),
            "cell_mae": round(d_m["cell_mae"], 6),
            "point_mape_pct": round(d_p["point_mape_pct"], 5),
            "cell_mape_pct": round(d_p["cell_mape_pct"], 5),
            "point_change_mse": round(d_p["point_change_mse"], 7),
            "cell_change_mse": round(d_p["cell_change_mse"], 7),
            "ds_macro_cell_chg_mse": "",
        })
    return rows


def run_diagnostic_2(
    models: Dict[Tuple[str, int], PhyMambaNet],
    ev_q2: Dict[str, torch.Tensor],
    ev_ph: Dict[str, torch.Tensor],
    r_star_ev_t: torch.Tensor,
    M_B3_dev: torch.Tensor,
    val_split: Dict[str, Any],
    a_va: np.ndarray,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Diagnostic 2: Frozen analytical R* substitution (R_hat -> R* on M2, M3, M4 VAL_183)."""
    val_dss = list(val_split["dataset"])
    val_ds_names = sorted(set(val_dss))
    n_ev = len(val_dss)
    sub_rows: List[Dict[str, Any]] = []
    shift_rows: List[Dict[str, Any]] = []

    for arm in ("M2", "M3", "M4"):
        orig_preds: Dict[int, np.ndarray] = {}
        rstar_preds: Dict[int, np.ndarray] = {}
        for sd in SEEDS:
            m = models[(arm, sd)]
            orig_preds[sd] = _predict_full_val(m, ev_q2, ev_ph, M_B3_dev, n_ev)
            rstar_preds[sd] = _predict_full_val(m, ev_q2, ev_ph, M_B3_dev, n_ev, r_star_ev=r_star_ev_t)

            f_orig = _extract_rhat_and_phys4(m, ev_q2, ev_ph, n_ev, override_r=None)
            f_rstar = _extract_rhat_and_phys4(m, ev_q2, ev_ph, n_ev, override_r=r_star_ev_t)
            rm = f_orig["rm"]

            for ds in ["ALL"] + val_ds_names:
                cm = np.ones(n_ev, dtype=bool) if ds == "ALL" else np.array([d == ds for d in val_dss], dtype=bool)
                m_sub = rm[cm]
                p_o = f_orig["phys_4"][cm][m_sub].astype(np.float64)
                p_r = f_rstar["phys_4"][cm][m_sub].astype(np.float64)
                h_o = f_orig["h_agg"][cm].astype(np.float64)
                h_r = f_rstar["h_agg"][cm].astype(np.float64)
                row_s: Dict[str, Any] = {
                    "arm": arm,
                    "seed": sd,
                    "dataset": ds,
                    "n_cells": int(np.sum(cm)),
                    "h_phys_agg_rel_l2_shift": round(
                        float(np.linalg.norm(h_r - h_o) / max(np.linalg.norm(h_o), 1e-12)), 4
                    ),
                    "h_phys_agg_cos": round(
                        float(np.sum(h_o * h_r) / max(np.linalg.norm(h_o) * np.linalg.norm(h_r), 1e-12)), 4
                    ),
                }
                for ch_i, ch_nm in enumerate(("ch0_R", "ch1_dR", "ch2_Ri", "ch3_vres")):
                    xo = p_o[:, ch_i]
                    xr = p_r[:, ch_i]
                    row_s[f"{ch_nm}_orig_mean"] = round(float(np.mean(xo)), 4)
                    row_s[f"{ch_nm}_orig_std"] = round(float(np.std(xo)), 4)
                    row_s[f"{ch_nm}_rstar_mean"] = round(float(np.mean(xr)), 4)
                    row_s[f"{ch_nm}_rstar_std"] = round(float(np.std(xr)), 4)
                    row_s[f"{ch_nm}_mae_shift"] = round(float(np.mean(np.abs(xr - xo))), 4)
                shift_rows.append(row_s)

        sub_rows.extend(_eval_and_rows(f"{arm}_orig_Rhat", "Frozen checkpoint with neural R_hat", orig_preds, val_split, a_va, val_ds_names))
        sub_rows.extend(_eval_and_rows(f"{arm}_frozen_Rstar_sub", "Frozen-model input intervention (R_hat->R*, NOT retrained)", rstar_preds, val_split, a_va, val_ds_names))

    return sub_rows, shift_rows


def _precompute_exact_change_eval_structs(val_split: Dict[str, Any]) -> Dict[str, Any]:
    """Precompute exact unweighted future change targets and convex weights matching CellChg & PtChg MSE."""
    y_all = val_split["soh_target"].numpy().astype(np.float64)
    lv_all = val_split["soh_label_valid"].numpy()
    eol_all = val_split["eol_cycle_number"].numpy()
    n_cells = len(val_split["file_name"])
    dss = list(val_split["dataset"])

    targets: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}  # (i, si) -> (h_idx, y_change_true)
    cell_valid_S_cnt = np.zeros(n_cells, dtype=np.int64)
    for i in range(n_cells):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        for si, S in enumerate(PREFIX_GRID):
            if not bool(lv_all[i, S - 1]):
                continue
            fut_c = vc[vc > S]
            if len(fut_c) == 0:
                continue
            h_idx = fut_c - S - 1
            y_chg = y_all[i, fut_c - 1] - float(y_all[i, S - 1])
            targets[(i, si)] = (h_idx, y_chg)
            cell_valid_S_cnt[i] += 1

    return {
        "n_cells": n_cells,
        "datasets": dss,
        "targets": targets,
        "cell_valid_S_cnt": cell_valid_S_cnt,
    }


def _exact_mse_decomp_pair(
    d_full: np.ndarray,  # [N, 4, 5000]
    d_ref: np.ndarray,   # [N, 4, 5000]
    ev_struct: Dict[str, Any],
    cell_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute exact pre-clipping MSE(full) - MSE(ref) = 2E[e_ref * r] + E[r^2] for BOTH CellChg & PtChg."""
    targets = ev_struct["targets"]
    cell_S_cnt = ev_struct["cell_valid_S_cnt"]
    valid_cells = cell_mask & (cell_S_cnt > 0)
    n_vc = int(np.sum(valid_cells))

    # PtChg accumulators (sum over all valid points)
    pt_tot_pts = 0
    pt_mse_full_sum = 0.0
    pt_mse_ref_sum = 0.0
    pt_cross_sum = 0.0
    pt_r2_sum = 0.0

    # CellChg accumulators (convex sum weighted by 1 / (n_vc * cell_S_cnt[i] * len(fut_c)))
    c_mse_full = 0.0
    c_mse_ref = 0.0
    c_cross = 0.0
    c_r2 = 0.0
    # Numerator for corr(e_ref, r) under cell weight
    c_e2 = 0.0
    c_er = 0.0
    c_em = 0.0
    c_rm = 0.0

    for i in np.flatnonzero(valid_cells):
        s_cnt = int(cell_S_cnt[i])
        for si in range(4):
            key = (int(i), si)
            if key not in targets:
                continue
            h_idx, y_chg = targets[key]
            m_len = int(h_idx.size)
            e_f = d_full[i, si, h_idx].astype(np.float64) - y_chg
            e_r = d_ref[i, si, h_idx].astype(np.float64) - y_chg
            r = e_f - e_r

            pt_tot_pts += m_len
            pt_mse_full_sum += float(np.sum(e_f * e_f))
            pt_mse_ref_sum += float(np.sum(e_r * e_r))
            pt_cross_sum += float(np.sum(2.0 * e_r * r))
            pt_r2_sum += float(np.sum(r * r))

            w = 1.0 / (float(n_vc) * float(s_cnt) * float(m_len))
            c_mse_full += w * float(np.sum(e_f * e_f))
            c_mse_ref += w * float(np.sum(e_r * e_r))
            c_cross += w * float(np.sum(2.0 * e_r * r))
            c_r2 += w * float(np.sum(r * r))
            c_e2 += w * float(np.sum(e_r * e_r))
            c_er += w * float(np.sum(e_r * r))
            c_em += w * float(np.sum(e_r))
            c_rm += w * float(np.sum(r))

    pt_mse_full = pt_mse_full_sum / max(pt_tot_pts, 1)
    pt_mse_ref = pt_mse_ref_sum / max(pt_tot_pts, 1)
    pt_cross = pt_cross_sum / max(pt_tot_pts, 1)
    pt_r2 = pt_r2_sum / max(pt_tot_pts, 1)
    assert abs((pt_mse_full - pt_mse_ref) - (pt_cross + pt_r2)) < 1e-10
    assert abs((c_mse_full - c_mse_ref) - (c_cross + c_r2)) < 1e-10

    cov_er = c_er - c_em * c_rm
    var_e = max(c_e2 - c_em * c_em, 0.0)
    var_r = max(c_r2 - c_rm * c_rm, 0.0)
    corr_er = float(cov_er / math.sqrt(var_e * var_r)) if (var_e > 1e-16 and var_r > 1e-16) else float("nan")

    return {
        "n_cells": n_vc,
        "cell_mse_full": c_mse_full,
        "cell_mse_ref": c_mse_ref,
        "cell_delta_mse": c_mse_full - c_mse_ref,
        "cell_2e_r": c_cross,
        "cell_r2": c_r2,
        "cell_rms_r": math.sqrt(max(c_r2, 0.0)),
        "cell_corr_er": corr_er,
        "pt_mse_full": pt_mse_full,
        "pt_mse_ref": pt_mse_ref,
        "pt_delta_mse": pt_mse_full - pt_mse_ref,
        "pt_2e_r": pt_cross,
        "pt_r2": pt_r2,
        "pt_rms_r": math.sqrt(max(pt_r2, 0.0)),
    }


def run_diagnostic_3(
    models: Dict[Tuple[str, int], PhyMambaNet],
    ev_q2: Dict[str, torch.Tensor],
    ev_ph: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    val_split: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Diagnostic 3: Exact pre-clipping decomposition separating base-stream drift & added branches."""
    ev_struct = _precompute_exact_change_eval_structs(val_split)
    val_dss = ev_struct["datasets"]
    n_ev = ev_struct["n_cells"]
    ds_scopes = ["ALL"] + sorted(set(val_dss))

    # Precompute all predictions needed per (arm, seed)
    pred_cache: Dict[Tuple[str, int, str], np.ndarray] = {}
    for sd in SEEDS:
        pred_cache[("M0", sd, "full")] = _predict_full_val(models[("M0", sd)], ev_q2, None, M_B3_dev, n_ev)
        for arm in ("M1", "M2", "M3", "M4"):
            m = models[(arm, sd)]
            ph = ev_ph if m.use_phys else None
            pred_cache[(arm, sd, "full")] = _predict_full_val(m, ev_q2, ph, M_B3_dev, n_ev)
            pred_cache[(arm, sd, "base_only")] = _predict_full_val(m, ev_q2, ph, M_B3_dev, n_ev, close_all_added=True)
            if arm in ("M1", "M3", "M4"):
                pred_cache[(arm, sd, "no_seq")] = _predict_full_val(m, ev_q2, ph, M_B3_dev, n_ev, close_seq=True)
            if arm in ("M2", "M3", "M4"):
                pred_cache[(arm, sd, "no_phys_agg")] = _predict_full_val(m, ev_q2, ph, M_B3_dev, n_ev, close_phys_agg=True)

    rows: List[Dict[str, Any]] = []
    for ds in ds_scopes:
        cm = np.ones(n_ev, dtype=bool) if ds == "ALL" else np.array([d == ds for d in val_dss], dtype=bool)
        for arm in ("M1", "M2", "M3", "M4"):
            comps: List[Tuple[str, str, str]] = [
                ("total_added (full vs base_only)", "full", "base_only"),
                ("joint_base_drift (base_only vs M0)", "base_only", "M0"),
                ("net_vs_M0 (full vs M0)", "full", "M0"),
            ]
            if arm in ("M1", "M3", "M4"):
                comps.append(("marginal_seq (full vs no_seq)", "full", "no_seq"))
            if arm in ("M2", "M3", "M4"):
                comps.append(("marginal_phys_agg (full vs no_phys_agg)", "full", "no_phys_agg"))

            for comp_nm, k_f, k_r in comps:
                sd_res: Dict[int, Dict[str, float]] = {}
                for sd in SEEDS:
                    df = pred_cache[(arm, sd, k_f)]
                    dr = pred_cache[("M0", sd, "full")] if k_r == "M0" else pred_cache[(arm, sd, k_r)]
                    sd_res[sd] = _exact_mse_decomp_pair(df, dr, ev_struct, cm)

                for sd_lbl in ("42", "2024", "MEAN_2SEED"):
                    if sd_lbl == "MEAN_2SEED":
                        d = {k: 0.5 * (sd_res[42][k] + sd_res[2024][k]) for k in sd_res[42]}
                        d["n_cells"] = sd_res[42]["n_cells"]
                    else:
                        d = sd_res[int(sd_lbl)]
                    rows.append({
                        "arm": arm,
                        "seed": sd_lbl,
                        "dataset": ds,
                        "n_cells": int(d["n_cells"]),
                        "component": comp_nm,
                        "cell_mse_full": round(d["cell_mse_full"], 7),
                        "cell_mse_ref": round(d["cell_mse_ref"], 7),
                        "cell_delta_mse": round(d["cell_delta_mse"], 7),
                        "cell_2E_er": round(d["cell_2e_r"], 7),
                        "cell_E_r2": round(d["cell_r2"], 7),
                        "cell_rms_r": round(d["cell_rms_r"], 6),
                        "cell_corr_er": round(d["cell_corr_er"], 4) if math.isfinite(d["cell_corr_er"]) else "",
                        "pt_mse_full": round(d["pt_mse_full"], 7),
                        "pt_mse_ref": round(d["pt_mse_ref"], 7),
                        "pt_delta_mse": round(d["pt_delta_mse"], 7),
                        "pt_2E_er": round(d["pt_2e_r"], 7),
                        "pt_E_r2": round(d["pt_r2"], 7),
                        "pt_rms_r": round(d["pt_rms_r"], 6),
                    })
    return rows


def run_diagnostic_4(
    models: Dict[Tuple[str, int], PhyMambaNet],
    ev_q2: Dict[str, torch.Tensor],
    ev_ph: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    val_split: Dict[str, Any],
    a_va: np.ndarray,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Diagnostic 4: Corrected 5-perm mean+-std (zero Jensen bias) + Softplus dt step ratios & rep/pred shifts."""
    val_dss = list(val_split["dataset"])
    val_ds_names = sorted(set(val_dss))
    n_ev = len(val_dss)
    perm_seeds = (101, 102, 103, 104, 105)

    # 4A. Evaluate each seed and EACH permutation SEPARATELY before averaging metrics!
    base_by_sd: Dict[int, np.ndarray] = {}
    nodt_by_sd: Dict[int, np.ndarray] = {}
    perm_ev_by_sd_k: Dict[Tuple[int, int], Dict[str, Any]] = {}
    ens_perm_by_sd: Dict[int, np.ndarray] = {}
    base_ev_by_sd: Dict[int, Dict[str, Any]] = {}
    nodt_ev_by_sd: Dict[int, Dict[str, Any]] = {}

    for sd in SEEDS:
        m3 = models[("M3", sd)]
        p_base = _predict_full_val(m3, ev_q2, ev_ph, M_B3_dev, n_ev)
        p_nodt = _predict_full_val(m3, ev_q2, ev_ph, M_B3_dev, n_ev, disable_phys_dt=True)
        base_by_sd[sd] = p_base
        nodt_by_sd[sd] = p_nodt

        ev_b = evaluate_predictions_full({42: p_base, 2024: p_base}, val_split, a_va)["pooled_mean"]
        ev_nd = evaluate_predictions_full({42: p_nodt, 2024: p_nodt}, val_split, a_va)["pooled_mean"]
        base_ev_by_sd[sd] = ev_b
        nodt_ev_by_sd[sd] = ev_nd

        p_ks: List[np.ndarray] = []
        for pk in perm_seeds:
            p_k = _predict_full_val(m3, ev_q2, ev_ph, M_B3_dev, n_ev, perm_mid_seed=pk)
            p_ks.append(p_k)
            perm_ev_by_sd_k[(sd, pk)] = evaluate_predictions_full({42: p_k, 2024: p_k}, val_split, a_va)["pooled_mean"]
        ens_perm_by_sd[sd] = np.mean(np.stack(p_ks, axis=0), axis=0).astype(np.float32)

    ens_ev_all = evaluate_predictions_full(ens_perm_by_sd, val_split, a_va)
    base_ev_all = evaluate_predictions_full(base_by_sd, val_split, a_va)
    nodt_ev_all = evaluate_predictions_full(nodt_by_sd, val_split, a_va)

    order_rows: List[Dict[str, Any]] = []
    for ds in ["ALL"] + val_ds_names:
        def _get_m(ev_obj: Dict[str, Any], key: str) -> float:
            return float(ev_obj["overall"][key]) if ds == "ALL" else float(ev_obj["by_dataset"][ds][key])

        for sd_lbl in ("42", "2024", "MEAN_2SEED"):
            if sd_lbl == "MEAN_2SEED":
                b_cell = _get_m(base_ev_all["pooled_mean"], "cell_change_mse")
                b_pt = _get_m(base_ev_all["pooled_mean"], "point_change_mse")
                b_mape = _get_m(base_ev_all["pooled_mean"], "point_mape_pct")
                nd_cell = _get_m(nodt_ev_all["pooled_mean"], "cell_change_mse")
                nd_pt = _get_m(nodt_ev_all["pooled_mean"], "point_change_mse")
                nd_mape = _get_m(nodt_ev_all["pooled_mean"], "point_mape_pct")
                en_cell = _get_m(ens_ev_all["pooled_mean"], "cell_change_mse")
                en_pt = _get_m(ens_ev_all["pooled_mean"], "point_change_mse")
                en_mape = _get_m(ens_ev_all["pooled_mean"], "point_mape_pct")

                # Average 2-seed metric for each permutation k separately, then mean +- std over k=1..5!
                k_cells = [0.5 * (_get_m(perm_ev_by_sd_k[(42, pk)], "cell_change_mse") + _get_m(perm_ev_by_sd_k[(2024, pk)], "cell_change_mse")) for pk in perm_seeds]
                k_pts = [0.5 * (_get_m(perm_ev_by_sd_k[(42, pk)], "point_change_mse") + _get_m(perm_ev_by_sd_k[(2024, pk)], "point_change_mse")) for pk in perm_seeds]
                k_mapes = [0.5 * (_get_m(perm_ev_by_sd_k[(42, pk)], "point_mape_pct") + _get_m(perm_ev_by_sd_k[(2024, pk)], "point_mape_pct")) for pk in perm_seeds]
            else:
                sd_i = int(sd_lbl)
                b_cell = _get_m(base_ev_by_sd[sd_i], "cell_change_mse")
                b_pt = _get_m(base_ev_by_sd[sd_i], "point_change_mse")
                b_mape = _get_m(base_ev_by_sd[sd_i], "point_mape_pct")
                nd_cell = _get_m(nodt_ev_by_sd[sd_i], "cell_change_mse")
                nd_pt = _get_m(nodt_ev_by_sd[sd_i], "point_change_mse")
                nd_mape = _get_m(nodt_ev_by_sd[sd_i], "point_mape_pct")
                en_cell = _get_m(ens_ev_all["pooled_by_seed"][sd_i], "cell_change_mse")
                en_pt = _get_m(ens_ev_all["pooled_by_seed"][sd_i], "point_change_mse")
                en_mape = _get_m(ens_ev_all["pooled_by_seed"][sd_i], "point_mape_pct")

                k_cells = [_get_m(perm_ev_by_sd_k[(sd_i, pk)], "cell_change_mse") for pk in perm_seeds]
                k_pts = [_get_m(perm_ev_by_sd_k[(sd_i, pk)], "point_change_mse") for pk in perm_seeds]
                k_mapes = [_get_m(perm_ev_by_sd_k[(sd_i, pk)], "point_mape_pct") for pk in perm_seeds]

            p_cell_m, p_cell_s = float(np.mean(k_cells)), float(np.std(k_cells))
            p_pt_m, p_pt_s = float(np.mean(k_pts)), float(np.std(k_pts))
            p_mape_m, p_mape_s = float(np.mean(k_mapes)), float(np.std(k_mapes))
            jensen_gap = p_cell_m - en_cell

            order_rows.append({
                "seed": sd_lbl,
                "dataset": ds,
                "m3_ordered_cell_chg": round(b_cell, 7),
                "m3_no_phys_dt_cell_chg": round(nd_cell, 7),
                "perm5_corrected_mean_cell_chg": round(p_cell_m, 7),
                "perm5_corrected_std_cell_chg": round(p_cell_s, 7),
                "perm5_jensen_ens_pred_cell_chg": round(en_cell, 7),
                "jensen_bias_cell_chg": round(jensen_gap, 7),
                "delta_perm_minus_ordered_cell_chg": round(p_cell_m - b_cell, 7),
                "m3_ordered_pt_chg": round(b_pt, 7),
                "m3_no_phys_dt_pt_chg": round(nd_pt, 7),
                "perm5_corrected_mean_pt_chg": round(p_pt_m, 7),
                "perm5_corrected_std_pt_chg": round(p_pt_s, 7),
                "m3_ordered_pt_mape": round(b_mape, 5),
                "m3_no_phys_dt_pt_mape": round(nd_mape, 5),
                "perm5_corrected_mean_pt_mape": round(p_mape_m, 5),
                "perm5_corrected_std_pt_mape": round(p_mape_s, 5),
            })

    # 4B. Actual Softplus physical dt step-size ratios & representation/prediction shifts (S=100 VAL_183)
    dt_rows: List[Dict[str, Any]] = []
    ci_ev = torch.arange(n_ev, dtype=torch.long, device=M_B3_dev.device)
    si_100 = torch.full((n_ev,), 3, dtype=torch.long, device=M_B3_dev.device)

    for sd in SEEDS:
        m3 = models[("M3", sd)]
        with torch.no_grad():
            o_on = _forward_audit_batch(m3, ev_q2, ev_ph, ci_ev, si_100, 100, disable_phys_dt=False)
            o_off = _forward_audit_batch(m3, ev_q2, ev_ph, ci_ev, si_100, 100, disable_phys_dt=True)

            tel = o_on["dt_telemetry"]
            act_b = tel["act_b"].cpu().numpy()
            vp = tel["valid_pack"].cpu().numpy()  # [N_act, L]
            sr = tel["step_ratio"].cpu().numpy()  # [N_act, L, 2]
            dd = tel["dt_delta"].cpu().numpy()    # [N_act, L, 2]

            # Map act_b -> dataset
            act_ds = np.array([val_dss[int(i)] for i in act_b])

            h_on = o_on["h_seq_mean"].cpu().numpy()
            h_off = o_off["h_seq_mean"].cpu().numpy()
            f_on = o_on["h_fuse"].cpu().numpy()
            f_off = o_off["h_fuse"].cpu().numpy()
            hb = o_on["h_base"].cpu().numpy()

        # Prediction diff across all S=10..100 for RMS/max shift
        p_on = base_by_sd[sd]
        p_off = nodt_by_sd[sd]

        for ds in ["ALL"] + val_ds_names:
            cm_ev = np.ones(n_ev, dtype=bool) if ds == "ALL" else np.array([d == ds for d in val_dss], dtype=bool)
            cm_act = np.ones(act_ds.size, dtype=bool) if ds == "ALL" else (act_ds == ds)

            vp_ds = vp[cm_act]
            sr_ds = sr[cm_act][vp_ds]  # [N_pts, 2]
            dd_ds = dd[cm_act][vp_ds]  # [N_pts, 2]

            # Representation shifts
            dh_seq = h_on[cm_ev] - h_off[cm_ev]
            seq_l2 = float(np.mean(np.linalg.norm(dh_seq, axis=-1)))
            seq_rel = float(np.linalg.norm(dh_seq) / max(np.linalg.norm(h_off[cm_ev]), 1e-12))
            seq_cos = float(
                np.sum(h_on[cm_ev] * h_off[cm_ev])
                / max(np.linalg.norm(h_on[cm_ev]) * np.linalg.norm(h_off[cm_ev]), 1e-12)
            )
            fuse_rel = float(np.linalg.norm(f_on[cm_ev] - f_off[cm_ev]) / max(np.linalg.norm(hb[cm_ev]), 1e-12))

            pdiff = p_on[cm_ev] - p_off[cm_ev]
            pred_rms = float(np.sqrt(np.mean(pdiff ** 2)))
            pred_max = float(np.max(np.abs(pdiff)))

            for head_lbl, col_idx in (("ALL_HEADS", None), ("head0", 0), ("head1", 1)):
                if col_idx is not None and ds != "ALL":
                    continue
                sr_vec = sr_ds.reshape(-1) if col_idx is None else sr_ds[:, col_idx]
                dd_vec = dd_ds.reshape(-1) if col_idx is None else dd_ds[:, col_idx]
                dt_rows.append({
                    "seed": sd,
                    "dataset": ds,
                    "head": head_lbl,
                    "n_cells": int(np.sum(cm_ev)),
                    "n_valid_steps": int(np.sum(vp_ds)),
                    "step_ratio_mean": round(float(np.mean(sr_vec)), 5),
                    "step_ratio_std": round(float(np.std(sr_vec)), 5),
                    "step_ratio_p05": round(float(np.percentile(sr_vec, 5)), 5),
                    "step_ratio_p50": round(float(np.percentile(sr_vec, 50)), 5),
                    "step_ratio_p95": round(float(np.percentile(sr_vec, 95)), 5),
                    "step_ratio_min": round(float(np.min(sr_vec)), 5),
                    "step_ratio_max": round(float(np.max(sr_vec)), 5),
                    "abs_step_ratio_minus_1_mean": round(float(np.mean(np.abs(sr_vec - 1.0))), 5),
                    "abs_step_ratio_minus_1_p95": round(float(np.percentile(np.abs(sr_vec - 1.0), 95)), 5),
                    "abs_dt_delta_mean": round(float(np.mean(np.abs(dd_vec))), 5),
                    "abs_dt_delta_p95": round(float(np.percentile(np.abs(dd_vec), 95)), 5),
                    "h_seq_l2_diff_mean": round(seq_l2, 6),
                    "h_seq_rel_l2_diff": round(seq_rel, 6),
                    "h_seq_cos_on_off": round(seq_cos, 6),
                    "h_fuse_rel_to_hbase": round(fuse_rel, 6),
                    "pred_rms_diff_on_off": round(pred_rms, 7),
                    "pred_max_diff_on_off": round(pred_max, 7),
                })

    return order_rows, dt_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase PHY-Audit: Zero-Retraining Failure Attribution")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--temp", type=str, required=True)
    parser.add_argument("--q2-hybrid-npz", type=str, required=True)
    parser.add_argument("--phys-npz", type=str, required=True)
    parser.add_argument("--csgel-npz", type=str, required=True)
    parser.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_phy_mamba")
    parser.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_phy_audit")
    parser.add_argument("--prov-json", type=str, default="/data1/chen_home/phase6_ce_mamba/tmp/phy_audit_provenance.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--require-gpu", action="store_true", default=True)
    parser.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = parser.parse_args()

    t_start = time.perf_counter()
    set_strict_fp32_determinism()
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.prov_json).parent.mkdir(parents=True, exist_ok=True)

    device = resolve_and_verify_device(args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu)
    dev_name = torch.cuda.get_device_name(device.index or 0)
    props = torch.cuda.get_device_properties(device.index or 0)
    gpu_uuid = str(getattr(props, "uuid", ""))
    if not gpu_uuid:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[device.index or 0]
        sp = subprocess.run(["nvidia-smi", f"--id={vis}", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=False)
        gpu_uuid = sp.stdout.strip()
    hostname = socket.gethostname()
    print(f"[ENV] host={hostname}, gpu={dev_name}, uuid={gpu_uuid}, torch={torch.__version__}")

    # Load all certified caches and assert ZERO test access + exact SHA256 parity
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    csgel_npz = np.load(args.csgel_npz, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(np.asarray(temp_npz["test_accessed"]).reshape(-1)[0]) is False
    assert bool(np.asarray(csgel_npz["test_accessed"]).reshape(-1)[0]) is False

    tr_sha = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])
    assert str(np.asarray(csgel_npz["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_sha
    assert str(np.asarray(csgel_npz["val_ordered_id_sha256"]).reshape(-1)[0]) == va_sha

    pre = build_raw_r3_and_seq(bundle)
    M_B3_dev = torch.from_numpy(pre["M_B3"].astype(np.float32)).to(device)
    t_key_tr = "train_temp" if "train_temp" in temp_npz.files else "train_temp_le100_c"
    t_key_va = "val_temp" if "val_temp" in temp_npz.files else "val_temp_le100_c"
    ext_tr = extract_z_and_echem_for_split(bundle["train"], meta["train"], temp_npz[t_key_tr], pre["raw_tr"])
    ext_va = extract_z_and_echem_for_split(bundle["val"], meta["val"], temp_npz[t_key_va], pre["raw_va"])
    macro_tr_t, macro_va_t = fit_apply_macro_standardizer(
        assemble_macro_features(ext_tr, pre["raw_tr"]),
        assemble_macro_features(ext_va, pre["raw_va"]),
    )
    a_va = np.stack([pre["raw_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)

    q2_hyb_data = prepare_q2_variant_tensors(Path(args.q2_hybrid_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)
    phys_data = _load_phys_cache(Path(args.phys_npz), tr_sha, va_sha)

    tr_q2 = _to_dev_q2(q2_hyb_data, "tr", device, is_q2_phys=True)
    ev_q2 = _to_dev_q2(q2_hyb_data, "ev", device, is_q2_phys=True)
    tr_ph = _to_dev_phys(phys_data, "tr", device)
    ev_ph = _to_dev_phys(phys_data, "ev", device)
    n_tr = len(bundle["train"]["file_name"])
    n_ev = len(bundle["val"]["file_name"])

    # Compute analytical clipped R* for BOTH Train_578 and VAL_183 and verify against saved train_r_ols
    r_star_tr = _compute_clipped_r_star(
        phys_data["v_obs_tr"].numpy(),
        phys_data["i_c_tr"].numpy(),
        phys_data["u_init_tr"].numpy(),
        phys_data["pm_tr"].numpy(),
        phys_data["rm_tr"].numpy(),
        phys_data["r_min"],
        phys_data["r_max"],
    )
    ols_diff = float(np.max(np.abs(r_star_tr - phys_data["r_ols_tr"])))
    assert ols_diff < 1e-5, f"R* mismatch vs train_r_ols: {ols_diff}"
    r_star_val = _compute_clipped_r_star(
        phys_data["v_obs_ev"].numpy(),
        phys_data["i_c_ev"].numpy(),
        phys_data["u_init_ev"].numpy(),
        phys_data["pm_ev"].numpy(),
        phys_data["rm_ev"].numpy(),
        phys_data["r_min"],
        phys_data["r_max"],
    )
    r_star_ev_t = torch.from_numpy(r_star_val).to(device)

    # Load all 10 frozen checkpoints & assert exact baseline parity vs saved predictions
    models: Dict[Tuple[str, int], PhyMambaNet] = {}
    max_ckpt_parity_err = 0.0
    for arm in PHY_ARMS:
        for sd in SEEDS:
            m = _load_ckpt_model(runs_dir / f"{arm}_s{sd}_ckpt.pt", device)
            models[(arm, sd)] = m
            saved = np.load(runs_dir / f"{arm}_s{sd}_val_{va_sha[:12]}.npz", allow_pickle=False)["delta_pred"]
            recomp = _predict_full_val(m, ev_q2, ev_ph if m.use_phys else None, M_B3_dev, n_ev)
            p_err = float(np.max(np.abs(recomp - saved)))
            max_ckpt_parity_err = max(max_ckpt_parity_err, p_err)
            assert p_err < 1e-5, f"Checkpoint parity mismatch for {arm} s{sd}: {p_err}"
    print(f"[CKPT PARITY PASS] All 10 frozen checkpoints matched saved predictions (max_diff={max_ckpt_parity_err:.3e})")

    # Extract R_hat on Train_578 & VAL_183 for M2, M3, M4
    r_hat_cache: Dict[Tuple[str, int, str], np.ndarray] = {}
    for arm in ("M2", "M3", "M4"):
        for sd in SEEDS:
            m = models[(arm, sd)]
            r_hat_cache[(arm, sd, "train")] = _extract_rhat_and_phys4(m, tr_q2, tr_ph, n_tr)["r_hat"]
            r_hat_cache[(arm, sd, "val")] = _extract_rhat_and_phys4(m, ev_q2, ev_ph, n_ev)["r_hat"]

    def _build_split_meta(sp: str) -> Dict[str, Any]:
        b_sp = bundle[sp]
        return {
            "dataset": list(b_sp["dataset"]),
            "aging_condition_id": b_sp["aging_condition_id"].numpy().astype(np.int64),
            "eol_orig": b_sp["eol_cycle_number"].numpy().astype(np.int64),
            "rc_orig": b_sp["right_censored"].numpy().astype(bool),
            "eol_dq": csgel_npz[f"{sp}_eol_dq"].astype(np.int64),
            "rc_dq": csgel_npz[f"{sp}_rc_dq"].astype(bool),
            "eol_post_gap_dq": csgel_npz[f"{sp}_eol_post_gap_dq"].astype(np.int64),
            "is_abn_term": csgel_npz[f"{sp}_is_abn_term"].astype(bool),
        }

    tr_meta = _build_split_meta("train")
    va_meta = _build_split_meta("val")

    print("[Diagnostic 1] Auditing R* vs R_hat signal fidelity & EOL Spearman...")
    fid_rows, eol_rows = run_diagnostic_1(
        r_star_tr, phys_data["rm_tr"].numpy(), r_star_val, phys_data["rm_ev"].numpy(), r_hat_cache, tr_meta, va_meta
    )
    _write_csv(out_dir / "audit1_signal_fidelity.csv", fid_rows)
    _write_csv(out_dir / "audit1_eol_spearman.csv", eol_rows)

    print("[Diagnostic 2] Running frozen analytical R* substitution intervention...")
    sub_rows, shift_rows = run_diagnostic_2(models, ev_q2, ev_ph, r_star_ev_t, M_B3_dev, bundle["val"], a_va)
    _write_csv(out_dir / "audit2_rstar_substitution.csv", sub_rows)
    _write_csv(out_dir / "audit2_feature_shift.csv", shift_rows)

    print("[Diagnostic 3] Running exact pre-clipping branch error decomposition...")
    decomp_rows = run_diagnostic_3(models, ev_q2, ev_ph, M_B3_dev, bundle["val"])
    _write_csv(out_dir / "audit3_branch_decomposition.csv", decomp_rows)

    print("[Diagnostic 4] Running corrected 5-perm audit & Softplus dt step-ratio diagnostics...")
    order_rows, dt_rows = run_diagnostic_4(models, ev_q2, ev_ph, M_B3_dev, bundle["val"], a_va)
    _write_csv(out_dir / "audit4_order_and_dt.csv", order_rows)
    _write_csv(out_dir / "audit4_dt_by_dataset.csv", dt_rows)

    prov = {
        "status": "PHASE_PHY_AUDIT_DONE",
        "zero_retraining": True,
        "test_accessed": False,
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "torch_version": torch.__version__,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "ols_rstar_max_diff": ols_diff,
        "ckpt_parity_max_diff": max_ckpt_parity_err,
        "wall_sec": round(time.perf_counter() - t_start, 2),
    }
    write_strict_json(Path(args.prov_json), prov)
    print(f"PHASE_PHY_AUDIT_DONE — STOP (wall={prov['wall_sec']}s)")


if __name__ == "__main__":
    main()
