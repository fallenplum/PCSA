#!/usr/bin/env python3
"""Phase PHY-Mamba: Stage 1 GPU Hard Gate & Stage 2 5-Arm Experiment on RTX A6000.

Five Arms (Train_578 -> VAL_183, seed={42,2024}, S={10,25,50,100}, 60 epochs / 4,380 steps):
  - M0: Exact reproduction of Q2-D (0.0007396).
  - M1: M0 + 16-region joint cycle encoder + native Mamba2(32, d_state=16) + valid mean readout.
  - M2: M0 + piecewise R_eff head + masked Huber voltage loss + detached 4-ch phys agg.
  - M3: M1 + M2 physics head/supervision + bounded physical dt modulation (0.25*tanh(W_phys * phys)).
  - M4: Identical to M3 except Mamba2 replaced by param-matched (<= 1% diff) per-cycle MLP.

Strict Protocol:
  - Designated RTX A6000 ONLY (--require-gpu --expected-gpu "RTX A6000").
  - Sealed Test_171 untouched (test_accessed == False everywhere).
  - Official mamba_ssm==2.2.6.post3 fused CUDA kernel ONLY (verified via torch.profiler).
  - Common lambda_phys calibrated ONCE on initial Train_578 gradient norm ratio (~10%) and frozen across M2/M3/M4.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import hashlib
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
    D_PHYS_STREAM,
    PHY_ARMS,
    PhyMambaNet,
    build_phy_mamba_param_groups,
    make_phy_mamba_model,
)
from scripts.phase_q1.qemamba_models import (
    N_REGIONS,
    assemble_macro_features,
    fit_apply_macro_standardizer,
)
from scripts.phase_q1.run_phase_q1 import (
    BATCH_SIZE,
    EPOCHS,
    ETA_MIN,
    HIST_ARM_B_VAL_CELL_CHG,
    HIST_CE0_VAL_CELL_CHG,
    LR,
    MAX_GRAD_NORM,
    SEEDS,
    WARMUP_FRAC,
    WD_B3,
    WD_MAIN,
    _load_csgel_references,
    _write_csv,
    evaluate_predictions_full,
    precompute_cell_prefix_gram,
)
from scripts.phase_q2.q2_models import make_q2_model
from scripts.phase_q2.run_phase_q2 import _to_dev_q2, prepare_q2_variant_tensors
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

HIST_Q2B_VAL_CELL_CHG = 0.0007686
HIST_Q2D_VAL_CELL_CHG = 0.0007396
TARGET_GRAD_RATIO = 0.10
DIAG_EPOCHS = (5, 30, 60)
MILESTONES = (3, 25, 50, 75, 100)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_phys_cache(phys_npz: Path, tr_sha: str, va_sha: str) -> Dict[str, Any]:
    z = np.load(phys_npz, allow_pickle=False)
    assert bool(np.asarray(z["test_accessed"]).reshape(-1)[0]) is False
    assert str(np.asarray(z["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_sha
    assert str(np.asarray(z["val_ordered_id_sha256"]).reshape(-1)[0]) == va_sha
    return {
        "v_obs_tr": torch.from_numpy(z["train_v_obs"].astype(np.float32)),
        "i_c_tr": torch.from_numpy(z["train_i_c"].astype(np.float32)),
        "u_init_tr": torch.from_numpy(z["train_u_init"].astype(np.float32)),
        "pm_tr": torch.from_numpy(z["train_phys_pt_mask"].astype(bool)),
        "rm_tr": torch.from_numpy(z["train_phys_reg_mask"].astype(bool)),
        "r_ols_tr": z["train_r_ols"].astype(np.float64),
        "v_obs_ev": torch.from_numpy(z["val_v_obs"].astype(np.float32)),
        "i_c_ev": torch.from_numpy(z["val_i_c"].astype(np.float32)),
        "u_init_ev": torch.from_numpy(z["val_u_init"].astype(np.float32)),
        "pm_ev": torch.from_numpy(z["val_phys_pt_mask"].astype(bool)),
        "rm_ev": torch.from_numpy(z["val_phys_reg_mask"].astype(bool)),
        "r_min": float(z["r_min"]),
        "r_max": float(z["r_max"]),
        "r_med_train": float(z["r_med_train"]),
        "phys_med_br": torch.from_numpy(z["phys_med_br"].astype(np.float32)),
        "phys_scale_br": torch.from_numpy(z["phys_scale_br"].astype(np.float32)),
    }


def _to_dev_phys(phys: Dict[str, Any], prefix: str, device: torch.device) -> Dict[str, torch.Tensor]:
    sfx = "_tr" if prefix == "tr" else "_ev"
    return {
        "v_obs": phys["v_obs" + sfx].to(device, non_blocking=True),
        "i_c": phys["i_c" + sfx].to(device, non_blocking=True),
        "u_init": phys["u_init" + sfx].to(device, non_blocking=True),
        "pm": phys["pm" + sfx].to(device, non_blocking=True),
        "rm": phys["rm" + sfx].to(device, non_blocking=True),
    }


def _load_q2_arm_preds(q2_runs_dir: Path, arm: str, va_sha: str) -> Dict[int, np.ndarray]:
    tag = va_sha[:12]
    res: Dict[int, np.ndarray] = {}
    for sd in SEEDS:
        p = q2_runs_dir / f"{arm}_s{sd}_val_{tag}.npz"
        assert p.is_file(), f"Missing certified Q2 prediction: {p}"
        res[sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
    return res


def _compute_soh_loss(
    knots: torch.Tensor,
    gram: Dict[str, torch.Tensor],
    ci: torch.Tensor,
    si: torch.Tensor,
) -> torch.Tensor:
    G_b = gram["G"][ci, si]
    r_b = gram["r"][ci, si]
    ysq_b = gram["y_sq"][ci, si]
    npts_b = gram["n_pts"][ci, si]
    quad = (knots.unsqueeze(1) @ G_b @ knots.unsqueeze(2)).squeeze(-1).squeeze(-1)
    lin = -2.0 * (knots * r_b).sum(dim=-1)
    return (quad + lin + ysq_b).sum() / npts_b.sum().clamp_min(1.0)


def _forward_batch(
    model: PhyMambaNet,
    dev_q2: Dict[str, torch.Tensor],
    dev_phy: Optional[Dict[str, torch.Tensor]],
    ci: torch.Tensor,
    si: torch.Tensor,
    s_len: Optional[torch.Tensor],
    s_max: int,
    *,
    disable_phys_dt: bool = False,
    perm_mid_seed: Optional[int] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "s_len": s_len,
        "disable_phys_dt": disable_phys_dt,
        "perm_mid_seed": perm_mid_seed,
    }
    if model.use_phys:
        assert dev_phy is not None
        kwargs.update({
            "v_obs_s": dev_phy["v_obs"][ci, :s_max],
            "i_c_s": dev_phy["i_c"][ci, :s_max],
            "u_init_s": dev_phy["u_init"][ci, :s_max],
            "phys_pt_mask_s": dev_phy["pm"][ci, :s_max],
            "phys_reg_mask_s": dev_phy["rm"][ci, :s_max],
        })
    return model(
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
        **kwargs,
    )


def _flat_grad_norm_and_cos(
    params: List[torch.nn.Parameter],
    loss_main: torch.Tensor,
    loss_aux: torch.Tensor,
) -> Tuple[float, float, float]:
    g_m = torch.autograd.grad(loss_main, params, retain_graph=True, allow_unused=True)
    g_a = torch.autograd.grad(loss_aux, params, retain_graph=True, allow_unused=True)
    vm = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(g_m, params)])
    va = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(g_a, params)])
    nm = float(vm.norm().item())
    na = float(va.norm().item())
    cos = float(torch.dot(vm, va).item() / max(nm * na, 1e-12)) if (nm > 1e-12 and na > 1e-12) else 0.0
    return nm, na, cos


def run_phy_gpu_gate(
    device: torch.device,
    q2_hyb_data: Dict[str, Any],
    phys_data: Dict[str, Any],
    gram: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Run all 9 Stage 1 GPU Hard Gate assertions & calibrate frozen common lambda_phys."""
    set_strict_fp32_determinism()
    mk = {
        "r_min": phys_data["r_min"],
        "r_max": phys_data["r_max"],
        "r_med_init": phys_data["r_med_train"],
        "phys_med_br": phys_data["phys_med_br"],
        "phys_scale_br": phys_data["phys_scale_br"],
    }

    models: Dict[str, PhyMambaNet] = {}
    param_counts: Dict[str, int] = {}
    for arm in PHY_ARMS:
        with isolated_cpu_seed(42):
            m = make_phy_mamba_model(arm, **mk).to(device)
        m.eval()
        models[arm] = m
        param_counts[arm] = sum(p.numel() for p in m.parameters() if p.requires_grad)

    with isolated_cpu_seed(42):
        ref_q2d = make_q2_model("Q2-D").to(device)
    ref_q2d.eval()
    ref_q2d_params = sum(p.numel() for p in ref_q2d.parameters() if p.requires_grad)

    # 1. Parameter budget assertions (M0 == Q2-D, M1..M4 in [148k, 168k], |M3-M4|/M3 <= 1%)
    assert param_counts["M0"] == ref_q2d_params == 147574
    for arm in ("M1", "M2", "M3", "M4"):
        assert 148000 <= param_counts[arm] <= 168000, f"{arm} params out of range: {param_counts[arm]}"
    rel_m3_m4_pct = abs(param_counts["M3"] - param_counts["M4"]) / float(param_counts["M3"]) * 100.0
    assert rel_m3_m4_pct <= 1.0, f"|M3 - M4| / M3 = {rel_m3_m4_pct:.4f}% > 1%"

    # Check AdamW grouping on M3
    _, gnames = build_phy_mamba_param_groups(models["M3"], wd_main=WD_MAIN, wd_b3=WD_B3)
    assert "base.b3_head.weight" in gnames["wd_b3"], "base.b3_head.weight must be WD=0.1!"
    for req in ("temporal_block.mamba2.A_log", "temporal_block.mamba2.D", "temporal_block.mamba2.dt_bias", "temporal_block.phys_dt.weight"):
        assert req in gnames["wd_0"], f"{req} must be WD=0.0!"

    tr_q2 = _to_dev_q2(q2_hyb_data, "tr", device, is_q2_phys=True)
    tr_ph = _to_dev_phys(phys_data, "tr", device)

    # Fixed 128-sample batch for calibration & checks: 32 diverse Train cells x 4 prefixes
    cells32 = torch.linspace(0, 577, steps=32, dtype=torch.long, device=device)
    ci_cal = cells32.repeat_interleave(4)
    si_cal = torch.arange(4, device=device).repeat(32)
    pv = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)
    s_cal = pv[si_cal]

    ci8 = torch.tensor([0, 20, 80, 150, 240, 320, 420, 520], dtype=torch.long, device=device)
    si8 = torch.tensor([0, 1, 2, 3, 1, 2, 0, 3], dtype=torch.long, device=device)
    s8 = pv[si8]

    with torch.no_grad():
        # 2. Voltage equation unit, polarity, and analytic dV_hat/dR_hat FD check (fp64 to avoid V_obs=4V fp32 rounding)
        r_test = torch.linspace(phys_data["r_min"], phys_data["r_max"], 8, device=device, dtype=torch.float64).view(8, 1, 1, 1)
        u_t64 = tr_ph["u_init"][ci8, :10].double()
        i_t64 = tr_ph["i_c"][ci8, :10].double()
        pm_t = tr_ph["pm"][ci8, :10]
        v_t64 = u_t64 + r_test * i_t64
        eps = 1e-6
        fd_jac = ((u_t64 + (r_test + eps) * i_t64) - (u_t64 + (r_test - eps) * i_t64)) / (2.0 * eps)
        v_jac_err = float((fd_jac - i_t64).abs().max().item())
        assert v_jac_err < 1e-6, f"Voltage equation FD error: {v_jac_err}"
        # Polarity check: positive i_c increases V_hat above U_init; negative i_c decreases V_hat
        pos_m = pm_t & (i_t64 > 0.05)
        neg_m = pm_t & (i_t64 < -0.05)
        assert bool((v_t64[pos_m] > u_t64[pos_m]).all()) and bool((v_t64[neg_m] < u_t64[neg_m]).all())

        # 3. M3 with W_phys==0 / disabled equals native mamba2(u) on exact same weights & input
        m3 = models["M3"]
        u_syn = torch.randn(6, 30, D_PHYS_STREAM, device=device)
        p_syn = torch.randn(6, 30, 11, device=device)
        vm_syn = torch.ones(6, 30, dtype=torch.bool, device=device)
        vm_syn[0, 18:] = False
        out_native = m3.temporal_block.mamba2(u_syn)
        out_mod_zero, _ = m3.temporal_block(u_syn, p_syn, vm_syn, enable_phys_dt=True)
        out_mod_dis, _ = m3.temporal_block(u_syn, p_syn, vm_syn, enable_phys_dt=False)
        native_equiv_diff = max(
            float((out_mod_zero - out_native).abs().max().item()),
            float((out_mod_dis - out_native).abs().max().item()),
        )
        assert native_equiv_diff < 1e-6, f"Native Mamba2 equivalence failed: {native_equiv_diff}"

        # 4. Initial step-0 prediction equivalence: M0 == Q2-D, and M1..M4 == M0 (< 1e-6)
        k_q2d, _ = ref_q2d.forward_b3_knots(
            tr_q2["wave"][ci8, :100], tr_q2["wmask"][ci8, :100], tr_q2["cmask"][ci8, :100],
            tr_q2["seg_cov"][ci8, :100], tr_q2["p"][ci8, :100], tr_q2["dp"][ci8, :100],
            tr_q2["g_rel"][ci8, :100], tr_q2["p_ref"][ci8], tr_q2["pref_valid"][ci8],
            tr_q2["macro"][ci8, si8], s_len=s8,
        )
        out_m0 = _forward_batch(models["M0"], tr_q2, None, ci8, si8, s8, 100)["knots"]
        m0_q2d_diff = float((out_m0 - k_q2d).abs().max().item())
        assert m0_q2d_diff < 1e-6, f"M0 != Q2-D: {m0_q2d_diff}"
        step0_diffs: Dict[str, float] = {"M0_vs_Q2D": m0_q2d_diff}
        for arm in ("M1", "M2", "M3", "M4"):
            ok = _forward_batch(models[arm], tr_q2, tr_ph, ci8, si8, s8, 100)["knots"]
            d0 = float((ok - out_m0).abs().max().item())
            assert d0 < 1e-6, f"{arm} initial prediction != M0: {d0}"
            step0_diffs[f"{arm}_vs_M0"] = d0

        # 5. Right-padding zero pollution check on M1 & M3 joint sequence encoders
        cm_var = tr_q2["cmask"][ci8, :50].clone()
        cm_var[0, 12:] = False
        cm_var[3, 28:] = False
        cyc_valid = cm_var.any(dim=-1)
        cf_syn = torch.randn(8, 50, 64, device=device)
        cp_syn = torch.randn(8, 50, 10, device=device)
        pj, pp, nv, ab, _ = PhyMambaNet._compact_pack_joint_cycles(cf_syn, cyc_valid, cp_syn)
        pos_g = torch.arange(pj.shape[1], device=device).unsqueeze(0)
        pad_m = pos_g >= nv.unsqueeze(1)
        assert bool(pad_m.any())
        u_clean = m3.joint_cyc_norm(m3.joint_cyc_proj(pj))
        t_clean, _ = m3.temporal_block(m3.seq_norm(u_clean), pp, ~pad_m, enable_phys_dt=True)
        r_clean = (u_clean + t_clean)[~pad_m]
        pj_bad = pj.clone(); pp_bad = pp.clone()
        pj_bad[pad_m] = torch.randn_like(pj_bad[pad_m]) * 100.0
        pp_bad[pad_m] = torch.randn_like(pp_bad[pad_m]) * 100.0
        u_bad = m3.joint_cyc_norm(m3.joint_cyc_proj(pj_bad))
        t_bad, _ = m3.temporal_block(m3.seq_norm(u_bad), pp_bad, ~pad_m, enable_phys_dt=True)
        r_bad = (u_bad + t_bad)[~pad_m]
        pad_diff = float((r_clean - r_bad).abs().max().item())
        assert pad_diff < 1e-6, f"Joint Mamba2 padding pollution: {pad_diff}"

        # 6. Mixed-S prefix causality check on M3 (perturbing ALL wave & physical tensors > s8)
        o_clean = _forward_batch(m3, tr_q2, tr_ph, ci8, si8, s8, 100)
        q2_cor = {k: v.clone() for k, v in tr_q2.items()}
        ph_cor = {k: v.clone() for k, v in tr_ph.items()}
        for idx_b in range(8):
            ci_i = int(ci8[idx_b].item())
            sv = int(s8[idx_b].item())
            q2_cor["wave"][ci_i, sv:] = torch.randn_like(q2_cor["wave"][ci_i, sv:]) * 50.0
            q2_cor["wmask"][ci_i, sv:] = ~q2_cor["wmask"][ci_i, sv:]
            q2_cor["cmask"][ci_i, sv:] = ~q2_cor["cmask"][ci_i, sv:]
            q2_cor["dp"][ci_i, sv:] = -99.0
            ph_cor["v_obs"][ci_i, sv:] = 99.0
            ph_cor["i_c"][ci_i, sv:] = -15.0
            ph_cor["u_init"][ci_i, sv:] = 1.0
            ph_cor["pm"][ci_i, sv:] = ~ph_cor["pm"][ci_i, sv:]
            ph_cor["rm"][ci_i, sv:] = ~ph_cor["rm"][ci_i, sv:]
        o_cor = _forward_batch(m3, q2_cor, ph_cor, ci8, si8, s8, 100)
        prefix_k_diff = float((o_clean["knots"] - o_cor["knots"]).abs().max().item())
        prefix_l_diff = float((o_clean["l_phys"] - o_cor["l_phys"]).abs().item())
        assert prefix_k_diff < 1e-6 and prefix_l_diff < 1e-6, f"Prefix leakage: {prefix_k_diff}, {prefix_l_diff}"

    # 7. Calibrate & freeze common lambda_phys on M3 initial state (128-sample batch, <= 10% CNN grad norm ratio)
    m3_cal = make_phy_mamba_model("M3", **mk).to(device)
    with isolated_cpu_seed(42):
        m3_cal.load_state_dict(models["M3"].state_dict())
    m3_cal.train()
    cnn_params = list(m3_cal.base.local_cnn.parameters())
    out_cal = _forward_batch(m3_cal, tr_q2, tr_ph, ci_cal, si_cal, s_cal, 100)
    l_soh_c = _compute_soh_loss(out_cal["knots"], gram, ci_cal, si_cal)
    l_phys_c = out_cal["l_phys"]
    g_main0, g_aux0, cos0 = _flat_grad_norm_and_cos(cnn_params, l_soh_c, l_phys_c)
    assert g_main0 > 0.0 and g_aux0 > 0.0
    lambda_phys = TARGET_GRAD_RATIO * (g_main0 / g_aux0)
    cal_ratio = (lambda_phys * g_aux0) / g_main0
    assert abs(cal_ratio - TARGET_GRAD_RATIO) < 1e-5

    # 8. Two-Step Gradient Self-Test on M3
    m3_cal.zero_grad(set_to_none=True)
    opt_t = torch.optim.AdamW(m3_cal.parameters(), lr=1e-3)
    # Step 1: initial weights (delta_fuse == 0, W_phys == 0)
    o_s1 = _forward_batch(m3_cal, tr_q2, tr_ph, ci_cal[:32], si_cal[:32], s_cal[:32], 100)
    loss_s1 = _compute_soh_loss(o_s1["knots"], gram, ci_cal[:32], si_cal[:32]) + lambda_phys * o_s1["l_phys"]
    loss_s1.backward()
    g_s1_phys_head = float(m3_cal.phys_head.fc2.weight.grad.abs().max().item())
    g_s1_cnn = float(m3_cal.base.local_cnn.conv[0].weight.grad.abs().max().item())
    g_s1_fuse = float(m3_cal.delta_fuse.weight.grad.abs().max().item())
    assert g_s1_phys_head > 0.0 and g_s1_cnn > 0.0 and g_s1_fuse > 0.0, "Step-1 gradient failure!"
    opt_t.step()

    # Step 2: after delta_fuse is updated non-zero, temporal_block Mamba2 & phys_dt MUST get non-zero gradients
    m3_cal.zero_grad(set_to_none=True)
    o_s2 = _forward_batch(m3_cal, tr_q2, tr_ph, ci_cal[:32], si_cal[:32], s_cal[:32], 100)
    loss_s2 = _compute_soh_loss(o_s2["knots"], gram, ci_cal[:32], si_cal[:32]) + lambda_phys * o_s2["l_phys"]
    loss_s2.backward()
    g_s2_mamba_alog = float(m3_cal.temporal_block.mamba2.A_log.grad.abs().max().item())
    g_s2_mamba_in = float(m3_cal.temporal_block.mamba2.in_proj.weight.grad.abs().max().item())
    g_s2_mamba_out = float(m3_cal.temporal_block.mamba2.out_proj.weight.grad.abs().max().item())
    g_s2_phys_dt = float(m3_cal.temporal_block.phys_dt.weight.grad.abs().max().item())
    g_s2_phys_agg = float(m3_cal.phys_agg.agg.weight.grad.abs().max().item())
    g_s2_joint_reg = float(m3_cal.joint_reg_proj.weight.grad.abs().max().item())
    for nm_g, val_g in (
        ("mamba2.A_log", g_s2_mamba_alog),
        ("mamba2.in_proj", g_s2_mamba_in),
        ("mamba2.out_proj", g_s2_mamba_out),
        ("phys_dt.weight", g_s2_phys_dt),
        ("phys_agg.agg", g_s2_phys_agg),
        ("joint_reg_proj", g_s2_joint_reg),
    ):
        assert math.isfinite(val_g) and val_g > 0.0, f"Step-2 gradient dead on {nm_g}: {val_g}"

    # 9. CUDA Profiler verification of official fused Mamba2 kernel
    m3_cal.zero_grad(set_to_none=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        o_pr = _forward_batch(m3_cal, tr_q2, tr_ph, ci_cal[:32], si_cal[:32], s_cal[:32], 100)
        (_compute_soh_loss(o_pr["knots"], gram, ci_cal[:32], si_cal[:32]) + lambda_phys * o_pr["l_phys"]).backward()
        torch.cuda.synchronize(device)

    cuda_events = [
        ev.key for ev in prof.key_averages()
        if getattr(ev, "device_time_total", 0.0) > 0.0 or getattr(ev, "cuda_time_total", 0.0) > 0.0
    ]
    mamba_kernels = [
        k for k in cuda_events
        if any(tok in k.lower() for tok in ("chunk_scan", "chunk_state", "causal_conv1d", "bmm_chunk", "ssd", "mamba"))
    ]
    assert len(mamba_kernels) > 0, f"No official Mamba2 CUDA/Triton kernels observed in profiler! Events[:15]={cuda_events[:15]}"

    del models, ref_q2d, m3_cal, tr_q2, tr_ph
    torch.cuda.empty_cache()

    return {
        "status": "STAGE1_GPU_GATE_PASS",
        "param_counts": param_counts,
        "q2d_param_count": ref_q2d_params,
        "rel_diff_M3_M4_pct": round(rel_m3_m4_pct, 4),
        "voltage_jac_fd_max_err": v_jac_err,
        "m3_native_mamba2_equiv_max_diff": native_equiv_diff,
        "step0_equiv_max_diffs": step0_diffs,
        "joint_right_pad_max_diff": pad_diff,
        "prefix_causal_knots_max_diff": prefix_k_diff,
        "prefix_causal_lphys_max_diff": prefix_l_diff,
        "lambda_phys_frozen": float(lambda_phys),
        "calib_g_main_cnn": round(g_main0, 6),
        "calib_g_aux_cnn": round(g_aux0, 6),
        "calib_grad_ratio": round(cal_ratio, 6),
        "calib_grad_cos": round(cos0, 6),
        "two_step_grads": {
            "step1_phys_head": float(f"{g_s1_phys_head:.4e}"),
            "step1_local_cnn": float(f"{g_s1_cnn:.4e}"),
            "step1_delta_fuse": float(f"{g_s1_fuse:.4e}"),
            "step2_mamba_A_log": float(f"{g_s2_mamba_alog:.4e}"),
            "step2_mamba_in_proj": float(f"{g_s2_mamba_in:.4e}"),
            "step2_mamba_out_proj": float(f"{g_s2_mamba_out:.4e}"),
            "step2_phys_dt": float(f"{g_s2_phys_dt:.4e}"),
            "step2_phys_agg": float(f"{g_s2_phys_agg:.4e}"),
            "step2_joint_reg_proj": float(f"{g_s2_joint_reg:.4e}"),
        },
        "profiler_mamba2_kernels": mamba_kernels[:12],
    }


@torch.no_grad()
def _eval_split_diagnostics(
    model: PhyMambaNet,
    dev_q2: Dict[str, torch.Tensor],
    dev_phy: Dict[str, torch.Tensor],
    n_cells: int,
    r_ols_tr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate R_hat vs R* correlation & masked voltage RMSE (mV) at S=100."""
    was_train = model.training
    model.eval()
    bs = 64
    r_hats: List[np.ndarray] = []
    rm_list: List[np.ndarray] = []
    sq_sum = 0.0
    pt_cnt = 0
    dt_vals: List[np.ndarray] = []

    for st in range(0, n_cells, bs):
        ed = min(st + bs, n_cells)
        ci = torch.arange(st, ed, dtype=torch.long, device=dev_q2["wave"].device)
        si = torch.full((ed - st,), 3, dtype=torch.long, device=dev_q2["wave"].device)
        out = _forward_batch(model, dev_q2, dev_phy, ci, si, None, 100)
        rh = out["R_hat"]
        pm = out["pt_m"]
        rm = out["rm_m"]
        v_obs = dev_phy["v_obs"][ci, :100]
        i_c = dev_phy["i_c"][ci, :100]
        u_in = dev_phy["u_init"][ci, :100]
        v_hat = u_in + rh.unsqueeze(-1) * i_c
        sq_sum += float((((v_hat - v_obs) ** 2) * pm.to(v_hat.dtype)).sum().item())
        pt_cnt += int(pm.sum().item())
        r_hats.append(rh.cpu().numpy())
        rm_list.append(rm.cpu().numpy())
        if out.get("dt_delta") is not None and out.get("valid_pack") is not None:
            dt_d = out["dt_delta"][out["valid_pack"]].cpu().numpy()
            if dt_d.size > 0:
                dt_vals.append(dt_d)

    if was_train:
        model.train()

    r_mat = np.concatenate(r_hats, axis=0)
    rm_mat = np.concatenate(rm_list, axis=0)
    rmse_mv = 1000.0 * math.sqrt(sq_sum / max(pt_cnt, 1)) if pt_cnt > 0 else float("nan")
    res: Dict[str, Any] = {
        "rmse_mv": round(rmse_mv, 3),
        "r_mat": r_mat,
        "rm_mat": rm_mat,
    }
    if r_ols_tr is not None:
        m = rm_mat & (r_ols_tr > 0.0)
        x = r_mat[m].astype(np.float64)
        y = r_ols_tr[m].astype(np.float64)
        if x.size >= 10 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
            # Subsample evenly if huge for fast Spearman
            if x.size > 100000:
                step = max(1, x.size // 100000)
                xs, ys = x[::step], y[::step]
            else:
                xs, ys = x, y
            res["pearson_r"] = round(float(pearsonr(x, y)[0]), 4)
            res["spearman_r"] = round(float(spearmanr(xs, ys).statistic), 4)
    if dt_vals:
        da = np.concatenate(dt_vals, axis=0).reshape(-1)
        res["dt_stats"] = {
            "mean": round(float(np.mean(da)), 5),
            "std": round(float(np.std(da)), 5),
            "p05": round(float(np.percentile(da, 5)), 5),
            "p50": round(float(np.percentile(da, 50)), 5),
            "p95": round(float(np.percentile(da, 95)), 5),
            "max_abs": round(float(np.max(np.abs(da))), 5),
        }
    return res


def train_and_eval_arm_seed(
    arm: str,
    seed: int,
    q2_hyb_data: Dict[str, Any],
    phys_data: Dict[str, Any],
    gram: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    lambda_phys: float,
    device: torch.device,
    runs_dir: Path,
    va_sha: str,
    tr_sha: str,
) -> Dict[str, Any]:
    set_strict_fp32_determinism()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.manual_seed_all(int(seed))

    mk = {
        "r_min": phys_data["r_min"],
        "r_max": phys_data["r_max"],
        "r_med_init": phys_data["r_med_train"],
        "phys_med_br": phys_data["phys_med_br"],
        "phys_scale_br": phys_data["phys_scale_br"],
    }
    with isolated_cpu_seed(seed):
        model = make_phy_mamba_model(arm, **mk).to(device)
    groups, _ = build_phy_mamba_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3)
    opt = torch.optim.AdamW(groups, lr=LR)

    tr_q2 = _to_dev_q2(q2_hyb_data, "tr", device, is_q2_phys=True)
    tr_ph = _to_dev_phys(phys_data, "tr", device) if model.use_phys else None
    N_tr = tr_q2["wave"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
        min_ratio = ETA_MIN / LR
        return min_ratio + (1.0 - min_ratio) * cos_w

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    # Fixed 128-sample diagnostic batch (no RNG impact on training!)
    cells32 = torch.linspace(0, N_tr - 1, steps=32, dtype=torch.long, device=device)
    ci_diag = cells32.repeat_interleave(4)
    si_diag = torch.arange(4, device=device).repeat(32)
    s_diag = prefix_vals[si_diag]
    cnn_params = list(model.base.local_cnn.parameters())

    ev_q2 = _to_dev_q2(q2_hyb_data, "ev", device, is_q2_phys=True)
    ev_ph = _to_dev_phys(phys_data, "ev", device) if model.use_phys else None
    n_ev = ev_q2["wave"].shape[0]

    rng = torch.Generator(device="cpu").manual_seed(seed + 10007)
    t0 = time.perf_counter()
    model.train()
    last_soh_loss = float("nan")
    last_phys_loss = 0.0
    ep_diags: List[Dict[str, Any]] = []

    for ep in range(1, EPOCHS + 1):
        perm = torch.randperm(n_pairs, generator=rng).to(device)
        for st in range(0, n_pairs, BATCH_SIZE):
            b_idx = perm[st : st + BATCH_SIZE]
            ci = all_c[b_idx]
            si = all_si[b_idx]
            s_batch = prefix_vals[si]
            s_max_b = int(s_batch.max().item())

            opt.zero_grad(set_to_none=True)
            out = _forward_batch(model, tr_q2, tr_ph, ci, si, s_batch, s_max_b)
            l_soh = _compute_soh_loss(out["knots"], gram, ci, si)
            if model.use_phys:
                l_phys = out["l_phys"]
                loss = l_soh + lambda_phys * l_phys
                last_phys_loss = float(l_phys.detach().item())
            else:
                loss = l_soh
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            last_soh_loss = float(l_soh.detach().item())

        if model.use_phys and ep in DIAG_EPOCHS:
            assert tr_ph is not None and ev_ph is not None
            tr_d = _eval_split_diagnostics(model, tr_q2, tr_ph, N_tr, r_ols_tr=phys_data["r_ols_tr"])
            ev_d = _eval_split_diagnostics(model, ev_q2, ev_ph, n_ev, r_ols_tr=None)
            # Compute main/aux CNN gradient conflict cleanly on fixed batch
            model.zero_grad(set_to_none=True)
            model.eval()  # deterministic grad norm check without dropout noise
            o_d = _forward_batch(model, tr_q2, tr_ph, ci_diag, si_diag, s_diag, 100)
            lm_d = _compute_soh_loss(o_d["knots"], gram, ci_diag, si_diag)
            la_d = o_d["l_phys"]
            gm_n, ga_n, g_cos = _flat_grad_norm_and_cos(cnn_params, lm_d, lambda_phys * la_d)
            model.zero_grad(set_to_none=True)
            model.train()
            row_ep: Dict[str, Any] = {
                "arm": arm,
                "seed": seed,
                "epoch": ep,
                "train_r_pearson": tr_d.get("pearson_r", ""),
                "train_r_spearman": tr_d.get("spearman_r", ""),
                "train_v_rmse_mv": tr_d["rmse_mv"],
                "val_v_rmse_mv": ev_d["rmse_mv"],
                "cnn_g_main": round(gm_n, 6),
                "cnn_g_aux_weighted": round(ga_n, 6),
                "cnn_aux_main_ratio": round(ga_n / max(gm_n, 1e-12), 4),
                "cnn_grad_cos": round(g_cos, 4),
                "dt_mean": "",
                "dt_std": "",
                "dt_p05": "",
                "dt_p50": "",
                "dt_p95": "",
                "dt_max_abs": "",
            }
            if "dt_stats" in ev_d:
                for k_dt, v_dt in ev_d["dt_stats"].items():
                    row_ep[f"dt_{k_dt}"] = v_dt
            ep_diags.append(row_ep)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Evaluate VAL_183 predictions
    model.eval()
    def _predict_val(*, disable_phys_dt: bool = False, perm_mid_seed: Optional[int] = None) -> np.ndarray:
        deltas = np.zeros((n_ev, 4, MAX_TARGET_LEN), dtype=np.float32)
        with torch.no_grad():
            ci_ev = torch.arange(n_ev, dtype=torch.long, device=device)
            for si_i, S in enumerate(PREFIX_GRID):
                si_ev = torch.full((n_ev,), si_i, dtype=torch.long, device=device)
                out_ev = _forward_batch(
                    model, ev_q2, ev_ph, ci_ev, si_ev, None, S,
                    disable_phys_dt=disable_phys_dt,
                    perm_mid_seed=perm_mid_seed,
                )
                deltas[:, si_i, :] = (out_ev["knots"] @ M_B3_dev).cpu().numpy().astype(np.float32)
        return deltas

    deltas_main = _predict_val()

    # Frozen M3 zero-retraining diagnostics
    m3_zero_retrain_preds: Dict[str, np.ndarray] = {}
    if arm == "M3":
        m3_zero_retrain_preds["M3_no_phys_dt"] = _predict_val(disable_phys_dt=True)
        perm_preds = [_predict_val(perm_mid_seed=101 + k) for k in range(5)]
        m3_zero_retrain_preds["M3_perm_mid"] = np.mean(np.stack(perm_preds, axis=0), axis=0).astype(np.float32)

    # Final R_hat tensors at S=100 for dataset-level R_hat evolution CSV
    r_eval: Dict[str, Any] = {}
    if model.use_phys:
        assert tr_ph is not None and ev_ph is not None
        tr_fin = _eval_split_diagnostics(model, tr_q2, tr_ph, N_tr, r_ols_tr=phys_data["r_ols_tr"])
        ev_fin = _eval_split_diagnostics(model, ev_q2, ev_ph, n_ev, r_ols_tr=None)
        r_eval = {"train": tr_fin, "val": ev_fin}

    # Save complete checkpoint, stats, hashes & VAL predictions
    ckpt_path = runs_dir / f"{arm}_s{seed}_ckpt.pt"
    torch.save({
        "arm": arm,
        "seed": seed,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "r_min": phys_data["r_min"],
        "r_max": phys_data["r_max"],
        "r_med_train": phys_data["r_med_train"],
        "phys_med_br": phys_data["phys_med_br"].cpu(),
        "phys_scale_br": phys_data["phys_scale_br"].cpu(),
        "lambda_phys": float(lambda_phys if model.use_phys else 0.0),
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "config": {"epochs": EPOCHS, "steps": total_steps, "batch_size": BATCH_SIZE, "lr": LR, "wd_main": WD_MAIN, "wd_b3": WD_B3},
    }, ckpt_path)
    np.savez_compressed(
        runs_dir / f"{arm}_s{seed}_val_{va_sha[:12]}.npz",
        delta_pred=deltas_main,
        **m3_zero_retrain_preds,
    )

    return {
        "delta_pred": deltas_main,
        "m3_zero_retrain_preds": m3_zero_retrain_preds,
        "ep_diags": ep_diags,
        "r_eval": r_eval,
        "train_sec": train_sec,
        "peak_mem_mb": peak_mem_mb,
        "total_steps": total_steps,
        "final_soh_loss": last_soh_loss,
        "final_phys_loss": last_phys_loss,
        "param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def _collect_resistance_evolution(
    arm: str,
    seed: int,
    r_eval: Dict[str, Any],
    tr_dss: List[str],
    va_dss: List[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sp_lbl, dss, d in (("train", tr_dss, r_eval["train"]), ("val", va_dss, r_eval["val"])):
        r_mat = d["r_mat"]    # [N, 100, 16]
        rm_mat = d["rm_mat"]  # [N, 100, 16] bool
        # Cycle median resistance across valid regions
        n_c = r_mat.shape[0]
        r_cyc = np.full((n_c, 100), np.nan, dtype=np.float64)
        for i in range(n_c):
            for c_i in range(100):
                m_c = rm_mat[i, c_i]
                if np.any(m_c):
                    r_cyc[i, c_i] = float(np.median(r_mat[i, c_i, m_c]))
        for ds in sorted(set(dss)) + ["ALL"]:
            cm = np.ones(n_c, dtype=bool) if ds == "ALL" else np.array([x == ds for x in dss], dtype=bool)
            row: Dict[str, Any] = {"arm": arm, "seed": seed, "split": sp_lbl, "dataset": ds, "n_cells": int(np.sum(cm))}
            for m in MILESTONES:
                vals = r_cyc[cm, m - 1]
                v_fin = vals[np.isfinite(vals)]
                row[f"r_hat_c{m}_p50"] = round(float(np.median(v_fin)), 5) if v_fin.size > 0 else ""
            c3 = r_cyc[cm, 2]
            c100 = r_cyc[cm, 99]
            valid_d = np.isfinite(c3) & np.isfinite(c100)
            if np.any(valid_d):
                dr = c100[valid_d] - c3[valid_d]
                row["dR_100_3_p50"] = round(float(np.median(dr)), 5)
                row["pct_dR_100_3_gt_0"] = round(float(np.mean(dr > 0.0) * 100.0), 2)
            else:
                row["dR_100_3_p50"] = ""
                row["pct_dR_100_3_gt_0"] = ""
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase PHY-Mamba Stage 1 GPU Gate + Stage 2 5-Arm Experiment")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--temp", type=str, required=True)
    parser.add_argument("--q2-hybrid-npz", type=str, required=True)
    parser.add_argument("--phys-npz", type=str, required=True)
    parser.add_argument("--csgel-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/csgel")
    parser.add_argument("--q2-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_q2")
    parser.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_phy_mamba")
    parser.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_phy_mamba")
    parser.add_argument("--prov-json", type=str, default="/data1/chen_home/phase6_ce_mamba/tmp/phy_mamba_provenance.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--require-gpu", action="store_true", default=True)
    parser.add_argument("--expected-gpu", type=str, default="RTX A6000")
    parser.add_argument("--reuse-arms", type=str, default="")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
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
    import mamba_ssm
    m_ver = str(getattr(mamba_ssm, "__version__", ""))
    assert m_ver == "2.2.6.post3", f"Expected mamba_ssm==2.2.6.post3, got {m_ver}"
    print(f"[ENV] host={hostname}, gpu={dev_name}, uuid={gpu_uuid}, torch={torch.__version__}, mamba_ssm={m_ver}")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))

    tr_sha = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])
    data_hashes = {
        "bundle_sha256": _sha256_file(Path(args.bundle)),
        "q2_hybrid_sha256": _sha256_file(Path(args.q2_hybrid_npz)),
        "phys_npz_sha256": _sha256_file(Path(args.phys_npz)),
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
    }

    pre = build_raw_r3_and_seq(bundle)
    M_B3_fp64 = pre["M_B3"]
    M_B3_dev = torch.from_numpy(M_B3_fp64.astype(np.float32)).to(device)
    t_key_tr = "train_temp" if "train_temp" in temp_npz.files else "train_temp_le100_c"
    t_key_va = "val_temp" if "val_temp" in temp_npz.files else "val_temp_le100_c"
    ext_tr = extract_z_and_echem_for_split(bundle["train"], meta["train"], temp_npz[t_key_tr], pre["raw_tr"])
    ext_va = extract_z_and_echem_for_split(bundle["val"], meta["val"], temp_npz[t_key_va], pre["raw_va"])
    macro_tr_t, macro_va_t = fit_apply_macro_standardizer(
        assemble_macro_features(ext_tr, pre["raw_tr"]),
        assemble_macro_features(ext_va, pre["raw_va"]),
    )
    a_tr = np.stack([pre["raw_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)
    a_va = np.stack([pre["raw_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)

    q2_hyb_data = prepare_q2_variant_tensors(Path(args.q2_hybrid_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)
    phys_data = _load_phys_cache(Path(args.phys_npz), tr_sha, va_sha)

    # Certified historical references: CE0, Arm B, Q2-B, Q2-D
    ref_ce0_preds, ref_armb_preds = _load_csgel_references(Path(args.csgel_runs_dir), va_sha)
    ref_q2b_preds = _load_q2_arm_preds(Path(args.q2_runs_dir), "Q2-B", va_sha)
    ref_q2d_preds = _load_q2_arm_preds(Path(args.q2_runs_dir), "Q2-D", va_sha)
    eval_ce0 = evaluate_predictions_full(ref_ce0_preds, bundle["val"], a_va)
    eval_armb = evaluate_predictions_full(ref_armb_preds, bundle["val"], a_va)
    eval_q2b = evaluate_predictions_full(ref_q2b_preds, bundle["val"], a_va)
    eval_q2d = evaluate_predictions_full(ref_q2d_preds, bundle["val"], a_va)
    assert abs(eval_ce0["pooled_mean"]["overall"]["cell_change_mse"] - HIST_CE0_VAL_CELL_CHG) < 1e-5
    assert abs(eval_armb["pooled_mean"]["overall"]["cell_change_mse"] - HIST_ARM_B_VAL_CELL_CHG) < 1e-5
    assert abs(eval_q2b["pooled_mean"]["overall"]["cell_change_mse"] - HIST_Q2B_VAL_CELL_CHG) < 1e-5
    assert abs(eval_q2d["pooled_mean"]["overall"]["cell_change_mse"] - HIST_Q2D_VAL_CELL_CHG) < 1e-5
    print(f"[REF VERIFIED] CE0={HIST_CE0_VAL_CELL_CHG:.7f}, ArmB={HIST_ARM_B_VAL_CELL_CHG:.7f}, Q2-B={HIST_Q2B_VAL_CELL_CHG:.7f}, Q2-D={HIST_Q2D_VAL_CELL_CHG:.7f}")

    # Stage 1 GPU Hard Gate & common lambda_phys calibration
    gram = precompute_cell_prefix_gram(bundle, torch.from_numpy(a_tr), M_B3_dev, device)
    gate_res = run_phy_gpu_gate(device, q2_hyb_data, phys_data, gram)
    lambda_phys = float(gate_res["lambda_phys_frozen"])
    write_strict_json(out_dir / "stage1_gate.json", gate_res)
    print(f"[STAGE 1 GPU GATE PASS] lambda_phys_frozen={lambda_phys:.6f}, params={gate_res['param_counts']}, "
          f"M3-M4={gate_res['rel_diff_M3_M4_pct']:.4f}%, kernels={gate_res['profiler_mamba2_kernels'][:4]}")

    # Stage 2 Formal 5-Arm Training (M0..M4 x 2 seeds)
    arm_preds: Dict[str, Dict[int, np.ndarray]] = {}
    arm_evals: Dict[str, Dict[str, Any]] = {}
    m3_zero_preds: Dict[str, Dict[int, np.ndarray]] = {"M3_no_phys_dt": {}, "M3_perm_mid": {}}
    diag_rows: List[Dict[str, Any]] = []
    r_evo_rows: List[Dict[str, Any]] = []
    runtime_logs: List[Dict[str, Any]] = []

    tr_dss = list(bundle["train"]["dataset"])
    va_dss = list(bundle["val"]["dataset"])

    reuse_set = set(a.strip() for a in args.reuse_arms.split(",") if a.strip())
    for arm in PHY_ARMS:
        arm_preds[arm] = {}
        for seed in SEEDS:
            if arm in reuse_set:
                npz_p = runs_dir / f"{arm}_s{seed}_val_{va_sha[:12]}.npz"
                ckpt_p = runs_dir / f"{arm}_s{seed}_ckpt.pt"
                assert npz_p.is_file() and ckpt_p.is_file(), f"Cannot reuse missing {arm} seed={seed}"
                z_reuse = np.load(npz_p, allow_pickle=False)
                arm_preds[arm][seed] = z_reuse["delta_pred"].astype(np.float32)
                if arm == "M3":
                    m3_zero_preds["M3_no_phys_dt"][seed] = z_reuse["M3_no_phys_dt"].astype(np.float32)
                    m3_zero_preds["M3_perm_mid"][seed] = z_reuse["M3_perm_mid"].astype(np.float32)
                runtime_logs.append({
                    "arm": arm,
                    "seed": seed,
                    "params": gate_res["param_counts"][arm],
                    "reused_from_disk": True,
                })
                print(f"[REUSED {arm} seed={seed}] loaded from {npz_p.name}")
                continue
            res = train_and_eval_arm_seed(
                arm, seed, q2_hyb_data, phys_data, gram, M_B3_dev, lambda_phys, device, runs_dir, va_sha, tr_sha
            )
            arm_preds[arm][seed] = res["delta_pred"]
            diag_rows.extend(res["ep_diags"])
            if arm == "M3":
                m3_zero_preds["M3_no_phys_dt"][seed] = res["m3_zero_retrain_preds"]["M3_no_phys_dt"]
                m3_zero_preds["M3_perm_mid"][seed] = res["m3_zero_retrain_preds"]["M3_perm_mid"]
            if res["r_eval"]:
                r_evo_rows.extend(_collect_resistance_evolution(arm, seed, res["r_eval"], tr_dss, va_dss))
            runtime_logs.append({
                "arm": arm,
                "seed": seed,
                "params": res["param_count"],
                "steps": res["total_steps"],
                "train_sec": round(res["train_sec"], 2),
                "peak_mem_mb": round(res["peak_mem_mb"], 1),
                "final_soh_loss": round(res["final_soh_loss"], 7),
                "final_phys_loss": round(res["final_phys_loss"], 7),
            })
            print(f"[DONE {arm} seed={seed}] sec={res['train_sec']:.1f}s mem={res['peak_mem_mb']:.1f}MB "
                  f"soh_loss={res['final_soh_loss']:.6f} phys_loss={res['final_phys_loss']:.6f}")

        arm_evals[arm] = evaluate_predictions_full(arm_preds[arm], bundle["val"], a_va)
        ov = arm_evals[arm]["pooled_mean"]["overall"]
        mv = arm_evals[arm]["mae_mean"]
        s42 = arm_evals[arm]["pooled_by_seed"][42]["overall"]["cell_change_mse"]
        s24 = arm_evals[arm]["pooled_by_seed"][2024]["overall"]["cell_change_mse"]
        print(f"==> [{arm}] 2-Seed VAL_183: CellChg={ov['cell_change_mse']:.7f} (s42={s42:.7f}, s2024={s24:.7f}), "
              f"PtMAPE={ov['point_mape_pct']:.4f}%, PtMAE={mv['point_mae']:.5f}, CellMAE={mv['cell_mae']:.5f}")

        if arm == "M0":
            m0_diff = abs(ov["cell_change_mse"] - HIST_Q2D_VAL_CELL_CHG)
            print(f"[M0 PARITY vs Q2-D] abs_diff={m0_diff:.3e}")
            assert m0_diff < 1e-4, f"M0 failed to reproduce Q2-D ({HIST_Q2D_VAL_CELL_CHG}): got {ov['cell_change_mse']}"

    # Evaluate frozen M3 zero-retraining diagnostics
    eval_m3_nodt = evaluate_predictions_full(m3_zero_preds["M3_no_phys_dt"], bundle["val"], a_va)
    eval_m3_perm = evaluate_predictions_full(m3_zero_preds["M3_perm_mid"], bundle["val"], a_va)
    print(f"[FROZEN M3] Base={arm_evals['M3']['pooled_mean']['overall']['cell_change_mse']:.7f} | "
          f"NoPhysDt={eval_m3_nodt['pooled_mean']['overall']['cell_change_mse']:.7f} | "
          f"PermMid={eval_m3_perm['pooled_mean']['overall']['cell_change_mse']:.7f}")

    all_evals: Dict[str, Dict[str, Any]] = {
        "CE0": eval_ce0,
        "ArmB": eval_armb,
        "Q2-B": eval_q2b,
        "M0": arm_evals["M0"],
        "M1": arm_evals["M1"],
        "M2": arm_evals["M2"],
        "M3": arm_evals["M3"],
        "M4": arm_evals["M4"],
        "M3_no_phys_dt": eval_m3_nodt,
        "M3_perm_mid": eval_m3_perm,
    }
    param_map = {
        "CE0": 11052,
        "ArmB": 12014,
        "Q2-B": 147506,
        **gate_res["param_counts"],
        "M3_no_phys_dt": gate_res["param_counts"]["M3"],
        "M3_perm_mid": gate_res["param_counts"]["M3"],
    }
    ordered_labels = ["CE0", "ArmB", "Q2-B", "M0", "M1", "M2", "M3", "M4", "M3_no_phys_dt", "M3_perm_mid"]

    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    val_ds_names = sorted(set(bundle["val"]["dataset"]))

    for lbl in ordered_labels:
        ev = all_evals[lbl]
        p_cnt = param_map[lbl]
        for sd_lbl, p_ev, m_ev in (
            ("42", ev["pooled_by_seed"][42], ev["mae_pooled_by_seed"][42]),
            ("2024", ev["pooled_by_seed"][2024], ev["mae_pooled_by_seed"][2024]),
            ("MEAN_2SEED", ev["pooled_mean"], ev["mae_mean"]),
        ):
            ov = p_ev["overall"]
            mc = summarize_dataset_equal(p_ev)
            summary_rows.append({
                "arm": lbl,
                "params": p_cnt,
                "seed": sd_lbl,
                "S": "ALL_S",
                "n_cells": ov["n_valid_cells"],
                "point_mae": round(m_ev["point_mae"], 6),
                "cell_mae": round(m_ev["cell_mae"], 6),
                "point_mape_pct": round(ov["point_mape_pct"], 5),
                "cell_mape_pct": round(ov["cell_mape_pct"], 5),
                "point_change_mse": round(ov["point_change_mse"], 7),
                "cell_change_mse": round(ov["cell_change_mse"], 7),
                "ds_macro_cell_chg_mse": round(mc["macro_ds_cell_chg_mse"], 7),
            })
        for S in PREFIX_GRID:
            ov_s = ev["by_S_mean"][S]["overall"]
            m_s = ev["mae_by_S_mean"][S]
            summary_rows.append({
                "arm": lbl,
                "params": p_cnt,
                "seed": "MEAN_2SEED",
                "S": f"S={S}",
                "n_cells": ov_s["n_valid_cells"],
                "point_mae": round(m_s["point_mae"], 6),
                "cell_mae": round(m_s["cell_mae"], 6),
                "point_mape_pct": round(ov_s["point_mape_pct"], 5),
                "cell_mape_pct": round(ov_s["cell_mape_pct"], 5),
                "point_change_mse": round(ov_s["point_change_mse"], 7),
                "cell_change_mse": round(ov_s["cell_change_mse"], 7),
                "ds_macro_cell_chg_mse": "",
            })
        for ds in val_ds_names:
            d_p = ev["pooled_mean"]["by_dataset"][ds]
            d_m = ev["mae_mean"]["by_dataset"][ds]
            by_ds_rows.append({
                "arm": lbl,
                "dataset": ds,
                "n_cells": d_p["n_cells"],
                "point_mae": round(d_m["point_mae"], 6),
                "cell_mae": round(d_m["cell_mae"], 6),
                "point_mape_pct": round(d_p["point_mape_pct"], 5),
                "cell_mape_pct": round(d_p["cell_mape_pct"], 5),
                "point_change_mse": round(d_p["point_change_mse"], 7),
                "cell_change_mse": round(d_p["cell_change_mse"], 7),
            })

    # Paired Cluster Bootstrap (93 clusters, 10,000 resamples) covering all key comparisons + frozen M3 tests
    val_clusters = bundle["val"]["aging_condition_id"].numpy()
    boot_rows: List[Dict[str, Any]] = []
    boot_pairs = [
        ("M1", "M0"),
        ("M2", "M0"),
        ("M3", "M1"),
        ("M3", "M2"),
        ("M3", "M4"),
        ("M3", "M0"),
        ("M4", "M0"),
        ("M3", "ArmB"),
        ("M3", "CE0"),
        ("M3", "Q2-B"),
        ("M3", "M3_no_phys_dt"),
        ("M3", "M3_perm_mid"),
    ]
    for arm_lbl, ref_lbl in boot_pairs:
        ev_r = all_evals[ref_lbl]["pooled_mean"]["cell"]
        ev_a = all_evals[arm_lbl]["pooled_mean"]["cell"]
        m_r = all_evals[ref_lbl]["mae_mean"]
        m_a = all_evals[arm_lbl]["mae_mean"]
        val_a = (ev_r["ape_pts"] > 0) & (ev_a["ape_pts"] > 0)
        val_c = ev_r["valid_chg"] & ev_a["valid_chg"]
        val_m = ev_r["ape_pts"] > 0
        specs = [
            ("cell_change_mse", ev_r["eq_cell_chg_mse"], ev_a["eq_cell_chg_mse"], None, val_c),
            ("point_change_mse", ev_r["pt_cell_chg_mse"], ev_a["pt_cell_chg_mse"], ev_r["n_mdec"], val_c),
            ("point_mape_pct", ev_r["pt_cell_mape_pct"], ev_a["pt_cell_mape_pct"], ev_r["ape_pts"], val_a),
            ("cell_mape_pct", ev_r["eq_cell_mape_pct"], ev_a["eq_cell_mape_pct"], None, val_a),
            ("point_mae", m_r["pt_cell_mae_vec"], m_a["pt_cell_mae_vec"], m_r["pts"], val_m),
            ("cell_mae", m_r["eq_cell_mae_vec"], m_a["eq_cell_mae_vec"], None, val_m),
        ]
        for mname, r_vec, a_vec, w_vec, mask_vec in specs:
            wt = None if w_vec is None else w_vec[mask_vec]
            b = paired_cluster_bootstrap(r_vec[mask_vec], a_vec[mask_vec], val_clusters[mask_vec], weights=wt, n_boot=10000, seed=2026)
            boot_rows.append({
                "comparison": f"{arm_lbl} vs {ref_lbl}",
                "metric": mname,
                "n_cells": b["n_cells"],
                "n_clusters": b["n_clusters"],
                "ref_mean": round(b["a1_mean"], 7),
                "arm_mean": round(b["arm_mean"], 7),
                "paired_diff_imp": round(b["paired_diff_mean"], 7),
                "rel_imp_pct": round(b["rel_imp_pct"], 3),
                "ci95_rel_lo": round(b["rel_ci_95_lo_pct"], 3),
                "ci95_rel_hi": round(b["rel_ci_95_hi_pct"], 3),
                "prob_pos_pct": round(b["prob_positive_pct"], 2),
                "improved_cell_pct": round(b["improved_cell_pct"], 2),
            })

    _write_csv(out_dir / "phy_mamba_summary.csv", summary_rows)
    _write_csv(out_dir / "phy_mamba_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "phy_mamba_paired_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "phy_mamba_diagnostics.csv", diag_rows)
    _write_csv(out_dir / "phy_mamba_resistance_evolution.csv", r_evo_rows)

    prov = {
        "status": "PHASE_PHY_MAMBA_DONE",
        "test_accessed": False,
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "torch_version": torch.__version__,
        "mamba_ssm_version": m_ver,
        "data_hashes": data_hashes,
        "gpu_gate": gate_res,
        "runtime_logs": runtime_logs,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    write_strict_json(Path(args.prov_json), prov)
    print(f"PHASE_PHY_MAMBA_DONE — STOP (wall={prov['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
