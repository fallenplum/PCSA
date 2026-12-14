#!/usr/bin/env python3
"""Phase Core Ablation III — Stages II, III (D1/D2/D3), IV & V:
5-Seed 2x2 Factorial Analysis + Frozen-Weight Mechanism Diagnostics + Architecture Contribution Summary.

Zero parameter updates. All checkpoints SHA256-verified before loading. Test_171 strictly sealed.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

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

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    resolve_and_verify_device,
    write_strict_json,
)
from scripts.phase_core_ablation.core_ablation_models import CoreAblationNet
from scripts.phase_core_ablation_ii.core_ablation_ii_models import CoreAblationIINet
from scripts.phase_core_ablation_ii.run_core_ablation_ii import (
    SEEDS_2,
    SEEDS_5,
    _eval_single_seed,
    _multi_seed_bootstrap,
)
from scripts.phase_electrossm_lite.electrossm_lite_models import ElectroSSMLiteNet
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
    _run_aux_packed,
)
from scripts.phase_q1.run_phase_q1 import _write_csv

RC_CH_NAMES = ("q1_10s", "q2_45s", "q3_180s", "q4_900s")
RC_CH_IDXS = (5, 6, 7, 8)
CONT_CH_IDXS = tuple(range(10))  # 0..9 continuous features (10..13 are step onehot + eta_valid flag)


def _resolve_paths(var: str, sd: int, va_tag: str, lite_runs: Path, ca1_runs: Path, ca2_runs: Path, ca3_runs: Path) -> Tuple[Path, Path, Path]:
    """Return (pred_path, ckpt_path, log_path) for any (variant, seed) without touching history."""
    if var == "A0" and sd in SEEDS_2:
        return (
            lite_runs / f"ElectroSSM-Lite_s{sd}_val_{va_tag}.npz",
            lite_runs / f"ElectroSSM-Lite_s{sd}_ckpt.pt",
            lite_runs / f"ElectroSSM-Lite_s{sd}_train_log.json",
        )
    if var in ("A1", "A2") and sd in SEEDS_2:
        return (
            ca1_runs / f"{var}_s{sd}_val_{va_tag}.npz",
            ca1_runs / f"{var}_s{sd}_ckpt.pt",
            ca1_runs / f"{var}_s{sd}_train_log.json",
        )
    if var in ("A0", "A1", "A7") or (var == "A8" and sd in SEEDS_2):
        return (
            ca2_runs / f"{var}_s{sd}_val_{va_tag}.npz",
            ca2_runs / f"{var}_s{sd}_ckpt.pt",
            ca2_runs / f"{var}_s{sd}_train_log.json",
        )
    return (
        ca3_runs / f"{var}_s{sd}_val_{va_tag}.npz",
        ca3_runs / f"{var}_s{sd}_ckpt.pt",
        ca3_runs / f"{var}_s{sd}_train_log.json",
    )


def _load_frozen_model(var: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert obj.get("test_accessed", False) is False
    if var == "A0":
        m: nn.Module = ElectroSSMLiteNet("ElectroSSM-Lite")
    elif var == "A1":
        m = CoreAblationNet("A1")
    elif var == "A2":
        m = CoreAblationNet("A2")
    elif var == "A8":
        m = CoreAblationIINet("A8")
    else:
        raise ValueError(var)
    # Strip iq_mean/iq_std if loading into ElectroSSMLiteNet vs CoreAblationNet
    sd = obj["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.to(device)
    m.eval()
    return m


def _bootstrap_effect_vec(
    mat: np.ndarray,     # [n_seeds, n_valid_cells]
    clusters: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    """Fixed-seed cluster Bootstrap AND joint matched-seed + cluster Bootstrap on an effect matrix."""
    n_sd = mat.shape[0]
    per_seed = [float(np.mean(mat[s])) for s in range(n_sd)]
    mean_cell = np.mean(mat, axis=0)
    pt = float(np.mean(mean_cell))
    sd_val = float(np.std(per_seed, ddof=1)) if n_sd > 1 else 0.0

    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == c)[0] for c in uniq]
    n_c = len(uniq)
    rng = np.random.default_rng(seed)

    bf = np.empty(n_boot, dtype=np.float64)
    bj = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[k] for k in pick])
        bf[b] = float(np.mean(mean_cell[idx]))
        s_pick = rng.integers(0, n_sd, size=n_sd)
        c_pick = rng.integers(0, n_c, size=n_c)
        idx2 = np.concatenate([c_idx[k] for k in c_pick])
        bj[b] = float(np.mean(mat[s_pick][:, idx2]))

    return {
        "mean": round(pt, 7),
        "sample_sd": round(sd_val, 7),
        "per_seed": [round(x, 7) for x in per_seed],
        "fixed_ci95_lo": round(float(np.percentile(bf, 2.5)), 7),
        "fixed_ci95_hi": round(float(np.percentile(bf, 97.5)), 7),
        "fixed_neg_rate_pct": round(100.0 * float(np.mean(bf < 0.0)), 2),
        "joint_ci95_lo": round(float(np.percentile(bj, 2.5)), 7),
        "joint_ci95_hi": round(float(np.percentile(bj, 97.5)), 7),
        "joint_neg_rate_pct": round(100.0 * float(np.mean(bj < 0.0)), 2),
    }


@torch.no_grad()
def run_d1_diagnostics(
    models_a0: Dict[int, nn.Module],
    models_a2: Dict[int, nn.Module],
    data: Dict[str, Any],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """D1: Frozen-weight voltage reconstruction, RC coefficients stability, and [i, q1..q4] SVD identifiability."""
    ev_dev, ev_macro, stats = data["ev_dev"], data["ev_macro_dev"], data["stats_dev"]
    tr_dev = data["tr_dev"]
    va_sp = data["va_sp"]
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])
    n_va = len(fn_va)

    # 1. SVD identifiability of [i, q1, q2, q3, q4] on valid supervision points (VAL_183 & Train_578)
    ident_rows: List[Dict[str, Any]] = []
    for sp_name, sp_dev, ds_list in (("VAL_183", ev_dev, ds_va), ("Train_578", tr_dev, list(data["tr_sp"]["dataset"]))):
        x9 = sp_dev["x9"]
        st = sp_dev["step_id"]
        cv = sp_dev["cyc_valid"]
        uv = sp_dev["u_init_valid"]
        i_raw = x9[..., 0]
        eta_raw = x9[..., 1]
        sup = cv.unsqueeze(-1) & uv.unsqueeze(-1).unsqueeze(-1) & ((st == 0) | (st == 2)) & (i_raw.abs() >= 0.05) & torch.isfinite(eta_raw)
        iq = torch.stack([x9[..., 0], x9[..., 5], x9[..., 6], x9[..., 7], x9[..., 8]], dim=-1)

        ds_arr = np.array(ds_list)
        for d_name in ["ALL"] + sorted(set(ds_list)):
            if d_name == "ALL":
                m_d = sup
            else:
                cell_m = torch.from_numpy(ds_arr == d_name).to(device).view(-1, 1, 1)
                m_d = sup & cell_m
            pts = iq[m_d].double().cpu().numpy()
            if pts.shape[0] < 10:
                continue
            # Normalize columns by L2 norm / sqrt(N) (RMS scale) AND also report raw SVD
            s_raw = np.linalg.svd(pts / math.sqrt(pts.shape[0]), compute_uv=False)
            p_s = (s_raw ** 2) / max(float(np.sum(s_raw ** 2)), 1e-12)
            p_s = p_s[p_s > 1e-12]
            eff_rank = float(math.exp(-np.sum(p_s * np.log(p_s))))
            num_rank = int(np.sum(s_raw > 1e-3 * s_raw[0]))
            cond = float(s_raw[0] / max(s_raw[-1], 1e-12))
            ident_rows.append({
                "split": sp_name, "dataset": d_name, "n_sup_points": int(pts.shape[0]),
                "s1": round(float(s_raw[0]), 5), "s2": round(float(s_raw[1]), 5), "s3": round(float(s_raw[2]), 5),
                "s4": round(float(s_raw[3]), 5), "s5": round(float(s_raw[4]), 5),
                "effective_rank": round(eff_rank, 4), "numerical_rank_1e3": num_rank, "condition_number": round(cond, 2),
            })

    # 2. Extract R_0..R_4, eta_lin, eps, eta_hat, eta_raw per cell x seed for A0 & A2 on VAL_183
    recon_rows: List[Dict[str, Any]] = []
    rc_rows: List[Dict[str, Any]] = []

    for var, m_dict in (("A0", models_a0), ("A2", models_a2)):
        for sd in SEEDS_5:
            model = m_dict[sd]
            model.eval()
            for c_i in range(n_va):
                ci = torch.tensor([c_i], dtype=torch.long, device=device)
                si = torch.tensor([3], dtype=torch.long, device=device)
                bt = _build_batch_tensors(ev_dev, ev_macro, stats, ci, si, PREFIX_LEN)
                act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                if act_b.numel() == 0:
                    continue
                pt_act = bt["pt_in"][act_b, act_c]
                dt_act = bt["dt_sec"][act_b, act_c]
                st_act = bt["step_id"][act_b, act_c]
                z_act = bt["z_raw"][act_b, act_c]
                iq_act = bt["iq_raw"][act_b, act_c]
                eta_act = bt["eta_raw"][act_b, act_c]
                uv_act = bt["u_valid"][act_b].unsqueeze(-1) & (st_act < 3)

                max_nv = int((st_act < 3).sum(dim=1).max().item())
                L_trim = min(pt_act.shape[1], max(64, ((max_nv + 63) // 64) * 64))
                pt_act, dt_act, st_act, z_act = pt_act[:, :L_trim], dt_act[:, :L_trim], st_act[:, :L_trim], z_act[:, :L_trim]
                iq_act, eta_act, uv_act = iq_act[:, :L_trim], eta_act[:, :L_trim], uv_act[:, :L_trim]

                pt_zero = pt_act.clone()
                pt_zero[:, :, 1] = 0.0
                pt_zero[:, :, 13] = 0.0
                h_aux, r_aux, _ = model.encode_cycles_packed(pt_zero, dt_act, st_act, z_act)
                R = 0.5 * F.softplus(model.aux_r_head(r_aux))  # [n_cyc, 5]
                eps_k = 0.10 * torch.tanh(model.aux_eps_head(h_aux).squeeze(-1))
                eta_lin = torch.sum(R.unsqueeze(1) * iq_act, dim=-1)
                eta_hat = eta_lin + eps_k

                sup = uv_act & ((st_act == 0) | (st_act == 2)) & (iq_act[:, :, 0].abs() >= 0.05) & torch.isfinite(eta_act)
                if not sup.any():
                    continue
                err = (eta_hat - eta_act)
                sup_chg = sup & (st_act == 0)
                sup_dis = sup & (st_act == 2)

                rmse_all = float(torch.sqrt(torch.mean(err[sup] ** 2)).item()) * 1000.0
                mae_all = float(torch.mean(err[sup].abs()).item()) * 1000.0
                rmse_chg = float(torch.sqrt(torch.mean(err[sup_chg] ** 2)).item()) * 1000.0 if sup_chg.any() else float("nan")
                rmse_dis = float(torch.sqrt(torch.mean(err[sup_dis] ** 2)).item()) * 1000.0 if sup_dis.any() else float("nan")
                lin_rms = float(torch.sqrt(torch.mean(eta_lin[sup] ** 2)).item()) * 1000.0
                eps_rms = float(torch.sqrt(torch.mean(eps_k[sup] ** 2)).item()) * 1000.0

                recon_rows.append({
                    "variant": var, "seed": sd, "cell_idx": c_i, "dataset": ds_va[c_i], "file_name": fn_va[c_i],
                    "n_sup_pts": int(sup.sum().item()), "rmse_all_mv": round(rmse_all, 3), "mae_all_mv": round(mae_all, 3),
                    "rmse_chg_mv": round(rmse_chg, 3) if math.isfinite(rmse_chg) else "",
                    "rmse_dis_mv": round(rmse_dis, 3) if math.isfinite(rmse_dis) else "",
                    "eta_lin_rms_mv": round(lin_rms, 3), "eps_rms_mv": round(eps_rms, 3),
                })

                R_np = R.cpu().numpy()  # [n_cyc, 5] in chronological cycle order
                dR = np.abs(np.diff(R_np, axis=0)) if R_np.shape[0] >= 2 else np.zeros((1, 5), dtype=np.float32)
                row_rc: Dict[str, Any] = {
                    "variant": var, "seed": sd, "cell_idx": c_i, "dataset": ds_va[c_i], "n_valid_cycles": int(R_np.shape[0]),
                }
                for j in range(5):
                    rj = R_np[:, j]
                    iqr_j = float(np.percentile(rj, 75) - np.percentile(rj, 25))
                    med_j = float(np.median(rj))
                    abs_chg = float(np.mean(dR[:, j]))
                    norm_chg = abs_chg / max(iqr_j, 1e-6)
                    row_rc[f"R{j}_med"] = round(med_j, 5)
                    row_rc[f"R{j}_iqr"] = round(iqr_j, 5)
                    row_rc[f"R{j}_abs_dR"] = round(abs_chg, 6)
                    row_rc[f"R{j}_norm_dR"] = round(min(norm_chg, 1e4), 4)
                rc_rows.append(row_rc)

    return recon_rows, rc_rows, ident_rows


def run_d2_gradient_alignment(
    models_a0: Dict[int, nn.Module],
    models_a2: Dict[int, nn.Module],
    data: Dict[str, Any],
    device: torch.device,
    n_batches: int = 128,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """D2: Frozen-weight gradient cosine alignment between L_SOH and L_phys on 128 fixed Train_578 batches (eval mode, no step)."""
    tr_dev, tr_macro, stats, gram = data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["gram_dev"]
    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    # Pre-construct 128 fixed diagnostic batches (identical cells/prefixes/order across every model & seed!)
    rng = torch.Generator(device="cpu").manual_seed(20260301)
    perm_all = torch.cat([torch.randperm(n_pairs, generator=rng), torch.randperm(n_pairs, generator=rng)], dim=0)
    fixed_batches = [perm_all[b * BATCH_SIZE : (b + 1) * BATCH_SIZE].to(device) for b in range(n_batches)]

    per_batch_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    def _cos_from_lists(g1: List[torch.Tensor], g2: List[torch.Tensor]) -> Tuple[float, float, float, bool]:
        n1 = math.sqrt(sum(float(torch.sum(x * x).item()) for x in g1))
        n2 = math.sqrt(sum(float(torch.sum(x * x).item()) for x in g2))
        if n1 <= 1e-12 or n2 <= 1e-12:
            return float("nan"), n1, n2, True
        dot = sum(float(torch.sum(a * b).item()) for a, b in zip(g1, g2))
        return dot / (n1 * n2), n1, n2, False

    for var, m_dict in (("A0", models_a0), ("A2", models_a2)):
        var_cos_all, var_raw_r, var_clip_r, var_proj = [], [], [], []
        var_cos_in, var_cos_m0, var_cos_m1 = [], [], []
        var_zero_cnt = 0

        for sd in SEEDS_5:
            model = m_dict[sd]
            model.eval()  # Dropout OFF, autograd ON!
            named_enc = [
                (n, p) for n, p in model.named_parameters()
                if p.requires_grad and n.startswith(("in_proj.", "in_norm.", "cycle_backbone."))
            ]
            enc_params = [p for _, p in named_enc]
            idx_in = [i for i, (n, _) in enumerate(named_enc) if n.startswith(("in_proj.", "in_norm."))]
            idx_m0 = [i for i, (n, _) in enumerate(named_enc) if "layers.0." in n or "blocks.0." in n]
            idx_m1 = [i for i, (n, _) in enumerate(named_enc) if "layers.1." in n or "blocks.1." in n]

            sd_cos, sd_raw_r, sd_clip_r, sd_proj = [], [], [], []
            sd_zero = 0

            for bi, b_idx in enumerate(fixed_batches):
                ci, si = all_c[b_idx], all_si[b_idx]
                s_batch = prefix_vals[si]
                s_max_b = int(s_batch.max().item())
                bt = _build_batch_tensors(tr_dev, tr_macro, stats, ci, si, s_max_b)

                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
                )
                l_soh = _compute_soh_loss(kn, gram, ci, si)
                g_m_raw = torch.autograd.grad(l_soh, enc_params, allow_unused=True)
                g_m = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(g_m_raw, enc_params)]

                cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
                act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_batch.view(-1, 1)), as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                g_a_raw = torch.autograd.grad(ao["loss_aux"], enc_params, allow_unused=True)
                g_a = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(g_a_raw, enc_params)]

                cos_all, nm, na, is_zero = _cos_from_lists(g_m, g_a)
                cos_in, _, _, _ = _cos_from_lists([g_m[i] for i in idx_in], [g_a[i] for i in idx_in]) if idx_in else (float("nan"), 0, 0, True)
                cos_m0, _, _, _ = _cos_from_lists([g_m[i] for i in idx_m0], [g_a[i] for i in idx_m0]) if idx_m0 else (float("nan"), 0, 0, True)
                cos_m1, _, _, _ = _cos_from_lists([g_m[i] for i in idx_m1], [g_a[i] for i in idx_m1]) if idx_m1 else (float("nan"), 0, 0, True)

                if is_zero:
                    sd_zero += 1
                    var_zero_cnt += 1
                    raw_r = clip_r = proj = float("nan")
                else:
                    raw_r = na / nm
                    cap = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na)
                    clip_r = (cap * na) / nm
                    proj = cap * na * cos_all  # projection of clipped aux grad onto unit main grad direction
                    sd_cos.append(cos_all); sd_raw_r.append(raw_r); sd_clip_r.append(clip_r); sd_proj.append(proj)
                    var_cos_all.append(cos_all); var_raw_r.append(raw_r); var_clip_r.append(clip_r); var_proj.append(proj)
                    if math.isfinite(cos_in): var_cos_in.append(cos_in)
                    if math.isfinite(cos_m0): var_cos_m0.append(cos_m0)
                    if math.isfinite(cos_m1): var_cos_m1.append(cos_m1)

                per_batch_rows.append({
                    "variant": var, "seed": sd, "batch_idx": bi, "zero_grad": is_zero,
                    "cos_all": round(cos_all, 6) if math.isfinite(cos_all) else "",
                    "cos_in_proj": round(cos_in, 6) if math.isfinite(cos_in) else "",
                    "cos_mamba0": round(cos_m0, 6) if math.isfinite(cos_m0) else "",
                    "cos_mamba1": round(cos_m1, 6) if math.isfinite(cos_m1) else "",
                    "norm_main": round(nm, 6), "norm_aux_raw": round(na, 6),
                    "raw_ratio": round(raw_r, 4) if math.isfinite(raw_r) else "",
                    "clipped_ratio": round(clip_r, 4) if math.isfinite(clip_r) else "",
                    "aux_proj_on_main": round(proj, 7) if math.isfinite(proj) else "",
                })

            c_arr = np.asarray(sd_cos, dtype=np.float64)
            summary_rows.append({
                "scope": f"{var}_s{sd}_frozen", "variant": var, "seed": str(sd), "n_batches": n_batches, "zero_grad_count": sd_zero,
                "cos_mean": round(float(np.mean(c_arr)), 5), "cos_median": round(float(np.median(c_arr)), 5),
                "cos_p10": round(float(np.percentile(c_arr, 10)), 5), "cos_p25": round(float(np.percentile(c_arr, 25)), 5),
                "cos_p75": round(float(np.percentile(c_arr, 75)), 5), "cos_p90": round(float(np.percentile(c_arr, 90)), 5),
                "neg_cos_pct": round(100.0 * float(np.mean(c_arr < 0.0)), 2),
                "raw_ratio_mean": round(float(np.mean(sd_raw_r)), 3), "clipped_ratio_mean": round(float(np.mean(sd_clip_r)), 4),
                "aux_proj_mean": round(float(np.mean(sd_proj)), 7),
                "cos_in_proj_mean": "", "cos_mamba0_mean": "", "cos_mamba1_mean": "",
            })

        ca = np.asarray(var_cos_all, dtype=np.float64)
        summary_rows.append({
            "scope": f"{var}_ALL5_frozen", "variant": var, "seed": "ALL5", "n_batches": n_batches * len(SEEDS_5), "zero_grad_count": var_zero_cnt,
            "cos_mean": round(float(np.mean(ca)), 5), "cos_median": round(float(np.median(ca)), 5),
            "cos_p10": round(float(np.percentile(ca, 10)), 5), "cos_p25": round(float(np.percentile(ca, 25)), 5),
            "cos_p75": round(float(np.percentile(ca, 75)), 5), "cos_p90": round(float(np.percentile(ca, 90)), 5),
            "neg_cos_pct": round(100.0 * float(np.mean(ca < 0.0)), 2),
            "raw_ratio_mean": round(float(np.mean(var_raw_r)), 3), "clipped_ratio_mean": round(float(np.mean(var_clip_r)), 4),
            "aux_proj_mean": round(float(np.mean(var_proj)), 7),
            "cos_in_proj_mean": round(float(np.mean(var_cos_in)), 5) if var_cos_in else "",
            "cos_mamba0_mean": round(float(np.mean(var_cos_m0)), 5) if var_cos_m0 else "",
            "cos_mamba1_mean": round(float(np.mean(var_cos_m1)), 5) if var_cos_m1 else "",
        })

    return per_batch_rows, summary_rows


def run_d3_rc_attribution_and_intervention(
    models_a0: Dict[int, nn.Module],
    models_a1: Dict[int, nn.Module],
    data: Dict[str, Any],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """D3: Input x Gradient RC attribution at separate horizons h={100,500,1000} + frozen RC zeroing intervention."""
    ev_dev, ev_macro, stats, M_B3 = data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"]
    va_sp, anchor_va = data["va_sp"], data["anchor_va"]
    ds_va = list(va_sp["dataset"])
    n_va = len(ds_va)
    horizons = (100, 500, 1000)

    # 1. Input x Gradient separately per horizon h in {100, 500, 1000}
    attr_rows: List[Dict[str, Any]] = []
    chunk_sz = 32
    for var, m_dict in (("A0", models_a0), ("A1", models_a1)):
        for sd in SEEDS_5:
            model = m_dict[sd]
            model.eval()
            for si_i, S in enumerate(PREFIX_GRID):
                for h_val in horizons:
                    h_col = M_B3[:, h_val - 1]  # [36]
                    cell_rc = np.zeros((n_va, 4), dtype=np.float64)
                    cell_cont = np.zeros((n_va,), dtype=np.float64)

                    for st_i in range(0, n_va, chunk_sz):
                        ed_i = min(n_va, st_i + chunk_sz)
                        ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                        si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                        s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                        bt = _build_batch_tensors(ev_dev, ev_macro, stats, ci, si_v, S)

                        pt_req = bt["pt_in"].detach().clone().requires_grad_(True)
                        kn, _ = model.forward_b3_knots(
                            pt_req, bt["dt_sec"], bt["step_id"], bt["z_raw"],
                            bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                        )
                        y_h = (kn * h_col.unsqueeze(0)).sum(dim=-1)  # [B] SOH delta at exact horizon h
                        g_pt = torch.autograd.grad(y_h.sum(), pt_req)[0].detach()
                        ixg = (pt_req.detach() * g_pt).abs()  # [B, S, L, 14]

                        cyc_idx = torch.arange(1, S + 1, device=device).unsqueeze(0)
                        vm = (bt["cyc_valid"] & (cyc_idx <= S)).unsqueeze(-1) & (bt["step_id"] < 3)  # [B, S, L]
                        vm_f = vm.float().unsqueeze(-1)
                        cnt = vm.float().sum(dim=(1, 2)).clamp_min(1.0)  # [B]
                        mean_ch = (ixg * vm_f).sum(dim=(1, 2)) / cnt.unsqueeze(-1)  # [B, 14]
                        mean_ch_np = mean_ch.cpu().numpy()
                        cell_rc[st_i:ed_i, :] = mean_ch_np[:, RC_CH_IDXS]
                        cell_cont[st_i:ed_i] = np.sum(mean_ch_np[:, CONT_CH_IDXS], axis=-1)

                    rc_tot = np.sum(cell_rc, axis=-1)
                    rc_share = rc_tot / np.maximum(cell_cont, 1e-12)
                    attr_rows.append({
                        "variant": var, "seed": sd, "S": S, "h": h_val,
                        "q1_10s_attr": round(float(np.mean(cell_rc[:, 0])), 7),
                        "q2_45s_attr": round(float(np.mean(cell_rc[:, 1])), 7),
                        "q3_180s_attr": round(float(np.mean(cell_rc[:, 2])), 7),
                        "q4_900s_attr": round(float(np.mean(cell_rc[:, 3])), 7),
                        "rc_total_attr": round(float(np.mean(rc_tot)), 7),
                        "cont10_total_attr": round(float(np.mean(cell_cont)), 7),
                        "rc_share_of_cont_pct": round(100.0 * float(np.mean(rc_share)), 2),
                    })

    # 2. Frozen RC input zeroing intervention on standardized input (VAL_183)
    interventions = [
        ("baseline_intact", ()),
        ("zero_q1_10s", (5,)),
        ("zero_q2_45s", (6,)),
        ("zero_q3_180s", (7,)),
        ("zero_q4_900s", (8,)),
        ("zero_all_rc_5to9", (5, 6, 7, 8)),
    ]
    interv_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for var, m_dict in (("A0", models_a0), ("A1", models_a1)):
            for sd in SEEDS_5:
                model = m_dict[sd]
                model.eval()
                base_delta = None
                base_mse = None
                for int_name, zero_chs in interventions:
                    deltas = np.zeros((n_va, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
                    for si_i, S in enumerate(PREFIX_GRID):
                        for st_i in range(0, n_va, 64):
                            ed_i = min(n_va, st_i + 64)
                            ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                            si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                            s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                            bt = _build_batch_tensors(ev_dev, ev_macro, stats, ci, si_v, S)
                            pt_use = bt["pt_in"].clone()
                            for ch in zero_chs:
                                pt_use[:, :, :, ch] = 0.0
                            kn, _ = model.forward_b3_knots(
                                pt_use, bt["dt_sec"], bt["step_id"], bt["z_raw"],
                                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                            )
                            deltas[st_i:ed_i, si_i, :] = (kn @ M_B3).cpu().numpy().astype(np.float32)

                    ev_i = _eval_single_seed(deltas, va_sp, anchor_va)
                    mse_i = float(ev_i["overall"]["cell_change_mse"])
                    mape_i = float(ev_i["overall"]["point_mape_pct"])
                    if int_name == "baseline_intact":
                        base_delta = deltas
                        base_mse = mse_i
                        mean_abs_dy = 0.0
                        dmse = 0.0
                        rel_dmse = 0.0
                    else:
                        assert base_delta is not None and base_mse is not None
                        mean_abs_dy = float(np.mean(np.abs(deltas - base_delta)))
                        dmse = mse_i - base_mse
                        rel_dmse = 100.0 * dmse / max(base_mse, 1e-12)
                    interv_rows.append({
                        "variant": var, "seed": sd, "intervention": int_name,
                        "cell_change_mse": round(mse_i, 7), "delta_mse": round(dmse, 7),
                        "rel_delta_mse_pct": round(rel_dmse, 2), "point_mape_pct": round(mape_i, 4),
                        "mean_abs_pred_shift": round(mean_abs_dy, 6),
                    })

    return attr_rows, interv_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Core Ablation III: Stage II-V Analysis & D1-D3 Diagnostics")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--ca1-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation")
    ap.add_argument("--ca2-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_ii")
    ap.add_argument("--ca3-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_iii")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_core_ablation_iii")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lite_runs, ca1_runs, ca2_runs, ca3_runs = Path(args.lite_runs_dir), Path(args.ca1_runs_dir), Path(args.ca2_runs_dir), Path(args.ca3_runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])

    # =========================================================================
    # Stage II: 5-Seed 2x2 Factorial Analysis (A0, A1, A2, A8) + A7 reference
    # =========================================================================
    fac_vars = ("A0", "A1", "A2", "A8")
    evals: Dict[str, Dict[int, Dict[str, Any]]] = {}
    logs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    receipt_arts: Dict[str, Any] = {}

    for var in ("A0", "A1", "A2", "A8", "A7"):
        evals[var], logs[var], receipt_arts[var] = {}, {}, {}
        for sd in SEEDS_5:
            pp, cp, lp = _resolve_paths(var, sd, va_tag, lite_runs, ca1_runs, ca2_runs, ca3_runs)
            assert pp.exists() and cp.exists(), f"Missing {var} s={sd}: {pp} / {cp}"
            dp = np.load(pp, allow_pickle=False)["delta_pred"].astype(np.float32)
            evals[var][sd] = _eval_single_seed(dp, va_sp, anchor_va)
            logs[var][sd] = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
            receipt_arts[var][f"s{sd}"] = {
                "pred_path": str(pp), "pred_sha256": _sha256_file(pp),
                "ckpt_path": str(cp), "ckpt_sha256": _sha256_file(cp),
            }

    valid_chg = evals["A0"][42]["valid_chg"]
    ds_names = sorted(evals["A0"][42]["by_dataset"].keys())
    ds_arr_valid = np.array(ds_va)[valid_chg]

    # Build summary, per_seed, per_cell_seed CSVs
    sum_rows, seed_rows, cell_seed_rows = [], [], []
    for var in fac_vars:
        for label_s, sds in (("5-seed", SEEDS_5), ("2-seed_hist_ref", SEEDS_2)):
            c_mses = [float(evals[var][s]["overall"]["cell_change_mse"]) for s in sds]
            p_mses = [float(evals[var][s]["overall"]["point_change_mse"]) for s in sds]
            pt_mapes = [float(evals[var][s]["overall"]["point_mape_pct"]) for s in sds]
            c_mapes = [float(evals[var][s]["overall"]["cell_mape_pct"]) for s in sds]
            pt_maes = [float(evals[var][s]["mae"]["point_mae"]) for s in sds]
            macros = [float(evals[var][s]["macro_ds_mse"]) for s in sds]
            sum_rows.append({
                "variant": var, "seed_set": label_s, "n_seeds": len(sds),
                "rc_input": var in ("A0", "A1"), "rc_aux": var in ("A0", "A2"),
                "cell_change_mse_mean": round(float(np.mean(c_mses)), 7),
                "cell_change_mse_sd": round(float(np.std(c_mses, ddof=1)), 7),
                "point_change_mse_mean": round(float(np.mean(p_mses)), 7),
                "point_mape_pct_mean": round(float(np.mean(pt_mapes)), 4),
                "cell_mape_pct_mean": round(float(np.mean(c_mapes)), 4),
                "point_mae_mean": round(float(np.mean(pt_maes)), 5),
                "macro_ds_mse_mean": round(float(np.mean(macros)), 7),
            })
        for sd in SEEDS_5:
            ev = evals[var][sd]
            seed_rows.append({
                "variant": var, "seed": sd,
                "cell_change_mse": round(float(ev["overall"]["cell_change_mse"]), 7),
                "point_change_mse": round(float(ev["overall"]["point_change_mse"]), 7),
                "point_mape_pct": round(float(ev["overall"]["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(ev["overall"]["cell_mape_pct"]), 4),
                "point_mae": round(float(ev["mae"]["point_mae"]), 5),
                "macro_ds_mse": round(float(ev["macro_ds_mse"]), 7),
            })
            for i in range(len(fn_va)):
                cell_seed_rows.append({
                    "variant": var, "seed": sd, "cell_idx": i, "dataset": ds_va[i], "file_name": fn_va[i],
                    "aging_condition_id": int(ac_va[i]),
                    "eq_cell_chg_mse": round(float(ev["cell_vec"][i]), 8) if np.isfinite(ev["cell_vec"][i]) else "",
                })

    print("\n=== STAGE II: 5-SEED 2x2 FACTORIAL SUMMARY (A0, A1, A2, A8) ===", flush=True)
    for r in sum_rows:
        if r["seed_set"] == "5-seed":
            print(f"  {r['variant']} (RC={int(r['rc_input'])}, Aux={int(r['rc_aux'])}) | CellMSE={r['cell_change_mse_mean']:.7f} ± {r['cell_change_mse_sd']:.7f} | PtMAPE={r['point_mape_pct_mean']:.4f}% | Macro={r['macro_ds_mse_mean']:.7f}", flush=True)

    def _mat(v: str, sds: Tuple[int, ...]) -> np.ndarray:
        return np.stack([evals[v][s]["cell_vec"][valid_chg] for s in sds], axis=0)

    # 4 Simple Effects (5-seed primary + 2-seed historical ref)
    simple_rows = []
    for label, ref_k, cand_k in (
        ("A0 vs A1 (Aux effect WITH RC input)", "A1", "A0"),
        ("A2 vs A8 (Aux effect WITHOUT RC input)", "A8", "A2"),
        ("A0 vs A8 (Full physics vs No-RC No-Aux)", "A8", "A0"),
        ("A1 vs A8 (RC input effect WITHOUT Aux)", "A8", "A1"),
    ):
        for s_tag, sds in (("5-seed", SEEDS_5), ("2-seed_hist_ref", SEEDS_2)):
            r_m, c_m = _mat(ref_k, sds), _mat(cand_k, sds)
            b = _multi_seed_bootstrap(r_m, c_m, ac_va[valid_chg])
            eff = _bootstrap_effect_vec(c_m - r_m, ac_va[valid_chg])
            simple_rows.append({
                "comparison": label, "seed_set": s_tag, "ref": ref_k, "cand": cand_k,
                "ref_mse": b["ref_mse"], "cand_mse": b["cand_mse"],
                "delta_cand_minus_ref_mean": eff["mean"], "delta_sample_sd": eff["sample_sd"],
                "per_seed_deltas": json.dumps(eff["per_seed"]),
                "rel_error_reduction_pct": b["rel_error_reduction_pct"],
                "fixed_rel_ci95_lo_pct": b["fixed_seed_ci95_lo_pct"], "fixed_rel_ci95_hi_pct": b["fixed_seed_ci95_hi_pct"],
                "joint_rel_ci95_lo_pct": b["joint_seed_cluster_ci95_lo_pct"], "joint_rel_ci95_hi_pct": b["joint_seed_cluster_ci95_hi_pct"],
                "seed_wins": b["seed_wins"], "fixed_boot_positive_rate_pct": b["fixed_seed_boot_positive_rate_pct"],
            })
            if s_tag == "5-seed":
                print(f"  [SIMPLE 5-SEED] {label:42s} | red={b['rel_error_reduction_pct']:+.2f}% | fixed95=[{b['fixed_seed_ci95_lo_pct']:+.2f}%, {b['fixed_seed_ci95_hi_pct']:+.2f}%] | joint95=[{b['joint_seed_cluster_ci95_lo_pct']:+.2f}%, {b['joint_seed_cluster_ci95_hi_pct']:+.2f}%] | wins={b['seed_wins']}", flush=True)

    # Main Effects & Interaction I = (A0 - A1) - (A2 - A8)
    inter_rows = []
    for s_tag, sds in (("5-seed", SEEDS_5), ("2-seed_hist_ref", SEEDS_2)):
        m0, m1, m2, m8 = _mat("A0", sds), _mat("A1", sds), _mat("A2", sds), _mat("A8", sds)
        for ename, emat in (
            ("Main Effect: RC Input (mean(A0-A2, A1-A8))", 0.5 * ((m0 - m2) + (m1 - m8))),
            ("Main Effect: RC Aux Training (mean(A0-A1, A2-A8))", 0.5 * ((m0 - m1) + (m2 - m8))),
            ("Interaction: I = (A0 - A1) - (A2 - A8)", (m0 - m1) - (m2 - m8)),
        ):
            st = _bootstrap_effect_vec(emat, ac_va[valid_chg])
            inter_rows.append({
                "effect": ename, "seed_set": s_tag, "n_seeds": len(sds),
                "effect_mean": st["mean"], "sample_sd": st["sample_sd"], "per_seed": json.dumps(st["per_seed"]),
                "fixed_ci95_lo": st["fixed_ci95_lo"], "fixed_ci95_hi": st["fixed_ci95_hi"], "fixed_neg_rate_pct": st["fixed_neg_rate_pct"],
                "joint_ci95_lo": st["joint_ci95_lo"], "joint_ci95_hi": st["joint_ci95_hi"], "joint_neg_rate_pct": st["joint_neg_rate_pct"],
            })
            if s_tag == "5-seed":
                print(f"  [2x2 5-SEED] {ename:50s} | mean={st['mean']:+.7f} ± {st['sample_sd']:.7f} | fixed95=[{st['fixed_ci95_lo']:+.7f}, {st['fixed_ci95_hi']:+.7f}] | joint95=[{st['joint_ci95_lo']:+.7f}, {st['joint_ci95_hi']:+.7f}]", flush=True)

    # Per-domain & Leave-One-Domain-Out sensitivity (5-seed)
    m0_5, m1_5, m2_5, m8_5 = _mat("A0", SEEDS_5), _mat("A1", SEEDS_5), _mat("A2", SEEDS_5), _mat("A8", SEEDS_5)
    dom_sens_rows = []
    for d in ds_names:
        dm = ds_arr_valid == d
        dom_sens_rows.append({
            "mode": "single_domain", "domain": d, "n_cells": int(dm.sum()),
            "a0_mse": round(float(np.mean(m0_5[:, dm])), 7), "a1_mse": round(float(np.mean(m1_5[:, dm])), 7),
            "a2_mse": round(float(np.mean(m2_5[:, dm])), 7), "a8_mse": round(float(np.mean(m8_5[:, dm])), 7),
            "a0_minus_a1": round(float(np.mean((m0_5 - m1_5)[:, dm])), 7),
            "a2_minus_a8": round(float(np.mean((m2_5 - m8_5)[:, dm])), 7),
            "a0_minus_a8": round(float(np.mean((m0_5 - m8_5)[:, dm])), 7),
            "interaction_I": round(float(np.mean(((m0_5 - m1_5) - (m2_5 - m8_5))[:, dm])), 7),
            "interaction_fixed_ci95_lo": "", "interaction_fixed_ci95_hi": "",
        })
    for d in ds_names:
        dm = ds_arr_valid != d
        st_lodo = _bootstrap_effect_vec(((m0_5 - m1_5) - (m2_5 - m8_5))[:, dm], ac_va[valid_chg][dm])
        dom_sens_rows.append({
            "mode": "leave_one_domain_out", "domain": f"excl_{d}", "n_cells": int(dm.sum()),
            "a0_mse": round(float(np.mean(m0_5[:, dm])), 7), "a1_mse": round(float(np.mean(m1_5[:, dm])), 7),
            "a2_mse": round(float(np.mean(m2_5[:, dm])), 7), "a8_mse": round(float(np.mean(m8_5[:, dm])), 7),
            "a0_minus_a1": round(float(np.mean((m0_5 - m1_5)[:, dm])), 7),
            "a2_minus_a8": round(float(np.mean((m2_5 - m8_5)[:, dm])), 7),
            "a0_minus_a8": round(float(np.mean((m0_5 - m8_5)[:, dm])), 7),
            "interaction_I": st_lodo["mean"],
            "interaction_fixed_ci95_lo": st_lodo["fixed_ci95_lo"], "interaction_fixed_ci95_hi": st_lodo["fixed_ci95_hi"],
        })

    # =========================================================================
    # Stage III: Frozen-Weight Mechanism Diagnostics (D1, D2, D3)
    # =========================================================================
    print("\n=== STAGE III: LOADING FROZEN SHA256-VERIFIED CHECKPOINTS (A0, A1, A2) ===", flush=True)
    models_a0 = {sd: _load_frozen_model("A0", Path(receipt_arts["A0"][f"s{sd}"]["ckpt_path"]), device) for sd in SEEDS_5}
    models_a1 = {sd: _load_frozen_model("A1", Path(receipt_arts["A1"][f"s{sd}"]["ckpt_path"]), device) for sd in SEEDS_5}
    models_a2 = {sd: _load_frozen_model("A2", Path(receipt_arts["A2"][f"s{sd}"]["ckpt_path"]), device) for sd in SEEDS_5}

    print("Running D1 (Voltage Reconstruction, RC Coeffs & SVD Identifiability)...", flush=True)
    d1_recon, d1_rc, d1_ident = run_d1_diagnostics(models_a0, models_a2, data, device)
    for var in ("A0", "A2"):
        vr = [r["rmse_all_mv"] for r in d1_recon if r["variant"] == var]
        vl = [r["eta_lin_rms_mv"] for r in d1_recon if r["variant"] == var]
        ve = [r["eps_rms_mv"] for r in d1_recon if r["variant"] == var]
        print(f"  [D1 {var} 5-seed] cell-mean vRMSE={np.mean(vr):.2f}mV | lin_RMS={np.mean(vl):.2f}mV | eps_RMS={np.mean(ve):.2f}mV", flush=True)

    print("Running D2 (Gradient Direction Alignment on 128 fixed Train_578 batches)...", flush=True)
    d2_batch, d2_sum = run_d2_gradient_alignment(models_a0, models_a2, data, device, n_batches=128)
    # Append separately labeled A2 real-training cos statistics from s={7,123,3407} logs
    a2_rt_cos = [logs["A2"][sd].get("real_train_cos_mean") for sd in (7, 123, 3407) if logs["A2"][sd].get("real_train_cos_mean") is not None]
    a2_rt_neg = [logs["A2"][sd].get("real_train_neg_cos_pct") for sd in (7, 123, 3407) if logs["A2"][sd].get("real_train_neg_cos_pct") is not None]
    if a2_rt_cos:
        d2_sum.append({
            "scope": "A2_real_training_s7_123_3407_SEPARATE", "variant": "A2", "seed": "7,123,3407", "n_batches": 4380 * 3, "zero_grad_count": 0,
            "cos_mean": round(float(np.mean(a2_rt_cos)), 5), "cos_median": "", "cos_p10": "", "cos_p25": "", "cos_p75": "", "cos_p90": "",
            "neg_cos_pct": round(float(np.mean(a2_rt_neg)), 2), "raw_ratio_mean": "", "clipped_ratio_mean": 0.15,
            "aux_proj_mean": "", "cos_in_proj_mean": "", "cos_mamba0_mean": "", "cos_mamba1_mean": "",
        })
    for r in d2_sum:
        if "ALL5" in r["scope"] or "SEPARATE" in r["scope"]:
            print(f"  [D2 {r['scope']}] cos_mean={r['cos_mean']} | neg_cos%={r['neg_cos_pct']}% | in={r['cos_in_proj_mean']} m0={r['cos_mamba0_mean']} m1={r['cos_mamba1_mean']}", flush=True)

    print("Running D3 (RC Input Attribution h={100,500,1000} & Frozen Intervention)...", flush=True)
    d3_attr, d3_interv = run_d3_rc_attribution_and_intervention(models_a0, models_a1, data, device)
    for var in ("A0", "A1"):
        sh = [r["rc_share_of_cont_pct"] for r in d3_attr if r["variant"] == var]
        zall = [r["rel_delta_mse_pct"] for r in d3_interv if r["variant"] == var and r["intervention"] == "zero_all_rc_5to9"]
        print(f"  [D3 {var} 5-seed] RC_share_of_cont={np.mean(sh):.2f}% | zero_all_rc rel_dMSE={np.mean(zall):+.2f}%", flush=True)

    # =========================================================================
    # Stage V: Architecture Contribution Summary (Zero New Training)
    # =========================================================================
    arch_rows = []
    # Fair 2-seed (42, 2024) comparison with certified external baselines
    for var, label, params_tot, params_inf in (
        ("A0", "ElectroSSM-Lite (A0: 完整物理+单圈Mamba2)", 176042, 170788),
        ("A1", "A1 (单圈Mamba2+RC输入, 无物理辅助)", 170788, 170788),
        ("A8", "A8 (无RC响应输入及物理辅助版本)", 170788, 170788),
        ("A7", "A7 (跨圈Mamba2+RC输入, 无物理辅助)", 172516, 172516),
    ):
        c2 = [float(evals[var][s]["overall"]["cell_change_mse"]) for s in SEEDS_2]
        m2 = [float(evals[var][s]["overall"]["point_mape_pct"]) for s in SEEDS_2]
        d2 = [float(evals[var][s]["macro_ds_mse"]) for s in SEEDS_2]
        arch_rows.append({
            "comparison_group": "2-seed_fair_with_external (42,2024)", "model": label,
            "total_params": params_tot, "infer_params": params_inf,
            "cell_change_mse": round(float(np.mean(c2)), 7), "point_mape_pct": round(float(np.mean(m2)), 4),
            "macro_ds_mse": round(float(np.mean(d2)), 7),
        })
    # External baselines from certified reports (zero retraining)
    ext_refs = [
        ("LiPM-TrainOnly (Official, 5.51M)", 5510311, 5510311, 0.0007210, 2.2312, 0.0006714),
        ("PG-LSTM (Implemented, 296K)", 295554, 295554, 0.0007385, 2.1198, 0.0006485),
        ("CPMLP (Official BMF Repo, 2.80M)", 2796168, 2795912, 0.0008057, 2.1723, 0.0007378),
        ("CPTransformer (Official BMF Repo, 128.7M/64.7M)", 128655376, 64650120, 0.0008323, 2.2151, 0.0008077),
        ("BatteryMFormer-Full (Official, 24.4M/5.13M)", 24422675, 5126025, 0.0008362, 2.1644, 0.0007819),
        ("CP-Mamba (Implemented, 64.7M)", 64728440, 64728440, 0.0008764, 2.2631, 0.0007771),
        ("PINN4SOH-Traj (Official, 14.0K/7.9K)", 14022, 7901, 0.0009964, 2.5145, 0.0009648),
    ]
    for nm, tp, ip, cm, pm, mm in ext_refs:
        arch_rows.append({
            "comparison_group": "2-seed_fair_with_external (42,2024)", "model": nm,
            "total_params": tp, "infer_params": ip,
            "cell_change_mse": cm, "point_mape_pct": pm, "macro_ds_mse": mm,
        })
    # Separate 5-seed table for A0, A1, A2, A8, A7
    for var, label, tp, ip in (
        ("A0", "ElectroSSM-Lite (A0)", 176042, 170788),
        ("A1", "A1 (w/o Physics Loss)", 170788, 170788),
        ("A8", "A8 (无RC响应输入及物理辅助版本)", 170788, 170788),
        ("A2", "A2 (w/o RC Input, w/ Physics)", 176042, 170788),
        ("A7", "A7 (Cross-Cycle Mamba2)", 172516, 172516),
    ):
        c5 = [float(evals[var][s]["overall"]["cell_change_mse"]) for s in SEEDS_5]
        m5 = [float(evals[var][s]["overall"]["point_mape_pct"]) for s in SEEDS_5]
        d5 = [float(evals[var][s]["macro_ds_mse"]) for s in SEEDS_5]
        arch_rows.append({
            "comparison_group": "5-seed_ablation (7,42,123,2024,3407)", "model": label,
            "total_params": tp, "infer_params": ip,
            "cell_change_mse": round(float(np.mean(c5)), 7), "point_mape_pct": round(float(np.mean(m5)), 4),
            "macro_ds_mse": round(float(np.mean(d5)), 7),
        })

    # Write ALL 14 CSVs + repro receipt JSON
    _write_csv(out_dir / "factorial_5seed_summary.csv", sum_rows)
    _write_csv(out_dir / "factorial_5seed_per_seed.csv", seed_rows)
    _write_csv(out_dir / "factorial_5seed_per_cell_seed.csv", cell_seed_rows)
    _write_csv(out_dir / "factorial_5seed_simple_effects.csv", simple_rows)
    _write_csv(out_dir / "factorial_5seed_interaction.csv", inter_rows)
    _write_csv(out_dir / "factorial_5seed_domain_sensitivity.csv", dom_sens_rows)
    _write_csv(out_dir / "d1_voltage_reconstruction.csv", d1_recon)
    _write_csv(out_dir / "d1_rc_coefficients_per_cycle.csv", d1_rc)
    _write_csv(out_dir / "d1_rc_identifiability.csv", d1_ident)
    _write_csv(out_dir / "d2_gradient_alignment_per_batch.csv", d2_batch)
    _write_csv(out_dir / "d2_gradient_alignment_summary.csv", d2_sum)
    _write_csv(out_dir / "d3_rc_attribution.csv", d3_attr)
    _write_csv(out_dir / "d3_frozen_rc_intervention.csv", d3_interv)
    _write_csv(out_dir / "architecture_contribution_summary.csv", arch_rows)

    write_strict_json(out_dir / "core_ablation_iii_repro_receipt.json", {
        "experiment": "Phase Core Ablation III (5-Seed 2x2 Factorial + D1/D2/D3 Frozen Mechanism Diagnostics)",
        "base_commit": "45a13b3ad81d977097eb85035f5bf214bb1a70ef",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "artifacts": receipt_arts,
        "d2_config": {"n_fixed_batches": 128, "batch_size": BATCH_SIZE, "seed_batch_gen": 20260301, "eval_mode_dropout_off": True},
        "d3_config": {"horizons": [100, 500, 1000], "rc_channels": list(RC_CH_IDXS), "cont_channels": list(CONT_CH_IDXS)},
    })
    print(f"\n[CA3_ALL_DONE] Saved all 15 CSV/JSON files to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
