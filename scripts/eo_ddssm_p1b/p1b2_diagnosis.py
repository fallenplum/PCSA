"""EO-DDSSM P1-B2-Diagnosis: zero-training, source-only outside-support extrapolation failure attribution.

Strict invariants:
- ZERO new training and ZERO parameter updates (all 16 sealed checkpoints frozen).
- ZERO target-domain reads (only authenticated source-train/source-val archives and already-committed P1-B1 CSVs).
- Outputs:
  - research/eo_ddssm_p1b/P1B2_SUPPORT_AUDIT.csv
  - research/eo_ddssm_p1b/P1B2_TIME_DYNAMICS.csv
  - research/eo_ddssm_p1b/P1B2_GRADIENT_CONFLICT.csv
  - .cache/eo_ddssm_p1b/p1b2_supplement_summary.json (local diagnostic summary for report drafting)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1a_p2a import p1_runner as p1a_r
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha
from . import p1b1_runner as p1b1
from . import router as r_mod

BASIS_NAMES: Tuple[str, ...] = (
    "phi1_t_div_5",
    "phi2_log1p_t",
    "phi3_sin_t",
    "phi4_exp_0p15",
    "phi5_exp_0p50",
    "phi6_exp_2p00",
)

TIME_GRID_ABS_CYCLES: Tuple[int, ...] = (
    100, 101, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
    1200, 1400, 1600, 1800, 2000, 2200, 2400, 2472, 2600, 2800, 3000,
    3187, 3200, 3400, 3600, 3800, 4000, 4200, 4400, 4600, 4800, 4884, 5000,
)

PARAM_GROUP_ORDER: Tuple[str, ...] = (
    "observer",
    "point_encoder",
    "record_proj",
    "module2",
    "head_anchor",
    "head_query",
    "shared_backbone_all",
    "all_trainable",
)


def _basis_derivatives(t: torch.Tensor) -> torch.Tensor:
    """Exact analytic first derivatives d(phi_k)/dt matching FutureReadoutHead.build_time_features."""
    return torch.stack(
        (
            torch.full_like(t, 1.0 / 5.0),
            1.0 / (1.0 + t),
            torch.cos(t),
            torch.exp(-t / 0.15) / 0.15,
            torch.exp(-t / 0.5) / 0.5,
            torch.exp(-t / 2.0) / 2.0,
        ),
        dim=-1,
    )


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Representation-invariant linear CKA between two [N, D] matrices."""
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.astype(np.float64).mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((xc.T @ yc) ** 2))
    hsic_xx = float(np.sum((xc.T @ xc) ** 2))
    hsic_yy = float(np.sum((yc.T @ yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-30))
    return float(hsic_xy / denom)


def _pairwise_dist_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of upper-triangular pairwise L2 cell distances."""
    dx = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    dy = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    iu = np.triu_indices(x.shape[0], k=1)
    vx, vy = dx[iu], dy[iu]
    if vx.std() < 1e-12 or vy.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(vx, vy)[0, 1])


def _param_group_map(model: r_mod.P1BAsymmetricModel) -> Dict[str, List[torch.nn.Parameter]]:
    core = model.core
    obs_p = [p for p in core.intra_encoder.observer.parameters() if p.requires_grad]
    pt_p = [p for p in core.intra_encoder.point_encoder.parameters() if p.requires_grad]
    rp_p = [p for p in core.record_proj.parameters() if p.requires_grad]
    m2_p = [p for p in core.module2.parameters() if p.requires_grad]
    ha_p = [p for p in core.head.anchor_mlp.parameters() if p.requires_grad]
    hq_p = [p for p in core.head.query_mlp.parameters() if p.requires_grad]
    shared = obs_p + pt_p + rp_p + m2_p
    all_p = shared + ha_p + hq_p
    assert sum(p.numel() for p in all_p) == r_mod.P1B_EXPECTED_PARAMS
    return {
        "observer": obs_p,
        "point_encoder": pt_p,
        "record_proj": rp_p,
        "module2": m2_p,
        "head_anchor": ha_p,
        "head_query": hq_p,
        "shared_backbone_all": shared,
        "all_trainable": all_p,
    }


def _load_frozen_unit(
    unit: Mapping[str, Any],
    seal: Mapping[str, Any],
    cal: Mapping[str, Any],
    p1a_fits_dir: Path,
    device: torch.device,
) -> r_mod.P1BAsymmetricModel:
    uname = unit["name"]
    arm = unit["arm"]
    seed = int(unit["seed"])
    if unit["reuse_from_p1a"]:
        p1a_uname = f"{unit['fold']}__{unit['p1a_arm']}__{seed}"
        ckpt_path = p1a_fits_dir / p1a_uname / "selected.pt"
    else:
        ckpt_path = p1b1.P1B1_FITS_DIR / uname / "selected.pt"
    actual_sha = sha(ckpt_path)
    expected_sha = seal["units"][uname]["checkpoint_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(f"Checkpoint SHA mismatch for {uname}: {actual_sha} != {expected_sha}")
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = r_mod.P1BAsymmetricModel(arm, cal, seed=seed).to(device=device, dtype=torch.float32)
    model.core.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model


# =============================================================================
# Section 1: Source Support Boundary Audit
# =============================================================================
def run_support_audit(
    source_packs: Mapping[Tuple[str, str], Mapping[str, np.ndarray]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {"by_fold_domain": {}, "window_overlap": {}}

    for fold in p1a_c.FOLDS:
        cert_max = int(p1a_r.SOURCE_MAX_QUERY[fold])
        tr = source_packs[(fold, "train")]
        va = source_packs[(fold, "val")]
        q_rec = np.asarray(tr["query_records"], dtype=np.int64)
        dense_cycles = np.arange(1, 5001, dtype=np.int64)

        # Check window overlaps strictly without altering historical windows
        out_l, out_r = cert_max + 1, 5000
        ov_far800 = max(0, min(800, out_r) - max(501, out_l) + 1)
        ov_far1000 = max(0, min(1000, out_r) - max(501, out_l) + 1)
        ov_tail = max(0, min(5000, out_r) - max(1001, out_l) + 1)
        extra["window_overlap"][fold] = {
            "certified_source_max_query": cert_max,
            "outside_window": [out_l, out_r],
            "far800_window": [501, 800],
            "far1000_window": [501, 1000],
            "tail_window": [1001, 5000],
            "overlap_far800_outside_cycles": ov_far800,
            "overlap_far1000_outside_cycles": ov_far1000,
            "overlap_tail_outside_cycles": ov_tail,
            "query_records_gt_certified_max": int((q_rec > cert_max).sum()),
            "query_records_gt_2472": int((q_rec > 2472).sum()),
        }

        role_combos = [
            ("train", tr["query_loss_mask"], tr["loss_mask"], tr["score_mask"], tr["domains"]),
            ("val", va["query_loss_mask"], va["loss_mask"], va["score_mask"], va["domains"]),
            (
                "train_plus_val",
                np.concatenate([tr["query_loss_mask"], va["query_loss_mask"]], axis=0),
                np.concatenate([tr["loss_mask"], va["loss_mask"]], axis=0),
                np.concatenate([tr["score_mask"], va["score_mask"]], axis=0),
                np.concatenate([tr["domains"], va["domains"]], axis=0),
            ),
        ]

        # Per-domain breakdown in source-train and source-val
        dom_info: Dict[str, Any] = {}
        for role_name, qm, lm, sm, doms in role_combos[:2]:
            d_map: Dict[str, Any] = {}
            for d in sorted(set(str(x) for x in doms)):
                sel = np.asarray(doms, dtype=str) == d
                q_valid_cycles = np.broadcast_to(q_rec[None, :], qm[sel].shape)[qm[sel]]
                l_valid_cycles = np.broadcast_to(dense_cycles[None, :], lm[sel].shape)[lm[sel]]
                cell_max_q = [int(q_rec[row].max()) for row in qm[sel] if row.any()]
                cell_max_l = [int(dense_cycles[row].max()) for row in lm[sel] if row.any()]
                d_map[d] = {
                    "cells": int(sel.sum()),
                    "query_loss_max_abs_cycle": int(q_valid_cycles.max()) if q_valid_cycles.size else 0,
                    "query_loss_p95_cell_max": float(np.percentile(cell_max_q, 95)) if cell_max_q else 0.0,
                    "dense_loss_max_abs_cycle": int(l_valid_cycles.max()) if l_valid_cycles.size else 0,
                    "dense_loss_p95_cell_max": float(np.percentile(cell_max_l, 95)) if cell_max_l else 0.0,
                }
            dom_info[role_name] = d_map
        extra["by_fold_domain"][fold] = dom_info

        for role_name, qm, lm, sm, _doms in role_combos:
            for mask_name, mask_arr, grid in (
                ("query_loss_mask_128", qm, q_rec),
                ("dense_loss_mask_5000", lm, dense_cycles),
                ("dense_score_mask_5000", sm, dense_cycles),
            ):
                m_bool = np.asarray(mask_arr, dtype=bool)
                # Cell-level max cycle and point-level valid cycles
                valid_cycles = np.broadcast_to(grid[None, :], m_bool.shape)[m_bool]
                cell_maxes = np.array([int(grid[row].max()) for row in m_bool if row.any()], dtype=np.int64)
                for cutoff in (100, 80, 60, 40):
                    rel_pts = valid_cycles - cutoff
                    rel_cell_max = cell_maxes - cutoff
                    rows.append(
                        {
                            "fold": fold,
                            "role": role_name,
                            "mask_type": mask_name,
                            "cutoff_K": cutoff,
                            "task_role": "main_K100" if cutoff == 100 else f"aux_K{cutoff}",
                            "cells": int(m_bool.shape[0]),
                            "valid_points": int(valid_cycles.size),
                            "min_abs_cycle": int(valid_cycles.min()),
                            "p50_abs_cycle": float(np.percentile(valid_cycles, 50)),
                            "p90_abs_cycle": float(np.percentile(valid_cycles, 90)),
                            "p95_abs_cycle": float(np.percentile(valid_cycles, 95)),
                            "p99_abs_cycle": float(np.percentile(valid_cycles, 99)),
                            "max_abs_cycle": int(valid_cycles.max()),
                            "cell_max_p50": float(np.percentile(cell_maxes, 50)),
                            "cell_max_p95": float(np.percentile(cell_maxes, 95)),
                            "cell_max_p99": float(np.percentile(cell_maxes, 99)),
                            "min_rel_dist": int(rel_pts.min()),
                            "p95_rel_dist": float(np.percentile(rel_pts, 95)),
                            "max_rel_dist": int(rel_pts.max()),
                            "cell_max_rel_p95": float(np.percentile(rel_cell_max, 95)),
                            "min_t_head": float(rel_pts.min() / 1000.0),
                            "p95_t_head": float(np.percentile(rel_pts, 95) / 1000.0),
                            "max_t_head": float(rel_pts.max() / 1000.0),
                            "certified_source_max_query": cert_max,
                            "overlap_far800_outside": ov_far800,
                            "overlap_far1000_outside": ov_far1000,
                            "overlap_tail_outside": ov_tail,
                        }
                    )
    return rows, extra


# =============================================================================
# Section 2 + Supplements (1) & (2): Frozen Time Dynamics & H0/H1 Rep Shift
# =============================================================================
@torch.no_grad()
def _extract_both_views_summary_and_anchor(
    model: r_mod.P1BAsymmetricModel,
    clean_cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract frozen H0, a0, H1, a1 on clean K100 source cache for ANY of the 4 arms."""
    model.eval()
    n = int(clean_cache["q"].shape[0])
    h0_l, a0_l, h1_l, a1_l = [], [], [], []
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(clean_cache, "M10", slice(s, e), cutoff=100, device=device)
        enc0 = model.core.encode_records(fwd_in, zero_feedback_channels=True)
        fc0 = model.core.forecast_from_tokens(enc0["tokens"], enc0["record_valid"], cutoff=100)
        enc1 = model.core.encode_records(fwd_in, zero_feedback_channels=False)
        fc1 = model.core.forecast_from_tokens(enc1["tokens"], enc1["record_valid"], cutoff=100)
        h0_l.append(fc0["summary"].detach().cpu().numpy().astype(np.float32))
        a0_l.append(fc0["anchor"].detach().cpu().numpy().astype(np.float32))
        h1_l.append(fc1["summary"].detach().cpu().numpy().astype(np.float32))
        a1_l.append(fc1["anchor"].detach().cpu().numpy().astype(np.float32))
    return {
        "H0": np.concatenate(h0_l, axis=0),
        "a0": np.concatenate(a0_l, axis=0),
        "H1": np.concatenate(h1_l, axis=0),
        "a1": np.concatenate(a1_l, axis=0),
    }


def _compute_time_dynamics_for_views(
    head: m_r3.FutureReadoutHead,
    h_np: np.ndarray,
    a_np: np.ndarray,
    abs_cycles: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Compute exact D(t), dD/dt, d2D/dt2, J_a(t), 6-basis sensitivities & chain-rule attributions on frozen (H, a)."""
    n_cells = int(h_np.shape[0])
    n_t = len(abs_cycles)
    h_t = torch.from_numpy(h_np).to(device=device, dtype=torch.float32)  # [N, 128]
    a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float32)  # [N]
    t_grid_1d = torch.tensor([(c - 100.0) / 1000.0 for c in abs_cycles], device=device, dtype=torch.float32)  # [T]

    # Precompute f(H, a, 0) once
    with torch.no_grad():
        t0 = torch.zeros((n_cells, 1), device=device, dtype=torch.float32)
        phi0 = head.build_time_features(t0)  # [N, 1, 6]
        inp0 = torch.cat((h_t.unsqueeze(1), a_t.view(n_cells, 1, 1), phi0), dim=-1)
        f0_const = head.query_mlp(inp0).squeeze(-1).squeeze(-1)  # [N]

    # 1. Exact first & second time derivatives w.r.t. t (autograd, create_graph=True)
    t_var = t_grid_1d.unsqueeze(0).expand(n_cells, n_t).clone().detach().requires_grad_(True)
    phi_t = head.build_time_features(t_var)  # [N, T, 6]
    inp_t = torch.cat(
        (
            h_t[:, None, :].expand(n_cells, n_t, -1),
            a_t[:, None, None].expand(n_cells, n_t, 1),
            phi_t,
        ),
        dim=-1,
    )
    f_t = head.query_mlp(inp_t).squeeze(-1)  # [N, T]
    d_nat = 0.2 * (f_t - f0_const.unsqueeze(1))  # Native SOH change

    d1_nat = torch.autograd.grad(d_nat.sum(), t_var, create_graph=True)[0]  # [N, T] Native SOH / 1000 cycles
    d2_nat = torch.autograd.grad(d1_nat.sum(), t_var, create_graph=False)[0]  # [N, T] Native SOH / (1000 cycles)^2

    # 2. Exact 6-basis sensitivities dD_nat/dphi_k and chain-rule attributions c_k(t) = (dD_nat/dphi_k) * phi_k'(t)
    t_const = t_grid_1d.unsqueeze(0).expand(n_cells, n_t)
    with torch.no_grad():
        phi_val = head.build_time_features(t_const)
        dphi_dt = _basis_derivatives(t_const)  # [N, T, 6]
    phi_var = phi_val.detach().clone().requires_grad_(True)
    inp_phi = torch.cat(
        (
            h_t[:, None, :].expand(n_cells, n_t, -1),
            a_t[:, None, None].expand(n_cells, n_t, 1),
            phi_var,
        ),
        dim=-1,
    )
    f_phi = 0.2 * head.query_mlp(inp_phi).squeeze(-1)
    sens_phi = torch.autograd.grad(f_phi.sum(), phi_var, create_graph=False)[0]  # [N, T, 6]
    attr_phi = sens_phi * dphi_dt  # [N, T, 6] Native SOH / 1000 cycles

    # Verify chain rule: sum_k attr_phi == d1_nat
    chain_err = float((attr_phi.sum(dim=-1) - d1_nat.detach()).abs().max().item())

    # 3. Exact Anchor Jacobian J_a(t) = d[f(H, a, t) - f(H, a, 0)] / da  (note 0.2 cancels between D_nat and a_nat!)
    # Evaluate per t cleanly by expanding a_var to [N, T] so autograd gives exact diagonal Jacobian in ONE pass!
    a_var = a_t[:, None].expand(n_cells, n_t).clone().detach().requires_grad_(True)
    inp_ta = torch.cat((h_t[:, None, :].expand(n_cells, n_t, -1), a_var.unsqueeze(-1), phi_val), dim=-1)
    inp_0a = torch.cat((h_t[:, None, :].expand(n_cells, n_t, -1), a_var.unsqueeze(-1), phi0.expand(n_cells, n_t, 6)), dim=-1)
    delta_a = head.query_mlp(inp_ta).squeeze(-1) - head.query_mlp(inp_0a).squeeze(-1)
    j_a = torch.autograd.grad(delta_a.sum(), a_var, create_graph=False)[0]  # [N, T]

    # 4. Finite-difference verification on interior points (t > 0.01):
    #    - 1st derivative: central difference of D_nat(t +/- eps)
    #    - 2nd derivative: central difference of d1_nat(t +/- eps) (avoids FP32 1/eps^2 catastrophic cancellation)
    eps = 1e-3
    t_int = t_grid_1d[2:]  # skip t=0 and t=0.001
    n_int = t_int.numel()

    def _eval_dnat_and_d1(t_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tb = t_vec.unsqueeze(0).expand(n_cells, n_int).clone().detach().requires_grad_(True)
        p = head.build_time_features(tb)
        inp = torch.cat((h_t[:, None, :].expand(n_cells, n_int, -1), a_t[:, None, None].expand(n_cells, n_int, 1), p), dim=-1)
        dn_v = 0.2 * (head.query_mlp(inp).squeeze(-1) - f0_const.unsqueeze(1))
        d1_v = torch.autograd.grad(dn_v.sum(), tb, create_graph=False)[0]
        return dn_v.detach(), d1_v.detach()

    dp, d1p = _eval_dnat_and_d1(t_int + eps)
    dm, d1m = _eval_dnat_and_d1(t_int - eps)
    fd_d1 = (dp - dm) / (2.0 * eps)
    fd_d2 = (d1p - d1m) / (2.0 * eps)
    max_fd_d1_err = float((fd_d1 - d1_nat[:, 2:].detach()).abs().max().item())
    max_fd_d2_err = float((fd_d2 - d2_nat[:, 2:].detach()).abs().max().item())

    return {
        "D_nat": d_nat.detach().cpu().numpy().astype(np.float64),
        "d1_nat": d1_nat.detach().cpu().numpy().astype(np.float64),
        "d2_nat": d2_nat.detach().cpu().numpy().astype(np.float64),
        "J_a": j_a.detach().cpu().numpy().astype(np.float64),
        "sens_phi": sens_phi.detach().cpu().numpy().astype(np.float64),
        "attr_phi": attr_phi.detach().cpu().numpy().astype(np.float64),
        "chain_rule_max_err": chain_err,
        "fd_d1_max_err": max_fd_d1_err,
        "fd_d2_max_err": max_fd_d2_err,
    }


def run_time_dynamics_and_rep_shift(
    units: Sequence[Mapping[str, Any]],
    models_by_name: Mapping[str, r_mod.P1BAsymmetricModel],
    val_clean_by_fold: Mapping[str, Mapping[str, np.ndarray]],
    train_masked_by_fold: Mapping[str, Mapping[str, np.ndarray]],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rep_store: Dict[str, Dict[str, np.ndarray]] = {}
    rebound_summary: List[Dict[str, Any]] = []
    verification: Dict[str, float] = {"max_chain_rule_err": 0.0, "max_fd_d1_err": 0.0, "max_fd_d2_err": 0.0}

    # Fixed 128-cell source-train subset (first 128 cells of FAIR seed=2024 permutation per fold) for train-split comparison
    train_sub_by_fold: Dict[str, Dict[str, np.ndarray]] = {}
    for fold in p1a_c.FOLDS:
        tm = train_masked_by_fold[fold]
        n_tr = int(tm["q"].shape[0])
        idx = np.random.default_rng(np.random.SeedSequence([2024, 0, t_r3.FAIR_SEED_SALT])).permutation(n_tr)[:128]
        train_sub_by_fold[fold] = {k: v[idx] for k, v in tm.items() if isinstance(v, np.ndarray) and v.shape[0] == n_tr}

    for u in units:
        uname = u["name"]
        fold = u["fold"]
        arm = u["arm"]
        seed = int(u["seed"])
        model = models_by_name[uname]
        cert_max = int(p1a_r.SOURCE_MAX_QUERY[fold])
        change_view = int(u["change_view"])
        h_key = "H0" if change_view == 0 else "H1"
        a_key = "a0" if change_view == 0 else "a1"

        for split_name, cache_data in (
            ("source_val_clean", val_clean_by_fold[fold]),
            ("source_train_masked_sub128", train_sub_by_fold[fold]),
        ):
            views = _extract_both_views_summary_and_anchor(model, cache_data, device)
            if split_name == "source_val_clean":
                rep_store[uname] = views

            dyn = _compute_time_dynamics_for_views(model.core.head, views[h_key], views[a_key], TIME_GRID_ABS_CYCLES, device)
            verification["max_chain_rule_err"] = max(verification["max_chain_rule_err"], dyn["chain_rule_max_err"])
            verification["max_fd_d1_err"] = max(verification["max_fd_d1_err"], dyn["fd_d1_max_err"])
            verification["max_fd_d2_err"] = max(verification["max_fd_d2_err"], dyn["fd_d2_max_err"])

            # Beyond-support slope reversal / non-monotonic rebound statistics (Supplement 1)
            abs_arr = np.array(TIME_GRID_ABS_CYCLES, dtype=np.int64)
            sup_idx = int(np.where(abs_arr == cert_max)[0][0])
            gt_sup = abs_arr > cert_max
            gt_2472 = abs_arr > 2472
            gt_3187 = abs_arr > 3187

            d1 = dyn["d1_nat"]  # [N, T]
            d2 = dyn["d2_nat"]
            dn = dyn["D_nat"]
            ja = dyn["J_a"]
            s_phi = dyn["sens_phi"]
            a_phi = dyn["attr_phi"]

            # Cell-level rebound beyond support boundary
            any_pos_gt_sup = (d1[:, gt_sup] > 0.0).any(axis=1)
            any_pos_gt_3187 = (d1[:, gt_3187] > 0.0).any(axis=1)
            any_pos_gt_2472 = (d1[:, gt_2472] > 0.0).any(axis=1)
            sign_flip_gt_sup = ((d1[:, gt_sup] * d1[:, sup_idx : sup_idx + 1]) < 0.0).any(axis=1)
            any_steep_neg_gt_sup = (d1[:, gt_sup] < -0.10).any(axis=1)

            if split_name == "source_val_clean":
                # Aggregate basis derivative attributions beyond certified support and beyond 3187
                rec_reb: Dict[str, Any] = {
                    "unit": uname,
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "change_view": change_view,
                    "certified_max_abs_cycle": cert_max,
                    "n_cells": int(d1.shape[0]),
                    "frac_cells_pos_slope_gt_cert_sup": float(any_pos_gt_sup.mean()),
                    "frac_cells_sign_flip_gt_cert_sup": float(sign_flip_gt_sup.mean()),
                    "frac_cells_steep_neg_gt_cert_sup": float(any_steep_neg_gt_sup.mean()),
                    "frac_cells_pos_slope_gt_3187": float(any_pos_gt_3187.mean()),
                    "frac_cells_pos_slope_gt_2472": float(any_pos_gt_2472.mean()),
                    "mean_D_at_3187": float(dn[:, int(np.where(abs_arr == 3187)[0][0])].mean()),
                    "mean_D_at_5000": float(dn[:, -1].mean()),
                    "mean_d1_at_3187": float(d1[:, int(np.where(abs_arr == 3187)[0][0])].mean()),
                    "mean_d1_gt_3187": float(d1[:, gt_3187].mean()),
                    "mean_d1_at_5000": float(d1[:, -1].mean()),
                    "mean_d2_gt_3187": float(d2[:, gt_3187].mean()),
                }
                for k_idx, bname in enumerate(BASIS_NAMES):
                    rec_reb[f"mean_attr_{bname}_gt_3187"] = float(a_phi[:, gt_3187, k_idx].mean())
                    rec_reb[f"mean_abs_attr_{bname}_gt_3187"] = float(np.abs(a_phi[:, gt_3187, k_idx]).mean())
                    rec_reb[f"mean_attr_{bname}_at_5000"] = float(a_phi[:, -1, k_idx].mean())
                rebound_summary.append(rec_reb)

            for ti, abs_c in enumerate(TIME_GRID_ABS_CYCLES):
                t_val = (abs_c - 100.0) / 1000.0
                if abs_c < cert_max:
                    region = "inside_support"
                elif abs_c == cert_max:
                    region = "at_support_boundary"
                else:
                    region = "outside_support"
                row: Dict[str, Any] = {
                    "unit": uname,
                    "fold": fold,
                    "arm": arm,
                    "seed": seed,
                    "anchor_view": int(u["anchor_view"]),
                    "change_view": change_view,
                    "source_split": split_name,
                    "n_cells": int(d1.shape[0]),
                    "abs_cycle": int(abs_c),
                    "rel_dist_K100": int(abs_c - 100),
                    "t_head": round(t_val, 6),
                    "support_region": region,
                    "D_nat_mean": float(dn[:, ti].mean()),
                    "D_nat_median": float(np.median(dn[:, ti])),
                    "D_nat_p05": float(np.percentile(dn[:, ti], 5)),
                    "D_nat_p95": float(np.percentile(dn[:, ti], 95)),
                    "D_nat_std": float(dn[:, ti].std()),
                    "dD_dt_nat_mean": float(d1[:, ti].mean()),
                    "dD_dt_nat_median": float(np.median(d1[:, ti])),
                    "dD_dt_nat_p05": float(np.percentile(d1[:, ti], 5)),
                    "dD_dt_nat_p95": float(np.percentile(d1[:, ti], 95)),
                    "dD_dt_nat_abs_mean": float(np.abs(d1[:, ti]).mean()),
                    "d2D_dt2_nat_mean": float(d2[:, ti].mean()),
                    "d2D_dt2_nat_median": float(np.median(d2[:, ti])),
                    "d2D_dt2_nat_abs_mean": float(np.abs(d2[:, ti]).mean()),
                    "J_a_mean": float(ja[:, ti].mean()),
                    "J_a_abs_mean": float(np.abs(ja[:, ti]).mean()),
                    "J_a_abs_p95": float(np.percentile(np.abs(ja[:, ti]), 95)),
                    "J_a_abs_max": float(np.abs(ja[:, ti]).max()),
                    "frac_pos_slope": float((d1[:, ti] > 0.0).mean()),
                    "frac_steep_neg_slope_lt_m0p10": float((d1[:, ti] < -0.10).mean()),
                }
                for k_idx, bname in enumerate(BASIS_NAMES):
                    row[f"sens_{bname}_mean"] = float(s_phi[:, ti, k_idx].mean())
                    row[f"sens_{bname}_abs_mean"] = float(np.abs(s_phi[:, ti, k_idx]).mean())
                    row[f"attr_{bname}_mean"] = float(a_phi[:, ti, k_idx].mean())
                    row[f"attr_{bname}_abs_mean"] = float(np.abs(a_phi[:, ti, k_idx]).mean())
                rows.append(row)

    # Supplement (2): H0 vs H1 within-model & cross-arm representation shift on source_val_clean
    rep_within: List[Dict[str, Any]] = []
    for u in units:
        uname = u["name"]
        h0 = rep_store[uname]["H0"].astype(np.float64)
        h1 = rep_store[uname]["H1"].astype(np.float64)
        n0 = np.linalg.norm(h0, axis=-1)
        n1 = np.linalg.norm(h1, axis=-1)
        diff = np.linalg.norm(h1 - h0, axis=-1)
        cos = np.sum(h0 * h1, axis=-1) / np.maximum(n0 * n1, 1e-12)
        rep_within.append(
            {
                "unit": uname,
                "fold": u["fold"],
                "arm": u["arm"],
                "seed": int(u["seed"]),
                "H0_norm_mean": float(n0.mean()),
                "H1_norm_mean": float(n1.mean()),
                "H1_minus_H0_norm_mean": float(diff.mean()),
                "rel_diff_mean": float((diff / np.maximum(n1, 1e-12)).mean()),
                "cos_H0_H1_mean": float(cos.mean()),
                "cos_H0_H1_min": float(cos.min()),
                "linear_CKA_H0_H1": _linear_cka(h0, h1),
            }
        )

    rep_cross: List[Dict[str, Any]] = []
    for fold in p1a_c.FOLDS:
        for seed in p1a_c.SEEDS:
            pairs = [
                ("Route-10_H0_vs_Route-00_H0", f"{fold}__Route-10__{seed}", "H0", f"{fold}__Route-00__{seed}", "H0"),
                ("Route-10_H1_vs_Route-11_H1", f"{fold}__Route-10__{seed}", "H1", f"{fold}__Route-11__{seed}", "H1"),
                ("Route-01_H1_vs_Route-11_H1", f"{fold}__Route-01__{seed}", "H1", f"{fold}__Route-11__{seed}", "H1"),
                ("Route-01_H0_vs_Route-00_H0", f"{fold}__Route-01__{seed}", "H0", f"{fold}__Route-00__{seed}", "H0"),
            ]
            for label, ua, ka, ub, kb in pairs:
                ha = rep_store[ua][ka].astype(np.float64)
                hb = rep_store[ub][kb].astype(np.float64)
                na = np.linalg.norm(ha, axis=-1)
                nb = np.linalg.norm(hb, axis=-1)
                cos = np.sum(ha * hb, axis=-1) / np.maximum(na * nb, 1e-12)
                rep_cross.append(
                    {
                        "pair": label,
                        "fold": fold,
                        "seed": int(seed),
                        "norm_a_mean": float(na.mean()),
                        "norm_b_mean": float(nb.mean()),
                        "norm_ratio_a_over_b": float(na.mean() / max(nb.mean(), 1e-12)),
                        "raw_cos_mean": float(cos.mean()),
                        "linear_CKA": _linear_cka(ha, hb),
                        "pairwise_dist_corr": _pairwise_dist_corr(ha, hb),
                    }
                )

    return rows, {
        "verification": verification,
        "rebound_summary": rebound_summary,
        "rep_within": rep_within,
        "rep_cross": rep_cross,
    }


# =============================================================================
# Section 3: Shared-Backbone Gradient Conflict Diagnosis (Frozen, Zero Updates)
# =============================================================================
def _flatten_group_grads(
    grads_by_param: Mapping[int, torch.Tensor],
    group_params: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    parts = [grads_by_param[id(p)].reshape(-1) for p in group_params]
    return torch.cat(parts, dim=0)


def _accumulate_all_five_grad_modes(
    model: r_mod.P1BAsymmetricModel,
    train_pack: Mapping[str, np.ndarray],
    train_masked: Mapping[str, np.ndarray],
    batch_idx: np.ndarray,
    cutoff: int,
    device: torch.device,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """Compute all 5 exact full-effective-batch gradient dicts in ONE forward per microbatch (ZERO parameter updates)."""
    params = [p for p in model.parameters() if p.requires_grad]
    modes = ("anchor", "query_total", "query_via_add_a", "query_via_delta", "query_via_endog_a")
    acc: Dict[str, Dict[int, torch.Tensor]] = {
        m: {id(p): torch.zeros_like(p, dtype=torch.float64) for p in params} for m in modes
    }

    c_idx = t_r3.CUTOFFS.index(cutoff)
    q_den = int(np.asarray(train_pack["query_loss_mask"][batch_idx], dtype=bool).sum())
    a_den = int(np.asarray(train_pack["anchor_mask"][batch_idx, c_idx], dtype=bool).sum())

    model.zero_grad(set_to_none=True)
    micro_slices = [batch_idx[s : s + t_r3.MICROBATCH] for s in range(0, len(batch_idx), t_r3.MICROBATCH)]
    head = model.core.head

    for mb_idx in micro_slices:
        fwd_in = m_r3.extract_arm_forward_inputs(train_masked, "M10", mb_idx, cutoff=100, device=device)
        q_target = torch.from_numpy(np.ascontiguousarray(train_pack["query_targets"][mb_idx])).to(device=device, dtype=torch.float32)
        q_mask = torch.from_numpy(np.ascontiguousarray(train_pack["query_loss_mask"][mb_idx])).to(device=device, dtype=torch.bool)
        a_target = torch.from_numpy(np.ascontiguousarray(train_pack["anchor_targets"][mb_idx, c_idx])).to(device=device, dtype=torch.float32)
        a_mask = torch.from_numpy(np.ascontiguousarray(train_pack["anchor_mask"][mb_idx, c_idx])).to(device=device, dtype=torch.bool)

        enc = model.encode_views(fwd_in)
        fc = model.forecast_from_views(enc, cutoff=cutoff, return_diagnostics=True)
        anchor = fc["anchor"]
        queries = fc["queries"]
        delta = fc["delta"]
        t_grid = r_mod.query_time_grid(head, cutoff, anchor.dtype)
        h_chg = fc["H0"] if model.change_view == 0 else fc["H1"]
        a_chg = fc["a0"] if model.change_view == 0 else fc["a1"]
        d_endog = r_mod.head_delta_at_t(head, h_chg.detach(), a_chg, t_grid)

        losses = {
            "anchor": t_r3._masked_sq_sum_diff(anchor, a_target, a_mask, a_den),
            "query_total": t_r3._masked_sq_sum_diff(queries, q_target, q_mask, q_den),
            "query_via_add_a": t_r3._masked_sq_sum_diff(anchor.unsqueeze(-1) + delta.detach(), q_target, q_mask, q_den),
            "query_via_delta": t_r3._masked_sq_sum_diff(anchor.detach().unsqueeze(-1) + delta, q_target, q_mask, q_den),
            "query_via_endog_a": t_r3._masked_sq_sum_diff(anchor.detach().unsqueeze(-1) + d_endog, q_target, q_mask, q_den),
        }
        for mi, m in enumerate(modes):
            grads = torch.autograd.grad(losses[m], params, retain_graph=(mi < len(modes) - 1), allow_unused=True)
            for p, g in zip(params, grads):
                if g is not None:
                    acc[m][id(p)] += g.detach().double()

    return acc


def run_gradient_conflict(
    units: Sequence[Mapping[str, Any]],
    models_by_name: Mapping[str, r_mod.P1BAsymmetricModel],
    train_packs_by_fold: Mapping[str, Mapping[str, np.ndarray]],
    train_masked_by_fold: Mapping[str, Mapping[str, np.ndarray]],
    device: torch.device,
    *,
    num_batches: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    max_decomp_err = 0.0

    # Fixed legal source-train FAIR batches per fold (identical across all 4 arms and seeds on the same fold for exact paired comparison!)
    fixed_batches: Dict[str, List[np.ndarray]] = {}
    for fold in p1a_c.FOLDS:
        n_train = len(train_packs_by_fold[fold]["ids"])
        it = t_r3.fair_batch_iterator(n_train, seed=2024, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)
        fixed_batches[fold] = [next(it) for _ in range(num_batches)]

    for u in units:
        uname = u["name"]
        fold = u["fold"]
        arm = u["arm"]
        seed = int(u["seed"])
        model = models_by_name[uname]
        groups = _param_group_map(model)
        # Snapshot weights SHA before & after to prove ZERO parameter mutation
        w_before = p1a_c.model_state_sha256(model.core)

        for cutoff in (100, 80, 60, 40):
            # Per-group collectors across the fixed batches
            stats: Dict[str, Dict[str, List[float]]] = {
                gn: {
                    "norm_a": [], "norm_q": [], "norm_q_add": [], "norm_delta": [], "norm_endog": [],
                    "cos_aq": [], "cos_ad": [], "cos_ae": [],
                    "endog_over_delta": [], "endog_over_query": [],
                }
                for gn in PARAM_GROUP_ORDER
            }
            for b_idx in fixed_batches[fold]:
                g_all = _accumulate_all_five_grad_modes(model, train_packs_by_fold[fold], train_masked_by_fold[fold], b_idx, cutoff, device)
                g_a = g_all["anchor"]
                g_q = g_all["query_total"]
                g_qa = g_all["query_via_add_a"]
                g_qd = g_all["query_via_delta"]
                g_qe = g_all["query_via_endog_a"]

                # Verify g_q == g_qa + g_qd across all parameters
                v_q = _flatten_group_grads(g_q, groups["all_trainable"])
                v_qa = _flatten_group_grads(g_qa, groups["all_trainable"])
                v_qd = _flatten_group_grads(g_qd, groups["all_trainable"])
                max_decomp_err = max(max_decomp_err, float((v_q - (v_qa + v_qd)).abs().max().item()))

                for gn in PARAM_GROUP_ORDER:
                    gp = groups[gn]
                    va = _flatten_group_grads(g_a, gp)
                    vq = _flatten_group_grads(g_q, gp)
                    vqa = _flatten_group_grads(g_qa, gp)
                    vd = _flatten_group_grads(g_qd, gp)
                    ve = _flatten_group_grads(g_qe, gp)

                    na = float(va.norm().item())
                    nq = float(vq.norm().item())
                    nqa = float(vqa.norm().item())
                    nd = float(vd.norm().item())
                    ne = float(ve.norm().item())

                    def _cos(x: torch.Tensor, y: torch.Tensor, nx: float, ny: float) -> float:
                        if nx < 1e-15 or ny < 1e-15:
                            return float("nan")
                        return float(torch.dot(x, y).item() / (nx * ny))

                    st = stats[gn]
                    st["norm_a"].append(na)
                    st["norm_q"].append(nq)
                    st["norm_q_add"].append(nqa)
                    st["norm_delta"].append(nd)
                    st["norm_endog"].append(ne)
                    st["cos_aq"].append(_cos(va, vq, na, nq))
                    st["cos_ad"].append(_cos(va, vd, na, nd))
                    st["cos_ae"].append(_cos(va, ve, na, ne))
                    st["endog_over_delta"].append(ne / nd if nd > 1e-15 else 0.0)
                    st["endog_over_query"].append(ne / nq if nq > 1e-15 else 0.0)

            for gn in PARAM_GROUP_ORDER:
                st = stats[gn]
                cos_aq_v = [x for x in st["cos_aq"] if math.isfinite(x)]
                cos_ad_v = [x for x in st["cos_ad"] if math.isfinite(x)]
                cos_ae_v = [x for x in st["cos_ae"] if math.isfinite(x)]
                rows.append(
                    {
                        "unit": uname,
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "anchor_view": int(u["anchor_view"]),
                        "change_view": int(u["change_view"]),
                        "cutoff_K": cutoff,
                        "task_role": "main_K100" if cutoff == 100 else f"aux_K{cutoff}",
                        "param_group": gn,
                        "num_params": int(sum(p.numel() for p in groups[gn])),
                        "num_batches": num_batches,
                        "norm_g_anchor_mean": float(np.mean(st["norm_a"])),
                        "norm_g_query_mean": float(np.mean(st["norm_q"])),
                        "norm_g_query_via_add_a_mean": float(np.mean(st["norm_q_add"])),
                        "norm_g_delta_mean": float(np.mean(st["norm_delta"])),
                        "norm_g_endog_a_mean": float(np.mean(st["norm_endog"])),
                        "endog_a_frac_of_delta_mean": float(np.mean(st["endog_over_delta"])),
                        "endog_a_frac_of_query_mean": float(np.mean(st["endog_over_query"])),
                        "cos_anchor_vs_query_mean": float(np.mean(cos_aq_v)) if cos_aq_v else "NA",
                        "cos_anchor_vs_query_std": float(np.std(cos_aq_v)) if cos_aq_v else "NA",
                        "conflict_rate_anchor_vs_query": float(np.mean([x < 0.0 for x in cos_aq_v])) if cos_aq_v else "NA",
                        "cos_anchor_vs_delta_mean": float(np.mean(cos_ad_v)) if cos_ad_v else "NA",
                        "cos_anchor_vs_delta_std": float(np.std(cos_ad_v)) if cos_ad_v else "NA",
                        "conflict_rate_anchor_vs_delta": float(np.mean([x < 0.0 for x in cos_ad_v])) if cos_ad_v else "NA",
                        "cos_anchor_vs_endog_a_mean": float(np.mean(cos_ae_v)) if cos_ae_v else "NA",
                    }
                )

        w_after = p1a_c.model_state_sha256(model.core)
        if w_after != w_before:
            raise RuntimeError(f"Weight mutation detected during frozen gradient audit on {uname}")

    return rows, {"max_grad_decomp_err": max_decomp_err, "num_batches_per_fold": num_batches, "weights_frozen_verified": True}


# =============================================================================
# Supplement (3): Training Log Evolution & Existing-CSV ISU Outside Audit (ZERO target reads!)
# =============================================================================
def run_supplement3_existing_logs_audit(
    units: Sequence[Mapping[str, Any]],
    p1a_fits_dir: Path,
    val_clean_by_fold: Mapping[str, Mapping[str, np.ndarray]],
    val_packs_by_fold: Mapping[str, Mapping[str, np.ndarray]],
    cal_by_fold: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    # 1. Existing P1B1_DRIFT_MONITORING.csv trajectories for Route-10 / Route-01
    drift_rows = list(csv.DictReader((r_mod.P1B_RESEARCH_DIR / "P1B1_DRIFT_MONITORING.csv").open(encoding="utf-8")))
    seal = read(p1b1.SEAL_PATH)
    by_u: Dict[str, List[Dict[str, str]]] = {}
    for r in drift_rows:
        by_u.setdefault(r["unit"], []).append(r)

    milestones = (0, 200, 500, 1000, 1500, 2000, 2500)
    evol_dual: Dict[str, Any] = {}
    for uname, rows in by_u.items():
        best_u = int(seal["units"][uname]["best_update"])
        by_step = {int(r["update"]): r for r in rows}
        pts = {}
        for m in milestones:
            if m in by_step:
                rr = by_step[m]
                pts[f"u{m}"] = {
                    "dom_change_MAE": float(rr["dom_change_MAE"]),
                    "dom_cross_term": float(rr["dom_cross_term"]),
                    "dom_anchor_MAE": float(rr["dom_anchor_MAE"]),
                    "cert_point_MAPE": float(rr["cert_point_MAPE"]),
                }
        rb = by_step[best_u]
        rf = rows[-1]
        pts[f"best_u{best_u}"] = {
            "dom_change_MAE": float(rb["dom_change_MAE"]),
            "dom_cross_term": float(rb["dom_cross_term"]),
            "dom_anchor_MAE": float(rb["dom_anchor_MAE"]),
            "cert_point_MAPE": float(rb["cert_point_MAPE"]),
        }
        pts[f"final_u{rf['update']}"] = {
            "dom_change_MAE": float(rf["dom_change_MAE"]),
            "dom_cross_term": float(rf["dom_cross_term"]),
            "dom_anchor_MAE": float(rf["dom_anchor_MAE"]),
            "cert_point_MAPE": float(rf["cert_point_MAPE"]),
        }
        evol_dual[uname] = pts

    # 2. For reused P1-A Route-11 / Route-00 (P1-A history.json did not log per-step cross_term/change_MAE):
    # Evaluate frozen selected.pt and last.pt on source_val_clean (zero training, zero target reads!)
    scorer = t_r3.load_certified_scorer()
    evol_reused: Dict[str, Any] = {}
    for u in units:
        if not u["reuse_from_p1a"]:
            continue
        uname = u["name"]
        fold = u["fold"]
        seed = int(u["seed"])
        p1a_uname = f"{fold}__{u['p1a_arm']}__{seed}"
        fdir = p1a_fits_dir / p1a_uname
        snap: Dict[str, Any] = {}
        for tag, fname in (("selected", "selected.pt"), ("last", "last.pt")):
            saved = torch.load(fdir / fname, map_location=device, weights_only=False)
            m = r_mod.P1BAsymmetricModel(u["arm"], cal_by_fold[fold], seed=seed).to(device=device, dtype=torch.float32)
            m.core.load_state_dict(saved["model"], strict=True)
            m.eval()
            with torch.no_grad():
                vc = val_clean_by_fold[fold]
                vp = val_packs_by_fold[fold]
                n = int(vc["q"].shape[0])
                q_l, a_l = [], []
                for s in range(0, n, t_r3.MICROBATCH):
                    e = min(s + t_r3.MICROBATCH, n)
                    fi = m_r3.extract_arm_forward_inputs(vc, "M10", slice(s, e), cutoff=100, device=device)
                    out = m(fi, cutoff=100)
                    q_l.append(out["queries"].cpu().numpy().astype(np.float32))
                    a_l.append(out["anchor"].cpu().numpy().astype(np.float32))
                q_enc = np.concatenate(q_l, axis=0)
                a_enc = np.concatenate(a_l, axis=0)
                dense_enc = scorer.dense_from_queries(q_enc)
                sc, _ = scorer.score(dense_enc, vp["target_encoded"], vp["score_mask"], vp["domains"], vp["ids"])
                native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
                native_y = (np.float32(0.8) + np.float32(0.2) * vp["target_encoded"].astype(np.float32)).astype(np.float64)
                a_hat = (np.float32(0.8) + np.float32(0.2) * a_enc).astype(np.float64)
                a_true = (np.float32(0.8) + np.float32(0.2) * vp["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
                a_valid = (vp["anchor_capacity_state"] == 1) & np.isfinite(a_true) & (a_true > 0.01)
                base_mask = np.asarray(vp["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
                doms = np.asarray(vp["domains"], dtype=str)
                by_d: Dict[str, List[Dict[str, float]]] = {}
                for i in range(n):
                    mm = base_mask[i]
                    if not (a_valid[i] and mm.any()):
                        continue
                    ea = float(a_hat[i] - a_true[i])
                    ed = (native_p[i, mm] - a_hat[i]) - (native_y[i, mm] - a_true[i])
                    cb = float(np.mean(ed))
                    by_d.setdefault(str(doms[i]), []).append(
                        {"aMAE": abs(ea), "cMAE": float(np.mean(np.abs(ed))), "cross": float(2.0 * ea * cb)}
                    )
                snap[f"{tag}_u{saved['update']}"] = {
                    "dom_anchor_MAE": float(np.mean([np.mean([r["aMAE"] for r in rs]) for rs in by_d.values()])),
                    "dom_change_MAE": float(np.mean([np.mean([r["cMAE"] for r in rs]) for rs in by_d.values()])),
                    "dom_cross_term": float(np.mean([np.mean([r["cross"] for r in rs]) for rs in by_d.values()])),
                    "cert_point_MAPE": float(sc["full"]["point_MAPE"]),
                }
        evol_reused[uname] = snap

    # 3. Verify ISU outside_source_query_range 16.2697% seed consistency strictly from ALREADY-COMMITTED CSVs (ZERO target reads!)
    m_rows = list(csv.DictReader((r_mod.P1B_RESEARCH_DIR / "P1B1_METRICS.csv").open(encoding="utf-8")))
    d_rows = list(csv.DictReader((r_mod.P1B_RESEARCH_DIR / "P1B1_ANCHOR_CHANGE_DECOMPOSITION.csv").open(encoding="utf-8")))
    isu_outside: Dict[str, Any] = {}
    for arm in r_mod.P1B_ARM_NAMES:
        sub_m = {r["scope"]: r for r in m_rows if r["arm"] == arm and r["fold"] == "ISU_ILCC" and r["window"] == "outside_source_query_range"}
        sub_d = {r["scope"]: r for r in d_rows if r["arm"] == arm and r["fold"] == "ISU_ILCC" and r["window"] == "outside_source_query_range"}
        m24 = float(sub_m["seed_2024"]["MAPE"])
        m12 = float(sub_m["seed_1234"]["MAPE"])
        mm = float(sub_m["paired_seed_mean"]["MAPE"])
        isu_outside[arm] = {
            "cells": int(sub_m["paired_seed_mean"]["cells"]),
            "points_per_seed": int(sub_m["seed_2024"]["points"]),
            "seed_2024_MAPE": m24,
            "seed_1234_MAPE": m12,
            "paired_seed_mean_MAPE": mm,
            "mean_check_diff": abs(0.5 * (m24 + m12) - mm),
            "seed_spread_pp": abs(m24 - m12),
            "seed_2024_cMAE": float(sub_d["seed_2024"]["change_MAE"]),
            "seed_1234_cMAE": float(sub_d["seed_1234"]["change_MAE"]),
            "seed_2024_cBias": float(sub_d["seed_2024"]["change_bias"]),
            "seed_1234_cBias": float(sub_d["seed_1234"]["change_bias"]),
            "seed_2024_cross": float(sub_d["seed_2024"]["cross_term"]),
            "seed_1234_cross": float(sub_d["seed_1234"]["cross_term"]),
        }

    return {
        "target_reads": 0,
        "dual_view_source_val_evolution": evol_dual,
        "reused_control_selected_vs_last_source_val": evol_reused,
        "isu_outside_consistency_from_committed_csvs": isu_outside,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-grad-batches", type=int, default=8)
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    parser.add_argument("--p1a-cache-root", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    t_r3.configure_fp32_precision(device)

    lock, _lock_sha, seal, _seal_sha = p1b1._verify_p1b1_seal()
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    p1a_fits_dir, _ = p1b1._resolve_p1a_dirs(args.p1a_cache_root)
    units = lock["units_all_16"]

    # Load ONLY authenticated source-train & source-val (ZERO target reads!)
    source_packs: Dict[Tuple[str, str], Mapping[str, np.ndarray]] = {}
    val_clean_by_fold: Dict[str, Mapping[str, np.ndarray]] = {}
    train_masked_by_fold: Dict[str, Mapping[str, np.ndarray]] = {}
    cal_by_fold: Dict[str, Mapping[str, Any]] = {}

    for fold in p1a_c.FOLDS:
        cal_by_fold[fold] = obs_r2.load_fold_calibration(fold)
        source_packs[(fold, "train")] = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        source_packs[(fold, "val")] = p1a_c.load_authenticated_source_role(fold, "val", r4_lock, source_archive_root=args.source_archive_root)
        val_clean_by_fold[fold] = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock, static_cache_root=args.static_cache_root))
        train_masked_by_fold[fold] = r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))

    print("[1/4] Running source support boundary audit...", flush=True)
    sup_rows, sup_extra = run_support_audit(source_packs)
    sup_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B2_SUPPORT_AUDIT.csv", list(sup_rows[0].keys()), sup_rows)

    print("[2/4] Loading all 16 sealed checkpoints (SHA verified, frozen)...", flush=True)
    models_by_name = {u["name"]: _load_frozen_unit(u, seal, cal_by_fold[u["fold"]], p1a_fits_dir, device) for u in units}

    print("[3/4] Running frozen time dynamics + 6-basis derivative attribution + H0/H1 rep shift...", flush=True)
    dyn_rows, dyn_extra = run_time_dynamics_and_rep_shift(units, models_by_name, val_clean_by_fold, train_masked_by_fold, device)
    dyn_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B2_TIME_DYNAMICS.csv", list(dyn_rows[0].keys()), dyn_rows)

    print("[4/4] Running frozen shared-backbone gradient conflict diagnosis (K100 + K80/K60/K40)...", flush=True)
    grad_rows, grad_extra = run_gradient_conflict(
        units,
        models_by_name,
        {f: source_packs[(f, "train")] for f in p1a_c.FOLDS},
        train_masked_by_fold,
        device,
        num_batches=args.num_grad_batches,
    )
    grad_sha = p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B2_GRADIENT_CONFLICT.csv", list(grad_rows[0].keys()), grad_rows)

    print("[Supp3] Auditing existing P1-B1 logs & committed ISU outside consistency (target_reads=0)...", flush=True)
    supp3 = run_supplement3_existing_logs_audit(
        units,
        p1a_fits_dir,
        val_clean_by_fold,
        {f: source_packs[(f, "val")] for f in p1a_c.FOLDS},
        cal_by_fold,
        device,
    )

    summary = {
        "target_reads": 0,
        "optimizer_updates": 0,
        "checkpoints_verified": len(models_by_name),
        "csv_sha256": {
            "P1B2_SUPPORT_AUDIT.csv": sup_sha,
            "P1B2_TIME_DYNAMICS.csv": dyn_sha,
            "P1B2_GRADIENT_CONFLICT.csv": grad_sha,
        },
        "support_extra": sup_extra,
        "dynamics_extra": dyn_extra,
        "grad_extra": grad_extra,
        "supplement3": supp3,
    }
    p1a_c.write_json(p1b1.P1B1_CACHE_DIR / "p1b2_supplement_summary.json", summary)
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "target_reads": 0,
                "optimizer_updates": 0,
                "checkpoints_verified": len(models_by_name),
                "dynamics_verification": dyn_extra["verification"],
                "grad_verification": grad_extra,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
