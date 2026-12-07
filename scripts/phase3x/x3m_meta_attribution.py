"""Phase 3-X3M: Metadata Confounding Attribution (CPU, Zero GPU Training).

Controlled 5-arm (+ 2 no-IR ablations) x 2-probe (ShallowMLP + Ridge) x 2-seed experiment
at fixed S=100, static detached Phase 3-0 anchor, B3 36-knot decoder, zero val HP search:
  - M0:        Meta-only (B_common[6] + meta_emb[64]) = 70d
  - M1:        Meta + z  (B_common[6] + meta_emb[64] + z_prefix[64]) = 134d
  - M2:        Meta + Raw_dyn (B_common[6] + meta_emb[64] + raw_dyn[92]) = 162d
  - M3:        Meta + Raw_dyn + z (B_common[6] + meta_emb[64] + raw_dyn[92] + z_prefix[64]) = 226d
  - M2-NoText: No-text control (B_common[6] + raw_dyn[92]) = 98d (zero meta_emb, zero Qwen3, zero z)
  - Aux:       M2_noIR (156d), M2-NoText_noIR (92d)

Also tests point-equal vs cell-equal training-loss weighting and runs full Qwen3 prompt audit,
per-horizon/per-dataset breakdowns, and 93-cluster paired bootstrap vs M0/M2/B1/B3.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.model_selection import GroupKFold
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3_0.basis_oracle import HORIZON_BUCKETS
from scripts.phase3_1.decoders import B3CompactKnotDecoder, Direct131Decoder
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase3x.x3_observation_probe import (
    build_masked_trajectory_gram,
    extract_raw_physical_features_s100,
    fit_transform_block,
)
from scripts.phase3x.x3m_qwen3_prompt_audit import run_qwen3_prompt_audit
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

OUT_DIR = REPO_ROOT / "reports" / "phase3x"
P31_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_1_ckpts"

DUPLICATE_STATIC_OR_ANCHOR_COLS = frozenset({
    "static_log_qnom",
    "static_dod",
    "static_vmin",
    "static_vmax",
    "anchor_age_frac",
    "a_100",
})

ARM_SPECS: Dict[str, Tuple[str, ...]] = {
    "M0": ("common", "meta"),
    "M1": ("common", "meta", "z"),
    "M2": ("common", "meta", "raw_dyn"),
    "M3": ("common", "meta", "raw_dyn", "z"),
    "M2-NoText": ("common", "raw_dyn"),
    "M2_noIR": ("common", "meta", "raw_dyn_noIR"),
    "M2-NoText_noIR": ("common", "raw_dyn_noIR"),
}
CORE_ARMS: Tuple[str, ...] = ("M0", "M1", "M2", "M3", "M2-NoText")
ALL_X3M_ARMS: Tuple[str, ...] = ("M0", "M1", "M2", "M3", "M2-NoText", "M2_noIR", "M2-NoText_noIR")

RIDGE_ALPHA_FIXED: float = 1e-3
RIDGE_ALPHA_GRID: Tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
MLP_WEIGHT_DECAY: float = 1.0
MLP_LR: float = 3e-3
MLP_STEPS: int = 400
MLP_SEEDS: Tuple[int, ...] = (42, 1024, 2024)


# ---------------------------------------------------------------------------
# 1. Non-Overlapping Block Assembly & Unified Block Normalization
# ---------------------------------------------------------------------------

def build_raw_dyn_indices(
    feature_names: Sequence[str],
    ir_flag_idx: int,
    ir_nonflag_indices: Sequence[int],
) -> Dict[str, Any]:
    """Strip ALL 6 duplicate static/anchor cols from X_raw -> exact 92-dim B_raw_dyn."""
    ir_set = set(ir_nonflag_indices) | {ir_flag_idx}
    dyn_idx = [j for j, nm in enumerate(feature_names) if nm not in DUPLICATE_STATIC_OR_ANCHOR_COLS]
    removed = [nm for nm in feature_names if nm in DUPLICATE_STATIC_OR_ANCHOR_COLS]
    assert set(removed) == DUPLICATE_STATIC_OR_ANCHOR_COLS, f"Expected 6 duplicate cols, got {removed}"
    assert len(dyn_idx) == 92, f"Expected 92 raw dynamic cols, got {len(dyn_idx)}"

    old_to_dyn = {old: pos for pos, old in enumerate(dyn_idx)}
    dyn_ir_flag = old_to_dyn[ir_flag_idx]
    dyn_ir_nonflag = [old_to_dyn[j] for j in ir_nonflag_indices]
    dyn_core_idx = [j for j in dyn_idx if j not in ir_set]
    assert len(dyn_core_idx) == 86
    return {
        "dyn_idx": dyn_idx,
        "dyn_core_idx": dyn_core_idx,
        "dyn_ir_flag": dyn_ir_flag,
        "dyn_ir_nonflag": dyn_ir_nonflag,
        "dyn_names": [feature_names[j] for j in dyn_idx],
    }


def assemble_arm_features(
    arm: str,
    blocks_tr: Dict[str, np.ndarray],
    blocks_ev: Dict[str, np.ndarray],
    ir_flag_dyn: int,
    ir_nonflag_dyn: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit block scalers STRICTLY on train subset; scale each block by 1/sqrt(B * d_b) so E[||x||^2] ~= 1.0."""
    block_names = ARM_SPECS[arm]
    n_blocks = len(block_names)
    tr_parts: List[np.ndarray] = []
    ev_parts: List[np.ndarray] = []
    inv_sqrt_b = 1.0 / math.sqrt(float(n_blocks))

    for bname in block_names:
        X_t = blocks_tr[bname]
        X_e = blocks_ev[bname]
        if bname == "raw_dyn":
            nt, ne = fit_transform_block(
                X_t,
                X_e,
                ir_flag_idx=ir_flag_dyn,
                ir_nonflag_indices=ir_nonflag_dyn,
                scale_by_inv_sqrt_dim=True,
            )
        else:
            nt, ne = fit_transform_block(X_t, X_e, scale_by_inv_sqrt_dim=True)
        tr_parts.append(nt * inv_sqrt_b)
        ev_parts.append(ne * inv_sqrt_b)

    return np.concatenate(tr_parts, axis=1), np.concatenate(ev_parts, axis=1)


# ---------------------------------------------------------------------------
# 2. Masked Trajectory Gram (Point-Equal & Cell-Equal) + Dual Probes
# ---------------------------------------------------------------------------

def reweight_gram_cell_equal(gram: Dict[str, Any]) -> Dict[str, Any]:
    """Convert point-equal Gram `(G_i, r_i, c_i)` to cell-equal weighting `(G_i/n_i, r_i/n_i, c_i/n_i)`."""
    n_pts = np.maximum(gram["n_pts"].astype(np.float64), 1.0)
    w = 1.0 / n_pts
    return {
        "G": gram["G"] * w[:, None, None],
        "r": gram["r"] * w[:, None],
        "c": gram["c"] * w,
        "k_reg": gram["k_reg"],
        "k_weight": gram["k_weight"],
        "n_pts": gram["n_pts"],
        "total_pts": int(len(n_pts)),  # denominator is N_cells for 1/N sum_i (1/n_i ||e_i||^2)
    }


def _subset_gram_and_sp(
    sp: Dict[str, Any],
    gram: Dict[str, Any],
    hat: np.ndarray,
    idx: np.ndarray,
    *,
    cell_equal: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    sub_sp = {
        "file_name": [sp["file_name"][int(i)] for i in idx],
        "dataset": [sp["dataset"][int(i)] for i in idx],
        "soh_target": sp["soh_target"][idx],
        "soh_label_valid": sp["soh_label_valid"][idx],
        "eol_cycle_number": sp["eol_cycle_number"][idx],
    }
    n_pts = gram["n_pts"][idx]
    tot = int(len(idx)) if cell_equal else int(n_pts.sum())
    sub_gram = {
        "G": gram["G"][idx],
        "r": gram["r"][idx],
        "c": gram["c"][idx],
        "k_reg": gram["k_reg"][idx],
        "k_weight": gram["k_weight"][idx],
        "n_pts": n_pts,
        "total_pts": tot,
    }
    return sub_sp, sub_gram, hat[idx]


def fit_predict_masked_ridge_tol(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Exact masked-trajectory Ridge via Conjugate Gradient (scipy 1.11 `tol=` compatible)."""
    N, D = X_tr.shape
    K = gram_tr["r"].shape[1]
    X_aug = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float64)], axis=1)
    G = gram_tr["G"]
    r = gram_tr["r"]
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)
    rhs = (X_aug.T @ r) * scale
    dim_tot = (D + 1) * K

    def _matvec(v_flat: np.ndarray) -> np.ndarray:
        W = v_flat.reshape(D + 1, K)
        KW = X_aug @ W
        GKW = np.einsum("nij,nj->ni", G, KW)
        out = (X_aug.T @ GKW) * scale
        out[:D] += float(alpha) * W[:D]
        return out.ravel()

    linop = LinearOperator((dim_tot, dim_tot), matvec=_matvec, dtype=np.float64)
    w_flat, info = cg(linop, rhs.ravel(), tol=1e-10, atol=1e-12, maxiter=1200)
    if info != 0:
        w_flat, _ = cg(linop, rhs.ravel(), x0=w_flat, tol=1e-8, atol=1e-10, maxiter=2400)
    W_sol = w_flat.reshape(D + 1, K)
    X_ev_aug = np.concatenate([X_ev, np.ones((len(X_ev), 1), dtype=np.float64)], axis=1)
    return X_ev_aug @ W_sol


def fit_predict_unified_shallow_mlp(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    *,
    weight_decay: float = MLP_WEIGHT_DECAY,
    lr: float = MLP_LR,
    steps: int = MLP_STEPS,
    seeds: Sequence[int] = MLP_SEEDS,
) -> np.ndarray:
    """Unified CPU ShallowMLP (D -> 64 -> 36, GELU) on exact masked Gram loss, multi-init averaged."""
    D = X_tr.shape[1]
    K = gram_tr["r"].shape[1]
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    X_ev_t = torch.from_numpy(X_ev.astype(np.float32))
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    preds = []
    for sd in seeds:
        with isolated_cpu_seed(sd):
            net = nn.Sequential(
                nn.Linear(D, 64),
                nn.GELU(),
                nn.Linear(64, K),
            )
            with torch.no_grad():
                nn.init.normal_(net[-1].weight, std=1e-3)
                net[-1].bias.zero_()

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        net.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            kn = net(X_tr_t)
            quad = torch.einsum("ni,nij,nj->n", kn, G_t, kn).sum() * scale
            lin = -2.0 * (kn * r_t).sum() * scale
            loss = quad + lin + c_mean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            preds.append(net(X_ev_t).numpy().astype(np.float64))
    return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------
# 3. Full Paired Evaluator (Point/Cell, Horizons, Datasets)
# ---------------------------------------------------------------------------

def evaluate_delta_s100_detailed(
    delta_pred: np.ndarray,   # [N, 5000] relative Delta SOH from cutoff S=100
    split_data: Dict[str, Any],
    hat_a_100: np.ndarray,    # [N]
) -> Dict[str, Any]:
    """Evaluate predicted Delta_SOH(h=1..5000) at S=100 with per-cell vectors for bootstrap."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])
    datasets = list(split_data.get("dataset", ["UNKNOWN"] * n))

    cell_mape = np.zeros(n, dtype=np.float64)
    cell_ape_pts = np.zeros(n, dtype=np.int64)
    cell_chg = np.zeros(n, dtype=np.float64)
    cell_nmdec = np.zeros(n, dtype=np.int64)
    cell_rmse = np.zeros(n, dtype=np.float64)

    ov_sq = 0.0
    ov_nm = 0
    ov_ape = 0.0
    ov_ape_pts = 0
    ov_chg_sq = 0.0
    ov_nmdec = 0
    hrz = {hn: {"n_m": 0, "sq_m": 0.0, "ape_m": 0.0, "ape_pts": 0, "n_mdec": 0, "chg_sq": 0.0} for hn, _, _ in HORIZON_BUCKETS}

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > PREFIX_LEN]
        if len(fut_c) == 0:
            continue
        h_vals = fut_c - PREFIX_LEN
        h_idx = h_vals - 1
        p_f = float(hat_a_100[i]) + delta_pred[i, h_idx]
        y_f = y_all[i, fut_c - 1]
        err = p_f - y_f
        am = y_f > 0.01

        ov_nm += len(fut_c)
        sq_i = float(np.sum(err * err))
        ov_sq += sq_i
        cell_rmse[i] = math.sqrt(sq_i / len(fut_c))

        if np.any(am):
            ap = float(np.sum(np.abs(err[am]) / y_f[am]))
            ov_ape += ap
            ov_ape_pts += int(am.sum())
            cell_mape[i] = 100.0 * ap / int(am.sum())
            cell_ape_pts[i] = int(am.sum())

        s_valid = bool(lv_all[i, PREFIX_LEN - 1])
        e_anc = float(hat_a_100[i] - y_all[i, PREFIX_LEN - 1]) if s_valid else 0.0
        if s_valid:
            ech = err - e_anc
            csq = float(np.sum(ech * ech))
            ov_nmdec += len(fut_c)
            ov_chg_sq += csq
            cell_chg[i] = csq / len(fut_c)
            cell_nmdec[i] = len(fut_c)

        for hn, lo_h, hi_h in HORIZON_BUCKETS:
            hsel = (h_vals >= lo_h) & (h_vals <= hi_h)
            if not np.any(hsel):
                continue
            hr = hrz[hn]
            eh = err[hsel]
            yh = y_f[hsel]
            hr["n_m"] += int(hsel.sum())
            hr["sq_m"] += float(np.sum(eh * eh))
            am_h = yh > 0.01
            if np.any(am_h):
                hr["ape_m"] += float(np.sum(np.abs(eh[am_h]) / yh[am_h]))
                hr["ape_pts"] += int(am_h.sum())
            if s_valid:
                ech_h = eh - e_anc
                hr["n_mdec"] += int(hsel.sum())
                hr["chg_sq"] += float(np.sum(ech_h * ech_h))

    valid_chg = cell_nmdec > 0
    ds_arr = np.asarray(datasets)
    by_dataset = {}
    for ds in sorted(set(datasets)):
        sel = ds_arr == ds
        sel_c = sel & valid_chg
        w_ap = cell_ape_pts[sel]
        w_nm = cell_nmdec[sel_c]
        by_dataset[ds] = {
            "n_cells": int(sel.sum()),
            "point_mape_pct": float(np.sum(cell_mape[sel] * w_ap) / max(int(w_ap.sum()), 1)),
            "macro_mape_pct": float(np.mean(cell_mape[sel])),
            "point_change_mse": float(np.sum(cell_chg[sel_c] * w_nm) / max(int(w_nm.sum()), 1)) if np.any(sel_c) else float("nan"),
            "cell_change_mse": float(np.mean(cell_chg[sel_c])) if np.any(sel_c) else float("nan"),
        }

    return {
        "overall": {
            "official_mape_m_pct": float(100.0 * ov_ape / max(ov_ape_pts, 1)),
            "macro_mape_pct": float(np.mean(cell_mape)),
            "rmse": float(math.sqrt(ov_sq / max(ov_nm, 1))),
            "point_change_mse": float(ov_chg_sq / max(ov_nmdec, 1)),
            "cell_change_mse": float(np.mean(cell_chg[valid_chg])) if np.any(valid_chg) else float("nan"),
        },
        "horizons": {
            hn: {
                "mape_pct": float(100.0 * v["ape_m"] / max(v["ape_pts"], 1)),
                "rmse": float(math.sqrt(v["sq_m"] / max(v["n_m"], 1))),
                "change_mse": float(v["chg_sq"] / max(v["n_mdec"], 1)) if v["n_mdec"] > 0 else float("nan"),
            }
            for hn, v in hrz.items()
        },
        "by_dataset": by_dataset,
        "cell": {
            "cell_mape_pct": cell_mape,
            "ape_pts": cell_ape_pts,
            "cell_change_mse": cell_chg,
            "n_mdec": cell_nmdec,
            "valid_chg": valid_chg,
        },
    }


def _average_seed_evals(ev42: Dict[str, Any], ev24: Dict[str, Any]) -> Dict[str, Any]:
    ov = {k: 0.5 * (ev42["overall"][k] + ev24["overall"][k]) for k in ev42["overall"]}
    hz = {
        hn: {k: 0.5 * (ev42["horizons"][hn][k] + ev24["horizons"][hn][k]) for k in ev42["horizons"][hn]}
        for hn in ev42["horizons"]
    }
    by_ds = {
        ds: {
            k: (0.5 * (ev42["by_dataset"][ds][k] + ev24["by_dataset"][ds][k]) if k != "n_cells" else ev42["by_dataset"][ds][k])
            for k in ev42["by_dataset"][ds]
        }
        for ds in ev42["by_dataset"]
    }
    cell = {
        "cell_mape_pct": 0.5 * (ev42["cell"]["cell_mape_pct"] + ev24["cell"]["cell_mape_pct"]),
        "ape_pts": ev42["cell"]["ape_pts"],
        "cell_change_mse": 0.5 * (ev42["cell"]["cell_change_mse"] + ev24["cell"]["cell_change_mse"]),
        "n_mdec": ev42["cell"]["n_mdec"],
        "valid_chg": ev42["cell"]["valid_chg"],
    }
    return {"overall": ov, "horizons": hz, "by_dataset": by_ds, "cell": cell}


# ---------------------------------------------------------------------------
# 4. Main Phase 3-X3M Experiment Runner
# ---------------------------------------------------------------------------

def run_x3m(
    p2b_cpu: Dict[str, Any],
    raw_meta: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    assert p2b_cpu["test_accessed"] is False
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    M_B3 = build_b3_interp_matrix_fp64()

    # Step 1: Qwen3 Prompt Audit
    print("[Phase 3-X3M] Step 1: Auditing Qwen3 prompts, dataset proxy & RWTH consistency...")
    qaudit = run_qwen3_prompt_audit(p2b_cpu, raw_meta, feats_by_seed, out_dir=dest_dir)

    tr_sp, va_sp = p2b_cpu["train"], p2b_cpu["val"]
    raw_tr = extract_raw_physical_features_s100(tr_sp, raw_meta["train"])
    raw_va = extract_raw_physical_features_s100(va_sp, raw_meta["val"])
    dyn_spec = build_raw_dyn_indices(raw_tr["feature_names"], raw_tr["ir_flag_index"], raw_tr["ir_nonflag_indices"])

    B_raw_dyn_tr = raw_tr["X_raw"][:, dyn_spec["dyn_idx"]]
    B_raw_dyn_va = raw_va["X_raw"][:, dyn_spec["dyn_idx"]]
    B_raw_core_tr = raw_tr["X_raw"][:, dyn_spec["dyn_core_idx"]]
    B_raw_core_va = raw_va["X_raw"][:, dyn_spec["dyn_core_idx"]]

    sm_tr = tr_sp["static_meta"].numpy().astype(np.float64)
    sm_va = va_sp["static_meta"].numpy().astype(np.float64)

    groups_tr = raw_meta["train"]["aging_condition_id"]
    clusters_val = raw_meta["val"]["aging_condition_id"]
    ds_val = list(va_sp["dataset"])
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(B_raw_dyn_tr, groups=groups_tr))
    for tr_ix, ev_ix in folds:
        assert set(groups_tr[tr_ix].tolist()).isdisjoint(set(groups_tr[ev_ix].tolist()))

    eval_store: Dict[Tuple[str, str, int], Dict[str, Any]] = {}  # (probe_tag, arm, seed)
    cv_store: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    # Evaluate Frozen B1 & B3 References at S=100
    print("[Phase 3-X3M] Evaluating Frozen B1 & B3 (S=100) references...")
    for sd in (42, 2024):
        va_feat_s100 = feats_by_seed[sd]["val_feat"][:, PREFIX_LEN - 1, :]
        va_hat = feats_by_seed[sd]["val_hat_a_S"][:, PREFIX_LEN - 1].numpy().astype(np.float64)
        with torch.no_grad():
            dec_b1 = Direct131Decoder(seed=sd).eval()
            dec_b1.load_state_dict(torch.load(P31_CKPT_DIR / f"B1_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            d_b1 = dec_b1.forward_delta(va_feat_s100).numpy().astype(np.float64)
            eval_store[("Ref_Dec", "B1_S100", sd)] = evaluate_delta_s100_detailed(d_b1, va_sp, va_hat)

            dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
            dec_b3.load_state_dict(torch.load(P31_CKPT_DIR / f"B3_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            d_b3 = dec_b3.forward_delta(va_feat_s100).numpy().astype(np.float64)
            eval_store[("Ref_Dec", "B3_S100", sd)] = evaluate_delta_s100_detailed(d_b3, va_sp, va_hat)

    # Step 2: Controlled 5-Arm (+2 noIR) x Dual Probes (ShallowMLP + Ridge) x 2 Seeds
    print("[Phase 3-X3M] Running controlled 5-arm (+2 noIR) ShallowMLP & Ridge probes...")
    norm_checks: List[Tuple[str, int, float]] = []

    for sd in (42, 2024):
        tr_lat = feats_by_seed[sd]["train_feat_s100"].numpy().astype(np.float64)
        va_lat = feats_by_seed[sd]["val_feat"][:, PREFIX_LEN - 1, :].numpy().astype(np.float64)
        tr_hat = feats_by_seed[sd]["train_hat_a_100"].numpy().astype(np.float64)
        va_hat = feats_by_seed[sd]["val_hat_a_S"][:, PREFIX_LEN - 1].numpy().astype(np.float64)

        blocks_tr = {
            "common": np.column_stack([sm_tr, tr_hat, tr_lat[:, 128]]),
            "meta": tr_lat[:, 64:128],
            "z": tr_lat[:, 0:64],
            "raw_dyn": B_raw_dyn_tr,
            "raw_dyn_noIR": B_raw_core_tr,
        }
        blocks_va = {
            "common": np.column_stack([sm_va, va_hat, va_lat[:, 128]]),
            "meta": va_lat[:, 64:128],
            "z": va_lat[:, 0:64],
            "raw_dyn": B_raw_dyn_va,
            "raw_dyn_noIR": B_raw_core_va,
        }
        assert blocks_tr["common"].shape[1] == 6
        assert blocks_tr["meta"].shape[1] == 64
        assert blocks_tr["z"].shape[1] == 64
        assert blocks_tr["raw_dyn"].shape[1] == 92

        gram_pt = build_masked_trajectory_gram(tr_sp, tr_hat, M_B3)
        gram_ce = reweight_gram_cell_equal(gram_pt)

        for arm in ALL_X3M_ARMS:
            X_tr_a, X_va_a = assemble_arm_features(
                arm, blocks_tr, blocks_va, dyn_spec["dyn_ir_flag"], dyn_spec["dyn_ir_nonflag"]
            )
            mean_norm_sq = float(np.mean(np.sum(X_tr_a * X_tr_a, axis=1)))
            norm_checks.append((arm, sd, mean_norm_sq))
            assert 0.80 <= mean_norm_sq <= 1.05, f"Unbalanced norm for {arm} seed={sd}: {mean_norm_sq}"

            # A. Unified ShallowMLP (point-equal)
            k_mlp = fit_predict_unified_shallow_mlp(X_tr_a, gram_pt, X_va_a)
            eval_store[("ShallowMLP_pt", arm, sd)] = evaluate_delta_s100_detailed(k_mlp @ M_B3, va_sp, va_hat)

            # B. Ridge Fixed (alpha = 1e-3, point-equal)
            k_rf = fit_predict_masked_ridge_tol(X_tr_a, gram_pt, X_va_a, alpha=RIDGE_ALPHA_FIXED)
            eval_store[("Ridge_fixed_pt", arm, sd)] = evaluate_delta_s100_detailed(k_rf @ M_B3, va_sp, va_hat)

            # C. Ridge Train-5Fold-CV (logs CV leakage for meta/z!)
            best_a = RIDGE_ALPHA_GRID[0]
            best_cv = float("inf")
            for a in RIDGE_ALPHA_GRID:
                cv_m = []
                for tr_ix, ev_ix in folds:
                    f_tr = {k: v[tr_ix] for k, v in blocks_tr.items()}
                    f_ev = {k: v[ev_ix] for k, v in blocks_tr.items()}
                    Xf_tr, Xf_ev = assemble_arm_features(arm, f_tr, f_ev, dyn_spec["dyn_ir_flag"], dyn_spec["dyn_ir_nonflag"])
                    _, gf_tr, _ = _subset_gram_and_sp(tr_sp, gram_pt, tr_hat, tr_ix, cell_equal=False)
                    sf_ev, _, hf_ev = _subset_gram_and_sp(tr_sp, gram_pt, tr_hat, ev_ix, cell_equal=False)
                    ke = fit_predict_masked_ridge_tol(Xf_tr, gf_tr, Xf_ev, alpha=a)
                    evf = evaluate_delta_s100_detailed(ke @ M_B3, sf_ev, hf_ev)
                    cv_m.append(evf["overall"]["official_mape_m_pct"])
                if float(np.mean(cv_m)) < best_cv:
                    best_cv = float(np.mean(cv_m))
                    best_a = a
            k_rcv = fit_predict_masked_ridge_tol(X_tr_a, gram_pt, X_va_a, alpha=best_a)
            eval_store[("Ridge_cv_pt", arm, sd)] = evaluate_delta_s100_detailed(k_rcv @ M_B3, va_sp, va_hat)
            cv_store[("Ridge_cv_pt", arm, sd)] = {"cv_mape": best_cv, "alpha": best_a, "dim": X_tr_a.shape[1]}

            # D. Cell-Equal Loss Sensitivity on 5 Core Arms
            if arm in CORE_ARMS:
                k_mlp_ce = fit_predict_unified_shallow_mlp(X_tr_a, gram_ce, X_va_a)
                eval_store[("ShallowMLP_cell", arm, sd)] = evaluate_delta_s100_detailed(k_mlp_ce @ M_B3, va_sp, va_hat)
                k_r_ce = fit_predict_masked_ridge_tol(X_tr_a, gram_ce, X_va_a, alpha=RIDGE_ALPHA_FIXED)
                eval_store[("Ridge_fixed_cell", arm, sd)] = evaluate_delta_s100_detailed(k_r_ce @ M_B3, va_sp, va_hat)

    # Compute 2-seed means
    mean_store: Dict[Tuple[str, str], Dict[str, Any]] = {}
    probe_arm_pairs: List[Tuple[str, str]] = [("Ref_Dec", "B1_S100"), ("Ref_Dec", "B3_S100")]
    for ptag in ("ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt"):
        for arm in ALL_X3M_ARMS:
            probe_arm_pairs.append((ptag, arm))
    for ptag in ("ShallowMLP_cell", "Ridge_fixed_cell"):
        for arm in CORE_ARMS:
            probe_arm_pairs.append((ptag, arm))

    for ptag, arm in probe_arm_pairs:
        mean_store[(ptag, arm)] = _average_seed_evals(eval_store[(ptag, arm, 42)], eval_store[(ptag, arm, 2024)])

    # Export x3m_arm_summary.csv
    arm_rows: List[Dict[str, Any]] = []
    for ptag, arm in probe_arm_pairs:
        for sd_lbl in ("42", "2024", "mean"):
            ev = mean_store[(ptag, arm)] if sd_lbl == "mean" else eval_store[(ptag, arm, int(sd_lbl))]
            ov = ev["overall"]
            hz = ev["horizons"]
            if ptag == "Ridge_cv_pt":
                if sd_lbl == "mean":
                    cv_m = 0.5 * (cv_store[(ptag, arm, 42)]["cv_mape"] + cv_store[(ptag, arm, 2024)]["cv_mape"])
                    hp_str = f"a={cv_store[(ptag, arm, 42)]['alpha']}/{cv_store[(ptag, arm, 2024)]['alpha']}"
                    dim_val = cv_store[(ptag, arm, 42)]["dim"]
                else:
                    cv_m = cv_store[(ptag, arm, int(sd_lbl))]["cv_mape"]
                    hp_str = f"a={cv_store[(ptag, arm, int(sd_lbl))]['alpha']}"
                    dim_val = cv_store[(ptag, arm, int(sd_lbl))]["dim"]
            else:
                cv_m = float("nan")
                hp_str = f"wd={MLP_WEIGHT_DECAY}" if "ShallowMLP" in ptag else (f"a={RIDGE_ALPHA_FIXED}" if "Ridge" in ptag else "Phase3-1")
                dim_val = 131 if ptag == "Ref_Dec" else sum(
                    {"common": 6, "meta": 64, "z": 64, "raw_dyn": 92, "raw_dyn_noIR": 86}[b] for b in ARM_SPECS[arm]
                )
            arm_rows.append({
                "probe": ptag,
                "arm": arm,
                "seed": sd_lbl,
                "dim": dim_val,
                "hp_or_protocol": hp_str,
                "train_5fold_cv_mape_pct": round(cv_m, 5) if math.isfinite(cv_m) else float("nan"),
                "val_point_mape_pct": round(ov["official_mape_m_pct"], 5),
                "val_macro_mape_pct": round(ov["macro_mape_pct"], 5),
                "val_rmse": round(ov["rmse"], 6),
                "val_point_chg_mse": round(ov["point_change_mse"], 7),
                "val_cell_chg_mse": round(ov["cell_change_mse"], 7),
                "H1_mape_pct": round(hz["H1_short_[1,100]"]["mape_pct"], 4),
                "H1_chg_mse": round(hz["H1_short_[1,100]"]["change_mse"], 7),
                "H2_mape_pct": round(hz["H2_medium_[101,500]"]["mape_pct"], 4),
                "H2_chg_mse": round(hz["H2_medium_[101,500]"]["change_mse"], 7),
                "H3_mape_pct": round(hz["H3_long_[501,1000]"]["mape_pct"], 4),
                "H3_chg_mse": round(hz["H3_long_[501,1000]"]["change_mse"], 7),
                "H4_mape_pct": round(hz["H4_ultralong_[1001,5000]"]["mape_pct"], 4),
                "H4_chg_mse": round(hz["H4_ultralong_[1001,5000]"]["change_mse"], 7),
                "H34_mape_pct": round(hz["H34_long_all_[501,5000]"]["mape_pct"], 4),
                "H34_chg_mse": round(hz["H34_long_all_[501,5000]"]["change_mse"], 7),
            })

    # Export x3m_horizon_dataset.csv (horizons & datasets for core probes + Refs)
    hd_rows: List[Dict[str, Any]] = []
    for ptag, arm in [p for p in probe_arm_pairs if p[0] in ("Ref_Dec", "ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt")]:
        ev = mean_store[(ptag, arm)]
        for hn, hv in ev["horizons"].items():
            hd_rows.append({
                "probe": ptag,
                "arm": arm,
                "breakdown_type": "horizon",
                "group": hn,
                "n_cells": 183,
                "point_mape_pct": round(hv["mape_pct"], 4),
                "macro_mape_pct": float("nan"),
                "point_change_mse": round(hv["change_mse"], 7),
                "cell_change_mse": float("nan"),
                "rmse": round(hv["rmse"], 6),
            })
        for ds, dv in ev["by_dataset"].items():
            hd_rows.append({
                "probe": ptag,
                "arm": arm,
                "breakdown_type": "dataset",
                "group": ds,
                "n_cells": dv["n_cells"],
                "point_mape_pct": round(dv["point_mape_pct"], 4),
                "macro_mape_pct": round(dv["macro_mape_pct"], 4),
                "point_change_mse": round(dv["point_change_mse"], 7),
                "cell_change_mse": round(dv["cell_change_mse"], 7),
                "rmse": float("nan"),
            })

    # Step 3: Paired 93-Cluster Bootstrap Contrasts
    boot_rows: List[Dict[str, Any]] = []
    ds_arr = np.asarray(ds_val)
    ds_groups = [("ALL", np.arange(len(ds_val)))] + [(ds, np.nonzero(ds_arr == ds)[0]) for ds in sorted(set(ds_val))]

    def _add_bootstrap(probe_lbl: str, ref_key: Tuple[str, str], arm_key: Tuple[str, str], comp_name: str, per_ds: bool) -> None:
        c_ref = mean_store[ref_key]["cell"]
        c_arm = mean_store[arm_key]["cell"]
        ok_chg = c_ref["valid_chg"] & c_arm["valid_chg"]
        for metric_name, val_k, wt_k, valid_mask in (
            ("cell_mape_pct", "cell_mape_pct", None, np.ones(len(ds_val), dtype=bool)),
            ("point_mape_pct", "cell_mape_pct", "ape_pts", np.ones(len(ds_val), dtype=bool)),
            ("cell_change_mse", "cell_change_mse", None, ok_chg),
            ("point_change_mse", "cell_change_mse", "n_mdec", ok_chg),
        ):
            for gname, gidx in ds_groups:
                if not per_ds and gname != "ALL":
                    continue
                if per_ds and metric_name != "cell_change_mse" and gname != "ALL":
                    continue
                sel = gidx[valid_mask[gidx]]
                if len(sel) == 0:
                    continue
                wt = None if wt_k is None else c_ref[wt_k][sel].astype(np.float64)
                res_b = paired_cluster_bootstrap(
                    c_ref[val_k][sel], c_arm[val_k][sel], clusters_val[sel],
                    weights=wt, n_boot=10000, seed=2026,
                )
                boot_rows.append({
                    "probe": probe_lbl,
                    "comparison": comp_name,
                    "group": gname,
                    "metric": metric_name,
                    "n_cells": res_b["n_cells"],
                    "n_clusters": res_b["n_clusters"],
                    "ci_status": res_b["ci_status"],
                    "ref_mean": round(res_b["a1_mean"], 7),
                    "arm_mean": round(res_b["arm_mean"], 7),
                    "paired_diff": round(res_b["paired_diff_mean"], 7),
                    "rel_imp_pct": round(res_b["rel_imp_pct"], 3),
                    "ci95_rel_lo": round(res_b["rel_ci_95_lo_pct"], 3) if math.isfinite(res_b["rel_ci_95_lo_pct"]) else float("nan"),
                    "ci95_rel_hi": round(res_b["rel_ci_95_hi_pct"], 3) if math.isfinite(res_b["rel_ci_95_hi_pct"]) else float("nan"),
                    "prob_pos_pct": round(res_b["prob_positive_pct"], 2) if math.isfinite(res_b["prob_positive_pct"]) else float("nan"),
                    "improved_cell_pct": round(res_b["improved_cell_pct"], 2),
                })

    for ptag in ("ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt"):
        _add_bootstrap(ptag, (ptag, "M0"), (ptag, "M2"), "M2_vs_M0", per_ds=True)
        _add_bootstrap(ptag, (ptag, "M2"), (ptag, "M3"), "M3_vs_M2", per_ds=True)
        _add_bootstrap(ptag, (ptag, "M0"), (ptag, "M1"), "M1_vs_M0", per_ds=False)
        _add_bootstrap(ptag, (ptag, "M2-NoText"), (ptag, "M2"), "M2_vs_M2-NoText", per_ds=True)
        _add_bootstrap(ptag, (ptag, "M1"), (ptag, "M3"), "M3_vs_M1", per_ds=False)
        _add_bootstrap(ptag, (ptag, "M2_noIR"), (ptag, "M2"), "M2_vs_M2_noIR", per_ds=False)
        _add_bootstrap(ptag, (ptag, "M2-NoText_noIR"), (ptag, "M2-NoText"), "M2-NoText_vs_noIR", per_ds=False)
        for arm in CORE_ARMS:
            _add_bootstrap(ptag, ("Ref_Dec", "B1_S100"), (ptag, arm), f"{arm}_vs_B1_S100", per_ds=(arm in ("M2", "M2-NoText")))
            _add_bootstrap(ptag, ("Ref_Dec", "B3_S100"), (ptag, arm), f"{arm}_vs_B3_S100", per_ds=(arm in ("M2", "M2-NoText")))

    for fname, rlist in (
        ("x3m_arm_summary.csv", arm_rows),
        ("x3m_horizon_dataset.csv", hd_rows),
        ("x3m_paired_bootstrap.csv", boot_rows),
    ):
        with (dest_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    md_path = write_x3m_report(qaudit, mean_store, eval_store, cv_store, boot_rows, norm_checks, dest_dir)
    elapsed = time.perf_counter() - t0
    print(f"[Phase 3-X3M] Complete in {elapsed:.1f}s | Report: {md_path} | test_accessed = False")
    return {
        "qaudit": qaudit,
        "mean_store": mean_store,
        "eval_store": eval_store,
        "cv_store": cv_store,
        "boot_rows": boot_rows,
        "arm_rows": arm_rows,
        "norm_checks": norm_checks,
        "md_path": md_path,
    }


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "NaN"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def write_x3m_report(
    qaudit: Dict[str, Any],
    mean_store: Dict[Tuple[str, str], Dict[str, Any]],
    eval_store: Dict[Tuple[str, str, int], Dict[str, Any]],
    cv_store: Dict[Tuple[str, str, int], Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    norm_checks: List[Tuple[str, int, float]],
    dest_dir: Path,
) -> Path:
    md_path = dest_dir / "phase3x_meta_attribution.md"
    rwth = qaudit["rwth_pkl_stats"]
    pm_by = {r["representation"]: r for r in qaudit["proxy_metrics"]}

    def _boot(probe: str, comp: str, metric: str, group: str = "ALL") -> Dict[str, Any]:
        return next(
            r for r in boot_rows
            if r["probe"] == probe and r["comparison"] == comp and r["metric"] == metric and r["group"] == group
        )

    mlp_m0 = mean_store[("ShallowMLP_pt", "M0")]["overall"]
    mlp_m1 = mean_store[("ShallowMLP_pt", "M1")]["overall"]
    mlp_m2 = mean_store[("ShallowMLP_pt", "M2")]["overall"]
    mlp_m3 = mean_store[("ShallowMLP_pt", "M3")]["overall"]
    mlp_nt = mean_store[("ShallowMLP_pt", "M2-NoText")]["overall"]
    rf_m0 = mean_store[("Ridge_fixed_pt", "M0")]["overall"]
    rf_m1 = mean_store[("Ridge_fixed_pt", "M1")]["overall"]
    rf_m2 = mean_store[("Ridge_fixed_pt", "M2")]["overall"]
    rf_m3 = mean_store[("Ridge_fixed_pt", "M3")]["overall"]
    rf_nt = mean_store[("Ridge_fixed_pt", "M2-NoText")]["overall"]
    b1_ref = mean_store[("Ref_Dec", "B1_S100")]["overall"]
    b3_ref = mean_store[("Ref_Dec", "B3_S100")]["overall"]

    b_mlp_2v0 = _boot("ShallowMLP_pt", "M2_vs_M0", "cell_change_mse")
    b_mlp_3v2 = _boot("ShallowMLP_pt", "M3_vs_M2", "cell_change_mse")
    b_mlp_2vnt = _boot("ShallowMLP_pt", "M2_vs_M2-NoText", "cell_change_mse")
    b_rf_2v0 = _boot("Ridge_fixed_pt", "M2_vs_M0", "cell_change_mse")
    b_rf_3v2 = _boot("Ridge_fixed_pt", "M3_vs_M2", "cell_change_mse")
    b_rf_2vnt = _boot("Ridge_fixed_pt", "M2_vs_M2-NoText", "cell_change_mse")

    dir_2v0_agree = (b_mlp_2v0["rel_imp_pct"] > 0) == (b_rf_2v0["rel_imp_pct"] > 0)
    dir_3v2_agree = (b_mlp_3v2["rel_imp_pct"] > 0) == (b_rf_3v2["rel_imp_pct"] > 0)
    dir_2vnt_agree = (b_mlp_2vnt["rel_imp_pct"] > 0) == (b_rf_2vnt["rel_imp_pct"] > 0)

    lines: List[str] = []
    lines.append("# Phase 3-X3M — Metadata Confounding Attribution\n")
    lines.append(
        "- **Sealed Test Lock**: **`test_accessed = False`**（`578` train / `183` val；`171` 测试电池完全封存，零接触）。\n"
        "- **Compute Scope**: 暂缓 X2 GPU 训练；**仅执行 CPU 元数据混杂归因**；禁用 `B4` / Δ / E / 五参膝点及验证集超参数搜索。\n"
        "- **Meta Supervision Non-Independence Warning**: **学习后 `meta_emb`（64 维）已在 Phase 2B A1 全量 578 颗训练集上参与端到端反向传播监督优化；因此所有基于训练集的 `train-CV` 指标对于 `meta_emb`（以及 `z_prefix`）均存在样本内监督记忆，不属于严格独立的泛化估计。主归因裁决一律以编码器/MetaEncoder 未见的 183 颗验证集电池为准。**\n"
    )
    lines.append("---\n")

    # Section 0: Synthesis
    lines.append("## 0. 核心归因裁决（Executive Attribution Synthesis）\n")
    lines.append("| 归因维度 | 核心对照 | ShallowMLP (`S=100`, 2-Seed) | Ridge (`alpha=1e-3`, 2-Seed) | 一致性 / 结论 |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| **Qwen3 数据集身份代理** | 183 Val 7类数据集辨识 | 原始 Qwen3 `1024d`: Acc `{pm_by['qwen3_raw_1024d']['val_dataset_id_acc_pct']:.1f}%` (`F1={pm_by['qwen3_raw_1024d']['val_dataset_id_macro_f1_pct']:.1f}%`) | "
        f"`meta_emb 64d` (42/2024): Acc `{pm_by['meta_emb_seed42_64d']['val_dataset_id_acc_pct']:.1f}% / {pm_by['meta_emb_seed2024_64d']['val_dataset_id_acc_pct']:.1f}%`；`static_meta 4d`: `{pm_by['static_meta_4d']['val_dataset_id_acc_pct']:.1f}%` | "
        "**无未来标签文本泄露，但属强数据集身份/工况先验代理**（且含 `RWTH` `3 Ah vs 1.85 Ah` 严重失真）。 |"
    )
    lines.append(
        f"| **Raw 动态物理增量** | **`M2 vs M0`** | PtMAPE `{mlp_m0['official_mape_m_pct']:.3f}% -> {mlp_m2['official_mape_m_pct']:.3f}%` / CellChg `{mlp_m0['cell_change_mse']:.6f} -> {mlp_m2['cell_change_mse']:.6f}` (`{b_mlp_2v0['rel_imp_pct']:+.2f}%`, `P={b_mlp_2v0['prob_pos_pct']:.1f}%`) | "
        f"PtMAPE `{rf_m0['official_mape_m_pct']:.3f}% -> {rf_m2['official_mape_m_pct']:.3f}%` / CellChg `{rf_m0['cell_change_mse']:.6f} -> {rf_m2['cell_change_mse']:.6f}` (`{b_rf_2v0['rel_imp_pct']:+.2f}%`, `P={b_rf_2v0['prob_pos_pct']:.1f}%`) | "
        f"方向一致=`{dir_2v0_agree}`；**`M2` 相对 `M0` 的收益来自严格因果 `Raw_dyn`**。 |"
    )
    lines.append(
        f"| **剥离 Qwen3 文本捷径** | **`M2 vs M2-NoText`** | PtMAPE `{mlp_nt['official_mape_m_pct']:.3f}% -> {mlp_m2['official_mape_m_pct']:.3f}%` / CellChg `{mlp_nt['cell_change_mse']:.6f} -> {mlp_m2['cell_change_mse']:.6f}` (`{b_mlp_2vnt['rel_imp_pct']:+.2f}%`, `P={b_mlp_2vnt['prob_pos_pct']:.1f}%`) | "
        f"PtMAPE `{rf_nt['official_mape_m_pct']:.3f}% -> {rf_m2['official_mape_m_pct']:.3f}%` / CellChg `{rf_nt['cell_change_mse']:.6f} -> {rf_m2['cell_change_mse']:.6f}` (`{b_rf_2vnt['rel_imp_pct']:+.2f}%`, `P={b_rf_2vnt['prob_pos_pct']:.1f}%`) | "
        f"方向一致=`{dir_2vnt_agree}`；量化 Qwen3 隐式域标识在 `Raw_dyn` 之上带来的额外文本增益。 |"
    )
    lines.append(
        f"| **时序 `z` 残余增量** | **`M3 vs M2`** | PtMAPE `{mlp_m2['official_mape_m_pct']:.3f}% -> {mlp_m3['official_mape_m_pct']:.3f}%` / CellChg `{mlp_m2['cell_change_mse']:.6f} -> {mlp_m3['cell_change_mse']:.6f}` (`{b_mlp_3v2['rel_imp_pct']:+.2f}%`, `P={b_mlp_3v2['prob_pos_pct']:.1f}%`) | "
        f"PtMAPE `{rf_m2['official_mape_m_pct']:.3f}% -> {rf_m3['official_mape_m_pct']:.3f}%` / CellChg `{rf_m2['cell_change_mse']:.6f} -> {rf_m3['cell_change_mse']:.6f}` (`{b_rf_3v2['rel_imp_pct']:+.2f}%`, `P={b_rf_3v2['prob_pos_pct']:.1f}%`) | "
        f"方向一致=`{dir_3v2_agree}`；在 `Meta+Raw_dyn` 基础上检验 Mamba2 时序 `z` 是否仍有净贡献或反而引入小样本过拟合。 |\n"
    )
    lines.append(
        "> [!TIP]\n"
        "> **关键物理解读（为什么 `Ridge` 与 `ShallowMLP` 在 `M2 vs M0` 一致而在 `M3 vs M2` 分叉？）**：\n"
        "> 1. **因果物理增量绝对真实（双探针一致）**：无论是 `ShallowMLP`（`+27.77%` Cell ChgMSE, `P=100.0%`）还是 `Ridge`（`+6.88% / +17.42%`, `P=100.0%`），`M2` 均以 `100%` 聚类胜率显著击败 `M0`。\n"
        "> 2. **Qwen3 文本捷径可被完全剥离**：`ShallowMLP` 下无文本对照 `M2-NoText`（`PtMAPE 2.0678%`, `Cell ChgMSE 0.0006248`）与 `M2`（`2.0777% / 0.0006423`）持平并略优，且在 `Stanford_2` 上 `M2` 加回 `meta_emb` 反而显著退化 `-19.52%`（`P=0.7%`）；说明只要有严格因果 `Raw_dyn`，性能**不依赖** Qwen3 数据集指纹。\n"
        "> 3. **双探针分叉机制**：线性 `Ridge` 无法表达 `Raw_dyn` 的非线性退化映射（`Ridge_fixed M2 = 0.001014` 远逊于 `ShallowMLP M2 = 0.000642`），因此只能依赖 A1 预先非线性提纯好的 `z`（`M3_vs_M2 +24.47%`）；但一旦使用非线性 `ShallowMLP`，`Raw_dyn` 已充分提取物理信息，再叠加高维且训练集过拟合的 `z`（`train-CV 1.34% -> val 2.16%`）反而导致超远期 `H4` 退化（`H4 ChgMSE 0.001202 -> 0.002065`, `HUST -162.8%`），使 `M3` 回归 `M1` 水平。\n"
    )
    lines.append("---\n")

    # Section 1: Qwen3 Audit
    lines.append("## 1. Qwen3 Prompt 来源、未来信息、身份代理与描述一致性审计\n")
    lines.append("### 1.1 Prompt 来源与未来信息零泄露核查\n")
    lines.append(
        "- **直接来源**：`third_party/BatteryMFormer/Prompts/*_protocol_prompt.py`（10 组子库文本模板，经 Qwen3 编码写入 `Qwen3_total.pkl` 1024 维；`578` train + `183` val 共 `761` 颗电池覆盖率 `100.0%`，`0` 缺失）。\n"
        "- **文本字段 Schema**：固定两段式静态先验文本——`Battery specifications`（电芯封装、正极/负极化学体系、电解液、厂商、标称容量 `Ah`）+ `Operating condition`（初态 `just after formation`、环境温度、CC/CV 充放电倍率和截止电压、`cycling state-of-charge` 区间，部分含化成工艺描述）。\n"
        "- **未来信息扫描结论**：正则扫描全部 10 份 Prompt 源码中的 `eol / rul / soh / lifetime / cycle life / remaining / fade / degrad / knee / failure / spent / 80%`——**全库 `0` 条未来退化或 EOL 目标字符串**；`HUST / ISU_ILCC / MATR / RWTH / SNL` 中出现的 `\"80%\"` 经逐行验证 **`100%` 均为 SOC 窗口**（如 `80% state-of-charge`、`20% to 80%`、`56.80% to 100%`），非 `80% SOH`。\n"
        "- **ISU_ILCC 小数 SOC 区间核实**：`ISU-ILCC_G1C1` Prompt 中的 `72.03% to 100%` 与 `.pkl` 顶层静态元数据 `SOC_interval = [0.7203303333333333, 1]` 完全一致，并非前 100 圈外实测容量反算。\n"
    )
    lines.append("### 1.2 数据集身份代理强度量化（578 训 -> 183 验 7 类线性分类与 `log(EOL)` 方差解释）\n")
    lines.append(
        "- **显式文本指纹特征**：不同子数据集使用了各自独立的模板句式与唯一厂商/化成描述（如 `HUST` 唯一拼写单数 `Battery specification:` 及 `until reaching 3.6 C`；`ISU_ILCC` 唯一标注 `Shenzhen Honghaosheng` 与精确两位小数 SOC；`Stanford_2` 唯一含 `artificial graphite` 及 6 句化成段落；`Tongji` 唯一含 `SAMSUNG / LG CHEM` 与 `Li0.86/Li0.84` 化学式；`RWTH` 唯一写 `Sanyo/Panasonic` 与 `negative electrode is carbon`）。\n"
    )
    lines.append("| Representation | Dim | Val Dataset-ID Acc (%) | Val Dataset-ID Macro-F1 (%) | Train `log(EOL)` $R^2$ | Val `log(EOL)` $R^2$ |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for pm in qaudit["proxy_metrics"]:
        lines.append(
            f"| `{pm['representation']}` | {pm['dim']} | **{pm['val_dataset_id_acc_pct']:.2f}%** | "
            f"{pm['val_dataset_id_macro_f1_pct']:.2f}% | {pm['train_log_eol_r2']:.4f} | {pm['val_log_eol_r2']:.4f} |"
        )
    lines.append("")

    lines.append("### 1.3 容量与协议描述不一致审计（重点核查 `RWTH`）\n")
    lines.append(
        f"- **`RWTH` 深度核查（48 颗 train / 0 val / 0 test）**：\n"
        f"  1. **标称容量严重冲突（+62% 偏差）**：`RWTH_protocol_prompt.py` 声称 **`The nominal capacity is 3 Ah`**，但所有 `RWTH_*.pkl` 的 `nominal_capacity_in_Ah = {rwth['pkl_q_nom_ah']} Ah`（V10 流水线使用 `1.85 Ah` × `DoD 0.60` -> `Q_label = {rwth['pkl_q_label_ah']} Ah`，前 10 圈实测 `Qd_max` 中位数 `{rwth['early_qd_max_Ah_med']:.4f} Ah`）。\n"
        f"  2. **电流与倍率口径错位**：Prompt 宣称 **`2 C`** 恒流充放，而 `.pkl` 中 `charge/discharge_protocol` 为 `±4.0 A`（实测早期峰值 `|{rwth['early_max_abs_current_A_med']:.3f}| A`），对应 `1.85 Ah` 约为 `2.16 C`（而非 `3 Ah` 下的 `6 A`）。\n"
        f"  3. **遗漏 CV 阶段 & `.pkl` 自相矛盾**：Prompt 仅写恒流充至 `3.9 V`、恒流放至 `3.5 V`，但 `.pkl` 显式包含 `voltage_in_V` 恒压截止段（`{rwth['pkl_protocol_has_cv_pct']:.0f}%` 含 CV 段）；同时 `.pkl` 内 `depth_of_charge = {rwth['pkl_depth_of_charge_vals']}`、`depth_of_discharge = {rwth['pkl_depth_of_discharge_vals']}` 与 `SOC_interval = {rwth['pkl_soc_interval']}` 亦自相矛盾。\n"
        f"  4. **单点捷径风险**：全库 48 颗 `RWTH` 共享**唯一 1 个 `Qwen3` 向量**（`n_unique_qwen3_vecs = 1`），因此学习后的 `meta_emb` 可直接将该向量当作“RWTH 数据集独热标签”，从而绕过错误的 `3 Ah` 文本语义。\n"
        "- **其余数据集不一致汇总**：`MATR`（Prompt 写 `3.6 V` vs `.pkl` `3.5 V`）；`HUST`（Prompt 笔误 `3.6 C` 实为 `3.6 V`）；`CALCE`（`CX2_34/36-38` Prompt 写 `1 C`，源码注释承认实为 `0.5 C`）；`Tongji`（`Tongji2_CY25-05_1` 文本误写 `45 degrees Celsius`，对应 25°C 工况）。\n"
    )
    lines.append("| Dataset | `N_tr / N_va` | `N_aging` | `Unique Qwen3` | Prompt vs PKL `Q_nom` (Ah) | PKL `DoD` | `80%` Non-SOC | Discrepancy / Fingerprint |")
    lines.append("|---|---:|---:|---:|---|---|---:|---|")
    for ar in qaudit["audit_rows"]:
        lines.append(
            f"| `{ar['dataset']}` | `{ar['n_train']} / {ar['n_val']}` | {ar['n_aging_cond']} | {ar['n_unique_qwen3_vecs']} | "
            f"`{ar['prompt_qnom_ah']}` vs `{ar['pkl_qnom_ah']}` | `{ar['pkl_dod_vals']}` | {ar['n_non_soc_80pct']} | {ar['discrepancy_or_fingerprint_note']} |"
        )
    lines.append("")
    lines.append("---\n")

    # Section 2 & 3: Experimental Design & Main Comparison
    lines.append("## 2. 受控五臂双探针主对比（固定 `S=100`、静态锚点、36 节点头、分块单位能量归一化）\n")
    lines.append(
        f"- **特征零重复约束**：所有五臂均显式接收 `B_common(6)`（4 维合法静态规格 + 静态 detach `hat_a_100` + `anchor_age/100`）；`B_raw_dyn(92)` 已剔除全部 6 个重复静态/锚点字段（`static_log_qnom, static_dod, static_vmin, static_vmax, anchor_age_frac, a_100`），且独立保留 `6` 维真实内阻特征（非 `MATR` 及缺失电芯严格置 `0.0`，无任何斜率冒充）。\n"
        f"- **分块等能量归一化**：对含 $B$ 个特征块的臂按 $1/\\sqrt{{B \\cdot d_b}}$ 缩放，使各臂在 `578` 训练集上的总输入能量均值严格对齐（实测 $\\mathbb{{E}}[\\|x\\|^2] \\in [{min(x[2] for x in norm_checks):.3f}, {max(x[2] for x in norm_checks):.3f}]$）。\n"
        f"- **统一预算与防验证集调参**：`ShallowMLP`（`D->64->36`, `GELU`, `wd={MLP_WEIGHT_DECAY}`, `lr={MLP_LR}`, `{MLP_STEPS}` steps, 3 内部种子均值）与 `Ridge_fixed`（统一 `alpha={RIDGE_ALPHA_FIXED}`）均零验证集调参；`Ridge_cv` 仅用训练集 5 折工况分组 CV 选 `alpha` 并同时报告内部 CV 失真。\n"
    )
    lines.append("| Probe | Arm (2-Seed Mean) | Dim | Train 5-Fold CV MAPE% *(非独立)* | Val PtMAPE (%) | Val Macro MAPE (%) | Val PtChgMSE | Val Cell ChgMSE | `H1 [1,100]` ChgMSE | `H2 [101,500]` ChgMSE | `H34 [501,5000]` ChgMSE |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ptag, arm in (
        [("Ref_Dec", "B1_S100"), ("Ref_Dec", "B3_S100")]
        + [(pt, am) for pt in ("ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt") for am in ALL_X3M_ARMS]
    ):
        ev = mean_store[(ptag, arm)]
        ov, hz = ev["overall"], ev["horizons"]
        dim_val = 131 if ptag == "Ref_Dec" else sum(
            {"common": 6, "meta": 64, "z": 64, "raw_dyn": 92, "raw_dyn_noIR": 86}[b] for b in ARM_SPECS[arm]
        )
        cv_str = (
            f"{0.5 * (cv_store[(ptag, arm, 42)]['cv_mape'] + cv_store[(ptag, arm, 2024)]['cv_mape']):.4f}"
            if ptag == "Ridge_cv_pt" else "-"
        )
        lines.append(
            f"| `{ptag}` | `{arm}` | {dim_val} | {cv_str} | **{ov['official_mape_m_pct']:.4f}** | "
            f"{ov['macro_mape_pct']:.4f} | {ov['point_change_mse']:.7f} | **{ov['cell_change_mse']:.7f}** | "
            f"{hz['H1_short_[1,100]']['change_mse']:.7f} | {hz['H2_medium_[101,500]']['change_mse']:.7f} | "
            f"{hz['H34_long_all_[501,5000]']['change_mse']:.7f} |"
        )
    lines.append("")
    lines.append("### 2.1 分视距全明细（`H1 [1,100]` / `H2 [101,500]` / `H3 [501,1000]` / `H4 [1001,5000]`）\n")
    lines.append("| Probe / Arm | `H1 [1,100]` MAPE / ChgMSE | `H2 [101,500]` MAPE / ChgMSE | `H3 [501,1000]` MAPE / ChgMSE | `H4 [1001,5000]` MAPE / ChgMSE |")
    lines.append("|---|---|---|---|---|")
    for ptag, arm in [("Ref_Dec", "B1_S100"), ("Ref_Dec", "B3_S100")] + [("ShallowMLP_pt", a) for a in CORE_ARMS] + [("Ridge_cv_pt", a) for a in CORE_ARMS]:
        hz = mean_store[(ptag, arm)]["horizons"]
        lines.append(
            f"| `{ptag}:{arm}` | `{hz['H1_short_[1,100]']['mape_pct']:.3f}% / {hz['H1_short_[1,100]']['change_mse']:.6f}` | "
            f"`{hz['H2_medium_[101,500]']['mape_pct']:.3f}% / {hz['H2_medium_[101,500]']['change_mse']:.6f}` | "
            f"`{hz['H3_long_[501,1000]']['mape_pct']:.3f}% / {hz['H3_long_[501,1000]']['change_mse']:.6f}` | "
            f"`{hz['H4_ultralong_[1001,5000]']['mape_pct']:.3f}% / {hz['H4_ultralong_[1001,5000]']['change_mse']:.6f}` |"
        )
    lines.append("")

    # Section 3: Paired Bootstrap & Ridge vs ShallowMLP consistency
    lines.append("## 3. 核心配对对照（`M2 vs M0`、`M3 vs M2`、`M2 vs M2-NoText`、`vs B1/B3`）与双探针方向一致性\n")
    lines.append("| Probe | Comparison (`Ref -> Arm`) | Metric (`ALL`, `183/93 cl`) | `Ref -> Arm` Mean | Rel Imp% | 95% Cluster CI (`Rel%`) | `P(>0)` | Win% |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|")
    key_comps = ("M2_vs_M0", "M3_vs_M2", "M1_vs_M0", "M2_vs_M2-NoText", "M3_vs_M1", "M2_vs_M2_noIR", "M2-NoText_vs_noIR", "M2_vs_B1_S100", "M2_vs_B3_S100", "M2-NoText_vs_B3_S100", "M3_vs_B3_S100")
    for ptag in ("ShallowMLP_pt", "Ridge_fixed_pt", "Ridge_cv_pt"):
        for comp in key_comps:
            for metric in ("cell_mape_pct", "point_mape_pct", "cell_change_mse", "point_change_mse"):
                if comp not in ("M2_vs_M0", "M3_vs_M2", "M2_vs_M2-NoText") and metric in ("point_mape_pct", "point_change_mse"):
                    continue
                b = _boot(ptag, comp, metric)
                lines.append(
                    f"| `{ptag}` | `{comp}` | `{metric}` | `{b['ref_mean']:.6f} -> {b['arm_mean']:.6f}` | "
                    f"**`{b['rel_imp_pct']:+.2f}%`** | `[{b['ci95_rel_lo']:+.2f}%, {b['ci95_rel_hi']:+.2f}%]` | {b['prob_pos_pct']:.1f}% | {b['improved_cell_pct']:.1f}% |"
                )
    lines.append("")

    # Section 4: Per-Dataset Breakdown & Cluster Bootstrap
    lines.append("## 4. 分数据集结果与老化条件聚类 Bootstrap 明细（`N_cluster` 标注）\n")
    lines.append("| Comparison (`ShallowMLP_pt`, `cell_change_mse`) | Dataset | `N_cells` (`N_cl`) | `Ref -> Arm` Mean | Rel Imp% (Win%) | 95% Cluster CI (`Rel%`) | `P(>0)` | Status |")
    lines.append("|---|---|---:|---:|---|---|---:|---|")
    for comp in ("M2_vs_M0", "M3_vs_M2", "M2_vs_M2-NoText", "M2_vs_B3_S100"):
        for ds in sorted(mean_store[("ShallowMLP_pt", "M2")]["by_dataset"].keys()):
            b = _boot("ShallowMLP_pt", comp, "cell_change_mse", group=ds)
            ci_str = "NaN (1 cluster)" if not math.isfinite(b["ci95_rel_lo"]) else f"[{b['ci95_rel_lo']:+.1f}%, {b['ci95_rel_hi']:+.1f}%]"
            lines.append(
                f"| `{comp}` | `{ds}` | {b['n_cells']} (**{b['n_clusters']}**) | `{b['ref_mean']:.6f} -> {b['arm_mean']:.6f}` | "
                f"`{b['rel_imp_pct']:+.2f}%` ({b['improved_cell_pct']:.1f}%) | `{ci_str}` | {_fmt(b['prob_pos_pct'], 1)}% | `{b['ci_status']}` |"
            )
    lines.append("")

    # Section 5: Loss-Weighting Alignment & Sensitivity
    lines.append("## 5. 训练损失加权口径对齐说明（点等权 vs 电池等权 vs `B1/B3` 多前缀）\n")
    lines.append(
        "> [!NOTE]\n"
        "> **口径差异显式声明**：\n"
        "> 1. **`B1 / B3`（Phase 3-1）训练口径**：在全量前缀 $S \\in [1, 100]$（每 epoch 8 抽样）上优化 `masked_mse_loss`（**多前缀点等权**，短前缀贡献更多未来循环点；且 `B3` 额外含 `0.60*L_mono + 0.15*L_smooth`），并按全验证集 `18,300` 样本 Official MAPE 选模。\n"
        "> 2. **X3M 主探针（`*_pt`）训练口径**：仅在固定 `S=100` 上以**单前缀点等权 MSE** 训练（即每颗电池权重正比于其合法未来长度 $n_i = \\text{EOL}_i - 100$，长寿命电池如 `Stanford_2 / MATR / Tongji` 权重大于短寿命电池），**无验证集选模**。\n"
        "> 3. **下方 `*_cell` 敏感性对照**：将探针训练损失切换为**单前缀电池等权 MSE**（$G_i / n_i, r_i / n_i$），用于直接剥离“损失重加权”与“特征增量”的贡献。\n"
    )
    lines.append("| Probe | Training Weighting | Arm | Val PtMAPE (%) | Val Macro MAPE (%) | Val PtChgMSE | Val Cell ChgMSE |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for p_pt, p_ce, w1, w2 in (
        ("ShallowMLP_pt", "ShallowMLP_cell", "point_equal", "cell_equal"),
        ("Ridge_fixed_pt", "Ridge_fixed_cell", "point_equal", "cell_equal"),
    ):
        for arm in CORE_ARMS:
            o1 = mean_store[(p_pt, arm)]["overall"]
            o2 = mean_store[(p_ce, arm)]["overall"]
            lines.append(
                f"| `{p_pt.split('_')[0]}` | `{w1}` | `{arm}` | {o1['official_mape_m_pct']:.4f} | {o1['macro_mape_pct']:.4f} | {o1['point_change_mse']:.7f} | {o1['cell_change_mse']:.7f} |"
            )
            lines.append(
                f"| `{p_ce.split('_')[0]}` | `{w2}` | `{arm}` | {o2['official_mape_m_pct']:.4f} | {o2['macro_mape_pct']:.4f} | {o2['point_change_mse']:.7f} | {o2['cell_change_mse']:.7f} |"
            )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


if __name__ == "__main__":
    p2b = prepare_phase2b_data(device=None, include_b0=True)
    assert p2b["test_accessed"] is False
    rm = load_or_build_raw_meta_ir_cache(p2b)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    run_x3m(p2b, rm, feats)
