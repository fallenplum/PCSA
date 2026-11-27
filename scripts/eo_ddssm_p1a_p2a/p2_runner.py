"""P2-A1 + P2-A2 strict source-train-only Anchor identifiability audit, replacement & Jacobian diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from scripts.eo_ddssm_v1 import geometry as geom_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from . import common as c
from . import p2_features as pf

LOCK_PATH = c.RESEARCH_DIR / "EXECUTION_LOCK.json"


def _fit_ridge_unpenalized_intercept(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float = c.P2_RIDGE_ALPHA) -> Tuple[np.ndarray, float]:
    """Closed-form deterministic Ridge minimizing mean((y - (Xw + b))^2) + alpha * ||w||^2 (intercept unpenalized)."""
    n, d = X_tr.shape
    x_mean = X_tr.mean(axis=0)
    y_mean = float(y_tr.mean())
    Xc = X_tr - x_mean[None, :]
    yc = y_tr - y_mean
    # (1/n) Xc^T Xc w + alpha I w = (1/n) Xc^T yc
    A = (Xc.T @ Xc) / float(n) + float(alpha) * np.eye(d, dtype=np.float64)
    rhs = (Xc.T @ yc) / float(n)
    w = np.linalg.solve(A, rhs)
    b = y_mean - float(x_mean @ w)
    return w, b


def _predict_ridge(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def _fit_predict_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    *,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, int]:
    """Pre-registered nonlinear sensitivity probe: Linear->32->SiLU->Linear->1, 300 full-batch AdamW updates."""
    t_r3.configure_fp32_precision(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d = X_tr.shape[1]
    l1 = nn.Linear(d, c.P2_MLP_HIDDEN)
    l2 = nn.Linear(c.P2_MLP_HIDDEN, 1)
    with torch.no_grad():
        nn.init.kaiming_uniform_(l1.weight, a=math.sqrt(5.0), generator=gen)
        b1 = 1.0 / math.sqrt(max(d, 1))
        l1.bias.uniform_(-b1, b1, generator=gen)
        nn.init.kaiming_uniform_(l2.weight, a=math.sqrt(5.0), generator=gen)
        l2.bias.fill_(float(np.mean(y_tr)))
    net = nn.Sequential(l1, nn.SiLU(), l2).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=c.P2_MLP_LR, weight_decay=c.P2_MLP_WD)

    xt = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)).to(device)
    xe = torch.from_numpy(np.ascontiguousarray(X_ev, dtype=np.float32)).to(device)

    net.train()
    for _ in range(c.P2_MLP_UPDATES):
        opt.zero_grad(set_to_none=True)
        pred = net(xt).squeeze(-1)
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        out = net(xe).squeeze(-1).detach().cpu().numpy().astype(np.float64)
    return out, c.P2_MLP_UPDATES


def _assemble_slotted_matrix(
    blocks_std: Mapping[str, np.ndarray],
    slot_order: Sequence[str],
    active_blocks: Sequence[str],
) -> Tuple[np.ndarray, int]:
    """Assemble fixed-width slotted matrix with inactive slots strictly zeroed; returns (X, active_cols)."""
    parts = []
    active_cols = 0
    active_set = set(active_blocks)
    for bname in slot_order:
        mat = blocks_std[bname]
        if bname in active_set:
            parts.append(mat)
            active_cols += mat.shape[1]
        else:
            parts.append(np.zeros_like(mat))
    return np.concatenate(parts, axis=1), active_cols


def _bootstrap_paired_gain(
    dom_cell_diffs: Mapping[str, np.ndarray],
    *,
    n_resamples: int = c.P2_BOOTSTRAP_RESAMPLES,
    seed: int = c.P2_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Paired bootstrap over cells within each held domain, then equal-domain mean."""
    rng = np.random.default_rng(seed)
    doms = sorted(dom_cell_diffs.keys())
    if not doms:
        return {"mean": None, "ci_lo": None, "ci_hi": None}
    samples = np.zeros((n_resamples,), dtype=np.float64)
    for r in range(n_resamples):
        d_means = []
        for d in doms:
            arr = dom_cell_diffs[d]
            idx = rng.integers(0, len(arr), size=len(arr))
            d_means.append(float(np.mean(arr[idx])))
        samples[r] = float(np.mean(d_means))
    return {
        "mean": float(np.mean(samples)),
        "ci_lo": float(np.percentile(samples, 2.5)),
        "ci_hi": float(np.percentile(samples, 97.5)),
    }


def _summarize_anchor_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    domains: Sequence[str],
    valid_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-domain, equal-domain, cell-weighted, and leave-one-group-out anchor metrics."""
    dom_arr = np.asarray(domains, dtype=str)
    by_dom: Dict[str, Dict[str, Any]] = {}
    for d in sorted(set(dom_arr.tolist())):
        sel = (dom_arr == d) & valid_mask
        cnt = int(sel.sum())
        if cnt == 0:
            by_dom[d] = {"cells": 0, "MAE": None, "RMSE": None, "signed_bias": None, "p50_abs": None, "p90_abs": None}
            continue
        e = y_pred[sel] - y_true[sel]
        ae = np.abs(e)
        by_dom[d] = {
            "cells": cnt,
            "MAE": float(np.mean(ae)),
            "RMSE": float(math.sqrt(float(np.mean(e * e)))),
            "signed_bias": float(np.mean(e)),
            "p50_abs": float(np.percentile(ae, 50.0)),
            "p90_abs": float(np.percentile(ae, 90.0)),
        }
    valid_doms = [d for d, v in by_dom.items() if v["cells"] > 0]
    eq_mae = float(np.mean([by_dom[d]["MAE"] for d in valid_doms]))
    eq_rmse = float(np.mean([by_dom[d]["RMSE"] for d in valid_doms]))
    eq_bias = float(np.mean([by_dom[d]["signed_bias"] for d in valid_doms]))

    all_e = y_pred[valid_mask] - y_true[valid_mask]
    cell_mae = float(np.mean(np.abs(all_e)))
    cell_rmse = float(math.sqrt(float(np.mean(all_e * all_e))))

    # Leave-one-group-out aggregation sensitivity (check tiny domains like UL_PUR)
    logo = {
        d_drop: float(np.mean([by_dom[d]["MAE"] for d in valid_doms if d != d_drop]))
        for d_drop in valid_doms
    }
    return {
        "valid_cells": int(valid_mask.sum()),
        "valid_domains": len(valid_doms),
        "equal_domain_MAE": eq_mae,
        "equal_domain_RMSE": eq_rmse,
        "equal_domain_bias": eq_bias,
        "cell_weighted_MAE": cell_mae,
        "cell_weighted_RMSE": cell_rmse,
        "logo_min_MAE": min(logo.values()),
        "logo_max_MAE": max(logo.values()),
        "logo_without_UL_PUR_MAE": logo.get("UL_PUR"),
        "by_domain": by_dom,
    }


@torch.no_grad()
def _cache_frozen_r4_m10(
    fold: str,
    seed: int,
    cal: Mapping[str, Any],
    train_clean_cache: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    r4_cache_root: Path | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], m_r3.EODDSSMModel]:
    """Load frozen R4 M10 checkpoint, verify SHA before/after, cache H[128], anchor, queries on clean source-train."""
    fit_dir, _ = c.resolve_r4_m10_dir(fold, seed, r4_cache_root=r4_cache_root)
    sel_pt = fit_dir / "selected.pt"
    ckpt_sha_before = sha(sel_pt)
    saved = torch.load(sel_pt, map_location=device, weights_only=False)
    model = m_r3.EODDSSMModel("M10", cal, seed=seed).to(device=device, dtype=torch.float32)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    state_before = c.model_state_sha256(model)

    n = int(train_clean_cache["q"].shape[0])
    h_list, a_list, q_list = [], [], []
    t0 = time.perf_counter()
    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(train_clean_cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, zero_feedback_channels=False)
        h_list.append(out["summary"].detach().cpu().numpy().astype(np.float64))
        a_list.append(out["anchor"].detach().cpu().numpy().astype(np.float64))
        q_list.append(out["queries"].detach().cpu().numpy().astype(np.float64))
    dt = time.perf_counter() - t0

    state_after = c.model_state_sha256(model)
    ckpt_sha_after = sha(sel_pt)
    if state_before != state_after or ckpt_sha_before != ckpt_sha_after:
        raise RuntimeError(f"Frozen backbone mutated for {fold}/{seed}")

    receipt = {
        "fold": fold,
        "r4_seed": int(seed),
        "ckpt_sha_before": ckpt_sha_before,
        "ckpt_sha_after": ckpt_sha_after,
        "state_sha_before": state_before,
        "state_sha_after": state_after,
        "weights_mutated": False,
        "backbone_updates": 0,
        "source_train_cells": n,
        "cache_seconds": round(dt, 4),
    }
    return {
        "H": np.concatenate(h_list, axis=0),
        "anchor_enc": np.concatenate(a_list, axis=0),
        "queries_enc": np.concatenate(q_list, axis=0),
    }, receipt, model


def _compute_anchor_jacobian_source(
    model: m_r3.EODDSSMModel,
    H_np: np.ndarray,
    a_enc_np: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Section 5: Source-only J_a(t) = d[f(h, a, t) - f(h, a, 0)] / da via autograd + FD cross-check (0 updates)."""
    t_r3.configure_fp32_precision(device)
    head = model.head
    head.eval()
    h_t = torch.from_numpy(np.ascontiguousarray(H_np, dtype=np.float32)).to(device)
    a_base = torch.from_numpy(np.ascontiguousarray(a_enc_np, dtype=np.float32)).to(device)
    t_q = (head.query_records.to(dtype=torch.float32) - 100.0) / 1000.0  # [128]
    q_recs = head.query_records.detach().cpu().numpy().astype(np.int64)

    # Check t=0 theoretical zero explicitly
    with torch.no_grad():
        t0_val = torch.zeros((1,), device=device, dtype=torch.float32)
        d_at_0 = head.evaluate_at_t(h_t, a_base, t0_val) - a_base.unsqueeze(-1)
        max_abs_delta_t0 = float(d_at_0.abs().max().item())

    # Autograd Jacobian d(delta_q)/da for every query q=0..127 (native == encoded since both scale by 0.2!)
    # Because delta_native = 0.2 * delta_enc and a_native = 0.8 + 0.2 * a_enc, d(delta_native)/d(a_native) == d(delta_enc)/d(a_enc)!
    n_cells = h_t.shape[0]
    n_q = t_q.shape[0]
    jac = np.zeros((n_cells, n_q), dtype=np.float64)
    eps_fd = 1e-3
    fd_jac = np.zeros((n_cells, n_q), dtype=np.float64)
    resp_plus = np.zeros((n_cells, n_q), dtype=np.float64)
    resp_minus = np.zeros((n_cells, n_q), dtype=np.float64)

    for qi in range(n_q):
        a_var = a_base.detach().clone().requires_grad_(True)
        tq_i = t_q[qi : qi + 1]
        delta_i = (head.evaluate_at_t(h_t, a_var, tq_i) - a_var.unsqueeze(-1)).squeeze(-1)  # [N]
        g = torch.autograd.grad(delta_i.sum(), a_var, retain_graph=False)[0]
        jac[:, qi] = g.detach().cpu().numpy().astype(np.float64)

    with torch.no_grad():
        d0 = head.evaluate_at_t(h_t, a_base, t_q) - a_base.unsqueeze(-1)
        dp = head.evaluate_at_t(h_t, a_base + eps_fd, t_q) - (a_base + eps_fd).unsqueeze(-1)
        dm = head.evaluate_at_t(h_t, a_base - eps_fd, t_q) - (a_base - eps_fd).unsqueeze(-1)
        fd_jac = ((dp - dm) / (2.0 * eps_fd)).detach().cpu().numpy().astype(np.float64)
        # Response in native SOH units to +/- 0.05 native SOH anchor perturbation (= +/- 0.25 encoded)
        da_enc = 0.25
        d_p05 = head.evaluate_at_t(h_t, a_base + da_enc, t_q) - (a_base + da_enc).unsqueeze(-1)
        d_m05 = head.evaluate_at_t(h_t, a_base - da_enc, t_q) - (a_base - da_enc).unsqueeze(-1)
        resp_plus = (0.2 * (d_p05 - d0)).detach().cpu().numpy().astype(np.float64)
        resp_minus = (0.2 * (d_m05 - d0)).detach().cpu().numpy().astype(np.float64)

    win_defs = [
        ("full", (101, 5000)),
        ("near", (101, 200)),
        ("mid", (201, 500)),
        ("far800", (501, 800)),
        ("far1000", (501, 1000)),
        ("tail", (1001, 5000)),
    ]
    rows: List[Dict[str, Any]] = []
    for wname, (lo, hi) in win_defs:
        qsel = (q_recs >= lo) & (q_recs <= hi)
        aj = np.abs(jac[:, qsel])
        fd_diff = np.abs(jac[:, qsel] - fd_jac[:, qsel])
        rows.append(
            {
                "window": wname,
                "queries_in_window": int(qsel.sum()),
                "t0_max_abs_delta": max_abs_delta_t0,
                "abs_J_mean": float(np.mean(aj)),
                "abs_J_median": float(np.median(aj)),
                "abs_J_p90": float(np.percentile(aj, 90.0)),
                "abs_J_max": float(np.max(aj)),
                "J_signed_mean": float(np.mean(jac[:, qsel])),
                "autograd_vs_fd_max_abs_diff": float(np.max(fd_diff)),
                "delta_resp_plus0p05SOH_mean_abs": float(np.mean(np.abs(resp_plus[:, qsel]))),
                "delta_resp_minus0p05SOH_mean_abs": float(np.mean(np.abs(resp_minus[:, qsel]))),
            }
        )
    return rows


def _evaluate_source_anchor_replacement(
    train_pack: Mapping[str, np.ndarray],
    H_np: np.ndarray,
    a_old_enc: np.ndarray,
    q_old_enc: np.ndarray,
    a_new_native: np.ndarray,
    model: m_r3.EODDSSMModel,
    scorer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Section 5: Evaluate BOTH fixed-change replacement (a_new + d_old) AND coupled head re-eval separately."""
    # Convert a_new_native -> encoded via exact inverse (a_new - 0.8) / 0.2
    a_new_enc = ((a_new_native - 0.8) / 0.2).astype(np.float64)
    # 1. Fixed old change: d_old_enc = q_old_enc - a_old_enc; q_fixed_enc = a_new_enc + d_old_enc
    q_fixed_enc = q_old_enc + (a_new_enc - a_old_enc)[:, None]

    # 2. Coupled query head sensitivity: evaluate_at_t(H, a_new_enc, t_q)
    with torch.no_grad():
        h_t = torch.from_numpy(np.ascontiguousarray(H_np, dtype=np.float32)).to(device)
        an_t = torch.from_numpy(np.ascontiguousarray(a_new_enc, dtype=np.float32)).to(device)
        t_q = (model.head.query_records.to(dtype=torch.float32) - 100.0) / 1000.0
        q_coupled_enc = model.head.evaluate_at_t(h_t, an_t, t_q).detach().cpu().numpy().astype(np.float64)

    def _score_pair(q_enc: np.ndarray, a_enc: np.ndarray) -> Dict[str, Any]:
        dense_enc = scorer.dense_from_queries(q_enc)
        agg, _ = scorer.score(dense_enc, train_pack["target_encoded"], train_pack["score_mask"], train_pack["domains"], train_pack["ids"])
        # Anchor/change/cross decomposition on valid anchor cells
        np_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
        np_y = (np.float32(0.8) + np.float32(0.2) * train_pack["target_encoded"].astype(np.float32)).astype(np.float64)
        ah = (np.float32(0.8) + np.float32(0.2) * a_enc.astype(np.float32)).astype(np.float64)
        at = (np.float32(0.8) + np.float32(0.2) * train_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
        m = train_pack["score_mask"] & (np.arange(5000)[None, :] >= 100) & (np_y > 0.01)
        av = (train_pack["anchor_capacity_state"] == 1) & np.isfinite(at) & (at > 0.01)
        doms = train_pack["domains"].astype(str)
        by_d: Dict[str, List[Dict[str, float]]] = {}
        for i in range(len(np_y)):
            if not (av[i] and m[i].any()):
                continue
            y, yh = np_y[i, m[i]], np_p[i, m[i]]
            e = yh - y
            ea = float(ah[i] - at[i])
            ed = (yh - ah[i]) - (y - at[i])
            by_d.setdefault(str(doms[i]), []).append(
                {
                    "traj_MAE": float(np.mean(np.abs(e))),
                    "traj_MAPE": float(100.0 * np.mean(np.abs(e) / y)),
                    "anchor_MAE": abs(ea),
                    "change_MAE": float(np.mean(np.abs(ed))),
                    "cross_term": float(2.0 * ea * np.mean(ed)),
                    "traj_MSE": float(np.mean(e * e)),
                    "anchor_MSE": ea * ea,
                    "change_MSE": float(np.mean(ed * ed)),
                }
            )
        eq_metrics = {}
        for k in ("traj_MAE", "traj_MAPE", "anchor_MAE", "change_MAE", "cross_term"):
            eq_metrics[k] = float(np.mean([np.mean([r[k] for r in rows]) for rows in by_d.values()]))
        eq_metrics["full_certified_MAPE"] = float(agg["full"]["MAPE"])
        eq_metrics["full_certified_MAE"] = float(agg["full"]["MAE"])
        return eq_metrics

    orig_m = _score_pair(q_old_enc, a_old_enc)
    fixed_m = _score_pair(q_fixed_enc, a_new_enc)
    coupled_m = _score_pair(q_coupled_enc, a_new_enc)
    # Verify fixed-change preserves change_MAE identically (within FP32 boundary tolerance ~1e-6)
    change_invariance_diff = abs(fixed_m["change_MAE"] - orig_m["change_MAE"])
    return {
        "orig": orig_m,
        "fixed_change": fixed_m,
        "coupled_head": coupled_m,
        "fixed_vs_orig_change_MAE_diff": change_invariance_diff,
    }


def _evaluate_asymmetric_decision(
    b_gains_by_fold: Mapping[str, Mapping[str, Any]],
    a_gains_by_fold: Mapping[str, Mapping[str, Any]],
    factor_key: str,
    threshold: float = c.P2_PRACTICAL_MAE_THRESHOLD,
) -> Dict[str, Any]:
    """Apply Section 4.6 asymmetric decision table (B primary, A auxiliary, never let A veto B)."""
    def _classify_layer(layer_by_fold: Mapping[str, Mapping[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        fold_means = {f: float(layer_by_fold[f][factor_key]["equal_domain_gain"]) for f in c.FOLDS}
        fold_pos_doms = {f: int(layer_by_fold[f][factor_key]["positive_domains"]) for f in c.FOLDS}
        fold_tot_doms = {f: int(layer_by_fold[f][factor_key]["total_domains"]) for f in c.FOLDS}
        avg_gain = 0.5 * (fold_means["ISU_ILCC"] + fold_means["MATR"])
        both_pos = (fold_means["ISU_ILCC"] > 0.0) and (fold_means["MATR"] > 0.0)
        both_maj = all(fold_pos_doms[f] > fold_tot_doms[f] / 2.0 for f in c.FOLDS)
        strong_pos = both_pos and both_maj and (avg_gain >= threshold)
        status = "POSITIVE_AND_STABLE" if strong_pos else ("INCONCLUSIVE_OR_DOMAIN_DEPENDENT" if avg_gain > 0.0 else "NOT_IMPROVED")
        return status, {
            "avg_equal_fold_gain_MAE": avg_gain,
            "by_fold_gain_MAE": fold_means,
            "positive_domains": fold_pos_doms,
            "total_domains": fold_tot_doms,
            "meets_threshold_0p002": avg_gain >= threshold,
            "both_folds_positive": both_pos,
            "both_folds_majority_domains_positive": both_maj,
        }

    b_status, b_info = _classify_layer(b_gains_by_fold)
    a_status, a_info = _classify_layer(a_gains_by_fold)

    if b_status == "POSITIVE_AND_STABLE" and a_status == "POSITIVE_AND_STABLE":
        decision = "HIGH_PRIORITY_P2B_CANDIDATE_REQUIRES_FAIR_VERIFICATION"
    elif b_status == "POSITIVE_AND_STABLE" and a_status != "POSITIVE_AND_STABLE":
        decision = "RETAIN_DIRECTION_EXPOSED_BACKBONE_MAY_MASK_GAIN"
    elif b_status != "POSITIVE_AND_STABLE" and a_status == "POSITIVE_AND_STABLE":
        decision = "CONDITIONAL_ON_EXPOSED_BACKBONE_ONLY_DO_NOT_PROMOTE_DIRECTLY"
    else:
        decision = "NOT_SUPPORTED_BY_CURRENT_FEATURES_AND_PROBES_DO_NOT_STACK_BLINDLY"

    return {
        "factor": factor_key,
        "threshold_MAE": threshold,
        "A_layer_status": a_status,
        "A_layer_summary": a_info,
        "B_layer_status": b_status,
        "B_layer_summary": b_info,
        "decision": decision,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--r4-cache-root", type=Path, default=None)
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    parser.add_argument("--hist-data-root", type=Path, default=None)
    args = parser.parse_args()

    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}; run p1_preflight first.")
    lock = read(LOCK_PATH)
    lock_sha = sha(LOCK_PATH)
    r4_lock = read(c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = t_r3.load_certified_scorer()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)
    c.P2_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # STRICT SOURCE-TRAIN ONLY! Never load 'test' or 'val'.
    t_start = time.perf_counter()
    split_manifest: Dict[str, Any] = {"spec_version": c.SPEC_VERSION, "source_only": True, "outer_role": "train", "target_reads": 0, "folds": {}}
    coverage_rows: List[Dict[str, Any]] = []
    backbone_receipts: Dict[str, Any] = {}
    a1_rows: List[Dict[str, Any]] = []
    a2_rows: List[Dict[str, Any]] = []
    fact_rows: List[Dict[str, Any]] = []
    repl_rows: List[Dict[str, Any]] = []
    jac_rows: List[Dict[str, Any]] = []
    invariance_audits: Dict[str, Any] = {}
    feature_spec_saved = None
    total_probe_mlp_updates = 0

    b_gains_for_dec: Dict[str, Dict[str, Any]] = {}
    a_gains_for_dec: Dict[str, Dict[str, Any]] = {}

    # Arm definitions
    B_ARMS = [
        ("B-Const", "const", ()),
        ("B-Mask", "slotted", ("M",)),
        ("B00", "slotted", ("R", "M")),
        ("B10", "slotted", ("R", "M", "V")),
        ("B01", "slotted", ("R", "M", "S")),
        ("B11", "slotted", ("R", "M", "V", "S")),
        ("B01_raw_scale_sens", "raw_sens", ("R", "M", "S_raw_sens")),
    ]
    A_ARMS = [
        ("A0", "orig_m10", ()),
        ("A1", "slotted", ("H", "M")),
        ("A1_H_only", "slotted", ("H",)),
        ("A2", "slotted", ("H", "R", "M")),
        ("A3-V", "slotted", ("H", "R", "M", "V")),
        ("A3-S", "slotted", ("H", "R", "M", "S")),
        ("A3-VS", "slotted", ("H", "R", "M", "V", "S")),
        ("A4", "reuse_B10", ("R", "M", "V")),
    ]

    for fold in c.FOLDS:
        cal = obs_r2.load_fold_calibration(fold)
        train_pack = c.load_authenticated_source_role(
            fold, "train", r4_lock, source_archive_root=args.source_archive_root, include_physical=True
        )
        train_clean_cache = r1_mod.load_cache(
            c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=args.static_cache_root)
        )

        # Use authenticated physical VIQ (V, A, Ah) verified against frozen fold source-train scaler
        pm = train_pack["point_mask"].astype(bool)
        if "physical" in train_pack:
            phys_viq = np.asarray(train_pack["physical"], dtype=np.float32)
        else:
            if args.hist_data_root is not None:
                scaler_path = Path(args.hist_data_root) / fold / "scaler.json"
            else:
                env_root = os.environ.get("BATTERY_HIST_DATA_ROOT")
                if not env_root:
                    raise ValueError("Provide --hist-data-root (or set BATTERY_HIST_DATA_ROOT) when using --source-archive-root.")
                scaler_path = Path(env_root) / fold / "scaler.json"
            scaler_doc = read(scaler_path)
            if sha(scaler_path) != r4_lock["source_role_identities"][f"{fold}__train"]["scaler_sha256"]:
                raise ValueError(f"Scaler SHA mismatch for {fold}")
            sc_mean = np.asarray(scaler_doc["mean"], dtype=np.float64)
            sc_scale = np.asarray(scaler_doc["scale"], dtype=np.float64)
            raw = train_pack["raw"].astype(np.float64)
            phys_viq = np.where(pm[..., None], raw * sc_scale.reshape(1, 1, 1, 1, 3) + sc_mean.reshape(1, 1, 1, 1, 3), 0.0).astype(np.float32)

        # Native SOH anchor label and valid anchor mask
        a_true_native = (np.float32(0.8) + np.float32(0.2) * train_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
        anchor_valid = (train_pack["anchor_capacity_state"] == 1) & np.isfinite(a_true_native) & (a_true_native > 0.01)
        ids = [str(x) for x in train_pack["ids"].tolist()]
        domains = [str(x) for x in train_pack["domains"].tolist()]
        inner_doms = sorted(set(domains))

        # Check Qref fallback count across entire fold train (if 0, every cell's Qref/R/V/S/M depends strictly on its own early-20!)
        qref_pass1 = geom_mod.compute_qref_first20(phys_viq, pm, fallback_qref=None, cutoff=100)
        n_qref_fb = int(qref_pass1["Qref_fallback"].sum())
        default_fb = float(np.median(qref_pass1["Qref"][~qref_pass1["Qref_fallback"]].astype(np.float64)))

        # Extract features once for non-fallback cells (for any fallback cell, recompute per inner fold with inner-train median!)
        t_f0 = time.perf_counter()
        feats_full = pf.extract_p2_features(phys_viq, pm, qref_fallback_value=default_fb, cutoff=100)
        feat_sec = time.perf_counter() - t_f0
        feature_spec_saved = feats_full["spec"]

        # Feature invariance QA on this fold's source-train sample
        invariance_audits[fold] = pf.run_feature_invariance_qa(phys_viq, pm, default_fb)
        if invariance_audits[fold]["status"] != "PASS":
            raise RuntimeError(f"BLOCKED: P2 feature invariance QA failed on {fold}: {invariance_audits[fold]}")

        # Record feature coverage by block & inner domain
        for bname in ("R", "V", "S", "M", "S_raw_sens"):
            mat = feats_full[bname]
            for d in inner_doms + ["ALL"]:
                sel = np.ones((len(domains),), dtype=bool) if d == "ALL" else (np.asarray(domains) == d)
                sub = mat[sel]
                fin_rate = float(np.isfinite(sub).mean())
                coverage_rows.append(
                    {
                        "outer_fold": fold,
                        "inner_domain": d,
                        "block": bname,
                        "cells": int(sel.sum()),
                        "valid_anchor_cells": int((sel & anchor_valid).sum()),
                        "qref_fallback_cells": int((sel & feats_full["Qref_fallback"]).sum()),
                        "finite_cell_col_rate": fin_rate,
                        "dim": int(mat.shape[1]),
                    }
                )

        # Record strict inner-LODO split manifest (0 leakage check)
        fold_splits = {}
        for held_d in inner_doms:
            tr_mask = (np.asarray(domains) != held_d) & anchor_valid
            ho_mask = (np.asarray(domains) == held_d) & anchor_valid
            tr_ids = [ids[i] for i in np.flatnonzero(tr_mask)]
            ho_ids = [ids[i] for i in np.flatnonzero(ho_mask)]
            if set(tr_ids) & set(ho_ids):
                raise RuntimeError("Inner split leakage detected!")
            fold_splits[held_d] = {
                "inner_train_valid_anchor_cells": len(tr_ids),
                "inner_held_total_cells": int((np.asarray(domains) == held_d).sum()),
                "inner_held_valid_anchor_cells": len(ho_ids),
                "inner_train_id_sha256": c.sha256_strings(tr_ids),
                "inner_held_id_sha256": c.sha256_strings(ho_ids),
            }
        split_manifest["folds"][fold] = {
            "outer_train_cells": len(ids),
            "valid_anchor_cells": int(anchor_valid.sum()),
            "qref_fallback_cells": n_qref_fb,
            "feature_extraction_seconds": round(feat_sec, 3),
            "inner_domains": inner_doms,
            "splits": fold_splits,
        }

        # =====================================================================
        # P2-A2 (B matrix — ZERO backbone exposure, PRIMARY)
        # =====================================================================
        b_preds_ridge: Dict[str, np.ndarray] = {name: np.full((len(ids),), np.nan, dtype=np.float64) for name, _, _ in B_ARMS}
        b_preds_mlp: Dict[Tuple[str, int], np.ndarray] = {
            (name, ms): np.full((len(ids),), np.nan, dtype=np.float64)
            for name, kind, _ in B_ARMS
            if kind != "const"
            for ms in c.MLP_SEEDS
        }
        b_active_cols: Dict[str, int] = {}

        for held_d in inner_doms:
            is_held = np.asarray(domains) == held_d
            is_tr_all = ~is_held
            tr_fit = is_tr_all & anchor_valid
            ho_eval = is_held & anchor_valid
            if not ho_eval.any():
                continue

            # If any cell had Qref_fallback, compute fallback strictly from inner-train only
            if n_qref_fb > 0:
                tr_qref_valid = qref_pass1["Qref"][is_tr_all & (~qref_pass1["Qref_fallback"])].astype(np.float64)
                inner_fb = float(np.median(tr_qref_valid))
                feats_split = pf.extract_p2_features(phys_viq, pm, qref_fallback_value=inner_fb, cutoff=100)
            else:
                feats_split = feats_full

            # Fit standardizers strictly on inner-train (all valid-anchor inner-train cells)
            blocks_std: Dict[str, np.ndarray] = {}
            for blk in ("R", "V", "S", "M", "S_raw_sens"):
                mu, sd = pf.fit_inner_standardizer(feats_split[blk][tr_fit])
                blocks_std[blk] = pf.apply_inner_standardizer(feats_split[blk], mu, sd)

            y_tr = a_true_native[tr_fit]
            med_y = float(np.median(y_tr))
            b_preds_ridge["B-Const"][is_held] = med_y
            b_active_cols["B-Const"] = 0

            for name, kind, act in B_ARMS:
                if kind == "const":
                    continue
                slot_order = ("R", "M", "V", "S") if kind == "slotted" else ("R", "M", "S_raw_sens")
                X_all, n_act = _assemble_slotted_matrix(blocks_std, slot_order, act)
                b_active_cols[name] = n_act
                w, b_int = _fit_ridge_unpenalized_intercept(X_all[tr_fit], y_tr, alpha=c.P2_RIDGE_ALPHA)
                b_preds_ridge[name][is_held] = _predict_ridge(X_all[is_held], w, b_int)

                for ms in c.MLP_SEEDS:
                    p_mlp, n_up = _fit_predict_mlp(X_all[tr_fit], y_tr, X_all[is_held], seed=ms, device=device)
                    b_preds_mlp[(name, ms)][is_held] = p_mlp
                    total_probe_mlp_updates += n_up

        # Save private P2-A2 per-cell predictions
        c.atomic_npz_save(
            c.P2_CACHE_DIR / f"P2_A2_{fold}_predictions.npz",
            ids=np.asarray(ids),
            domains=np.asarray(domains),
            anchor_true_native=a_true_native,
            anchor_valid=anchor_valid,
            **{f"ridge__{k}": v for k, v in b_preds_ridge.items()},
            **{f"mlp_{ms}__{k}": v for (k, ms), v in b_preds_mlp.items()},
        )

        # Summarize B matrix (Ridge + MLP)
        for name, kind, _ in B_ARMS:
            s_r = _summarize_anchor_predictions(a_true_native, b_preds_ridge[name], domains, anchor_valid)
            a2_rows.append(
                {
                    "outer_fold": fold,
                    "arm": name,
                    "probe": "ridge",
                    "probe_seed": "deterministic",
                    "active_cols": b_active_cols[name],
                    "valid_cells": s_r["valid_cells"],
                    "valid_domains": s_r["valid_domains"],
                    "equal_domain_MAE": s_r["equal_domain_MAE"],
                    "equal_domain_RMSE": s_r["equal_domain_RMSE"],
                    "equal_domain_bias": s_r["equal_domain_bias"],
                    "cell_weighted_MAE": s_r["cell_weighted_MAE"],
                    "logo_min_MAE": s_r["logo_min_MAE"],
                    "logo_max_MAE": s_r["logo_max_MAE"],
                    "logo_without_UL_PUR_MAE": s_r["logo_without_UL_PUR_MAE"],
                }
            )
            if kind != "const":
                mlp_s_list = []
                for ms in c.MLP_SEEDS:
                    s_m = _summarize_anchor_predictions(a_true_native, b_preds_mlp[(name, ms)], domains, anchor_valid)
                    mlp_s_list.append(s_m)
                    a2_rows.append(
                        {
                            "outer_fold": fold,
                            "arm": name,
                            "probe": "mlp",
                            "probe_seed": str(ms),
                            "active_cols": b_active_cols[name],
                            "valid_cells": s_m["valid_cells"],
                            "valid_domains": s_m["valid_domains"],
                            "equal_domain_MAE": s_m["equal_domain_MAE"],
                            "equal_domain_RMSE": s_m["equal_domain_RMSE"],
                            "equal_domain_bias": s_m["equal_domain_bias"],
                            "cell_weighted_MAE": s_m["cell_weighted_MAE"],
                            "logo_min_MAE": s_m["logo_min_MAE"],
                            "logo_max_MAE": s_m["logo_max_MAE"],
                            "logo_without_UL_PUR_MAE": s_m["logo_without_UL_PUR_MAE"],
                        }
                    )
                # 2-seed risk mean for MLP (risk-first!)
                a2_rows.append(
                    {
                        "outer_fold": fold,
                        "arm": name,
                        "probe": "mlp",
                        "probe_seed": "seed_risk_mean",
                        "active_cols": b_active_cols[name],
                        "valid_cells": mlp_s_list[0]["valid_cells"],
                        "valid_domains": mlp_s_list[0]["valid_domains"],
                        "equal_domain_MAE": 0.5 * (mlp_s_list[0]["equal_domain_MAE"] + mlp_s_list[1]["equal_domain_MAE"]),
                        "equal_domain_RMSE": 0.5 * (mlp_s_list[0]["equal_domain_RMSE"] + mlp_s_list[1]["equal_domain_RMSE"]),
                        "equal_domain_bias": 0.5 * (mlp_s_list[0]["equal_domain_bias"] + mlp_s_list[1]["equal_domain_bias"]),
                        "cell_weighted_MAE": 0.5 * (mlp_s_list[0]["cell_weighted_MAE"] + mlp_s_list[1]["cell_weighted_MAE"]),
                        "logo_min_MAE": 0.5 * (mlp_s_list[0]["logo_min_MAE"] + mlp_s_list[1]["logo_min_MAE"]),
                        "logo_max_MAE": 0.5 * (mlp_s_list[0]["logo_max_MAE"] + mlp_s_list[1]["logo_max_MAE"]),
                        "logo_without_UL_PUR_MAE": 0.5 * (mlp_s_list[0]["logo_without_UL_PUR_MAE"] + mlp_s_list[1]["logo_without_UL_PUR_MAE"]),
                    }
                )

        # Compute B-matrix factorial gains (positive = improvement) + paired bootstrap
        b_gains_for_dec[fold] = _record_p2_factorial(
            "B_feature_only", fold, "none", "ridge", a_true_native, domains, anchor_valid,
            b_preds_ridge["B00"], b_preds_ridge["B10"], b_preds_ridge["B01"], b_preds_ridge["B11"], fact_rows
        )
        # Also record MLP seed-mean factorial for B
        for ms in c.MLP_SEEDS:
            _record_p2_factorial(
                "B_feature_only", fold, "none", f"mlp_{ms}", a_true_native, domains, anchor_valid,
                b_preds_mlp[("B00", ms)], b_preds_mlp[("B10", ms)], b_preds_mlp[("B01", ms)], b_preds_mlp[("B11", ms)], fact_rows
            )

        # =====================================================================
        # P2-A1 (A matrix — frozen R4 M10 exposed backbone, AUXILIARY)
        # =====================================================================
        a_seed_gains_list: List[Dict[str, Any]] = []
        for r4_seed in c.SEEDS:
            cached, bb_rec, frozen_model = _cache_frozen_r4_m10(
                fold, r4_seed, cal, train_clean_cache, device, r4_cache_root=args.r4_cache_root
            )
            backbone_receipts[f"{fold}__M10__{r4_seed}"] = bb_rec
            H_mat = cached["H"]
            a_old_enc = cached["anchor_enc"]
            q_old_enc = cached["queries_enc"]
            a_old_native = (np.float32(0.8) + np.float32(0.2) * a_old_enc.astype(np.float32)).astype(np.float64)

            a_preds_ridge: Dict[str, np.ndarray] = {name: np.full((len(ids),), np.nan, dtype=np.float64) for name, _, _ in A_ARMS}
            a_preds_ridge["A0"] = a_old_native.copy()
            a_preds_ridge["A4"] = b_preds_ridge["B10"].copy()  # Exact shared B10 fit & predictions!
            a_preds_mlp: Dict[Tuple[str, int], np.ndarray] = {
                (name, ms): np.full((len(ids),), np.nan, dtype=np.float64)
                for name, kind, _ in A_ARMS
                if kind == "slotted"
                for ms in c.MLP_SEEDS
            }
            a_active_cols: Dict[str, int] = {"A0": 0, "A4": b_active_cols["B10"]}

            for held_d in inner_doms:
                is_held = np.asarray(domains) == held_d
                tr_fit = (~is_held) & anchor_valid
                ho_eval = is_held & anchor_valid
                if not ho_eval.any():
                    continue
                if n_qref_fb > 0:
                    tr_qref_valid = qref_pass1["Qref"][(~is_held) & (~qref_pass1["Qref_fallback"])].astype(np.float64)
                    feats_split = pf.extract_p2_features(phys_viq, pm, qref_fallback_value=float(np.median(tr_qref_valid)), cutoff=100)
                else:
                    feats_split = feats_full

                blocks_std = {}
                for blk, arr_b in (("H", H_mat), ("R", feats_split["R"]), ("V", feats_split["V"]), ("S", feats_split["S"]), ("M", feats_split["M"])):
                    mu, sd = pf.fit_inner_standardizer(arr_b[tr_fit])
                    blocks_std[blk] = pf.apply_inner_standardizer(arr_b, mu, sd)
                y_tr = a_true_native[tr_fit]

                for name, kind, act in A_ARMS:
                    if kind != "slotted":
                        continue
                    X_all, n_act = _assemble_slotted_matrix(blocks_std, ("H", "R", "M", "V", "S"), act)
                    a_active_cols[name] = n_act
                    w, b_int = _fit_ridge_unpenalized_intercept(X_all[tr_fit], y_tr, alpha=c.P2_RIDGE_ALPHA)
                    a_preds_ridge[name][is_held] = _predict_ridge(X_all[is_held], w, b_int)
                    for ms in c.MLP_SEEDS:
                        p_mlp, n_up = _fit_predict_mlp(X_all[tr_fit], y_tr, X_all[is_held], seed=ms, device=device)
                        a_preds_mlp[(name, ms)][is_held] = p_mlp
                        total_probe_mlp_updates += n_up

            # Save private P2-A1 predictions
            c.atomic_npz_save(
                c.P2_CACHE_DIR / f"P2_A1_{fold}_seed{r4_seed}_predictions.npz",
                ids=np.asarray(ids),
                domains=np.asarray(domains),
                anchor_true_native=a_true_native,
                anchor_valid=anchor_valid,
                **{f"ridge__{k}": v for k, v in a_preds_ridge.items()},
            )

            for name, kind, _ in A_ARMS:
                s_r = _summarize_anchor_predictions(a_true_native, a_preds_ridge[name], domains, anchor_valid)
                a1_rows.append(
                    {
                        "outer_fold": fold,
                        "r4_seed": int(r4_seed),
                        "arm": name,
                        "probe": "ridge",
                        "probe_seed": "deterministic",
                        "active_cols": a_active_cols[name],
                        "valid_cells": s_r["valid_cells"],
                        "valid_domains": s_r["valid_domains"],
                        "equal_domain_MAE": s_r["equal_domain_MAE"],
                        "equal_domain_RMSE": s_r["equal_domain_RMSE"],
                        "equal_domain_bias": s_r["equal_domain_bias"],
                        "cell_weighted_MAE": s_r["cell_weighted_MAE"],
                        "logo_min_MAE": s_r["logo_min_MAE"],
                        "logo_max_MAE": s_r["logo_max_MAE"],
                        "logo_without_UL_PUR_MAE": s_r["logo_without_UL_PUR_MAE"],
                    }
                )
                if kind == "slotted":
                    ms_list = []
                    for ms in c.MLP_SEEDS:
                        s_m = _summarize_anchor_predictions(a_true_native, a_preds_mlp[(name, ms)], domains, anchor_valid)
                        ms_list.append(s_m)
                        a1_rows.append(
                            {
                                "outer_fold": fold,
                                "r4_seed": int(r4_seed),
                                "arm": name,
                                "probe": "mlp",
                                "probe_seed": str(ms),
                                "active_cols": a_active_cols[name],
                                "valid_cells": s_m["valid_cells"],
                                "valid_domains": s_m["valid_domains"],
                                "equal_domain_MAE": s_m["equal_domain_MAE"],
                                "equal_domain_RMSE": s_m["equal_domain_RMSE"],
                                "equal_domain_bias": s_m["equal_domain_bias"],
                                "cell_weighted_MAE": s_m["cell_weighted_MAE"],
                                "logo_min_MAE": s_m["logo_min_MAE"],
                                "logo_max_MAE": s_m["logo_max_MAE"],
                                "logo_without_UL_PUR_MAE": s_m["logo_without_UL_PUR_MAE"],
                            }
                        )

            sg = _record_p2_factorial(
                "A_exposed_backbone", fold, str(r4_seed), "ridge", a_true_native, domains, anchor_valid,
                a_preds_ridge["A2"], a_preds_ridge["A3-V"], a_preds_ridge["A3-S"], a_preds_ridge["A3-VS"], fact_rows
            )
            a_seed_gains_list.append(sg)

            # Section 5: Source Anchor Replacement (fixed-change AND coupled head) for B10, A3-V, A3-VS, and offline true anchor
            for src_label, a_new_vec in (
                ("B10_feature_only_Volt", b_preds_ridge["B10"]),
                ("B11_feature_only_FullAbs", b_preds_ridge["B11"]),
                ("A3-V_backbone_Volt", a_preds_ridge["A3-V"]),
                ("A3-VS_backbone_FullAbs", a_preds_ridge["A3-VS"]),
                ("ORACLE_TRUE_ANCHOR_OFFLINE_ONLY", a_true_native),
            ):
                rep = _evaluate_source_anchor_replacement(train_pack, H_mat, a_old_enc, q_old_enc, a_new_vec, frozen_model, scorer, device)
                for mode in ("orig", "fixed_change", "coupled_head"):
                    rm = rep[mode]
                    repl_rows.append(
                        {
                            "outer_fold": fold,
                            "r4_seed": int(r4_seed),
                            "anchor_source": src_label,
                            "replacement_mode": mode,
                            "full_certified_MAPE": rm["full_certified_MAPE"],
                            "full_certified_MAE": rm["full_certified_MAE"],
                            "paired_traj_MAPE": rm["traj_MAPE"],
                            "paired_traj_MAE": rm["traj_MAE"],
                            "paired_anchor_MAE": rm["anchor_MAE"],
                            "paired_change_MAE": rm["change_MAE"],
                            "paired_cross_term": rm["cross_term"],
                            "fixed_vs_orig_change_MAE_diff": rep["fixed_vs_orig_change_MAE_diff"],
                        }
                    )

            # Section 5: Source Anchor Jacobian J_a(t)
            j_rows = _compute_anchor_jacobian_source(frozen_model, H_mat, a_old_enc, device)
            for jr in j_rows:
                jac_rows.append({"outer_fold": fold, "r4_seed": int(r4_seed), **jr})

        # Average A-layer gains across the 2 R4 seeds for the Section 4.6 decision table
        a_gains_for_dec[fold] = {}
        for fk in ("gain_V_cond_S0", "gain_S_cond_V0", "main_V", "main_S"):
            a_gains_for_dec[fold][fk] = {
                "equal_domain_gain": 0.5 * (a_seed_gains_list[0][fk]["equal_domain_gain"] + a_seed_gains_list[1][fk]["equal_domain_gain"]),
                "positive_domains": min(a_seed_gains_list[0][fk]["positive_domains"], a_seed_gains_list[1][fk]["positive_domains"]),
                "total_domains": a_seed_gains_list[0][fk]["total_domains"],
            }

    # Write all P2 public deliverables
    fspec_sha = c.write_json(c.RESEARCH_DIR / "P2_FEATURE_SPEC.json", {"spec_version": c.SPEC_VERSION, "feature_spec": feature_spec_saved})
    finv_sha = c.write_json(c.RESEARCH_DIR / "P2_FEATURE_INVARIANCE_AUDIT.json", {"spec_version": c.SPEC_VERSION, "folds": invariance_audits})
    split_sha = c.write_json(c.RESEARCH_DIR / "P2_INNER_SPLIT_MANIFEST.json", split_manifest)
    cov_sha = c.write_csv(
        c.RESEARCH_DIR / "P2_FEATURE_COVERAGE.csv",
        ["outer_fold", "inner_domain", "block", "cells", "valid_anchor_cells", "qref_fallback_cells", "finite_cell_col_rate", "dim"],
        coverage_rows,
    )
    bb_sha = c.write_json(
        c.RESEARCH_DIR / "P2_BACKBONE_FREEZE_RECEIPT.json",
        {"spec_version": c.SPEC_VERSION, "status": "FROZEN_VERIFIED", "backbone_updates": 0, "units": backbone_receipts},
    )
    a1_sha = c.write_csv(
        c.RESEARCH_DIR / "P2_A1_PAIRED_METRICS.csv",
        [
            "outer_fold", "r4_seed", "arm", "probe", "probe_seed", "active_cols",
            "valid_cells", "valid_domains", "equal_domain_MAE", "equal_domain_RMSE",
            "equal_domain_bias", "cell_weighted_MAE", "logo_min_MAE", "logo_max_MAE", "logo_without_UL_PUR_MAE",
        ],
        a1_rows,
    )
    a2_sha = c.write_csv(
        c.RESEARCH_DIR / "P2_A2_PAIRED_METRICS.csv",
        [
            "outer_fold", "arm", "probe", "probe_seed", "active_cols",
            "valid_cells", "valid_domains", "equal_domain_MAE", "equal_domain_RMSE",
            "equal_domain_bias", "cell_weighted_MAE", "logo_min_MAE", "logo_max_MAE", "logo_without_UL_PUR_MAE",
        ],
        a2_rows,
    )
    pfact_sha = c.write_csv(
        c.RESEARCH_DIR / "P2_FACTORIAL_EFFECTS.csv",
        [
            "layer", "outer_fold", "r4_seed", "probe", "effect",
            "equal_domain_gain_MAE", "positive_domains", "total_domains",
            "bootstrap_mean", "bootstrap_ci_lo", "bootstrap_ci_hi", "sign_convention",
        ],
        fact_rows,
    )
    prepl_sha = c.write_csv(
        c.RESEARCH_DIR / "P2_SOURCE_ANCHOR_REPLACEMENT.csv",
        [
            "outer_fold", "r4_seed", "anchor_source", "replacement_mode",
            "full_certified_MAPE", "full_certified_MAE", "paired_traj_MAPE",
            "paired_traj_MAE", "paired_anchor_MAE", "paired_change_MAE",
            "paired_cross_term", "fixed_vs_orig_change_MAE_diff",
        ],
        repl_rows,
    )
    pjac_sha = c.write_csv(
        c.RESEARCH_DIR / "P2_ANCHOR_JACOBIAN.csv",
        [
            "outer_fold", "r4_seed", "window", "queries_in_window", "t0_max_abs_delta",
            "abs_J_mean", "abs_J_median", "abs_J_p90", "abs_J_max", "J_signed_mean",
            "autograd_vs_fd_max_abs_diff", "delta_resp_plus0p05SOH_mean_abs", "delta_resp_minus0p05SOH_mean_abs",
        ],
        jac_rows,
    )

    volt_dec = _evaluate_asymmetric_decision(b_gains_for_dec, a_gains_for_dec, "gain_V_cond_S0")
    scale_dec = _evaluate_asymmetric_decision(b_gains_for_dec, a_gains_for_dec, "gain_S_cond_V0")
    decision_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "SEALED_SOURCE_ONLY",
        "lock_sha256": lock_sha,
        "decision": volt_dec["decision"],
        "volt_primary_decision": volt_dec,
        "scale_independent_decision": scale_dec,
        "note": "Strict source-train-only inner-LODO decision; target_reads=0. Two outer source pools overlap (8 shared source domains); equal-fold mean is descriptive only, not independent sample doubling.",
    }
    pdec_sha = c.write_json(c.RESEARCH_DIR / "P2_DECISION.json", decision_doc)

    receipt_doc = {
        "spec_version": c.SPEC_VERSION,
        "status": "COMPLETE",
        "lock_sha256": lock_sha,
        "p2_code_sha256": {
            "scripts/eo_ddssm_p1a_p2a/p2_features.py": sha(ROOT / "scripts/eo_ddssm_p1a_p2a/p2_features.py"),
            "scripts/eo_ddssm_p1a_p2a/p2_runner.py": sha(ROOT / "scripts/eo_ddssm_p1a_p2a/p2_runner.py"),
        },
        "numerical_hygiene_note": (
            "Inner-train standardizer uses min_finite=10 (else std=1.0) and std_floor=1e-2 to prevent FP32 "
            "rounding noise on near-constant sparse bins from causing 1e5+ z-score blow-up; MLP output bias "
            "initialized to inner-train mean(y_tr) so 300 full-batch AdamW updates at lr=3e-4 do not stall on "
            "native SOH ~0.9 offset. Zero held-domain or target information used."
        ),
        "target_reads": 0,
        "outer_val_used_for_tuning": False,
        "backbone_updates": 0,
        "probe_mlp_updates_total": int(total_probe_mlp_updates),
        "wall_seconds": round(time.perf_counter() - t_start, 3),
        "blocked_items": [],
        "output_sha256": {
            "P2_FEATURE_SPEC.json": fspec_sha,
            "P2_FEATURE_INVARIANCE_AUDIT.json": finv_sha,
            "P2_INNER_SPLIT_MANIFEST.json": split_sha,
            "P2_FEATURE_COVERAGE.csv": cov_sha,
            "P2_BACKBONE_FREEZE_RECEIPT.json": bb_sha,
            "P2_A1_PAIRED_METRICS.csv": a1_sha,
            "P2_A2_PAIRED_METRICS.csv": a2_sha,
            "P2_FACTORIAL_EFFECTS.csv": pfact_sha,
            "P2_SOURCE_ANCHOR_REPLACEMENT.csv": prepl_sha,
            "P2_ANCHOR_JACOBIAN.csv": pjac_sha,
            "P2_DECISION.json": pdec_sha,
        },
    }
    write(c.RESEARCH_DIR / "P2_SOURCE_ONLY_RECEIPT.json", receipt_doc)
    print(json.dumps({"phase": "p2_source_only", "status": "COMPLETE", "volt_decision": volt_dec["decision"], "scale_decision": scale_dec["decision"], "wall_seconds": receipt_doc["wall_seconds"]}, indent=2), flush=True)


def _record_p2_factorial(
    layer: str,
    fold: str,
    r4_seed: str,
    probe: str,
    y_true: np.ndarray,
    domains: Sequence[str],
    valid_mask: np.ndarray,
    p00: np.ndarray,
    p10: np.ndarray,
    p01: np.ndarray,
    p11: np.ndarray,
    out_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute positive=improvement gains & paired bootstrap over inner held domains."""
    dom_arr = np.asarray(domains, dtype=str)
    valid_doms = [d for d in sorted(set(dom_arr.tolist())) if ((dom_arr == d) & valid_mask).any()]

    ae00 = np.abs(p00 - y_true)
    ae10 = np.abs(p10 - y_true)
    ae01 = np.abs(p01 - y_true)
    ae11 = np.abs(p11 - y_true)

    effects = {
        "gain_V_cond_S0": ae00 - ae10,
        "gain_V_cond_S1": ae01 - ae11,
        "main_V": 0.5 * ((ae00 - ae10) + (ae01 - ae11)),
        "gain_S_cond_V0": ae00 - ae01,
        "gain_S_cond_V1": ae10 - ae11,
        "main_S": 0.5 * ((ae00 - ae01) + (ae10 - ae11)),
        "interaction_V_S": (ae00 - ae10) - (ae01 - ae11),  # >0 means V gain shrinks when S is on (redundancy/interference)
        "total_FullAbs_gain": ae00 - ae11,
    }
    summary: Dict[str, Any] = {}
    for eff_name, diff_vec in effects.items():
        dom_diffs = {d: diff_vec[(dom_arr == d) & valid_mask] for d in valid_doms}
        dom_means = [float(np.mean(v)) for v in dom_diffs.values()]
        eq_gain = float(np.mean(dom_means))
        pos_doms = sum(1 for m in dom_means if m > 0.0)
        bs = _bootstrap_paired_gain(dom_diffs)
        out_rows.append(
            {
                "layer": layer,
                "outer_fold": fold,
                "r4_seed": r4_seed,
                "probe": probe,
                "effect": eff_name,
                "equal_domain_gain_MAE": eq_gain,
                "positive_domains": pos_doms,
                "total_domains": len(valid_doms),
                "bootstrap_mean": bs["mean"],
                "bootstrap_ci_lo": bs["ci_lo"],
                "bootstrap_ci_hi": bs["ci_hi"],
                "sign_convention": "positive_means_MAE_improvement",
            }
        )
        summary[eff_name] = {"equal_domain_gain": eq_gain, "positive_domains": pos_doms, "total_domains": len(valid_doms)}
    return summary


if __name__ == "__main__":
    main()
