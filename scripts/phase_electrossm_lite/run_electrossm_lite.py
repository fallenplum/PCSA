#!/usr/bin/env python3
"""Phase ElectroSSM-Lite: 2x2 Manual Feature Ablation (Pre-Train Audit + Stage 1 + Stage 2 + Stage 3).

Modes:
  - audit_and_stage1 : Verify historical A4 baseline (0.0006125 / 1.9553% / 0.0005543), run all hard
                       gates on all 4 variants, and execute Stage 1 zero-retraining feature masking on A4.
  - train_variant    : Train both seeds {42, 2024} of one variant (wo_bypass / wo_soh / ElectroSSM-Lite)
                       with exact A4 protocol (60 epochs, 4380 steps, bs=32, AdamW lr=1e-3, 15% aux cap).
  - stage2_and_stage3: Aggregate all 4 models (reusing historical A4 + 6 new runs), run exact eq_cell_chg_mse
                       10,000-resample Cluster Bootstrap, 2x2 factorial effects, Stage 3 physical response
                       decomposition, 5-seed order sensitivity, fixed-horizon analysis, efficiency & cache audit.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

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
from scripts.phase_electrossm_lite.electrossm_lite_models import (
    D_MACRO_LITE,
    LITE_VARIANTS,
    VARIANT_SPECS,
    ElectroSSMLiteNet,
    build_intramamba_param_groups,
    build_variant_from_full_init,
    count_train_and_infer_params,
)
from scripts.phase_intramamba.intramamba_models import D_POINT_IN, make_intramamba_model
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
    _load_intramamba_cache,
    _run_aux_packed,
    _to_dev_split,
)
from scripts.phase_intramamba_final.stage1_zero_retrain_audit import (
    PERM_SEEDS,
    _aux_decomposition_for_model,
    _permute_within_step_interior,
)
from scripts.phase_q1.qemamba_models import assemble_macro_features, fit_apply_macro_standardizer
from scripts.phase_q1.run_phase_q1 import (
    EPOCHS,
    ETA_MIN,
    LR,
    MAX_GRAD_NORM,
    SEEDS,
    WARMUP_FRAC,
    WD_B3,
    WD_MAIN,
    _write_csv,
    evaluate_predictions_full,
    precompute_cell_prefix_gram,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

BATCH_SIZE = 32
N_BOOT = 10000
BOOT_SEED = 2026


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_variant_predictions(
    model: nn.Module,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    mask_bypass: bool = False,
    mask_soh_stats: bool = False,
    eval_aux: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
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
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S)
                bp = torch.zeros_like(bt["bypass"]) if mask_bypass else bt["bypass"]
                xm = bt["x_macro"].clone()
                if mask_soh_stats:
                    xm[:, D_MACRO_LITE:] = 0.0
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bp, bt["cyc_valid"], xm, s_len,
                )
                deltas[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

    aux_rmse_mv: Optional[float] = None
    if eval_aux:
        sq_sum, pts_sum = 0.0, 0
        with torch.no_grad():
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
                act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                np_c = int(ao["n_sup_pts"].item())
                rv = float(ao["rmse_v"].item())
                if np_c > 0:
                    sq_sum += (rv * rv) * np_c
                    pts_sum += np_c
        if pts_sum > 0:
            aux_rmse_mv = math.sqrt(sq_sum / pts_sum) * 1000.0
    return deltas, aux_rmse_mv


def _load_common_data(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    cache = _load_intramamba_cache(Path(args.intramamba_npz), tr_sha, va_sha)

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    macro_tr_raw = assemble_macro_features(ext_tr, bundle["raw_r3_tr"])
    macro_va_raw = assemble_macro_features(ext_va, bundle["raw_r3_va"])
    tr_macro_t, ev_macro_t = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw)

    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    M_B3_dev = torch.from_numpy(build_b3_interp_matrix_fp64().astype(np.float32)).to(device)
    gram_dev = precompute_cell_prefix_gram(bundle, torch.from_numpy(anchor_tr).float(), M_B3_dev, device)

    return {
        "bundle": bundle,
        "tr_sp": tr_sp,
        "va_sp": va_sp,
        "tr_sha": tr_sha,
        "va_sha": va_sha,
        "va_tag": va_sha[:12],
        "cache": cache,
        "tr_dev": _to_dev_split(cache["tr"], device),
        "ev_dev": _to_dev_split(cache["ev"], device),
        "tr_macro_dev": tr_macro_t.to(device),
        "ev_macro_dev": ev_macro_t.to(device),
        "stats_dev": {k: cache[k].to(device) for k in ("x10_med", "x10_scale", "bypass_med", "bypass_scale")},
        "anchor_tr": anchor_tr,
        "anchor_va": anchor_va,
        "M_B3_dev": M_B3_dev,
        "gram_dev": gram_dev,
    }


def _extract_exact_cell_change_mse_vec(ev_full: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly extract eq_cell_chg_mse + valid_chg from certified evaluator and assert exact mean parity."""
    cell_d = ev_full["pooled_mean"]["cell"]
    vec = np.asarray(cell_d["eq_cell_chg_mse"], dtype=np.float64)
    m_v = np.asarray(cell_d["valid_chg"], dtype=bool)
    overall = float(ev_full["pooled_mean"]["overall"]["cell_change_mse"])
    assert abs(float(np.mean(vec[m_v])) - overall) < 1e-12, (
        f"eq_cell_chg_mse mean {np.mean(vec[m_v])} != overall {overall}!"
    )
    return vec, m_v


def _bootstrap_row(
    comp_name: str,
    ref_ev: Dict[str, Any],
    cand_ev: Dict[str, Any],
    ac_va: np.ndarray,
) -> Dict[str, Any]:
    """Run 10,000-resample aging-condition paired Cluster Bootstrap on exact eq_cell_chg_mse."""
    r_vec, r_m = _extract_exact_cell_change_mse_vec(ref_ev)
    c_vec, c_m = _extract_exact_cell_change_mse_vec(cand_ev)
    ok = r_m & c_m & np.isfinite(r_vec) & np.isfinite(c_vec)
    b = paired_cluster_bootstrap(r_vec[ok], c_vec[ok], ac_va[ok], n_boot=N_BOOT, seed=BOOT_SEED)
    return {
        "comparison": comp_name,
        "n_cells": int(b["n_cells"]),
        "n_clusters": int(b["n_clusters"]),
        "ref_cell_chg_mse": round(float(b["a1_mean"]), 7),
        "cand_cell_chg_mse": round(float(b["arm_mean"]), 7),
        "diff_cand_minus_ref": round(float(b["arm_mean"] - b["a1_mean"]), 7),
        "rel_imp_pct": round(float(b["rel_imp_pct"]), 3),
        "ci95_rel_lo_pct": round(float(b["rel_ci_95_lo_pct"]), 3),
        "ci95_rel_hi_pct": round(float(b["rel_ci_95_hi_pct"]), 3),
        "prob_positive_pct": round(float(b["prob_positive_pct"]), 2),
        "improved_cell_pct": round(float(b["improved_cell_pct"]), 2),
    }


def run_audit_and_stage1(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    intra_runs = Path(args.intra_runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()

    print("\n=== Pre-Train Audit: Reproduce Historical A4 Baseline & Run Hard Gates ===")
    a4_models: Dict[int, ElectroSSMLiteNet] = {}
    a4_preds: Dict[int, np.ndarray] = {}
    a4_audit_rows: List[Dict[str, Any]] = []

    for sd in SEEDS:
        ckpt_p = intra_runs / f"A4_s{sd}_ckpt.pt"
        pred_p = intra_runs / f"A4_s{sd}_val_{va_tag}.npz"
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m = ElectroSSMLiteNet("ElectroSSM").to(device)
        m.load_state_dict(ckpt["state_dict"], strict=True)
        m.eval()
        a4_models[sd] = m

        re_pred, _ = _eval_variant_predictions(
            m, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device
        )
        saved_pred = np.load(pred_p, allow_pickle=False)["delta_pred"].astype(np.float32)
        max_diff = float(np.max(np.abs(re_pred - saved_pred)))
        assert max_diff < 5e-5, f"A4 s={sd} frozen reproduction mismatch: {max_diff}"
        a4_preds[sd] = re_pred
        tr_p, inf_p = count_train_and_infer_params(m)
        assert tr_p == 184058 and inf_p == 178804
        a4_audit_rows.append({
            "seed": sd,
            "ckpt_path": str(ckpt_p),
            "ckpt_sha256": _sha256_file(ckpt_p),
            "pred_path": str(pred_p),
            "pred_sha256": _sha256_file(pred_p),
            "max_abs_diff_vs_saved": max_diff,
            "train_params": tr_p,
            "infer_params": inf_p,
        })
        print(f"  [PASS] A4 s={sd}: max|diff|={max_diff:.2e}, params={tr_p}/{inf_p}")

    ev_a4 = evaluate_predictions_full(a4_preds, va_sp, anchor_va)
    ov_a4 = ev_a4["pooled_mean"]["overall"]
    mds_a4 = 0.5 * (
        summarize_dataset_equal(ev_a4["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        + summarize_dataset_equal(ev_a4["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
    )
    print(
        f"  [A4 Ledger Check] CellChgMSE={ov_a4['cell_change_mse']:.7f} (target 0.0006125) | "
        f"PointMAPE={ov_a4['point_mape_pct']:.4f}% (target 1.9553%) | MacroDS={mds_a4:.7f} (target 0.0005543)"
    )
    assert abs(ov_a4["cell_change_mse"] - 0.0006125) < 2e-6
    assert abs(ov_a4["point_mape_pct"] - 1.9553) < 0.005
    assert abs(mds_a4 - 0.0005543) < 2e-6

    # Hard gates on all 4 variants: exact param counts, shared-weight init parity, causality, pad, finite grad, aux shortcut, 15% cap
    gate_results: Dict[str, Any] = {}
    rng = torch.Generator(device=device).manual_seed(2026)
    B_syn, L_syn = 6, 128
    nv_syn = torch.tensor([65, 90, 128, 72, 100, 110], device=device)
    pos_grid = torch.arange(L_syn, device=device).unsqueeze(0)
    valid_syn = pos_grid < nv_syn.unsqueeze(1)
    st_syn = torch.where(pos_grid < 40, 0, torch.where(pos_grid < 50, 1, 2)).to(torch.uint8)
    st_syn = torch.where(valid_syn, st_syn, torch.tensor(3, dtype=torch.uint8, device=device))
    z_syn = torch.linspace(0.0, 1.0, L_syn, device=device).unsqueeze(0).expand(B_syn, L_syn).clone()
    pt_syn1 = torch.randn((B_syn, L_syn, D_POINT_IN), device=device) * 0.5
    dt_syn1 = torch.where(valid_syn, torch.rand((B_syn, L_syn), generator=rng, device=device) * 100.0, 0.0)
    pt_syn2, dt_syn2 = pt_syn1.clone(), dt_syn1.clone()
    pt_syn2[~valid_syn] = 999.0
    dt_syn2[~valid_syn] = 3600.0

    ci_c = torch.arange(8, device=device)
    si_c = torch.full((8,), 3, dtype=torch.long, device=device)
    bt_c = _build_batch_tensors(data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], ci_c, si_c, PREFIX_LEN)

    # Verify ElectroSSM init matches historical IntraMambaNet("A4") bit-identically
    set_strict_fp32_determinism()
    with isolated_cpu_seed(42):
        orig_a4 = make_intramamba_model("A4").to(device)
    full_init_42 = build_variant_from_full_init("ElectroSSM", 42, device)
    max_orig_diff = max(
        float((orig_a4.state_dict()[k] - full_init_42.state_dict()[k]).abs().max().item())
        for k in orig_a4.state_dict()
    )
    assert max_orig_diff == 0.0, f"ElectroSSM init diverges from IntraMambaNet('A4'): {max_orig_diff}"
    print("  [PASS] ElectroSSM init matches IntraMambaNet('A4') bit-identically (0.00e+00).")

    for var in LITE_VARIANTS:
        spec = VARIANT_SPECS[var]
        set_strict_fp32_determinism()
        m_var = build_variant_from_full_init(var, 42, device)
        tr_p, inf_p = count_train_and_infer_params(m_var)
        assert tr_p == spec["expected_train_params"], f"{var} train params {tr_p} != {spec['expected_train_params']}"
        assert inf_p == spec["expected_infer_params"], f"{var} infer params {inf_p} != {spec['expected_infer_params']}"

        # Shared weight & slice parity check vs full_init_42
        max_init_slice_diff = 0.0
        sd_f, sd_v = full_init_42.state_dict(), m_var.state_dict()
        for k, v_v in sd_v.items():
            v_f = sd_f[k]
            if v_v.shape == v_f.shape:
                max_init_slice_diff = max(max_init_slice_diff, float((v_v - v_f).abs().max().item()))
            elif k == "cyc_fuse.0.weight":
                max_init_slice_diff = max(max_init_slice_diff, float((v_v - v_f[:, :260]).abs().max().item()))
            elif k == "macro_enc.0.weight":
                max_init_slice_diff = max(max_init_slice_diff, float((v_v - v_f[:, :17]).abs().max().item()))
        assert max_init_slice_diff == 0.0

        # Finite grad + 15% aux grad cap check
        m_var.train()
        s_vec = torch.full((8,), 100, dtype=torch.long, device=device)
        kn, _ = m_var.forward_b3_knots(bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], bt_c["cyc_valid"], bt_c["x_macro"], s_vec)
        _compute_soh_loss(kn, data["gram_dev"], ci_c, si_c).backward()
        enc_params = m_var.shared_encoder_params()
        g_main = [p.grad.detach().clone() for p in enc_params]
        for p in m_var.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        m_var.zero_grad(set_to_none=True)
        act_b, act_c = torch.nonzero(bt_c["cyc_valid"], as_tuple=True)
        ao = _run_aux_packed(m_var, bt_c, act_b, act_c)
        ao["loss_aux"].backward()
        g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
        nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
        na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
        cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / max(na, 1e-12))
        eff_ratio = (cap_s * na) / max(nm, 1e-12)
        assert eff_ratio <= AUX_GRAD_CAP_RATIO + 1e-6

        # Right-pad zero pollution
        m_var.eval()
        with torch.no_grad():
            ha, _, _ = m_var.encode_cycles_packed(pt_syn1, dt_syn1, st_syn, z_syn)
            hb, _, _ = m_var.encode_cycles_packed(pt_syn2, dt_syn2, st_syn, z_syn)
            pad_diff = float((ha[valid_syn] - hb[valid_syn]).abs().max().item())
        assert pad_diff < 1e-5

        # Prefix causality
        max_causal = 0.0
        for s_idx, S in enumerate(PREFIX_GRID):
            s_v = torch.full((8,), S, dtype=torch.long, device=device)
            mac_s = data["tr_macro_dev"][ci_c, s_idx]
            pt_p = bt_c["pt_in"].clone()
            bp_p = bt_c["bypass"].clone()
            cv_p = bt_c["cyc_valid"].clone()
            if S < PREFIX_LEN:
                pt_p[:, S:] = 7.77
                bp_p[:, S:] = -9.9
                cv_p[:, S:] = False
            with torch.no_grad():
                ka, _ = m_var.forward_b3_knots(bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bt_c["bypass"], bt_c["cyc_valid"], mac_s, s_v)
                kb, _ = m_var.forward_b3_knots(pt_p, bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"], bp_p, cv_p, mac_s, s_v)
                max_causal = max(max_causal, float((ka - kb).abs().max().item()))
        assert max_causal < 1e-6

        # Aux eta zero-shortcut
        bt_10 = {k: (v[:, :10] if v.ndim >= 2 and v.shape[1] == PREFIX_LEN else v) for k, v in bt_c.items()}
        bt_10_p = dict(bt_10)
        pt_ep = bt_10["pt_in"].clone()
        pt_ep[:, :, :, 1] += 100.0
        bt_10_p["pt_in"] = pt_ep
        ab10, ac10 = torch.nonzero(bt_10["cyc_valid"], as_tuple=True)
        with torch.no_grad():
            o1 = _run_aux_packed(m_var, bt_10, ab10, ac10)
            o2 = _run_aux_packed(m_var, bt_10_p, ab10, ac10)
            eta_diff = float((o1["loss_aux"] - o2["loss_aux"]).abs().item())
        assert eta_diff == 0.0

        gate_results[var] = {
            "train_params": tr_p,
            "infer_params": inf_p,
            "shared_init_max_diff": max_init_slice_diff,
            "pad_tok_diff": pad_diff,
            "max_causal_diff": max_causal,
            "aux_eta_shortcut_diff": eta_diff,
            "aux_grad_cap_eff_ratio": round(eff_ratio, 6),
        }
        print(f"  [GATE PASS] {var:16s}: params={tr_p}/{inf_p}, init_diff=0, pad={pad_diff:.1e}, causal={max_causal:.1e}, eta_diff=0, cap={eff_ratio:.4f}")

    # =========================================================================
    # Stage 1: Zero-Retraining Feature Masking on Frozen A4 (2 seeds)
    # =========================================================================
    print("\n=== Stage 1: Zero-Retraining Feature Dependency Diagnostics (Frozen A4) ===")
    mask_conds = [
        ("full_baseline", False, False),
        ("mask_bypass_41d", True, False),
        ("mask_soh_stats_22d", False, True),
        ("mask_both_63d", True, True),
    ]
    s1_rows: List[Dict[str, Any]] = []
    s1_boot_rows: List[Dict[str, Any]] = []
    ev_by_cond: Dict[str, Dict[str, Any]] = {}

    for cname, m_bp, m_soh in mask_conds:
        p_dict = {}
        for sd in SEEDS:
            dp, _ = _eval_variant_predictions(
                a4_models[sd], data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device,
                mask_bypass=m_bp, mask_soh_stats=m_soh,
            )
            p_dict[sd] = dp
        ev_c = evaluate_predictions_full(p_dict, va_sp, anchor_va)
        ev_by_cond[cname] = ev_c
        ov = ev_c["pooled_mean"]["overall"]
        mm = ev_c["mae_mean"]
        m42 = summarize_dataset_equal(ev_c["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(ev_c["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
        s1_rows.append({
            "condition": cname,
            "mask_bypass_41d": m_bp,
            "mask_soh_stats_22d": m_soh,
            "cell_change_mse": round(float(ov["cell_change_mse"]), 7),
            "point_change_mse": round(float(ov["point_change_mse"]), 7),
            "point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "cell_mape_pct": round(float(ov["cell_mape_pct"]), 4),
            "point_mae": round(float(mm["point_mae"]), 5),
            "cell_mae": round(float(mm["cell_mae"]), 5),
            "macro_ds_cell_mse": round(0.5 * (m42 + m24), 7),
            "seed42_cell_mse": round(float(ev_c["pooled_by_seed"][42]["overall"]["cell_change_mse"]), 7),
            "seed2024_cell_mse": round(float(ev_c["pooled_by_seed"][2024]["overall"]["cell_change_mse"]), 7),
        })
        if cname != "full_baseline":
            br = _bootstrap_row(f"{cname} vs full_baseline", ev_by_cond["full_baseline"], ev_c, ac_va)
            s1_boot_rows.append(br)
            print(
                f"  [{cname:18s}] CellMSE={ov['cell_change_mse']:.6f} ({br['rel_imp_pct']:+.2f}%, CI=[{br['ci95_rel_lo_pct']:+.2f}%, {br['ci95_rel_hi_pct']:+.2f}%]) | "
                f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={0.5*(m42+m24):.6f}"
            )
        else:
            print(f"  [{cname:18s}] CellMSE={ov['cell_change_mse']:.6f} | PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={0.5*(m42+m24):.6f}")

    _write_csv(out_dir / "stage1_frozen_feature_masking.csv", s1_rows)
    _write_csv(out_dir / "stage1_frozen_masking_bootstrap.csv", s1_boot_rows)
    write_strict_json(
        out_dir / "pretrain_audit_and_config.json",
        {
            "experiment": "Phase ElectroSSM-Lite (2x2 Manual Feature Ablation)",
            "test_accessed": False,
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(device.index or 0),
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "data_hashes": {
                "bundle_sha256": _sha256_file(Path(args.bundle)),
                "meta_sha256": _sha256_file(Path(args.meta)),
                "temp_sha256": _sha256_file(Path(args.temp)),
                "intramamba_npz_sha256": _sha256_file(Path(args.intramamba_npz)),
            },
            "training_config": {
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "steps": EPOCHS * math.ceil((len(data["tr_sp"]["file_name"]) * len(PREFIX_GRID)) / BATCH_SIZE),
                "lr": LR,
                "eta_min": ETA_MIN,
                "warmup_frac": WARMUP_FRAC,
                "wd_main": WD_MAIN,
                "wd_b3": WD_B3,
                "wd_special_norm_bias": 0.0,
                "max_grad_norm": MAX_GRAD_NORM,
                "aux_grad_cap_ratio": AUX_GRAD_CAP_RATIO,
                "seeds": list(SEEDS),
                "prefixes": list(PREFIX_GRID),
                "n_bootstrap": N_BOOT,
                "bootstrap_metric": "eq_cell_chg_mse (exact certified Change MSE)",
            },
            "historical_a4_verification": a4_audit_rows,
            "historical_a4_metrics": {
                "cell_change_mse": round(float(ov_a4["cell_change_mse"]), 7),
                "point_mape_pct": round(float(ov_a4["point_mape_pct"]), 4),
                "macro_ds_cell_mse": round(float(mds_a4), 7),
            },
            "pretrain_hard_gates": gate_results,
        },
    )
    print(f"[AUDIT_AND_STAGE1_DONE] Saved audit & Stage 1 outputs to {out_dir}")


def run_train_variant(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    variant = args.variant
    assert variant in ("wo_bypass", "wo_soh", "ElectroSSM-Lite"), f"Invalid train variant: {variant}"
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380, f"Expected 4380 steps, got {total_steps}"

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    for sd in SEEDS:
        print(f"\n=== Training {variant} (seed={sd}) on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
        set_strict_fp32_determinism()
        torch.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)
        model = build_variant_from_full_init(variant, sd, device)
        tr_p, inf_p = count_train_and_infer_params(model)
        assert tr_p == VARIANT_SPECS[variant]["expected_train_params"]

        opt = torch.optim.AdamW(build_intramamba_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3), lr=LR)

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_w

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        enc_params = model.shared_encoder_params()
        rng = torch.Generator(device="cpu").manual_seed(sd + 10007)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        aux_ratios: List[float] = []
        epoch_logs: List[Dict[str, Any]] = []
        last_soh, last_aux = float("nan"), float("nan")

        for ep in range(1, EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_pairs, generator=rng).to(device)
            for step_start in range(0, n_pairs, BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                b_idx = perm[step_start : min(n_pairs, step_start + BATCH_SIZE)]
                ci = all_c[b_idx]
                si = all_si[b_idx]
                s_batch = prefix_vals[si]
                s_max_b = int(s_batch.max().item())

                bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci, si, s_max_b)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
                )
                l_soh = _compute_soh_loss(kn, gram, ci, si)
                last_soh = float(l_soh.detach().item())
                l_soh.backward()

                g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                for p in enc_params:
                    if p.grad is not None:
                        p.grad.zero_()

                cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
                act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_batch.view(-1, 1)), as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                last_aux = float(ao["loss_aux"].detach().item())
                ao["loss_aux"].backward()

                g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
                na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
                cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
                aux_ratios.append((cap_scale * na) / max(nm, 1e-12))
                for p, gm, ga in zip(enc_params, g_main, g_aux):
                    p.grad = gm + cap_scale * ga

                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                sched.step()

            if ep in (5, 30, 60):
                _, tr_rmse = _eval_variant_predictions(model, tr_dev, tr_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                _, va_rmse = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                r_arr = np.asarray(aux_ratios, dtype=np.float64)
                epoch_logs.append({
                    "epoch": ep,
                    "train_v_rmse_mv": round(float(tr_rmse or float("nan")), 3),
                    "val_v_rmse_mv": round(float(va_rmse or float("nan")), 3),
                    "aux_main_grad_ratio_mean": round(float(np.mean(r_arr)), 4),
                    "aux_main_grad_ratio_max": round(float(np.max(r_arr)), 4),
                    "last_soh_loss": round(last_soh, 6),
                    "last_aux_loss": round(last_aux, 6),
                })
                print(
                    f"  [{variant} s={sd} ep={ep:2d}] tr_vRMSE={tr_rmse:.2f}mV va_vRMSE={va_rmse:.2f}mV aux/main={np.mean(r_arr):.4f}",
                    flush=True,
                )

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

        deltas_val, _ = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
        ev_sd = evaluate_predictions_full({42: deltas_val, 2024: deltas_val}, va_sp, anchor_va)
        ov = ev_sd["pooled_by_seed"][42]["overall"]
        mds = summarize_dataset_equal(ev_sd["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]

        ckpt_path = runs_dir / f"{variant}_s{sd}_ckpt.pt"
        pred_path = runs_dir / f"{variant}_s{sd}_val_{va_tag}.npz"
        log_path = runs_dir / f"{variant}_s{sd}_train_log.json"

        torch.save({
            "variant": variant,
            "seed": sd,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "x10_med": stats_dev["x10_med"].cpu(),
            "x10_scale": stats_dev["x10_scale"].cpu(),
            "bypass_med": stats_dev["bypass_med"].cpu(),
            "bypass_scale": stats_dev["bypass_scale"].cpu(),
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "test_accessed": False,
            "config": {
                "variant": variant,
                "epochs": EPOCHS,
                "steps": total_steps,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "wd_main": WD_MAIN,
                "wd_b3": WD_B3,
                "aux_grad_cap": AUX_GRAD_CAP_RATIO,
            },
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=deltas_val)
        write_strict_json(log_path, {
            "variant": variant,
            "seed": sd,
            "train_params": tr_p,
            "infer_params": inf_p,
            "train_sec": round(train_sec, 2),
            "train_peak_vram_mb": round(peak_vram_mb, 2),
            "total_steps": total_steps,
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "epoch_logs": epoch_logs,
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False,
        })
        print(
            f"  [DONE {variant} s={sd}] CellChgMSE={ov['cell_change_mse']:.6f} | "
            f"PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.6f} | "
            f"time={train_sec:.1f}s | peakVRAM={peak_vram_mb:.1f}MB",
            flush=True,
        )


def run_stage2_and_stage3(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    intra_runs = Path(args.intra_runs_dir)
    lite_runs = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])
    ac_va = va_sp["aging_condition_id"].numpy()
    anc_by_S = {S: anchor_va[:, si] for si, S in enumerate(PREFIX_GRID)}

    print("\n=== Stage 2 & Stage 3: Unified 2x2 Evaluation, Bootstrap (eq_cell_chg_mse), & Mechanism Audit ===")
    models: Dict[Tuple[str, int], ElectroSSMLiteNet] = {}
    preds: Dict[str, Dict[int, np.ndarray]] = {}
    evals: Dict[str, Dict[str, Any]] = {}
    eff_rows: List[Dict[str, Any]] = []
    manifest_entries: List[Dict[str, Any]] = []

    # Load historical A4 train timing from Stage 2 summary
    a4_s2_json = Path("/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final/stage2_a4_summary.json")
    a4_hist_meta = json.loads(a4_s2_json.read_text(encoding="utf-8"))["a4_compute_stats"] if a4_s2_json.exists() else []

    prep_deps = {
        "ElectroSSM": {
            "needs_192pt_waveform_uinit": True,
            "needs_41d_bypass_q2_phy_caches": True,
            "needs_22d_soh_dyn_stats": True,
            "needs_17d_static_and_anchor": True,
            "eliminated_pipelines": "None (full baseline)",
        },
        "wo_bypass": {
            "needs_192pt_waveform_uinit": True,
            "needs_41d_bypass_q2_phy_caches": False,
            "needs_22d_soh_dyn_stats": True,
            "needs_17d_static_and_anchor": True,
            "eliminated_pipelines": "q2_hybrid VRCSS quantile binning (248MB) + phy_mamba analytical R* (136MB)",
        },
        "wo_soh": {
            "needs_192pt_waveform_uinit": True,
            "needs_41d_bypass_q2_phy_caches": True,
            "needs_22d_soh_dyn_stats": False,
            "needs_17d_static_and_anchor": True,
            "eliminated_pipelines": "22d handcrafted SOH slope/curvature/window statistics (soh_dyn_by_S)",
        },
        "ElectroSSM-Lite": {
            "needs_192pt_waveform_uinit": True,
            "needs_41d_bypass_q2_phy_caches": False,
            "needs_22d_soh_dyn_stats": False,
            "needs_17d_static_and_anchor": True,
            "eliminated_pipelines": "BOTH q2_hybrid+phy_mamba 41d bypass (384MB caches) AND 22d SOH statistics",
        },
    }

    for var in LITE_VARIANTS:
        preds[var] = {}
        inf_ms_list, inf_vram_list, tr_sec_list, tr_vram_list = [], [], [], []
        for sd in SEEDS:
            if var == "ElectroSSM":
                ckpt_p = intra_runs / f"A4_s{sd}_ckpt.pt"
                pred_p = intra_runs / f"A4_s{sd}_val_{va_tag}.npz"
                log_p = a4_s2_json
                hm = [r for r in a4_hist_meta if r["seed"] == sd]
                tr_sec_list.append(float(hm[0]["train_sec"]) if hm else float("nan"))
                tr_vram_list.append(float(hm[0]["train_peak_vram_mb"]) if hm else float("nan"))
            else:
                ckpt_p = lite_runs / f"{var}_s{sd}_ckpt.pt"
                pred_p = lite_runs / f"{var}_s{sd}_val_{va_tag}.npz"
                log_p = lite_runs / f"{var}_s{sd}_train_log.json"
                lj = json.loads(log_p.read_text(encoding="utf-8"))
                tr_sec_list.append(float(lj["train_sec"]))
                tr_vram_list.append(float(lj["train_peak_vram_mb"]))

            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m = ElectroSSMLiteNet(var).to(device)
            m.load_state_dict(ckpt["state_dict"], strict=True)
            m.eval()
            models[(var, sd)] = m

            # Warmup + timed VAL_183 inference
            _eval_variant_predictions(m, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t_inf = time.perf_counter()
            re_pred, _ = _eval_variant_predictions(m, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)
            torch.cuda.synchronize(device)
            inf_ms_list.append((time.perf_counter() - t_inf) * 1000.0)
            inf_vram_list.append(float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)))

            saved_pred = np.load(pred_p, allow_pickle=False)["delta_pred"].astype(np.float32)
            max_diff = float(np.max(np.abs(re_pred - saved_pred)))
            assert max_diff < 5e-5, f"Frozen parity failed for {var} s={sd}: {max_diff}"
            preds[var][sd] = saved_pred
            manifest_entries.append({
                "variant": var,
                "seed": sd,
                "ckpt_path": str(ckpt_p),
                "ckpt_sha256": _sha256_file(ckpt_p),
                "pred_path": str(pred_p),
                "pred_sha256": _sha256_file(pred_p),
                "log_path": str(log_p),
                "frozen_recheck_max_diff": max_diff,
            })

        evals[var] = evaluate_predictions_full(preds[var], va_sp, anchor_va)
        tr_p, inf_p = count_train_and_infer_params(models[(var, 42)])
        eff_rows.append({
            "variant": var,
            "display_name": VARIANT_SPECS[var]["display_name"],
            "train_params": tr_p,
            "infer_params": inf_p,
            "train_sec_mean": round(float(np.nanmean(tr_sec_list)), 2),
            "train_peak_vram_mb": round(float(np.nanmax(tr_vram_list)), 1),
            "val_infer_total_ms": round(float(np.mean(inf_ms_list)), 2),
            "val_infer_ms_per_pair": round(float(np.mean(inf_ms_list)) / (len(fn_va) * len(PREFIX_GRID)), 4),
            "val_infer_peak_vram_mb": round(float(np.max(inf_vram_list)), 1),
            **prep_deps[var],
        })

    # Stage 2 CSVs: Summary (ALL_S + S=10/25/50/100), By Dataset, Per Cell, 2x2 Factorial + Bootstrap
    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    for var in LITE_VARIANTS:
        ev = evals[var]
        pm = ev["pooled_mean"]["overall"]
        mm = ev["mae_mean"]
        p42 = ev["pooled_by_seed"][42]["overall"]
        p24 = ev["pooled_by_seed"][2024]["overall"]
        m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])
        m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])
        spec = VARIANT_SPECS[var]
        summary_rows.append({
            "variant": var,
            "display_name": spec["display_name"],
            "use_bypass": spec["use_bypass"],
            "use_soh_stats": spec["use_soh_stats"],
            "S": "ALL_S",
            "train_params": spec["expected_train_params"],
            "infer_params": spec["expected_infer_params"],
            "cell_change_mse": round(float(pm["cell_change_mse"]), 7),
            "point_change_mse": round(float(pm["point_change_mse"]), 7),
            "point_mape_pct": round(float(pm["point_mape_pct"]), 4),
            "cell_mape_pct": round(float(pm["cell_mape_pct"]), 4),
            "point_mae": round(float(mm["point_mae"]), 5),
            "cell_mae": round(float(mm["cell_mae"]), 5),
            "macro_ds_cell_mse": round(0.5 * (m42["macro_ds_cell_chg_mse"] + m24["macro_ds_cell_chg_mse"]), 7),
            "macro_ds_point_mape_pct": round(0.5 * (m42["macro_ds_point_mape_pct"] + m24["macro_ds_point_mape_pct"]), 4),
            "seed42_cell_mse": round(float(p42["cell_change_mse"]), 7),
            "seed2024_cell_mse": round(float(p24["cell_change_mse"]), 7),
            "seed42_point_mape": round(float(p42["point_mape_pct"]), 4),
            "seed2024_point_mape": round(float(p24["point_mape_pct"]), 4),
            "seed42_macro_ds_mse": round(float(m42["macro_ds_cell_chg_mse"]), 7),
            "seed2024_macro_ds_mse": round(float(m24["macro_ds_cell_chg_mse"]), 7),
        })
        print(
            f"  {var:16s} | CellMSE={pm['cell_change_mse']:.7f} (42:{p42['cell_change_mse']:.6f}, 2024:{p24['cell_change_mse']:.6f}) | "
            f"PtMSE={pm['point_change_mse']:.6f} | PtMAPE={pm['point_mape_pct']:.4f}% | "
            f"PtMAE={mm['point_mae']:.5f} | MacroDS={0.5*(m42['macro_ds_cell_chg_mse']+m24['macro_ds_cell_chg_mse']):.7f}"
        )
        for S in PREFIX_GRID:
            ovS = ev["by_S_mean"][S]["overall"]
            mS = ev["mae_by_S_mean"][S]
            summary_rows.append({
                "variant": var,
                "display_name": spec["display_name"],
                "use_bypass": spec["use_bypass"],
                "use_soh_stats": spec["use_soh_stats"],
                "S": f"S={S}",
                "train_params": spec["expected_train_params"],
                "infer_params": spec["expected_infer_params"],
                "cell_change_mse": round(float(ovS["cell_change_mse"]), 7),
                "point_change_mse": round(float(ovS["point_change_mse"]), 7),
                "point_mape_pct": round(float(ovS["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(ovS["cell_mape_pct"]), 4),
                "point_mae": round(float(mS["point_mae"]), 5),
                "cell_mae": round(float(mS["cell_mae"]), 5),
                "macro_ds_cell_mse": "",
                "macro_ds_point_mape_pct": "",
                "seed42_cell_mse": round(float(ev["evals_by_seed"][42][S]["overall"]["cell_change_mse"]), 7),
                "seed2024_cell_mse": round(float(ev["evals_by_seed"][2024][S]["overall"]["cell_change_mse"]), 7),
                "seed42_point_mape": round(float(ev["evals_by_seed"][42][S]["overall"]["point_mape_pct"]), 4),
                "seed2024_point_mape": round(float(ev["evals_by_seed"][2024][S]["overall"]["point_mape_pct"]), 4),
                "seed42_macro_ds_mse": "",
                "seed2024_macro_ds_mse": "",
            })
        for ds, dv in sorted(ev["pooled_mean"]["by_dataset"].items()):
            by_ds_rows.append({
                "variant": var,
                "dataset": ds,
                "n_cells": int(dv["n_cells"]),
                "cell_change_mse": round(float(dv["cell_change_mse"]), 7),
                "point_change_mse": round(float(dv["point_change_mse"]), 7),
                "point_mape_pct": round(float(dv["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(dv["cell_mape_pct"]), 4),
                "point_mae": round(float(mm["by_dataset"][ds]["point_mae"]), 5),
                "cell_mae": round(float(mm["by_dataset"][ds]["cell_mae"]), 5),
            })

    # Per-cell exact eq_cell_chg_mse + aging_condition_id
    per_cell_rows: List[Dict[str, Any]] = []
    cell_vecs = {var: _extract_exact_cell_change_mse_vec(evals[var])[0] for var in LITE_VARIANTS}
    cell_vecs_s42 = {var: np.asarray(evals[var]["pooled_by_seed"][42]["cell"]["eq_cell_chg_mse"], dtype=np.float64) for var in LITE_VARIANTS}
    cell_vecs_s24 = {var: np.asarray(evals[var]["pooled_by_seed"][2024]["cell"]["eq_cell_chg_mse"], dtype=np.float64) for var in LITE_VARIANTS}
    for i in range(len(fn_va)):
        row = {
            "cell_idx": i,
            "dataset": ds_va[i],
            "file_name": fn_va[i],
            "aging_condition_id": int(ac_va[i]),
        }
        for var in LITE_VARIANTS:
            row[f"{var}_eq_cell_chg_mse"] = round(float(cell_vecs[var][i]), 7)
            row[f"{var}_s42"] = round(float(cell_vecs_s42[var][i]), 7)
            row[f"{var}_s2024"] = round(float(cell_vecs_s24[var][i]), 7)
        per_cell_rows.append(row)

    # 2x2 Main & Interaction Effects + Exact eq_cell_chg_mse 10,000-resample Cluster Bootstrap
    sum_all = {r["variant"]: r for r in summary_rows if r["S"] == "ALL_S"}
    factorial_effects = {}
    for met in ("cell_change_mse", "point_change_mse", "point_mape_pct", "macro_ds_cell_mse"):
        y_11 = float(sum_all["ElectroSSM"][met])        # bypass=1, soh=1
        y_01 = float(sum_all["wo_bypass"][met])         # bypass=0, soh=1
        y_10 = float(sum_all["wo_soh"][met])            # bypass=1, soh=0
        y_00 = float(sum_all["ElectroSSM-Lite"][met])   # bypass=0, soh=0
        # Effect of REMOVING bypass (0 - 1) and REMOVING soh_stats (0 - 1)
        eff_drop_bypass = 0.5 * ((y_01 - y_11) + (y_00 - y_10))
        eff_drop_soh = 0.5 * ((y_10 - y_11) + (y_00 - y_01))
        interaction = (y_00 - y_01) - (y_10 - y_11)
        factorial_effects[met] = {
            "ElectroSSM_11": y_11,
            "wo_bypass_01": y_01,
            "wo_soh_10": y_10,
            "Lite_00": y_00,
            "main_effect_drop_bypass": round(eff_drop_bypass, 7),
            "main_effect_drop_soh": round(eff_drop_soh, 7),
            "interaction_drop_both": round(interaction, 7),
        }

    boot_pairs = [
        ("wo_bypass vs ElectroSSM", "ElectroSSM", "wo_bypass"),
        ("wo_soh vs ElectroSSM", "ElectroSSM", "wo_soh"),
        ("ElectroSSM-Lite vs ElectroSSM", "ElectroSSM", "ElectroSSM-Lite"),
        ("ElectroSSM-Lite vs wo_bypass", "wo_bypass", "ElectroSSM-Lite"),
        ("ElectroSSM-Lite vs wo_soh", "wo_soh", "ElectroSSM-Lite"),
        ("wo_bypass vs wo_soh", "wo_soh", "wo_bypass"),
    ]
    boot_rows = [_bootstrap_row(cname, evals[ref], evals[cand], ac_va) for cname, ref, cand in boot_pairs]
    for br in boot_rows:
        print(
            f"  [Boot {br['comparison']:32s}] ref={br['ref_cell_chg_mse']:.7f}, cand={br['cand_cell_chg_mse']:.7f}, "
            f"rel={br['rel_imp_pct']:+.2f}%, 95% CI=[{br['ci95_rel_lo_pct']:+.2f}%, {br['ci95_rel_hi_pct']:+.2f}%]"
        )

    _write_csv(out_dir / "electrossm_lite_summary.csv", summary_rows)
    _write_csv(out_dir / "electrossm_lite_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "electrossm_lite_per_cell.csv", per_cell_rows)
    _write_csv(out_dir / "electrossm_lite_factorial_bootstrap.csv", boot_rows)

    # =========================================================================
    # Stage 3.1: Physical Response Decomposition (All 4 Models x 2 Seeds)
    # =========================================================================
    print("\n=== Stage 3.1: Physical Response Reconstruction Decomposition ===")
    aux_rows: List[Dict[str, Any]] = []
    for var in LITE_VARIANTS:
        for sd in SEEDS:
            dec = _aux_decomposition_for_model(
                models[(var, sd)], data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], ds_va, device
            )
            for scope, blk in [
                ("point_weighted_active", dec["overall_point_weighted"]),
                ("cell_equal_active", dec["overall_cell_equal"]),
                ("charge_active", dec["by_step"]["charge"]),
                ("discharge_active", dec["by_step"]["discharge"]),
                ("unsupervised_rest", dec["unsupervised_rest"]),
            ]:
                if blk:
                    aux_rows.append({"variant": var, "seed": sd, "scope": scope, **blk})
            ov_a = dec["overall_point_weighted"]
            print(
                f"  [{var:16s} s={sd}] Full={ov_a['rmse_full_mv']:.2f}mV | LinOnly={ov_a['rmse_linear_only_mv']:.2f}mV | "
                f"NLOnly={ov_a['rmse_nonlinear_only_mv']:.2f}mV | Sat95={ov_a['nl_sat_ge95mv_pct']:.2f}%"
            )
    # Write aux decomposition with union of keys (since cell_equal_active has n_cells_valid)
    all_aux_keys: List[str] = []
    for r in aux_rows:
        for k in r.keys():
            if k not in all_aux_keys:
                all_aux_keys.append(k)
    import csv as _csv
    with (out_dir / "electrossm_lite_aux_decomposition.csv").open("w", encoding="utf-8", newline="") as f_aux:
        w_aux = _csv.DictWriter(f_aux, fieldnames=all_aux_keys, restval="")
        w_aux.writeheader()
        w_aux.writerows(aux_rows)

    # =========================================================================
    # Stage 3.2: Single-Cycle Within-Step Interior Order Sensitivity (5 Seeds)
    # =========================================================================
    print("\n=== Stage 3.2: Within-Step Interior Order Sensitivity (5 Fixed Seeds) ===")
    order_rows: List[Dict[str, Any]] = []
    for p_seed in PERM_SEEDS:
        sp_perm_dev = _to_dev_split(_permute_within_step_interior(data["cache"]["ev"], p_seed), device)
        for var in LITE_VARIANTS:
            dp_pair = {}
            for sd in SEEDS:
                dp_p, _ = _eval_variant_predictions(
                    models[(var, sd)], sp_perm_dev, data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device
                )
                dp_pair[sd] = dp_p
            ev_p = evaluate_predictions_full(dp_pair, va_sp, anchor_va)
            for sd in SEEDS:
                p_p = ev_p["pooled_by_seed"][sd]
                p_b = evals[var]["pooled_by_seed"][sd]
                order_rows.append({
                    "variant": var,
                    "model_seed": sd,
                    "perm_seed": p_seed,
                    "orig_cell_chg_mse": round(float(p_b["overall"]["cell_change_mse"]), 7),
                    "perm_cell_chg_mse": round(float(p_p["overall"]["cell_change_mse"]), 7),
                    "delta_cell_chg_mse": round(float(p_p["overall"]["cell_change_mse"] - p_b["overall"]["cell_change_mse"]), 7),
                    "orig_point_mape_pct": round(float(p_b["overall"]["point_mape_pct"]), 4),
                    "perm_point_mape_pct": round(float(p_p["overall"]["point_mape_pct"]), 4),
                    "orig_macro_ds_mse": round(float(summarize_dataset_equal(p_b)["macro_ds_cell_chg_mse"]), 7),
                    "perm_macro_ds_mse": round(float(summarize_dataset_equal(p_p)["macro_ds_cell_chg_mse"]), 7),
                })
        del sp_perm_dev
        torch.cuda.empty_cache()

    _write_csv(out_dir / "electrossm_lite_order_sensitivity.csv", order_rows)
    for var in LITE_VARIANTS:
        sub = [r for r in order_rows if r["variant"] == var]
        om = float(np.mean([r["orig_cell_chg_mse"] for r in sub]))
        pm = float(np.mean([r["perm_cell_chg_mse"] for r in sub]))
        ps = float(np.std([r["perm_cell_chg_mse"] for r in sub]))
        print(f"  [Order {var:16s}] orig={om:.6f}, perm={pm:.6f} +/- {ps:.6f} (delta={pm-om:+.6f})")

    # =========================================================================
    # Stage 3.3: Fixed-Horizon Analysis (h=100, 500, 1000, ALL_FUTURE)
    # =========================================================================
    print("\n=== Stage 3.3: Fixed-Horizon Decomposition ===")
    hz_rows: List[Dict[str, Any]] = []
    for var in LITE_VARIANTS:
        h42 = {
            (r["S"], r["horizon"]): r
            for r in compute_fixed_horizon_metrics(va_sp, {S: preds[var][42][:, si, :] for si, S in enumerate(PREFIX_GRID)}, anc_by_S, arm=var)
            if r["subset"] == "ALL_VALID_DS"
        }
        h24 = {
            (r["S"], r["horizon"]): r
            for r in compute_fixed_horizon_metrics(va_sp, {S: preds[var][2024][:, si, :] for si, S in enumerate(PREFIX_GRID)}, anc_by_S, arm=var)
            if r["subset"] == "ALL_VALID_DS"
        }
        for (S, h_lbl), r42 in sorted(h42.items()):
            r24 = h24[(S, h_lbl)]
            hz_rows.append({
                "variant": var,
                "S": S,
                "horizon": h_lbl,
                "n_valid_cells": int(r42["n_valid_cells"]),
                "total_mse": round(0.5 * (float(r42["total_mse"]) + float(r24["total_mse"])), 7),
                "between_bias_mse": round(0.5 * (float(r42["between_bias_mse"]) + float(r24["between_bias_mse"])), 7),
                "within_demeaned_mse": round(0.5 * (float(r42["within_demeaned_mse"]) + float(r24["within_demeaned_mse"])), 7),
                "within_spearman_macro": round(0.5 * (float(r42["within_spearman_macro"]) + float(r24["within_spearman_macro"])), 4),
            })
    _write_csv(out_dir / "electrossm_lite_horizons.csv", hz_rows)
    _write_csv(out_dir / "electrossm_lite_efficiency_and_deps.csv", eff_rows)

    write_strict_json(
        out_dir / "electrossm_lite_artifacts_manifest.json",
        {
            "test_accessed": False,
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "factorial_effects": factorial_effects,
            "artifacts": manifest_entries,
        },
    )
    print(f"\n[STAGE2_AND_3_DONE] All CSVs & manifest written to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase ElectroSSM-Lite: 2x2 Manual Feature Ablation")
    ap.add_argument("--mode", type=str, required=True, choices=["audit_and_stage1", "train_variant", "stage2_and_stage3"])
    ap.add_argument("--variant", type=str, default="", help="Required for train_variant: wo_bypass|wo_soh|ElectroSSM-Lite")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--intra-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_lite")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    set_strict_fp32_determinism()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)

    if args.mode == "audit_and_stage1":
        run_audit_and_stage1(args, data, device)
    elif args.mode == "train_variant":
        run_train_variant(args, data, device)
    elif args.mode == "stage2_and_stage3":
        run_stage2_and_stage3(args, data, device)


if __name__ == "__main__":
    main()
