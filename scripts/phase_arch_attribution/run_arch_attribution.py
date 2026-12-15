#!/usr/bin/env python3
"""Phase Arch-Attribution: Precheck Gates, Dual-Seed Training (G1-G8 x {42, 2024}), and Unified Evaluation.

Strict Protocol & Redlines:
  - Strictly read-only on all historical scripts/weights/predictions; ZERO retraining of A0, A1, A3, A6, A8, LiPM-TrainOnly.
  - Test_171 strictly sealed (test_accessed = False).
  - All new standardizers (G1 raw V mean/std, G6 mean future SOH init bias) fit STRICTLY on Train_578 valid points.
  - Exact A0 training protocol: 60 epochs, 4380 steps, bs=32, AdamW grouped WD (0 / 0.05 / 0.10), lr=1e-3,
    5% linear warmup + cosine decay to 1e-5, max_norm=1.0, strict FP32, NO VAL early stopping.
  - Exact certified evaluator (eq_cell_chg_mse) + 10,000-resample Paired Cluster Bootstrap (93 aging condition clusters).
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
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_arch_attribution.arch_attribution_models import (
    G_SPECS,
    G_VARIANTS,
    ArchAttributionNet,
    build_arch_attribution_model,
    build_unanchored_b3_interp_matrix_fp64,
    count_train_and_infer_params,
)
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _bootstrap_row,
    _extract_exact_cell_change_mse_vec,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
    _run_aux_packed,
)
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

# Historical certified dual-seed {42, 2024} ledger for read-only reference verification
REF_LEDGER: Dict[str, Dict[str, Any]] = {
    "A0": {
        "display_name": "ElectroSSM-Lite (A0)",
        "rel_dir": "runs/phase_electrossm_lite",
        "prefix": "ElectroSSM-Lite",
        "total_params": 176042,
        "infer_params": 170788,
        "backbone_params": 56432,
        "exp_cell_mse": 0.0005733,
        "exp_pt_mape": 1.8820,
        "exp_macro_mse": 0.0005115,
    },
    "A1": {
        "display_name": "w/o Physics Loss (A1)",
        "rel_dir": "runs/phase_core_ablation",
        "prefix": "A1",
        "total_params": 170788,
        "infer_params": 170788,
        "backbone_params": 56432,
        "exp_cell_mse": 0.0006269,
        "exp_pt_mape": 1.9076,
        "exp_macro_mse": 0.0005260,
    },
    "A3": {
        "display_name": "CNN + Physics (A3)",
        "rel_dir": "runs/phase_core_ablation",
        "prefix": "A3",
        "total_params": 175626,
        "infer_params": 170372,
        "backbone_params": 56016,
        "exp_cell_mse": 0.0006034,
        "exp_pt_mape": 1.8869,
        "exp_macro_mse": 0.0005195,
    },
    "A6": {
        "display_name": "Transformer + Physics (A6, 56K)",
        "rel_dir": "runs/phase_core_ablation",
        "prefix": "A6",
        "total_params": 176234,
        "infer_params": 170980,
        "backbone_params": 56624,
        "exp_cell_mse": 0.0007073,
        "exp_pt_mape": 2.0330,
        "exp_macro_mse": 0.0005790,
    },
    "A8": {
        "display_name": "w/o RC & w/o Physics (A8)",
        "rel_dir": "runs/phase_core_ablation_ii",
        "prefix": "A8",
        "total_params": 170788,
        "infer_params": 170788,
        "backbone_params": 56432,
        "exp_cell_mse": 0.0006156,
        "exp_pt_mape": 1.9295,
        "exp_macro_mse": 0.0005448,
    },
    "LiPM_TrainOnly": {
        "display_name": "LiPM-TrainOnly (5.51M)",
        "rel_dir": "runs/phase_baseline_pinn_lipm",
        "prefix": "LiPM_TrainOnly",
        "total_params": 5510311,
        "infer_params": 5510311,
        "backbone_params": 5510311,
        "exp_cell_mse": 0.0007210,
        "exp_pt_mape": 2.2312,
        "exp_macro_mse": 0.0006714,
    },
}


def _compute_train_only_abs_v_stats(tr_dev: Dict[str, torch.Tensor]) -> Tuple[float, float]:
    """Compute raw absolute voltage V = eta + U_init mean & std STRICTLY on Train_578 valid points."""
    assert bool(tr_dev["u_init_valid"].all().item()), "Expected all Train_578 cells to have u_init_valid=True!"
    x9 = tr_dev["x9"]         # [578, 100, 192, 9]
    st = tr_dev["step_id"]    # [578, 100, 192]
    cv = tr_dev["cyc_valid"]  # [578, 100]
    vm = cv.unsqueeze(-1) & (st < 3)
    v_raw = x9[..., 1].float() + x9[..., 4].float()
    vals = v_raw[vm]
    v_mean = float(vals.mean().item())
    v_std = float(vals.std().clamp_min(1e-6).item())
    return v_mean, v_std


def _compute_train_only_mean_future_soh(bundle: Dict[str, Any]) -> float:
    """Compute global Train_578 mean valid future SOH across S in {10,25,50,100} (for G6 bias init)."""
    tr = bundle["train"]
    y = tr["soh_target"].numpy().astype(np.float64)
    lv = tr["soh_label_valid"].numpy().astype(bool)
    vals = []
    for S in PREFIX_GRID:
        m = lv[:, S:]
        vals.append(y[:, S:][m])
    return float(np.mean(np.concatenate(vals)))


def _apply_g1_abs_voltage_transform(
    bt: Dict[str, torch.Tensor],
    sp_dev: Dict[str, torch.Tensor],
    ci: torch.Tensor,
    s_max: int,
    v_mean: float,
    v_std: float,
) -> Dict[str, torch.Tensor]:
    """G1: Replace ch 1 (eta) with Train_578 z-scored absolute V = eta + U_init; zero ch 4 (U_init) & ch 13 (eta_flag)."""
    x9_raw = sp_dev["x9"][ci, :s_max].float()
    valid_m = bt["step_id"] < 3
    v_raw = x9_raw[:, :, :, 1] + x9_raw[:, :, :, 4]
    v_norm = torch.where(valid_m, (v_raw - v_mean) / v_std, 0.0)
    pt_new = bt["pt_in"].clone()
    pt_new[:, :, :, 1] = v_norm
    pt_new[:, :, :, 4] = 0.0   # Strictly zero U_init so network cannot reconstruct eta = V - U_init
    pt_new[:, :, :, 13] = 0.0  # Strictly zero eta_flag
    out = dict(bt)
    out["pt_in"] = pt_new
    return out


def _build_param_groups_safe(model: ArchAttributionNet) -> List[Dict[str, Any]]:
    """Exact same AdamW WD grouping as A0 (WD=0 for Mamba specials/Norms/biases, WD=0.05 main, WD=0.10 b3_head.weight)."""
    wd_zero, wd_main, wd_b3 = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "b3_head.weight":
            wd_b3.append(p)
        elif (
            p.ndim <= 1
            or name.endswith(".bias")
            or any(tok in name for tok in ("norm", "Norm", "A_log", ".D", "dt_bias"))
        ):
            wd_zero.append(p)
        else:
            wd_main.append(p)
    return [
        {"params": wd_zero, "weight_decay": 0.0},
        {"params": wd_main, "weight_decay": WD_MAIN},
        {"params": wd_b3, "weight_decay": WD_B3},
    ]


def _load_and_verify_references(
    base_root: Path,
    data: Dict[str, Any],
) -> Tuple[Dict[str, Dict[int, np.ndarray]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Read-only load & SHA256 + exact metric parity verification of A0, A1, A3, A6, A8, LiPM-TrainOnly."""
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ref_preds: Dict[str, Dict[int, np.ndarray]] = {}
    ref_evals: Dict[str, Dict[str, Any]] = {}
    ref_receipts: Dict[str, Any] = {}

    for key, spec in REF_LEDGER.items():
        preds_k: Dict[int, np.ndarray] = {}
        files_k: Dict[str, Any] = {}
        for sd in SEEDS:
            p = base_root / spec["rel_dir"] / f"{spec['prefix']}_s{sd}_val_{va_tag}.npz"
            assert p.exists(), f"Missing reference prediction file: {p}"
            sha = _sha256_file(p)
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            assert arr.shape == (len(va_sp["file_name"]), len(PREFIX_GRID), MAX_TARGET_LEN)
            preds_k[sd] = arr
            files_k[f"s{sd}"] = {"path": str(p), "sha256": sha}

        ev = evaluate_predictions_full(preds_k, va_sp, anchor_va)
        c_mse = float(ev["pooled_mean"]["overall"]["cell_change_mse"])
        pt_mape = float(ev["pooled_mean"]["overall"]["point_mape_pct"])
        m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
        macro_m = 0.5 * (m42 + m24)

        assert abs(c_mse - spec["exp_cell_mse"]) < 2e-6, f"{key} CellMSE {c_mse:.7f} != {spec['exp_cell_mse']}"
        assert abs(pt_mape - spec["exp_pt_mape"]) < 0.005, f"{key} PtMAPE {pt_mape:.4f} != {spec['exp_pt_mape']}"
        assert abs(macro_m - spec["exp_macro_mse"]) < 2e-6, f"{key} MacroMSE {macro_m:.7f} != {spec['exp_macro_mse']}"

        ref_preds[key] = preds_k
        ref_evals[key] = ev
        ref_receipts[key] = {
            "display_name": spec["display_name"],
            "reused_zero_retrain": True,
            "files": files_k,
            "verified_cell_chg_mse": round(c_mse, 7),
            "verified_point_mape_pct": round(pt_mape, 4),
            "verified_macro_ds_mse": round(macro_m, 7),
        }
        print(
            f"  [REF VERIFY PASS] {key:14s} | CellChgMSE={c_mse:.7f} | PtMAPE={pt_mape:.4f}% | MacroDS={macro_m:.7f}",
            flush=True,
        )
    return ref_preds, ref_evals, ref_receipts


def _eval_g_variant(
    model: ArchAttributionNet,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_interp_dev: torch.Tensor,
    anchor_np: np.ndarray,
    device: torch.device,
    *,
    v_mean: float = 0.0,
    v_std: float = 1.0,
    eval_aux: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[float]]:
    """Evaluate variant on split. Returns (delta_pred_for_evaluator, raw_soh_pred_if_unanchored, aux_rmse_mv)."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    out_traj = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    chunk_ev = 64

    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S)
                if model.use_abs_voltage:
                    bt = _apply_g1_abs_voltage_transform(bt, sp_dev, ci, S, v_mean, v_std)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                )
                out_traj[st_i:ed_i, si_i, :] = (kn @ M_interp_dev).cpu().numpy().astype(np.float32)

    if model.use_anchoring:
        delta_pred = out_traj
        raw_soh_pred = None
    else:
        # G6 predicted absolute SOH directly without ever seeing anchor_np.
        # Convert strictly at evaluator interface so anchor_np + delta_pred == raw_soh_pred identically.
        raw_soh_pred = out_traj
        delta_pred = (raw_soh_pred - anchor_np[:, :, None].astype(np.float32)).astype(np.float32)
        assert float(np.max(np.abs((delta_pred + anchor_np[:, :, None].astype(np.float32)) - raw_soh_pred))) < 1e-5

    aux_rmse_mv: Optional[float] = None
    if eval_aux and model.use_aux:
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
    return delta_pred, raw_soh_pred, aux_rmse_mv


def _measure_single_sample_latency_ms(
    model: ArchAttributionNet,
    ev_dev: Dict[str, torch.Tensor],
    ev_macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_interp_dev: torch.Tensor,
    device: torch.device,
    *,
    v_mean: float = 0.0,
    v_std: float = 1.0,
    n_warmup: int = 5,
    n_runs: int = 25,
) -> float:
    """Measure single-sample inference latency (ms/sample) at S=100."""
    model.eval()
    ci = torch.tensor([0], dtype=torch.long, device=device)
    si_v = torch.tensor([3], dtype=torch.long, device=device)
    s_len = torch.tensor([PREFIX_LEN], dtype=torch.long, device=device)
    bt = _build_batch_tensors(ev_dev, ev_macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
    if model.use_abs_voltage:
        bt = _apply_g1_abs_voltage_transform(bt, ev_dev, ci, PREFIX_LEN, v_mean, v_std)
    with torch.no_grad():
        for _ in range(n_warmup):
            kn, _ = model.forward_b3_knots(
                bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
            )
            _ = kn @ M_interp_dev
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            kn, _ = model.forward_b3_knots(
                bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
            )
            _ = kn @ M_interp_dev
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(n_runs)
    return round(float(elapsed_ms), 3)


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)

    print("\n=== PRECHECK 1: Verify Read-Only Historical References (A0, A1, A3, A6, A8, LiPM-TrainOnly) ===", flush=True)
    _, _, ref_receipts = _load_and_verify_references(base_root, data)

    tr_dev = data["tr_dev"]
    assert bool(tr_dev["u_init_valid"].all().item()) and bool(data["ev_dev"]["u_init_valid"].all().item())
    v_mean, v_std = _compute_train_only_abs_v_stats(tr_dev)
    g6_bias = _compute_train_only_mean_future_soh(data["bundle"])
    print(f"\n[Train_578-ONLY Stats] G1 raw V: mean={v_mean:.6f} V, std={v_std:.6f} V | G6 mean future SOH={g6_bias:.6f}", flush=True)

    M_unanc_np = build_unanchored_b3_interp_matrix_fp64()
    M_unanc_dev = torch.from_numpy(M_unanc_np.astype(np.float32)).to(device)
    gram_unanc = precompute_cell_prefix_gram(
        data["bundle"], torch.zeros_like(torch.from_numpy(data["anchor_tr"]).float()), M_unanc_dev, device
    )

    tr_macro_dev, stats_dev = data["tr_macro_dev"], data["stats_dev"]
    gram_anc = data["gram_dev"]

    ci_b = torch.arange(8, dtype=torch.long, device=device)
    si_b = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_b = torch.tensor([PREFIX_GRID[int(k)] for k in si_b.cpu()], dtype=torch.long, device=device)
    s_max_b = int(s_b.max().item())
    bt_tr = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, s_max_b)
    cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
    act_b, act_c = torch.nonzero(bt_tr["cyc_valid"] & (cyc_idx <= s_b.view(-1, 1)), as_tuple=True)

    print("\n=== PRECHECK 2: Hard Unit Assertions on All 8 Variants (G1-G8) ===", flush=True)
    gate_results: Dict[str, Any] = {}
    for var in G_VARIANTS:
        set_strict_fp32_determinism()
        model = build_arch_attribution_model(var, 42, device, g6_init_bias=g6_bias)
        tr_p, inf_p = count_train_and_infer_params(model)
        bb_p = model.backbone_param_count()

        if var == "G7":
            rel_bb = abs(bb_p - 56432) / 56432.0 * 100.0
            assert rel_bb <= 2.0, f"G7 backbone params {bb_p} outside 56,432 +/- 2% ({rel_bb:.2f}%)"
        if var == "G8":
            assert 95000 <= bb_p <= 105000, f"G8 backbone params {bb_p} unexpected (expected ~100K)"

        bt_use = _apply_g1_abs_voltage_transform(bt_tr, tr_dev, ci_b, s_max_b, v_mean, v_std) if model.use_abs_voltage else bt_tr
        gram_use = gram_anc if model.use_anchoring else gram_unanc

        # 1. Forward + backward + finite grad check
        model.train()
        model.zero_grad()
        kn, _ = model.forward_b3_knots(
            bt_use["pt_in"], bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
            bt_use["bypass"], bt_use["cyc_valid"], bt_use["x_macro"], s_b,
        )
        assert torch.isfinite(kn).all(), f"{var} non-finite knots!"
        l_soh = _compute_soh_loss(kn, gram_use, ci_b, si_b)
        assert torch.isfinite(l_soh), f"{var} non-finite SOH loss!"
        l_soh.backward()
        gn_main = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
        assert math.isfinite(gn_main) and gn_main > 0.0, f"{var} bad main grad norm: {gn_main}"

        aux_gn = 0.0
        n_sup = 0
        if model.use_aux:
            model.zero_grad()
            ao = _run_aux_packed(model, bt_use, act_b, act_c)
            n_sup = int(ao["n_sup_pts"].item())
            assert n_sup > 0, f"{var} zero aux sup pts"
            ao["loss_aux"].backward()
            aux_gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
            assert math.isfinite(aux_gn) and aux_gn > 0.0, f"{var} bad aux grad norm"
        else:
            assert model.aux_r_head is None and model.aux_eps_head is None

        # 2. Padding isolation & prefix causality
        model.eval()
        with torch.no_grad():
            ko, _ = model.forward_b3_knots(
                bt_use["pt_in"], bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
                bt_use["bypass"], bt_use["cyc_valid"], bt_use["x_macro"], s_b,
            )
            pt_p = bt_use["pt_in"].clone()
            pad_m = bt_use["step_id"] >= 3
            if pad_m.any():
                pt_p[pad_m] = 123.456
            kp, _ = model.forward_b3_knots(
                pt_p, bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
                bt_use["bypass"], bt_use["cyc_valid"], bt_use["x_macro"], s_b,
            )
            pad_diff = float((ko - kp).abs().max().item())
            assert pad_diff < 1e-5, f"{var} pad leak: {pad_diff}"

            pt_c = bt_use["pt_in"].clone()
            for bi in range(ci_b.shape[0]):
                S_i = int(s_b[bi].item())
                if S_i < pt_c.shape[1]:
                    pt_c[bi, S_i:, :, :] = 99.0
            kc, _ = model.forward_b3_knots(
                pt_c, bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
                bt_use["bypass"], bt_use["cyc_valid"], bt_use["x_macro"], s_b,
            )
            causal_diff = float((ko - kc).abs().max().item())
            assert causal_diff < 1e-6, f"{var} prefix causal leak: {causal_diff}"

        # 3. Variant-specific structural hard assertions
        special_chk: Dict[str, Any] = {}
        with torch.no_grad():
            if var == "G1":
                assert float(bt_use["pt_in"][:, :, :, 4].abs().max().item()) == 0.0
                assert float(bt_use["pt_in"][:, :, :, 13].abs().max().item()) == 0.0
                special_chk["u_init_and_flag_zeroed"] = True
            elif var == "G3":
                # Permuting valid cycles within [0:S] must preserve output
                s_eq = torch.full((8,), 10, dtype=torch.long, device=device)
                k1, _ = model.forward_b3_knots(
                    bt_use["pt_in"][:, :10], bt_use["dt_sec"][:, :10], bt_use["step_id"][:, :10],
                    bt_use["z_raw"][:, :10], bt_use["bypass"][:, :10], bt_use["cyc_valid"][:, :10], bt_use["x_macro"], s_eq
                )
                perm_c = torch.tensor([9, 3, 7, 1, 5, 0, 8, 2, 6, 4], device=device)
                k2, _ = model.forward_b3_knots(
                    bt_use["pt_in"][:, perm_c], bt_use["dt_sec"][:, perm_c], bt_use["step_id"][:, perm_c],
                    bt_use["z_raw"][:, perm_c], bt_use["bypass"][:, perm_c], bt_use["cyc_valid"][:, perm_c], bt_use["x_macro"], s_eq
                )
                g3_perm_diff = float((k1 - k2).abs().max().item())
                assert g3_perm_diff < 1e-5, f"G3 not cycle-permutation invariant: {g3_perm_diff}"
                special_chk["cycle_perm_diff"] = g3_perm_diff
            elif var == "G4":
                xm_p = bt_use["x_macro"].clone()
                xm_p[:, :13] = 999.0
                k4, _ = model.forward_b3_knots(
                    bt_use["pt_in"], bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
                    bt_use["bypass"], bt_use["cyc_valid"], xm_p, s_b
                )
                g4_diff = float((ko - k4).abs().max().item())
                assert g4_diff == 0.0, f"G4 static leak: {g4_diff}"
                special_chk["static_zero_leak_diff"] = g4_diff
            elif var == "G5":
                pt_z = torch.randn_like(bt_use["pt_in"]) * 100.0
                k5, _ = model.forward_b3_knots(
                    pt_z, bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
                    bt_use["bypass"], bt_use["cyc_valid"], bt_use["x_macro"], s_b
                )
                g5_diff = float((ko - k5).abs().max().item())
                assert g5_diff == 0.0, f"G5 waveform leak: {g5_diff}"
                special_chk["waveform_zero_leak_diff"] = g5_diff
            elif var == "G6":
                xm_p = bt_use["x_macro"].clone()
                xm_p[:, 14:17] = -77.7
                k6, _ = model.forward_b3_knots(
                    bt_use["pt_in"], bt_use["dt_sec"], bt_use["step_id"], bt_use["z_raw"],
                    bt_use["bypass"], bt_use["cyc_valid"], xm_p, s_b
                )
                g6_diff = float((ko - k6).abs().max().item())
                assert g6_diff == 0.0, f"G6 anchor col leak: {g6_diff}"
                assert kn.shape[1] == 37
                special_chk["anchor_col_zero_leak_diff"] = g6_diff
                special_chk["unanchored_spline_sum_err"] = float(np.max(np.abs(M_unanc_np.sum(axis=0) - 1.0)))
            elif var == "G7":
                # Strictly pointwise: perturbing token t=0 must cause 0.0 diff at all t >= 1
                x_syn = torch.randn(4, 64, 64, device=device)
                vm_syn = torch.ones(4, 64, dtype=torch.bool, device=device)
                dt_syn = torch.ones(4, 64, device=device)
                y1 = model.cycle_backbone(x_syn, vm_syn, dt_syn)
                x_syn2 = x_syn.clone()
                x_syn2[:, 0, :] += 50.0
                y2 = model.cycle_backbone(x_syn2, vm_syn, dt_syn)
                ptw_diff = float((y1[:, 1:, :] - y2[:, 1:, :]).abs().max().item())
                assert ptw_diff == 0.0, f"G7 cross-token interaction leak: {ptw_diff}"
                special_chk["pointwise_cross_tok_diff"] = ptw_diff
            elif var == "G8":
                # Strictly causal within cycle + safe all-pad handling
                x_syn = torch.randn(4, 64, 64, device=device)
                vm_syn = torch.ones(4, 64, dtype=torch.bool, device=device)
                vm_syn[1, 30:] = False
                vm_syn[3, :] = False  # all-pad row safety test!
                dt_syn = torch.ones(4, 64, device=device)
                y1 = model.cycle_backbone(x_syn, vm_syn, dt_syn)
                assert torch.isfinite(y1).all(), "G8 NaN/Inf on all-pad row!"
                assert float(y1[3].abs().max().item()) == 0.0, "G8 all-pad row not zero!"
                x_syn2 = x_syn.clone()
                x_syn2[:, 21:, :] += 50.0
                y2 = model.cycle_backbone(x_syn2, vm_syn, dt_syn)
                intra_causal_diff = float((y1[0, :21, :] - y2[0, :21, :]).abs().max().item())
                assert intra_causal_diff < 1e-5, f"G8 within-cycle future leak: {intra_causal_diff}"
                special_chk["intra_cycle_causal_diff"] = intra_causal_diff
                special_chk["all_pad_finite_zero"] = True

        gate_results[var] = {
            "display_name": G_SPECS[var]["display_name"],
            "train_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": bb_p,
            "use_aux": model.use_aux,
            "main_grad_norm": round(gn_main, 6),
            "aux_grad_norm": round(aux_gn, 6),
            "aux_n_sup_pts": n_sup,
            "pad_diff": pad_diff,
            "prefix_causal_diff": causal_diff,
            "special_check": special_chk,
            "status": "PASS",
        }
        print(
            f"  [GATE PASS] {var:3s} ({G_SPECS[var]['display_name']:33s}) | tot={tr_p:7,d} inf={inf_p:7,d} bb={bb_p:6,d} | "
            f"aux={str(model.use_aux):5s} | gn={gn_main:.4f} | pad={pad_diff:.1e} causal={causal_diff:.1e}",
            flush=True,
        )

    write_strict_json(out_dir / "arch_attribution_precheck.json", {
        "experiment": "Phase Arch-Attribution Precheck (G1-G8)",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "g1_train_abs_v_mean_V": round(v_mean, 6),
        "g1_train_abs_v_std_V": round(v_std, 6),
        "g6_train_mean_future_soh": round(g6_bias, 6),
        "verified_references": ref_receipts,
        "gates": gate_results,
    })
    print(f"\n[PRECHECK_DONE] All references verified & all G1..G8 hard gates passed!", flush=True)


def run_train_variant(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    var = args.variant
    assert var in G_VARIANTS, f"Invalid variant {var}"
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]

    v_mean, v_std = _compute_train_only_abs_v_stats(tr_dev)
    g6_bias = _compute_train_only_mean_future_soh(data["bundle"])

    if G_SPECS[var]["use_anchoring"]:
        M_interp_dev = data["M_B3_dev"]
        gram = data["gram_dev"]
    else:
        M_unanc_np = build_unanchored_b3_interp_matrix_fp64()
        M_interp_dev = torch.from_numpy(M_unanc_np.astype(np.float32)).to(device)
        gram = precompute_cell_prefix_gram(
            data["bundle"], torch.zeros_like(torch.from_numpy(data["anchor_tr"]).float()), M_interp_dev, device
        )

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        ckpt_path = runs_dir / f"{var}_s{sd}_ckpt.pt"
        pred_path = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
        log_path = runs_dir / f"{var}_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] {var} s={sd} already exists.", flush=True)
            continue

        print(f"\n=== Training {var} ({G_SPECS[var]['display_name']}) seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
        set_strict_fp32_determinism()
        torch.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)

        model = build_arch_attribution_model(var, sd, device, g6_init_bias=g6_bias)
        tr_p, inf_p = count_train_and_infer_params(model)
        bb_p = model.backbone_param_count()

        opt = torch.optim.AdamW(_build_param_groups_safe(model), lr=LR)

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
        aux_grad_norms: List[float] = []
        epoch_logs: List[Dict[str, Any]] = []
        last_soh, last_aux = float("nan"), 0.0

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
                if model.use_abs_voltage:
                    bt = _apply_g1_abs_voltage_transform(bt, tr_dev, ci, s_max_b, v_mean, v_std)

                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
                )
                l_soh = _compute_soh_loss(kn, gram, ci, si)
                last_soh = float(l_soh.detach().item())
                l_soh.backward()

                if model.use_aux:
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
                    aux_grad_norms.append(cap_scale * na)
                    for p, gm, ga in zip(enc_params, g_main, g_aux):
                        p.grad = gm + cap_scale * ga

                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                sched.step()

            if ep in (5, 30, 60):
                if model.use_aux:
                    _, _, tr_rmse = _eval_g_variant(
                        model, tr_dev, tr_macro_dev, stats_dev, M_interp_dev, data["anchor_tr"], device,
                        v_mean=v_mean, v_std=v_std, eval_aux=True,
                    )
                    _, _, va_rmse = _eval_g_variant(
                        model, ev_dev, ev_macro_dev, stats_dev, M_interp_dev, anchor_va, device,
                        v_mean=v_mean, v_std=v_std, eval_aux=True,
                    )
                    r_arr = np.asarray(aux_ratios, dtype=np.float64)
                    epoch_logs.append({
                        "epoch": ep,
                        "train_v_rmse_mv": round(float(tr_rmse or float("nan")), 3),
                        "val_v_rmse_mv": round(float(va_rmse or float("nan")), 3),
                        "aux_main_grad_ratio_mean": round(float(np.mean(r_arr)), 4),
                        "last_soh_loss": round(last_soh, 6),
                        "last_aux_loss": round(last_aux, 6),
                    })
                    print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f} tr_vRMSE={tr_rmse:.2f}mV va_vRMSE={va_rmse:.2f}mV", flush=True)
                else:
                    epoch_logs.append({"epoch": ep, "last_soh_loss": round(last_soh, 6), "last_aux_loss": 0.0})
                    print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f} (no aux)", flush=True)

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        # Final fixed-epoch evaluation (ZERO VAL early stopping)
        torch.cuda.synchronize(device)
        t_inf = time.perf_counter()
        deltas_val, raw_soh_val, val_v_rmse_mv = _eval_g_variant(
            model, ev_dev, ev_macro_dev, stats_dev, M_interp_dev, anchor_va, device,
            v_mean=v_mean, v_std=v_std, eval_aux=model.use_aux,
        )
        torch.cuda.synchronize(device)
        val_infer_ms = (time.perf_counter() - t_inf) * 1000.0
        single_sample_ms = _measure_single_sample_latency_ms(
            model, ev_dev, ev_macro_dev, stats_dev, M_interp_dev, device, v_mean=v_mean, v_std=v_std
        )

        ev_sd = evaluate_predictions_full({42: deltas_val, 2024: deltas_val}, va_sp, anchor_va)
        ov = ev_sd["pooled_by_seed"][42]["overall"]
        mds = summarize_dataset_equal(ev_sd["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]

        torch.save({
            "variant": var,
            "seed": sd,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "g1_v_mean": v_mean,
            "g1_v_std": v_std,
            "g6_init_bias": g6_bias,
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "test_accessed": False,
        }, ckpt_path)
        if raw_soh_val is not None:
            np.savez_compressed(pred_path, delta_pred=deltas_val, raw_soh_pred=raw_soh_val)
        else:
            np.savez_compressed(pred_path, delta_pred=deltas_val)

        write_strict_json(log_path, {
            "variant": var,
            "display_name": G_SPECS[var]["display_name"],
            "seed": sd,
            "total_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": bb_p,
            "use_aux": model.use_aux,
            "use_anchoring": model.use_anchoring,
            "epochs": EPOCHS,
            "steps": total_steps,
            "warmup_frac": WARMUP_FRAC,
            "batch_size": BATCH_SIZE,
            "train_sec": round(train_sec, 2),
            "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_total_ms": round(val_infer_ms, 2),
            "single_sample_infer_ms": single_sample_ms,
            "val_v_rmse_mv": round(float(val_v_rmse_mv), 3) if val_v_rmse_mv is not None else None,
            "aux_main_grad_ratio_mean": round(float(np.mean(aux_ratios)), 4) if aux_ratios else 0.0,
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False,
            "epoch_logs": epoch_logs,
        })
        print(
            f"  [DONE {var} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | PtMAPE={ov['point_mape_pct']:.4f}% | "
            f"MacroDS={mds:.7f} | 1-sample={single_sample_ms:.2f}ms | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB",
            flush=True,
        )


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = np.asarray(list(va_sp["dataset"]))
    ds_names = sorted(set(ds_va.tolist()))

    print("\n=== EVALUATE: Loading Read-Only References + Trained G1..G8 ({42, 2024}) ===", flush=True)
    all_preds, all_evals, ref_receipts = _load_and_verify_references(base_root, data)

    # Also measure single-sample latency for A0, A3, A6 read-only from saved checkpoints if present (or note from logs)
    meta_map: Dict[str, Dict[str, Any]] = {}
    for k, spec in REF_LEDGER.items():
        meta_map[k] = {
            "category": "Reference",
            "display_name": spec["display_name"],
            "total_params": spec["total_params"],
            "infer_params": spec["infer_params"],
            "backbone_params": spec["backbone_params"],
            "train_sec_mean": None,
            "peak_vram_gb": None,
            "single_sample_ms": None,
            "val_v_rmse_mv": None,
        }

    # Measure single-sample latency of A0 from checkpoint for fair latency column
    a0_ckpt_p = base_root / "runs/phase_electrossm_lite/ElectroSSM-Lite_s42_ckpt.pt"
    if a0_ckpt_p.exists() and device.type == "cuda":
        from scripts.phase_electrossm_lite.electrossm_lite_models import ElectroSSMLiteNet
        m_a0 = ElectroSSMLiteNet("ElectroSSM-Lite").to(device)
        m_a0.load_state_dict(torch.load(a0_ckpt_p, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        m_a0.eval()
        ci = torch.tensor([0], dtype=torch.long, device=device)
        si_v = torch.tensor([3], dtype=torch.long, device=device)
        s_len = torch.tensor([PREFIX_LEN], dtype=torch.long, device=device)
        bt = _build_batch_tensors(data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], ci, si_v, PREFIX_LEN)
        with torch.no_grad():
            for _ in range(5):
                kn, _ = m_a0.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len)
                _ = kn @ data["M_B3_dev"]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(25):
                kn, _ = m_a0.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len)
                _ = kn @ data["M_B3_dev"]
            torch.cuda.synchronize(device)
            meta_map["A0"]["single_sample_ms"] = round((time.perf_counter() - t0) * 1000.0 / 25.0, 3)

    # Load G1..G8 trained runs
    g_receipts: Dict[str, Any] = {}
    for var in G_VARIANTS:
        preds_v: Dict[int, np.ndarray] = {}
        logs_v: List[Dict[str, Any]] = []
        files_v: Dict[str, Any] = {}
        for sd in SEEDS:
            pp = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
            lp = runs_dir / f"{var}_s{sd}_train_log.json"
            assert pp.exists() and lp.exists(), f"Missing trained artifact for {var} s={sd}: {pp}"
            preds_v[sd] = np.load(pp, allow_pickle=False)["delta_pred"].astype(np.float32)
            lg = json.loads(lp.read_text(encoding="utf-8"))
            logs_v.append(lg)
            files_v[f"s{sd}"] = {
                "pred_path": str(pp),
                "pred_sha256": _sha256_file(pp),
                "ckpt_path": lg["ckpt_path"],
                "ckpt_sha256": lg["ckpt_sha256"],
            }
        all_preds[var] = preds_v
        all_evals[var] = evaluate_predictions_full(preds_v, va_sp, anchor_va)
        meta_map[var] = {
            "category": "Attribution",
            "display_name": G_SPECS[var]["display_name"],
            "total_params": int(logs_v[0]["total_params"]),
            "infer_params": int(logs_v[0]["infer_params"]),
            "backbone_params": int(logs_v[0]["backbone_params"]),
            "train_sec_mean": round(float(np.mean([l["train_sec"] for l in logs_v])), 2),
            "peak_vram_gb": round(float(np.max([l["train_peak_vram_gb"] for l in logs_v])), 3),
            "single_sample_ms": round(float(np.mean([l["single_sample_infer_ms"] for l in logs_v])), 3),
            "val_v_rmse_mv": round(float(np.mean([l["val_v_rmse_mv"] for l in logs_v])), 3) if logs_v[0]["val_v_rmse_mv"] is not None else None,
        }
        g_receipts[var] = {
            "display_name": G_SPECS[var]["display_name"],
            "total_params": meta_map[var]["total_params"],
            "infer_params": meta_map[var]["infer_params"],
            "backbone_params": meta_map[var]["backbone_params"],
            "single_sample_ms": meta_map[var]["single_sample_ms"],
            "files": files_v,
        }

    # Exact A0 & LiPM-TrainOnly anchors
    ev_a0 = all_evals["A0"]
    ev_lipm = all_evals["LiPM_TrainOnly"]
    ev_a1 = all_evals["A1"]
    a0_mse = float(ev_a0["pooled_mean"]["overall"]["cell_change_mse"])
    lipm_mse = float(ev_lipm["pooled_mean"]["overall"]["cell_change_mse"])
    lead_over_lipm = lipm_mse - a0_mse
    assert lead_over_lipm > 0.0

    order_all = ["A0", "A1", "A3", "A6", "A8", "LiPM_TrainOnly"] + list(G_VARIANTS)

    summary_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []
    domain_rows: List[Dict[str, Any]] = []
    prefix_rows: List[Dict[str, Any]] = []

    for key in order_all:
        ev = all_evals[key]
        ov = ev["pooled_mean"]["overall"]
        ov42 = ev["pooled_by_seed"][42]["overall"]
        ov24 = ev["pooled_by_seed"][2024]["overall"]
        m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
        macro_m = 0.5 * (m42 + m24)
        c_mse = float(ov["cell_change_mse"])
        mae_pt = float(ev["mae_mean"]["point_mae"])

        # Non-Stanford 6-domain cell-equal mean
        vec, mv = _extract_exact_cell_change_mse_vec(ev)
        ns6_mask = mv & (ds_va != "Stanford_2")
        st_mask = mv & (ds_va == "Stanford_2")
        ns6_mse = float(np.mean(vec[ns6_mask]))
        st_mse = float(np.mean(vec[st_mask]))

        delta_a0 = c_mse - a0_mse
        rel_vs_a0_pct = 100.0 * delta_a0 / a0_mse  # positive = worse than A0
        evap_pct = 100.0 * delta_a0 / lead_over_lipm

        delta_lipm = c_mse - lipm_mse
        rel_vs_lipm_pct = 100.0 * delta_lipm / lipm_mse  # negative = better than LiPM

        # Paired Cluster Bootstrap vs A0 and vs LiPM-TrainOnly
        if key != "A0":
            b_a0 = _bootstrap_row(f"{key} vs A0", ev_a0, ev, ac_va)
            # Note: _bootstrap_row defines rel_imp_pct = (ref - cand) / ref * 100 (positive = cand better than ref)
            # We also store degradation_pct = (cand - ref) / ref * 100 = -rel_imp_pct for clarity
            boot_rows.append(b_a0)
            a0_ci_lo_deg = -b_a0["ci95_rel_hi_pct"]
            a0_ci_hi_deg = -b_a0["ci95_rel_lo_pct"]
        else:
            a0_ci_lo_deg, a0_ci_hi_deg = 0.0, 0.0

        if key != "LiPM_TrainOnly":
            b_lipm = _bootstrap_row(f"{key} vs LiPM_TrainOnly", ev_lipm, ev, ac_va)
            boot_rows.append(b_lipm)
            lipm_ci_lo_vs = -b_lipm["ci95_rel_hi_pct"]
            lipm_ci_hi_vs = -b_lipm["ci95_rel_lo_pct"]
        else:
            lipm_ci_lo_vs, lipm_ci_hi_vs = 0.0, 0.0

        if key == "G1":
            boot_rows.append(_bootstrap_row("G1 vs A1 (no-aux controlled)", ev_a1, ev, ac_va))
        if key == "G8":
            boot_rows.append(_bootstrap_row("G8 vs A6 (4x Causal vs 56K BiDir)", all_evals["A6"], ev, ac_va))
            boot_rows.append(_bootstrap_row("G8 vs A3 (4x Causal Tfmr vs CNN)", all_evals["A3"], ev, ac_va))
        if key == "G7":
            boot_rows.append(_bootstrap_row("G7 vs A6 (Pointwise MLP vs 56K Tfmr)", all_evals["A6"], ev, ac_va))

        summary_rows.append({
            "key": key,
            "category": meta_map[key]["category"],
            "display_name": meta_map[key]["display_name"],
            "total_params": meta_map[key]["total_params"],
            "infer_params": meta_map[key]["infer_params"],
            "backbone_params": meta_map[key]["backbone_params"],
            "cell_chg_mse_x1e6": round(c_mse * 1e6, 2),
            "s42_cell_mse_x1e6": round(float(ov42["cell_change_mse"]) * 1e6, 2),
            "s2024_cell_mse_x1e6": round(float(ov24["cell_change_mse"]) * 1e6, 2),
            "point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "cell_mape_pct": round(float(ov["cell_mape_pct"]), 4),
            "point_mae": round(mae_pt, 5),
            "macro_ds_mse_x1e6": round(macro_m * 1e6, 2),
            "non_stanford_6_mse_x1e6": round(ns6_mse * 1e6, 2),
            "stanford_2_mse_x1e6": round(st_mse * 1e6, 2),
            "delta_vs_a0_x1e6": round(delta_a0 * 1e6, 2),
            "rel_change_vs_a0_pct": round(rel_vs_a0_pct, 2),
            "ci95_vs_a0_lo_pct": round(a0_ci_lo_deg, 2),
            "ci95_vs_a0_hi_pct": round(a0_ci_hi_deg, 2),
            "evaporate_lipm_lead_pct": round(evap_pct, 1),
            "delta_vs_lipm_x1e6": round(delta_lipm * 1e6, 2),
            "rel_change_vs_lipm_pct": round(rel_vs_lipm_pct, 2),
            "ci95_vs_lipm_lo_pct": round(lipm_ci_lo_vs, 2),
            "ci95_vs_lipm_hi_pct": round(lipm_ci_hi_vs, 2),
            "val_v_rmse_mv": meta_map[key]["val_v_rmse_mv"],
            "train_sec_mean": meta_map[key]["train_sec_mean"],
            "peak_vram_gb": meta_map[key]["peak_vram_gb"],
            "single_sample_ms": meta_map[key]["single_sample_ms"],
        })

        # Per-domain rows (7 domains + NON_STANFORD_6 + ALL_7_DOMAINS)
        a0_vec, a0_mv = _extract_exact_cell_change_mse_vec(ev_a0)
        for ds in ds_names:
            dm = mv & (ds_va == ds)
            dm_val = float(np.mean(vec[dm]))
            a0_dm = float(np.mean(a0_vec[a0_mv & (ds_va == ds)]))
            domain_rows.append({
                "key": key,
                "display_name": meta_map[key]["display_name"],
                "domain": ds,
                "n_cells": int(dm.sum()),
                "cell_chg_mse_x1e6": round(dm_val * 1e6, 2),
                "delta_vs_a0_x1e6": round((dm_val - a0_dm) * 1e6, 2),
                "rel_change_vs_a0_pct": round(100.0 * (dm_val - a0_dm) / max(a0_dm, 1e-12), 2),
            })
        a0_ns6 = float(np.mean(a0_vec[a0_mv & (ds_va != "Stanford_2")]))
        domain_rows.append({
            "key": key,
            "display_name": meta_map[key]["display_name"],
            "domain": "NON_STANFORD_6",
            "n_cells": int(ns6_mask.sum()),
            "cell_chg_mse_x1e6": round(ns6_mse * 1e6, 2),
            "delta_vs_a0_x1e6": round((ns6_mse - a0_ns6) * 1e6, 2),
            "rel_change_vs_a0_pct": round(100.0 * (ns6_mse - a0_ns6) / max(a0_ns6, 1e-12), 2),
        })
        domain_rows.append({
            "key": key,
            "display_name": meta_map[key]["display_name"],
            "domain": "ALL_7_DOMAINS",
            "n_cells": int(mv.sum()),
            "cell_chg_mse_x1e6": round(c_mse * 1e6, 2),
            "delta_vs_a0_x1e6": round(delta_a0 * 1e6, 2),
            "rel_change_vs_a0_pct": round(rel_vs_a0_pct, 2),
        })

        # Per-prefix rows
        for S in PREFIX_GRID:
            s_ov = ev["by_S_mean"][S]["overall"]
            a0_s = float(ev_a0["by_S_mean"][S]["overall"]["cell_change_mse"])
            s_mse = float(s_ov["cell_change_mse"])
            prefix_rows.append({
                "key": key,
                "display_name": meta_map[key]["display_name"],
                "S": int(S),
                "cell_chg_mse_x1e6": round(s_mse * 1e6, 2),
                "point_mape_pct": round(float(s_ov["point_mape_pct"]), 4),
                "delta_vs_a0_x1e6": round((s_mse - a0_s) * 1e6, 2),
                "rel_change_vs_a0_pct": round(100.0 * (s_mse - a0_s) / max(a0_s, 1e-12), 2),
            })

    _write_csv(out_dir / "arch_attribution_summary.csv", summary_rows)
    _write_csv(out_dir / "arch_attribution_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "arch_attribution_per_domain.csv", domain_rows)
    _write_csv(out_dir / "arch_attribution_per_prefix.csv", prefix_rows)

    v_mean, v_std = _compute_train_only_abs_v_stats(data["tr_dev"])
    g6_bias = _compute_train_only_mean_future_soh(data["bundle"])

    write_strict_json(out_dir / "arch_attribution_receipt.json", {
        "phase": "Phase Arch-Attribution (G1-G8 Dual-Seed Core Architecture Attribution)",
        "test_accessed": False,
        "zero_retrain_references": True,
        "seeds": list(SEEDS),
        "n_bootstrap": N_BOOT,
        "boot_seed": BOOT_SEED,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "cache_sha256": {
            "bundle": _sha256_file(Path(args.bundle)),
            "intramamba_npz": _sha256_file(Path(args.intramamba_npz)),
        },
        "train_only_new_stats": {
            "g1_abs_v_mean_V": round(v_mean, 6),
            "g1_abs_v_std_V": round(v_std, 6),
            "g6_mean_future_soh_init_bias": round(g6_bias, 6),
        },
        "references": ref_receipts,
        "trained_variants": g_receipts,
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in (
                "arch_attribution_summary.csv",
                "arch_attribution_bootstrap.csv",
                "arch_attribution_per_domain.csv",
                "arch_attribution_per_prefix.csv",
            )
        },
    })
    print("\n=== SUMMARY TABLE (Cell Change MSE x1e6) ===", flush=True)
    for r in summary_rows:
        print(
            f"  {r['key']:14s} | MSE={r['cell_chg_mse_x1e6']:7.2f} (s42={r['s42_cell_mse_x1e6']:6.2f}, s24={r['s2024_cell_mse_x1e6']:6.2f}) | "
            f"MAPE={r['point_mape_pct']:.4f}% | Macro={r['macro_ds_mse_x1e6']:6.2f} | NS6={r['non_stanford_6_mse_x1e6']:6.2f} | "
            f"vsA0={r['rel_change_vs_a0_pct']:+6.2f}% | Evap={r['evaporate_lipm_lead_pct']:+6.1f}%",
            flush=True,
        )
    print(f"\n[EVAL_DONE] Saved all CSVs & receipt to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Arch-Attribution (G1-G8)")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--variant", type=str, default="G1")
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_arch_attribution")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_arch_attribution")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[ENV] host={socket.gethostname()} | device={device} ({torch.cuda.get_device_name(device.index or 0)}) | mode={args.mode}", flush=True)
    data = _load_common_data(args, device)

    if args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train_variant(args, data, device)
    elif args.mode == "evaluate":
        run_evaluate(args, data, device)


if __name__ == "__main__":
    main()
