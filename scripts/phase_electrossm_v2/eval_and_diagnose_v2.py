#!/usr/bin/env python3
"""ElectroSSM v2: Complete 5-Seed Evaluation, Shared-Index Paired Cluster Bootstrap & Section 8 Diagnostics.

Outputs to reports/phase_electrossm_v2/:
  - v2_summary.csv                     (A0, B0..B5 5-seed means/SDs + params + compute)
  - v2_per_seed.csv                    (35 runs exact metrics + aux grad/dV logs)
  - v2_per_prefix.csv                  (S in {10, 25, 50, 100})
  - v2_per_domain.csv                  (7 VAL_183 datasets)
  - v2_per_cell_seed.csv               (exact eq_cell_chg_mse per cell x seed + aging_condition_id)
  - v2_paired_bootstrap.csv            (all 9 pre-registered comparisons + interaction I, 10,000 shared resamples)
  - diag_m1_tau_stats.csv              (per-layer/per-head tau distribution, saturation, dt/tau, retention)
  - diag_m1_b4_zero_offset.csv         (frozen B4 zero-offset sensitivity vs intact B4)
  - diag_m2_aux_dv_eval.csv            (VAL_183 dV RMSE by horizon & rest/loaded/mixed: zero-base, intact, history-zeroed)
  - diag_m3_early_cycle_tau_shift.csv  (matched step/z/C-rate early-cycle tau shift stratified by dataset)
  - v2_repro_receipt.json              (all artifact paths & SHA256s, test_accessed=False)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    set_strict_fp32_determinism,
    write_strict_json,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_electrossm_v2.build_causal_aux_cache import HORIZONS_SEC
from scripts.phase_electrossm_v2.electrossm_v2_models import (
    V2_SPECS,
    V2_TRAIN_VARIANTS,
    ElectroSSMv2Net,
)
from scripts.phase_electrossm_v2.run_electrossm_v2 import (
    AUX_CHUNK_SIZE,
    _resolve_hist_paths,
    build_aux_pt_in_from_raw_tensors,
    load_aux_cache,
)
from scripts.phase_intramamba.run_phase_intramamba import _build_batch_tensors

ALL_7_GROUPS: Tuple[str, ...] = ("A0", "B0", "B1", "B2", "B3", "B4", "B5")

DISPLAY_NAMES: Dict[str, str] = {
    "A0": "A0: Historical ElectroSSM-Lite (Old RC Aux)",
    "B0": "B0: Native Mamba2 w/o Aux (=Hist A1)",
    "B1": "B1: 4 Fixed Phys + 4 Native, w/o Aux",
    "B2": "B2: 4 Adaptive Phys + 4 Native, w/o Aux",
    "B3": "B3: Native Mamba2 + Open-Loop dV Aux",
    "B4": "B4: 4 Adaptive Phys + 4 Native + dV Aux (Candidate)",
    "B5": "B5: B4 w/ Uniform Geom-Mean tau0 (92.4s) + dV Aux",
}


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _load_v2_model(var: str, ckpt_path: Path, device: torch.device) -> ElectroSSMv2Net:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = ElectroSSMv2Net(var).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


def _eval_v2_main(
    model: ElectroSSMv2Net,
    ev_dev: Dict[str, torch.Tensor],
    ev_macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    force_zero_tau_offset: bool = False,
) -> np.ndarray:
    model.eval()
    n = ev_dev["x9"].shape[0]
    deltas = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, 64):
                ed_i = min(n, st_i + 64)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                bt = _build_batch_tensors(ev_dev, ev_macro_dev, stats_dev, ci, si_v, S)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    None, bt["cyc_valid"], bt["x_macro"], s_len,
                    force_zero_tau_offset=force_zero_tau_offset,
                )
                deltas[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)
    return deltas


def _forward_aux_history_zeroed(
    model: ElectroSSMv2Net,
    pt_win: torch.Tensor,   # [N, L, 14]
    dt_win: torch.Tensor,   # [N, L]
    st_win: torch.Tensor,   # [N, L]
    is_drv: torch.Tensor,   # [N, L] bool
    tgt_pos: torch.Tensor,  # [N, 3]
) -> torch.Tensor:
    """Section 8 history-zeroing diagnostic: zero cutoff SSM state & conv cache while keeping future I and dt!

    Extracts ONLY driving-segment tokens (is_drv == True), preserving their exact real dt_sec
    (including dt from cutoff to first driving token!) while starting from H = 0 and zero conv cache.
    """
    N, L, D = pt_win.shape
    device = pt_win.device
    # Pack driving-only tokens left-aligned into a tensor of length L_drv_max = 64
    L_d = 64
    pt_d = torch.zeros((N, L_d, D), dtype=pt_win.dtype, device=device)
    dt_d = torch.zeros((N, L_d), dtype=dt_win.dtype, device=device)
    st_d = torch.full((N, L_d), 3, dtype=st_win.dtype, device=device)
    new_tp = torch.zeros_like(tgt_pos, dtype=torch.long)

    # Vectorized index mapping: each row's first driving token is at cut_pos + 1
    # Since driving tokens are contiguous from first_drv to n_valid - 1:
    first_drv = torch.argmax(is_drv.to(torch.int64), dim=1)  # [N]
    for b in range(N):
        fd = int(first_drv[b].item())
        nd = int(is_drv[b].sum().item())
        nd_c = min(nd, L_d)
        if nd_c > 0:
            pt_d[b, :nd_c] = pt_win[b, fd : fd + nd_c]
            dt_d[b, :nd_c] = dt_win[b, fd : fd + nd_c]
            st_d[b, :nd_c] = st_win[b, fd : fd + nd_c]
        new_tp[b] = (tgt_pos[b].long() - fd).clamp(0, L_d - 1)

    # To keep dt_d[:, 0] (elapsed time from t_cut to first driving token) active instead of zeroed by pos-0 guard,
    # prepend 1 zero-input neutral dummy token at pos 0 (which produces H[0] = 0 when input=0, B=0? Wait: conv1d has bias!).
    # Even cleaner: run layer directly with H=0 and conv1d left-zero-padded on pt_d, passing exact dt_d!
    # In HybridPhysMamba2Layer, pos 0 zeroes dt_clean[:, 0]; for exactness on first driving step with H=0,
    # we run a thin copy of the forward that does NOT zero dt_clean[:, 0] when history is zeroed:
    valid_mask = st_d < 3
    m_f = valid_mask.to(pt_d.dtype).unsqueeze(-1)
    h = F.gelu(model.in_norm(model.in_proj(pt_d * m_f))) * m_f

    from einops import rearrange
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    from scripts.phase_electrossm_v2.electrossm_v2_models import _causal_depthwise_conv1d_seg_aware

    last_scan = None
    for li, layer in enumerate(model.cycle_backbone.layers):
        m = valid_mask.to(h.dtype).unsqueeze(-1)
        u = layer.pre_norm(h) * m
        if not layer.is_hybrid:
            m2 = layer.mamba2
            zxbcdt = m2.in_proj(u) * m
            z, xBC, dt_raw = torch.split(zxbcdt, [layer.d_ssm, layer.d_ssm + 2 * layer.d_state, layer.nheads], dim=-1)
            xBC_act = m2.act(_causal_depthwise_conv1d_seg_aware(xBC * m, m2.conv1d.weight, m2.conv1d.bias, None)) * m
            x_ssm, B_ssm, C_ssm = torch.split(xBC_act, [layer.d_ssm, layer.d_state, layer.d_state], dim=-1)
            x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=layer.headdim)
            B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=1)
            C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=1)
            A = -torch.exp(m2.A_log.float())
            y_scan = mamba_chunk_scan_combined(
                x_h, dt_raw * m, A, B_g, C_g, chunk_size=layer.chunk_size,
                D=None, z=None, dt_bias=m2.dt_bias, dt_softplus=True,
            ) * m.unsqueeze(-1)
            D_param, norm_mod, out_proj = m2.D, m2.norm, m2.out_proj
        else:
            zxb = layer.in_proj_zxb(u) * m
            z, xBC = torch.split(zxb, [layer.d_ssm, layer.d_ssm + 2 * layer.d_state], dim=-1)
            dt_raw_nat = layer.in_proj_dt_nat(u) * m
            xBC_act = layer.act(_causal_depthwise_conv1d_seg_aware(xBC * m, layer.conv1d.weight, layer.conv1d.bias, None)) * m
            x_ssm, B_ssm, C_ssm = torch.split(xBC_act, [layer.d_ssm, layer.d_state, layer.d_state], dim=-1)
            x_h = rearrange(x_ssm, "b l (h p) -> b l h p", p=layer.headdim)
            B_g = rearrange(B_ssm, "b l (g n) -> b l g n", g=1)
            C_g = rearrange(C_ssm, "b l (g n) -> b l g n", g=1)
            if layer.is_adaptive and layer.tau_proj is not None:
                tau = layer.tau0.view(1, 1, 4) * torch.exp(math.log(2.0) * torch.tanh(layer.tau_proj(u).float()))
            else:
                tau = layer.tau0.view(1, 1, 4).expand(N, L_d, 4)
            # Keep exact dt_d[:, 0] (real elapsed seconds from cutoff to first driving token!)
            r = (dt_d.float().clamp_min(0.0).unsqueeze(-1) / tau) * valid_mask.float().unsqueeze(-1)
            phi = torch.where(r > 1e-5, -torch.expm1(-r) / r.clamp_min(1e-5), 1.0 - 0.5 * r + (r * r) / 6.0)
            x_scan = torch.cat([x_h[:, :, :4] * phi.unsqueeze(-1).to(x_h.dtype), x_h[:, :, 4:]], dim=2) * m.unsqueeze(-1)
            dt_nat = F.softplus(dt_raw_nat.float() + layer.dt_bias_nat.float().view(1, 1, 4)) * valid_mask.float().unsqueeze(-1)
            dt_scan = torch.cat([r, dt_nat], dim=2).to(x_h.dtype)
            A_all = torch.cat([-torch.ones(4, device=device, dtype=torch.float32), -torch.exp(layer.A_log_nat.float())], dim=0)
            y_scan = mamba_chunk_scan_combined(
                x_scan, dt_scan, A_all, B_g, C_g, chunk_size=layer.chunk_size,
                D=None, z=None, dt_bias=None, dt_softplus=False,
            ) * m.unsqueeze(-1)
            D_param, norm_mod, out_proj = layer.D, layer.norm, layer.out_proj

        D_term = D_param.view(1, 1, layer.nheads, 1) * x_h
        y_flat = rearrange((y_scan + D_term) * m.unsqueeze(-1), "b l h p -> b l (h p)")
        y_normed = norm_mod(y_flat, z * m) if layer.rmsnorm else y_flat * F.silu(z * m)
        h = (h + out_proj(y_normed) * m) * m
        if li == len(model.cycle_backbone.layers) - 1:
            last_scan = rearrange(y_scan, "b l h p -> b l (h p)")

    assert last_scan is not None and model.aux_dyn_head is not None
    idx_exp = new_tp.unsqueeze(-1).expand(-1, -1, last_scan.shape[-1])
    return model.aux_dyn_head(last_scan.gather(1, idx_exp)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="ElectroSSM v2 Evaluation, Paired Bootstrap & Section 8 Diagnostics")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--aux-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/electrossm_v2_aux_cache_notest.npz")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--ca1-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation")
    ap.add_argument("--ca2-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_ii")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_v2")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_v2")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    set_strict_fp32_determinism()
    data = _load_common_data(args, device)
    aux_cache = load_aux_cache(Path(args.aux_npz), data["tr_sha"], data["va_sha"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ev_dev, ev_macro_dev, stats_dev, M_B3_dev = data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])

    # 1. Load & evaluate all 7 groups x 5 seeds = 35 artifacts
    evals: Dict[str, Dict[int, Dict[str, Any]]] = {g: {} for g in ALL_7_GROUPS}
    logs: Dict[str, Dict[int, Dict[str, Any]]] = {g: {} for g in ALL_7_GROUPS}
    receipt: Dict[str, Any] = {}

    for g in ALL_7_GROUPS:
        receipt[g] = {}
        for sd in SEEDS_5:
            if g in ("A0", "B0"):
                pp, cp, lp = _resolve_hist_paths(g, sd, va_tag, Path(args.lite_runs_dir), Path(args.ca1_runs_dir), Path(args.ca2_runs_dir))
            else:
                pp = runs_dir / f"{g}_s{sd}_val_{va_tag}.npz"
                cp = runs_dir / f"{g}_s{sd}_ckpt.pt"
                lp = runs_dir / f"{g}_s{sd}_train_log.json"
            assert pp.exists() and cp.exists(), f"Missing {g} s={sd}: {pp}"
            dp = np.load(pp, allow_pickle=False)["delta_pred"].astype(np.float32)
            evals[g][sd] = _eval_single_seed(dp, va_sp, anchor_va)
            lg = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
            logs[g][sd] = lg
            receipt[g][f"s{sd}"] = {
                "pred_path": str(pp), "pred_sha256": _sha256_file(pp),
                "ckpt_path": str(cp), "ckpt_sha256": _sha256_file(cp),
            }

    valid_chg = evals["A0"][42]["valid_chg"]
    n_valid_cells = int(valid_chg.sum())
    uniq_clusters = np.unique(ac_va[valid_chg])
    n_clusters = int(len(uniq_clusters))
    assert n_valid_cells == 183 and n_clusters == 93, f"Expected 183 cells / 93 clusters, got {n_valid_cells}/{n_clusters}"
    ds_names = sorted(evals["A0"][42]["by_dataset"].keys())

    # 2. Build summary, per-seed, per-prefix, per-domain, per-cell CSVs
    sum_rows, seed_rows, pref_rows, dom_rows, cell_rows = [], [], [], [], []
    print("\n================ ELECTROSSM V2: 5-SEED SUMMARY (VAL_183, 183 cells, 93 clusters) ================", flush=True)
    for g in ALL_7_GROUPS:
        c_mses = [float(evals[g][s]["overall"]["cell_change_mse"]) for s in SEEDS_5]
        p_mses = [float(evals[g][s]["overall"]["point_change_mse"]) for s in SEEDS_5]
        pt_mapes = [float(evals[g][s]["overall"]["point_mape_pct"]) for s in SEEDS_5]
        c_mapes = [float(evals[g][s]["overall"]["cell_mape_pct"]) for s in SEEDS_5]
        pt_maes = [float(evals[g][s]["mae"]["point_mae"]) for s in SEEDS_5]
        macros = [float(evals[g][s]["macro_ds_mse"]) for s in SEEDS_5]

        lgs = [logs[g][s] for s in SEEDS_5]
        if g == "A0":
            tp, ep_p, ip = 176042, 176042, 170788
        else:
            tp = int(V2_SPECS[g]["expected_total_params"])
            ep_p = int(V2_SPECS[g]["expected_eff_params"])
            ip = int(V2_SPECS[g]["expected_infer_params"])
        t_secs = [float(l["train_sec"]) for l in lgs if l.get("train_sec") is not None]
        vrams = [float(l.get("train_peak_vram_gb", l.get("train_peak_vram_mb", 0.0) / 1024.0)) for l in lgs if (l.get("train_peak_vram_gb") or l.get("train_peak_vram_mb"))]
        infs = [float(l.get("val_infer_ms", l.get("val_infer_total_ms", 0.0))) for l in lgs if (l.get("val_infer_ms") or l.get("val_infer_total_ms"))]

        sum_rows.append({
            "group": g, "display_name": DISPLAY_NAMES[g], "n_seeds": 5,
            "total_params": tp, "effective_trainable_params": ep_p, "infer_params": ip,
            "cell_chg_mse_x1e6_mean": round(float(np.mean(c_mses)) * 1e6, 2),
            "cell_chg_mse_x1e6_sd": round(float(np.std(c_mses, ddof=1)) * 1e6, 2),
            "point_chg_mse_x1e6_mean": round(float(np.mean(p_mses)) * 1e6, 2),
            "point_mape_pct_mean": round(float(np.mean(pt_mapes)), 4),
            "cell_mape_pct_mean": round(float(np.mean(c_mapes)), 4),
            "point_mae_mean": round(float(np.mean(pt_maes)), 5),
            "macro_ds_mse_x1e6_mean": round(float(np.mean(macros)) * 1e6, 2),
            "train_sec_mean": round(float(np.mean(t_secs)), 1) if t_secs else "",
            "peak_vram_gb_max": round(float(np.max(vrams)), 3) if vrams else "",
            "val_infer_ms_mean": round(float(np.mean(infs)), 1) if infs else "",
        })
        print(
            f"  {g:3s} | CellMSE={np.mean(c_mses)*1e6:6.2f} ± {np.std(c_mses, ddof=1)*1e6:5.2f} x1e-6 | "
            f"PtMAPE={np.mean(pt_mapes):.4f}% | Macro={np.mean(macros)*1e6:6.2f} | "
            f"params={tp:,}/{ip:,} | t={np.mean(t_secs) if t_secs else 0:.0f}s",
            flush=True,
        )

        for sd in SEEDS_5:
            ev = evals[g][sd]
            lg = logs[g][sd]
            av = lg.get("aux_val_stats") or {}
            seed_rows.append({
                "group": g, "seed": sd,
                "cell_chg_mse_x1e6": round(float(ev["overall"]["cell_change_mse"]) * 1e6, 3),
                "point_chg_mse_x1e6": round(float(ev["overall"]["point_change_mse"]) * 1e6, 3),
                "point_mape_pct": round(float(ev["overall"]["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(ev["overall"]["cell_mape_pct"]), 4),
                "point_mae": round(float(ev["mae"]["point_mae"]), 5),
                "macro_ds_mse_x1e6": round(float(ev["macro_ds_mse"]) * 1e6, 3),
                "train_sec": lg.get("train_sec", ""),
                "peak_vram_gb": lg.get("train_peak_vram_gb", ""),
                "val_infer_ms": lg.get("val_infer_ms", ""),
                "aux_val_dv_rmse_mv": av.get("overall_rmse_mv", ""),
                "grad_cos_mean": lg.get("grad_cos_mean", ""),
                "grad_cos_neg_pct": lg.get("grad_cos_neg_pct", ""),
                "grad_raw_ratio_mean": lg.get("grad_raw_ratio_mean", ""),
                "grad_clip_pct": lg.get("grad_clip_pct", ""),
            })
            for i in range(len(fn_va)):
                cell_rows.append({
                    "group": g, "seed": sd, "cell_idx": i, "dataset": ds_va[i], "file_name": fn_va[i],
                    "aging_condition_id": int(ac_va[i]),
                    "eq_cell_chg_mse": round(float(ev["cell_vec"][i]), 8),
                })

        for S in PREFIX_GRID:
            pref_rows.append({
                "group": g, "S": S,
                "cell_chg_mse_x1e6_mean": round(float(np.mean([evals[g][s]["by_S"][S]["cell_change_mse"] for s in SEEDS_5])) * 1e6, 2),
                "point_mape_pct_mean": round(float(np.mean([evals[g][s]["by_S"][S]["point_mape_pct"] for s in SEEDS_5])), 4),
                "point_mae_mean": round(float(np.mean([evals[g][s]["mae_by_S"][S]["point_mae"] for s in SEEDS_5])), 5),
            })
        for d in ds_names:
            dom_rows.append({
                "group": g, "dataset": d, "n_cells": int(evals[g][42]["by_dataset"][d]["n_cells"]),
                "cell_chg_mse_x1e6_mean": round(float(np.mean([evals[g][s]["by_dataset"][d]["cell_change_mse"] for s in SEEDS_5])) * 1e6, 2),
                "point_mape_pct_mean": round(float(np.mean([evals[g][s]["by_dataset"][d]["point_mape_pct"] for s in SEEDS_5])), 4),
            })

    # 3. Paired Cluster Bootstrap with IDENTICAL shared resampling indices across ALL comparisons!
    c_idx_list = [np.nonzero(ac_va[valid_chg] == c)[0] for c in uniq_clusters]
    rng = np.random.default_rng(BOOT_SEED)
    # Pre-sample shared cluster and seed indices once
    boot_cluster_picks = rng.integers(0, n_clusters, size=(N_BOOT, n_clusters))
    boot_seed_picks = rng.integers(0, len(SEEDS_5), size=(N_BOOT, len(SEEDS_5)))
    # Precompute cluster-level cell counts & sums for blazing-fast exact vectorized bootstrap!
    # For any matrix M [5, 183]: cluster_sum [5, 93], cluster_cnt [93]
    c_cnt = np.array([len(ix) for ix in c_idx_list], dtype=np.float64)  # [93]
    boot_tot_cells = c_cnt[boot_cluster_picks].sum(axis=1)              # [N_BOOT]

    def _cluster_sums(mat5: np.ndarray) -> np.ndarray:
        return np.stack([mat5[:, ix].sum(axis=1) for ix in c_idx_list], axis=1)  # [5, 93]

    mats = {g: np.stack([evals[g][s]["cell_vec"][valid_chg] for s in SEEDS_5], axis=0) for g in ALL_7_GROUPS}
    csums = {g: _cluster_sums(mats[g]) for g in ALL_7_GROUPS}

    def _paired_boot_comp(ref_g: str, cand_g: str, role: str, desc: str) -> Dict[str, Any]:
        rm, cm = mats[ref_g], mats[cand_g]
        r_pt = float(rm.mean())
        c_pt = float(cm.mean())
        diff_x1e6 = (c_pt - r_pt) * 1e6
        rel_imp = 100.0 * (r_pt - c_pt) / max(r_pt, 1e-12)
        wins = int(np.sum(cm.mean(axis=1) < rm.mean(axis=1)))
        per_sd_rel = [round(100.0 * float((rm[i].mean() - cm[i].mean()) / max(rm[i].mean(), 1e-12)), 2) for i in range(5)]

        # Fixed-seed cluster bootstrap (identical boot_cluster_picks)
        r_cs_mean = csums[ref_g].mean(axis=0)  # [93]
        c_cs_mean = csums[cand_g].mean(axis=0)
        r_bf = r_cs_mean[boot_cluster_picks].sum(axis=1) / boot_tot_cells
        c_bf = c_cs_mean[boot_cluster_picks].sum(axis=1) / boot_tot_cells
        rel_fixed = 100.0 * (r_bf - c_bf) / np.maximum(r_bf, 1e-12)
        diff_fixed_x1e6 = (c_bf - r_bf) * 1e6

        # Joint matched-seed + cluster bootstrap (identical boot_seed_picks & boot_cluster_picks)
        r_bj = np.empty(N_BOOT, dtype=np.float64)
        c_bj = np.empty(N_BOOT, dtype=np.float64)
        r_cs, c_cs = csums[ref_g], csums[cand_g]
        for b in range(N_BOOT):
            sp = boot_seed_picks[b]
            cp = boot_cluster_picks[b]
            denom = boot_tot_cells[b] * 5.0
            r_bj[b] = r_cs[np.ix_(sp, cp)].sum() / denom
            c_bj[b] = c_cs[np.ix_(sp, cp)].sum() / denom
        rel_joint = 100.0 * (r_bj - c_bj) / np.maximum(r_bj, 1e-12)
        diff_joint_x1e6 = (c_bj - r_bj) * 1e6

        j_lo, j_hi = float(np.percentile(rel_joint, 2.5)), float(np.percentile(rel_joint, 97.5))
        f_lo, f_hi = float(np.percentile(rel_fixed, 2.5)), float(np.percentile(rel_fixed, 97.5))
        if j_lo > 0.0:
            verdict = "Joint 95% CI > 0 (显著改善)"
        elif j_hi < 0.0:
            verdict = "Joint 95% CI < 0 (显著恶化)"
        else:
            verdict = "证据不足 (Joint 95% CI 含零)"

        return {
            "comparison": f"{ref_g} -> {cand_g}", "role": role, "interpretation": desc,
            "ref_mse_x1e6": round(r_pt * 1e6, 2), "cand_mse_x1e6": round(c_pt * 1e6, 2),
            "diff_cand_minus_ref_x1e6": round(diff_x1e6, 2),
            "rel_imp_pct": round(rel_imp, 2),
            "joint_rel_ci95_lo_pct": round(j_lo, 2), "joint_rel_ci95_hi_pct": round(j_hi, 2),
            "fixed_rel_ci95_lo_pct": round(f_lo, 2), "fixed_rel_ci95_hi_pct": round(f_hi, 2),
            "joint_diff_ci95_lo_x1e6": round(float(np.percentile(diff_joint_x1e6, 2.5)), 2),
            "joint_diff_ci95_hi_x1e6": round(float(np.percentile(diff_joint_x1e6, 97.5)), 2),
            "fixed_diff_ci95_lo_x1e6": round(float(np.percentile(diff_fixed_x1e6, 2.5)), 2),
            "fixed_diff_ci95_hi_x1e6": round(float(np.percentile(diff_fixed_x1e6, 97.5)), 2),
            "seed_wins": f"{wins}/5", "per_seed_rel_imp_pct": json.dumps(per_sd_rel),
            "verdict": verdict,
        }

    comp_specs = [
        ("A0", "B4", "PRIMARY", "唯一主要比较：新方案 B4 能否超过旧完整模型 A0"),
        ("B0", "B1", "Secondary", "固定物理递推整体影响（含写入方式改变）"),
        ("B1", "B2", "Secondary", "允许动态调整时间常数 tau 的增量"),
        ("B0", "B2", "Secondary", "无辅助任务时新结构的总增量"),
        ("B0", "B3", "Secondary", "新辅助任务在原生结构 B0 上的独立增量"),
        ("B2", "B4", "Secondary", "新辅助任务在物理结构 B2 上的独立增量"),
        ("B3", "B4", "Secondary", "相同新辅助任务下的结构增量"),
        ("B5", "B4", "Secondary", "等参数下多尺度先验（vs 均匀几何均值）增量"),
        ("A0", "B3", "Secondary", "相同原生主干下用新辅助替换旧辅助的效果"),
    ]
    boot_rows = []
    print("\n================ PAIRED CLUSTER BOOTSTRAP (10,000 SHARED RESAMPLES) ================", flush=True)
    for rg, cg, role, desc in comp_specs:
        br = _paired_boot_comp(rg, cg, role, desc)
        boot_rows.append(br)
        print(
            f"  [{role:9s}] {br['comparison']:9s} | imp={br['rel_imp_pct']:+6.2f}% | "
            f"joint95=[{br['joint_rel_ci95_lo_pct']:+6.2f}%, {br['joint_rel_ci95_hi_pct']:+6.2f}%] | "
            f"fixed95=[{br['fixed_rel_ci95_lo_pct']:+6.2f}%, {br['fixed_rel_ci95_hi_pct']:+6.2f}%] | wins={br['seed_wins']} | {br['verdict']}",
            flush=True,
        )

    # Interaction I = (MSE_B2 - MSE_B4) - (MSE_B0 - MSE_B3)  (I > 0 means aux helps MORE on new structure!)
    imat = (mats["B2"] - mats["B4"]) - (mats["B0"] - mats["B3"])  # [5, 183]
    icsum = _cluster_sums(imat)
    i_pt_x1e6 = float(imat.mean()) * 1e6
    i_sd_x1e6 = float(np.std(imat.mean(axis=1), ddof=1)) * 1e6
    i_per_sd = [round(float(imat[s].mean()) * 1e6, 2) for s in range(5)]
    i_fixed = (icsum.mean(axis=0)[boot_cluster_picks].sum(axis=1) / boot_tot_cells) * 1e6
    i_joint = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        i_joint[b] = (icsum[np.ix_(boot_seed_picks[b], boot_cluster_picks[b])].sum() / (boot_tot_cells[b] * 5.0)) * 1e6
    ij_lo, ij_hi = float(np.percentile(i_joint, 2.5)), float(np.percentile(i_joint, 97.5))
    if_lo, if_hi = float(np.percentile(i_fixed, 2.5)), float(np.percentile(i_fixed, 97.5))
    i_verd = "Joint 95% CI > 0 (支持正向协同)" if ij_lo > 0 else ("Joint 95% CI < 0 (支持负向交互)" if ij_hi < 0 else "证据不足 (Joint 95% CI 含零)")
    boot_rows.append({
        "comparison": "Interaction I=(B2-B4)-(B0-B3)", "role": "Interaction",
        "interpretation": "I > 0 表示新辅助任务在物理结构 B2->B4 上改善幅度大于原生 B0->B3 (单位: MSE x1e-6)",
        "ref_mse_x1e6": round(float((mats["B0"] - mats["B3"]).mean()) * 1e6, 2),
        "cand_mse_x1e6": round(float((mats["B2"] - mats["B4"]).mean()) * 1e6, 2),
        "diff_cand_minus_ref_x1e6": round(i_pt_x1e6, 2),
        "rel_imp_pct": "",
        "joint_rel_ci95_lo_pct": "", "joint_rel_ci95_hi_pct": "",
        "fixed_rel_ci95_lo_pct": "", "fixed_rel_ci95_hi_pct": "",
        "joint_diff_ci95_lo_x1e6": round(ij_lo, 2), "joint_diff_ci95_hi_x1e6": round(ij_hi, 2),
        "fixed_diff_ci95_lo_x1e6": round(if_lo, 2), "fixed_diff_ci95_hi_x1e6": round(if_hi, 2),
        "seed_wins": f"{int(np.sum(imat.mean(axis=1) > 0))}/5 (I>0)",
        "per_seed_rel_imp_pct": json.dumps(i_per_sd),
        "verdict": i_verd,
    })
    print(f"  [Interact ] I=(B2-B4)-(B0-B3) | mean={i_pt_x1e6:+.2f} ± {i_sd_x1e6:.2f} x1e-6 | joint95=[{ij_lo:+.2f}, {ij_hi:+.2f}] | fixed95=[{if_lo:+.2f}, {if_hi:+.2f}] | {i_verd}", flush=True)

    # =========================================================================
    # SECTION 8 MECHANISM DIAGNOSTICS (Frozen Weights, 5 Seeds)
    # =========================================================================
    print("\n================ SECTION 8 MECHANISM DIAGNOSTICS (FROZEN WEIGHTS) ================", flush=True)
    # M1: Per-layer / per-head tau stats (B1, B2, B4, B5) + Frozen B4 zero-offset sensitivity
    m1_tau_rows = []
    b4_zoff_mats = []
    b4_zoff_rows = []

    # Pre-build VAL S=100 batch chunks once for tau & M3 diagnostics
    n_va = ev_dev["x9"].shape[0]
    for var in ("B1", "B2", "B4", "B5"):
        acc = {(li, hi): {"tau": [], "tg": [], "r": [], "ret": []} for li in range(2) for hi in range(4)}
        for sd in SEEDS_5:
            m = _load_v2_model(var, runs_dir / f"{var}_s{sd}_ckpt.pt", device)
            with torch.no_grad():
                for st_i in range(0, n_va, 32):
                    ed_i = min(n_va, st_i + 32)
                    ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                    si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                    bt = _build_batch_tensors(ev_dev, ev_macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
                    ab, ac = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                    pt_a, dt_a, st_a, z_a = bt["pt_in"][ab, ac], bt["dt_sec"][ab, ac], bt["step_id"][ab, ac], bt["z_raw"][ab, ac]
                    _, _, _, _, diags = m.encode_cycles_packed(pt_a, dt_a, st_a, z_a, return_tau_diag=True)
                    vm = (st_a < 3)
                    # Subsample every 4th token to keep RAM small and representative
                    vm_pos = vm.clone()
                    vm_pos[:, 0] = False  # exclude pos 0 where dt=0 by definition for r/retention
                    for li in range(2):
                        dg = diags[li]
                        for hi in range(4):
                            acc[(li, hi)]["tau"].append(dg["tau"][:, :, hi][vm][::4].cpu().numpy())
                            acc[(li, hi)]["tg"].append(dg["tanh_g"][:, :, hi][vm][::4].cpu().numpy())
                            acc[(li, hi)]["r"].append(dg["r"][:, :, hi][vm_pos][::4].cpu().numpy())
                            acc[(li, hi)]["ret"].append(dg["retention"][:, :, hi][vm_pos][::4].cpu().numpy())

            if var == "B4":
                dp_z = _eval_v2_main(m, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, force_zero_tau_offset=True)
                ev_z = _eval_single_seed(dp_z, va_sp, anchor_va)
                b4_zoff_mats.append(ev_z["cell_vec"][valid_chg])
                orig_mse = float(evals["B4"][sd]["overall"]["cell_change_mse"]) * 1e6
                zoff_mse = float(ev_z["overall"]["cell_change_mse"]) * 1e6
                b4_zoff_rows.append({
                    "scope": f"B4_s{sd}", "intact_mse_x1e6": round(orig_mse, 3),
                    "zero_offset_mse_x1e6": round(zoff_mse, 3),
                    "delta_zoff_minus_intact_x1e6": round(zoff_mse - orig_mse, 3),
                    "rel_change_pct": round(100.0 * (zoff_mse - orig_mse) / max(orig_mse, 1e-12), 2),
                    "note": "Frozen weight sensitivity only; CANNOT replace retraining ablation B1 vs B2",
                })
            del m
            torch.cuda.empty_cache()

        tau0_v = V2_SPECS[var]["tau0"]
        for li in range(2):
            for hi in range(4):
                tv = np.concatenate(acc[(li, hi)]["tau"])
                tg = np.concatenate(acc[(li, hi)]["tg"])
                rv = np.concatenate(acc[(li, hi)]["r"])
                ret = np.concatenate(acc[(li, hi)]["ret"])
                m1_tau_rows.append({
                    "group": var, "layer": li, "head": hi, "tau0_s": round(float(tau0_v[hi]), 2),
                    "tau_p10_s": round(float(np.percentile(tv, 10)), 2),
                    "tau_p50_s": round(float(np.median(tv)), 2),
                    "tau_p90_s": round(float(np.percentile(tv, 90)), 2),
                    "tau_mean_s": round(float(np.mean(tv)), 2),
                    "sat_hi_gt0p9_pct": round(100.0 * float(np.mean(tg > 0.90)), 2),
                    "sat_lo_ltm0p9_pct": round(100.0 * float(np.mean(tg < -0.90)), 2),
                    "r_dt_over_tau_p10": round(float(np.percentile(rv, 10)), 4),
                    "r_dt_over_tau_p50": round(float(np.median(rv)), 4),
                    "r_dt_over_tau_p90": round(float(np.percentile(rv, 90)), 4),
                    "retention_p10": round(float(np.percentile(ret, 10)), 4),
                    "retention_p50": round(float(np.median(ret)), 4),
                    "retention_p90": round(float(np.percentile(ret, 90)), 4),
                    "retention_mean": round(float(np.mean(ret)), 4),
                })

    zmat = np.stack(b4_zoff_mats, axis=0)
    z_orig_mean = float(mats["B4"].mean()) * 1e6
    z_off_mean = float(zmat.mean()) * 1e6
    b4_zoff_rows.append({
        "scope": "B4_5seed_MEAN", "intact_mse_x1e6": round(z_orig_mean, 3),
        "zero_offset_mse_x1e6": round(z_off_mean, 3),
        "delta_zoff_minus_intact_x1e6": round(z_off_mean - z_orig_mean, 3),
        "rel_change_pct": round(100.0 * (z_off_mean - z_orig_mean) / max(z_orig_mean, 1e-12), 2),
        "note": "Frozen weight sensitivity only; CANNOT replace retraining ablation B1 vs B2",
    })
    print(f"  [M1 DONE] B4 frozen zero-offset sensitivity: intact={z_orig_mean:.2f} -> zero_off={z_off_mean:.2f} ({100*(z_off_mean-z_orig_mean)/z_orig_mean:+.2f}%)", flush=True)

    # M2: Aux dV Prediction on Fixed VAL_183 Windows (Zero baseline vs Intact B3/B4/B5 vs History-Zeroed)
    aux_va = aux_cache["va"]
    c_i, cyc_i, k_i = torch.nonzero(aux_va["win_valid"], as_tuple=True)
    n_va_win = int(c_i.numel())
    tv_all = aux_va["tgt_valid"][c_i, cyc_i, k_i].numpy()     # [N_w, 3]
    dv_all = aux_va["tgt_dv"][c_i, cyc_i, k_i].numpy()        # [N_w, 3]
    reg_all = aux_va["tgt_regime"][c_i, cyc_i, k_i].numpy()   # [N_w, 3] 0=rest, 1=loaded, 2=mixed

    m2_rows = []

    def _add_m2_rows(model_tag: str, mode_tag: str, sq_mat: np.ndarray) -> None:
        # sq_mat: [N_w, 3] squared error in V^2 (averaged over seeds when applicable)
        for h_i, h_lbl in ((0, "30s"), (1, "120s"), (2, "600s"), (-1, "ALL_H")):
            for r_id, r_lbl in ((0, "pure_rest"), (1, "pure_loaded"), (2, "mixed"), (-1, "ALL_REGIME")):
                if h_i >= 0:
                    m_sel = tv_all[:, h_i] & ((reg_all[:, h_i] == r_id) if r_id >= 0 else True)
                    cnt = int(m_sel.sum())
                    rmse_mv = math.sqrt(float(sq_mat[m_sel, h_i].mean())) * 1000.0 if cnt > 0 else float("nan")
                else:
                    m_sel = tv_all & ((reg_all == r_id) if r_id >= 0 else True)
                    cnt = int(m_sel.sum())
                    rmse_mv = math.sqrt(float(sq_mat[m_sel].mean())) * 1000.0 if cnt > 0 else float("nan")
                m2_rows.append({
                    "model": model_tag, "eval_mode": mode_tag, "horizon": h_lbl, "regime": r_lbl,
                    "n_targets": cnt, "dv_rmse_mv": round(rmse_mv, 3) if math.isfinite(rmse_mv) else "",
                })

    # Zero-change baseline (dv_hat == 0)
    _add_m2_rows("ZeroBaseline_dV0", "baseline", dv_all ** 2)

    for var in ("B3", "B4", "B5"):
        sq_intact_seeds = []
        sq_hzero_seeds = []
        for sd in SEEDS_5:
            m = _load_v2_model(var, runs_dir / f"{var}_s{sd}_ckpt.pt", device)
            pred_int = np.zeros((n_va_win, 3), dtype=np.float32)
            pred_hz = np.zeros((n_va_win, 3), dtype=np.float32)
            with torch.no_grad():
                for st_i in range(0, n_va_win, AUX_CHUNK_SIZE):
                    ed_i = min(n_va_win, st_i + AUX_CHUNK_SIZE)
                    cc, yy, kk = c_i[st_i:ed_i], cyc_i[st_i:ed_i], k_i[st_i:ed_i]
                    x9_c = aux_va["x9"][cc, yy, kk].to(device, dtype=torch.float32)
                    dt_c = aux_va["dt_sec"][cc, yy, kk].to(device, dtype=torch.float32)
                    st_c = aux_va["step_id"][cc, yy, kk].to(device)
                    dr_c = aux_va["is_drv"][cc, yy, kk].to(device)
                    uv_c = aux_va["u_init_valid"][cc].to(device)
                    tp_c = aux_va["tgt_pos"][cc, yy, kk].to(device)
                    pt_c = build_aux_pt_in_from_raw_tensors(x9_c, dt_c, st_c, dr_c, uv_c, stats_dev)
                    pred_int[st_i:ed_i] = m.forward_aux_dyn_dv(pt_c, dt_c, st_c, tp_c).cpu().numpy()
                    pred_hz[st_i:ed_i] = _forward_aux_history_zeroed(m, pt_c, dt_c, st_c, dr_c, tp_c).cpu().numpy()
            sq_intact_seeds.append((pred_int - dv_all) ** 2)
            sq_hzero_seeds.append((pred_hz - dv_all) ** 2)
            del m
            torch.cuda.empty_cache()

        # Mean RMSE across seeds (strictly compute per-seed MSE then sqrt, avoiding averaging predictions first!)
        sq_int_mean = np.mean(sq_intact_seeds, axis=0)
        sq_hz_mean = np.mean(sq_hzero_seeds, axis=0)
        _add_m2_rows(var, "intact_full_history", sq_int_mean)
        _add_m2_rows(var, "history_zeroed_at_cutoff", sq_hz_mean)
        r_i = math.sqrt(float(sq_int_mean[tv_all].mean())) * 1000.0
        r_z = math.sqrt(float(sq_hz_mean[tv_all].mean())) * 1000.0
        print(f"  [M2 {var}] VAL dV RMSE: intact={r_i:.2f}mV vs history_zeroed={r_z:.2f}mV (delta={r_z-r_i:+.2f}mV)", flush=True)

    # M3: Early-Cycle tau shift under matched step (discharge=2), z in [0.40, 0.60], |i - i_med| <= 0.05C (B4 5-seed)
    m3_rows = []
    # Compute per-cell matched early (c in 4..20) vs late-prefix (c in 80..100) tau averaged over 5 B4 seeds
    x9_va_cpu = ev_dev["x9"].cpu().float().numpy()   # [183, 100, 192, 9]
    st_va_cpu = ev_dev["step_id"].cpu().numpy()      # [183, 100, 192]
    cv_va_cpu = ev_dev["cyc_valid"].cpu().numpy()    # [183, 100]

    # Collect per-cell per-cycle matched tau [183, 2, 4] for early vs late averaged across 5 B4 seeds
    early_tau_all = np.full((5, n_va, 2, 4), np.nan, dtype=np.float64)
    late_tau_all = np.full((5, n_va, 2, 4), np.nan, dtype=np.float64)

    for s_idx, sd in enumerate(SEEDS_5):
        m = _load_v2_model("B4", runs_dir / f"B4_s{sd}_ckpt.pt", device)
        with torch.no_grad():
            for ci_i in range(n_va):
                # Reference discharge C-rate in z in [0.40, 0.60] across cycles 4..100
                i_cell = x9_va_cpu[ci_i, :, :, 0]
                z_cell = x9_va_cpu[ci_i, :, :, 2]
                st_cell = st_va_cpu[ci_i]
                cv_cell = cv_va_cpu[ci_i]
                base_m = cv_cell[:, None] & (st_cell == 2) & (z_cell >= 0.40) & (z_cell <= 0.60)
                if not base_m.any():
                    continue
                i_med = float(np.median(i_cell[base_m]))
                match_m = base_m & (np.abs(i_cell - i_med) <= 0.05)

                early_cycs = [c for c in range(3, 20) if match_m[c].any()]
                late_cycs = [c for c in range(79, 100) if match_m[c].any()]
                if not early_cycs or not late_cycs:
                    continue

                ci_t = torch.tensor([ci_i], dtype=torch.long, device=device)
                si_t = torch.tensor([3], dtype=torch.long, device=device)
                bt = _build_batch_tensors(ev_dev, ev_macro_dev, stats_dev, ci_t, si_t, PREFIX_LEN)
                sel_c = torch.tensor(early_cycs + late_cycs, dtype=torch.long, device=device)
                pt_s = bt["pt_in"][0, sel_c]
                dt_s = bt["dt_sec"][0, sel_c]
                st_s = bt["step_id"][0, sel_c]
                z_s = bt["z_raw"][0, sel_c]
                _, _, _, _, diags = m.encode_cycles_packed(pt_s, dt_s, st_s, z_s, return_tau_diag=True)

                n_e = len(early_cycs)
                for li in range(2):
                    tau_np = diags[li]["tau"].cpu().numpy()  # [n_e + n_l, 192, 4]
                    e_vals = [tau_np[k][match_m[early_cycs[k]]] for k in range(n_e)]
                    l_vals = [tau_np[n_e + k][match_m[late_cycs[k]]] for k in range(len(late_cycs))]
                    early_tau_all[s_idx, ci_i, li] = np.concatenate(e_vals, axis=0).mean(axis=0)
                    late_tau_all[s_idx, ci_i, li] = np.concatenate(l_vals, axis=0).mean(axis=0)
        del m
        torch.cuda.empty_cache()

    early_cell = np.nanmean(early_tau_all, axis=0)  # [183, 2, 4]
    late_cell = np.nanmean(late_tau_all, axis=0)
    ds_arr = np.array(ds_va)
    for d in ds_names + ["ALL_VAL_183"]:
        dm = np.ones(n_va, dtype=bool) if d == "ALL_VAL_183" else (ds_arr == d)
        n_d = int(dm.sum())
        for li in range(2):
            for hi in range(4):
                ev_c = early_cell[dm, li, hi]
                lv_c = late_cell[dm, li, hi]
                ok = np.isfinite(ev_c) & np.isfinite(lv_c)
                n_ok = int(ok.sum())
                if n_ok > 0:
                    diff = lv_c[ok] - ev_c[ok]
                    rel_pct = 100.0 * diff / np.maximum(ev_c[ok], 1e-6)
                    m3_rows.append({
                        "dataset": d, "n_cells_total": n_d, "n_cells_matched": n_ok,
                        "layer": li, "head": hi, "tau0_s": round(float(V2_SPECS["B4"]["tau0"][hi]), 1),
                        "early_c4_20_tau_med_s": round(float(np.median(ev_c[ok])), 3),
                        "late_c80_100_tau_med_s": round(float(np.median(lv_c[ok])), 3),
                        "delta_tau_mean_s": round(float(np.mean(diff)), 4),
                        "delta_tau_rel_mean_pct": round(float(np.mean(rel_pct)), 3),
                        "pct_cells_tau_increased": round(100.0 * float(np.mean(diff > 0.0)), 1),
                    })
                else:
                    m3_rows.append({
                        "dataset": d, "n_cells_total": n_d, "n_cells_matched": 0,
                        "layer": li, "head": hi, "tau0_s": round(float(V2_SPECS["B4"]["tau0"][hi]), 1),
                        "early_c4_20_tau_med_s": "", "late_c80_100_tau_med_s": "",
                        "delta_tau_mean_s": "", "delta_tau_rel_mean_pct": "", "pct_cells_tau_increased": "",
                    })
    print("  [M3 DONE] Matched early-cycle (c4-20 vs c80-100) tau evolution computed.", flush=True)

    # Save ALL 10 CSVs + repro receipt JSON
    _write_csv(out_dir / "v2_summary.csv", sum_rows)
    _write_csv(out_dir / "v2_per_seed.csv", seed_rows)
    _write_csv(out_dir / "v2_per_prefix.csv", pref_rows)
    _write_csv(out_dir / "v2_per_domain.csv", dom_rows)
    _write_csv(out_dir / "v2_per_cell_seed.csv", cell_rows)
    _write_csv(out_dir / "v2_paired_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "diag_m1_tau_stats.csv", m1_tau_rows)
    _write_csv(out_dir / "diag_m1_b4_zero_offset.csv", b4_zoff_rows)
    _write_csv(out_dir / "diag_m2_aux_dv_eval.csv", m2_rows)
    _write_csv(out_dir / "diag_m3_early_cycle_tau_shift.csv", m3_rows)

    write_strict_json(out_dir / "v2_repro_receipt.json", {
        "experiment": "ElectroSSM v2 (Full 5-Seed Evaluation & Section 8 Diagnostics)",
        "reference_commit": "8596e172dc1b1a13d8f65b91be54909caebbc066",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "n_val_cells": n_valid_cells,
        "n_aging_condition_clusters": n_clusters,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "shared_resampling_indices": True,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "artifacts": receipt,
    })
    print(f"\n[ELECTROSSM_V2_EVAL_ALL_DONE] Saved all 11 CSV/JSON files to {out_dir} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
