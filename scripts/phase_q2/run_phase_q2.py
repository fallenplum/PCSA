#!/usr/bin/env python3
"""Phase Q2: Stage 2-3 Controlled Experiment (Q2-A..D) on RTX A6000.

Strict Protocol:
  - Designated Server RTX A6000 ONLY (--require-gpu --expected-gpu "RTX A6000").
  - Official mamba_ssm.Mamba2 ONLY; zero Cross-Region Attention, zero TW, zero ODE.
  - Sealed test 171 untouched (test_accessed == False everywhere).
  - Exact same 60-epoch / 4,380-step budget & AdamW WD grouping as Phase Q1.
  - Reuses certified CE0, CSGEL Arm B, and Phase Q1 Hist_Q3 VAL_183 predictions, plus computes
    Hist_Q3 vs Arm B paired cluster bootstrap alongside Q2-B vs {Q2-A, Q2-C, Q2-D, ArmB, CE0}.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import math
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from mamba_ssm import Mamba2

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
from scripts.phase_q1.qemamba_models import (
    D_MODEL,
    N_REGIONS,
    assemble_macro_features,
    build_adamw_param_groups,
    fit_apply_macro_standardizer,
    fit_apply_wave_standardizer,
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
    prepare_variant_tensors,
)
from scripts.phase_q2.q2_models import Q2_ARMS, make_q2_model
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

HIST_Q3_VAL_CELL_CHG = 0.0008125


def prepare_q2_variant_tensors(
    npz_path: Path,
    tr_sha: str,
    va_sha: str,
    macro_tr: torch.Tensor,
    macro_ev: torch.Tensor,
) -> Dict[str, Any]:
    d = prepare_variant_tensors(npz_path, tr_sha, va_sha, macro_tr, macro_ev)
    z = np.load(npz_path, allow_pickle=False)
    n_tr, s_max = z["train_wave"].shape[:2]
    n_ev = z["val_wave"].shape[0]
    d["seg_cov_tr"] = torch.from_numpy(z["train_seg_cap_cov"].reshape(n_tr, s_max, N_REGIONS).astype(np.float32))
    d["seg_cov_ev"] = torch.from_numpy(z["val_seg_cap_cov"].reshape(n_ev, s_max, N_REGIONS).astype(np.float32))
    # Broadcast [N, 2] branch p_ref_valid -> [N, 16] region p_ref_valid
    prv_tr = np.repeat(z["train_p_ref_valid"].astype(bool)[:, :, None], 8, axis=2).reshape(n_tr, N_REGIONS)
    prv_ev = np.repeat(z["val_p_ref_valid"].astype(bool)[:, :, None], 8, axis=2).reshape(n_ev, N_REGIONS)
    d["pref_valid_tr"] = torch.from_numpy(prv_tr)
    d["pref_valid_ev"] = torch.from_numpy(prv_ev)
    return d


def _to_dev_q2(d: Dict[str, Any], prefix: str, device: torch.device, is_q2_phys: bool) -> Dict[str, torch.Tensor]:
    sfx = "_tr" if prefix == "tr" else "_ev"
    keys = ["wave", "wmask", "cmask", "p", "dp", "g_rel", "g_abs", "p_ref", "macro"]
    if is_q2_phys:
        keys += ["seg_cov", "pref_valid"]
    return {k: d[k + sfx].to(device, non_blocking=True) for k in keys}


def _load_hist_q3_references(q1_runs_dir: Path, va_sha: str) -> Dict[int, np.ndarray]:
    tag = va_sha[:12]
    res: Dict[int, np.ndarray] = {}
    for sd in SEEDS:
        p = q1_runs_dir / f"Q3_s{sd}_val_{tag}.npz"
        assert p.is_file(), f"Missing historical Q3 prediction: {p}"
        z = np.load(p, allow_pickle=False)
        res[sd] = z["delta_pred"].astype(np.float32)
    return res


def run_q2_gpu_gate(
    device: torch.device,
    q1_hyb_data: Dict[str, Any],
    q2_hyb_data: Dict[str, Any],
    M_B3_fp64: np.ndarray,
) -> Dict[str, Any]:
    set_strict_fp32_determinism()
    models: Dict[str, torch.nn.Module] = {}
    param_counts: Dict[str, int] = {}
    for arm in Q2_ARMS:
        with isolated_cpu_seed(42):
            m = make_q2_model(arm).to(device)
        m.eval()
        if arm != "Q2-D":
            assert isinstance(m.mamba2, Mamba2), f"{arm} missing official Mamba2!"
        models[arm] = m
        param_counts[arm] = sum(p.numel() for p in m.parameters() if p.requires_grad)

    assert param_counts["Q2-B"] == param_counts["Q2-C"], f"B != C: {param_counts}"
    rel_db = abs(param_counts["Q2-D"] - param_counts["Q2-B"]) / float(param_counts["Q2-B"]) * 100.0
    rel_ab = abs(param_counts["Q2-B"] - param_counts["Q2-A"]) / float(param_counts["Q2-A"]) * 100.0
    assert rel_db <= 1.0 and rel_ab <= 1.0, f"Param disparity too large: {param_counts}"

    groups_b, names_b = build_adamw_param_groups(models["Q2-B"], wd_main=WD_MAIN, wd_b3=WD_B3)
    for req in ("mamba2.A_log", "mamba2.D", "mamba2.dt_bias", "b3_head.bias", "e_mod", "e_bin"):
        assert req in names_b["wd_0"], f"{req} missing from WD=0.0"
    assert "b3_head.weight" in names_b["wd_b3"]

    tr_dev = _to_dev_q2(q2_hyb_data, "tr", device, is_q2_phys=True)
    idx_b = torch.tensor([0, 5, 20, 60, 120, 200, 350, 500], dtype=torch.long, device=device)
    S_t = 50
    w_b = tr_dev["wave"][idx_b, :S_t]
    wm_b = tr_dev["wmask"][idx_b, :S_t]
    cm_b = tr_dev["cmask"][idx_b, :S_t]
    sc_b = tr_dev["seg_cov"][idx_b, :S_t]
    p_b = tr_dev["p"][idx_b, :S_t]
    dp_b = tr_dev["dp"][idx_b, :S_t]
    gr_b = tr_dev["g_rel"][idx_b, :S_t]
    pr_b = tr_dev["p_ref"][idx_b]
    prv_b = tr_dev["pref_valid"][idx_b]
    mac_b = tr_dev["macro"][idx_b, 2]

    m_b = models["Q2-B"]
    with torch.no_grad():
        # 1. Right-padding zero pollution check on Q2PhysQ3Net
        z_abs = m_b.local_cnn(w_b, wm_b)
        step_core = torch.cat(
            [z_abs, dp_b.unsqueeze(-1), gr_b.unsqueeze(-1), wm_b.float().unsqueeze(-1), sc_b.unsqueeze(-1), prv_b.float().unsqueeze(1).expand(8, S_t, N_REGIONS).unsqueeze(-1)],
            dim=-1,
        )
        cm_var = cm_b.clone()
        cm_var[0, 10:, :8] = False
        cm_var[1, 22:, 8:] = False
        packed, n_val_act, act_bm, _ = m_b._compact_pack_cycles_q2(step_core, cm_var)
        pos_p = torch.arange(packed.shape[1], device=device).unsqueeze(0)
        pad_m = pos_p >= n_val_act.unsqueeze(1)
        assert bool(pad_m.any())
        h_clean = m_b.mamba2(m_b.mamba_norm(m_b.step_norm(m_b.step_proj(packed))))
        ext_clean = h_clean[torch.arange(act_bm.shape[0], device=device), n_val_act - 1]
        packed_bad = packed.clone()
        packed_bad[pad_m] = torch.randn_like(packed_bad[pad_m]) * 100.0
        h_bad = m_b.mamba2(m_b.mamba_norm(m_b.step_norm(m_b.step_proj(packed_bad))))
        ext_bad = h_bad[torch.arange(act_bm.shape[0], device=device), n_val_act - 1]
        pad_diff = float((ext_clean - ext_bad).abs().max().item())
        assert pad_diff < 1e-6

        # 2. Mixed-S prefix causality check
        s_len_vec = torch.tensor([10, 25, 50, 10, 25, 50, 10, 25], dtype=torch.long, device=device)
        k_mix, _ = m_b.forward_b3_knots(w_b, wm_b, cm_b, sc_b, p_b, dp_b, gr_b, pr_b, prv_b, mac_b, s_len=s_len_vec)
        w_cor = tr_dev["wave"][idx_b, :100].clone()
        wm_cor = tr_dev["wmask"][idx_b, :100].clone()
        cm_cor = tr_dev["cmask"][idx_b, :100].clone()
        sc_cor = tr_dev["seg_cov"][idx_b, :100].clone()
        p_cor = tr_dev["p"][idx_b, :100].clone()
        dp_cor = tr_dev["dp"][idx_b, :100].clone()
        gr_cor = tr_dev["g_rel"][idx_b, :100].clone()
        for bi in range(8):
            sv = int(s_len_vec[bi].item())
            w_cor[bi, sv:] = torch.randn_like(w_cor[bi, sv:]) * 50.0
            wm_cor[bi, sv:] = ~wm_cor[bi, sv:]
            cm_cor[bi, sv:] = ~cm_cor[bi, sv:]
            sc_cor[bi, sv:] = 9.0
            dp_cor[bi, sv:] = -99.0
        k_cor, _ = m_b.forward_b3_knots(w_cor, wm_cor, cm_cor, sc_cor, p_cor, dp_cor, gr_cor, pr_b, prv_b, mac_b, s_len=s_len_vec)
        prefix_diff = float((k_mix - k_cor).abs().max().item())
        assert prefix_diff < 1e-6

        # 3. Missing-reference isolation check (if p_ref_valid=False or wm_ref=False, raw dp/p_ref noise MUST NOT leak)
        wm_nr = wm_b[:2, :25].clone()
        cm_nr = cm_b[:2, :25].clone()
        wm_nr[0, :3, :8] = False  # missing z_ref for charge
        prv_nr = prv_b[:2].clone()
        prv_nr[1, 8:] = False      # missing p_ref for discharge
        pr_clean = pr_b[:2].clone()
        dp_clean = dp_b[:2, :25].clone()
        gr_clean = gr_b[:2, :25].clone()
        pr_dirty = pr_clean.clone()
        dp_dirty = dp_clean.clone()
        gr_dirty = gr_clean.clone()
        pr_dirty[1, 8:] = 0.125  # adversarial fake uniform 1/8!
        dp_dirty[1, :, 8:] = 99.0
        gr_dirty[1, :, 8:] = -99.0
        ka, _ = m_b.forward_b3_knots(w_b[:2, :25], wm_nr, cm_nr, sc_b[:2, :25], p_b[:2, :25], dp_clean, gr_clean, pr_clean, prv_nr, mac_b[:2])
        kb, _ = m_b.forward_b3_knots(w_b[:2, :25], wm_nr, cm_nr, sc_b[:2, :25], p_b[:2, :25], dp_dirty, gr_dirty, pr_dirty, prv_nr, mac_b[:2])
        miss_ref_diff = float((ka - kb).abs().max().item())
        assert miss_ref_diff < 1e-6, f"Missing reference isolation leaked: {miss_ref_diff}"

        # 4. Q2-D permutation invariance
        m_d = models["Q2-D"]
        hs = torch.randn(6, 20, D_MODEL, device=device)
        nv = torch.tensor([10, 5, 20, 1, 15, 8], dtype=torch.long, device=device)
        hs_perm = hs.clone()
        for bi in range(6):
            nvi = int(nv[bi].item())
            hs_perm[bi, :nvi] = hs[bi, torch.randperm(nvi, device=device)]
        perm_diff = float((m_d.unordered_pool(hs, nv) - m_d.unordered_pool(hs_perm, nv)).abs().max().item())
        assert perm_diff < 1e-6

    # 5. Finite non-zero adversarial gradients on all 4 arms
    tr_q1 = _to_dev_q2(q1_hyb_data, "tr", device, is_q2_phys=False)
    grad_max = {}
    for arm, m in models.items():
        m.train()
        m.zero_grad(set_to_none=True)
        if arm == "Q2-A":
            wm_a = tr_q1["wmask"][idx_b[:4], :25].clone()
            cm_a = tr_q1["cmask"][idx_b[:4], :25].clone()
            cm_a[0, :, :8] = False; wm_a[0, :, :8] = False
            cm_a[2, :, :] = False; wm_a[2, :, :] = False
            kn, _ = m.forward_b3_knots(
                tr_q1["wave"][idx_b[:4], :25], wm_a, cm_a,
                tr_q1["p"][idx_b[:4], :25], tr_q1["dp"][idx_b[:4], :25],
                tr_q1["g_rel"][idx_b[:4], :25], tr_q1["g_abs"][idx_b[:4], :25],
                tr_q1["p_ref"][idx_b[:4]], tr_q1["macro"][idx_b[:4], 0],
            )
        else:
            wm_a = wm_b[:4, :25].clone()
            cm_a = cm_b[:4, :25].clone()
            prv_a = prv_b[:4].clone()
            cm_a[0, :, :8] = False; wm_a[0, :, :8] = False
            wm_a[1, :, 8:11] = False; cm_a[1, :, 8:11] = True
            cm_a[2, :, :] = False; wm_a[2, :, :] = False
            prv_a[1, 8:] = False
            kn, _ = m.forward_b3_knots(
                w_b[:4, :25], wm_a, cm_a, sc_b[:4, :25], p_b[:4, :25],
                dp_b[:4, :25], gr_b[:4, :25], pr_b[:4], prv_a, mac_b[:4],
            )
        assert torch.all(torch.isfinite(kn))
        kn.square().mean().backward()
        gm = 0.0
        for pnm, p in m.named_parameters():
            assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"{arm} bad grad on {pnm}"
            gm = max(gm, float(p.grad.abs().max().item()))
        assert float(m.local_cnn.conv[0].weight.grad.abs().max()) > 0.0
        assert float(m.b3_head.weight.grad.abs().max()) > 0.0
        if arm != "Q2-D":
            assert float(m.mamba2.A_log.grad.abs().max()) > 0.0
        else:
            assert float(m.unordered_pool.mlp[0].weight.grad.abs().max()) > 0.0
        grad_max[arm] = round(gm, 6)

    del models, tr_dev, tr_q1
    torch.cuda.empty_cache()

    return {
        "status": "PASS",
        "param_counts": param_counts,
        "rel_diff_D_vs_B_pct": round(rel_db, 4),
        "rel_diff_B_vs_A_pct": round(rel_ab, 4),
        "mamba2_right_pad_max_diff": pad_diff,
        "prefix_causal_max_diff": prefix_diff,
        "missing_ref_iso_max_diff": miss_ref_diff,
        "q2d_perm_invariance_max_diff": perm_diff,
        "adv_grad_max": grad_max,
    }


def train_and_eval_q2_arm_seed(
    arm: str,
    seed: int,
    variant_data: Dict[str, Any],
    gram: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    set_strict_fp32_determinism()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.manual_seed_all(int(seed))
    with isolated_cpu_seed(seed):
        model = make_q2_model(arm).to(device)
    groups, _ = build_adamw_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3)
    opt = torch.optim.AdamW(groups, lr=LR)

    is_phys = (arm != "Q2-A")
    tr_dev = _to_dev_q2(variant_data, "tr", device, is_q2_phys=is_phys)
    N_tr = tr_dev["wave"].shape[0]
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

    rng = torch.Generator(device="cpu").manual_seed(seed + 10007)
    t0 = time.perf_counter()
    model.train()
    last_loss = float("nan")
    for _ep in range(EPOCHS):
        perm = torch.randperm(n_pairs, generator=rng).to(device)
        for st in range(0, n_pairs, BATCH_SIZE):
            b_idx = perm[st : st + BATCH_SIZE]
            ci = all_c[b_idx]
            si = all_si[b_idx]
            s_batch = prefix_vals[si]
            s_max_b = int(s_batch.max().item())

            opt.zero_grad(set_to_none=True)
            if not is_phys:
                knots, _ = model.forward_b3_knots(
                    tr_dev["wave"][ci, :s_max_b],
                    tr_dev["wmask"][ci, :s_max_b],
                    tr_dev["cmask"][ci, :s_max_b],
                    tr_dev["p"][ci, :s_max_b],
                    tr_dev["dp"][ci, :s_max_b],
                    tr_dev["g_rel"][ci, :s_max_b],
                    tr_dev["g_abs"][ci, :s_max_b],
                    tr_dev["p_ref"][ci],
                    tr_dev["macro"][ci, si],
                    s_len=s_batch,
                )
            else:
                knots, _ = model.forward_b3_knots(
                    tr_dev["wave"][ci, :s_max_b],
                    tr_dev["wmask"][ci, :s_max_b],
                    tr_dev["cmask"][ci, :s_max_b],
                    tr_dev["seg_cov"][ci, :s_max_b],
                    tr_dev["p"][ci, :s_max_b],
                    tr_dev["dp"][ci, :s_max_b],
                    tr_dev["g_rel"][ci, :s_max_b],
                    tr_dev["p_ref"][ci],
                    tr_dev["pref_valid"][ci],
                    tr_dev["macro"][ci, si],
                    s_len=s_batch,
                )
            G_b = gram["G"][ci, si]
            r_b = gram["r"][ci, si]
            ysq_b = gram["y_sq"][ci, si]
            npts_b = gram["n_pts"][ci, si]
            quad = (knots.unsqueeze(1) @ G_b @ knots.unsqueeze(2)).squeeze(-1).squeeze(-1)
            lin = -2.0 * (knots * r_b).sum(dim=-1)
            loss = (quad + lin + ysq_b).sum() / npts_b.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            last_loss = float(loss.detach().item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    ev_dev = _to_dev_q2(variant_data, "ev", device, is_q2_phys=is_phys)
    model.eval()
    n_ev = ev_dev["wave"].shape[0]
    deltas = np.zeros((n_ev, 4, MAX_TARGET_LEN), dtype=np.float32)
    with torch.no_grad():
        for si, S in enumerate(PREFIX_GRID):
            if not is_phys:
                knots_ev, _ = model.forward_b3_knots(
                    ev_dev["wave"][:, :S],
                    ev_dev["wmask"][:, :S],
                    ev_dev["cmask"][:, :S],
                    ev_dev["p"][:, :S],
                    ev_dev["dp"][:, :S],
                    ev_dev["g_rel"][:, :S],
                    ev_dev["g_abs"][:, :S],
                    ev_dev["p_ref"],
                    ev_dev["macro"][:, si],
                )
            else:
                knots_ev, _ = model.forward_b3_knots(
                    ev_dev["wave"][:, :S],
                    ev_dev["wmask"][:, :S],
                    ev_dev["cmask"][:, :S],
                    ev_dev["seg_cov"][:, :S],
                    ev_dev["p"][:, :S],
                    ev_dev["dp"][:, :S],
                    ev_dev["g_rel"][:, :S],
                    ev_dev["p_ref"],
                    ev_dev["pref_valid"],
                    ev_dev["macro"][:, si],
                )
            deltas[:, si, :] = (knots_ev @ M_B3_dev).cpu().numpy().astype(np.float32)

    return {
        "delta_pred": deltas,
        "train_sec": train_sec,
        "peak_mem_mb": peak_mem_mb,
        "total_steps": total_steps,
        "final_loss": last_loss,
        "param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase Q2: Physically Scale-Consistent Q3 Experiment on RTX A6000")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--temp", type=str, required=True)
    parser.add_argument("--q1-hybrid-npz", type=str, required=True)
    parser.add_argument("--q2-hybrid-npz", type=str, required=True)
    parser.add_argument("--q2-uniform-npz", type=str, required=True)
    parser.add_argument("--csgel-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/csgel")
    parser.add_argument("--q1-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_q1")
    parser.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_q2")
    parser.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_q2")
    parser.add_argument("--prov-json", type=str, default="/data1/chen_home/phase6_ce_mamba/tmp/q2_provenance.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--require-gpu", action="store_true", default=True)
    parser.add_argument("--expected-gpu", type=str, default="RTX A6000")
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
    print(f"[ENV] host={hostname}, gpu={dev_name}, uuid={gpu_uuid}, torch={torch.__version__}, mamba_ssm={getattr(mamba_ssm, '__version__', '?')}")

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

    q1_hyb_data = prepare_variant_tensors(Path(args.q1_hybrid_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)
    q2_hyb_data = prepare_q2_variant_tensors(Path(args.q2_hybrid_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)
    q2_uni_data = prepare_q2_variant_tensors(Path(args.q2_uniform_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)

    # Certified reference predictions: CE0, Arm B, and Historical Q3
    ref_ce0_preds, ref_armb_preds = _load_csgel_references(Path(args.csgel_runs_dir), va_sha)
    ref_q3_preds = _load_hist_q3_references(Path(args.q1_runs_dir), va_sha)
    eval_ce0 = evaluate_predictions_full(ref_ce0_preds, bundle["val"], a_va)
    eval_armb = evaluate_predictions_full(ref_armb_preds, bundle["val"], a_va)
    eval_hq3 = evaluate_predictions_full(ref_q3_preds, bundle["val"], a_va)
    assert abs(eval_ce0["pooled_mean"]["overall"]["cell_change_mse"] - HIST_CE0_VAL_CELL_CHG) < 1e-5
    assert abs(eval_armb["pooled_mean"]["overall"]["cell_change_mse"] - HIST_ARM_B_VAL_CELL_CHG) < 1e-5
    assert abs(eval_hq3["pooled_mean"]["overall"]["cell_change_mse"] - HIST_Q3_VAL_CELL_CHG) < 1e-5
    print(f"[REF VERIFIED] CE0={eval_ce0['pooled_mean']['overall']['cell_change_mse']:.7f}, "
          f"ArmB={eval_armb['pooled_mean']['overall']['cell_change_mse']:.7f} (MAPE={eval_armb['pooled_mean']['overall']['point_mape_pct']:.4f}%), "
          f"Hist_Q3={eval_hq3['pooled_mean']['overall']['cell_change_mse']:.7f}")

    # GPU Gate
    gate_res = run_q2_gpu_gate(device, q1_hyb_data, q2_hyb_data, M_B3_fp64)
    print(f"[Q2 GPU GATE PASS] {gate_res}")

    # Stage 2 Controlled Training (Q2-A..D x 2 seeds)
    gram = precompute_cell_prefix_gram(bundle, torch.from_numpy(a_tr), M_B3_dev, device)
    arm_preds: Dict[str, Dict[int, np.ndarray]] = {}
    arm_evals: Dict[str, Dict[str, Any]] = {}
    runtime_logs: List[Dict[str, Any]] = []

    data_map = {
        "Q2-A": q1_hyb_data,
        "Q2-B": q2_hyb_data,
        "Q2-C": q2_uni_data,
        "Q2-D": q2_hyb_data,
    }

    for arm in Q2_ARMS:
        arm_preds[arm] = {}
        for seed in SEEDS:
            res = train_and_eval_q2_arm_seed(arm, seed, data_map[arm], gram, M_B3_dev, device)
            arm_preds[arm][seed] = res["delta_pred"]
            runtime_logs.append({
                "arm": arm,
                "seed": seed,
                "params": res["param_count"],
                "steps": res["total_steps"],
                "train_sec": round(res["train_sec"], 2),
                "peak_mem_mb": round(res["peak_mem_mb"], 1),
                "final_loss": round(res["final_loss"], 7),
            })
            np.savez_compressed(
                runs_dir / f"{arm}_s{seed}_val_{va_sha[:12]}.npz",
                delta_pred=res["delta_pred"],
            )
            print(f"[DONE {arm} seed={seed}] sec={res['train_sec']:.1f}s peak_mem={res['peak_mem_mb']:.1f}MB loss={res['final_loss']:.6f}")

        arm_evals[arm] = evaluate_predictions_full(arm_preds[arm], bundle["val"], a_va)
        ov = arm_evals[arm]["pooled_mean"]["overall"]
        mv = arm_evals[arm]["mae_mean"]
        s42 = arm_evals[arm]["pooled_by_seed"][42]["overall"]["cell_change_mse"]
        s24 = arm_evals[arm]["pooled_by_seed"][2024]["overall"]["cell_change_mse"]
        print(f"==> [{arm}] 2-Seed VAL_183: CellChg={ov['cell_change_mse']:.7f} (s42={s42:.7f}, s2024={s24:.7f}), "
              f"PtMAPE={ov['point_mape_pct']:.4f}%, PtMAE={mv['point_mae']:.5f}, CellMAE={mv['cell_mae']:.5f}")

        if arm == "Q2-A":
            q2a_diff = abs(ov["cell_change_mse"] - eval_hq3["pooled_mean"]["overall"]["cell_change_mse"])
            print(f"[Q2-A PARITY vs Hist_Q3] CellChg diff = {q2a_diff:.3e}")
            assert q2a_diff <= 1.2e-4, f"Q2-A diverged unexpectedly from Hist_Q3: diff={q2a_diff}"

    all_evals: Dict[str, Dict[str, Any]] = {"CE0": eval_ce0, "ArmB": eval_armb, "Hist_Q3": eval_hq3}
    all_evals.update(arm_evals)

    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    ordered_labels = ["CE0", "ArmB", "Hist_Q3", "Q2-A", "Q2-B", "Q2-C", "Q2-D"]
    param_map = {"CE0": 11052, "ArmB": 12014, "Hist_Q3": 147186, **gate_res["param_counts"]}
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

    # Stage 3 Paired Cluster Bootstrap (including Hist_Q3 vs ArmB!)
    val_clusters = bundle["val"]["aging_condition_id"].numpy()
    boot_rows: List[Dict[str, Any]] = []
    boot_pairs = [
        ("Q2-B", "Q2-A"),
        ("Q2-B", "Hist_Q3"),
        ("Q2-B", "Q2-C"),
        ("Q2-B", "Q2-D"),
        ("Q2-B", "ArmB"),
        ("Q2-B", "CE0"),
        ("Hist_Q3", "ArmB"),
        ("Q2-A", "ArmB"),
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

    _write_csv(out_dir / "q2_summary.csv", summary_rows)
    _write_csv(out_dir / "q2_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "q2_paired_bootstrap.csv", boot_rows)

    q2b_s42 = arm_evals["Q2-B"]["pooled_by_seed"][42]["overall"]
    q2b_s24 = arm_evals["Q2-B"]["pooled_by_seed"][2024]["overall"]
    q2b_ov = arm_evals["Q2-B"]["pooled_mean"]["overall"]
    b_s42 = eval_armb["pooled_by_seed"][42]["overall"]
    b_s24 = eval_armb["pooled_by_seed"][2024]["overall"]
    b_ov = eval_armb["pooled_mean"]["overall"]

    beats_b_mean = (q2b_ov["cell_change_mse"] < b_ov["cell_change_mse"]) and (q2b_ov["point_mape_pct"] < b_ov["point_mape_pct"])
    beats_b_both = (
        q2b_s42["cell_change_mse"] < b_s42["cell_change_mse"]
        and q2b_s24["cell_change_mse"] < b_s24["cell_change_mse"]
        and q2b_s42["point_mape_pct"] < b_s42["point_mape_pct"]
        and q2b_s24["point_mape_pct"] < b_s24["point_mape_pct"]
    )

    prov = {
        "status": "PHASE_Q2_DONE",
        "test_accessed": False,
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "torch_version": torch.__version__,
        "mamba_ssm_version": str(getattr(mamba_ssm, "__version__", "unknown")),
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "gpu_gate": gate_res,
        "runtime_logs": runtime_logs,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "verdict": {
            "q2a_vs_hist_q3_cell_chg_abs_diff": float(abs(arm_evals["Q2-A"]["pooled_mean"]["overall"]["cell_change_mse"] - eval_hq3["pooled_mean"]["overall"]["cell_change_mse"])),
            "q2b_2seed_cell_chg_mse": round(q2b_ov["cell_change_mse"], 7),
            "armb_2seed_cell_chg_mse": round(b_ov["cell_change_mse"], 7),
            "q2b_2seed_pt_mape_pct": round(q2b_ov["point_mape_pct"], 5),
            "armb_2seed_pt_mape_pct": round(b_ov["point_mape_pct"], 5),
            "q2b_beats_armb_both_targets_mean": bool(beats_b_mean),
            "q2b_beats_armb_both_targets_both_seeds": bool(beats_b_both),
        },
    }
    write_strict_json(Path(args.prov_json), prov)
    print(f"PHASE_Q2_DONE — STOP (wall={prov['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
