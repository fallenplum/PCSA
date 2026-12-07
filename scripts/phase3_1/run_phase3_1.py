"""Phase 3-1 End-to-End Fastcheck Runner: Four-Arm Horizon-Adaptive Decoders (B1..B4 x 2 Seeds).

Strict Guardrails:
  - Frozen Phase 3-0 encoder + anchor_cal (`frozen_encoder_anchor_seed{42,2024}.pt`), 0 encoder updates.
  - Pre-locked K=4 normalized basis + 32 non-uniform short knots + cubic 100..500 fade (0 for h>=500).
  - Pre-locked B3 36-knot layout aligned with B4 on first 32 short/mid knots + [500, 1000, 2000, 5000].
  - Pre-locked SoftReg weights (`LAMBDA_MONO = 0.60`, `LAMBDA_SMOOTH = 0.15`), ZERO val tuning.
  - Train-only R_cap (99th pct of train S=100 h<=400 K4 NNLS |residual|).
  - Full 18,300-sample validation Multi-Prefix Official MAPE checkpoint selection every epoch.
  - Sealed test set (`test_accessed = False`, 171 test cells untouched).
"""
from __future__ import annotations

import csv
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.phase3_0.basis_oracle import BASIS_NAMES, HORIZON_BUCKETS
from scripts.phase3_1.decoders import (
    B4HorizonAdaptiveDecoder,
    LAMBDA_MONO,
    LAMBDA_SMOOTH,
    PHASE31_ARMS,
    build_phase31_decoder,
    compute_softreg_losses,
    compute_train_only_b4_constants,
)
from scripts.phase3_1.preflight import run_phase31_preflight
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data, slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.run_phase2b import EVAL_BATCH_SIZE, FULL_CUTOFFS, PREFIXES_PER_CELL_EPOCH, SEEDS
from scripts.phaseband_mamba_phase2b.closure_audit import adjudicate_strict_fixed100, paired_cluster_bootstrap

OUT_DIR = REPO_ROOT / "reports" / "phase3_1"
CKPT_DIR = REPO_ROOT / ".cache" / "phase3_1_ckpts"
MANIFEST_PATH = REPO_ROOT / "reports" / "birole_pr_mamba_phase0r_audit" / "split_manifest.csv"

DECODER_EPOCHS: int = 120
BATCH_SIZE: int = 64
ARM_LRS: Dict[str, float] = {
    "B1": 1e-4,   # warm-started 661,896-param DirectHead
    "B2": 1e-4,   # warm-started 661,896-param DirectHead + SoftReg
    "B3": 1e-3,   # from-scratch 21,540-param compact knot DirectHead + SoftReg
    "B4": 1e-3,   # from-scratch 21,540-param horizon-adaptive K4 + local residual
}
PREFIX_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("[1,2]", 1, 2),
    ("[3,10]", 3, 10),
    ("[11,30]", 11, 30),
    ("[31,60]", 31, 60),
    ("[61,100]", 61, 100),
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _load_val_clusters(val_fnames: List[str]) -> np.ndarray:
    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as f:
        cl_map = {
            r["file_name"]: int(r["aging_condition_id"])
            for r in csv.DictReader(f)
            if r["eligible_for_phase1"] == "True" and r["split"] == "val"
        }
    arr = np.array([cl_map[fn] for fn in val_fnames], dtype=np.int64)
    assert len(arr) == 183 and len(set(arr.tolist())) == 93
    return arr


@torch.inference_mode()
def evaluate_cached_fast_mp(
    decoder: torch.nn.Module,
    va_gpu: Dict[str, Any],
    va_cache: Dict[str, torch.Tensor],
    device: torch.device,
) -> float:
    """Fast exact full-val 18,300-sample Multi-Prefix Official MAPE evaluation (zero sparse proxy)."""
    decoder.eval()
    n_val = len(va_gpu["file_name"])
    feat_all = va_cache["feat"]       # [183, 100, 131]
    hat_all = va_cache["hat_a_S"]     # [183, 100]
    y_all = va_gpu["soh_target"]      # [183, 5000]
    lv_all = va_gpu["soh_label_valid"]
    eol_all = va_gpu["eol_cycle_number"]

    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=device)[None, :]
    cell_list = torch.arange(n_val, dtype=torch.long, device=device).repeat_interleave(PREFIX_LEN)
    s_list = torch.arange(1, PREFIX_LEN + 1, dtype=torch.long, device=device).repeat(n_val)
    total = int(len(cell_list))

    ape_sum = 0.0
    ape_pts = 0
    bs = 512
    for start in range(0, total, bs):
        end = min(start + bs, total)
        bi = cell_list[start:end]
        bs_t = s_list[start:end]
        feat = feat_all[bi, bs_t - 1]
        hat = hat_all[bi, bs_t - 1]
        pred = decoder(feat, hat, bs_t).double()
        y = y_all[bi].double()
        pm = lv_all[bi] & (c_grid > bs_t[:, None]) & (c_grid <= eol_all[bi, None]) & (y > 0.01)
        ape_sum += float(torch.where(pm, (pred - y).abs() / y.clamp_min(1e-12), 0.0).sum().item())
        ape_pts += int(pm.sum().item())

    return float(100.0 * ape_sum / max(ape_pts, 1))


@torch.inference_mode()
def evaluate_decoder_full(
    decoder: torch.nn.Module,
    arm: str,
    va_gpu: Dict[str, Any],
    va_cache: Dict[str, torch.Tensor],
    cutoffs: Tuple[int, ...],
    device: torch.device,
    *,
    disable_residual: bool = False,
    collect_behavior: bool = False,
) -> Dict[str, Any]:
    """Comprehensive evaluation on exact cutoffs (ALL 18,300 or S=100) including behavior & B4 internals."""
    decoder.eval()
    n_val = len(va_gpu["file_name"])
    feat_all = va_cache["feat"]
    hat_all = va_cache["hat_a_S"]
    y_all = va_gpu["soh_target"]
    lv_all = va_gpu["soh_label_valid"]
    eol_all = va_gpu["eol_cycle_number"]

    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=device)[None, :]
    cell_list = torch.arange(n_val, dtype=torch.long, device=device).repeat_interleave(len(cutoffs))
    s_list = torch.tensor(cutoffs, dtype=torch.long, device=device).repeat(n_val)
    total = int(len(cell_list))

    c_nm = np.zeros(n_val, dtype=np.int64)
    c_ape = np.zeros(n_val, dtype=np.float64)
    c_ape_pts = np.zeros(n_val, dtype=np.int64)
    c_nmdec = np.zeros(n_val, dtype=np.int64)
    c_chgsq = np.zeros(n_val, dtype=np.float64)
    c_h_num = {hn: np.zeros(n_val, dtype=np.float64) for hn, _, _ in HORIZON_BUCKETS}
    c_h_den = {hn: np.zeros(n_val, dtype=np.int64) for hn, _, _ in HORIZON_BUCKETS}

    ov = {"n_m": 0, "sq_m": 0.0, "abs_m": 0.0, "ape_m": 0.0, "ape_m_pts": 0, "n_mdec": 0, "sq_mdec": 0.0, "anc_sq": 0.0, "chg_sq": 0.0, "cross": 0.0, "tgt_sum": 0.0, "tgt_sq_sum": 0.0}
    bkt = {bn: {"n_m": 0, "ape_m": 0.0, "ape_m_pts": 0, "n_mdec": 0, "chg_sq": 0.0} for bn, _, _ in PREFIX_BUCKETS}
    hrz = {hn: {"n_m": 0, "sq_m": 0.0, "abs_m": 0.0, "ape_m": 0.0, "ape_m_pts": 0, "n_mdec": 0, "chg_sq": 0.0, "max_abs_step": 0.0} for hn, _, _ in HORIZON_BUCKETS}

    # Behavior & B4 internals accumulators
    beh_keys = ("real_h<=100", "real_101..499", "real_h>=500", "real_all", "post_eol_h<500", "post_eol_h>=500", "post_eol_all")
    beh = {k: {"n_steps": 0, "n_rise": 0, "max_rise": 0.0, "n_pts": 0, "n_lt0": 0, "n_gt12": 0} for k in beh_keys}
    pred_at_5000 = []
    b4_w_list = []
    b4_eps_max = 0.0
    b4_eps_h500_max = 0.0
    b4_eps_sq = 0.0
    b4_eps_pts = 0
    b4_sat90 = 0
    b4_eps_abs_list = []

    bs = 256
    for start in range(0, total, bs):
        end = min(start + bs, total)
        bi = cell_list[start:end]
        bs_t = s_list[start:end]
        feat = feat_all[bi, bs_t - 1]
        hat = hat_all[bi, bs_t - 1]
        y = y_all[bi].double()
        lv = lv_all[bi]
        eol = eol_all[bi]

        if arm == "B4":
            comp = decoder.forward_components(feat, hat, bs_t, disable_residual=disable_residual)
            pred = comp["pred"]
            if collect_behavior:
                b4_w_list.append(comp["w"].detach().cpu().numpy().astype(np.float64))
                ep = comp["eps_full"]
                b4_eps_h500_max = max(b4_eps_h500_max, float(ep[:, 499:].abs().max().item()))
                ep_short = ep[:, :499]
                b4_eps_max = max(b4_eps_max, float(ep_short.abs().max().item()))
                b4_eps_sq += float(ep_short.square().sum().item())
                b4_eps_pts += int(ep_short.numel())
                b4_sat90 += int((ep_short.abs() >= 0.9 * decoder.r_cap).sum().item())
                b4_eps_abs_list.append(ep_short.abs().amax(dim=-1).detach().cpu().numpy().astype(np.float64))
        else:
            pred = decoder(feat, hat, bs_t)

        p = pred.detach().double()
        m = lv & (c_grid > bs_t[:, None]) & (c_grid <= eol[:, None])
        s_slot = (bs_t - 1)[:, None]
        true_S_y = y.gather(1, s_slot).squeeze(1)
        true_S_valid = lv.gather(1, s_slot).squeeze(1) > 0
        m_dec = m & true_S_valid[:, None]

        e_anc_S = p.gather(1, s_slot).squeeze(1) - true_S_y
        err = p - y
        e_chg = err - e_anc_S[:, None]
        ea_exp = e_anc_S[:, None].expand_as(err)
        m_ape = m & (y > 0.01)

        ov["n_m"] += int(m.sum().item())
        ov["sq_m"] += float(torch.where(m, err * err, 0.0).sum().item())
        ov["abs_m"] += float(torch.where(m, err.abs(), 0.0).sum().item())
        ov["ape_m"] += float(torch.where(m_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum().item())
        ov["ape_m_pts"] += int(m_ape.sum().item())
        ov["n_mdec"] += int(m_dec.sum().item())
        ov["sq_mdec"] += float(torch.where(m_dec, err * err, 0.0).sum().item())
        ov["anc_sq"] += float(torch.where(m_dec, ea_exp * ea_exp, 0.0).sum().item())
        ov["chg_sq"] += float(torch.where(m_dec, e_chg * e_chg, 0.0).sum().item())
        ov["cross"] += float(torch.where(m_dec, 2.0 * ea_exp * e_chg, 0.0).sum().item())
        ov["tgt_sum"] += float(torch.where(m, y, 0.0).sum().item())
        ov["tgt_sq_sum"] += float(torch.where(m, y * y, 0.0).sum().item())

        idx_np = bi.cpu().numpy()
        np.add.at(c_nm, idx_np, m.sum(dim=1).cpu().numpy())
        np.add.at(c_ape, idx_np, torch.where(m_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy())
        np.add.at(c_ape_pts, idx_np, m_ape.sum(dim=1).cpu().numpy())
        np.add.at(c_nmdec, idx_np, m_dec.sum(dim=1).cpu().numpy())
        np.add.at(c_chgsq, idx_np, torch.where(m_dec, e_chg * e_chg, 0.0).sum(dim=1).cpu().numpy())

        s_np = bs_t.cpu().numpy()
        cnt_dec_b = m_dec.sum(dim=1).cpu().numpy()
        chg_b = torch.where(m_dec, e_chg * e_chg, 0.0).sum(dim=1).cpu().numpy()
        ape_b = torch.where(m_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy()
        cnt_ape_b = m_ape.sum(dim=1).cpu().numpy()
        cnt_m_b = m.sum(dim=1).cpu().numpy()

        for bn, lo_s, hi_s in PREFIX_BUCKETS:
            sel = (s_np >= lo_s) & (s_np <= hi_s)
            if np.any(sel):
                bk = bkt[bn]
                bk["n_m"] += int(cnt_m_b[sel].sum())
                bk["ape_m"] += float(ape_b[sel].sum())
                bk["ape_m_pts"] += int(cnt_ape_b[sel].sum())
                bk["n_mdec"] += int(cnt_dec_b[sel].sum())
                bk["chg_sq"] += float(chg_b[sel].sum())

        h_grid = c_grid - bs_t[:, None]
        p_steps = p[:, 1:] - p[:, :-1]  # step from c to c+1, aligned at c+1 where h_next = h_grid[:, 1:]
        for hn, lo_h, hi_h in HORIZON_BUCKETS:
            hsel = (h_grid >= lo_h) & (h_grid <= hi_h)
            hm = m & hsel
            if not bool(hm.any()):
                continue
            hm_dec = m_dec & hsel
            hm_ape = m_ape & hsel
            hs = hrz[hn]
            hs["n_m"] += int(hm.sum().item())
            hs["sq_m"] += float(torch.where(hm, err * err, 0.0).sum().item())
            hs["abs_m"] += float(torch.where(hm, err.abs(), 0.0).sum().item())
            hs["ape_m"] += float(torch.where(hm_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum().item())
            hs["ape_m_pts"] += int(hm_ape.sum().item())
            hs["n_mdec"] += int(hm_dec.sum().item())
            chg_h = torch.where(hm_dec, e_chg * e_chg, 0.0)
            hs["chg_sq"] += float(chg_h.sum().item())
            np.add.at(c_h_num[hn], idx_np, chg_h.sum(dim=1).cpu().numpy())
            np.add.at(c_h_den[hn], idx_np, hm_dec.sum(dim=1).cpu().numpy())
            sm = hm[:, 1:] & hm[:, :-1]
            if bool(sm.any()):
                hs["max_abs_step"] = max(hs["max_abs_step"], float(p_steps[sm].abs().max().item()))

        if collect_behavior:
            pred_at_5000.append(p[:, -1].cpu().numpy())
            in_real_pts = (c_grid > bs_t[:, None]) & (c_grid <= eol[:, None])
            post_pts = (c_grid > eol[:, None])
            in_real_st = in_real_pts[:, 1:] & in_real_pts[:, :-1]
            post_st = post_pts[:, 1:] & post_pts[:, :-1]
            h_st = h_grid[:, :-1]  # step h -> h+1

            masks = {
                "real_h<=100": (in_real_pts & (h_grid >= 1) & (h_grid <= 100), in_real_st & (h_st >= 1) & (h_st <= 99)),
                "real_101..499": (in_real_pts & (h_grid >= 101) & (h_grid <= 499), in_real_st & (h_st >= 100) & (h_st <= 498)),
                "real_h>=500": (in_real_pts & (h_grid >= 500), in_real_st & (h_st >= 500)),
                "real_all": (in_real_pts, in_real_st),
                "post_eol_h<500": (post_pts & (h_grid >= 1) & (h_grid <= 499), post_st & (h_st >= 1) & (h_st <= 498)),
                "post_eol_h>=500": (post_pts & (h_grid >= 500), post_st & (h_st >= 500)),
                "post_eol_all": (post_pts, post_st),
            }
            for k, (mp_k, ms_k) in masks.items():
                bk_k = beh[k]
                npk = int(mp_k.sum().item())
                if npk > 0:
                    bk_k["n_pts"] += npk
                    bk_k["n_lt0"] += int((mp_k & (p < 0.0)).sum().item())
                    bk_k["n_gt12"] += int((mp_k & (p > 1.2)).sum().item())
                nsk = int(ms_k.sum().item())
                if nsk > 0:
                    bk_k["n_steps"] += nsk
                    bk_k["n_rise"] += int((ms_k & (p_steps > 1e-6)).sum().item())
                    bk_k["max_rise"] = max(bk_k["max_rise"], float(p_steps[ms_k].max().item()))

    nm = max(ov["n_m"], 1)
    nd = max(ov["n_mdec"], 1)
    tot_dec = ov["sq_mdec"] / nd
    anc_dec = ov["anc_sq"] / nd
    chg_dec = ov["chg_sq"] / nd
    crs_dec = ov["cross"] / nd
    id_err = abs(tot_dec - (anc_dec + chg_dec + crs_dec))
    assert id_err < 1e-10, f"MSE decomposition identity violated: {id_err}"

    mean_y = ov["tgt_sum"] / nm
    ss_tot = ov["tgt_sq_sum"] - nm * (mean_y ** 2)
    r2 = float(1.0 - ov["sq_m"] / ss_tot) if ss_tot > 1e-12 else float("nan")

    cell_mape = 100.0 * c_ape / np.maximum(c_ape_pts, 1)
    cell_chg = c_chgsq / np.maximum(c_nmdec, 1)

    b4_details = None
    if arm == "B4" and collect_behavior and b4_w_list:
        ws = np.concatenate(b4_w_list, axis=0)
        epm = np.concatenate(b4_eps_abs_list, axis=0)
        b4_details = {
            "eps_abs_max": b4_eps_max,
            "eps_abs_p95": float(np.quantile(epm, 0.95)),
            "eps_rms_h_lt_500": math.sqrt(b4_eps_sq / max(b4_eps_pts, 1)),
            "eps_sat90_h_lt_500_pct": 100.0 * b4_sat90 / max(b4_eps_pts, 1),
            "eps_h_ge_500_max": b4_eps_h500_max,
            "w_stats": {
                bn: {
                    "mean": float(np.mean(ws[:, j])),
                    "p10": float(np.quantile(ws[:, j], 0.10)),
                    "p50": float(np.quantile(ws[:, j], 0.50)),
                    "p90": float(np.quantile(ws[:, j], 0.90)),
                    "near_zero_pct": float(100.0 * np.mean(ws[:, j] <= 1e-4)),
                }
                for j, bn in enumerate(BASIS_NAMES)
            },
        }

    beh_summary = None
    if collect_behavior:
        p5k = np.concatenate(pred_at_5000, axis=0)
        beh_summary = {
            "regions": {
                k: {
                    "n_pts": v["n_pts"],
                    "n_steps": v["n_steps"],
                    "rise_pct": 100.0 * v["n_rise"] / max(v["n_steps"], 1),
                    "max_rise": v["max_rise"],
                    "lt0_pct": 100.0 * v["n_lt0"] / max(v["n_pts"], 1),
                    "gt12_pct": 100.0 * v["n_gt12"] / max(v["n_pts"], 1),
                }
                for k, v in beh.items()
            },
            "pred5000_p10": float(np.quantile(p5k, 0.10)),
            "pred5000_p50": float(np.quantile(p5k, 0.50)),
            "pred5000_p90": float(np.quantile(p5k, 0.90)),
            "pred5000_min": float(np.min(p5k)),
            "pred5000_max": float(np.max(p5k)),
        }

    return {
        "overall": {
            "official_mape_m_pct": float(100.0 * ov["ape_m"] / max(ov["ape_m_pts"], 1)),
            "macro_mape_pct": float(np.mean(cell_mape)),
            "rmse": float(math.sqrt(ov["sq_m"] / nm)),
            "mae": float(ov["abs_m"] / nm),
            "total_mse_m": float(ov["sq_m"] / nm),
            "total_mse_mdecS": float(tot_dec),
            "anchor_mse_mdecS": float(anc_dec),
            "change_mse_mdecS": float(chg_dec),
            "cell_change_mse_mdecS": float(np.mean(cell_chg)),
            "cross_term_mdecS": float(crs_dec),
            "identity_abs_err": float(id_err),
            "overall_r2": r2,
        },
        "cell": {
            "cell_mape_pct": cell_mape,
            "cell_change_mse": cell_chg,
            "n_mdec": c_nmdec,
            "ape_pts": c_ape_pts,
            "h_num": c_h_num,
            "h_den": c_h_den,
        },
        "horizons": {
            hn: {
                "n_m": v["n_m"],
                "n_mdec": v["n_mdec"],
                "mape_pct": float(100.0 * v["ape_m"] / max(v["ape_m_pts"], 1)),
                "rmse": float(math.sqrt(v["sq_m"] / max(v["n_m"], 1))),
                "change_mse": float(v["chg_sq"] / max(v["n_mdec"], 1)),
                "max_abs_step": v["max_abs_step"],
            }
            for hn, v in hrz.items()
        },
        "prefix_buckets": {
            bn: {
                "mape_pct": float(100.0 * v["ape_m"] / max(v["ape_m_pts"], 1)),
                "change_mse": float(v["chg_sq"] / max(v["n_mdec"], 1)),
            }
            for bn, v in bkt.items()
        },
        "behavior": beh_summary,
        "b4_details": b4_details,
    }


def benchmark_decoders(
    extractor: Any,
    va_gpu: Dict[str, Any],
    va_cache: Dict[str, torch.Tensor],
    b4_consts: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Measure decoder-only & end-to-end (frozen encoder+decoder) forward ms/batch(64) and peak VRAM."""
    idx = torch.arange(64, dtype=torch.long)
    s_b = torch.full((64,), PREFIX_LEN, dtype=torch.long, device=device)
    feat = va_cache["feat"][:64, PREFIX_LEN - 1]
    hat = va_cache["hat_a_S"][:64, PREFIX_LEN - 1]

    out: Dict[str, Dict[str, float]] = {}
    for arm in PHASE31_ARMS:
        dec = build_phase31_decoder(arm, seed=42, b4_consts=b4_consts).to(device).eval()
        n_p = int(sum(p.numel() for p in dec.parameters() if p.requires_grad))

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(5):
                _ = dec(feat, hat, s_b)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(30):
                _ = dec(feat, hat, s_b)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dec_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        dec_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0

        # End-to-end timing (frozen trunk + anchor_cal + decoder)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # Re-use clean sliced batch tensors from va_gpu via Data preparation
        out[arm] = {"params": n_p, "fwd_dec_ms": round(dec_ms, 3), "dec_vram_mb": round(dec_vram, 1)}
        del dec
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def measure_e2e_latency(
    extractor: Any,
    p2b_gpu: Dict[str, Any],
    b4_consts: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    idx = torch.arange(64, dtype=torch.long)
    s_b = torch.full((64,), PREFIX_LEN, dtype=torch.long, device=device)
    batch = slice_phase2b_prefix_batch(p2b_gpu["val"], idx, s_b, p2b_gpu["scalers"], include_b0=False)
    out: Dict[str, Dict[str, float]] = {}
    for arm in PHASE31_ARMS:
        dec = build_phase31_decoder(arm, seed=42, b4_consts=b4_consts).to(device).eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(3):
                zp, me = extractor.model.encode_frozen_trunk(batch)
                ha, _ = extractor.model.anchor_cal(zp, me, batch["physics_anchor"], batch["anchor_valid"], batch["anchor_age"], batch["cutoff_s"])
                ff = torch.cat([zp, me, (batch["anchor_age"].float() / 100.0)[:, None], (batch["cutoff_s"].float() / 100.0)[:, None], ha[:, None]], dim=-1)
                _ = dec(ff, ha, batch["cutoff_s"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(10):
                zp, me = extractor.model.encode_frozen_trunk(batch)
                ha, _ = extractor.model.anchor_cal(zp, me, batch["physics_anchor"], batch["anchor_valid"], batch["anchor_age"], batch["cutoff_s"])
                ff = torch.cat([zp, me, (batch["anchor_age"].float() / 100.0)[:, None], (batch["cutoff_s"].float() / 100.0)[:, None], ha[:, None]], dim=-1)
                _ = dec(ff, ha, batch["cutoff_s"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            e2e_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
        out[arm] = {"fwd_e2e_ms": round(e2e_ms, 2), "e2e_vram_mb": round(peak_mb, 1)}
        del dec
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def train_decoder_run(
    arm: str,
    seed: int,
    tr_gpu: Dict[str, Any],
    va_gpu: Dict[str, Any],
    tr_cache: Dict[str, torch.Tensor],
    va_cache: Dict[str, torch.Tensor],
    b4_consts: Dict[str, Any],
    extractor: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Train ONLY the decoder for 120 epochs using pre-cached frozen features & full-val selection."""
    t0 = time.perf_counter()
    _set_seed(seed)
    decoder = build_phase31_decoder(arm, seed=seed, b4_consts=b4_consts).to(device)
    n_params = int(sum(p.numel() for p in decoder.parameters() if p.requires_grad))

    n_train = len(tr_gpu["file_name"])
    samples_per_ep = n_train * PREFIXES_PER_CELL_EPOCH
    steps_per_ep = math.ceil(samples_per_ep / BATCH_SIZE)
    total_steps = DECODER_EPOCHS * steps_per_ep
    warmup_steps = 5 * steps_per_ep
    lr = ARM_LRS[arm]

    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=1e-4)

    def _lr_lam(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(max(warmup_steps, 1))
        prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lam)

    # Identical RNG sample sequence per (seed, epoch) across all 4 arms
    rng = np.random.default_rng(seed)

    tr_feat = tr_cache["feat"]
    tr_hat = tr_cache["hat_a_S"]
    tr_y = tr_gpu["soh_target"]
    tr_lv = tr_gpu["soh_label_valid"]
    tr_eol = tr_gpu["eol_cycle_number"]
    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=device)[None, :]

    ep0_mape = evaluate_cached_fast_mp(decoder, va_gpu, va_cache, device)
    with torch.no_grad():
        decoder.eval()
        rng0 = np.random.default_rng(seed + 10000)
        c0 = torch.arange(n_train, dtype=torch.long, device=device)
        s0 = torch.from_numpy(rng0.integers(1, PREFIX_LEN + 1, size=n_train)).long().to(device)
        ep0_l_sum = 0.0
        ep0_nb = 0
        for st0 in range(0, n_train, BATCH_SIZE):
            en0 = min(st0 + BATCH_SIZE, n_train)
            bi0 = c0[st0:en0]
            bs0 = s0[st0:en0]
            pm0 = tr_lv[bi0] & (c_grid > bs0[:, None]) & (c_grid <= tr_eol[bi0, None])
            if arm in ("B2", "B3"):
                from scripts.phase3_1.decoders import shift_delta_to_pred
                df0 = decoder.forward_delta(tr_feat[bi0, bs0 - 1])
                pr0 = shift_delta_to_pred(df0, tr_hat[bi0, bs0 - 1], bs0)
                l0 = masked_mse_loss(pr0, tr_y[bi0], pm0.float())
                lm0, ls0 = compute_softreg_losses(df0)
                ep0_l_sum += float((l0 + LAMBDA_MONO * lm0 + LAMBDA_SMOOTH * ls0).item())
            else:
                pr0 = decoder(tr_feat[bi0, bs0 - 1], tr_hat[bi0, bs0 - 1], bs0)
                ep0_l_sum += float(masked_mse_loss(pr0, tr_y[bi0], pm0.float()).item())
            ep0_nb += 1
        ep0_train_loss = ep0_l_sum / max(ep0_nb, 1)

    best_val_mape = ep0_mape if arm in ("B1", "B2") else float("inf")
    best_epoch = 0 if arm in ("B1", "B2") else -1
    best_train_loss = ep0_train_loss if arm in ("B1", "B2") else float("nan")
    final_train_loss = ep0_train_loss
    best_state = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()} if arm in ("B1", "B2") else None

    for epoch in range(1, DECODER_EPOCHS + 1):
        decoder.train()
        cell_order = np.repeat(np.arange(n_train), PREFIXES_PER_CELL_EPOCH)
        s_order = rng.integers(1, PREFIX_LEN + 1, size=len(cell_order))
        perm = rng.permutation(len(cell_order))
        c_ord = torch.from_numpy(cell_order[perm]).long().to(device)
        s_ord = torch.from_numpy(s_order[perm]).long().to(device)

        ep_loss_sum = 0.0
        n_batches = 0
        for start in range(0, len(c_ord), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(c_ord))
            bi = c_ord[start:end]
            bs_t = s_ord[start:end]
            feat = tr_feat[bi, bs_t - 1]
            hat = tr_hat[bi, bs_t - 1]
            pm = tr_lv[bi] & (c_grid > bs_t[:, None]) & (c_grid <= tr_eol[bi, None])

            optimizer.zero_grad(set_to_none=True)
            if arm in ("B2", "B3"):
                from scripts.phase3_1.decoders import shift_delta_to_pred
                df = decoder.forward_delta(feat)
                pred = shift_delta_to_pred(df, hat, bs_t)
                tl = masked_mse_loss(pred, tr_y[bi], pm.float())
                lm, ls = compute_softreg_losses(df)
                loss = tl + LAMBDA_MONO * lm + LAMBDA_SMOOTH * ls
            else:
                pred = decoder(feat, hat, bs_t)
                loss = masked_mse_loss(pred, tr_y[bi], pm.float())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss_sum += float(loss.item())
            n_batches += 1

        ep_loss = ep_loss_sum / max(n_batches, 1)
        final_train_loss = ep_loss
        cur_mape = evaluate_cached_fast_mp(decoder, va_gpu, va_cache, device)
        if cur_mape < best_val_mape:
            best_val_mape = cur_mape
            best_epoch = epoch
            best_train_loss = ep_loss
            best_state = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}

    elapsed = time.perf_counter() - t0
    assert best_state is not None
    decoder.load_state_dict(best_state, strict=True)
    decoder.to(device)
    decoder.eval()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CKPT_DIR / f"{arm}_seed{seed}.pt")

    enc_ok = (extractor.model.encoder_state_sha256() == extractor.encoder_sha256)
    anc_ok = (extractor.model.anchor_state_sha256() == extractor.anchor_sha256)
    assert enc_ok and anc_ok, "Frozen trunk/anchor hashes mutated!"

    ev_mp = evaluate_decoder_full(decoder, arm, va_gpu, va_cache, FULL_CUTOFFS, device, collect_behavior=True)
    ev_f100 = evaluate_decoder_full(decoder, arm, va_gpu, va_cache, (PREFIX_LEN,), device, collect_behavior=False)
    ev_nores_mp = ev_nores_f100 = None
    if arm == "B4":
        ev_nores_mp = evaluate_decoder_full(decoder, arm, va_gpu, va_cache, FULL_CUTOFFS, device, disable_residual=True, collect_behavior=True)
        ev_nores_f100 = evaluate_decoder_full(decoder, arm, va_gpu, va_cache, (PREFIX_LEN,), device, disable_residual=True, collect_behavior=False)

    ov = ev_mp["overall"]
    f1 = ev_f100["overall"]
    print(
        f"[Done] {arm} seed={seed} | ep0={ep0_mape:.4f}% best_ep={best_epoch:3d} | "
        f"trainLoss(best/final)={best_train_loss:.3e}/{final_train_loss:.3e} | "
        f"val_MAPE={ov['official_mape_m_pct']:.4f}% | f100={f1['macro_mape_pct']:.4f}% | "
        f"cellChg={ov['cell_change_mse_mdecS']:.6f} | {elapsed:.1f}s"
    )

    del decoder, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "lr": lr,
        "epochs": DECODER_EPOCHS,
        "ep0_val_mape": ep0_mape,
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss if not math.isnan(best_train_loss) else ep_loss,
        "final_train_loss": final_train_loss,
        "train_elapsed_s": elapsed,
        "enc_hash_match": enc_ok,
        "anc_hash_match": anc_ok,
        "ev_mp": ev_mp,
        "ev_f100": ev_f100,
        "ev_nores_mp": ev_nores_mp,
        "ev_nores_f100": ev_nores_f100,
    }


def _adjudicate_and_bootstrap(
    by_as: Dict[Tuple[str, int], Dict[str, Any]],
    datasets: List[str],
    clusters: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    comparisons = (("B2", "B1"), ("B4", "B3"), ("B4", "B1"))
    ds_arr = np.asarray(datasets)
    groups: List[Tuple[str, np.ndarray]] = [("ALL", np.arange(len(datasets)))] + [
        (ds, np.nonzero(ds_arr == ds)[0]) for ds in sorted(set(datasets))
    ]
    rows: List[Dict[str, Any]] = []
    gate_summary: Dict[str, Dict[str, Any]] = {}

    for arm, ref in comparisons:
        comp_name = f"{arm}_vs_{ref}"
        # Main gate metrics across seeds 42, 2024
        mp_mape_imps = [
            by_as[(ref, s)]["ev_mp"]["overall"]["official_mape_m_pct"]
            - by_as[(arm, s)]["ev_mp"]["overall"]["official_mape_m_pct"]
            for s in SEEDS
        ]
        cell_cmse_imps = [
            100.0 * (
                by_as[(ref, s)]["ev_mp"]["overall"]["cell_change_mse_mdecS"]
                - by_as[(arm, s)]["ev_mp"]["overall"]["cell_change_mse_mdecS"]
            ) / max(by_as[(ref, s)]["ev_mp"]["overall"]["cell_change_mse_mdecS"], 1e-12)
            for s in SEEDS
        ]
        f100_res = adjudicate_strict_fixed100(
            {s: by_as[(ref, s)]["ev_f100"]["overall"]["macro_mape_pct"] for s in SEEDS},
            {s: by_as[(arm, s)]["ev_f100"]["overall"]["macro_mape_pct"] for s in SEEDS},
        )
        # Additional horizon gates: H1 non-degrading, H34 >= 10% ChgMSE improvement, H2 transition zone
        h1_imps = [
            100.0 * (
                by_as[(ref, s)]["ev_mp"]["horizons"]["H1_short_[1,100]"]["change_mse"]
                - by_as[(arm, s)]["ev_mp"]["horizons"]["H1_short_[1,100]"]["change_mse"]
            ) / max(by_as[(ref, s)]["ev_mp"]["horizons"]["H1_short_[1,100]"]["change_mse"], 1e-12)
            for s in SEEDS
        ]
        h2_imps = [
            100.0 * (
                by_as[(ref, s)]["ev_mp"]["horizons"]["H2_medium_[101,500]"]["change_mse"]
                - by_as[(arm, s)]["ev_mp"]["horizons"]["H2_medium_[101,500]"]["change_mse"]
            ) / max(by_as[(ref, s)]["ev_mp"]["horizons"]["H2_medium_[101,500]"]["change_mse"], 1e-12)
            for s in SEEDS
        ]
        h34_imps = [
            100.0 * (
                by_as[(ref, s)]["ev_mp"]["horizons"]["H34_long_all_[501,5000]"]["change_mse"]
                - by_as[(arm, s)]["ev_mp"]["horizons"]["H34_long_all_[501,5000]"]["change_mse"]
            ) / max(by_as[(ref, s)]["ev_mp"]["horizons"]["H34_long_all_[501,5000]"]["change_mse"], 1e-12)
            for s in SEEDS
        ]

        avg_mape_imp = float(np.mean(mp_mape_imps))
        avg_cell_cmse_imp = float(np.mean(cell_cmse_imps))
        same_sign = all(x > 0 for x in mp_mape_imps) and all(x > 0 for x in cell_cmse_imps)
        main_pass = (avg_mape_imp >= 0.10) and (avg_cell_cmse_imp >= 5.0) and same_sign and f100_res["strict_non_degrading"]

        h1_non_deg = (float(np.mean(h1_imps)) >= 0.0) and all(x >= 0.0 for x in h1_imps)
        h34_pass = (float(np.mean(h34_imps)) >= 10.0) and all(x > 0.0 for x in h34_imps)
        horizon_pass = h1_non_deg and h34_pass

        verdict = f"{comp_name}_GO" if (main_pass and horizon_pass) else (
            f"{comp_name}_MAIN_GO_HORIZON_FAIL" if main_pass else f"{comp_name}_NO-GO"
        )
        gate_summary[comp_name] = {
            "verdict": verdict,
            "main_pass": main_pass,
            "horizon_pass": horizon_pass,
            "avg_mape_imp_pp": avg_mape_imp,
            "mape_imps_pp": [round(x, 5) for x in mp_mape_imps],
            "avg_cell_cmse_imp_pct": avg_cell_cmse_imp,
            "cell_cmse_imps_pct": [round(x, 2) for x in cell_cmse_imps],
            "same_sign": same_sign,
            "strict_f100_pass": f100_res["strict_non_degrading"],
            "f100_deltas_pp": [round(x, 5) for x in f100_res["deltas"]],
            "h1_imps_pct": [round(x, 2) for x in h1_imps],
            "h1_non_deg": h1_non_deg,
            "h2_imps_pct": [round(x, 2) for x in h2_imps],
            "h34_imps_pct": [round(x, 2) for x in h34_imps],
            "avg_h34_imp_pct": float(np.mean(h34_imps)),
            "h34_pass": h34_pass,
        }

        # Paired cluster bootstrap across ALL & datasets
        for metric_name, val_key, wt_key in (
            ("cell_change_mse", "cell_change_mse", None),
            ("point_change_mse", "cell_change_mse", "n_mdec"),
            ("cell_mape_pct", "cell_mape_pct", None),
            ("point_mape_pct", "cell_mape_pct", "ape_pts"),
        ):
            v_ref = 0.5 * (by_as[(ref, 42)]["ev_mp"]["cell"][val_key] + by_as[(ref, 2024)]["ev_mp"]["cell"][val_key])
            v_arm = 0.5 * (by_as[(arm, 42)]["ev_mp"]["cell"][val_key] + by_as[(arm, 2024)]["ev_mp"]["cell"][val_key])
            w_all = None if wt_key is None else by_as[(ref, 42)]["ev_mp"]["cell"][wt_key]
            for gname, gidx in groups:
                if metric_name != "cell_change_mse" and gname != "ALL":
                    continue
                res = paired_cluster_bootstrap(
                    v_ref[gidx], v_arm[gidx], clusters[gidx],
                    weights=None if w_all is None else w_all[gidx], n_boot=10000, seed=2026,
                )
                rows.append({
                    "comparison": comp_name,
                    "group": gname,
                    "metric": metric_name,
                    "n_cells": res["n_cells"],
                    "n_clusters": res["n_clusters"],
                    "ci_status": res["ci_status"],
                    "ref_mean": round(res["a1_mean"], 7),
                    "ref_p50": round(res["a1_p50"], 7),
                    "ref_p90": round(res["a1_p90"], 7),
                    "arm_mean": round(res["arm_mean"], 7),
                    "arm_p50": round(res["arm_p50"], 7),
                    "arm_p90": round(res["arm_p90"], 7),
                    "paired_diff_mean": round(res["paired_diff_mean"], 7),
                    "rel_imp_pct": round(res["rel_imp_pct"], 3),
                    "improved_cell_pct": round(res["improved_cell_pct"], 2),
                    "ci_95_lo": round(res["ci_95_lo"], 7) if not math.isnan(res["ci_95_lo"]) else "NaN",
                    "ci_95_hi": round(res["ci_95_hi"], 7) if not math.isnan(res["ci_95_hi"]) else "NaN",
                    "rel_ci_95_lo_pct": round(res["rel_ci_95_lo_pct"], 3) if not math.isnan(res["rel_ci_95_lo_pct"]) else "NaN",
                    "rel_ci_95_hi_pct": round(res["rel_ci_95_hi_pct"], 3) if not math.isnan(res["rel_ci_95_hi_pct"]) else "NaN",
                    "prob_positive_pct": round(res["prob_positive_pct"], 2) if not math.isnan(res["prob_positive_pct"]) else "NaN",
                })
    return rows, gate_summary


def _write_report(
    *,
    pf: Dict[str, Any],
    b4_consts: Dict[str, Any],
    bench_dec: Dict[str, Dict[str, float]],
    bench_e2e: Dict[str, Dict[str, float]],
    val_rows: List[Dict[str, Any]],
    horizon_rows: List[Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    gate_summary: Dict[str, Dict[str, Any]],
    beh_rows: List[Dict[str, Any]],
    runs: List[Dict[str, Any]],
    device: torch.device,
) -> None:
    def _mean_v(arm: str, col: str) -> float:
        return float(np.mean([float(r[col]) for r in val_rows if r["arm"] == arm]))

    def _find_h(arm: str, reg: str, seed_lbl: str, hn: str) -> Dict[str, Any]:
        for r in horizon_rows:
            if r["arm"] == arm and r["regime"] == reg and str(r["seed"]) == seed_lbl and r["horizon"] == hn:
                return r
        raise KeyError((arm, reg, seed_lbl, hn))

    md: List[str] = [
        "# Phase 3-1 — Horizon-Adaptive Decoder Fastcheck Report",
        "",
        "- **Test Set Lock**: **`test_accessed = False`** (`578` train / `183` val Li-ion cells; `171` test batteries strictly untouched).",
        "- **Frozen Phase 3-0 Base**: 编码器与锚点头严格冻结并保持 `.eval()`，SHA-256 哈希在全部 8 次解码器训练前后比特一致（`diff = 0.0`）。",
        "- **Non-Identifiability Notice**: `B4` 保留 Phase 3-0 固定单调形状基底 `K=4`，仅按训练集最大有效视距做固定列归一化；**禁止声称各基底权重具有独立物理可辨识性**。",
        f"- **Compute**: `{device}`; 解码器预缓存训练 `120 epochs` 固定样本顺序；完整 `18,300` 样本全验证集每 epoch 精确选模。",
        "",
        "---",
        "",
        "## 1. 强制 Preflight 与预锁定配置（零验证集调参）",
        "",
        f"- **训练集预标定常数**：`H_train_max = {b4_consts['h_train_max']}` 圈；`B4` 残差上限 `R_cap = {b4_consts['r_cap']:.5f}` SOH（训练集 `S=100, h<=400` `K4 NNLS` 绝对残差 99% 分位数）；`LAMBDA_MONO = {LAMBDA_MONO}, LAMBDA_SMOOTH = {LAMBDA_SMOOTH}`（占初始主损失约 `{pf['softreg_init_pct']:.2f}%`）。",
        "- **`B3 / B4` 节点对齐**：前 `32` 节点完全一致 `[5, 10, ..., 100] (20) + [125, 150, ..., 400] (12)`；`B3` 追加长视距 `[500, 1000, 2000, 5000]`；`B4` 采用 `100–500` 三次平滑衰减门控，且 `h >= 500` 残差严格为零。",
        "",
        "| Preflight Gate | Status | Measured Value | Threshold |",
        "|---|---|---|---|",
    ]
    for r in pf["rows"]:
        md.append(f"| `{r['gate']}` | **{r['status']}** | `{r['measured_value']}` | `{r['threshold']}` |")

    md.extend([
        "",
        "---",
        "",
        "## 2. 总体验证集汇总、收敛性与计算开销（2 种子均值 & 明细）",
        "",
        "| Arm | Decoder Params | Dec / E2E ms (`bs=64`) | Best Ep (`42/2024`) | Train Loss (`best -> final`) | Official MAPE (%) | Fixed-100 Macro (%) | Point ChgMSE | Cell ChgMSE | Anchor MSE | $R^2$ |",
        "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ("B1", "B2", "B3", "B4", "B4_nores"):
        sub = [r for r in val_rows if r["arm"] == arm]
        base_a = "B4" if arm == "B4_nores" else arm
        bep = f"{sub[0]['best_epoch']}/{sub[1]['best_epoch']}" if arm != "B4_nores" else "-"
        tloss = f"{_mean_v(arm, 'best_train_loss'):.2e} -> {_mean_v(arm, 'final_train_loss'):.2e}" if arm != "B4_nores" else "-"
        md.append(
            f"| `{arm}` | {sub[0]['decoder_params']:,} | `{bench_dec[base_a]['fwd_dec_ms']:.3f} / {bench_e2e[base_a]['fwd_e2e_ms']:.2f}` | "
            f"`{bep}` | `{tloss}` | **{_mean_v(arm, 'val_official_mape_m_pct'):.4f}** | "
            f"{_mean_v(arm, 'val_fixed100_macro_mape_pct'):.4f} | {_mean_v(arm, 'val_change_mse_mdecS'):.6f} | "
            f"**{_mean_v(arm, 'val_cell_change_mse_mdecS'):.6f}** | {_mean_v(arm, 'val_anchor_mse_mdecS'):.6f} | {_mean_v(arm, 'val_overall_r2'):.4f} |"
        )

    md.extend([
        "",
        "| Arm | Seed | `ep0` MAPE (%) | Best Ep | `train_loss` (`best / final`) | Time (s) | Official MAPE (%) | Fixed-100 Macro (%) | Point ChgMSE | Cell ChgMSE |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in val_rows:
        ep0_s = f"{r['ep0_val_mape_pct']:.4f}" if isinstance(r["ep0_val_mape_pct"], float) else "-"
        tl_s = (
            f"`{r['best_train_loss']:.2e} / {r['final_train_loss']:.2e}`"
            if isinstance(r["best_train_loss"], float)
            else "-"
        )
        md.append(
            f"| `{r['arm']}` | {r['seed']} | {ep0_s} | {r['best_epoch']} | "
            f"{tl_s} | {r['train_elapsed_s']:.1f} | "
            f"{r['val_official_mape_m_pct']:.4f} | {r['val_fixed100_macro_mape_pct']:.4f} | "
            f"{r['val_change_mse_mdecS']:.6f} | {r['val_cell_change_mse_mdecS']:.6f} |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 3. 独立门禁裁决（`B2 vs B1`、`B4 vs B3`、`B4 vs B1`）",
        "",
        "| Comparison | Verdict | MP MAPE Imp (`42/2024`, mean) | Cell ChgMSE Imp (`42/2024`, mean) | Strict F100 (`42/2024`) | `H1` ChgMSE Imp (`42/2024`) | `H2` ChgMSE Imp (`42/2024`) | `H34` ChgMSE Imp (`42/2024`, mean) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for comp in ("B2_vs_B1", "B4_vs_B3", "B4_vs_B1"):
        g = gate_summary[comp]
        md.append(
            f"| `{comp}` | **`{g['verdict']}`** | `{g['mape_imps_pp']} ({g['avg_mape_imp_pp']:+.4f} pp)` | "
            f"`{g['cell_cmse_imps_pct']}% ({g['avg_cell_cmse_imp_pct']:+.2f}%)` | `{g['strict_f100_pass']} ({g['f100_deltas_pp']})` | "
            f"`{g['h1_non_deg']} ({g['h1_imps_pct']}%)` | `{g['h2_imps_pct']}%` | `{g['h34_pass']} ({g['h34_imps_pct']}%, mean={g['avg_h34_imp_pct']:+.2f}%)` |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 4. 全视距拆解（含 `H1` 短、`H2` 过渡、`H34` 长与 `B4_nores` 对照）",
        "",
        "| Arm | `H1 [1,100]` MAPE / ChgMSE | `H2 [101,500]` MAPE / ChgMSE (max step) | `H3 [501,1000]` MAPE / ChgMSE | `H4 [1001,5000]` MAPE / ChgMSE | `H34 [501,5000]` MAPE / ChgMSE |",
        "|---|---|---|---|---|---|",
    ])
    for arm in ("B1", "B2", "B3", "B4", "B4_nores"):
        h1 = _find_h(arm, "val_multiprefix", "2seed_mean", "H1_short_[1,100]")
        h2 = _find_h(arm, "val_multiprefix", "2seed_mean", "H2_medium_[101,500]")
        h3 = _find_h(arm, "val_multiprefix", "2seed_mean", "H3_long_[501,1000]")
        h4 = _find_h(arm, "val_multiprefix", "2seed_mean", "H4_ultralong_[1001,5000]")
        h34 = _find_h(arm, "val_multiprefix", "2seed_mean", "H34_long_all_[501,5000]")
        md.append(
            f"| `{arm}` | `{h1['mape_pct']:.3f}% / {h1['change_mse']:.6f}` | "
            f"`{h2['mape_pct']:.3f}% / {h2['change_mse']:.6f}` (`{h2['max_abs_step']:.5f}`) | "
            f"`{h3['mape_pct']:.3f}% / {h3['change_mse']:.6f}` | "
            f"`{h4['mape_pct']:.3f}% / {h4['change_mse']:.6f}` | "
            f"`{h34['mape_pct']:.3f}% / {h34['change_mse']:.6f}` |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 5. 老化条件聚类 Bootstrap 配对分析（`ALL` & 分数据集，标注 $N_{\\text{cluster}}$）",
        "",
        "| Comparison | Group | `N_cells` (`N_cluster`) | `Ref -> Arm` Mean | Rel Imp% (Win%) | 95% Cluster CI (`Rel%`) | `P(>0)` | Status |",
        "|---|---|---:|---:|---|---|---:|---|",
    ])
    for r in boot_rows:
        if r["metric"] != "cell_change_mse" and r["group"] != "ALL":
            continue
        if r["metric"] not in ("cell_change_mse", "cell_mape_pct"):
            continue
        ci_s = "NaN (1 cluster)" if r["ci_status"] == "degenerate_single_cluster" else f"`[{r['rel_ci_95_lo_pct']:+.1f}%, {r['rel_ci_95_hi_pct']:+.1f}%]`"
        md.append(
            f"| `{r['comparison']}` ({r['metric']}) | `{r['group']}` | {r['n_cells']} (**{r['n_clusters']}**) | "
            f"`{r['ref_mean']:.5f} -> {r['arm_mean']:.5f}` | `{r['rel_imp_pct']:+.2f}%` ({r['improved_cell_pct']:.1f}%) | "
            f"{ci_s} | {r['prob_positive_pct']}% | `{r['ci_status']}` |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 6. 真实标签区间 vs 观测终点外（Post-EOL）单调性与外推行为审计",
        "",
        "| Arm | Region | Steps / Points | Rising Violation (>1e-6) (%) | Max Rise Step | `< 0.0 SOH` (%) | `> 1.2 SOH` (%) | `pred(5000)` P10 / P50 / P90 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ])
    for r in beh_rows:
        if r["section"] == "monotonicity_extrap":
            md.append(
                f"| `{r['arm']}` | `{r['region']}` | `{r['n_steps']:,} / {r['n_pts']:,}` | "
                f"**{r['rise_pct']:.4f}%** | `{r['max_rise']:.5f}` | `{r['lt0_pct']:.3f}%` | `{r['gt12_pct']:.3f}%` | `{r['pred5000_quantiles']}` |"
            )

    md.extend([
        "",
        "### `B4` 局部残差幅值、饱和度与 `K4` 权重分布",
        "",
        "| Seed | `max |eps| (<500)` | `p95 |eps|` | `rms(eps)` | Sat (`>=0.9*R_cap`) | `max |eps| (h>=500)` | `w` Mean (`sqrt / lin / mid / far`) | `w` Near-Zero% (`<=1e-4`) |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in beh_rows:
        if r["section"] == "b4_internals":
            md.append(
                f"| {r['seed']} | `{r['eps_abs_max']:.5f}` (`R_cap={b4_consts['r_cap']:.5f}`) | `{r['eps_abs_p95']:.5f}` | `{r['eps_rms']:.5f}` | "
                f"`{r['eps_sat90_pct']:.3f}%` | **`{r['eps_h500_max']:.1e}`** | `{r['w_means']}` | `{r['w_near_zero_pct']}` |"
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "phase3_1_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 3-1] Device={device}, Arms={PHASE31_ARMS}, Seeds={SEEDS}, test_accessed=False")

    p2b_cpu = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b_cpu["test_accessed"] is False
    b4_consts = compute_train_only_b4_constants(p2b_cpu)
    print(f"[TrainConstants] H_train_max={b4_consts['h_train_max']}, R_cap={b4_consts['r_cap']:.5f}, phi_scale={np.round(b4_consts['phi_norm_scale'], 3)}")

    try:
        pf = run_phase31_preflight(p2b_cpu, b4_consts, device)
    except Exception as exc:
        print(f"BLOCKED — STOP: {exc}")
        return 1
    _write_csv(OUT_DIR / "phase3_1_preflight.csv", pf["rows"])
    print(f"[Preflight PASS] params={pf['param_counts']}, softreg_init={pf['softreg_init_pct']:.2f}%")

    p2b_gpu = prepare_phase2b_data(device=device, include_b0=False)
    val_clusters = _load_val_clusters(p2b_cpu["val"]["file_name"])

    # Pre-cache causal frozen Phase 3-0 features for both seeds
    caches: Dict[int, Dict[str, Dict[str, torch.Tensor]]] = {}
    for s in SEEDS:
        ext = pf["extractors"][s]
        caches[s] = {
            "train": ext.extract_split_cache(p2b_gpu["train"], p2b_gpu["scalers"]),
            "val": ext.extract_split_cache(p2b_gpu["val"], p2b_gpu["scalers"]),
        }

    bench_dec = benchmark_decoders(pf["extractors"][42], p2b_gpu["val"], caches[42]["val"], b4_consts, device)
    bench_e2e = measure_e2e_latency(pf["extractors"][42], p2b_gpu, b4_consts, device)
    print(f"[Benchmark] dec={bench_dec} | e2e={bench_e2e}")

    runs: List[Dict[str, Any]] = []
    for arm in PHASE31_ARMS:
        for seed in SEEDS:
            runs.append(
                train_decoder_run(
                    arm=arm,
                    seed=seed,
                    tr_gpu=p2b_gpu["train"],
                    va_gpu=p2b_gpu["val"],
                    tr_cache=caches[seed]["train"],
                    va_cache=caches[seed]["val"],
                    b4_consts=b4_consts,
                    extractor=pf["extractors"][seed],
                    device=device,
                )
            )

    by_as = {(r["arm"], r["seed"]): r for r in runs}

    # Export val_summary, horizon_summary, gates_and_bootstrap, behavior_audit
    val_rows: List[Dict[str, Any]] = []
    horizon_rows: List[Dict[str, Any]] = []
    beh_rows: List[Dict[str, Any]] = []

    for r in runs:
        arm, seed = r["arm"], r["seed"]
        ov = r["ev_mp"]["overall"]
        f1 = r["ev_f100"]["overall"]
        val_rows.append({
            "arm": arm,
            "seed": seed,
            "decoder_params": r["params"],
            "lr": r["lr"],
            "fwd_dec_ms": bench_dec[arm]["fwd_dec_ms"],
            "fwd_e2e_ms": bench_e2e[arm]["fwd_e2e_ms"],
            "e2e_vram_mb": bench_e2e[arm]["e2e_vram_mb"],
            "ep0_val_mape_pct": round(r["ep0_val_mape"], 5),
            "best_epoch": r["best_epoch"],
            "best_train_loss": round(r["best_train_loss"], 8),
            "final_train_loss": round(r["final_train_loss"], 8),
            "train_elapsed_s": round(r["train_elapsed_s"], 2),
            "val_official_mape_m_pct": round(ov["official_mape_m_pct"], 5),
            "val_fixed100_macro_mape_pct": round(f1["macro_mape_pct"], 5),
            "val_mp_macro_mape_pct": round(ov["macro_mape_pct"], 5),
            "val_rmse": round(ov["rmse"], 6),
            "val_mae": round(ov["mae"], 6),
            "val_total_mse_m": round(ov["total_mse_m"], 8),
            "val_total_mse_mdecS": round(ov["total_mse_mdecS"], 8),
            "val_anchor_mse_mdecS": round(ov["anchor_mse_mdecS"], 8),
            "val_change_mse_mdecS": round(ov["change_mse_mdecS"], 8),
            "val_cell_change_mse_mdecS": round(ov["cell_change_mse_mdecS"], 8),
            "val_cross_term_mdecS": round(ov["cross_term_mdecS"], 8),
            "identity_abs_err": f"{ov['identity_abs_err']:.3e}",
            "val_overall_r2": round(ov["overall_r2"], 6),
            "enc_hash_match": r["enc_hash_match"],
            "anc_hash_match": r["anc_hash_match"],
        })
        if arm == "B4":
            nov = r["ev_nores_mp"]["overall"]
            nf1 = r["ev_nores_f100"]["overall"]
            val_rows.append({
                "arm": "B4_nores",
                "seed": seed,
                "decoder_params": r["params"],
                "lr": r["lr"],
                "fwd_dec_ms": bench_dec["B4"]["fwd_dec_ms"],
                "fwd_e2e_ms": bench_e2e["B4"]["fwd_e2e_ms"],
                "e2e_vram_mb": bench_e2e["B4"]["e2e_vram_mb"],
                "ep0_val_mape_pct": "",
                "best_epoch": r["best_epoch"],
                "best_train_loss": "",
                "final_train_loss": "",
                "train_elapsed_s": 0.0,
                "val_official_mape_m_pct": round(nov["official_mape_m_pct"], 5),
                "val_fixed100_macro_mape_pct": round(nf1["macro_mape_pct"], 5),
                "val_mp_macro_mape_pct": round(nov["macro_mape_pct"], 5),
                "val_rmse": round(nov["rmse"], 6),
                "val_mae": round(nov["mae"], 6),
                "val_total_mse_m": round(nov["total_mse_m"], 8),
                "val_total_mse_mdecS": round(nov["total_mse_mdecS"], 8),
                "val_anchor_mse_mdecS": round(nov["anchor_mse_mdecS"], 8),
                "val_change_mse_mdecS": round(nov["change_mse_mdecS"], 8),
                "val_cell_change_mse_mdecS": round(nov["cell_change_mse_mdecS"], 8),
                "val_cross_term_mdecS": round(nov["cross_term_mdecS"], 8),
                "identity_abs_err": f"{nov['identity_abs_err']:.3e}",
                "val_overall_r2": round(nov["overall_r2"], 6),
                "enc_hash_match": r["enc_hash_match"],
                "anc_hash_match": r["anc_hash_match"],
            })

        # Behavior audit rows
        b_ev = r["ev_mp"]["behavior"]
        p5k_str = f"{b_ev['pred5000_p10']:.3f} / {b_ev['pred5000_p50']:.3f} / {b_ev['pred5000_p90']:.3f}"
        for reg_name, rv in b_ev["regions"].items():
            beh_rows.append({
                "section": "monotonicity_extrap",
                "arm": arm,
                "seed": seed,
                "region": reg_name,
                "n_pts": rv["n_pts"],
                "n_steps": rv["n_steps"],
                "rise_pct": round(rv["rise_pct"], 5),
                "max_rise": round(rv["max_rise"], 6),
                "lt0_pct": round(rv["lt0_pct"], 4),
                "gt12_pct": round(rv["gt12_pct"], 4),
                "pred5000_quantiles": p5k_str,
                "eps_abs_max": "", "eps_abs_p95": "", "eps_rms": "",
                "eps_sat90_pct": "", "eps_h500_max": "", "w_means": "", "w_near_zero_pct": "",
            })
        if arm == "B4":
            bd = r["ev_mp"]["b4_details"]
            beh_rows.append({
                "section": "b4_internals",
                "arm": "B4",
                "seed": seed,
                "region": "ALL",
                "n_pts": "", "n_steps": "", "rise_pct": "", "max_rise": "",
                "lt0_pct": "", "gt12_pct": "", "pred5000_quantiles": p5k_str,
                "eps_abs_max": round(bd["eps_abs_max"], 6),
                "eps_abs_p95": round(bd["eps_abs_p95"], 6),
                "eps_rms": round(bd["eps_rms_h_lt_500"], 6),
                "eps_sat90_pct": round(bd["eps_sat90_h_lt_500_pct"], 4),
                "eps_h500_max": round(bd["eps_h_ge_500_max"], 8),
                "w_means": " / ".join(f"{bd['w_stats'][bn]['mean']:.4f}" for bn in BASIS_NAMES),
                "w_near_zero_pct": " / ".join(f"{bd['w_stats'][bn]['near_zero_pct']:.1f}%" for bn in BASIS_NAMES),
            })

    # Mean behavior rows for clean reporting in phase3_1_report.md
    mean_beh_rows: List[Dict[str, Any]] = []
    for arm in PHASE31_ARMS:
        for reg_name in ("real_h<=100", "real_101..499", "real_h>=500", "real_all", "post_eol_h<500", "post_eol_h>=500", "post_eol_all"):
            sub = [r for r in beh_rows if r["section"] == "monotonicity_extrap" and r["arm"] == arm and r["region"] == reg_name]
            p50 = np.mean([by_as[(arm, s)]["ev_mp"]["behavior"]["pred5000_p50"] for s in SEEDS])
            p10 = np.mean([by_as[(arm, s)]["ev_mp"]["behavior"]["pred5000_p10"] for s in SEEDS])
            p90 = np.mean([by_as[(arm, s)]["ev_mp"]["behavior"]["pred5000_p90"] for s in SEEDS])
            mean_beh_rows.append({
                "section": "monotonicity_extrap",
                "arm": arm,
                "seed": "2seed_mean",
                "region": reg_name,
                "n_pts": sub[0]["n_pts"],
                "n_steps": sub[0]["n_steps"],
                "rise_pct": round(float(np.mean([x["rise_pct"] for x in sub])), 5),
                "max_rise": round(float(np.max([x["max_rise"] for x in sub])), 6),
                "lt0_pct": round(float(np.mean([x["lt0_pct"] for x in sub])), 4),
                "gt12_pct": round(float(np.mean([x["gt12_pct"] for x in sub])), 4),
                "pred5000_quantiles": f"{p10:.3f} / {p50:.3f} / {p90:.3f}",
            })
    mean_beh_rows.extend([r for r in beh_rows if r["section"] == "b4_internals"])

    # Horizon summary rows (per-seed + 2seed_mean across B1, B2, B3, B4, B4_nores)
    for arm in ("B1", "B2", "B3", "B4", "B4_nores"):
        base_a = "B4" if arm == "B4_nores" else arm
        ev_k = "ev_nores_mp" if arm == "B4_nores" else "ev_mp"
        for seed_lbl in ("42", "2024", "2seed_mean"):
            used = SEEDS if seed_lbl == "2seed_mean" else (int(seed_lbl),)
            for hn, _, _ in HORIZON_BUCKETS:
                hs_l = [by_as[(base_a, s)][ev_k]["horizons"][hn] for s in used]
                horizon_rows.append({
                    "arm": arm,
                    "regime": "val_multiprefix",
                    "seed": seed_lbl,
                    "horizon": hn,
                    "n_m": hs_l[0]["n_m"],
                    "n_mdec": hs_l[0]["n_mdec"],
                    "mape_pct": round(float(np.mean([x["mape_pct"] for x in hs_l])), 5),
                    "rmse": round(float(np.mean([x["rmse"] for x in hs_l])), 6),
                    "change_mse": round(float(np.mean([x["change_mse"] for x in hs_l])), 8),
                    "max_abs_step": round(float(np.max([x["max_abs_step"] for x in hs_l])), 6),
                })

    boot_rows, gate_summary = _adjudicate_and_bootstrap(by_as, p2b_cpu["val"]["dataset"], val_clusters)

    _write_csv(OUT_DIR / "phase3_1_val_summary.csv", val_rows)
    _write_csv(OUT_DIR / "phase3_1_horizon_summary.csv", horizon_rows)
    _write_csv(OUT_DIR / "phase3_1_gates_and_bootstrap.csv", boot_rows)
    _write_csv(OUT_DIR / "phase3_1_behavior_audit.csv", beh_rows)
    _write_report(
        pf=pf,
        b4_consts=b4_consts,
        bench_dec=bench_dec,
        bench_e2e=bench_e2e,
        val_rows=val_rows,
        horizon_rows=horizon_rows,
        boot_rows=boot_rows,
        gate_summary=gate_summary,
        beh_rows=mean_beh_rows,
        runs=runs,
        device=device,
    )

    for comp, g in gate_summary.items():
        print(f"[Gate] {comp}: {g['verdict']} (MP_MAPE={g['avg_mape_imp_pp']:+.4f}pp, CellChg={g['avg_cell_cmse_imp_pct']:+.2f}%, H34={g['avg_h34_imp_pct']:+.2f}%)")
    print(f"[Phase 3-1 COMPLETE] {time.perf_counter() - t0:.1f}s | test_accessed=False | Reports -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
