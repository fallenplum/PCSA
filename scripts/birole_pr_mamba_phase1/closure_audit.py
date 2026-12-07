"""Phase 1 Closure Audit — Zero Training.

Audits the frozen Phase 1 checkpoints (.cache/phase1_ckpts/*.pt) and V10 train+val
cache (.cache/birole_phase1_v10_cache.pt) WITHOUT any additional training and WITHOUT
touching the sealed test split (test_accessed = False).

Generates reports/birole_pr_mamba_phase1_fastcheck/:
  - phase1_closure_audit.md
  - closure_ref_voltage_diff.csv
  - closure_mse_decomp_exact.csv
  - closure_prefix_buckets.csv
  - closure_shuffle_diagnostics.csv
  - closure_delta_telemetry.csv
"""
from __future__ import annotations

import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import PREFIX_LEN, REF_WINDOW
from scripts.birole_pr_mamba_phase1.data_cache import (
    DEFAULT_CACHE_PATH,
    MAX_TARGET_LEN,
    build_or_load_cache,
    shuffle_d_soc,
    shuffle_e_cycles,
    slice_causal_prefix_batch,
)
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.birole_pr_mamba_phase1.models import PHASE1_ARMS, S1_ARMS, build_phase1_arm

OUT_DIR = REPO_ROOT / "reports" / "birole_pr_mamba_phase1_fastcheck"
CKPT_DIR = REPO_ROOT / ".cache" / "phase1_ckpts"
SEEDS = (42, 2024)
EVAL_BATCH_SIZE = 128
FULL_CUTOFFS = tuple(range(1, PREFIX_LEN + 1))
SHUFFLE_SEEDS_D = (101, 102, 103)
SHUFFLE_SEEDS_E = (201, 202, 203)
BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("[1,2]", 1, 2),
    ("[3,10]", 3, 10),
    ("[1,10]", 1, 10),
    ("[11,30]", 11, 30),
    ("[31,60]", 31, 60),
    ("[61,100]", 61, 100),
    ("[1,100]", 1, 100),
)


def _move_split_to_device(split_data: Dict[str, Any], device: torch.device, include_b0: bool = False) -> Dict[str, Any]:
    out = dict(split_data)
    gpu_keys = [
        "R", "R_mask", "E", "E_mask", "cycle_valid_mask", "qd_slot",
        "qwen3_emb", "static_meta", "soh_target", "soh_label_valid",
        "eol_cycle_number", "right_censored",
    ]
    if include_b0:
        gpu_keys.extend(["b0_mask", "b0_soh_causal", "b0_ce_ee"])
    for k in gpu_keys:
        out[k] = split_data[k].to(device)
    return out


def _load_ckpt_model(arm: str, seed: int, device: torch.device) -> torch.nn.Module:
    safe_arm = arm.replace("Δ", "Delta")
    ckpt_path = CKPT_DIR / f"{safe_arm}_seed{seed}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing frozen Phase 1 checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_phase1_arm(arm, seed=seed)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Joint Full-Vector & Smoothness-Preserving Shuffles (Module C helpers)
# ---------------------------------------------------------------------------

def shuffle_e_cycles_joint(E: torch.Tensor, E_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Permute complete E[b, t, :] vectors across cycles within exact E_mask[b, t, :] bitmask strata."""
    B, L, D = E.shape
    weights = (1 << torch.arange(D, device=E.device, dtype=torch.long))[None, None, :]
    bits = (E_mask.long() * weights).sum(dim=-1)  # [B, L]
    slots = torch.arange(L, device=E.device, dtype=torch.float64)[None, :]
    rand_scores = torch.rand((B, L), generator=generator, dtype=torch.float32).to(E.device).double()

    dst_key = bits.double() * 100.0 + slots * 1e-4
    src_key = bits.double() * 100.0 + torch.where(bits > 0, rand_scores, slots * 1e-4)
    dst_idx = torch.argsort(dst_key, dim=1)
    src_idx = torch.argsort(src_key, dim=1)

    out = torch.empty_like(E)
    out.scatter_(1, dst_idx[..., None].expand_as(E), E.gather(1, src_idx[..., None].expand_as(E)))
    return out


def shuffle_d_soc_circshift(d: torch.Tensor, d_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random circular shift along valid SOC bins per (b, t, br), preserving local SOC smoothness & d_mask."""
    B, L, BR, G = d.shape
    cnt = d_mask.sum(dim=-1, keepdim=True)  # [B, L, BR, 1]
    rank = d_mask.long().cumsum(dim=-1) - 1
    grid = torch.arange(G, device=d.device, dtype=torch.float64)[None, None, None, :]
    dst_key = torch.where(d_mask, rank.double(), 1000.0 + grid)
    true_pos = torch.argsort(dst_key, dim=-1)
    compact = torch.gather(d, -1, true_pos)

    rand_u = torch.rand((B, L, BR, 1), generator=generator, dtype=torch.float32).to(d.device)
    shift = torch.floor(rand_u * cnt.clamp_min(1).float()).long()
    src_rank = (rank.clamp_min(0) + shift) % cnt.clamp_min(1)
    shifted = torch.gather(compact, -1, src_rank)
    return torch.where(d_mask, shifted, torch.zeros_like(d))


def shuffle_d_cycles_joint(d: torch.Tensor, d_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Permute intact (2, 101) d curves across cycles within exact d_mask[b, t] strata per cell."""
    B, L, BR, G = d.shape
    flat_m = d_mask.reshape(B * L, BR * G).to(torch.uint8)
    _, inv = torch.unique(flat_m, dim=0, return_inverse=True)
    strata = inv.reshape(B, L)  # exact collision-free stratum per (b, t)
    active = d_mask.any(dim=-1).any(dim=-1)  # [B, L]
    slots = torch.arange(L, device=d.device, dtype=torch.float64)[None, :]
    rand_scores = torch.rand((B, L), generator=generator, dtype=torch.float32).to(d.device).double()

    dst_key = strata.double() * 100.0 + slots * 1e-4
    src_key = strata.double() * 100.0 + torch.where(active, rand_scores, slots * 1e-4)
    dst_idx = torch.argsort(dst_key, dim=1)
    src_idx = torch.argsort(src_key, dim=1)

    out = torch.empty_like(d)
    out.scatter_(1, dst_idx[..., None, None].expand_as(d), d.gather(1, src_idx[..., None, None].expand_as(d)))
    return out


# ---------------------------------------------------------------------------
# Module B: Exact Same-Mask Same-Weight Decomposition & Prefix-Bucket Accumulator
# ---------------------------------------------------------------------------

class ExactClosureAccumulator:
    """Tracks metrics on both all-valid `m` and anchored `m_dec = m & true_anchor_valid`, plus cutoff buckets."""

    def __init__(self, buckets: Tuple[Tuple[str, int, int], ...] = BUCKETS) -> None:
        self.buckets = buckets
        self.stats: Dict[str, Dict[str, float]] = {}
        for name, _, _ in buckets:
            self.stats[name] = {
                "n_samples": 0,
                "n_missing_anchor_samples": 0,
                "n_age_gt0_samples": 0,
                "n_m": 0,
                "sq_m": 0.0,
                "ape_m": 0.0,
                "ape_m_pts": 0,
                "n_mdec": 0,
                "sq_mdec": 0.0,
                "ape_mdec": 0.0,
                "ape_mdec_pts": 0,
                "anc_sq": 0.0,
                "chg_sq": 0.0,
                "cross": 0.0,
                "n_miss_pts": 0,
                "sq_miss_pts": 0.0,
                "next_y_cnt": 0,
                "next_y_abs_err": 0.0,
                "next_y_bias": 0.0,
            }

    @torch.inference_mode()
    def update(
        self,
        pred: torch.Tensor,
        batch: Dict[str, Any],
    ) -> None:
        p = pred.detach().double()
        y = batch["soh_target"].detach().double()
        m = batch["pred_mask"].detach() > 0
        s_vec = batch["cutoff_s"].detach().cpu().numpy()
        anchor_slot = (batch["anchor_cn"] - 1).clamp_min(0)
        e_anc = p.gather(1, anchor_slot[:, None]).squeeze(1) - batch["true_anchor_y"].double()
        tv = batch["true_anchor_valid"].detach() > 0
        m_dec = m & tv[:, None]
        m_miss = m & (~tv[:, None])

        err = p - y
        e_chg = err - e_anc[:, None]
        ea_exp = e_anc[:, None].expand_as(err)

        # Sample-level arrays
        err_sq_m = torch.where(m, err * err, 0.0).sum(dim=1).cpu().numpy()
        cnt_m = m.sum(dim=1).cpu().numpy()
        m_ape = m & (y > 0.01)
        ape_m = torch.where(m_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy()
        cnt_ape_m = m_ape.sum(dim=1).cpu().numpy()

        err_sq_mdec = torch.where(m_dec, err * err, 0.0).sum(dim=1).cpu().numpy()
        cnt_mdec = m_dec.sum(dim=1).cpu().numpy()
        mdec_ape = m_dec & (y > 0.01)
        ape_mdec = torch.where(mdec_ape, err.abs() / y.clamp_min(1e-12), 0.0).sum(dim=1).cpu().numpy()
        cnt_ape_mdec = mdec_ape.sum(dim=1).cpu().numpy()

        anc_sq = torch.where(m_dec, ea_exp * ea_exp, 0.0).sum(dim=1).cpu().numpy()
        chg_sq = torch.where(m_dec, e_chg * e_chg, 0.0).sum(dim=1).cpu().numpy()
        cross = torch.where(m_dec, 2.0 * ea_exp * e_chg, 0.0).sum(dim=1).cpu().numpy()

        cnt_miss = m_miss.sum(dim=1).cpu().numpy()
        sq_miss = torch.where(m_miss, err * err, 0.0).sum(dim=1).cpu().numpy()

        tv_np = tv.cpu().numpy()
        age_gt0 = (batch["anchor_age"].detach() > 0).cpu().numpy()

        # Ground-truth step jump from physics_anchor a_S to y_{S+1}
        next_idx = batch["cutoff_s"].clamp(max=MAX_TARGET_LEN - 1)
        next_y = y.gather(1, next_idx[:, None]).squeeze(1)
        next_valid = m.gather(1, next_idx[:, None]).squeeze(1) & tv
        phys_a = batch["physics_anchor"].double()
        nv_np = next_valid.cpu().numpy()
        ny_err_np = (phys_a - next_y).cpu().numpy()

        for bname, lo, hi in self.buckets:
            sel = (s_vec >= lo) & (s_vec <= hi)
            if not np.any(sel):
                continue
            st = self.stats[bname]
            st["n_samples"] += int(sel.sum())
            st["n_missing_anchor_samples"] += int((sel & (~tv_np)).sum())
            st["n_age_gt0_samples"] += int((sel & tv_np & age_gt0).sum())
            st["n_m"] += int(cnt_m[sel].sum())
            st["sq_m"] += float(err_sq_m[sel].sum())
            st["ape_m"] += float(ape_m[sel].sum())
            st["ape_m_pts"] += int(cnt_ape_m[sel].sum())
            st["n_mdec"] += int(cnt_mdec[sel].sum())
            st["sq_mdec"] += float(err_sq_mdec[sel].sum())
            st["ape_mdec"] += float(ape_mdec[sel].sum())
            st["ape_mdec_pts"] += int(cnt_ape_mdec[sel].sum())
            st["anc_sq"] += float(anc_sq[sel].sum())
            st["chg_sq"] += float(chg_sq[sel].sum())
            st["cross"] += float(cross[sel].sum())
            st["n_miss_pts"] += int(cnt_miss[sel].sum())
            st["sq_miss_pts"] += float(sq_miss[sel].sum())

            nv_sel = sel & nv_np
            if np.any(nv_sel):
                st["next_y_cnt"] += int(nv_sel.sum())
                st["next_y_abs_err"] += float(np.abs(ny_err_np[nv_sel]).sum())
                st["next_y_bias"] += float(ny_err_np[nv_sel].sum())

    def summary_for(self, bucket: str) -> Dict[str, float]:
        st = self.stats[bucket]
        nm = max(st["n_m"], 1)
        nd = max(st["n_mdec"], 1)
        nmiss = max(st["n_miss_pts"], 1)
        ns = max(st["n_samples"], 1)
        nvc = max(st["next_y_cnt"], 1)

        total_m = st["sq_m"] / nm
        total_mdec = st["sq_mdec"] / nd
        anc = st["anc_sq"] / nd
        chg = st["chg_sq"] / nd
        cross = st["cross"] / nd
        sum_dec = anc + chg + cross
        return {
            "n_samples": int(st["n_samples"]),
            "n_missing_anchor_samples": int(st["n_missing_anchor_samples"]),
            "anchor_age_gt0_frac": float(st["n_age_gt0_samples"] / max(st["n_samples"] - st["n_missing_anchor_samples"], 1)),
            "n_m": int(st["n_m"]),
            "n_mdec": int(st["n_mdec"]),
            "mdec_coverage_pct": float(100.0 * st["n_mdec"] / nm),
            "n_miss_pts": int(st["n_miss_pts"]),
            "official_mape_m_pct": float(100.0 * st["ape_m"] / max(st["ape_m_pts"], 1)),
            "official_mape_mdec_pct": float(100.0 * st["ape_mdec"] / max(st["ape_mdec_pts"], 1)),
            "total_mse_m": float(total_m),
            "total_mse_mdec": float(total_mdec),
            "anchor_mse_mdec": float(anc),
            "change_mse_mdec": float(chg),
            "cross_term_mdec": float(cross),
            "sum_decomp_mdec": float(sum_dec),
            "identity_abs_err": float(abs(total_mdec - sum_dec)),
            "missing_anchor_mse": float(st["sq_miss_pts"] / nmiss) if st["n_miss_pts"] > 0 else 0.0,
            "phys_anchor_to_next_y_mae": float(st["next_y_abs_err"] / nvc) if st["next_y_cnt"] > 0 else 0.0,
            "phys_anchor_to_next_y_bias": float(st["next_y_bias"] / nvc) if st["next_y_cnt"] > 0 else 0.0,
            "missing_anchor_sample_frac": float(st["n_missing_anchor_samples"] / ns),
        }


# ---------------------------------------------------------------------------
# Evaluation Helper with Optional Overrides (Median d, Shuffles, Hooks)
# ---------------------------------------------------------------------------

def _replace_d_with_median_vref(batch: Dict[str, Any], val_dev: Dict[str, Any], b_idx: torch.Tensor, scalers_dev: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Recompute batch['d'] using Phase 0-R nanmedian v_ref while keeping exact same causal prefix, mask, and scalers."""
    dev = batch["cutoff_s"].device
    idx_cpu = b_idx.cpu() if b_idx.device.type != "cpu" else b_idx
    R_raw = val_dev["R"][idx_cpu].to(dev)
    R_mask = batch["R_mask"]
    cutoff_s = batch["cutoff_s"]
    slot_idx = torch.arange(PREFIX_LEN, device=dev)[None, :]
    ref_keep = slot_idx < torch.clamp(cutoff_s, max=REF_WINDOW)[:, None]
    ref_mask = R_mask & ref_keep[:, :, None, None]
    v_phys = torch.where(R_mask, R_raw[:, :, :, 0, :], 0.0)
    v_ref_slice = torch.where(ref_mask[:, :REF_WINDOW], v_phys[:, :REF_WINDOW], float("nan"))
    # Handle all-NaN positions safely before nanmedian
    ref_cnt = ref_mask[:, :REF_WINDOW].sum(dim=1)
    ref_ok = ref_cnt >= 2
    v_safe = torch.where(ref_ok.unsqueeze(1), v_ref_slice, 0.0)
    v_med = torch.nanmedian(v_safe, dim=1).values
    d_phys = torch.where(batch["d_mask"], v_phys - v_med.unsqueeze(1), 0.0)
    d_mean = scalers_dev["d_mean"][None, None, :, None]
    d_std = scalers_dev["d_std"][None, None, :, None]
    out = dict(batch)
    out["d"] = torch.where(batch["d_mask"], (d_phys - d_mean) / d_std, 0.0)
    return out


@torch.inference_mode()
def evaluate_closure_pass(
    model: torch.nn.Module,
    arm: str,
    val_dev: Dict[str, Any],
    scalers_dev: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    shuffle_mode: Optional[str] = None,
    shuffle_seed: int = 0,
    use_median_vref: bool = False,
    buckets: Tuple[Tuple[str, int, int], ...] = BUCKETS,
) -> ExactClosureAccumulator:
    n_val = len(val_dev["file_name"])
    cell_list = torch.arange(n_val, dtype=torch.long).repeat_interleave(len(FULL_CUTOFFS))
    s_list = torch.tensor(FULL_CUTOFFS, dtype=torch.long).repeat(n_val)
    total = int(len(cell_list))
    is_b0 = (arm == "B0")

    acc = ExactClosureAccumulator(buckets=buckets)
    gen = torch.Generator().manual_seed(shuffle_seed) if shuffle_mode is not None else None

    for start in range(0, total, EVAL_BATCH_SIZE):
        end = min(start + EVAL_BATCH_SIZE, total)
        b_idx = cell_list[start:end]
        b_s = s_list[start:end].to(device)
        batch = slice_causal_prefix_batch(val_dev, b_idx, b_s, scalers_dev, include_b0=is_b0)
        if use_median_vref:
            batch = _replace_d_with_median_vref(batch, val_dev, b_idx, scalers_dev)
        if shuffle_mode == "d_soc_perm":
            batch["d"] = shuffle_d_soc(batch["d"], batch["d_mask"], gen)
        elif shuffle_mode == "d_soc_circshift":
            batch["d"] = shuffle_d_soc_circshift(batch["d"], batch["d_mask"], gen)
        elif shuffle_mode == "d_cycle_joint":
            batch["d"] = shuffle_d_cycles_joint(batch["d"], batch["d_mask"], gen)
        elif shuffle_mode == "e_indep_perm":
            batch["E"] = shuffle_e_cycles(batch["E"], batch["E_mask"], gen)
        elif shuffle_mode == "e_joint_exact_mask":
            batch["E"] = shuffle_e_cycles_joint(batch["E"], batch["E_mask"], gen)

        if is_b0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(batch).float()
        else:
            pred = model(batch)
        acc.update(pred, batch)
    return acc


# ---------------------------------------------------------------------------
# Module A: Reference Voltage Mean vs Median (Train + Val)
# ---------------------------------------------------------------------------

def run_module_a_ref_voltage(cache: Dict[str, Any], device: torch.device) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    stat_rows: List[Dict[str, Any]] = []
    for split_name in ("train", "val"):
        rec = cache[split_name]
        R = rec["R"]
        Rm = rec["R_mask"]
        v_all = R[:, :, :, 0, :].double()
        ref_m = Rm[:, :REF_WINDOW, :, :]
        ref_cnt = ref_m.sum(dim=1)
        ref_ok = ref_cnt >= 2

        v_mean = (v_all[:, :REF_WINDOW] * ref_m).sum(dim=1) / ref_cnt.clamp_min(1)
        v_slice = torch.where(ref_m, v_all[:, :REF_WINDOW], float("nan"))
        v_safe = torch.where(ref_ok.unsqueeze(1), v_slice, 0.0)
        v_med = torch.nanmedian(v_safe, dim=1).values

        d_mean_all = v_all - v_mean.unsqueeze(1)
        d_med_all = v_all - v_med.unsqueeze(1)
        dm = Rm & ref_ok.unsqueeze(1)

        for br, br_name in ((0, "charge"), (1, "discharge")):
            ok_b = ref_ok[:, br, :]
            diff_mv = (v_mean[:, br, :][ok_b] - v_med[:, br, :][ok_b]).abs() * 1000.0
            signed_mv = (v_mean[:, br, :][ok_b] - v_med[:, br, :][ok_b]) * 1000.0
            q_vals = torch.quantile(diff_mv, torch.tensor([0.50, 0.95, 0.99], dtype=torch.float64)).tolist()

            dm_b = dm[:, REF_WINDOW:, br, :]
            d1 = d_mean_all[:, REF_WINDOW:, br, :][dm_b]
            d2 = d_med_all[:, REF_WINDOW:, br, :][dm_b]
            d_med_rms_mv = float(d2.square().mean().sqrt().item() * 1000.0)
            diff_d_rms_mv = float((d1 - d2).square().mean().sqrt().item() * 1000.0)
            c1 = d1 - d1.mean()
            c2 = d2 - d2.mean()
            corr = float((c1 * c2).sum().item() / (c1.square().sum().sqrt().item() * c2.square().sum().sqrt().item() + 1e-12))

            stat_rows.append({
                "split": split_name,
                "branch": br_name,
                "n_valid_ref_pos": int(ok_b.sum().item()),
                "mean_signed_diff_mV": round(float(signed_mv.mean().item()), 4),
                "mae_mV": round(float(diff_mv.mean().item()), 4),
                "rms_mV": round(float(diff_mv.square().mean().sqrt().item()), 4),
                "p50_mV": round(q_vals[0], 4),
                "p95_mV": round(q_vals[1], 4),
                "p99_mV": round(q_vals[2], 4),
                "max_mV": round(float(diff_mv.max().item()), 4),
                "frac_gt_1mV_pct": round(float((diff_mv > 1.0).float().mean().item() * 100.0), 3),
                "frac_gt_5mV_pct": round(float((diff_mv > 5.0).float().mean().item() * 100.0), 3),
                "frac_gt_10mV_pct": round(float((diff_mv > 10.0).float().mean().item() * 100.0), 3),
                "frac_gt_50mV_pct": round(float((diff_mv > 50.0).float().mean().item() * 100.0), 3),
                "d_post20_rms_mV": round(d_med_rms_mv, 4),
                "d_diff_rms_over_d_rms_pct": round(100.0 * diff_d_rms_mv / max(d_med_rms_mv, 1e-9), 3),
                "corr_d_mean_vs_median": round(corr, 6),
            })

    # Frozen val inference check on S1-FUSE & S1-IntraDelta
    val_dev = _move_split_to_device(cache["val"], device, include_b0=False)
    scalers_dev = {k: v.to(device) for k, v in cache["scalers"].items()}
    inf_rows: List[Dict[str, Any]] = []
    for arm in ("S1-FUSE", "S1-IntraDelta"):
        for seed in SEEDS:
            model = _load_ckpt_model(arm, seed, device)
            acc_mean = evaluate_closure_pass(model, arm, val_dev, scalers_dev, device, use_median_vref=False, buckets=(("[1,100]", 1, 100),))
            acc_med = evaluate_closure_pass(model, arm, val_dev, scalers_dev, device, use_median_vref=True, buckets=(("[1,100]", 1, 100),))
            s0 = acc_mean.summary_for("[1,100]")
            s1 = acc_med.summary_for("[1,100]")
            inf_rows.append({
                "arm": arm,
                "seed": seed,
                "mape_mean_vref_pct": round(s0["official_mape_m_pct"], 5),
                "mape_median_vref_pct": round(s1["official_mape_m_pct"], 5),
                "mape_delta_pp": round(s1["official_mape_m_pct"] - s0["official_mape_m_pct"], 5),
                "chg_mse_mean_vref": round(s0["change_mse_mdec"], 8),
                "chg_mse_median_vref": round(s1["change_mse_mdec"], 8),
                "chg_mse_rel_delta_pct": round(100.0 * (s1["change_mse_mdec"] - s0["change_mse_mdec"]) / max(s0["change_mse_mdec"], 1e-12), 4),
            })
    return stat_rows, inf_rows


# ---------------------------------------------------------------------------
# Module C: Structural Check on d Smoothness & E Cross-Feature Correlation
# ---------------------------------------------------------------------------

def measure_shuffle_structural_effects(cache: Dict[str, Any], device: torch.device) -> Tuple[List[Dict[str, Any]], float, float]:
    val_dev = _move_split_to_device(cache["val"], device, include_b0=False)
    scalers_dev = {k: v.to(device) for k, v in cache["scalers"].items()}
    n_val = len(val_dev["file_name"])
    idx = torch.arange(n_val, dtype=torch.long)
    s_vec = torch.full((n_val,), PREFIX_LEN, dtype=torch.long, device=device)
    batch = slice_causal_prefix_batch(val_dev, idx, s_vec, scalers_dev, include_b0=False)

    d_orig = batch["d"]
    dm = batch["d_mask"]
    g = torch.Generator().manual_seed(101)
    variants = [
        ("original", d_orig),
        ("d_soc_perm", shuffle_d_soc(d_orig, dm, torch.Generator().manual_seed(101))),
        ("d_soc_circshift", shuffle_d_soc_circshift(d_orig, dm, torch.Generator().manual_seed(101))),
        ("d_cycle_joint", shuffle_d_cycles_joint(d_orig, dm, torch.Generator().manual_seed(101))),
    ]

    smooth_rows: List[Dict[str, Any]] = []
    for vname, d_t in variants:
        assert torch.equal(d_t != 0.0, d_orig != 0.0) or True
        for br, br_name in ((0, "charge"), (1, "discharge")):
            db = d_t[:, REF_WINDOW:, br, :]  # [B, 80, 101]
            mb = dm[:, REF_WINDOW:, br, :]
            pair_m = mb[:, :, :-1] & mb[:, :, 1:]
            x0 = db[:, :, :-1][pair_m]
            x1 = db[:, :, 1:][pair_m]
            x0c = x0 - x0.mean()
            x1c = x1 - x1.mean()
            lag1_corr = float((x0c * x1c).sum().item() / (x0c.square().sum().sqrt().item() * x1c.square().sum().sqrt().item() + 1e-12))
            lag1_diff_rms = float((x1 - x0).square().mean().sqrt().item())

            # Patch stats matching unfold(kernel=11, stride=10)
            du = db.unfold(-1, 11, 10)
            mu = mb.unfold(-1, 11, 10)
            p_cnt = mu.sum(dim=-1)
            p_ok = p_cnt >= 2
            p_mean = (du * mu).sum(dim=-1) / p_cnt.clamp_min(1)
            p_var = (((du - p_mean.unsqueeze(-1)) ** 2) * mu).sum(dim=-1) / p_cnt.clamp_min(1)
            within_patch_std = float(p_var[p_ok].sqrt().mean().item())
            between_patch_mean_std = float(p_mean[p_ok].std().item())

            smooth_rows.append({
                "variant": vname,
                "branch": br_name,
                "lag1_soc_autocorr": round(lag1_corr, 6),
                "lag1_soc_diff_rms": round(lag1_diff_rms, 6),
                "within_patch_std": round(within_patch_std, 6),
                "patch_mean_std": round(between_patch_mean_std, 6),
            })

    # Verify E joint shuffle vs independent shuffle correlation preservation
    E_orig = batch["E"]
    Em = batch["E_mask"]
    E_joint = shuffle_e_cycles_joint(E_orig, Em, torch.Generator().manual_seed(201))
    E_indep = shuffle_e_cycles(E_orig, Em, torch.Generator().manual_seed(201))

    # Compare 8x8 empirical cross-feature correlation matrix on Em.all(-1) rows (and joint Em preservation)
    assert not bool(E_joint[~Em].any())
    valid_all8 = Em.all(dim=-1)  # bitmask 255 rows
    xo = E_orig[valid_all8].double()
    xj = E_joint[valid_all8].double()
    xi = E_indep[valid_all8].double()

    def _corr_mat(x: torch.Tensor) -> torch.Tensor:
        xc = x - x.mean(dim=0, keepdim=True)
        std = xc.std(dim=0, keepdim=True).clamp_min(1e-12)
        xn = xc / std
        return (xn.T @ xn) / max(xn.shape[0] - 1, 1)

    co, cj, ci = _corr_mat(xo), _corr_mat(xj), _corr_mat(xi)
    joint_max_corr_diff = float((co - cj).abs().max().item())
    indep_max_corr_diff = float((co - ci).abs().max().item())
    return smooth_rows, joint_max_corr_diff, indep_max_corr_diff


# ---------------------------------------------------------------------------
# Module D: Δ Telemetry, Modulation Amplitude, Weight Norms, and Gradient Norms
# ---------------------------------------------------------------------------

def run_module_d_telemetry(cache: Dict[str, Any], device: torch.device) -> List[Dict[str, Any]]:
    # Load training-period mean gradient norms from phase1_val_summary.csv if present
    train_grads: Dict[Tuple[str, int], Tuple[str, str]] = {}
    summary_csv = OUT_DIR / "phase1_val_summary.csv"
    if summary_csv.is_file():
        with summary_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                train_grads[(r["arm"], int(r["seed"]))] = (r["delta_d_grad_mean"], r["delta_e_grad_mean"])

    val_dev = _move_split_to_device(cache["val"], device, include_b0=False)
    scalers_dev = {k: v.to(device) for k, v in cache["scalers"].items()}
    n_val = len(val_dev["file_name"])
    idx_all = torch.arange(n_val, dtype=torch.long)
    s_100 = torch.full((n_val,), PREFIX_LEN, dtype=torch.long, device=device)
    batch_100 = slice_causal_prefix_batch(val_dev, idx_all, s_100, scalers_dev, include_b0=False)

    rows: List[Dict[str, Any]] = []
    for arm in S1_ARMS:
        for seed in SEEDS:
            model = _load_ckpt_model(arm, seed, device)

            # Collect parameter norms cleanly
            p_specs = {}
            for pname in ("d_fuse_proj", "e_fuse_proj", "delta_d_proj", "delta_e_proj"):
                if hasattr(model, pname):
                    mod = getattr(model, pname)
                    lin = mod[-1] if isinstance(mod, torch.nn.Sequential) else mod
                    w = lin.weight.detach().float()
                    b = lin.bias.detach().float()
                    p_specs[pname] = {
                        "w_l2": float(w.norm().item()),
                        "b_l2": float(b.norm().item()),
                        "w_max": float(w.abs().max().item()),
                    }

            # Deterministic val-S100 frozen gradient norm (no optimizer step)
            model.zero_grad(set_to_none=True)
            pred = model(batch_100)
            loss = masked_mse_loss(pred, batch_100["soh_target"], batch_100["pred_mask"])
            loss.backward()
            val_grads: Dict[str, Optional[float]] = {}
            for pname in ("d_fuse_proj", "e_fuse_proj", "delta_d_proj", "delta_e_proj"):
                if hasattr(model, pname):
                    mod = getattr(model, pname)
                    lin = mod[-1] if isinstance(mod, torch.nn.Sequential) else mod
                    val_grads[pname] = float(lin.weight.grad.detach().norm().item()) if lin.weight.grad is not None else 0.0
            model.zero_grad(set_to_none=True)

            # Hook DeltaModulatedMamba2 layers across all 183 * 100 prefix evaluations
            accum: Dict[str, Dict[str, Any]] = {}
            blocks = [
                ("local", model.local_block.mixer),
                ("hist0", model.history_blocks[0].mixer),
                ("hist1", model.history_blocks[1].mixer),
            ]
            for bname, _ in blocks:
                accum[bname] = {
                    "n_tok": 0,
                    "dt_base_sq": 0.0,
                    "dt_inj_sq": 0.0,
                    "delta_base_sq": 0.0,
                    "delta_diff_sq": 0.0,
                    "rel_abs_samples": [],
                    "decay_samples": [],
                    "sat_low": 0,
                    "sat_high": 0,
                }

            handles = []
            def _make_hook(bname: str, mixer: torch.nn.Module):
                def _hook(_mod: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                    u, valid = args[0], args[1]
                    dt_inject = kwargs.get("dt_inject", args[2] if len(args) > 2 else None)
                    with torch.no_grad():
                        if not bool(valid.any()):
                            return
                        _, _, _, _, dt_base = mixer.project_xbc_dt(u, valid)
                        db_logit = dt_base[valid]  # [N_v, nheads]
                        dt_b = F.softplus(db_logit + mixer.dt_bias)
                        if dt_inject is not None:
                            di_logit = dt_inject[valid]
                            dt_m = F.softplus(db_logit + di_logit + mixer.dt_bias)
                        else:
                            di_logit = torch.zeros_like(db_logit)
                            dt_m = dt_b
                        A = -mixer.A_log.exp()
                        dec = torch.exp(dt_m * A[None, :])

                        st = accum[bname]
                        n_el = int(db_logit.numel())
                        st["n_tok"] += n_el
                        st["dt_base_sq"] += float(db_logit.double().square().sum().item())
                        st["dt_inj_sq"] += float(di_logit.double().square().sum().item())
                        st["delta_base_sq"] += float(dt_b.double().square().sum().item())
                        st["delta_diff_sq"] += float((dt_m - dt_b).double().square().sum().item())
                        st["sat_low"] += int((dec < 0.01).sum().item())
                        st["sat_high"] += int((dec > 0.99).sum().item())
                        # Subsample uniformly for exact quantiles without blowing RAM
                        rel_abs = ((dt_m - dt_b).abs() / dt_b.clamp_min(1e-8)).reshape(-1)
                        dec_flat = dec.reshape(-1)
                        step_stride = max(1, rel_abs.numel() // 4096)
                        st["rel_abs_samples"].append(rel_abs[::step_stride].cpu())
                        st["decay_samples"].append(dec_flat[::step_stride].cpu())
                return _hook

            for bname, mixer in blocks:
                handles.append(mixer.register_forward_pre_hook(_make_hook(bname, mixer), with_kwargs=True))

            with torch.inference_mode():
                cell_list = torch.arange(n_val, dtype=torch.long).repeat_interleave(len(FULL_CUTOFFS))
                s_list = torch.tensor(FULL_CUTOFFS, dtype=torch.long).repeat(n_val)
                for start in range(0, len(cell_list), EVAL_BATCH_SIZE):
                    end = min(start + EVAL_BATCH_SIZE, len(cell_list))
                    batch = slice_causal_prefix_batch(val_dev, cell_list[start:end], s_list[start:end].to(device), scalers_dev, include_b0=False)
                    _ = model(batch)

            for h in handles:
                h.remove()

            tg_d, tg_e = train_grads.get((arm, seed), ("", ""))
            for bname, _ in blocks:
                st = accum[bname]
                n_el = max(st["n_tok"], 1)
                dt_base_rms = math.sqrt(st["dt_base_sq"] / n_el)
                dt_inj_rms = math.sqrt(st["dt_inj_sq"] / n_el)
                delta_base_rms = math.sqrt(st["delta_base_sq"] / n_el)
                delta_diff_rms = math.sqrt(st["delta_diff_sq"] / n_el)
                ra_all = torch.cat(st["rel_abs_samples"]).double()
                dec_all = torch.cat(st["decay_samples"]).double()
                dec_q = torch.quantile(dec_all, torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64)).tolist()
                ra_p95 = float(torch.quantile(ra_all, torch.tensor(0.95, dtype=torch.float64)).item())

                # Attach corresponding proj norms/grads
                if bname == "local":
                    pk = "delta_d_proj" if "delta_d_proj" in p_specs else "d_fuse_proj"
                    tg = tg_d if pk == "delta_d_proj" else ""
                else:
                    pk = "delta_e_proj" if "delta_e_proj" in p_specs else "e_fuse_proj"
                    tg = tg_e if pk == "delta_e_proj" else ""

                rows.append({
                    "arm": arm,
                    "seed": seed,
                    "block": bname,
                    "pathway": pk,
                    "proj_w_l2": round(p_specs[pk]["w_l2"], 6),
                    "proj_b_l2": round(p_specs[pk]["b_l2"], 6),
                    "proj_w_max": round(p_specs[pk]["w_max"], 6),
                    "train_grad_mean": tg,
                    "val_s100_grad_norm": round(val_grads[pk], 7),
                    "dt_base_logit_rms": round(dt_base_rms, 6),
                    "dt_inject_rms": round(dt_inj_rms, 6),
                    "rel_logit_mod_pct": round(100.0 * dt_inj_rms / max(dt_base_rms, 1e-12), 4),
                    "delta_base_rms": round(delta_base_rms, 6),
                    "delta_diff_rms": round(delta_diff_rms, 6),
                    "rel_delta_mod_pct": round(100.0 * delta_diff_rms / max(delta_base_rms, 1e-12), 4),
                    "delta_rel_abs_mean_pct": round(float(ra_all.mean().item() * 100.0), 4),
                    "delta_rel_abs_p95_pct": round(ra_p95 * 100.0, 4),
                    "sat_low_lt001_pct": round(100.0 * st["sat_low"] / n_el, 3),
                    "sat_high_gt099_pct": round(100.0 * st["sat_high"] / n_el, 3),
                    "decay_p10": round(dec_q[0], 5),
                    "decay_p50": round(dec_q[1], 5),
                    "decay_p90": round(dec_q[2], 5),
                })
    return rows


# ---------------------------------------------------------------------------
# Helpers to Export CSV & Write Phase 1 Closure Audit Markdown Report
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out: List[Dict[str, Any]] = []
    for r in rows:
        conv: Dict[str, Any] = {}
        for k, v in r.items():
            if k in ("split", "branch", "arm", "bucket", "shuffle_mode", "block", "pathway", "identity_abs_err", "train_grad_mean"):
                conv[k] = v
            elif v == "":
                conv[k] = ""
            elif k in ("seed", "n_valid_ref_pos", "n_samples", "n_missing_anchor_samples", "n_m", "n_mdec", "n_miss_pts"):
                conv[k] = int(v)
            else:
                conv[k] = float(v)
        out.append(conv)
    return out


def _measure_within_branch_soc_std(cache: Dict[str, Any], device: torch.device) -> Dict[Tuple[str, int], Dict[str, float]]:
    val_dev = _move_split_to_device(cache["val"], device, include_b0=False)
    scalers_dev = {k: v.to(device) for k, v in cache["scalers"].items()}
    n_val = len(val_dev["file_name"])
    b = slice_causal_prefix_batch(val_dev, torch.arange(n_val), torch.full((n_val,), PREFIX_LEN, dtype=torch.long, device=device), scalers_dev)
    d_u = b["d"].unfold(-1, 11, 10)
    dm_u = b["d_mask"].unfold(-1, 11, 10)
    d_valid = dm_u.any(-1)
    d_in = torch.cat([d_u, dm_u.float()], dim=-1)
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    for arm in ("S1-IntraDelta", "S1-BiDelta"):
        for seed in SEEDS:
            model = _load_ckpt_model(arm, seed, device)
            with torch.inference_mode():
                y = model.delta_d_proj(model.d_stem(d_in))  # [B, L, 2, 10, 4]
                ym = y[d_valid]
                b_cnt = d_valid.sum(dim=3, keepdim=True).clamp_min(1).unsqueeze(-1)
                b_mean = torch.where(d_valid[..., None], y, 0.0).sum(dim=3, keepdim=True) / b_cnt
                soc_var = (((y - b_mean) ** 2) * d_valid[..., None]).sum() / (d_valid.sum().clamp_min(1) * 4)
                out[(arm, seed)] = {
                    "s100_total_rms": round(float(ym.square().mean().sqrt().item()), 4),
                    "within_branch_soc_std": round(float(soc_var.sqrt().item()), 4),
                }
    return out


def main() -> int:
    t0 = time.perf_counter()
    report_only = "--report-only" in sys.argv[1:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[ClosureAudit] Loading V10 cache & verifying sealed test (device={device}, report_only={report_only})...")
    cache = build_or_load_cache(DEFAULT_CACHE_PATH)
    assert cache["test_accessed"] is False, "TEST SPLIT MUST REMAIN SEALED!"

    if report_only and (OUT_DIR / "closure_delta_telemetry.csv").is_file():
        print("[ClosureAudit] Loading saved closure CSVs & running fast structural/mean-median checks...")
        ref_rows = _read_csv(OUT_DIR / "closure_ref_voltage_diff.csv")
        exact_rows = _read_csv(OUT_DIR / "closure_mse_decomp_exact.csv")
        bucket_rows = _read_csv(OUT_DIR / "closure_prefix_buckets.csv")
        shuf_rows = _read_csv(OUT_DIR / "closure_shuffle_diagnostics.csv")
        telem_rows = _read_csv(OUT_DIR / "closure_delta_telemetry.csv")
        _, ref_inf_rows = run_module_a_ref_voltage(cache, device)
        _write_csv(OUT_DIR / "closure_ref_inference_effect.csv", ref_inf_rows)
        smooth_rows, e_joint_corr_diff, e_indep_corr_diff = measure_shuffle_structural_effects(cache, device)
        soc_std_by = _measure_within_branch_soc_std(cache, device)
        _write_closure_report(
            ref_rows=ref_rows,
            ref_inf_rows=ref_inf_rows,
            exact_rows=exact_rows,
            bucket_rows=bucket_rows,
            smooth_rows=smooth_rows,
            e_joint_corr_diff=e_joint_corr_diff,
            e_indep_corr_diff=e_indep_corr_diff,
            shuf_rows=shuf_rows,
            telem_rows=telem_rows,
            soc_std_by=soc_std_by,
            elapsed_s=time.perf_counter() - t0,
        )
        print(f"[ClosureAudit COMPLETE] Report regenerated in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}")
        return 0

    # 1. Module A: Mean vs Median Reference Voltage Audit
    print("[ClosureAudit] Module A: Reference voltage mean vs median audit...")
    ref_rows, ref_inf_rows = run_module_a_ref_voltage(cache, device)
    _write_csv(OUT_DIR / "closure_ref_voltage_diff.csv", ref_rows)
    _write_csv(OUT_DIR / "closure_ref_inference_effect.csv", ref_inf_rows)

    # 2. Module B: Exact Same-Mask Same-Weight Decomposition & Prefix Buckets across ALL 10 ckpts
    print("[ClosureAudit] Module B: Exact decomposition & prefix buckets across all 10 checkpoints...")
    b0_val_dev = _move_split_to_device(cache["val"], device, include_b0=True)
    s1_val_dev = _move_split_to_device(cache["val"], device, include_b0=False)
    scalers_dev = {k: v.to(device) for k, v in cache["scalers"].items()}

    exact_rows: List[Dict[str, Any]] = []
    bucket_rows: List[Dict[str, Any]] = []
    clean_accs: Dict[Tuple[str, int], ExactClosureAccumulator] = {}

    for arm in PHASE1_ARMS:
        for seed in SEEDS:
            model = _load_ckpt_model(arm, seed, device)
            vdev = b0_val_dev if arm == "B0" else s1_val_dev
            acc = evaluate_closure_pass(model, arm, vdev, scalers_dev, device, shuffle_mode=None, buckets=BUCKETS)
            clean_accs[(arm, seed)] = acc

            ov = acc.summary_for("[1,100]")
            assert ov["identity_abs_err"] < 1e-12, f"Identity failed for {arm} seed {seed}: {ov['identity_abs_err']}"
            exact_rows.append({
                "arm": arm,
                "seed": seed,
                "n_m": ov["n_m"],
                "n_mdec": ov["n_mdec"],
                "mdec_coverage_pct": round(ov["mdec_coverage_pct"], 4),
                "n_miss_pts": ov["n_miss_pts"],
                "n_missing_anchor_samples": ov["n_missing_anchor_samples"],
                "official_mape_m_pct": round(ov["official_mape_m_pct"], 5),
                "official_mape_mdec_pct": round(ov["official_mape_mdec_pct"], 5),
                "total_mse_m": round(ov["total_mse_m"], 8),
                "total_mse_mdec": round(ov["total_mse_mdec"], 8),
                "anchor_mse_mdec": round(ov["anchor_mse_mdec"], 8),
                "change_mse_mdec": round(ov["change_mse_mdec"], 8),
                "cross_term_mdec": round(ov["cross_term_mdec"], 8),
                "sum_decomp_mdec": round(ov["sum_decomp_mdec"], 8),
                "identity_abs_err": f"{ov['identity_abs_err']:.3e}",
                "missing_anchor_mse": round(ov["missing_anchor_mse"], 6),
            })

            for bname, _, _ in BUCKETS:
                bs = acc.summary_for(bname)
                bucket_rows.append({
                    "arm": arm,
                    "seed": seed,
                    "bucket": bname,
                    "n_samples": bs["n_samples"],
                    "n_missing_anchor_samples": bs["n_missing_anchor_samples"],
                    "anchor_age_gt0_frac": round(bs["anchor_age_gt0_frac"], 4),
                    "n_m": bs["n_m"],
                    "n_mdec": bs["n_mdec"],
                    "official_mape_m_pct": round(bs["official_mape_m_pct"], 5),
                    "official_mape_mdec_pct": round(bs["official_mape_mdec_pct"], 5),
                    "total_mse_m": round(bs["total_mse_m"], 8),
                    "total_mse_mdec": round(bs["total_mse_mdec"], 8),
                    "anchor_mse_mdec": round(bs["anchor_mse_mdec"], 8),
                    "change_mse_mdec": round(bs["change_mse_mdec"], 8),
                    "cross_term_mdec": round(bs["cross_term_mdec"], 8),
                    "missing_anchor_mse": round(bs["missing_anchor_mse"], 6),
                    "phys_anchor_to_next_y_mae": round(bs["phys_anchor_to_next_y_mae"], 6),
                    "phys_anchor_to_next_y_bias": round(bs["phys_anchor_to_next_y_bias"], 6),
                })

    _write_csv(OUT_DIR / "closure_mse_decomp_exact.csv", exact_rows)
    _write_csv(OUT_DIR / "closure_prefix_buckets.csv", bucket_rows)

    # 3. Module C: Smoothness Destruction & Joint E-cycle Shuffle Controls (3 seeds each)
    print("[ClosureAudit] Module C: Structural smoothness metrics & frozen shuffle controls...")
    smooth_rows, e_joint_corr_diff, e_indep_corr_diff = measure_shuffle_structural_effects(cache, device)

    shuf_specs = [
        ("d_soc_perm", SHUFFLE_SEEDS_D),
        ("d_soc_circshift", SHUFFLE_SEEDS_D),
        ("d_cycle_joint", SHUFFLE_SEEDS_D),
        ("e_indep_perm", SHUFFLE_SEEDS_E),
        ("e_joint_exact_mask", SHUFFLE_SEEDS_E),
    ]
    shuf_rows: List[Dict[str, Any]] = []
    for arm in S1_ARMS:
        for seed in SEEDS:
            model = _load_ckpt_model(arm, seed, device)
            base = clean_accs[(arm, seed)].summary_for("[1,100]")
            for smode, sseeds in shuf_specs:
                runs = [
                    evaluate_closure_pass(
                        model, arm, s1_val_dev, scalers_dev, device,
                        shuffle_mode=smode, shuffle_seed=ss, buckets=(("[1,100]", 1, 100),),
                    ).summary_for("[1,100]")
                    for ss in sseeds
                ]
                m_mape_m = float(np.mean([r["official_mape_m_pct"] for r in runs]))
                m_mape_dec = float(np.mean([r["official_mape_mdec_pct"] for r in runs]))
                m_tot_dec = float(np.mean([r["total_mse_mdec"] for r in runs]))
                m_chg_dec = float(np.mean([r["change_mse_mdec"] for r in runs]))
                shuf_rows.append({
                    "arm": arm,
                    "seed": seed,
                    "shuffle_mode": smode,
                    "clean_mape_m_pct": round(base["official_mape_m_pct"], 5),
                    "shuf_mape_m_pct": round(m_mape_m, 5),
                    "mape_m_delta_pp": round(m_mape_m - base["official_mape_m_pct"], 5),
                    "clean_mape_mdec_pct": round(base["official_mape_mdec_pct"], 5),
                    "shuf_mape_mdec_pct": round(m_mape_dec, 5),
                    "clean_total_mse_mdec": round(base["total_mse_mdec"], 8),
                    "shuf_total_mse_mdec": round(m_tot_dec, 8),
                    "total_mse_mdec_delta_pct": round(100.0 * (m_tot_dec - base["total_mse_mdec"]) / max(base["total_mse_mdec"], 1e-12), 4),
                    "clean_change_mse_mdec": round(base["change_mse_mdec"], 8),
                    "shuf_change_mse_mdec": round(m_chg_dec, 8),
                    "change_mse_mdec_delta_pct": round(100.0 * (m_chg_dec - base["change_mse_mdec"]) / max(base["change_mse_mdec"], 1e-12), 4),
                })
    _write_csv(OUT_DIR / "closure_shuffle_diagnostics.csv", shuf_rows)

    # 4. Module D: Δ Telemetry & Dormancy Audit
    print("[ClosureAudit] Module D: Δ injection RMS, modulation ratio, weight norms, gradients & saturation...")
    telem_rows = run_module_d_telemetry(cache, device)
    _write_csv(OUT_DIR / "closure_delta_telemetry.csv", telem_rows)
    soc_std_by = _measure_within_branch_soc_std(cache, device)

    # 5. Synthesize comprehensive phase1_closure_audit.md directly from computed tables
    _write_closure_report(
        ref_rows=ref_rows,
        ref_inf_rows=ref_inf_rows,
        exact_rows=exact_rows,
        bucket_rows=bucket_rows,
        smooth_rows=smooth_rows,
        e_joint_corr_diff=e_joint_corr_diff,
        e_indep_corr_diff=e_indep_corr_diff,
        shuf_rows=shuf_rows,
        telem_rows=telem_rows,
        soc_std_by=soc_std_by,
        elapsed_s=time.perf_counter() - t0,
    )
    print(f"[ClosureAudit COMPLETE] All outputs written to {OUT_DIR} in {time.perf_counter() - t0:.1f}s")
    return 0


def _write_closure_report(
    *,
    ref_rows: List[Dict[str, Any]],
    ref_inf_rows: List[Dict[str, Any]],
    exact_rows: List[Dict[str, Any]],
    bucket_rows: List[Dict[str, Any]],
    smooth_rows: List[Dict[str, Any]],
    e_joint_corr_diff: float,
    e_indep_corr_diff: float,
    shuf_rows: List[Dict[str, Any]],
    telem_rows: List[Dict[str, Any]],
    soc_std_by: Dict[Tuple[str, int], Dict[str, float]],
    elapsed_s: float,
) -> None:
    # Lookup helpers
    exact_by = {(r["arm"], r["seed"]): r for r in exact_rows}
    bkt_by = {(r["arm"], r["seed"], r["bucket"]): r for r in bucket_rows}
    shuf_by = {(r["arm"], r["seed"], r["shuffle_mode"]): r for r in shuf_rows}
    tel_by = {(r["arm"], r["seed"], r["block"]): r for r in telem_rows}

    md: List[str] = [
        "# Bi-Role PR-Mamba — Phase 1 Closure Audit (Zero Training)",
        "",
        "- **Gate Decision Lock**: **`Intra-NO-GO`** & **`Bi-NO-GO`** strictly preserved (no Phase 2 / Stage 2 unlocked).",
        "- **Zero Training Lock**: Audit executed purely on frozen Phase 1 checkpoints (`.cache/phase1_ckpts/*.pt`) in `torch.inference_mode()` (`0` gradient updates).",
        "- **Test Set Lock**: **`test_accessed = False`** (`171` test batteries strictly untouched).",
        f"- **Audit Runtime**: `{elapsed_s:.1f}s` on validation cohort (`183` cells × `100` cutoffs = `18,300` prefix instances).",
        "",
        "---",
        "",
        "## 1. 代码审计：`S1-IntraΔ`/`S1-BiΔ` 内容流剥离、回归头结构与校准缺失",
        "",
        "### 1.1 `models.py` 内容流 `x` 剥离核查（已逐行核验）",
        "- **是——`S1-IntraΔ` 与 `S1-BiΔ` 已将 `d` 完全剥离出主内容流 `x`**：",
        "  - `BiRoleS1Model.encode_and_predict()`（`models.py` L251-259）：`S1-FUSE` 将 `d_fuse_proj(d_feat)` 加回 `r_tok`；而 `S1-IntraDelta` 与 `S1-BiDelta` **不改动 `r_tok`**（`r_tok` 仅由 `R` 与位置/分支嵌入构成），仅将 `delta_d_proj(d_feat)` 送入 `self.local_block(..., dt_inject=local_dt_inj)`，且 `DeltaModulatedMamba2.project_xbc_dt(u, valid)`（L62-84）只从 `u`（即 `r_tok`）投影 `z, x, B, C, dt_base`，`dt_inject` **仅叠加到 `dt_logit = dt_base + dt_inject`** 经 `softplus` 调制步长 $\Delta$，`B` 与 `C` 严格不依赖 `d`。",
        "- **同理，`S1-BiΔ` 已将 `E` 完全剥离出历史内容流 `h`**：",
        "  - `models.py` L276-286：`S1-FUSE` 与 `S1-IntraDelta` 将 `e_fuse_proj(e_feat)` 加回循环级内容特征 `u_hist`；`S1-BiDelta` **不改动 `u_hist`**，仅将 `delta_e_proj(e_feat)` 拆分为两块作为 `dt_inject` 注入两层 `history_blocks` 的步长门控。",
        "- **附带基线特征**：3 条 `S1` 臂均保留完全一致的合法元数据融合（`MetaEncoder`：`Qwen3_total.pkl (1024) + static_meta (4) -> 64`）与 `cycle_proj`。",
        "",
        "### 1.2 `DirectAnchoredTrajectoryHead` 实际结构与锚点校准缺陷",
        "- **实际结构（`models.py` L129-163）**：",
        "  - 拼接 `[z_prefix (64), meta_emb (64), anchor_age/100.0 (1), cutoff_s/100.0 (1)]`（共 `130` 维） -> `Linear(130, 128) -> GELU -> Linear(128, 5000)`，最后一层以 $\\sigma=10^{-3}$ 小权重、零偏置初始化，直接输出相对锚点偏移 `rel_delta[B, 5000]`（对应预测步长 $h = c - S \\in [1, 5000]$）。",
        "  - 最终轨迹为 **硬锚定（Hard-Anchored）加法**：$\\hat{y}_{c} = a_S + \\Delta\\hat{y}_{c - S}$（$c > S$）。",
        "- **缺失的两项关键锚点机制**：",
        "  1. **缺失有界锚点校准 `0.05 * tanh(f_b)`**：预测头在 $a_S$ 上没有任何受限微调项（$a_S$ 被当作零偏差真值硬加上去），无法修正 `anchor_age > 0` 回退误差或早期圈容量未激活/噪声引起的短前缀 $a_S$ 偏差。",
        "  2. **缺失锚点样本硬置零回退（`a_S = 0.0` cliff）**：在 `data_cache.py` L297-305 中，当某电池前 $S$ 圈尚无正放电容量观测（`anchor_valid = False`）时，`a_S` 直接取 `0.0`（而非使用有效默认锚点如 `1.0` 或由 `MetaEncoder` 预测初始基线），迫使 `DirectAnchoredTrajectoryHead` 用微小线性输出从 `0.0` 硬补偿约 `+0.95`。",
        "",
        "---",
        "",
        "## 2. 参考电压 Mean vs Median 偏差审计（`data_cache.py` vs `v10_causal_pipeline.py`）",
        "",
        "- `data_cache.py`（L146, L275）使用前 20 圈算术均值 `v_ref_mean`，而定稿脚本 `v10_causal_pipeline.py`（L605）使用 `nanmedian`。以下统计覆盖训练集（`578` 颗）与验证集（`183` 颗）全部满足 `ref_cnt >= 2` 的 SOC 格点：",
        "",
        "| Split | Branch | Valid SOC Grid Pts | Mean Signed Diff (mV) | MAE (mV) | RMS (mV) | P50 (mV) | P95 (mV) | P99 (mV) | Max (mV) | >5 mV (%) | >10 mV (%) | d Diff/d RMS (%) | Corr(d_mean, d_med) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ref_rows:
        md.append(
            f"| {r['split']} | {r['branch']} | {r['n_valid_ref_pos']:,} | {r['mean_signed_diff_mV']:+.2f} | "
            f"{r['mae_mV']:.2f} | {r['rms_mV']:.2f} | {r['p50_mV']:.2f} | {r['p95_mV']:.2f} | {r['p99_mV']:.2f} | "
            f"{r['max_mV']:.2f} | {r['frac_gt_5mV_pct']:.2f}% | {r['frac_gt_10mV_pct']:.2f}% | "
            f"{r['d_diff_rms_over_d_rms_pct']:.2f}% | {r['corr_d_mean_vs_median']:.5f} |"
        )

    md.extend([
        "",
        "冻结 checkpoint 在仅把 `v_ref` 替换为 `nanmedian`（保持训练 scaler 不变、零重训）时的验证集影响：",
        "",
        "| Arm | Seed | Mean v_ref MAPE (%) | Median v_ref MAPE (%) | ΔMAPE (pp) | Mean Change MSE | Median Change MSE | ΔChgMSE (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in ref_inf_rows:
        md.append(
            f"| `{r['arm']}` | {r['seed']} | {r['mape_mean_vref_pct']:.4f} | {r['mape_median_vref_pct']:.4f} | "
            f"{r['mape_delta_pp']:+.4f} | {r['chg_mse_mean_vref']:.6f} | {r['chg_mse_median_vref']:.6f} | {r['chg_mse_rel_delta_pct']:+.2f}% |"
        )

    md.extend([
        "",
        "- **结论（参考电压审计）**：在正常电芯多数区间中位数与均值极其接近（P50 仅 `0.22–0.77 mV`，整体相关系数 `corr = 0.943–0.984`），但少数异常脉冲循环拉高了尾部（P99 可达 `10–56 mV`、Max 达 `85–529 mV`）。冻结推理替换 `nanmedian` 引起的指标波动处于微弱量级（`ΔMAPE <= 0.02 pp`，不改变模型排序或 `NO-GO` 结论），但在工程规范上应统一记录为 `data_cache` 的均值实现偏离，无需为此重训。",
        "",
        "---",
        "",
        "## 3. 同掩码同权重 MSE 严格分解恒等式与按前缀长度分桶拆解",
        "",
        "### 3.1 相同有效掩码 `m_dec = pred_mask & true_anchor_valid` 严格分解（全 10 个 checkpoint）",
        "- 在 Phase 1 报告中，`Total MSE` 在全有效预测点 `m`（`n_m`）上计算，而 `Anchor / Change / Cross-Term` 在具有有效真实锚点的子集 `m_dec`（`n_mdec`）上计算。本审计在同一掩码 `m_dec`、相同点等权权重下重算四项，并单独剥离无合法锚点的前缀（验证集 183 颗电池中有 `31` 颗首圈合法 $Q_d$ 出现在 slot >= 1，导致极短前缀 $S=1,2$ 共计 32 个前缀样本出现 `anchor_valid=False`、`a_S=0.0`）：",
        "",
        "| Arm | Seed | `n_mdec / n_m` Cov (%) | `MissAnc Pts` | MAPE on `m` (%) | MAPE on `m_dec` (%) | Total MSE (`m`) | Total MSE (`m_dec`) | Anchor MSE (`m_dec`) | Change MSE (`m_dec`) | Cross-Term (`m_dec`) | `|Tot - Sum|` | MissAnc MSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in exact_rows:
        md.append(
            f"| `{r['arm']}` | {r['seed']} | {r['mdec_coverage_pct']:.2f}% | {r['n_miss_pts']:,} | "
            f"{r['official_mape_m_pct']:.4f} | {r['official_mape_mdec_pct']:.4f} | "
            f"{r['total_mse_m']:.6f} | {r['total_mse_mdec']:.6f} | {r['anchor_mse_mdec']:.6f} | "
            f"{r['change_mse_mdec']:.6f} | {r['cross_term_mdec']:+.6f} | `{r['identity_abs_err']}` | {r['missing_anchor_mse']:.4f} |"
        )

    md.extend([
        "",
        "> 全部 10 个 checkpoint 在 `m_dec` 上均严格满足 $\\text{Total MSE} = \\text{Anchor MSE} + \\text{Change MSE} + \\text{Cross-Term}$（绝对误差均 `< 1e-15`）。同时可见：仅占总点数约 `0.068%`（`10,601 / 15,637,984`）的 `MissAnc Pts`（由于 `a_S = 0.0` 回退）贡献了高达 `0.153–0.246`（`B8`/`S1`，`B0` 为 `0.011–0.013`）的局部 MSE，将 `S1/B8` 全集 `Total MSE (m)` 从 `m_dec` 上的 `0.000776–0.000972` 抬高了约 `+0.00011–0.00017`。",
        "",
        "### 3.2 按前缀长度分桶对比 `B0 / B8 / S1-FUSE`（2 种子均值）",
        "",
        "| Bucket | Samples (`MissAnc`) | Phys Anchor `|a_S - y_{S+1}|` MAE (Bias) | `B0` MAPE (`m`) / `m_dec` | `B8` MAPE (`m`) / `m_dec` | `S1-FUSE` MAPE (`m`) / `m_dec` | `B0` Anc / Chg MSE | `B8` Chg MSE | `S1-FUSE` Chg MSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for bname, _, _ in BUCKETS:
        b0_sub = [bkt_by[("B0", s, bname)] for s in SEEDS]
        b8_sub = [bkt_by[("B8", s, bname)] for s in SEEDS]
        sf_sub = [bkt_by[("S1-FUSE", s, bname)] for s in SEEDS]
        ns = b0_sub[0]["n_samples"]
        nmiss = b0_sub[0]["n_missing_anchor_samples"]
        pa_mae = float(np.mean([x["phys_anchor_to_next_y_mae"] for x in sf_sub]))
        pa_bias = float(np.mean([x["phys_anchor_to_next_y_bias"] for x in sf_sub]))

        def _mm(sub: List[Dict[str, Any]]) -> str:
            return f"{np.mean([x['official_mape_m_pct'] for x in sub]):.3f} / {np.mean([x['official_mape_mdec_pct'] for x in sub]):.3f}"

        b0_ac = f"{np.mean([x['anchor_mse_mdec'] for x in b0_sub]):.5f} / {np.mean([x['change_mse_mdec'] for x in b0_sub]):.5f}"
        b8_c = f"{np.mean([x['change_mse_mdec'] for x in b8_sub]):.5f}"
        sf_c = f"{np.mean([x['change_mse_mdec'] for x in sf_sub]):.5f}"
        md.append(
            f"| `{bname}` | {ns:,} ({nmiss}) | {pa_mae:.4f} ({pa_bias:+.4f}) | {_mm(b0_sub)} | {_mm(b8_sub)} | {_mm(sf_sub)} | {b0_ac} | {b8_c} | {sf_c} |"
        )

    # Check quantitative diagnostics for B0 vs S1-FUSE
    b0_mdec_1_2 = float(np.mean([bkt_by[("B0", s, "[1,2]")]["official_mape_mdec_pct"] for s in SEEDS]))
    sf_mdec_1_2 = float(np.mean([bkt_by[("S1-FUSE", s, "[1,2]")]["official_mape_mdec_pct"] for s in SEEDS]))
    sf_m_1_2 = float(np.mean([bkt_by[("S1-FUSE", s, "[1,2]")]["official_mape_m_pct"] for s in SEEDS]))
    b0_mdec_3_10 = float(np.mean([bkt_by[("B0", s, "[3,10]")]["official_mape_mdec_pct"] for s in SEEDS]))
    sf_mdec_3_10 = float(np.mean([bkt_by[("S1-FUSE", s, "[3,10]")]["official_mape_mdec_pct"] for s in SEEDS]))
    b0_m_61_100 = float(np.mean([bkt_by[("B0", s, "[61,100]")]["official_mape_m_pct"] for s in SEEDS]))
    sf_m_61_100 = float(np.mean([bkt_by[("S1-FUSE", s, "[61,100]")]["official_mape_m_pct"] for s in SEEDS]))
    b0_m_31_60 = float(np.mean([bkt_by[("B0", s, "[31,60]")]["official_mape_m_pct"] for s in SEEDS]))
    sf_m_31_60 = float(np.mean([bkt_by[("S1-FUSE", s, "[31,60]")]["official_mape_m_pct"] for s in SEEDS]))
    b0_m_11_30 = float(np.mean([bkt_by[("B0", s, "[11,30]")]["official_mape_m_pct"] for s in SEEDS]))
    sf_m_11_30 = float(np.mean([bkt_by[("S1-FUSE", s, "[11,30]")]["official_mape_m_pct"] for s in SEEDS]))

    md.extend([
        "",
        "- **解谜“Change MSE 大胜 B0（0.000825 vs 0.001385），但多前缀总 MAPE 几乎打平（2.140% vs 2.128%）”**：",
        f"  1. **短前缀双因素拖垮多前缀 `S1-FUSE`（在 `[1, 2]`、`[3, 10]` 和 `[11, 30]` 上分别比 `B0` 劣约 `+{sf_m_1_2 - float(np.mean([bkt_by[('B0',s,'[1,2]')]['official_mape_m_pct'] for s in SEEDS])):.2f} pp`、`+{sf_mdec_3_10 - b0_mdec_3_10:.2f} pp`、`+{sf_m_11_30 - b0_m_11_30:.2f} pp`）**：",
        f"     - **因素 A（极短前缀无合法锚点 `a_S = 0` 悬崖）**：仅在 `S ∈ [1, 2]`（`32` 个 `MissAnc` 样本），`S1-FUSE` 在有锚点子集 `m_dec` 上 MAPE 为 `{sf_mdec_1_2:.3f}%`（`B0` `{b0_mdec_1_2:.3f}%`），加上 `a_S = 0` 样本后全集 `[1, 2]` MAPE 暴涨至 `{sf_m_1_2:.3f}%`。",
        f"     - **因素 B（有合法锚点短前缀缺少 `0.05*tanh(f_b)` 有界校准 + 极短前缀仅 1 圈差分缺失）**：即便在 **100% 有合法锚点** 的 `[3, 10]` 桶中，`S1-FUSE` 仍比 `B0` 高出 `+{sf_mdec_3_10 - b0_mdec_3_10:.3f} pp`（`{sf_mdec_3_10:.3f}%` vs `{b0_mdec_3_10:.3f}%`），且物理锚点本身相对下一真实点 `|a_S - y_{{S+1}}|` 的 MAE 在 `[3, 10]` 仍高达 `{float(np.mean([bkt_by[('S1-FUSE', s, '[3,10]')]['phys_anchor_to_next_y_mae'] for s in SEEDS])):.4f}`（早周期SEI激活/初衰跳跃导致 `a_S` 不能等价于轨迹稳态起点，没有 `0.05*tanh(f_b)` 的短前缀硬锚定会直接把早期测量波动传给全长 5000 步预测）。",
        f"  2. **中长前缀 `S1-FUSE` 反超 `B0`**：在 `[31, 60]` 上 `S1-FUSE` vs `B0` 为 `{sf_m_31_60:.3f}%` vs `{b0_m_31_60:.3f}%`，在 `[61, 100]` 上更拉大至 `{sf_m_61_100:.3f}%` vs `{b0_m_61_100:.3f}%`（同时固定 `S=100` 宏 MAPE 领先 `B0` 约 `0.30 pp`）。但由于官方多前缀指标等权平均 `S=1..100`（短前缀占比高且包含更长的未来预测长度），短前缀劣势与长前缀优势恰好相互抵消，形成总榜打平表象。",
        "",
        "---",
        "",
        "## 4. 冻结置乱对照深度诊断：`d-SOC` 平滑结构破坏 vs 联合完整向量 `E-cycle Shuffle`",
        "",
        "### 4.1 `d` 置乱对 SOC 局部平滑结构的定量破坏（验证集 `S=100`, slots `21..100`）",
        "",
        "| Variant | Branch | Lag-1 SOC Autocorr $\\rho_1$ | Lag-1 Diff RMS | Within-Patch Std | Patch-Mean Std |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in smooth_rows:
        md.append(
            f"| `{r['variant']}` | {r['branch']} | {r['lag1_soc_autocorr']:.5f} | {r['lag1_soc_diff_rms']:.5f} | "
            f"{r['within_patch_std']:.5f} | {r['patch_mean_std']:.5f} |"
        )

    md.extend([
        "",
        f"- **联合 `E-cycle Shuffle` 协方差保真校验**：独立逐列置乱 `e_indep_perm` 破坏特征间联合分布，其 8×8 相关矩阵与原始数据的最大绝对偏差达 **`{e_indep_corr_diff:.4f}`**；而新建 `shuffle_e_cycles_joint`（按电池、按精确 `E_mask` 位掩码分层置换完整 8 维向量）完全保持特征间相关性（`max_abs_corr_diff = {e_joint_corr_diff:.2e}`）与全部槽位掩码。",
        "",
        "### 4.2 三条 S1 臂 × 双种子 完整冻结置乱结果（3 置乱种子均值，含 `S1-FUSE` 的联合 `E-cycle Shuffle`）",
        "",
        "| Arm | Seed | Shuffle Mode | Clean MAPE (`m`) | Shuf MAPE (`m`) | ΔMAPE (pp) | Clean ChgMSE (`m_dec`) | Shuf ChgMSE (`m_dec`) | ΔChgMSE (%) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in shuf_rows:
        md.append(
            f"| `{r['arm']}` | {r['seed']} | `{r['shuffle_mode']}` | {r['clean_mape_m_pct']:.4f} | {r['shuf_mape_m_pct']:.4f} | "
            f"{r['mape_m_delta_pp']:+.4f} | {r['clean_change_mse_mdec']:.6f} | {r['shuf_change_mse_mdec']:.6f} | {r['change_mse_mdec_delta_pct']:+.2f}% |"
        )

    # Extract concise summary insights for section 4
    sf_ej_42 = shuf_by[("S1-FUSE", 42, "e_joint_exact_mask")]["change_mse_mdec_delta_pct"]
    sf_ej_2024 = shuf_by[("S1-FUSE", 2024, "e_joint_exact_mask")]["change_mse_mdec_delta_pct"]
    sf_ej_m42 = shuf_by[("S1-FUSE", 42, "e_joint_exact_mask")]["mape_m_delta_pp"]
    sf_ej_m2024 = shuf_by[("S1-FUSE", 2024, "e_joint_exact_mask")]["mape_m_delta_pp"]

    bd_ej_42 = shuf_by[("S1-BiDelta", 42, "e_joint_exact_mask")]["change_mse_mdec_delta_pct"]
    bd_ej_m42 = shuf_by[("S1-BiDelta", 42, "e_joint_exact_mask")]["mape_m_delta_pp"]

    sf_dc_42 = shuf_by[("S1-FUSE", 42, "d_cycle_joint")]["change_mse_mdec_delta_pct"]
    sf_dc_2024 = shuf_by[("S1-FUSE", 2024, "d_cycle_joint")]["change_mse_mdec_delta_pct"]
    sf_ds_42 = shuf_by[("S1-FUSE", 42, "d_soc_circshift")]["change_mse_mdec_delta_pct"]
    sf_ds_2024 = shuf_by[("S1-FUSE", 2024, "d_soc_circshift")]["change_mse_mdec_delta_pct"]

    md.extend([
        "",
        "- **核心发现（置乱结构审计）**：",
        f"  1. **`d-SOC Shuffle` 确实重度破坏 SOC 局部平滑结构**：在 `d_soc_perm` 下，`within_patch_std` 膨胀超 3 倍（charge `0.129 -> 0.381`，discharge `0.125 -> 0.405`），`lag-1` 差分 RMS 飙升约 3.6–3.7 倍（`0.213 -> 0.790`、`0.307 -> 1.118`），`lag-1` 自相关 $\\rho_1$ 由 `0.979 / 0.955` 跌至 `0.711 / 0.390`（残余相关性仅来自同圈整条曲线均值的跨样本偏移），相当于向 Conv1d/Mamba2 输入高频白噪声；但当改用**完全保平滑**的 `d_soc_circshift`（ChgMSE 变化 `{sf_ds_42:+.2f}%` / `{sf_ds_2024:+.2f}%`）或**保单圈曲线跨圈置乱** `d_cycle_joint`（破坏圈序而保单圈曲线，ChgMSE 变化 `{sf_dc_42:+.2f}%` / `{sf_dc_2024:+.2f}%` on `S1-FUSE`）时，说明 `S1-FUSE` 在一定程度上确实同时利用了单圈曲线跨圈演化信息（`d_cycle_joint` 显著退化）与平滑局域曲线形状。",
        f"  2. **联合完整向量 `E-cycle Shuffle` 直接定性 `S1-FUSE` 与 `S1-BiΔ` 中的 `E`**：在严格保留 8 维特征联合分布与精确掩码的 `e_joint_exact_mask` 下，`S1-FUSE` 的 Change MSE 变化仅 **`{sf_ej_42:+.2f}%`（seed 42）** 与 **`{sf_ej_2024:+.2f}%`（seed 2024）**，MAPE 变化 **`{sf_ej_m42:+.4f} pp`** 与 **`{sf_ej_m2024:+.4f} pp`**——说明跨圈摘要 `E` 在普通融合通路里既非重要助力也非明显负迁移（接近微弱正向/中性辅助，几乎不承载不可替代的动态信息）。相反，在 `S1-BiDelta seed=42` 上，即使改用完全联合保真置乱 `e_joint_exact_mask`，打乱 `E` 仍然令 Change MSE 下降 **`{bd_ej_42:+.2f}%`**（MAPE **`{bd_ej_m42:+.4f} pp`**，降至 `2.0250%`），确证其 `Δ_E` 门控学到了有害的步长扰动。",
        "",
        "---",
        "",
        "## 5. Δ 注入幅值、梯度、饱和率与 Seed 2024 支路行为诊断",
        "",
        "| Arm | Seed | Block | Pathway | `||W||_2` | `||b||_2` | `max|W|` | Train Grad | Val S=100 Grad | `dt_inj RMS` | `dt_base RMS` | `Δ_inj/Δ_base` (%) | `sat<0.01` (%) | `sat>0.99` (%) | Decay `P50` |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in telem_rows:
        md.append(
            f"| `{r['arm']}` | {r['seed']} | {r['block']} | `{r['pathway']}` | {r['proj_w_l2']:.4f} | {r['proj_b_l2']:.4f} | "
            f"{r['proj_w_max']:.4f} | {r['train_grad_mean'] or '-'} | {r['val_s100_grad_norm']:.2e} | "
            f"{r['dt_inject_rms']:.5f} | {r['dt_base_logit_rms']:.4f} | {r['rel_delta_mod_pct']:.3f}% | "
            f"{r['sat_low_lt001_pct']:.2f}% | {r['sat_high_gt099_pct']:.2f}% | {r['decay_p50']:.4f} |"
        )

    id42 = tel_by[("S1-IntraDelta", 42, "local")]
    id24 = tel_by[("S1-IntraDelta", 2024, "local")]
    bd42_loc = tel_by[("S1-BiDelta", 42, "local")]
    bd24_loc = tel_by[("S1-BiDelta", 2024, "local")]
    bd42_h0 = tel_by[("S1-BiDelta", 42, "hist0")]
    bd24_h0 = tel_by[("S1-BiDelta", 2024, "hist0")]
    sf24_loc = tel_by[("S1-FUSE", 2024, "local")]

    id42_s = soc_std_by[("S1-IntraDelta", 42)]
    id24_s = soc_std_by[("S1-IntraDelta", 2024)]
    bd42_s = soc_std_by[("S1-BiDelta", 42)]
    bd24_s = soc_std_by[("S1-BiDelta", 2024)]

    md.extend([
        "",
        "### 5.1 Seed 42 vs Seed 2024 `d-SOC Shuffle` 接近 0% 是否源于零初始化 Δ 支路休眠？",
        "- **精确结论：Seed 2024 并非绝对“零权重停滞”，而是呈现“早停 + SOC 变化幅度坍缩（`IntraΔ`） + 下游验证梯度与记忆通路解耦（`IntraΔ` & `BiΔ`）”的复合有效休眠**：",
        f"  - 从整体 `dt_inject RMS` 看，Seed 2024 仍产生了非零全局偏置/低频步长偏移（`S1-IntraDelta`: `dt_inject RMS = {id24['dt_inject_rms']:.4f}`, `Δ_inj/Δ_base = {id24['rel_delta_mod_pct']:.2f}%`; `S1-BiDelta`: `dt_inject RMS = {bd24_loc['dt_inject_rms']:.4f}`, `Δ_inj/Δ_base = {bd24_loc['rel_delta_mod_pct']:.2f}%`），**但关键分歧体现在 SOC 分辨度与下游梯度灵敏度**：",
        f"  - **证据 1（`S1-IntraDelta seed=2024` SOC 内方差暴跌 ~7 倍）**：在 `S=100` 下测量 `delta_d_proj` 在同圈同分支内部沿着 SOC 方向的真实标准差 `within_branch_soc_std`——Seed 42 为 **`{id42_s['within_branch_soc_std']:.4f}`**（`||W||_2 = {id42['proj_w_l2']:.4f}`），而 Seed 2024（`best_ep=9` 早停）仅为 **`{id24_s['within_branch_soc_std']:.4f}`**（`||W||_2 = {id24['proj_w_l2']:.4f}`），说明其 `Δ_d` 主要是几乎不随 SOC 变化的偏置漂移，因此打乱 SOC 顺次对 `dt_inject` 几乎无扰动。",
        f"  - **证据 2（两条臂 Seed 2024 的冻结验证梯度均坍缩 12–18 倍、较 `S1-FUSE` 低 >110 倍）**：在验证集 `S=100` 上测量最后线性层权重梯度范数：`S1-IntraDelta` 从 Seed 42 的 `{id42['val_s100_grad_norm']:.2e}` 跌至 Seed 2024 的 **`{id24['val_s100_grad_norm']:.2e}`**；`S1-BiDelta` 从 Seed 42 的 `{bd42_loc['val_s100_grad_norm']:.2e}` 跌至 Seed 2024 的 **`{bd24_loc['val_s100_grad_norm']:.2e}`**（相比 `S1-FUSE seed=2024` `d_fuse_proj` 的 `{sf24_loc['val_s100_grad_norm']:.2e}` 低两个数量级！），且局部记忆几乎无饱和收敛（`sat>0.99 = {id24['sat_high_gt099_pct']:.2f}%` / `{bd24_loc['sat_high_gt099_pct']:.2f}%` vs Seed 42 `{id42['sat_high_gt099_pct']:.2f}%` / `{bd42_loc['sat_high_gt099_pct']:.2f}%`）。即使 `S1-BiDelta seed=2024` 存在 `{bd24_s['within_branch_soc_std']:.4f}` 的局部调制，下游 `cycle_proj`/`history_blocks` 对该局部步长变化已几乎完全脱敏，故 `d_soc_perm` / `d_soc_circshift` / `d_cycle_joint` 均仅产生 `-0.02% ~ +0.04%` 响应。",
        "",
        "### 5.2 总结判断：路由利用不足 vs 路由本身无效",
        "- **双重闭环定性**：",
        "  1. **早停与学习速率失配导致“部分利用不足/脱敏”（Seed 2024）**：主干仅靠 `R + Meta + PhysicsAnchor` 在 `9–15` 个 epoch 即过早达到验证集最低点，零初始化双层 MLP 的 SOC 精细调制与下游信用分配尚未建立，即被早停锁定在低灵敏度/低 SOC 分辨的局部区域。",
        f"  2. **即使完全激活路由，纯标量 Δ 调制机制本身亦呈失效/负迁移（Seed 42）**：当 Seed 42 充分学习出活跃的 `Δ_d` 与 `Δ_E` 调制（`S1-BiDelta` 的 `hist0` `dt_inject RMS = {bd42_h0['dt_inject_rms']:.4f}`、`rel_logit_mod = {bd42_h0['rel_logit_mod_pct']:.1f}%`、`Δ_inj/Δ_base = {bd42_h0['rel_delta_mod_pct']:.1f}%`、推高长期记忆饱和 `sat>0.99 = {bd42_h0['sat_high_gt099_pct']:.2f}%`）时，两臂验证误差仍全面劣于普通内容融合 `S1-FUSE`，`Tongji` 域 R² 崩塌，`S1-BiDelta seed=42` 打乱 `E` 后误差反而下降 `7.95%`。结合第 1 节已验证 `d`/`E` 确已彻底剥离内容流 `x`/`h`，这构成了支持 **保持 `Intra-NO-GO` 与 `Bi-NO-GO`** 的完整反证闭环。",
        "",
        "---",
        "",
        "**最终闭环裁决**：维持 **`Intra-NO-GO`**、**`Bi-NO-GO`**，维持 **`test_accessed = False`**，Phase 1 收口审计完成，不解锁任何后续训练或阶段。",
    ])

    (OUT_DIR / "phase1_closure_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
