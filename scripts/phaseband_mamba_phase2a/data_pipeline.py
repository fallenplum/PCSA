"""Phase 2A causal V10 data pipeline (train+val ONLY, median v_ref, zero E, sealed test)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import PREFIX_LEN, REF_WINDOW
from scripts.birole_pr_mamba_phase1.data_cache import (
    DEFAULT_CACHE_PATH,
    MAX_TARGET_LEN,
    build_or_load_cache,
)

# Disjoint fixed M=4 SOC phase bands (101 SOC points -> 4 contiguous intervals)
# Band 0: [0..24] (25 pts -> 26 padded), Band 1: [25..49] (25->26),
# Band 2: [50..74] (25->26), Band 3: [75..100] (26 pts).
SOC_BAND_SLICES = ((0, 25), (25, 50), (50, 75), (75, 101))
NUM_SOC_BANDS = len(SOC_BAND_SLICES)
SOC_BAND_PADDED_LEN = 26


def _causal_nanmedian_vref(
    R_raw: torch.Tensor, R_mask: torch.Tensor, cutoff_s: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute causal median reference voltage v_ref over slots < min(20, S) where ref_cnt >= 2."""
    dev = cutoff_s.device
    B = R_raw.shape[0]
    slot_idx = torch.arange(PREFIX_LEN, device=dev)[None, :]
    ref_keep = slot_idx < torch.clamp(cutoff_s, max=REF_WINDOW)[:, None]  # [B, 100]
    ref_mask = R_mask & ref_keep[:, :, None, None]                         # [B, 100, 2, 101]
    v_phys = torch.where(R_mask, R_raw[:, :, :, 0, :], 0.0)
    ref_cnt = ref_mask[:, :REF_WINDOW].sum(dim=1)                          # [B, 2, 101]
    ref_ok = ref_cnt >= 2
    v_slice = torch.where(ref_mask[:, :REF_WINDOW], v_phys[:, :REF_WINDOW], float("nan"))
    v_safe = torch.where(ref_ok.unsqueeze(1), v_slice, torch.zeros((B, 1, 2, 101), device=dev, dtype=v_phys.dtype))
    v_med = torch.nanmedian(v_safe, dim=1).values
    d_mask = R_mask & ref_ok.unsqueeze(1)
    d_phys = torch.where(d_mask, v_phys - v_med.unsqueeze(1), 0.0)
    return d_phys, d_mask


def compute_train_median_d_scalers(train_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Fit median-reference d scalers strictly on the TRAIN split (S=100, post-20 slots)."""
    R = train_data["R"]
    Rm = train_data["R_mask"]
    n_tr = R.shape[0]
    cutoff = torch.full((n_tr,), PREFIX_LEN, dtype=torch.long)
    d_phys, d_mask = _causal_nanmedian_vref(R, Rm, cutoff)
    d_mean = torch.zeros(2, dtype=torch.float32)
    d_std = torch.ones(2, dtype=torch.float32)
    for br in (0, 1):
        vals = d_phys[:, REF_WINDOW:, br, :][d_mask[:, REF_WINDOW:, br, :]]
        d_mean[br] = vals.mean()
        d_std[br] = vals.std().clamp_min(1e-4)
    return {"d_med_mean": d_mean, "d_med_std": d_std}


def load_phase2a_cache_and_scalers() -> Dict[str, Any]:
    cache = build_or_load_cache(DEFAULT_CACHE_PATH)
    assert cache.get("test_accessed") is False, "TEST SPLIT MUST REMAIN SEALED (test_accessed=False)!"
    assert len(cache["train"]["file_name"]) == 578, f"Expected 578 train cells, got {len(cache['train']['file_name'])}"
    assert len(cache["val"]["file_name"]) == 183, f"Expected 183 val cells, got {len(cache['val']['file_name'])}"
    scalers = dict(cache["scalers"])
    scalers.update(compute_train_median_d_scalers(cache["train"]))
    return {"cache": cache, "train": cache["train"], "val": cache["val"], "scalers": scalers, "test_accessed": False}


def slice_phase2a_prefix_batch(
    split_data: Dict[str, Any],
    indices: torch.Tensor,
    cutoff_s: torch.Tensor,
    scalers: Dict[str, torch.Tensor],
    *,
    include_b0: bool = False,
) -> Dict[str, Any]:
    """Slice exact causal prefix [1..S_i] with median v_ref and ZERO E features."""
    dev = cutoff_s.device
    idx_cpu = indices.cpu() if indices.device.type != "cpu" else indices
    B = int(len(idx_cpu))
    assert cutoff_s.shape == (B,) and bool(((cutoff_s >= 1) & (cutoff_s <= PREFIX_LEN)).all())

    slot_idx = torch.arange(PREFIX_LEN, device=dev)[None, :]
    prefix_keep = slot_idx < cutoff_s[:, None]

    R_raw = split_data["R"][idx_cpu].to(dev)
    R_mask_raw = split_data["R_mask"][idx_cpu].to(dev)
    cyc_mask = split_data["cycle_valid_mask"][idx_cpu].to(dev) & prefix_keep
    qd_slot = split_data["qd_slot"][idx_cpu].to(dev)
    R_mask = R_mask_raw & prefix_keep[:, :, None, None]

    # Causal median-reference intra-cycle d (no future cycles accessed)
    d_phys, d_mask = _causal_nanmedian_vref(R_raw, R_mask, cutoff_s)

    R_mean = scalers["R_mean"].to(dev)[None, None, :, :, None]
    R_std = scalers["R_std"].to(dev)[None, None, :, :, None]
    R_norm = torch.where(R_mask.unsqueeze(3), (R_raw - R_mean) / R_std, 0.0)

    dm_mean = scalers["d_med_mean"].to(dev)[None, None, :, None]
    dm_std = scalers["d_med_std"].to(dev)[None, None, :, None]
    d_norm = torch.where(d_mask, (d_phys - dm_mean) / dm_std, 0.0)

    sm_raw = split_data["static_meta"][idx_cpu].to(dev)
    sm_norm = (sm_raw - scalers["static_meta_mean"].to(dev)[None, :]) / scalers["static_meta_std"].to(dev)[None, :]
    qwen3 = split_data["qwen3_emb"][idx_cpu].to(dev)

    # Causal PhysicsAnchor strictly from observed positive Qd slots <= cutoff_s
    qd_valid = torch.isfinite(qd_slot) & (qd_slot > 0.0) & prefix_keep
    exact_slot = cutoff_s - 1
    exact_ok = qd_valid.gather(1, exact_slot[:, None]).squeeze(1)
    latest_slot = torch.where(qd_valid, slot_idx, -1).max(dim=1).values
    anchor_slot = torch.where(exact_ok, exact_slot, latest_slot)
    anchor_valid = anchor_slot >= 0
    anchor_cn = torch.where(anchor_valid, anchor_slot + 1, torch.zeros_like(anchor_slot))
    anchor_age = torch.where(anchor_valid, cutoff_s - anchor_cn, cutoff_s)
    a_S = torch.where(
        anchor_valid,
        qd_slot.gather(1, anchor_slot.clamp_min(0)[:, None]).squeeze(1),
        torch.zeros_like(cutoff_s, dtype=torch.float32),
    )

    soh_target = split_data["soh_target"][idx_cpu].to(dev)
    soh_label_valid = split_data["soh_label_valid"][idx_cpu].to(dev)
    eol_cn = split_data["eol_cycle_number"][idx_cpu].to(dev)
    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]
    pred_mask = soh_label_valid & (c_grid > cutoff_s[:, None]) & (c_grid <= eol_cn[:, None])

    y_anchor_slot = anchor_slot.clamp_min(0)[:, None]
    true_anchor_y = soh_target.gather(1, y_anchor_slot).squeeze(1)
    true_anchor_valid = anchor_valid & soh_label_valid.gather(1, y_anchor_slot).squeeze(1)

    out: Dict[str, Any] = {
        "file_name": [split_data["file_name"][int(i)] for i in idx_cpu],
        "dataset": [split_data["dataset"][int(i)] for i in idx_cpu],
        "R": R_norm,
        "R_mask": R_mask,
        "d": d_norm,
        "d_mask": d_mask,
        "cycle_valid_mask": cyc_mask,
        "qwen3_emb": qwen3,
        "static_meta": sm_norm,
        "physics_anchor": a_S,
        "anchor_valid": anchor_valid,
        "anchor_cn": anchor_cn,
        "anchor_age": anchor_age,
        "cutoff_s": cutoff_s,
        "soh_target": soh_target,
        "pred_mask": pred_mask,
        "true_anchor_y": true_anchor_y,
        "true_anchor_valid": true_anchor_valid,
        "eol_cycle_number": eol_cn,
        "right_censored": split_data["right_censored"][idx_cpu].to(dev),
    }

    if include_b0:
        b0_m = split_data["b0_mask"][idx_cpu].to(dev) & prefix_keep
        b0_curves = torch.where(b0_m[:, :, None, None], split_data["b0_curves"][idx_cpu].to(dev), 0.0)
        b0_soc = torch.where(b0_m[:, :, None], split_data["b0_soc"][idx_cpu].to(dev), 0.0)
        b0_soh_in = torch.where(prefix_keep & (qd_slot > 0), split_data["b0_soh_causal"][idx_cpu].to(dev), 0.0)
        b0_ce_ee = torch.where(b0_m[:, :, None], split_data["b0_ce_ee"][idx_cpu].to(dev), 0.0)
        out.update({
            "b0_curves": b0_curves,
            "b0_mask": b0_m.to(torch.float32),
            "b0_soc": b0_soc,
            "b0_soh_input": b0_soh_in.unsqueeze(-1),
            "b0_ce_ee": b0_ce_ee,
        })
    return out
