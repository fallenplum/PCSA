"""Fast Phase 2B V10 causal data slicer with precomputed nanmedian v_ref tables (zero E features)."""
from __future__ import annotations

from typing import Any, Dict

import torch

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import PREFIX_LEN, REF_WINDOW
from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phaseband_mamba_phase2a.data_pipeline import load_phase2a_cache_and_scalers


def _build_split_median_vref_tables(split_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Precompute exact causal nanmedian v_ref(1..20) tables on CPU so slicing runs in O(1) GPU gather."""
    R = split_data["R"]            # [N, 100, 2, 2, 101]
    Rm = split_data["R_mask"]      # [N, 100, 2, 101]
    v_all = R[:, :, :, 0, :]       # [N, 100, 2, 101]
    N, _, BR, G = v_all.shape

    v_ref_table = torch.zeros((N, REF_WINDOW, BR, G), dtype=torch.float32)
    ref_ok_table = torch.zeros((N, REF_WINDOW, BR, G), dtype=torch.bool)
    for s_ref in range(1, REF_WINDOW + 1):
        rm = Rm[:, :s_ref]
        ref_cnt = rm.sum(dim=1)
        ref_ok = ref_cnt >= 2
        v_slice = torch.where(rm, v_all[:, :s_ref], float("nan"))
        v_safe = torch.where(ref_ok.unsqueeze(1), v_slice, torch.zeros((N, 1, BR, G), dtype=torch.float32))
        v_med = torch.nanmedian(v_safe, dim=1).values
        v_ref_table[:, s_ref - 1] = torch.where(ref_ok, v_med, 0.0)
        ref_ok_table[:, s_ref - 1] = ref_ok
    return {"v_ref_table": v_ref_table, "ref_ok_table": ref_ok_table}


def prepare_phase2b_data(device: torch.device | None = None, *, include_b0: bool = False) -> Dict[str, Any]:
    """Load V10 train+val cache (test sealed), attach train-only median scalers & precomputed v_ref tables."""
    p2 = load_phase2a_cache_and_scalers()
    assert p2["test_accessed"] is False, "TEST SPLIT MUST REMAIN SEALED!"

    for sp_name in ("train", "val"):
        tabs = _build_split_median_vref_tables(p2[sp_name])
        p2[sp_name].update(tabs)

    if device is not None:
        scalers_dev = {k: v.to(device) for k, v in p2["scalers"].items()}
        gpu_keys = [
            "R", "R_mask", "cycle_valid_mask", "qd_slot", "v_ref_table", "ref_ok_table",
            "qwen3_emb", "static_meta", "soh_target", "soh_label_valid",
            "eol_cycle_number", "right_censored",
        ]
        if include_b0:
            gpu_keys.extend(["b0_curves", "b0_soc", "b0_mask", "b0_soh_causal", "b0_ce_ee"])

        def _move(sp: Dict[str, Any]) -> Dict[str, Any]:
            out = dict(sp)
            for k in gpu_keys:
                out[k] = sp[k].to(device)
            return out

        return {
            "train": _move(p2["train"]),
            "val": _move(p2["val"]),
            "scalers": scalers_dev,
            "test_accessed": False,
        }

    return p2


def slice_phase2b_prefix_batch(
    split_data: Dict[str, Any],
    indices: torch.Tensor,
    cutoff_s: torch.Tensor,
    scalers: Dict[str, torch.Tensor],
    *,
    include_b0: bool = False,
) -> Dict[str, Any]:
    """Fast O(1)-gather causal prefix slicer matching Phase 2A exact median v_ref & ZERO E features."""
    dev = cutoff_s.device
    idx_dev = indices.to(dev) if indices.device != dev else indices
    idx_cpu = indices.cpu() if indices.device.type != "cpu" else indices
    B = int(len(idx_cpu))
    assert cutoff_s.shape == (B,) and bool(((cutoff_s >= 1) & (cutoff_s <= PREFIX_LEN)).all())

    slot_idx = torch.arange(PREFIX_LEN, device=dev)[None, :]
    prefix_keep = slot_idx < cutoff_s[:, None]

    # Pick tensors cleanly whether split_data is on CPU or GPU
    def _gather_tensor(key: str) -> torch.Tensor:
        t = split_data[key]
        return t[idx_dev if t.device == dev else idx_cpu].to(dev)

    R_raw = _gather_tensor("R")
    R_mask = _gather_tensor("R_mask") & prefix_keep[:, :, None, None]
    cyc_mask = _gather_tensor("cycle_valid_mask") & prefix_keep
    qd_slot = _gather_tensor("qd_slot")

    s_ref_idx = torch.clamp(cutoff_s, max=REF_WINDOW) - 1
    v_med_all = _gather_tensor("v_ref_table")
    ref_ok_all = _gather_tensor("ref_ok_table")
    b_arange = torch.arange(B, device=dev)
    v_med = v_med_all[b_arange, s_ref_idx]           # [B, 2, 101]
    ref_ok = ref_ok_all[b_arange, s_ref_idx]         # [B, 2, 101]

    v_phys = torch.where(R_mask, R_raw[:, :, :, 0, :], 0.0)
    d_mask = R_mask & ref_ok.unsqueeze(1)
    d_phys = torch.where(d_mask, v_phys - v_med.unsqueeze(1), 0.0)

    R_mean = scalers["R_mean"].to(dev)[None, None, :, :, None]
    R_std = scalers["R_std"].to(dev)[None, None, :, :, None]
    R_norm = torch.where(R_mask.unsqueeze(3), (R_raw - R_mean) / R_std, 0.0)

    dm_mean = scalers["d_med_mean"].to(dev)[None, None, :, None]
    dm_std = scalers["d_med_std"].to(dev)[None, None, :, None]
    d_norm = torch.where(d_mask, (d_phys - dm_mean) / dm_std, 0.0)

    sm_raw = _gather_tensor("static_meta")
    sm_norm = (sm_raw - scalers["static_meta_mean"].to(dev)[None, :]) / scalers["static_meta_std"].to(dev)[None, :]
    qwen3 = _gather_tensor("qwen3_emb")

    qd_valid = torch.isfinite(qd_slot) & (qd_slot > 0.0) & prefix_keep
    exact_slot = cutoff_s - 1
    exact_ok = qd_valid.gather(1, exact_slot[:, None]).squeeze(1)
    latest_slot = torch.where(qd_valid, slot_idx, -1).max(dim=1).values
    anchor_slot = torch.where(exact_ok, exact_slot, latest_slot)
    anchor_valid = anchor_slot >= 0
    anchor_cn = torch.where(anchor_valid, anchor_slot + 1, torch.zeros_like(anchor_slot))
    origin_cn = torch.where(anchor_valid, anchor_cn, cutoff_s)
    anchor_age = torch.where(anchor_valid, cutoff_s - anchor_cn, torch.zeros_like(cutoff_s))
    a_S = torch.where(
        anchor_valid,
        qd_slot.gather(1, anchor_slot.clamp_min(0)[:, None]).squeeze(1),
        torch.zeros_like(cutoff_s, dtype=torch.float32),
    )

    soh_target = _gather_tensor("soh_target")
    soh_label_valid = _gather_tensor("soh_label_valid")
    eol_cn = _gather_tensor("eol_cycle_number")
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
        "origin_cn": origin_cn,
        "anchor_age": anchor_age,
        "cutoff_s": cutoff_s,
        "soh_target": soh_target,
        "pred_mask": pred_mask,
        "true_anchor_y": true_anchor_y,
        "true_anchor_valid": true_anchor_valid,
        "eol_cycle_number": eol_cn,
        "right_censored": _gather_tensor("right_censored"),
    }

    if include_b0:
        b0_m = _gather_tensor("b0_mask") & prefix_keep
        b0_curves = torch.where(b0_m[:, :, None, None], _gather_tensor("b0_curves"), 0.0)
        b0_soc = torch.where(b0_m[:, :, None], _gather_tensor("b0_soc"), 0.0)
        b0_soh_in = torch.where(prefix_keep & (qd_slot > 0), _gather_tensor("b0_soh_causal"), 0.0)
        b0_ce_ee = torch.where(b0_m[:, :, None], _gather_tensor("b0_ce_ee"), 0.0)
        out.update({
            "b0_curves": b0_curves,
            "b0_mask": b0_m.to(torch.float32),
            "b0_soc": b0_soc,
            "b0_soh_input": b0_soh_in.unsqueeze(-1),
            "b0_ce_ee": b0_ce_ee,
        })
    return out
