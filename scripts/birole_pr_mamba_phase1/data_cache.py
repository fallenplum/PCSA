"""Phase 1 V10 cache builder (train+val ONLY, test strictly sealed) & causal prefix slicer."""
from __future__ import annotations

import csv
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import (
    E_FEATURE_NAMES,
    PREFIX_LEN,
    REF_WINDOW,
    _causal_spike_hold,
    build_b0_causal_model_inputs,
    build_s1_causal_model_inputs,
    compute_denominator,
)

LOCAL_V10_ROOT = Path(r"D:\develop\patchtst\BatteryLife\dataset")
MANIFEST_PATH = REPO_ROOT / "reports" / "birole_pr_mamba_phase0r_audit" / "split_manifest.csv"
QWEN3_PATH = REPO_ROOT.parent / "third_party" / "BatteryMFormer" / "data_provider" / "prompt_embeddings" / "Qwen3_total.pkl"
DEFAULT_CACHE_PATH = REPO_ROOT / ".cache" / "birole_phase1_v10_cache.pt"
MAX_TARGET_LEN = 5000


def _extract_single_train_val_cell(row: Dict[str, str]) -> Dict[str, Any]:
    fn = row["file_name"]
    split = row["split"]
    assert split in ("train", "val"), f"Refusing non-train/val split in Phase 1 cache: {split}"
    pkl_path = LOCAL_V10_ROOT / row["pkl_rel_path"]
    with open(pkl_path, "rb") as f:
        bdata = pickle.load(f)

    q_nom_raw, q_nom_used, soc_s, soc_e, dod, q_label = compute_denominator(fn, bdata)
    vmin = float(bdata.get("min_voltage_limit_in_V", 2.5) or 2.5)
    vmax = float(bdata.get("max_voltage_limit_in_V", 4.2) or 4.2)
    static_meta = np.array([math.log(max(q_nom_used, 1e-6)), dod, vmin, vmax], dtype=np.float32)

    # 1. S1 prefix R, E, cycle_valid_mask, qd_slot
    s1 = build_s1_causal_model_inputs(fn, bdata, cutoff_s=PREFIX_LEN, max_slots=PREFIX_LEN)
    al = s1["aligned"]
    R_arr = s1["tensors"]["R"].squeeze(0).numpy().astype(np.float32)          # [100, 2, 2, 101]
    R_mask = s1["tensors"]["R_mask"].squeeze(0).numpy().astype(bool)         # [100, 2, 101]
    E_arr = s1["tensors"]["E"].squeeze(0).numpy().astype(np.float32)          # [100, 8]
    E_mask = s1["tensors"]["E_mask"].squeeze(0).numpy().astype(bool)         # [100, 8]
    cyc_mask = al["cycle_valid_mask"].astype(bool)                           # [100]
    qd_slot = (al["qd_per_slot"] / q_label).astype(np.float32)               # [100], NaN if invalid/zero

    # 2. B0 causal inputs (S=100 container; sliced causally at cutoff S during training/eval)
    b0 = build_b0_causal_model_inputs(fn, bdata, aging_condition_embedding=None, cutoff_s=PREFIX_LEN, max_slots=PREFIX_LEN)
    b0_curves = b0["cycle_curve_data"].squeeze(0).numpy().astype(np.float32)  # [100, 3, 300]
    b0_soc = b0["soc_input"].squeeze(0).numpy().astype(np.float32)            # [100, 300]
    b0_mask = (b0["curve_attn_mask"].squeeze(0).numpy() > 0.5).astype(bool)   # [100]
    b0_soh_causal = b0["soh_input"].squeeze(0, -1).numpy().astype(np.float32) # [100]
    b0_ce_ee = b0["cycle_level_features"].squeeze(0).numpy().astype(np.float32)  # [100, 2]

    # 3. True cycle_number-indexed target labels (V10_reconstructed_soh)
    ordered = sorted(bdata["cycle_data"], key=lambda c: int(c["cycle_number"]))
    cns: List[int] = []
    raw_sohs: List[float] = []
    raw_valid: List[bool] = []
    for cyc in ordered:
        cn = int(cyc["cycle_number"])
        if cn < 1 or cn > MAX_TARGET_LEN:
            continue
        qd = np.asarray(cyc["discharge_capacity_in_Ah"], dtype=np.float64)
        qd_fin = qd[np.isfinite(qd) & (qd >= 0)]
        qd_max = float(qd_fin.max()) if qd_fin.size > 0 else 0.0
        cns.append(cn)
        raw_sohs.append(qd_max / q_label)
        # Missing or zero-capacity cycle MUST NOT be treated as real observation!
        raw_valid.append(bool(qd_max > 0.0 and np.isfinite(qd_max)))

    fixed_sohs, _ = _causal_spike_hold(raw_sohs, max_drop=0.03)
    final_soh = fixed_sohs[-1]
    if final_soh <= 0.8:
        eol_idx = next(i for i, s in enumerate(fixed_sohs) if s <= 0.8)
        cns = cns[: eol_idx + 1]
        fixed_sohs = fixed_sohs[: eol_idx + 1]
        raw_valid = raw_valid[: eol_idx + 1]
        right_censored = False
    else:
        right_censored = True

    eol_cn = int(cns[-1])
    soh_target = np.zeros(MAX_TARGET_LEN, dtype=np.float32)
    soh_label_valid = np.zeros(MAX_TARGET_LEN, dtype=bool)
    for cn, s_val, is_v in zip(cns, fixed_sohs, raw_valid):
        if 1 <= cn <= MAX_TARGET_LEN and is_v and np.isfinite(s_val) and s_val > 0.0:
            soh_target[cn - 1] = np.float32(s_val)
            soh_label_valid[cn - 1] = True

    del bdata
    return {
        "file_name": fn,
        "dataset": row["dataset"],
        "split": split,
        "R": R_arr,
        "R_mask": R_mask,
        "E": E_arr,
        "E_mask": E_mask,
        "cycle_valid_mask": cyc_mask,
        "qd_slot": qd_slot,
        "b0_curves": b0_curves,
        "b0_soc": b0_soc,
        "b0_mask": b0_mask,
        "b0_soh_causal": b0_soh_causal,
        "b0_ce_ee": b0_ce_ee,
        "static_meta": static_meta,
        "soh_target": soh_target,
        "soh_label_valid": soh_label_valid,
        "eol_cycle_number": eol_cn,
        "right_censored": right_censored,
    }


def _fit_train_scalers(train_rec: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Fit ALL normalization stats strictly on train split ONLY."""
    R = train_rec["R"]          # [N_tr, 100, 2, 2, 101]
    Rm = train_rec["R_mask"]    # [N_tr, 100, 2, 101]
    R_mean = torch.zeros((2, 2), dtype=torch.float32)
    R_std = torch.ones((2, 2), dtype=torch.float32)
    for br in (0, 1):
        m = Rm[:, :, br, :]  # [N_tr, 100, 101]
        for ch in (0, 1):
            vals = R[:, :, br, ch, :][m]
            R_mean[br, ch] = vals.mean()
            R_std[br, ch] = vals.std().clamp_min(1e-4)

    # d scaler on train split (S=100 causal reference from first 20 slots)
    v_all = R[:, :, :, 0, :]                     # [N_tr, 100, 2, 101]
    ref_m = Rm[:, :REF_WINDOW, :, :]             # [N_tr, 20, 2, 101]
    ref_cnt = ref_m.sum(dim=1)                   # [N_tr, 2, 101]
    ref_ok = ref_cnt >= 2
    v_ref = (v_all[:, :REF_WINDOW] * ref_m).sum(dim=1) / ref_cnt.clamp_min(1)
    d_raw = v_all - v_ref.unsqueeze(1)
    d_m = Rm & ref_ok.unsqueeze(1)
    d_mean = torch.zeros(2, dtype=torch.float32)
    d_std = torch.ones(2, dtype=torch.float32)
    for br in (0, 1):
        vals = d_raw[:, REF_WINDOW:, br, :][d_m[:, REF_WINDOW:, br, :]]
        d_mean[br] = vals.mean()
        d_std[br] = vals.std().clamp_min(1e-4)

    E = train_rec["E"]          # [N_tr, 100, 8]
    Em = train_rec["E_mask"]    # [N_tr, 100, 8]
    E_mean = torch.zeros(len(E_FEATURE_NAMES), dtype=torch.float32)
    E_std = torch.ones(len(E_FEATURE_NAMES), dtype=torch.float32)
    for j in range(len(E_FEATURE_NAMES)):
        vals = E[:, :, j][Em[:, :, j]]
        E_mean[j] = vals.mean()
        E_std[j] = vals.std().clamp_min(1e-4)

    sm = train_rec["static_meta"]
    sm_mean = sm.mean(dim=0)
    sm_std = sm.std(dim=0).clamp_min(1e-4)

    return {
        "R_mean": R_mean, "R_std": R_std,
        "d_mean": d_mean, "d_std": d_std,
        "E_mean": E_mean, "E_std": E_std,
        "static_meta_mean": sm_mean, "static_meta_std": sm_std,
    }


def _stack_split(items: List[Dict[str, Any]], qwen3: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "file_name": [x["file_name"] for x in items],
        "dataset": [x["dataset"] for x in items],
        "R": torch.from_numpy(np.stack([x["R"] for x in items], axis=0)),
        "R_mask": torch.from_numpy(np.stack([x["R_mask"] for x in items], axis=0)),
        "E": torch.from_numpy(np.stack([x["E"] for x in items], axis=0)),
        "E_mask": torch.from_numpy(np.stack([x["E_mask"] for x in items], axis=0)),
        "cycle_valid_mask": torch.from_numpy(np.stack([x["cycle_valid_mask"] for x in items], axis=0)),
        "qd_slot": torch.from_numpy(np.stack([x["qd_slot"] for x in items], axis=0)),
        "b0_curves": torch.from_numpy(np.stack([x["b0_curves"] for x in items], axis=0)),
        "b0_soc": torch.from_numpy(np.stack([x["b0_soc"] for x in items], axis=0)),
        "b0_mask": torch.from_numpy(np.stack([x["b0_mask"] for x in items], axis=0)),
        "b0_soh_causal": torch.from_numpy(np.stack([x["b0_soh_causal"] for x in items], axis=0)),
        "b0_ce_ee": torch.from_numpy(np.stack([x["b0_ce_ee"] for x in items], axis=0)),
        "qwen3_emb": torch.from_numpy(
            np.stack([np.asarray(qwen3[x["file_name"]], dtype=np.float32).reshape(-1) for x in items], axis=0)
        ),
        "static_meta": torch.from_numpy(np.stack([x["static_meta"] for x in items], axis=0)),
        "soh_target": torch.from_numpy(np.stack([x["soh_target"] for x in items], axis=0)),
        "soh_label_valid": torch.from_numpy(np.stack([x["soh_label_valid"] for x in items], axis=0)),
        "eol_cycle_number": torch.tensor([x["eol_cycle_number"] for x in items], dtype=torch.int32),
        "right_censored": torch.tensor([x["right_censored"] for x in items], dtype=torch.bool),
    }


def build_or_load_cache(cache_path: Path = DEFAULT_CACHE_PATH, force_rebuild: bool = False) -> Dict[str, Any]:
    if cache_path.exists() and not force_rebuild:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        m_rows = list(csv.DictReader(f))

    # Strict train+val ONLY; NEVER load test split into Phase 1 fast-check cache
    tv_rows = [r for r in m_rows if r["eligible_for_phase1"] == "True" and r["split"] in ("train", "val")]
    assert len(tv_rows) == 761, f"Expected 761 train+val eligible cells, got {len(tv_rows)}"

    with open(QWEN3_PATH, "rb") as f:
        qwen3 = pickle.load(f)

    n_workers = min(4, os.cpu_count() or 1)
    print(f"[DataCache] Extracting {len(tv_rows)} train+val cells (test_accessed=False) with {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        extracted = list(pool.map(_extract_single_train_val_cell, tv_rows, chunksize=8))

    train_items = [x for x in extracted if x["split"] == "train"]
    val_items = [x for x in extracted if x["split"] == "val"]
    train_data = _stack_split(train_items, qwen3)
    val_data = _stack_split(val_items, qwen3)
    scalers = _fit_train_scalers(train_data)

    payload = {
        "version": "birole_phase1_v10_cache_v1",
        "test_accessed": False,
        "train": train_data,
        "val": val_data,
        "scalers": scalers,
    }
    torch.save(payload, cache_path)
    print(f"[DataCache] Saved {cache_path} (train={len(train_items)}, val={len(val_items)}, test_accessed=False)")
    return payload


def slice_causal_prefix_batch(
    split_data: Dict[str, Any],
    indices: torch.Tensor,
    cutoff_s: torch.Tensor,
    scalers: Dict[str, torch.Tensor],
    *,
    include_b0: bool = False,
) -> Dict[str, Any]:
    """Slice exact causal prefix [1..S_i] per sample without using mask.sum()."""
    dev = cutoff_s.device
    idx_cpu = indices.cpu() if indices.device.type != "cpu" else indices
    B = int(len(idx_cpu))
    assert cutoff_s.shape == (B,) and bool(((cutoff_s >= 1) & (cutoff_s <= 100)).all())

    slot_idx = torch.arange(PREFIX_LEN, device=dev)[None, :]  # [1, 100]
    prefix_keep = slot_idx < cutoff_s[:, None]                # [B, 100]

    R_raw = split_data["R"][idx_cpu].to(dev)
    R_mask_raw = split_data["R_mask"][idx_cpu].to(dev)
    E_raw = split_data["E"][idx_cpu].to(dev)
    E_mask_raw = split_data["E_mask"][idx_cpu].to(dev)
    cyc_mask_raw = split_data["cycle_valid_mask"][idx_cpu].to(dev)
    qd_slot = split_data["qd_slot"][idx_cpu].to(dev)

    cyc_mask = cyc_mask_raw & prefix_keep
    R_mask = R_mask_raw & prefix_keep[:, :, None, None]
    E_mask = E_mask_raw & prefix_keep[:, :, None]

    # Causal intra-cycle d computed strictly from R[:, :min(20, S)]
    v_phys = torch.where(R_mask, R_raw[:, :, :, 0, :], 0.0)   # [B, 100, 2, 101]
    ref_keep = slot_idx < torch.clamp(cutoff_s, max=REF_WINDOW)[:, None]
    ref_mask = R_mask & ref_keep[:, :, None, None]
    ref_cnt = ref_mask.sum(dim=1)                             # [B, 2, 101]
    ref_ok = ref_cnt >= 2                                     # Requires >= 2 valid cycles
    v_ref = (v_phys * ref_mask).sum(dim=1) / ref_cnt.clamp_min(1)
    d_mask = R_mask & ref_ok.unsqueeze(1)
    d_phys = torch.where(d_mask, v_phys - v_ref.unsqueeze(1), 0.0)

    # Normalize R, d, E, static_meta using TRAIN-ONLY scalers
    R_mean = scalers["R_mean"].to(dev)[None, None, :, :, None]
    R_std = scalers["R_std"].to(dev)[None, None, :, :, None]
    R_norm = torch.where(R_mask.unsqueeze(3), (R_raw - R_mean) / R_std, 0.0)

    d_mean = scalers["d_mean"].to(dev)[None, None, :, None]
    d_std = scalers["d_std"].to(dev)[None, None, :, None]
    d_norm = torch.where(d_mask, (d_phys - d_mean) / d_std, 0.0)

    E_mean = scalers["E_mean"].to(dev)[None, None, :]
    E_std = scalers["E_std"].to(dev)[None, None, :]
    E_norm = torch.where(E_mask, (E_raw - E_mean) / E_std, 0.0)

    sm_raw = split_data["static_meta"][idx_cpu].to(dev)
    sm_norm = (sm_raw - scalers["static_meta_mean"].to(dev)[None, :]) / scalers["static_meta_std"].to(dev)[None, :]
    qwen3 = split_data["qwen3_emb"][idx_cpu].to(dev)

    # PhysicsAnchor strictly from observed slots <= S_i with anchor_age = S - anchor_cn
    qd_valid = torch.isfinite(qd_slot) & (qd_slot > 0.0) & prefix_keep
    exact_slot = cutoff_s - 1
    exact_ok = qd_valid.gather(1, exact_slot[:, None]).squeeze(1)
    latest_slot = torch.where(qd_valid, slot_idx, -1).max(dim=1).values
    anchor_slot = torch.where(exact_ok, exact_slot, latest_slot)
    anchor_valid = anchor_slot >= 0
    anchor_cn = torch.where(anchor_valid, anchor_slot + 1, torch.zeros_like(anchor_slot))
    anchor_age = torch.where(anchor_valid, cutoff_s - anchor_cn, cutoff_s)
    a_S = torch.where(anchor_valid, qd_slot.gather(1, anchor_slot.clamp_min(0)[:, None]).squeeze(1), torch.zeros_like(cutoff_s, dtype=torch.float32))

    # True cycle_number target mask (c > S_i and c <= eol_cn and observed positive Qd)
    soh_target = split_data["soh_target"][idx_cpu].to(dev)
    soh_label_valid = split_data["soh_label_valid"][idx_cpu].to(dev)
    eol_cn = split_data["eol_cycle_number"][idx_cpu].to(dev)
    c_grid = torch.arange(1, MAX_TARGET_LEN + 1, device=dev)[None, :]
    pred_mask = soh_label_valid & (c_grid > cutoff_s[:, None]) & (c_grid <= eol_cn[:, None])

    # True anchor target y_S at anchor_cn - 1 (for Anchor / Change / Cross-Term decomposition)
    y_anchor_slot = anchor_slot.clamp_min(0)[:, None]
    true_anchor_y = soh_target.gather(1, y_anchor_slot).squeeze(1)
    true_anchor_valid = anchor_valid & soh_label_valid.gather(1, y_anchor_slot).squeeze(1)

    out: Dict[str, Any] = {
        "R": R_norm,
        "R_mask": R_mask,
        "d": d_norm,
        "d_mask": d_mask,
        "E": E_norm,
        "E_mask": E_mask,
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
        "dataset": [split_data["dataset"][int(i)] for i in idx_cpu],
    }

    if include_b0:
        b0_m = split_data["b0_mask"][idx_cpu].to(dev) & prefix_keep
        b0_curves = torch.where(b0_m[:, :, None, None], split_data["b0_curves"][idx_cpu].to(dev), 0.0)
        b0_soc = torch.where(b0_m[:, :, None], split_data["b0_soc"][idx_cpu].to(dev), 0.0)
        b0_soh_in = torch.where(prefix_keep & (split_data["qd_slot"][idx_cpu].to(dev) > 0), split_data["b0_soh_causal"][idx_cpu].to(dev), 0.0)
        b0_ce_ee = torch.where(b0_m[:, :, None], split_data["b0_ce_ee"][idx_cpu].to(dev), 0.0)
        out.update({
            "b0_curves": b0_curves,
            "b0_mask": b0_m.to(torch.float32),
            "b0_soc": b0_soc,
            "b0_soh_input": b0_soh_in.unsqueeze(-1),
            "b0_ce_ee": b0_ce_ee,
        })
    return out


def _vectorized_masked_shuffle(x: torch.Tensor, mask: torch.Tensor, dim: int, generator: torch.Generator) -> torch.Tensor:
    """Permute True-masked elements along `dim` cleanly in O(1) Python steps, preserving mask & marginals."""
    xt = x.movedim(dim, -1)
    mt = mask.movedim(dim, -1)
    K = xt.shape[-1]
    base_idx = torch.arange(K, device=xt.device, dtype=torch.float32)
    # Place True slots before False slots stably for destination indices
    dst_key = torch.where(mt, base_idx * 1e-5, 2.0 + base_idx * 1e-5)
    dst_idx = torch.argsort(dst_key, dim=-1)
    # Randomize True slots while keeping False slots in exact same trailing positions
    rand_scores = torch.rand(mt.shape, generator=generator, dtype=torch.float32).to(xt.device)
    src_key = torch.where(mt, rand_scores, 2.0 + base_idx * 1e-5)
    src_idx = torch.argsort(src_key, dim=-1)
    shuffled = torch.empty_like(xt)
    shuffled.scatter_(-1, dst_idx, xt.gather(-1, src_idx))
    return shuffled.movedim(-1, dim)


def shuffle_d_soc(d: torch.Tensor, d_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Permute valid SOC bins per (batch, cycle, branch), preserving d_mask & SOC marginals."""
    return _vectorized_masked_shuffle(d, d_mask, dim=-1, generator=generator)


def shuffle_e_cycles(E: torch.Tensor, E_mask: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Permute valid cycles per (batch, feature), preserving E_mask & cycle marginals."""
    return _vectorized_masked_shuffle(E, E_mask, dim=1, generator=generator)
