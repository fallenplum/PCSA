"""Core protocol, truncated inner-source split, and Direct Degradation Supervision loss for P1-B3 rev2."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT

P1B3_SPEC_VERSION = "eo_ddssm_p1b3_rev2_v1"
P1B3_RESEARCH_DIR = ROOT / "research" / "eo_ddssm_p1b3_rev2"
P1B3_CACHE_DIR = ROOT / ".cache" / "eo_ddssm_p1b3_rev2"
P1B3_FITS_DIR = P1B3_CACHE_DIR / "fits"
P1B3_EVAL_DIR = P1B3_CACHE_DIR / "eval_predictions"

LOCK_PATH = P1B3_RESEARCH_DIR / "P1B3_PROTOCOL_LOCK.json"
SPLIT_MANIFEST_PATH = P1B3_RESEARCH_DIR / "P1B3_INNER_SPLIT_MANIFEST.json"
PREFLIGHT_SUMMARY_PATH = P1B3_RESEARCH_DIR / "P1B3_PREFLIGHT_SUMMARY.json"
SEAL_PATH = P1B3_RESEARCH_DIR / "P1B3_INNER_SELECTIONS_SEALED.json"
EVAL_GATE_PATH = P1B3_RESEARCH_DIR / "P1B3_PSEUDO_EXTRAP_EVAL_GATE.json"

INNER_SPLIT_SEED = 20261128
INNER_SELECT_FRAC = 0.20
PRIMARY_QUANTILE_PCT = 80.0
FALLBACK_QUANTILE_PCT = 70.0
MAX_AUX_SHIFT_CYCLES = 60  # K=100 eval vs K=40 min aux training cutoff: (c - 100) > (C_cut - 40) <=> c > C_cut + 60

# Pre-registered sample feasibility thresholds on source-train ONLY (locked before any source-val label read)
FEASIBILITY_THRESHOLDS: Dict[str, int] = {
    "min_fit_in_cells": 250,
    "min_fit_in_query_points": 3000,
    "min_fit_in_delta100_points": 3000,
    "min_select_in_cells": 60,
    "min_select_in_query_points": 800,
    "min_select_strict_out_cells": 10,
    "min_select_strict_out_query_points": 200,
}

P1B3_ARMS: Tuple[Dict[str, Any], ...] = (
    {
        "arm": "B3-C0",
        "route_arm": "Route-10",
        "lambda_delta": 0.0,
        "description": "Original Route-10 (anchor_view=1, change_view=0, lambda_delta=0, lambda_V=0)",
    },
    {
        "arm": "B3-C1",
        "route_arm": "Route-10",
        "lambda_delta": 1.0,
        "description": "Route-10 + Direct Degradation Supervision (lambda_delta=1, lambda_V=0)",
    },
)
P1B3_ARM_BY_NAME: Dict[str, Dict[str, Any]] = {a["arm"]: a for a in P1B3_ARMS}
P1B3_ARM_NAMES: Tuple[str, ...] = tuple(a["arm"] for a in P1B3_ARMS)


def scheduled_p1b3_units() -> List[Dict[str, Any]]:
    units: List[Dict[str, Any]] = []
    for fold in p1a_c.FOLDS:
        for seed in p1a_c.SEEDS:
            for arm_name in P1B3_ARM_NAMES:
                spec = P1B3_ARM_BY_NAME[arm_name]
                units.append(
                    {
                        "name": f"{fold}__{arm_name}__{seed}",
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm_name,
                        "route_arm": spec["route_arm"],
                        "lambda_delta": float(spec["lambda_delta"]),
                        "anchor_view": 1,
                        "change_view": 0,
                    }
                )
    return units


def slice_static_cache(cache: Mapping[str, Any], indices: np.ndarray) -> Dict[str, np.ndarray]:
    """Slice cell-indexed arrays of an R1 static cache without touching non-cell metadata."""
    idx = np.asarray(indices, dtype=np.int64)
    n_total = int(cache["q"].shape[0])
    out: Dict[str, np.ndarray] = {}
    for k, v in cache.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_total:
            out[k] = np.ascontiguousarray(v[idx])
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
    return out


def _evaluate_quantile_candidate(
    q_pct: float,
    q_rec: np.ndarray,
    fit_qm: np.ndarray,
    fit_am: np.ndarray,
    sel_qm: np.ndarray,
) -> Dict[str, Any]:
    fit_valid_cycles = np.broadcast_to(q_rec[None, :], fit_qm.shape)[fit_qm]
    raw_q = float(np.percentile(fit_valid_cycles, q_pct))
    supported_le = q_rec[(q_rec <= raw_q) & fit_qm.any(axis=0)]
    c_cut = int(supported_le.max())
    strict_cut = int(c_cut + MAX_AUX_SHIFT_CYCLES)

    fit_in = fit_qm & (q_rec[None, :] <= c_cut)
    fit_d100 = fit_in & fit_am[:, 3][:, None]
    sel_in = sel_qm & (q_rec[None, :] <= c_cut)
    sel_abs_out = sel_qm & (q_rec[None, :] > c_cut)
    sel_strict_out = sel_qm & (q_rec[None, :] > strict_cut)

    stats = {
        "quantile_pct": float(q_pct),
        "raw_quantile_cycle": raw_q,
        "c_cut_abs_cycle": c_cut,
        "max_rel_dist_K100": int(c_cut - 100),
        "max_rel_dist_all_K_at_K40": int(c_cut - 40),
        "max_t_head_K100": round((c_cut - 100) / 1000.0, 6),
        "max_t_head_all_K": round((c_cut - 40) / 1000.0, 6),
        "strict_rel_outside_min_abs_cycle_at_K100": int(strict_cut + 1),
        "fit_in_cells": int(fit_in.any(axis=1).sum()),
        "fit_in_query_points": int(fit_in.sum()),
        "fit_in_delta100_points": int(fit_d100.sum()),
        "select_in_cells": int(sel_in.any(axis=1).sum()),
        "select_in_query_points": int(sel_in.sum()),
        "select_abs_out_cells": int(sel_abs_out.any(axis=1).sum()),
        "select_abs_out_query_points": int(sel_abs_out.sum()),
        "select_strict_out_cells": int(sel_strict_out.any(axis=1).sum()),
        "select_strict_out_query_points": int(sel_strict_out.sum()),
    }
    checks = {
        "fit_in_cells_ok": stats["fit_in_cells"] >= FEASIBILITY_THRESHOLDS["min_fit_in_cells"],
        "fit_in_query_points_ok": stats["fit_in_query_points"] >= FEASIBILITY_THRESHOLDS["min_fit_in_query_points"],
        "fit_in_delta100_points_ok": stats["fit_in_delta100_points"] >= FEASIBILITY_THRESHOLDS["min_fit_in_delta100_points"],
        "select_in_cells_ok": stats["select_in_cells"] >= FEASIBILITY_THRESHOLDS["min_select_in_cells"],
        "select_in_query_points_ok": stats["select_in_query_points"] >= FEASIBILITY_THRESHOLDS["min_select_in_query_points"],
        "select_strict_out_cells_ok": stats["select_strict_out_cells"] >= FEASIBILITY_THRESHOLDS["min_select_strict_out_cells"],
        "select_strict_out_query_points_ok": stats["select_strict_out_query_points"] >= FEASIBILITY_THRESHOLDS["min_select_strict_out_query_points"],
    }
    stats["feasibility_checks"] = checks
    stats["feasible"] = bool(all(checks.values()))
    return stats


def compute_inner_split_spec(fold: str, train_pack: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """Deterministically partition source-train by battery (domain-stratified) and lock C_cut on inner-fit ONLY."""
    doms = np.asarray(train_pack["domains"], dtype=str)
    ids = np.asarray(train_pack["ids"], dtype=str)
    q_rec = np.asarray(train_pack["query_records"], dtype=np.int64)
    qm = np.asarray(train_pack["query_loss_mask"], dtype=bool)
    am = np.asarray(train_pack["anchor_mask"], dtype=bool)

    fold_salt = 0 if fold == "ISU_ILCC" else 1
    rng = np.random.default_rng(np.random.SeedSequence([INNER_SPLIT_SEED, fold_salt]))
    fit_idx_l: List[int] = []
    sel_idx_l: List[int] = []
    by_domain: Dict[str, Dict[str, int]] = {}

    for d in sorted(set(doms)):
        d_idx = np.where(doms == d)[0]
        perm = rng.permutation(d_idx)
        n_sel = max(1, int(round(INNER_SELECT_FRAC * len(d_idx)))) if len(d_idx) >= 2 else 0
        sel_sub = sorted(perm[:n_sel].tolist())
        fit_sub = sorted(perm[n_sel:].tolist())
        sel_idx_l.extend(sel_sub)
        fit_idx_l.extend(fit_sub)
        by_domain[str(d)] = {"total": int(len(d_idx)), "fit": len(fit_sub), "select": len(sel_sub)}

    fit_idx = np.array(sorted(fit_idx_l), dtype=np.int64)
    sel_idx = np.array(sorted(sel_idx_l), dtype=np.int64)
    assert len(set(fit_idx.tolist()) & set(sel_idx.tolist())) == 0
    assert len(fit_idx) + len(sel_idx) == len(ids)

    cand80 = _evaluate_quantile_candidate(PRIMARY_QUANTILE_PCT, q_rec, qm[fit_idx], am[fit_idx], qm[sel_idx])
    cand70 = _evaluate_quantile_candidate(FALLBACK_QUANTILE_PCT, q_rec, qm[fit_idx], am[fit_idx], qm[sel_idx])
    chosen = cand80 if cand80["feasible"] else cand70
    if not chosen["feasible"]:
        raise RuntimeError(f"Neither 80% nor 70% quantile met feasibility thresholds for {fold}: {cand80}, {cand70}")

    return {
        "fold": fold,
        "outer_train_cells": int(len(ids)),
        "fit_cells": int(len(fit_idx)),
        "select_cells": int(len(sel_idx)),
        "fit_indices": fit_idx.tolist(),
        "select_indices": sel_idx.tolist(),
        "fit_ids_sha256": p1a_c.sha256_strings(ids[fit_idx].tolist()),
        "select_ids_sha256": p1a_c.sha256_strings(ids[sel_idx].tolist()),
        "by_domain": by_domain,
        "selected_quantile_pct": chosen["quantile_pct"],
        "fallback_triggered": not cand80["feasible"],
        "c_cut_abs_cycle": int(chosen["c_cut_abs_cycle"]),
        "max_rel_dist_K100": int(chosen["max_rel_dist_K100"]),
        "max_rel_dist_all_K": int(chosen["max_rel_dist_all_K_at_K40"]),
        "max_t_head_K100": float(chosen["max_t_head_K100"]),
        "max_t_head_all_K": float(chosen["max_t_head_all_K"]),
        "strict_outside_min_abs_cycle_at_K100": int(chosen["strict_rel_outside_min_abs_cycle_at_K100"]),
        "candidate_80pct": cand80,
        "candidate_70pct": cand70,
    }


def build_truncated_subpack(
    role_pack: Mapping[str, Any],
    indices: Sequence[int] | np.ndarray,
    c_cut_abs_cycle: int,
) -> Dict[str, np.ndarray]:
    """Slice batteries and strictly zero/mask all label & mask entries beyond ``c_cut_abs_cycle``."""
    idx = np.asarray(indices, dtype=np.int64)
    c_cut = int(c_cut_abs_cycle)
    q_rec = np.asarray(role_pack["query_records"], dtype=np.int64)
    cutoffs = np.asarray(t_r3.CUTOFFS, dtype=np.int64)

    # Copy & slice relevant fields; scrub all invalid/post-cutoff target values to exact 0.0 (no NaNs!)
    t_raw = np.asarray(role_pack["target_encoded"][idx], dtype=np.float32).copy()
    loss_m = np.asarray(role_pack["loss_mask"][idx], dtype=bool).copy()
    score_m = np.asarray(role_pack["score_mask"][idx], dtype=bool).copy()
    orig_m = np.asarray(role_pack["original_target_mask"][idx], dtype=bool).copy()
    leg_m = np.asarray(role_pack["legacy_score_mask"][idx], dtype=bool).copy()
    cap_st = np.asarray(role_pack["capacity_state"][idx], dtype=np.uint8).copy()

    # Enforce strict truncation at c_cut (1-based cycle c corresponds to 0-based index c-1; slice c_cut: is cycles >= c_cut+1)
    loss_m[:, c_cut:] = False
    score_m[:, c_cut:] = False
    orig_m[:, c_cut:] = False
    leg_m[:, c_cut:] = False
    cap_st[:, c_cut:] = 0

    valid_dense = (loss_m | score_m | (cap_st == 1)) & np.isfinite(t_raw)
    t_clean = np.where(valid_dense, t_raw, np.float32(0.0))
    t_clean[:, c_cut:] = np.float32(0.0)

    q_keep = q_rec <= c_cut
    qm_orig = np.asarray(role_pack["query_loss_mask"][idx], dtype=bool)
    qm_trunc = qm_orig & q_keep[None, :] & np.isfinite(np.asarray(role_pack["query_targets"][idx], dtype=np.float32))
    qt_raw = np.asarray(role_pack["query_targets"][idx], dtype=np.float32)
    qt_clean = np.where(qm_trunc, qt_raw, np.float32(0.0))

    a_keep = cutoffs <= c_cut
    am_orig = np.asarray(role_pack["anchor_mask"][idx], dtype=bool)
    at_raw = np.asarray(role_pack["anchor_targets"][idx], dtype=np.float32)
    am_trunc = am_orig & a_keep[None, :] & np.isfinite(at_raw)
    at_clean = np.where(am_trunc, at_raw, np.float32(0.0))

    a100_st = np.asarray(role_pack["anchor_capacity_state"][idx], dtype=np.uint8).copy()
    a100_lbl_raw = np.asarray(role_pack["anchor_label_encoded"][idx], dtype=np.float32)
    if 100 > c_cut:
        a100_st[:] = 0
    a100_valid = (a100_st == 1) & np.isfinite(a100_lbl_raw)
    a100_lbl = np.where(a100_valid, a100_lbl_raw, np.float32(0.0))

    return {
        "ids": np.asarray(role_pack["ids"][idx]),
        "domains": np.asarray(role_pack["domains"][idx]),
        "query_records": q_rec.copy(),
        "scaler_sha256": np.asarray(role_pack["scaler_sha256"]),
        "target_encoded": t_clean,
        "original_target_mask": orig_m,
        "loss_mask": loss_m,
        "score_mask": score_m,
        "legacy_score_mask": leg_m,
        "capacity_state": cap_st,
        "anchor_label_encoded": a100_lbl,
        "anchor_capacity_state": a100_st,
        "query_targets": qt_clean,
        "query_loss_mask": qm_trunc,
        "anchor_targets": at_clean,
        "anchor_mask": am_trunc,
    }


def compute_b3_effective_batch_denominators(
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
) -> Dict[str, int]:
    """Compute full-effective-batch denominators including paired delta_den100 and delta_denK BEFORE microbatch loop."""
    base = t_r3.compute_effective_batch_denominators(role_pack, masked_cache, batch_indices, aux_cutoff)
    idx = np.asarray(batch_indices, dtype=np.int64)
    aux_col = t_r3.CUTOFFS.index(aux_cutoff)
    qm = np.asarray(role_pack["query_loss_mask"][idx], dtype=bool)
    am100 = np.asarray(role_pack["anchor_mask"][idx, 3], dtype=bool)
    am_k = np.asarray(role_pack["anchor_mask"][idx, aux_col], dtype=bool)
    d_den100 = int((qm & am100[:, None]).sum())
    d_den_k = int((qm & am_k[:, None]).sum())
    return {
        **base,
        "delta_den100": d_den100,
        "delta_denK": d_den_k,
    }


def extract_b3_microbatch_targets(
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    mb_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Transfer trainer-side targets and build NaN-safe paired delta targets on CPU/GPU (never passed to forward)."""
    idx = np.asarray(mb_indices, dtype=np.int64)
    aux_col = t_r3.CUTOFFS.index(aux_cutoff)

    q_mask = torch.from_numpy(np.ascontiguousarray(role_pack["query_loss_mask"][idx])).to(device=device, dtype=torch.bool)
    a100_mask = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_mask"][idx, 3])).to(device=device, dtype=torch.bool)
    a_k_mask = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_mask"][idx, aux_col])).to(device=device, dtype=torch.bool)
    v_mask = torch.from_numpy(np.ascontiguousarray(masked_cache["voltage_loss_mask"][idx])).to(device=device, dtype=torch.bool)

    q_raw = torch.from_numpy(np.ascontiguousarray(role_pack["query_targets"][idx])).to(device=device, dtype=torch.float32)
    a100_raw = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_targets"][idx, 3])).to(device=device, dtype=torch.float32)
    a_k_raw = torch.from_numpy(np.ascontiguousarray(role_pack["anchor_targets"][idx, aux_col])).to(device=device, dtype=torch.float32)
    v_raw = torch.from_numpy(np.ascontiguousarray(masked_cache["V_target"][idx])).to(device=device, dtype=torch.float32)

    # Clean invalid slots BEFORE subtraction so NaNs/Infs in masked entries can NEVER contaminate delta_target!
    q_target = torch.where(q_mask, q_raw, torch.zeros_like(q_raw))
    a100_target = torch.where(a100_mask, a100_raw, torch.zeros_like(a100_raw))
    a_k_target = torch.where(a_k_mask, a_k_raw, torch.zeros_like(a_k_raw))
    v_target = torch.where(v_mask, v_raw, torch.zeros_like(v_raw))

    delta_mask100 = q_mask & a100_mask.unsqueeze(-1)
    delta_mask_k = q_mask & a_k_mask.unsqueeze(-1)
    delta_target100 = torch.where(delta_mask100, q_target - a100_target.unsqueeze(-1), torch.zeros_like(q_target))
    delta_target_k = torch.where(delta_mask_k, q_target - a_k_target.unsqueeze(-1), torch.zeros_like(q_target))

    return {
        "q_target": q_target,
        "q_mask": q_mask,
        "a100_target": a100_target,
        "a100_mask": a100_mask,
        "aK_target": a_k_target,
        "aK_mask": a_k_mask,
        "delta_target100": delta_target100,
        "delta_mask100": delta_mask100,
        "delta_targetK": delta_target_k,
        "delta_maskK": delta_mask_k,
        "v_target": v_target,
        "v_mask": v_mask,
    }


def compute_b3_microbatch_losses(
    main_out: Mapping[str, torch.Tensor],
    aux_out: Mapping[str, torch.Tensor],
    v_prior: torch.Tensor,
    targets_mb: Mapping[str, torch.Tensor],
    denoms: Mapping[str, int],
    *,
    lambda_delta: float,
) -> Dict[str, torch.Tensor]:
    """Compute P1-B3 microbatch losses using ``out['delta']`` and full-effective-batch denominators.

    When ``lambda_delta == 0.0`` (B3-C0), ``L_total`` reuses the exact Route-10 expression
    without adding unused graph branches so C0 degenerates bit-identically to Route-10.
    """
    base = r_mod.compute_p1b_microbatch_losses(main_out, aux_out, v_prior, targets_mb, denoms)
    lam = float(lambda_delta)

    if lam == 0.0:
        with torch.no_grad():
            l_d100 = t_r3._masked_sq_sum_diff(
                main_out["delta"].detach(),
                targets_mb["delta_target100"],
                targets_mb["delta_mask100"],
                denoms["delta_den100"],
            )
            l_dk = t_r3._masked_sq_sum_diff(
                aux_out["delta"].detach(),
                targets_mb["delta_targetK"],
                targets_mb["delta_maskK"],
                denoms["delta_denK"],
            )
        l_total = base["L_total"]
    else:
        l_d100 = t_r3._masked_sq_sum_diff(
            main_out["delta"],
            targets_mb["delta_target100"],
            targets_mb["delta_mask100"],
            denoms["delta_den100"],
        )
        l_dk = t_r3._masked_sq_sum_diff(
            aux_out["delta"],
            targets_mb["delta_targetK"],
            targets_mb["delta_maskK"],
            denoms["delta_denK"],
        )
        l_total = (
            base["L_Q100"]
            + base["L_A100"]
            + lam * l_d100
            + t_r3.AUX_WEIGHT * (base["L_QK"] + base["L_AK"] + lam * l_dk)
        )

    for name, val in (("L_delta100", l_d100), ("L_deltaK", l_dk), ("L_total", l_total)):
        if not torch.isfinite(val):
            raise FloatingPointError(f"Nonfinite B3 loss term {name}: {val.item()}")

    return {
        **base,
        "L_delta100": l_d100,
        "L_deltaK": l_dk,
        "L_total": l_total,
    }


def train_step_b3(
    model: r_mod.P1BAsymmetricModel,
    optimizer: torch.optim.AdamW,
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    batch_indices: Sequence[int] | np.ndarray,
    aux_cutoff: int,
    device: torch.device,
    *,
    lambda_delta: float,
) -> Dict[str, Any]:
    """Single full effective-batch=32 (microbatch=8) training step for B3-C0 / B3-C1."""
    t_r3.configure_fp32_precision(device)
    idx = np.asarray(batch_indices, dtype=np.int64)
    denoms = compute_b3_effective_batch_denominators(role_pack, masked_cache, idx, aux_cutoff)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    model.reset_call_counters()

    loss_keys = ("L_Q100", "L_A100", "L_delta100", "L_QK", "L_AK", "L_deltaK", "L_SOH", "L_V_unweighted", "L_aux_V", "L_total")
    totals = {k: 0.0 for k in loss_keys}
    micro_slices = [idx[s : s + t_r3.MICROBATCH] for s in range(0, len(idx), t_r3.MICROBATCH)]

    for mb_idx in micro_slices:
        fwd_in = m_r3.extract_arm_forward_inputs(masked_cache, "M10", mb_idx, cutoff=100, device=device)
        targets_mb = extract_b3_microbatch_targets(role_pack, masked_cache, mb_idx, aux_cutoff, device)
        enc = model.encode_views(fwd_in)
        main_out = model.forecast_from_views(enc, cutoff=100)
        aux_out = model.forecast_from_views(enc, cutoff=aux_cutoff)
        losses = compute_b3_microbatch_losses(
            main_out, aux_out, enc["V_prior"], targets_mb, denoms, lambda_delta=lambda_delta
        )
        losses["L_total"].backward()
        for k in loss_keys:
            totals[k] += float(losses[k].detach().item())

    grad_norm_pre_clip = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item()
    )
    optimizer.step()
    return {
        "losses": totals,
        "denoms": denoms,
        "grad_norm_pre_clip": grad_norm_pre_clip,
        "grad_clipped": bool(grad_norm_pre_clip > t_r3.GRAD_CLIP),
        "call_counters": model.get_call_counters(),
    }
