"""Unified strictly-causal V10 data reconstruction & model-input builders for B0 and S1.

Fixes true cycle_number vs 0-based array index misalignment, isolates non-causal
PCHIP smoothing, enforces prefix-only causality (1 <= cycle_number <= S), and
locks identical [R, d] (no E) inputs for S1-FUSE and S1-IntraDelta.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

PREFIX_LEN = 100
REF_WINDOW = 20
SOC_GRID = np.linspace(0.0, 1.0, 101, dtype=np.float64)

E_FEATURE_NAMES = (
    "c_rate_chg_mean",
    "c_rate_dis_mean",
    "c_rate_dir_balanced",
    "c_rate_asymmetry",
    "throughput_ah",
    "throughput_qnom",
    "cc_cv_ratio_chg",
    "protocol_switch_flag",
)

OFFICIAL_EXCLUDED_CELLS = {
    "ISU-ILCC_G26C1.pkl", "ISU-ILCC_G26C2.pkl", "ISU-ILCC_G26C3.pkl", "ISU-ILCC_G26C4.pkl",
    "ISU-ILCC_G11C1.pkl", "ISU-ILCC_G11C2.pkl", "ISU-ILCC_G11C3.pkl", "ISU-ILCC_G11C4.pkl",
    "ISU-ILCC_G42C4.pkl", "ISU-ILCC_G9C4.pkl", "ISU-ILCC_G25C4.pkl", "ISU-ILCC_G40C3.pkl",
}

S1_ARMS = ("S1-Base", "S1-FUSE", "S1-IntraDelta", "S1-BiDelta")


def normalize_dataset_name(file_name: str) -> str:
    prefix = file_name.split("_")[0]
    if prefix.startswith("ISU-ILCC") or prefix.startswith("ISU"):
        return "ISU_ILCC"
    if prefix.startswith("Tongji"):
        return "Tongji"
    if prefix.startswith("Stanford"):
        return "Stanford_2"
    if prefix.startswith("UL-PUR"):
        return "UL_PUR"
    return prefix


def compute_denominator(file_name: str, battery_data: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    """Return (q_nom_raw, q_nom_used, soc_start, soc_end, dod, q_label)."""
    q_nom_raw = float(battery_data["nominal_capacity_in_Ah"])
    q_nom_used = 1.85 if "RWTH" in file_name else q_nom_raw
    soc_start = float(battery_data["SOC_interval"][0])
    soc_end = float(battery_data["SOC_interval"][1])
    dod = soc_end - soc_start
    if q_nom_used <= 0 or dod <= 0:
        raise ValueError(f"Invalid denominator for {file_name}: q_nom={q_nom_used}, dod={dod}")
    q_label = q_nom_used * dod
    return q_nom_raw, q_nom_used, soc_start, soc_end, dod, q_label


def align_prefix_by_cycle_number(
    file_name: str,
    battery_data: Dict[str, Any],
    cutoff_s: int = PREFIX_LEN,
) -> Dict[str, Any]:
    """Strictly causal cycle_number-aligned prefix [1..cutoff_s].

    NEVER accesses or slices cycles with cycle_number > cutoff_s.
    Places cycle c (1 <= c <= cutoff_s) into fixed slot (c - 1).
    Unobserved early/gapped cycle numbers remain None with cycle_valid_mask=False.
    """
    q_nom_raw, q_nom_used, soc_start, soc_end, dod, q_label = compute_denominator(file_name, battery_data)

    slot_cycles: List[Optional[Dict[str, Any]]] = [None] * cutoff_s
    cycle_valid_mask = np.zeros(cutoff_s, dtype=bool)
    observed_cns: List[int] = []

    for cyc in battery_data["cycle_data"]:
        cn = int(cyc["cycle_number"])
        if 1 <= cn <= cutoff_s:
            observed_cns.append(cn)
            slot = cn - 1
            if slot_cycles[slot] is None:
                slot_cycles[slot] = cyc
                cycle_valid_mask[slot] = True

    # PhysicsAnchor strictly from slots <= cutoff_s
    anchor_slot: Optional[int] = None
    anchor_mode = "missing"
    qd_slot_100 = np.full(cutoff_s, np.nan, dtype=np.float64)

    for slot in range(cutoff_s):
        cyc = slot_cycles[slot]
        if cyc is None:
            continue
        qd = np.asarray(cyc["discharge_capacity_in_Ah"], dtype=np.float64)
        qd_fin = qd[np.isfinite(qd) & (qd >= 0)]
        if qd_fin.size > 0 and float(qd_fin.max()) > 0.0:
            qd_slot_100[slot] = float(qd_fin.max())

    if cutoff_s >= 100 and np.isfinite(qd_slot_100[99]) and qd_slot_100[99] > 0.0:
        anchor_slot = 99
        anchor_mode = "exact_c100"
    else:
        for slot in range(cutoff_s - 1, -1, -1):
            if np.isfinite(qd_slot_100[slot]) and qd_slot_100[slot] > 0.0:
                anchor_slot = slot
                anchor_mode = "fallback"
                break

    if anchor_slot is not None:
        anchor_cn = anchor_slot + 1
        q_dis_anchor = float(qd_slot_100[anchor_slot])
        a_100 = q_dis_anchor / q_label
        fallback_age = 100 - anchor_cn
    else:
        anchor_cn = None
        q_dis_anchor = np.nan
        a_100 = np.nan
        fallback_age = np.nan

    return {
        "q_nom_raw": q_nom_raw,
        "q_nom_used": q_nom_used,
        "soc_start": soc_start,
        "soc_end": soc_end,
        "dod": dod,
        "q_label": q_label,
        "cutoff_s": cutoff_s,
        "slot_cycles": slot_cycles,
        "cycle_valid_mask": cycle_valid_mask,
        "qd_per_slot": qd_slot_100,
        "n_observed_in_prefix": int(cycle_valid_mask.sum()),
        "n_missing_in_prefix": int(cutoff_s - cycle_valid_mask.sum()),
        "first_observed_cn_in_prefix": min(observed_cns) if observed_cns else None,
        "max_observed_cn_in_prefix": max(observed_cns) if observed_cns else None,
        "anchor_mode": anchor_mode,
        "anchor_cycle_number": anchor_cn,
        "fallback_cycle_age": fallback_age,
        "q_dis_anchor_ah": q_dis_anchor,
        "a_100": a_100,
    }


def _causal_spike_hold(sohs: Sequence[float], max_drop: float = 0.03) -> Tuple[List[float], List[int]]:
    if len(sohs) <= 1:
        return list(sohs), []
    fixed = list(sohs)
    spiked: List[int] = []
    for i in range(1, len(sohs)):
        # Compare adjacent raw observations (matching generate_soh.py:26) so a real regime shift does not avalanche.
        if sohs[i - 1] - sohs[i] > max_drop:
            fixed[i] = fixed[i - 1]
            spiked.append(i)
    return fixed, spiked


def build_v10_reconstructed_soh_labels(file_name: str, battery_data: Dict[str, Any]) -> Dict[str, Any]:
    """Unified V10_reconstructed_soh target builder (NEVER claims V11 parity).

    Fixes generate_soh.py:124 cycle_number slicing bug by truncating at array
    position k+1 where fixed_soh[k] <= 0.8, and avoids fabricated extrapolation
    for cells ending in (0.80, 0.825].
    """
    if file_name in OFFICIAL_EXCLUDED_CELLS:
        return {
            "label_version": "V10_reconstructed_soh",
            "eligible": False,
            "exclusion_reason": "in_official_excluded_cells",
            "label_regime": "excluded_list",
            "eol_cycle_number": None,
            "n_future_valid_post100": 0,
            "y_100": None,
            "y_100_source": "excluded_list",
            "cycle_numbers": np.array([], dtype=np.int64),
            "soh": np.array([], dtype=np.float64),
        }

    _, _, _, _, _, q_label = compute_denominator(file_name, battery_data)
    ordered = sorted(battery_data["cycle_data"], key=lambda c: int(c["cycle_number"]))
    cns: List[int] = []
    raw_sohs: List[float] = []
    for cyc in ordered:
        cn = int(cyc["cycle_number"])
        if cn < 1:
            continue
        qd = np.asarray(cyc["discharge_capacity_in_Ah"], dtype=np.float64)
        qd_fin = qd[np.isfinite(qd) & (qd >= 0)]
        qd_max = float(qd_fin.max()) if qd_fin.size > 0 else 0.0
        cns.append(cn)
        raw_sohs.append(qd_max / q_label)

    if not raw_sohs:
        return {
            "label_version": "V10_reconstructed_soh",
            "eligible": False,
            "exclusion_reason": "empty_cycles",
            "label_regime": "excluded_empty",
            "eol_cycle_number": None,
            "n_future_valid_post100": 0,
            "y_100": None,
            "y_100_source": "excluded_empty",
            "cycle_numbers": np.array([], dtype=np.int64),
            "soh": np.array([], dtype=np.float64),
        }

    fixed_sohs, spike_indices = _causal_spike_hold(raw_sohs, max_drop=0.03)
    final_soh = fixed_sohs[-1]
    if final_soh > 0.825:
        return {
            "label_version": "V10_reconstructed_soh",
            "eligible": False,
            "exclusion_reason": f"final_soh_{final_soh:.4f}_gt_0.825",
            "label_regime": "excluded_healthy_gt0825",
            "eol_cycle_number": None,
            "n_future_valid_post100": 0,
            "y_100": None,
            "y_100_source": "excluded_healthy_gt0825",
            "cycle_numbers": np.array(cns, dtype=np.int64),
            "soh": np.array(fixed_sohs, dtype=np.float64),
        }

    if final_soh <= 0.8:
        eol_idx = next(i for i, s in enumerate(fixed_sohs) if s <= 0.8)
        cns = cns[: eol_idx + 1]
        fixed_sohs = fixed_sohs[: eol_idx + 1]
        label_regime = "measured_truncated_eol"
    else:
        # Ends in (0.80, 0.825]: retain observed cycles without linear extrapolation
        label_regime = "measured_partial_no_extrap"

    eol_cycle_number = int(cns[-1])
    n_future = int(sum(1 for cn in cns if cn > 100))
    if eol_cycle_number <= 100 or n_future <= 0:
        return {
            "label_version": "V10_reconstructed_soh",
            "eligible": False,
            "exclusion_reason": f"eol_cycle_{eol_cycle_number}_le_100",
            "label_regime": "excluded_eol_le100",
            "eol_cycle_number": eol_cycle_number,
            "n_future_valid_post100": n_future,
            "y_100": None,
            "y_100_source": "excluded_eol_le100",
            "cycle_numbers": np.array(cns, dtype=np.int64),
            "soh": np.array(fixed_sohs, dtype=np.float64),
        }

    # Lookup y_100 at exact cycle_number == 100 (or fallback if gapped)
    cn_to_idx = {cn: idx for idx, cn in enumerate(cns)}
    if 100 in cn_to_idx:
        idx100 = cn_to_idx[100]
        y100 = float(fixed_sohs[idx100])
        y_src = "spike_corrected" if idx100 in spike_indices else "measured"
    else:
        prior = [i for i, cn in enumerate(cns) if cn < 100]
        if prior:
            idxp = prior[-1]
            y100 = float(fixed_sohs[idxp])
            y_src = "spike_corrected_fallback" if idxp in spike_indices else "measured_fallback"
        else:
            y100 = None
            y_src = "missing_c100"

    return {
        "label_version": "V10_reconstructed_soh",
        "eligible": True,
        "exclusion_reason": "",
        "label_regime": label_regime,
        "eol_cycle_number": eol_cycle_number,
        "n_future_valid_post100": n_future,
        "y_100": y100,
        "y_100_source": y_src,
        "cycle_numbers": np.array(cns, dtype=np.int64),
        "soh": np.array(fixed_sohs, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# B0 (BatteryMFormer) Strictly Causal Input Builder (Zero PCHIP, Zero Future)
# ---------------------------------------------------------------------------

def _sanitize_f32(values: Sequence[float], fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if np.isnan(arr).any() or np.isinf(arr).any():
        return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)
    return arr


def _bmf_soc_resample(v: np.ndarray, cur: np.ndarray, cap: np.ndarray, soc: np.ndarray, target_len: int, is_charge: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(soc) == 0 or len(v) == 0:
        z = np.zeros(target_len, dtype=np.float32)
        return z, z, z, z
    v, cur, cap, soc = (_sanitize_f32(a) for a in (v, cur, cap, soc))
    soc_mono = np.maximum.accumulate(soc) if is_charge else np.minimum.accumulate(soc)
    ds = np.diff(soc_mono)
    valid = np.concatenate([[True], ds > 1e-8]) if is_charge else np.concatenate([[True], ds < -1e-8])
    if int(valid.sum()) < 2:
        old_idx = np.linspace(0, len(v) - 1, len(v))
        new_idx = np.linspace(0, len(v) - 1, target_len)
        return tuple(_sanitize_f32(np.interp(new_idx, old_idx, a)) for a in (v, cur, cap, soc))  # type: ignore[return-value]
    s_v, v_v, i_v, c_v = soc_mono[valid], v[valid], cur[valid], cap[valid]
    smin, smax = float(s_v.min()), float(s_v.max())
    if is_charge:
        t_soc = np.linspace(smin, smax, target_len, dtype=np.float32)
        return (
            _sanitize_f32(np.interp(t_soc, s_v, v_v)),
            _sanitize_f32(np.interp(t_soc, s_v, i_v)),
            _sanitize_f32(np.interp(t_soc, s_v, c_v)),
            _sanitize_f32(t_soc),
        )
    else:
        t_soc = np.linspace(smax, smin, target_len, dtype=np.float32)
        x = s_v[::-1]
        return (
            _sanitize_f32(np.interp(t_soc[::-1], x, v_v[::-1])[::-1]),
            _sanitize_f32(np.interp(t_soc[::-1], x, i_v[::-1])[::-1]),
            _sanitize_f32(np.interp(t_soc[::-1], x, c_v[::-1])[::-1]),
            _sanitize_f32(t_soc),
        )


def build_b0_causal_model_inputs(
    file_name: str,
    battery_data: Dict[str, Any],
    aging_condition_embedding: Optional[np.ndarray] = None,
    cutoff_s: int = PREFIX_LEN,
    max_slots: int = PREFIX_LEN,
    curve_len: int = 300,
    eol_threshold: float = 0.8,
) -> Dict[str, torch.Tensor]:
    """Reconstruct B0 BatteryMFormer inputs 100% causally from cycle_number <= cutoff_s.

    Historical soh_input is computed strictly from causal raw discharge capacity
    divided by Q_label (zero PCHIP, zero processed_SOH lookup), padded into
    fixed [0..max_slots-1] slots matching true cycle_number - 1.
    """
    aligned = align_prefix_by_cycle_number(file_name, battery_data, cutoff_s=cutoff_s)
    q_nom = aligned["q_nom_used"]
    q_label = aligned["q_label"]
    start_soc, end_soc = aligned["soc_start"], aligned["soc_end"]
    soc_range = float(end_soc - start_soc)
    half_len = curve_len // 2

    curves = np.zeros((max_slots, 3, curve_len), dtype=np.float32)
    soc_curves = np.zeros((max_slots, curve_len), dtype=np.float32)
    curve_attn_mask = np.zeros(max_slots, dtype=np.float32)
    soh_input = np.zeros((max_slots, 1), dtype=np.float32)
    ce_arr = np.zeros((max_slots, 1), dtype=np.float32)
    ee_arr = np.zeros((max_slots, 1), dtype=np.float32)

    raw_soh_vals: List[float] = []
    valid_slots: List[int] = []

    for slot in range(cutoff_s):
        cyc = aligned["slot_cycles"][slot]
        if cyc is None:
            continue
        df = pd.DataFrame({
            k: cyc[k]
            for k in ("current_in_A", "voltage_in_V", "charge_capacity_in_Ah", "discharge_capacity_in_Ah", "time_in_s")
        })
        df.loc[df["charge_capacity_in_Ah"] < 0] = np.nan
        df.loc[df["discharge_capacity_in_Ah"] < 0] = np.nan
        df.bfill(inplace=True)
        df.ffill(inplace=True)

        t_h = _sanitize_f32(df["time_in_s"].to_numpy()) / 3600.0
        v = _sanitize_f32(df["voltage_in_V"].to_numpy())
        cur = _sanitize_f32(df["current_in_A"].to_numpy())
        qc = _sanitize_f32(df["charge_capacity_in_Ah"].to_numpy())
        qd = _sanitize_f32(df["discharge_capacity_in_Ah"].to_numpy())

        c_rate = cur / float(q_nom)
        cut_chg = np.nonzero(c_rate >= 0.01)[0]
        cut_dis = np.nonzero(c_rate <= -0.01)[0]
        if cut_chg.size == 0 or cut_dis.size == 0:
            continue

        if "MATR_b1c18" in file_name:
            chg_end = int(cut_dis[0]) - 1
        else:
            chg_end = int(cut_chg[-1])
        dis_end = int(cut_dis[-1])

        if "RWTH" in file_name:
            v_d, c_d, i_d, th_d = v[:dis_end], qd[:dis_end], cur[:dis_end], t_h[:dis_end]
            v_c, c_c, i_c, th_c = v[dis_end:], qc[dis_end:], cur[dis_end:], t_h[dis_end:]
            m_c = np.abs(i_c / float(q_nom)) > 0.01
            v_c, c_c, i_c, th_c = v_c[m_c], c_c[m_c], i_c[m_c], th_c[m_c]
        else:
            v_d, c_d, i_d, th_d = v[chg_end:], qd[chg_end:], cur[chg_end:], t_h[chg_end:]
            m_d = np.abs(i_d / float(q_nom)) > 0.01
            v_d, c_d, i_d, th_d = v_d[m_d], c_d[m_d], i_d[m_d], th_d[m_d]
            v_c, c_c, i_c, th_c = v[:chg_end], qc[:chg_end], cur[:chg_end], t_h[:chg_end]

        e_dis = float(np.trapz(v_d * np.abs(i_d), th_d)) if th_d.size > 1 else 0.0
        e_chg = float(np.trapz(v_c * np.abs(i_c), th_c)) if th_c.size > 1 else 1e-6
        ee = e_dis / max(e_chg, 1e-6)
        ce = float(np.max(c_d) / max(float(np.max(c_c)), 1e-6)) if (len(c_d) > 0 and len(c_c) > 0) else 0.0

        soc_c = (start_soc + ((c_c - c_c[0]) / max(float(c_c.max() - c_c.min()), 1e-6)) * soc_range) if len(c_c) > 0 else np.array([], dtype=np.float32)
        soc_d = (end_soc - ((c_d - c_d[0]) / max(float(c_d.max() - c_d.min()), 1e-6)) * soc_range) if len(c_d) > 0 else np.array([], dtype=np.float32)

        cv, ci, cc, cs = _bmf_soc_resample(v_c, i_c, c_c, soc_c, half_len, is_charge=True)
        dv, di, dc, ds = _bmf_soc_resample(v_d, i_d, c_d, soc_d, half_len, is_charge=False)

        v_curve = _sanitize_f32(np.concatenate([cv, dv]))
        i_curve = _sanitize_f32(np.concatenate([ci, di])) / float(q_nom)
        q_curve = _sanitize_f32(np.concatenate([cc, dc]))
        s_curve = _sanitize_f32(np.concatenate([cs, ds]))

        curves[slot, 0] = v_curve
        curves[slot, 1] = i_curve
        curves[slot, 2] = q_curve
        soc_curves[slot] = s_curve
        curve_attn_mask[slot] = 1.0
        ce_arr[slot, 0] = np.float32(ce)
        ee_arr[slot, 0] = np.float32(ee)

        qd_val = aligned["qd_per_slot"][slot]
        if np.isfinite(qd_val) and qd_val > 0.0:
            raw_soh_vals.append(float(qd_val / q_label))
            valid_slots.append(slot)

    # Strictly causal Step-1 spike-drop hold on visible prefix slots only
    fixed_prefix_sohs, _ = _causal_spike_hold(raw_soh_vals, max_drop=0.03)
    for slot, soh_val in zip(valid_slots, fixed_prefix_sohs):
        soh_input[slot, 0] = np.float32((soh_val - eol_threshold) / (1.0 - eol_threshold))

    if aging_condition_embedding is None:
        age_emb = np.zeros((1, 1, 1024), dtype=np.float32)
    else:
        arr = np.asarray(aging_condition_embedding, dtype=np.float32).reshape(1, 1, -1)
        age_emb = arr

    return {
        "cycle_curve_data": torch.from_numpy(curves).unsqueeze(0),
        "curve_attn_mask": torch.from_numpy(curve_attn_mask).unsqueeze(0),
        "soc_input": torch.from_numpy(soc_curves).unsqueeze(0),
        "soh_input": torch.from_numpy(soh_input).unsqueeze(0),
        "cycle_level_features": torch.from_numpy(np.concatenate([ce_arr, ee_arr], axis=-1)).unsqueeze(0),
        "aging_condition_embedding": torch.from_numpy(age_emb),
    }


# ---------------------------------------------------------------------------
# S1 Series Strictly Causal Input Builder & Arm Lock
# ---------------------------------------------------------------------------

def _branch_resample_common_soc(
    v_seg: np.ndarray, i_seg: np.ndarray, q_seg: np.ndarray, q_label: float
) -> Tuple[bool, np.ndarray, np.ndarray]:
    if len(v_seg) < 5 or q_label <= 0:
        nan_arr = np.full_like(SOC_GRID, np.nan)
        return False, nan_arr, nan_arr
    fin = np.isfinite(v_seg) & np.isfinite(i_seg) & np.isfinite(q_seg)
    if int(fin.sum()) < 5:
        nan_arr = np.full_like(SOC_GRID, np.nan)
        return False, nan_arr, nan_arr
    v, i, q = v_seg[fin], i_seg[fin], q_seg[fin]
    u = np.maximum.accumulate(np.maximum(q - q[0], 0.0)) / float(q_label)
    keep = np.concatenate([[True], np.diff(u) > 1e-8])
    if int(keep.sum()) < 5:
        nan_arr = np.full_like(SOC_GRID, np.nan)
        return False, nan_arr, nan_arr
    uk, vk, ik = u[keep], v[keep], i[keep]
    umin, umax = float(uk[0]), float(uk[-1])
    if umax - umin < 0.05:
        nan_arr = np.full_like(SOC_GRID, np.nan)
        return False, nan_arr, nan_arr
    in_sup = (SOC_GRID >= umin - 1e-12) & (SOC_GRID <= umax + 1e-12)
    if int(in_sup.sum()) < 3:
        nan_arr = np.full_like(SOC_GRID, np.nan)
        return False, nan_arr, nan_arr
    v_out = np.full_like(SOC_GRID, np.nan)
    i_out = np.full_like(SOC_GRID, np.nan)
    gpts = np.clip(SOC_GRID[in_sup], umin, umax)
    v_out[in_sup] = np.interp(gpts, uk, vk)
    i_out[in_sup] = np.interp(gpts, uk, ik)
    return True, v_out, i_out


def build_s1_causal_model_inputs(
    file_name: str,
    battery_data: Dict[str, Any],
    cutoff_s: int = PREFIX_LEN,
    max_slots: int = PREFIX_LEN,
) -> Dict[str, Any]:
    """Strictly causal cycle_number-aligned inputs for S1-Base / S1-FUSE / S1-IntraDelta / S1-BiDelta."""
    aligned = align_prefix_by_cycle_number(file_name, battery_data, cutoff_s=cutoff_s)
    q_nom = aligned["q_nom_used"]
    q_label = aligned["q_label"]
    c_thresh = 0.01 * q_nom
    n_grid = len(SOC_GRID)

    # [S, 2_branches (0=charge,1=discharge), 2_channels (0=V,1=I_cnorm), 101]
    R_nan = np.full((cutoff_s, 2, 2, n_grid), np.nan, dtype=np.float64)
    E_nan = np.full((cutoff_s, len(E_FEATURE_NAMES)), np.nan, dtype=np.float64)
    E_mask = np.zeros((cutoff_s, len(E_FEATURE_NAMES)), dtype=bool)
    dv_steps: List[float] = []
    di_steps: List[float] = []

    prev_sig: Optional[Tuple[float, float, float, float]] = None

    for slot in range(cutoff_s):
        cyc = aligned["slot_cycles"][slot]
        if cyc is None:
            prev_sig = None
            continue
        v = np.asarray(cyc["voltage_in_V"], dtype=np.float64)
        cur = np.asarray(cyc["current_in_A"], dtype=np.float64)
        qc = np.asarray(cyc["charge_capacity_in_Ah"], dtype=np.float64)
        qd = np.asarray(cyc["discharge_capacity_in_Ah"], dtype=np.float64)

        if len(v) > 2:
            dv = np.abs(np.diff(v))
            dvnz = dv[np.isfinite(dv) & (dv > 1e-9)]
            if dvnz.size > 0:
                dv_steps.append(float(np.min(dvnz)))
        if len(cur) > 2:
            di = np.abs(np.diff(cur))
            dinz = di[np.isfinite(di) & (di > 1e-9)]
            if dinz.size > 0:
                di_steps.append(float(np.min(dinz)) / q_nom)

        chg_idx = np.isfinite(cur) & (cur >= c_thresh) & np.isfinite(v) & np.isfinite(qc) & (qc >= 0)
        dis_idx = np.isfinite(cur) & (cur <= -c_thresh) & np.isfinite(v) & np.isfinite(qd) & (qd >= 0)

        if int(chg_idx.sum()) >= 5:
            ok_c, vc_g, ic_g = _branch_resample_common_soc(v[chg_idx], cur[chg_idx] / q_nom, qc[chg_idx], q_label)
            if ok_c:
                R_nan[slot, 0, 0] = vc_g
                R_nan[slot, 0, 1] = ic_g
        if int(dis_idx.sum()) >= 5:
            ok_d, vd_g, id_g = _branch_resample_common_soc(v[dis_idx], np.abs(cur[dis_idx]) / q_nom, qd[dis_idx], q_label)
            if ok_d:
                R_nan[slot, 1, 0] = vd_g
                R_nan[slot, 1, 1] = id_g

        # Cross-cycle E descriptors
        cr_c = float(np.mean(cur[chg_idx]) / q_nom) if int(chg_idx.sum()) >= 1 else np.nan
        cr_d = float(np.mean(np.abs(cur[dis_idx])) / q_nom) if int(dis_idx.sum()) >= 1 else np.nan
        qc_fin = qc[np.isfinite(qc) & (qc >= 0)]
        qd_fin = qd[np.isfinite(qd) & (qd >= 0)]
        qc_max = float(qc_fin.max()) if qc_fin.size > 0 else np.nan
        qd_max = float(qd_fin.max()) if qd_fin.size > 0 else np.nan

        if np.isfinite(cr_c):
            E_nan[slot, 0] = cr_c; E_mask[slot, 0] = True
        if np.isfinite(cr_d):
            E_nan[slot, 1] = cr_d; E_mask[slot, 1] = True
        if np.isfinite(cr_c) and np.isfinite(cr_d):
            E_nan[slot, 2] = 0.5 * (cr_c + cr_d); E_mask[slot, 2] = True
            E_nan[slot, 3] = cr_c - cr_d; E_mask[slot, 3] = True
        if np.isfinite(qc_max) and np.isfinite(qd_max) and qc_max > 0 and qd_max > 0:
            tp = qc_max + qd_max
            E_nan[slot, 4] = tp; E_mask[slot, 4] = True
            E_nan[slot, 5] = tp / q_nom; E_mask[slot, 5] = True

        if int(chg_idx.sum()) >= 5:
            vc, ic, q_c = v[chg_idx], cur[chg_idx], qc[chg_idx]
            vtop = float(np.max(vc))
            cc_pts = ic >= (0.95 * float(np.percentile(ic, 75)))
            icc_ref = float(np.median(ic[cc_pts])) if int(cc_pts.sum()) > 0 else float(np.median(ic))
            cvm = (vc >= vtop - 0.015) & (ic < 0.90 * icc_ref)
            q_span = max(float(np.max(q_c) - np.min(q_c)), 1e-9)
            if int(cvm.sum()) >= 2:
                dq_pos = np.maximum(np.diff(q_c, prepend=q_c[0]), 0.0)
                cvr = float(np.clip(np.sum(dq_pos[cvm]) / q_span, 0.0, 1.0))
            else:
                cvr = 0.0
            E_nan[slot, 6] = cvr; E_mask[slot, 6] = True

        v_fin = v[np.isfinite(v)]
        if np.isfinite(cr_c) and np.isfinite(cr_d) and v_fin.size > 0:
            sig = (cr_c, cr_d, float(np.max(v_fin)), float(np.min(v_fin)))
            if prev_sig is not None:
                sw = (
                    abs(sig[0] - prev_sig[0]) > 0.10
                    or abs(sig[1] - prev_sig[1]) > 0.10
                    or abs(sig[2] - prev_sig[2]) > 0.05
                    or abs(sig[3] - prev_sig[3]) > 0.05
                )
                E_nan[slot, 7] = 1.0 if sw else 0.0
                E_mask[slot, 7] = True
            prev_sig = sig
        else:
            prev_sig = None

    # Build intra-cycle voltage difference d = [dV_charge, dV_discharge] strictly from ref <= min(20, S)
    ref_end = min(REF_WINDOW, cutoff_s)
    d_nan = np.full((cutoff_s, 2, n_grid), np.nan, dtype=np.float64)
    for b_idx in (0, 1):
        v_branch = R_nan[:, b_idx, 0, :]
        ref_slice = v_branch[:ref_end]
        sup_ref = np.sum(np.isfinite(ref_slice), axis=0) >= 2
        if np.any(sup_ref):
            ref_curve = np.full(n_grid, np.nan, dtype=np.float64)
            ref_curve[sup_ref] = np.nanmedian(ref_slice[:, sup_ref], axis=0)
            d_nan[:, b_idx, :] = np.where(
                np.isfinite(v_branch) & np.isfinite(ref_curve[None, :]),
                v_branch - ref_curve[None, :],
                np.nan,
            )

    R_mask = np.isfinite(R_nan[:, :, 0, :]) & np.isfinite(R_nan[:, :, 1, :])
    d_mask = np.isfinite(d_nan)

    # Pad to max_slots cleanly for uniform model input tensors
    R_pad = np.zeros((max_slots, 2, 2, n_grid), dtype=np.float32)
    R_m_pad = np.zeros((max_slots, 2, n_grid), dtype=bool)
    d_pad = np.zeros((max_slots, 2, n_grid), dtype=np.float32)
    d_m_pad = np.zeros((max_slots, 2, n_grid), dtype=bool)
    E_pad = np.zeros((max_slots, len(E_FEATURE_NAMES)), dtype=np.float32)
    E_m_pad = np.zeros((max_slots, len(E_FEATURE_NAMES)), dtype=bool)
    cyc_m_pad = np.zeros(max_slots, dtype=bool)

    R_pad[:cutoff_s] = np.where(R_mask[:, :, None, :], R_nan, 0.0).astype(np.float32)
    R_m_pad[:cutoff_s] = R_mask
    d_pad[:cutoff_s] = np.where(d_mask, d_nan, 0.0).astype(np.float32)
    d_m_pad[:cutoff_s] = d_mask
    E_pad[:cutoff_s] = np.where(E_mask, E_nan, 0.0).astype(np.float32)
    E_m_pad[:cutoff_s] = E_mask
    cyc_m_pad[:cutoff_s] = aligned["cycle_valid_mask"]

    a100 = aligned["a_100"]
    anchor_valid = bool(np.isfinite(a100))
    anchor_age = int(aligned["fallback_cycle_age"]) if anchor_valid else -1

    return {
        "aligned": aligned,
        "R_nan": R_nan,
        "d_nan": d_nan,
        "E_nan": E_nan,
        "E_mask_raw": E_mask,
        "precision": {
            "voltage_step_v": float(np.median(dv_steps)) if dv_steps else np.nan,
            "current_step_c": float(np.median(di_steps)) if di_steps else np.nan,
        },
        "tensors": {
            "R": torch.from_numpy(R_pad).unsqueeze(0),
            "R_mask": torch.from_numpy(R_m_pad).unsqueeze(0),
            "d": torch.from_numpy(d_pad).unsqueeze(0),
            "d_mask": torch.from_numpy(d_m_pad).unsqueeze(0),
            "E": torch.from_numpy(E_pad).unsqueeze(0),
            "E_mask": torch.from_numpy(E_m_pad).unsqueeze(0),
            "cycle_valid_mask": torch.from_numpy(cyc_m_pad).unsqueeze(0),
            "physics_anchor": torch.tensor([[float(a100) if anchor_valid else 0.0]], dtype=torch.float32),
            "anchor_valid": torch.tensor([[anchor_valid]], dtype=torch.bool),
            "anchor_cycle_age": torch.tensor([[anchor_age]], dtype=torch.int32),
        },
    }


def select_s1_arm_inputs(s1_bundle: Dict[str, Any], arm: str) -> Dict[str, torch.Tensor]:
    """Enforce exact S1 arm input contracts: S1-FUSE == S1-IntraDelta == [R, d] (NO E)."""
    canonical = {"S1-IntraΔ": "S1-IntraDelta", "S1-BiΔ": "S1-BiDelta"}.get(arm, arm)
    if canonical not in S1_ARMS:
        raise ValueError(f"Unknown S1 arm: {arm!r}. Expected one of {S1_ARMS}")
    t = s1_bundle["tensors"]
    base = {
        "R": t["R"],
        "R_mask": t["R_mask"],
        "cycle_valid_mask": t["cycle_valid_mask"],
        "physics_anchor": t["physics_anchor"],
        "anchor_valid": t["anchor_valid"],
        "anchor_cycle_age": t["anchor_cycle_age"],
    }
    if canonical == "S1-Base":
        return base
    if canonical in ("S1-FUSE", "S1-IntraDelta"):
        # Strictly identical inputs [R, d] for mechanism-controlled comparison; ZERO E!
        return {**base, "d": t["d"], "d_mask": t["d_mask"]}
    # Only S1-BiDelta receives cross-cycle E
    return {**base, "d": t["d"], "d_mask": t["d_mask"], "E": t["E"], "E_mask": t["E_mask"]}
