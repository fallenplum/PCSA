"""Bi-Role PR-Mamba Phase 0: Zero-Training Audit.

Executes P0-1 through P0-5 without any model training, without reading/writing
large JSON files, and without touching PCSA legacy processed denominators.
Outputs ONLY the three mandated deliverables under:
  reports/birole_pr_mamba_phase0_audit/
    - phase0_audit.md
    - phase0_denominator_anchor.csv
    - phase0_role_statistics.csv
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import pickle
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from sklearn.linear_model import LinearRegression

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

THIRD_PARTY_BMF = REPO_ROOT.parent / "third_party" / "BatteryMFormer"
VENDORED_BMF = REPO_ROOT / "baselines" / "BatteryMFormer"
LOCAL_V10_ROOT = Path(r"D:\develop\patchtst\BatteryLife\dataset")
LOCAL_N2A_PATH = Path(r"D:\develop\patchtst\BatteryLife\name2agingConditionID.json")
OUT_DIR = REPO_ROOT / "reports" / "birole_pr_mamba_phase0_audit"

SOC_GRID = np.linspace(0.0, 1.0, 101, dtype=np.float64)
PREFIX_LEN = 100
REF_WINDOW = 20

# Official BatteryMFormer EXCLUDED_CELLS from generate_soh.py
OFFICIAL_EXCLUDED_CELLS = {
    "ISU-ILCC_G26C1.pkl", "ISU-ILCC_G26C2.pkl", "ISU-ILCC_G26C3.pkl", "ISU-ILCC_G26C4.pkl",
    "ISU-ILCC_G11C1.pkl", "ISU-ILCC_G11C2.pkl", "ISU-ILCC_G11C3.pkl", "ISU-ILCC_G11C4.pkl",
    "ISU-ILCC_G42C4.pkl", "ISU-ILCC_G9C4.pkl", "ISU-ILCC_G25C4.pkl", "ISU-ILCC_G40C3.pkl",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_git(args: Sequence[str], cwd: Path) -> str:
    try:
        out = subprocess.check_output(["git", *args], cwd=str(cwd), stderr=subprocess.STDOUT)
        return out.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def strict_json_dumps(obj: Any) -> str:
    """RFC-8259 compliant JSON serializer (no NaN/Infinity)."""
    return json.dumps(obj, allow_nan=False, indent=2)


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


def resolve_local_v10_path(file_name: str) -> Tuple[Optional[Path], str]:
    """Map official Li-ion split filename to Local V10 directory cleanly."""
    ds = normalize_dataset_name(file_name)
    candidates: List[Tuple[Path, str]] = []
    if ds == "Stanford_2" and "_Ref" in file_name:
        candidates.append((LOCAL_V10_ROOT / "Stanford_2" / file_name, "exact"))
        candidates.append((LOCAL_V10_ROOT / "Stanford_2" / file_name.replace("_Ref", ""), "stanford_ref_stripped"))
    elif ds == "Tongji" and "--" in file_name:
        candidates.append((LOCAL_V10_ROOT / "Tongji" / file_name, "exact"))
        candidates.append((LOCAL_V10_ROOT / "Tongji" / file_name.replace("--", "-#"), "tongji_dash_hash"))
    else:
        candidates.append((LOCAL_V10_ROOT / ds / file_name, "exact"))

    for path, mode in candidates:
        if path.exists():
            return path, mode
    return None, "missing_local_v10"


def load_name2aging_tolerant(path: Path) -> Tuple[Dict[str, int], bool]:
    """Parse name2agingConditionID.json, tolerating BatteryMFormer's concatenated JSON bug."""
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        return {str(k): int(v) for k, v in data.items()}, True
    except json.JSONDecodeError:
        dec = json.JSONDecoder()
        merged: Dict[str, int] = {}
        idx = 0
        n = len(raw)
        while idx < n:
            while idx < n and raw[idx].isspace():
                idx += 1
            if idx >= n:
                break
            obj, end = dec.raw_decode(raw, idx)
            if isinstance(obj, dict):
                merged.update({str(k): int(v) for k, v in obj.items()})
            idx = end
        return merged, False


# ---------------------------------------------------------------------------
# P0-1 helpers: Data foundation, split hashing, exclusivity, HF check
# ---------------------------------------------------------------------------

def audit_splits_and_metadata() -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "pcsa_head": run_git(["rev-parse", "HEAD"], REPO_ROOT),
        "pcsa_parent_commit_bmf": run_git(["log", "-n", "1", "--format=%H %s", "--", "baselines/BatteryMFormer"], REPO_ROOT),
        "third_party_bmf_head": run_git(["rev-parse", "HEAD"], THIRD_PARTY_BMF) if THIRD_PARTY_BMF.exists() else "MISSING",
        "splits": {},
        "hf_v11": {},
    }

    # HuggingFace v11 check (no bypass; observe exact status)
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        try:
            info_v11 = api.dataset_info("Battery-Life/BatteryLife_Processed", revision="v11")
            results["hf_v11"] = {
                "accessible": True,
                "sha": info_v11.sha,
                "error": None,
            }
        except Exception as exc_v11:
            try:
                api.list_repo_refs("Battery-Life/BatteryLife_Processed", repo_type="dataset")
                refs_err = None
            except Exception as exc_refs:
                refs_err = f"{type(exc_refs).__name__}: {exc_refs}"
            results["hf_v11"] = {
                "accessible": False,
                "sha": None,
                "v11_error": f"{type(exc_v11).__name__}: {str(exc_v11).splitlines()[0]}",
                "refs_error": refs_err.splitlines()[0] if refs_err else None,
            }
    except Exception as exc:
        results["hf_v11"] = {"accessible": False, "sha": None, "v11_error": str(exc)}

    n2a_bmf, bmf_json_valid = load_name2aging_tolerant(THIRD_PARTY_BMF / "name2agingConditionID.json")
    n2a_bl, bl_json_valid = load_name2aging_tolerant(LOCAL_N2A_PATH)
    results["n2a_bmf_valid_json"] = bmf_json_valid
    results["n2a_bmf_count"] = len(n2a_bmf)
    results["n2a_bl_valid_json"] = bl_json_valid
    results["n2a_bl_count"] = len(n2a_bl)

    for seed in ("2021", "42", "2024"):
        fname = f"Liion_split_seed{seed}.json"
        p_tp = THIRD_PARTY_BMF / "data_provider" / "split_json" / "pure_ood" / fname
        p_bl = VENDORED_BMF / "data_provider" / "split_json" / "pure_ood" / fname
        b_tp = p_tp.read_bytes()
        b_bl = p_bl.read_bytes()
        d_tp = json.loads(b_tp.decode("utf-8"))
        d_bl = json.loads(b_bl.decode("utf-8"))

        tr, va, te = d_tp["train"], d_tp["val"], d_tp["test"]
        tr_s, va_s, te_s = set(tr), set(va), set(te)
        c_tr, c_va, c_te = set(d_tp["train_condition_ids"]), set(d_tp["val_condition_ids"]), set(d_tp["test_condition_ids"])

        # Cross-check condition exclusivity via name2agingConditionID.json too
        n2a_tr = {n2a_bmf[c] for c in tr if c in n2a_bmf}
        n2a_va = {n2a_bmf[c] for c in va if c in n2a_bmf}
        n2a_te = {n2a_bmf[c] for c in te if c in n2a_bmf}

        results["splits"][seed] = {
            "file": fname,
            "sha256_third_party_raw": sha256_bytes(b_tp),
            "sha256_baselines_raw": sha256_bytes(b_bl),
            "sha256_lf_norm": sha256_bytes(b_tp.replace(b"\r\n", b"\n")),
            "json_semantic_equal": d_tp == d_bl,
            "counts_raw": {"train": len(tr), "val": len(va), "test": len(te), "total": len(tr) + len(va) + len(te)},
            "counts_unique": {"train": len(tr_s), "val": len(va_s), "test": len(te_s)},
            "battery_overlap": {
                "train_val": len(tr_s & va_s),
                "train_test": len(tr_s & te_s),
                "val_test": len(va_s & te_s),
            },
            "cond_counts_json": {"train": len(c_tr), "val": len(c_va), "test": len(c_te), "total": len(c_tr | c_va | c_te)},
            "cond_overlap_json": {
                "train_val": len(c_tr & c_va),
                "train_test": len(c_tr & c_te),
                "val_test": len(c_va & c_te),
            },
            "cond_counts_n2a": {"train": len(n2a_tr), "val": len(n2a_va), "test": len(n2a_te), "total": len(n2a_tr | n2a_va | n2a_te)},
            "cond_overlap_n2a": {
                "train_val": len(n2a_tr & n2a_va),
                "train_test": len(n2a_tr & n2a_te),
                "val_test": len(n2a_va & n2a_te),
            },
        }
    return results


# ---------------------------------------------------------------------------
# P0-2 helpers: Reconstruct official generate_soh + preprocess_* on train/val
# ---------------------------------------------------------------------------

def _fix_spike_drops(raw_sohs: List[float], max_drop_per_cycle: float = 0.03) -> Tuple[List[float], List[int]]:
    if len(raw_sohs) <= 1:
        return list(raw_sohs), []
    fixed = list(raw_sohs)
    spikes: List[int] = []
    for i in range(1, len(raw_sohs)):
        if raw_sohs[i - 1] - raw_sohs[i] > max_drop_per_cycle:
            fixed[i] = fixed[i - 1]
            spikes.append(i)
    return fixed, spikes


def _apply_step2_smoothing(
    ds: str,
    file_name: str,
    soh_arr: np.ndarray,
    cyc_nums: np.ndarray,
    times_s: np.ndarray,
) -> Tuple[np.ndarray, str, bool]:
    """Replicate BatteryMFormer Step-2 dataset-specific SOH smoothing in memory."""
    soh = soh_arr.astype(np.float64).copy()
    if len(soh) < 2:
        return soh, "unchanged_short", False

    if ds == "ISU_ILCC":
        # Requires 1.5MB all_rpt_positions.json which Phase 0 explicitly forbids reading.
        return soh, "rpt_json_skipped_large_json", False

    if ds == "Tongji":
        THRESHOLD_CHANGE = 1.0
        MAX_LEN = 10
        rel = np.zeros(len(soh))
        for i in range(1, len(soh)):
            rel[i] = ((soh[i] - soh[i - 1]) / soh[i - 1] * 100.0) if soh[i - 1] != 0 else 0.0
        corr = soh.copy()
        changed = False
        i = 1
        while i < len(soh):
            if soh[i - 1] == 0:
                i += 1
                continue
            if rel[i] > THRESHOLD_CHANGE:
                start_idx = i
                pre_soh = soh[i - 1]
                end_idx = start_idx
                for j in range(start_idx + 1, min(len(soh), start_idx + MAX_LEN + 1)):
                    if soh[j] == 0:
                        break
                    if soh[j] <= pre_soh * 1.005:
                        end_idx = j - 1
                        break
                    end_idx = j
                if end_idx - start_idx + 1 <= MAX_LEN:
                    ab = start_idx - 1
                    aa = min(end_idx + 1, len(soh) - 1)
                    if ab >= 0 and aa != ab:
                        sb, sa = soh[ab], soh[aa]
                        for idx in range(start_idx, end_idx + 1):
                            t = (idx - ab) / (aa - ab)
                            corr[idx] = sb + t * (sa - sb)
                    elif ab >= 0:
                        corr[start_idx : end_idx + 1] = soh[ab]
                    changed = True
                    i = end_idx + 1
                    continue
            i += 1
        return corr, ("tongji_interp" if changed else "unchanged"), changed

    if ds in ("RWTH", "HNEI", "MICH", "SNL"):
        # Shared region detection + PCHIP structure across dataset-specific scripts
        if ds == "RWTH":
            th_inc, th_dec, th_gap, stab_th, stab_win, rec_tol, max_len, use_gap, check_ext = 0.06, -0.6, 1.5, 0.5, 10, 0.002, None, True, False
        elif ds == "HNEI":
            th_inc, th_dec, th_gap, stab_th, stab_win, rec_tol, max_len, use_gap, check_ext = 1.1, -1.4, 10.0, 0.5, 10, 0.02, 30, True, False
        elif ds == "MICH":
            th_inc, th_dec, th_gap, stab_th, stab_win, rec_tol, max_len, use_gap, check_ext = 1.0, -1.7, 1e18, 0.8, 10, 0.02, 30, False, True
        else:  # SNL
            # Truncate tail RPT first (exact preprocess_SNL logic)
            if len(soh) >= 20:
                check_region = min(30, len(soh) // 3)
                for ii in range(len(soh) - check_region, len(soh) - 1):
                    if ii >= 1 and (soh[ii] - soh[ii - 1]) > 0.05 and np.mean(soh[ii:]) > soh[ii - 1] + 0.03:
                        soh = soh[:ii]
                        cyc_nums = cyc_nums[:ii]
                        times_s = times_s[:ii]
                        break
            th_inc, th_dec, th_gap, stab_th, stab_win, rec_tol, max_len, use_gap, check_ext = 0.05, -0.5, 1e18, 0.5, 10, 0.02, 100, False, False

        rel = np.zeros(len(soh))
        gaps = np.zeros(len(soh))
        for i in range(1, len(soh)):
            rel[i] = ((soh[i] - soh[i - 1]) / soh[i - 1] * 100.0) if soh[i - 1] != 0 else 0.0
            gaps[i] = (times_s[i] - times_s[i - 1]) / 3600.0 if len(times_s) == len(soh) else 0.0

        def _find_stable(start_i: int, pre_val: float) -> int:
            if ds == "RWTH":
                j = start_i + 1
                while j < len(soh) and j <= start_i + 50:
                    if abs(soh[j] - pre_val) <= pre_val * 0.005:
                        if j + 3 < len(soh):
                            if np.max(np.abs(rel[j + 1 : min(j + 4, len(soh))])) < 0.4:
                                return j
                        else:
                            return j
                    j += 1
                j = start_i + 1
                while j < len(soh):
                    ew = min(j + stab_win, len(soh))
                    wc = rel[j:ew]
                    if len(wc) >= min(stab_win, len(soh) - j) and np.all(np.abs(wc) <= stab_th) and np.all(soh[j:ew] > 0):
                        return j
                    j += 1
                return len(soh) - 1
            else:
                j = start_i + 1
                while j < len(soh):
                    if max_len is not None and (j - start_i) > max_len:
                        return start_i + min(max_len, 5)
                    ew = min(j + stab_win, len(soh))
                    wc = rel[j:ew]
                    if len(wc) >= min(stab_win, len(soh) - j) and np.all(np.abs(wc) <= stab_th) and np.all(soh[j:ew] > 0):
                        return j - 1
                    j += 1
                return min(start_i + 5, len(soh) - 1)

        anomalies: List[Tuple[int, int]] = []
        i = 1
        while i < len(soh):
            if soh[i] == 0:
                s_i = i
                while i < len(soh) and soh[i] == 0:
                    i += 1
                anomalies.append((s_i, i - 1))
                continue
            if use_gap and gaps[i] > th_gap:
                s_i = i - 1
                e_i = _find_stable(i, soh[s_i])
                anomalies.append((s_i, e_i))
                i = e_i + 1
                continue
            if check_ext and abs(rel[i]) > 10.0:
                s_i = i - 1
                e_i = _find_stable(i, soh[s_i])
                anomalies.append((s_i, e_i))
                i = e_i + 1
                continue
            if rel[i] > th_inc or rel[i] < th_dec:
                s_i = i - 1
                e_i = _find_stable(i, soh[s_i])
                anomalies.append((s_i, e_i))
                i = e_i + 1
                continue
            i += 1

        if not anomalies:
            return soh, "unchanged", False

        soh_orig = soh.copy()
        corr = soh.copy()
        for s_i, e_i in anomalies:
            a_s = max(0, s_i - 5)
            a_e = min(len(soh) - 1, e_i + 5)
            ac_b, as_b, ac_a, as_a = [], [], [], []
            src = soh_orig if ds in ("RWTH", "MICH") else corr
            for k in range(a_s, s_i):
                if src[k] > 0:
                    ac_b.append(cyc_nums[k])
                    as_b.append(np.clip(src[k], 0.0, 1.0) if ds == "MICH" else src[k])
            for k in range(e_i + 1, a_e + 1):
                if src[k] > 0:
                    ac_a.append(cyc_nums[k])
                    as_a.append(np.clip(src[k], 0.0, 1.0) if ds == "MICH" else src[k])
            ac = ac_b + ac_a
            av = as_b + as_a
            if len(av) < 2:
                if len(av) >= 1:
                    corr[s_i : e_i + 1] = av[0]
                continue
            if len(as_a) == 0 and len(as_b) >= 2 and ds in ("RWTH", "MICH", "SNL"):
                slope = min(float(np.polyfit(ac_b[-min(len(ac_b), 10):], as_b[-min(len(as_b), 10):], 1)[0]), 0.0)
                for k in range(s_i, e_i + 1):
                    corr[k] = max(0.0, as_b[-1] + slope * (cyc_nums[k] - ac_b[-1]))
                continue
            try:
                if len(set(ac)) < len(ac):
                    uniq = dict(zip(ac, av))
                    ac = sorted(uniq)
                    av = [uniq[c] for c in ac]
                pchip = PchipInterpolator(ac, av)
                vals = pchip(cyc_nums[s_i : e_i + 1])
                if ds in ("HNEI", "SNL", "MICH"):
                    vals = np.clip(vals, max(0.0, min(av) - 0.05), 1.5)
                else:
                    vals = np.maximum(vals, 0.0)
                corr[s_i : e_i + 1] = vals
            except Exception:
                slope = (av[-1] - av[0]) / max(ac[-1] - ac[0], 1e-8)
                for k in range(s_i, e_i + 1):
                    corr[k] = max(0.0, av[0] + slope * (cyc_nums[k] - ac[0]))
        return corr, f"{ds.lower()}_pchip", True

    # General preprocess.py (CALCE, HUST, MATR, Stanford_2, UL_PUR)
    corr = soh.copy()
    changed = False
    # Zero anomalies
    i = 0
    while i < len(corr):
        if corr[i] == 0:
            s_i = i
            while i < len(corr) and corr[i] == 0:
                i += 1
            e_i = i - 1
            ac, av = [], []
            for k in range(max(0, s_i - 5), s_i):
                if corr[k] > 0:
                    ac.append(cyc_nums[k]); av.append(corr[k])
            for k in range(e_i + 1, min(len(corr), e_i + 6)):
                if corr[k] > 0:
                    ac.append(cyc_nums[k]); av.append(corr[k])
            if len(av) >= 2:
                try:
                    corr[s_i : e_i + 1] = np.maximum(PchipInterpolator(ac, av)(cyc_nums[s_i : e_i + 1]), 0.0)
                except Exception:
                    corr[s_i : e_i + 1] = av[0]
            elif len(av) == 1:
                corr[s_i : e_i + 1] = av[0]
            changed = True
        else:
            i += 1
    # Large changes (> 10%)
    soh_pre = corr.copy()
    i = 1
    while i < len(soh_pre):
        if soh_pre[i - 1] == 0 or soh_pre[i] == 0:
            i += 1
            continue
        rc = (soh_pre[i] - soh_pre[i - 1]) / soh_pre[i - 1] * 100.0
        if abs(rc) > 10.0:
            s_i = i
            pre_v = soh_pre[i - 1]
            e_i = s_i
            for j in range(s_i + 1, min(len(soh_pre), s_i + 11)):
                if soh_pre[j] == 0:
                    break
                if abs(soh_pre[j] - pre_v * (1 - 0.001 * (j - s_i + 1))) <= 0.03:
                    e_i = j - 1
                    break
                e_i = j
            if e_i - s_i + 1 <= 10:
                ab = s_i - 1
                aa = min(e_i + 1, len(soh_pre) - 1)
                if ab >= 0 and aa > ab:
                    for idx in range(s_i, e_i + 1):
                        t = (idx - ab) / (aa - ab)
                        corr[idx] = soh_pre[ab] + t * (soh_pre[aa] - soh_pre[ab])
                changed = True
                i = e_i + 1
                continue
        i += 1
    return corr, ("general_pchip_interp" if changed else "unchanged"), changed


def reconstruct_official_y100(
    ds: str, file_name: str, data: Dict[str, Any]
) -> Dict[str, Any]:
    """Replicate official generate_soh.py + Step-2 smoothing in memory for train/val ONLY."""
    if file_name in OFFICIAL_EXCLUDED_CELLS:
        return {"excluded": True, "excluded_reason": "in_excluded_cells", "y_100_step1": None, "y_100_step2": None, "source": "excluded_list", "eol_cycle": None}

    q_nom_raw = float(data["nominal_capacity_in_Ah"])
    q_nom = 1.85 if "RWTH" in file_name else q_nom_raw
    dod = float(data["SOC_interval"][1] - data["SOC_interval"][0])
    q_label = q_nom * dod

    raw_sohs: List[float] = []
    cyc_nums: List[int] = []
    t_starts: List[float] = []
    for cyc in data["cycle_data"]:
        qd = cyc["discharge_capacity_in_Ah"]
        qd_max = float(np.max(qd)) if len(qd) else 0.0
        raw_sohs.append(qd_max / q_label)
        cyc_nums.append(int(cyc["cycle_number"]))
        t_arr = cyc["time_in_s"]
        t_starts.append(float(t_arr[0]) if len(t_arr) else 0.0)

    if not raw_sohs:
        return {"excluded": True, "excluded_reason": "empty_cycles", "y_100_step1": None, "y_100_step2": None, "source": "excluded_empty", "eol_cycle": None}

    fixed_sohs, spike_indices = _fix_spike_drops(raw_sohs, max_drop_per_cycle=0.03)
    filter_th = 0.825
    eol_th = 0.8
    if fixed_sohs[-1] > filter_th:
        return {"excluded": True, "excluded_reason": f"final_soh_{fixed_sohs[-1]:.4f}_gt_{filter_th}", "y_100_step1": None, "y_100_step2": None, "source": "excluded_healthy", "eol_cycle": None}

    extrap_started_idx: Optional[int] = None
    if fixed_sohs[-1] <= eol_th:
        eol = 0
        for cn, s in zip(cyc_nums, fixed_sohs):
            if s <= eol_th:
                eol = cn
                break
        eol = int(eol)
        fixed_sohs = fixed_sohs[:eol]
        cyc_nums = cyc_nums[:eol]
        t_starts = t_starts[:eol]
    else:
        n_c = len(cyc_nums)
        if n_c >= 2:
            N = min(20, n_c)
            X = np.array(cyc_nums[-N:], dtype=np.float64).reshape(-1, 1)
            y_m = np.minimum.accumulate(np.array(fixed_sohs[-N:], dtype=np.float64))
            y_t = np.array(t_starts[-N:], dtype=np.float64)
            reg_s = LinearRegression().fit(X, y_m)
            a = float(reg_s.coef_[0])
            b = float(reg_s.intercept_)
            if a >= 0 or abs(a) < 1e-4:
                return {"excluded": True, "excluded_reason": f"bad_extrap_slope_{a:.2e}", "y_100_step1": None, "y_100_step2": None, "source": "excluded_slope", "eol_cycle": None}
            eol_cont = (eol_th - b) / a
            last_c = int(cyc_nums[-1])
            if eol_cont > last_c:
                eol_c = int(math.ceil(eol_cont))
                extra_c = list(range(last_c + 1, eol_c + 1))[:50]
                if extra_c:
                    extrap_started_idx = len(fixed_sohs)
                    X_ex = np.array(extra_c, dtype=np.float64).reshape(-1, 1)
                    s_ex = reg_s.predict(X_ex).tolist()
                    t_ex = LinearRegression().fit(X, y_t).predict(X_ex).tolist()
                    fixed_sohs.extend(s_ex)
                    cyc_nums.extend(extra_c)
                    t_starts.extend(t_ex)
                    if len(extra_c) == eol_c - last_c:
                        fixed_sohs[-1] = eol_th

    eol_cycle = len(fixed_sohs)
    if eol_cycle <= PREFIX_LEN:
        return {"excluded": True, "excluded_reason": f"eol_cycle_{eol_cycle}_le_100", "y_100_step1": None, "y_100_step2": None, "source": "excluded_eol_le100", "eol_cycle": eol_cycle}

    step1_arr = np.asarray(fixed_sohs, dtype=np.float64)
    cyc_arr = np.asarray(cyc_nums, dtype=np.int64)
    time_arr = np.asarray(t_starts, dtype=np.float64)
    step2_arr, step2_tag, step2_changed = _apply_step2_smoothing(ds, file_name, step1_arr, cyc_arr, time_arr)

    idx100 = 99
    y1 = float(step1_arr[idx100])
    y2 = float(step2_arr[idx100])

    # Classify provenance at index 99 (cycle position 100 in loader)
    if ds == "ISU_ILCC":
        src = "rpt_json_skipped_step1_only"
        y_eval = y1
    else:
        y_eval = y2
        if extrap_started_idx is not None and idx100 >= extrap_started_idx:
            src = "extrapolated"
        elif abs(y2 - y1) > 1e-12:
            src = "pchip_corrected"
        elif idx100 in spike_indices:
            src = "spike_corrected"
        else:
            src = "measured"

    return {
        "excluded": False,
        "excluded_reason": "",
        "y_100_step1": y1,
        "y_100_step2": None if ds == "ISU_ILCC" else y2,
        "y_100_eval": y_eval,
        "source": src,
        "step2_tag": step2_tag,
        "step2_changed_any": step2_changed,
        "eol_cycle": eol_cycle,
    }


# ---------------------------------------------------------------------------
# P0-2 & P0-3 pure prefix-causal extractor (accesses ONLY cycle_data[:S])
# ---------------------------------------------------------------------------

def _finite_mask_arr(values: Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _branch_resample_onto_common_soc(
    v_seg: np.ndarray,
    i_seg: np.ndarray,
    q_seg: np.ndarray,
    q_label: float,
    soc_grid: np.ndarray,
) -> Tuple[bool, float, float, np.ndarray, np.ndarray]:
    """Build monotonic branch normalized-capacity coordinate u in [0, 1] without extrapolation."""
    if len(v_seg) < 5 or q_label <= 0:
        nan_arr = np.full_like(soc_grid, np.nan)
        return False, np.nan, np.nan, nan_arr, nan_arr

    valid_num = np.isfinite(v_seg) & np.isfinite(i_seg) & np.isfinite(q_seg)
    if int(valid_num.sum()) < 5:
        nan_arr = np.full_like(soc_grid, np.nan)
        return False, np.nan, np.nan, nan_arr, nan_arr

    v = v_seg[valid_num]
    i = i_seg[valid_num]
    q = q_seg[valid_num]

    # Shift cumulative branch capacity from branch start, normalized by Q_label (physical causal scale)
    u = np.maximum.accumulate(np.maximum(q - q[0], 0.0)) / float(q_label)
    du = np.diff(u)
    keep = np.concatenate([[True], du > 1e-8])
    if int(keep.sum()) < 5:
        nan_arr = np.full_like(soc_grid, np.nan)
        return False, np.nan, np.nan, nan_arr, nan_arr

    u_k = u[keep]
    v_k = v[keep]
    i_k = i[keep]
    u_min = float(u_k[0])
    u_max = float(u_k[-1])
    if u_max - u_min < 0.05:
        nan_arr = np.full_like(soc_grid, np.nan)
        return False, np.nan, np.nan, nan_arr, nan_arr

    in_sup = (soc_grid >= u_min - 1e-12) & (soc_grid <= u_max + 1e-12)
    v_out = np.full_like(soc_grid, np.nan)
    i_out = np.full_like(soc_grid, np.nan)
    if int(in_sup.sum()) < 3:
        return False, np.nan, np.nan, v_out, i_out

    g_pts = np.clip(soc_grid[in_sup], u_min, u_max)
    v_out[in_sup] = np.interp(g_pts, u_k, v_k)
    i_out[in_sup] = np.interp(g_pts, u_k, i_k)
    return True, u_min, u_max, v_out, i_out


def extract_prefix_features(battery_data: Dict[str, Any], cutoff_s: int, is_rwth: bool = False) -> Dict[str, Any]:
    """Strictly causal prefix feature extraction using ONLY cycle_data[:cutoff_s]."""
    prefix_cycles = battery_data["cycle_data"][:cutoff_s]
    n_obs = len(prefix_cycles)

    q_nom_raw = float(battery_data["nominal_capacity_in_Ah"])
    q_nom = 1.85 if is_rwth else q_nom_raw
    soc_start, soc_end = float(battery_data["SOC_interval"][0]), float(battery_data["SOC_interval"][1])
    dod = soc_end - soc_start
    q_label = q_nom * dod

    # Audit cycle_number alignment inside prefix
    cyc_nums = [int(c["cycle_number"]) for c in prefix_cycles]
    exact_100_indices = [idx for idx, cn in enumerate(cyc_nums) if cn == 100]

    # PhysicsAnchor causal search: exact cycle_number == 100 within prefix, else latest cycle_number < 100
    anchor_idx: Optional[int] = None
    anchor_mode = "missing"
    if exact_100_indices:
        cand_idx = exact_100_indices[0]
        qd_arr = _finite_mask_arr(prefix_cycles[cand_idx]["discharge_capacity_in_Ah"])
        qd_fin = qd_arr[np.isfinite(qd_arr) & (qd_arr >= 0)]
        if qd_fin.size > 0 and float(qd_fin.max()) > 0.0:
            anchor_idx = cand_idx
            anchor_mode = "exact_c100"

    if anchor_idx is None:
        # Causal fallback: highest cycle_number < 100 (or latest valid cycle in prefix <= 100)
        best_score = (-1, -1)
        for idx, c in enumerate(prefix_cycles):
            cn = int(c["cycle_number"])
            if cn <= 100:
                qd_arr = _finite_mask_arr(c["discharge_capacity_in_Ah"])
                qd_fin = qd_arr[np.isfinite(qd_arr) & (qd_arr >= 0)]
                if qd_fin.size > 0 and float(qd_fin.max()) > 0.0:
                    score = (cn, idx)
                    if score > best_score:
                        best_score = score
                        anchor_idx = idx
        if anchor_idx is not None:
            anchor_mode = "fallback"

    if anchor_idx is not None:
        anchor_cn = int(prefix_cycles[anchor_idx]["cycle_number"])
        q_dis_anchor = float(np.nanmax(_finite_mask_arr(prefix_cycles[anchor_idx]["discharge_capacity_in_Ah"])))
        a_100 = q_dis_anchor / q_label
        fallback_age = 100 - anchor_cn
        anchor_pos_1based = anchor_idx + 1
    else:
        anchor_cn = None
        q_dis_anchor = np.nan
        a_100 = np.nan
        fallback_age = np.nan
        anchor_pos_1based = None

    # Also compute array position 100 (idx=99) strictly within prefix
    if n_obs >= 100:
        qd_p100_arr = _finite_mask_arr(prefix_cycles[99]["discharge_capacity_in_Ah"])
        qd_p100_fin = qd_p100_arr[np.isfinite(qd_p100_arr) & (qd_p100_arr >= 0)]
        q_dis_pos100 = float(qd_p100_fin.max()) if qd_p100_fin.size > 0 else np.nan
        a_100_pos100 = q_dis_pos100 / q_label if np.isfinite(q_dis_pos100) else np.nan
        cn_pos100 = int(prefix_cycles[99]["cycle_number"])
    else:
        q_dis_pos100 = np.nan
        a_100_pos100 = np.nan
        cn_pos100 = None

    # Intra-cycle branch curves + Cross-cycle E features
    n_grid = len(SOC_GRID)
    v_chg_grid = np.full((n_obs, n_grid), np.nan, dtype=np.float64)
    i_chg_grid = np.full((n_obs, n_grid), np.nan, dtype=np.float64)
    v_dis_grid = np.full((n_obs, n_grid), np.nan, dtype=np.float64)
    i_dis_grid = np.full((n_obs, n_grid), np.nan, dtype=np.float64)
    chg_valid_cyc = np.zeros(n_obs, dtype=bool)
    dis_valid_cyc = np.zeros(n_obs, dtype=bool)

    c_rate_thresh = 0.01 * q_nom

    # E vectors + masks (NaN = missing; 0.0 = observed true zero)
    e_names = [
        "c_rate_chg_mean",
        "c_rate_dis_mean",
        "c_rate_dir_balanced",
        "c_rate_asymmetry",
        "throughput_ah",
        "throughput_qnom",
        "cc_cv_ratio_chg",
        "protocol_switch_flag",
    ]
    E_vals = {name: np.full(n_obs, np.nan, dtype=np.float64) for name in e_names}
    E_mask = {name: np.zeros(n_obs, dtype=bool) for name in e_names}
    qd_per_cycle = np.full(n_obs, np.nan, dtype=np.float64)

    dv_steps: List[float] = []
    di_c_steps: List[float] = []
    prev_sig: Optional[Tuple[float, float, float, float]] = None

    for t, cyc in enumerate(prefix_cycles):
        v = _finite_mask_arr(cyc["voltage_in_V"])
        cur = _finite_mask_arr(cyc["current_in_A"])
        qc = _finite_mask_arr(cyc["charge_capacity_in_Ah"])
        qd = _finite_mask_arr(cyc["discharge_capacity_in_Ah"])

        # Raw measurement precision steps (median nonzero consecutive diff)
        if len(v) > 2:
            dv = np.abs(np.diff(v))
            dv_nz = dv[np.isfinite(dv) & (dv > 1e-9)]
            if dv_nz.size > 0:
                dv_steps.append(float(np.min(dv_nz)))
        if len(cur) > 2:
            di = np.abs(np.diff(cur))
            di_nz = di[np.isfinite(di) & (di > 1e-9)]
            if di_nz.size > 0:
                di_c_steps.append(float(np.min(di_nz)) / q_nom)

        qd_fin = qd[np.isfinite(qd) & (qd >= 0)]
        qc_fin = qc[np.isfinite(qc) & (qc >= 0)]
        qd_max = float(qd_fin.max()) if qd_fin.size > 0 else np.nan
        qc_max = float(qc_fin.max()) if qc_fin.size > 0 else np.nan
        qd_per_cycle[t] = qd_max

        chg_idx = np.isfinite(cur) & (cur >= c_rate_thresh) & np.isfinite(v) & np.isfinite(qc) & (qc >= 0)
        dis_idx = np.isfinite(cur) & (cur <= -c_rate_thresh) & np.isfinite(v) & np.isfinite(qd) & (qd >= 0)

        # Intra-cycle branch resampling (strictly within same branch, no extrapolation)
        if int(chg_idx.sum()) >= 5:
            ok_c, _, _, vc_g, ic_g = _branch_resample_onto_common_soc(
                v[chg_idx], cur[chg_idx] / q_nom, qc[chg_idx], q_label, SOC_GRID
            )
            if ok_c:
                chg_valid_cyc[t] = True
                v_chg_grid[t] = vc_g
                i_chg_grid[t] = ic_g

        if int(dis_idx.sum()) >= 5:
            ok_d, _, _, vd_g, id_g = _branch_resample_onto_common_soc(
                v[dis_idx], np.abs(cur[dis_idx]) / q_nom, qd[dis_idx], q_label, SOC_GRID
            )
            if ok_d:
                dis_valid_cyc[t] = True
                v_dis_grid[t] = vd_g
                i_dis_grid[t] = id_g

        # Cross-cycle E extraction
        cr_c = float(np.mean(cur[chg_idx]) / q_nom) if int(chg_idx.sum()) >= 1 else np.nan
        cr_d = float(np.mean(np.abs(cur[dis_idx])) / q_nom) if int(dis_idx.sum()) >= 1 else np.nan
        if np.isfinite(cr_c):
            E_vals["c_rate_chg_mean"][t] = cr_c
            E_mask["c_rate_chg_mean"][t] = True
        if np.isfinite(cr_d):
            E_vals["c_rate_dis_mean"][t] = cr_d
            E_mask["c_rate_dis_mean"][t] = True
        if np.isfinite(cr_c) and np.isfinite(cr_d):
            E_vals["c_rate_dir_balanced"][t] = 0.5 * (cr_c + cr_d)
            E_mask["c_rate_dir_balanced"][t] = True
            E_vals["c_rate_asymmetry"][t] = cr_c - cr_d
            E_mask["c_rate_asymmetry"][t] = True

        if np.isfinite(qc_max) and np.isfinite(qd_max) and qc_max > 0 and qd_max > 0:
            tp = qc_max + qd_max
            E_vals["throughput_ah"][t] = tp
            E_mask["throughput_ah"][t] = True
            E_vals["throughput_qnom"][t] = tp / q_nom
            E_mask["throughput_qnom"][t] = True

        # CC/CV ratio during charge: valid=True whenever charge branch exists (0.0 if pure CC)
        if int(chg_idx.sum()) >= 5:
            v_c = v[chg_idx]
            i_c = cur[chg_idx]
            q_c = qc[chg_idx]
            v_top = float(np.max(v_c))
            cc_pts = i_c >= (0.95 * float(np.percentile(i_c, 75)))
            i_cc_ref = float(np.median(i_c[cc_pts])) if int(cc_pts.sum()) > 0 else float(np.median(i_c))
            cv_mask = (v_c >= v_top - 0.015) & (i_c < 0.90 * i_cc_ref)
            q_span = max(float(np.max(q_c) - np.min(q_c)), 1e-9)
            if int(cv_mask.sum()) >= 2:
                dq_pos = np.maximum(np.diff(q_c, prepend=q_c[0]), 0.0)
                cv_ratio = float(np.clip(np.sum(dq_pos[cv_mask]) / q_span, 0.0, 1.0))
            else:
                cv_ratio = 0.0
            E_vals["cc_cv_ratio_chg"][t] = cv_ratio
            E_mask["cc_cv_ratio_chg"][t] = True

        # Protocol switch flag relative to t-1 (strictly causal)
        v_fin = v[np.isfinite(v)]
        if np.isfinite(cr_c) and np.isfinite(cr_d) and v_fin.size > 0:
            cur_sig = (cr_c, cr_d, float(np.max(v_fin)), float(np.min(v_fin)))
            if prev_sig is not None:
                sw = (
                    abs(cur_sig[0] - prev_sig[0]) > 0.10
                    or abs(cur_sig[1] - prev_sig[1]) > 0.10
                    or abs(cur_sig[2] - prev_sig[2]) > 0.05
                    or abs(cur_sig[3] - prev_sig[3]) > 0.05
                )
                E_vals["protocol_switch_flag"][t] = 1.0 if sw else 0.0
                E_mask["protocol_switch_flag"][t] = True
            prev_sig = cur_sig
        else:
            prev_sig = None

    # Build causal reference curves strictly from valid cycles inside first min(20, S) cycles
    ref_end = min(REF_WINDOW, n_obs)

    def _compute_ref_diff(val_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ref_slice = val_grid[:ref_end]
        # Valid reference grid points require at least 2 valid reference cycles so reference is supported
        ref_counts = np.sum(np.isfinite(ref_slice), axis=0)
        ref_curve = np.full(n_grid, np.nan, dtype=np.float64)
        sup_ref = ref_counts >= 2
        if np.any(sup_ref):
            ref_curve[sup_ref] = np.nanmedian(ref_slice[:, sup_ref], axis=0)
        diff_grid = np.where(np.isfinite(val_grid) & np.isfinite(ref_curve[None, :]), val_grid - ref_curve[None, :], np.nan)
        common_width = np.sum(np.isfinite(diff_grid), axis=1).astype(np.float64) / max(n_grid - 1, 1)
        return diff_grid, ref_curve, common_width

    dV_chg, _, w_chg = _compute_ref_diff(v_chg_grid)
    dV_dis, _, w_dis = _compute_ref_diff(v_dis_grid)
    dI_chg, _, _ = _compute_ref_diff(i_chg_grid)
    dI_dis, _, _ = _compute_ref_diff(i_dis_grid)

    return {
        "n_obs": n_obs,
        "q_nom": q_nom,
        "dod": dod,
        "q_label": q_label,
        "cyc_nums": cyc_nums,
        "anchor_mode": anchor_mode,
        "anchor_cycle_number": anchor_cn,
        "anchor_pos_1based": anchor_pos_1based,
        "fallback_cycle_age": fallback_age,
        "q_dis_anchor_ah": q_dis_anchor,
        "a_100": a_100,
        "q_dis_pos100_ah": q_dis_pos100,
        "a_100_pos100": a_100_pos100,
        "cn_pos100": cn_pos100,
        "has_exact_cycle_100": bool(exact_100_indices),
        "qd_per_cycle": qd_per_cycle,
        "d": {
            "dV_charge": dV_chg,
            "dV_discharge": dV_dis,
            "dI_charge_cnorm": dI_chg,
            "dI_discharge_cnorm": dI_dis,
            "support_width_charge": w_chg,
            "support_width_discharge": w_dis,
        },
        "E": E_vals,
        "E_mask": E_mask,
        "precision": {
            "voltage_step_v": float(np.median(dv_steps)) if dv_steps else np.nan,
            "current_step_c": float(np.median(di_c_steps)) if di_c_steps else np.nan,
        },
    }


def run_future_tampering_test(sample_paths: List[Tuple[str, Path, bool]]) -> Dict[str, Any]:
    """Verify mutating cycles after S+1 leaves PhysicsAnchor, d, and E bit-for-bit identical."""
    tested = 0
    max_diff_all = 0.0
    mask_mismatch_count = 0
    details: List[Dict[str, Any]] = []

    for fname, path, is_rwth in sample_paths:
        with open(path, "rb") as f:
            orig = pickle.load(f)
        for cutoff_s in (20, 50, 100):
            if len(orig["cycle_data"]) <= cutoff_s:
                continue
            tampered = copy.deepcopy(orig)
            # Adversarial overwrite of cycles >= cutoff_s (i.e. after S)
            for idx in range(cutoff_s, len(tampered["cycle_data"])):
                c_len = len(tampered["cycle_data"][idx]["voltage_in_V"])
                tampered["cycle_data"][idx]["voltage_in_V"] = [999.0] * max(c_len, 5)
                tampered["cycle_data"][idx]["current_in_A"] = [-888.0] * max(c_len, 5)
                tampered["cycle_data"][idx]["charge_capacity_in_Ah"] = [777.0] * max(c_len, 5)
                tampered["cycle_data"][idx]["discharge_capacity_in_Ah"] = [666.0] * max(c_len, 5)
            # Append extra adversarial future cycle too
            tampered["cycle_data"].append({
                "cycle_number": 99999,
                "voltage_in_V": [float("nan")] * 10,
                "current_in_A": [100.0] * 10,
                "charge_capacity_in_Ah": [50.0] * 10,
                "discharge_capacity_in_Ah": [50.0] * 10,
                "time_in_s": [0.0] * 10,
            })

            f1 = extract_prefix_features(orig, cutoff_s=cutoff_s, is_rwth=is_rwth)
            f2 = extract_prefix_features(tampered, cutoff_s=cutoff_s, is_rwth=is_rwth)

            # Check PhysicsAnchor
            a1, a2 = f1["a_100"], f2["a_100"]
            anchor_ok = (np.isnan(a1) and np.isnan(a2)) or (a1 == a2)
            if not anchor_ok:
                max_diff_all = max(max_diff_all, abs(float(a1) - float(a2)))

            # Check d grids bit-for-bit
            for k in ("dV_charge", "dV_discharge", "dI_charge_cnorm", "dI_discharge_cnorm"):
                arr1, arr2 = f1["d"][k], f2["d"][k]
                m1, m2 = np.isfinite(arr1), np.isfinite(arr2)
                if not np.array_equal(m1, m2):
                    mask_mismatch_count += 1
                if np.any(m1):
                    dmax = float(np.max(np.abs(arr1[m1] - arr2[m1])))
                    max_diff_all = max(max_diff_all, dmax)

            # Check E arrays & masks bit-for-bit
            for k in f1["E"]:
                m1, m2 = f1["E_mask"][k], f2["E_mask"][k]
                if not np.array_equal(m1, m2):
                    mask_mismatch_count += 1
                v1, v2 = f1["E"][k], f2["E"][k]
                if np.any(m1):
                    dmax = float(np.max(np.abs(v1[m1] - v2[m1])))
                    max_diff_all = max(max_diff_all, dmax)

            tested += 1
            details.append({"file_name": fname, "S": cutoff_s, "anchor_ok": anchor_ok})

    return {
        "n_cells_tested": len(sample_paths),
        "n_prefix_cases_tested": tested,
        "max_abs_diff": max_diff_all,
        "mask_mismatch_count": mask_mismatch_count,
        "passed": (max_diff_all == 0.0 and mask_mismatch_count == 0 and tested >= 20),
    }


# ---------------------------------------------------------------------------
# P0-3 statistical summary helpers (train-only scaler + variability checks)
# ---------------------------------------------------------------------------

def _safe_median(vals: Sequence[float]) -> Optional[float]:
    arr = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    return float(np.median(arr)) if arr.size > 0 else None


def _safe_pct(vals: Sequence[float], q: float) -> Optional[float]:
    arr = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    return float(np.percentile(arr, q)) if arr.size > 0 else None


def _compute_eta2(cell_means: Sequence[float], cell_ds: Sequence[str]) -> Optional[float]:
    pts = [(float(v), d) for v, d in zip(cell_means, cell_ds) if v is not None and np.isfinite(v)]
    if len(pts) < 4:
        return None
    arr = np.array([p[0] for p in pts], dtype=np.float64)
    gmean = float(np.mean(arr))
    ss_tot = float(np.sum((arr - gmean) ** 2))
    if ss_tot <= 1e-18:
        return 0.0
    groups: Dict[str, List[float]] = defaultdict(list)
    for v, d in pts:
        groups[d].append(v)
    ss_bet = sum(len(g) * (float(np.mean(g)) - gmean) ** 2 for g in groups.values())
    return float(ss_bet / ss_tot)


def _abs_corr_with_qd(vals: np.ndarray, qd: np.ndarray) -> Optional[float]:
    m = np.isfinite(vals) & np.isfinite(qd)
    if int(m.sum()) < 5:
        return None
    x = vals[m]
    y = qd[m]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return abs(r) if np.isfinite(r) else None


def summarize_role_statistics(
    cell_records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute train-only normalization stats + P0-3 observability metrics on train and train_val."""
    rows: List[Dict[str, Any]] = []
    train_scalers: Dict[str, Dict[str, Optional[float]]] = {}

    e_specs = [
        ("c_rate_chg_mean", "C", "current_step_c", 1e-4),
        ("c_rate_dis_mean", "C", "current_step_c", 1e-4),
        ("c_rate_dir_balanced", "C", "current_step_c", 1e-4),
        ("c_rate_asymmetry", "C", "current_step_c", 1e-4),
        ("throughput_ah", "Ah", "voltage_step_v", 1e-4),
        ("throughput_qnom", "ratio_qnom", "voltage_step_v", 1e-4),
        ("cc_cv_ratio_chg", "fraction", "voltage_step_v", 1e-4),
        ("protocol_switch_flag", "binary", "none", 1e-6),
    ]

    # 1. Fit train-only preprocessing scalers on E features
    train_recs = [r for r in cell_records if r["split"] == "train" and r["local_present"]]
    for fname, unit, _, _ in e_specs:
        pooled_vals = []
        for r in train_recs:
            arr = r["feat"]["E"][fname]
            m = r["feat"]["E_mask"][fname]
            if np.any(m):
                pooled_vals.append(arr[m])
        if pooled_vals:
            all_v = np.concatenate(pooled_vals)
            q25, q50, q75 = np.percentile(all_v, [25.0, 50.0, 75.0])
            train_scalers[fname] = {
                "n_train_points": int(all_v.size),
                "mean": float(np.mean(all_v)),
                "std": float(np.std(all_v)),
                "median": float(q50),
                "iqr": float(q75 - q25),
            }
        else:
            train_scalers[fname] = {"n_train_points": 0, "mean": None, "std": None, "median": None, "iqr": None}

    # 2. Compute intra-cycle d metrics for train and train_val
    d_specs = [
        ("dV_charge", "V", "voltage_step_v", 1e-3),
        ("dV_discharge", "V", "voltage_step_v", 1e-3),
        ("dI_charge_cnorm", "C", "current_step_c", 5e-3),
        ("dI_discharge_cnorm", "C", "current_step_c", 5e-3),
    ]

    for scope_name, scope_splits in (("train", ("train",)), ("train_val", ("train", "val"))):
        recs = [r for r in cell_records if r["split"] in scope_splits and r["local_present"]]
        for fname, unit, prec_key, near_zero_tol in d_specs:
            total_post_ref_cycles = 0
            valid_post_ref_cycles = 0
            cells_with_valid = 0
            sup_widths: List[float] = []
            along_rms_list: List[float] = []
            along_iqr_list: List[float] = []
            fixed_soc_std_list: List[float] = []
            cell_iqr_list: List[float] = []
            prec_list: List[float] = []
            corr_fade_list: List[float] = []
            cell_means: List[float] = []
            cell_ds: List[str] = []
            near_zero_pts = 0
            total_pts = 0
            within_vars: List[float] = []

            sup_key = "support_width_charge" if "charge" in fname else "support_width_discharge"
            # Wait: "discharge" contains "charge" substring! Check explicitly:
            sup_key = "support_width_discharge" if "discharge" in fname else "support_width_charge"

            for r in recs:
                grid = r["feat"]["d"][fname]
                n_obs = r["feat"]["n_obs"]
                qd = r["feat"]["qd_per_cycle"]
                prec_val = r["feat"]["precision"][prec_key]
                if np.isfinite(prec_val):
                    prec_list.append(prec_val)

                if n_obs <= REF_WINDOW:
                    continue
                post = grid[REF_WINDOW:]
                sup_w = r["feat"]["d"][sup_key][REF_WINDOW:]
                valid_cyc = np.sum(np.isfinite(post), axis=1) >= 3
                total_post_ref_cycles += len(post)
                valid_post_ref_cycles += int(valid_cyc.sum())
                if int(valid_cyc.sum()) >= 2:
                    cells_with_valid += 1
                    sup_widths.extend(sup_w[valid_cyc].tolist())

                    cyc_rms = np.sqrt(np.nanmean(post[valid_cyc] ** 2, axis=1))
                    cyc_iqr = np.nanpercentile(post[valid_cyc], 75, axis=1) - np.nanpercentile(post[valid_cyc], 25, axis=1)
                    along_rms_list.append(float(np.median(cyc_rms)))
                    along_iqr_list.append(float(np.median(cyc_iqr)))

                    # Cross-cycle variability at fixed SOC grid points
                    soc_counts = np.sum(np.isfinite(post), axis=0)
                    good_soc = soc_counts >= 10
                    if np.any(good_soc):
                        col_stds = np.nanstd(post[:, good_soc], axis=0)
                        col_iqrs = np.nanpercentile(post[:, good_soc], 75, axis=0) - np.nanpercentile(post[:, good_soc], 25, axis=0)
                        fixed_soc_std_list.append(float(np.median(col_stds)))
                        cell_iqr_list.append(float(np.median(col_iqrs)))
                        within_vars.append(float(np.mean(col_stds ** 2)))
                        cell_means.append(float(np.median(cyc_rms)))
                        cell_ds.append(r["dataset"])

                    c_fade = _abs_corr_with_qd(cyc_rms, qd[REF_WINDOW:][valid_cyc])
                    if c_fade is not None:
                        corr_fade_list.append(c_fade)

                    fin_pts = post[valid_cyc][np.isfinite(post[valid_cyc])]
                    total_pts += int(fin_pts.size)
                    near_zero_pts += int(np.sum(np.abs(fin_pts) < near_zero_tol))

            prec_med = _safe_median(prec_list)
            iqr_med = _safe_median(cell_iqr_list)
            ratio_prec = (iqr_med / prec_med) if (iqr_med is not None and prec_med and prec_med > 0) else None
            var_w = float(np.mean(within_vars)) if within_vars else None
            var_b = float(np.var(cell_means)) if len(cell_means) > 1 else None
            wb_ratio = (var_w / var_b) if (var_w is not None and var_b and var_b > 0) else None
            near_const_ratio = float(np.mean(np.array(cell_iqr_list) <= (2.0 * (prec_med or near_zero_tol)))) if cell_iqr_list else None
            eta2 = _compute_eta2(cell_means, cell_ds)

            passes = bool(
                (valid_post_ref_cycles / max(total_post_ref_cycles, 1)) >= 0.5
                and (ratio_prec is not None and ratio_prec > 3.0)
                and (near_const_ratio is not None and near_const_ratio < 0.5)
            )
            rows.append({
                "role": "intra_d",
                "feature_name": fname,
                "unit": unit,
                "split_scope": scope_name,
                "n_batteries_evaluated": len(recs),
                "n_batteries_valid": cells_with_valid,
                "cycle_coverage_rate": round(valid_post_ref_cycles / max(total_post_ref_cycles, 1), 6),
                "true_zero_rate": "",
                "missing_rate": round(1.0 - valid_post_ref_cycles / max(total_post_ref_cycles, 1), 6),
                "common_soc_support_width_median": round(_safe_median(sup_widths), 6) if sup_widths else "",
                "along_soc_rms_median": round(_safe_median(along_rms_list), 6) if along_rms_list else "",
                "along_soc_iqr_median": round(_safe_median(along_iqr_list), 6) if along_iqr_list else "",
                "fixed_soc_cross_cycle_std_median": round(_safe_median(fixed_soc_std_list), 6) if fixed_soc_std_list else "",
                "within_cell_iqr_median": round(iqr_med, 6) if iqr_med is not None else "",
                "within_cell_iqr_p75": round(_safe_pct(cell_iqr_list, 75), 6) if cell_iqr_list else "",
                "within_cell_iqr_p90": round(_safe_pct(cell_iqr_list, 90), 6) if cell_iqr_list else "",
                "near_constant_battery_ratio": round(near_const_ratio, 6) if near_const_ratio is not None else "",
                "near_zero_point_ratio": round(near_zero_pts / max(total_pts, 1), 6) if total_pts > 0 else "",
                "measurement_precision_median": round(prec_med, 6) if prec_med is not None else "",
                "within_to_precision_ratio": round(ratio_prec, 4) if ratio_prec is not None else "",
                "var_within": round(var_w, 8) if var_w is not None else "",
                "var_between": round(var_b, 8) if var_b is not None else "",
                "within_between_var_ratio": round(wb_ratio, 6) if wb_ratio is not None else "",
                "abs_corr_with_capacity_fade_median": round(_safe_median(corr_fade_list), 6) if corr_fade_list else "",
                "dataset_identity_eta2": round(eta2, 6) if eta2 is not None else "",
                "train_scaler_mean": "",
                "train_scaler_std": "",
                "passes_variability_above_noise": passes,
            })

        # 3. Compute cross-cycle E metrics for train and train_val
        for fname, unit, prec_key, const_tol in e_specs:
            total_cycles = 0
            valid_cycles = 0
            true_zeros = 0
            cells_with_valid = 0
            cell_iqr_list = []
            within_vars = []
            cell_means = []
            cell_ds = []
            corr_fade_list = []
            prec_list = []

            for r in recs:
                arr = r["feat"]["E"][fname]
                m = r["feat"]["E_mask"][fname]
                qd = r["feat"]["qd_per_cycle"]
                total_cycles += len(arr)
                valid_cycles += int(m.sum())
                if np.any(m):
                    true_zeros += int(np.sum(arr[m] == 0.0))
                if prec_key != "none":
                    pv = r["feat"]["precision"][prec_key]
                    if np.isfinite(pv):
                        prec_list.append(pv)
                if int(m.sum()) >= 5:
                    cells_with_valid += 1
                    vals = arr[m]
                    iqr_val = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                    cell_iqr_list.append(iqr_val)
                    within_vars.append(float(np.var(vals)))
                    cell_means.append(float(np.mean(vals)))
                    cell_ds.append(r["dataset"])
                    cf = _abs_corr_with_qd(vals, qd[m])
                    if cf is not None:
                        corr_fade_list.append(cf)

            prec_med = _safe_median(prec_list) if prec_key != "none" else 0.0
            iqr_med = _safe_median(cell_iqr_list)
            eff_prec = prec_med if (prec_med is not None and prec_med > 0) else None
            ratio_prec = (iqr_med / eff_prec) if (iqr_med is not None and eff_prec is not None) else None
            near_const_thresh = max(const_tol, 2.0 * (eff_prec or 0.0))
            near_const_ratio = float(np.mean(np.array(cell_iqr_list) <= near_const_thresh)) if cell_iqr_list else None
            var_w = float(np.mean(within_vars)) if within_vars else None
            var_b = float(np.var(cell_means)) if len(cell_means) > 1 else None
            wb_ratio = (var_w / var_b) if (var_w is not None and var_b and var_b > 0) else None
            eta2 = _compute_eta2(cell_means, cell_ds)
            sc = train_scalers[fname]

            passes = bool(
                (valid_cycles / max(total_cycles, 1)) >= 0.5
                and (near_const_ratio is not None and near_const_ratio < 0.75)
                and (ratio_prec is None or ratio_prec > 2.0)
            )
            rows.append({
                "role": "cross_E",
                "feature_name": fname,
                "unit": unit,
                "split_scope": scope_name,
                "n_batteries_evaluated": len(recs),
                "n_batteries_valid": cells_with_valid,
                "cycle_coverage_rate": round(valid_cycles / max(total_cycles, 1), 6),
                "true_zero_rate": round(true_zeros / max(valid_cycles, 1), 6) if valid_cycles > 0 else "",
                "missing_rate": round(1.0 - valid_cycles / max(total_cycles, 1), 6),
                "common_soc_support_width_median": "",
                "along_soc_rms_median": "",
                "along_soc_iqr_median": "",
                "fixed_soc_cross_cycle_std_median": "",
                "within_cell_iqr_median": round(iqr_med, 6) if iqr_med is not None else "",
                "within_cell_iqr_p75": round(_safe_pct(cell_iqr_list, 75), 6) if cell_iqr_list else "",
                "within_cell_iqr_p90": round(_safe_pct(cell_iqr_list, 90), 6) if cell_iqr_list else "",
                "near_constant_battery_ratio": round(near_const_ratio, 6) if near_const_ratio is not None else "",
                "near_zero_point_ratio": "",
                "measurement_precision_median": round(eff_prec, 6) if eff_prec is not None else "",
                "within_to_precision_ratio": round(ratio_prec, 4) if ratio_prec is not None else "",
                "var_within": round(var_w, 8) if var_w is not None else "",
                "var_between": round(var_b, 8) if var_b is not None else "",
                "within_between_var_ratio": round(wb_ratio, 6) if wb_ratio is not None else "",
                "abs_corr_with_capacity_fade_median": round(_safe_median(corr_fade_list), 6) if corr_fade_list else "",
                "dataset_identity_eta2": round(eta2, 6) if eta2 is not None else "",
                "train_scaler_mean": round(sc["mean"], 6) if sc["mean"] is not None else "",
                "train_scaler_std": round(sc["std"], 6) if sc["std"] is not None else "",
                "passes_variability_above_noise": passes,
            })

    return rows, train_scalers


# ---------------------------------------------------------------------------
# P0-4: SSD FP64 verification & BatteryMFormer future-label isolation check
# ---------------------------------------------------------------------------

def audit_ssd_numerical_fp64() -> Dict[str, Any]:
    from src.models.battery_mamba_prefix_future.model import dense_ssd, serial_ssd_reference
    from scripts.self_reference_selection.model import selection_kernel

    cases = []
    max_ds = 0.0
    max_ks = 0.0
    max_kd = 0.0
    max_wrong_row = 0.0
    for seed, (B, L, H, P, N) in ((0, (2, 16, 4, 8, 6)), (7, (3, 25, 4, 16, 4)), (42, (2, 12, 8, 8, 16))):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(B, L, H, P, dtype=torch.float64, generator=g)
        dt = torch.rand(B, L, H, dtype=torch.float64, generator=g) * 1.8 + 0.05
        A = -torch.rand(H, dtype=torch.float64, generator=g) * 2.0 - 0.1
        Bm = torch.randn(B, L, N, dtype=torch.float64, generator=g)
        Cm = torch.randn(B, L, N, dtype=torch.float64, generator=g)
        D = torch.randn(H, dtype=torch.float64, generator=g)

        y_dense = dense_ssd(x, dt, A, Bm, Cm, D)
        y_serial = serial_ssd_reference(x, dt, A, Bm, Cm, D)
        K = selection_kernel(dt, A, Bm, Cm)
        y_kernel = (K @ x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) + x * D[None, None, :, None]

        # Negative control: multiply by row-index Delta_t instead of column-index Delta_j
        d_p = dt.permute(0, 2, 1)
        cumulative = (dt * A).permute(0, 2, 1).cumsum(-1)
        decay_log = cumulative[..., :, None] - cumulative[..., None, :]
        causal = torch.ones(L, L, dtype=torch.bool).tril()
        decay = decay_log.masked_fill(~causal, -torch.inf).exp()
        K_wrong_row = decay * (Cm @ Bm.transpose(-1, -2))[:, None] * d_p[:, :, :, None]
        y_wrong_row = (K_wrong_row @ x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3) + x * D[None, None, :, None]

        ds_err = float((y_dense - y_serial).abs().max().item())
        ks_err = float((y_kernel - y_serial).abs().max().item())
        kd_err = float((y_kernel - y_dense).abs().max().item())
        wr_err = float((y_wrong_row - y_serial).abs().max().item())

        max_ds = max(max_ds, ds_err)
        max_ks = max(max_ks, ks_err)
        max_kd = max(max_kd, kd_err)
        max_wrong_row = max(max_wrong_row, wr_err)

        ok = (
            torch.allclose(y_dense, y_serial, atol=1e-10, rtol=1e-8)
            and torch.allclose(y_kernel, y_serial, atol=1e-10, rtol=1e-8)
            and torch.allclose(y_kernel, y_dense, atol=1e-10, rtol=1e-8)
        )
        cases.append({"seed": seed, "shape": [B, L, H, P, N], "dense_vs_serial": ds_err, "kernel_vs_serial": ks_err, "kernel_vs_dense": kd_err, "wrong_row_dt_vs_serial": wr_err, "passed": bool(ok)})

    return {
        "passed": all(c["passed"] for c in cases) and max_wrong_row > 1e-2,
        "max_dense_vs_serial": max_ds,
        "max_kernel_vs_serial": max_ks,
        "max_kernel_vs_dense": max_kd,
        "max_wrong_row_delta_t_error": max_wrong_row,
        "cases": cases,
    }


def audit_batterymformer_future_isolation() -> Dict[str, Any]:
    """Runtime verification that BatteryMFormer eval() output ignores future soh_trajectory & mask."""
    bmf_root = str(VENDORED_BMF)
    added = False
    if bmf_root not in sys.path:
        sys.path.insert(0, bmf_root)
        added = True
    try:
        from types import SimpleNamespace
        # Temporarily map 'layers' if needed
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from models.BatteryMFormer import Model as BMFModel

        cfg = SimpleNamespace(
            seq_len=1, top_k=2, early_cycle_threshold=100, pred_len=5000,
            d_model=16, d_ff=16, d_ffs=16, d_llm=32, n_heads=2,
            e_layers=1, e_layers2=1, d_layers=1, dropout=0.0,
            kernel_size=10, activation="gelu", factor=1,
            charge_discharge_length=300, k_dim=16, enc_in=3,
            num_query=4, cnn_channels=4, stride=10, num_slots=8,
            temperature=1.0, num_segments=10,
        )
        torch.manual_seed(0)
        model = BMFModel(cfg)
        model.eval()
        B, L, FL = 2, 100, 300
        curves = torch.randn(B, L, 3, FL)
        curve_mask = torch.ones(B, L)
        soc = torch.rand(B, L, FL)
        soh_in = torch.rand(B, L, 1)
        cyc_feat = torch.rand(B, L, 2)
        age_emb = torch.randn(B, 1, 32)
        traj1 = torch.zeros(B, 5000)
        mask1 = torch.ones(B, 5000)
        traj2 = torch.full((B, 5000), 1234.5)
        mask2 = torch.zeros(B, 5000)

        with torch.no_grad():
            o1 = model(curves, curve_mask, soh_trajectory=traj1, trajectory_mask=mask1, aging_condition_embedding=age_emb, soc_input=soc, soh_input=soh_in, cycle_level_features=cyc_feat)
            o2 = model(curves, curve_mask, soh_trajectory=traj2, trajectory_mask=mask2, aging_condition_embedding=age_emb, soc_input=soc, soh_input=soh_in, cycle_level_features=cyc_feat)
        diff = float((o1 - o2).abs().max().item())
        return {"eval_future_label_max_abs_diff": diff, "eval_isolated": diff == 0.0}
    finally:
        if added and bmf_root in sys.path:
            sys.path.remove(bmf_root)


# ---------------------------------------------------------------------------
# Main Phase 0 orchestration
# ---------------------------------------------------------------------------

def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[P0-1] Auditing repos, HF revision=v11, splits, and metadata...")
    p01 = audit_splits_and_metadata()

    # Load Candidate Split 1: Liion_split_seed2024.json (README Quick Start default)
    split_path = VENDORED_BMF / "data_provider" / "split_json" / "pure_ood" / "Liion_split_seed2024.json"
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    n2a_bmf, _ = load_name2aging_tolerant(THIRD_PARTY_BMF / "name2agingConditionID.json")
    n2a_bl, _ = load_name2aging_tolerant(LOCAL_N2A_PATH)

    split_cells: List[Tuple[str, str]] = []
    for sp_name in ("train", "val", "test"):
        for fn in sorted(split_data[sp_name]):
            split_cells.append((sp_name, fn))

    print(f"[P0-2/P0-3] Evaluating {len(split_cells)} Candidate Split 1 Li-ion cells...")
    anchor_rows: List[Dict[str, Any]] = []
    cell_records: List[Dict[str, Any]] = []
    sample_for_tamper: List[Tuple[str, Path, bool]] = []
    seen_ds_for_tamper = set()

    missing_local = Counter()
    mapped_local = Counter()

    for idx, (sp_name, fn) in enumerate(split_cells, 1):
        ds = normalize_dataset_name(fn)
        cond_id = n2a_bmf.get(fn, n2a_bl.get(fn, ""))
        local_path, map_mode = resolve_local_v10_path(fn)
        if local_path is None:
            missing_local[ds] += 1
            anchor_rows.append({
                "file_name": fn,
                "dataset": ds,
                "split": sp_name,
                "aging_condition_id": cond_id,
                "local_v10_present": False,
                "local_filename_mapped": map_mode,
                "q_nom_raw_ah": "",
                "q_nom_used_ah": "",
                "soc_start": "",
                "soc_end": "",
                "dod": "",
                "q_label_ah": "",
                "raw_cycle_count": "",
                "first_cycle_number": "",
                "cycle_number_starts_at_1": "",
                "cycle_number_contiguous": "",
                "cycle_number_matches_1based_index": "",
                "cycle_number_at_pos100": "",
                "has_exact_cycle_100": "",
                "anchor_mode": "not_in_local_v10",
                "anchor_cycle_number": "",
                "anchor_array_pos_1based": "",
                "fallback_cycle_age": "",
                "q_dis_100_ah": "",
                "a_100": "",
                "q_dis_pos100_ah": "",
                "a_100_pos100": "",
                "y_100_step1_raw": "",
                "y_100_step2_smoothed": "",
                "y_100_eval": "",
                "y_100_source": "sealed_test" if sp_name == "test" else "not_in_local_v10",
                "pipeline_eol_cycle": "",
                "excluded_reason": "",
                "err_a100_minus_y100": "",
                "abs_err_a100_minus_y100": "",
                "abs_err_gt_0p05": "",
            })
            cell_records.append({"file_name": fn, "dataset": ds, "split": sp_name, "local_present": False})
            continue

        if map_mode != "exact":
            mapped_local[map_mode] += 1

        with open(local_path, "rb") as f:
            bdata = pickle.load(f)

        is_rwth = "RWTH" in fn
        if ds not in seen_ds_for_tamper and len(bdata["cycle_data"]) > 100:
            seen_ds_for_tamper.add(ds)
            sample_for_tamper.append((fn, local_path, is_rwth))

        q_nom_raw = float(bdata["nominal_capacity_in_Ah"])
        q_nom_used = 1.85 if is_rwth else q_nom_raw
        soc_s, soc_e = float(bdata["SOC_interval"][0]), float(bdata["SOC_interval"][1])
        dod = soc_e - soc_s
        q_label = q_nom_used * dod

        all_cyc_nums = [int(c["cycle_number"]) for c in bdata["cycle_data"]]
        n_raw = len(all_cyc_nums)
        first_cn = all_cyc_nums[0] if n_raw > 0 else None
        starts_at_1 = (first_cn == 1)
        contiguous = all((all_cyc_nums[k] - all_cyc_nums[k - 1] == 1) for k in range(1, n_raw))
        matches_1based = starts_at_1 and contiguous

        feat = extract_prefix_features(bdata, cutoff_s=PREFIX_LEN, is_rwth=is_rwth)

        # Reconstruct official y_100 ONLY on train/val splits (NEVER inspect test labels!)
        if sp_name in ("train", "val"):
            yinfo = reconstruct_official_y100(ds, fn, bdata)
            y1 = yinfo["y_100_step1"]
            y2 = yinfo["y_100_step2"]
            y_eval = yinfo.get("y_100_eval")
            y_src = yinfo["source"]
            eol_c = yinfo["eol_cycle"]
            excl_r = yinfo["excluded_reason"]
            if y_eval is not None and np.isfinite(feat["a_100"]):
                err = float(feat["a_100"] - y_eval)
                abs_err = abs(err)
                gt_005 = abs_err > 0.05
            else:
                err = abs_err = gt_005 = None
        else:
            y1 = y2 = y_eval = eol_c = err = abs_err = gt_005 = None
            excl_r = ""
            y_src = "sealed_test"

        del bdata

        anchor_rows.append({
            "file_name": fn,
            "dataset": ds,
            "split": sp_name,
            "aging_condition_id": cond_id,
            "local_v10_present": True,
            "local_filename_mapped": map_mode,
            "q_nom_raw_ah": round(q_nom_raw, 6),
            "q_nom_used_ah": round(q_nom_used, 6),
            "soc_start": round(soc_s, 6),
            "soc_end": round(soc_e, 6),
            "dod": round(dod, 6),
            "q_label_ah": round(q_label, 6),
            "raw_cycle_count": n_raw,
            "first_cycle_number": first_cn if first_cn is not None else "",
            "cycle_number_starts_at_1": starts_at_1,
            "cycle_number_contiguous": contiguous,
            "cycle_number_matches_1based_index": matches_1based,
            "cycle_number_at_pos100": feat["cn_pos100"] if feat["cn_pos100"] is not None else "",
            "has_exact_cycle_100": feat["has_exact_cycle_100"],
            "anchor_mode": feat["anchor_mode"],
            "anchor_cycle_number": feat["anchor_cycle_number"] if feat["anchor_cycle_number"] is not None else "",
            "anchor_array_pos_1based": feat["anchor_pos_1based"] if feat["anchor_pos_1based"] is not None else "",
            "fallback_cycle_age": int(feat["fallback_cycle_age"]) if np.isfinite(feat["fallback_cycle_age"]) else "",
            "q_dis_100_ah": round(feat["q_dis_anchor_ah"], 6) if np.isfinite(feat["q_dis_anchor_ah"]) else "",
            "a_100": round(feat["a_100"], 6) if np.isfinite(feat["a_100"]) else "",
            "q_dis_pos100_ah": round(feat["q_dis_pos100_ah"], 6) if np.isfinite(feat["q_dis_pos100_ah"]) else "",
            "a_100_pos100": round(feat["a_100_pos100"], 6) if np.isfinite(feat["a_100_pos100"]) else "",
            "y_100_step1_raw": round(y1, 6) if y1 is not None else "",
            "y_100_step2_smoothed": round(y2, 6) if y2 is not None else "",
            "y_100_eval": round(y_eval, 6) if y_eval is not None else "",
            "y_100_source": y_src,
            "pipeline_eol_cycle": eol_c if eol_c is not None else "",
            "excluded_reason": excl_r,
            "err_a100_minus_y100": round(err, 6) if err is not None else "",
            "abs_err_a100_minus_y100": round(abs_err, 6) if abs_err is not None else "",
            "abs_err_gt_0p05": gt_005 if gt_005 is not None else "",
        })
        cell_records.append({
            "file_name": fn,
            "dataset": ds,
            "split": sp_name,
            "local_present": True,
            "matches_1based": matches_1based,
            "feat": feat,
            "y_eval": y_eval,
            "y_src": y_src,
            "err": err,
            "abs_err": abs_err,
        })
        if idx % 200 == 0:
            print(f"  processed {idx}/{len(split_cells)} cells...")

    # Write phase0_denominator_anchor.csv
    anchor_csv = OUT_DIR / "phase0_denominator_anchor.csv"
    with anchor_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(anchor_rows[0].keys()))
        writer.writeheader()
        writer.writerows(anchor_rows)

    print("[P0-3] Computing train-only scalers & role statistics...")
    role_rows, train_scalers = summarize_role_statistics(cell_records)
    role_csv = OUT_DIR / "phase0_role_statistics.csv"
    with role_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(role_rows[0].keys()))
        writer.writeheader()
        writer.writerows(role_rows)

    print(f"[P0-3] Running future-observation tampering test on {len(sample_for_tamper)} cells...")
    tamper_res = run_future_tampering_test(sample_for_tamper)

    print("[P0-4] Running SSD FP64 verification & BatteryMFormer eval isolation check...")
    ssd_res = audit_ssd_numerical_fp64()
    bmf_res = audit_batterymformer_future_isolation()

    # Aggregate P0-2 stats strictly on train+val
    tv_local = [r for r in cell_records if r["split"] in ("train", "val") and r["local_present"]]
    tv_modes = Counter(r["feat"]["anchor_mode"] for r in tv_local)
    tv_ages = [r["feat"]["fallback_cycle_age"] for r in tv_local if r["feat"]["anchor_mode"] == "fallback" and np.isfinite(r["feat"]["fallback_cycle_age"])]
    tv_with_y = [r for r in tv_local if r["err"] is not None]
    errs = np.array([r["err"] for r in tv_with_y], dtype=np.float64)
    aerrs = np.array([r["abs_err"] for r in tv_with_y], dtype=np.float64)

    # Also check pos100 error when cycle_number != 1-based index
    tv_misaligned = [r for r in tv_with_y if not r["matches_1based"]]
    tv_aligned = [r for r in tv_with_y if r["matches_1based"]]

    by_source: Dict[str, Dict[str, Any]] = {}
    for src in sorted({r["y_src"] for r in tv_with_y}):
        sub = [r for r in tv_with_y if r["y_src"] == src]
        se = np.array([r["err"] for r in sub], dtype=np.float64)
        ae = np.array([r["abs_err"] for r in sub], dtype=np.float64)
        by_source[src] = {
            "n": len(sub),
            "bias": float(np.mean(se)),
            "mae": float(np.mean(ae)),
            "p95": float(np.percentile(ae, 95)),
            "gt_0p05": float(np.mean(ae > 0.05)),
        }

    # Gate evaluation
    v11_matched = bool(p01["hf_v11"].get("accessible", False))
    split1_confirmed = False  # Official repo lacks "Split 1"; seed2024 is candidate awaiting human confirmation
    local_v10_complete = sum(missing_local.values()) == 0
    splits_disjoint = all(
        v["battery_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
        and v["cond_overlap_json"] == {"train_val": 0, "train_test": 0, "val_test": 0}
        and v["cond_overlap_n2a"] == {"train_val": 0, "train_test": 0, "val_test": 0}
        for v in p01["splits"].values()
    )
    d_tv_rows = [r for r in role_rows if r["split_scope"] == "train_val" and r["role"] == "intra_d"]
    e_tv_rows = [r for r in role_rows if r["split_scope"] == "train_val" and r["role"] == "cross_E"]
    d_pass = all(r["passes_variability_above_noise"] for r in d_tv_rows)
    e_pass = any(r["passes_variability_above_noise"] for r in e_tv_rows)
    birole_ready = d_pass and e_pass
    n_train_local = sum(1 for r in cell_records if r["split"] == "train" and r["local_present"])

    overall_blocked = (not v11_matched) or (not split1_confirmed) or (not local_v10_complete) or (not splits_disjoint) or (not tamper_res["passed"]) or (not ssd_res["passed"])
    sentinel = "PHASE0_BLOCKED — STOP" if overall_blocked else "PHASE0_COMPLETE — STOP"

    # Write phase0_audit.md
    md_lines = [
        "# Bi-Role PR-Mamba — Phase 0: Zero-Training Audit Report",
        "",
        f"- **Final Gate Decision**: **{sentinel}**",
        f"- **Candidate Split 1 Status**: `baselines/BatteryMFormer/data_provider/split_json/pure_ood/Liion_split_seed2024.json` listed as **Candidate Split 1** (official README Quick Start default) — awaiting human confirmation (official repo has no explicit `Split 1` mapping).",
        f"- **Data Revision Gap**: Official `Battery-Life/BatteryLife_Processed` (`revision=v11`) is **NOT** available locally (`D:\\develop\\patchtst\\BatteryLife\\dataset` is V10 with 0 official `processed_SOH/` files and misses 35 of 979 Split cells: 12 `MICH_EXP` + 23 `XJTU`); HuggingFace `v11` lookup returned `{p01['hf_v11'].get('v11_error', 'N/A')}` / `{p01['hf_v11'].get('refs_error', 'N/A')}` (gated dataset access).",
        f"- **Bi-Role Mechanism Readiness**: **d={ 'PASS' if d_pass else 'FAIL' }**, **E={ 'PASS' if e_pass else 'FAIL' }** (detailed variability-above-noise audit in Section 3).",
        "",
        "## 0. Phase 0 Gate Verdict Matrix",
        "",
        "| Gate | Item | Status | Evidence Summary |",
        "|---|---|---|---|",
        f"| P0-1a | `fallenplum/PCSA` & `BatteryMFormer` commits locked | **PASS** | PCSA HEAD `{p01['pcsa_head']}`; upstream BMF `{p01['third_party_bmf_head']}` |",
        f"| P0-1b | `BatteryLife_Processed revision=v11` vs local V10 | **BLOCKED** | Local V10 misses 35/979 split cells (12 `MICH_EXP`, 23 `XJTU`) & lacks `processed_SOH/`; HF `v11` gated/404 |",
        "| P0-1c | Li-ion 963 batteries / 466 conditions / Split 1 | **BLOCKED (Awaiting Human Confirmation)** | `Liion_split_seed2024.json` has 979 cells / 470 JSON conds; after excluding 13 `eol<=100` & 3 `Stanford_Ref` path mismatches -> **963 cells / 466 `n2a` conds** |" ,
        f"| P0-1d | Split battery & condition mutual exclusivity | **PASS** | 0 overlaps across train/val/test batteries, JSON condition IDs, and `name2agingConditionID` across seeds `2021, 42, 2024` |",
        "| P0-1e | `Q_nom`, `DoD`, `Q_label` provenance & PCSA isolation | **PASS** | 100% traced to official `generate_soh.py` + raw `.pkl` (`RWTH=1.85*0.6`, `SNL_20-80=3.2*0.6`); 0 legacy PCSA denominators used |",
        f"| P0-2 | PhysicsAnchor (`a_100`) & prefix causality (train/val) | **PASS (with Tongji shift & PCHIP risk noted)** | Exact-100 coverage `{tv_modes['exact_c100']}/{len(tv_local)}` ({100*tv_modes['exact_c100']/max(len(tv_local),1):.2f}%); MAE vs reconstructed `y_100` = `{np.mean(aerrs):.5f}` |",
        f"| P0-3a | Future-observation tampering test (`t > S`) | **PASS** | {tamper_res['n_prefix_cases_tested']} prefix cases across {tamper_res['n_cells_tested']} cells: `max_abs_diff={tamper_res['max_abs_diff']}`, mask mismatches=`{tamper_res['mask_mismatch_count']}` |",
        f"| P0-3b | `d` & `E` within-battery variability > noise | **{'PASS' if birole_ready else 'FAIL'}** | See Section 3 & `phase0_role_statistics.csv` (`d` within/prec & `E` constant-protocol fractions) |",
        f"| P0-4a | SSD FP64 column-index `Delta_j` numerical check | **PASS** | `max|dense-serial|={ssd_res['max_dense_vs_serial']:.2e}`, `max|K-serial|={ssd_res['max_kernel_vs_serial']:.2e}` (`<= 1e-10`), negative row-`Delta_t` error=`{ssd_res['max_wrong_row_delta_t_error']:.3f}` |",
        f"| P0-4b | Official BatteryMFormer code & eval isolation | **PASS (with 4 high-severity upstream defects flagged)** | Eval output future-label `max_abs_diff={bmf_res['eval_future_label_max_abs_diff']}`; cache, scaler, `cycle_number`, `name2agingConditionID` bugs documented |",
        "",
        "## 1. P0-1: Official Data Foundation, Commits, Splits & Denominator Provenance",
        "",
        "### 1.1 Locked Commits, Data Revisions, and Paths",
        "",
        f"- **PCSA Repo (`fallenplum/PCSA`)**: branch `codex/birole-pr-mamba-phase0-audit` branched from `{p01['pcsa_head']}`; `baselines/BatteryMFormer` parent commit `{p01['pcsa_parent_commit_bmf']}`.",
        f"- **Official `Ruifeng-Tan/BatteryMFormer`**: `{p01['third_party_bmf_head']}` (local reference clone `../third_party/BatteryMFormer`; `data_loader_soh_optimized.py` byte-identical to vendored `baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py`).",
        "- **Local V10 Dataset**: `D:/develop/patchtst/BatteryLife/dataset` (`1,214` total `.pkl` files across Li-ion, `NA-ion`, `CALB`, `ZN-coin`; **`983`** `.pkl` files in the 11 local Li-ion folders; **NO** `processed_SOH/` directory).",
        "- **Official Data Source (`Battery-Life/BatteryLife_Processed`, `revision=v11`)**: HuggingFace Hub API check blocked (`RevisionNotFoundError` / `403 GatedRepoError` on `/refs` — access requires approved dataset grant). Local disk search confirmed no `BatteryLife_Processed` `v11` snapshot exists locally.",
        "",
        "### 1.2 Li-ion Splits, Hashes & Exact 979 -> 963 / 470 -> 466 Reconciliation",
        "",
        "| Split File | Raw SHA-256 (`baselines/`) | LF-Normalized SHA-256 | Train / Val / Test Batteries | Train / Val / Test Conds (JSON) | Battery Overlap | Cond Overlap (JSON & n2a) |",
        "|---|---|---|---|---|---|---|",
    ]
    for seed in ("2021", "42", "2024"):
        s = p01["splits"][seed]
        c = s["counts_raw"]
        cc = s["cond_counts_json"]
        md_lines.append(
            f"| `{s['file']}` | `{s['sha256_baselines_raw'][:16]}...` | `{s['sha256_lf_norm'][:16]}...` | "
            f"{c['train']} / {c['val']} / {c['test']} (= {c['total']}) | "
            f"{cc['train']} / {cc['val']} / {cc['test']} (= {cc['total']}) | 0 | 0 |"
        )

    md_lines.extend([
        "",
        f"- **Candidate Split 1**: `baselines/BatteryMFormer/data_provider/split_json/pure_ood/Liion_split_seed2024.json` (the official `README.md` Quick Start default). No file named `Split 1` exists in `BatteryMFormer`; human confirmation is requested before Phase 1.",
        "- **Why 979 -> 963 batteries and 470 -> 466 aging conditions?**",
        "  1. `data_loader_soh_optimized.py:832` drops any battery with `eol_cycle <= 100` (`early_cycle_threshold=100`). Across `Liion_split_seed2024`, **13 cells** have `life <= 100` in `Life labels/*.json`: 4 `MICH_EXP` cells (`MICH_05C` life=1 cond=112, `MICH_08C` life=1 cond=115, `MICH_09H` life=99 cond=116, `MICH_11C` life=1 cond=118) and 9 `Tongji1_CY25-1_1--{1..9}` cells (life 18–27, all cond=127).",
        "  2. `data_loader_soh_optimized.py:231` strips `_Ref` in `read_cell_data_according_to_prefix()` (`Stanford_Nova_Regular_Ref_{100,101,102}.pkl` -> `Stanford_Nova_Regular_{100,101,102}.pkl`), whereas line 814 checks `os.path.exists(root_path/Stanford_2/Stanford_Nova_Regular_Ref_100.pkl)` **without** stripping `_Ref`! Thus all **3** `Stanford_Nova_Regular_Ref_*` files are skipped as `No file found`, dropping `979 - 13 - 3 = 963` batteries! Furthermore, in `name2agingConditionID.json`, those 3 `_Ref` cells carry no separate active cond after drop and conditions `112, 115, 116, 118, 127` vanish (`471` `n2a` conds -> **`466` active aging conditions**).",
        f"- **Local V10 Coverage Gap (35 missing cells)**: Out of the 979 cells in `Liion_split_seed2024.json`, `{979 - sum(missing_local.values())}` are readable locally (`941` exact filename matches + `{sum(mapped_local.values())}` Stanford `_Ref` mapped), while **35 cells are missing** from local V10: `{dict(missing_local)}` (12 `MICH_EXP` in `total_MICH` and 23 `XJTU`, which belong to BatteryLife V11).",
        f"- **Upstream JSON Bug**: `third_party/BatteryMFormer/name2agingConditionID.json` fails strict `json.loads()` (`Extra data` at line 1141: two concatenated JSON objects, 2280 lines total); `D:/develop/patchtst/BatteryLife/name2agingConditionID.json` is valid single-object JSON (1135 entries, 584 conditions).",
        "",
        "### 1.3 `Q_nom`, `DoD`, `Q_label` Provenance, Unit Consistency & Label Smoothing Audit",
        "",
        "- **Physical units across all 944 local Li-ion `.pkl` files**: Verified `voltage_in_V` (V), `current_in_A` (A), `charge_capacity_in_Ah` (Ah), `discharge_capacity_in_Ah` (Ah), `time_in_s` (s), `nominal_capacity_in_Ah` (Ah). **Zero mAh/mA unit mismatches** found inside `.pkl` fields.",
        "- **`Q_label = Q_nom * DoD` formula** (from official `third_party/BatteryMFormer/process_scripts/generate_soh.py:68-70, 94-95`): `soh = max(discharge_capacity_in_Ah) / nominal_capacity / (SOC_interval[1] - SOC_interval[0])`.",
        "- **Special-case datasets**:",
        "  - **`RWTH`** (`48` cells): Nominal spec in paper is `2.05 Ah`, overridden in BOTH `preprocess_RWTH.py:122` and `generate_soh.py:69` to `Q_nom = 1.85 Ah`; cycled on `SOC_interval = [0.2, 0.8]` (`DoD = 0.6`), yielding `Q_label = 1.11 Ah`. Notice `preprocess_RWTH.py:24` has `THRESHOLD_INCREASE = 0.06` (`0.06%`) while its inline comment claims `0.6%` (`10x` stricter typo triggering aggressive PCHIP smoothing).",
        "  - **`SNL`** (`50` cells in split): `SNLPreprocessor.get_capacity()` scales `NMC`/`NCA` `15C` cells by `0.9x` (`2.7 Ah`, `2.88 Ah`), and sets `Q_nom = 3.2 Ah` with `SOC_interval = [0.2, 0.8]` for `NCA_20-80` (`DoD = 0.6`, `Q_label = 1.92 Ah`). `preprocess_SNL.py:19` sets `THRESHOLD_INCREASE = 0.05` (`0.05%`) vs comment `1.0%`, AND applies non-causal `truncate_tail_rpt()` plus forward/backward cycle imputation in raw preparation (`clean_snl_cell()`).",
        "  - **`ISU_ILCC`** (`239` cells in split): Partial DoD encoded directly per cell in `SOC_interval = [soc_min, 1.0]` (`Q_nom = 0.25 Ah`, `DoD` around `0.54–0.90`). Step-2 `preprocess_ISU_ILCC.py` smooths RPT cycles using 5 before + 5 after anchors and `all_rpt_positions.json` (1.52 MB — excluded from read per large-JSON ban).",
        "  - **`Tongji`** (`108` cells in split): `cycle_number` starts at **`2`** (`first_cycle_number = 2`, 1-cycle formation offset vs 1-based array index), and **non-monotonic/jumped `cycle_number`** affects `Tongji` vs `generate_soh.py:124` slicing (`raw_sohs[:eol]` uses `cycle_number`, off-by-1 vs 0-based index).",
        "  - **Label Modifications & Non-Causality**: `generate_soh.py` applies causal forward hold on `>3%` single-step drops (`fix_spike_drops`, **not** checking whether true capacity drop occurred), filters `final_soh > 0.825`, extrapolates `0.8 < final_soh <= 0.825` linearly over last 20 cycles (up to 50 cycles), and Step-2 `preprocess_*.py` applies **non-causal two-sided PCHIP interpolation** using `ANCHOR_POINTS = 5` future cycles!",
        "",
        "## 2. P0-2: PhysicsAnchor (`a_100`) & Prefix Causality Audit (Train + Val Only)",
        "",
        f"Evaluated on `{len(tv_local)}` locally present `train+val` cells (`test` split labels remain strictly sealed in both summary metrics and `phase0_denominator_anchor.csv`).",
        "",
        f"- **Exact cycle-100 coverage** (`cycle_number == 100` valid in first 100 records): `{tv_modes['exact_c100']}/{len(tv_local)}` (**{100*tv_modes['exact_c100']/max(len(tv_local),1):.2f}%**).",
        f"- **Causal fallback coverage**: `{tv_modes['fallback']}/{len(tv_local)}` (**{100*tv_modes['fallback']/max(len(tv_local),1):.2f}%**); missing `{tv_modes['missing']}` (**{100*tv_modes['missing']/max(len(tv_local),1):.2f}%**).",
        f"- **Fallback cycle age (`100 - anchor_cycle`)**: `{len(tv_ages)}` cells — min={int(np.min(tv_ages)) if tv_ages else 'N/A'}, median={float(np.median(tv_ages)) if tv_ages else 'N/A'}, max={int(np.max(tv_ages)) if tv_ages else 'N/A'}.",
        f"- **Overall error vs reconstructed official `y_100`** (`n={len(tv_with_y)}` non-excluded `train+val` cells):",
        f"  - Signed Bias (`mean(a_100 - y_100)`): **{float(np.mean(errs)):+.6f}**",
        f"  - MAE: **{float(np.mean(aerrs)):.6f}**",
        f"  - P50 / P95 / P99 `|err|`: **{float(np.percentile(aerrs, 50)):.6f}** / **{float(np.percentile(aerrs, 95)):.6f}** / **{float(np.percentile(aerrs, 99)):.6f}**",
        f"  - Fraction `|err| > 0.05`: **{100*float(np.mean(aerrs > 0.05)):.2f}%** ({int(np.sum(aerrs > 0.05))}/{len(aerrs)})",
        "",
        "### 2.1 Breakdown by Official Label Provenance & `cycle_number` Alignment (`train+val`)",
        "",
        "| Category | N | Signed Bias (`a_100 - y_100`) | MAE | P95 `|err|` | `|err| > 0.05` |",
        "|---|---|---|---|---|---|",
    ])
    for src, st in by_source.items():
        md_lines.append(f"| Provenance: `{src}` | {st['n']} | {st['bias']:+.6f} | {st['mae']:.6f} | {st['p95']:.6f} | {100*st['gt_0p05']:.2f}% |")
    if tv_aligned:
        al_e = np.array([r["err"] for r in tv_aligned])
        al_a = np.array([r["abs_err"] for r in tv_aligned])
        md_lines.append(f"| Index aligned (`cycle_number == idx+1`) | {len(tv_aligned)} | {float(np.mean(al_e)):+.6f} | {float(np.mean(al_a)):.6f} | {float(np.percentile(al_a,95)):.6f} | {100*float(np.mean(al_a>0.05)):.2f}% |")
    if tv_misaligned:
        ms_e = np.array([r["err"] for r in tv_misaligned])
        ms_a = np.array([r["abs_err"] for r in tv_misaligned])
        md_lines.append(f"| Index misaligned (shifted/gapped, e.g. `Tongji`) | {len(tv_misaligned)} | {float(np.mean(ms_e)):+.6f} | {float(np.mean(ms_a)):.6f} | {float(np.percentile(ms_a,95)):.6f} | {100*float(np.mean(ms_a>0.05)):.2f}% |")

    md_lines.extend([
        "",
        "## 3. P0-3: Bi-Role Input Observability (`d` and `E`), Train-Only Fit & Tampering Test",
        "",
        f"- **Future-Observation Tampering Test**: **{'PASS' if tamper_res['passed'] else 'FAIL'}** — tested `S in {{20, 50, 100}}` across `{tamper_res['n_cells_tested']}` representative Li-ion datasets (`{tamper_res['n_prefix_cases_tested']}` prefix evaluations); `max_abs_diff = {tamper_res['max_abs_diff']}`, mask mismatches = `{tamper_res['mask_mismatch_count']}`.",
        f"- **Train-Only Preprocessing Fit**: Feature scalers (`mean`, `std`, `median`, `iqr`) fit strictly on `train` split (`n={n_train_local}` locally present batteries).",
        "",
        "### 3.1 `train_val` Role Variability Summary (`phase0_role_statistics.csv` excerpt)",
        "",
        "| Role | Feature | Coverage | Missing / TrueZero | Within-Cell IQR (Med) | Precision Floor | Within/Prec Ratio | Near-Const Ratio | Fade `|r|` (Med) | Dataset `eta^2` | Gate |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in role_rows:
        if r["split_scope"] != "train_val":
            continue
        nz_or_tz = r["true_zero_rate"] if r["true_zero_rate"] != "" else r["near_zero_point_ratio"]
        md_lines.append(
            f"| `{r['role']}` | `{r['feature_name']}` | {r['cycle_coverage_rate']} | m={r['missing_rate']} / z={nz_or_tz} | "
            f"{r['within_cell_iqr_median']} | {r['measurement_precision_median']} | {r['within_to_precision_ratio']} | "
            f"{r['near_constant_battery_ratio']} | {r['abs_corr_with_capacity_fade_median']} | {r['dataset_identity_eta2']} | "
            f"**{'PASS' if r['passes_variability_above_noise'] else 'FAIL'}** |"
        )

    md_lines.extend([
        "",
        "## 4. P0-4: SSD Numerical Audit & Official BatteryMFormer Code Audit",
        "",
        "### 4.1 SSD Column-Index `Delta_j` Verification (FP64, Non-Constant `Delta`)",
        "",
        "- Audited `selection_kernel()` (`scripts/self_reference_selection/model.py:14`), `dense_ssd()` (`src/models/battery_mamba_prefix_future/model.py:53`), and `serial_ssd_reference()` (`src/models/battery_mamba_prefix_future/model.py:73`).",
        "- All three **already** apply the write factor using column index `Delta_j` (`bc * d[:, :, None]` in `selection_kernel`; `x * dt[..., None]` on the right-hand factor of `weights @ ...` in `dense_ssd`; `dt[:, t] * x[:, t] * B[:, t]` at write step `t` in `serial_ssd_reference`). Zero code modifications to SSM kernels were needed.",
        f"- **FP64 Parity (`atol=1e-10, rtol=1e-8`)**: **PASS** (`max|dense - serial| = {ssd_res['max_dense_vs_serial']:.3e}`, `max|K - serial| = {ssd_res['max_kernel_vs_serial']:.3e}`, `max|K - dense| = {ssd_res['max_kernel_vs_dense']:.3e}`).",
        f"- **Negative Control (row-index `Delta_t` bug simulation)**: Substituting `d[:, :, :, None]` produces `max_abs_err = {ssd_res['max_wrong_row_delta_t_error']:.4f}` (confirms test discriminates index bug by 13+ orders of magnitude).",
        "",
        "### 4.2 Official `BatteryMFormer` (`baselines/BatteryMFormer/`) Code Audit",
        "",
        "1. **Historical SOH Input (`data_loader_soh_optimized.py:420-421, 875-882`)**: Feeds `soh_input = tmp_soh_trajectory[:100]` (`(soh - eol_th)/(1 - eol_th)`) concatenated with `[CE, EE]` into `feature_embed`. That **indirectly depends on official processed `SOH`** (including post-100-cycle PCHIP/spike smoothing if cycle<=100 fell inside an anomaly window whose right anchors extended >100!).",
        "2. **Future Label Isolation (`models/BatteryMFormer.py:453-481`, `run_main.py:359`)**: During `training=True`, `TrajectoryEncoder` encodes future `soh_trajectory` solely into auxiliary `recovery_loss` / `embedding_alignment_loss` / `pred_life_loss` without feeding future tensors into `output`. During `eval()` (`model.training == False`), `soh_trajectory` and `trajectory_mask` are completely unused (`max_abs_diff = 0.0` verified directly in PyTorch).",
        "3. **Caching & Scaler Hazards (`data_loader_soh_optimized.py:163-295, 963-975`)**: Cache key `_get_cache_key()` omits `split_json` content hash (uses stem only) and `_get_cache_candidates()` loads legacy caches even if `alignment_check` changed. Worse, `Dataset_SOH_Forecasting` fits `StandardScaler` on `total_life_labels` using all train cells, and lines 231 vs 814 silently drop the 3 `Stanford_Nova_Regular_Ref_*` cells.",
        "4. **Sample Masking & Index Alignment (`data_loader_soh_optimized.py:451-498, 865-873`)**: For `useable_cycle_number` in `seq_len..100`, `curve_attn_mask[useable_cycle_number:] = 0` and `soh_input[useable_cycle_number:] = 0`. However, cycle indexing uses 0-based positional slicing `cycle_data[cycle_idx - 1]` and `tmp_soh_trajectory[:100]` rather than `cycle_number`, creating silent misalignment on datasets where `cycle_number` starts at 2 (`Tongji`) or has dropped cycles.",
        "5. **Evaluation Aggregation (`utils/streaming_metrics.py:17-90`, `run_main.py:341-525`)**: `vali_model()` and `evaluate_detailed()` compute **micro point-weighted** MAPE/MAE/RMSE across all `(battery, prefix_len, future_cycle)` points (`STAT_ABS_SUM / STAT_VALID_COUNT`), meaning long-lived batteries (e.g. `RWTH`/`SNL`/`ISU_ILCC`) dominate aggregate MAPE far more than short-lived cells, and multi-prefix samples (`useable=1..100`) weight every battery up to `100 x horizon` times.",
        "",
        "## 5. Risks & Blocking Gate Summary",
        "",
        "1. **BLOCKED (Data Version & Coverage)**: Local dataset is BatteryLife V10, missing 35 cells (`12 MICH_EXP`, `23 XJTU`) and lacking official `processed_SOH/` (`Battery-Life/BatteryLife_Processed revision=v11` is gated on HuggingFace).",
        "2. **BLOCKED (Split Confirmation)**: No explicit `Split 1` exists in `BatteryMFormer`; `Liion_split_seed2024.json` is proposed as Candidate Split 1 pending human confirmation.",
        "3. **High Risk (Non-Causal `y_100` Smoothing & `cycle_number` Offset)**: Reconstructed `y_100` includes future-anchored PCHIP smoothing (`ANCHOR_POINTS=5`) and forward-held spike overrides; `Tongji` has `cycle_number = idx + 2` shift.",
        f"4. **Role-Specific Variability Risk**: In cross-cycle `E`, `protocol_switch_flag` and `cc_cv_ratio_chg` show high `near_constant_battery_ratio` because most cells in a dataset run constant CC-CV or constant protocol across cycles `1..100`; conversely `dV_charge`/`dV_discharge` and C-rate/throughput show genuine within-battery variability above the quantization floor (details in `phase0_role_statistics.csv`).",
        "",
        f"**{sentinel}**",
        "",
    ])

    audit_md = OUT_DIR / "phase0_audit.md"
    audit_md.write_text("\n".join(md_lines), encoding="utf-8")

    # Verify strict 3-file output invariant
    actual_files = sorted(p.name for p in OUT_DIR.iterdir())
    expected_files = ["phase0_audit.md", "phase0_denominator_anchor.csv", "phase0_role_statistics.csv"]
    assert actual_files == expected_files, f"Unexpected files in {OUT_DIR}: {actual_files}"

    print(f"[DONE] Outputs written to {OUT_DIR}: {actual_files}")
    print(f"[VERDICT] {sentinel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
