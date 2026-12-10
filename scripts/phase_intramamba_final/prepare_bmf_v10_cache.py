#!/usr/bin/env python3
"""Phase IntraMamba-Final Stage 3.0: Extract Compact Official BatteryMFormer-Full-V10 Cache (NO TEST).

Faithfully reproduces official Ruifeng-Tan/BatteryMFormer (commit febe174032) preprocessing:
  - Strict SOC-aligned resampling (_soc_based_resample, charge_discharge_length=300 = 150+150)
  - 4 channels [Voltage, Current/Q_nom, Capacity, SOC] + per-cycle CE, EE
  - Real official Qwen3_total.pkl (1024d aging-condition embeddings, 100% 761-cell coverage)
  - Strictly Train_578 + VAL_183 whitelist ONLY (ZERO Test_171 access)
  - V10 SOH labels & valid masks come directly from certified phase6_bundle_notest.pt
"""
from __future__ import annotations

import concurrent.futures
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.phase6.common import DEFAULT_BUNDLE_PATH, compute_ordered_id_sha256, write_strict_json
from scripts.phase6.vrcss_preflight import load_train_val_whitelist

LOCAL_V10_ROOT = Path(r"D:\develop\patchtst\BatteryLife\dataset")
OFFICIAL_QWEN3_PKL = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\BatteryMFormer_official\data_provider\prompt_embeddings\Qwen3_total.pkl"
)
LOCAL_BUNDLE = DEFAULT_BUNDLE_PATH
OUT_NPZ = DEFAULT_BUNDLE_PATH.parent / "bmf_v10_cache_notest.npz"
OUT_RECEIPT = Path(r"d:\develop\patchtst\battery_ai\_eo_ddssm_p1b_preflight\reports\phase_intramamba_final\stage3_bmf_cache_receipt.json")

EARLY_CYCLE_THRESHOLD = 100
CHARGE_DISCHARGE_LEN = 300
NEED_KEYS = ["current_in_A", "voltage_in_V", "charge_capacity_in_Ah", "discharge_capacity_in_Ah", "time_in_s"]


def _sanitize_vector(values: Any, fill_value: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if np.isnan(arr).any() or np.isinf(arr).any():
        return np.nan_to_num(arr, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return arr


def _fast_resample(curve: np.ndarray, target_length: int) -> np.ndarray:
    if len(curve) == 0:
        return np.zeros(target_length, dtype=np.float32)
    curve = _sanitize_vector(curve)
    old_idx = np.linspace(0, len(curve) - 1, len(curve))
    new_idx = np.linspace(0, len(curve) - 1, target_length)
    return _sanitize_vector(np.interp(new_idx, old_idx, curve))


def _soc_based_resample(
    voltage: np.ndarray,
    current: np.ndarray,
    capacity: np.ndarray,
    soc: np.ndarray,
    target_length: int,
    is_charge: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(soc) == 0 or len(voltage) == 0:
        z = np.zeros(target_length, dtype=np.float32)
        return z, z, z, z

    voltage = _sanitize_vector(voltage)
    current = _sanitize_vector(current)
    capacity = _sanitize_vector(capacity)
    soc = _sanitize_vector(soc)

    soc_mono = np.maximum.accumulate(soc) if is_charge else np.minimum.accumulate(soc)
    ds = np.diff(soc_mono)
    valid = np.concatenate([[True], ds > 1e-8]) if is_charge else np.concatenate([[True], ds < -1e-8])

    if int(valid.sum()) < 2:
        return (
            _fast_resample(voltage, target_length),
            _fast_resample(current, target_length),
            _fast_resample(capacity, target_length),
            _fast_resample(soc, target_length),
        )

    soc_valid = soc_mono[valid]
    v_valid = voltage[valid]
    i_valid = current[valid]
    c_valid = capacity[valid]

    soc_min, soc_max = float(soc_valid.min()), float(soc_valid.max())
    if is_charge:
        target_soc = np.linspace(soc_min, soc_max, target_length, dtype=np.float32)
        x = soc_valid
        v = np.interp(target_soc, x, v_valid)
        i = np.interp(target_soc, x, i_valid)
        c = np.interp(target_soc, x, c_valid)
        s = target_soc
    else:
        target_soc = np.linspace(soc_max, soc_min, target_length, dtype=np.float32)
        x = soc_valid[::-1]
        v = np.interp(target_soc[::-1], x, v_valid[::-1])[::-1]
        i = np.interp(target_soc[::-1], x, i_valid[::-1])[::-1]
        c = np.interp(target_soc[::-1], x, c_valid[::-1])[::-1]
        s = target_soc

    return _sanitize_vector(v), _sanitize_vector(i), _sanitize_vector(c), _sanitize_vector(s)


def _locate_pkl(file_name: str) -> Path:
    prefix = file_name.split("_")[0]
    if prefix.startswith("MATR"):
        return LOCAL_V10_ROOT / "MATR" / file_name
    if prefix.startswith("HUST"):
        return LOCAL_V10_ROOT / "HUST" / file_name
    if prefix.startswith("SNL"):
        return LOCAL_V10_ROOT / "SNL" / file_name
    if prefix.startswith("CALCE"):
        return LOCAL_V10_ROOT / "CALCE" / file_name
    if prefix.startswith("HNEI"):
        return LOCAL_V10_ROOT / "HNEI" / file_name
    if prefix.startswith("MICH"):
        return LOCAL_V10_ROOT / "total_MICH" / file_name
    if prefix.startswith("OX"):
        return LOCAL_V10_ROOT / "OX" / file_name
    if prefix.startswith("RWTH"):
        return LOCAL_V10_ROOT / "RWTH" / file_name
    if prefix.startswith("UL-PUR"):
        return LOCAL_V10_ROOT / "UL_PUR" / file_name
    if prefix.startswith("SMICH"):
        return LOCAL_V10_ROOT / "MICH_EXP" / file_name[1:]
    if prefix.startswith("BIT2"):
        return LOCAL_V10_ROOT / "BIT2" / file_name
    if prefix.startswith("Tongji"):
        return LOCAL_V10_ROOT / "Tongji" / file_name
    if prefix.startswith("Stanford"):
        return LOCAL_V10_ROOT / "Stanford_2" / file_name.replace("_Ref", "")
    if prefix.startswith("ISU-ILCC"):
        return LOCAL_V10_ROOT / "ISU_ILCC" / file_name
    if prefix.startswith("XJTU"):
        return LOCAL_V10_ROOT / "XJTU" / file_name
    raise ValueError(f"Unknown prefix {prefix} for {file_name}")


def _extract_cell_curves(file_name: str, data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact replica of official Dataset_SOH_Forecasting._prepare_charge_discharge_curves."""
    cycle_data = data["cycle_data"]
    nominal_capacity = float(data["nominal_capacity_in_Ah"])
    assert np.isfinite(nominal_capacity) and nominal_capacity > 0.0, f"Bad Q_nom for {file_name}"
    start_soc, end_soc = float(data["SOC_interval"][0]), float(data["SOC_interval"][1])
    soc_range = float(end_soc - start_soc)
    prefix = file_name.split("_")[0]
    half_len = CHARGE_DISCHARGE_LEN // 2

    curves = np.zeros((EARLY_CYCLE_THRESHOLD, 4, CHARGE_DISCHARGE_LEN), dtype=np.float32)
    ces = np.zeros(EARLY_CYCLE_THRESHOLD, dtype=np.float32)
    ees = np.zeros(EARLY_CYCLE_THRESHOLD, dtype=np.float32)
    valid_cycle_num = len(cycle_data)

    for cycle_idx in range(1, EARLY_CYCLE_THRESHOLD + 1):
        if cycle_idx >= valid_cycle_num:
            continue
        cycle = cycle_data[cycle_idx - 1]
        cycle_df = pd.DataFrame({k: cycle[k] for k in NEED_KEYS})
        cycle_df.loc[cycle_df["charge_capacity_in_Ah"] < 0] = np.nan
        cycle_df.loc[cycle_df["discharge_capacity_in_Ah"] < 0] = np.nan
        cycle_df.bfill(inplace=True)
        cycle_df.ffill(inplace=True)

        time_in_h_records = _sanitize_vector(cycle_df["time_in_s"]) / 3600.0
        voltage = _sanitize_vector(cycle_df["voltage_in_V"])
        current = _sanitize_vector(cycle_df["current_in_A"])
        charge_cap = _sanitize_vector(cycle_df["charge_capacity_in_Ah"])
        discharge_cap = _sanitize_vector(cycle_df["discharge_capacity_in_Ah"])

        current_c_rate = current / nominal_capacity
        cutoff_charge = np.nonzero(current_c_rate >= 0.01)[0]
        cutoff_discharge = np.nonzero(current_c_rate <= -0.01)[0]
        if cutoff_charge.size == 0 or cutoff_discharge.size == 0:
            continue

        if "MATR_b1c18" in file_name:
            charge_end_index = int(cutoff_discharge[0]) - 1
        else:
            charge_end_index = int(cutoff_charge[-1])
        discharge_end_index = int(cutoff_discharge[-1])

        if prefix == "RWTH":
            v_dis, c_dis, i_dis, t_dis = voltage[:discharge_end_index], discharge_cap[:discharge_end_index], current[:discharge_end_index], time_in_h_records[:discharge_end_index]
            v_chg, c_chg, i_chg, t_chg = voltage[discharge_end_index:], charge_cap[discharge_end_index:], current[discharge_end_index:], time_in_h_records[discharge_end_index:]
            valid_chg = np.abs(i_chg / nominal_capacity) > 0.01
            v_chg, c_chg, i_chg, t_chg = v_chg[valid_chg], c_chg[valid_chg], i_chg[valid_chg], t_chg[valid_chg]
        else:
            v_dis, c_dis, i_dis, t_dis = voltage[charge_end_index:], discharge_cap[charge_end_index:], current[charge_end_index:], time_in_h_records[charge_end_index:]
            valid_dis = np.abs(i_dis / nominal_capacity) > 0.01
            v_dis, c_dis, i_dis, t_dis = v_dis[valid_dis], c_dis[valid_dis], i_dis[valid_dis], t_dis[valid_dis]
            v_chg, c_chg, i_chg, t_chg = voltage[:charge_end_index], charge_cap[:charge_end_index], current[:charge_end_index], time_in_h_records[:charge_end_index]

        e_dis = float(np.trapz(v_dis * np.abs(i_dis), t_dis)) if t_dis.size > 1 else 0.0
        e_chg = float(np.trapz(v_chg * np.abs(i_chg), t_chg)) if t_chg.size > 1 else 1e-6
        EE = float(e_dis / max(e_chg, 1e-6))
        CE = float(np.max(c_dis) / max(float(np.max(c_chg)), 1e-6)) if len(c_dis) > 0 and len(c_chg) > 0 else 0.0

        if len(c_chg) > 0:
            c_chg_delta = float(max(float(c_chg.max() - c_chg.min()), 1e-6))
            soc_chg = start_soc + ((c_chg - c_chg[0]) / c_chg_delta) * soc_range
        else:
            soc_chg = np.array([], dtype=np.float32)

        if len(c_dis) > 0:
            c_dis_delta = float(max(float(c_dis.max() - c_dis.min()), 1e-6))
            soc_dis = end_soc - ((c_dis - c_dis[0]) / c_dis_delta) * soc_range
        else:
            soc_dis = np.array([], dtype=np.float32)

        chg_v, chg_i, chg_c, chg_s = _soc_based_resample(v_chg, i_chg, c_chg, soc_chg, half_len, is_charge=True)
        dis_v, dis_i, dis_c, dis_s = _soc_based_resample(v_dis, i_dis, c_dis, soc_dis, half_len, is_charge=False)

        v_cat = _sanitize_vector(np.concatenate([chg_v, dis_v]))
        i_cat = _sanitize_vector(np.concatenate([chg_i, dis_i])) / nominal_capacity
        c_cat = _sanitize_vector(np.concatenate([chg_c, dis_c]))
        s_cat = _sanitize_vector(np.concatenate([chg_s, dis_s]))

        curves[cycle_idx - 1] = _sanitize_vector(np.stack([v_cat, i_cat, c_cat, s_cat], axis=0))
        ces[cycle_idx - 1] = CE
        ees[cycle_idx - 1] = EE

    return curves, ces, ees, valid_cycle_num


def _worker_extract_one(item: Tuple[str, str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fn, pkl_str = item
    with open(pkl_str, "rb") as f:
        data = pickle.load(f)
    cv, ce, ee, vc = _extract_cell_curves(fn, data)
    return np.clip(cv, -65000.0, 65000.0).astype(np.float16), ce, ee, vc


def _process_split(file_names: List[str], pkl_map: Dict[str, Path], qwen_map: Dict[str, np.ndarray], tag: str) -> Dict[str, np.ndarray]:
    N = len(file_names)
    curves = np.zeros((N, EARLY_CYCLE_THRESHOLD, 4, CHARGE_DISCHARGE_LEN), dtype=np.float16)
    ces = np.zeros((N, EARLY_CYCLE_THRESHOLD), dtype=np.float32)
    ees = np.zeros((N, EARLY_CYCLE_THRESHOLD), dtype=np.float32)
    qwen = np.zeros((N, 1, 1024), dtype=np.float32)
    valid_cyc = np.zeros(N, dtype=np.int32)

    tasks: List[Tuple[str, str]] = []
    for i, fn in enumerate(file_names):
        assert fn in qwen_map, f"Missing Qwen3 embedding for {fn}"
        assert fn in pkl_map, f"Missing whitelist PKL for {fn}"
        qwen[i] = np.asarray(qwen_map[fn], dtype=np.float32).reshape(1, 1024)
        tasks.append((fn, str(pkl_map[fn])))

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for i, (cv, ce, ee, vc) in enumerate(ex.map(_worker_extract_one, tasks, chunksize=8)):
            curves[i] = cv
            ces[i] = ce
            ees[i] = ee
            valid_cyc[i] = vc
            if (i + 1) % 100 == 0 or (i + 1) == N:
                print(f"  [{tag}] {i + 1}/{N} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return {
        "curves": curves,
        "ce": ces,
        "ee": ees,
        "qwen3": qwen,
        "valid_cycle_num": valid_cyc,
    }


def main() -> None:
    t0 = time.perf_counter()
    bundle = torch.load(LOCAL_BUNDLE, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_files = list(bundle["train"]["file_name"])
    va_files = list(bundle["val"]["file_name"])
    tr_sha = compute_ordered_id_sha256(tr_files)
    va_sha = compute_ordered_id_sha256(va_files)

    wl = load_train_val_whitelist()
    pkl_map = {fn: Path(info["pkl_path"]) for (_sp, fn), info in wl.items()}
    print(f"Loaded whitelist PKL map: {len(pkl_map)} cells (test_accessed=False)")

    with open(OFFICIAL_QWEN3_PKL, "rb") as f:
        qwen_map = pickle.load(f)
    print(f"Loaded official Qwen3_total.pkl: {len(qwen_map)} entries")

    tr_d = _process_split(tr_files, pkl_map, qwen_map, "Train_578")
    va_d = _process_split(va_files, pkl_map, qwen_map, "VAL_183")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        test_accessed=np.array([False]),
        train_ordered_id_sha256=np.array([tr_sha]),
        val_ordered_id_sha256=np.array([va_sha]),
        train_curves=tr_d["curves"],
        train_ce=tr_d["ce"],
        train_ee=tr_d["ee"],
        train_qwen3=tr_d["qwen3"],
        train_valid_cycle_num=tr_d["valid_cycle_num"],
        val_curves=va_d["curves"],
        val_ce=va_d["ce"],
        val_ee=va_d["ee"],
        val_qwen3=va_d["qwen3"],
        val_valid_cycle_num=va_d["valid_cycle_num"],
    )
    OUT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json(
        OUT_RECEIPT,
        {
            "test_accessed": False,
            "official_repo": "https://github.com/Ruifeng-Tan/BatteryMFormer",
            "official_commit": "febe174032ad4861fa057b9af23f5bcee8a8fb77",
            "qwen3_source": "official data_provider/prompt_embeddings/Qwen3_total.pkl",
            "qwen3_coverage_train": f"{len(tr_files)}/{len(tr_files)}",
            "qwen3_coverage_val": f"{len(va_files)}/{len(va_files)}",
            "train_ordered_id_sha256": tr_sha,
            "val_ordered_id_sha256": va_sha,
            "cache_size_mb": round(OUT_NPZ.stat().st_size / (1024.0 ** 2), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
    )
    print(f"[DONE] Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / (1024**2):.1f} MB) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
