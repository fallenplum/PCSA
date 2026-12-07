"""Causal Train+Val Metadata, Real IR Extractor & Frozen Phase 3-0 Feature Cache Builder.

Strict guardrails:
  - Sealed test set: NEVER opens or accesses any test cell (`test_accessed = False`).
  - Strict causality: ONLY reads cycles with 1 <= cycle_number <= 100 from raw .pkl files.
  - Zero fake IR: ONLY uses genuine finite positive `internal_resistance_in_ohm`.
"""
from __future__ import annotations

import csv
import math
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import LOCAL_V10_ROOT, MANIFEST_PATH, PREFIX_LEN
from scripts.phase3_1.decoders import FrozenPhase30Extractor
from scripts.phaseband_mamba_phase2b.data_fast import slice_phase2b_prefix_batch

RAW_META_IR_CACHE = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
OUT_DIR = REPO_ROOT / "reports" / "phase3x"


def canonicalize_cathode(raw: Any) -> str:
    s = str(raw or "").strip()
    low = s.lower()
    if "lifepo4" in low or low == "lfp":
        return "LFP"
    if "licoo2" in low or low == "lco":
        return "LCO"
    if "nca" in low or "lini0.8co0.15al0.05o2" in low:
        return "NCA"
    if "lini0.5mn0.3co0.2o2" in low or "nmc532" in low:
        return "NMC532"
    if "nmc111" in low:
        return "NMC111"
    if "nmc" in low:
        return "NMC"
    return s or "UNKNOWN"


def canonicalize_anode(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if "si" in s and "graphite" in s:
        return "graphite_si"
    if "graphite" in s:
        return "graphite"
    return s or "unknown"


def _extract_pkl_meta_ir(row: Dict[str, str]) -> Dict[str, Any]:
    """Top-level picklable worker extracting strictly causal (<=100) metadata & measured IR."""
    fn = row["file_name"]
    split = row["split"]
    assert split in ("train", "val"), f"Refusing non-train/val split: {split}"
    pkl_path = LOCAL_V10_ROOT / row["pkl_rel_path"]
    with pkl_path.open("rb") as f:
        bdata = pickle.load(f)

    cath_raw = str(bdata.get("cathode_material") or "").strip()
    anod_raw = str(bdata.get("anode_material") or "").strip()
    ff_clean = str(bdata.get("form_factor") or "").strip()
    nom_q = float(bdata.get("nominal_capacity_in_Ah") or 0.0)
    q_nom_used = 1.85 if "RWTH" in fn else nom_q
    vmin = float(bdata.get("min_voltage_limit_in_V") or 0.0)
    vmax = float(bdata.get("max_voltage_limit_in_V") or 0.0)
    soc_int = bdata.get("SOC_interval") or (0.0, 1.0)
    dod = float(soc_int[1]) - float(soc_int[0])

    ir_slot = np.full((PREFIX_LEN,), np.nan, dtype=np.float32)
    ir_mask = np.zeros((PREFIX_LEN,), dtype=bool)
    temps_le100: List[float] = []

    for cyc in bdata.get("cycle_data", []):
        cn_raw = cyc.get("cycle_number")
        if cn_raw is None:
            continue
        cn = int(cn_raw)
        if not (1 <= cn <= PREFIX_LEN):
            continue
        slot = cn - 1

        ir_val = cyc.get("internal_resistance_in_ohm")
        if ir_val is not None:
            try:
                vf = float(ir_val)
                if math.isfinite(vf) and vf > 0.0 and not ir_mask[slot]:
                    ir_slot[slot] = np.float32(vf)
                    ir_mask[slot] = True
            except (TypeError, ValueError):
                pass

        t_arr = cyc.get("temperature_in_C")
        if t_arr is not None:
            t_np = np.asarray(t_arr, dtype=np.float64)
            t_fin = t_np[np.isfinite(t_np)]
            if t_fin.size > 0:
                temps_le100.append(float(np.median(t_fin)))

    temp_med = float(np.median(temps_le100)) if temps_le100 else float("nan")
    n_valid_ir = int(ir_mask.sum())

    del bdata
    return {
        "file_name": fn,
        "dataset": row["dataset"],
        "subdataset": row["subdataset"],
        "split": split,
        "aging_condition_id": int(row["aging_condition_id"]),
        "cathode_raw": cath_raw,
        "cathode_canon": canonicalize_cathode(cath_raw),
        "anode_raw": anod_raw,
        "anode_canon": canonicalize_anode(anod_raw),
        "form_factor": ff_clean,
        "nom_q_ah": q_nom_used,
        "vmin_v": vmin,
        "vmax_v": vmax,
        "dod": dod,
        "temp_med_c_le100": temp_med,
        "ir_slot_100": ir_slot,
        "ir_valid_mask_100": ir_mask,
        "n_valid_ir_le100": n_valid_ir,
        "ir_available": bool(n_valid_ir >= 2),
    }


def _pack_split_meta(records: List[Dict[str, Any]], expected_names: List[str]) -> Dict[str, Any]:
    by_fn = {r["file_name"]: r for r in records}
    ordered = [by_fn[fn] for fn in expected_names]
    return {
        "file_name": [r["file_name"] for r in ordered],
        "dataset": [r["dataset"] for r in ordered],
        "subdataset": [r["subdataset"] for r in ordered],
        "split": [r["split"] for r in ordered],
        "aging_condition_id": np.array([r["aging_condition_id"] for r in ordered], dtype=np.int64),
        "cathode_canon": [r["cathode_canon"] for r in ordered],
        "anode_canon": [r["anode_canon"] for r in ordered],
        "form_factor": [r["form_factor"] for r in ordered],
        "nom_q_ah": np.array([r["nom_q_ah"] for r in ordered], dtype=np.float64),
        "vmin_v": np.array([r["vmin_v"] for r in ordered], dtype=np.float64),
        "vmax_v": np.array([r["vmax_v"] for r in ordered], dtype=np.float64),
        "dod": np.array([r["dod"] for r in ordered], dtype=np.float64),
        "temp_med_c_le100": np.array([r["temp_med_c_le100"] for r in ordered], dtype=np.float64),
        "ir_slot_100": torch.from_numpy(np.stack([r["ir_slot_100"] for r in ordered], axis=0)),
        "ir_valid_mask_100": torch.from_numpy(np.stack([r["ir_valid_mask_100"] for r in ordered], axis=0)),
        "n_valid_ir_le100": np.array([r["n_valid_ir_le100"] for r in ordered], dtype=np.int64),
        "ir_available": np.array([r["ir_available"] for r in ordered], dtype=bool),
    }


def load_or_build_raw_meta_ir_cache(
    p2b_cpu: Dict[str, Any],
    *,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Load or build causal metadata + measured IR cache aligned strictly to p2b_cpu train/val."""
    if RAW_META_IR_CACHE.is_file() and not force_rebuild:
        cached = torch.load(RAW_META_IR_CACHE, map_location="cpu", weights_only=False)
        if (
            cached.get("test_accessed") is False
            and cached["train"]["file_name"] == list(p2b_cpu["train"]["file_name"])
            and cached["val"]["file_name"] == list(p2b_cpu["val"]["file_name"])
        ):
            return cached

    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["eligible_for_phase1"] == "True" and r["split"] in ("train", "val")
        ]
    assert all(r["split"] in ("train", "val") for r in rows)
    assert len(rows) == len(p2b_cpu["train"]["file_name"]) + len(p2b_cpu["val"]["file_name"])

    with ProcessPoolExecutor(max_workers=8) as ex:
        recs = list(ex.map(_extract_pkl_meta_ir, rows, chunksize=8))

    tr_recs = [r for r in recs if r["split"] == "train"]
    va_recs = [r for r in recs if r["split"] == "val"]
    out = {
        "train": _pack_split_meta(tr_recs, list(p2b_cpu["train"]["file_name"])),
        "val": _pack_split_meta(va_recs, list(p2b_cpu["val"]["file_name"])),
        "test_accessed": False,
    }
    RAW_META_IR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, RAW_META_IR_CACHE)
    return out


def write_ir_audit_csv(raw_meta: Dict[str, Any], out_path: Path | None = None) -> List[Dict[str, Any]]:
    """Summarize genuine measured internal_resistance_in_ohm coverage per (split, dataset)."""
    rows: List[Dict[str, Any]] = []
    for sp in ("train", "val"):
        sd = raw_meta[sp]
        ds_arr = np.asarray(sd["dataset"])
        n_ir = sd["n_valid_ir_le100"]
        ir_av = sd["ir_available"]
        ir_vals = sd["ir_slot_100"].numpy()
        ir_mask = sd["ir_valid_mask_100"].numpy()

        for ds in sorted(set(sd["dataset"])):
            sel = ds_arr == ds
            n_cells = int(sel.sum())
            n_any = int((n_ir[sel] >= 1).sum())
            n_ge2 = int(ir_av[sel].sum())
            cov_pct = 100.0 * n_ge2 / max(n_cells, 1)
            vals = ir_vals[sel][ir_mask[sel]]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size > 0:
                med = float(np.median(vals))
                iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
            else:
                med = float("nan")
                iqr = float("nan")
            rows.append({
                "split": sp,
                "dataset": ds,
                "n_cells": n_cells,
                "n_cells_any_ir_le100": n_any,
                "n_cells_ge2_ir_le100": n_ge2,
                "ir_coverage_pct": round(cov_pct, 2),
                "ir_median_ohm": round(med, 6) if math.isfinite(med) else float("nan"),
                "ir_iqr_ohm": round(iqr, 6) if math.isfinite(iqr) else float("nan"),
            })

    dest = out_path or (OUT_DIR / "x3_ir_audit.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def load_or_build_frozen_feats(
    seed: int,
    p2b_cpu: Dict[str, Any],
    device: torch.device | None = None,
    *,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Load or build frozen Phase 3-0 [val(183,100,131), train_s100(578,131)] feature cache."""
    cache_path = REPO_ROOT / ".cache" / f"phase3x_frozen_feats_seed{seed}.pt"
    if cache_path.is_file() and not force_rebuild:
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("test_accessed") is False and cached.get("seed") == seed:
            return cached

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = FrozenPhase30Extractor(seed=seed, device=dev)

    # Full validation 183 x 100 multi-prefix cache
    va_cache_dev = extractor.extract_split_cache(p2b_cpu["val"], p2b_cpu["scalers"], batch_size=128)
    val_feat = va_cache_dev["feat"].detach().cpu()
    val_hat = va_cache_dev["hat_a_S"].detach().cpu()

    # Train S=100 cache ONLY (578 samples) for X3 & X4
    n_tr = len(p2b_cpu["train"]["file_name"])
    tr_feat_s100 = torch.empty((n_tr, 131), dtype=torch.float32)
    tr_hat_s100 = torch.empty((n_tr,), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, n_tr, 128):
            end = min(start + 128, n_tr)
            b_idx = torch.arange(start, end, dtype=torch.long)
            b_s = torch.full((end - start,), PREFIX_LEN, dtype=torch.long)
            batch = slice_phase2b_prefix_batch(p2b_cpu["train"], b_idx, b_s, p2b_cpu["scalers"], include_b0=False)
            for k, v in list(batch.items()):
                if isinstance(v, torch.Tensor) and v.device != dev:
                    batch[k] = v.to(dev)
            z_p, m_e = extractor.model.encode_frozen_trunk(batch)
            hat_a, _ = extractor.model.anchor_cal(
                z_p, m_e, batch["physics_anchor"], batch["anchor_valid"], batch["anchor_age"], batch["cutoff_s"]
            )
            feat = torch.cat([
                z_p,
                m_e,
                (batch["anchor_age"].float() / 100.0)[:, None],
                (batch["cutoff_s"].float() / 100.0)[:, None],
                hat_a[:, None],
            ], dim=-1)
            tr_feat_s100[start:end] = feat.detach().cpu()
            tr_hat_s100[start:end] = hat_a.detach().cpu()

    assert extractor.model.encoder_state_sha256() == extractor.encoder_sha256
    assert extractor.model.anchor_state_sha256() == extractor.anchor_sha256

    out = {
        "seed": seed,
        "test_accessed": False,
        "encoder_sha256": extractor.encoder_sha256,
        "anchor_sha256": extractor.anchor_sha256,
        "val_feat": val_feat,
        "val_hat_a_S": val_hat,
        "train_feat_s100": tr_feat_s100,
        "train_hat_a_100": tr_hat_s100,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_path)
    return out


if __name__ == "__main__":
    from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

    p2b = prepare_phase2b_data(device=None, include_b0=True)
    assert p2b["test_accessed"] is False
    rm = load_or_build_raw_meta_ir_cache(p2b)
    ir_rows = write_ir_audit_csv(rm)
    for row in ir_rows:
        if row["n_cells_any_ir_le100"] > 0 or row["split"] == "val":
            print(row)
    for sd in (42, 2024):
        ff = load_or_build_frozen_feats(sd, p2b)
        print(f"seed={sd} val_feat={tuple(ff['val_feat'].shape)} train_s100={tuple(ff['train_feat_s100'].shape)} test_accessed={ff['test_accessed']}")
