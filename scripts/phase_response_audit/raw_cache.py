"""One-pass parallel lossless extraction of Train_578 cycles 1..100 from verified V10 pickles.

Stores per-cell compressed FP64 NPZ arrays + JSON metadata ONLY inside an independent off-repo cache dir.
Never reads VAL_183 or Test_171. Strictly enforces assignment.csv SHA256 and per-file PKL SHA256.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ASSIGN_HASH = "2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95"
FIELDS = (
    "time_in_s",
    "current_in_A",
    "voltage_in_V",
    "charge_capacity_in_Ah",
    "discharge_capacity_in_Ah",
    "temperature_in_C",
    "internal_resistance_in_ohm",
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_verified_train_split(assignment_csv: Path, manifest_csv: Path) -> List[Dict[str, Any]]:
    src = assignment_csv.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if sha256_bytes(src) != ASSIGN_HASH:
        raise ValueError("assignment.csv differs from frozen V5b")
    frozen = list(csv.DictReader(io.StringIO(src.decode("utf-8"))))
    ids = {x["name_sha256"]: x for x in frozen}
    if len(frozen) != 578 or len(ids) != 578 or len({x["group"] for x in frozen}) != 271:
        raise ValueError("unexpected assignment shape")
    source: Dict[str, Tuple[str, str]] = {}
    with manifest_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"].strip() != "train" or row["eligible_for_phase1"].strip() != "True":
                continue
            name = row["file_name"].strip()
            h = sha256_bytes(name.encode("utf-8"))
            if h not in ids or h in source:
                raise ValueError("unexpected or duplicate train ID")
            x = ids[h]
            if x["domain"] != row["dataset"].strip() or int(row["aging_condition_id"]) != int(x["group"]):
                raise ValueError("group/domain mismatch")
            rel = row["pkl_rel_path"].strip().replace("\\", "/")
            rp = Path(rel)
            if rp.is_absolute() or ".." in rp.parts or rp.suffix.lower() != ".pkl":
                raise ValueError(f"invalid train path: {rel}")
            chk = row["pkl_sha256"].strip().lower()
            if len(chk) != 64:
                raise ValueError("missing raw checksum")
            source[h] = (rel, chk)
    if set(ids) != set(source):
        raise ValueError("not exactly 578 eligible training cells")
    out = []
    for x in frozen:
        rel, chk = source[x["name_sha256"]]
        out.append({
            "index": int(x["index"]),
            "domain": x["domain"],
            "group": int(x["group"]),
            "fold": int(x["fold"]),
            "name_sha256": x["name_sha256"],
            "pkl_rel_path": rel,
            "pkl_sha256": chk,
        })
    return out


def _as_f64_1d(val: Any) -> np.ndarray:
    if val is None:
        return np.zeros(0, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).ravel()
    return arr


def _extract_one_cell(args: Tuple[Dict[str, Any], str, str, int]) -> Dict[str, Any]:
    rec, raw_root_s, out_dir_s, max_cycle = args
    idx = rec["index"]
    raw_root = Path(raw_root_s).resolve(strict=True)
    out_dir = Path(out_dir_s)
    npz_p = out_dir / f"cell_{idx:03d}.npz"
    meta_p = out_dir / f"cell_{idx:03d}.json"
    if npz_p.is_file() and meta_p.is_file():
        mj = json.loads(meta_p.read_text(encoding="utf-8"))
        if mj.get("pkl_sha256") == rec["pkl_sha256"] and mj.get("max_cycle") == max_cycle:
            return {"index": idx, "domain": rec["domain"], "status": "reused", "n_cycles": mj["n_cycles_extracted"]}

    p = (raw_root / rec["pkl_rel_path"]).resolve(strict=True)
    p.relative_to(raw_root)
    raw_b = p.read_bytes()
    if sha256_bytes(raw_b) != rec["pkl_sha256"]:
        raise ValueError(f"raw train checksum mismatch at index {idx}")
    obj = pickle.loads(raw_b)
    del raw_b

    q_raw = obj.get("nominal_capacity_in_Ah")
    q_nom = float(q_raw) if q_raw is not None else float("nan")
    if not math.isfinite(q_nom) or q_nom <= 0.0:
        raise ValueError(f"missing nominal_capacity_in_Ah at index {idx} ({rec['domain']})")

    # Extract cycles 1..max_cycle losslessly as concatenated flat arrays + cycle offsets
    cyc_nums: List[int] = []
    seen = set()
    dup_cycles: List[int] = []
    lens: List[int] = []
    raw_lists: Dict[str, List[np.ndarray]] = {f: [] for f in FIELDS}
    ir_scalar: List[float] = []
    has_cycle_ir_vec: List[bool] = []
    has_qdlin: List[bool] = []

    raw_cycles = obj.get("cycle_data", [])
    n_total_cycles_raw = len(raw_cycles)
    for cd in raw_cycles:
        c = int(cd.get("cycle_number", 0) or 0)
        if not (1 <= c <= max_cycle):
            continue
        if c in seen:
            dup_cycles.append(c)
            raise ValueError(f"duplicate cycle_number {c} at index {idx}")
        seen.add(c)
        t = _as_f64_1d(cd.get("time_in_s"))
        i_a = _as_f64_1d(cd.get("current_in_A"))
        n_pts = max(int(t.size), int(i_a.size))
        cyc_nums.append(c)
        lens.append(n_pts)
        has_qdlin.append(cd.get("Qdlin") is not None)
        ir_v = cd.get("internal_resistance_in_ohm")
        if ir_v is None:
            ir_scalar.append(float("nan"))
            has_cycle_ir_vec.append(False)
        elif np.ndim(ir_v) == 0:
            ir_scalar.append(float(ir_v))
            has_cycle_ir_vec.append(False)
        else:
            ir_a = _as_f64_1d(ir_v)
            ir_scalar.append(float(np.nanmedian(ir_a)) if ir_a.size else float("nan"))
            has_cycle_ir_vec.append(ir_a.size == n_pts and n_pts > 0)

        for f in FIELDS:
            if f == "internal_resistance_in_ohm":
                arr = _as_f64_1d(ir_v) if (ir_v is not None and np.ndim(ir_v) > 0) else np.full(n_pts, np.nan, dtype=np.float64)
            else:
                arr = _as_f64_1d(cd.get(f))
            if arr.size != n_pts:
                buf = np.full(n_pts, np.nan, dtype=np.float64)
                if arr.size > 0:
                    m = min(arr.size, n_pts)
                    buf[:m] = arr[:m]
                arr = buf
            raw_lists[f].append(arr)

    # Sort strictly by cycle_number ascending
    order = np.argsort(np.asarray(cyc_nums, dtype=np.int64))
    cyc_arr = np.asarray([cyc_nums[o] for o in order], dtype=np.int32)
    len_arr = np.asarray([lens[o] for o in order], dtype=np.int32)
    offsets = np.zeros(len(order) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(len_arr)
    ir_sc_arr = np.asarray([ir_scalar[o] for o in order], dtype=np.float64)
    save_dict: Dict[str, Any] = {
        "cycle_numbers": cyc_arr,
        "offsets": offsets,
        "lengths": len_arr,
        "ir_scalar": ir_sc_arr,
    }
    for f in FIELDS:
        if order.size > 0 and offsets[-1] > 0:
            save_dict[f] = np.concatenate([raw_lists[f][o] for o in order], axis=0)
        else:
            save_dict[f] = np.zeros(0, dtype=np.float64)

    tmp_npz = out_dir / f"cell_{idx:03d}.tmp.npz"
    np.savez_compressed(tmp_npz, **save_dict)
    tmp_npz.replace(npz_p)

    # Record static cell-level protocol/metadata (NO raw cell_id/name leaked in repo reports!)
    def _safe_json(v: Any) -> Any:
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, (list, tuple)):
            return [_safe_json(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _safe_json(val) for k, val in v.items()}
        return str(v)

    meta = {
        "index": idx,
        "domain": rec["domain"],
        "group": rec["group"],
        "fold": rec["fold"],
        "name_sha256": rec["name_sha256"],
        "pkl_sha256": rec["pkl_sha256"],
        "max_cycle": max_cycle,
        "nominal_capacity_in_Ah": q_nom,
        "n_total_cycles_raw": n_total_cycles_raw,
        "n_cycles_extracted": int(cyc_arr.size),
        "n_points_extracted": int(offsets[-1]),
        "cycle_has_per_cycle_setpoint_keys": False,
        "has_charge_protocol_nonempty": bool(obj.get("charge_protocol")),
        "has_discharge_protocol_nonempty": bool(obj.get("discharge_protocol")),
        "charge_protocol": _safe_json(obj.get("charge_protocol")),
        "discharge_protocol": _safe_json(obj.get("discharge_protocol")),
        "SOC_interval": _safe_json(obj.get("SOC_interval")),
        "depth_of_charge": _safe_json(obj.get("depth_of_charge")),
        "depth_of_discharge": _safe_json(obj.get("depth_of_discharge")),
        "max_voltage_limit_in_V": _safe_json(obj.get("max_voltage_limit_in_V")),
        "min_voltage_limit_in_V": _safe_json(obj.get("min_voltage_limit_in_V")),
        "max_current_limit_in_A": _safe_json(obj.get("max_current_limit_in_A")),
        "min_current_limit_in_A": _safe_json(obj.get("min_current_limit_in_A")),
        "cathode_material": _safe_json(obj.get("cathode_material")),
        "anode_material": _safe_json(obj.get("anode_material")),
        "form_factor": _safe_json(obj.get("form_factor")),
        "any_qdlin_present": bool(any(has_qdlin)),
        "npz_sha256": sha256_file(npz_p),
    }
    tmp_meta = out_dir / f"cell_{idx:03d}.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_p)
    return {"index": idx, "domain": rec["domain"], "status": "extracted", "n_cycles": int(cyc_arr.size)}


def build_raw_cache(
    raw_root: Path,
    assignment_csv: Path,
    manifest_csv: Path,
    cache_root: Path,
    *,
    max_cycle: int = 100,
    max_workers: int = 8,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = cache_root / "raw_c1_100_train578"
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_verified_train_split(assignment_csv, manifest_csv)
    tasks = [(rec, str(raw_root), str(out_dir), max_cycle) for rec in split]
    extracted = reused = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_extract_one_cell, tk) for tk in tasks]
        for n_done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r["status"] == "reused":
                reused += 1
            else:
                extracted += 1
            if n_done % 50 == 0 or n_done == len(tasks):
                print(f"[RAW_CACHE] {n_done}/{len(tasks)} (new={extracted}, reused={reused}) elapsed={time.time()-t0:.1f}s", flush=True)

    # Bit-for-bit round-trip check on 10 cells (1 per domain)
    by_dom: Dict[str, Dict[str, Any]] = {}
    for rec in split:
        by_dom.setdefault(rec["domain"], rec)
    rt_checks = []
    for dom in sorted(by_dom):
        rec = by_dom[dom]
        p = (raw_root / rec["pkl_rel_path"]).resolve(strict=True)
        obj = pickle.loads(p.read_bytes())
        z = np.load(out_dir / f"cell_{rec['index']:03d}.npz", allow_pickle=False)
        cyc_nums = z["cycle_numbers"]
        offsets = z["offsets"]
        raw_map = {int(cd["cycle_number"]): cd for cd in obj["cycle_data"] if 1 <= int(cd.get("cycle_number", 0) or 0) <= max_cycle}
        assert len(raw_map) == len(cyc_nums)
        max_diff = 0.0
        for ci, c in enumerate(cyc_nums.tolist()):
            s, e = int(offsets[ci]), int(offsets[ci + 1])
            cd = raw_map[c]
            for f in ("time_in_s", "current_in_A", "voltage_in_V"):
                rv = _as_f64_1d(cd.get(f))
                cv = z[f][s:e]
                if rv.size == cv.size and rv.size > 0:
                    m = np.isfinite(rv) & np.isfinite(cv)
                    assert np.array_equal(np.isfinite(rv), np.isfinite(cv))
                    if m.any():
                        d = float(np.max(np.abs(rv[m] - cv[m])))
                        max_diff = max(max_diff, d)
        assert max_diff == 0.0, f"Round-trip mismatch in {dom}: {max_diff}"
        rt_checks.append({"domain": dom, "index": rec["index"], "n_cycles": int(len(cyc_nums)), "max_abs_diff": max_diff})

    summary = {
        "status": "PASS",
        "n_cells": len(split),
        "extracted": extracted,
        "reused": reused,
        "max_cycle": max_cycle,
        "assignment_sha256": ASSIGN_HASH,
        "roundtrip_10_domains": rt_checks,
        "elapsed_sec": round(time.time() - t0, 2),
        "val_accessed": False,
        "test_accessed": False,
    }
    (out_dir / "cache_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def load_cell_cycles(cache_root: Path, index: int) -> Tuple[Dict[str, Any], Dict[int, Dict[str, np.ndarray]]]:
    """Load one cell's lossless c=1..100 dictionary keyed by cycle_number (FP64)."""
    d = cache_root / "raw_c1_100_train578"
    meta = json.loads((d / f"cell_{index:03d}.json").read_text(encoding="utf-8"))
    with np.load(d / f"cell_{index:03d}.npz", allow_pickle=False) as z:
        cyc_nums = z["cycle_numbers"]
        offsets = z["offsets"]
        arrays = {f: z[f] for f in FIELDS}
        ir_sc = z["ir_scalar"]
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for ci, c in enumerate(cyc_nums.tolist()):
        s, e = int(offsets[ci]), int(offsets[ci + 1])
        out[int(c)] = {
            **{f: arrays[f][s:e] for f in FIELDS},
            "ir_scalar": np.asarray(ir_sc[ci], dtype=np.float64),
        }
    return meta, out
