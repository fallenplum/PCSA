"""Extract compact, prefix-only raw operating features for the Li-ion corpus.

The raw BatteryLife pickles are read sequentially and immediately reduced to
small arrays.  No future labels or raw cycles after the first 100 are copied.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "LI_PREFIX_OPERATING_FEATURE_EXTRACTION_V1.json"
CORPUS_PATH = ROOT.parent / "battery-tsfm-bdtf-paper" / "data" / "paper_canonical_data_v1" / "corpus.npz"
RAW_ROOT = Path(r"D:\develop\patchtst\BatteryLife\dataset")
OUT = ROOT / "results" / "li_prefix_operating_features"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite_numeric(value: Any) -> np.ndarray:
    if value is None:
        return np.empty(0, dtype=np.float64)
    try:
        arr = np.asarray(value)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        if arr.dtype.kind not in "biufc":
            arr = arr.astype(np.float64)
        arr = arr.astype(np.float64, copy=False).reshape(-1)
        return arr[np.isfinite(arr)]
    except (TypeError, ValueError):
        return np.empty(0, dtype=np.float64)


def summarize_one(name: str, domain: str, nominal: float, path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict) or not isinstance(obj.get("cycle_data"), (list, tuple)):
        raise TypeError(f"invalid record: {path}")
    cycles = obj["cycle_data"]
    if len(cycles) < 100:
        raise ValueError(f"fewer than 100 cycles ({len(cycles)}): {path}")
    if not np.isfinite(nominal) or nominal <= 0:
        raise ValueError(f"invalid nominal capacity {nominal}: {path}")

    duration = np.full(100, np.nan, dtype=np.float32)
    duration_valid = np.zeros(100, dtype=bool)
    time_nondecreasing_fraction = np.full(100, np.nan, dtype=np.float32)
    temperature_mean = np.full(100, np.nan, dtype=np.float32)
    temperature_std = np.full(100, np.nan, dtype=np.float32)
    temperature_valid = np.zeros(100, dtype=bool)
    temperature_nonconstant = np.zeros(100, dtype=bool)
    current_mean_abs_c = np.full(100, np.nan, dtype=np.float32)
    current_p95_abs_c = np.full(100, np.nan, dtype=np.float32)
    current_valid = np.zeros(100, dtype=bool)

    for idx, cycle in enumerate(cycles[:100]):
        if not isinstance(cycle, dict):
            continue
        t = finite_numeric(cycle.get("time_in_s"))
        if t.size >= 2:
            duration[idx] = float(np.max(t) - np.min(t))
            duration_valid[idx] = bool(np.isfinite(duration[idx]))
            dt = np.diff(t)
            time_nondecreasing_fraction[idx] = float(np.mean(dt >= -1e-9))
        temp_raw = cycle.get("temperature_in_C")
        temp = finite_numeric(temp_raw)
        if temp.size:
            temperature_valid[idx] = True
            temperature_mean[idx] = float(np.mean(temp))
            temperature_std[idx] = float(np.std(temp))
            temperature_nonconstant[idx] = bool(np.ptp(temp) > 1e-8)
        current = finite_numeric(cycle.get("current_in_A"))
        if current.size:
            current_valid[idx] = True
            c = np.abs(current) / float(nominal)
            current_mean_abs_c[idx] = float(np.mean(c))
            current_p95_abs_c[idx] = float(np.quantile(c, 0.95))

    if not bool(np.all(duration_valid)):
        raise ValueError(f"duration missing in prefix: {path}")
    return {
        "file_name": name,
        "canonical_dataset_id": domain,
        "raw_path": str(path),
        "raw_size_bytes": int(path.stat().st_size),
        "raw_mtime_ns": int(path.stat().st_mtime_ns),
        "nominal_capacity_Ah": float(nominal),
        "cycle_duration_seconds": duration,
        "duration_valid": duration_valid,
        "time_nondecreasing_fraction": time_nondecreasing_fraction,
        "temperature_mean_C": temperature_mean,
        "temperature_std_C": temperature_std,
        "temperature_valid": temperature_valid,
        "temperature_nonconstant": temperature_nonconstant,
        "current_mean_abs_C_rate": current_mean_abs_c,
        "current_p95_abs_C_rate": current_p95_abs_c,
        "current_valid": current_valid,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not CORPUS_PATH.is_file() or not RAW_ROOT.is_dir():
        raise FileNotFoundError("locked corpus/raw root missing")
    with np.load(CORPUS_PATH, allow_pickle=False) as z:
        chemistry = z["chemistry"].astype(str)
        names = z["file_name"].astype(str)
        domains = z["canonical_dataset_id"].astype(str)
        nominal = z["nominal_capacity"].astype(np.float64)
    keep = chemistry == "Li-ion"
    names, domains, nominal = names[keep], domains[keep], nominal[keep]
    if len(names) != 576 or len(set(names)) != len(names):
        raise RuntimeError(f"unexpected Li-ion corpus: n={len(names)} unique={len(set(names))}")
    path_index: dict[str, Path] = {}
    for path in RAW_ROOT.rglob("*.pkl"):
        if path.name in path_index:
            raise RuntimeError(f"duplicate raw basename: {path.name}")
        path_index[path.name] = path

    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    started = time.time()
    for i, (name, domain, cap) in enumerate(zip(names, domains, nominal), start=1):
        path = path_index.get(str(name))
        if path is None:
            failures.append({"file_name": str(name), "reason": "missing raw path"})
            continue
        try:
            records.append(summarize_one(str(name), str(domain), float(cap), path))
        except Exception as exc:
            failures.append({"file_name": str(name), "reason": f"{type(exc).__name__}: {exc}"})
        if i % 10 == 0:
            print(json.dumps({"stage": "LI_PREFIX_FEATURE_EXTRACTION", "processed": i, "total": len(names), "ok": len(records), "failed": len(failures)}, ensure_ascii=False), flush=True)
        gc.collect()
    if failures or len(records) != len(names):
        payload = {"status": "FAIL", "processed": len(names), "ok": len(records), "failures": failures}
        (out / "FAILURE.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2

    records.sort(key=lambda x: x["file_name"])
    identity = [{k: r[k] for k in ("file_name", "canonical_dataset_id", "raw_path", "raw_size_bytes", "raw_mtime_ns")} for r in records]
    feature_path = out / "prefix_operating_features.npz"
    np.savez_compressed(
        feature_path,
        file_name=np.asarray([r["file_name"] for r in records]),
        canonical_dataset_id=np.asarray([r["canonical_dataset_id"] for r in records]),
        nominal_capacity_Ah=np.asarray([r["nominal_capacity_Ah"] for r in records], dtype=np.float32),
        cycle_duration_seconds=np.stack([r["cycle_duration_seconds"] for r in records]),
        duration_valid=np.stack([r["duration_valid"] for r in records]),
        time_nondecreasing_fraction=np.stack([r["time_nondecreasing_fraction"] for r in records]),
        temperature_mean_C=np.stack([r["temperature_mean_C"] for r in records]),
        temperature_std_C=np.stack([r["temperature_std_C"] for r in records]),
        temperature_valid=np.stack([r["temperature_valid"] for r in records]),
        temperature_nonconstant=np.stack([r["temperature_nonconstant"] for r in records]),
        current_mean_abs_C_rate=np.stack([r["current_mean_abs_C_rate"] for r in records]),
        current_p95_abs_C_rate=np.stack([r["current_p95_abs_C_rate"] for r in records]),
        current_valid=np.stack([r["current_valid"] for r in records]),
    )
    with np.load(feature_path, allow_pickle=False) as check:
        if check["cycle_duration_seconds"].shape != (576, 100) or not bool(np.all(check["duration_valid"])):
            raise RuntimeError("feature shape/validity check failed")
        duration = check["cycle_duration_seconds"].astype(np.float64)
        monotonic = check["time_nondecreasing_fraction"].astype(np.float64)
        summary = {
            "duration_seconds": {
                "min": float(np.min(duration)), "median": float(np.median(duration)), "max": float(np.max(duration)),
                "p01": float(np.quantile(duration, 0.01)), "p99": float(np.quantile(duration, 0.99)),
            },
            "duration_valid_fraction": float(np.mean(check["duration_valid"])),
            "time_nondecreasing_fraction_mean": float(np.nanmean(monotonic)),
            "time_nondecreasing_fraction_min": float(np.nanmin(monotonic)),
            "temperature_valid_cycle_fraction": float(np.mean(check["temperature_valid"])),
            "temperature_nonconstant_cycle_fraction": float(np.mean(check["temperature_nonconstant"])),
            "current_valid_cycle_fraction": float(np.mean(check["current_valid"])),
        }
    manifest = {
        "protocol": "LI_PREFIX_OPERATING_FEATURE_EXTRACTION_V1",
        "status": "COMPLETE",
        "started_at": started,
        "finished_at": time.time(),
        "battery_count": len(records),
        "prefix_cycles": 100,
        "future_label_access": False,
        "feature_path": str(feature_path),
        "feature_sha256": sha256_file(feature_path),
        "corpus_path": str(CORPUS_PATH),
        "corpus_sha256": sha256_file(CORPUS_PATH),
        "config_sha256": sha256_file(CONFIG_PATH),
        "script_sha256": sha256_file(Path(__file__)),
        "raw_identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        "domain_counts": {d: int(np.sum(domains == d)) for d in sorted(set(domains))},
        "summary": summary,
        "raw_identity": identity,
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "COMPLETION.json").write_text(json.dumps({"status": "COMPLETE", "battery_count": len(records), "feature_sha256": manifest["feature_sha256"]}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "battery_count": len(records), "feature_path": str(feature_path), "summary": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
