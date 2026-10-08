"""Prefix-only availability audit for raw operating information.

This is an evidence audit, not a forecasting experiment.  It reads a locked,
deterministic three-battery sample per canonical domain, summarizes only the
first 100 raw cycles, and never reads future SOH/trajectory labels as inputs.
The raw source is kept read-only; no dense raw arrays or checkpoints are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "RAW_OPERATING_FEATURE_AUDIT_V1.json"
CORPUS_PATH = ROOT.parent / "battery-tsfm-bdtf-paper" / "data" / "paper_canonical_data_v1" / "corpus.npz"
RAW_ROOT = Path(r"D:\develop\patchtst\BatteryLife\dataset")
OUT = ROOT / "results" / "raw_operating_feature_audit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def finite_values(value: Any) -> np.ndarray:
    if value is None:
        return np.empty(0, dtype=np.float64)
    try:
        arr = np.asarray(value)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)
        # A scalar object such as None or a string is not a numeric signal.
        if arr.dtype.kind not in "biufc":
            try:
                arr = arr.astype(np.float64)
            except (TypeError, ValueError):
                return np.empty(0, dtype=np.float64)
        arr = arr.astype(np.float64, copy=False).reshape(-1)
        return arr[np.isfinite(arr)]
    except (TypeError, ValueError):
        return np.empty(0, dtype=np.float64)


def value_shape_kind(value: Any) -> str:
    if value is None:
        return "missing"
    try:
        arr = np.asarray(value)
    except Exception:
        return "unreadable"
    if arr.size == 0:
        return "empty"
    if arr.ndim == 0:
        return "scalar"
    return "vector"


def percent(n: int, d: int) -> float:
    return float(100.0 * n / d) if d else float("nan")


def finite_summary(values: list[float]) -> dict[str, float | int | None]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"count": 0, "mean": None, "median": None, "p05": None, "p95": None, "min": None, "max": None}
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p05": float(np.quantile(x, 0.05)),
        "p95": float(np.quantile(x, 0.95)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def select_rows(corpus_path: Path) -> list[dict[str, str]]:
    with np.load(corpus_path, allow_pickle=False) as z:
        names = z["file_name"].astype(str)
        domains = z["canonical_dataset_id"].astype(str)
    selected: list[dict[str, str]] = []
    for domain in sorted(set(domains)):
        domain_names = sorted(set(names[domains == domain]))
        positions = sorted(set([0, len(domain_names) // 2, len(domain_names) - 1]))
        for pos in positions:
            rank = "first" if pos == 0 else "last" if pos == len(domain_names) - 1 else "middle"
            selected.append({"domain": domain, "file_name": domain_names[pos], "sample_rank": rank})
    return selected


def audit_file(record: dict[str, str], path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict) or not isinstance(obj.get("cycle_data"), (list, tuple)):
        raise TypeError(f"unexpected raw record: {path}")
    cycles = obj["cycle_data"]
    if len(cycles) < 100:
        raise ValueError(f"fewer than 100 cycles: {path} ({len(cycles)})")
    prefix = cycles[:100]
    nominal = finite_values(obj.get("nominal_capacity_in_Ah"))
    nominal_capacity = float(nominal[0]) if nominal.size else float("nan")

    temp_shapes: Counter[str] = Counter()
    time_shapes: Counter[str] = Counter()
    current_shapes: Counter[str] = Counter()
    temp_present = 0
    temp_nonconstant = 0
    temp_valid_fraction: list[float] = []
    temp_std: list[float] = []
    durations: list[float] = []
    duration_positive = 0
    time_valid_cycles = 0
    current_valid_cycles = 0
    current_c_mean_abs: list[float] = []
    current_c_p95_abs: list[float] = []
    cycle_numbers: list[float] = []
    required_keys = ("temperature_in_C", "time_in_s", "current_in_A")
    key_counts = Counter()
    for cycle in prefix:
        if not isinstance(cycle, dict):
            continue
        for key in required_keys:
            if key in cycle:
                key_counts[key] += 1

        temp = cycle.get("temperature_in_C")
        kind = value_shape_kind(temp)
        temp_shapes[kind] += 1
        tv = finite_values(temp)
        if tv.size:
            temp_present += 1
            temp_valid_fraction.append(float(tv.size / max(np.asarray(temp).size, 1)))
            temp_std.append(float(np.std(tv)))
            if float(np.ptp(tv)) > 1e-8:
                temp_nonconstant += 1

        tm = cycle.get("time_in_s")
        time_shapes[value_shape_kind(tm)] += 1
        t = finite_values(tm)
        if t.size:
            time_valid_cycles += 1
        if t.size >= 2:
            duration = float(np.max(t) - np.min(t))
            if np.isfinite(duration):
                durations.append(duration)
                if duration > 1e-9:
                    duration_positive += 1

        cur = cycle.get("current_in_A")
        current_shapes[value_shape_kind(cur)] += 1
        cv = finite_values(cur)
        if cv.size:
            current_valid_cycles += 1
            if np.isfinite(nominal_capacity) and nominal_capacity > 0:
                c = np.abs(cv) / nominal_capacity
                current_c_mean_abs.append(float(np.mean(c)))
                current_c_p95_abs.append(float(np.quantile(c, 0.95)))
        cn = finite_values(cycle.get("cycle_number"))
        if cn.size:
            cycle_numbers.append(float(cn[0]))

    static_keys = [
        "charge_protocol", "discharge_protocol", "SOC_interval", "depth_of_charge",
        "depth_of_discharge", "max_voltage_limit_in_V", "min_voltage_limit_in_V",
        "max_current_limit_in_A", "min_current_limit_in_A", "reference",
    ]
    static_presence = {key: bool(key in obj and obj[key] is not None) for key in static_keys}
    return {
        **record,
        "raw_path": str(path),
        "raw_size_bytes": int(path.stat().st_size),
        "raw_mtime_ns": int(path.stat().st_mtime_ns),
        "cycle_count": int(len(cycles)),
        "nominal_capacity_Ah": nominal_capacity,
        "prefix_cycles_read": 100,
        "cycle_number_first100": finite_summary(cycle_numbers),
        "field_key_presence_first100": {k: int(key_counts[k]) for k in required_keys},
        "temperature": {
            "shape_counts": dict(temp_shapes),
            "finite_cycle_count": int(temp_present),
            "finite_cycle_fraction": percent(temp_present, 100),
            "finite_point_fraction_mean": float(np.mean(temp_valid_fraction)) if temp_valid_fraction else None,
            "nonconstant_cycle_count": int(temp_nonconstant),
            "nonconstant_cycle_fraction": percent(temp_nonconstant, 100),
            "within_cycle_std_C": finite_summary(temp_std),
        },
        "time": {
            "shape_counts": dict(time_shapes),
            "finite_cycle_count": int(time_valid_cycles),
            "finite_cycle_fraction": percent(time_valid_cycles, 100),
            "positive_duration_cycle_count": int(duration_positive),
            "positive_duration_fraction": percent(duration_positive, 100),
            "duration_seconds": finite_summary(durations),
        },
        "current": {
            "shape_counts": dict(current_shapes),
            "finite_cycle_count": int(current_valid_cycles),
            "finite_cycle_fraction": percent(current_valid_cycles, 100),
            "mean_abs_C_rate": finite_summary(current_c_mean_abs),
            "p95_abs_C_rate": finite_summary(current_c_p95_abs),
        },
        "static_metadata_presence": static_presence,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row)
    out: dict[str, Any] = {}
    for domain, items in sorted(by_domain.items()):
        def vals(path: tuple[str, ...]) -> list[float]:
            result = []
            for item in items:
                value: Any = item
                for key in path:
                    value = value.get(key) if isinstance(value, dict) else None
                if isinstance(value, (int, float)) and np.isfinite(value):
                    result.append(float(value))
            return result
        out[domain] = {
            "sample_count": len(items),
            "sample_file_names": [x["file_name"] for x in items],
            "temperature_finite_cycle_fraction_percent": finite_summary(vals(("temperature", "finite_cycle_fraction"))),
            "temperature_nonconstant_cycle_fraction_percent": finite_summary(vals(("temperature", "nonconstant_cycle_fraction"))),
            "positive_duration_cycle_fraction_percent": finite_summary(vals(("time", "positive_duration_fraction"))),
            "time_finite_cycle_fraction_percent": finite_summary(vals(("time", "finite_cycle_fraction"))),
            "current_finite_cycle_fraction_percent": finite_summary(vals(("current", "finite_cycle_fraction"))),
            "positive_duration_sample_count": int(sum(float(x["time"]["positive_duration_fraction"]) > 0 for x in items)),
            "temperature_nonconstant_sample_count": int(sum(float(x["temperature"]["nonconstant_cycle_fraction"]) > 0 for x in items)),
            "static_metadata_presence_all_samples": {
                key: bool(all(bool(x["static_metadata_presence"].get(key)) for x in items))
                for key in items[0]["static_metadata_presence"]
            },
        }
    return out


def write_report(payload: dict[str, Any], path: Path) -> None:
    domain = payload["domain_summary"]
    lines = [
        "# Raw Operating Feature Availability Audit",
        "",
        f"- Protocol: `{payload['protocol']}`",
        f"- Sample: {payload['sample_count']} batteries, three deterministic points per canonical domain",
        "- Boundary: only `cycle_data[:100]` was summarized; no future SOH/trajectory label was read as an input.",
        "",
        "## Domain-level screen",
        "",
        "| Domain | n | Temperature finite-cycle % (median) | Temperature nonconstant-cycle % (median) | Positive duration % (median) | Current finite-cycle % (median) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, x in domain.items():
        def med(key: str) -> str:
            v = x[key]["median"]
            return "NA" if v is None else f"{v:.1f}"
        lines.append(f"| {name} | {x['sample_count']} | {med('temperature_finite_cycle_fraction_percent')} | {med('temperature_nonconstant_cycle_fraction_percent')} | {med('positive_duration_cycle_fraction_percent')} | {med('current_finite_cycle_fraction_percent')} |")
    lines.extend([
        "",
        "## Interpretation gate",
        "",
        "- Temperature is eligible for a learned input only if it is finite and non-placeholder across the locked domain sample; a field key existing in the pickle is not sufficient.",
        "- Duration is eligible only when positive-duration coverage is high and its seconds unit is consistent with the raw `time_in_s` contract.",
        "- Current is already an observed curve channel and C-rate is derived from the raw nominal capacity; a cycle summary alone is not treated as an architectural innovation.",
        "- This audit does not establish forecasting gain. Any next training cell must be separately preregistered with a matched generic capacity control and source-only normalization.",
        "",
        "## Evidence boundary",
        "",
        "The sample is a field-availability screen rather than a claim that all 701 canonical batteries have identical raw-field semantics. A full-corpus feature experiment requires an explicit, fail-closed missingness policy after this screen.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not CORPUS_PATH.is_file() or not RAW_ROOT.is_dir():
        raise FileNotFoundError("locked corpus or raw root missing")
    selected = select_rows(CORPUS_PATH)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    started = time.time()
    for idx, record in enumerate(selected, start=1):
        candidates = list(RAW_ROOT.rglob(record["file_name"]))
        if len(candidates) != 1:
            failures.append({**record, "reason": f"raw path count={len(candidates)}"})
            continue
        try:
            rows.append(audit_file(record, candidates[0]))
        except Exception as exc:  # preserve the failing record without hiding other domains
            failures.append({**record, "reason": f"{type(exc).__name__}: {exc}"})
        if idx % 3 == 0:
            print(json.dumps({"stage": "RAW_AUDIT", "processed": idx, "total": len(selected), "ok": len(rows), "failed": len(failures)}, ensure_ascii=False), flush=True)
    path_manifest = [{"domain": r["domain"], "file_name": r["file_name"], "raw_path": r.get("raw_path"), "size": r.get("raw_size_bytes"), "mtime_ns": r.get("raw_mtime_ns")} for r in rows]
    payload = {
        "protocol": lock["protocol"],
        "status": "COMPLETE" if not failures else "COMPLETE_WITH_FAILURES",
        "started_at": started,
        "finished_at": time.time(),
        "sample_count": len(selected),
        "audited_count": len(rows),
        "failure_count": len(failures),
        "prefix_boundary": lock["prefix_boundary"],
        "corpus_path": str(CORPUS_PATH),
        "corpus_sha256": sha256_file(CORPUS_PATH),
        "config_sha256": sha256_file(CONFIG_PATH),
        "script_sha256": sha256_file(Path(__file__)),
        "raw_identity_sha256": hashlib.sha256(json.dumps(path_manifest, sort_keys=True).encode()).hexdigest(),
        "selected": selected,
        "failures": failures,
        "rows": rows,
        "domain_summary": aggregate(rows),
    }
    (out / "AUDIT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=jsonable), encoding="utf-8")
    (out / "selected_file_identity.json").write_text(json.dumps(path_manifest, ensure_ascii=False, indent=2, default=jsonable), encoding="utf-8")
    write_report(payload, out / "REPORT.md")
    (out / "COMPLETION.json").write_text(json.dumps({"status": payload["status"], "audited_count": len(rows), "failure_count": len(failures), "audit_sha256": sha256_file(out / "AUDIT.json")}, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "audited_count": len(rows), "failure_count": len(failures), "out": str(out)}, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
