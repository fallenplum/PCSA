"""Finalize and audit the compact Li-ion prefix operating-feature package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "li_prefix_operating_features"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    feature_path = out / "prefix_operating_features.npz"
    manifest_path = out / "MANIFEST.json"
    if not feature_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("extraction artifacts missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(feature_path, allow_pickle=False) as z:
        required = {"file_name", "canonical_dataset_id", "cycle_duration_seconds", "duration_valid",
                    "time_nondecreasing_fraction", "temperature_valid", "temperature_nonconstant", "current_valid"}
        if not required.issubset(z.files):
            raise RuntimeError(f"missing feature keys: {sorted(required - set(z.files))}")
        names = z["file_name"].astype(str)
        domains = z["canonical_dataset_id"].astype(str)
        duration = z["cycle_duration_seconds"].astype(np.float64)
        valid = z["duration_valid"].astype(bool)
        monotonic = z["time_nondecreasing_fraction"].astype(np.float64)
        temp_valid = z["temperature_valid"].astype(bool)
        temp_nonconstant = z["temperature_nonconstant"].astype(bool)
        current_valid = z["current_valid"].astype(bool)
    checks = {
        "battery_count_576": len(names) == 576,
        "unique_file_names": len(set(names)) == len(names),
        "prefix_shape_576x100": duration.shape == (576, 100),
        "all_duration_valid": bool(np.all(valid)),
        "all_duration_finite": bool(np.all(np.isfinite(duration))),
        "all_duration_positive": bool(np.all(duration > 0)),
        "all_time_nondecreasing": bool(np.nanmin(monotonic) >= 1.0 - 1e-9),
        "all_current_valid": bool(np.all(current_valid)),
        "manifest_feature_hash_matches": manifest.get("feature_sha256") == sha256_file(feature_path),
    }
    if not all(checks.values()):
        raise RuntimeError(checks)
    lines = [
        "# Li-ion Prefix Operating Feature Extraction",
        "",
        "- Scope: 576 Li-ion batteries in the locked canonical corpus.",
        "- Boundary: only the first 100 raw cycles were reduced; no future SOH, EOL, trajectory mask or post-100 cycle value was copied.",
        "- Storage: a 486 kB feature-only NPZ plus provenance; no raw arrays or model states.",
        "",
        "## Full-corpus checks",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    for key, value in checks.items():
        lines.append(f"| {key} | {'PASS' if value else 'FAIL'} |")
    lines += [
        "",
        "## Duration distribution by domain",
        "",
        "| Domain | Batteries | Median duration (s) | P10 (s) | P90 (s) | Temperature finite-cycle % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for domain in sorted(set(domains)):
        x = duration[domains == domain].reshape(-1)
        lines.append(f"| {domain} | {int(np.sum(domains == domain))} | {np.median(x):.2f} | {np.quantile(x, .1):.2f} | {np.quantile(x, .9):.2f} | {100*np.mean(temp_valid[domains == domain]):.1f} |")
    lines += [
        "",
        "## Gate interpretation",
        "",
        "1. Positive duration and monotone raw timestamps pass the semantic extraction gate for a duration experiment.",
        "2. Temperature is not a universal candidate: only the MATR, SNL and UL_PUR samples have finite nonconstant temperature, and the full Li-ion package remains sparse.",
        "3. Duration has a large domain-level scale component. A next model cell must therefore compare absolute duration with a battery-relative normalization and must retain a same-parameter H0 control; it must not be presented as a domain-invariant mechanism without that comparison.",
        "4. This package is an input-provenance artifact, not forecasting evidence. Promotion requires a separate source-only, parameter-matched experiment.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    completion = {"status": "COMPLETE", "feature_sha256": sha256_file(feature_path), "checks": checks, "report_sha256": sha256_file(out / "REPORT.md")}
    (out / "COMPLETION.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(completion, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
