"""Independent artifact audit for N31.0 source-internal architecture screen."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n31_0_architecture_attribution"
LOCK_PATH = ROOT / "configs" / "N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_SHA = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
RUNNER = ROOT / "scripts" / "run_n31_0_architecture_attribution.py"
RUNNER_SHA = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
EXPECTED = len(LOCK["tasks"]) * len(LOCK["cells"]) * 1


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("status\nEMPTY\n", encoding="utf-8-sig")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    manifests = sorted(OUT.glob("**/run_manifest.json"))
    rows: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}
    for path in manifests:
        manifest = read_json(path)
        if manifest.get("status") == "COMPLETE":
            rows.append(manifest["summary_row"])
    checks["manifest_count"] = len(manifests)
    checks["complete_count"] = len(rows)
    checks["expected_screen_fits"] = EXPECTED
    checks["expected_fits_match"] = len(rows) == EXPECTED
    checks["all_outer_target_accessed_false"] = all(not bool(row.get("outer_target_accessed")) for row in rows)
    checks["all_manifest_lock_hash_match"] = all(read_json(p).get("lock_sha256") == LOCK_SHA for p in manifests)
    checks["all_manifest_runner_hash_match"] = all(read_json(p).get("runner_sha256") == RUNNER_SHA for p in manifests)
    checks["all_selected_states_in_memory_only"] = all(not bool(read_json(p).get("checkpoint_artifact_retained")) for p in manifests)
    checks["all_inner_selection_false"] = all(not bool(read_json(p).get("summary_row", {}).get("inner_holdout_used_for_selection")) for p in manifests)
    checks["all_split_audits_sealed"] = all(read_json(p).get("split_audit", {}).get("outer_target_accessed") is False and read_json(p).get("split_audit", {}).get("test_rows_after_pruning") == 0 and read_json(p).get("split_audit", {}).get("outer_domain_rows_after_pruning") == 0 for p in manifests)
    checks["all_task_id_counts_nonempty"] = all(all(v > 0 for v in read_json(p).get("split_audit", {}).get("counts", {}).values()) for p in manifests)
    checks["ode_nfe_fixed_64"] = all(float(row.get("ode_nfe", 0.0)) == 64.0 for row in rows if row.get("cell") == "D1_NODE")
    checks["ode_gradients_nonzero"] = all(int(row.get("dynamics_grad_nonzero_steps", 0)) > 0 for row in rows if row.get("cell") == "D1_NODE")
    hashes = {(row.get("task"), row.get("seed")): row.get("shared_core_initial_hash") for row in rows}
    checks["shared_core_hash_consistent"] = len(set(hashes.values())) == 1 if hashes else False
    checks["smoke_artifacts_absent"] = not (ROOT / "results" / "n31_0_architecture_attribution_smoke").exists()
    try:
        sys.path.insert(0, str(ROOT / "cache" / "n31_dependencies"))
        import xlstm  # type: ignore
        version = getattr(xlstm, "__version__", None) or importlib.metadata.version("xlstm")
        checks["official_xlstm_version"] = version
        checks["official_xlstm_present"] = version == "2.0.6"
    except importlib.metadata.PackageNotFoundError:
        checks["official_xlstm_version"] = None
        checks["official_xlstm_present"] = False
    checks["lock_protocol"] = LOCK["protocol"]
    checks["code_sha256"] = RUNNER_SHA
    checks["lock_sha256"] = LOCK_SHA
    checks["status"] = "PASS" if all(v is True for k, v in checks.items() if isinstance(v, bool)) else "FAIL"

    # Normalized small audit tables used by the report and GitHub review.
    write_csv(OUT / "per_task_seed.csv", rows)
    battery_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    for manifest_path in manifests:
        manifest = read_json(manifest_path)
        if manifest.get("status") != "COMPLETE":
            continue
        row = manifest["summary_row"]
        run_root = manifest_path.parent
        inner_path = run_root / "inner_holdout_per_battery.csv"
        if inner_path.exists():
            with inner_path.open(encoding="utf-8-sig", newline="") as handle:
                for item in csv.DictReader(handle):
                    battery_rows.append({"cell": row["cell"], "task": row["task"], "seed": row["seed"], "scope": "inner_holdout", **item})
        for scope, metric_name in (("source_validation", "source_validation_metrics.json"), ("inner_holdout", "inner_holdout_metrics.json")):
            metric_path = run_root / metric_name
            if metric_path.exists():
                metric = read_json(metric_path)
                horizon_rows.append({"cell": row["cell"], "task": row["task"], "seed": row["seed"], "scope": scope, "mape_percent": metric.get("dataset_macro_mape_percent"), "tau50_mape_percent": metric.get("tau50_mape_percent"), "tau100_mape_percent": metric.get("tau100_mape_percent"), "tau200_mape_percent": metric.get("tau200_mape_percent"), "tau400_mape_percent": metric.get("tau400_mape_percent"), "tau400_valid_battery_count": metric.get("tau400_valid_battery_count")})
    write_csv(OUT / "per_battery_metrics.csv", battery_rows)
    write_csv(OUT / "horizon_metrics.csv", horizon_rows)

    structural: list[dict[str, Any]] = []
    for cell in LOCK["cells"]:
        cell_rows = [r for r in rows if r["cell"] == cell]
        if not cell_rows:
            continue
        structural.append({"cell": cell, "fits": len(cell_rows), "parameter_count_total": cell_rows[0].get("parameter_count_total"), "parameter_count_trainable": cell_rows[0].get("parameter_count_trainable"), "parameter_count_active_forward": cell_rows[0].get("parameter_count_active_forward"), "history_replacement": cell in {"M1_XLSTM", "M1C_GRU"}, "ode_nfe": cell_rows[0].get("ode_nfe", 0.0), "dynamics_grad_nonzero_steps_min": min(int(r.get("dynamics_grad_nonzero_steps", 0)) for r in cell_rows)})
    write_csv(OUT / "STRUCTURAL_MATCHING.csv", structural)
    write_csv(OUT / "COST_PROFILE.csv", [{"cell": r["cell"], "task": r["task"], "seed": r["seed"], "wall_time_seconds": r.get("wall_time_seconds"), "peak_gpu_memory_bytes": r.get("peak_gpu_memory_bytes"), "parameter_count_total": r.get("parameter_count_total"), "parameter_count_active_forward": r.get("parameter_count_active_forward")} for r in rows])
    write_json(OUT / "BASELINE_REPRO_AUDIT.json", {"status": "PASS" if checks["expected_fits_match"] and all(r["cell"] == "C0_SADT" for r in rows if r["cell"] == "C0_SADT") else "UNVERIFIED", "c0_fit_count": sum(r["cell"] == "C0_SADT" for r in rows), "c0_parameter_count_total": next((r["parameter_count_total"] for r in rows if r["cell"] == "C0_SADT"), None), "c0_active_forward": next((r["parameter_count_active_forward"] for r in rows if r["cell"] == "C0_SADT"), None), "protocol": LOCK["protocol"]})
    write_json(OUT / "N31_0_AUDIT.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if checks["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

