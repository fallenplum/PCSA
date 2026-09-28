"""R6 expansion runner for matched latent-delta controls.

Gate A is 10 Li folds x seed 2024. Gate B is 10 folds x seeds 42/2024/3407
and is only started when Gate A keeps a positive macro effect with no strong
fold reversal. Outer-test labels remain sealed throughout.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_pcsa_latent_delta_matched_r2 import VARIANTS, command_for, feature_path, sha256, stop_baseline_on_oom


ROOT = Path(__file__).resolve().parents[1]
MODE_PATH = ROOT / "results/pcsa_reproducibility_r2/MECHANISM_EXECUTION_MODE_R2.json"
R5_ROOT = ROOT / "results/pcsa_latent_delta_matched_r2"
OUT_ROOT = ROOT / "results/pcsa_latent_delta_expansion_r6"
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS_A = (2024,)
SEEDS_B = (42, 2024, 3407)


def is_complete(target: Path) -> bool:
    manifest = target / "run_manifest.json"
    summary = target / "summary.json"
    if not manifest.exists() or not summary.exists():
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        return False


def run_one(fold: str, seed: int, variant: str, root: Path, status: dict[str, Any]) -> int:
    target = root / fold / variant / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=True)
    fingerprint = target / "training_fingerprint.json"
    command = command_for(fold, seed, variant, target, fingerprint)
    command_record = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R6",
        "gate": status["gate"],
        "fold": fold,
        "seed": seed,
        "variant": variant,
        "reference": "NoExplicitODS-Ref",
        "feature_path": str(feature_path(fold)),
        "feature_sha256": sha256(feature_path(fold)),
        "source_hashes": {
            "probe.py": sha256(ROOT / "scripts/run_moirai_battery_adapter_probe.py"),
            "moirai_adapter_model.py": sha256(ROOT / "src/models/moirai_battery_adapter/model.py"),
            "degradation_queryformer_model.py": sha256(ROOT / "src/models/degradation_queryformer/model.py"),
            "execution_mode": sha256(MODE_PATH),
        },
        "command": command,
        "outer_test": "sealed",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (target / "diagnostic_command.json").write_text(json.dumps(command_record, indent=2), encoding="utf-8")
    if is_complete(target):
        status["reused"] += 1
        return 0
    log_path = target / "runner_stdout.log"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=os.environ.copy())
    log_text = log_path.read_text(encoding="utf-8", errors="replace").lower()
    oom = completed.returncode != 0 and any(marker in log_text for marker in ("out of memory", "cuda error: out of memory", "cublas_status_alloc_failed"))
    oom_action = None
    if oom:
        oom_action = stop_baseline_on_oom()
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n[OOM] baseline tree stopped; retrying mechanism cell serially\n")
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=os.environ.copy())
    record = {
        **command_record,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": time.perf_counter() - started,
        "returncode": completed.returncode,
        "status": "complete" if completed.returncode == 0 else "failed",
        "oom_detected": oom,
        "oom_baseline_action": oom_action,
    }
    (target / "runner_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    status["completed" if completed.returncode == 0 else "failed"] += 1
    return completed.returncode


def load_rows(root: Path, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        for variant in VARIANTS:
            for seed in seeds:
                target = root / fold / variant / f"seed{seed}"
                summary_path = target / "summary.json"
                manifest_path = target / "run_manifest.json"
                if not (summary_path.exists() and manifest_path.exists()):
                    continue
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                rows.append({
                    "fold": fold,
                    "variant": variant,
                    "seed": seed,
                    "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
                    "model_parameters": manifest.get("model_parameters"),
                    "trainable_model_parameters": manifest.get("trainable_model_parameters"),
                    "delta_projection_input_width": manifest.get("delta_projection_input_width"),
                })
    return rows


def analyze(root: Path, seeds: tuple[int, ...], gate: str) -> dict[str, Any]:
    rows = load_rows(root, seeds)
    with (root / "per_cell_k100.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by = {(r["fold"], int(r["seed"]), r["variant"]): float(r["val_k100_mape_percent"]) for r in rows}
    effects: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in seeds:
            d11 = by.get((fold, seed, "D11")); d10 = by.get((fold, seed, "D10")); d01 = by.get((fold, seed, "D01")); d00 = by.get((fold, seed, "D00"))
            if None in (d11, d10, d01, d00):
                continue
            effects += [
                {"fold": fold, "seed": seed, "comparison": "cumulative_at_local_true", "effect_pp": d01 - d11},
                {"fold": fold, "seed": seed, "comparison": "cumulative_at_local_mean", "effect_pp": d00 - d10},
                {"fold": fold, "seed": seed, "comparison": "local_at_cumulative_true", "effect_pp": d10 - d11},
                {"fold": fold, "seed": seed, "comparison": "local_at_cumulative_mean", "effect_pp": d00 - d01},
                {"fold": fold, "seed": seed, "comparison": "interaction", "effect_pp": d00 - d10 - d01 + d11},
            ]
    summary: dict[str, Any] = {}
    for comparison in ("cumulative_at_local_true", "cumulative_at_local_mean", "local_at_cumulative_true", "local_at_cumulative_mean", "interaction"):
        values = [e["effect_pp"] for e in effects if e["comparison"] == comparison]
        summary[comparison] = {
            "n": len(values),
            "mean_pp": sum(values) / len(values) if values else None,
            "positive_cells": sum(v > 0.0 for v in values),
            "fold_means": {
                fold: (sum(e["effect_pp"] for e in effects if e["comparison"] == comparison and e["fold"] == fold) / max(1, sum(e["comparison"] == comparison and e["fold"] == fold for e in effects)))
                for fold in FOLDS
                if any(e["comparison"] == comparison and e["fold"] == fold for e in effects)
            },
        }
    result = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R6",
        "gate": gate,
        "status": "COMPLETE" if len(rows) == len(FOLDS) * len(seeds) * len(VARIANTS) else "INCOMPLETE",
        "folds": list(FOLDS),
        "seeds": list(seeds),
        "outer_test": "sealed",
        "parameter_counts": sorted({r["model_parameters"] for r in rows}),
        "trainable_parameter_counts": sorted({r["trainable_model_parameters"] for r in rows}),
        "delta_projection_input_widths": sorted({r["delta_projection_input_width"] for r in rows}),
        "rows": rows,
        "effects": effects,
        "effect_summary": summary,
    }
    (root / f"R6_{gate}_ANALYSIS.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_gate(root: Path, gate: str, seeds: tuple[int, ...]) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    status = {"phase": "R6", "gate": gate, "total": len(FOLDS) * len(seeds) * len(VARIANTS), "completed": 0, "reused": 0, "failed": 0, "pending": len(FOLDS) * len(seeds) * len(VARIANTS), "active": None, "outer_test": "sealed", "status": "RUNNING"}
    status_path = root / f"RUN_STATUS_{gate}.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for fold in FOLDS:
        for variant in VARIANTS:
            for seed in seeds:
                target = root / fold / variant / f"seed{seed}"
                if is_complete(target):
                    status["reused"] += 1
                    status["pending"] = status["total"] - status["completed"] - status["reused"] - status["failed"]
                    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    continue
                status["active"] = [fold, variant, seed]
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                code = run_one(fold, seed, variant, root, status)
                status["active"] = None
                status["pending"] = status["total"] - status["completed"] - status["reused"] - status["failed"]
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                if code != 0:
                    status["status"] = "FAILED"
                    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    return analyze(root, seeds, gate)
    status["status"] = "COMPLETE"
    status["pending"] = 0
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return analyze(root, seeds, gate)


def gate_a_passes(r5: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    checks: dict[str, Any] = {}
    for comparison, values in r5["effect_summary"].items():
        if comparison == "interaction":
            continue
        fold_means: dict[str, float] = {}
        direction_ok = True
        for fold in ("CALCE", "MICH"):
            items = [e["effect_pp"] for e in r5["effects"] if e["comparison"] == comparison and e["fold"] == fold]
            fold_means[fold] = sum(items) / len(items) if items else float("nan")
            direction_ok = direction_ok and sum(v > 0.0 for v in items) >= 2
        checks[comparison] = {"fold_means": fold_means, "two_of_three_each_fold": direction_ok, "macro_mean_pp": values.get("mean_pp")}
    passed = any(item["two_of_three_each_fold"] and item["macro_mean_pp"] is not None and item["macro_mean_pp"] > 0.0 for item in checks.values())
    return passed, checks


def main() -> int:
    mode = json.loads(MODE_PATH.read_text(encoding="utf-8"))
    if mode.get("status") != "LOCKED":
        raise RuntimeError("MECHANISM_EXECUTION_MODE_R2 is not locked")
    if not (R5_ROOT / "R5_ANALYSIS.json").exists():
        raise RuntimeError("R5_ANALYSIS.json is required before R6")
    r5 = json.loads((R5_ROOT / "R5_ANALYSIS.json").read_text(encoding="utf-8"))
    passed, checks = gate_a_passes(r5)
    (OUT_ROOT / "R6_GATE_A_DECISION.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "R6_GATE_A_DECISION.json").write_text(json.dumps({"r5_gate_a_passed": passed, "checks": checks, "outer_test": "sealed"}, indent=2), encoding="utf-8")
    if not passed:
        (OUT_ROOT / "R6_STATUS.json").write_text(json.dumps({"status": "BLOCKED_UNTIL_R5_EFFECT_GATE", "outer_test": "sealed", "checks": checks}, indent=2), encoding="utf-8")
        return 0
    gate_a = run_gate(OUT_ROOT / "gate_a_10fold_seed2024", "A_10FOLD_SEED2024", SEEDS_A)
    stable = any(
        item.get("mean_pp") is not None and item["mean_pp"] > 0.0 and item.get("positive_cells", 0) >= 6
        for name, item in gate_a["effect_summary"].items()
        if name != "interaction"
    )
    if not stable:
        (OUT_ROOT / "R6_STATUS.json").write_text(json.dumps({"status": "GATE_A_COMPLETE_GATE_B_BLOCKED", "gate_a": gate_a, "outer_test": "sealed"}, indent=2), encoding="utf-8")
        return 0
    gate_b = run_gate(OUT_ROOT / "gate_b_10fold_3seed", "B_10FOLD_3SEED", SEEDS_B)
    (OUT_ROOT / "R6_STATUS.json").write_text(json.dumps({"status": "COMPLETE", "gate_a": gate_a, "gate_b": gate_b, "outer_test": "sealed"}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
