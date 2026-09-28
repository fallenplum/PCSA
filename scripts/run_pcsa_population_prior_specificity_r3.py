"""R3 P1 matched controls for source-population latent degradation profiles."""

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

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts/run_moirai_battery_adapter_probe.py"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper/outputs/li_lodo"
MODE_PATH = ROOT / "results/pcsa_reproducibility_r2/MECHANISM_EXECUTION_MODE_R2.json"
LOCK_PATH = ROOT / "configs/PCSA_POPULATION_PRIOR_HYPOTHESIS_LOCK_R3.json"
OUT_ROOT = ROOT / "results/pcsa_population_prior_specificity_r3"
FOLDS = ("CALCE", "MICH")
SEEDS = (42, 2024, 3407)
VARIANTS = {
    "ADM": {"first_delta_mode": "train_mean", "previous_delta_mode": "train_mean"},
    "ZERO": {"first_delta_mode": "zero", "previous_delta_mode": "zero"},
    "GLOBAL": {"first_delta_mode": "global_mean", "previous_delta_mode": "global_mean"},
    "PERM": {"first_delta_mode": "time_permuted_mean", "previous_delta_mode": "time_permuted_mean"},
    "FROZEN": {"first_delta_mode": "aligned_frozen_mean", "previous_delta_mode": "aligned_frozen_mean"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_path(fold: str) -> Path:
    path = FEATURE_ROOT / fold / "_shared/seed2024/features/moirai_features.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def source_hashes() -> dict[str, str]:
    return {
        "probe.py": sha256(PROBE),
        "moirai_adapter_model.py": sha256(ROOT / "src/models/moirai_battery_adapter/model.py"),
        "degradation_queryformer_model.py": sha256(ROOT / "src/models/degradation_queryformer/model.py"),
        "execution_mode": sha256(MODE_PATH),
        "hypothesis_lock": sha256(LOCK_PATH),
    }


def command_for(fold: str, seed: int, variant: str, target: Path, fingerprint: Path) -> list[str]:
    settings = VARIANTS[variant]
    return [
        sys.executable, "-u", str(PROBE),
        "--feature-path", str(feature_path(fold)),
        "--output-root", str(target),
        "--seed", str(seed), "--epochs", "40", "--patience", "15",
        "--batch-size", "512", "--learning-rate", "0.0005",
        "--hidden-dim", "128", "--anchor-count", "128", "--temporal-layers", "2",
        "--dropout", "0.2", "--selection-metric", "context_100_mape_percent",
        "--trajectory-baseline", "last_soh", "--adapter-variant", "stage_conditioned_pattern",
        "--trajectory-decoder", "dual_coordinate", "--trajectory-decoder-layers", "2",
        "--functional-ablation", "none", "--pattern-mode", "off",
        "--state-modulation-scope", "none", "--no-state-summary", "--no-state-summary-slot",
        "--state-mode", "off", "--state-summary-mode", "off",
        "--state-feature-mask", "1,1,1,1,1,1,1,1,1,1,1",
        "--stage-pooling", "pyramid", "--latent-delta-mode", "both",
        "--first-delta-mode", settings["first_delta_mode"],
        "--previous-delta-mode", settings["previous_delta_mode"],
        "--skip-test", "--deterministic-strict", "--amp", "on",
        "--training-fingerprint-path", str(fingerprint),
    ]


def stop_baseline_on_oom() -> dict[str, Any]:
    status_path = ROOT.parent / "battery-tsfm-bdtf-paper/results/SELECTED_BASELINES_LOCAL_STATUS.json"
    record: dict[str, Any] = {"attempted": False, "pid": None, "returncode": None}
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        pid = int(status.get("orchestrator_pid", 0))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pid = 0
    if pid > 0:
        record.update(attempted=True, pid=pid)
        result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], cwd=ROOT, check=False)
        record["returncode"] = result.returncode
    return record


def is_complete(target: Path, fold: str, seed: int, variant: str) -> bool:
    manifest_path = target / "run_manifest.json"
    summary_path = target / "summary.json"
    diagnostic_path = target / "diagnostic_command.json"
    if not all(path.exists() for path in (manifest_path, summary_path, diagnostic_path)):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        return (
            manifest.get("status") == "complete"
            and diagnostic.get("fold") == fold
            and diagnostic.get("seed") == seed
            and diagnostic.get("variant") == variant
            and diagnostic.get("source_hashes") == source_hashes()
            and manifest.get("first_delta_mode") == VARIANTS[variant]["first_delta_mode"]
            and manifest.get("previous_delta_mode") == VARIANTS[variant]["previous_delta_mode"]
            and manifest.get("delta_projection_input_width") == 384
            and json.loads(summary_path.read_text(encoding="utf-8")).get("test_status") == "sealed_not_evaluated"
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def run_one(fold: str, seed: int, variant: str, status: dict[str, Any]) -> int:
    target = OUT_ROOT / fold / variant / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=True)
    fingerprint = target / "training_fingerprint.json"
    command = command_for(fold, seed, variant, target, fingerprint)
    record = {
        "protocol": "PCSA_POPULATION_PRIOR_INDIVIDUAL_ANCHOR_R3",
        "phase": "P1_POPULATION_PRIOR_SPECIFICITY",
        "fold": fold, "seed": seed, "variant": variant,
        "reference": "NoExplicitODS-Ref", "outer_test": "sealed",
        "first_delta_mode": VARIANTS[variant]["first_delta_mode"],
        "previous_delta_mode": VARIANTS[variant]["previous_delta_mode"],
        "feature_path": str(feature_path(fold)),
        "feature_sha256": sha256(feature_path(fold)),
        "source_hashes": source_hashes(), "command": command,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (target / "diagnostic_command.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if is_complete(target, fold, seed, variant):
        status["reused"] += 1
        return 0
    log_path = target / "runner_stdout.log"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=os.environ.copy())
    text = log_path.read_text(encoding="utf-8", errors="replace").lower()
    oom = completed.returncode != 0 and any(marker in text for marker in ("out of memory", "cublas_status_alloc_failed", "cuda error"))
    oom_record = None
    if oom:
        oom_record = stop_baseline_on_oom()
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n[OOM] baseline tree stopped; retrying R3 cell serially\n")
        with log_path.open("a", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=os.environ.copy())
    cell_status = {
        **record, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": time.perf_counter() - started,
        "returncode": completed.returncode,
        "status": "complete" if completed.returncode == 0 else "failed",
        "oom_detected": oom, "oom_baseline_action": oom_record,
    }
    (target / "runner_status.json").write_text(json.dumps(cell_status, indent=2), encoding="utf-8")
    if completed.returncode == 0:
        status["completed"] += 1
    else:
        status["failed"] += 1
    return completed.returncode


def load_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        for variant in VARIANTS:
            for seed in SEEDS:
                path = OUT_ROOT / fold / variant / f"seed{seed}"
                try:
                    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                rows.append({
                    "fold": fold, "variant": variant, "seed": seed,
                    "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
                    "best_epoch": summary.get("best_epoch"),
                    "model_parameters": manifest.get("model_parameters"),
                    "trainable_model_parameters": manifest.get("trainable_model_parameters"),
                    "delta_projection_input_width": manifest.get("delta_projection_input_width"),
                    "profile_source": manifest.get("latent_delta_profile_source"),
                    "profile_refresh_policy": manifest.get("latent_delta_profile_refresh_policy"),
                    "profile_updates": manifest.get("latent_delta_profile_updates"),
                    "profile_hashes": manifest.get("latent_delta_profile_hashes"),
                })
    return rows


def write_analysis(status: dict[str, Any]) -> None:
    rows = load_rows()
    if not rows:
        return
    with (OUT_ROOT / "per_cell_k100.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key in rows[0] if key != "profile_hashes"])
        writer.writeheader()
        writer.writerows([{key: value for key, value in row.items() if key != "profile_hashes"} for row in rows])
    by_key = {(row["fold"], int(row["seed"]), row["variant"]): float(row["val_k100_mape_percent"]) for row in rows if row.get("val_k100_mape_percent") is not None}
    effects: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            adm = by_key.get((fold, seed, "ADM"))
            if adm is None:
                continue
            for variant in ("ZERO", "GLOBAL", "PERM", "FROZEN"):
                value = by_key.get((fold, seed, variant))
                if value is not None:
                    effects.append({"fold": fold, "seed": seed, "comparison": f"{variant}_minus_ADM", "effect_pp": value - adm})

    def summarize(comparison: str) -> dict[str, Any]:
        values = [item["effect_pp"] for item in effects if item["comparison"] == comparison]
        mean = sum(values) / len(values) if values else None
        sd = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0 if values else None
        fold_means = {fold: sum(item["effect_pp"] for item in effects if item["comparison"] == comparison and item["fold"] == fold) / sum(item["comparison"] == comparison and item["fold"] == fold for item in effects) for fold in FOLDS if any(item["comparison"] == comparison and item["fold"] == fold for item in effects)}
        return {"n": len(values), "mean_pp": mean, "sd_pp": sd, "positive_cells": sum(value > 0 for value in values), "fold_means": fold_means}

    analysis = {
        "protocol": "PCSA_POPULATION_PRIOR_INDIVIDUAL_ANCHOR_R3",
        "phase": "P1_POPULATION_PRIOR_SPECIFICITY",
        "status": "COMPLETE" if status.get("failed", 0) == 0 and len(rows) == status["total"] else "INCOMPLETE",
        "reference": "NoExplicitODS-Ref", "folds": list(FOLDS), "seeds": list(SEEDS),
        "variants": VARIANTS, "outer_test": "sealed", "rows": rows, "effects": effects,
        "effect_definition": "control_mape_minus_adm_mape",
        "effect_summary": {name: summarize(name) for name in ("ZERO_minus_ADM", "GLOBAL_minus_ADM", "PERM_minus_ADM", "FROZEN_minus_ADM")},
        "gate_A": {"description": "ADM better than ZERO", "threshold_mean_pp": 0.03},
        "gate_B": {"description": "ADM better than GLOBAL or PERM", "threshold_mean_pp": 0.03},
        "outer_test": "sealed",
    }
    (OUT_ROOT / "P1_ANALYSIS.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    report = [
        "# PCSA Population Prior Specificity R3", "",
        f"Status: **{analysis['status']}**; reference=`NoExplicitODS-Ref`; outer test=`sealed`.", "",
        "Positive effect means control MAPE minus ADM MAPE; positive values favor the aligned dynamic mean prior.", "",
        "| Comparison | Mean effect (pp) | SD (pp) | CALCE mean | MICH mean | Positive cells |", "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in analysis["effect_summary"].items():
        report.append(f"| {name} | {values['mean_pp']} | {values['sd_pp']} | {values['fold_means'].get('CALCE')} | {values['fold_means'].get('MICH')} | {values['positive_cells']}/{values['n']} |")
    report.extend(["", "## Claim boundary", "", "P1 鍙娇鐢?CALCE/MICH development validation K=100锛宱uter-test labels remain sealed. Gate A/B 鍐冲畾鏄惁鍏佽杩涘叆 P2 factorial锛涙棤璁虹粨鏋滄璐燂紝涓嶈兘鐩存帴鐢熸垚 architecture lock銆?])
    (ROOT / "report/PCSA_POPULATION_PRIOR_SPECIFICITY_R3.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> int:
    mode = json.loads(MODE_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if mode.get("status") != "LOCKED" or lock.get("status") != "LOCKED":
        raise RuntimeError("R2 execution mode and R3 hypothesis lock must both be LOCKED")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    total = len(FOLDS) * len(SEEDS) * len(VARIANTS)
    status_path = OUT_ROOT / "RUN_STATUS.json"
    status: dict[str, Any] = {"protocol": "PCSA_POPULATION_PRIOR_INDIVIDUAL_ANCHOR_R3", "phase": "P1", "total": total, "completed": 0, "reused": 0, "failed": 0, "pending": total, "active": None, "outer_test": "sealed", "status": "RUNNING"}
    for fold in FOLDS:
        for variant in VARIANTS:
            for seed in SEEDS:
                target = OUT_ROOT / fold / variant / f"seed{seed}"
                if is_complete(target, fold, seed, variant):
                    status["reused"] += 1
                    status["pending"] = total - status["completed"] - status["reused"] - status["failed"]
                    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    continue
                status["active"] = [fold, variant, seed]
                status["pending"] = total - status["completed"] - status["reused"] - status["failed"]
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                code = run_one(fold, seed, variant, status)
                status["active"] = None
                status["pending"] = total - status["completed"] - status["reused"] - status["failed"]
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                if code != 0:
                    status["status"] = "FAILED"
                    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    write_analysis(status)
                    return code
    status["status"] = "COMPLETE"
    status["pending"] = 0
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    write_analysis(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

