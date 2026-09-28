"""R5 matched-information latent-delta audit for the NoExplicitODS reference."""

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
OUT_ROOT = ROOT / "results/pcsa_latent_delta_matched_r2"
FOLDS = ("CALCE", "MICH")
SEEDS = (42, 2024, 3407)
VARIANTS = {
    "D11": {"first_delta_mode": "true", "previous_delta_mode": "true"},
    "D10": {"first_delta_mode": "true", "previous_delta_mode": "train_mean"},
    "D01": {"first_delta_mode": "train_mean", "previous_delta_mode": "true"},
    "D00": {"first_delta_mode": "train_mean", "previous_delta_mode": "train_mean"},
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


def command_for(fold: str, seed: int, variant: str, target: Path, fingerprint: Path) -> list[str]:
    settings = VARIANTS[variant]
    return [
        sys.executable,
        "-u",
        str(PROBE),
        "--feature-path",
        str(feature_path(fold)),
        "--output-root",
        str(target),
        "--seed",
        str(seed),
        "--epochs",
        "40",
        "--patience",
        "15",
        "--batch-size",
        "512",
        "--learning-rate",
        "0.0005",
        "--hidden-dim",
        "128",
        "--anchor-count",
        "128",
        "--temporal-layers",
        "2",
        "--dropout",
        "0.2",
        "--selection-metric",
        "context_100_mape_percent",
        "--trajectory-baseline",
        "last_soh",
        "--adapter-variant",
        "stage_conditioned_pattern",
        "--trajectory-decoder",
        "dual_coordinate",
        "--trajectory-decoder-layers",
        "2",
        "--functional-ablation",
        "none",
        "--pattern-mode",
        "off",
        "--state-modulation-scope",
        "none",
        "--no-state-summary",
        "--no-state-summary-slot",
        "--state-mode",
        "off",
        "--state-summary-mode",
        "off",
        "--state-feature-mask",
        "1,1,1,1,1,1,1,1,1,1,1",
        "--stage-pooling",
        "pyramid",
        "--latent-delta-mode",
        "both",
        "--first-delta-mode",
        settings["first_delta_mode"],
        "--previous-delta-mode",
        settings["previous_delta_mode"],
        "--skip-test",
        "--deterministic-strict",
        "--amp",
        "on",
        "--training-fingerprint-path",
        str(fingerprint),
    ]


def baseline_status_path() -> Path:
    return ROOT.parent / "battery-tsfm-bdtf-paper/results/SELECTED_BASELINES_LOCAL_STATUS.json"


def stop_baseline_on_oom() -> dict[str, Any]:
    status_path = baseline_status_path()
    record: dict[str, Any] = {"attempted": False, "pid": None, "returncode": None}
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        pid = int(status.get("orchestrator_pid", 0))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pid = 0
    if pid > 0:
        record["attempted"] = True
        record["pid"] = pid
        result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], cwd=ROOT, check=False)
        record["returncode"] = result.returncode
    return record


def is_complete(target: Path) -> bool:
    manifest = target / "run_manifest.json"
    summary = target / "summary.json"
    if not manifest.exists() or not summary.exists():
        return False
    try:
        if json.loads(manifest.read_text(encoding="utf-8")).get("status") != "complete":
            return False
        diagnostic = target / "diagnostic_command.json"
        if not diagnostic.exists():
            return False
        record = json.loads(diagnostic.read_text(encoding="utf-8"))
        expected = {
            "probe.py": sha256(PROBE),
            "moirai_adapter_model.py": sha256(ROOT / "src/models/moirai_battery_adapter/model.py"),
            "degradation_queryformer_model.py": sha256(ROOT / "src/models/degradation_queryformer/model.py"),
            "execution_mode": sha256(MODE_PATH),
        }
        return record.get("source_hashes") == expected
    except (OSError, json.JSONDecodeError):
        return False


def run_one(fold: str, seed: int, variant: str, status: dict[str, Any]) -> int:
    target = OUT_ROOT / fold / variant / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=True)
    fingerprint = target / "training_fingerprint.json"
    command = command_for(fold, seed, variant, target, fingerprint)
    command_record = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R5",
        "fold": fold,
        "seed": seed,
        "variant": variant,
        "reference": "NoExplicitODS-Ref",
        "first_delta_mode": VARIANTS[variant]["first_delta_mode"],
        "previous_delta_mode": VARIANTS[variant]["previous_delta_mode"],
        "feature_path": str(feature_path(fold)),
        "feature_sha256": sha256(feature_path(fold)),
        "source_hashes": {
            "probe.py": sha256(PROBE),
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
    text = log_path.read_text(encoding="utf-8", errors="replace")
    oom = completed.returncode != 0 and any(
        marker in text.lower()
        for marker in ("out of memory", "cuda error: out of memory", "cublas_status_alloc_failed")
    )
    oom_record = None
    if oom:
        oom_record = stop_baseline_on_oom()
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n[OOM] baseline tree stopped; retrying mechanism cell serially\n")
        with log_path.open("a", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=os.environ.copy())
    cell_status = {
        **command_record,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": time.perf_counter() - started,
        "returncode": completed.returncode,
        "status": "complete" if completed.returncode == 0 else "failed",
        "oom_detected": oom,
        "oom_baseline_action": oom_record,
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
                target = OUT_ROOT / fold / variant / f"seed{seed}"
                summary_path = target / "summary.json"
                manifest_path = target / "run_manifest.json"
                if not summary_path.exists() or not manifest_path.exists():
                    continue
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "fold": fold,
                        "variant": variant,
                        "seed": seed,
                        "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
                        "best_epoch": summary.get("best_epoch"),
                        "model_parameters": manifest.get("model_parameters"),
                        "trainable_model_parameters": manifest.get("trainable_model_parameters"),
                        "delta_projection_input_width": manifest.get("delta_projection_input_width"),
                        "first_delta_mode": manifest.get("first_delta_mode"),
                        "previous_delta_mode": manifest.get("previous_delta_mode"),
                        "latent_delta_profile_source": manifest.get("latent_delta_profile_source"),
                        "latent_delta_profile_train_count": manifest.get("latent_delta_profile_train_count"),
                        "latent_delta_profile_updates": manifest.get("latent_delta_profile_updates"),
                    }
                )
    return rows


def _metric(by_key: dict[tuple[str, int, str], float], fold: str, seed: int, variant: str) -> float | None:
    return by_key.get((fold, seed, variant))


def write_analysis(status: dict[str, Any]) -> None:
    rows = load_rows()
    if rows:
        with (OUT_ROOT / "per_cell_k100.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    by_key = {
        (row["fold"], int(row["seed"]), row["variant"]): float(row["val_k100_mape_percent"])
        for row in rows
        if row.get("val_k100_mape_percent") is not None
    }
    effects: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            d11 = _metric(by_key, fold, seed, "D11")
            d10 = _metric(by_key, fold, seed, "D10")
            d01 = _metric(by_key, fold, seed, "D01")
            d00 = _metric(by_key, fold, seed, "D00")
            if None in (d11, d10, d01, d00):
                continue
            effects.extend(
                [
                    {"fold": fold, "seed": seed, "comparison": "cumulative_at_local_true", "effect_pp": d01 - d11},
                    {"fold": fold, "seed": seed, "comparison": "cumulative_at_local_mean", "effect_pp": d00 - d10},
                    {"fold": fold, "seed": seed, "comparison": "local_at_cumulative_true", "effect_pp": d10 - d11},
                    {"fold": fold, "seed": seed, "comparison": "local_at_cumulative_mean", "effect_pp": d00 - d01},
                    {"fold": fold, "seed": seed, "comparison": "interaction", "effect_pp": d00 - d10 - d01 + d11},
                ]
            )

    def summary_for(comparison: str) -> dict[str, Any]:
        selected = [item["effect_pp"] for item in effects if item["comparison"] == comparison]
        return {
            "n": len(selected),
            "mean_pp": sum(selected) / len(selected) if selected else None,
            "sd_pp": (
                (sum((value - sum(selected) / len(selected)) ** 2 for value in selected) / (len(selected) - 1)) ** 0.5
                if len(selected) > 1
                else 0.0 if selected
                else None
            ),
            "positive_cells": sum(value > 0.0 for value in selected),
        }

    analysis = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R5",
        "status": "COMPLETE" if status.get("failed", 0) == 0 and len(rows) == status["total"] else "INCOMPLETE",
        "reference": "NoExplicitODS-Ref",
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "variants": VARIANTS,
        "outer_test": "sealed",
        "delta_projection_input_width_required": 384,
        "parameter_counts": sorted({row["model_parameters"] for row in rows}),
        "trainable_parameter_counts": sorted({row["trainable_model_parameters"] for row in rows}),
        "rows": rows,
        "effects": effects,
        "effect_summary": {comparison: summary_for(comparison) for comparison in (
            "cumulative_at_local_true",
            "cumulative_at_local_mean",
            "local_at_cumulative_true",
            "local_at_cumulative_mean",
            "interaction",
        )},
        "repeat_noise_reference": {
            "strict_range_pp": 0.0,
            "strict_repeat_sd_pp": 0.0,
            "interpretation": "zero observed strict repeat noise; no finite ratio is reported",
        },
    }
    (OUT_ROOT / "R5_ANALYSIS.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    report = [
        "# PCSA Latent Delta Matched-Information R2",
        "",
        f"状态：**{analysis['status']}**；reference=`NoExplicitODS-Ref`；outer test=`sealed`。",
        "",
        "本阶段固定 `latent_delta_mode=both`，四个变体均使用 384 维 delta projection 输入，参数量和 LayerNorm 宽度保持一致。`train_mean` profile 仅由 source-train batteries 按 prefix context 计算，并在每个 epoch 更新。",
        "",
        "| Comparison | Mean effect (pp) | SD (pp) | Positive cells |",
        "|---|---:|---:|---:|",
    ]
    for comparison, values in analysis["effect_summary"].items():
        report.append(
            f"| {comparison} | {values['mean_pp'] if values['mean_pp'] is not None else 'NA'} | {values['sd_pp'] if values['sd_pp'] is not None else 'NA'} | {values['positive_cells']}/{values['n']} |"
        )
    report.extend(
        [
            "",
            "正值表示将 battery-specific delta 替换为 source-train mean 后验证误差上升，因此支持对应真实 delta 信息有益。interaction 使用 `D00-D10-D01+D11`。",
            "",
            "## Claim boundary",
            "",
            "R5 只使用 CALCE/MICH development validation K100；没有读取 outer-test labels。严格重复参考的观测噪声范围为 0 pp，因此不报告有限 effect/noise ratio；任何接近零的效应仍需按方向一致性和跨 fold 稳定性解释。",
        ]
    )
    (ROOT / "report/PCSA_LATENT_DELTA_MATCHED_R2.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> int:
    mode = json.loads(MODE_PATH.read_text(encoding="utf-8"))
    if mode.get("status") != "LOCKED":
        raise RuntimeError("MECHANISM_EXECUTION_MODE_R2 is not locked")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    total = len(FOLDS) * len(SEEDS) * len(VARIANTS)
    status_path = OUT_ROOT / "RUN_STATUS.json"
    status: dict[str, Any] = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R5",
        "reference": "NoExplicitODS-Ref",
        "total": total,
        "completed": 0,
        "reused": 0,
        "failed": 0,
        "pending": total,
        "active": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "outer_test": "sealed",
        "status": "RUNNING",
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for fold in FOLDS:
        for variant in VARIANTS:
            for seed in SEEDS:
                target = OUT_ROOT / fold / variant / f"seed{seed}"
                if is_complete(target):
                    status["reused"] += 1
                    status["pending"] = total - status["completed"] - status["reused"] - status["failed"]
                    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    continue
                status["active"] = [fold, variant, seed]
                status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                code = run_one(fold, seed, variant, status)
                status["active"] = None
                status["pending"] = total - status["completed"] - status["reused"] - status["failed"]
                status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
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
