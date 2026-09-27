"""R4 NoExplicitODS Stage x Decoder and matched-anchor screening runner."""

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
OUT_ROOT = ROOT / "results/pcsa_stage_decoder_r2"
FOLDS = ("CALCE", "MICH")
SEEDS = (42, 2024, 3407)
STAGE_VARIANTS = {
    "S+D": {"stage_pooling": "pyramid", "functional_ablation": "none", "trajectory_baseline": "last_soh"},
    "S+A": {"stage_pooling": "pyramid", "functional_ablation": "absolute_only", "trajectory_baseline": "last_soh"},
    "M+D": {"stage_pooling": "mean", "functional_ablation": "none", "trajectory_baseline": "last_soh"},
    "M+A": {"stage_pooling": "mean", "functional_ablation": "absolute_only", "trajectory_baseline": "last_soh"},
}
ANCHOR_VARIANTS = {
    "Dual-TrueAnchor": {"stage_pooling": "pyramid", "functional_ablation": "none", "trajectory_baseline": "last_soh"},
    "Dual-TrainMeanAnchor": {"stage_pooling": "pyramid", "functional_ablation": "none", "trajectory_baseline": "train_mean"},
}
VARIANTS = {**STAGE_VARIANTS, **ANCHOR_VARIANTS}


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


def command_for(
    fold: str,
    seed: int,
    variant: str,
    target: Path,
    fingerprint: Path,
) -> list[str]:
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
        str(settings["trajectory_baseline"]),
        "--adapter-variant",
        "stage_conditioned_pattern",
        "--trajectory-decoder",
        "dual_coordinate",
        "--trajectory-decoder-layers",
        "2",
        "--functional-ablation",
        str(settings["functional_ablation"]),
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
        str(settings["stage_pooling"]),
        "--latent-delta-mode",
        "both",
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
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        return False


def run_one(fold: str, seed: int, variant: str, status: dict[str, Any]) -> int:
    target = OUT_ROOT / fold / variant / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=True)
    fingerprint = target / "training_fingerprint.json"
    command = command_for(fold, seed, variant, target, fingerprint)
    command_record = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R4",
        "fold": fold,
        "seed": seed,
        "variant": variant,
        "reference": "NoExplicitODS-Ref",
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
    rows = []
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
                rows.append({
                    "fold": fold,
                    "variant": variant,
                    "seed": seed,
                    "val_k100_mape_percent": summary.get("val_k100_mape_percent"),
                    "best_epoch": summary.get("best_epoch"),
                    "model_parameters": manifest.get("model_parameters"),
                    "trainable_model_parameters": manifest.get("trainable_model_parameters"),
                    "trajectory_baseline": manifest.get("trajectory_baseline"),
                    "trajectory_baseline_profile_source": manifest.get("trajectory_baseline_profile_source"),
                    "stage_pooling": manifest.get("stage_pooling"),
                    "functional_ablation": manifest.get("functional_ablation"),
                })
    return rows


def write_analysis(status: dict[str, Any]) -> None:
    rows = load_rows()
    csv_path = OUT_ROOT / "per_cell_k100.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    by_key = {(row["fold"], row["seed"], row["variant"]): row for row in rows}
    stage_effects = []
    anchor_effects = []
    for fold in FOLDS:
        for seed in SEEDS:
            def metric(variant: str) -> float | None:
                row = by_key.get((fold, seed, variant))
                return None if row is None else row["val_k100_mape_percent"]
            sd, md = metric("S+D"), metric("M+D")
            sa, ma = metric("S+A"), metric("M+A")
            if sd is not None and md is not None:
                stage_effects.append({"fold": fold, "seed": seed, "comparison": "M+D-S+D", "effect_pp": md - sd})
            if sa is not None and ma is not None:
                stage_effects.append({"fold": fold, "seed": seed, "comparison": "M+A-S+A", "effect_pp": ma - sa})
            true_anchor, mean_anchor = metric("Dual-TrueAnchor"), metric("Dual-TrainMeanAnchor")
            if true_anchor is not None and mean_anchor is not None:
                anchor_effects.append({"fold": fold, "seed": seed, "comparison": "TrainMeanAnchor-TrueAnchor", "effect_pp": mean_anchor - true_anchor})
    def mean_effect(items: list[dict[str, Any]], comparison: str) -> float | None:
        selected = [item["effect_pp"] for item in items if item["comparison"] == comparison]
        return sum(selected) / len(selected) if selected else None
    analysis = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R4",
        "status": "COMPLETE" if status.get("failed", 0) == 0 and len(rows) == status["total"] else "INCOMPLETE",
        "reference": "NoExplicitODS-Ref",
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "outer_test": "sealed",
        "rows": rows,
        "stage_effects": stage_effects,
        "stage_effect_mean_pp": {comparison: mean_effect(stage_effects, comparison) for comparison in ("M+D-S+D", "M+A-S+A")},
        "anchor_effects": anchor_effects,
        "anchor_effect_mean_pp": mean_effect(anchor_effects, "TrainMeanAnchor-TrueAnchor"),
        "absolute_only_parameter_matched": False,
        "anchor_parameter_matched": all(
            row.get("model_parameters") == next((other.get("model_parameters") for other in rows if other["fold"] == row["fold"] and other["seed"] == row["seed"] and other["variant"] == "Dual-TrueAnchor"), None)
            for row in rows if row["variant"] == "Dual-TrainMeanAnchor"
        ),
    }
    (OUT_ROOT / "R4_ANALYSIS.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    report = [
        "# PCSA Stage × Decoder Structural R2",
        "",
        f"状态：**{analysis['status']}**；reference=`NoExplicitODS-Ref`；outer test=`sealed`。",
        "",
        "## Stage effect",
        "",
        "定义按 prompt：`M+D-S+D`、`M+A-S+A`。验证 K100 MAPE 上正值表示 mean aggregation 较差、因此 StagePyramid 较好。",
        "",
        "| Fold | Seed | Comparison | Effect (pp) |",
        "|---|---:|---|---:|",
    ]
    report.extend(f"| {item['fold']} | {item['seed']} | {item['comparison']} | {item['effect_pp']:.9f} |" for item in stage_effects)
    report.extend(
        [
            "",
            f"- Mean `M+D-S+D`: {analysis['stage_effect_mean_pp']['M+D-S+D']}",
            f"- Mean `M+A-S+A`: {analysis['stage_effect_mean_pp']['M+A-S+A']}",
            "",
            "## Matched anchor diagnostic",
            "",
            "Dual-TrueAnchor 与 Dual-TrainMeanAnchor 使用同一个完整 DualCoordinate head；只改变 current-SOH anchor 信息。",
            f"- parameter matched: `{analysis['anchor_parameter_matched']}`",
            f"- mean `TrainMeanAnchor-TrueAnchor`: {analysis['anchor_effect_mean_pp']}",
            "",
            "S+A/M+A 的 absolute-only functional ablation 保留同一 decoder class 但冻结并旁路 residual/gate 参数，因此按 prompt 不标记为 parameter matched；其结果仅作结构分解。",
        ]
    )
    (ROOT / "report/PCSA_STAGE_DECODER_STRUCTURAL_R2.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> int:
    if not MODE_PATH.exists() or json.loads(MODE_PATH.read_text(encoding="utf-8")).get("status") != "LOCKED":
        raise RuntimeError("MECHANISM_EXECUTION_MODE_R2 is not locked")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    total = len(FOLDS) * len(SEEDS) * len(VARIANTS)
    status_path = OUT_ROOT / "RUN_STATUS.json"
    status = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R4",
        "reference": "NoExplicitODS-Ref",
        "total": total,
        "completed": 0,
        "reused": 0,
        "failed": 0,
        "pending": total,
        "active": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "outer_test": "sealed",
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for fold in FOLDS:
        for variant in VARIANTS:
            for seed in SEEDS:
                target = OUT_ROOT / fold / variant / f"seed{seed}"
                if is_complete(target):
                    status["reused"] += 1
                    status["pending"] = total - status["completed"] - status["reused"] - status["failed"]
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
