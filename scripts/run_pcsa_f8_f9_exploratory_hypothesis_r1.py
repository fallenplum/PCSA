"""Run the authorized F8/F9 exploratory branch.

This runner is intentionally separate from the prompt-gated forensic status.
Every output is marked HYPOTHESIS_ONLY because the upstream F4 gate was
negative/inconclusive.  It uses the same folds, seed, K=100 selection,
sealed test, and optimizer settings as the F4 development cells.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
PROBE = ROOT / "scripts" / "run_moirai_battery_adapter_probe.py"
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "outputs" / "li_lodo"
OUTPUT_ROOT = ROOT / "results" / "pcsa_f8_f9_exploratory_hypothesis_r1"
STATUS_PATH = OUTPUT_ROOT / "RUN_STATUS.json"
FOLDS = ("CALCE", "MICH")
SEED = 2024

F8_VARIANTS: dict[str, dict[str, str]] = {
    "S+D": {"stage_pooling": "pyramid", "functional_ablation": "none"},
    "S+A": {"stage_pooling": "pyramid", "functional_ablation": "absolute_only"},
    "M+D": {"stage_pooling": "mean", "functional_ablation": "none"},
    "M+A": {"stage_pooling": "mean", "functional_ablation": "absolute_only"},
}
F9_VARIANTS: dict[str, dict[str, str]] = {
    "z_t": {"latent_delta_mode": "absolute"},
    "z_t_first": {"latent_delta_mode": "first"},
    "z_t_previous": {"latent_delta_mode": "previous"},
    "z_t_first_previous": {"latent_delta_mode": "both"},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tasks() -> list[tuple[str, str, str]]:
    return [
        *(('F8', fold, variant) for fold in FOLDS for variant in F8_VARIANTS),
        *(('F9', fold, variant) for fold in FOLDS for variant in F9_VARIANTS),
    ]


def settings_for(phase: str, variant: str) -> dict[str, str]:
    return (F8_VARIANTS if phase == "F8" else F9_VARIANTS)[variant]


def target(phase: str, fold: str, variant: str) -> Path:
    return OUTPUT_ROOT / phase / fold / variant / f"seed{SEED}"


def feature_path(fold: str) -> Path:
    return FEATURE_ROOT / fold / "_shared" / f"seed{SEED}" / "features" / "moirai_features.npz"


def manifest_matches(path: Path, phase: str, fold: str, variant: str) -> bool:
    manifest_path = path / "run_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    settings = settings_for(phase, variant)
    summary = manifest.get("summary", {})
    return (
        manifest.get("status") == "complete"
        and manifest.get("protocol_deviation") is True
        and manifest.get("exploratory_phase") == phase
        and manifest.get("seed") == SEED
        and manifest.get("pattern_mode") == "off"
        and manifest.get("selection_metric") == "context_100_mape_percent"
        and summary.get("test_status") == "sealed_not_evaluated"
        and all(manifest.get(key) == value for key, value in settings.items())
    )


def read_status() -> dict:
    if STATUS_PATH.is_file():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "protocol": "PCSA_F8_F9_EXPLORATORY_HYPOTHESIS_R1",
        "protocol_deviation": True,
        "claim_boundary": "HYPOTHESIS_ONLY; upstream F4 gate negative/inconclusive",
        "seed": SEED,
        "total": len(tasks()),
        "completed": 0,
        "failed": [],
        "active": None,
        "status": "NOT_STARTED",
    }


def write_status(status: dict) -> None:
    status["updated_at"] = utc_now()
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def command_for(phase: str, fold: str, variant: str, out: Path) -> list[str]:
    settings = settings_for(phase, variant)
    command = [
        str(PYTHON), "-u", str(PROBE),
        "--feature-path", str(feature_path(fold)),
        "--output-root", str(out),
        "--seed", str(SEED),
        "--epochs", "40",
        "--patience", "15",
        "--batch-size", "512",
        "--learning-rate", "0.0005",
        "--hidden-dim", "128",
        "--anchor-count", "128",
        "--temporal-layers", "2",
        "--dropout", "0.2",
        "--trajectory-baseline", "last_soh",
        "--adapter-variant", "stage_conditioned_pattern",
        "--trajectory-decoder", "dual_coordinate",
        "--pattern-mode", "off",
        "--state-feature-mask", "1,1,1,1,1,1,1,1,1,1,1",
        "--selection-metric", "context_100_mape_percent",
        "--skip-test",
        "--state-mode", "true",
        "--state-summary-mode", "off",
        "--no-state-summary",
        "--no-state-summary-slot",
        "--stage-pooling", settings.get("stage_pooling", "pyramid"),
        "--latent-delta-mode", settings.get("latent_delta_mode", "both"),
        "--functional-ablation", settings.get("functional_ablation", "none"),
    ]
    return command


def mark_exploratory(out: Path, phase: str, fold: str, variant: str) -> None:
    manifest_path = out / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "protocol_deviation": True,
            "exploratory_phase": phase,
            "exploratory_fold": fold,
            "exploratory_variant": variant,
            "claim_boundary": "HYPOTHESIS_ONLY; not a prompt-compliant mechanism claim",
            "upstream_gate_status": "F4 negative/inconclusive; F5/F6 not run",
        }
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def run_one(phase: str, fold: str, variant: str, status: dict) -> bool:
    out = target(phase, fold, variant)
    out.mkdir(parents=True, exist_ok=True)
    if manifest_matches(out, phase, fold, variant):
        print(f"REUSE {phase}/{fold}/{variant}", flush=True)
        return True
    command = command_for(phase, fold, variant, out)
    (out / "diagnostic_command.json").write_text(
        json.dumps(
            {
                "protocol": "PCSA_F8_F9_EXPLORATORY_HYPOTHESIS_R1",
                "protocol_deviation": True,
                "claim_boundary": "HYPOTHESIS_ONLY",
                "phase": phase,
                "fold": fold,
                "variant": variant,
                "seed": SEED,
                "selection_metric": "context_100_mape_percent",
                "outer_test": "sealed",
                "command": command,
                "source_hashes_before_run": {
                    "model.py": sha256(ROOT / "src/models/moirai_battery_adapter/model.py"),
                    "probe.py": sha256(PROBE),
                    "runner.py": sha256(Path(__file__)),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    status["active"] = [phase, fold, variant]
    status["status"] = "RUNNING"
    write_status(status)
    log_path = out / "runner.log"
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    ok = result.returncode == 0 and (out / "run_manifest.json").is_file()
    if ok:
        try:
            mark_exploratory(out, phase, fold, variant)
        except (OSError, json.JSONDecodeError, KeyError):
            ok = False
    ok = ok and manifest_matches(out, phase, fold, variant)
    record = {
        "phase": phase,
        "fold": fold,
        "variant": variant,
        "seed": SEED,
        "returncode": result.returncode,
        "valid_done": ok,
        "elapsed_seconds": round(time.time() - started, 3),
        "output_root": str(out.relative_to(ROOT)).replace("\\", "/"),
        "finished_at": utc_now(),
    }
    (out / "runner_status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(("DONE" if ok else "FAIL") + " " + json.dumps(record), flush=True)
    return ok


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    status = read_status()
    status["total"] = len(tasks())
    status["status"] = "RUNNING"
    status["failed"] = status.get("failed", [])
    write_status(status)
    for phase, fold, variant in tasks():
        if manifest_matches(target(phase, fold, variant), phase, fold, variant):
            continue
        if not run_one(phase, fold, variant, status):
            status["failed"].append({"phase": phase, "fold": fold, "variant": variant})
            status["active"] = None
            status["status"] = "FAILED"
            write_status(status)
            return 1
        status["completed"] = sum(
            manifest_matches(target(p, f, v), p, f, v) for p, f, v in tasks()
        )
        status["active"] = None
        write_status(status)
    status["completed"] = sum(
        manifest_matches(target(p, f, v), p, f, v) for p, f, v in tasks()
    )
    status["active"] = None
    status["status"] = "COMPLETE" if status["completed"] == status["total"] else "INCOMPLETE"
    write_status(status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    return 0 if status["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())

