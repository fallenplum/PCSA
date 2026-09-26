"""Resumable, validation-only runner for the PCSA core mechanism variants."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
PROBE = ROOT / "scripts" / "run_moirai_battery_adapter_probe.py"
CONFIG = ROOT / "configs" / "pcsa_core_mechanism_audit_v1.json"
FOLDS = ["CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR"]


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def parse_list(value: str | None, allowed: list[str]) -> list[str]:
    if not value:
        return allowed
    selected = [item for item in value.split(",") if item]
    unknown = sorted(set(selected) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown items: {unknown}; allowed={allowed}")
    return selected


def run_one(
    fold: str,
    variant: str,
    settings: dict,
    output_root: Path,
    epochs: int,
    patience: int,
    skip_test: bool = True,
) -> int:
    feature_path = ROOT / "outputs" / "li_lodo" / fold / "_shared" / "seed2024" / "features" / "moirai_features.npz"
    target = output_root / fold / variant / "seed2024"
    target.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON), "-u", str(PROBE),
        "--feature-path", str(feature_path),
        "--output-root", str(target),
        "--seed", "2024",
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--batch-size", "512",
        "--learning-rate", "0.0005",
        "--hidden-dim", "128",
        "--anchor-count", "128",
        "--temporal-layers", "2",
        "--dropout", "0.2",
        "--trajectory-baseline", "last_soh",
        "--adapter-variant", "stage_conditioned_pattern",
        "--trajectory-decoder", "dual_coordinate",
        "--pattern-mode", str(settings["pattern_mode"]),
        "--state-modulation-scope", str(settings["state_modulation_scope"]),
        "--state-feature-mask", "1,1,1,1,1,1,1,1,1,1,1",
        "--selection-metric", str(load_config()["selection_metric"]),
    ]
    command.append("--use-state-summary" if settings["use_state_summary"] else "--no-state-summary")
    if skip_test:
        command.append("--skip-test")
    log_path = target / "runner.log"
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        log.flush()
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    oom = completed.returncode != 0 and any(
        marker in log_text.lower()
        for marker in ("out of memory", "cuda error: out of memory", "cublas_status_alloc_failed")
    )
    if oom:
        # The user explicitly authorized stopping the local baseline if the
        # mechanism experiment causes a parallel OOM. Kill only the recorded
        # baseline orchestrator tree, then retry this fit once.
        status_path = ROOT / "results" / "SELECTED_BASELINES_LOCAL_STATUS.json"
        try:
            baseline_pid = int(json.loads(status_path.read_text(encoding="utf-8"))["orchestrator_pid"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            baseline_pid = 0
        if baseline_pid > 0:
            subprocess.run(["taskkill", "/PID", str(baseline_pid), "/T", "/F"], cwd=ROOT, check=False)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n[OOM] baseline tree stopped; retrying mechanism fit serially\n")
            log.flush()
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode == 0 and skip_test:
        context_command = [
            str(PYTHON), "-u", str(ROOT / "scripts" / "audit_pcsa_core_validation_contexts_v1.py"),
            str(target),
        ]
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n$ " + " ".join(context_command) + "\n")
            log.flush()
            context_result = subprocess.run(
                context_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        if context_result.returncode != 0:
            completed = context_result
    status = {
        "fold": fold,
        "variant": variant,
        "seed": 2024,
        "returncode": completed.returncode,
        "oom_detected": oom,
        "elapsed_seconds": time.time() - started,
        "output_root": str(target.relative_to(ROOT)).replace("\\", "/"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (target / "runner_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status), flush=True)
    return completed.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="")
    parser.add_argument("--variants", default="")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()
    config = load_config()
    variants = list(config["variants"])
    folds = parse_list(args.folds, FOLDS)
    variants = parse_list(args.variants, variants)
    output_root = ROOT / (config["preflight_output"] if args.preflight else config["development_output"])
    epochs = args.epochs if args.epochs is not None else (1 if args.preflight else config["fixed_optimization"]["epochs"])
    patience = args.patience if args.patience is not None else (1 if args.preflight else config["fixed_optimization"]["patience"])
    output_root.mkdir(parents=True, exist_ok=True)
    run_status = output_root / "RUN_STATUS.json"
    status = {
        "protocol": config["protocol_version"],
        "mode": "preflight" if args.preflight else "development",
        "seed": 2024,
        "total": len(folds) * len(variants),
        "completed": 0,
        "failed": 0,
        "active": None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    run_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for fold in folds:
        for variant in variants:
            target = output_root / fold / variant / "seed2024"
            manifest = target / "run_manifest.json"
            if manifest.exists() and not args.preflight:
                try:
                    if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
                        status["completed"] += 1
                        continue
                except (OSError, json.JSONDecodeError):
                    pass
            status["active"] = [fold, variant]
            status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            run_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
            code = run_one(fold, variant, config["variants"][variant], output_root, epochs, patience)
            if code == 0:
                status["completed"] += 1
            else:
                status["failed"] += 1
                status["active"] = None
                run_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
                return code
            status["active"] = None
            status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            run_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
    status["status"] = "COMPLETE"
    status["active"] = None
    run_status.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
