"""Run the repaired PCSA F4 matched-information matrix, serially and resumably."""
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
FEATURE_ROOT = (
    ROOT.parent / "battery-tsfm-bdtf-paper" / "outputs" / "li_lodo"
)
OUTPUT_ROOT = ROOT / "results" / "pcsa_f4_matched_state_control_r1"
STATUS_PATH = OUTPUT_ROOT / "RUN_STATUS.json"
FOLDS = ("CALCE", "MICH")
SEED = 2024

VARIANTS: dict[str, dict[str, object]] = {
    "T-Mod_T-Sum": {
        "state_mode": "true",
        "state_summary_mode": "true",
        "state_modulation_scope": "both",
        "use_state_summary": True,
        "state_summary_slot": True,
    },
    "T-Mod_M-Sum": {
        "state_mode": "true",
        "state_summary_mode": "mean",
        "state_modulation_scope": "both",
        "use_state_summary": True,
        "state_summary_slot": True,
    },
    "M-Mod_T-Sum": {
        "state_mode": "mean",
        "state_summary_mode": "true",
        "state_modulation_scope": "both",
        "use_state_summary": True,
        "state_summary_slot": True,
    },
    "M-Mod_M-Sum": {
        "state_mode": "mean",
        "state_summary_mode": "mean",
        "state_modulation_scope": "both",
        "use_state_summary": True,
        "state_summary_slot": True,
    },
    "T-Mod_NoSum": {
        "state_mode": "true",
        "state_summary_mode": "off",
        "state_modulation_scope": "both",
        "use_state_summary": False,
        "state_summary_slot": False,
    },
    "NoMod_T-Sum": {
        "state_mode": "off",
        "state_summary_mode": "true",
        "state_modulation_scope": "none",
        "use_state_summary": True,
        "state_summary_slot": True,
    },
    "NoMod_M-Sum": {
        "state_mode": "off",
        "state_summary_mode": "mean",
        "state_modulation_scope": "none",
        "use_state_summary": True,
        "state_summary_slot": True,
    },
    # Required by the prompt's primary modulation comparison.  The full
    # conditioner is retained and receives source-train mean state, while the
    # summary branch is removed.
    "M-Mod_NoSum": {
        "state_mode": "mean",
        "state_summary_mode": "off",
        "state_modulation_scope": "both",
        "use_state_summary": False,
        "state_summary_slot": False,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tasks() -> list[tuple[str, str]]:
    return [(fold, variant) for fold in FOLDS for variant in VARIANTS]


def target(fold: str, variant: str) -> Path:
    return OUTPUT_ROOT / fold / variant / f"seed{SEED}"


def feature_path(fold: str) -> Path:
    return FEATURE_ROOT / fold / "_shared" / f"seed{SEED}" / "features" / "moirai_features.npz"


def manifest_matches(path: Path, fold: str, variant: str) -> bool:
    manifest = path / "run_manifest.json"
    if not manifest.is_file():
        return False
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    settings = VARIANTS[variant]
    summary = value.get("summary", {})
    return (
        value.get("status") == "complete"
        and value.get("seed") == SEED
        and value.get("pattern_mode") == "off"
        and value.get("selection_metric") == "context_100_mape_percent"
        and summary.get("test_status") == "sealed_not_evaluated"
        and value.get("state_mode") == settings["state_mode"]
        and value.get("state_summary_mode") == settings["state_summary_mode"]
        and value.get("state_modulation_scope") == settings["state_modulation_scope"]
        and value.get("use_state_summary") is settings["use_state_summary"]
        and value.get("state_summary_slot") is settings["state_summary_slot"]
        and summary.get("selection_metric") == "context_100_mape_percent"
    )


def read_status() -> dict:
    if STATUS_PATH.is_file():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "protocol": "PCSA_MATCHED_STATE_CONTROLS_R1",
        "phase": "F4",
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


def command_for(fold: str, variant: str, out: Path) -> list[str]:
    settings = VARIANTS[variant]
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
        "--state-mode", str(settings["state_mode"]),
        "--state-summary-mode", str(settings["state_summary_mode"]),
        "--state-modulation-scope", str(settings["state_modulation_scope"]),
    ]
    command.append("--use-state-summary" if settings["use_state_summary"] else "--no-state-summary")
    if not settings["state_summary_slot"]:
        command.append("--no-state-summary-slot")
    return command


def run_one(fold: str, variant: str, status: dict) -> bool:
    out = target(fold, variant)
    out.mkdir(parents=True, exist_ok=True)
    if manifest_matches(out, fold, variant):
        print(f"REUSE {fold}/{variant}", flush=True)
        return True
    command = command_for(fold, variant, out)
    (out / "diagnostic_command.json").write_text(
        json.dumps(
            {
                "protocol": "PCSA_MATCHED_STATE_CONTROLS_R1",
                "phase": "F4",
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
    status["active"] = [fold, variant]
    status["status"] = "RUNNING"
    write_status(status)
    log_path = out / "runner.log"
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    ok = result.returncode == 0 and manifest_matches(out, fold, variant)
    record = {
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
    for fold, variant in tasks():
        if manifest_matches(target(fold, variant), fold, variant):
            continue
        if not run_one(fold, variant, status):
            status["failed"].append({"fold": fold, "variant": variant})
            status["active"] = None
            status["status"] = "FAILED"
            write_status(status)
            return 1
        status["completed"] = sum(
            manifest_matches(target(f, v), f, v) for f, v in tasks()
        )
        status["active"] = None
        write_status(status)
    status["completed"] = sum(manifest_matches(target(f, v), f, v) for f, v in tasks())
    status["active"] = None
    status["status"] = "COMPLETE" if status["completed"] == status["total"] else "INCOMPLETE"
    write_status(status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    return 0 if status["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
