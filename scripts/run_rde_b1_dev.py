"""Run the exact 4-fold matched B0/B1 development screen (P1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts/no_lora/seed42"
DEV_ROOT = ROOT / "results/rde_b1_dev"
STATUS = DEV_ROOT / "DEV_RUN_STATUS.json"
AUDIT = ROOT / "audit/RDE_B1_STRUCTURAL_AUDIT.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def feature_info(fold: str) -> dict[str, object]:
    path = FEATURE_ROOT / fold / "features/moirai_features.npz"
    manifest_path = path.with_suffix(".manifest.json")
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing feature cache for {fold}: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = manifest.get("backbone_parameter_audit") or {}
    required = {
        "status": manifest.get("status") == "complete",
        "output_hash": manifest.get("output_sha256") == sha256(path),
        "output_path": manifest.get("output") == str(path.relative_to(ROOT.parent / "battery-tsfm-bdtf-paper")).replace("\\", "/"),
        "model": manifest.get("model") == "Salesforce/moirai-moe-1.0-R-small",
        "frozen_backbone": manifest.get("frozen_backbone") is True,
        "battery_lora_off": manifest.get("battery_lora") is None,
        "random_init_off": manifest.get("random_init_control") is None,
        "trainable_zero": audit.get("trainable_parameters") == 0,
        "lora_modules_empty": audit.get("lora_module_names") == [],
    }
    failed = [key for key, value in required.items() if not value]
    if failed:
        raise RuntimeError(f"Feature cache audit failed for {fold}: {failed}")
    return {
        "fold": fold,
        "path": str(path),
        "sha256": sha256(path),
        "manifest_sha256": sha256(manifest_path),
        "required_checks": required,
    }


def command(model: str, feature: dict[str, object], output: Path) -> list[str]:
    script = ROOT / ("scripts/run_pcsa_minimal_model_r4.py" if model == "B0" else "scripts/run_rde_b1.py")
    return [
        sys.executable,
        "-u",
        str(script),
        "--feature-path",
        str(feature["path"]),
        "--output-root",
        str(output),
        "--seed",
        str(SEED),
        "--trajectory-baseline",
        "last_soh",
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
        "--skip-test",
        "--deterministic-strict",
        "--amp",
        "on",
        "--training-fingerprint-path",
        str(output / "training_fingerprint.json"),
    ]


def cell_complete(model: str, output: Path, feature: dict[str, object]) -> bool:
    summary_path = output / "summary.json"
    best_path = output / "best_model.pt"
    manifest_path = output / "run_manifest.json"
    if not all(path.is_file() for path in (summary_path, best_path, manifest_path)):
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        summary.get("test_status") == "sealed_not_evaluated"
        and summary.get("outer_test") == "sealed"
        and manifest.get("feature_sha256") == feature["sha256"]
        and manifest.get("status") == "complete"
        and summary.get("model", "").startswith("rde_b1") == (model == "B1")
    )


def run_cell(model: str, fold: str, feature: dict[str, object], attempt: int) -> int:
    output = DEV_ROOT / model / fold / f"seed{SEED}"
    output.mkdir(parents=True, exist_ok=True)
    if cell_complete(model, output, feature):
        return 0
    log_path = output / "cell.log"
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONUNBUFFERED": "1",
            "WANDB_MODE": "disabled",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nCELL_START {now()} model={model} fold={fold} attempt={attempt}\n")
        log.write(json.dumps({"command": command(model, feature, output)}, ensure_ascii=False) + "\n")
        log.flush()
        process = subprocess.run(
            command(model, feature, output),
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        log.write(f"CELL_EXIT {now()} returncode={process.returncode}\n")
    if process.returncode != 0:
        return process.returncode or 1
    return 0 if cell_complete(model, output, feature) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not AUDIT.is_file() or json.loads(AUDIT.read_text(encoding="utf-8")).get("status") != "PASS":
        raise RuntimeError("P0 audit is not PASS; P1 is locked out")
    features = {fold: feature_info(fold) for fold in FOLDS}
    tasks = [(model, fold) for model in ("B0", "B1") for fold in FOLDS]
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    state: dict[str, object] = {
        "protocol": "B1_RDE_MOIRAI_ANCHOR_V1_P1",
        "status": "RUNNING",
        "total": len(tasks),
        "completed": [],
        "pending": [list(task) for task in tasks],
        "features": features,
        "started_at": now(),
    }
    write_json(STATUS, state)
    for model, fold in tasks:
        output = DEV_ROOT / model / fold / f"seed{SEED}"
        if args.resume and cell_complete(model, output, features[fold]):
            state["completed"].append([model, fold])
            state["pending"].remove([model, fold])
            write_json(STATUS, state)
            continue
        success = False
        last_code = None
        for attempt in (1, 2):
            state["active"] = [model, fold]
            state["attempt"] = attempt
            write_json(STATUS, state)
            code = run_cell(model, fold, features[fold], attempt)
            last_code = code
            if code == 0:
                success = True
                break
            time.sleep(3)
        state.pop("active", None)
        if not success:
            state.update({"status": "FAILED", "failure": [model, fold], "returncode": last_code, "finished_at": now()})
            write_json(STATUS, state)
            return 1
        state["completed"].append([model, fold])
        state["pending"].remove([model, fold])
        write_json(STATUS, state)
    state.update({"status": "COMPLETE", "finished_at": now()})
    write_json(STATUS, state)
    print(json.dumps(state, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

