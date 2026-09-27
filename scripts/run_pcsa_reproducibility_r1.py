"""Run and audit the R2 prompt's R1 exact-repeat reproducibility gate.

The five cells are deliberately launched as separate Python processes and use
fresh output directories.  Outer test evaluation remains sealed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROBE = PROJECT_ROOT / "scripts/run_moirai_battery_adapter_probe.py"
DEGRADATION_QUERYFORMER = PROJECT_ROOT / "src/models/degradation_queryformer/model.py"
FEATURE_PATH = (
    PROJECT_ROOT.parent
    / "battery-tsfm-bdtf-paper"
    / "outputs/li_lodo/CALCE/_shared/seed2024/features/moirai_features.npz"
)
R1_ROOT = PROJECT_ROOT / "results/pcsa_reproducibility_r2/exact_repeat_r1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_command(output_root: Path, fingerprint_path: Path, strict: bool, amp: str) -> list[str]:
    command = [
        sys.executable,
        "-u",
        str(PROBE),
        "--feature-path",
        str(FEATURE_PATH),
        "--output-root",
        str(output_root),
        "--seed",
        "2024",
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
        "both",
        "--no-state-summary",
        "--state-mode",
        "true",
        "--state-summary-mode",
        "off",
        "--state-feature-mask",
        "1,1,1,1,1,1,1,1,1,1,1",
        "--stage-pooling",
        "pyramid",
        "--latent-delta-mode",
        "both",
        "--skip-test",
        "--training-fingerprint-path",
        str(fingerprint_path),
        "--amp",
        amp,
    ]
    if strict:
        command.append("--deterministic-strict")
    return command


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_cells(root: Path, repeats: int, strict: bool, amp: str) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    cells: list[dict[str, Any]] = []
    for repeat in range(repeats):
        output_root = root / f"repeat{repeat}"
        fingerprint_path = output_root / "training_fingerprint.json"
        summary_path = output_root / "summary.json"
        manifest_path = output_root / "run_manifest.json"
        status_path = output_root / "runner_status.json"
        output_root.mkdir(parents=True, exist_ok=True)
        command = canonical_command(output_root, fingerprint_path, strict, amp)
        command_record = {
            "protocol": "PCSA_TRAINING_REPRODUCIBILITY_R2_R1",
            "repeat": repeat,
            "strict": strict,
            "amp": amp,
            "command": command,
            "feature_path": str(FEATURE_PATH),
            "feature_sha256": sha256(FEATURE_PATH),
            "source_hashes": {
                "probe.py": sha256(PROBE),
                "moirai_adapter_model.py": sha256(
                    PROJECT_ROOT / "src/models/moirai_battery_adapter/model.py"
                ),
                "degradation_queryformer_model.py": sha256(
                    DEGRADATION_QUERYFORMER
                ),
            },
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (output_root / "diagnostic_command.json").write_text(
            json.dumps(command_record, indent=2), encoding="utf-8"
        )
        existing_summary = load_json(summary_path)
        existing_fp = load_json(fingerprint_path)
        if (
            existing_summary is not None
            and existing_fp is not None
            and load_json(manifest_path) is not None
            and load_json(manifest_path).get("status") == "complete"
        ):
            cells.append(
                {
                    "repeat": repeat,
                    "status": "reused_complete",
                    "returncode": 0,
                    "summary": existing_summary,
                    "fingerprint": existing_fp,
                }
            )
            continue
        started = time.perf_counter()
        stdout_path = output_root / "runner_stdout.log"
        stderr_path = output_root / "runner_stderr.log"
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=stdout,
                stderr=stderr,
                check=False,
                env=os.environ.copy(),
            )
        status = {
            **command_record,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "seconds": time.perf_counter() - started,
            "returncode": completed.returncode,
            "status": "complete" if completed.returncode == 0 else "failed",
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        cells.append(
            {
                "repeat": repeat,
                "status": status["status"],
                "returncode": completed.returncode,
                "seconds": status["seconds"],
                "summary": load_json(summary_path),
                "fingerprint": load_json(fingerprint_path),
            }
        )
    return {
        "protocol": "PCSA_TRAINING_REPRODUCIBILITY_R2_R1",
        "strict": strict,
        "amp": amp,
        "feature_path": str(FEATURE_PATH),
        "feature_sha256": sha256(FEATURE_PATH),
        "source_hashes": {
            "probe.py": sha256(PROBE),
            "moirai_adapter_model.py": sha256(
                PROJECT_ROOT / "src/models/moirai_battery_adapter/model.py"
            ),
            "degradation_queryformer_model.py": sha256(
                DEGRADATION_QUERYFORMER
            ),
        },
        "cells": cells,
    }


def values(cells: list[dict[str, Any]], field: str) -> list[Any]:
    result = []
    for cell in cells:
        fingerprint = cell.get("fingerprint") or {}
        result.append(fingerprint.get(field))
    return result


def all_equal(items: list[Any]) -> bool:
    return bool(items) and all(item == items[0] for item in items[1:])


def build_assessment(payload: dict[str, Any]) -> dict[str, Any]:
    cells = payload["cells"]
    complete = [
        cell
        for cell in cells
        if cell.get("returncode", 1) == 0 and cell.get("summary") and cell.get("fingerprint")
    ]
    k100 = [
        float((cell["summary"] or {})["val_k100_mape_percent"])
        for cell in complete
    ]
    init_equal = all_equal(values(complete, "initialization_hash"))
    trainable_equal = all_equal(values(complete, "initial_trainable_state_hash"))
    train_index_equal = all_equal(values(complete, "train_index_order_hash"))
    sampler_equal = all_equal(values(complete, "first_epoch_sampler_order_hash"))
    first_batch_equal = all_equal(
        [
            json.dumps((cell["fingerprint"] or {}).get("first_five_batch_hashes"), sort_keys=True)
            for cell in complete
        ]
    )
    first_forward_equal = all_equal(values(complete, "first_forward_prediction_hash")) and all_equal(
        [round(float(value), 12) for value in values(complete, "first_forward_loss")]
    )
    post_step_equal = all_equal(values(complete, "post_first_step_parameter_hash"))
    max_min = max(k100) - min(k100) if k100 else None
    if len(complete) != len(cells):
        classification = "INCOMPLETE"
    elif init_equal and sampler_equal and first_forward_equal and max_min is not None and max_min <= 0.01:
        classification = "PASS_STRICT"
    elif init_equal and train_index_equal and sampler_equal and first_batch_equal and max_min is not None and max_min <= 0.03:
        classification = "PASS_STATISTICAL"
    else:
        classification = "FAIL"
    return {
        "complete_repeats": len(complete),
        "expected_repeats": len(cells),
        "val_k100_mape_percent": k100,
        "val_k100_max_minus_min_pp": max_min,
        "hash_equalities": {
            "initialization": init_equal,
            "initial_trainable_state": trainable_equal,
            "train_index_order": train_index_equal,
            "first_epoch_sampler_order": sampler_equal,
            "first_five_batches": first_batch_equal,
            "first_forward": first_forward_equal,
            "post_first_step_parameters": post_step_equal,
        },
        "classification": classification,
        "outer_test": "sealed_not_evaluated",
    }


def write_outputs(payload: dict[str, Any], root: Path) -> dict[str, Any]:
    assessment = build_assessment(payload)
    full = {**payload, "assessment": assessment}
    (root / "REPEAT_SUMMARY.json").write_text(
        json.dumps(full, indent=2), encoding="utf-8"
    )
    report = [
        "# PCSA Training Reproducibility R2",
        "",
        "## R1 exact-repeat gate",
        "",
        f"- classification: **{assessment['classification']}**",
        f"- complete repeats: {assessment['complete_repeats']}/{assessment['expected_repeats']}",
        f"- validation K100 MAPE (%): {', '.join(f'{value:.9f}' for value in assessment['val_k100_mape_percent']) or 'none'}",
        f"- max-min repeat range (pp): {assessment['val_k100_max_minus_min_pp']}",
        "- outer test: sealed; no test metric was read.",
        "",
        "## Fingerprint gate",
        "",
    ]
    for key, value in assessment["hash_equalities"].items():
        report.append(f"- {key}: `{value}`")
    report.extend(
        [
            "",
            "## Interpretation",
            "",
            "The gate thresholds are engineering thresholds from the R2 protocol, not statistical significance thresholds.",
            "If this result is FAIL, the next permitted phase is R2 strict deterministic mode; no structural mechanism decomposition is opened before that gate.",
        ]
    )
    (PROJECT_ROOT / "report/PCSA_TRAINING_REPRODUCIBILITY_R2.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    status = {
        "protocol": "PCSA_TRAINING_REPRODUCIBILITY_R2_R1",
        "status": assessment["classification"],
        "completed": assessment["classification"] in {"PASS_STRICT", "PASS_STATISTICAL", "FAIL"},
        "outer_test": "sealed_not_evaluated",
    }
    (root / "RUN_STATUS.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return full


def main() -> int:
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(FEATURE_PATH)
    payload = run_cells(R1_ROOT, repeats=5, strict=False, amp="on")
    full = write_outputs(payload, R1_ROOT)
    print(json.dumps(full["assessment"], indent=2))
    return 0 if full["assessment"]["classification"] != "INCOMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
