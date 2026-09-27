"""Run the R2 strict deterministic repeats after an R1 failure."""

from __future__ import annotations

import json
from pathlib import Path

from run_pcsa_reproducibility_r1 import (
    PROJECT_ROOT,
    build_assessment,
    run_cells,
)


STRICT_ROOT = PROJECT_ROOT / "results/pcsa_reproducibility_r2/strict_repeat_r2_trainmean_source"


def main() -> int:
    payload = run_cells(STRICT_ROOT, repeats=3, strict=True, amp="on")
    assessment = build_assessment(payload)
    full = {**payload, "assessment": assessment}
    (STRICT_ROOT / "STRICT_REPEAT_SUMMARY.json").write_text(
        json.dumps(full, indent=2), encoding="utf-8"
    )
    report = [
        "# PCSA Training Reproducibility R2 Strict Deterministic",
        "",
        "## Strict repeat gate",
        "",
        f"- classification: **{assessment['classification']}**",
        f"- complete repeats: {assessment['complete_repeats']}/{assessment['expected_repeats']}",
        f"- validation K100 MAPE (%): {', '.join(f'{value:.9f}' for value in assessment['val_k100_mape_percent']) or 'none'}",
        f"- max-min repeat range (pp): {assessment['val_k100_max_minus_min_pp']}",
        "- outer test: sealed; no test metric was read.",
        "",
        "## Fingerprint equality",
        "",
    ]
    for key, value in assessment["hash_equalities"].items():
        report.append(f"- {key}: `{value}`")
    report.extend(
        [
            "",
            "Strict settings were applied without fallback: CUBLAS_WORKSPACE_CONFIG=:4096:8, deterministic algorithms enabled, cuDNN deterministic mode enabled, benchmark disabled, and TF32 disabled.",
            "",
            "If this gate passes, this mode is the candidate MECHANISM_EXECUTION_MODE_R2. If it fails, the prompt permits only the diagnostic AMP-off repeats before structural decomposition.",
        ]
    )
    (PROJECT_ROOT / "report/PCSA_TRAINING_REPRODUCIBILITY_R2_STRICT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    (STRICT_ROOT / "RUN_STATUS.json").write_text(
        json.dumps(
            {
                "protocol": "PCSA_TRAINING_REPRODUCIBILITY_R2_STRICT",
                "status": assessment["classification"],
                "completed": assessment["classification"] != "INCOMPLETE",
                "outer_test": "sealed_not_evaluated",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(assessment, indent=2))
    return 0 if assessment["classification"] != "INCOMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
