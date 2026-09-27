"""Run the prompt-permitted strict deterministic AMP-off diagnostic repeats."""

from __future__ import annotations

import json

from run_pcsa_reproducibility_r1 import PROJECT_ROOT, build_assessment, run_cells


ROOT = PROJECT_ROOT / "results/pcsa_reproducibility_r2/amp_off_diagnostic_r2"


def main() -> int:
    payload = run_cells(ROOT, repeats=3, strict=True, amp="off")
    assessment = build_assessment(payload)
    full = {**payload, "assessment": assessment}
    (ROOT / "AMP_OFF_SUMMARY.json").write_text(
        json.dumps(full, indent=2), encoding="utf-8"
    )
    report = [
        "# PCSA Training Reproducibility R2 AMP-off Diagnostic",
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
            "This diagnostic uses strict deterministic flags with AMP disabled. It is not a replacement for the historical AMP-on protocol; it only tests whether disabling AMP removes the strict-mode failure or repeat drift.",
        ]
    )
    (PROJECT_ROOT / "report/PCSA_TRAINING_REPRODUCIBILITY_R2_AMP_OFF.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    (ROOT / "RUN_STATUS.json").write_text(
        json.dumps(
            {
                "protocol": "PCSA_TRAINING_REPRODUCIBILITY_R2_AMP_OFF_DIAGNOSTIC",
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
