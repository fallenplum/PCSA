"""Fail-closed B6 P2 entrypoint.

P2 is intentionally not run in this single-seed continuation because P1 Gate
C has not been evaluated with valid source-train OOF branch predictions. This
entrypoint prevents accidental training or publication of an invalid gate.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    summary_path = ROOT / "results/b6_complementarity/P1_SUMMARY.json"
    status = "MISSING_P1"
    if summary_path.is_file():
        status = json.loads(summary_path.read_text(encoding="utf8")).get("status", "UNKNOWN")
    payload = {
        "protocol": "B6_DSAD_V1_P2",
        "status": "NOT_RUN_P1_STOP",
        "reason": f"P1 status={status}; valid source-train OOF Gate C is required before P2",
        "outer_test": "sealed_not_evaluated",
    }
    out = ROOT / "results/b6_gate_dev"
    out.mkdir(parents=True, exist_ok=True)
    (out / "P2_STATUS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
