"""Fail-closed entry point for the B2 ten-fold confirmatory audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P2 only after the locked P1 gates pass.")
    parser.add_argument("--p1-summary", type=Path, default=ROOT / "results/latent_regime_p1/FINAL_SUMMARY.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/latent_regime_p2")
    args = parser.parse_args()
    summary = json.loads(args.p1_summary.read_text(encoding="utf-8"))
    if not bool(summary.get("decision", {}).get("p1_passed", False)):
        payload = {
            "protocol": "B2_LATENT_REGIME_DISCOVERABILITY_V1_P2",
            "status": "NOT_OPENED_P1_GATE_INSUFFICIENT",
            "p1_status": summary.get("status"),
            "reason": "P1 requires at least two of the three fixed evidence gates; no P2 computation is permitted.",
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 2
    raise RuntimeError(
        "P1 passed, but this checkout intentionally has no unapproved P2 implementation. "
        "Add the locked ten-fold bootstrap runner before opening P2."
    )


if __name__ == "__main__":
    raise SystemExit(main())
