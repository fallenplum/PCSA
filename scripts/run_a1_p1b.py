"""Fail-closed P1B entrypoint; P1B is legal only after P1A passes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1]); args = ap.parse_args(); root = args.repo_root.resolve()
    gate = json.loads((root / "results/a1_p1a/P1A_GATE.json").read_text(encoding="utf-8"))
    if not gate.get("p1b_allowed", False):
        print(json.dumps({"status": "SKIPPED_P1A_GATE_FAILED", "reason": "P1A gate did not pass"}, ensure_ascii=False)); return
    raise RuntimeError("P1B implementation is intentionally fail-closed until P1A passes")


if __name__ == "__main__": main()
