"""Run only the seed-42 Moirai-NoLoRA-PCSA screening cells.

The module uses the existing paper-cell runner with the same Full head
configuration. Its only upstream difference is direct frozen Moirai feature
extraction, without Battery LoRA continued pretraining.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT


TARGETS = ("Na-ion", "Zn-ion")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("crosschem",), default="crosschem")
    parser.add_argument("--gpus", default="auto", help="GPU id passed to child processes")
    args = parser.parse_args()
    if args.gpus == "auto":
        raise SystemExit("Specify --gpus explicitly for the seed42 screening run")
    for target in TARGETS:
        corpus = ROOT / "cache/crosschem_corpora" / f"{target}.npz"
        split = DATA / "splits/crosschem" / f"{target}.json"
        command = [
            sys.executable, "scripts/run_paper_cell.py", "--stage", args.stage,
            "--dataset", target, "--model", "Moirai-NoLoRA-PCSA", "--seed", "42",
            "--corpus", str(corpus), "--split-manifest", str(split),
        ]
        print(f"START {target}/Moirai-NoLoRA-PCSA/seed42", flush=True)
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            return result.returncode
    print("COMPLETE seed42 Moirai-NoLoRA-PCSA screening", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
