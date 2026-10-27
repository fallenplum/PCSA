"""Uniform inner scoring after the exact source-selection barrier; no training."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.causal_delta_bridge import common as C
from scripts.causal_delta_bridge.finalize import finalize_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=C.CONFIG)
    parser.add_argument("--stage", choices=("p1a", "p1b"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    C.require(args.config.resolve() == C.CONFIG.resolve(), "REGISTERED_BRIDGE_CONFIG_ONLY")
    result = finalize_stage(args.stage, resume=args.resume)
    print(result["status"], result["decision"]["status"], flush=True)


if __name__ == "__main__":
    main()
