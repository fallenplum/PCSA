"""Prepare the canonical-prefix / legacy-processed-future bridge, no training."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.causal_delta_bridge import common as C
from scripts.causal_delta_bridge.data import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=C.CONFIG)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    C.require(args.config.resolve() == C.CONFIG.resolve(), "REGISTERED_BRIDGE_CONFIG_ONLY")
    result = prepare(resume=args.resume)
    print(result["status"], "eligible", result["eligible_batteries"], flush=True)


if __name__ == "__main__":
    main()
