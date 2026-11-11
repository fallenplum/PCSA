"""One separately locked TimeV2 source fit."""
import argparse

from . import common as c
from .engine import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    unit = next(unit for unit in c.units() if unit["name"] == args.name)
    with c.process_lock(c.PRIVATE / "locks" / (unit["name"] + ".lock")):
        receipt = fit(unit, args.device)
    print("TIME_V2_UNIT_COMPLETE", unit["name"], receipt["successful_updates"], flush=True)


if __name__ == "__main__":
    main()
