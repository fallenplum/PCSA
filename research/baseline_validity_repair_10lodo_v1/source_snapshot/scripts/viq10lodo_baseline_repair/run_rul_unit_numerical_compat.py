"""Explicitly approved RUL LayerNorm numerical-compatible resume worker."""
from __future__ import annotations

import argparse

from . import common as c
from .numerical_compat_execution import DEFAULT_CERTIFICATE, run_registered_fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--certificate", default=DEFAULT_CERTIFICATE)
    parser.add_argument("--certificate-sha256", required=True)
    args = parser.parse_args()
    unit = next(unit for unit in c.units() if unit["name"] == args.name)
    if unit["arm"] != "RUL-Mamba-VIQ":
        raise ValueError("NUMERICAL_COMPAT_WORKER_REQUIRES_RUL_UNIT")
    with c.process_lock(c.PRIVATE / "locks" / (unit["name"] + ".lock")):
        result = run_registered_fit(unit, device=args.device,
                                    certificate_path=args.certificate,
                                    certificate_sha256=args.certificate_sha256)
    print("UNIT_COMPLETE_NUMERICAL_COMPAT", unit["name"], result["successful_updates"], flush=True)


if __name__ == "__main__":
    main()
