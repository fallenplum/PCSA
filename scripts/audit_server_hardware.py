from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "audit/SERVER_HARDWARE.json")
    args = parser.parse_args()
    query = subprocess.run([
        "nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ], capture_output=True, text=True, check=False)
    gpus = []
    for line in query.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 5:
            gpus.append({"index": int(parts[0]), "name": parts[1], "memory_total_mb": int(parts[2]), "memory_free_mb": int(parts[3]), "driver": parts[4]})
    usage = shutil.disk_usage(ROOT)
    payload = {
        "status": "PASS" if gpus and usage.free >= 100 * 1024**3 else "FAIL",
        "gpus": gpus,
        "gpu_parallelism": "one cell per detected GPU; independent cells only",
        "disk_free_gb": usage.free / 1024**3,
        "disk_total_gb": usage.total / 1024**3,
        "minimum_free_disk_gb": 100,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

