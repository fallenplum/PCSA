from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, MANDATORY_MODELS, ROOT, read_json, sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("local-package", "server"), default="local-package")
    args = parser.parse_args()
    checks = {}
    manifest = DATA / "MANIFEST.json"
    identity = ROOT / "audit/DATASET_IDENTITY_AUDIT.json"
    dependency = ROOT / "audit/BASELINE_DATA_DEPENDENCY_AUDIT.json"
    index = DATA / "splits/li_lodo/INDEX.json"
    checks["dataset_identity_gate"] = identity.is_file() and read_json(identity).get("status") == "PASS"
    checks["canonical_corpus_gate"] = manifest.is_file() and read_json(manifest).get("status") == "complete" and read_json(manifest).get("corpus_sha256") == sha256(DATA / "corpus.npz")
    checks["baseline_dependency_gate"] = dependency.is_file() and read_json(dependency).get("status") == "PASS"
    checks["split_gate"] = index.is_file() and read_json(index).get("status") == "PASS" and read_json(index).get("dataset_count") == 10
    checks["paper_repo_gate"] = all((ROOT / path).is_file() for path in (
        "scripts/run_paper_cell.py", "scripts/run_li_lodo_matrix.py", "scripts/finalize_li_lodo.py",
        "configs/baselines.json", "configs/paper_models.json", "baselines/BatteryMFormer/run_main.py",
    ))
    checks["config_model_gate"] = tuple(read_json(ROOT / "configs/matrix.json")["models"]) == MANDATORY_MODELS
    excluded_roots = {"data", "dist", "outputs", "logs", "checkpoints", "cache"}
    checks["git_safety_gate"] = not any(
        path.stat().st_size > 100 * 1024**2
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.parts and path.relative_to(ROOT).parts[0] not in excluded_roots
    )
    if args.mode == "server":
        hardware = ROOT / "audit/SERVER_HARDWARE.json"
        checks["server_hardware_gate"] = hardware.is_file() and read_json(hardware).get("status") == "PASS"
    payload = {
        "status": "READY-FOR-LI-LODO" if all(checks.values()) else "NOT-READY",
        "mode": args.mode, "checks": checks,
        "next_command": "python scripts/run_li_lodo_matrix.py --resume --gpus auto" if all(checks.values()) else None,
    }
    write_json(ROOT / "audit/PREFLIGHT_PAPER_MATRIX.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "READY-FOR-LI-LODO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
