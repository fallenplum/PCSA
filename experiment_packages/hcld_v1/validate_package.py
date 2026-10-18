"""Validate package bytes/configuration only, not model or data correctness."""
from pathlib import Path
import hashlib, json

def main() -> None:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, record in manifest["files"].items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing package file: {name}")
        raw = path.read_bytes()
        if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Package identity mismatch: {name}")
    p = json.loads((root / "protocol_proposal.json").read_text(encoding="utf-8"))
    expected = len(p["tasks"]) * len(p["training"]["seed_screen"]) * len(p["phase_P1"]["variants"])
    if p["phase_P1"]["fit_cells_default"] != expected:
        raise ValueError("P1 fit-count mismatch")
    if p["training"]["initial_microbatch"] * p["training"]["gradient_accumulation"] != p["training"]["effective_batch"]:
        raise ValueError("Effective batch mismatch")
    print(json.dumps({"package_integrity": "PASS", "checked_files": len(manifest["files"]),
                      "default_P1_cells": expected, "model_tests_run": False,
                      "battery_training_run": False}, ensure_ascii=False))
if __name__ == "__main__":
    main()
