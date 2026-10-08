"""Record verified COMPLETE bytes before/after an external process interruption."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--after", action="store_true")
    args = parser.parse_args()
    target = ROOT / "audit/M4_EXTERNAL_INTERRUPTION_RESUME_BOUNDARY.json"
    if args.after:
        before = json.loads(target.read_text())
        for path, expected in before["completed_artifact_sha256"].items():
            assert digest(ROOT / path) == expected, path
        result = {"status": "PASS", "verified_unchanged_complete_artifacts": len(before["completed_artifact_sha256"]),
            "completed_cells_unchanged": before["completed_cells"], "resumed_partial_cell": before["partial_cells"],
            "earlier_complete_cells_not_retrained": True, "boundary": target.name}
        (ROOT / "audit/M4_EXTERNAL_INTERRUPTION_RESUME_VERIFICATION.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result)
        return
    assert not target.exists(), "do not overwrite original interruption evidence"
    hashes, cells = {}, 0
    base = ROOT / "results/m4_local_selective_mixing/fits"
    for marker in sorted(base.glob("*/*/seed*/COMPLETE.json")):
        m = json.loads(marker.read_text())
        for p, expected in m["artifacts"].items():
            artifact = marker.parent / p
            actual = digest(artifact)
            assert actual == expected
            hashes[artifact.relative_to(ROOT).as_posix()] = actual
        assert digest(marker.parent / "selected_model.pt") == m["selected_checkpoint_sha256"]
        hashes[marker.relative_to(ROOT).as_posix()] = digest(marker)
        cells += 1
    partial = []
    for manifest in sorted(base.glob("*/*/seed*/run_manifest.json")):
        if not (manifest.parent / "COMPLETE.json").exists():
            m = json.loads(manifest.read_text())
            partial.append({"path": manifest.parent.relative_to(ROOT).as_posix(), "last_epoch": m.get("last_epoch"),
                            "resume_checkpoint_sha256": digest(manifest.parent / "resume.pt")})
    value = {"status": "EXTERNAL_PROCESS_ABSENT_CHECKPOINT_RESUME", "completed_cells": cells,
        "completed_artifact_sha256": hashes, "partial_cells": partial,
        "previous_process_status": json.loads((ROOT / "audit/M4_PROCESS_STATUS.json").read_text()),
        "evidence": "WSL process listing contains neither recorded supervisor nor scientific runner; log has no controlled exit or failure",
        "interruption_cause": "UNKNOWN; do not infer sleep, OOM, crash or intentional cancellation", "observed_at_unix": time.time(),
        "no_protocol_or_source_change": True, "resume_rule": "restore saved CPU/CUDA/loader/python/numpy RNG and optimizer/scaler; skip COMPLETE cells"}
    target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print({"completed_cells": cells, "partial_cells": partial})


if __name__ == "__main__":
    main()
