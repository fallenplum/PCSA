"""Freeze immutable ancestry and prohibit accidental new training/public leaks."""
from __future__ import annotations
import subprocess
from pathlib import Path
from . import common as C

OLD_TRACKED_PATHS = (
    "report/causal_delta_bridge_20261028", "results/causal_delta_bridge_20261028",
    "scripts/causal_delta_bridge", "src/models/causal_delta_bridge",
    "scripts/prepare_causal_delta_bridge.py", "scripts/run_causal_delta_bridge.py",
    "scripts/finalize_causal_delta_bridge.py", "configs/CAUSAL_DELTA_BRIDGE_20261028.json",
)

def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, encoding="utf-8").strip()

def capture_ancestry():
    C.require(git(C.OLD_ROOT, "rev-parse", "HEAD") == C.BASE, "OLD_HEAD_CHANGED")
    C.require(git(C.ROOT, "branch", "--show-current") == C.BRANCH, "WRONG_NEW_BRANCH")
    C.require(not git(C.OLD_ROOT, "status", "--porcelain", "--", *OLD_TRACKED_PATHS), "OLD_EVIDENCE_DIRTY")
    files = git(C.OLD_ROOT, "ls-files", "--", *OLD_TRACKED_PATHS).splitlines()
    evidence = {f: C.sha(C.OLD_ROOT / f) for f in files}
    identity = {
        "plan_id": "PCSA_TARGET_OBSERVATION_VALIDITY_20261028", "baseline_commit": C.BASE,
        "branch": C.BRANCH, "historical_evidence_sha256": evidence,
        "historical_status": "P1_NO_GO_UNCHANGED", "neural_fits": 0,
        "optimizer_updates": 0, "model_weights_modified": 0, "outer_evaluations": 0,
        "P2_started": False,
        "old_manifest_sha256": C.sha(C.OLD_PRIVATE / "P0_DATA_MANIFEST.json"),
        "old_alignment_sha256": C.sha(C.OLD_PRIVATE / "P0_TARGET_ALIGNMENT_AUDIT.json"),
        "old_execution_lock_sha256": C.sha(C.OLD_ROOT / "report/causal_delta_bridge_20261028/EXECUTION_LOCK.json"),
    }
    C.write(C.PRIVATE / "ANCESTRY.json", identity, exclusive=True)
    C.write(C.REPORT / "ANCESTRY.json", identity, exclusive=True)
    return identity

def verify_ancestry():
    original = C.read(C.PRIVATE / "ANCESTRY.json")
    C.require(git(C.OLD_ROOT, "rev-parse", "HEAD") == C.BASE, "OLD_BRANCH_MOVED")
    for relative, digest in original["historical_evidence_sha256"].items():
        C.require(C.sha(C.OLD_ROOT / relative) == digest, "OLD_EVIDENCE_MODIFIED:" + relative)
        C.require(C.sha(C.ROOT / relative) == digest, "NEW_BRANCH_OVERWROTE_OLD_EVIDENCE:" + relative)
    C.require(C.sha(C.OLD_PRIVATE / "P0_DATA_MANIFEST.json") == original["old_manifest_sha256"], "OLD_DATA_CHANGED")
    return {"status": "PASS", "historical_files_verified": len(original["historical_evidence_sha256"]),
            "baseline_commit": C.BASE, "historical_status": "P1_NO_GO_UNCHANGED"}

def public_path_safety(paths):
    """Scan only exact newly published files, never private raw arrays."""
    index = C.read(C.OLD_PRIVATE / "P0_DATA_MANIFEST.json")
    tokens = list(index["cells"])
    forbidden = ("D:" + "\\develop\\", "D:" + "/develop/", "C:" + "\\Users\\", "C:" + "/Users/",
                 "raw_" + "path_private", "password" + "=", "access_token" + "=", "api_key" + "=")
    checked = []
    for relative in paths:
        path = C.ROOT / relative
        C.require(path.is_file(), "MISSING_PUBLIC_FILE:" + relative)
        C.require(path.suffix.lower() in {".py", ".md", ".json", ".csv", ".jsonl", ".gitignore", ""}, "UNEXPECTED_PUBLIC_BINARY")
        text = path.read_text(encoding="utf-8-sig")
        C.require(not any(bid in text for bid in tokens), "PRIVATE_CELL_ID_IN_PUBLIC_FILE:" + relative)
        C.require(not any(token in text for token in forbidden), "PRIVATE_PATH_OR_SECRET_IN_PUBLIC_FILE:" + relative)
        checked.append({"path": relative, "sha256": C.sha(path)})
    return {"status": "PASS", "files": checked, "raw_data_uploaded": False,
            "per_cell_labels_uploaded": False, "weights_uploaded": False}
