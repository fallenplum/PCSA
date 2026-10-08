"""Push only hash-verified COMPLETE cells; partial directories are excluded."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BRANCH = "codex/m4-local-selective-mixing-audit"
SSH = "C:/Windows/System32/OpenSSH/ssh.exe -F D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper/ssh_pcsa_anchor_config -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    pf = read(ROOT / "audit/M4_PREFLIGHT.json")
    for p, h in pf["source_sha256"].items():
        assert sha(ROOT / p) == h
    assert sha(ROOT / "configs/M4_LOCAL_SELECTIVE_MIXING_LOCK.json") == pf["lock_sha256"]
    assert git("branch", "--show-current") == BRANCH
    complete = []
    folders = []
    for marker in sorted((ROOT / "results/m4_local_selective_mixing/fits").glob("*/*/seed*/COMPLETE.json")):
        cell = marker.parent
        m, mm = read(cell / "run_manifest.json"), read(marker)
        assert m["status"] == mm["status"] == "COMPLETE" and not m["outer_test_accessed"]
        assert m["source_sha256"] == pf["source_sha256"] and m["lock_sha256"] == pf["lock_sha256"]
        assert m["lineage"] == pf["lineage"][m["fold"]]
        for p, h in mm["artifacts"].items():
            assert sha(cell / p) == h
        assert sha(cell / "selected_model.pt") == mm["selected_checkpoint_sha256"]
        with (cell / "validation_per_battery.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert all(r["dataset"] != m["fold"] for r in rows)
        identity = hashlib.sha256("\n".join(sorted(r["battery_id"] for r in rows)).encode()).hexdigest()
        assert identity == m["lineage"]["split_id_hashes"]["val"]
        folders.append(str(cell.relative_to(ROOT)))
        complete.append({"variant": m["variant"], "fold": m["fold"], "seed": m["seed"], "complete_marker_sha256": sha(marker)})
    path = ROOT / f"audit/M4_INCREMENTAL_SYNC_{args.batch:03d}.json"
    path.write_text(json.dumps({"status": "VERIFIED_COMPLETE_CELLS_ONLY", "completed_count": len(complete), "cells": complete,
        "formal_budget": 120, "mechanism_gate": "NOT_EVALUATED_UNTIL_ALL_COMPLETE", "partial_cells_excluded": True,
        "weights_and_raw_data_excluded_from_git": True}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    git("add", *folders, str(path.relative_to(ROOT)), "audit/M4_EXECUTION_SOURCE_COMMIT.json", "scripts/sync_m4_completed.py")
    staged = git("diff", "--cached", "--name-only").splitlines()
    assert not any(p.endswith((".pt", ".npz", ".npy")) or p.startswith(("data/", "cache/")) for p in staged)
    git("commit", "-m", f"Sync M4 hash-verified completed evidence: {len(complete)}/120 fits")
    subprocess.run(["git", "-c", f"core.sshCommand={SSH}", "push", "pcsa", BRANCH], cwd=ROOT, check=True)
    head = git("rev-parse", "HEAD")
    remote = git("-c", f"core.sshCommand={SSH}", "ls-remote", "pcsa", f"refs/heads/{BRANCH}").split()[0]
    assert remote == head
    print(json.dumps({"status": "PUSH_VERIFIED", "completed_fits": len(complete), "head": head}))


if __name__ == "__main__":
    main()
