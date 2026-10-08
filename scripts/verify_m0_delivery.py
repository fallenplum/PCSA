"""Verify stored M0 evidence using stdlib; package only M0 lightweight files."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m0_anchored_mamba2"
AUDIT = ROOT / "audit"


def read(path): return json.loads(path.read_text(encoding="utf-8"))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def audit(evidence_only=False):
    p0 = read(AUDIT / "M0_PROTOCOL_AUDIT.json")
    assert p0["status"] == "PASS" and p0["tests"] == {"tests": 23, "errors": 0, "failures": 0, "skipped": 0}
    assert sha(ROOT / "configs/M0_ANCHORED_MAMBA2_LOCK.json") == p0["lock_sha256"]
    for name, expected in p0["source_sha256"].items(): assert sha(ROOT / name) == expected, name
    final = read(OUT / "M0_COMPLETION.json"); assert final["status"] == "COMPLETE"
    markers = sorted(OUT.glob("R*/*/seed*/COMPLETE.json")); cells = []; groups = {}
    for marker_path in markers:
        run = marker_path.parent; marker = read(marker_path); manifest = read(run / "run_manifest.json")
        assert marker["status"] == manifest["status"] == "COMPLETE"
        assert not manifest["outer_test_accessed"] and manifest["scope"] == "development_source_validation"
        assert manifest["source_sha256"] == p0["source_sha256"] and manifest["lock_sha256"] == p0["lock_sha256"]
        for key, expected in p0["data_hashes"][manifest["fold"]].items(): assert manifest["lineage"][key] == expected
        group_key = (manifest["fold"], manifest["seed"])
        groups.setdefault(group_key, []).append((manifest, read(run / "training_order_hashes.json")))
        for name, expected in marker["artifact_sha256"].items(): assert sha(run / name) == expected, str(run / name)
        if not evidence_only: assert sha(run / "selected_model.pt") == marker["selected_checkpoint_sha256"]
        with (run / "validation_per_battery.csv").open(encoding="utf-8") as f: batteries = list(csv.DictReader(f))
        assert len({b["battery_id"] for b in batteries}) == len(batteries)
        assert all(b["scope"] == "development_source_validation" and b["dataset"] != manifest["fold"] for b in batteries)
        domains = sorted({b["dataset"] for b in batteries})
        macro = sum(sum(float(b["mape_percent"]) for b in batteries if b["dataset"] == d) /
            sum(b["dataset"] == d for b in batteries) for d in domains) / len(domains)
        assert abs(macro - read(run / "validation_metrics.json")["dataset_macro_mape_percent"]) < 1e-9
        cells.append({"run": str(run.relative_to(ROOT)), "selected_checkpoint_sha256": marker["selected_checkpoint_sha256"],
            "selected_checkpoint_locally_verified": not evidence_only})
    assert len(markers) == 32, f"expected 16 P1 + 16 added P2 fits, found {len(markers)}"
    for group in groups.values():
        common = min(len(order) for manifest, order in group)
        first, order = group[0]
        for manifest, candidate_order in group[1:]:
            assert manifest["initial_shared_sha256"] == first["initial_shared_sha256"]
            assert manifest["lineage"] == first["lineage"] and manifest["hyperparameters"] == first["hyperparameters"]
            assert candidate_order[:common] == order[:common]
    for name, expected in final["completion_markers_sha256"].items(): assert sha(OUT / name / "COMPLETE.json") == expected
    return {"status": "PASS", "verified_formal_fits": len(cells), "decision": final["decision"],
        "mode": "LIGHTWEIGHT_EVIDENCE_ONLY_WEIGHT_NOT_VERIFIED" if evidence_only else "FULL_LOCAL_WITH_SELECTED_WEIGHTS",
        "outer_test": "SEALED_NOT_RUN", "paired_fold_seed_groups_verified": len(groups), "cells": cells}


def snapshot():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(OUT.glob("R*/*/seed*/*"))
            if p.is_file() and p.suffix not in (".pt", ".tmp")}


def package():
    audit(False)
    paths = set()
    for directory in ("audit", "report", "docs"):
        paths.update(p for p in (ROOT / directory).glob("M0_*") if p.is_file())
    for directory in (OUT, ROOT / "results/m0_anchored_mamba2_smoke", ROOT / "report/figures/m0_anchored_mamba2"):
        paths.update(p for p in directory.rglob("*") if p.is_file() and p.suffix not in (".pt", ".tmp", ".pyc"))
    for pattern in ("scripts/*m0*.py", "tests/test_m0_anchored_mamba2.py", "src/models/m0_anchored_mamba2/*.py",
                    "src/models/n1_history_query/*.py", "configs/M0_ANCHORED_MAMBA2_LOCK.json", ".gitattributes"):
        paths.update(ROOT.glob(pattern))
    # P0 consults this single historical initialization-identity reference.
    # It is a dependency, never a reused M0 metric or fitted checkpoint.
    paths.add(ROOT / "results/t1_target_coordinate_matched/A1_true_anchor/HUST/seed2024/run_manifest.json")
    entries = {str(p.relative_to(ROOT)).replace("\\", "/"): {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(paths)}
    assert all(not name.startswith(("data/", "cache/")) for name in entries)
    manifest = {"status": "PACKAGED_LIGHTWEIGHT_EVIDENCE", "files": entries,
        "selected_weights": "retained locally with SHA; not included in Git or ZIP",
        "raw_data": "external immutable canonical corpus; see M0_DATA_LINEAGE.json",
        "git_head_at_packaging": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    destination = ROOT / "deliverables/M0_Anchored_Mamba2_Fair_Revalidation_20261008.zip"
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in entries: z.write(ROOT / name, name)
        z.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(entries) + 1
        for name, entry in entries.items():
            content = z.read(name)
            assert len(content) == entry["bytes"] and hashlib.sha256(content).hexdigest() == entry["sha256"]
    verification = {"status": "PASS", "zip_path": str(destination), "zip_sha256": sha(destination),
        "zip_bytes": destination.stat().st_size, "evidence_file_count": len(entries), "zip_entry_count": len(entries) + 1,
        "all_entries_reopened_hash_verified": True, "git_head_at_packaging": manifest["git_head_at_packaging"]}
    write(destination.with_suffix(".verification.json"), verification)
    print(json.dumps(verification))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-only", action="store_true")
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--verify-resume", action="store_true")
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        write(AUDIT / "M0_RESUME_BEFORE_SNAPSHOT.json", snapshot()); return
    if args.verify_resume:
        before = read(AUDIT / "M0_RESUME_BEFORE_SNAPSHOT.json"); after = snapshot()
        assert before == after, "completed fit evidence changed during --resume replay"
        write(AUDIT / "M0_RESUME_REPLAY_AUDIT.json", {"status": "PASS", "completed_fit_files_unchanged": len(before),
            "commands": ["python scripts/run_m0_anchored_mamba2.py --stage p1 --resume", "python scripts/run_m0_anchored_mamba2.py --stage p2 --resume"],
            "formal_training_repeated": False})
        print("Resume evidence unchanged"); return
    if args.package: package(); return
    result = audit(args.evidence_only)
    if not args.evidence_only: write(AUDIT / "M0_FINAL_ARTIFACT_AUDIT.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}))


if __name__ == "__main__": main()
