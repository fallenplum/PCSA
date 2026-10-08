"""Post-run scope, immutable data and smoke-isolation checks; no label evaluation."""
import csv
import json
import subprocess
from pathlib import Path
from verify_m0_delivery import ROOT, OUT, AUDIT, read, sha, snapshot, write


def main():
    smoke = ROOT / "results/m0_anchored_mamba2_smoke"
    manifests = list(smoke.glob("R*/*/seed*/run_manifest.json")); assert len(manifests) == 1
    manifest = read(manifests[0]); assert manifest["status"] == "SMOKE_ONLY" and manifest["stage"] == "SMOKE"
    assert manifest["epochs_ran"] == 1 and not manifest["outer_test_accessed"]
    assert not list(smoke.rglob("COMPLETE.json"))
    with (manifests[0].parent / "training_history.csv").open(encoding="utf-8") as f: history = list(csv.DictReader(f))
    assert len(history) == 1 and history[0]["epoch"] == "1"
    assert snapshot() == read(AUDIT / "M0_RESUME_BEFORE_SNAPSHOT.json")
    write(AUDIT / "M0_SMOKE_ISOLATION_AUDIT.json", {"status": "PASS", "variant": "R0", "source_only_small_batch": True,
        "commands": ["python scripts/run_m0_anchored_mamba2.py --smoke --variants R0",
                     "python scripts/run_m0_anchored_mamba2.py --smoke --variants R0 --resume"],
        "epochs_after_resume": 1, "smoke_status": "SMOKE_ONLY", "smoke_complete_markers": 0,
        "formal_evidence_unchanged_after_smoke": True})
    baseline = read(AUDIT / "M0_GIT_PROVENANCE.json")["baseline_head"]
    changed = subprocess.check_output(["git", "diff", baseline, "--name-only"], cwd=ROOT, text=True).splitlines()
    def allowed(name):
        return name in (".gitattributes", ".gitignore", "scripts/m0_common.py") or name.startswith(("audit/M0_", "configs/M0_", "docs/M0_", "report/M0_",
            "report/figures/m0_anchored_mamba2/", "results/m0_anchored_mamba2", "src/models/m0_anchored_mamba2/")) or (name.startswith(("scripts/", "tests/")) and "m0" in name)
    assert all(allowed(name) for name in changed), [name for name in changed if not allowed(name)]
    provenance = read(AUDIT / "M0_GIT_PROVENANCE.json")
    for name, expected in provenance["source_files_sha256"].items():
        assert sha(ROOT / name) == expected, f"historical source changed: {name}"
    data_root = ROOT.parent / "battery-tsfm-bdtf-paper/data/paper_canonical_data_v1"
    lineage = read(AUDIT / "M0_DATA_LINEAGE.json")["folds"]
    assert sha(data_root / "corpus.npz") == lineage["HUST"]["corpus_sha256"]
    for fold, record in lineage.items(): assert sha(data_root / f"splits/li_lodo/{fold}.json") == record["split_sha256"]
    write(AUDIT / "M0_FINAL_SCOPE_AND_DATA_AUDIT.json", {"status": "PASS", "baseline_head": baseline,
        "tracked_change_paths_checked": changed, "historical_baseline_sources_unchanged": True,
        "raw_corpus_and_original_splits_hash_match_P0": True, "raw_values_evaluated_by_this_audit": False,
        "outer_test": "SEALED_NOT_RUN", "old_worktrees": "no checkout/reset/clean or writes performed"})
    print("Smoke isolation, historical-source identity, original corpus/splits and M0-only tracked scope PASS")


if __name__ == "__main__": main()
