"""Fail-closed historical-source, canonical-data and release scope audit."""
import hashlib
import json
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PARENT = "f5f96e609ffeff9d7ad7aeed77d19c2410eeb1f2"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main():
    pf = json.loads((ROOT / "audit/M4_PREFLIGHT.json").read_text())
    for path, expected in pf["source_sha256"].items():
        assert sha(ROOT / path) == expected
    tree = subprocess.check_output(["git", "ls-tree", "-r", PARENT], cwd=ROOT, text=True).splitlines()
    selected = []
    for line in tree:
        metadata, path = line.split("\t", 1)
        if path.startswith(("src/", "configs/", "results/m0_", "results/m1_", "results/m2_", "results/m3_", "audit/M0_", "audit/M1_", "audit/M2_", "audit/M3_", "report/M0_", "report/M1_", "report/M2_", "report/M3_")):
            selected.append((path, metadata.split()[2]))
    inputs = "\n".join((ROOT / path).as_posix() for path, blob in selected) + "\n"
    hashes = subprocess.check_output(["git", "hash-object", "--stdin-paths", "--no-filters"],
        input=inputs.encode("utf-8"), cwd=ROOT).decode("ascii").splitlines()
    assert len(hashes) == len(selected)
    for (path, expected), actual in zip(selected, hashes):
        assert actual == expected, path
    checked = len(selected)
    data = ROOT.parent / "battery-tsfm-bdtf-paper/data/paper_canonical_data_v1"
    corpus = sha(data / "corpus.npz")
    for fold, lineage in pf["lineage"].items():
        assert corpus == lineage["corpus_sha256"]
        assert sha(data / f"splits/li_lodo/{fold}.json") == lineage["split_sha256"]
        assert not lineage["outer_test_indexed"] and not lineage["eol_column_loaded"]
    post_scripts = [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted((ROOT / "scripts").glob("*m4*.py"))]
    result = {"status": "PASS", "historical_artifacts_checked": checked, "historical_source_config_evidence_unchanged": True,
        "parent_commit": PARENT, "canonical_corpus_sha256": corpus, "canonical_four_splits_unchanged": True,
        "outer_test": "SEALED_NOT_RUN", "Horizon_Correction": "NOT_RUN", "battery_specific_module": "NOT_RUN",
        "postprocessing_script_sha256": {p: sha(ROOT / p) for p in post_scripts}}
    target = ROOT / "audit/M4_FINAL_SCOPE_AND_PROVENANCE.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
