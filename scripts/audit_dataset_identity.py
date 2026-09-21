from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, sha256, write_json


DEFAULT_SOURCE = ROOT.parent
LI_CORPUS = "experiments/tsfm_paperlock_v1/pcsa_leakage_safe_mechanism_v1/portable_data/training_folds/fold0/corpus.npz"
METADATA = "experiments/bdtf_v10_degstate/processed/metadata.csv"


def canonical_dataset(file_name: str) -> str:
    prefix = file_name.split("_", 1)[0]
    mapping = {
        "CALCE": "CALCE", "HUST": "HUST", "ISU-ILCC": "ISU_ILCC",
        "MATR": "MATR", "MICH": "MICH", "RWTH": "RWTH", "SNL": "SNL",
        "Stanford": "Stanford_2", "Tongji1": "Tongji", "Tongji2": "Tongji",
        "Tongji3": "Tongji", "UL-PUR": "UL_PUR",
    }
    if prefix not in mapping:
        raise ValueError(f"Unresolved Li dataset identity: {file_name}")
    return mapping[prefix]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    source = args.source_root.resolve()
    corpus_path = source / LI_CORPUS
    metadata_path = source / METADATA
    with np.load(corpus_path, allow_pickle=False) as archive:
        names = archive["file_name"].astype(str)
    metadata: dict[str, dict[str, str]] = {}
    with metadata_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            metadata[row["file_name"]] = row

    rows = []
    unresolved = []
    for name in names:
        resolved = canonical_dataset(name)
        raw = metadata.get(name)
        evidence = raw.get("dataset_name", "") if raw else ""
        normalized_evidence = evidence.replace("-", "_")
        compatible = (
            resolved == evidence
            or resolved == normalized_evidence
            or (resolved == "Tongji" and evidence == "Tongji")
            or (resolved == "Stanford_2" and evidence in {"Stanford", "Stanford_2"})
        )
        if not raw or not compatible:
            unresolved.append(name)
        rows.append({
            "battery_id": name,
            "filename_prefix": name.split("_", 1)[0],
            "canonical_dataset_id": resolved,
            "metadata_dataset_name": evidence,
            "identity_status": "VERIFIED_DATASET" if raw and compatible else "UNRESOLVED",
            "metadata_relative_path": raw.get("relative_path", "") if raw else "",
        })

    out = ROOT / "audit"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "DATASET_IDENTITY_ROWS.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    prefix_map: dict[str, set[str]] = {}
    for row in rows:
        prefix_map.setdefault(row["filename_prefix"], set()).add(row["canonical_dataset_id"])
    counts = Counter(row["canonical_dataset_id"] for row in rows)
    payload = {
        "status": "PASS" if not unresolved and len(counts) == 10 else "FAIL",
        "source_corpus": str(corpus_path),
        "source_corpus_sha256": sha256(corpus_path),
        "metadata": str(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "eligible_li_batteries": len(rows),
        "verified_dataset_count": len(counts),
        "dataset_counts": dict(sorted(counts.items())),
        "filename_prefix_count": len(prefix_map),
        "prefix_is_dataset_one_to_one": False,
        "required_merges": {"Tongji": ["Tongji1", "Tongji2", "Tongji3"]},
        "unresolved": unresolved,
        "lodo_unit": "verified_dataset",
    }
    write_json(out / "DATASET_IDENTITY_AUDIT.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

