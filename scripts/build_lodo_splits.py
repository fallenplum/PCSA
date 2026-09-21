from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, sha256, stable_hash_lines, write_json


def score(name: str, dataset: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}\t{dataset}\t{name}".encode()).hexdigest()


def validation_ids(names: list[str], dataset: str, seed: int) -> list[str]:
    if len(names) < 10:
        return []
    count = max(1, int(math.floor(len(names) * 0.10 + 0.5)))
    return sorted(names, key=lambda name: score(name, dataset, seed))[:count]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DATA / "corpus.npz")
    parser.add_argument("--output", type=Path, default=DATA / "splits/li_lodo")
    parser.add_argument("--hash-seed", type=int, default=20260908)
    args = parser.parse_args()
    with np.load(args.corpus, allow_pickle=False) as archive:
        names = archive["battery_id"].astype(str)
        chemistry = archive["chemistry"].astype(str)
        datasets = archive["canonical_dataset_id"].astype(str)
    li_names = names[chemistry == "Li-ion"]
    li_datasets = datasets[chemistry == "Li-ion"]
    unique = sorted(set(li_datasets))
    args.output.mkdir(parents=True, exist_ok=True)
    index = []
    for outer in unique:
        test = sorted(li_names[li_datasets == outer].tolist())
        train, val = [], []
        validation_by_dataset = {}
        for dataset in unique:
            if dataset == outer:
                continue
            candidates = sorted(li_names[li_datasets == dataset].tolist())
            selected = validation_ids(candidates, dataset, args.hash_seed)
            selected_set = set(selected)
            val.extend(selected)
            train.extend(name for name in candidates if name not in selected_set)
            validation_by_dataset[dataset] = selected
        train, val = sorted(train), sorted(val)
        roles = [(name, "train") for name in train] + [(name, "val") for name in val] + [(name, "test") for name in test]
        payload = {
            "protocol": "verified-dataset LODO, K=100",
            "outer_test_dataset": outer,
            "hash_seed": args.hash_seed,
            "validation_rule": "n>=10: nearest integer 10% by SHA256(seed,dataset,battery); n<10: all train",
            "train": train, "val": val, "test": test,
            "validation_by_source_dataset": validation_by_dataset,
            "split_sha256": stable_hash_lines(f"{name}\t{role}" for name, role in sorted(roles)),
            "optimization_seeds_share_this_split": [42, 2024, 3407],
        }
        path = args.output / f"{outer}.json"
        write_json(path, payload)
        index.append({"dataset": outer, "path": path.name, "sha256": sha256(path), "train": len(train), "val": len(val), "test": len(test)})
    write_json(args.output / "INDEX.json", {"status": "PASS", "corpus_sha256": sha256(args.corpus), "dataset_count": len(unique), "folds": index})
    print(json.dumps({"status": "PASS", "dataset_count": len(unique), "folds": index}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

