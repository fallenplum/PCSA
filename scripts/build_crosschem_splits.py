from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, sha256, stable_hash_lines, write_json
from build_lodo_splits import validation_ids


def main() -> int:
    source = DATA / "corpus.npz"
    with np.load(source, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    names = data["battery_id"].astype(str)
    chemistry = data["chemistry"].astype(str)
    datasets = data["canonical_dataset_id"].astype(str)
    li_datasets = sorted(set(datasets[chemistry == "Li-ion"]))
    source_val = []
    for dataset in li_datasets:
        candidates = sorted(names[(chemistry == "Li-ion") & (datasets == dataset)].tolist())
        source_val.extend(validation_ids(candidates, dataset, 20260908))
    source_val = sorted(source_val)
    val_set = set(source_val)
    source_train = sorted(name for name in names[chemistry == "Li-ion"] if name not in val_set)
    out = DATA / "splits/crosschem"
    cache = ROOT / "cache/crosschem_corpora"
    out.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    index = []
    for target in ("Na-ion", "Zn-ion"):
        test = sorted(names[chemistry == target].tolist())
        split = {"protocol": "Li-only train/validation to sealed cross-chemistry target", "target_chemistry": target, "hash_seed": 20260908, "train": source_train, "val": source_val, "test": test}
        roles = {name: role for role in ("train", "val", "test") for name in split[role]}
        split["split_sha256"] = stable_hash_lines(f"{name}\t{role}" for name, role in sorted(roles.items()))
        split_path = out / f"{target}.json"; write_json(split_path, split)
        mask = (chemistry == "Li-ion") | (chemistry == target)
        payload = {key: value[mask] for key, value in data.items()}
        payload["split"] = np.asarray([roles[name] for name in payload["battery_id"].astype(str)])
        corpus_path = cache / f"{target}.npz"; np.savez_compressed(corpus_path, **payload)
        manifest = {"target": target, "source_corpus_sha256": sha256(source), "corpus_sha256": sha256(corpus_path), "split_sha256": sha256(split_path), "train": len(source_train), "val": len(source_val), "test": len(test), "target_labels_used_during_training_or_selection": False}
        write_json(cache / f"{target}.manifest.json", manifest); index.append(manifest)
    write_json(out / "INDEX.json", {"status": "PASS", "targets": index})
    print(json.dumps({"status": "PASS", "targets": index}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

