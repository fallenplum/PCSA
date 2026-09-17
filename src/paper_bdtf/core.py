from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/paper_canonical_data_v1"
OUTPUTS = ROOT / "outputs"
SEEDS = (42, 2024, 3407)
MANDATORY_MODELS = (
    "DLinear", "CPMLP", "PatchTST", "iTransformer",
    "CPTransformer", "BatteryMFormer", "A0-PM", "Full", "Final",
)
# ``MANDATORY_MODELS`` is retained for reproducing the already completed Li-ion
# lineage matrix.  The selected paper model for all new chemistry experiments is
# Full PCSA; the GRU residual (``Final``) is a retired historical ablation.
CROSSCHEM_PAPER_MODELS = ("A0-PM", "Full")
CROSSCHEM_MODELS = MANDATORY_MODELS[:6] + CROSSCHEM_PAPER_MODELS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash_lines(lines: Iterable[str]) -> str:
    return hashlib.sha256("".join(f"{line}\n" for line in lines).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def git_value(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def load_corpus(path: Path | None = None) -> dict[str, np.ndarray]:
    source = path or DATA / "corpus.npz"
    with np.load(source, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def split_manifest(dataset: str) -> Path:
    return DATA / "splits/li_lodo" / f"{dataset}.json"


def materialize_fold_corpus(dataset: str, cache_root: Path) -> Path:
    source_path = DATA / "corpus.npz"
    split_path = split_manifest(dataset)
    expected = sha256(source_path) + ":" + sha256(split_path)
    output = cache_root / f"{dataset}.npz"
    stamp = output.with_suffix(".manifest.json")
    if output.is_file() and stamp.is_file() and read_json(stamp).get("source_lock") == expected:
        return output
    data = load_corpus(source_path)
    li_mask = data["chemistry"].astype(str) == "Li-ion"
    data = {key: value[li_mask] for key, value in data.items()}
    split = read_json(split_path)
    role = {name: key for key in ("train", "val", "test") for name in split[key]}
    names = data["battery_id"].astype(str)
    if set(names) != set(role):
        missing = sorted(set(names) - set(role))
        extra = sorted(set(role) - set(names))
        raise RuntimeError(f"Split/corpus mismatch missing={missing[:3]} extra={extra[:3]}")
    data["split"] = np.asarray([role[name] for name in names])
    # The official adapter expects file_name; retain identity metadata as well.
    data["file_name"] = data["battery_id"]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    write_json(stamp, {
        "source_lock": expected,
        "source_corpus_sha256": sha256(source_path),
        "split_manifest_sha256": sha256(split_path),
        "materialized_corpus_sha256": sha256(output),
        "counts": {key: int(np.sum(data["split"] == key)) for key in ("train", "val", "test")},
    })
    return output


def cell_dir(dataset: str, model: str, seed: int, stage: str = "li_lodo") -> Path:
    return OUTPUTS / stage / dataset / model / f"seed{seed}"


def done_matches(path: Path, expected: dict[str, str]) -> bool:
    if not path.is_file():
        return False
    current = read_json(path)
    return current.get("status") == "complete" and all(current.get(k) == v for k, v in expected.items())


def visible_gpus() -> list[int]:
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if value and value != "-1":
        return list(range(len([x for x in value.split(",") if x.strip()])))
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    return [int(x.strip()) for x in result.stdout.splitlines() if x.strip().isdigit()]
