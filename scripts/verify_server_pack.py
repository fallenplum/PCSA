from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, read_json, sha256


def safe_extract(archive: tarfile.TarFile, target: Path) -> None:
    resolved = target.resolve()
    for member in archive.getmembers():
        destination = (target / member.name).resolve()
        if resolved not in destination.parents and destination != resolved:
            raise RuntimeError(f"Unsafe archive member: {member.name}")
    archive.extractall(target)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "dist/SERVER_PACK_MANIFEST.json")
    parser.add_argument("--extract-to", type=Path, default=None)
    args = parser.parse_args()
    archive_path = args.archive.resolve(); manifest = read_json(args.manifest.resolve())
    record = manifest["archives"].get(archive_path.name)
    if not record or sha256(archive_path) != record["sha256"] or archive_path.stat().st_size != record["size_bytes"]:
        raise SystemExit("Archive checksum/size mismatch")
    temporary = Path(tempfile.mkdtemp(prefix="paper_pack_verify_"))
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            safe_extract(archive, temporary)
        data_root = temporary / "paper_canonical_data_v1"
        if data_root.is_dir():
            inner = read_json(data_root / "MANIFEST.json")
            if sha256(data_root / "corpus.npz") != inner["corpus_sha256"]:
                raise RuntimeError("Inner corpus checksum mismatch")
            with np.load(data_root / "corpus.npz", allow_pickle=False) as corpus:
                if len(corpus["battery_id"]) != 701 or not np.all(corpus["cycle_attn_mask"].sum(axis=1) >= 100):
                    raise RuntimeError("Corpus semantic verification failed")
        if args.extract_to:
            destination = args.extract_to.resolve(); destination.mkdir(parents=True, exist_ok=True)
            source = data_root if data_root.is_dir() else temporary
            target = destination / source.name
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite {target}")
            shutil.copytree(source, target)
        result = {"status": "PASS", "archive": str(archive_path), "sha256": record["sha256"], "semantic_corpus_check": data_root.is_dir()}
        print(json.dumps(result, indent=2)); return 0
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

