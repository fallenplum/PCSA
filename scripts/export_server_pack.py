from __future__ import annotations

import argparse
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, sha256, write_json


def add_tree(archive: tarfile.TarFile, source: Path, arcname: str) -> None:
    archive.add(source, arcname=arcname, recursive=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    data_archive = output / "paper_canonical_data_v1.tar.gz"
    seed_archive = output / "paper_seed_assets_v1.tar.gz"
    with tarfile.open(data_archive, "w:gz") as archive:
        add_tree(archive, DATA, "paper_canonical_data_v1")
    with tarfile.open(seed_archive, "w:gz") as archive:
        for relative in ("configs", "research", "audit/BASELINE_CONFIG_LOCK.md"):
            add_tree(archive, ROOT / relative, relative)
    files = {path.name: {"sha256": sha256(path), "size_bytes": path.stat().st_size} for path in (data_archive, seed_archive)}
    manifest = {
        "status": "complete", "version": "server_pack_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "archives": files,
        "data_manifest_sha256": sha256(DATA / "MANIFEST.json"),
        "git_policy": "archives are transfer-only and ignored by Git",
        "contains_credentials_or_server_address": False,
    }
    write_json(output / "SERVER_PACK_MANIFEST.json", manifest)
    (output / "SHA256SUMS.txt").write_text("".join(f"{value['sha256']}  {name}\n" for name, value in sorted(files.items())), encoding="ascii")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

