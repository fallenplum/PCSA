from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, git_value, sha256, write_json
from run_li_lodo_matrix import models_for_group


FORBIDDEN_SUFFIXES = {".pt", ".pth", ".safetensors", ".npy", ".npz", ".pkl", ".ckpt"}


def validate_relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "outputs":
        raise RuntimeError(f"Unsafe result-pack path: {value}")
    return path


def member_sha256(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    digest = hashlib.sha256()
    stream = archive.extractfile(member)
    if stream is None:
        raise RuntimeError(f"Cannot read archive member: {member.name}")
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def import_archive(archive_path: Path, expected_commit: str, allow_partial: bool = False) -> dict:
    with tarfile.open(archive_path, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}
        manifest_member = members.get("RESULT_PACK_MANIFEST.json")
        if manifest_member is None:
            raise RuntimeError("Missing RESULT_PACK_MANIFEST.json")
        stream = archive.extractfile(manifest_member)
        if stream is None:
            raise RuntimeError("Unreadable result pack manifest")
        manifest = json.loads(stream.read().decode("utf-8"))
        if manifest.get("schema_version") != "result_pack_v1":
            raise RuntimeError("Unsupported result pack schema")
        if not manifest.get("complete_group") and not allow_partial:
            raise RuntimeError("Partial pack is backup-only; pass --allow-partial to import without finalization eligibility")
        if manifest.get("source_git_commit") != expected_commit:
            raise RuntimeError(f"Source commit mismatch: pack={manifest.get('source_git_commit')} local={expected_commit}")
        entries = manifest.get("entries", [])
        group = manifest.get("group")
        stage = manifest.get("stage")
        if group not in {"baselines", "paper"} or stage != "li_lodo":
            raise RuntimeError(f"Unsupported result pack scope: group={group} stage={stage}")
        allowed_models = set(models_for_group(group))
        expected_names = {"RESULT_PACK_MANIFEST.json"}
        verified = []
        for entry in entries:
            path = validate_relative_path(entry["relative_path"])
            expected_prefix = (
                "outputs", stage, str(entry.get("dataset")), str(entry.get("model")),
                f"seed{entry.get('seed')}",
            )
            if tuple(path.parts[:5]) != expected_prefix or entry.get("model") not in allowed_models:
                raise RuntimeError(f"Entry metadata/path mismatch: {path}")
            if path.suffix.lower() in FORBIDDEN_SUFFIXES or entry.get("size_bytes", 0) > 20 * 1024**2:
                raise RuntimeError(f"Forbidden result-pack payload: {path}")
            if entry.get("formal_table_eligible") is not True:
                raise RuntimeError(f"Non-formal entry: {path}")
            if entry.get("source_git_commit") != expected_commit:
                raise RuntimeError(f"Entry commit mismatch: {path}")
            member = members.get(path.as_posix())
            if member is None or member.size != entry["size_bytes"] or member_sha256(archive, member) != entry["sha256"]:
                raise RuntimeError(f"Manifest hash/size mismatch: {path}")
            expected_names.add(path.as_posix())
            target = ROOT.joinpath(*path.parts)
            if target.exists() and sha256(target) != entry["sha256"]:
                raise RuntimeError(f"RESULT-PACK-CONFLICT: {path}")
            verified.append((path, target, entry["sha256"]))
        unexpected = set(members) - expected_names
        if unexpected:
            raise RuntimeError(f"Unexpected archive payload: {sorted(unexpected)[:3]}")
        temporary = Path(tempfile.mkdtemp(prefix="result_pack_import_"))
        try:
            for path, target, _ in verified:
                if target.exists():
                    continue
                member = members[path.as_posix()]
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Unreadable member: {path}")
                temp_target = temporary.joinpath(*path.parts)
                temp_target.parent.mkdir(parents=True, exist_ok=True)
                with temp_target.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
            imported = 0; skipped = 0
            for path, target, checksum in verified:
                if target.exists():
                    skipped += 1; continue
                source = temporary.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                if sha256(target) != checksum:
                    raise RuntimeError(f"Post-copy hash mismatch: {path}")
                imported += 1
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
    return {"status": "PASS", "archive": str(archive_path), "group": manifest["group"], "complete_group": manifest["complete_group"], "imported_files": imported, "identical_files_skipped": skipped, "source_git_commit": expected_commit}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-source-commit", default="")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    archive = args.archive if args.archive.is_absolute() else ROOT / args.archive
    expected = args.expected_source_commit or git_value("rev-parse", "HEAD")
    result = import_archive(archive.resolve(), expected, args.allow_partial)
    write_json(ROOT / "audit/RESULT_PACK_IMPORT_AUDIT.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
