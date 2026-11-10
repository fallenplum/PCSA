"""Bundle completed source-unit audit files without touching model checkpoints.

This stdlib-only helper hashes file bytes. It never imports training code,
deserializes arrays or reads target-role evaluation outputs. Large selected/last
checkpoints retain their separate authenticated transfer transaction.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import tempfile
import time


STAGE = "viq_only_10lodo_baseline_validity_repair_v1"
SUBDIRECTORIES = ("steps", "validations", "journal_compaction", "incidents")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def signature(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "REGULAR_SOURCE_FILE_REQUIRED")
    return (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)


def name_valid(name):
    return isinstance(name, str) and name not in (".", "..") and re.fullmatch(r"[A-Za-z0-9_.-]+", name)


def stable_files(project, unit):
    private = project / ".cache" / STAGE
    root = private / "fits" / unit
    require(root.resolve().is_relative_to(private.resolve()), "SOURCE_UNIT_OUTSIDE_PRIVATE_ROOT")
    files = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix in (".json", ".npz"):
            files[PurePosixPath("fits", unit, path.name).as_posix()] = path
    for subdirectory in SUBDIRECTORIES:
        directory = root / subdirectory
        if not directory.exists():
            continue
        require(not directory.is_symlink() and directory.resolve().is_relative_to(root.resolve()), "UNSAFE_SOURCE_SUBDIRECTORY")
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".npz", ".log"):
                require(path.resolve().is_relative_to(root.resolve()), "SOURCE_FILE_OUTSIDE_UNIT")
                relative = path.relative_to(root).as_posix()
                files[PurePosixPath("fits", unit, relative).as_posix()] = path
    receipt = project / "results" / STAGE / "fits" / (unit + ".json")
    files[PurePosixPath("fit_receipts", unit + ".json").as_posix()] = receipt
    log = private / "logs" / (unit + ".log")
    require(log.is_file(), "COMPLETED_SOURCE_LOG_MISSING")
    files[PurePosixPath("logs", unit + ".log").as_posix()] = log
    require("fits/" + unit + "/history.json" in files, "COMPLETED_SOURCE_HISTORY_MISSING")
    require("fits/" + unit + "/source_validation.npz" in files, "COMPLETED_SOURCE_PREDICTION_MISSING")
    for archive_name, path in files.items():
        require(path.resolve().is_relative_to(project), "SOURCE_FILE_OUTSIDE_PROJECT")
        require(not path.is_symlink(), "SOURCE_LINKS_NOT_ALLOWED")
        require("\\" not in archive_name and ":" not in archive_name, "UNSAFE_ARCHIVE_FILENAME")
        signature(path)
    return files


class HashedReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.hash.update(block)
        return block


def build(project, auxiliary, unit, receipt_sha, stability_seconds=1.0):
    project, auxiliary = Path(project).resolve(), Path(auxiliary).resolve()
    require(name_valid(unit), "REGISTERED_UNIT_NAME_REQUIRED")
    require(re.fullmatch(r"[0-9a-f]{64}", receipt_sha), "REGISTERED_RECEIPT_SHA_REQUIRED")
    receipt_path = project / "results" / STAGE / "fits" / (unit + ".json")
    raw = receipt_path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == receipt_sha, "SOURCE_RECEIPT_SHA_CHANGED")
    receipt = json.loads(raw)
    require(receipt.get("status") == "COMPLETE" and receipt.get("new_fit") is True
            and receipt.get("target_scored") is False and receipt["unit"]["name"] == unit
            and int(receipt["selected_update"]) > 0 and int(receipt["epochs_completed"]) > 0,
            "COMPLETED_NEW_SOURCE_FIT_REQUIRED")
    files = stable_files(project, unit)
    signatures = {name: signature(path) for name, path in files.items()}
    if stability_seconds:
        time.sleep(stability_seconds)
    require(set(files) == set(stable_files(project, unit)), "SOURCE_FILE_SET_NOT_STABLE")
    require(all(signature(files[name]) == value for name, value in signatures.items()), "SOURCE_FILES_NOT_STABLE")
    rows = {}
    for name, path in files.items():
        rows[name] = dict(sha256=sha(path), bytes=signatures[name][0])
        require(signature(path) == signatures[name], "SOURCE_FILE_CHANGED_DURING_HASH")
    require(rows["fits/" + unit + "/history.json"]["sha256"] == receipt["history_sha256"], "SOURCE_HISTORY_SHA_CHANGED")
    require(rows["fits/" + unit + "/source_validation.npz"]["sha256"] == receipt["validation_archive_sha256"],
            "SOURCE_PREDICTION_SHA_CHANGED")
    manifest = dict(schema="completed_source_unit_smallfiles_v1", unit=receipt["unit"],
                    fit_receipt_sha256=receipt_sha, files=rows,
                    source_only=True, arrays_deserialized=False,
                    separate_checkpoints=["selected.pt", "last.pt"], stable_source_log=True)
    payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    manifest_sha = hashlib.sha256(payload).hexdigest()
    destination = auxiliary / "completed_source_bundles" / unit
    require(destination.resolve().is_relative_to(auxiliary), "AUXILIARY_ARCHIVE_OUTSIDE_AUTHORIZED_ROOT")
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / (manifest_sha + ".tar.gz")
    transport_receipt = destination / (manifest_sha + ".transport.json")
    try:
        cached = json.loads(transport_receipt.read_text())
    except (OSError, ValueError):
        cached = {}
    existing_sha = sha(archive) if archive.is_file() else None
    cached_valid = (existing_sha is not None and cached.get("archive_sha256") == existing_sha
                    and cached.get("manifest_sha256") == manifest_sha)
    if not cached_valid:
        with tempfile.NamedTemporaryFile(prefix=manifest_sha + ".", suffix=".building", dir=destination, delete=False) as output:
            temporary = Path(output.name)
            try:
                with gzip.GzipFile(filename="", mode="wb", fileobj=output, compresslevel=1, mtime=0) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w|") as bundle:
                        header = tarfile.TarInfo("MANIFEST.json")
                        header.size = len(payload)
                        header.mode = 0o600
                        bundle.addfile(header, io.BytesIO(payload))
                        for name, path in files.items():
                            require(signature(path) == signatures[name], "SOURCE_FILE_CHANGED_BEFORE_PACK")
                            entry = tarfile.TarInfo(name)
                            entry.size = rows[name]["bytes"]
                            entry.mode = 0o600
                            with path.open("rb") as source:
                                reader = HashedReader(source)
                                bundle.addfile(entry, reader)
                                require(reader.hash.hexdigest() == rows[name]["sha256"], "SOURCE_FILE_CHANGED_DURING_PACK")
                            require(signature(path) == signatures[name], "SOURCE_FILE_CHANGED_DURING_PACK")
                output.flush()
                os.fsync(output.fileno())
            except Exception:
                output.close()
                # Only this helper's uncommitted AUX temporary may be removed.
                require(temporary.resolve().is_relative_to(auxiliary), "UNSAFE_AUX_TEMPORARY")
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(archive)
    require(receipt_path.read_bytes() == raw, "SOURCE_RECEIPT_CHANGED_DURING_PACK")
    require(set(files) == set(stable_files(project, unit))
            and all(signature(files[name]) == value for name, value in signatures.items()), "SOURCE_SNAPSHOT_CHANGED_DURING_PACK")
    archive_sha = existing_sha if cached_valid else sha(archive)
    if not cached_valid:
        with tempfile.NamedTemporaryFile(prefix=manifest_sha + ".", suffix=".json.tmp", dir=destination, delete=False) as output:
            temporary = Path(output.name)
            output.write(json.dumps(dict(archive_sha256=archive_sha, manifest_sha256=manifest_sha)).encode())
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(transport_receipt)
    return dict(status="COMPLETED_SOURCE_BUNDLE_READY", unit=unit, archive_path=str(archive),
                archive_sha256=archive_sha, archive_bytes=archive.stat().st_size,
                manifest_sha256=manifest_sha, fit_receipt_sha256=receipt_sha,
                files=len(rows), uncompressed_file_bytes=sum(row["bytes"] for row in rows.values()),
                helper_sha256=sha(Path(__file__)), source_files_modified=False, checkpoints_read=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--auxiliary", type=Path, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--stability-seconds", type=float, default=1.0)
    args = parser.parse_args()
    require(args.stability_seconds >= 0, "NONNEGATIVE_STABILITY_WINDOW")
    print(json.dumps(build(args.project, args.auxiliary, args.unit, args.receipt_sha256, args.stability_seconds)), flush=True)


if __name__ == "__main__":
    main()
