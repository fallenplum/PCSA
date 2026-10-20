"""Single-attempt bounded acquisition of fixed official TabPFN v2 assets.

Only stdlib. No installation, repository code execution, research-data access,
checkpoint deserialization, training or inference. Importing performs no I/O.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import urllib.request
import zipfile


REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / ".cache/autonomous_research_20261020/kim_tabpfn_source_v1/assets"
PUBLIC = REPO / "report/autonomous_research_20261020/kim_tabpfn_source_v1/ASSET_ACQUISITION.json"
CODE_COMMIT = "9b8f498fef327548c51c17edb747f705fc7dcaac"
CODE_URL = f"https://codeload.github.com/PriorLabs/TabPFN/zip/{CODE_COMMIT}"
MODEL_REVISION = "4972a65a1b30806315c6f92499959ffbfc69a673"
MODEL_URL = f"https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/{MODEL_REVISION}/tabpfn-v2-regressor.ckpt"
MODEL_BYTES = 44390977
MODEL_SHA = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
PYPROJECT_SHA = "02564e01bfb9c9be81bab371b46d9edcd49291ccdec449ebb3677ea6547411da"
CODE_LIMIT = 20 * 1024 * 1024
SOURCE_LIMIT = 20 * 1024 * 1024
MODEL_LIMIT = 50 * 1024 * 1024
CHUNK = 1024 * 1024
PROHIBITED_SOURCE_PAYLOAD_SUFFIXES = {
    ".ckpt", ".pt", ".pth", ".pkl", ".pickle", ".joblib", ".npy", ".npz",
    ".csv", ".tsv", ".parquet", ".h5", ".hdf5", ".bin", ".safetensors",
    ".onnx", ".zip", ".mat", ".arrow", ".feather", ".xlsx", ".xls",
}


class AcquisitionBlocked(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download_once(url, destination, byte_limit, *, expected_bytes=None, expected_sha=None):
    """One urllib request, no explicit retry, bounded returned response bytes."""
    destination = Path(destination)
    part = destination.with_name(destination.name + ".part")
    if destination.exists():
        raise AcquisitionBlocked("DESTINATION_ALREADY_EXISTS_NO_RETRY")
    digest, received = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={"User-Agent": "PCSA-official-asset-acquisition/1.0"})
    with part.open("xb") as output:
        with urllib.request.urlopen(request, timeout=120) as response:
            header = response.headers.get("Content-Length")
            declared = None if header is None else int(header)
            if declared is not None and (declared < 0 or declared > byte_limit):
                raise AcquisitionBlocked("DECLARED_RESPONSE_EXCEEDS_FIXED_BYTE_LIMIT")
            if expected_bytes is not None and declared is not None and declared != expected_bytes:
                raise AcquisitionBlocked("DECLARED_MODEL_SIZE_MISMATCH")
            while received < byte_limit:
                block = response.read(min(CHUNK, byte_limit - received))
                if not block:
                    break
                output.write(block)
                digest.update(block)
                received += len(block)
            if received == byte_limit and declared != received:
                raise AcquisitionBlocked("RETURNED_RESPONSE_FIXED_BYTE_LIMIT_REACHED")
            if declared is not None and received != declared:
                raise AcquisitionBlocked("TRUNCATED_DECLARED_RESPONSE")
    checksum = digest.hexdigest()
    if expected_bytes is not None and received != expected_bytes:
        raise AcquisitionBlocked("DOWNLOADED_MODEL_SIZE_MISMATCH")
    if expected_sha is not None and checksum != expected_sha:
        raise AcquisitionBlocked("DOWNLOADED_MODEL_LFS_SHA256_MISMATCH")
    part.rename(destination)
    return dict(source_url=url, bytes=received, sha256=checksum, returned_byte_limit=byte_limit,
                download_attempts=1, authorization_header_sent=False)


def metadata_inventory(archive):
    """Inspect central-directory identities only; no member content opened."""
    prefix = "TabPFN-" + CODE_COMMIT
    seen, result = set(), []
    for member in archive.infolist():
        original = member.filename
        normalized = original.replace("\\", "/")
        path = PurePosixPath(normalized)
        if (not normalized or "\x00" in normalized or normalized.startswith("/")
                or re.match(r"^[A-Za-z]:", normalized) or ".." in path.parts
                or not path.parts or path.parts[0] != prefix):
            raise AcquisitionBlocked("UNSAFE_OR_UNEXPECTED_ZIP_MEMBER_PATH")
        if normalized.casefold() in seen:
            raise AcquisitionBlocked("DUPLICATE_OR_CASE_COLLIDING_ZIP_MEMBER")
        seen.add(normalized.casefold())
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode) or (member.flag_bits & 1):
            raise AcquisitionBlocked("ZIP_SYMLINK_OR_ENCRYPTION_REJECTED")
        if any(":" in part for part in path.parts):
            raise AcquisitionBlocked("ZIP_WINDOWS_STREAM_PATH_REJECTED")
        relative = PurePosixPath(*path.parts[1:])
        selected = (not member.is_dir() and
                    (str(relative) in {"pyproject.toml", "LICENSE", "README.md"}
                     or (relative.parts and relative.parts[0] == "src")))
        if selected and relative.suffix.lower() in PROHIBITED_SOURCE_PAYLOAD_SUFFIXES:
            raise AcquisitionBlocked("PROHIBITED_PAYLOAD_INSIDE_SOURCE_WHITELIST")
        result.append((member, relative, selected))
    return result


def extract_selected_source(archive_path, destination):
    destination = Path(destination)
    if destination.exists():
        raise AcquisitionBlocked("SOURCE_DIRECTORY_ALREADY_EXISTS")
    destination.mkdir()
    ledger = []
    with zipfile.ZipFile(archive_path) as archive:
        inventory = metadata_inventory(archive)
        selected = [(member, rel) for member, rel, wanted in inventory if wanted]
        selected_names = {str(rel) for _, rel in selected}
        if not {"pyproject.toml", "LICENSE", "README.md"}.issubset(selected_names):
            raise AcquisitionBlocked("REQUIRED_REGISTERED_ROOT_SOURCE_MISSING")
        if not any(rel.parts[0] == "src" for _, rel in selected):
            raise AcquisitionBlocked("REGISTERED_SRC_TREE_MISSING")
        declared = sum(member.file_size for member, _ in selected)
        if declared > SOURCE_LIMIT:
            raise AcquisitionBlocked("SELECTED_SOURCE_DECLARED_BYTE_LIMIT")
        consumed = 0
        for member, relative in selected:
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise AcquisitionBlocked("SOURCE_MEMBER_ESCAPES_DESTINATION")
            target.parent.mkdir(parents=True, exist_ok=True)
            size, digest = 0, hashlib.sha256()
            with archive.open(member) as source, target.open("xb") as output:
                while size < member.file_size:
                    block = source.read(min(CHUNK, member.file_size - size, SOURCE_LIMIT - consumed))
                    if not block:
                        raise AcquisitionBlocked("TRUNCATED_SELECTED_SOURCE_MEMBER")
                    output.write(block)
                    size += len(block)
                    consumed += len(block)
                    digest.update(block)
            if size != member.file_size or consumed > SOURCE_LIMIT:
                raise AcquisitionBlocked("SELECTED_SOURCE_BYTE_ACCOUNTING")
            ledger.append(dict(relative_path=relative.as_posix(), bytes=size, sha256=digest.hexdigest()))
    project_sha = sha(destination / "pyproject.toml")
    if project_sha != PYPROJECT_SHA:
        raise AcquisitionBlocked("FIXED_PYPROJECT_SHA256_MISMATCH")
    return dict(zip_members_metadata_inspected=len(inventory), source_files_extracted=len(ledger),
                source_bytes_read=consumed, source_returned_byte_limit=SOURCE_LIMIT,
                pyproject_sha256=project_sha, pyproject_expected_sha256=PYPROJECT_SHA,
                traversal_and_member_metadata_checks="PASS", unselected_member_payloads_opened=0), ledger


def acquire():
    ASSETS.mkdir(parents=True, exist_ok=True)
    identity = dict(code_commit=CODE_COMMIT, code_url=CODE_URL, code_returned_byte_limit=CODE_LIMIT,
                    selected_source_byte_limit=SOURCE_LIMIT, model_revision=MODEL_REVISION, model_url=MODEL_URL,
                    model_expected_bytes=MODEL_BYTES, model_expected_sha256=MODEL_SHA,
                    model_returned_byte_limit=MODEL_LIMIT, pyproject_expected_sha256=PYPROJECT_SHA,
                    single_attempt=True, automatic_retries=0, access_token_used=False)
    write_json(ASSETS / "CLAIM.json", dict(identity, started_utc=now(), script_sha256=sha(__file__)))
    stage, acquired = "CODE_ARCHIVE_STREAM", {}
    try:
        code = download_once(CODE_URL, ASSETS / "TabPFN-fixed-code.zip", CODE_LIMIT)
        acquired["code_archive"] = dict(code, commit=CODE_COMMIT,
                                        checksum_scope="local_downloaded_bytes_not_official_whole_zip_checksum")
        stage = "SOURCE_WHITELIST_EXTRACTION"
        source, members = extract_selected_source(ASSETS / "TabPFN-fixed-code.zip", ASSETS / "source")
        acquired["source"] = source
        write_json(ASSETS / "SOURCE_MEMBER_LEDGER.json", members)
        stage = "FIXED_OFFICIAL_MODEL_STREAM"
        model = download_once(MODEL_URL, ASSETS / "tabpfn-v2-regressor.ckpt", MODEL_LIMIT,
                              expected_bytes=MODEL_BYTES, expected_sha=MODEL_SHA)
        acquired["checkpoint"] = dict(model, revision=MODEL_REVISION,
                                      expected_bytes=MODEL_BYTES, expected_sha256=MODEL_SHA,
                                      checksum_scope="matches_pre_registered_official_LFS_sha256",
                                      deserializations=0)
        report = dict(schema="PCSA_TABPFN_V2_OFFICIAL_ASSET_ACQUISITION_V1", status="PASS_ASSETS_ONLY",
                      completed_utc=now(), assets=acquired, single_attempt=True, automatic_retries=0,
                      checkpoint_deserializations=0, repository_code_executions=0,
                      installations=0, fits=0, model_forwards=0, research_data_downloads=0,
                      script_sha256=sha(__file__),
                      scope="fixed official code and checkpoint bytes only; no data, install, fit or inference")
        write_json(ASSETS / "DONE.json", report)
        write_json(PUBLIC, report)
        return report
    except Exception as exc:
        private = dict(status="HALT_NO_AUTOMATIC_RETRY", stage=stage, failed_utc=now(),
                       error_class=type(exc).__name__, error=str(exc), completed_assets=acquired)
        write_json(ASSETS / "FAILURE.json", private)
        partials = [{"asset": file.name, "bytes_retained": file.stat().st_size, "sha256": sha(file)}
                    for file in ASSETS.glob("*.part")]
        public = dict(schema="PCSA_TABPFN_V2_OFFICIAL_ASSET_ACQUISITION_V1", status="HALT_NO_AUTOMATIC_RETRY",
                      failed_utc=private["failed_utc"], stage=stage, error_class=type(exc).__name__,
                      error_code=str(exc) if isinstance(exc, AcquisitionBlocked) else "OFFICIAL_TRANSPORT_OR_LOCAL_IO_FAILURE",
                      completed_assets=acquired, retained_partial_assets=partials,
                      identity=identity, automatic_retries=0, checkpoint_deserializations=0,
                      installations=0, fits=0, model_forwards=0, research_data_downloads=0,
                      script_sha256=sha(__file__))
        write_json(PUBLIC, public)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire-once", action="store_true", required=True)
    parser.parse_args(argv)
    result = acquire()
    print(json.dumps(dict(status=result["status"], installations=0, fits=0, checkpoint_deserializations=0)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status="HALT_NO_AUTOMATIC_RETRY", error_class=type(exc).__name__)))
        raise SystemExit(1)
