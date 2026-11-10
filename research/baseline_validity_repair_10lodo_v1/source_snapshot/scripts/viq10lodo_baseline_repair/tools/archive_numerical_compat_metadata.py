"""Explicit-root, stdlib-only private archive of numerical compatibility metadata.

Only numerical BEGIN/END/HEAD JSON, forensic text metadata and numerical
certificates are eligible. Checkpoints, arrays, CSV and nested archives are
listed as excluded without opening them. No model, data or optimizer code is
imported. Source files are never modified or deleted.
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


SCHEMA = "private_numerical_compat_metadata_archive_v1"
TEXT_SUFFIXES = {".json", ".md", ".txt", ".log", ".py", ".sh"}
OBSERVATION_KEYS = {"raw", "physical_viq", "point_mask", "point_valid", "soh_trajectory",
                    "target_encoded", "target_native", "labels", "prediction", "predictions",
                    "queries", "learned_anchor", "score_mask", "loss_mask", "capacity_state"}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def safe_relative(value):
    relative = PurePosixPath(value)
    require(isinstance(value, str) and value and not relative.is_absolute() and ".." not in relative.parts
            and "\\" not in value and ":" not in value and relative.as_posix() == value, "UNSAFE_RELATIVE_PATH")
    parts = relative.parts
    valid = (len(parts) >= 3 and parts[:2] == ("private", "numerical_compat_execution")
             and parts[-1] in ("BEGIN.json", "END.json", "HEAD.json"))
    valid = valid or (len(parts) >= 3 and parts[:2] == ("private", "forensics") and relative.suffix in TEXT_SUFFIXES)
    valid = valid or (len(parts) >= 3 and parts[:2] in (("public", "numerical_compat"), ("private", "numerical_compat"))
                      and relative.suffix == ".json")
    require(valid, "PATH_OUTSIDE_EXPLICIT_NUMERICAL_METADATA_SCOPE")
    return relative


def signature(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and not path.is_symlink(), "REGULAR_METADATA_FILE_REQUIRED")
    return (info.st_size, info.st_mtime_ns)


def observation_array(value, key=""):
    if isinstance(value, dict):
        return any(observation_array(child, str(name).lower()) for name, child in value.items())
    if isinstance(value, list):
        if key in OBSERVATION_KEYS:
            return True
        if len(value) > 256 and all(isinstance(child, (int, float, bool)) for child in value):
            return True
        return any(observation_array(child, key) for child in value)
    return False


def read_metadata(path):
    payload = path.read_bytes()
    text = payload.decode("utf-8-sig")
    require("\x00" not in text, "BINARY_CONTENT_IN_TEXT_METADATA")
    if path.suffix == ".json":
        require(not observation_array(json.loads(text)), "OBSERVATION_ARRAY_IN_METADATA_JSON")
    return payload


def chain_summary(files, roots):
    available = {name: record["sha256"] for name, record in files.items()}
    certificate_hashes = set()
    for name, record in files.items():
        if "/numerical_compat/" in name:
            parts = PurePosixPath(name).parts
            value = json.loads(roots[parts[0]].joinpath(*parts[1:]).read_bytes())
            if isinstance(value, dict) and value.get("status") == "APPROVED":
                certificate_hashes.add(record["sha256"])
    heads = []
    warnings = []
    for name in sorted(files):
        if not name.startswith("private/numerical_compat_execution/"):
            continue
        path = roots["private"].joinpath(*PurePosixPath(name).parts[1:])
        value = json.loads(path.read_bytes())
        filename = path.name
        if filename == "HEAD.json":
            referenced = "private/" + str(value.get("receipt", ""))
            require(PurePosixPath(referenced).parts[:3] == PurePosixPath(name).parts[:3], "NUMERICAL_HEAD_CROSSES_UNIT")
            require(referenced in available and available[referenced] == value.get("sha256"), "NUMERICAL_HEAD_REFERENCE_SHA_MISMATCH")
            heads.append(dict(path=name, receipt=referenced, sha256=value["sha256"]))
            if not referenced.endswith("/END.json"):
                warnings.append(dict(code="HEAD_REFERENCES_BEGIN", path=name))
        if filename in ("BEGIN.json", "END.json"):
            approval = value.get("approved_certificate_sha256")
            require(approval in certificate_hashes, "REFERENCED_NUMERICAL_CERTIFICATE_NOT_INCLUDED")
            if filename == "END.json":
                begin = str(PurePosixPath(name).parent / "BEGIN.json")
                require(begin in available and available[begin] == value.get("begin_receipt_sha256"), "NUMERICAL_END_BEGIN_SHA_MISMATCH")
            elif str(PurePosixPath(name).parent / "END.json") not in available:
                warnings.append(dict(code="BEGIN_WITHOUT_END_RETAINED", path=name))
            previous = value.get("previous_execution")
            if previous:
                referenced = "private/" + str(previous.get("receipt", ""))
                require(PurePosixPath(referenced).parts[:3] == PurePosixPath(name).parts[:3]
                        and referenced in available and available[referenced] == previous.get("sha256"),
                        "PREVIOUS_NUMERICAL_EXECUTION_SHA_MISMATCH")
    return dict(heads=heads, warnings=warnings, approved_certificate_hashes=len(certificate_hashes),
                scope="archive_reference_integrity_only;no_claim_of_training_or_scientific_acceptance")


def inventory(private_root, public_root):
    roots = {"private": Path(private_root).resolve(), "public": Path(public_root).resolve()}
    require(all(root.is_dir() for root in roots.values()), "BOTH_EXPLICIT_ROOTS_MUST_EXIST")
    files, excluded = {}, []
    scopes = (("private", "numerical_compat_execution"), ("private", "forensics"),
              ("private", "numerical_compat"), ("public", "numerical_compat"))
    for role, folder in scopes:
        directory = roots[role] / folder
        if not directory.exists():
            continue
        require(not directory.is_symlink() and directory.resolve().is_relative_to(roots[role]), "SCOPED_METADATA_DIRECTORY_IS_LINK")
        for path in sorted(directory.rglob("*")):
            if path.is_dir() and not path.is_symlink():
                continue
            relative = PurePosixPath(role, path.relative_to(roots[role]).as_posix()).as_posix()
            if path.is_symlink():
                excluded.append(dict(path=relative, reason="symlink_not_followed"))
                continue
            try:
                safe_relative(relative)
            except ValueError:
                excluded.append(dict(path=relative, bytes=path.stat().st_size, reason="non_metadata_type_or_filename"))
                continue
            require(path.resolve().is_relative_to(roots[role]), "METADATA_OUTSIDE_EXPLICIT_ROOT")
            before = signature(path)
            try:
                payload = read_metadata(path)
            except (UnicodeError, json.JSONDecodeError, ValueError) as error:
                excluded.append(dict(path=relative, bytes=before[0], reason=type(error).__name__ + ":" + str(error)[:100]))
                continue
            require(signature(path) == before, "METADATA_CHANGED_DURING_INVENTORY")
            files[relative] = dict(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), mtime_ns=before[1])
    require(files, "NO_ELIGIBLE_NUMERICAL_METADATA")
    require(len({name.casefold() for name in files}) == len(files), "CASE_COLLIDING_METADATA_PATHS")
    result = dict(schema=SCHEMA, private_only=True, files=files, excluded=excluded,
                  source_files_modified=False, checkpoints_or_array_files_opened=0,
                  raw_data_directories_scanned=False, tool_sha256=digest(Path(__file__)))
    result["reference_integrity"] = chain_summary(files, roots)
    return result


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def pack(private_root, public_root, manifest_path, output_path):
    manifest = json.loads(Path(manifest_path).read_bytes())
    require(manifest.get("schema") == SCHEMA and manifest.get("tool_sha256") == digest(Path(__file__)), "INVENTORY_TOOL_IDENTITY_CHANGED")
    current = inventory(private_root, public_root)
    require(current["files"] == manifest["files"], "METADATA_INVENTORY_CHANGED_RERUN_INVENTORY")
    roots = {"private": Path(private_root).resolve(), "public": Path(public_root).resolve()}
    output_path = Path(output_path).resolve()
    require(not any(output_path.is_relative_to(root / subdirectory) for root in roots.values()
                    for subdirectory in ("numerical_compat_execution", "forensics", "numerical_compat")),
            "ARCHIVE_OUTPUT_MUST_BE_OUTSIDE_METADATA_SCOPES")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(manifest)
    with tempfile.NamedTemporaryFile(prefix=output_path.name + ".", suffix=".building", dir=output_path.parent, delete=False) as output:
        temporary = Path(output.name)
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0, compresslevel=1) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                entry = tarfile.TarInfo("MANIFEST.json")
                entry.size, entry.mode = len(payload), 0o600
                archive.addfile(entry, io.BytesIO(payload))
                for name, record in sorted(manifest["files"].items()):
                    parts = safe_relative(name).parts
                    path = roots[parts[0]].joinpath(*parts[1:])
                    data = read_metadata(path)
                    require(hashlib.sha256(data).hexdigest() == record["sha256"] and len(data) == record["bytes"], "SOURCE_METADATA_CHANGED_DURING_PACK")
                    entry = tarfile.TarInfo(name)
                    entry.size, entry.mode = len(data), 0o600
                    archive.addfile(entry, io.BytesIO(data))
        output.flush()
        os.fsync(output.fileno())
    require(inventory(private_root, public_root)["files"] == manifest["files"], "SOURCE_METADATA_SNAPSHOT_CHANGED")
    checked = verify(temporary)
    require(checked["files"] == len(manifest["files"]), "PACKED_FILE_COUNT_CHANGED")
    temporary.replace(output_path)
    return dict(status="PRIVATE_NUMERICAL_METADATA_ARCHIVE_VERIFIED", archive_sha256=digest(output_path),
                archive_bytes=output_path.stat().st_size, files=checked["files"],
                manifest_sha256=checked["manifest_sha256"], reference_integrity=manifest["reference_integrity"],
                excluded_files=len(manifest["excluded"]), source_files_modified=False)


def verify(archive_path, expected_sha=None, extract_to=None):
    archive_path = Path(archive_path)
    actual_sha = digest(archive_path)
    require(expected_sha is None or actual_sha == expected_sha, "ARCHIVE_SHA256_MISMATCH")
    destination = Path(extract_to).resolve() if extract_to else None
    temporary = None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="metadata_verify_", dir=destination)
        staging = Path(temporary.name).resolve()
        require(staging.is_relative_to(destination), "UNSAFE_EXTRACTION_TEMPORARY")
    try:
        with tarfile.open(archive_path, mode="r|gz") as archive:
            members = iter(archive)
            first = next(members, None)
            require(first is not None and first.isfile() and first.name == "MANIFEST.json", "MANIFEST_FIRST_REQUIRED")
            payload = archive.extractfile(first).read()
            manifest = json.loads(payload)
            require(manifest.get("schema") == SCHEMA and manifest.get("private_only") is True, "NUMERICAL_METADATA_SCHEMA_REQUIRED")
            files = manifest["files"]
            require(isinstance(files, dict) and files and len({path.casefold() for path in files}) == len(files), "UNIQUE_NONEMPTY_FILE_MANIFEST_REQUIRED")
            for name, record in files.items():
                safe_relative(name)
                require(re.fullmatch("[0-9a-f]{64}", record["sha256"]) and int(record["bytes"]) >= 0, "INVALID_MANIFEST_DIGEST")
            seen = set()
            for member in members:
                require(member.isfile() and member.name in files and member.name not in seen, "UNREGISTERED_LINK_OR_DUPLICATE_MEMBER")
                record = files[member.name]
                require(member.size == record["bytes"], "ARCHIVE_MEMBER_SIZE_CHANGED")
                calculated = hashlib.sha256()
                target = None
                if destination:
                    target_path = staging.joinpath(*safe_relative(member.name).parts)
                    require(target_path.resolve().is_relative_to(staging), "EXTRACTION_PATH_ESCAPES_STAGING")
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target = target_path.open("xb")
                try:
                    with archive.extractfile(member) as source:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            calculated.update(block)
                            if target:
                                target.write(block)
                finally:
                    if target:
                        target.close()
                require(calculated.hexdigest() == record["sha256"], "ARCHIVE_MEMBER_SHA256_CHANGED")
                seen.add(member.name)
            require(seen == set(files), "ARCHIVE_METADATA_INCOMPLETE")
        if destination:
            for name in sorted(files):
                relative = safe_relative(name)
                target = destination.joinpath(*relative.parts)
                require(target.resolve().is_relative_to(destination), "EXTRACTION_PATH_ESCAPES_DESTINATION")
                target.parent.mkdir(parents=True, exist_ok=True)
                staging.joinpath(*relative.parts).replace(target)
            atomic_bytes(destination / "VERIFIED_MANIFEST.json", payload)
        return dict(status="PASS_PRIVATE_NUMERICAL_METADATA_ARCHIVE", archive_sha256=actual_sha,
                    manifest_sha256=hashlib.sha256(payload).hexdigest(), files=len(files),
                    extracted=bool(destination), source_files_modified=False)
    finally:
        if temporary:
            temporary.cleanup()


def self_test(temporary_root):
    parent = Path(temporary_root).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="numerical_metadata_fixture_", dir=parent) as folder:
        root = Path(folder).resolve()
        require(root.is_relative_to(parent), "SELF_TEST_TEMPORARY_OUTSIDE_AUTHORIZED_ROOT")
        private, public = root / "private", root / "public"
        private.mkdir()
        public.mkdir()
        unit, invocation = "RUL_Mamba_VIQ__outer_fixture__seed_1", "123_fixture"
        cert = public / "numerical_compat/APPROVED.json"
        atomic_bytes(cert, canonical(dict(status="APPROVED", synthetic_fixture=True)))
        execution = private / "numerical_compat_execution" / unit
        begin, end = execution / invocation / "BEGIN.json", execution / invocation / "END.json"
        atomic_bytes(begin, canonical(dict(status="STARTED", approved_certificate_sha256=digest(cert))))
        atomic_bytes(end, canonical(dict(status="COMPLETE", begin_receipt_sha256=digest(begin), approved_certificate_sha256=digest(cert))))
        atomic_bytes(execution / "HEAD.json", canonical(dict(receipt=end.relative_to(private).as_posix(), sha256=digest(end))))
        forensic = private / "forensics"
        atomic_bytes(forensic / "diagnostic.json", canonical(dict(input=dict(shape=[4, 1, 48], finite=192), optimizer_updates=0)))
        atomic_bytes(forensic / "replay.py", b"# Synthetic fixture, never executed.\n")
        for name in ("weights.pt", "raw.npz", "rows.csv", "old.tar.gz"):
            atomic_bytes(forensic / name, b"SYNTHETIC_EXCLUDED_BINARY_OR_ARRAY")
        atomic_bytes(forensic / "raw_snapshot.json", canonical(dict(raw=[[1, 2, 3]])))
        listed = inventory(private, public)
        require(len(listed["files"]) == 6 and len(listed["excluded"]) == 5, "SELF_TEST_ALLOWLIST_COUNTS")
        require(len(listed["reference_integrity"]["heads"]) == 1 and not listed["reference_integrity"]["warnings"], "SELF_TEST_REFERENCE_CHAIN")
        manifest, bundle = root / "inventory.json", root / "metadata.tar.gz"
        atomic_bytes(manifest, canonical(listed))
        packed = pack(private, public, manifest, bundle)
        restored = root / "restored"
        verified = verify(bundle, packed["archive_sha256"], restored)
        require(verified["files"] == 6, "SELF_TEST_VERIFY_COUNT")
        for name, record in listed["files"].items():
            require(digest(restored.joinpath(*PurePosixPath(name).parts)) == record["sha256"], "SELF_TEST_EXTRACTED_SHA")
        try:
            verify(bundle, "0" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError("SELF_TEST_WRONG_ARCHIVE_SHA_ACCEPTED")
        malicious = root / "malicious.tar.gz"
        payload = canonical(listed)
        with tarfile.open(malicious, "w:gz") as archive:
            header = tarfile.TarInfo("MANIFEST.json")
            header.size = len(payload)
            archive.addfile(header, io.BytesIO(payload))
            link = tarfile.TarInfo(next(iter(listed["files"])))
            link.type, link.linkname = tarfile.SYMTYPE, "../../outside"
            archive.addfile(link)
        try:
            verify(malicious, extract_to=restored)
        except ValueError:
            pass
        else:
            raise AssertionError("SELF_TEST_ARCHIVE_LINK_ACCEPTED")
        atomic_bytes(forensic / "diagnostic.json", canonical(dict(changed=True)))
        try:
            pack(private, public, manifest, root / "changed.tar.gz")
        except ValueError:
            pass
        else:
            raise AssertionError("SELF_TEST_STALE_INVENTORY_ACCEPTED")
        # Malformed HEAD references fail before any archive is built.
        atomic_bytes(execution / "HEAD.json", canonical(dict(receipt=end.relative_to(private).as_posix(), sha256="0" * 64)))
        try:
            inventory(private, public)
        except ValueError:
            pass
        else:
            raise AssertionError("SELF_TEST_BAD_HEAD_ACCEPTED")
        return dict(status="PASS_SYNTHETIC_NUMERICAL_METADATA_ARCHIVE", files_verified=6, excluded_files=5,
                    checks=["explicit_scope", "binary_array_exclusion", "observation_JSON_exclusion", "certificate_HEAD_END_BEGIN_SHA_chain",
                            "pack_self_verification", "download_SHA_verification", "safe_extraction", "tar_link_rejection",
                            "stale_inventory_rejection", "corrupt_HEAD_rejection"],
                    real_data_files_opened=0, optimizer_steps=0, SSH_connections=0, Git_operations=0,
                    tool_sha256=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("inventory", "pack"):
        sub = commands.add_parser(command)
        sub.add_argument("--private-root", type=Path, required=True)
        sub.add_argument("--public-root", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if command == "pack":
            sub.add_argument("--manifest", type=Path, required=True)
    sub = commands.add_parser("verify")
    sub.add_argument("--archive", type=Path, required=True)
    sub.add_argument("--expected-sha256", required=True)
    sub.add_argument("--extract-to", type=Path)
    sub.add_argument("--output", type=Path)
    sub = commands.add_parser("self-test")
    sub.add_argument("--temporary-root", type=Path, required=True)
    sub.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "inventory":
        result = inventory(args.private_root, args.public_root)
        atomic_bytes(args.output, canonical(result))
        print(json.dumps(dict(status="NUMERICAL_METADATA_INVENTORIED", files=len(result["files"]),
                              excluded_files=len(result["excluded"]), reference_integrity=result["reference_integrity"])))
    elif args.command == "pack":
        print(json.dumps(pack(args.private_root, args.public_root, args.manifest, args.output)))
    elif args.command == "verify":
        result = verify(args.archive, args.expected_sha256, args.extract_to)
        if args.output:
            atomic_bytes(args.output, canonical(result))
        print(json.dumps(result))
    else:
        result = self_test(args.temporary_root)
        if args.output:
            atomic_bytes(args.output, canonical(result))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
