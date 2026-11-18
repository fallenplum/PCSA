"""Record and restore this study's public text bytes across Git LF checkouts.

The default command performs a read-only identity check. Restoration is
explicit, validates every candidate first, and preserves the original locks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import uuid


SCHEMA = "SR111_PUBLIC_RUNTIME_TEXT_BYTES_V1"
PUBLIC_DIRECTORIES = (
    "scripts/sr111_physical_view_v1",
    "configs/sr111_physical_view_v1",
    "research/sr111_physical_view_v1",
    "results/sr111_physical_view_v1",
)
SUFFIXES = frozenset((".json", ".csv", ".md", ".txt", ".py", ".svg"))
BLOCKED_COMPONENTS = frozenset(("private", ".git", ".cache", "__pycache__"))
DEFAULT_MANIFEST = "research/sr111_physical_view_v1/report/RUNTIME_TEXT_BYTE_MANIFEST.json"
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def _reparse(path):
    if not path.exists() and not path.is_symlink():
        return False
    flags = getattr(path.lstat(), "st_file_attributes", 0)
    return path.is_symlink() or bool(flags & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def approved_path(root, relative, *, must_exist=True):
    """Resolve an explicitly allowed relative text path without traversing links."""
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative or "\x00" in relative:
        raise ValueError("INVALID_RELATIVE_TEXT_PATH")
    parts = relative.split("/")
    if any(part in ("", ".", "..") or part != part.rstrip(" .") for part in parts):
        raise ValueError("NONCANONICAL_RELATIVE_TEXT_PATH")
    if any(part.casefold() in BLOCKED_COMPONENTS for part in parts):
        raise ValueError("PRIVATE_OR_GIT_PATH_FORBIDDEN")
    relative_path = PurePosixPath(relative)
    if relative_path.is_absolute():
        raise ValueError("ABSOLUTE_TEXT_PATH_FORBIDDEN")
    folded = relative.casefold()
    allowed = folded == ".gitignore" or any(
        folded.startswith(directory.casefold() + "/") for directory in PUBLIC_DIRECTORIES)
    if not allowed or (folded != ".gitignore" and relative_path.suffix.casefold() not in SUFFIXES):
        raise ValueError("TEXT_PATH_OUTSIDE_STUDY_WHITELIST")
    current = root
    for part in parts:
        current = current / part
        if _reparse(current):
            raise ValueError("SYMLINK_OR_REPARSE_TEXT_PATH_FORBIDDEN")
    resolved = current.resolve(strict=must_exist)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("RESOLVED_TEXT_PATH_ESCAPES_ROOT") from error
    if must_exist and not resolved.is_file():
        raise ValueError("REGULAR_TEXT_FILE_REQUIRED")
    return resolved


def public_text_paths(root, manifest_relative):
    result = set()
    manifest_path = approved_path(root, manifest_relative, must_exist=False)
    for directory in PUBLIC_DIRECTORIES:
        base = root / directory
        if not base.exists():
            continue
        approved_path(root, directory + "/.runtime_text_path_guard.txt", must_exist=False)
        if _reparse(base):
            raise ValueError("PUBLIC_DIRECTORY_REPARSE_POINT_FORBIDDEN")
        for parent, directories, files in os.walk(base, followlinks=False):
            directories[:] = sorted(name for name in directories
                                    if name.casefold() not in BLOCKED_COMPONENTS)
            for name in directories:
                if _reparse(Path(parent) / name):
                    raise ValueError("PUBLIC_DIRECTORY_REPARSE_POINT_FORBIDDEN")
            for name in sorted(files):
                path = Path(parent) / name
                if path.suffix.casefold() not in SUFFIXES:
                    continue
                relative = path.relative_to(root).as_posix()
                approved = approved_path(root, relative)
                if approved == manifest_path:
                    continue
                result.add(relative)
    if (root / ".gitignore").exists():
        approved_path(root, ".gitignore")
        result.add(".gitignore")
    return sorted(result)


def _ranges(indices):
    ranges = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1][1] = index
        else:
            ranges.append([index, index])
    return ranges


def describe_bytes(relative, raw):
    raw.decode("utf-8")
    if b"\x00" in raw:
        raise ValueError("NUL_BYTES_IN_PUBLIC_TEXT")
    canonical = raw.replace(b"\r\n", b"\n")
    crlf = raw.count(b"\r\n")
    bare_lf = raw.count(b"\n") - crlf
    bare_cr = raw.count(b"\r") - crlf
    if crlf and bare_lf:
        style = "MIXED_LF_CRLF"
    elif crlf:
        style = "CRLF"
    elif bare_lf:
        style = "LF"
    else:
        style = "NONE"
    if bare_cr:
        style += "_WITH_BARE_CR"
    row = dict(path=relative, runtime_sha256=digest(raw), canonical_lf_sha256=digest(canonical),
               runtime_bytes=len(raw), canonical_lf_bytes=len(canonical),
               original_eol=dict(style=style, CRLF=crlf, bare_LF=bare_lf, bare_CR=bare_cr))
    if crlf == 0:
        row["restore_rule"] = "VERBATIM"
    elif bare_lf == 0:
        row["restore_rule"] = "ALL_LF_TO_CRLF"
    else:
        row["restore_rule"] = "REGISTERED_CRLF_LF_ORDINAL_RANGES"
        row["crlf_lf_ranges_1based"] = _ranges(
            index + 1 for index, match in enumerate(re.finditer(b"\n", raw))
            if match.start() > 0 and raw[match.start() - 1:match.start()] == b"\r")
    assert reconstruct_bytes(canonical, row) == raw
    return row


def reconstruct_bytes(canonical, row):
    if digest(canonical) != row["canonical_lf_sha256"]:
        raise ValueError("CANONICAL_TEXT_SHA_MISMATCH")
    rule = row["restore_rule"]
    if rule == "VERBATIM":
        restored = canonical
    elif rule == "ALL_LF_TO_CRLF":
        restored = canonical.replace(b"\n", b"\r\n")
    elif rule == "REGISTERED_CRLF_LF_ORDINAL_RANGES":
        intervals = row.get("crlf_lf_ranges_1based", [])
        count = canonical.count(b"\n")
        previous = 0
        for interval in intervals:
            if (not isinstance(interval, list) or len(interval) != 2
                    or any(type(value) is not int for value in interval)
                    or not previous < interval[0] <= interval[1] <= count):
                raise ValueError("INVALID_CRLF_LF_ORDINAL_RANGES")
            previous = interval[1]
        pieces, cursor = [], 0
        split = canonical.split(b"\n")
        for ordinal, piece in enumerate(split[:-1], 1):
            while cursor < len(intervals) and intervals[cursor][1] < ordinal:
                cursor += 1
            crlf = cursor < len(intervals) and intervals[cursor][0] <= ordinal <= intervals[cursor][1]
            pieces.append(piece + (b"\r\n" if crlf else b"\n"))
        restored = b"".join(pieces) + split[-1]
    else:
        raise ValueError("UNREGISTERED_TEXT_RESTORE_RULE")
    if digest(restored) != row["runtime_sha256"]:
        raise ValueError("RESTORED_RUNTIME_TEXT_SHA_MISMATCH")
    return restored


def generate(root, manifest_relative=DEFAULT_MANIFEST):
    destination = approved_path(root, manifest_relative, must_exist=False)
    rows = [describe_bytes(relative, approved_path(root, relative).read_bytes())
            for relative in public_text_paths(root, manifest_relative)]
    manifest = dict(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
                    canonicalization="CRLF_TO_LF_ONLY", roots=list(PUBLIC_DIRECTORIES),
                    extra_root_file=".gitignore", manifest_excludes_itself=True,
                    private_and_git_paths_forbidden=True, files=rows)
    raw = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    assert b"\r\n" not in raw
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(raw)
        approved_path(root, manifest_relative, must_exist=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return dict(status="MANIFEST_GENERATED", files=len(rows), manifest=manifest_relative)


def inspect(root, manifest_relative=DEFAULT_MANIFEST):
    manifest_path = approved_path(root, manifest_relative)
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("canonicalization") != "CRLF_TO_LF_ONLY":
        raise ValueError("UNSUPPORTED_RUNTIME_TEXT_MANIFEST")
    rows = manifest.get("files")
    if not isinstance(rows, list):
        raise ValueError("MANIFEST_FILES_ARRAY_REQUIRED")
    names, seen_paths, planned, states = set(), set(), [], []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("MANIFEST_FILE_OBJECT_REQUIRED")
        relative = row.get("path")
        path = approved_path(root, relative)
        if path == manifest_path or relative in names or path in seen_paths:
            raise ValueError("DUPLICATE_OR_SELF_REFERENCING_MANIFEST_PATH")
        names.add(relative)
        seen_paths.add(path)
        for key in ("runtime_sha256", "canonical_lf_sha256"):
            if not isinstance(row.get(key), str) or not HEX_SHA256.fullmatch(row[key]):
                raise ValueError("INVALID_MANIFEST_SHA256")
        current = path.read_bytes()
        current_sha = digest(current)
        if current_sha == row["runtime_sha256"]:
            state, restored = "RUNTIME_BYTES_MATCH", current
        elif current_sha == row["canonical_lf_sha256"]:
            state, restored = "CANONICAL_LF_REQUIRES_RESTORE", reconstruct_bytes(current, row)
        else:
            raise ValueError("UNREGISTERED_CURRENT_TEXT_BYTES: " + relative)
        states.append(dict(path=relative, state=state))
        if restored != current:
            planned.append((relative, current_sha, restored))
    discovered = set(public_text_paths(root, manifest_relative))
    if discovered != names:
        raise ValueError("PUBLIC_TEXT_MANIFEST_COVERAGE_CHANGED; regenerate after all reports are finalized")
    return states, planned


def check(root, manifest_relative=DEFAULT_MANIFEST):
    states, planned = inspect(root, manifest_relative)
    return dict(status="RUNTIME_TEXT_IDENTITIES_PASS" if not planned else "RUNTIME_TEXT_RESTORATION_REQUIRED",
                files=len(states), runtime_matches=len(states) - len(planned),
                restoration_required=len(planned), file_writes=0)


def restore(root, manifest_relative=DEFAULT_MANIFEST):
    states, planned = inspect(root, manifest_relative)
    changed = []
    for relative, expected_current, restored in planned:
        path = approved_path(root, relative)
        if digest(path.read_bytes()) != expected_current:
            raise ValueError("TEXT_CHANGED_AFTER_RESTORE_PREFLIGHT: " + relative)
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".runtime-text.tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(restored)
                stream.flush()
                os.fsync(stream.fileno())
            approved_path(root, relative)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        if digest(path.read_bytes()) != digest(restored):
            raise ValueError("RESTORED_FILE_WRITE_VERIFICATION_FAILED")
        changed.append(relative)
    verified = check(root, manifest_relative)
    if verified["restoration_required"]:
        raise ValueError("RUNTIME_TEXT_RESTORATION_INCOMPLETE")
    return dict(status="RUNTIME_TEXT_RESTORED_AND_VERIFIED", files=len(states),
                restored_files=len(changed), restored_paths=changed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("check", "generate", "restore"), default="check")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    arguments = parser.parse_args(argv)
    root = arguments.root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("RUNTIME_ROOT_DIRECTORY_REQUIRED")
    action = {"check": check, "generate": generate, "restore": restore}[arguments.command]
    result = action(root, arguments.manifest)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 1 if result.get("restoration_required", 0) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, AssertionError) as error:
        print(json.dumps(dict(status="RUNTIME_TEXT_IDENTITY_ERROR", error=str(error)), ensure_ascii=False), flush=True)
        raise SystemExit(2)
