"""Explicit public paths, sensitive-output checks and ordinary branch pushes.

prepare_publication() performs only reads. commit_push() requires a matching
reviewed snapshot and the source-only execution lock. It never stages private
caches or rewrites another branch's history.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import csv
import io
import ipaddress
import hashlib
import json
import os
import re
import subprocess

from . import common as c
from .bmf_ic2ml import SOURCE_IDENTITIES

EXPECTED_BRANCH = "codex/sr111-viq-only-10lodo-baselines-v1"
BASE_COMMIT = "1cee59b11fd65b6052f2a64828ec2cc18bc455d9"
PUBLIC_REMOTE = "pcsa"
PUBLIC_DIRECTORIES = (
    "scripts/viq10lodo", "configs/viq_only_10lodo_v1",
    "report/viq_only_10lodo_v1", "report/viq10lodo",
    "results/viq_only_10lodo_v1", "results/viq10lodo",
)
PUBLIC_PATHSPECS = (*PUBLIC_DIRECTORIES, "tests/test_viq10lodo_*.py")
TEXT_SUFFIXES = {".py", ".json", ".md", ".csv", ".txt", ".svg"}
PRIVATE_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy", ".pkl", ".pickle", ".pem", ".key"}
MAX_PUBLIC_FILE_BYTES = 8 * 1024 * 1024
OFFICIAL_PRIVATE_HASHES = {value for identity in SOURCE_IDENTITIES.values() for value in identity["files"].values()}
PRIVATE_ARRAY_KEYS = {
    "battery_id", "battery_ids", "file_name", "file_names", "ids", "raw", "physical_viq",
    "target_encoded", "soh_trajectory", "soh_input", "point_mask", "capacity_state",
    "target", "targets", "labels", "truth", "prediction", "predictions", "aux_life_remaining",
    "state_dict", "model_state_dict", "optimizer_state_dict",
}
CREDENTIAL_KEYS = {"password", "passwd", "secret", "access_token", "api_key", "private_key", "authorization"}
ABSOLUTE_WINDOWS = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>]+")
ABSOLUTE_PRIVATE_UNIX = re.compile(r"(?<![A-Za-z0-9:/])/(?:home|Users|root|tmp|mnt|scratch|media|private/var)(?:/[^\s\"'<>]+)")
BATTERY_IDENTIFIER = re.compile(r"\b(?:CALCE|HUST|ISU[-_]ILCC|MATR|MICH|RWTH|SNL|Stanford|Tongji[0-9]*|UL[-_]PUR)[-_][^\s\"'<>|,;(){}\[\]]*\.(?:pkl|pickle)\b", re.I)
TOKEN_PATTERNS = (
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"https?://[^\s/@:]+:[^\s/@]+@"),
    re.compile(r"(?i)(?:password|passwd|api_key|access_token)['\"]?\s*[:=]\s*['\"][^'\"\r\n]{4,}['\"]"),
)
IPV4 = re.compile(r"(?<![0-9.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![0-9.])")


def _git(arguments, *, check=True):
    command = ["git", "-c", "safe.directory=" + c.ROOT.resolve().as_posix(), *arguments]
    process = subprocess.run(command, cwd=c.ROOT, capture_output=True, check=False,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if check and process.returncode != 0:
        # Git stderr can contain private transport details. Do not expose it.
        raise RuntimeError("PUBLICATION_GIT_OPERATION_FAILED_" + arguments[0] + "_EXIT_" + str(process.returncode))
    return process


def _paths(process):
    return [value.decode("utf-8") for value in process.stdout.split(b"\0") if value]


def public_path_allowed(relative):
    path = PurePosixPath(str(relative).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or any(part.startswith(".") for part in path.parts):
        return False
    if path.suffix.lower() in PRIVATE_SUFFIXES or path.suffix.lower() not in TEXT_SUFFIXES:
        return False
    normalized = path.as_posix()
    in_directory = any(normalized.startswith(prefix + "/") for prefix in PUBLIC_DIRECTORIES)
    is_test = len(path.parts) == 2 and path.parts[0] == "tests" and path.name.startswith("test_viq10lodo_") and path.suffix == ".py"
    if not (in_directory or is_test):
        return False
    if any(part in {"source_authentication", "official_sources", "third_party", "vendor", "models", "layers"} for part in path.parts):
        return False
    return path.name not in {"BatteryMFormer.py", "IC2ML.py"}


def _structured_findings(value, location="root", *, specification_metadata=False):
    findings = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            current = location + "/" + str(key)
            if str(key).lower() in CREDENTIAL_KEYS and item not in (None, "", False):
                findings.append(dict(rule="CREDENTIAL_VALUE", location=current))
            if (str(key).lower() in PRIVATE_ARRAY_KEYS and isinstance(item, (list, dict)) and item
                    and not (specification_metadata and current == "root/predictions" and isinstance(item, dict))):
                findings.append(dict(rule="PRIVATE_ARRAY_OR_IDENTITIES", location=current))
            if str(key).lower() in PRIVATE_ARRAY_KEYS and isinstance(item, (int, float)) and not isinstance(item, bool):
                findings.append(dict(rule="PRIVATE_SCALAR_LABEL", location=current))
            if str(key).lower() in {"battery_id", "file_name"} and isinstance(item, str) and item:
                findings.append(dict(rule="PRIVATE_CELL_IDENTIFIER_FIELD", location=current))
            findings.extend(_structured_findings(item, current, specification_metadata=specification_metadata))
    elif isinstance(value, list):
        if len(value) > 512 and all(isinstance(item, (float, int)) and not isinstance(item, bool) for item in value):
            findings.append(dict(rule="LARGE_NUMERIC_ARRAY", location=location))
        for index, item in enumerate(value):
            findings.extend(_structured_findings(item, location + "/" + str(index), specification_metadata=specification_metadata))
    return findings


def scan_text(relative, content, *, protected_identifiers=()):
    """Return locations and rule names without echoing sensitive content."""
    findings = []
    checks = (("PRIVATE_ABSOLUTE_WINDOWS_PATH", ABSOLUTE_WINDOWS),
              ("PRIVATE_ABSOLUTE_UNIX_PATH", ABSOLUTE_PRIVATE_UNIX),
              ("PRIVATE_BATTERY_IDENTIFIER", BATTERY_IDENTIFIER))
    for rule, pattern in checks:
        for match in pattern.finditer(content):
            findings.append(dict(rule=rule, line=content.count("\n", 0, match.start()) + 1))
    for pattern in TOKEN_PATTERNS:
        for match in pattern.finditer(content):
            findings.append(dict(rule="POSSIBLE_CREDENTIAL", line=content.count("\n", 0, match.start()) + 1))
    for match in IPV4.finditer(content):
        try:
            ipaddress.ip_address(match.group())
        except ValueError:
            continue
        findings.append(dict(rule="PRIVATE_NETWORK_LOCATOR", line=content.count("\n", 0, match.start()) + 1))
    for identifier in protected_identifiers:
        position = content.find(identifier)
        if position >= 0:
            findings.append(dict(rule="KNOWN_PRIVATE_BATTERY_IDENTIFIER",
                line=content.count("\n", 0, position) + 1))
    suffix = PurePosixPath(relative).suffix.lower()
    if suffix == ".json":
        try:
            value = json.loads(content)
        except json.JSONDecodeError:
            findings.append(dict(rule="INVALID_PUBLIC_JSON", line=1))
        else:
            findings.extend(_structured_findings(value, specification_metadata=relative == "configs/" + c.STAGE + "/SPEC.json"))
    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(content))
        for key in reader.fieldnames or []:
            if key.lower() in PRIVATE_ARRAY_KEYS or key.lower() in CREDENTIAL_KEYS:
                findings.append(dict(rule="PRIVATE_CSV_COLUMN", location="header/" + key))
    return findings


def _scan_file(relative, protected_identifiers=()):
    findings = []
    path = c.ROOT / relative
    if BATTERY_IDENTIFIER.search(relative) or any(value in relative for value in protected_identifiers):
        return [dict(rule="PRIVATE_BATTERY_IDENTIFIER_IN_FILENAME")], None
    if not public_path_allowed(relative):
        return [dict(rule="PATH_OUTSIDE_PUBLIC_ALLOWLIST")], None
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(c.ROOT.resolve()):
        return [dict(rule="MISSING_OR_INDIRECT_PUBLIC_FILE")], None
    if path.stat().st_size > MAX_PUBLIC_FILE_BYTES:
        return [dict(rule="PUBLIC_FILE_SIZE_LIMIT")], None
    digest = c.sha(path)
    if digest in OFFICIAL_PRIVATE_HASHES:
        findings.append(dict(rule="UNLICENSED_OFFICIAL_SOURCE_COPY"))
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (UnicodeError, OSError):
        findings.append(dict(rule="PUBLIC_FILE_MUST_BE_UTF8_TEXT"))
    else:
        findings.extend(scan_text(relative, content, protected_identifiers=protected_identifiers))
    return findings, dict(path=relative, sha256=digest, bytes=path.stat().st_size)


def _check_destination():
    branch = _git(["branch", "--show-current"]).stdout.decode().strip()
    if branch != EXPECTED_BRANCH:
        raise RuntimeError("PUBLICATION_REQUIRES_DESIGNATED_INDEPENDENT_BRANCH")
    origin = _git(["remote", "get-url", PUBLIC_REMOTE]).stdout.decode().strip().rstrip("/")
    normalized = origin.removesuffix(".git")
    if normalized not in {
        "https://github.com/fallenplum/PCSA", "git@github.com:fallenplum/PCSA",
        "ssh://git@github.com/fallenplum/PCSA",
    }:
        raise RuntimeError("PUBLICATION_ORIGIN_MUST_BE_AUTHENTICATED_PCSA_DESTINATION")
    _git(["merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"])
    return branch


def prepare_publication():
    """Read-only inventory and privacy verification. No staging or commits."""
    branch = _check_destination()
    listed = _paths(_git(["ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *PUBLIC_PATHSPECS]))
    changed = set(_paths(_git(["diff", "--name-only", "-z", "--", *PUBLIC_PATHSPECS])))
    changed.update(_paths(_git(["diff", "--cached", "--name-only", "-z", "--", *PUBLIC_PATHSPECS])))
    changed.update(_paths(_git(["ls-files", "--others", "--exclude-standard", "-z", "--", *PUBLIC_PATHSPECS])))
    committed = _paths(_git(["diff", "--name-only", "-z", BASE_COMMIT, "HEAD"]))
    staged = _paths(_git(["diff", "--cached", "--name-only", "-z"]))
    problems = []
    for relative in committed + staged:
        if not public_path_allowed(relative):
            problems.append(dict(path=relative, findings=[dict(rule="OUTSIDE_ALLOWLIST_IN_NEW_HISTORY_OR_INDEX")]))
    identity_manifest = c.PRIVATE / "data" / "DATA_MANIFEST.json"
    identifiers = ()
    if identity_manifest.is_file():
        names = c.read(identity_manifest)["cells"]
        identifiers = tuple(sorted({value for name in names for value in (name, name.removesuffix(".pkl"))}))
    files = []
    for relative in sorted(set(listed) | set(committed) | changed):
        findings, item = _scan_file(relative, identifiers)
        if findings:
            problems.append(dict(path=relative, findings=findings))
        if item is not None:
            files.append(item)
    return dict(status="PUBLICATION_READY" if not problems else "PUBLICATION_BLOCKED_BY_SCAN",
        branch=branch, remote=PUBLIC_REMOTE, head=_git(["rev-parse", "HEAD"]).stdout.decode().strip(),
        files=files, changed_paths=sorted(changed), problems=problems,
        private_cache_paths_staged=any(value.startswith(".cache/") for value in staged),
        git_mutations_performed=0)


def commit_push(prepared, message):
    """Commit this reviewed public snapshot and push the designated branch."""
    if not isinstance(message, str) or not message.strip():
        raise ValueError("PUBLICATION_COMMIT_MESSAGE_REQUIRED")
    if scan_text("message.md", message):
        raise ValueError("PUBLICATION_COMMIT_MESSAGE_FAILED_PRIVACY_SCAN")
    with c.process_lock(c.PRIVATE / "publication.lock"):
        c.verify_lock()
        current = prepare_publication()
        if current["status"] != "PUBLICATION_READY":
            raise RuntimeError("PUBLICATION_PRIVACY_SCAN_NOT_READY")
        if prepared != current:
            raise RuntimeError("PUBLICATION_SNAPSHOT_CHANGED_REPEAT_READ_ONLY_PREPARATION")
        paths = current["changed_paths"]
        for start in range(0, len(paths), 40):
            _git(["add", "--", *paths[start:start + 40]])
        staged = set(_paths(_git(["diff", "--cached", "--name-only", "-z"])))
        if staged != set(paths):
            raise RuntimeError("PUBLICATION_INDEX_DIFFERS_FROM_REVIEWED_PUBLIC_PATHS")
        expected_hashes = {item["path"]: item["sha256"] for item in current["files"]}
        for relative in paths:
            blob = _git(["show", ":" + relative]).stdout
            if hashlib.sha256(blob).hexdigest() != expected_hashes[relative]:
                raise RuntimeError("PUBLICATION_STAGED_BYTES_DIFFER_FROM_REVIEWED_SNAPSHOT")
        if staged:
            _git(["commit", "-m", message])
            committed_paths = set(_paths(_git(["diff-tree", "--no-commit-id", "--name-only", "-r", "-z", "HEAD"])))
            if committed_paths != set(paths):
                raise RuntimeError("PUBLICATION_COMMITTED_PATHS_DIFFER_FROM_REVIEWED_SNAPSHOT")
            for relative in paths:
                blob = _git(["show", "HEAD:" + relative]).stdout
                if hashlib.sha256(blob).hexdigest() != expected_hashes[relative]:
                    raise RuntimeError("PUBLICATION_COMMITTED_BYTES_DIFFER_FROM_REVIEWED_SNAPSHOT")
        head = _git(["rev-parse", "HEAD"]).stdout.decode().strip()
        outcome = _git(["push", PUBLIC_REMOTE, "HEAD:refs/heads/" + EXPECTED_BRANCH], check=False)
        result = dict(status="PUSHED" if outcome.returncode == 0 else "COMMITTED_PUSH_FAILED",
            branch=EXPECTED_BRANCH, remote=PUBLIC_REMOTE, head=head, published_file_changes=len(paths),
            push_returncode=outcome.returncode, force_push=False,
            recorded_utc=datetime.now(timezone.utc).isoformat())
        if outcome.returncode == 0:
            verification = _git(["ls-remote", PUBLIC_REMOTE, "refs/heads/" + EXPECTED_BRANCH], check=False)
            remote = verification.stdout.decode().split()
            if verification.returncode != 0 or not remote or remote[0] != head:
                result["status"] = "PUSHED_REMOTE_VERIFICATION_FAILED"
        c.write(c.PRIVATE / "PUBLICATION_LAST_RESULT.json", result)
        history_path = c.PRIVATE / "PUBLICATION_HISTORY.json"
        history = c.read(history_path) if history_path.is_file() else []
        history.append(result)
        c.write(history_path, history)
        return result
