"""Shared identities and private/public artifact boundaries for the bridge."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = "causal_delta_bridge_20261028"
PRIVATE = ROOT / ".cache" / STAGE
PUBLIC = ROOT / "results" / STAGE
REPORT = ROOT / "report" / STAGE
CONFIG = ROOT / "configs/CAUSAL_DELTA_BRIDGE_20261028.json"
LOCK = REPORT / "EXECUTION_LOCK.json"
C_ROOT = ROOT.parent / "_hcld_observation_dynamics_worktree"
C_DATA = C_ROOT / "dataset/hcld_causal_v1"
PROCESSED = ROOT.parent / "experiments/bdtf_v1/local_official_preprocess_v1/processed_SOH"
LEGACY_ROOT = ROOT.parent / "_n36_mechanism_attribution_worktree"
BRANCH = "codex/causal-delta-bridge-20261028"
REMOTE = "https://github.com/fallenplum/PCSA.git"
BASE = "326ce69a189aa29cd0f87a421eecfbd01530e99b"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
ARMS = ("N", "A", "D")
SEEDS = (42, 3407)
RIDGES = ("S", "A", "D")


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        require(not path.exists(), "EXCLUSIVE_ARTIFACT_ALREADY_EXISTS")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def load_npz(path, keys):
    with np.load(path, allow_pickle=False) as a:
        require(set(keys) <= set(a.files), "MISSING_EXPLICIT_ARRAY_FIELDS")
        return {k: a[k].copy() for k in keys}


def query_cycles():
    return np.rint(np.linspace(101., 5000., 128, dtype=np.float64)).astype(np.int64)


def query_indices():
    return query_cycles() - 1


def source_domain_counts(manifest):
    rows = manifest["source_query_support"]
    require(isinstance(rows, list) and len(rows) == 128 and
            [r["query_cycle"] for r in rows] == query_cycles().tolist(), "EXACT_QUERY_SUPPORT_TABLE_REQUIRED")
    values = np.asarray([r["domain_count"] for r in rows], dtype=np.int64)
    require((values >= 0).all(), "NEGATIVE_SOURCE_DOMAIN_SUPPORT")
    return values


def ids_sha(ids):
    return hashlib.sha256("\n".join(sorted(str(x) for x in ids)).encode()).hexdigest()


def array_sha(arrays):
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        a = np.ascontiguousarray(value)
        h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def public_guard(value):
    banned = {"battery_id", "battery_ids", "ids", "target", "prediction", "RAW",
              "soh_real", "point_mask", "password", "access_token", "api_key"}
    if isinstance(value, dict):
        require(not banned.intersection(value), "PRIVATE_CONTENT_IN_PUBLIC_ARTIFACT")
        for v in value.values(): public_guard(v)
    elif isinstance(value, (list, tuple)):
        for v in value: public_guard(v)
    elif isinstance(value, str):
        require(not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|(?:^|[\s\"'])/(?:home|Users|mnt|tmp|root)/", value),
                "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_ARTIFACT")
        require(not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", value),
                "CREDENTIAL_IN_PUBLIC_ARTIFACT")


def git(*args):
    p = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
        "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2", *args], cwd=ROOT,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), capture_output=True, check=False, timeout=60)
    if p.returncode:
        write(PRIVATE / "git_errors" / (str(time.time_ns()) + ".json"),
              {"args": list(args), "returncode": p.returncode,
               "stdout": p.stdout.decode(errors="replace"), "stderr": p.stderr.decode(errors="replace")})
        raise RuntimeError("GIT_FAILED_" + args[0] + "_" + str(p.returncode))
    return p.stdout


def remote_head():
    fields = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
    require(not fields or len(fields) == 2 and fields[1] == "refs/heads/" + BRANCH, "REMOTE_BRANCH_SCOPE_CHANGED")
    return fields[0] if fields else None


def publish(paths, name, message):
    """Exact text paths; bounded same-commit transport retries never repeat fits."""
    receipt = PRIVATE / "publications" / (name + ".json")
    if receipt.exists():
        r = read(receipt)
        require(r["status"] == "PUSHED_VERIFIED", "INVALID_OLD_PUBLICATION")
        git("merge-base", "--is-ancestor", r["commit"], "HEAD")
        for item in r["files"]:
            require(sha(ROOT / item["path"]) == item["sha256"] and
                hashlib.sha256(git("show", r["commit"] + ":" + item["path"])).hexdigest() == item["sha256"],
                "PUBLISHED_ARTIFACT_CHANGED")
        return r
    require(paths and len(paths) == len(set(paths)), "EXACT_PUBLIC_PATH_SET_REQUIRED")
    require(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_RESEARCH_BRANCH")
    parent = git("rev-parse", "HEAD").decode().strip()
    existing = remote_head()
    require(existing == parent or existing is None and parent == BASE, "REMOTE_LOCAL_PARENT_DIVERGED")
    allowed = ("scripts/causal_delta_bridge/", "scripts/prepare_causal_delta_bridge.py",
        "scripts/run_causal_delta_bridge.py", "scripts/finalize_causal_delta_bridge.py",
        "src/models/causal_delta_bridge/", "tests/test_causal_delta_bridge",
        "configs/CAUSAL_DELTA_BRIDGE_20261028.json", f"report/{STAGE}/", f"results/{STAGE}/", f"research/{STAGE}/")
    files = []
    for name_path in paths:
        require(name_path == ".gitignore" or name_path.startswith(allowed), "PUBLICATION_PATH_OUTSIDE_STAGE")
        path = (ROOT / name_path).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.suffix in (".py", ".json", ".md", ".csv") or name_path == ".gitignore",
                "ONLY_STAGE_TEXT_MAY_BE_PUBLISHED")
        b = path.read_bytes()
        require(b"\r" not in b, "PUBLICATION_REQUIRES_LF")
        public_guard(b.decode("utf-8"))
        if path.suffix == ".json": public_guard(read(path))
        if path.suffix == ".csv":
            import csv
            public_guard({k: None for k in next(csv.reader(b.decode().splitlines()), [])})
        files.append({"path": name_path, "sha256": hashlib.sha256(b).hexdigest()})
    require(not git("diff", "--cached", "--name-only").strip(), "INDEX_NOT_EMPTY")
    require(set(git("diff", "--name-only").decode().splitlines()) <= set(paths), "UNRELATED_TRACKED_CHANGES")
    git("add", "--", *paths)
    require(set(git("diff", "--cached", "--name-only").decode().splitlines()) == set(paths), "EXACT_INDEX_REQUIRED")
    git("commit", "-m", message)
    commit = git("rev-parse", "HEAD").decode().strip()
    require(git("rev-list", "--parents", "-n", "1", commit).decode().split() == [commit, parent], "COMMIT_PARENT_CHANGED")
    for item in files:
        require(hashlib.sha256(git("show", commit + ":" + item["path"])).hexdigest() == item["sha256"], "COMMIT_BLOB_CHANGED")
    attempts = []
    for attempt in range(3):
        current = remote_head()
        require(current in (existing, commit), "REMOTE_CHANGED_DURING_SAME_COMMIT_TRANSPORT")
        if current == commit: break
        try:
            git("push", REMOTE, commit + ":refs/heads/" + BRANCH)
            attempts.append({"attempt": attempt + 1, "returncode": 0})
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            attempts.append({"attempt": attempt + 1, "error_type": type(error).__name__, "error": str(error)})
        if remote_head() == commit: break
    require(remote_head() == commit, "SAME_COMMIT_TRANSPORT_FAILED_NO_RETRAIN")
    r = {"status": "PUSHED_VERIFIED", "commit": commit, "parent": parent, "remote_sha": commit,
         "branch": BRANCH, "remote": REMOTE, "files": files, "transport_attempts": attempts}
    write(receipt, r)
    return r
