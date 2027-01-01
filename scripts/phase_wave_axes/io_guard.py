"""Safety guards, deterministic LF I/O, fixed-mtime gzip, and hash-bound caching."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

ASSIGN_CRLF_SHA256 = "2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95"
FORBIDDEN_TOKENS = ("val_183", "val183", "test_171", "test171", "notest", "val.pt", "test.pt")


def assert_train578_path_allowed(path: Path | str) -> Path:
    """Reject any path targeting VAL_183, Test_171, or mixed *_notest.* artifacts."""
    p = Path(path)
    low = str(p).replace("\\", "/").lower()
    name_low = p.name.lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in name_low or f"/{tok}" in low or f"{tok}/" in low or f"_{tok}" in low:
            raise ValueError(f"FORBIDDEN split path rejected by Train_578 guard ({tok}): {p.name}")
    # Also reject standalone 'val' / 'test' pickle/pt/npz names
    if name_low in {"val.npz", "test.npz", "val.pkl", "test.pkl", "mixed.pt", "all.pt"}:
        raise ValueError(f"FORBIDDEN split filename rejected by Train_578 guard: {p.name}")
    return p


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    assert_train578_path_allowed(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(norm.encode("utf-8"))
    tmp.replace(path)


def write_json_lf(path: Path, obj: Any) -> None:
    write_text_lf(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_csv_lf(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames is not None else list(dict.fromkeys(k for r in rows for k in r.keys()))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    write_text_lf(path, buf.getvalue())


def write_gzip_csv_lf(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    """Write deterministic UTF-8 LF CSV inside gzip with fixed mtime=0 and empty filename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames is not None else list(dict.fromkeys(k for r in rows for k in r.keys()))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    raw = buf.getvalue().replace("\r\n", "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f_raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f_raw, mtime=0) as gz:
            gz.write(raw)
    tmp.replace(path)


def atomic_write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_assignment_verified(assignment_csv: Path) -> List[Dict[str, Any]]:
    """Verify V5b assignment.csv CRLF SHA256 and group/fold integrity."""
    assert_train578_path_allowed(assignment_csv)
    raw = assignment_csv.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    got = sha256_bytes(raw)
    if got != ASSIGN_CRLF_SHA256:
        raise ValueError(f"assignment.csv CRLF SHA256 mismatch: {got} != {ASSIGN_CRLF_SHA256}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    rows.sort(key=lambda r: int(r["index"]))
    if len(rows) != 578 or [int(r["index"]) for r in rows] != list(range(578)):
        raise ValueError("assignment.csv index sequence invalid")
    if len({r["name_sha256"] for r in rows}) != 578:
        raise ValueError("duplicate name_sha256 in assignment.csv")
    if len({r["group"] for r in rows}) != 271 or len({r["domain"] for r in rows}) != 10:
        raise ValueError("unexpected group/domain count in assignment.csv")
    g_folds = {}
    f_cnt = [0] * 5
    for r in rows:
        g = int(r["group"])
        f = int(r["fold"])
        d = str(r["domain"])
        f_cnt[f] += 1
        prev = g_folds.get(g)
        if prev is not None and prev != (f, d):
            raise ValueError(f"cross-fold or cross-domain group detected: {g}")
        g_folds[g] = (f, d)
    if f_cnt != [116, 116, 116, 115, 115]:
        raise ValueError(f"unexpected fold sizes: {f_cnt}")
    return rows


def compute_cache_key(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(canonical.encode("utf-8"))


def save_checked_cache_npz(npz_path: Path, meta_path: Path, meta_payload: Mapping[str, Any], **arrays: Any) -> str:
    key = compute_cache_key(meta_payload)
    atomic_write_npz(npz_path, **arrays)
    rec = {"cache_key": key, "npz_sha256": sha256_file(npz_path), "meta": dict(meta_payload)}
    write_json_lf(meta_path, rec)
    return key


def load_checked_cache_npz(npz_path: Path, meta_path: Path, expected_meta: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    if not (npz_path.is_file() and meta_path.is_file()):
        raise FileNotFoundError(f"Missing cache pair: {npz_path.name}")
    rec = json.loads(meta_path.read_text(encoding="utf-8"))
    exp_key = compute_cache_key(expected_meta)
    if rec.get("cache_key") != exp_key or rec.get("meta") != dict(expected_meta):
        raise ValueError(f"Cache key/metadata mismatch on {npz_path.name}")
    got_sha = sha256_file(npz_path)
    if rec.get("npz_sha256") != got_sha:
        raise ValueError(f"Cache NPZ SHA256 mismatch on {npz_path.name}")
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
