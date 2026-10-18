"""Verify frozen N36 L bytes/splits/scalers and selectively read allowed rows.

This is a cache identity/engineering check, not a new lineage or causal audit.
The compressed NPY stream is traversed, but unselected rows are never converted
to NumPy arrays. ``phase='source'`` materializes no inner/outer label rows.
No model construction, prediction, optimizer, or dataset regeneration is used.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import io
import json
from pathlib import Path
import subprocess
from typing import Any
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "4693f62003df1e5febeaa036e16e584580de3ae0"
LOCK_REL = "configs/N36_LOCK.json"
STATS_REL = "scripts/run_n1_candidate_screen.py"
DEFAULT_CACHE = ROOT.parent / "_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora"
PUBLIC_REPORT = ROOT / "report/n36_mechanism_attribution/CACHE_MATCH.json"
PRIVATE_REPORT = ROOT / ".cache/n36_mechanism_attribution/cache_verification.json"


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _pinned_text(relative: str) -> str:
    blob = subprocess.run(
        ["git", "show", f"{BASE_COMMIT}:{relative}"], cwd=ROOT,
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout.decode("utf-8").replace("\r\n", "\n")
    current = (ROOT / relative).read_text(encoding="utf-8").replace("\r\n", "\n")
    if current != blob:
        raise RuntimeError(f"PINNED_SOURCE_MISMATCH:{relative}")
    return blob


def _lock() -> dict[str, Any]:
    return json.loads(_pinned_text(LOCK_REL))


def stats_hash(stats: dict[str, np.ndarray]) -> str:
    # Original n36_common.shash: sorted keys; ndarray bytes, without key text.
    return hashlib.sha256(b"".join(v.tobytes() for _, v in sorted(stats.items()))).hexdigest()


def original_fit_stats(data: dict[str, np.ndarray], train: np.ndarray) -> dict[str, np.ndarray]:
    source = _pinned_text(STATS_REL)
    tree = ast.parse(source)
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "fit_stats")
    module = ast.Module(body=[node], type_ignores=[])
    namespace: dict[str, Any] = {"np": np}
    exec(compile(module, STATS_REL, "exec"), namespace)
    return namespace["fit_stats"](data, train)


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def _header(stream: Any) -> tuple[tuple[int, ...], np.dtype]:
    version = np.lib.format.read_magic(stream)
    shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
    if fortran or dtype.hasobject:
        raise RuntimeError("UNSUPPORTED_NPY_LAYOUT: fail closed; no whole-label fallback")
    return shape, dtype


def _read_rows(archive: zipfile.ZipFile, key: str, rows: np.ndarray | None = None) -> np.ndarray:
    with archive.open(key + ".npy") as stream:
        shape, dtype = _header(stream)
        if rows is None:
            raw = stream.read()
            expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            if len(raw) != expected:
                raise RuntimeError("TRUNCATED_NPY")
            return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        rows = np.asarray(rows, dtype=np.int64)
        if not len(shape) or np.any(rows < 0) or np.any(rows >= shape[0]) or np.any(np.diff(rows) <= 0):
            raise RuntimeError("INVALID_SELECTIVE_ROWS")
        result = np.empty((len(rows), *shape[1:]), dtype=dtype)
        row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        next_row = 0
        for out, row in enumerate(rows):
            stream.seek((int(row) - next_row) * row_bytes, 1)
            raw = stream.read(row_bytes)
            if len(raw) != row_bytes:
                raise RuntimeError("TRUNCATED_NPY_ROW")
            result[out] = np.frombuffer(raw, dtype=dtype).reshape(shape[1:])
            next_row = int(row) + 1
        return result


def _metadata_and_audit(path: Path, task: dict[str, str]) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, np.ndarray]]:
    with zipfile.ZipFile(path) as archive:
        meta = {key: _read_rows(archive, key) for key in ("split", "canonical_dataset_id", "file_name")}
    split = meta["split"].astype(str)
    domain = meta["canonical_dataset_id"].astype(str)
    allowed = np.isin(split, ["train", "val"])
    if np.any(domain[allowed] == task["outer_fold"]):
        raise RuntimeError("OUTER_ROW_IN_OLD_SOURCE_SPLIT")
    inner = domain == task["inner_holdout"]
    roles = {
        "train": np.flatnonzero(allowed & (split == "train") & ~inner),
        "val": np.flatnonzero(allowed & (split == "val") & ~inner),
        "inner": np.flatnonzero(allowed & inner),
    }
    groups = {key: set(str(v) for v in meta["file_name"][indices]) for key, indices in roles.items()}
    if any(not len(indices) for indices in roles.values()):
        raise RuntimeError("EMPTY_LOCKED_ROLE")
    if any(len(groups[key]) != len(roles[key]) for key in roles):
        raise RuntimeError("DUPLICATE_BATTERY_ROLE")
    if groups["train"] & groups["val"] or groups["train"] & groups["inner"] or groups["val"] & groups["inner"]:
        raise RuntimeError("BATTERY_ROLE_OVERLAP")
    audit: dict[str, Any] = {
        "outer_target_accessed": False,
        "test_rows_after_pruning": 0,
        "outer_domain_rows_after_pruning": 0,
        "counts": {key: len(indices) for key, indices in roles.items()},
    }
    audit.update({f"{key}_id_sha256": hashlib.sha256("\n".join(sorted(groups[key])).encode()).hexdigest() for key in roles})
    return meta, audit, roles


def _check_audit(audit: dict[str, Any], expected: dict[str, Any]) -> None:
    for key in ("counts", "train_id_sha256", "val_id_sha256", "inner_id_sha256", "test_rows_after_pruning", "outer_domain_rows_after_pruning"):
        if audit[key] != expected[key]:
            raise RuntimeError(f"LOCK_SPLIT_MISMATCH:{key}")


def load_task_data(task: dict[str, str], *, phase: str = "source", cache_dir: Path | str | None = None):
    """Return data, train, val, inner, path, audit, stats; preserve original order.

    ``source`` returns source train/val arrays only and an empty inner index.
    ``inner`` returns all original non-outer train/val arrays, permitting the
    original held-out-inner cohort after the runner's all-32-source barrier.
    This function never evaluates metrics and does not enforce that barrier;
    the runner must enforce it before requesting ``phase='inner'``.
    Public audit counts/hashes always describe the complete old locked roles.
    """
    if phase not in {"source", "inner"}:
        raise ValueError("phase must be source or inner")
    lock = _lock()
    name = task_name(task)
    if task not in lock["tasks"]:
        raise RuntimeError("TASK_NOT_IN_FROZEN_FOUR")
    expected = lock["source_contracts"][name]
    path = Path(cache_dir) / (task["outer_fold"] + ".npz") if cache_dir is not None else DEFAULT_CACHE / (task["outer_fold"] + ".npz")
    corpus_sha = file_sha(path)
    if corpus_sha != expected["corpus_sha256"]:
        raise RuntimeError(f"LOCK_CORPUS_MISMATCH:{name}")
    meta, audit, roles = _metadata_and_audit(path, task)
    _check_audit(audit, expected["split_audit"])
    keep = np.sort(np.concatenate([roles["train"], roles["val"]] + ([roles["inner"]] if phase == "inner" else [])))
    with zipfile.ZipFile(path) as archive:
        data = {key[:-4]: _read_rows(archive, key[:-4], keep) for key in archive.namelist() if key.endswith(".npy")}
    mapped = {key: np.searchsorted(keep, indices) for key, indices in roles.items() if key != "inner" or phase == "inner"}
    tr, va = mapped["train"], mapped["val"]
    inner_indices = mapped.get("inner", np.empty(0, dtype=np.int64))
    stats = original_fit_stats(data, tr)
    actual_stats_sha = stats_hash(stats)
    if actual_stats_sha != expected["stats_sha256"]:
        raise RuntimeError(f"LOCK_SCALER_MISMATCH:{name}:{actual_stats_sha}")
    audit.update({
        "corpus_sha256": corpus_sha, "stats_sha256": actual_stats_sha,
        "phase": phase, "materialized_row_count": int(len(keep)),
        "inner_label_rows_materialized": int(len(inner_indices)),
        "outer_label_rows_materialized": 0,
        "compressed_stream_traversal": "Compressed bytes for skipped rows may be decompressed while seeking; skipped rows are not converted to numeric arrays or scored.",
    })
    return data, tr, va, inner_indices, path, audit, stats


def _engineering(data: dict[str, np.ndarray], stats: dict[str, np.ndarray]) -> dict[str, Any]:
    mask = data["cycle_attn_mask"].astype(bool)
    target_mask = data["trajectory_mask"].astype(bool)
    checks = {
        "materialized_source_rows": int(len(mask)),
        "prefix_shape": list(data["cycle_curve_data"].shape[1:]),
        "target_shape": list(data["soh_trajectory"].shape[1:]),
        "all_missing_prefix_rows": int(np.sum(~mask.any(axis=1))),
        "invalid_anchor_rows": int(np.sum(~mask[:, 99])),
        "all_missing_earliest_five_rows": int(np.sum(~mask[:, :5].any(axis=1))),
        "missing_prefix_slots": int(np.sum(~mask)),
        "valid_curve_nonfinite_count": int(np.sum(~np.isfinite(data["cycle_curve_data"][mask]))),
        "valid_soh_nonfinite_count": int(np.sum(~np.isfinite(data["soh_input"][mask]))),
        "valid_target_nonfinite_count": int(np.sum(~np.isfinite(data["soh_trajectory"][target_mask]))),
        "all_missing_target_rows": int(np.sum(~target_mask.any(axis=1))),
        "scaler_all_finite_positive_std": bool(all(np.isfinite(v).all() for v in stats.values()) and np.all(stats["curve_std"] > 0) and np.all(stats["physical_std"] > 0)),
        "invalid_raw_nonzero_count": int(np.count_nonzero(data["cycle_curve_data"][~mask, :3])),
        "sample_filtering_performed": False,
    }
    bad = [key for key in ("all_missing_prefix_rows", "invalid_anchor_rows", "all_missing_earliest_five_rows", "valid_curve_nonfinite_count", "valid_soh_nonfinite_count", "valid_target_nonfinite_count", "all_missing_target_rows") if checks[key] != 0]
    if bad or not checks["scaler_all_finite_positive_std"]:
        raise RuntimeError("ENGINEERING_INPUT_FAILURE:" + ",".join(bad))
    return checks


def self_test() -> dict[str, str]:
    # Synthetic values only: exercise discontiguous and empty row selection.
    with io.BytesIO() as memory:
        values = np.arange(5 * 3 * 2, dtype=np.float32).reshape(5, 3, 2)
        np.savez_compressed(memory, values=values)
        memory.seek(0)
        with zipfile.ZipFile(memory) as archive:
            assert np.array_equal(_read_rows(archive, "values", np.array([0, 2, 4])), values[[0, 2, 4]])
            assert _read_rows(archive, "values", np.array([], dtype=np.int64)).shape == (0, 3, 2)
    return {"selective_npy_rows": "PASS", "synthetic_only": "PASS", "optimizer_updates": "0"}


def verify(cache_dir: Path | str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    lock = _lock()
    results = []
    local_paths = {}
    # Hash all four first, before opening any member array.
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
    for task in lock["tasks"]:
        path = cache / (task["outer_fold"] + ".npz")
        if file_sha(path) != lock["source_contracts"][task_name(task)]["corpus_sha256"]:
            raise RuntimeError("LOCK_CORPUS_MISMATCH:" + task_name(task))
    for task in lock["tasks"]:
        data, tr, va, inner, path, audit, stats = load_task_data(task, phase="source", cache_dir=cache)
        assert len(inner) == 0
        checks = _engineering(data, stats)
        results.append({"task": task, "status": "PASS", "audit": audit, "source_engineering": checks})
        local_paths[task_name(task)] = {"path": str(path.resolve()), "stats": {key: value.tolist() for key, value in stats.items()}}
        del data, stats
        gc.collect()
    public = {
        "status": "PASS_MATCHED_FROZEN_N36_L_CACHE",
        "acceptance_pass": True,
        "scope": "Retrospective attribution on existing processed L data only; no claim of prefix-available deployment information or cancellation of shared risks.",
        "base_commit": BASE_COMMIT,
        "old_lock_sha256": file_sha(ROOT / LOCK_REL),
        "original_fit_stats_source_sha256_lf": hashlib.sha256(_pinned_text(STATS_REL).encode()).hexdigest(),
        "self_test": self_test(),
        "tasks": results,
        "inner_predictions_or_metrics_computed": False,
        "outer_predictions_or_metrics_computed": False,
        "debug_optimizer_updates": 0,
        "data_rebuilt_or_relabelled": False,
        "cohort_changed": False,
        "future_metadata_note": "Selected source eol_index/nominal_capacity are retained only for old Dataset schema compatibility, not supplied as deployment model inputs.",
        "boundary": "Verification reads role metadata for all rows; only source train/val numeric arrays are materialized. ZIP stream seeking may traverse/decompress skipped compressed bytes; this is not an OS-level non-access claim.",
    }
    private = {"public_status": public["status"], "cache_directory": str(cache.resolve()), "tasks": local_paths}
    return public, private


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    public, private = verify(args.cache_dir)
    for path, value in ((PUBLIC_REPORT, public), (PRIVATE_REPORT, private)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": public["status"], "tasks": len(public["tasks"]), "inner_or_outer_metrics": False, "optimizer_updates": 0}))


if __name__ == "__main__":
    main()
