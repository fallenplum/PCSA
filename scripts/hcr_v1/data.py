"""Selective source-row access to the unchanged historical L corpus.

NPZ compressed bytes may be traversed to reach requested rows; only explicitly
selected source rows are converted to arrays. This is not raw-pipeline causal
qualification. The legacy whole-corpus adapter and test loader are never used.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

IDENTITY_FIELDS = frozenset({"battery_id", "chemistry", "canonical_dataset_id"})
SOURCE_FIELDS = frozenset({"cycle_curve_data", "cycle_attn_mask", "soh_input",
                           "soh_trajectory", "trajectory_mask"})


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _header(stream):
    version = np.lib.format.read_magic(stream)
    need(version in {(1, 0), (2, 0)}, "UNSUPPORTED_NPY_HEADER_VERSION")
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
              else np.lib.format.read_array_header_2_0)
    shape, fortran, dtype = reader(stream)
    need(bool(shape) and not fortran and not dtype.hasobject, "C_ORDER_NONOBJECT_ROWS_REQUIRED")
    return tuple(shape), dtype, stream.tell()


def archive_headers(path):
    """Names/shapes/dtypes only; no member payload arrays are decoded."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            need(name.endswith(".npy") and "/" not in name, "EXACT_FLAT_NUMPY_ARCHIVE_REQUIRED")
            with archive.open(name) as stream:
                shape, dtype, offset = _header(stream)
            result[name[:-4]] = {"shape": list(shape), "dtype": dtype.str, "data_offset": offset}
    return result


def read_rows(path, field, rows, *, identity=False):
    """No np.load(all-fields), pickle, test-role numerical array or repair path."""
    need(field in (IDENTITY_FIELDS if identity else SOURCE_FIELDS), "FIELD_NOT_ALLOWLISTED")
    rows = list(rows)
    need(all(type(i) is int and i >= 0 for i in rows) and
         len(rows) == len(set(rows)), "UNIQUE_NONNEGATIVE_ROW_INDICES_REQUIRED")
    with zipfile.ZipFile(path) as archive, archive.open(field + ".npy") as stream:
        shape, dtype, offset = _header(stream)
        need(all(i < shape[0] for i in rows), "ROW_OUTSIDE_CORPUS")
        need(dtype.kind in "US" if identity else dtype.kind in "bifu", "FIELD_DTYPE_ROLE_CHANGED")
        row_shape = shape[1:]
        row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
        values = {}
        for index in sorted(rows):
            stream.seek(offset + index * row_bytes)
            body = stream.read(row_bytes)
            need(len(body) == row_bytes, "TRUNCATED_SELECTED_ROW")
            values[index] = np.frombuffer(body, dtype=dtype).copy().reshape(row_shape)
    return np.stack([values[i] for i in rows]) if rows else np.empty((0, *row_shape), dtype=dtype)


@dataclass(frozen=True)
class SourceRoles:
    fold: str
    train: tuple[int, ...]
    val: tuple[int, ...]
    source: tuple[int, ...]
    names: tuple[str, ...]
    domains: tuple[str, ...]
    split_sha256: str


def source_roles(corpus, split_path):
    headers = archive_headers(corpus)
    need(IDENTITY_FIELDS <= set(headers), "CORPUS_IDENTITY_FIELDS_MISSING")
    n = headers["battery_id"]["shape"][0]
    rows = list(range(n))
    ids, chemistry, domains = [read_rows(corpus, field, rows, identity=True).astype(str)
                              for field in ("battery_id", "chemistry", "canonical_dataset_id")]
    need(len(set(ids)) == n and all(len(values) == n for values in (chemistry, domains)),
         "CORPUS_IDENTITY_COHORT_CHANGED")
    split = json_read(split_path)
    need(split.get("hash_seed") == 20260908 and
         split.get("optimization_seeds_share_this_split") == [42, 2024, 3407],
         "ORIGINAL_SPLIT_CONTRACT_REQUIRED")
    roles = {key: set(split[key]) for key in ("train", "val", "test")}
    need(all(len(split[key]) == len(roles[key]) for key in roles) and
         not (roles["train"] & roles["val"] or roles["train"] & roles["test"] or
              roles["val"] & roles["test"]), "OVERLAPPING_OR_DUPLICATE_ROLES")
    li = {name for name, chem in zip(ids, chemistry) if chem == "Li-ion"}
    need(set.union(*roles.values()) == li, "LI_SPLIT_MEMBERSHIP_CHANGED")
    fold = split["outer_test_dataset"]
    need(roles["test"] == {name for name, dom, chem in zip(ids, domains, chemistry)
                           if dom == fold and chem == "Li-ion"}, "OUTER_ROLE_METADATA_CHANGED")
    for domain in sorted(set(domains[chemistry == "Li-ion"])):
        if domain == fold:
            continue
        candidates = sorted(name for name, dom, chem in zip(ids, domains, chemistry)
                            if dom == domain and chem == "Li-ion")
        count = max(1, int(np.floor(len(candidates) * .1 + .5))) if len(candidates) >= 10 else 0
        ranked = sorted(candidates, key=lambda name: hashlib.sha256(
            f"20260908\t{domain}\t{name}".encode()).hexdigest())
        need(roles["val"] & set(candidates) == set(ranked[:count]), "HASH_SELECTED_VALIDATION_CHANGED")
    train = tuple(i for i, name in enumerate(ids) if name in roles["train"])
    val = tuple(i for i, name in enumerate(ids) if name in roles["val"])
    source = tuple(sorted((*train, *val)))
    return SourceRoles(fold, train, val, source, tuple(ids), tuple(domains), sha(split_path))


def source_mask_qualification(corpus, roles):
    """Legacy reconstruction is allowed only if it equals actual stored masks."""
    cycle = read_rows(corpus, "cycle_attn_mask", list(roles.source))
    future = read_rows(corpus, "trajectory_mask", list(roles.source))
    need(cycle.shape == (len(roles.source), 100) and
         future.shape == (len(roles.source), 5000), "ORIGINAL_MASK_SHAPES_CHANGED")
    need(np.isfinite(cycle).all() and np.isfinite(future).all() and
         np.isin(cycle, (0, 1)).all() and np.isin(future, (0, 1)).all(), "NONBINARY_OR_NONFINITE_MASK")
    cycle = cycle.astype(bool)
    future = future.astype(bool)
    # Historical canonical inclusion requires >=100 visible cycle slots.
    all_prefix = cycle.all(axis=1)
    end = np.where(future, np.arange(5000)[None, :] + 1, 0).max(axis=1)
    # The original canonical corpus copied a K=100 sample's future-only mask:
    # [100,record_end), NOT [0,record_end). For K<100 the old adapter expands
    # support to [K,record_end); stored masks alone cannot certify those labels.
    positions = np.arange(5000)[None, :]
    expected = (positions >= 100) & (positions < end[:, None])
    contiguous = (future == expected).all(axis=1)
    eligible = end > 100
    failures = [roles.names[index] for index, ok in zip(roles.source, all_prefix & contiguous & eligible) if not ok]
    public = {
        "status": "PASS_STORED_SOURCE_MASKS_MATCH_LEGACY_CONTIGUOUS_RECONSTRUCTION" if not failures
                  else "STOP_STORED_MASK_CONTRACT_INCONSISTENCY",
        "fold": roles.fold, "train_batteries": len(roles.train), "val_batteries": len(roles.val),
        "source_batteries": len(roles.source), "fully_observed_prefix_rows": int(all_prefix.sum()),
        "contiguous_trajectory_mask_rows": int(contiguous.sum()),
        "future_supported_rows": int(eligible.sum()), "failed_source_rows": len(failures),
        "numeric_or_boolean_rows_decoded": {"cycle_attn_mask": len(roles.source),
                                            "trajectory_mask": len(roles.source)},
        "outer_numeric_rows_decoded": 0, "target_values_decoded": 0,
        "scope": "stored_K100_future_masks_only_not_K_less_100_target_validity_or_raw_pipeline_causality",
    }
    return public, failures
