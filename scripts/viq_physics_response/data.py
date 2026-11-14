"""Attach source-scaled response descriptors to the authenticated VIQ tasks."""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from scripts.srsr_physics_v1 import data as original
from scripts.srsr_physics_v2.data import _source_ids

read, write, sha = original.read, original.write, original.sha
QUERY = original.QUERY
SCALER_VERSION = "VIQ_RESPONSE_BANK26_SOURCE_ROBUST_V1"


def parent_binding(binding):
    return read(binding["parent_binding"])


@lru_cache(maxsize=2)
def _bank(path, expected_sha):
    assert sha(path) == expected_sha, "RESPONSE_PREFIX_BANK_IDENTITY"
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in
                  ("ids", "domains", "features", "feature_mask", "shape_viq", "shape_mask")}
    assert result["features"].shape == (576, 100, 26)
    assert result["feature_mask"].shape == (576, 100, 26)
    assert result["shape_viq"].shape == (576, 100, 2, 150, 3)
    assert result["shape_mask"].shape == (576, 100, 2, 150)
    assert len(set(result["ids"].astype(str))) == 576
    observed = result["feature_mask"].astype(bool)
    assert np.isfinite(result["features"][observed]).all()
    assert np.isfinite(result["shape_viq"][result["shape_mask"].astype(bool)]).all()
    return result


def fit_scaler(features, mask):
    features, mask = np.asarray(features), np.asarray(mask, bool)
    assert features.shape == mask.shape and features.shape[-1] == 26
    location, scale, counts = np.zeros(26), np.ones(26), np.zeros(26, np.int64)
    for column in range(26):
        values = features[..., column][mask[..., column]].astype(np.float64)
        assert np.isfinite(values).all()
        counts[column] = len(values)
        if len(values):
            location[column] = np.median(values)
            lower, upper = np.percentile(values, (25, 75))
            spread = (upper - lower) / 1.349
            if spread > 1e-8:
                scale[column] = spread
    return dict(version=SCALER_VERSION, median=location.tolist(), robust_scale=scale.tolist(),
                source_train_count=counts.tolist(), fit_role="source_train_only",
                source_unobserved_columns_masked_in_all_roles=True)


def transform(features, mask, scaler):
    assert scaler["version"] == SCALER_VERSION
    location = np.asarray(scaler["median"], np.float64)
    scale = np.asarray(scaler["robust_scale"], np.float64)
    active = np.asarray(scaler["source_train_count"]) > 0
    observed = np.asarray(mask, bool) & active
    safe = np.where(observed, features, location).astype(np.float64)
    result = np.where(observed, (safe - location) / scale, 0.)
    assert np.isfinite(result).all() and np.all(np.abs(result) <= np.finfo(np.float32).max)
    return result.astype(np.float32), observed


def prepare(binding_path, spec_path):
    binding, spec = read(binding_path), read(spec_path)
    parent = parent_binding(binding)
    bank = _bank(binding["response_bank"], binding["response_bank_sha256"])
    lookup = {str(name): index for index, name in enumerate(bank["ids"])}
    receipts = {}
    contexts = [row["name"] for row in spec["source_inner_contexts"]] + spec["folds"]
    for context in contexts:
        train_ids, val_ids = (_source_ids(parent, context, role) for role in ("train", "val"))
        assert not set(train_ids) & set(val_ids)
        ix = np.asarray([lookup[str(name)] for name in train_ids], np.int64)
        scaler = fit_scaler(bank["features"][ix], bank["feature_mask"][ix])
        alternative = bank["features"].copy()
        outside = np.ones(len(bank["ids"]), bool)
        outside[ix] = False
        alternative[outside] = np.nan
        assert scaler == fit_scaler(alternative[ix], bank["feature_mask"][ix])
        manifest = dict(status="DONE_WITH_EVIDENCE", context=context, feature_scaler=scaler,
            response_bank_sha256=binding["response_bank_sha256"],
            source_train_cells=len(train_ids), source_validation_cells=len(val_ids),
            source_train_ID_order_sha256=hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
            parent_data_manifest_sha256=sha(Path(parent["private_root"])/"data"/context/"MANIFEST.json"),
            original_VIQ_scaler_masks_queries_labels_and_splits_reused=True,
            nontrain_feature_rewrite_scaler_invariant=True, target_label_array_decodes=0)
        target = Path(binding["private_root"])/"data"/context/"MANIFEST.json"
        if target.exists():
            assert read(target) == manifest, "EXISTING_RESPONSE_MANIFEST_DIFFERS"
        else:
            write(target, manifest)
        receipts[context] = manifest
    write(Path(binding["public_root"])/"SOURCE_SCALER_CERTIFICATION.json", dict(
        status="PASS", contexts=len(receipts), source_train_only=True,
        nontrain_rewrite_invariance_passed=len(receipts), target_label_reads=0,
        source_train_count_by_context={name: row["source_train_cells"] for name, row in receipts.items()}))
    return receipts


def load(binding, context, fold, role, *, target_allowed=False):
    if role == "test" and not target_allowed:
        raise RuntimeError("RESPONSE_TARGET_ACCESS_REQUIRES_ALL_SOURCE_SEAL")
    if role == "inner":
        seal = read(Path(binding["public_root"])/"ALL_SOURCE_SELECTIONS_SEALED.json")
        assert seal["status"] == "DONE_WITH_EVIDENCE"
        assert len(seal["new_source_selections"]) == seal["expected_completed_fits"]
        assert sha(Path(binding["public_root"])/"P2_SOURCE_SEALED.json") == seal["P2_source_seal_sha256"]
    parent = parent_binding(binding)
    manifest_path = Path(binding["private_root"])/"data"/context/"MANIFEST.json"
    manifest = read(manifest_path)
    lock_path = Path(binding["execution_lock"])
    if lock_path.exists():
        assert sha(manifest_path) == read(lock_path)["data_manifest_sha256"][context]
    assert sha(Path(parent["private_root"])/"data"/context/"MANIFEST.json") == manifest["parent_data_manifest_sha256"]
    pack = original.load(parent, context, fold, role, target_allowed=target_allowed)
    bank = _bank(binding["response_bank"], binding["response_bank_sha256"])
    lookup = {str(name): index for index, name in enumerate(bank["ids"])}
    ix = np.asarray([lookup[str(name)] for name in pack["ids"]], np.int64)
    pack["features"], pack["feature_mask"] = transform(
        bank["features"][ix], bank["feature_mask"][ix], manifest["feature_scaler"])
    pack["shape_mask"] = bank["shape_mask"][ix].astype(bool)
    pack["shape_viq"] = np.where(pack["shape_mask"][..., None], bank["shape_viq"][ix], 0.).astype(np.float32)
    return pack


def negative_features(pack, train, arm):
    return pack, dict(intervention="NONE", cells=len(pack["ids"]))
