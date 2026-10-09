"""Frozen M6 source-train cross-validation lineage and metric helpers."""
from pathlib import Path
import hashlib
import numpy as np
from m0_common import (SourceDataset, batch_device, fit_stats, ids_hash, load_fold,
    metric_rows, module_hash, read_json, set_seed, sha, summarize, write_csv, write_json)
from src.models.m6_gate_information import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m6_gate_information"
LOCK = ROOT / "configs/M6_GATE_INFORMATION_AUDIT_LOCK.json"
SOURCES = ("src/models/m6_gate_information/model.py", "src/models/m6_gate_information/__init__.py",
           "scripts/m6_common.py", "scripts/run_m6_gate_information.py",
           "scripts/audit_m6_gate_information.py", "tests/test_m6_gate_information.py")


def code_hashes():
    return {p: sha(ROOT / p) for p in SOURCES}


def run_path(variant, outer, seed):
    return OUT / "fits" / variant / f"cv{outer}" / f"seed{seed}"


def _fold_assignment(data, source_train):
    ids = np.asarray(data["battery_id"]).astype(str)
    domains = np.asarray(data["canonical_dataset_id"]).astype(str)
    assignments = {}
    for domain in sorted(set(domains[source_train])):
        candidates = [int(i) for i in source_train if domains[i] == domain]
        candidates.sort(key=lambda i: hashlib.sha256((ids[i] + "|M6-CV-20261009").encode()).hexdigest())
        for j, i in enumerate(candidates):
            assignments[i] = j % 3
    return assignments


def cv_splits():
    data, source_train, old_val, old_stats, old_lineage = load_fold("HUST")
    source_train = np.asarray(source_train, dtype=np.int64)
    assignment = _fold_assignment(data, source_train)
    ids = np.asarray(data["battery_id"]).astype(str)
    domains = np.asarray(data["canonical_dataset_id"]).astype(str)
    result = []
    for outer in range(3):
        assessment = np.asarray(sorted(i for i in source_train if assignment[i] == outer), dtype=np.int64)
        pool = [int(i) for i in source_train if assignment[i] != outer]
        # A fixed 10% domain-stratified selection set is used solely for epoch
        # selection. It is never passed to the OOF assessment evaluator.
        selection = []
        for domain in sorted(set(domains[pool])):
            members = [i for i in pool if domains[i] == domain]
            members.sort(key=lambda i: hashlib.sha256((ids[i] + "|M6-SELECT-20261009").encode()).hexdigest())
            selection.extend(members[:max(1, int(round(len(members) * .10)))])
        selection = np.asarray(sorted(selection), dtype=np.int64)
        train = np.asarray(sorted(set(pool) - set(selection)), dtype=np.int64)
        assert not set(train) & set(selection) and not set(train) & set(assessment) and not set(selection) & set(assessment)
        assert set(train) | set(selection) | set(assessment) == set(source_train)
        result.append({"outer": outer, "data": data, "train": train, "selection": selection,
                       "assessment": assessment,
                       "stats": fit_stats(data, train),
                       "lineage": {
                           "scope": "source_train_internal_3fold_oof",
                           "base_fold": "HUST", "old_source_train_count": int(len(source_train)),
                           "train_count": int(len(train)), "selection_count": int(len(selection)),
                           "assessment_count": int(len(assessment)),
                           "train_ids_hash": ids_hash(ids[train].tolist()),
                           "selection_ids_hash": ids_hash(ids[selection].tolist()),
                           "assessment_ids_hash": ids_hash(ids[assessment].tolist()),
                           "assessment_domains": sorted(set(domains[assessment])),
                           "stats_fit": "inner_train_only", "outer_test_accessed": False,
                           "old_source_validation_accessed": False,
                       }})
    assert sum(len(x["assessment"]) for x in result) == len(source_train)
    assert len(set(np.concatenate([x["assessment"] for x in result]))) == len(source_train)
    return result


def lineage_snapshot():
    return [{k: v for k, v in x.items() if k == "outer" or k == "lineage"}
            for x in cv_splits()]
