"""Bindings for the twelve independent F0 fits."""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from scripts.sr111_physical_view_v1.common import QUERY, json_value, read, sha, write


ROOT = Path(__file__).resolve().parents[2]
NAME = "sr111_fusion_attribution_v2"
PRIVATE = ROOT / ".cache" / NAME
PUBLIC = ROOT / "results" / NAME
REPORT = ROOT / "research" / NAME
CONFIG = ROOT / "configs" / NAME
BRANCH = "codex/sr111-fusion-attribution-record100-v2"
PARENT_STAGE = "sr111_physical_view_v1"
PARENT = Path(os.environ.get(
    "PCSA_FUSION_PARENT", ROOT.with_name("_sr111_physical_observable_record100_v1")))
PARENT_REPORT = PARENT / "research" / PARENT_STAGE / "report"
PARENT_PRIVATE = PARENT / ".cache" / PARENT_STAGE
PARENT_PUBLIC = PARENT / "results" / PARENT_STAGE
FOLDS = ("MATR", "HUST", "MICH", "ISU_ILCC")
SEEDS = (11, 22, 33)


def units():
    expected = [
        dict(name=f"{fold}_F0_seed{seed}", fold=fold, seed=seed, arm="F0",
             max_successful_updates=4000)
        for seed in SEEDS for fold in FOLDS
    ]
    if read(CONFIG / "UNITS.json") != expected:
        raise ValueError("Frozen F0 matrix changed")
    return expected


@lru_cache(maxsize=1)
def parent_lock():
    path = PARENT_REPORT / "EXPERIMENT_LOCK.json"
    spec = read(CONFIG / "SPEC.json")
    if sha(path) != spec["parent_lock_sha256"]:
        raise ValueError("Parent scientific lock identity changed")
    lock = read(path)
    for name, digest in lock["code_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Inherited runtime source differs: {name}")
    return lock


def initializer(seed):
    path = PARENT_REPORT / "INITIALIZER_AUTHENTICATION.json"
    if sha(path) != read(CONFIG / "SPEC.json")["parent_initializer_manifest_sha256"]:
        raise ValueError("Initializer authentication changed")
    entry = read(path)["base_archives"][str(seed)]
    archive = PARENT_PRIVATE / "initializations" / entry["filename"]
    if sha(archive) != entry["sha256"]:
        raise ValueError("Untrained PM16 bytes differ")
    return archive, entry


def verify_lock():
    lock = read(REPORT / "EXPERIMENT_LOCK.json")
    if lock["units"] != units() or lock["max_successful_updates"] != 48000:
        raise ValueError("F0 execution scope changed")
    parent_lock()
    for relative, digest in lock["local_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"F0 execution lock changed: {relative}")
    return lock


def source_receipts(*, complete):
    lock_sha = sha(REPORT / "EXPERIMENT_LOCK.json")
    receipts = {}
    for unit in units():
        name = unit["name"]
        path = PUBLIC / "fits" / (name + ".json")
        if not path.is_file():
            if complete:
                raise RuntimeError(f"Pending source fit: {name}")
            continue
        fit = read(path)
        if (fit["unit"] != unit or fit["status"] != "COMPLETE"
                or fit["lock_sha256"] != lock_sha or fit["target_label_reads"] != 0
                or not 2500 <= fit["successful_updates"] <= 4000):
            raise ValueError(f"Source receipt identity mismatch: {name}")
        for filename, key in (
            ("selected.pt", "selected_checkpoint_sha256"),
            ("last.pt", "resume_checkpoint_sha256"),
            ("source_validation.npz", "source_prediction_sha256"),
            ("history.json", "history_sha256"),
            ("EXECUTION_LEDGER.jsonl", "execution_ledger_sha256"),
        ):
            if sha(PRIVATE / "fits" / name / filename) != fit[key]:
                raise ValueError(f"Source payload identity mismatch: {name}/{filename}")
        receipts[name] = sha(path)
    return receipts


def verify_source_seal():
    verify_lock()
    path = REPORT / "SOURCE_SELECTIONS_SEALED.json"
    seal = read(path)
    if (seal["status"] != "ALL_12_F0_SOURCE_SELECTIONS_SEALED"
            or seal["lock_sha256"] != sha(REPORT / "EXPERIMENT_LOCK.json")
            or seal["fit_receipt_sha256"] != source_receipts(complete=True)):
        raise ValueError("F0 source selection seal mismatch")
    return seal
