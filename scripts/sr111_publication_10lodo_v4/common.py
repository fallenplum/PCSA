"""Frozen ten-fold registration and runtime identity."""
from pathlib import Path
import os
from functools import lru_cache

from scripts.sr111_physical_view_v1.common import DOMAIN_COUNTS, QUERY, json_value, read, sha, write

ROOT = Path(__file__).resolve().parents[2]
TAG = "sr111_publication_10lodo_v4"
PRIVATE = ROOT / ".cache" / TAG
REPORT = ROOT / "research" / TAG
CONFIG = ROOT / "configs" / TAG
PUBLIC = ROOT / "results" / TAG
FOLDS = tuple(DOMAIN_COUNTS)
SEEDS = (31415, 2024, 1234)
ARMS = ("F",)
OLD_FOLDS = ("MATR", "HUST", "MICH", "ISU_ILCC")
BRANCH = "codex/sr111-publication-10lodo-v4"
BASE = "12fcf6869bc57b3fbcf1dec96163b8b47dd4222d"


def path_setting(key):
    return Path(os.environ[key]).resolve(strict=True)


def units():
    expected = [dict(name=f"{fold}_F_seed{seed}", fold=fold, seed=seed, arm="F",
                     max_successful_updates=4000) for seed in SEEDS for fold in FOLDS]
    if read(CONFIG / "UNITS.json") != expected:
        raise ValueError("Default registration differs from the 30 frozen F_phys units")
    return expected


@lru_cache(maxsize=1)
def verify_lock():
    lock = read(REPORT / "EXPERIMENT_LOCK.json")
    if lock["units"] != units() or lock["maximum_successful_updates"] != 120000:
        raise ValueError("Invalid training matrix or budget")
    for name, expected in lock["code_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Locked code changed: {name}")
    return lock


def seal_source():
    path = REPORT / "SOURCE_SELECTIONS_SEALED.json"
    lock_hash = sha(REPORT / "EXPERIMENT_LOCK.json")
    receipts = {}
    updates = 0
    for unit in verify_lock()["units"]:
        name = unit["name"]
        receipt_path = PUBLIC / "fits" / f"{name}.json"
        result = read(receipt_path)
        if (result["unit"] != unit or result["lock_sha256"] != lock_hash
                or result["status"] != "COMPLETE" or result["target_label_reads"] != 0
                or not 2500 <= result["successful_updates"] <= 4000):
            raise ValueError(f"Invalid source receipt: {name}")
        for file, field in (("selected.pt", "selected_checkpoint_sha256"),
                            ("last.pt", "resume_checkpoint_sha256"),
                            ("history.json", "history_sha256"),
                            ("EXECUTION_LEDGER.jsonl", "execution_ledger_sha256"),
                            ("source_validation.npz", "source_prediction_sha256")):
            if sha(PRIVATE / "fits" / name / file) != result[field]:
                raise ValueError(f"Source artifact mismatch: {name}/{file}")
        updates += result["successful_updates"]
        receipts[name] = sha(receipt_path)
    record = dict(status="ALL_30_F_PHYS_SOURCE_SELECTIONS_SEALED", lock_sha256=lock_hash,
                  fit_receipt_sha256=receipts, successful_updates=updates,
                  new_target_evaluations_before_seal=0)
    if path.exists():
        if read(path) != record:
            raise ValueError("Existing source seal differs from the authenticated fits")
    else:
        write(path, record)
    return record


@lru_cache(maxsize=1)
def verify_source_seal():
    path = REPORT / "SOURCE_SELECTIONS_SEALED.json"
    if not path.exists():
        raise RuntimeError("Source selections must be sealed before target decoding")
    return seal_source()
