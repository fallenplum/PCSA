"""Finite physical-value experiment identity and private parent bindings."""

from functools import lru_cache
import os
from pathlib import Path

from scripts.sr111_physical_view_v1.common import QUERY, json_value, read, sha, write

ROOT = Path(__file__).resolve().parents[2]
NAME = "sr111_physical_value_v3"
PRIVATE = ROOT / ".cache" / NAME
PUBLIC = ROOT / "results" / NAME
REPORT = ROOT / "research" / NAME
CONFIG = ROOT / "configs" / NAME
ORIGINAL = Path(
    os.environ.get(
        "PCSA_VALUE_ORIGINAL", ROOT.with_name("_sr111_physical_observable_record100_v1")
    )
)
PARENT = Path(
    os.environ.get(
        "PCSA_VALUE_PARENT", ROOT.with_name("_sr111_fusion_attribution_record100_v2")
    )
)
ORIGINAL_PRIVATE = ORIGINAL / ".cache/sr111_physical_view_v1"
ORIGINAL_REPORT = ORIGINAL / "research/sr111_physical_view_v1/report"
PARENT_REPORT = PARENT / "research/sr111_fusion_attribution_v2"
BRANCH = "codex/sr111-physical-value-record100-v3"
FOLDS = ("MATR", "HUST", "MICH", "ISU_ILCC")
SEEDS = (11, 22, 33)
ARMS = ("F_MASK", "F_VIQ")


def units():
    expected = [
        dict(
            name=f"{fold}_{arm}_seed{seed}",
            fold=fold,
            seed=seed,
            arm=arm,
            max_successful_updates=4000,
        )
        for seed in SEEDS
        for fold in FOLDS
        for arm in ARMS
    ]
    if read(CONFIG / "UNITS.json") != expected:
        raise ValueError("Frozen 24-unit matrix changed")
    return expected


@lru_cache(maxsize=1)
def original_lock():
    spec = read(CONFIG / "SPEC.json")
    path = ORIGINAL_REPORT / "EXPERIMENT_LOCK.json"
    if sha(path) != spec["original_lock_sha256"]:
        raise ValueError("Original scientific lock mismatch")
    lock = read(path)
    for name, digest in lock["code_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Original runtime code mismatch: " + name)
    if sha(PARENT_REPORT / "EXPERIMENT_LOCK.json") != spec["parent_F0_lock_sha256"]:
        raise ValueError("F0 scientific lock mismatch")
    return lock


def initializer(seed):
    path = ORIGINAL_REPORT / "INITIALIZER_AUTHENTICATION.json"
    if sha(path) != read(CONFIG / "SPEC.json")["original_initializer_manifest_sha256"]:
        raise ValueError("Initializer identity mismatch")
    entry = read(path)["base_archives"][str(seed)]
    archive = ORIGINAL_PRIVATE / "initializations" / entry["filename"]
    if sha(archive) != entry["sha256"]:
        raise ValueError("Untrained PM16 archive mismatch")
    return archive, entry


def verify_lock():
    original_lock()
    lock = read(REPORT / "EXPERIMENT_LOCK.json")
    if lock["units"] != units() or lock["max_successful_updates"] != 96000:
        raise ValueError("Execution scope changed")
    for name, digest in lock["local_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Execution identity changed: " + name)
    return lock


def source_receipts(complete=True):
    receipts = {}
    lock_sha = sha(REPORT / "EXPERIMENT_LOCK.json")
    for unit in units():
        name = unit["name"]
        path = PUBLIC / "fits" / (name + ".json")
        if not path.is_file():
            if complete:
                raise RuntimeError("Pending source fit: " + name)
            continue
        fit = read(path)
        if (
            fit["status"] != "COMPLETE"
            or fit["unit"] != unit
            or fit["lock_sha256"] != lock_sha
            or fit["target_label_reads"] != 0
            or not 2500 <= fit["successful_updates"] <= 4000
        ):
            raise ValueError("Invalid source receipt: " + name)
        for filename, key in (
            ("selected.pt", "selected_checkpoint_sha256"),
            ("last.pt", "resume_checkpoint_sha256"),
            ("source_validation.npz", "source_prediction_sha256"),
            ("history.json", "history_sha256"),
            ("EXECUTION_LEDGER.jsonl", "execution_ledger_sha256"),
        ):
            if sha(PRIVATE / "fits" / name / filename) != fit[key]:
                raise ValueError(
                    "Private fit identity mismatch: " + name + "/" + filename
                )
        receipts[name] = sha(path)
    return receipts


def verify_source_seal():
    verify_lock()
    seal = read(REPORT / "SOURCE_SELECTIONS_SEALED.json")
    if (
        seal["status"] != "ALL_24_SOURCE_SELECTIONS_SEALED"
        or seal["lock_sha256"] != sha(REPORT / "EXPERIMENT_LOCK.json")
        or seal["fit_receipt_sha256"] != source_receipts()
    ):
        raise ValueError("24 source selections must be sealed")
    return seal
