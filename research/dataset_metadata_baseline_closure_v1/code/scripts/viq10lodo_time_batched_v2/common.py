"""Separate30-unit execution identity over the unchanged source data."""
import os
from pathlib import Path

from scripts.viq10lodo_source_adaptation import common as base


ROOT = base.ROOT
old = base.old
STAGE = "viq_only_10lodo_time_batched_v2"
PRIVATE = Path(os.environ.get("PCSA_TIME_V2_PRIVATE_ROOT", str(ROOT / ".cache" / STAGE)))
PUBLIC = ROOT / "results" / STAGE
REPORT = ROOT / "report" / STAGE
CONFIG = ROOT / "configs" / STAGE
ARMS = ("TimeMixerPP-VIQ",)
FOLDS, SEEDS, QUERY = base.FOLDS, base.SEEDS, base.QUERY
require, read, write, sha = base.require, base.read, base.write, base.sha
save_npz, process_lock = base.save_npz, base.process_lock
load_source, original_fit = base.load_source, base.original_fit


def units():
    return [unit for unit in base.units() if unit["arm"] == ARMS[0]]


def configuration(arm):
    require(arm == ARMS[0], "TIME_V2_ARM_REQUIRED")
    return dict(base.configuration(arm), microbatch=8,
                execution_revision="TimeMixer_official_training_batch_period_v2",
                training_period_routing="official_batch_mean_per_microbatch8",
                evaluation_period_routing="per_cell_batch1",
                batchnorm_modules=0)


def lock_path():
    return REPORT / "EXPERIMENT_LOCK.json"


def verify_lock():
    base.verify_lock()
    lock = read(lock_path())
    require(lock["status"] == "TIME_BATCHED_V2_LOCKED" and lock["units"] == units()
            and lock["configuration"] == configuration(ARMS[0])
            and lock["base_v1_lock_sha256"] == sha(base.lock_path()), "TIME_V2_LOCK_IDENTITY_CHANGED")
    for relative, value in lock["code_sha256"].items():
        require(sha(ROOT / relative) == value, "TIME_V2_EXECUTION_SOURCE_CHANGED_" + relative)
    for relative, value in lock["artifact_sha256"].items():
        require(sha(ROOT / relative) == value, "TIME_V2_EXECUTION_ARTIFACT_CHANGED_" + relative)
    return lock
