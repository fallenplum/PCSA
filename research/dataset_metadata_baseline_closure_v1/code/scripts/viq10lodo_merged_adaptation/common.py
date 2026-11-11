from pathlib import Path
import os

from scripts.viq10lodo_source_adaptation import common as v1
from scripts.viq10lodo_time_batched_v2 import common as v2


ROOT = v1.ROOT
STAGE = "viq_only_10lodo_merged_source_adaptation_v2"
PRIVATE = Path(os.environ.get("PCSA_MERGED_ADAPT_PRIVATE_ROOT", str(ROOT / ".cache" / STAGE)))
PUBLIC = ROOT / "results" / STAGE
REPORT = ROOT / "report" / STAGE
require, read, write, sha, process_lock = v1.require, v1.read, v1.write, v1.sha, v1.process_lock


def registrations():
    return [dict(unit=unit, execution_stage=v2.STAGE if unit["arm"] == "TimeMixerPP-VIQ" else v1.STAGE)
            for unit in v1.units()]


def owner(registration):
    return v2 if registration["execution_stage"] == v2.STAGE else v1


def lock_path():
    return REPORT / "EXPERIMENT_LOCK.json"


def verify_lock():
    v1.verify_lock()
    v2.verify_lock()
    lock = read(lock_path())
    require(lock["status"] == "MERGED_90_V1_30_TIME_V2_LOCKED"
            and lock["registrations"] == registrations()
            and lock["v1_lock_sha256"] == sha(v1.lock_path())
            and lock["time_v2_lock_sha256"] == sha(v2.lock_path()), "MERGED_SOURCE_MATRIX_IDENTITY_CHANGED")
    for relative, digest in lock["code_sha256"].items():
        require(sha(ROOT / relative) == digest, "MERGED_EXECUTION_CODE_CHANGED_" + relative)
    return lock
