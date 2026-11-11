"""Separate execution identity over unchanged historical VIQ-only data."""
import os
from pathlib import Path

from scripts.viq10lodo_baseline_repair import common as old


ROOT = old.ROOT
STAGE = "viq_only_10lodo_source_adaptation_v1"
PRIVATE = Path(os.environ.get("PCSA_SOURCE_ADAPT_PRIVATE_ROOT", str(ROOT / ".cache" / STAGE)))
PUBLIC = ROOT / "results" / STAGE
REPORT = ROOT / "report" / STAGE
CONFIG = ROOT / "configs" / STAGE
ARMS = ("CPMLP-VIQ", "S-Mamba-VIQ", "TimeMixerPP-VIQ", "PatchTST-VIQ")
FOLDS, SEEDS, QUERY = old.FOLDS, old.SEEDS, old.QUERY
read, write, sha = old.read, old.write, old.sha
save_npz, process_lock = old.save_npz, old.process_lock
MICROBATCH = {"CPMLP-VIQ": 16, "S-Mamba-VIQ": 2, "TimeMixerPP-VIQ": 1, "PatchTST-VIQ": 16}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def units():
    return [unit for unit in old.units() if unit["arm"] in ARMS]


def configuration(arm):
    require(arm in ARMS, "SOURCE_ADAPT_ARM_UNREGISTERED")
    return dict(optimizer="AdamW", learning_rate=3e-4, weight_decay=0.01,
                betas=[0.9, 0.999], eps=1e-8, gradient_clip=1.0,
                effective_batch=32, microbatch=MICROBATCH[arm], precision="FP32",
                scheduler="none", max_successful_updates=4000, validation_interval=100,
                earliest_stopping_update=2500, patience=10, patience_reset_through_update=1500,
                update0_eligible=False, main_cutoff=100, auxiliary_cutoffs=[],
                query_loss="native_masked_MSE", anchor_loss="native_masked_MSE",
                query_weight=1.0, anchor_weight=1.0, denominator="full_effective_batch_legal_support",
                source_selection="native_point_weighted_MAPE", selection_tie_tolerance=1e-12,
                epoch_shuffle_seed_suffix=20261108, drop_last=False,
                durable_checkpoint_interval=100,
                recovery="last_full_checkpoint_then_recompute_unpersisted_interval_with_explicit_physical_work")


def lock_path():
    return REPORT / "EXPERIMENT_LOCK.json"


def verify_lock():
    lock = read(lock_path())
    require(lock["status"] == "SOURCE_ADAPTATION_LOCKED" and lock["units"] == units()
            and lock["configurations"] == {arm: configuration(arm) for arm in ARMS}, "SOURCE_ADAPT_LOCK_IDENTITY")
    for relative, digest in lock["code_sha256"].items():
        require(sha(ROOT / relative) == digest, "SOURCE_ADAPT_CODE_CHANGED_" + relative)
    for relative, digest in lock["artifact_sha256"].items():
        require(sha(ROOT / relative) == digest, "SOURCE_ADAPT_ARTIFACT_CHANGED_" + relative)
    return lock


def load_source(fold, role):
    require(role in ("train", "val") and fold in FOLDS, "SOURCE_ONLY_ROLE_REQUIRED")
    return old.load_data(fold, role, include_reference=False, include_capacity_state=False, include_aux_life=False)


def original_fit(unit):
    path = old.PUBLIC / "fits" / (unit["name"] + ".json")
    current = read(path)
    if current["status"] == "AUTHENTICATED_REUSE":
        binding = read(old.PRIVATE / "REUSE_BINDINGS.json")[unit["name"]]
        original_path = Path(binding["original_fit_receipt_path"])
        original = read(original_path)
        authentication = read(old.PUBLIC / "SOURCE_REUSE_AUTHENTICATION.json")["entries"][unit["name"]]
        require(sha(original_path) == authentication["original_fit_receipt_sha256"],
                "SOURCE_ADAPT_REUSED_ORIGINAL_FIT_CHANGED")
    else:
        require(current["status"] == "COMPLETE", "SOURCE_ADAPT_ORIGINAL_FIT_INCOMPLETE")
        original_path, original = path, current
    require(original["unit"]["arm"] == unit["arm"] and original["unit"]["fold"] == unit["fold"]
            and original["unit"]["seed"] == unit["seed"], "SOURCE_ADAPT_ORIGINAL_COORDINATES_CHANGED")
    return original, original_path
