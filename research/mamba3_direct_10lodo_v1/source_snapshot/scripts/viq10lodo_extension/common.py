"""Independent eighty-unit extension and the combined 180-selection role gate."""
from pathlib import Path

from scripts.viq10lodo import common as base


ROOT = base.ROOT
STAGE = "viq_only_10lodo_extension_v1"
PRIVATE = base.PRIVATE / "extensions" / "four_baselines_v1"
PUBLIC = ROOT / "results" / STAGE
REPORT = ROOT / "report" / STAGE
CONFIG = ROOT / "configs" / STAGE
SPEC = CONFIG / "SPEC.json"
TASK = CONFIG / "TASK_SPEC.md"
BASE_LOCK_SHA256 = "253745ea71c09be0ca5bd51b531070fa846f5964ed11add24f0274f203eece0f"
SOURCE_SEAL_STATUS = "ALL_164_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED"
FOLDS = base.FOLDS
SEEDS = base.SEEDS
ARMS = ("PatchTST-VIQ", "iTransformer-VIQ", "CPMLP-VIQ", "TimeMixerPP-VIQ")
NATIVE_ARMS = ARMS
FLOW_ARMS = ()
QUERY = base.QUERY.copy()
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def units():
    value = read(SPEC)["units"]
    expected = [dict(name=arm.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed),
                     arm=arm, fold=fold, seed=seed, action="new_train", reuse=False)
                for seed in SEEDS for fold in FOLDS for arm in ARMS]
    _require(value == expected and len(value) == 80, "EXTENSION_REGISTRY_CHANGED")
    return value


def all_units():
    result = base.units() + units()
    _require(len(result) == 180 and len({item["name"] for item in result}) == 180,
             "COMBINED_REGISTRY_CHANGED")
    return result


def configurations():
    return read(SPEC)["configurations"]


def verify_base_lock():
    _require(sha(base.REPORT / "EXPERIMENT_LOCK.json") == BASE_LOCK_SHA256,
             "FROZEN_BASE_LOCK_IDENTITY_CHANGED")
    return base.verify_lock()


def verify_lock():
    verify_base_lock()
    lock = read(REPORT / "EXPERIMENT_LOCK.json")
    _require(lock["units"] == units() and lock["new_fits"] == 80 and lock["reused_units"] == 0
             and lock["combined_main_units"] == 180 and lock["combined_new_fits"] == 164
             and lock["combined_reused_units"] == 16 and lock["base_lock_sha256"] == BASE_LOCK_SHA256,
             "EXTENSION_EXECUTION_LOCK_IDENTITY_CHANGED")
    for relative, digest in lock["code_sha256"].items():
        _require(sha(ROOT / relative) == digest, "EXTENSION_LOCK_CODE_CHANGED_" + relative)
    for relative, digest in lock["artifact_sha256"].items():
        _require(sha(ROOT / relative) == digest, "EXTENSION_LOCK_ARTIFACT_CHANGED_" + relative)
    return lock


def verify_base_source_seal():
    """Verify old source selections without opening a held-out archive."""
    _require(sha(base.REPORT / "EXPERIMENT_LOCK.json") == BASE_LOCK_SHA256,
             "FROZEN_BASE_LOCK_IDENTITY_CHANGED")
    seal = base.verify_source_seal()
    authentication_path = base.PUBLIC / "REUSE_AUTHENTICATION.json"
    _require(seal["reuse_authentication_sha256"] == sha(authentication_path),
             "BASE_SOURCE_REUSE_AUTHENTICATION_CHANGED")
    authentication = read(authentication_path)
    reused = [unit for unit in base.units() if unit["action"] == "reuse"]
    _require(len(reused) == 16 and len(seal["fit_receipt_sha256"]) == 84
             and set(authentication["units"]) == {unit["name"] for unit in reused},
             "BASE_SOURCE_SELECTION_COUNTS_CHANGED")
    for unit in reused:
        binding = base.base_binding(unit)
        for path_key, hash_key in (("selected_path", "selected_checkpoint_sha256"),
                                   ("source_archive", "source_archive_sha256"),
                                   ("fit_receipt_path", "fit_receipt_sha256")):
            _require(sha(binding[path_key]) == binding[hash_key], "BASE_REUSED_SOURCE_CHANGED_" + path_key)
    return seal


def verify_source_seal():
    verify_lock()
    verify_base_source_seal()
    seal = read(PUBLIC / "SOURCE_SELECTIONS_SEALED.json")
    _require(seal["status"] == SOURCE_SEAL_STATUS
             and seal["lock_sha256"] == sha(REPORT / "EXPERIMENT_LOCK.json")
             and seal["base_lock_sha256"] == BASE_LOCK_SHA256
             and seal["base_source_selection_seal_sha256"] == sha(base.PUBLIC / "SOURCE_SELECTIONS_SEALED.json"),
             "COMBINED_SOURCE_SELECTION_SEAL_IDENTITY_CHANGED")
    audit_path = PUBLIC / "OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json"
    _require(audit_path.is_file(), "BASE_SOURCE_POLICY_AUDIT_REQUIRED")
    audit = read(audit_path)
    _require(audit["complete"] and sha(audit_path) == seal["base_update0_source_policy_audit_sha256"],
             "BASE_SOURCE_POLICY_AUDIT_REQUIRED")
    registered = {unit["name"]: unit for unit in units()}
    _require(set(seal["fit_receipt_sha256"]) == set(registered), "EIGHTY_EXTENSION_FIT_RECEIPTS_REQUIRED")
    for name, digest in seal["fit_receipt_sha256"].items():
        path = PUBLIC / "fits" / (name + ".json")
        _require(sha(path) == digest, "EXTENSION_SEALED_FIT_RECEIPT_CHANGED_" + name)
        receipt = read(path)
        _require(receipt["status"] == "COMPLETE" and int(receipt["selected_update"]) > 0
                 and receipt["lock_sha256"] == seal["lock_sha256"]
                 and receipt["unit"] == registered[name] and receipt["new_fit"] is True
                 and receipt["target_scored"] is False,
                 "EXTENSION_SOURCE_SELECTION_RECEIPT_INVALID_" + name)
    return seal


def load_data(fold, role, *, include_reference=False, include_capacity_state=False, include_aux_life=False):
    if role == "test":
        verify_source_seal()
    return base.load_data(fold, role, include_reference=include_reference,
                          include_capacity_state=include_capacity_state, include_aux_life=include_aux_life)
