"""Three separate HCR P2 preparation barriers: plan, read-source, freeze.

Only read-source decodes original source numerical rows. Freeze hashes the
private cache bytes and constructs fresh CPU models for initialization hashes;
it does not deserialize weights, run a model, or create an optimizer. No stage
starts training. Cache/role/finalization identities stay under private outputs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "compat", ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np

from scripts.hcr_v1 import data, source_batches

PRIVATE_REL = "outputs/hcr_v1/P2_PREPARATION"
PUBLIC_REL = "results/hcr_v1/P2"
READ_LOCK_REL = "configs/hcr_v1/p2_source_read_lock.json"
FORMAL_LOCK_REL = "configs/hcr_v1/protocol_lock.json"
CORPUS_SHA256 = "431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d"
BASE_SHA = "0d7ced3792f555cec10cda69c512bce9ad008246"
FOLDS = ("HUST", "Stanford_2")
ARMS = ("A00", "A10", "A01", "A11", "A_native_anchor")
SEEDS = (42, 2024)
PREREQUISITES = {
    "profile": "outputs/hcr_v1/P0/READ_PROFILE.json",
    "p0_lock": "configs/hcr_v1/p0_read_lock.json",
    "p0_result": "results/hcr_v1/P0/MASK_QUALIFICATION.json",
    "p0_done": "outputs/hcr_v1/P0/DONE.json",
    "p0_receipt": "outputs/hcr_v1/P0/READ_EXECUTION_RECEIPT.json",
    "p1_lock": "configs/hcr_v1/p1_execution_lock.json",
    "p1_result": "results/hcr_v1/P1/QUALIFICATION.json",
    "p1_done": "outputs/hcr_v1/P1/DONE.json",
    "p1_receipt": "outputs/hcr_v1/P1/EXECUTION_RECEIPT.json",
    "p1_ledger": "outputs/hcr_v1/P1/STEP_LEDGER.json",
    "user_specification": "research/hcr_v1/USER_SPECIFICATION_V1.txt",
}


def _path(relative):
    data.need(isinstance(relative, str) and relative and "\\" not in relative and
              not Path(relative).is_absolute(), "REPO_RELATIVE_PATH_REQUIRED")
    result = ROOT / relative
    data.need(result.resolve().is_relative_to(ROOT.resolve()), "PATH_OUTSIDE_WORKTREE")
    return result


def canonical_sha256(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _write_new(relative, value):
    target = _path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _source_snapshot(extra_sources=()):
    """All HCR code/tests plus the local vendor dependency source and contract."""
    paths = {"configs/baselines.json", "research/hcr_v1/USER_SPECIFICATION_V1.txt",
             "baselines/BatteryMFormer/models/CPTransformer.py",
             "baselines/BatteryMFormer/utils/__init__.py",
             "baselines/BatteryMFormer/utils/masking.py"}
    for relative, pattern in (("scripts/hcr_v1", "*.py"), ("src/models/hcr_v1", "*.py"),
                              ("tests", "test_hcr_v1*.py"),
                              ("research/hcr_v1", "*.md"),
                              ("baselines/BatteryMFormer/layers", "*.py"), ("compat", "*.py")):
        paths.update(path.relative_to(ROOT).as_posix() for path in (ROOT / relative).rglob(pattern))
    for relative in extra_sources:
        path = _path(relative)
        data.need(path.is_file() and path.suffix in (".py", ".json", ".md", ".txt") and
                  relative not in (READ_LOCK_REL, FORMAL_LOCK_REL) and
                  relative.split("/", 1)[0] in ("scripts", "src", "tests", "research", "configs"),
                  "EXTRA_SOURCE_MUST_BE_EXISTING_REPO_CODE_OR_SPEC_NOT_GENERATED_LOCK")
        paths.add(relative)
    data.need("scripts/hcr_v1/prepare_formal.py" in paths and
              "tests/test_hcr_v1_prepare_formal.py" in paths, "PREPARATION_IMPLEMENTATION_AND_TEST_REQUIRED")
    return {relative: data.sha(_path(relative)) for relative in sorted(paths)}


def _check_p1_values(result, lock, ledger):
    data.need(result.get("status") == "PASS_HCR_P1_FUNCTIONAL_SOURCE_AND_HARDWARE" and
              result.get("new_formal_fits") == 0 and result.get("outer_numeric_rows_decoded") == 0 and
              result.get("val_numeric_rows_decoded") == 0 and
              result.get("P1_weights_reusable_for_formal") is False,
              "P1_FUNCTIONAL_SOURCE_AND_HARDWARE_PASS_REQUIRED")
    data.need(result.get("microbatch") == 256 and result.get("query_chunk_size") == 1000 and
              result.get("effective_batch") == 512 and result.get("amp_fp16") is True and
              result.get("use_checkpoint") is True, "P1_SHARED_RUNTIME_256_1000_512_REQUIRED")
    data.need(ledger.get("maximum") == 200 and ledger.get("attempts") == result.get("optimizer_step_attempts") and
              ledger.get("completed") == result.get("optimizer_steps") and
              0 < ledger["attempts"] <= 200 and ledger.get("failed") == 0 and
              ledger.get("skipped") == 0 and ledger["completed"] == ledger["attempts"],
              "P1_ACTUAL_BUDGET_LEDGER_OR_COMPLETION_CHANGED")
    data.need(lock.get("status") == "FROZEN_HCR_P1_MAX_200_UPDATES" and
              lock.get("max_optimizer_step_attempts") == 200 and
              result.get("checkpoint_successor_equal") is True,
              "P1_LOCK_AND_RESTORE_QUALIFICATION_REQUIRED")
    probes = result.get("resource_probes", [])
    data.need([item.get("microbatch") for item in probes] == [32, 64, 128, 256] and
              all(item.get("status") == "PASS" and item.get("acceptable") is True and
                  item.get("optimizer_updates") == 0 and item.get("peak_reserved_bytes", 2**63) <= 4.5 * 2**30
                  for item in probes), "FOUR_PREDECLARED_RESOURCE_PROBES_REQUIRED")
    arms = result.get("arms", {})
    data.need(set(arms) == set(ARMS) and all(item.get("peak_reserved_bytes", 2**63) <= 4.5 * 2**30
              for item in arms.values()), "ALL_FIVE_ARMS_WITHIN_P1_RESOURCE_LIMIT_REQUIRED")


def _prerequisites(*, verify_input_bytes):
    values = {key: data.json_read(_path(relative)) for key, relative in PREREQUISITES.items()
              if key != "user_specification"}
    hashes = {relative: data.sha(_path(relative)) for relative in PREREQUISITES.values()}
    p0, p0lock, p0done = values["p0_result"], values["p0_lock"], values["p0_done"]
    data.need(p0.get("status") == p0done.get("status") == "PASS_SOURCE_STORED_MASK_CONTRACT" and
              p0.get("corpus_sha256") == p0lock.get("corpus_sha256") == CORPUS_SHA256 and
              p0lock.get("base_sha") == BASE_SHA and
              p0done.get("result_sha256") == hashes[PREREQUISITES["p0_result"]] and
              p0done.get("read_lock_sha256") == p0.get("read_lock_sha256") == hashes[PREREQUISITES["p0_lock"]] and
              p0lock.get("private_profile_sha256") == hashes[PREREQUISITES["profile"]] and
              p0.get("outer_numeric_rows_decoded") == 0, "P0_PASS_AND_PROVENANCE_REQUIRED")
    p1, p1lock, p1done = values["p1_result"], values["p1_lock"], values["p1_done"]
    _check_p1_values(p1, p1lock, values["p1_ledger"])
    data.need(p1done.get("status") == p1["status"] and
              p1done.get("result_sha256") == hashes[PREREQUISITES["p1_result"]] and
              p1done.get("ledger_sha256") == hashes[PREREQUISITES["p1_ledger"]] and
              p1.get("lock_sha256") == hashes[PREREQUISITES["p1_lock"]] and
              p1lock.get("p0_mask_result_sha256") == hashes[PREREQUISITES["p0_result"]] and
              p1lock.get("p0_profile_sha256") == hashes[PREREQUISITES["profile"]] and
              p1lock.get("corpus_sha256") == CORPUS_SHA256,
              "P1_COMPLETION_CHAIN_CHANGED")
    for prefix in ("p0", "p1"):
        receipt = values[prefix + "_receipt"]
        data.need(receipt.get("actual_child_exit_code") == 0 and receipt.get("automatic_retries") == 0 and
                  receipt.get("done_sha256") == hashes[PREREQUISITES[prefix + "_done"]],
                  "ACTUAL_ZERO_EXIT_NO_RETRY_RECEIPT_REQUIRED")
    for frozen in (p0lock, p1lock):
        data.need(all(data.sha(_path(path)) == digest for path, digest in frozen["source_sha256"].items()),
                  "FROZEN_P0_P1_IMPLEMENTATION_CHANGED")
    profile = values["profile"]
    data.need(set(profile.get("splits", {})) == set(FOLDS) and
              p0["split_sha256"] == p0lock["split_sha256"] == p1lock["split_sha256"],
              "ORIGINAL_TWO_SOURCE_SPLITS_REQUIRED")
    if verify_input_bytes:
        data.need(data.sha(profile["corpus"]) == CORPUS_SHA256 and
                  all(data.sha(profile["splits"][fold]) == p0["split_sha256"][fold] for fold in FOLDS),
                  "ORIGINAL_L_CORPUS_OR_SPLIT_BYTES_CHANGED")
    return values, hashes


def plan(*, extra_sources=()):
    """Freeze the reader and all finished execution code before source values."""
    values, hashes = _prerequisites(verify_input_bytes=True)
    lock = {"status": "FROZEN_HCR_P2_SOURCE_READ_ONLY", "base_sha": BASE_SHA,
        "corpus_sha256": CORPUS_SHA256, "split_sha256": values["p0_result"]["split_sha256"],
        "prerequisite_sha256": hashes, "source_sha256": _source_snapshot(extra_sources),
        "extra_sources": list(extra_sources), "allowed_numeric_roles": ["train", "val"],
        "allowed_numeric_fields": sorted(data.SOURCE_FIELDS),
        "allowed_identity_fields": sorted(data.IDENTITY_FIELDS),
        "outer_numeric_rows_allowed": 0, "optimizer_updates_allowed": 0,
        "model_forwards_allowed": 0, "P1_optimizer_steps_already_spent": values["p1_result"]["optimizer_steps"],
        "scope": "L_retrospective_source_qualification_not_raw_pipeline_causality",
        "opaque_input_byte_hashing_before_array_decoding": True}
    _write_new(READ_LOCK_REL, lock)
    return {"status": lock["status"], "read_lock_sha256": data.sha(_path(READ_LOCK_REL)),
            "new_numeric_row_decodes": 0, "optimizer_updates": 0}


def _verify_read_lock(*, verify_input_bytes):
    lock = data.json_read(_path(READ_LOCK_REL))
    data.need(lock.get("status") == "FROZEN_HCR_P2_SOURCE_READ_ONLY" and lock.get("base_sha") == BASE_SHA and
              lock.get("corpus_sha256") == CORPUS_SHA256 and lock.get("outer_numeric_rows_allowed") == 0,
              "FROZEN_SOURCE_READ_LOCK_REQUIRED")
    values, hashes = _prerequisites(verify_input_bytes=verify_input_bytes)
    data.need(hashes == lock["prerequisite_sha256"] and
              _source_snapshot(lock.get("extra_sources", ())) == lock["source_sha256"],
              "PREREQUISITES_OR_FULL_FROZEN_SOURCE_SET_CHANGED")
    return lock, values


def _fold_metadata(roles_by_fold):
    return {fold: {"source_domains": sorted({roles.domains[row] for row in roles.source}),
                   "validation_cells": [{"battery_id": roles.names[row], "domain": roles.domains[row]}
                                        for row in roles.val]}
            for fold, roles in roles_by_fold.items()}


def _save_cache(fold, arrays, roles):
    from scripts.hcr_v1 import train
    train._validate_source(arrays, roles)
    directory_rel = f"{PRIVATE_REL}/{fold}"
    directory = _path(directory_rel)
    directory.mkdir(parents=True, exist_ok=False)
    arrays_rel, roles_rel = directory_rel + "/source_arrays.npz", directory_rel + "/source_roles.json"
    np.savez_compressed(_path(arrays_rel), rows=np.asarray(arrays.rows, dtype=np.int64),
        X=arrays.X, S=arrays.S, Y=arrays.Y, valid=arrays.valid, ends=arrays.ends,
        names=np.asarray(arrays.names), domains=np.asarray(arrays.domains))
    _write_new(roles_rel, asdict(roles))
    return {"arrays": arrays_rel, "roles": roles_rel, "arrays_sha256": data.sha(_path(arrays_rel)),
            "roles_sha256": data.sha(_path(roles_rel)), "fingerprint": train.source_arrays_fingerprint(arrays),
            "train_batteries": len(roles.train), "validation_batteries": len(roles.val),
            "source_batteries": len(roles.source), "source_domain_count": len({roles.domains[i] for i in roles.source}),
            "valid_label_points": int(arrays.valid.sum()), "early_label_points_verified": 100 * len(roles.source)}


def _verify_cache_entry(fold, entry):
    data.need(fold in FOLDS and entry["arrays"] == f"{PRIVATE_REL}/{fold}/source_arrays.npz" and
              entry["roles"] == f"{PRIVATE_REL}/{fold}/source_roles.json" and
              data.sha(_path(entry["arrays"])) == entry["arrays_sha256"] and
              data.sha(_path(entry["roles"])) == entry["roles_sha256"], "FROZEN_PRIVATE_SOURCE_CACHE_CHANGED")


def _roles_from_json(value):
    return data.SourceRoles(value["fold"], tuple(value["train"]), tuple(value["val"]),
        tuple(value["source"]), tuple(value["names"]), tuple(value["domains"]), value["split_sha256"])


def read_source():
    """One claimed read of original full source rows; no test numerical rows."""
    lock, values = _verify_read_lock(verify_input_bytes=True)
    _write_new(PRIVATE_REL + "/READ_CLAIM.json", {"status": "CLAIMED_NO_AUTOMATIC_REREAD",
        "read_lock_sha256": data.sha(_path(READ_LOCK_REL))})
    try:
        entries, roles_by_fold, public_rows = {}, {}, []
        expected_counts = {item["fold"]: item for item in values["p0_result"]["folds"]}
        for fold in FOLDS:
            profile = values["profile"]
            roles = data.source_roles(profile["corpus"], profile["splits"][fold])
            data.need(roles.fold == fold and roles.split_sha256 == lock["split_sha256"][fold],
                      "SOURCE_ROLE_SPLIT_CHANGED")
            expected = expected_counts[fold]
            data.need(len(roles.train) == expected["train_batteries"] and
                      len(roles.val) == expected["val_batteries"] and
                      len(roles.source) == expected["source_batteries"], "QUALIFIED_SOURCE_COUNTS_CHANGED")
            arrays = source_batches.load_source(profile["corpus"], roles)
            entries[fold] = _save_cache(fold, arrays, roles)
            roles_by_fold[fold] = roles
            public_rows.append({"fold": fold, **{key: entries[fold][key] for key in (
                "train_batteries", "validation_batteries", "source_batteries", "source_domain_count",
                "valid_label_points", "early_label_points_verified")},
                "source_arrays_sha256": entries[fold]["fingerprint"],
                "numerical_rows_decoded_by_field": {field: len(roles.source) for field in sorted(data.SOURCE_FIELDS)},
                "outer_numerical_rows_decoded": 0,
                "early_encoded_S_equals_Y_prefix": True})
            del arrays
            gc.collect()
        metadata = _fold_metadata(roles_by_fold)
        metadata_rel = PRIVATE_REL + "/finalization_folds.json"
        _write_new(metadata_rel, metadata)
        public = {"status": "PASS_HCR_P2_ALL_SOURCE_ARRAYS_QUALIFIED", "folds": public_rows,
            "corpus_sha256": CORPUS_SHA256, "split_sha256": lock["split_sha256"],
            "read_lock_sha256": data.sha(_path(READ_LOCK_REL)), "optimizer_updates": 0,
            "model_forwards": 0, "new_formal_fits": 0, "outer_numerical_rows_decoded": 0,
            "original_corpus_numeric_row_decodes": sum(len(data.SOURCE_FIELDS) * item["source_batteries"]
                                                       for item in public_rows),
            "scope": "task_source_train_and_validation_only_L_retrospective_not_raw_prefix_causal_proof",
            "same_physical_battery_may_reappear_across_two_source_tasks": True}
        _write_new(PUBLIC_REL + "/SOURCE_QUALIFICATION.json", public)
        completion = {"status": public["status"], "read_lock_sha256": public["read_lock_sha256"],
            "public_result_sha256": data.sha(_path(PUBLIC_REL + "/SOURCE_QUALIFICATION.json")),
            "source_cache_index": entries, "finalization_folds": metadata_rel,
            "finalization_folds_file_sha256": data.sha(_path(metadata_rel)),
            "finalization_fold_metadata_sha256": canonical_sha256(metadata),
            "optimizer_updates": 0, "new_formal_fits": 0}
        _write_new(PRIVATE_REL + "/SOURCE_COMPLETION.json", completion)
        return completion
    except BaseException as error:
        _write_new(PRIVATE_REL + "/FAILED.json", {"status": "SOURCE_PREPARATION_FAILED_NO_AUTOMATIC_REREAD",
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "read_lock_sha256": data.sha(_path(READ_LOCK_REL)), "optimizer_updates": 0, "new_formal_fits": 0})
        raise


def _units():
    return [{"unit_id": f"{fold}__{arm}__seed{seed}", "fold": fold, "arm": arm, "seed": seed,
             "output": f"outputs/hcr_v1/P2/{fold}__{arm}__seed{seed}"}
            for fold in FOLDS for seed in SEEDS for arm in ARMS]


def _initialization_metadata():
    from scripts.hcr_v1 import train
    initial, common, parameters = {}, {}, {}
    for seed in SEEDS:
        initial[str(seed)], common[str(seed)] = {}, {}
        for arm in ARMS:
            train._seed_all(seed)
            model = train.HCRModel(train.HCRConfig(),
                "dynamic" if arm in ("A10", "A11") else "static", bridge=arm == "A_native_anchor")
            initial[str(seed)][arm] = train.state_fingerprint(model)
            common[str(seed)][arm] = train.state_fingerprint(model, common_history=True)
            count = sum(parameter.numel() for parameter in model.parameters())
            data.need(arm not in parameters or parameters[arm] == count, "PARAMETER_COUNT_CHANGED_WITH_SEED")
            parameters[arm] = count
            del model
            gc.collect()
        data.need(len({initial[str(seed)][arm] for arm in ARMS if arm != "A_native_anchor"}) == 1 and
                  len(set(common[str(seed)].values())) == 1, "MATCHED_CORE_OR_COMMON_HISTORY_INITIALIZATION_FAILED")
    return {"initial_state_sha256": initial, "common_history_sha256": common, "parameters": parameters,
            "common_history_initial_state_sha256": {
                str(seed): common[str(seed)][ARMS[0]] for seed in SEEDS},
            "parameter_counts": dict(parameters),
            "initialization_hash_recipe": "scripts.hcr_v1.train.state_fingerprint; not the distinct P1 qualify_training.state_hash recipe",
            "CPU_model_constructions": len(SEEDS) * len(ARMS), "model_forwards": 0, "optimizer_updates": 0}


def _environment():
    versions = {}
    for name in ("numpy", "torch", "accelerate", "einops", "reformer-pytorch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.system(), "packages": versions}


def freeze():
    """Freeze 20 source fits; this function never starts or resumes one."""
    from scripts.hcr_v1 import train
    read_lock, values = _verify_read_lock(verify_input_bytes=False)
    completion_rel = PRIVATE_REL + "/SOURCE_COMPLETION.json"
    completion = data.json_read(_path(completion_rel))
    data.need(completion.get("status") == "PASS_HCR_P2_ALL_SOURCE_ARRAYS_QUALIFIED" and
              completion.get("read_lock_sha256") == data.sha(_path(READ_LOCK_REL)) and
              completion.get("public_result_sha256") == data.sha(_path(PUBLIC_REL + "/SOURCE_QUALIFICATION.json")),
              "COMPLETE_SOURCE_QUALIFICATION_REQUIRED")
    entries = completion["source_cache_index"]
    data.need(set(entries) == set(FOLDS), "EXACT_TWO_PRIVATE_SOURCE_CACHES_REQUIRED")
    for fold, entry in entries.items():
        _verify_cache_entry(fold, entry)
    metadata = data.json_read(_path(completion["finalization_folds"]))
    data.need(data.sha(_path(completion["finalization_folds"])) == completion["finalization_folds_file_sha256"] and
              canonical_sha256(metadata) == completion["finalization_fold_metadata_sha256"],
              "FINALIZATION_FOLD_METADATA_CHANGED")
    initialization = _initialization_metadata()
    data.need(initialization["parameters"] == {arm: values["p1_result"]["arms"][arm]["parameters"] for arm in ARMS},
              "FORMAL_PARAMETER_COUNTS_DIFFER_FROM_QUALIFIED_P1")
    options = train.TrainingOptions(microbatch=256)
    lock = {"status": "FROZEN_HCR_P2_SOURCE_ONLY", "base_sha": BASE_SHA, "p1_status": "PASS",
        "source_only": True, "outer_allowed": False, "max_formal_fits": 20,
        "corpus_sha256": CORPUS_SHA256, "split_sha256": read_lock["split_sha256"],
        "runtime": asdict(options), "optimizer": train.OPTIMIZER_CONFIG,
        "model_config": asdict(train.HCRConfig()), "units": _units(),
        "source_sha256": read_lock["source_sha256"], "prerequisite_sha256": read_lock["prerequisite_sha256"],
        "read_lock_sha256": data.sha(_path(READ_LOCK_REL)),
        "source_preparation_sha256": data.sha(_path(completion_rel)),
        "source_qualification_sha256": completion["public_result_sha256"],
        "source_arrays_sha256": {fold: entry["fingerprint"] for fold, entry in entries.items()},
        "source_cache_index": entries, "finalization_folds": completion["finalization_folds"],
        "finalization_folds_file_sha256": completion["finalization_folds_file_sha256"],
        "finalization_fold_metadata_sha256": completion["finalization_fold_metadata_sha256"],
        **initialization, "environment": _environment(),
        "P1_optimizer_steps_spent": values["p1_result"]["optimizer_steps"],
        "P1_debug_weights_reused": False, "formal_training_started": False,
        "source_cache_numeric_decodes_during_freeze": 0,
        "original_corpus_numeric_decodes_during_freeze": 0,
        "scientific_scope": "L_retrospective; upstream_causality_not_established; existing_development_exposure_retained",
        "P3_P4_or_extra_seeds_authorized": False,
        "execution_requires_separately_verified_lock_publication": True}
    _write_new(FORMAL_LOCK_REL, lock)
    return {"status": lock["status"], "protocol_lock_sha256": data.sha(_path(FORMAL_LOCK_REL)),
            "units": len(lock["units"]), "source_cache_index": entries, "initialization": initialization}


def load_prepared_fold(fold, *, protocol_lock_path=None):
    """Worker read of hashed source-only cache, never a corpus/test loader."""
    from scripts.hcr_v1 import train
    data.need(fold in FOLDS, "ONLY_REGISTERED_SOURCE_FOLD_ALLOWED")
    lock_path = Path(protocol_lock_path) if protocol_lock_path is not None else _path(FORMAL_LOCK_REL)
    lock = data.json_read(lock_path)
    data.need(lock.get("status") == "FROZEN_HCR_P2_SOURCE_ONLY" and lock.get("source_only") is True and
              lock.get("outer_allowed") is False and lock.get("p1_status") == "PASS",
              "FROZEN_SOURCE_ONLY_EXECUTION_LOCK_REQUIRED")
    data.need(all(data.sha(_path(path)) == value for path, value in lock["source_sha256"].items()),
              "FROZEN_EXECUTION_CODE_CHANGED")
    entry = lock["source_cache_index"][fold]
    _verify_cache_entry(fold, entry)
    roles = _roles_from_json(data.json_read(_path(entry["roles"])))
    with np.load(_path(entry["arrays"]), allow_pickle=False) as cache:
        data.need(set(cache.files) == {"rows", "X", "S", "Y", "valid", "ends", "names", "domains"},
                  "EXACT_PRIVATE_SOURCE_CACHE_SCHEMA_REQUIRED")
        arrays = source_batches.SourceArrays(tuple(int(row) for row in cache["rows"]),
            cache["X"], cache["S"], cache["Y"], cache["valid"], tuple(cache["names"].astype(str)),
            tuple(cache["domains"].astype(str)), cache["ends"])
    data.need(roles.fold == fold and roles.split_sha256 == lock["split_sha256"][fold],
              "CACHED_SOURCE_ROLE_IDENTITY_CHANGED")
    train._validate_source(arrays, roles)
    data.need(train.source_arrays_fingerprint(arrays) == entry["fingerprint"] == lock["source_arrays_sha256"][fold],
              "CACHED_SOURCE_VALUES_OR_FINGERPRINT_CHANGED")
    return arrays, roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "read-source", "freeze"))
    parser.add_argument("--bind", action="append", default=[], help="Additional existing code/spec relative path")
    args = parser.parse_args()
    data.need(args.mode == "plan" or not args.bind, "ADDITIONAL_BINDS_ARE_PLAN_ONLY")
    result = plan(extra_sources=args.bind) if args.mode == "plan" else (
        read_source() if args.mode == "read-source" else freeze())
    # No private cache row identities or host absolute paths go to stdout.
    print(json.dumps({key: value for key, value in result.items()
                      if key in ("status", "read_lock_sha256", "protocol_lock_sha256", "units",
                                 "new_numeric_row_decodes", "optimizer_updates")}, sort_keys=True))


if __name__ == "__main__":
    main()
