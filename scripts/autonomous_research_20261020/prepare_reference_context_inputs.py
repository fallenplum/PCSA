"""Plan and qualify 32 source-domain-held prefix products; never load targets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).parent)]
import run_autonomous_capacity_baselines as old

NAME = "reference_context_qualification_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
HCLD_ROOT = ROOT.parent / "_hcld_observation_dynamics_worktree"
SOURCE_ROOT = HCLD_ROOT / "dataset/hcld_causal_v1"
TASKS = old.TASKS
PREFIX_FIELDS = ("RAW", "point_valid", "coverage", "soh_real", "soh_encoded")
INPUT_FIELDS = ("S", "features400", "soh_encoded", "z100", "ids", "domains")
sha, jwrite = old.sha, old.jwrite


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def source_code_paths():
    names = ("scripts/autonomous_research_20261020/prepare_reference_context_inputs.py",
             "tests/test_reference_context_inputs.py",
             "scripts/autonomous_research_20261020/reference_context_features.py",
             "tests/test_reference_context_features.py",
             "scripts/autonomous_research_20261020/verify_reference_context_inputs.py",
             "tests/test_reference_context_verification.py",
             "scripts/autonomous_research_20261020/c_raw_information_features.py")
    return {**{name: ROOT / name for name in names},
            "HCLD_WORKTREE/scripts/hcld_data.py": HCLD_ROOT / "scripts/hcld_data.py"}


def scientific_reference_paths():
    names = ("PROTOCOL.md", "SOURCE_OOD_FEASIBILITY.md", "METHOD_TRANSFER_REVIEW.md",
             "ENERGY_PROBLEM_REVIEW.md", "GREAT_TRANSFER_REVIEW.md", "LITERATURE_SOURCE_IDENTITY.json")
    return {name: REPORT / name for name in names}


def identity():
    return {"source_sha256": {name: sha(path) for name, path in source_code_paths().items()},
            "scientific_reference_sha256": {name: sha(path) for name, path in scientific_reference_paths().items()},
            "acceptance_sha256": sha(REPORT / "ENGINEERING_ACCEPTANCE.json"),
            "prior_C_RAW_evidence_sha256": {name: sha(ROOT / "results/autonomous_research_20261020/c_raw_information_v1" / name)
                                            for name in ("EXECUTION_LOCK.json", "SOURCE_COMPLETION.json", "GATE_DECISION.json")}}


def check_acceptance():
    acceptance = read(REPORT / "ENGINEERING_ACCEPTANCE.json")
    expected = {name: sha(path) for name, path in source_code_paths().items()}
    if (acceptance.get("status") != "PASS" or acceptance.get("optimizer_updates") != 0 or
            acceptance.get("source_sha256") != expected):
        raise RuntimeError("ACCEPTED_IMPLEMENTATION_CHANGED_OR_NOT_PASS")


def upstream_paths():
    return {"execution_lock": HCLD_ROOT / "configs/HCLD_EXECUTION_LOCK.json",
            "private_original_data_contract": HCLD_ROOT / "report/hcld_v1/DATA_CONTRACT.json",
            "public_data_contract": HCLD_ROOT / "report/hcld_v1/DATA_CONTRACT.PUBLIC.json",
            "prefix_acceptance": HCLD_ROOT / "report/hcld_v1/P0_PREFIX_CHECKS.json",
            "point_provenance": SOURCE_ROOT / "PROVENANCE_MANIFEST.json",
            "source_transform": HCLD_ROOT / "scripts/hcld_data.py",
            "source_preparation": HCLD_ROOT / "scripts/prepare_hcld.py"}


def verified_parent():
    parent, parent_sha = old.verify_lock()
    for name, expected in parent["source_contract_binding_sha256"].items():
        if sha(upstream_paths()[name]) != expected:
            raise RuntimeError("ORIGINAL_C_SOURCE_BINDING_CHANGED")
    path = (ROOT / parent["source_input_manifest"]["path"]).resolve()
    if not path.is_relative_to(ROOT.resolve()) or sha(path) != parent["source_input_manifest"]["sha256"]:
        raise RuntimeError("ORIGINAL_C_MANIFEST_CHANGED")
    return parent, parent_sha


def resolve_trace(entry, kind):
    """A registered path must equal the generator's exact ID-hash location."""
    names = {"prefix": ("prefix_trace_path", "prefix_trace_sha256", "prefix.npz"),
             "receipt": ("receipt_path", "receipt_sha256", "receipt.json"),
             "target": ("source_target_trace_path", "source_target_trace_sha256", "source_target.npz")}
    key, sha_key, filename = names[kind]
    value = entry.get(key)
    if (not isinstance(value, str) or not value or Path(value).is_absolute() or
            PureWindowsPath(value).drive or ".." in PurePosixPath(value.replace("\\", "/")).parts):
        raise RuntimeError("REGISTERED_TRACE_PATH_NOT_CANONICAL_RELATIVE")
    expected = (SOURCE_ROOT / "private_cells" / hashlib.sha256(entry["battery_id"].encode()).hexdigest() / filename).resolve()
    path = (HCLD_ROOT / value.replace("\\", "/")).resolve()
    if (path != expected or not path.is_relative_to((SOURCE_ROOT / "private_cells").resolve()) or
            not path.is_relative_to(SOURCE_ROOT.resolve())):
        raise RuntimeError("TRACE_PATH_ESCAPE_OR_WRONG_ID_DIRECTORY")
    if not path.is_file() or sha(path) != entry.get(sha_key):
        raise RuntimeError("REGISTERED_TRACE_CONTENT_CHANGED")
    return path


def load_role_metadata(parent, task, role, history=False):
    if task not in TASKS or role not in ("train", "val"):
        raise RuntimeError("SOURCE_TRAIN_VAL_ONLY")
    entry = old.task_entry(parent, task)
    path = old.source_path(SOURCE_ROOT, task, role, entry)
    if sha(path) != entry[role]["sha256"]:
        raise RuntimeError("SOURCE_NPZ_CHANGED")
    keys = ("ids", "domains", "soh_encoded", "z100") if history else ("ids", "domains")
    with np.load(path, allow_pickle=False) as pack:
        values = {key: pack[key].copy() for key in keys}
    ids, domains = values["ids"], values["domains"]
    n = int(entry[role]["count"])
    if (ids.shape != (n,) or domains.shape != (n,) or ids.dtype.kind not in "US" or
            domains.dtype.kind not in "US" or len(set(ids.tolist())) != n or
            any(not str(x) for x in (*ids, *domains))):
        raise RuntimeError("SOURCE_ID_DOMAIN_SCHEMA_OR_DUPLICATE")
    if history and (values["soh_encoded"].shape != (n, 100) or values["soh_encoded"].dtype != np.float32 or
                    values["z100"].shape != (n,) or values["z100"].dtype != np.float32 or
                    not np.isfinite(values["soh_encoded"]).all() or
                    not np.array_equal(values["soh_encoded"][:, -1], values["z100"])):
        raise RuntimeError("SOURCE_ENCODED_HISTORY_OR_ANCHOR_CHANGED")
    return values


def build_manifest(parent):
    provenance = read(upstream_paths()["point_provenance"])
    entries = provenance["entries"]
    if provenance.get("status") != "PASS" or len({e["battery_id"] for e in entries}) != len(entries):
        raise RuntimeError("PROVENANCE_NOT_PASS_OR_DUPLICATE_ID")
    index = {e["battery_id"]: e for e in entries}
    cells, roles, folds, task_manifests = {}, {}, [], {}
    for task in TASKS:
        entry = old.task_entry(parent, task)
        manifest_path = (SOURCE_ROOT / entry["manifest"]["path"]).resolve()
        if manifest_path != (SOURCE_ROOT / task / "manifest.json").resolve() or sha(manifest_path) != entry["manifest"]["sha256"]:
            raise RuntimeError("TASK_MANIFEST_PATH_OR_CONTENT_CHANGED")
        task_manifest = read(manifest_path)
        scaler_path = (SOURCE_ROOT / entry["scaler"]["path"]).resolve()
        if scaler_path != (SOURCE_ROOT / task / "scaler.json").resolve() or sha(scaler_path) != entry["scaler"]["sha256"]:
            raise RuntimeError("ORIGINAL_TASK_SCALER_CHANGED")
        task_manifests[task] = {"manifest_sha256": sha(manifest_path), "scaler_sha256": sha(scaler_path)}
        roles[task] = {}
        for role in ("train", "val"):
            values = load_role_metadata(parent, task, role)
            ids, domains = values["ids"].tolist(), values["domains"].tolist()
            if sorted(set(domains)) != sorted(task_manifest[f"source_{'train' if role == 'train' else 'validation'}_domains"]):
                raise RuntimeError("MANIFEST_AND_ARRAY_DOMAIN_ROLES_DISAGREE")
            roles[task][role] = {"ids": ids, "domains": domains, "npz_sha256": entry[role]["sha256"]}
            for uid, domain in zip(ids, domains):
                if uid not in index or [r for r in index[uid]["source_target_roles"] if r.get("task") == task] != [{"task": task, "role": role}]:
                    raise RuntimeError("BATTERY_NOT_REGISTERED_IN_EXACT_SOURCE_ROLE")
                if uid in cells:
                    if cells[uid]["domain"] != domain:
                        raise RuntimeError("CROSS_TASK_ID_DOMAIN_OR_TRACE_CONFLICT")
                    continue
                traces = {kind: {"path": resolve_trace(index[uid], kind).relative_to(SOURCE_ROOT).as_posix(),
                                 "sha256": index[uid][{"prefix": "prefix_trace_sha256", "receipt": "receipt_sha256",
                                                       "target": "source_target_trace_sha256"}[kind]]}
                          for kind in ("prefix", "receipt", "target")}
                cell = {"battery_id": uid, "domain": domain, "traces": traces}
                if uid in cells and cells[uid] != cell:
                    raise RuntimeError("CROSS_TASK_ID_DOMAIN_OR_TRACE_CONFLICT")
                cells[uid] = cell
        train, val = roles[task]["train"], roles[task]["val"]
        if set(train["ids"]) & set(val["ids"]) or not set(val["domains"]).issubset(train["domains"]):
            raise RuntimeError("ORIGINAL_ROLES_OVERLAP_OR_VAL_DOMAIN_UNKNOWN")
        domains = sorted(set(train["domains"]))
        if len(domains) != 8:
            raise RuntimeError("EXACTLY_EIGHT_ORIGINAL_TRAIN_DOMAINS_REQUIRED")
        for domain in domains:
            selected = {"fit": [uid for uid, d in zip(train["ids"], train["domains"]) if d != domain],
                        "selection": [uid for uid, d in zip(val["ids"], val["domains"]) if d != domain],
                        "held": [uid for uid, d in zip(train["ids"], train["domains"]) if d == domain]}
            if any(not ids for ids in selected.values()):
                raise RuntimeError("EMPTY_FIXED_FOLD_ROLE")
            folds.append({"fold_id": f"F{len(folds)+1:03d}", "task": task,
                          "held_domain": domain, "roles": selected})
    if len(folds) != 32:
        raise RuntimeError("EXACTLY_32_PREFIX_FOLDS_REQUIRED")
    return {"source_root_alias": "HCLD_C_V1", "source_cells": cells, "source_roles": roles,
            "folds": folds, "task_manifests": task_manifests,
            "provenance_sha256": sha(upstream_paths()["point_provenance"])}


def fold_summary(fold):
    return {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
            "role_counts": {role: len(ids) for role, ids in fold["roles"].items()},
            "membership_sha256": digest(fold["roles"])}


def plan():
    if (PRIVATE / "READ_MANIFEST.json").exists() or (PUBLIC / "READ_LOCK.json").exists() or (PRIVATE / "CLAIM.json").exists():
        raise RuntimeError("EXISTING_REFERENCE_INPUT_PLAN_DO_NOT_OVERWRITE")
    check_acceptance()
    frozen_identity = identity()
    parent, parent_sha = verified_parent()
    manifest = build_manifest(parent)
    if identity() != frozen_identity:
        raise RuntimeError("IMPLEMENTATION_CHANGED_DURING_PLAN")
    manifest["parent_lock_sha256"] = parent_sha
    jwrite(PRIVATE / "READ_MANIFEST.json", manifest)
    lock = {"status": "FROZEN_REFERENCE_CONTEXT_PREFIX_READ_PLAN", "date": "2026-10-23",
            "source_root_alias": "HCLD_C_V1", "identity": frozen_identity, "parent_lock_sha256": parent_sha,
            "source_contract_binding_sha256": parent["source_contract_binding_sha256"],
            "private_read_manifest_sha256": sha(PRIVATE / "READ_MANIFEST.json"),
            "source_unique_cells": len(manifest["source_cells"]), "fold_count": 32,
            "folds": [fold_summary(f) for f in manifest["folds"]],
            "task_manifests": manifest["task_manifests"],
            "plan_decoded_source_arrays": ["ids", "domains"], "plan_prefix_arrays_decoded": 0,
            "future_target_arrays_decoded": 0, "formal_model_fits": 0, "optimizer_updates": 0,
            "inner_outer_array_reads": 0, "historical_development_exposure_retained": True}
    jwrite(PUBLIC / "READ_LOCK.json", lock)
    return lock


def verify_read_lock(expected_lock_sha):
    path = PUBLIC / "READ_LOCK.json"
    if sha(path) != expected_lock_sha:
        raise RuntimeError("EXPECTED_READ_LOCK_SHA_CHANGED")
    lock = read(path)
    if lock.get("status") != "FROZEN_REFERENCE_CONTEXT_PREFIX_READ_PLAN" or lock.get("identity") != identity():
        raise RuntimeError("READ_PLAN_IDENTITY_CHANGED")
    check_acceptance()
    if read(PRIVATE / "READ_LOCK_PUBLICATION.json").get("sha256") != expected_lock_sha:
        raise RuntimeError("READ_LOCK_PUBLICATION_NOT_ATTESTED")
    parent, parent_sha = verified_parent()
    if parent_sha != lock["parent_lock_sha256"] or parent["source_contract_binding_sha256"] != lock["source_contract_binding_sha256"]:
        raise RuntimeError("PARENT_SOURCE_IDENTITY_CHANGED")
    manifest_path = PRIVATE / "READ_MANIFEST.json"
    if sha(manifest_path) != lock["private_read_manifest_sha256"]:
        raise RuntimeError("PRIVATE_READ_MANIFEST_CHANGED")
    manifest = read(manifest_path)
    if build_manifest(parent) != {k: v for k, v in manifest.items() if k != "parent_lock_sha256"}:
        raise RuntimeError("SOURCE_METADATA_OR_TRACE_CONTENT_CHANGED_AFTER_PLAN")
    if lock["folds"] != [fold_summary(f) for f in manifest["folds"]]:
        raise RuntimeError("FROZEN_FOLD_LIST_CHANGED")
    return lock, manifest, parent


def load_prefix(cell, counts=None):
    path = (SOURCE_ROOT / cell["traces"]["prefix"]["path"]).resolve()
    expected = (SOURCE_ROOT / "private_cells" / hashlib.sha256(cell["battery_id"].encode()).hexdigest() / "prefix.npz").resolve()
    if (path != expected or not path.is_relative_to((SOURCE_ROOT / "private_cells").resolve()) or
            not path.is_relative_to(SOURCE_ROOT.resolve()) or sha(path) != cell["traces"]["prefix"]["sha256"]):
        raise RuntimeError("PREFIX_CACHE_PATH_OR_HASH_CHANGED")
    if counts is not None:
        counts["prefix_file_open_attempts"] += 1
    with np.load(path, allow_pickle=False) as pack:
        row = {}
        for key in PREFIX_FIELDS:
            row[key] = pack[key].copy()
            if counts is not None:
                counts["prefix_array_decodes"][key] += 1
                if key == "RAW":
                    counts["RAW_arrays_decoded"] += 1
    shapes = {"RAW": (100, 2, 3, 150), "point_valid": (100, 2, 150),
              "coverage": (100, 2, 15), "soh_real": (100,), "soh_encoded": (100,)}
    for key, shape in shapes.items():
        if row[key].shape != shape or row[key].dtype != (np.bool_ if key == "point_valid" else np.float32):
            raise RuntimeError("NATIVE_PREFIX_SCHEMA_CHANGED")
    encoded = ((row["soh_real"] - np.float32(.8)) / np.float32(.2)).astype(np.float32)
    if not np.isfinite(encoded).all() or not np.array_equal(encoded, row["soh_encoded"]):
        raise RuntimeError("NATIVE_PREFIX_CAPACITY_ENCODING_CHANGED")
    return row


def prepare(expected_lock_sha):
    lock, manifest, parent = verify_read_lock(expected_lock_sha)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"read_lock_sha256": expected_lock_sha, "attempt": 1}, stream)
        stream.write("\n")
    counts = {"unique_prefix_files_decoded": 0, "prefix_file_open_attempts": 0, "RAW_arrays_decoded": 0,
              "prefix_array_decodes": {key: 0 for key in PREFIX_FIELDS},
              "fold_statistic_fit_attempts": 0, "fold_statistic_fits_completed": 0,
              "future_target_arrays_decoded": 0, "model_forward_calls": 0,
              "formal_model_fits": 0, "optimizer_updates": 0, "inner_outer_array_reads": 0}
    stage = "LOAD_REGISTERED_PREFIXES"
    completed_folds = []
    def save_ledger(status, **current):
        jwrite(PRIVATE / "PREPARATION_LEDGER.json", {"status": status, "stage": stage,
                "read_lock_sha256": expected_lock_sha, "consumption": counts,
                "completed_folds": completed_folds,
                "statistic_fit_definition": "one fold helper call fits source and derived prefix normalization; no predictor",
                **current})
    try:
        save_ledger("RUNNING")
        import reference_context_features as features
        rows = {}
        for uid, cell in manifest["source_cells"].items():
            rows[uid] = load_prefix(cell, counts)
            counts["unique_prefix_files_decoded"] += 1
            save_ledger("RUNNING", last_prefix_uid=uid)
        stage = "VERIFY_ORIGINAL_ENCODED_HISTORY"
        for task in TASKS:
            for role in ("train", "val"):
                original = load_role_metadata(parent, task, role, history=True)
                role_manifest = manifest["source_roles"][task][role]
                if original["ids"].tolist() != role_manifest["ids"] or original["domains"].tolist() != role_manifest["domains"]:
                    raise RuntimeError("SOURCE_HISTORY_ID_ORDER_CHANGED")
                for i, uid in enumerate(role_manifest["ids"]):
                    if not np.array_equal(rows[uid]["soh_encoded"], original["soh_encoded"][i]):
                        raise RuntimeError("NATIVE_AND_ORIGINAL_PREFIX_HISTORY_DISAGREE")
        stage = "BUILD_FOLD_LOCAL_INPUTS"
        private_folds, public_folds = [], []
        for fold in manifest["folds"]:
            directory = PRIVATE / "data" / fold["fold_id"]
            if directory.exists():
                raise RuntimeError("DO_NOT_OVERWRITE_PARTIAL_FOLD_INPUTS")
            by_role = {role: [{"battery_id": uid, "fold_role": role, **rows[uid]} for uid in ids]
                       for role, ids in fold["roles"].items()}
            if (any(manifest["source_cells"][uid]["domain"] == fold["held_domain"] for role in ("fit", "selection") for uid in fold["roles"][role]) or
                    any(manifest["source_cells"][uid]["domain"] != fold["held_domain"] for uid in fold["roles"]["held"])):
                raise RuntimeError("HELD_DOMAIN_ENTERED_FIT_OR_SELECTION")
            counts["fold_statistic_fit_attempts"] += 1
            save_ledger("RUNNING", current_fold=fold["fold_id"])
            scaler = features.fit_training_prefixes(by_role["fit"])
            counts["fold_statistic_fits_completed"] += 1
            fit_ids_sha = hashlib.sha256("\n".join(sorted(fold["roles"]["fit"])).encode()).hexdigest()
            if scaler["source_scaler"].get("train_ids_sha256") != fit_ids_sha:
                raise RuntimeError("SOURCE_STATISTIC_FIT_MEMBERSHIP_DISAGREES")
            directory.mkdir(parents=True)
            jwrite(directory / "source_scaler.json", scaler["source_scaler"])
            old.save_npz(directory / "derived_scaler.npz", **{k: scaler[k] for k in ("derived_mean", "derived_std", "keep")})
            artifacts = {name: sha(directory / name) for name in ("source_scaler.json", "derived_scaler.npz")}
            for role, prefix_rows in by_role.items():
                transformed = features.transform_prefixes(prefix_rows, scaler)
                n = len(prefix_rows)
                shapes = {"S": (n, 100), "features": (n, 400), "soh_encoded": (n, 100), "z100": (n,)}
                if set(transformed) != set(shapes) or any(transformed[k].shape != s or transformed[k].dtype != np.float32 or
                                                         not np.isfinite(transformed[k]).all() for k, s in shapes.items()):
                    raise RuntimeError("TRANSFORMED_INPUT_SCHEMA_OR_FINITE_FAILURE")
                if (not np.array_equal(transformed["soh_encoded"], np.stack([r["soh_encoded"] for r in prefix_rows])) or
                        not np.array_equal(transformed["z100"], transformed["soh_encoded"][:, -1])):
                    raise RuntimeError("TRANSFORMED_HISTORY_OR_ANCHOR_CHANGED")
                ids = fold["roles"][role]
                output = {"S": transformed["S"], "features400": transformed["features"],
                          "soh_encoded": transformed["soh_encoded"], "z100": transformed["z100"],
                          "ids": np.asarray(ids, dtype=str),
                          "domains": np.asarray([manifest["source_cells"][uid]["domain"] for uid in ids], dtype=str)}
                old.save_npz(directory / f"{role}_inputs.npz", **output)
                artifacts[f"{role}_inputs.npz"] = sha(directory / f"{role}_inputs.npz")
            item = {**fold_summary(fold), "artifacts_sha256": artifacts,
                    "statistic_fit_membership_sha256": digest(fold["roles"]["fit"]),
                    "source_scaler_fit_ids_sha256": scaler["source_scaler"]["train_ids_sha256"],
                    "keep_sha256": hashlib.sha256(scaler["keep"].tobytes()).hexdigest(),
                    "group_columns": {name: np.flatnonzero(scaler["keep"][:d]).tolist() for name, d in (("HM", 310), ("HMR", 400))},
                    "retained_columns": {name: int(scaler["keep"][:d].sum()) for name, d in (("H", 100), ("HM", 310), ("HMR", 400))}}
            private_folds.append({**item, "roles": fold["roles"]})
            public_folds.append(item)
            completed_folds.append(fold["fold_id"])
            save_ledger("RUNNING", last_completed_fold=fold["fold_id"])
        jwrite(PRIVATE / "ARTIFACT_MANIFEST.json", {"read_lock_sha256": expected_lock_sha, "folds": private_folds, "consumption": counts})
        ready = {"status": "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION", "read_lock_sha256": expected_lock_sha,
                 "private_artifact_manifest_sha256": sha(PRIVATE / "ARTIFACT_MANIFEST.json"),
                 "identity": lock["identity"], "parent_lock_sha256": lock["parent_lock_sha256"],
                 "source_contract_binding_sha256": lock["source_contract_binding_sha256"],
                 "fold_count": len(public_folds), "folds": public_folds, "input_fields": list(INPUT_FIELDS),
                 "dimensions": {"S": 100, "features400": 400}, "consumption": counts,
                 "numeric_prefix_fields_per_cell": list(PREFIX_FIELDS),
                 "source_task_history_arrays_decoded": ["ids", "domains", "soh_encoded", "z100"],
                 "scientific_scope": "prefix input qualification only; no OOD effect or independent generalization result",
                 "historical_development_exposure_retained": True, "old_C_RAW_STOP_unchanged": True}
        jwrite(PUBLIC / "INPUTS_READY.json", ready)
        jwrite(PRIVATE / "DONE.json", {"read_lock_sha256": expected_lock_sha, "inputs_ready_sha256": sha(PUBLIC / "INPUTS_READY.json"),
                                      "artifact_manifest_sha256": sha(PRIVATE / "ARTIFACT_MANIFEST.json"), "consumption": counts})
        save_ledger("COMPLETE")
        return ready
    except BaseException as error:
        save_ledger("FAILED")
        jwrite(PRIVATE / "FAILURE.json", {"stage": stage, "error_class": type(error).__name__,
                                         "error": str(error), "consumption": counts})
        jwrite(PUBLIC / "PREPARATION_FAILURE.json", {"status": "STOP_PREFIX_INPUT_PREPARATION", "stage": stage,
                "error_class": type(error).__name__, "read_lock_sha256": expected_lock_sha,
                "private_failure_sha256": sha(PRIVATE / "FAILURE.json"), "consumption": counts})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "prepare"))
    parser.add_argument("--expected-lock-sha")
    args = parser.parse_args()
    if args.command == "prepare" and not args.expected_lock_sha:
        parser.error("prepare requires --expected-lock-sha")
    output = plan() if args.command == "plan" else prepare(args.expected_lock_sha)
    print(json.dumps({"status": output["status"], "future_target_arrays_decoded": 0, "optimizer_updates": 0}))


if __name__ == "__main__":
    main()
