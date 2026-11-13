"""Reconstruct the registered runtime from public code and explicit private inputs.

This standard-library-only builder copies and hashes bytes. It never imports a
model, deserializes an array/checkpoint, starts training, or contacts a server.
Run the reconstructed study separately from its new working directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil


CONFIG_FILES = ("SPEC.json", "EXECUTION_LOCK.json", "INITIALIZATION_RESTORE_AMENDMENT.json",
                "P2_PROTOCOL_SUPPLEMENT.json", "ANALYSIS_PROTOCOL_SUPPLEMENT.json")
MODULE_PREFIX = "scripts/srsr_physics_v1/"
PM16_PATHS = {
    2024: ".cache/viq_only_10lodo_v1/initializations/PM16_seed2024.pt",
    31415: ".cache/viq_only_10lodo_flow_seed_extension_v1/initializations/PM16_seed31415.pt",
    1234: ".cache/viq_only_10lodo_flow_seed_extension_v1/initializations/PM16_seed1234.pt",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _relative(value):
    text = str(value)
    path = PurePosixPath(text)
    _require(bool(text) and not path.is_absolute() and ".." not in path.parts
             and "\\" not in text and ":" not in text, "UNSAFE_REGISTERED_RELATIVE_PATH")
    return path


def _within(root, relative):
    root = Path(root).resolve()
    path = root.joinpath(*_relative(relative).parts).resolve()
    _require(path.is_relative_to(root), "REGISTERED_PATH_ESCAPES_ITS_ROOT")
    return path


def _module_path(name):
    relative = _relative(name).as_posix()
    return relative if "/" in relative else MODULE_PREFIX+relative


def inspect_public(repository_root):
    """Validate public bytes and return a copy plan without reading private files."""
    repository = Path(repository_root).resolve()
    config = repository/"configs/srsr_physics_v1"
    snapshot = repository/"research/srsr_physics_v1/source_snapshot"
    modules = repository/"scripts/srsr_physics_v1"
    paths = {name:config/name for name in CONFIG_FILES}
    _require(all(path.is_file() for path in paths.values()), "PUBLIC_PROTOCOL_FILES_INCOMPLETE")
    spec, lock = _read(paths["SPEC.json"]), _read(paths["EXECUTION_LOCK.json"])
    amendment = _read(paths["INITIALIZATION_RESTORE_AMENDMENT.json"])
    p2 = _read(paths["P2_PROTOCOL_SUPPLEMENT.json"])
    analysis = _read(paths["ANALYSIS_PROTOCOL_SUPPLEMENT.json"])
    spec_sha, lock_sha = sha256(paths["SPEC.json"]), sha256(paths["EXECUTION_LOCK.json"])
    _require(spec_sha == lock["spec_sha256"], "PUBLIC_SPEC_BYTES_DIFFER_FROM_EXECUTION_LOCK")
    _require(amendment["base_execution_lock_sha256"] == lock_sha, "INITIALIZATION_AMENDMENT_LOCK_MISMATCH")
    _require(p2["base_spec_sha256"] == spec_sha, "P2_SUPPLEMENT_SPEC_MISMATCH")
    _require(analysis["base_execution_lock_sha256"] == lock_sha, "ANALYSIS_SUPPLEMENT_LOCK_MISMATCH")
    _require(set(int(seed) for seed in spec["seeds"]) == set(PM16_PATHS), "REGISTERED_THREE_SEEDS_CHANGED")

    files = {}
    snapshot_paths = sorted(snapshot.rglob("*.py"))
    _require(len(snapshot_paths) == 92, "AUTHENTICATED_SOURCE_SNAPSHOT_REQUIRES_92_PYTHON_FILES")
    for path in snapshot_paths:
        relative = path.relative_to(snapshot).as_posix()
        _require(not relative.startswith(MODULE_PREFIX), "SNAPSHOT_MUST_NOT_OVERRIDE_NEW_STUDY_MODULES")
        _require(path.resolve().is_relative_to(snapshot.resolve()), "SNAPSHOT_SYMLINK_ESCAPES_SOURCE_ROOT")
        files[relative] = dict(source=path, sha256=sha256(path), category="authenticated_source_snapshot")
    _require(modules.is_dir(), "PUBLIC_STUDY_MODULE_DIRECTORY_MISSING")
    for path in sorted(modules.rglob("*.py")):
        _require(path.resolve().is_relative_to(modules.resolve()), "STUDY_MODULE_SYMLINK_ESCAPES_SOURCE_ROOT")
        relative = MODULE_PREFIX+path.relative_to(modules).as_posix()
        files[relative] = dict(source=path, sha256=sha256(path), category="study_module")
    _require(MODULE_PREFIX+"study.py" in files, "PUBLIC_STUDY_ENTRY_MISSING")

    effective_core = dict(lock["code_sha256"])
    effective_core.update(amendment.get("code_override_sha256", {}))
    for relative, expected in effective_core.items():
        key = _relative(relative).as_posix()
        _require(key in files, "REGISTERED_CODE_FILE_MISSING_"+key)
        _require(files[key]["sha256"] == expected, "REGISTERED_CODE_SHA_MISMATCH_"+key)
    expected_snapshot = {key for key in lock["code_sha256"] if not key.startswith(MODULE_PREFIX)}
    _require(expected_snapshot == {path.relative_to(snapshot).as_posix() for path in snapshot_paths},
             "SOURCE_SNAPSHOT_FILE_SET_DIFFERS_FROM_CORE_LOCK")
    for supplement, field in ((p2,"all_code_sha256"), (analysis,"implementation_sha256")):
        for relative, expected in supplement.get(field,{}).items():
            key = _module_path(relative)
            _require(key in files and files[key]["sha256"] == expected, "SUPPLEMENTAL_CODE_SHA_MISMATCH_"+key)

    archives = amendment["registered_initialization_archives"]
    _require(len(archives) == 39 and set(archives) == set(lock["initializations"]),
             "FULL_REGISTERED_INITIALIZATION_SET_MUST_CONTAIN_39_ARCHIVES")
    for key, entry in archives.items():
        _require(entry["initial_state_sha256"] == lock["initializations"][key]["initial_state_sha256"],
                 "REGISTERED_INITIAL_STATE_IDENTITY_CHANGED_"+key)
    extras = {key:value["sha256"] for key,value in files.items() if key not in effective_core}
    return dict(repository=repository, spec=spec, lock=lock, amendment=amendment,
                config_paths=paths, files=files, extra_code_sha256=extras,
                spec_sha256=spec_sha, execution_lock_sha256=lock_sha,
                snapshot_python_files=92, study_python_files=sum(value["category"] == "study_module" for value in files.values()))


def _archive_source(root, relative, expected):
    """Accept the registered relative layout or an explicitly supplied flat folder."""
    candidates = [_within(root,relative), _within(root,Path(relative).name)]
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file() and sha256(candidate) == expected:
            return candidate
    raise RuntimeError("REGISTERED_INITIALIZATION_ARCHIVE_MISSING_OR_SHA_MISMATCH_"+Path(relative).name)


def _json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")


def _prepared_data_plan(public, prepared_data_root, private):
    """Authenticate the original private data bytes without decoding arrays."""
    if prepared_data_root is None:
        return [], dict(restored=False, verified_contexts=0, verified_nested_array_files=0,
                        missing_dependency="original_registered_private_data_directory")
    source = Path(prepared_data_root).resolve()
    _require(source.is_dir(), "PREPARED_DATA_ROOT_MISSING")
    nested = {row["name"] for row in public["spec"]["source_inner_contexts"]}
    contexts = nested | set(public["spec"]["folds"])
    manifests = public["lock"]["data_manifest_sha256"]
    _require(len(contexts) == 14 and set(manifests) == contexts,
             "PREPARED_DATA_REQUIRES_THE_REGISTERED14_CONTEXTS")
    copies, member_hashes = [], {}
    for context in sorted(contexts):
        _require(_relative(context).name == context, "UNSAFE_PREPARED_CONTEXT_NAME")
        relative = context + "/MANIFEST.json"
        manifest_path = _within(source, relative)
        _require(manifest_path.is_file() and sha256(manifest_path) == manifests[context],
                 "PREPARED_MANIFEST_SHA_MISMATCH_" + context)
        copies.append((manifest_path, _within(private, "data/" + relative), manifests[context],
                       "PRIVATE_ROOT/data/" + relative))
        if context not in nested:
            continue
        manifest = _read(manifest_path)
        _require(set(manifest["roles"]) == {"train", "val", "inner"},
                 "PREPARED_NESTED_ROLE_SET_CHANGED_" + context)
        for role in ("train", "val", "inner"):
            members = manifest["roles"][role]["member_identities"]
            _require(isinstance(members, dict) and bool(members), "PREPARED_NESTED_MEMBERS_MISSING")
            for member, identity in sorted(members.items()):
                _require(_relative(member).name == member, "UNSAFE_PREPARED_ARRAY_MEMBER_NAME")
                relative = f"{context}/{role}/{member}.npy"
                path = _within(source, relative)
                digest = identity["sha256"]
                _require(path.is_file() and sha256(path) == digest,
                         "PREPARED_NESTED_ARRAY_SHA_MISMATCH_" + relative)
                copies.append((path, _within(private, "data/" + relative), digest,
                               "PRIVATE_ROOT/data/" + relative))
                member_hashes[relative] = digest
    return copies, dict(restored=True, verified_contexts=14, nested_contexts=len(nested),
                        nonnested_contexts=len(contexts - nested), verified_nested_array_files=len(member_hashes),
                        manifest_sha256=dict(manifests), nested_member_sha256=member_hashes,
                        historical_absolute_source_paths_preserved_byte_for_byte=True,
                        destination_layout="PRIVATE_ROOT/data", arrays_decoded=0)


def reconstruct(repository_root, *, existing_root, private_root, prefix_features,
                nested_contracts, flow_bindings, initialization_archives, destination,
                prepared_data_root=None):
    public = inspect_public(repository_root)
    repository = public["repository"]
    existing, private = Path(existing_root).resolve(), Path(private_root).resolve()
    destination = Path(destination).resolve()
    prefix, nested, flow = (Path(value).resolve() for value in (prefix_features,nested_contracts,flow_bindings))
    archive_root = Path(initialization_archives).resolve()
    _require(destination != repository and not repository.is_relative_to(destination),
             "DESTINATION_MUST_NOT_REPLACE_OR_ENCLOSE_THE_PUBLIC_REPOSITORY")
    _require(not destination.is_relative_to(repository/"research/srsr_physics_v1/source_snapshot")
             and not destination.is_relative_to(repository/"scripts")
             and not destination.is_relative_to(repository/"configs"), "DESTINATION_OVERLAPS_PUBLIC_SOURCE")
    _require(existing.is_dir() and archive_root.is_dir(), "EXPLICIT_EXISTING_OR_ARCHIVE_ROOT_MISSING")
    _require(prefix.is_file() and nested.is_file() and flow.is_file(), "EXPLICIT_PRIVATE_INPUT_FILE_MISSING")
    lock, amendment, spec = public["lock"],public["amendment"],public["spec"]
    _require(sha256(prefix) == lock["prefix_feature_archive_sha256"], "PREFIX_FEATURE_ARCHIVE_SHA_MISMATCH")
    _require(sha256(nested) == lock["nested_contracts_sha256"], "NESTED_SOURCE_CONTRACT_SHA_MISMATCH")
    rows = _read(flow)
    expected_pairs = {(fold,int(seed)) for fold in spec["folds"] for seed in spec["seeds"]}
    _require(isinstance(rows,list) and len(rows) == 30 and all(row.get("encoder") == "FLOW" for row in rows),
             "FLOW_BINDINGS_MUST_CONTAIN_THIRTY_REGISTERED_FLOW_MODELS")
    _require({(row["fold"],int(row["seed"])) for row in rows} == expected_pairs,
             "FLOW_BINDING_TEN_LODO_THREE_SEED_SET_CHANGED")

    initializers = {}
    for seed in spec["seeds"]:
        relative = PM16_PATHS[int(seed)]
        expected = lock["initializations"][f"R0/{int(seed)}"]["initializer_archive_sha256"]
        original = _within(existing,relative)
        _require(original.is_file() and sha256(original) == expected,
                 "ORIGINAL_PM16_ARCHIVE_MISSING_OR_SHA_MISMATCH_SEED_"+str(seed))
        initializers[str(seed)] = dict(relative_path=relative,sha256=expected)

    # All sources and destination conflicts are checked before any copy occurs.
    copies = []
    for relative, entry in public["files"].items():
        copies.append((entry["source"],_within(destination,relative),entry["sha256"],relative))
    for name,path in public["config_paths"].items():
        copies.append((path,destination/name,sha256(path),name))
    for key,entry in amendment["registered_initialization_archives"].items():
        relative = _relative(entry["relative_path"]).as_posix()
        source = _archive_source(archive_root,relative,entry["archive_sha256"])
        copies.append((source,_within(destination,relative),entry["archive_sha256"],relative))
    copies.extend(((nested,destination/"NESTED_SOURCE_CONTRACTS.json",sha256(nested),"NESTED_SOURCE_CONTRACTS.json"),
                   (flow,private/"SOURCE_BINDINGS_FLOW.json",sha256(flow),"PRIVATE_ROOT/SOURCE_BINDINGS_FLOW.json")))
    prepared_copies, prepared_identity = _prepared_data_plan(public, prepared_data_root, private)
    copies.extend(prepared_copies)

    binding = dict(runtime_root=str(destination),private_root=str(private),public_root=str(destination/"results"),
        existing_root=str(existing),prefix_features=str(prefix),prefix_features_sha256=sha256(prefix),
        nested_contracts=str(destination/"NESTED_SOURCE_CONTRACTS.json"),
        execution_lock=str(destination/"EXECUTION_LOCK.json"),initializers=initializers)
    receipt = dict(status="RUNTIME_RECONSTRUCTED_NO_TRAINING",source_snapshot_python_files=public["snapshot_python_files"],
        study_python_files=public["study_python_files"],registered_initialization_archives=39,
        original_PM16_archives_verified_in_existing_root=3,spec_sha256=public["spec_sha256"],
        execution_lock_sha256=public["execution_lock_sha256"],
        protocol_file_sha256={name:sha256(path) for name,path in public["config_paths"].items()},
        extra_public_code_sha256=public["extra_code_sha256"],
        copied_file_sha256={relative:digest for source,target,digest,relative in copies},
        private_binding_sha256=hashlib.sha256(_json_bytes(binding)).hexdigest(),
        reconstruction_mode="registered_prepared_data_restored" if prepared_identity["restored"] else "identity_only_prepared_data_missing",
        prepared_data=prepared_identity,
        training_preparation_commands_available=prepared_identity["restored"],
        decoded_battery_arrays=0,deserialized_checkpoints=0,constructed_models=0,optimizer_updates=0,
        server_connections=0,training_started=False,
        next_commands=[
            "python -m scripts.srsr_physics_v1.runtime prepare --binding BINDING_PRIVATE.json --spec SPEC.json",
            "python -u -m scripts.srsr_physics_v1.study --binding BINDING_PRIVATE.json --spec SPEC.json --initial-queue-pid 0 --maximum-workers 8 --diagnostic-device cuda"] if prepared_identity["restored"] else [],
        next_required_step=None if prepared_identity["restored"] else
            "Obtain the original registered private/data archive and reconstruct into a fresh destination with --prepared-data-root.",
        run_commands_from="the_independent_destination_working_directory",
        interpretation="Identity reconstruction only. Real data, selected weights, source replay and completed experiments are required for performance reproduction.")
    generated = ((destination/"BINDING_PRIVATE.json",_json_bytes(binding)),
                 (destination/"RECONSTRUCTION_RECEIPT.json",_json_bytes(receipt)))
    destinations = [target for source,target,digest,relative in copies]+[target for target,payload in generated]
    _require(len(destinations) == len(set(destinations)), "DUPLICATE_RECONSTRUCTION_DESTINATION")
    for source,target,digest,relative in copies:
        _require(not target.exists() or (target.is_file() and sha256(target) == digest),
                 "EXISTING_DESTINATION_BYTES_DIFFER_"+relative)
    for target,payload in generated:
        _require(not target.exists() or (target.is_file() and target.read_bytes() == payload),
                 "EXISTING_GENERATED_PRIVATE_BINDING_OR_RECEIPT_DIFFERS")
    for source,target,digest,relative in copies:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            shutil.copyfile(source,target)
        _require(sha256(target) == digest,"COPIED_BYTES_CHANGED_"+relative)
    for target,payload in generated:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            target.write_bytes(payload)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("existing-root","private-root","prefix-features","nested-contracts",
                 "flow-bindings","initialization-archives","destination"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--prepared-data-root", type=Path,
                        help="Original registered private/data archive with all fourteen contexts and nested NPY members.")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    receipt = reconstruct(repository,**vars(args))
    print(json.dumps({key:receipt[key] for key in (
        "status","source_snapshot_python_files","study_python_files","registered_initialization_archives",
        "original_PM16_archives_verified_in_existing_root","spec_sha256","execution_lock_sha256",
        "reconstruction_mode","training_preparation_commands_available","training_started")},
        ensure_ascii=False))


if __name__ == "__main__":
    main()
