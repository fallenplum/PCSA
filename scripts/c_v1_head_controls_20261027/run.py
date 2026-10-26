"""Two publication gates and exactly 24 source-only frozen-encoder head fits.

Read preparation hashes retained inputs only. Qualification has its own published
authorization. Formal workers consume one-use permits, read only qualified
feature caches, and run once. Real external exits and per-unit publications
precede the all-24 barrier and uniform scoring. No automatic retry or resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
STAGE = "c_v1_head_controls_20261027"
BASE = "30ab84112ea0f116fe4ebd4858684f9f308e43ac"
BRANCH = "codex/query-objective-head-audit-20261027"
REMOTE = "https://github.com/fallenplum/PCSA.git"
SOURCE_ROOT = ROOT.parent / "_n36_mechanism_attribution_worktree"
DATA_ROOT = ROOT.parent / "_hcld_observation_dynamics_worktree/dataset/hcld_causal_v1"
PRIVATE = ROOT / ".cache" / STAGE
PUBLIC = ROOT / "results" / STAGE
QUAL_ROOT = PRIVATE / "qualification"
READ_LOCK = ROOT / "configs" / STAGE / "read_lock.json"
FORMAL_LOCK = ROOT / "configs" / STAGE / "execution_lock.json"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407)
ARMS = ("POOL_NODES", "TOKEN_QUERY", "POOL_FUNCTION")
PARAMETERS = {"POOL_NODES": 24832, "TOKEN_QUERY": 24815, "POOL_FUNCTION": 24821}
TRAINING = {"device": "cpu", "dtype": "float32", "torch_threads": 1, "blas_threads": 1,
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 32,
    "max_epochs": 40, "patience": 10, "gradient_clip_norm": 1.,
    "loss": "masked_query_MSE_encoded", "amp": False, "num_workers": 0,
    "selection": "source_val_full_trajectory_equal_domain_equal_battery_MAE_strict_improvement",
    "automatic_retries": 0, "encoder_updates": 0, "inner_evaluations": 0, "outer_evaluations": 0}
LEGACY_FILES = ("src/models/autonomous_capacity_baselines/model.py",
                "scripts/run_autonomous_capacity_baselines.py",
                "scripts/finalize_autonomous_capacity_baselines.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def inside(root, value):
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value and
            all(p not in ("", ".", "..") for p in value.split("/")) and not value.startswith("/"),
            "SAFE_RELATIVE_PATH_REQUIRED")
    result = (Path(root) / value).resolve()
    require(result.is_relative_to(Path(root).resolve()), "PATH_ESCAPE")
    return result


def git(*args):
    process = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
        "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2", *args], cwd=ROOT,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), capture_output=True, check=False)
    require(process.returncode == 0, "GIT_FAILED_" + args[0] + "_" + str(process.returncode))
    return process.stdout


def remote_head():
    fields = git("ls-remote", "--heads", REMOTE, "refs/heads/" + BRANCH).decode().split()
    require(len(fields) == 2 and fields[1] == "refs/heads/" + BRANCH and
            re.fullmatch(r"[0-9a-f]{40}", fields[0]), "EXACT_EXISTING_REMOTE_BRANCH_REQUIRED")
    return fields[0]


def _data():
    from scripts.c_v1_head_controls_20261027 import data
    return data


def _train():
    from scripts.c_v1_head_controls_20261027 import train
    return train


def _finalizer():
    from scripts.c_v1_head_controls_20261027 import finalize
    return finalize


def code_files():
    fixed = [f"scripts/{STAGE}/__init__.py", f"scripts/{STAGE}/data.py",
        f"scripts/{STAGE}/train.py", f"scripts/{STAGE}/run.py", f"scripts/{STAGE}/finalize.py",
        f"src/models/{STAGE}/__init__.py", f"src/models/{STAGE}/model.py",
        f"research/{STAGE}/PROTOCOL.md", f"results/{STAGE}/ENGINEERING_ACCEPTANCE.json", *LEGACY_FILES]
    tests = sorted(relative(p) for p in (ROOT / "tests").glob("test_c_v1_head*.py"))
    require("tests/test_c_v1_head_driver.py" in tests and "tests/test_c_v1_head_models.py" in tests,
            "REGISTERED_SYNTHETIC_TESTS_REQUIRED")
    return sorted(set(fixed + tests))


def public_guard(value):
    forbidden = {"battery_id", "battery_ids", "file_name", "ids", "prediction", "target", "H", "z100",
        "soh_encoded", "mask", "original_mask", "original_target_mask", "queries", "anchor_encoded",
        "prediction_native", "target_native", "node_values_native", "evaluation_mask", "requested_score_mask",
        "password", "access_token", "api_key"}
    if isinstance(value, dict):
        require(not forbidden.intersection(value), "PRIVATE_ARRAY_OR_ID_IN_PUBLIC_OUTPUT")
        for child in value.values():
            public_guard(child)
    elif isinstance(value, list):
        for child in value:
            public_guard(child)
    elif isinstance(value, str):
        require(not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|(?:^|[\s\"'])/(?:home|Users|mnt|tmp|root)/", value),
                "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_OUTPUT")
        require(not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----", value),
                "CREDENTIAL_IN_PUBLIC_OUTPUT")
    else:
        require(value is None or isinstance(value, (int, float, bool)), "NONSCALAR_PUBLIC_VALUE")


def safe_public_file(name):
    prefixes = (f"scripts/{STAGE}/", f"src/models/{STAGE}/", f"research/{STAGE}/",
                f"configs/{STAGE}/", f"results/{STAGE}/", f"report/{STAGE}/", "tests/test_c_v1_head")
    require(isinstance(name, str) and name.startswith(prefixes), "STAGE_PUBLIC_ALLOWLIST_REQUIRED")
    path = inside(ROOT, name)
    require(relative(path) == name and path.suffix in (".py", ".json", ".md", ".csv"), "CANONICAL_TEXT_REQUIRED")
    body = path.read_bytes()
    require(b"\r" not in body, "EXPLICIT_LF_BYTES_REQUIRED")
    text = body.decode("utf-8")
    public_guard(text)
    if name.startswith(f"results/{STAGE}/"):
        if path.suffix == ".json":
            public_guard(json.loads(text))
        elif path.suffix == ".csv":
            import csv
            public_guard({key: None for key in next(csv.reader(text.splitlines()), [])})
    return {"path": name, "sha256": hashlib.sha256(body).hexdigest()}


def publish(paths, receipt_path, message):
    """One exclusive exact-set publication; errors retain its claim and artifacts."""
    paths = list(paths)
    require(paths and len(paths) == len(set(paths)), "UNIQUE_EXACT_PUBLICATION_PATHS_REQUIRED")
    receipt_path = Path(receipt_path)
    require(receipt_path.resolve().is_relative_to((PRIVATE / "publication").resolve()), "OWN_PUBLICATION_RECEIPT_ONLY")
    claim = receipt_path.with_suffix(".claim.json")
    require(not receipt_path.exists() and not claim.exists(), "PUBLICATION_ALREADY_ATTEMPTED_NO_RETRY")
    require(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    parent = git("rev-parse", "HEAD").decode().strip()
    require(remote_head() == parent, "REMOTE_PARENT_CHANGED")
    planned = [safe_public_file(name) for name in paths]
    require(not git("diff", "--cached", "--name-only").strip(), "INDEX_MUST_START_EMPTY")
    require(set(git("diff", "--name-only").decode().splitlines()) <= set(paths), "UNRELATED_TRACKED_CHANGE")
    write(claim, {"status": "ONE_EXPLICIT_PUBLICATION_ATTEMPT", "parent": parent, "files": planned})
    git("add", "--", *paths)
    require(set(git("diff", "--cached", "--name-only").decode().splitlines()) == set(paths), "EXACT_STAGE_SET_REQUIRED")
    for item in planned:
        require(hashlib.sha256(git("show", ":" + item["path"])).hexdigest() == item["sha256"], "INDEX_BYTES_CHANGED")
    git("commit", "-m", message)
    commit = git("rev-parse", "HEAD").decode().strip()
    write(receipt_path.with_suffix(".local_commit.json"), {"commit": commit, "parent": parent})
    require(git("rev-list", "--parents", "-n", "1", commit).decode().split() == [commit, parent], "ACTUAL_PARENT_CHANGED")
    require(set(git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).decode().splitlines()) == set(paths), "EXACT_COMMIT_SET_REQUIRED")
    for item in planned:
        require(hashlib.sha256(git("show", commit + ":" + item["path"])).hexdigest() == item["sha256"], "COMMIT_BYTES_CHANGED")
    git("push", REMOTE, "HEAD:refs/heads/" + BRANCH)
    require(remote_head() == commit, "REMOTE_SHA_NOT_VERIFIED")
    for item in planned:
        require(sha(ROOT / item["path"]) == item["sha256"], "WORKING_BYTES_CHANGED_DURING_PUBLICATION")
    result = {"status": "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED", "commit": commit,
        "remote_ref_sha": commit, "parent": parent, "branch": BRANCH, "remote": REMOTE, "files": planned}
    write(receipt_path, result)
    return result


def verify_publication(receipt_path, *, exact_paths=None):
    receipt = read(receipt_path)
    require(receipt.get("status") == "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED" and
        receipt.get("commit") == receipt.get("remote_ref_sha") and receipt.get("branch") == BRANCH and
        receipt.get("remote") == REMOTE and re.fullmatch(r"[0-9a-f]{40}", receipt.get("commit", "")),
        "VERIFIED_PUBLICATION_RECEIPT_REQUIRED")
    files = receipt["files"]
    require(len(files) == len({item["path"] for item in files}), "PUBLICATION_FILES_NOT_UNIQUE")
    if exact_paths is not None:
        require({item["path"] for item in files} == set(exact_paths), "PUBLICATION_PATH_SCOPE_CHANGED")
    git("merge-base", "--is-ancestor", receipt["commit"], "HEAD")
    require(remote_head() == git("rev-parse", "HEAD").decode().strip(), "LOCAL_REMOTE_HEADS_DIFFER")
    for item in files:
        require(sha(inside(ROOT, item["path"])) == item["sha256"] and
                hashlib.sha256(git("show", receipt["commit"] + ":" + item["path"])).hexdigest() == item["sha256"],
                "PUBLISHED_BLOB_OR_WORKING_BYTES_CHANGED")
    return receipt


def _context_evidence():
    prefix = "results/autonomous_research_20261020/"
    paths = [prefix + "baselines/" + name for name in ("SOURCE_COMPLETION.json", "INDEPENDENT_SUMMARY.csv",
        "INDEPENDENT_TASK_METRICS.csv", "INDEPENDENT_UNIT_METRICS.csv", "INDEPENDENT_UNIT_DOMAIN_METRICS.csv",
        "INDEPENDENT_RIDGE_SELECTION.json")]
    paths.append(prefix + "c_v1_l1_baseline_v1/SOURCE_COMPLETION.json")
    for task in TASKS:
        for seed in SEEDS:
            for folder, arm in (("baselines", "BS_MLP"), ("baselines", "SOH_TRANSFORMER"),
                                ("c_v1_l1_baseline_v1", "BS_MLP")):
                paths.append(prefix + folder + f"/{task}__{arm}__seed{seed}/source_receipt.json")
    return {name: sha(inside(SOURCE_ROOT, name)) for name in paths}


def read_paths(lock):
    return [name for name in lock["source_code_sha256"] if name not in LEGACY_FILES] + [relative(READ_LOCK)]


def prepare_read():
    require(not READ_LOCK.exists(), "READ_LOCK_ALREADY_EXISTS")
    require(git("branch", "--show-current").decode().strip() == BRANCH and
            git("rev-parse", "HEAD").decode().strip() == BASE, "EXACT_NEW_STAGE_BASE_REQUIRED")
    data = _data()
    metadata = data.plan_inputs(SOURCE_ROOT, DATA_ROOT)
    files = code_files()
    hashes = {name: sha(ROOT / name) for name in files}
    for name in LEGACY_FILES:
        require(git("show", BASE + ":" + name) == (ROOT / name).read_bytes(), "LEGACY_IMPLEMENTATION_CHANGED")
    acceptance = read(PUBLIC / "ENGINEERING_ACCEPTANCE.json")
    require(acceptance.get("actual_process_returncode") == 0 and acceptance.get("failures") == 0,
            "PASSED_SYNTHETIC_ACCEPTANCE_REQUIRED")
    for name, expected in acceptance.get("tested_files_sha256", {}).items():
        require(sha(inside(ROOT, name)) == expected, "TESTED_SOURCE_CHANGED")
    lock = {"status": "FROZEN_METADATA_READ_QUALIFICATION_ONLY", "stage": STAGE, "base_commit": BASE,
        "branch": BRANCH, "metadata": metadata, "metadata_sha256": data.canonical_sha(metadata),
        "source_code_sha256": hashes, "context_public_sha256": _context_evidence(),
        "new_head_fits_before_formal_publication": 0, "debug_optimizer_updates": 0,
        "preparation_numeric_decodes": 0, "qualification_authorizes_neural_training": False}
    public_guard(lock)
    write(READ_LOCK, lock)
    write(PRIVATE / "READ_PREPARATION.json", {"status": "OPAQUE_HASH_ONLY_PREPARED", "read_lock_sha256": sha(READ_LOCK),
        "source_root_private": str(SOURCE_ROOT.resolve()), "data_root_private": str(DATA_ROOT.resolve()),
        "new_fits": 0, "optimizer_updates": 0, "model_forwards": 0, "numeric_decodes": 0})
    return lock


def checked_read():
    lock = read(READ_LOCK)
    require(lock.get("status") == "FROZEN_METADATA_READ_QUALIFICATION_ONLY" and
        lock.get("stage") == STAGE and lock.get("base_commit") == BASE and lock.get("branch") == BRANCH,
        "EXACT_READ_LOCK_REQUIRED")
    require(set(lock["source_code_sha256"]) == set(code_files()), "REGISTERED_CODE_FILE_SET_CHANGED")
    for name, expected in lock["source_code_sha256"].items():
        require(sha(inside(ROOT, name)) == expected, "FROZEN_STAGE_CODE_CHANGED")
    data = _data()
    require(data.canonical_sha(lock["metadata"]) == lock["metadata_sha256"] and
            data.plan_inputs(SOURCE_ROOT, DATA_ROOT) == lock["metadata"], "BOUND_OLD_INPUTS_CHANGED")
    require(_context_evidence() == lock["context_public_sha256"], "OLD_PUBLIC_CONTEXT_CHANGED")
    return lock


def publish_read():
    lock = checked_read()
    return publish(read_paths(lock), PRIVATE / "publication/read.json", "research: freeze source-only C-v1 head feature qualification")


def qualify():
    lock = checked_read()
    publication = verify_publication(PRIVATE / "publication/read.json", exact_paths=read_paths(lock))
    require(remote_head() == publication["commit"], "READ_PUBLICATION_MUST_BE_CURRENT_BEFORE_QUALIFICATION")
    for name, expected in lock["source_code_sha256"].items():
        require(hashlib.sha256(git("show", publication["commit"] + ":" + name)).hexdigest() == expected,
                "READ_COMMIT_CODE_IDENTITY_CHANGED")
    result = _data().qualify(lock["metadata"], SOURCE_ROOT, DATA_ROOT, QUAL_ROOT,
        qualification_authorization={"status": "AUTHORIZED_PUBLISHED_HEAD_QUALIFICATION",
            "metadata_sha256": lock["metadata_sha256"], "published_code_commit": publication["commit"],
            "verified_remote_head": publication["commit"]})
    require(Path(result["manifest_path"]).resolve() == (QUAL_ROOT / "QUALIFICATION.json").resolve() and
            result["manifest_sha256"] == sha(QUAL_ROOT / "QUALIFICATION.json"), "QUALIFICATION_RESULT_IDENTITY_CHANGED")
    return result


def qualification_manifest():
    lock = checked_read()
    manifest = read(QUAL_ROOT / "QUALIFICATION.json")
    require(manifest.get("status") == "PASS_FROZEN_ENCODER_FEATURE_QUALIFICATION" and manifest.get("stage") == STAGE and
            manifest.get("metadata_sha256") == lock["metadata_sha256"], "MATCHING_FEATURE_QUALIFICATION_REQUIRED")
    groups = manifest.get("groups", [])
    require(len(groups) == 8 and {(g["task"], g["seed"]) for g in groups} ==
            {(task, seed) for task in TASKS for seed in SEEDS}, "EXACT_EIGHT_FEATURE_GROUPS_REQUIRED")
    for group in groups:
        name = f"features/{group['task']}__seed{group['seed']}"
        require(group["feature_manifest_relative_path"] == name + "/FEATURE_MANIFEST.json" and
            sha(inside(QUAL_ROOT, group["feature_manifest_relative_path"])) == group["feature_manifest_sha256"],
            "FEATURE_MANIFEST_CHANGED")
        for role in ("train", "val"):
            item = group[role]
            require(item["relative_path"] == name + "/" + role + ".npz" and
                sha(inside(QUAL_ROOT, item["relative_path"])) == item["sha256"], "QUALIFIED_CACHE_CHANGED")
    return manifest


def initializations():
    from src.models.c_v1_head_controls_20261027.model import build_head
    train = _train()
    result = {}
    for seed in SEEDS:
        result[str(seed)] = {}
        for arm in ARMS:
            head = build_head(arm, seed)
            count = sum(p.numel() for p in head.parameters() if p.requires_grad)
            require(count == PARAMETERS[arm], "REGISTERED_HEAD_PARAMETER_COUNT_CHANGED")
            result[str(seed)][arm] = {"state_sha256": train.state_sha(head), "parameter_count": count}
    return result


def prepare_formal():
    require(not FORMAL_LOCK.exists(), "FORMAL_LOCK_ALREADY_EXISTS")
    read_lock = checked_read()
    verify_publication(PRIVATE / "publication/read.json", exact_paths=read_paths(read_lock))
    manifest = qualification_manifest()
    init = initializations()  # Construction only: no forward, loss or update.
    units = []
    for task in TASKS:
        for seed in SEEDS:
            group = next(g for g in manifest["groups"] if (g["task"], g["seed"]) == (task, seed))
            for arm in ARMS:
                units.append({"unit_id": f"{task}__{arm}__seed{seed}", "arm": arm, "task": task, "seed": seed,
                    "initial_state_sha256": init[str(seed)][arm]["state_sha256"], "parameter_count": PARAMETERS[arm],
                    "trainfeature_sha256": group["train"]["sha256"], "valfeature_sha256": group["val"]["sha256"],
                    "encoder_identity": group["encoder_identity"]})
    final_paths = list(_finalizer().PUBLIC_PATHS)
    require(len(final_paths) == len(set(final_paths)) > 0 and all(
        p.startswith((f"results/{STAGE}/", f"report/{STAGE}/")) for p in final_paths), "FIXED_FINAL_PUBLIC_PATHS_REQUIRED")
    summary = {"status": manifest["status"], "stage": STAGE, "metadata_sha256": manifest["metadata_sha256"],
        "private_manifest_sha256": sha(QUAL_ROOT / "QUALIFICATION.json"), "groups": manifest["groups"],
        "ledger": manifest["ledger"], "new_head_fits": 0, "optimizer_updates": 0, "inner_evaluations": 0, "outer_evaluations": 0}
    public_guard(summary)
    write(PUBLIC / "QUALIFICATION_SUMMARY.json", summary)
    lock = {"status": "FROZEN_EXACT_24_SOURCE_ONLY_HEAD_FITS", "stage": STAGE, "branch": BRANCH,
        "read_lock_sha256": sha(READ_LOCK), "qualification_manifest_sha256": sha(QUAL_ROOT / "QUALIFICATION.json"),
        "qualification_summary_sha256": sha(PUBLIC / "QUALIFICATION_SUMMARY.json"),
        "source_code_sha256": read_lock["source_code_sha256"], "context_public_sha256": read_lock["context_public_sha256"],
        "training_contract": TRAINING, "units": units, "initializations": init, "max_formal_fits": 24,
        "debug_optimizer_updates": 0, "new_backbones": 0, "inner_evaluations": 0, "outer_evaluations": 0,
        "final_public_paths": final_paths, "parameter_difference_is_not_identical_capacity": True}
    public_guard(lock)
    write(FORMAL_LOCK, lock)
    write(PRIVATE / "FORMAL_PREPARATION.json", {"status": "EXACT_24_FROZEN_NO_TRAINING_STARTED", "protocol_lock_sha256": sha(FORMAL_LOCK),
        "formal_fits_started": 0, "debug_optimizer_updates": 0, "head_initialization_forwards": 0})
    return lock


def checked_formal(expected_sha=None):
    require(FORMAL_LOCK.is_file() and (expected_sha is None or sha(FORMAL_LOCK) == expected_sha), "FORMAL_LOCK_SHA_REQUIRED")
    lock = read(FORMAL_LOCK)
    read_lock = checked_read()
    require(lock.get("status") == "FROZEN_EXACT_24_SOURCE_ONLY_HEAD_FITS" and lock.get("stage") == STAGE and
        lock.get("branch") == BRANCH and lock.get("max_formal_fits") == 24 and
        lock.get("training_contract") == TRAINING and lock.get("read_lock_sha256") == sha(READ_LOCK) and
        lock.get("source_code_sha256") == read_lock["source_code_sha256"] and
        lock.get("context_public_sha256") == read_lock["context_public_sha256"], "FROZEN_FORMAL_CONTRACT_CHANGED")
    manifest = qualification_manifest()
    require(sha(QUAL_ROOT / "QUALIFICATION.json") == lock["qualification_manifest_sha256"] and
        sha(PUBLIC / "QUALIFICATION_SUMMARY.json") == lock["qualification_summary_sha256"], "QUALIFICATION_IDENTITIES_CHANGED")
    expected = [(task, seed, arm) for task in TASKS for seed in SEEDS for arm in ARMS]
    units = lock["units"]
    require(len(units) == 24 and [(u["task"], u["seed"], u["arm"]) for u in units] == expected, "EXACT_24_UNIT_MATRIX_REQUIRED")
    for unit in units:
        require(unit["unit_id"] == f"{unit['task']}__{unit['arm']}__seed{unit['seed']}" and
            unit["parameter_count"] == PARAMETERS[unit["arm"]] and unit["initial_state_sha256"] ==
            lock["initializations"][str(unit["seed"])][unit["arm"]]["state_sha256"], "UNIT_INITIALIZATION_OR_PARAMETER_IDENTITY_CHANGED")
        group = next(g for g in manifest["groups"] if (g["task"], g["seed"]) == (unit["task"], unit["seed"]))
        require(unit["encoder_identity"] == group["encoder_identity"] and
            unit["trainfeature_sha256"] == group["train"]["sha256"] and unit["valfeature_sha256"] == group["val"]["sha256"],
            "FORMAL_FEATURE_IDENTITY_CHANGED")
    require(set(lock["final_public_paths"]) == set(_finalizer().PUBLIC_PATHS), "FINAL_PUBLIC_PATH_CONTRACT_CHANGED")
    return lock, sha(FORMAL_LOCK)


def formal_paths():
    return [relative(FORMAL_LOCK), relative(PUBLIC / "QUALIFICATION_SUMMARY.json")]


def publish_formal():
    checked_formal()
    return publish(formal_paths(), PRIVATE / "publication/formal.json", "research: freeze 24 matched C-v1 source head fits")


def verified_formal_gate():
    read_lock = checked_read()
    verify_publication(PRIVATE / "publication/read.json", exact_paths=read_paths(read_lock))
    return verify_publication(PRIVATE / "publication/formal.json", exact_paths=formal_paths())


def unit_paths(unit):
    uid = unit["unit_id"]
    require(re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", uid) is not None, "SAFE_UNIT_ID_REQUIRED")
    return {"output": PRIVATE / "units" / uid, "permit": PRIVATE / "permits" / (uid + ".json"),
        "consumed": PRIVATE / "permits" / (uid + ".consumed.json"), "receipt": PRIVATE / "receipts" / (uid + ".json"),
        "publication": PRIVATE / "publication" / (uid + ".json"), "public": PUBLIC / "units" / (uid + ".json"),
        "stdout": PRIVATE / "logs" / (uid + ".stdout.txt"), "stderr": PRIVATE / "logs" / (uid + ".stderr.txt")}


def untouched(unit):
    paths = unit_paths(unit)
    require(all(not p.exists() for p in paths.values()) and not paths["publication"].with_suffix(".claim.json").exists(),
            "UNIT_ALREADY_ATTEMPTED_NO_SKIP_OR_RETRY")


def worker(unit_id, expected_sha):
    lock, lock_sha = checked_formal(expected_sha)
    publication = verified_formal_gate()
    unit = next((u for u in lock["units"] if u["unit_id"] == unit_id), None)
    require(unit is not None, "UNREGISTERED_FORMAL_UNIT")
    paths = unit_paths(unit)
    permit, claim = read(paths["permit"]), read(PRIVATE / "PIPELINE_CLAIM.json")
    require(permit.get("unit_id") == unit_id and permit.get("protocol_lock_sha256") == lock_sha and
        permit.get("published_code_commit") == publication["commit"] == claim.get("published_code_commit") and
        claim.get("protocol_lock_sha256") == lock_sha, "MATCHING_DRIVER_PERMIT_REQUIRED")
    require(not paths["output"].exists(), "UNIT_OUTPUT_EXISTS_NO_RETRY")
    write(paths["consumed"], {"unit_id": unit_id, "protocol_lock_sha256": lock_sha, "pid": os.getpid()})
    ledger = {}
    try:
        manifest = read(QUAL_ROOT / "QUALIFICATION.json")
        train_values, val_values, identity = _data().load_qualified_feature_packs(manifest, QUAL_ROOT,
            unit["task"], unit["seed"], access_ledger=ledger)
        require(identity == unit["encoder_identity"] and ledger.get("qualified_feature_npz_decode_opens") == 2,
                "EXACT_AUTHORIZED_FEATURE_GROUP_REQUIRED")
        result = _train().fit_unit(unit, train_values, val_values, paths["output"], lock_sha=lock_sha, encoder_identity=identity)
        require(result == read(paths["output"] / "receipt.json"), "FITTER_RETURN_RECEIPT_MISMATCH")
        write(paths["output"] / "WORKER_FEATURE_ACCESS.json", {"status": "EXACT_TWO_CACHED_SOURCE_PACKS", **ledger})
        return result
    except BaseException as error:
        write(PRIVATE / "worker_failures" / (unit_id + ".json"), {"status": "FAILED_NO_AUTOMATIC_RETRY",
            "unit_id": unit_id, "protocol_lock_sha256": lock_sha, "feature_access": ledger,
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()})
        raise


def verify_completed(unit, external, lock_sha):
    paths = unit_paths(unit)
    require(external.get("status") == "COMPLETED_EXTERNAL_PROCESS" and type(external.get("returncode")) is int and
        external["returncode"] == 0 and external.get("unit_id") == unit["unit_id"] and
        external.get("protocol_lock_sha256") == lock_sha and
        external.get("model_receipt_sha256") == sha(paths["output"] / "receipt.json"), "ACTUAL_SUCCESSFUL_EXTERNAL_EXIT_REQUIRED")
    require(not (PRIVATE / "worker_failures" / (unit["unit_id"] + ".json")).exists() and
        not (paths["output"] / "failure.json").exists(), "FAILED_FIT_CANNOT_COUNT_AS_COMPLETE")
    receipt, done = read(paths["output"] / "receipt.json"), read(paths["output"] / "DONE.json")
    require(receipt.get("status") == "COMPLETE" and all(receipt.get(k) == unit[k] for k in ("unit_id", "arm", "task", "seed")) and
        receipt.get("lock_sha256") == lock_sha and receipt.get("initial_state_sha256") == unit["initial_state_sha256"] and
        receipt.get("trainable_parameters") == unit["parameter_count"] and receipt.get("encoder_identity") == unit["encoder_identity"],
        "HEAD_RECEIPT_IDENTITY_CHANGED")
    attempt, runtime = receipt.get("attempt", {}), receipt.get("runtime", {})
    require(receipt.get("checkpoint_replay_max_query_difference") == 0. and
        receipt.get("frozen_encoder_parameters_updated") == 0 and receipt.get("inner_evaluations") == 0 and
        receipt.get("outer_evaluations") == 0 and receipt.get("automatic_retries") == 0 and
        receipt.get("external_process_success_asserted") is False and
        runtime.get("device") == "cpu" and runtime.get("dtype") == "float32" and
        runtime.get("amp") is False and runtime.get("torch_threads") == 1, "FORMAL_SOURCE_ONLY_RUNTIME_OR_REPLAY_CHANGED")
    require(attempt.get("formal_fit_attempts") == 1 and attempt.get("debug_optimizer_updates") == 0 and
        attempt.get("synthetic_optimizer_updates") == 0 and attempt.get("automatic_retries") == 0 and
        1 <= receipt.get("selected_epoch", 0) <= receipt.get("completed_epochs", 0) <= 40 and
        attempt.get("completed_epochs") == receipt["completed_epochs"] and
        (receipt["completed_epochs"] == 40 or receipt["completed_epochs"] - receipt["selected_epoch"] >= 10),
        "FULL_BUDGET_OR_REGISTERED_PATIENCE_COMPLETION_REQUIRED")
    artifacts = receipt.get("private_artifact_sha256", {})
    mandatory = {"selected.pt", "last.pt", "history.json", "attempt.json", "run_manifest.json", "replay.json",
        "selected_source_val_predictions_labels_masks.npz", "selected_source_train_predictions_labels_masks.npz"}
    require(mandatory <= set(artifacts), "COMPLETE_LOCAL_FIT_ARTIFACTS_REQUIRED")
    for name, expected in artifacts.items():
        require(Path(name).name == name and name not in (".", "..") and sha(paths["output"] / name) == expected,
                "LOCAL_FIT_ARTIFACT_BYTES_CHANGED")
    require(done.get("status") == "COMPLETE_HEAD_SOURCE_FIT" and done.get("unit_id") == unit["unit_id"] and
        done.get("lock_sha256") == lock_sha and done.get("receipt_sha256") == sha(paths["output"] / "receipt.json") and
        done.get("selected_checkpoint_sha256") == receipt.get("selected_checkpoint_sha256") == artifacts["selected.pt"] and
        done.get("last_checkpoint_sha256") == artifacts["last.pt"] and
        done.get("external_process_success_asserted") is False, "DONE_RECEIPT_OR_CHECKPOINT_IDENTITY_CHANGED")
    return receipt


def _progress(status, completed, published, started, *, unit=None):
    value = {"status": status, "completed_formal_fits": len(completed), "published_formal_fits": len(published),
        "formal_fit_limit": 24, "started_formal_fits": len(started), "not_started_formal_fits": 24 - len(started),
        "failed_or_unconfirmed_started": len(started) - len(completed), "unit_id": unit,
        "automatic_retry_allowed": False, "inner_evaluations": 0, "outer_evaluations": 0}
    for name in ("PROGRESS.json", "CURRENT_EXECUTION.json"):
        path = PRIVATE / name
        temporary = path.with_suffix(".tmp")
        write(temporary, value)
        os.replace(temporary, path)
    print(json.dumps(value), flush=True)
    return value


def pipeline(expected_sha):
    require(not (PRIVATE / "PIPELINE_CLAIM.json").exists(), "PIPELINE_ALREADY_CLAIMED_NO_RESUME")
    lock, lock_sha = checked_formal(expected_sha)
    publication = verified_formal_gate()
    for unit in lock["units"]:
        untouched(unit)
    require(not (PRIVATE / "PIPELINE_DONE.json").exists() and not (PUBLIC / "TRAINING_COMPLETION.json").exists(),
            "FRESH_24_UNIT_EXECUTION_REQUIRED")
    write(PRIVATE / "PIPELINE_CLAIM.json", {"status": "CLAIMED_EXACT_24_SOURCE_HEAD_FITS", "pid": os.getpid(),
        "protocol_lock_sha256": lock_sha, "published_code_commit": publication["commit"], "units": [u["unit_id"] for u in lock["units"]]})
    completed, published, started = {}, set(), []
    try:
        for unit in lock["units"]:
            checked_formal(lock_sha)
            verified_formal_gate()
            untouched(unit)
            uid, paths = unit["unit_id"], unit_paths(unit)
            write(paths["permit"], {"unit_id": uid, "protocol_lock_sha256": lock_sha, "published_code_commit": publication["commit"]})
            paths["stdout"].parent.mkdir(parents=True, exist_ok=True)
            started.append(uid)
            _progress("RUNNING_SOURCE_ONLY_HEAD_UNIT", completed, published, started, unit=uid)
            began = time.time()
            with paths["stdout"].open("x", encoding="utf-8") as out, paths["stderr"].open("x", encoding="utf-8") as err:
                process = subprocess.run([sys.executable, "-B", "-m", f"scripts.{STAGE}.run", "worker",
                    "--unit", uid, "--lock-sha", lock_sha], cwd=ROOT, stdout=out, stderr=err,
                    env=dict(os.environ, PYTHONUNBUFFERED="1"), check=False)
            require(type(process.returncode) is int, "ACTUAL_INTEGER_EXTERNAL_EXIT_REQUIRED")
            model_receipt = paths["output"] / "receipt.json"
            external = {"status": "COMPLETED_EXTERNAL_PROCESS" if process.returncode == 0 else "FAILED_EXTERNAL_PROCESS",
                "returncode": process.returncode, "unit_id": uid, "protocol_lock_sha256": lock_sha,
                "model_receipt_sha256": sha(model_receipt) if model_receipt.is_file() else None,
                "walltime_seconds": time.time() - began}
            write(paths["receipt"], external)
            receipt = verify_completed(unit, external, lock_sha)
            completed[uid] = external
            public = {**receipt, "external_returncode": 0, "model_receipt_sha256": external["model_receipt_sha256"]}
            public_guard(public)
            write(paths["public"], public)
            publish([relative(paths["public"])], paths["publication"], "research: record completed C-v1 head fit " + uid)
            verify_publication(paths["publication"], exact_paths=[relative(paths["public"])])
            published.add(uid)
            _progress("SOURCE_HEAD_UNIT_COMPLETE_AND_PUBLISHED", completed, published, started, unit=uid)
        require(len(completed) == len(published) == len(started) == 24, "ALL_24_REAL_EXITS_AND_PUBLICATIONS_REQUIRED")
        checked_formal(lock_sha)
        for unit in lock["units"]:
            paths = unit_paths(unit)
            require(read(paths["receipt"]) == completed[unit["unit_id"]], "EXTERNAL_RECEIPT_CHANGED")
            verify_completed(unit, completed[unit["unit_id"]], lock_sha)
            verify_publication(paths["publication"], exact_paths=[relative(paths["public"])])
        barrier = PUBLIC / "TRAINING_COMPLETION.json"
        write(barrier, {"status": "ALL_24_SOURCE_HEAD_FITS_COMPLETED_AND_PUBLISHED_BEFORE_UNIFORM_SCORING",
            "completed": 24, "failed": 0, "not_started": 0, "protocol_lock_sha256": lock_sha,
            "inner_evaluations": 0, "outer_evaluations": 0})
        publish([relative(barrier)], PRIVATE / "publication/barrier.json", "research: seal all 24 C-v1 head fits before uniform scoring")
        verify_publication(PRIVATE / "publication/barrier.json", exact_paths=[relative(barrier)])
        final = _finalizer().finalize(lock, private_root=PRIVATE, public_root=PUBLIC)
        require(len(final["public_paths"]) == len(lock["final_public_paths"]) and
            set(final["public_paths"]) == set(lock["final_public_paths"]), "EXACT_FROZEN_FINAL_PUBLIC_PATHS_REQUIRED")
        final_publication = publish(final["public_paths"], PRIVATE / "publication/final.json",
            "research: publish matched C-v1 frozen-encoder head controls")
        checked_formal(lock_sha)
        done = {"status": "COMPLETE_24_SOURCE_HEAD_FITS_AND_UNIFORM_SCORING_STOP", "completed": 24, "failed": 0,
            "not_started": 0, "protocol_lock_sha256": lock_sha, "final_publication_commit": final_publication["commit"],
            "debug_optimizer_updates": 0, "new_backbones": 0, "inner_evaluations": 0, "outer_evaluations": 0}
        write(PRIVATE / "PIPELINE_DONE.json", done)
        _progress(done["status"], completed, published, started)
        return done
    except BaseException as error:
        state = _progress("STOPPED_SOURCE_HEAD_PIPELINE_NO_AUTOMATIC_RETRY", completed, published, started,
                          unit=started[-1] if started else None)
        cost = None
        if started:
            path = PRIVATE / "units" / started[-1] / "attempt.json"
            if path.is_file():
                cost = read(path)
        write(PRIVATE / "PIPELINE_FAILED.json", {**state, "protocol_lock_sha256": lock_sha,
            "actual_last_unit_cost": cost, "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-read", "publish-read", "qualify", "prepare-formal", "publish-formal", "pipeline", "worker"))
    parser.add_argument("--lock-sha")
    parser.add_argument("--unit")
    args = parser.parse_args()
    if args.action in ("pipeline", "worker"):
        require(bool(args.lock_sha), "EXPLICIT_FORMAL_LOCK_SHA_REQUIRED")
    if args.action == "worker":
        require(bool(args.unit), "EXPLICIT_REGISTERED_UNIT_REQUIRED")
        worker(args.unit, args.lock_sha)
    elif args.action == "pipeline":
        pipeline(args.lock_sha)
    else:
        {"prepare-read": prepare_read, "publish-read": publish_read, "qualify": qualify,
         "prepare-formal": prepare_formal, "publish-formal": publish_formal}[args.action]()


if __name__ == "__main__":
    main()
