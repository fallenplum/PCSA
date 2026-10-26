"""Bounded C-v1 source-validation Oracle audit; no neural training or torch."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = "efbde2017fa827fd63446a8b3bc8582f257277f6"
BRANCH = "codex/query-objective-head-audit-20261027"
SOURCE_ROOT = ROOT.parent / "_n36_mechanism_attribution_worktree"
NAME = "query_objective_audit_20261027"
PUBLIC = ROOT / "results" / NAME
PRIVATE = ROOT / ".cache" / NAME
LOCK = ROOT / "configs" / NAME / "execution_lock.json"
PROTOCOL = ROOT / "research" / NAME / "PROTOCOL.md"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407)
PREFIX = "autonomous_research_20261020/"
OBJECTIVES = {"MSE": "baselines", "L1": "c_v1_l1_baseline_v1"}
VAL_FILE = "selected_source_val_predictions_labels_masks.npz"
TRAIN_FILE = "selected_source_train_predictions_labels_masks.npz"
TRAIN_KEYS = ("original_target_mask", "ids", "domains", "query_positions")
OLD_LOCK_SHA = "488bb6e304fe26d88ffda3ada9aa828f3848f80f78e279c9084f064d9bcb2a54"
L1_LOCK_SHA = "b3f1f81103ebb52953cd5c1ba741e700818f26e98cad5bc875789853c9f27dc7"
STATUS = "FROZEN_SOURCE_ONLY_ORACLE_ZERO_NEURAL_TRAINING"


def require(value, why):
    if not value:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def git(*args):
    p = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
        "-c", "http.sslBackend=schannel", "-c", "http.sslVersion=tlsv1.2", *args], cwd=ROOT,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), capture_output=True, check=False)
    require(p.returncode == 0, "GIT_READ_FAILED")
    return p.stdout


def code_files():
    return ["scripts/query_objective_audit_20261027/__init__.py",
            "scripts/query_objective_audit_20261027/oracle.py",
            "scripts/query_objective_audit_20261027/analysis.py",
            "scripts/query_objective_audit_20261027/run.py",
            "tests/test_query_objective_oracle.py",
            "tests/test_query_objective_audit_guards.py",
            "scripts/finalize_autonomous_capacity_baselines.py",
            "results/query_objective_audit_20261027/ENGINEERING_ACCEPTANCE.json",
            "research/query_objective_audit_20261027/PROTOCOL.md"]


def prepare():
    require(not LOCK.exists(), "EXECUTION_LOCK_ALREADY_EXISTS")
    require(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    require(git("rev-parse", "HEAD").decode().strip() == BASE, "EXPECTED_BASE_COMMIT_REQUIRED")
    old = SOURCE_ROOT / "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
    l1 = SOURCE_ROOT / ("results/" + PREFIX + "c_v1_l1_baseline_v1/EXECUTION_LOCK.json")
    require(sha(old) == OLD_LOCK_SHA and sha(l1) == L1_LOCK_SHA, "OLD_SOURCE_LOCK_CHANGED")
    old_values, l1_values = read(old), read(l1)
    require({k: v for k, v in old_values["training_contract"].items() if k != "loss"} ==
            {k: v for k, v in l1_values["training_contract"].items() if k != "loss"}, "TRAINING_PATH_NOT_MATCHED")
    require(old_values["training_contract"]["loss"] == "masked_query_MSE_encoded" and
            l1_values["training_contract"]["loss"] == "masked_query_L1_encoded", "ONLY_LOSS_CONTRAST_REQUIRED")
    completion_paths = {a: "results/" + PREFIX + folder + "/SOURCE_COMPLETION.json"
                        for a, folder in OBJECTIVES.items()}
    completions = {a: read(SOURCE_ROOT / p) for a, p in completion_paths.items()}
    require(all(c["status"] == "COMPLETE_SOURCE_ONLY_STOP" for c in completions.values()), "SOURCE_COMPLETION_REQUIRED")
    require(completions["MSE"]["lock_sha256"] == OLD_LOCK_SHA and completions["L1"]["lock_sha256"] == L1_LOCK_SHA,
            "SOURCE_COMPLETION_LOCK_CHANGED")
    entries, training = [], []
    public_evidence = {p: sha(SOURCE_ROOT / p) for p in completion_paths.values()}
    for task in TASKS:
        count = next(t["val"]["count"] for t in old_values["tasks"] if t["name"] == task)
        train_count = next(t["train"]["count"] for t in old_values["tasks"] if t["name"] == task)
        for seed in SEEDS:
            pair = {}
            for objective, folder in OBJECTIVES.items():
                unit = f"{task}__BS_MLP__seed{seed}"
                receipt_rel = "results/" + PREFIX + folder + "/" + unit + "/source_receipt.json"
                receipt = read(SOURCE_ROOT / receipt_rel)
                receipt_sha = sha(SOURCE_ROOT / receipt_rel)
                require(receipt["status"] == "COMPLETE" and receipt["unit_id"] == unit and
                        receipt["task"] == task and receipt["seed"] == seed and receipt["arm"] == "BS_MLP" and
                        receipt["trainable_parameters"] == 29440, "SOURCE_RECEIPT_IDENTITY_CHANGED")
                require(receipt["lock_sha256"] == (OLD_LOCK_SHA if objective == "MSE" else L1_LOCK_SHA), "RECEIPT_LOCK_CHANGED")
                if objective == "L1":
                    require(receipt["loss"] == "masked_query_L1_encoded", "L1_RECEIPT_LOSS_CHANGED")
                require(completions[objective]["source_receipt_sha256"][unit] == receipt_sha,
                        "SOURCE_RECEIPT_NOT_IN_COMPLETION")
                relative = ".cache/" + PREFIX + folder + "/" + unit + "/" + VAL_FILE
                require(sha(SOURCE_ROOT / relative) == receipt["private_artifact_sha256"][VAL_FILE], "VALIDATION_PACK_HASH_CHANGED")
                public_evidence[receipt_rel] = receipt_sha
                entry = {"objective": objective, "task": task, "seed": seed, "unit_id": unit,
                         "pack_relative": relative, "sha256": sha(SOURCE_ROOT / relative), "count": count,
                         "expected_grid": old_values["query_positions"],
                         "reference_summary": receipt["source_validation"],
                         "initial_state_sha256": receipt["initial_state_sha256"]}
                entries.append(entry)
                pair[objective] = entry
                if objective == "MSE" and seed == 42:
                    relative_train = ".cache/" + PREFIX + folder + "/" + unit + "/" + TRAIN_FILE
                    expected_train = receipt["private_artifact_sha256"][TRAIN_FILE]
                    require(sha(SOURCE_ROOT / relative_train) == expected_train, "TRAIN_SUPPORT_PACK_HASH_CHANGED")
                    training.append({"task": task, "pack_relative": relative_train,
                        "sha256": expected_train, "count": train_count,
                        "expected_grid": old_values["query_positions"],
                        "decoded_fields": ["original_target_mask", "ids", "domains", "query_positions"]})
            require(pair["MSE"]["initial_state_sha256"] == pair["L1"]["initial_state_sha256"], "MATCHED_INITIALIZATION_REQUIRED")
    hashes = {p: sha(ROOT / p) for p in code_files()}
    acceptance = read(PUBLIC / "ENGINEERING_ACCEPTANCE.json")
    require(acceptance["actual_process_returncode"] == 0 and acceptance["failures"] == 0,
            "SYNTHETIC_ACCEPTANCE_REQUIRED")
    for path, expected in acceptance["tested_files_sha256"].items():
        require(sha(ROOT / path) == expected, "ACCEPTED_ORACLE_OR_TEST_CHANGED")
    lock = {"status": STATUS, "base_commit": BASE, "branch": BRANCH,
        "source_alias": "RETAINED_C_V1_EXPERIMENT", "source_locks": {"MSE": OLD_LOCK_SHA, "L1": L1_LOCK_SHA},
        "source_public_evidence": public_evidence, "entries": entries, "training_support_entries": training,
        "source_code_sha256": hashes, "new_neural_fits": 0, "optimizer_updates": 0,
        "environment": {"python": sys.version, "numpy": importlib.metadata.version("numpy"), "blas_threads": 1},
        "model_forwards": 0, "inner_evaluations": 0, "outer_evaluations": 0,
        "oracle_linear_solves": "count_separately_offline_future_label_based_not_neural_training",
        "context": 100, "horizon": 5000, "query_count": 128,
        "query_target_indices": "numpy_float64_linspace_100_4999_128_rint_nearest_even",
        "query_inference_grid": "exact_saved_float32_positions",
        "scoring_support": "original_mask_and_native_target_gt_0.01_and_index_ge_100",
        "read_scope": "16_saved_source_val_nine_fields_plus_4_source_train_support_four_fields_only",
        "head_training": "NOT_STARTED_PENDING_MECHANISM_EVIDENCE", "walltime_created_unix": time.time()}
    write(LOCK, lock)
    write(PRIVATE / "PREPARATION.json", {"status": "PREPARED_OPAQUE_HASH_ONLY_NO_ARRAY_DECODING",
        "lock_sha256": sha(LOCK), "validation_packs": 16, "train_support_packs": 4,
        "source_root_private": str(SOURCE_ROOT.resolve()),
        "new_neural_fits": 0, "numpy_array_decodings": 0, "optimizer_updates": 0})
    print(json.dumps({"status": "PREPARED", "lock_sha256": sha(LOCK), "source_val_packs": 16, "train_support_packs": 4}))


def support_counts(entries):
    import numpy as np
    rows, domains_out, dense_rows, identity = [], [], [], []
    indices = np.rint(np.linspace(100, 4999, 128, dtype=np.float64)).astype(np.int64)
    for item in entries:
        require(tuple(item["decoded_fields"]) == TRAIN_KEYS, "EXACT_TRAIN_MASK_FIELD_ALLOWLIST_REQUIRED")
        path = SOURCE_ROOT / item["pack_relative"]
        require(sha(path) == item["sha256"], "TRAIN_MASK_PACK_CHANGED")
        with np.load(path, allow_pickle=False) as archive:
            values = {key: archive[key] for key in item["decoded_fields"]}
        mask = values["original_target_mask"]
        require(mask.dtype == bool and mask.shape == (item["count"], 5000), "TRAIN_SUPPORT_SHAPE_CHANGED")
        require(values["ids"].shape == values["domains"].shape == (item["count"],), "TRAIN_IDENTITY_SHAPE_CHANGED")
        require(len(set(values["ids"].astype(str))) == item["count"], "DUPLICATE_TRAIN_IDENTITY")
        require(np.array_equal(values["query_positions"], np.asarray(item["expected_grid"], dtype=np.float32)), "TRAIN_QUERY_GRID_CHANGED")
        dense_count = mask[:, 100:].sum(0)
        for offset, count in enumerate(dense_count):
            dense_rows.append({"task": item["task"], "record_index": offset + 100,
                "train_batteries": item["count"], "supported_train_batteries": int(count)})
        for j, coordinate in enumerate(indices):
            interval = mask[:, coordinate:indices[j + 1] + 1].all(axis=1) if j < 127 else None
            row = {"task": item["task"], "node": j, "label_record_index": int(coordinate),
                   "inference_position": float(values["query_positions"][j]),
                   "train_batteries": item["count"], "train_supported": int(mask[:, coordinate].sum()),
                   "joint_next_node_supported": int((mask[:, coordinate] & mask[:, indices[j + 1]]).sum()) if j < 127 else None,
                   "continuous_next_interval_supported": int(interval.sum()) if interval is not None else None}
            rows.append(row)
            for domain in sorted(set(values["domains"].astype(str))):
                selected = values["domains"].astype(str) == domain
                domains_out.append({**row, "domain": domain, "train_batteries": int(selected.sum()),
                    "train_supported": int(mask[selected, coordinate].sum()),
                    "joint_next_node_supported": int((mask[selected, coordinate] & mask[selected, indices[j + 1]]).sum()) if j < 127 else None,
                    "continuous_next_interval_supported": int(interval[selected].sum()) if interval is not None else None})
        identity.append({"task": item["task"], "registered_train_batteries": item["count"],
            "zero_support_query_nodes": int((mask[:, indices].sum(0) == 0).sum()),
            "future_records_without_training_support": int((dense_count == 0).sum()),
            "total_original_future_supervision_points": int(mask[:, 100:].sum()),
            "decoded_fields": item["decoded_fields"], "pack_sha256": item["sha256"]})
    return {"node_rows": rows, "domain_node_rows": domains_out, "dense_rows": dense_rows, "audit": identity}


def validate_matrix(lock):
    entries, training = lock["entries"], lock["training_support_entries"]
    expected = {(objective, task, seed) for objective in OBJECTIVES for task in TASKS for seed in SEEDS}
    require(len(entries) == 16 and {(e["objective"], e["task"], e["seed"]) for e in entries} == expected,
            "EXACT_SIXTEEN_VALIDATION_ROLES_REQUIRED")
    require(len(training) == 4 and {e["task"] for e in training} == set(TASKS), "EXACT_FOUR_TRAIN_SUPPORT_ROLES_REQUIRED")
    for e in entries:
        unit = f"{e['task']}__BS_MLP__seed{e['seed']}"
        relative = ".cache/" + PREFIX + OBJECTIVES[e["objective"]] + "/" + unit + "/" + VAL_FILE
        require(e["unit_id"] == unit and e["pack_relative"] == relative, "VALIDATION_ROLE_PATH_CHANGED")
    for e in training:
        relative = ".cache/" + PREFIX + "baselines/" + e["task"] + "__BS_MLP__seed42/" + TRAIN_FILE
        require(e["pack_relative"] == relative and tuple(e["decoded_fields"]) == TRAIN_KEYS,
                "TRAIN_SUPPORT_ROLE_OR_ALLOWLIST_CHANGED")


def csvwrite(path, rows):
    require(bool(rows), "EMPTY_PUBLIC_TABLE")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def public_guard(value):
    sensitive = {"battery_id", "battery_ids", "file_name", "ids", "prediction", "target",
                 "prediction_native", "target_native", "mask", "queries", "node_values_native",
                 "original_target_mask", "anchor_encoded", "evaluation_mask", "requested_score_mask",
                 "oracle_coefficients"}
    if isinstance(value, dict):
        require(not sensitive.intersection(value), "PRIVATE_PAYLOAD_IN_PUBLIC_OUTPUT")
        for item in value.values():
            public_guard(item)
    elif isinstance(value, list):
        for item in value:
            public_guard(item)
    elif isinstance(value, str):
        require(not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|(?:^|[\s\"'])/(?:home|Users|mnt|tmp|root)/", value),
                "PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_OUTPUT")
        require(not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----", value),
                "CREDENTIAL_IN_PUBLIC_OUTPUT")
    else:
        require(value is None or isinstance(value, (int, float, bool)), "NONSCALAR_OBJECT_IN_PUBLIC_OUTPUT")


def run(expected_sha, published_commit):
    require(sha(LOCK) == expected_sha, "EXECUTION_LOCK_SHA_REQUIRED")
    lock = read(LOCK)
    require(lock["status"] == STATUS and lock["branch"] == BRANCH, "SOURCE_ONLY_LOCK_REQUIRED")
    require(lock["environment"] == {"python": sys.version, "numpy": importlib.metadata.version("numpy"), "blas_threads": 1}, "NUMERICAL_ENVIRONMENT_CHANGED")
    require(set(lock["source_code_sha256"]) == set(code_files()), "EXACT_ANALYSIS_CODE_SET_REQUIRED")
    for path, digest in lock["source_code_sha256"].items():
        require(sha(ROOT / path) == digest, "FROZEN_ANALYSIS_CODE_CHANGED")
        require(git("show", published_commit + ":" + path) == (ROOT / path).read_bytes(), "ANALYSIS_CODE_NOT_IN_PUBLISHED_COMMIT")
    require(git("show", published_commit + ":" + LOCK.relative_to(ROOT).as_posix()) == LOCK.read_bytes(), "LOCK_NOT_IN_PUBLISHED_COMMIT")
    git("merge-base", "--is-ancestor", published_commit, "HEAD")
    publication = read(PRIVATE / "CODE_PUBLICATION.json")
    require(publication["status"] == "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED" and
            publication["commit"] == publication["remote_ref_sha"] == published_commit,
            "ACTUAL_REMOTE_PUBLICATION_RECEIPT_REQUIRED")
    remote_reply = git("ls-remote", "--heads", "https://github.com/fallenplum/PCSA.git", "refs/heads/" + BRANCH).decode().split()
    require(len(remote_reply) == 2 and remote_reply[0] == published_commit, "PUBLISHED_REMOTE_SHA_REQUIRED_BEFORE_DECODE")
    validate_matrix(lock)
    require(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    require(not (PRIVATE / "CLAIM.json").exists(), "ANALYSIS_ALREADY_ATTEMPTED_NO_AUTOMATIC_RETRY")
    write(PRIVATE / "CLAIM.json", {"status": "SOURCE_ONLY_ORACLE_AUDIT_CLAIMED", "lock_sha256": expected_sha,
        "published_code_commit": published_commit, "pid": os.getpid()})
    started = time.time()
    try:
        for path, digest in lock["source_public_evidence"].items():
            require(sha(SOURCE_ROOT / path) == digest, "OLD_PUBLIC_EVIDENCE_CHANGED")
        support = support_counts(lock["training_support_entries"])
        from scripts.query_objective_audit_20261027.analysis import analyze
        output = analyze(lock["entries"], SOURCE_ROOT, PRIVATE)
        require(set(output) == {"results", "tables"}, "ANALYZER_RETURN_SCHEMA_CHANGED")
        result = {**output["results"], "status": "COMPLETE_SOURCE_ONLY_ORACLE_AUDIT_NO_NEW_TRAINING",
            "protocol_lock_sha256": expected_sha, "published_code_commit": published_commit,
            "training_support_audit": support["audit"], "new_neural_fits": 0,
            "optimizer_updates": 0, "model_forwards": 0, "inner_evaluations": 0, "outer_evaluations": 0,
            "old_fits_reused": {"MSE": 8, "L1": 8}, "head_training_started": False,
            "walltime_seconds": time.time() - started}
        windows = {}
        for row in output["tables"]["DOMAINS.csv"]:
            if row["method"] in ("LS_ORACLE", "SAMPLED_ORACLE"):
                key = (row["task"], row["domain"], row["horizon"])
                windows.setdefault(key, {})[row["method"]] = row
        coverage = []
        for (task, domain, horizon), pair in windows.items():
            full, sampled = pair["LS_ORACLE"], pair["SAMPLED_ORACLE"]
            require(sampled["points"] <= full["points"], "SAMPLED_COVERAGE_EXCEEDS_ORIGINAL_SUPPORT")
            coverage.append({"task": task, "domain": domain, "horizon": horizon,
                "registered_batteries": full["registered_batteries"], "original_points": full["points"],
                "sampled_points": sampled["points"], "point_coverage": sampled["points"] / full["points"] if full["points"] else None,
                "original_supported_batteries": full["batteries"], "sampled_supported_batteries": sampled["batteries"],
                "zero_sample_coverage_batteries": sampled["unsupported_batteries"]})
        tables = dict(output["tables"], SAMPLE_WINDOW_COVERAGE=coverage,
                      TRAIN_NODE_SUPPORT=support["node_rows"], TRAIN_DOMAIN_NODE_SUPPORT=support["domain_node_rows"],
                      TRAIN_DENSE_SUPPORT=support["dense_rows"])
        public_guard(result)
        paths = []
        for name, rows in tables.items():
            stem = name[:-4] if name.endswith(".csv") else name
            require(stem.replace("_", "").isalnum(), "UNSAFE_TABLE_NAME")
            public_guard(rows)
            path = PUBLIC / (stem + ".csv")
            csvwrite(path, rows)
            paths.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)})
        result["tables"] = paths
        write(PUBLIC / "RESULTS.json", result)
        done = {"status": result["status"], "lock_sha256": expected_sha,
            "result_sha256": sha(PUBLIC / "RESULTS.json"), "tables": paths,
            "new_neural_fits": 0, "optimizer_updates": 0, "model_forwards": 0,
            "inner_evaluations": 0, "outer_evaluations": 0, "walltime_seconds": time.time() - started}
        write(PRIVATE / "DONE.json", done)
        write(PUBLIC / "COMPLETION.json", done)
        print(json.dumps(done))
    except BaseException as error:
        write(PRIVATE / "FAILED.json", {"status": "FAILED_NO_AUTOMATIC_RETRY", "error": str(error),
            "error_type": type(error).__name__, "traceback": traceback.format_exc(),
            "new_neural_fits": 0, "optimizer_updates": 0, "walltime_seconds": time.time() - started})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--lock-sha")
    parser.add_argument("--published-commit")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        require(bool(args.lock_sha and args.published_commit), "EXPLICIT_LOCK_AND_PUBLICATION_IDENTITY_REQUIRED")
        run(args.lock_sha, args.published_commit)
