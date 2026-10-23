"""One frozen descriptive pass over already scored scalar risks; stdlib only.

No dataset/array/checkpoint reader or model/scorer is imported. A published new
execution lock is required before the private scalar record JSON is decoded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "scripts.autonomous_research_20261020"
from . import native_same_cell_risk as analysis

STAGE = "native_same_cell_risk_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020" / STAGE
REPORT = ROOT / "report/autonomous_research_20261020" / STAGE
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / STAGE
OLD_PUBLIC = ROOT / "results/autonomous_research_20261020/native_curve_information_probe_v1"
OLD_PRIVATE = ROOT / ".cache/autonomous_research_20261020/native_curve_information_probe_v1/P0"
BRANCH = "codex/autonomous-research-20261020"
REMOTE = "https://github.com/fallenplum/PCSA.git"
META = {
    "old_lock": (OLD_PUBLIC / "EXECUTION_LOCK.json", "cb6dbeed89afabdaa912b90559fcfb03446af76e798a162a7863ae34e02b04de"),
    "source_completion": (OLD_PUBLIC / "P0/SOURCE_COMPLETION.json", "b1a5ac88f393f71f1c0e74274e1ff3cd63f4b22fb27d17694d3cafb8f692c5b9"),
    "old_gate": (OLD_PUBLIC / "P0/GATE_DECISION.json", "d9fa4d2e5ce4fb9494a6b298901a584fc9dbce1831e55802e439c2fbd5b19b0c"),
    "old_done": (OLD_PRIVATE / "FINALIZATION_DONE.json", "ae789fc2840120cd5100144672747547fd1aba8bffdb31aedf4d506aecedf3ee"),
    "old_exit": (OLD_PRIVATE / "FINALIZATION_EXECUTION_RECEIPT.json", "8b51a9867b779dc694bf65114b0751746803cf4e6066996ea2c859178071d351"),
    "source_publication": (OLD_PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json", "7f47ea7176d250ee0a8cce16ce2b0ad030d43fe77fe5ab064324bd46728ec72c"),
    "gate_publication": (OLD_PRIVATE / "GATE_DECISION_PUBLICATION.json", "a7665e2c5ad3969cc83e1c4e4ba5d33f0a5b9227e278659b94cf4cf1df32c9b7"),
    "old_closeout": (OLD_PRIVATE / "CLOSEOUT.json", "02bdf380fa7a7ad5d1593432a6809e7229bb1eaa14676b34f128ad1fa2b2f9d0"),
}
RISK_PATH = OLD_PRIVATE / "HELD_CELL_RECORDS.json"
RISK_SHA = "be34540f00573f8d063914376274e79e1c8bb2fc5636565b07bc650d04cf8784"
BOUND_PATHS = (
    "scripts/autonomous_research_20261020/native_same_cell_risk.py",
    "scripts/autonomous_research_20261020/run_native_same_cell_risk.py",
    "scripts/autonomous_research_20261020/check_native_same_cell_risk.py",
    "tests/test_native_same_cell_risk.py",
    "tests/test_native_same_cell_risk_guard.py",
    "report/autonomous_research_20261020/native_same_cell_risk_v1/PROTOCOL.md",
    "report/autonomous_research_20261020/native_same_cell_risk_v1/STATIC_REVIEW.md",
    "results/autonomous_research_20261020/native_same_cell_risk_v1/ENGINEERING_ACCEPTANCE.json",
)


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(body):
    return hashlib.sha256(body).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    result = subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=ROOT,
                            check=True, capture_output=True)
    return result.stdout


def metadata_chain():
    """Explicit allowlist, hashes before metadata decode; never risk records."""
    rows = {}
    for key, (path, expected) in META.items():
        body = path.read_bytes()
        need(digest(body) == expected, "UPSTREAM_METADATA_CHANGED_" + key)
        rows[key] = json.loads(body)
    done, ended = rows["old_done"], rows["old_exit"]
    need(done["status"] == "COMPLETE" and done["phase"] == "P0" and
         done["private_cell_records_sha256"] == RISK_SHA and
         done["lock_sha256"] == META["old_lock"][1] and
         done["source_barrier_sha256"] == META["source_completion"][1], "OLD_COMPLETION_CHAIN_REQUIRED")
    need(ended["exit_code"] == 0 and ended["status"] == "COMPLETE_EXIT_0" and
         ended["finalization_done_sha256"] == META["old_done"][1] and
         ended["gate_sha256"] == META["old_gate"][1], "ACTUAL_PRIOR_FINALIZER_EXIT_REQUIRED")
    source, decision = rows["source_publication"], rows["gate_publication"]
    need(source["status"] == decision["status"] == "REMOTE_VERIFIED" and
         source["sha256"] == META["source_completion"][1] and
         decision["sha256"] == META["old_gate"][1] and
         source["remote_head"] == "268fef46517c3152c0cd83c42015af6e9cc594bd" and
         decision["remote_head"] == "1d226bb9f7f00e60025867864e3a7ec6b054ebd9" and
         decision["P1_authorized"] is False, "BOUND_PRIOR_PUBLICATIONS_REQUIRED")
    closeout = rows["old_closeout"]
    need(closeout["status"] == "COMPLETE_P0_STOP_PUBLISHED" and
         closeout["gate_status"] == "STOP_NATIVE_CURVE_INFORMATION_P0" and
         closeout["P1"]["started"] == 0, "OLD_STOP_REMAINS_IMMUTABLE")
    return rows


def production_matrix(records, folds):
    """Metadata-only production scope additional to pure arithmetic checks."""
    need(len(folds) == 32 and len(records) == 192, "EXACT_32_FOLD_192_RECORD_SCOPE_REQUIRED")
    by_task = {}
    for fold in folds:
        by_task.setdefault(fold["task"], []).append(fold)
    need(len(by_task) == 4 and all(len(value) == 8 for value in by_task.values()) and
         len({f["held_domain"] for f in folds}) == 10, "EXACT_FOUR_TASK_TEN_DOMAIN_SCOPE_REQUIRED")
    lookup = {fold["fold_id"]: fold for fold in folds}
    need(len(lookup) == 32, "DUPLICATE_FOLD")
    units = set()
    for row in records:
        need(row.get("fold_id") in lookup and
             row.get("task") == lookup[row["fold_id"]]["task"] and
             row.get("held_domain") == lookup[row["fold_id"]]["held_domain"] and
             row.get("group") in {"H", "H_STRONG", "RIDGE", "Z", "C", "F"} and
             row.get("seed") == (None if row.get("group") == "RIDGE" else 42),
             "PRODUCTION_RECORD_IDENTITY_CHANGED")
        units.add((row["fold_id"], row["group"]))
    need(len(units) == 192, "DUPLICATE_PRODUCTION_RECORD")


def validate_publication(lock, proof, *, head, committed_blobs):
    """Pure seam: verification is executed before the sole risk decode."""
    lock_path = PUBLIC.relative_to(ROOT).as_posix() + "/EXECUTION_LOCK.json"
    expected = dict(lock["bound_paths_sha256"])
    expected[lock_path] = sha(PUBLIC / "EXECUTION_LOCK.json")
    need(proof.get("status") == "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED" and
         proof.get("actual_publisher_exit_code") == 0 and
         proof.get("commit") == proof.get("remote_ref_sha") == head and
         proof.get("branch") == BRANCH and proof.get("remote") == REMOTE,
         "NEW_LOCK_ACTUAL_PUBLISHED_EXIT_AND_REF_REQUIRED")
    need({row["path"]: row["sha256"] for row in proof.get("files", [])} == expected and
         committed_blobs == expected, "NEW_LOCK_EXACT_PUBLISHED_BLOBS_REQUIRED")


def plan():
    need(git("branch", "--show-current").decode().strip() == BRANCH, "WRONG_BRANCH")
    need(not git("diff", "--cached", "--name-only").strip(), "STAGED_CHANGE_PRESENT")
    rows = metadata_chain()
    # Opaque bytes ONLY, not JSON decoding, before this stage's publication.
    need(sha(RISK_PATH) == RISK_SHA, "PRIOR_SCALAR_RISK_BYTE_HASH_CHANGED")
    acceptance = read_json(ROOT / BOUND_PATHS[-1])
    need(acceptance["status"] == "PASSED_SYNTHETIC_ONLY" and acceptance["exit_code"] == 0 and
         acceptance["real_risk_json_decodes"] == acceptance["optimizer_updates"] == 0,
         "ACTUAL_NEW_ENGINEERING_ACCEPTANCE_REQUIRED")
    lock = {
        "schema": "NATIVE_SAME_CELL_RISK_LOCK_V1", "status": "FROZEN_BEFORE_SCALAR_RISK_JSON_DECODE",
        "stage": STAGE, "branch": BRANCH, "remote": REMOTE,
        "parent_head": git("rev-parse", "HEAD").decode().strip(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_metadata_sha256": {key: value[1] for key, value in META.items()},
        "private_scalar_risks_sha256": RISK_SHA,
        "bound_paths_sha256": {path: sha(ROOT / path) for path in BOUND_PATHS},
        "folds": rows["old_lock"]["folds"],
        "contract": {
            "candidate": "F", "controls": ["H_STRONG", "Z", "C"], "background_control": "RIDGE",
            "seed": 42, "folds": 32, "records": 192,
            "window_pairs": [["near_100_150", later] for later in
                             ("full", "100_500", "500_5000", "tau400")],
            "aggregation": "equal_battery_within_fold_then_equal_fold_within_task_then_equal_task",
            "same_pair_intersection": True, "sign_tolerance": 0,
            "numerical_relative_tolerance": 1e-12, "numerical_absolute_tolerance": 1e-12,
            "shape": "own_window_mse_minus_bias_squared_only_support_ge_2_not_tau400",
            "conditional_probability": "macro_joint_near_improve_later_worsen_divided_by_macro_near_improve",
            "confidence_intervals_or_pvalues": False,
            "new_fit_count": 0, "new_optimizer_updates": 0,
            "new_target_prediction_mask_array_decodes": 0, "new_target_based_scores": 0,
            "new_original_inner_outer_evaluations": 0,
            "P0_stop_unchanged": True, "P1_authorized": False,
        },
        "plan_access": {"metadata_json_decodes": len(META), "opaque_private_scalar_file_hash_reads": 1,
                        "private_scalar_risk_json_decodes": 0},
        "interpretation": "retrospective_risk_description_on_previously_exposed_source_OOF_only_no_causal_or_new_model_claim",
    }
    write_new(PUBLIC / "EXECUTION_LOCK.json", lock)
    print(json.dumps({"status": lock["status"], "lock_sha256": sha(PUBLIC / "EXECUTION_LOCK.json"),
                      "risk_json_decodes": 0}))


def run():
    lock = read_json(PUBLIC / "EXECUTION_LOCK.json")
    need(lock["status"] == "FROZEN_BEFORE_SCALAR_RISK_JSON_DECODE", "NEW_LOCK_REQUIRED")
    need(git("branch", "--show-current").decode().strip() == BRANCH and
         not git("diff", "--name-only").strip() and
         not git("diff", "--cached", "--name-only").strip(), "CLEAN_FROZEN_BRANCH_REQUIRED")
    for path, expected in lock["bound_paths_sha256"].items():
        need(sha(ROOT / path) == expected, "FROZEN_SOURCE_CHANGED")
    proof = read_json(PRIVATE / "LOCK_PUBLICATION_RECEIPT.json")
    head = git("rev-parse", "HEAD").decode().strip()
    expected_paths = list(lock["bound_paths_sha256"]) + [PUBLIC.relative_to(ROOT).as_posix() + "/EXECUTION_LOCK.json"]
    blobs = {path: digest(git("show", head + ":" + path)) for path in expected_paths}
    validate_publication(lock, proof, head=head, committed_blobs=blobs)
    old = metadata_chain()
    need(lock["upstream_metadata_sha256"] == {key: value[1] for key, value in META.items()} and
         lock["folds"] == old["old_lock"]["folds"], "UPSTREAM_BINDING_CHANGED")
    write_new(PRIVATE / "EXECUTION_CLAIM.json", {
        "status": "CLAIMED_ONE_SHOT_NO_AUTO_RETRY", "lock_sha256": sha(PUBLIC / "EXECUTION_LOCK.json"),
        "published_lock_commit": head, "started_utc": datetime.now(timezone.utc).isoformat()})
    # The only private risk decode, after all publication/chain/source guards.
    body = RISK_PATH.read_bytes()
    need(digest(body) == lock["private_scalar_risks_sha256"] == RISK_SHA, "SCALAR_RISK_BYTES_CHANGED")
    records = json.loads(body)
    production_matrix(records, lock["folds"])
    public, events = analysis.analyze(records, lock["folds"])
    need("battery_id" not in json.dumps(public), "PRIVATE_ID_FIELD_IN_PUBLIC_AGGREGATES")
    public["stage"] = STAGE
    public["execution_lock_sha256"] = sha(PUBLIC / "EXECUTION_LOCK.json")
    write_new(PRIVATE / "PAIRED_EVENTS.json", events)
    write_new(PUBLIC / "AGGREGATES.json", public)
    done = {
        "status": "COMPLETE_RISK_ONLY_DESCRIPTIVE_PASS", "ended_utc": datetime.now(timezone.utc).isoformat(),
        "execution_lock_sha256": sha(PUBLIC / "EXECUTION_LOCK.json"), "lock_commit": head,
        "aggregate_sha256": sha(PUBLIC / "AGGREGATES.json"),
        "private_events_sha256": sha(PRIVATE / "PAIRED_EVENTS.json"),
        "private_scalar_risk_sha256": RISK_SHA,
        "counts": {"scalar_risk_json_decodes": 1, "input_records": len(records),
                   "metadata_json_decodes": len(META), "private_events": len(events),
                   "model_forwards": 0, "target_prediction_mask_array_decodes": 0,
                   "weight_deserializations": 0, "new_target_based_scores": 0,
                   "new_fits": 0, "optimizer_updates": 0, "original_inner_outer_evaluations": 0},
        "old_P0_stop_unchanged": True, "P1_authorized": False,
    }
    write_new(PRIVATE / "DONE.json", done)
    print(json.dumps({"status": done["status"], "counts": done["counts"],
                      "aggregate_sha256": done["aggregate_sha256"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "run"))
    args = parser.parse_args()
    (plan if args.mode == "plan" else run)()
