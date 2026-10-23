"""Independent weighted reaggregation of NEW saved scalar pair events.

Does not import the analysis module or reopen original risk/array/label files.
This checks event-to-summary arithmetic, not the original target-based scoring.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "results/autonomous_research_20261020/native_same_cell_risk_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/native_same_cell_risk_v1"
METRICS = ("mape", "mae", "rmse", "bias", "mse", "level_mse", "residual_mse", "cross_term",
           "negative_prediction_fraction")
STATES = ("improve", "tie", "worsen")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Check:
    def __init__(self):
        self.exact_checks = self.numeric_checks = 0
        self.max_difference = 0.

    def same(self, actual, expected):
        if expected is None or isinstance(expected, (str, bool, int)):
            need(actual == expected, "EXACT_REAGGREGATION_MISMATCH")
            self.exact_checks += 1
        else:
            need(isinstance(actual, (int, float)) and math.isfinite(actual) and
                 math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                 "NUMERIC_REAGGREGATION_MISMATCH")
            self.numeric_checks += 1
            self.max_difference = max(self.max_difference, abs(actual - expected))

    def support(self, actual, events, windows, universe):
        possible_folds = {e["fold_id"] for e in universe}
        possible_tasks = {e["task"] for e in universe}
        expected = {
            "supported_folds": len({e["fold_id"] for e in events}),
            "supported_tasks": len({e["task"] for e in events}),
            "possible_folds": len(possible_folds), "possible_tasks": len(possible_tasks),
            "empty_folds": len(possible_folds - {e["fold_id"] for e in events}),
            "empty_tasks": len(possible_tasks - {e["task"] for e in events}),
            "unique_battery_count": len({e["battery_id"] for e in events}),
            "task_fold_battery_appearances": len(events),
        }
        for key, value in expected.items():
            self.same(actual[key], value)
        for window in windows:
            self.same(actual["point_occurrences_across_task_folds"][window],
                      sum(e["support"][window] for e in events))


def weights(events):
    """Explicit probability per occurrence, independent of nested-mean code."""
    tasks = {e["task"] for e in events}
    task_folds = defaultdict(set)
    fold_count = Counter()
    for event in events:
        task_folds[event["task"]].add(event["fold_id"])
        fold_count[event["fold_id"]] += 1
    return [1. / len(tasks) / len(task_folds[e["task"]]) / fold_count[e["fold_id"]]
            for e in events]


def weighted(events, values):
    return math.fsum(w * v for w, v in zip(weights(events), values)) if events else None


def check_scope(check, scope, events, near, later):
    paired = [e for e in events if e["support"][near] > 0 and e["support"][later] > 0]
    check.same(scope["cohort_task_fold_battery_appearances"], len(events))
    check.support(scope["support"], paired, (near, later), events)
    for key, subset in (
        ("near_supported_later_unsupported", [e for e in events if e["support"][near] > 0 and not e["support"][later]]),
        ("later_supported_near_unsupported", [e for e in events if not e["support"][near] and e["support"][later] > 0]),
        ("both_unsupported", [e for e in events if not e["support"][near] and not e["support"][later]]),
    ):
        check.support(scope["exclusions"][key], subset, (near, later), events)
    for state1 in STATES:
        for state2 in STATES:
            indicators = [int(e["near_state"] == state1 and e["later_state"] == state2) for e in paired]
            value = scope["directions"][f"near_{state1}__later_{state2}"]
            check.same(value["raw_count"], sum(indicators))
            check.same(value["raw_fraction"], sum(indicators) / len(paired) if paired else None)
            check.same(value["macro_fraction"], weighted(paired, indicators))
    near_gain = [int(e["near_state"] == "improve") for e in paired]
    joint = [int(e["near_state"] == "improve" and e["later_state"] == "worsen") for e in paired]
    a, b = weighted(paired, near_gain), weighted(paired, joint)
    value = scope["later_worsen_given_near_improve"]
    for key, expected in {
        "macro_near_improve_probability": a, "macro_joint_probability": b,
        "macro_conditional_probability": b / a if a else None,
        "raw_joint_count": sum(joint), "raw_near_improve_count": sum(near_gain),
        "raw_conditional_probability": sum(joint) / sum(near_gain) if sum(near_gain) else None,
    }.items():
        check.same(value[key], expected)
    for window in (near, later):
        result = scope["windows_on_same_pair_intersection"][window]
        for metric in METRICS:
            values = {}
            for role in ("candidate", "control"):
                values[role] = weighted(paired, [e["window_risks"][window][role][metric] for e in paired])
                check.same(result[role][metric], values[role])
            check.same(result["delta_candidate_minus_control"][metric],
                       values["candidate"] - values["control"] if paired else None)
        shape = scope["window_centered_l2"][window]
        eligible = [e for e in paired if window != "tau400" and e["support"][window] >= 2]
        check.same(shape["available"], bool(eligible))
        check.support(shape["shape_support"], eligible, (window,), events)
        check.same(shape["excluded_from_shape_task_fold_appearances"], len(paired) - len(eligible))
        results = {}
        for role in ("candidate", "control"):
            mses = [e["window_risks"][window][role]["mse"] for e in eligible]
            bs = [e["window_risks"][window][role]["bias"] ** 2 for e in eligible]
            raw = [m - b for m, b in zip(mses, bs)]
            need(all(v >= -1e-12 for v in raw), "SHAPE_VARIANCE_BELOW_TOLERANCE")
            values = {"mse": weighted(eligible, mses), "window_bias_squared": weighted(eligible, bs),
                      "window_centered_mse": weighted(eligible, [max(0., v) for v in raw])}
            for key, value in values.items():
                check.same(shape[role][key], value)
            check.same(shape["tiny_negative_clipping_count"][role], sum(v < 0 for v in raw))
            check.same(shape["minimum_raw_window_centered_mse"][role], min(raw) if raw else None)
            results[role] = values
        for key in results["candidate"]:
            check.same(shape["delta_candidate_minus_control"][key],
                       results["candidate"][key] - results["control"][key] if eligible else None)


def run():
    # Each private file is a new-stage JSON risk/identity artifact, never arrays.
    done = load(PRIVATE / "DONE.json")
    receipt = load(PRIVATE / "EXECUTION_RECEIPT.json")
    need(receipt["exit_code"] == 0 and receipt["done_sha256"] == sha(PRIVATE / "DONE.json"),
         "ACTUAL_MAIN_PASS_EXIT_ZERO_REQUIRED")
    need(done["private_events_sha256"] == sha(PRIVATE / "PAIRED_EVENTS.json") and
         done["aggregate_sha256"] == sha(PUBLIC / "AGGREGATES.json") and
         done["execution_lock_sha256"] == sha(PUBLIC / "EXECUTION_LOCK.json"), "NEW_ARTIFACT_HASH_CHAIN_CHANGED")
    lock = load(PUBLIC / "EXECUTION_LOCK.json")
    proof = load(PRIVATE / "LOCK_PUBLICATION_RECEIPT.json")
    expected = dict(lock["bound_paths_sha256"])
    expected[PUBLIC.relative_to(ROOT).as_posix() + "/EXECUTION_LOCK.json"] = done["execution_lock_sha256"]
    need(proof["actual_publisher_exit_code"] == 0 and
         proof["status"] == "PUSHED_REMOTE_SHA_AND_EXACT_PHASE_BLOBS_VERIFIED" and
         proof["commit"] == proof["remote_ref_sha"] == done["lock_commit"] and
         {e["path"]: e["sha256"] for e in proof["files"]} == expected,
         "BOUND_EXECUTED_LOCK_PUBLICATION_REQUIRED")
    for path, expected_sha in lock["bound_paths_sha256"].items():
        need((ROOT / path).resolve().is_relative_to(ROOT) and sha(ROOT / path) == expected_sha,
             "FROZEN_CHECKER_OR_SOURCE_CHANGED")
    claim = PRIVATE / "CHECK_CLAIM.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump({"status": "ONE_SHOT_EVENT_REAGGREGATION_NO_OLD_RISK_REREAD"}, stream)
    events = load(PRIVATE / "PAIRED_EVENTS.json")
    public = load(PUBLIC / "AGGREGATES.json")
    checks = Check()
    grouped = defaultdict(list)
    event_keys = set()
    for event in events:
        key = (event["comparison"], event["pair"], event["fold_id"], event["battery_id"])
        need(key not in event_keys, "DUPLICATE_PRIVATE_EVENT")
        event_keys.add(key)
        # JSON is sort_keys=True: never rely on serialized window key order.
        near = "near_100_150"
        later = next(w for w in event["support"] if w != near)
        checks.same(event["in_pair_intersection"], all(event["support"][w] > 0 for w in (near, later)))
        for window, state_field in ((near, "near_state"), (later, "later_state")):
            if event["support"][window]:
                risks = event["window_risks"][window]
                difference = risks["candidate"]["mae"] - risks["control"]["mae"]
                checks.same(event[state_field], "improve" if difference < 0 else "worsen" if difference > 0 else "tie")
                for metric in METRICS:
                    checks.same(event["delta_candidate_minus_control"][window][metric],
                                risks["candidate"][metric] - risks["control"][metric])
            else:
                checks.same(event[state_field], None)
        grouped[event["comparison"], event["pair"]].append(event)
    scopes = 0
    for comparison, value in public["comparisons"].items():
        for pair, result in value["pairs"].items():
            all_events = grouped.pop((comparison, pair))
            near, later = result["near_window"], result["later_window"]
            for scope, selected in [(result["ALL"], all_events)] + [
                (scope, [e for e in all_events if e["task"] == task]) for task, scope in result["tasks"].items()
            ] + [(scope, [e for e in all_events if e["domain"] == domain])
                 for domain, scope in result["domains"].items()]:
                check_scope(checks, scope, selected, near, later)
                scopes += 1
    need(not grouped and scopes == 240, "EXACT_240_AGGREGATE_SCOPES_REQUIRED")
    audit = {
        "status": "PASS_INDEPENDENT_EVENT_TO_AGGREGATE_RECOMPUTATION", "aggregate_scopes": scopes,
        "private_event_count": len(events), "exact_checks": checks.exact_checks,
        "numeric_checks": checks.numeric_checks, "maximum_absolute_difference": checks.max_difference,
        "tolerance": {"relative": 1e-12, "absolute": 1e-12},
        "aggregate_sha256": sha(PUBLIC / "AGGREGATES.json"),
        "private_events_sha256": sha(PRIVATE / "PAIRED_EVENTS.json"),
        "old_risk_json_reads": 0, "target_prediction_mask_array_decodes": 0,
        "new_target_based_scores": 0, "optimizer_updates": 0,
        "scope_limit": "independent_event_to_macro_arithmetic_only_not_an_independent_rescore_or_original_array_identity_proof",
    }
    with (PRIVATE / "INDEPENDENT_CHECK.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(audit, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    run()
