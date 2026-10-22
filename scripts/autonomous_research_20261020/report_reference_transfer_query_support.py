"""Report existing Ridge query-support counts after the published source barrier.

Standard library only. Risk values are lexically skipped, never JSON-decoded.
No arrays, checkpoints, targets, predictions, model calls, or new gates are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / ".cache/autonomous_research_20261020/reference_transfer_v1"
PUBLIC = ROOT / "results/autonomous_research_20261020/reference_transfer_v1"
ALPHAS = (1e-4, .01, 1., 100., 10000.)
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
SHA = re.compile(r"[0-9a-f]{64}\Z")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def white(text, position):
    while position < len(text) and text[position] in " \t\r\n":
        position += 1
    return position


def string_end(text, start):
    need(start < len(text) and text[start] == '"', "JSON_STRING_REQUIRED")
    position = start + 1
    while position < len(text):
        char = text[position]
        if char == '"':
            return position + 1
        need(ord(char) >= 32, "INVALID_JSON_STRING")
        if char == "\\":
            position += 1
            need(position < len(text), "TRUNCATED_JSON_ESCAPE")
            if text[position] == "u":
                need(re.fullmatch(r"[0-9a-fA-F]{4}", text[position+1:position+5]) is not None,
                     "INVALID_JSON_UNICODE_ESCAPE")
                position += 4
            else:
                need(text[position] in '"\\/bfnrt', "INVALID_JSON_ESCAPE")
        position += 1
    raise ValueError("TRUNCATED_JSON_STRING")


def value_end(text, start):
    """Validate/skip a JSON span without converting any skipped scalar value."""
    start = white(text, start)
    need(start < len(text), "MISSING_JSON_VALUE")
    char = text[start]
    if char == '"':
        return string_end(text, start)
    if char == "{":
        return object_spans(text, start)[1]
    if char == "[":
        return array_spans(text, start)[1]
    for literal in ("true", "false", "null"):
        if text.startswith(literal, start):
            return start + len(literal)
    match = NUMBER.match(text, start)
    need(match is not None, "INVALID_JSON_PRIMITIVE")
    return match.end()


def object_spans(text, start=0):
    position = white(text, start)
    need(position < len(text) and text[position] == "{", "JSON_OBJECT_REQUIRED")
    result, position = {}, white(text, position+1)
    if position < len(text) and text[position] == "}":
        return result, position+1
    while True:
        end = string_end(text, position)
        key = json.loads(text[position:end])  # Keys only; never a skipped value.
        need(key not in result, "DUPLICATE_JSON_KEY")
        position = white(text, end)
        need(position < len(text) and text[position] == ":", "JSON_COLON_REQUIRED")
        begin = white(text, position+1)
        end = value_end(text, begin)
        result[key] = begin, end
        position = white(text, end)
        need(position < len(text), "TRUNCATED_JSON_OBJECT")
        if text[position] == "}":
            return result, position+1
        need(text[position] == ",", "JSON_OBJECT_SEPARATOR_REQUIRED")
        position = white(text, position+1)


def array_spans(text, start):
    need(text[start] == "[", "JSON_ARRAY_REQUIRED")
    result, position = [], white(text, start+1)
    if position < len(text) and text[position] == "]":
        return result, position+1
    while True:
        end = value_end(text, position)
        result.append((position, end))
        position = white(text, end)
        need(position < len(text), "TRUNCATED_JSON_ARRAY")
        if text[position] == "]":
            return result, position+1
        need(text[position] == ",", "JSON_ARRAY_SEPARATOR_REQUIRED")
        position = white(text, position+1)


def document(text):
    spans, end = object_spans(text)
    need(white(text, end) == len(text), "TRAILING_JSON_CONTENT")
    return spans


def selected(text, spans, key):
    need(key in spans, "REQUIRED_METADATA_FIELD_MISSING")
    begin, end = spans[key]
    return json.loads(text[begin:end])


def receipt_grid_sha(text, unit, lock_sha):
    spans = document(text)
    need(selected(text, spans, "status") == "COMPLETE" and
         selected(text, spans, "unit") == unit and
         selected(text, spans, "lock_sha256") == lock_sha,
         "SOURCE_RECEIPT_IDENTITY_CHANGED")
    begin, _ = spans["attempt"]
    attempts, _ = object_spans(text, begin)
    for key, expected in (("unit_attempts", 1), ("formal_fit_attempts", 5),
                          ("completed_formal_fits", 5), ("automatic_retries", 0)):
        value = selected(text, attempts, key)
        need(type(value) is int and value == expected, "RIDGE_ATTEMPT_METADATA_CHANGED")
    begin, _ = spans["private_artifact_sha256"]
    artifacts, _ = object_spans(text, begin)
    value = selected(text, artifacts, "grid_selection.json")
    need(isinstance(value, str) and SHA.fullmatch(value), "INVALID_GRID_ARTIFACT_SHA")
    return value


def extract_query_support(text):
    spans = document(text)
    begin, _ = spans["choices"]
    choices, _ = array_spans(text, begin)
    need(len(choices) == 5, "EXACT_FIVE_ALPHA_CHOICES_REQUIRED")
    rows = []
    for (begin, _), expected in zip(choices, ALPHAS):
        fields, _ = object_spans(text, begin)
        alpha = selected(text, fields, "alpha")
        need(type(alpha) in (int, float) and alpha == expected, "FIXED_ALPHA_SEQUENCE_CHANGED")
        fitted = selected(text, fields, "fitted_query_nodes")
        unsupported = selected(text, fields, "unsupported_query_nodes")
        need(type(fitted) is int and type(unsupported) is int and
             fitted >= 0 and unsupported >= 0 and fitted+unsupported == 128,
             "QUERY_NODE_COUNTS_MUST_SUM_TO_128")
        rows.append({"alpha": alpha, "fitted_query_nodes": fitted,
                     "unsupported_query_nodes": unsupported})
    return rows


def validate_barrier(barrier):
    need(barrier.get("status") == "COMPLETE_288_UNITS_416_FITS_UNSCORED" and
         all(type(barrier.get(key)) is int and barrier[key] == value for key, value in (
             ("completed_units", 288), ("completed_formal_fits", 416),
             ("neural_fits", 256), ("ridge_fits", 160), ("held_scores_computed", 0))),
         "COMPLETE_UNSCORED_SOURCE_BARRIER_REQUIRED")
    entries = barrier["units"]
    need(len(entries) == 288, "EXACT_288_BARRIER_UNITS_REQUIRED")
    by_fold, ids = {}, set()
    for entry in entries:
        unit = entry["unit"]
        fid, uid = unit["fold_id"], unit["unit_id"]
        need(re.fullmatch(r"F(?:00[1-9]|0[12][0-9]|03[0-2])", fid) and uid not in ids,
             "UNSAFE_OR_DUPLICATE_BARRIER_UNIT")
        ids.add(uid)
        meta = {key: unit[key] for key in ("task", "held_domain")}
        need(meta["task"] in TASKS and isinstance(meta["held_domain"], str) and meta["held_domain"],
             "INVALID_FOLD_METADATA")
        if fid not in by_fold:
            by_fold[fid] = {"metadata": meta, "entries": []}
        need(by_fold[fid]["metadata"] == meta, "FOLD_METADATA_CONFLICT")
        by_fold[fid]["entries"].append(entry)
    need(len(by_fold) == 32, "EXACT_32_FOLDS_REQUIRED")
    ridge_entries = []
    for fid in sorted(by_fold):
        entries = by_fold[fid]["entries"]
        expected = {f"{fid}__{group}__seed{seed}" for seed in (42, 3407)
                    for group in ("H", "H_STRONG", "HM", "HMR")} | {fid+"__RIDGE_GRID"}
        need({item["unit"]["unit_id"] for item in entries} == expected, "FIXED_FOLD_UNIT_LIST_CHANGED")
        ridge = next(item for item in entries if item["unit"]["unit_id"] == fid+"__RIDGE_GRID")
        need(ridge["unit"] == {"fold_id": fid, **by_fold[fid]["metadata"],
                               "unit_id": fid+"__RIDGE_GRID", "kind": "RIDGE_GRID", "group": "H"},
             "RIDGE_UNIT_IDENTITY_CHANGED")
        ridge_entries.append(ridge)
    for task in TASKS:
        domains = [row["metadata"]["held_domain"] for row in by_fold.values()
                   if row["metadata"]["task"] == task]
        need(len(domains) == len(set(domains)) == 8, "EXACT_EIGHT_FOLDS_PER_TASK_REQUIRED")
    return ridge_entries


def report(*, private_root=PRIVATE, public_root=PUBLIC):
    private_root, public_root = Path(private_root), Path(public_root)
    csv_path, audit_path = public_root/"SOURCE_QUERY_SUPPORT.csv", public_root/"SOURCE_QUERY_SUPPORT_AUDIT.json"
    need(not csv_path.exists() and not audit_path.exists(), "DO_NOT_OVERWRITE_QUERY_SUPPORT_OUTPUTS")
    barrier_path = public_root/"SOURCE_COMPLETION.json"
    publication_path = private_root/"SOURCE_COMPLETION_PUBLICATION.json"
    barrier_sha = sha(barrier_path)
    need(json.loads(publication_path.read_text(encoding="utf-8")).get("sha256") == barrier_sha,
         "SOURCE_COMPLETION_PUBLICATION_REQUIRED")
    barrier = json.loads(barrier_path.read_text(encoding="utf-8"))
    entries = validate_barrier(barrier)
    lock_sha = sha(public_root/"EXECUTION_LOCK.json")
    need(barrier.get("lock_sha256") == lock_sha, "SCIENTIFIC_LOCK_CHANGED")
    rows, bindings = [], []
    for entry in entries:
        unit = entry["unit"]
        uid = unit["unit_id"]  # Exact safe identity was checked before any receipt access.
        receipt_path = public_root/uid/"source_receipt.json"
        receipt_sha = sha(receipt_path)
        need(receipt_sha == entry["source_receipt_sha256"], "BARRIER_SOURCE_RECEIPT_CHANGED")
        grid_sha = receipt_grid_sha(receipt_path.read_text(encoding="utf-8"), unit, lock_sha)
        grid_path = private_root/"runs"/uid/"grid_selection.json"
        need(sha(grid_path) == grid_sha, "BOUND_GRID_SELECTION_CHANGED")
        for counts in extract_query_support(grid_path.read_text(encoding="utf-8")):
            rows.append({"fold": unit["fold_id"], "task": unit["task"],
                         "domain": unit["held_domain"], **counts})
        bindings.append({"unit": uid, "source_receipt_sha256": receipt_sha,
                         "grid_selection_sha256": grid_sha})
    need(len(rows) == 160, "EXACT_160_SUPPORT_ROWS_REQUIRED")
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("fold", "task", "domain", "alpha",
                              "fitted_query_nodes", "unsupported_query_nodes"), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    audit = {"schema": "REFERENCE_TRANSFER_SOURCE_QUERY_SUPPORT_V1", "status": "PASS",
             "folds": 32, "alpha_fits": 160, "query_nodes_per_fit": 128,
             "fitted_query_nodes_minimum": min(row["fitted_query_nodes"] for row in rows),
             "fitted_query_nodes_maximum": max(row["fitted_query_nodes"] for row in rows),
             "unsupported_query_nodes_minimum": min(row["unsupported_query_nodes"] for row in rows),
             "unsupported_query_nodes_maximum": max(row["unsupported_query_nodes"] for row in rows),
             "zero_fitted_query_node_fits": sum(row["fitted_query_nodes"] == 0 for row in rows),
             "fixed_alphas": list(ALPHAS), "source_receipts_checked": 32, "grid_artifacts_checked": 32,
             "input_sha256": {"source_completion": barrier_sha, "publication": sha(publication_path),
                              "scientific_lock": lock_sha, "receipt_grid_bindings": digest(bindings)},
             "source_sha256": sha(__file__), "csv_sha256": sha(csv_path),
             "risk_values_json_decoded": 0, "array_or_weight_files_opened": 0,
             "model_fits": 0, "model_forwards": 0, "optimizer_updates": 0,
             "scope": "existing source-fit node counts only; no new model or promotion gate",
             "limitations": ["Counts do not identify which horizons have support.",
                             "Zero support is reported, not a new stopping rule.",
                             "Counts do not establish whole-trajectory generalization."]}
    with audit_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return audit


def self_test():
    """Three tiny artificial checks; no stage files, model calls, or optimization."""
    choices = [{"alpha": alpha, "selection": {"mae": "RISK_MUST_NOT_DECODE"},
                "fitted_query_nodes": 0 if index == 0 else 128-index,
                "unsupported_query_nodes": 128 if index == 0 else index}
               for index, alpha in enumerate(ALPHAS)]
    real_loads = json.loads
    def guarded_loads(value, *args, **kwargs):
        need('"mae":' not in value, "SELF_TEST_RISK_VALUE_DECODED")
        return real_loads(value, *args, **kwargs)
    json.loads = guarded_loads
    try:
        result = extract_query_support(json.dumps({"choices": choices}))
        need(len(result) == 5 and result[0]["fitted_query_nodes"] == 0,
             "SELF_TEST_COUNTS_FAILED")
        choices[2]["unsupported_query_nodes"] += 1
        try:
            extract_query_support(json.dumps({"choices": choices}))
        except ValueError as error:
            need(str(error) == "QUERY_NODE_COUNTS_MUST_SUM_TO_128", "SELF_TEST_WRONG_COUNT_GUARD")
        else:
            raise AssertionError("SELF_TEST_INVALID_COUNTS_ACCEPTED")
        try:
            validate_barrier({"status": "RUNNING"})
        except ValueError as error:
            need(str(error) == "COMPLETE_UNSCORED_SOURCE_BARRIER_REQUIRED", "SELF_TEST_WRONG_BARRIER_GUARD")
        else:
            raise AssertionError("SELF_TEST_PARTIAL_BARRIER_ACCEPTED")
    finally:
        json.loads = real_loads
    return {"status": "PASS", "artificial_checks": 3, "model_calls": 0, "optimizer_updates": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("report", "self-test"))
    args = parser.parse_args()
    result = self_test() if args.command == "self-test" else report()
    print(json.dumps({key: result[key] for key in ("status",)
                      + (("artificial_checks", "model_calls", "optimizer_updates") if args.command == "self-test"
                         else ("folds", "alpha_fits", "fitted_query_nodes_minimum", "fitted_query_nodes_maximum"))}))
