"""Read-only replay of three frozen v10 TRAIN partitions; stdout only.

Default: metadata only. PKL reads and the ISU initial-capacity diagnostic each
require explicit flags. This module never changes labels or chooses a reference
by its agreement with a stored label. No model training or scoring is performed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
import time

sys.dont_write_bytecode = True
SOURCES = ("HUST", "MATR", "ISU_ILCC")
DEFAULT_AUDIT_ROOT = Path(
    "C:/Users/23301/Documents/Codex/2026-10-16/task/"
    "pcsa-life-stage1/research/life_stage1_20261016"
)


def parse_splits(text):
    """Read literal split lists with AST; never execute the source module."""
    wanted = {f"{s}_{p}_files" for s in SOURCES for p in ("train", "val", "test")}
    found = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    if target.id in found:
                        raise ValueError(f"Duplicate split assignment: {target.id}")
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                        raise ValueError(f"Nonliteral filename list: {target.id}")
                    if len(value) != len(set(value)):
                        raise ValueError(f"Duplicate split filename: {target.id}")
                    found[target.id] = set(value)
    if wanted != set(found):
        raise ValueError(f"Missing split lists: {sorted(wanted - set(found))}")
    for source in SOURCES:
        train = found[f"{source}_train_files"]
        held_out = found[f"{source}_val_files"] | found[f"{source}_test_files"]
        if train & held_out:
            raise ValueError(f"Training/held-out overlap in {source}")
    return found


def select_training_records(rows, splits):
    selected = {}
    for source in SOURCES:
        names = splits[f"{source}_train_files"]
        chosen = [r for r in rows if r["source_folder"] == source
                  and Path(r["path"]).name in names]
        actual = [Path(r["path"]).name for r in chosen]
        if len(actual) != len(set(actual)) or set(actual) != names:
            raise ValueError(f"Missing or duplicated TRAIN record in {source}")
        for row in chosen:
            relative = Path(row["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe dataset-relative path")
        selected[source] = sorted(chosen, key=lambda r: r["path"])
    return selected


def classify(final_soh):
    if not math.isfinite(float(final_soh)):
        raise ValueError("Nonfinite final SOH")
    if final_soh >= 0.825:
        return "excluded"
    if final_soh > 0.8:
        return "extrapolated"
    return "observed"


def capacities_from_cycles(cycles):
    """One raw maximum per retained cycle; cycle_number is not an endpoint axis."""
    values = [float(max(c["discharge_capacity_in_Ah"])) for c in cycles]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Empty/nonfinite capacity record; no silent cleaning")
    return values


def capacity_soh(capacities, nominal, soc_interval, reference="official_nominal"):
    import numpy as np
    q = np.asarray(capacities, dtype=float)
    if q.size == 0 or not np.isfinite(q).all():
        raise ValueError("Empty/nonfinite capacities")
    if reference == "official_nominal":
        span = float(soc_interval[1]) - float(soc_interval[0])
        span = span if span != 0 else 1.0
        denominator = float(nominal) * span
    elif reference == "initial_diagnostic":
        # Q at the first retained cycle already covers this SOC window.
        # This diagnostic is Q/Q_first; it does NOT divide by SOC span twice.
        denominator = float(q[0])
    else:
        raise ValueError("Unknown capacity reference")
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("Invalid capacity denominator")
    return q / denominator


def replay_soh(soh):
    """Frozen non-CALB v10 rule, including inverse OLS and integer truncation."""
    import numpy as np
    s = np.asarray(soh, dtype=float)
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("Empty/nonfinite SOH")
    branch = classify(float(s[-1]))
    if branch == "excluded":
        return branch, None, None
    if branch == "observed":
        hits = np.flatnonzero(s <= 0.8)
        return branch, int(hits[0] + 1), None
    if len(s) < 20:
        raise ValueError("Frozen extrapolation requires 20 retained cycles")
    from sklearn.linear_model import LinearRegression
    # Official script fits POSITION as a function of SOH, not SOH vs position.
    x = s[-20:].reshape(-1, 1)
    positions = np.arange(len(s) - 19, len(s) + 1)
    estimate = float(LinearRegression().fit(x, positions).predict([[0.8]])[0])
    # No ceil, no constraint estimate > recorded length, no slope correction.
    return branch, int(estimate), estimate


def compare(label, prediction, branch):
    if branch == "excluded":
        return "excluded_with_stored_label"
    if prediction is None:
        return "pending_pkl"
    difference = abs(float(label) - float(prediction))
    if difference == 0:
        return "exact"
    return "off_by_one" if difference <= 1 else "mismatch_gt1"


def stored_label(detail):
    values = [float(v) for _, v in detail["label_candidates"]]
    if not values or len(set(values)) != 1 or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Missing, conflicting or invalid frozen label")
    return values[0]


def audit_record(row, detail, *, data_root=None, allow_pkl=False,
                 initial_diagnostic=False):
    label = stored_label(detail)
    branch = classify(detail["final_soh"])
    prediction = detail["observed_threshold_ordinal"] if branch == "observed" else None
    result = {"source": row["source_folder"], "branch": branch,
              "prediction": prediction, "pkl_read": False}
    needs_initial = initial_diagnostic and row["source_folder"] == "ISU_ILCC"
    if allow_pkl and (branch == "extrapolated" or needs_initial):
        if data_root is None:
            raise ValueError("PKL reads need an explicit data root")
        root = Path(data_root).resolve()
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("PKL path escapes data root")
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (row["size"], row["mtime_ns"]):
            raise ValueError(f"Frozen source stat changed: {path.name}")
        with path.open("rb") as stream:
            raw = pickle.load(stream)
        q = capacities_from_cycles(raw["cycle_data"])
        if len(q) != detail["cycles"]:
            raise ValueError("Retained cycle count changed")
        s = capacity_soh(q, raw["nominal_capacity_in_Ah"], raw["SOC_interval"])
        actual_branch, prediction, _ = replay_soh(s)
        if actual_branch != branch or abs(float(s[-1]) - detail["final_soh"]) > 1e-10:
            raise ValueError("Frozen capacity summary differs from PKL")
        if branch == "observed" and prediction != detail["observed_threshold_ordinal"]:
            raise ValueError("Frozen first crossing differs from PKL")
        result.update(prediction=prediction, pkl_read=True)
        if needs_initial:
            initial_soh = capacity_soh(q, raw["nominal_capacity_in_Ah"],
                                       raw["SOC_interval"], "initial_diagnostic")
            ib, ip, _ = replay_soh(initial_soh)
            result.update(initial_branch=ib, initial_comparison=compare(label, ip, ib))
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed during read: {path.name}")
    result["comparison"] = compare(label, result["prediction"], branch)
    return result


def summarize(records):
    counts = Counter(r["comparison"] for r in records)
    result = {"n": len(records), "branches": dict(Counter(r["branch"] for r in records)),
              "comparisons_disjoint": dict(counts),
              "within_one_inclusive": counts["exact"] + counts["off_by_one"],
              "pkl_reads": sum(r["pkl_read"] for r in records)}
    initial = [r for r in records if "initial_comparison" in r]
    if initial:
        pairs = Counter((r["comparison"], r["initial_comparison"]) for r in initial)
        result["initial_diagnostic"] = {
            "n": len(initial),
            "branches": dict(Counter(r["initial_branch"] for r in initial)),
            "comparisons_disjoint": dict(Counter(r["initial_comparison"] for r in initial)),
            "cross_tab": [{"official": a, "initial": b, "n": n}
                          for (a, b), n in sorted(pairs.items())],
        }
    return result


def verify_inputs(audit_root, fingerprints):
    expected = json.loads(Path(fingerprints).read_text(encoding="utf-8"))
    for item in expected["files"]:
        path = Path(audit_root) / item["relative_path"]
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != item["sha256"]:
            raise ValueError(f"Frozen input hash changed: {item['relative_path']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    parser.add_argument("--fingerprints", type=Path,
                        default=Path(__file__).with_name("input_fingerprints.json"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--allow-training-pkl-reads", action="store_true")
    parser.add_argument("--initial-diagnostic", action="store_true")
    args = parser.parse_args(argv)
    if args.allow_training_pkl_reads and args.data_root is None:
        parser.error("--allow-training-pkl-reads requires --data-root")
    if args.initial_diagnostic and not args.allow_training_pkl_reads:
        parser.error("--initial-diagnostic requires --allow-training-pkl-reads")
    started = time.monotonic()
    verify_inputs(args.audit_root, args.fingerprints)
    split_path = args.audit_root / "local_private/code_snapshot/data_provider/data_split_recorder.py"
    splits = parse_splits(split_path.read_text(encoding="utf-8"))
    rows = json.loads((args.audit_root / "artifacts/cell_manifest.json").read_text(encoding="utf-8"))
    details = {r["path"]: r for r in json.loads(
        (args.audit_root / "local_private/label_provenance_details.json").read_text(encoding="utf-8"))}
    selected = select_training_records(rows, splits)
    output = {"mode": "train_replay" if args.allow_training_pkl_reads else "metadata_only",
              "label_mutations": 0, "test_pkls_read": 0, "model_evaluations": 0,
              "reference_selection": "fixed; never selected by label agreement", "sources": {}}
    for source in SOURCES:
        results = []
        for i, row in enumerate(selected[source], 1):
            results.append(audit_record(row, details[row["path"]], data_root=args.data_root,
                           allow_pkl=args.allow_training_pkl_reads,
                           initial_diagnostic=args.initial_diagnostic))
            if i % 10 == 0 or i == len(selected[source]):
                print(json.dumps({"source": source, "done": i, "total": len(selected[source])}),
                      file=sys.stderr, flush=True)
        output["sources"][source] = summarize(results)
    pending = sum(s["comparisons_disjoint"].get("pending_pkl", 0)
                  for s in output["sources"].values())
    output.update(status="PARTIAL_METADATA_ONLY" if pending else "COMPLETE",
                  pending_pkl_records=pending, elapsed_seconds=round(time.monotonic() - started, 3))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
