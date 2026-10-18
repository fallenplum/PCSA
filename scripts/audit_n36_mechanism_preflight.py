"""CPU/synthetic-only N36 attribution preflight. No training entry point.

The external processor is hash-bound to the existing committed audit, NOT to
the historical executed preprocessing version. No corpus, labels or weights
are loaded. This command reproduces a reachable risk; it does not estimate
the incidence of future dependence in the historical L caches.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
BASE = "4693f62003df1e5febeaa036e16e584580de3ae0"
UPSTREAM_SHA = "691bccad79dc6b3b40319406b65b429f1278b180c056235a367c5d7f3ff0b615"
STATUS = "BLOCKED_SUSPECTED_UPSTREAM_FUTURE_DEPENDENCY_BEFORE_TRAINING"
REPORT = ROOT / "report/n36_mechanism_attribution"
TASKS = (
    ("HUST", "ISU_ILCC"), ("ISU_ILCC", "MATR"),
    ("RWTH", "Stanford_2"), ("MATR", "Tongji"),
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Receipts are byte-hashed and shared through Git: force portable LF.
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False,
                                allow_nan=False) + "\n")


def pinned_source(relative: str) -> tuple[str, dict[str, str]]:
    """Check the audited local implementation against the fixed commit."""
    committed = subprocess.run(
        ["git", "show", f"{BASE}:{relative}"], cwd=ROOT,
        check=True, capture_output=True).stdout
    local = (ROOT / relative).read_bytes()
    # Git checkout line endings are not a change in executable source.
    if local.replace(b"\r\n", b"\n") != committed.replace(b"\r\n", b"\n"):
        raise RuntimeError(f"BLOCKED_FIXED_SOURCE_CHANGED: {relative}")
    return committed.decode("utf-8-sig"), {
        "path": relative, "commit_bytes_sha256": digest(committed),
        "checkout_bytes_sha256": digest(local),
        "matches_fixed_commit_ignoring_checkout_newlines": True,
    }


def definitions(source: str, names: set[str], namespace: dict[str, Any]) -> None:
    """Run exact selected AST definitions without module-level data loaders."""
    tree = ast.parse(source)
    chosen = [node for node in tree.body
              if isinstance(node, (ast.FunctionDef, ast.ClassDef))
              and node.name in names]
    if {node.name for node in chosen} != names:
        raise RuntimeError("BLOCKED_DEFINITION_NOT_FOUND")
    module = ast.Module(body=chosen, type_ignores=[])
    exec(compile(module, "<hash-bound-source-definitions>", "exec"), namespace)


def require_training_eligibility(status: dict[str, Any]) -> None:
    """Fail closed. This receipt grants no execution authorization."""
    if status.get("training_eligible") is not True:
        raise RuntimeError(STATUS)
    # A future audit cannot convert this blocked-only artifact into a lock.
    raise RuntimeError("BLOCKED_NO_VALIDATED_EXECUTION_LOCK_IN_THIS_DELIVERY")


def synthetic_data(prefix: np.ndarray) -> dict[str, np.ndarray]:
    """Two artificial source-train rows, no real identifiers or observations."""
    encoded = np.stack(((prefix[:100] - .8) / .2,
                        (np.linspace(.98, .96, 100) - .8) / .2)).astype(np.float32)
    target = np.zeros((2, 5000), dtype=np.float32)
    target[:, :100] = encoded
    return {
        "cycle_curve_data": np.random.default_rng(20261018).normal(
            size=(2, 100, 4, 300)).astype(np.float32),
        "soh_input": encoded,
        "cycle_features": np.zeros((2, 100, 2), dtype=np.float32),
        "cycle_attn_mask": np.ones((2, 100), dtype=bool),
        "soh_trajectory": target,
        "trajectory_mask": np.ones((2, 5000), dtype=bool),
        "eol_index": np.full(2, 120, dtype=np.int64),
        "file_name": np.array(["SYNTHETIC_ONLY_0", "SYNTHETIC_ONLY_1"]),
        "canonical_dataset_id": np.array(["SYNTHETIC_ONLY"] * 2),
    }


def audit(upstream: Path) -> dict[str, Any]:
    source_texts, sources = {}, []
    for relative in (
        "scripts/run_n1_candidate_screen.py",
        "scripts/run_n1a_input_attribution.py",
        "scripts/run_n32_local_cycle_attribution.py",
        "src/models/n36_change_context/model.py",
        "src/models/n36_change_context/encoders.py",
        "scripts/n36_common.py", "scripts/n35_common.py",
        "configs/N36_LOCK.json",
        "report/N36_MAIN_REPORT.md",
        "results/n36/P2/ALL_CELL_TASK_METRICS.csv",
        "results/n36/P4/SOURCE_INNER_INPUT_DISTRIBUTION.csv",
    ):
        source_texts[relative], identity = pinned_source(relative)
        sources.append(identity)
    processor = upstream.read_bytes()
    if digest(processor) != UPSTREAM_SHA:
        raise RuntimeError("BLOCKED_CURRENT_UPSTREAM_SOURCE_HASH_MISMATCH")
    env: dict[str, Any] = {
        "np": np, "torch": torch, "Dataset": Dataset, "Any": Any,
        "THRESHOLD_CHANGE": 1.0, "MAX_ANOMALY_LENGTH": 10,
    }
    # Verify constants rather than trusting the values supplied above.
    processor_text = processor.decode("utf-8-sig")
    constants = {}
    for node in ast.parse(processor_text).body:
        if isinstance(node, ast.Assign):
            for name in node.targets:
                if isinstance(name, ast.Name) and name.id in (
                        "THRESHOLD_CHANGE", "MAX_ANOMALY_LENGTH"):
                    constants[name.id] = ast.literal_eval(node.value)
    assert constants == {"THRESHOLD_CHANGE": 1.0, "MAX_ANOMALY_LENGTH": 10}
    definitions(processor_text,
                {"calculate_relative_changes", "detect_and_replace_anomalies"}, env)
    definitions(source_texts["scripts/run_n1_candidate_screen.py"], {"fit_stats"}, env)
    definitions(source_texts["scripts/run_n1a_input_attribution.py"],
                {"variant_contract", "AttributionDataset"}, env)
    env["n1a"] = SimpleNamespace(AttributionDataset=env["AttributionDataset"])
    definitions(source_texts["scripts/run_n32_local_cycle_attribution.py"],
                {"N32Dataset"}, env)

    original_a = np.full(120, .99, dtype=np.float64)
    original_a[95:105] = 1.01
    original_b = original_a.copy()
    original_b[105] = .985
    assert np.array_equal(original_a[:100], original_b[:100])
    process = env["detect_and_replace_anomalies"]
    repaired_a, _ = process(original_a, np.arange(120))
    repaired_b, _ = process(original_b, np.arange(120))
    changed = np.flatnonzero(repaired_a[:100] != repaired_b[:100]).tolist()
    assert changed == [95, 96, 97, 98, 99]

    data_a, data_b = synthetic_data(repaired_a), synthetic_data(repaired_b)
    train = np.array([0, 1])
    stats_a, stats_b = (env["fit_stats"](data, train) for data in (data_a, data_b))
    dataset = env["N32Dataset"]
    row_a = dataset(data_a, train, stats_a, "N1A-V4_SOH_RAW")[0]
    row_b = dataset(data_b, train, stats_b, "N1A-V4_SOH_RAW")[0]
    assert not torch.equal(row_a["physical"], row_b["physical"])
    assert not torch.equal(row_a["anchor_soh"], row_b["anchor_soh"])
    assert not np.array_equal(stats_a["physical_mean"], stats_b["physical_mean"])
    assert not np.array_equal(stats_a["physical_std"], stats_b["physical_std"])
    assert np.array_equal(stats_a["curve_mean"], stats_b["curve_mean"])
    assert np.array_equal(stats_a["curve_std"], stats_b["curve_std"])
    assert torch.equal(row_a["curves"], row_b["curves"])
    assert bool(torch.all(row_a["physical"][:, 1:] == 0))
    assert torch.equal(row_a["cycle_mask"], row_b["cycle_mask"])

    # Control: changing only an already-cached future target cannot test the
    # generation of soh_input. It is expected to pass at the terminal interface.
    cached_change = dict(data_a)
    cached_change["soh_trajectory"] = data_a["soh_trajectory"].copy()
    cached_change["soh_trajectory"][:, 100:] = -123.0
    cached_change["eol_index"] = np.full(2, 4999, dtype=np.int64)
    control_stats = env["fit_stats"](cached_change, train)
    row_control = dataset(cached_change, train, control_stats, "N1A-V4_SOH_RAW")[0]
    for key in stats_a:
        assert np.array_equal(stats_a[key], control_stats[key])
    for key in ("curves", "physical", "cycle_mask", "anchor_soh"):
        assert torch.equal(row_a[key], row_control[key])

    status = {"training_eligible": False}
    try:
        require_training_eligibility(status)
    except RuntimeError as exc:
        assert str(exc) == STATUS
        guard_failed_closed = True
    else:
        raise AssertionError("Training guard opened on blocked data")
    return {
        "audit_status": "COMPLETED_SYNTHETIC_CHECKS_TRAINING_BLOCKED",
        "training_status": STATUS,
        "fixed_code_commit": BASE,
        "script_sha256": digest(Path(__file__).read_bytes()),
        "environment": {"numpy": np.__version__, "torch": torch.__version__,
                        "device": "cpu", "optimizer_updates": 0},
        "scope": {"real_data_arrays_opened": False,
                  "outer_evaluated": False, "models_built": 0,
                  "historical_415_pair_audit_repeated": False},
        "upstream_source": {
            "logical_path": "upstream_BatteryMFormer/process_scripts/preprocess_Tongji.py",
            "sha256": UPSTREAM_SHA,
            "matches_existing_committed_audit": True,
            "exact_historical_execution_binding": "NOT_ESTABLISHED",
            "source_constants": constants},
        "upstream_perturbation": {
            "kind": "artificial SOH sequence before anomaly repair, not raw V/I/Q",
            "original_first100_equal": True,
            "modified_index_0based": 105,
            "modified_values": [.99, .985],
            "processed_prefix_changed_indices_0based": changed,
            "processed_soh_index99_before": float(repaired_a[99]),
            "processed_soh_index99_after": float(repaired_b[99]),
            "processed_soh_index99_delta": float(repaired_b[99] - repaired_a[99]),
            "actual_affected_battery_count": "UNKNOWN_NOT_MEASURED"},
        "propagation_through_exact_original_definitions": {
            "definitions_extracted_without_module_side_effects": [
                "fit_stats", "variant_contract", "AttributionDataset", "N32Dataset"],
            "source_train_indices_synthetic_only": [0, 1],
            "physical_mean0_before": float(stats_a["physical_mean"][0]),
            "physical_mean0_after": float(stats_b["physical_mean"][0]),
            "physical_std0_before": float(stats_a["physical_std"][0]),
            "physical_std0_after": float(stats_b["physical_std"][0]),
            "physical0_max_absolute_change": float(
                (row_b["physical"][:, 0] - row_a["physical"][:, 0]).abs().max()),
            "encoded_anchor_before": float(row_a["anchor_soh"]),
            "encoded_anchor_after": float(row_b["anchor_soh"]),
            "RAW_curve_and_RAW_scaler_unchanged": True,
            "cycle_mask_unchanged": True,
            "CE_EE_zero_after_standardization": True,
            "all_four_arms_share_this_physical_and_anchor_path": True},
        "cached_target_suffix_control": {
            "terminal_interface_invariance": "PASS",
            "upstream_temporal_causality": "NOT_TESTED_BY_THIS_CONTROL"},
        "training_guard_failed_closed": guard_failed_closed,
        "limitations": [
            "Synthetic reachable counterexample, not evidence of incidence in actual frozen caches.",
            "The historical raw-to-processed version and point provenance remain unbound.",
            "No end-to-end raw V/I/Q regeneration, new scaler fit on real data, model fit or prediction.",
            "The frozen L contract was not changed; no C labels, cleaning or new cohort."],
        "source_identity": sources,
    }


def write_blocked_schedule() -> None:
    """Record the explicitly requested 32 units; none is an executable lock."""
    rows = []
    for seed in (42, 3407):
        for outer, inner in TASKS:
            for arm in ("R0", "R1", "R2", "R3"):
                rows.append({"unit": f"outer_{outer}__inner_{inner}__{arm}__seed{seed}",
                             "outer_split_identifier": outer, "inner_holdout": inner,
                             "seed": seed, "arm": arm,
                             "status": "NOT_STARTED_DATA_GATE_BLOCKED",
                             "optimizer_updates": 0, "inner_evaluations": 0,
                             "checkpoint_sha256": "NOT_CREATED"})
    assert len(rows) == 32 and len({row["unit"] for row in rows}) == 32
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "PLANNED_32_UNITS.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_legacy_reference() -> None:
    source, identity = pinned_source("configs/N36_LOCK.json")
    lock = json.loads(source)
    tasks = {}
    for outer, inner in TASKS:
        task = f"outer_{outer}__inner_{inner}"
        contract = lock["source_contracts"][task]
        tasks[task] = {
            "corpus_sha256_expected_from_legacy_lock": contract["corpus_sha256"],
            "scaler_sha256_expected_from_legacy_lock": contract["stats_sha256"],
            "split_audit_from_legacy_lock": contract["split_audit"],
            "id_counts_only": {role: len(ids) for role, ids in contract["ids"].items()},
            "new_corpus_or_scaler_materialized": False,
        }
    write_json(REPORT / "LEGACY_CONTRACT_REFERENCE.json", {
        "status": "REFERENCE_ONLY_NOT_A_NEW_EXECUTION_LOCK",
        "lock_source": identity, "label_version": "original N36 L unchanged",
        "optimizer_reference": lock["optimizer"],
        "context": lock["context"], "horizon": lock["horizon"],
        "query_count": lock["query_count"],
        "tasks": tasks,
        "caveat": "Hashes/counts copied from the pinned legacy lock, not fresh real-data scaler fits or proof of temporal causality.",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source", type=Path,
                        default=ROOT.parent / "third_party/BatteryMFormer/process_scripts/preprocess_Tongji.py")
    args = parser.parse_args()
    # Fail before writing any successful receipt if a source identity/check fails.
    result = audit(args.upstream_source)
    write_json(REPORT / "SYNTHETIC_PREFIX_CHECK.json", result)
    write_blocked_schedule()
    write_legacy_reference()
    write_json(REPORT / "PREFLIGHT_STATUS.json", {
        "status": STATUS, "fixed_code_commit": BASE,
        "branch": "research/n36-mechanism-attribution",
        "training_eligible": False, "execution_lock_created": False,
        "reason": "Shared SOH prefix/anchor: reachable upstream future dependence and unbound historical point provenance.",
        "counts": {"formal_planned": 32, "formal_started": 0,
                   "formal_completed": 0, "formal_failed": 0,
                   "formal_not_started": 32, "debug_tasks": 0,
                   "debug_updates_per_arm": {"R0": 0, "R1": 0, "R2": 0, "R3": 0},
                   "inner_evaluations": 0, "outer_evaluations": 0,
                   "mismatch_diagnostics": 0},
        "unperformed_acceptance": [
            "new R1/R2/R3 architecture and identical initialization hashes",
            "real-data support equality and post-normalization missingness checks",
            "nonzero-input/output sensitivity and active-module gradient paths",
            "selected checkpoint restoration and independent metric replay",
            "new complete source-train data/split/scaler execution lock",
            "preregistered donor compatibility and mismatch protocol"],
        "synthetic_report_sha256": digest(canonical_json(result)),
        "schedule_file_sha256": digest((REPORT / "PLANNED_32_UNITS.csv").read_bytes()),
        "no_claim_of_completed_model_comparison": True,
    })
    print(json.dumps({"audit": result["audit_status"], "formal_started": 0,
                      "debug_updates": 0, "training_eligible": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
