"""Post hoc independent fsum audit of completed observation-state source fits.

Outside the frozen execution lock; does not change its gate or run any model.
Only saved source-validation packs supply labels. No corpus, inner/outer,
checkpoint deserialization, production metric import, or model replay occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = "observation_state_audit_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
TAUS = (50, 100, 200, 400)
ATOL, RTOL = 1e-12, 1e-10
ARMS = ("GENERIC", "INNOVATION")
TASKS = (("HUST", "ISU_ILCC"), ("ISU_ILCC", "MATR"),
         ("RWTH", "Stanford_2"), ("MATR", "Tongji"))
REQUIRED = {"selected.pt", "last.pt", "history.json", "orders.json",
            "source_validation_predictions.npz", "metrics_by_battery.json",
            "gradient_paths.json", "replay.json", "execution_ledger.json"}


class VerificationError(RuntimeError):
    pass


def need(condition, reason):
    if not condition:
        raise VerificationError(reason)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def child(base, relative):
    relative = Path(relative)
    need(not relative.is_absolute() and ".." not in relative.parts, "UNSAFE_ARTIFACT_PATH")
    result = (base / relative).resolve()
    need(result.is_relative_to(base.resolve()) and result.is_file(), "MISSING_OR_ESCAPED_ARTIFACT")
    return result


def mean(values):
    values = list(values)
    need(bool(values) and all(math.isfinite(float(x)) for x in values), "EMPTY_OR_NONFINITE_MEAN")
    try:
        result = math.fsum(float(x) for x in values) / len(values)
    except OverflowError as error:
        raise VerificationError("DERIVED_SUM_OVERFLOW") from error
    need(math.isfinite(result), "NONFINITE_DERIVED_MEAN")
    return result


def independent_rows(prediction, target, mask, ids, domains):
    """Metric arithmetic is Python float + math.fsum, never NumPy reductions."""
    p, y, original_mask = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64), np.asarray(mask)
    need(p.ndim == 2 and p.shape[1] == 5000 and len(p) > 0 and y.shape == p.shape
         and original_mask.shape == p.shape, "INVALID_PACK_SHAPE")
    need(np.all((original_mask == 0) | (original_mask == 1)), "NON_BINARY_MASK")
    need(np.asarray(ids).shape == (len(p),) and np.asarray(domains).shape == (len(p),), "INVALID_PACK_IDENTITIES")
    ids, domains = [str(x) for x in ids], [str(x) for x in domains]
    need(len(set(ids)) == len(ids) and all(ids) and all(domains), "DUPLICATE_OR_EMPTY_IDENTITY")
    rows = []
    for i, (uid, domain) in enumerate(zip(ids, domains)):
        valid = np.zeros(5000, dtype=bool)
        positions, errors, ratios, labels = [], [], [], []
        for index in range(100, 5000):
            if not bool(original_mask[i, index]):
                continue
            label = float(y[i, index])
            need(math.isfinite(label), "NONFINITE_DECLARED_TARGET")
            real = .8 + .2 * label
            need(math.isfinite(real), "NONFINITE_REAL_TARGET")
            if real <= .01:
                continue
            predicted = float(p[i, index])
            need(math.isfinite(predicted), "NONFINITE_VALID_PREDICTION")
            error = .2 * (predicted - label)
            need(math.isfinite(error), "NONFINITE_REAL_ERROR")
            valid[index] = True
            positions.append(index); errors.append(error); ratios.append(real); labels.append(label)
        need(bool(positions), "EMPTY_BATTERY_SUPPORT")
        bias = mean(errors)
        squared, residual_squared = [x * x for x in errors], [(x - bias) ** 2 for x in errors]
        total, residual = mean(squared), mean(residual_squared)
        level = bias * bias
        need(math.isfinite(level), "NONFINITE_LEVEL")
        row = {"id": uid, "domain": domain, "valid_points": len(errors),
               "valid_support_sha256": digest(np.packbits(valid, bitorder="little")),
               "valid_target_sha256": digest(np.asarray(labels, dtype="<f8")),
               "mape_percent": mean(abs(e) / r for e, r in zip(errors, ratios)) * 100.,
               "mae": mean(abs(e) for e in errors), "rmse": math.sqrt(total), "bias": bias,
               "level_mse": level, "residual_mse": residual, "total_mse": total}
        mapping = {index: (e, r) for index, e, r in zip(positions, errors, ratios)}
        for tau in TAUS:
            index = 99 + tau
            present = index in mapping
            e, r = mapping[index] if present else (None, None)
            row.update({f"tau{tau}_index": index, f"tau{tau}_valid": present,
                        f"tau{tau}_mape_percent": abs(e) / r * 100. if present else None,
                        f"tau{tau}_mae": abs(e) if present else None})
        rows.append(row)
    return rows


def independent_aggregate(rows):
    by_domain = {}
    for domain in sorted({r["domain"] for r in rows}):
        group = [r for r in rows if r["domain"] == domain]
        value = {"battery_count": len(group), "valid_point_count": sum(r["valid_points"] for r in group)}
        for out, key in (("mape_percent", "mape_percent"), ("mae", "mae"), ("rmse", "rmse"),
                         ("bias", "bias"), ("level_mse", "level_mse"),
                         ("residual_mse", "residual_mse"), ("mse", "total_mse")):
            value[out] = mean(r[key] for r in group)
        for tau in TAUS:
            support = [r for r in group if r[f"tau{tau}_valid"]]
            value[f"tau{tau}_support_batteries"] = len(support)
            for metric in ("mape_percent", "mae"):
                value[f"tau{tau}_{metric}"] = mean(r[f"tau{tau}_{metric}"] for r in support) if support else None
        by_domain[domain] = value
    out = {"battery_count": len(rows), "domain_count": len(by_domain),
           "valid_point_count": sum(r["valid_points"] for r in rows),
           "weighting": "battery_mean_within_domain_then_equal_domain; one_task_only",
           "units": {"mape_percent": "percent", "mae_rmse_bias": "real_SOH_fraction",
                     "mse_level_residual": "real_SOH_fraction_squared", "tau": "record_offset_99_plus_tau"},
           "by_domain": by_domain}
    for metric in ("mape_percent", "mae", "rmse", "bias", "level_mse", "residual_mse", "mse"):
        out["primary_mape_percent" if metric == "mape_percent" else metric] = mean(r[metric] for r in by_domain.values())
    for tau in TAUS:
        support = [r for r in by_domain.values() if r[f"tau{tau}_support_batteries"]]
        out[f"tau{tau}_support_domains"] = len(support)
        out[f"tau{tau}_support_batteries"] = sum(r[f"tau{tau}_support_batteries"] for r in by_domain.values())
        for metric in ("mape_percent", "mae"):
            out[f"tau{tau}_{metric}"] = mean(r[f"tau{tau}_{metric}"] for r in support) if support else None
    return out


class Comparison:
    def __init__(self):
        self.count = 0
        self.max_absolute_difference = 0.
        self.max_mse_identity_difference = 0.

    def equal(self, a, b):
        if isinstance(a, dict):
            need(isinstance(b, dict) and set(a) == set(b), "DICTIONARY_SCHEMA_MISMATCH")
            for key in a:
                self.equal(a[key], b[key])
        elif isinstance(a, list):
            need(isinstance(b, list) and len(a) == len(b), "LIST_SCHEMA_MISMATCH")
            for x, y in zip(a, b):
                self.equal(x, y)
        else:
            self.count += 1
            if isinstance(a, float):
                need(isinstance(b, (int, float)) and not isinstance(b, bool)
                     and math.isfinite(a) and math.isfinite(float(b)), "NONFINITE_COMPARISON")
                difference = abs(a - float(b))
                self.max_absolute_difference = max(self.max_absolute_difference, difference)
                need(math.isclose(a, float(b), abs_tol=ATOL, rel_tol=RTOL), "NUMERIC_METRIC_MISMATCH")
            else:
                need(type(a) is type(b) and a == b, "EXACT_FIELD_MISMATCH")

    def identity(self, mse, level, residual):
        difference = abs(mse - math.fsum([level, residual]))
        self.max_mse_identity_difference = max(self.max_mse_identity_difference, difference)
        need(math.isclose(mse, level + residual, abs_tol=ATOL, rel_tol=RTOL), "MSE_DECOMPOSITION_MISMATCH")


def select_units(lock, receipts):
    expected = [{"unit_id": f"outer_{outer}__inner_{inner}__{arm}__seed{seed}",
                 "task": {"outer_fold": outer, "inner_holdout": inner}, "arm": arm,
                 "seed": seed, "stage": "P0" if seed == 42 else "P1"}
                for seed in (42, 3407) for outer, inner in TASKS for arm in ARMS]
    need(lock["units"] == expected and lock["arms"] == list(ARMS), "LOCK_MATRIX_CHANGED")
    need(lock["P0_fits"] == 8 and lock["P1_conditional_fits"] == 8 and lock["max_formal_fits"] == 16,
         "LOCK_BUDGET_CHANGED")
    p1_started = any(u["unit_id"] in receipts for u in expected if u["stage"] == "P1")
    selected = expected if p1_started else expected[:8]
    need(all(u["unit_id"] in receipts and receipts[u["unit_id"]].get("status") == "COMPLETE" for u in selected),
         "INCOMPLETE_STAGE_NO_PACKS_MAY_BE_OPENED")
    return selected


def verify(public=PUBLIC, private=PRIVATE):
    public, private = Path(public), Path(private)
    lock_path = public / "EXECUTION_LOCK.json"
    lock, lock_sha = read(lock_path), sha(lock_path)
    need(lock["status"] == "FROZEN_SOURCE_ONLY_QUALIFICATION"
         and lock["scope"] == "RETROSPECTIVE_EXISTING_L_ONLY", "WRONG_LOCK_SCOPE")
    need(lock["inner_array_reads_allowed"] == 0 and lock["outer_access_allowed"] == 0, "WRONG_ROLE_CONTRACT")
    code_checks = 0
    for field in ("parent_code_sha256", "code_sha256"):
        for relative, expected in lock[field].items():
            need(sha(child(ROOT, relative)) == expected, "FROZEN_CODE_HASH_CHANGED")
            code_checks += 1
    need(sha(REPORT / "PROTOCOL.md") == lock["protocol_sha256"], "PROTOCOL_HASH_CHANGED")
    need(sha(REPORT / "ENGINEERING_ACCEPTANCE.json") == lock["acceptance_sha256"], "ACCEPTANCE_HASH_CHANGED")
    need(sha(ROOT / "configs/N36_MECHANISM_EXECUTION_LOCK.json") == lock["parent_lock_sha256"], "PARENT_LOCK_CHANGED")
    receipts = {u["unit_id"]: read(public / u["unit_id"] / "source_receipt.json")
                for u in lock["units"] if (public / u["unit_id"] / "source_receipt.json").is_file()}
    selected = select_units(lock, receipts)  # Full stage barrier before any pack/row decode.
    phase = "P1" if len(selected) == 16 else "P0"
    decision_path = public / f"{phase}_DECISION.json"
    decision = read(decision_path)
    need(decision["stage"] == phase and decision["lock_sha256"] == lock_sha
         and decision["status"] in {"PASS_QUALIFICATION_ONLY", "STOP_THIS_CONSTRUCTION"}, "COMPLETED_DECISION_REQUIRED")
    if phase == "P1":
        previous = read(public / "P0_DECISION.json")
        need(previous["status"] == "PASS_QUALIFICATION_ONLY" and previous["lock_sha256"] == lock_sha,
             "P1_REQUIRES_P0_PASS")
    destination = private / "independent_fsum_verification"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"scope": "posthoc_fsum_no_model", "lock_sha256": lock_sha,
                   "script_sha256": sha(Path(__file__))}, stream)
        stream.write("\n")
    audit, recomputed, pair_metadata = Comparison(), {}, {}
    files_checked = bytes_hashed = total_epochs = total_updates = battery_occurrences = 0
    receipt_hashes, artifact_hashes = {}, {}
    try:
        # Check all completed identities/artifacts first, before any pack decode.
        for unit in selected:
            uid, rc = unit["unit_id"], receipts[unit["unit_id"]]
            need(rc["unit"] == unit and rc["lock_sha256"] == lock_sha, "RECEIPT_IDENTITY_CHANGED")
            need(rc["inner_evaluations"] == rc["outer_evaluations"] == 0, "FORBIDDEN_ROLE_RECEIPT")
            init = lock["initialization"][str(unit["seed"])]
            need(init[ARMS[0]] == init[ARMS[1]], "LOCK_INITIAL_STATE_OR_STRUCTURE_DIFFERS")
            need(rc["parameters"] == init[unit["arm"]]["parameters"] == rc["active_parameters"], "PARAMETER_COUNT_MISMATCH")
            directory = private / "runs" / uid
            artifacts = rc["private_artifact_sha256"]
            need(REQUIRED.issubset(artifacts), "MISSING_REQUIRED_ARTIFACT_BINDING")
            need({p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} == set(artifacts),
                 "UNREGISTERED_RUN_ARTIFACT")
            for relative, expected in artifacts.items():
                path = child(directory, relative)
                need(sha(path) == expected, "UNIT_ARTIFACT_HASH_CHANGED")
                files_checked += 1; bytes_hashed += path.stat().st_size
            receipt_hashes[uid] = sha(public / uid / "source_receipt.json")
            artifact_hashes[uid] = artifacts
        for unit in selected:
            uid, rc = unit["unit_id"], receipts[unit["unit_id"]]
            directory = private / "runs" / uid
            history, orders, ledger = read(directory / "history.json"), read(directory / "orders.json"), read(directory / "execution_ledger.json")
            replay = read(directory / "replay.json")
            epochs = rc["epochs_ran"]
            need(1 <= epochs <= 40 and len(history) == len(orders) == epochs, "INVALID_EPOCH_COUNTS")
            need([x["epoch"] for x in history] == list(range(1, epochs + 1)), "HISTORY_EPOCH_ORDER")
            need([x["epoch"] for x in orders] == list(range(1, epochs + 1)), "SHUFFLE_EPOCH_ORDER")
            need(rc["training_order_hashes"] == orders, "PRIVATE_PUBLIC_ORDER_DIFFERS")
            values = [x["source_val_primary_mape_percent"] for x in history]
            need(all(math.isfinite(v) for v in values), "NONFINITE_SELECTION_HISTORY")
            need(rc["selected_epoch"] == min(range(epochs), key=lambda i: values[i]) + 1, "STRICT_EARLIEST_CHECKPOINT_SELECTION_DIFFERS")
            manifests = [x for x in lock["input_manifest"] if x["task"] == unit["task"]]
            need(len(manifests) == 1, "TASK_MANIFEST_NOT_UNIQUE")
            manifest = manifests[0]
            count = manifest["roles"]["train"]["count"]
            need(all(x["sample_count"] == count for x in orders), "SHUFFLE_SUPPORT_DIFFERS")
            need(rc["optimizer_updates"] == epochs * math.ceil(count / 32), "UPDATE_COUNT_DIFFERS")
            need(ledger == {"optimizer_updates": rc["optimizer_updates"], "attempts": 1,
                            "status": "COMPLETE", "epochs": epochs}, "EXECUTION_LEDGER_DIFFERS")
            need(replay == rc["replay"] and replay["status"] == "PASS"
                 and replay["model_reconstruction_max_abs_difference"] == 0
                 and 0 <= replay["old_primary_vs_float64_difference_pp"] <= 1e-4, "EXISTING_REPLAY_RECEIPT_DIFFERS")
            with np.load(directory / "source_validation_predictions.npz", allow_pickle=False) as archive:
                pack = {key: archive[key] for key in ("prediction", "target", "mask", "ids", "domains")}
            expected_arrays = manifest["roles"]["val"]["array_sha256"]
            need(len(pack["prediction"]) == manifest["roles"]["val"]["count"], "VALIDATION_COUNT_DIFFERS")
            for key in ("target", "ids", "domains"):
                need(digest(pack[key]) == expected_arrays[key], "SAVED_PACK_SOURCE_ARRAY_HASH_DIFFERS")
            need(not np.any(pack["mask"][:, :100]), "SAVED_SCORE_PACK_PREFIX_MASK_NOT_FALSE")
            rows = independent_rows(**pack)
            saved_rows = read(directory / "metrics_by_battery.json")
            need(len(rows) == len(saved_rows), "SAVED_ROWS_COUNT_DIFFERS")
            saved = {(x["domain"], x["id"]): x for x in saved_rows}
            need(len(saved) == len(saved_rows), "SAVED_ROWS_DUPLICATE_IDENTITY")
            need(set(saved) == {(x["domain"], x["id"]) for x in rows}, "SAVED_ROWS_COHORT_DIFFERS")
            for row in rows:
                audit.equal(row, saved[(row["domain"], row["id"])])
                audit.identity(row["total_mse"], row["level_mse"], row["residual_mse"])
            aggregate = independent_aggregate(rows)
            stored = dict(rc["source_validation"])
            need("prior_observation_mse" in stored and math.isfinite(stored.pop("prior_observation_mse")), "AUX_SUMMARY_FIELD_MISSING")
            audit.equal(aggregate, stored)
            audit.identity(aggregate["mse"], aggregate["level_mse"], aggregate["residual_mse"])
            audit.equal(aggregate["primary_mape_percent"], float(values[rc["selected_epoch"] - 1]))
            task_key = (unit["task"]["outer_fold"], unit["task"]["inner_holdout"], unit["seed"])
            pair_metadata.setdefault(task_key, {})[unit["arm"]] = (orders, rows)
            recomputed[uid] = {"rows": rows, "aggregate": aggregate}
            total_epochs += epochs; total_updates += rc["optimizer_updates"]; battery_occurrences += len(rows)
        shared_epochs_checked = 0
        for arms in pair_metadata.values():
            need(set(arms) == set(ARMS), "INCOMPLETE_MATCHED_PAIR")
            (order_a, rows_a), (order_b, rows_b) = (arms[arm] for arm in ARMS)
            shared = min(len(order_a), len(order_b))
            need(order_a[:shared] == order_b[:shared], "MATCHED_SHARED_EPOCH_SHUFFLE_DIFFERS")
            support = lambda rows: {(x["domain"], x["id"]): (x["valid_points"], x["valid_support_sha256"], x["valid_target_sha256"]) for x in rows}
            need(support(rows_a) == support(rows_b), "MATCHED_LABEL_OR_SUPPORT_DIFFERS")
            shared_epochs_checked += shared
        detail = destination / "RECOMPUTED_ROWS.json"
        write(detail, recomputed)
        result = {"status": "PASS", "stage": phase, "source_units_verified": len(selected),
                  "source_pack_decodes": len(selected), "battery_occurrences_scored_not_independent_cells": battery_occurrences,
                  "scalar_comparisons": audit.count, "failed_comparisons": 0,
                  "maximum_absolute_metric_difference": audit.max_absolute_difference,
                  "maximum_mse_identity_difference": audit.max_mse_identity_difference,
                  "absolute_tolerance": ATOL, "relative_tolerance": RTOL,
                  "artifact_hash_checks": files_checked, "artifact_opaque_bytes_hashed": bytes_hashed,
                  "frozen_source_hash_checks": code_checks, "matched_initialization_manifest_pairs": len(pair_metadata),
                  "shared_shuffle_epochs_compared": shared_epochs_checked, "recorded_formal_epochs": total_epochs,
                  "recorded_formal_optimizer_updates": total_updates, "formal_attempts_per_unit": 1,
                  "existing_model_restore_receipts_checked": len(selected),
                  "new_model_restore_calls": 0, "new_fits": 0, "new_optimizer_updates": 0, "new_model_forwards": 0,
                  "original_corpus_or_label_generation_decodes": 0, "inner_outer_array_decodes": 0,
                  "label_source": "already_saved_source_validation_prediction_pack",
                  "initialization_scope": "frozen_manifest_state_structure_hash_equality_and_receipt_parameter_counts; no_tensor_rehash",
                  "not_recomputed": ["prior_observation_mse", "checkpoint_tensor_state", "gate_decision", "remote_publication"],
                  "posthoc_verifier_outside_execution_lock": True, "does_not_change_gate": True,
                  "execution_lock_sha256": lock_sha, "decision_sha256": sha(decision_path),
                  "script_sha256": sha(Path(__file__)), "private_recomputed_rows_sha256": sha(detail),
                  "receipt_set_sha256": hashlib.sha256(json.dumps(receipt_hashes, sort_keys=True).encode()).hexdigest(),
                  "artifact_manifest_set_sha256": hashlib.sha256(json.dumps(artifact_hashes, sort_keys=True).encode()).hexdigest()}
        write(destination / "DONE.json", result)
        write(public / "INDEPENDENT_RECOMPUTATION.json", result)
        return result
    except Exception as error:
        write(destination / "FAILURE.json", {"status": "FAILED", "error_type": type(error).__name__,
                                             "reason": str(error), "lock_sha256": lock_sha,
                                             "new_fits": 0, "new_model_forwards": 0})
        raise


def self_test():
    # Artificial arrays only; no filesystem/production module/model access.
    target = np.ones((4, 5000), dtype=np.float64)
    prediction, mask = target.copy(), np.zeros_like(target, dtype=bool)
    mask[:, [149, 199]] = True
    prediction[:3, [149, 199]] += .05  # real errors .01, domain A.
    prediction[3, [149, 199]] += [.4, .5]  # .08/.10, domain B.
    rows = independent_rows(prediction, target, mask, ["a", "b", "c", "d"], ["A", "A", "A", "B"])
    aggregate = independent_aggregate(rows)
    checks = Comparison()
    checks.equal(aggregate["primary_mape_percent"], 5.)
    checks.equal(aggregate["mae"], .05)
    checks.equal(aggregate["rmse"], (.01 + math.sqrt(.0082)) / 2)
    checks.equal(rows[3]["tau50_mape_percent"], 8.)
    checks.equal(rows[3]["tau100_mape_percent"], 10.)
    for row in rows:
        checks.identity(row["total_mse"], row["level_mse"], row["residual_mse"])
    target[:, :100], prediction[:, :100] = np.nan, np.inf
    mask[:, :100] = True
    again = independent_rows(prediction, target, mask, ["a", "b", "c", "d"], ["A", "A", "A", "B"])
    checks.equal(rows, again)
    prediction[0, 149] = np.nan
    try:
        independent_rows(prediction, target, mask, ["a", "b", "c", "d"], ["A", "A", "A", "B"])
    except VerificationError:
        pass
    else:
        raise AssertionError("nonfinite valid prediction accepted")
    empty = np.zeros_like(mask)
    try:
        independent_rows(prediction, target, empty, ["a", "b", "c", "d"], ["A", "A", "A", "B"])
    except VerificationError:
        pass
    else:
        raise AssertionError("empty support accepted")
    return {"status": "PASS", "artificial_checks": ["manual_domain_weight_and_units", "per_battery_rmse",
            "tau99_plus_offset", "mse_identity", "masked_prefix_nonfinite", "valid_nonfinite_rejected", "empty_support_rejected"],
            "real_result_files_opened": 0, "fits": 0, "model_forwards": 0, "optimizer_updates": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--self-test", action="store_true")
    commands.add_argument("--run", action="store_true")
    parser.add_argument("--public-root", type=Path, default=PUBLIC)
    parser.add_argument("--private-root", type=Path, default=PRIVATE)
    args = parser.parse_args()
    result = self_test() if args.self_test else verify(args.public_root, args.private_root)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
