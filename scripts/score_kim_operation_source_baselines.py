"""One-shot scoring of the frozen Kim source baseline qualification.

No fitting of shared models, checkpoint loading or model forward is performed.
All 36 published prediction grids must be verified before held-target decoding.
Three prefix-only function grids are separately frozen before target access.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

import kim_operation_metrics as metrics
import run_kim_operation_source_baselines as runner


REPO = Path(__file__).resolve().parents[1]
PCSA_URL = "https://github.com/fallenplum/PCSA.git"
BRANCH = "codex/autonomous-research-20261020"
FUNCTION_NAMES = ("HOLD", "ANCHORED_OLS", "ANCHORED_QUADRATIC")
FAMILIES = ("RIDGE", "ET", "MLP", "GRU")
SEEDS = (42, 3407)
STRONG_H_ORDER = ("RIDGE_H", "ET_H", "MLP_H", "GRU_H", *FUNCTION_NAMES)


def identity():
    paths = (Path(__file__), REPO / "scripts/kim_operation_metrics.py",
             REPO / "tests/test_kim_operation_source_scorer.py", runner.PROTOCOL)
    return {p.relative_to(REPO).as_posix(): runner.sha(p) for p in paths}


def _git(args):
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False)
    if result.returncode:
        # Full stderr is retained only inside the private score failure receipt.
        raise RuntimeError("READ_ONLY_GIT_VERIFICATION_FAILED: " + result.stderr.decode("utf-8", "replace"))
    return result.stdout


def _relative_public(path):
    return Path(path).resolve().relative_to(REPO.resolve()).as_posix()


def verify_publication(public_root, expected_remote_head):
    """Read-only Git/remote checks; no origin lookup, fetch or config mutation."""
    if not isinstance(expected_remote_head, str) or not re.fullmatch("[0-9a-f]{40}", expected_remote_head):
        raise ValueError("EXPECTED_REMOTE_HEAD_REQUIRED")
    public_root = Path(public_root)
    freeze_path = public_root / "PREDICTION_FREEZE.json"
    lock_path = public_root / "EXECUTION_LOCK.json"
    attest_path = public_root / "PUBLICATION_ATTESTATION.json"
    freeze, lock, attest = map(runner.read_json, (freeze_path, lock_path, attest_path))
    barrier_commit = attest.get("barrier_commit")
    if (attest.get("schema") != "KIM_SOURCE_PREDICTION_PUBLICATION_V1"
            or attest.get("status") != "VERIFIED_BARRIER_PUBLICATION"
            or attest.get("remote_url") != PCSA_URL or attest.get("branch") != BRANCH
            or not isinstance(barrier_commit, str) or not re.fullmatch("[0-9a-f]{40}", barrier_commit)
            or attest.get("verified_remote_head_at_barrier") != barrier_commit
            or attest.get("prediction_freeze_sha256") != runner.sha(freeze_path)
            or attest.get("execution_lock_sha256") != runner.sha(lock_path)):
        raise ValueError("PUBLICATION_ATTESTATION_BINDING_MISMATCH")
    remote = _git(["ls-remote", PCSA_URL, "refs/heads/" + BRANCH]).decode("ascii").splitlines()
    if remote != [expected_remote_head + "\trefs/heads/" + BRANCH]:
        raise ValueError("EXPECTED_REMOTE_HEAD_MISMATCH")
    _git(["merge-base", "--is-ancestor", barrier_commit, expected_remote_head])
    for commit, path, local in ((barrier_commit, freeze_path, freeze),
                                (barrier_commit, lock_path, lock),
                                (expected_remote_head, attest_path, attest)):
        # Semantic JSON comparison permits Git LF/worktree CRLF without treating
        # changed scientific content as a newline-only difference.
        if json.loads(_git(["show", f"{commit}:{_relative_public(path)}"]).decode("utf-8")) != local:
            raise ValueError("PUBLISHED_JSON_CONTENT_MISMATCH")
    for relative in identity():
        published_text = _git(["show", f"{expected_remote_head}:{relative}"]).decode("utf-8").replace("\r\n", "\n")
        local_text = (REPO / relative).read_text(encoding="utf-8").replace("\r\n", "\n")
        if published_text != local_text:
            raise ValueError("SCORER_IMPLEMENTATION_NOT_PUBLISHED_AT_EXPECTED_HEAD")
    return {"verified_remote_head": expected_remote_head, "barrier_commit": barrier_commit,
            "prediction_freeze_sha256": runner.sha(freeze_path),
            "publication_attestation_sha256": runner.sha(attest_path)}


def _fit_tags(family):
    if family in ("MLP", "GRU"):
        return {"I0", "I1", "FINAL"}
    candidates = 3 if family == "RIDGE" else 2
    return {f"C{c}_I{i}" for c in range(candidates) for i in range(2)} | {"FINAL"}


def audit_fit_accounting(lock, private_root, public_root):
    """Reconcile 144 FIT_DONE files with unit ledgers/public receipts, without replay."""
    totals = dict(shared_fit_attempts=0, completed_shared_fits=0, scaler_fits=0,
                  sklearn_fits=0, neural_trainings=0, optimizer_updates=0, completed_epochs=0)
    for unit in lock["units"]:
        receipt = runner.verify_completed(unit, private_root, public_root)
        directory = Path(private_root) / "units" / unit["unit"]
        ledger = runner.read_json(directory / "FIT_LEDGER.json")
        tags = _fit_tags(unit["family"])
        if (not isinstance(ledger, list) or len(ledger) != unit["expected_fits"]
                or {j.get("job") for j in ledger} != tags
                or {p.name for p in (directory / "fits").iterdir() if p.is_dir()} != tags
                or (directory / "FAILURE.json").exists()):
            raise ValueError("UNREGISTERED_OR_FAILED_FIT_ATTEMPT")
        unit_updates = unit_epochs = 0
        for job in ledger:
            fit_path = directory / "fits" / job["job"] / "FIT_DONE.json"
            fit = runner.read_json(fit_path)
            if (job.get("status") != "COMPLETE" or job.get("fit_done_sha256") != runner.sha(fit_path)
                    or job.get("result") != fit or fit.get("family") != unit["family"]
                    or fit.get("information") != unit["information"] or fit.get("seed") != unit["seed"]
                    or fit.get("exact_checkpoint_replay") is not True
                    or fit.get("maximum_replay_difference") != 0.0):
                raise ValueError("FIT_DONE_LEDGER_IDENTITY_MISMATCH")
            for field in ("shared_predictor_fit_attempts", "completed_shared_predictor_fits", "scaler_fits"):
                if type(fit.get(field)) is not int or fit[field] != 1:
                    raise ValueError("FIT_COUNT_MUST_BE_EXACT_INTEGER_ONE")
            expected_cells = 48 if job["job"] == "FINAL" else 24
            if fit.get("fitting_cells") != expected_cells or fit.get("fitting_groups") != expected_cells // 3:
                raise ValueError("FIT_REGISTERED_SUPPORT_DRIFT")
            for field in ("optimizer_updates", "completed_epochs"):
                if type(fit.get(field)) is not int or fit[field] < 0:
                    raise ValueError("INVALID_OPTIMIZER_OR_EPOCH_COUNT")
            if unit["family"] in ("MLP", "GRU"):
                initial = lock["initializations"][f"{unit['family']}_{unit['seed']}"]
                if (fit.get("initial_state_sha256") != initial["complete_initial_state_sha256"]
                        or fit.get("parameter_count") != initial["parameter_count"]):
                    raise ValueError("NEURAL_INITIALIZATION_DRIFT")
            elif fit["optimizer_updates"] != 0 or fit["completed_epochs"] != 0:
                raise ValueError("SKLEARN_OPTIMIZER_ACCOUNTING_INVALID")
            totals["shared_fit_attempts"] += 1
            totals["completed_shared_fits"] += 1
            totals["scaler_fits"] += 1
            totals["neural_trainings" if unit["family"] in ("MLP", "GRU") else "sklearn_fits"] += 1
            unit_updates += fit["optimizer_updates"]
            unit_epochs += fit["completed_epochs"]
        if unit_updates != receipt["optimizer_updates"] or unit_epochs != receipt["completed_epochs"]:
            raise ValueError("UNIT_TRAINING_TOTAL_MISMATCH")
        totals["optimizer_updates"] += unit_updates
        totals["completed_epochs"] += unit_epochs
    if (totals["shared_fit_attempts"] != 144 or totals["completed_shared_fits"] != 144
            or totals["scaler_fits"] != 144 or totals["sklearn_fits"] != 72 or totals["neural_trainings"] != 72):
        raise ValueError("FORMAL_144_FIT_ACCOUNTING_MISMATCH")
    return totals


def verified_prediction_barrier(private_root, public_root, expected_remote_head):
    lock = runner.verified_lock(private_root, public_root)  # Opaque target hashes only.
    freeze = runner.read_json(Path(public_root) / "PREDICTION_FREEZE.json")
    if (freeze.get("schema") != "KIM_SOURCE_PREDICTION_FREEZE_V1"
            or freeze.get("status") != "ALL_36_GRIDS_FROZEN_NOT_SCORED"
            or freeze.get("private_lock_sha256") != runner.sha(Path(private_root) / "LOCK.json")
            or freeze.get("public_execution_lock_sha256") != runner.sha(Path(public_root) / "EXECUTION_LOCK.json")
            or freeze.get("completed_final_units") != 36 or freeze.get("completed_shared_fits") != 144
            or freeze.get("heldout_target_decodes_for_scoring") != 0
            or freeze.get("outer_test_evaluations") != 0
            or freeze.get("publication_attestation_required_before_separate_scoring") is not True
            or set(freeze.get("grid_sha256", {})) != {u["unit"] for u in lock["units"]}
            or set(freeze.get("unit_receipt_sha256", {})) != {u["unit"] for u in lock["units"]}):
        raise ValueError("ALL_36_PREDICTION_BARRIER_REQUIRED")
    for unit in lock["units"]:
        receipt = runner.verify_completed(unit, private_root, public_root)
        if (freeze["unit_receipt_sha256"][unit["unit"]] != runner.sha(Path(public_root) / "units" / f"{unit['unit']}.json")
                or freeze["grid_sha256"][unit["unit"]] != receipt["predictions_sha256"]):
            raise ValueError("FROZEN_GRID_OR_RECEIPT_SHA_MISMATCH")
    publication = verify_publication(public_root, expected_remote_head)
    accounting = audit_fit_accounting(lock, private_root, public_root)
    return lock, publication, accounting


def function_grids(inputs):
    """Anchored prefix least squares on record offsets; never inspect targets.

    OLS fits Q_i-Q4 = a*(i-4), without intercept.  Quadratic uses [x,x²].
    Insufficient rank falls back quadratic->OLS->hold, determined only by the
    observed prefix.  Predictions are never clipped or selected by future loss.
    """
    q, mask = inputs.q_history, inputs.q_mask
    n = len(q)
    future = np.arange(1, 21, dtype=np.float64)
    past = np.arange(5, dtype=np.float64) - 4
    grids = {name: np.empty((n, 20), np.float64) for name in FUNCTION_NAMES}
    ledger = dict(registered_cells=n, analytic_estimation_attempts=2*n,
                  ols_solved=0, ols_fallback_to_hold=0, quadratic_solved=0,
                  quadratic_fallback_to_ols_or_hold=0, shared_model_fits=0,
                  optimizer_updates=0, model_forwards=0, future_labels_used=0,
                  coordinate="fixed_RPT_record_offsets_not_EFC_or_lifetime")
    for i in range(n):
        anchor = q[i, 4]
        x = past[mask[i]]
        y = q[i, mask[i]] - anchor
        denominator = float(x @ x)
        slope = float(x @ y) / denominator if denominator > 0 else 0.0
        ledger["ols_solved" if denominator > 0 else "ols_fallback_to_hold"] += 1
        grids["HOLD"][i] = anchor
        grids["ANCHORED_OLS"][i] = anchor + slope * future
        design = np.stack((x, x*x), axis=1)
        if np.linalg.matrix_rank(design) >= 2:
            coeff = np.linalg.lstsq(design, y, rcond=None)[0]
            grids["ANCHORED_QUADRATIC"][i] = anchor + coeff[0]*future + coeff[1]*future*future
            ledger["quadratic_solved"] += 1
        else:
            grids["ANCHORED_QUADRATIC"][i] = grids["ANCHORED_OLS"][i]
            ledger["quadratic_fallback_to_ols_or_hold"] += 1
    if any(not np.isfinite(v).all() for v in grids.values()):
        raise ValueError("NONFINITE_PREFIX_FUNCTION_GRID")
    return grids, ledger


def grid_key(unit):
    base = f"{unit['family']}_{unit['information']}"
    return base + f"_SEED{unit['seed']}" if unit["family"] in ("MLP", "GRU") else base


def frozen_shared_grids(lock, private_root):
    cases = lock["cases"]
    grids = {}
    for unit in lock["units"]:
        directory = Path(private_root) / "units" / unit["unit"]
        held = [c for c in cases if c["fold"] == unit["fold"]]
        expected_metadata = [{k: c[k] for k in ("uid", "group", "first_category", "fold", "rep", "order")} for c in held]
        if runner.read_json(directory / "HELDOUT_CASES.json") != expected_metadata:
            raise ValueError("FROZEN_GRID_CASE_ORDER_MISMATCH")
        with np.load(directory / "PREDICTIONS.npz", allow_pickle=False) as pack:
            if set(pack.files) != {"prediction_Ah"}:
                raise ValueError("FROZEN_GRID_KEYS")
            pred = np.asarray(pack["prediction_Ah"], dtype=np.float64)
        if pred.shape != (24, 20) or not np.isfinite(pred).all():
            raise ValueError("FROZEN_GRID_SHAPE_OR_FINITE")
        key = grid_key(unit)
        grid = grids.setdefault(key, np.full((len(cases), 20), np.nan))
        idx = [i for i, c in enumerate(cases) if c["fold"] == unit["fold"]]
        if np.isfinite(grid[idx]).any():
            raise ValueError("DUPLICATE_OOF_GRID_ASSIGNMENT")
        grid[idx] = pred
    if len(grids) != 12 or any(not np.isfinite(v).all() for v in grids.values()):
        raise ValueError("INCOMPLETE_ALL_FAMILY_SEED_OOF_GRIDS")
    return grids


def _public(value):
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if k not in {"by_group", "uid", "support_slots", "target_sha256"}}
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def _subset(records, field, value):
    return [r for r in records if r[field] == value]


def _summary(windows):
    full = windows["full"]
    return {"windows": {w: _public(metrics.aggregate_cells(r)) for w, r in windows.items()},
            "by_fold": {str(f): {w: _public(metrics.aggregate_cells(_subset(r, "fold", f))) for w, r in windows.items()}
                        for f in sorted({r["fold"] for r in full})},
            "by_first_category": {str(c): {w: _public(metrics.aggregate_cells(_subset(r, "first_category", c))) for w, r in windows.items()}
                                  for c in sorted({r["first_category"] for r in full})}}


def _comparison(new, base, nboot, strata=False):
    out = {"windows": {w: _public(metrics.paired_comparison(new[w], base[w], nboot=nboot)) for w in metrics.WINDOWS}}
    if strata:
        for field, label in (("fold", "by_fold"), ("first_category", "by_first_category")):
            out[label] = {str(v): {w: _public(metrics.paired_comparison(_subset(new[w], field, v),
                                     _subset(base[w], field, v), nboot=nboot)) for w in metrics.WINDOWS}
                          for v in sorted({r[field] for r in new["full"]})}
    return out


def qualification_gate(records, nboot=10000):
    risks = {name: metrics.aggregate_cells(records[name]["full"])["mae"] for name in STRONG_H_ORDER}
    if any(value is None for value in risks.values()):
        raise ValueError("PRIMARY_REFERENCE_REQUIRES_COMMON_SCORING_SUPPORT")
    strongest = min(STRONG_H_ORDER, key=lambda name: (risks[name], STRONG_H_ORDER.index(name)))
    main = _comparison(records["GRU_HDI"], records[strongest], nboot, strata=True)
    full = main["windows"]["full"]
    conditions = {
        "main_relative_gain_at_least_2_percent": None if full["relative_gain_percent"] is None else full["relative_gain_percent"] >= 2.0,
        "main_favorable_folds_at_least_2_of_3": sum(v["full"]["absolute_gain"] is not None and v["full"]["absolute_gain"] > 0
                                                   for v in main["by_fold"].values()) >= 2,
        "main_improved_cell_fraction_at_least_55_percent": full["improved_cell_fraction"] is not None and full["improved_cell_fraction"] >= .55,
        "main_group_ci95_lower_above_zero": full["absolute_gain_ci95"] is not None and full["absolute_gain_ci95"][0] > 0,
    }
    seed_pairs = {}
    for seed in SEEDS:
        pair = _comparison(records[f"GRU_HDI_SEED{seed}"], records[f"GRU_H_SEED{seed}"], nboot)
        seed_pairs[str(seed)] = pair
        ff, nn = pair["windows"]["full"], pair["windows"]["near"]
        conditions[f"seed_{seed}_DI_full_gain_positive"] = ff["absolute_gain"] is not None and ff["absolute_gain"] > 0
        conditions[f"seed_{seed}_DI_near_worsening_at_most_5_percent"] = (
            None if nn["baseline_mae"] is None or nn["baseline_mae"] == 0
            else nn["new_mae"] <= 1.05 * nn["baseline_mae"])
    decision = ("PASS_GRU_HDI_MECHANISM_CANDIDATE_ONLY" if all(v is True for v in conditions.values())
                else "INCONCLUSIVE_ZERO_REFERENCE_RISK" if any(v is None for v in conditions.values())
                else "STOP_GRU_HDI_CANDIDATE")
    return {"decision": decision, "conditions": conditions, "strongest_H_reference": strongest,
            "H_reference_group_equal_MAE_Ah": risks, "main_paired_comparison": main,
            "same_seed_GRU_DI_pairs": seed_pairs,
            "scope": "candidate_screen_not_general_DI_information_null_or_independent_test",
            "selected_reference_ci_scope": "conditional_on_fixed_predictions_and_selected_reference_not_retraining"}


def calculate_scores(grids, targets, mask, cases, nboot=10000):
    metadata = [{k: c[k] for k in metrics.META_KEYS} for c in cases]
    expected = {f"{family}_{info}" + (f"_SEED{seed}" if family in ("MLP", "GRU") else "")
                for family in FAMILIES for info in ("H", "HDI")
                for seed in (SEEDS if family in ("MLP", "GRU") else (2024,))} | set(FUNCTION_NAMES)
    if set(grids) != expected:
        raise ValueError("REGISTERED_MODEL_GRID_SET_MISMATCH")
    records = {name: {w: metrics.cell_metrics(grid, targets, mask, metadata, window=w) for w in metrics.WINDOWS}
               for name, grid in grids.items()}
    for family in ("MLP", "GRU"):
        for info in ("H", "HDI"):
            records[f"{family}_{info}"] = {w: metrics.combine_seed_metrics(
                {s: records[f"{family}_{info}_SEED{s}"][w] for s in SEEDS}) for w in metrics.WINDOWS}
    results = {
        "metric_unit": "Ah", "MAPE_unit": "percent", "bootstrap_seed": 2024, "bootstrap_resamples": nboot,
        "seed_reduction": "mean_cell_risk_before_group_aggregation_not_prediction_ensemble",
        "models": {name: _summary(windows) for name, windows in records.items()},
        "diagnostic_increment": {family: _comparison(records[f"{family}_HDI"], records[f"{family}_H"], nboot, strata=True)
                                 for family in FAMILIES},
        "same_information_recurrence_vs_direct": {
            f"GRU_{info}_vs_{family}_{info}": _comparison(records[f"GRU_{info}"], records[f"{family}_{info}"], nboot, strata=True)
            for info in ("H", "HDI") for family in ("MLP", "ET", "RIDGE")},
        "shared_vs_history_function": {
            f"{family}_{info}_vs_{function}": _comparison(records[f"{family}_{info}"], records[function], nboot)
            for family in FAMILIES for info in ("H", "HDI") for function in FUNCTION_NAMES},
        "gate": qualification_gate(records, nboot),
        "interpretation_limits": ["source_order_OOF_development_not_sealed_or_chemistry_generalization",
                                  "provided_record_order_not_certified_physical_chronology_or_online",
                                  "whole_order_holdout_does_not_hold_out_all_local_transitions",
                                  "provided_capacity_not_certified_SOH",
                                  "no_DI_candidate_gate_does_not_prove_DI_information_is_zero",
                                  "fixed_prediction_group_bootstrap_not_full_training_uncertainty"],
    }
    return results, records


def score(private_root, public_root, *, expected_remote_head):
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    directory = private_root / "scoring"
    directory.mkdir(parents=True, exist_ok=True)
    runner.new_json(directory / "CLAIM.json", {"single_attempt": True, "identity": identity(),
                    "expected_remote_head": expected_remote_head, "shared_fits": 0, "model_forwards": 0})
    stage = "VERIFY_ALL_PREDICTIONS_AND_PUBLICATION"
    try:
        lock, publication, accounting = verified_prediction_barrier(private_root, public_root, expected_remote_head)
        stage = "PREFIX_ONLY_FUNCTION_PREDICTION_FREEZE"
        inputs = runner.load_inputs(lock["cases"], Path(lock["product_root"]))
        functions, function_ledger = function_grids(inputs)
        if len(lock["cases"]) != 72 or function_ledger["analytic_estimation_attempts"] != 144:
            raise ValueError("REGISTERED_FUNCTION_ACCOUNTING_MISMATCH")
        np.savez_compressed(directory / "FUNCTION_GRIDS.npz", **functions)
        runner.new_json(directory / "FUNCTION_LEDGER.json", function_ledger)
        function_freeze = {"status": "PREFIX_ONLY_FUNCTION_GRIDS_FROZEN_BEFORE_SCORE_LABELS",
                           "private_lock_sha256": runner.sha(private_root / "LOCK.json"),
                           "function_grid_sha256": runner.sha(directory / "FUNCTION_GRIDS.npz"),
                           "function_ledger_sha256": runner.sha(directory / "FUNCTION_LEDGER.json"),
                           "input_products_digest": runner.digest_object([c["input_sha256"] for c in lock["cases"]]),
                           "functions": list(FUNCTION_NAMES), **function_ledger}
        runner.new_json(public_root / "FUNCTION_PREDICTION_FREEZE.json", function_freeze)
        # Decode only already-verified final prediction grids; no model loading.
        shared = frozen_shared_grids(lock, private_root)
        stage = "UNIFIED_HELDOUT_TARGET_DECODE_AFTER_ALL_FREEZES"
        target, mask = runner.load_targets(lock["cases"], Path(lock["product_root"]),
                                           allowed_ids={c["uid"] for c in lock["cases"]})
        grids = {**shared, **functions}
        np.savez_compressed(directory / "SCORED_PREDICTIONS_LABELS_MASKS.npz", target_Ah=target, mask=mask,
                            **{"prediction_" + key: value for key, value in grids.items()})
        runner.new_json(directory / "CELL_METADATA.json", [{k: c[k] for k in metrics.META_KEYS} for c in lock["cases"]])
        stage = "FIXED_METRICS_AND_PREREGISTERED_GATE"
        results, records = calculate_scores(grids, target, mask, lock["cases"])
        runner.new_json(directory / "ALL_CELL_METRICS.json", records)
        unit_metrics = {}
        for unit in lock["units"]:
            unit_metrics[unit["unit"]] = {"unit_spec": unit, "windows": {
                w: _public(metrics.aggregate_cells(_subset(records[grid_key(unit)][w], "fold", unit["fold"])))
                for w in metrics.WINDOWS}}
        results.update(schema="KIM_SOURCE_BASELINE_RESULTS_V1", status="SCORED_SOURCE_OOF",
                       scoring_identity=identity(), publication=publication, unit_metrics=unit_metrics,
                       formal_fit_accounting=accounting, function_accounting=function_ledger,
                       scorer_shared_model_fits=0, scorer_model_forwards=0, scorer_optimizer_updates=0,
                       sealed_or_outer_evaluations=0,
                       function_prediction_freeze_sha256=runner.sha(public_root / "FUNCTION_PREDICTION_FREEZE.json"),
                       private_scored_pack_sha256=runner.sha(directory / "SCORED_PREDICTIONS_LABELS_MASKS.npz"),
                       private_cell_metrics_sha256=runner.sha(directory / "ALL_CELL_METRICS.json"))
        runner.new_json(public_root / "BASELINE_RESULTS.json", _public(results))
        done = {"status": "COMPLETE_SOURCE_OOF_SCORING", "scoring_identity": identity(),
                "formal_shared_fits": 144, "new_shared_fits": 0, "new_model_forwards": 0,
                "new_optimizer_updates": 0, "analytic_prefix_estimation_attempts": 144,
                "publication": publication,
                "public_results_sha256": runner.sha(public_root / "BASELINE_RESULTS.json"),
                "private_outputs": {p.name: runner.sha(p) for p in directory.iterdir() if p.is_file()}}
        runner.new_json(directory / "DONE.json", done)
        runner.new_json(public_root / "SCORING_DONE.json", {k: v for k, v in done.items() if k != "private_outputs"})
        return {"status": done["status"], "formal_shared_fits": 144, "new_shared_fits": 0,
                "gate_decision": results["gate"]["decision"], "results_sha256": done["public_results_sha256"]}
    except Exception as exc:
        failure = {"status": "HALT_NO_AUTOMATIC_RESCORING", "stage": stage,
                   "error_class": type(exc).__name__, "error": str(exc),
                   "new_shared_fits": 0, "model_forwards": 0, "optimizer_updates": 0}
        runner.new_json(directory / "FAILURE.json", failure)
        runner.new_json(public_root / "SCORING_FAILURE.json", {k: v for k, v in failure.items() if k != "error"})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, default=runner.DEFAULT_PRIVATE)
    parser.add_argument("--public-root", type=Path, default=runner.DEFAULT_PUBLIC)
    parser.add_argument("--expected-remote-head", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(score(args.private_root, args.public_root, expected_remote_head=args.expected_remote_head),
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "HALT_NO_AUTOMATIC_RESCORING", "error_class": type(exc).__name__}))
        raise SystemExit(1)
