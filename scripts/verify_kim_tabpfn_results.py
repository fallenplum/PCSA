"""Independent stdlib/NumPy metrics on the hash-bound saved TabPFN score pack.

No production metrics/scorer/runner imports, source TARGETS reads, model loading,
fitting, forward calls or network refresh. Shared helpers are from the earlier
independent NumPy verifier, whose import has no I/O. This is not label decoding
or checkpoint replay; it independently recomputes errors from saved arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np

import verify_kim_information_results as independent

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PRIVATE = REPO / ".cache/autonomous_research_20261020/kim_tabpfn_source_v1/training"
DEFAULT_PUBLIC = REPO / "results/autonomous_research_20261020/kim_tabpfn_source_v1/training"
WINDOWS = independent.WINDOWS
SEEDS, INFOS, FUNCTIONS = independent.SEEDS, independent.INFOS, independent.FUNCTIONS
ATOL, RTOL = 1e-10, 1e-9
sha, read = independent.sha, independent.read


def raw_keys():
    return (independent.expected_grid_keys() | {f"GRU_H_SEED{s}" for s in SEEDS}
            | {f"TABPFN_{info}" for info in INFOS})


def units():
    return [dict(unit=f"T{fold * 4 + index + 1:03d}", fold=fold, information=info,
                 family="TABPFN", seed=42, expected_fits=1)
            for fold in range(3) for index, info in enumerate(INFOS)]


def comparison(new, base, cases, nboot):
    out = independent.comparison(new, base, cases, nboot)
    values = list(out["windows"].values())
    values += [v for section in (out["by_fold"], out["by_first_category"])
               for windows in section.values() for v in windows.values()]
    for value in values:
        value["unchanged_cells"] = value["paired_cells"] - value["improved_cells"] - value["worsened_cells"]
    return out


def calculate_expected(grids, target, mask, cases, nboot=10000):
    independent.checked_cases(cases)
    if set(grids) != raw_keys() or np.shape(target) != (len(cases), 20):
        raise ValueError("INDEPENDENT_EXACT_21_GRID_ARRAY_SET_REQUIRED")
    risks = {name: independent.error_risks(pred, target, mask) for name, pred in grids.items()}
    for info in INFOS:
        risks[f"MLP_{info}"] = independent.mean_seed_risks(
            risks[f"MLP_{info}_SEED42"], risks[f"MLP_{info}_SEED3407"])
    risks["GRU_H"] = independent.mean_seed_risks(risks["GRU_H_SEED42"], risks["GRU_H_SEED3407"])

    def pair(new, old):
        return comparison(risks[new], risks[old], cases, nboot)

    main = pair("TABPFN_HO", "GRU_H")
    result = dict(metric_unit="Ah", MAPE_unit="percent", bootstrap_resamples=nboot, bootstrap_seed=2024,
        source_development_labels_previously_exposed=True,
        pfn_reduction="score_fixed_8_member_mean_residual_prediction",
        neural_reference_reduction="mean_cell_seed_risk_not_prediction_ensemble",
        models={name: independent.summaries(r, cases) for name, r in risks.items()},
        primary=dict(name="TABPFN_HO_vs_GRU_H", metric="group_equal_full_MAE_Ah", primary_window="full",
            gain_sign="GRU_H_minus_TABPFN_HO", fixed_reference="old_project_GRU_H_seed_risk_mean",
            primary_result=main["windows"]["full"], comparison=main),
        secondary=dict(
            information_chain={f"TABPFN_{new}_vs_{old}": pair(f"TABPFN_{new}", f"TABPFN_{old}")
                               for new, old in (("HP", "HF"), ("HC", "HP"), ("HO", "HC"))},
            same_information_direct={f"TABPFN_{info}_vs_{family}_{info}": pair(f"TABPFN_{info}", f"{family}_{info}")
                                     for info in INFOS for family in ("ET", "MLP")},
            ho_vs_gru_seed={str(seed): pair("TABPFN_HO", f"GRU_H_SEED{seed}") for seed in SEEDS},
            history_function_context={f"TABPFN_HF_vs_{name}": pair("TABPFN_HF", name) for name in FUNCTIONS}),
        interpretation_status="DESCRIPTIVE_EXTERNAL_BASELINE_NO_ADVANCEMENT_GATE",
        legacy_STOP_decisions_preserved=True,
        limitations=["external_pretraining_capacity_and_prediction_ensemble_not_compute_matched",
            "given_plan_scenario_not_unknown_future", "record_order_not_physical_chronology_or_online",
            "query_rows_and_ensemble_members_not_independent_cells",
            "h1_to14_summary_determines_prefix_order", "different_cells_not_same_state_branch",
            "fixed_prediction_group_CI_not_retraining_selection_or_independent_confirmation"])
    result["unit_metrics"] = {u["unit"]: dict(unit_spec=u, windows={
        w: independent.aggregate(risks[f"TABPFN_{u['information']}"], cases, w,
                                 [i for i, c in enumerate(cases) if c["fold"] == u["fold"]])
        for w in WINDOWS}) for u in units()}
    return independent.public_expected(result), risks


def provenance(private_root, public_root, scoring_done_sha256):
    """Metadata and opaque saved-pack SHA only, before numerical decoding."""
    p, u = Path(private_root), Path(public_root)
    if sha(u / "SCORING_DONE.json") != scoring_done_sha256:
        raise ValueError("EXPLICIT_COMPLETED_SCORING_SHA_REQUIRED")
    done, actual = read(u / "SCORING_DONE.json"), read(u / "TABPFN_RESULTS.json")
    if (done.get("status") != "COMPLETE_TABPFN_EXTERNAL_BASELINE_SCORING"
            or done.get("public_results_sha256") != sha(u / "TABPFN_RESULTS.json")
            or actual.get("schema") != "KIM_TABPFN_RESULTS_V1"
            or actual.get("status") != "SCORED_EXPOSED_SOURCE_OOF_EXTERNAL_BASELINE"):
        raise ValueError("INDEPENDENT_COMPLETED_TABPFN_SCORE_REQUIRED")
    lock, public = read(p / "LOCK.json"), read(u / "EXECUTION_LOCK.json")
    freeze, attest = read(u / "PREDICTION_FREEZE.json"), read(u / "PUBLICATION_ATTESTATION.json")
    expected_names = {x["unit"] for x in units()}
    if (lock.get("units") != units() or public.get("private_lock_sha256") != sha(p / "LOCK.json")
            or freeze.get("status") != "ALL_12_CONTEXT_GRIDS_FROZEN_NOT_SCORED"
            or freeze.get("schema") != "KIM_TABPFN_PREDICTION_FREEZE_V1"
            or freeze.get("private_lock_sha256") != sha(p / "LOCK.json")
            or freeze.get("public_execution_lock_sha256") != sha(u / "EXECUTION_LOCK.json")
            or any(freeze.get(k) != v for k, v in dict(completed_final_units=12, completed_context_fits=12,
                prediction_calls=24, optimizer_updates=0, scaler_fits=0, heldout_target_decodes=0).items())
            or set(freeze.get("unit_receipt_sha256", {})) != expected_names
            or set(freeze.get("grid_sha256", {})) != expected_names):
        raise ValueError("INDEPENDENT_TWELVE_CONTEXT_BARRIER_REQUIRED")
    if (attest.get("schema") != "KIM_TABPFN_PREDICTION_PUBLICATION_V1"
            or attest.get("status") != "VERIFIED_BARRIER_PUBLICATION"
            or attest.get("remote_url") != "https://github.com/fallenplum/PCSA.git"
            or attest.get("branch") != "codex/autonomous-research-20261020"
            or attest.get("prediction_freeze_sha256") != sha(u / "PREDICTION_FREEZE.json")
            or attest.get("execution_lock_sha256") != sha(u / "EXECUTION_LOCK.json")
            or done.get("publication", {}).get("barrier_commit") != attest.get("barrier_commit")
            or done.get("publication", {}).get("prediction_freeze_sha256") != sha(u / "PREDICTION_FREEZE.json")
            or actual.get("publication") != done.get("publication")):
        raise ValueError("INDEPENDENT_SAVED_TABPFN_PUBLICATION_BINDING")
    private_done = read(p / "scoring/DONE.json")
    if any(private_done.get(k) != v for k, v in done.items()):
        raise ValueError("INDEPENDENT_PRIVATE_PUBLIC_SCORE_COMPLETION")
    pack = p / "scoring/SCORED_PREDICTIONS_LABELS_MASKS.npz"
    metadata = p / "scoring/CELL_METADATA.json"
    if (sha(pack) != actual.get("private_scored_pack_sha256")
            or private_done.get("private_outputs", {}).get(pack.name) != sha(pack)
            or private_done.get("private_outputs", {}).get(metadata.name) != sha(metadata)):
        raise ValueError("INDEPENDENT_SAVED_ARRAY_OR_METADATA_SHA")
    cases = read(metadata)
    if cases != independent.checked_cases(lock["cases"], formal=True):
        raise ValueError("INDEPENDENT_SAVED_ROW_METADATA_DRIFT")
    counts = dict(context_fit_attempts=0, completed_context_fits=0, prediction_attempts=0,
                  completed_predictions=0, optimizer_updates=0, source_TARGETS_files_opened=0,
                  heldout_target_decodes=0, scaler_fits=0)
    for unit in units():
        path = u / "units" / (unit["unit"] + ".json")
        receipt = read(path)
        expected = dict(context_fit_attempts=1, completed_context_fits=1, prediction_attempts=2,
                        completed_predictions=2, optimizer_updates=0, source_TARGETS_files_opened=0,
                        heldout_target_decodes=0)
        if (sha(path) != freeze["unit_receipt_sha256"][unit["unit"]]
                or receipt.get("status") != "COMPLETE" or receipt.get("unit_spec") != unit
                or receipt.get("predictions_sha256") != freeze["grid_sha256"][unit["unit"]]
                or receipt.get("counters") != expected or receipt.get("scaler_fits") != 0):
            raise ValueError("INDEPENDENT_TWELVE_PUBLIC_CONTEXT_RECEIPTS")
        for k, value in expected.items():
            counts[k] += value
    if actual.get("formal_context_accounting") != counts:
        raise ValueError("INDEPENDENT_PUBLISHED_CONTEXT_ACCOUNTING")
    return actual, cases, counts


def saved_arrays(private_root):
    with np.load(Path(private_root) / "scoring/SCORED_PREDICTIONS_LABELS_MASKS.npz", allow_pickle=False) as pack:
        if set(pack.files) != {"target_Ah", "mask"} | {"prediction_" + k for k in raw_keys()}:
            raise ValueError("INDEPENDENT_21_SAVED_GRID_KEYS_REQUIRED")
        target, mask = np.asarray(pack["target_Ah"], dtype=np.float64), np.asarray(pack["mask"])
        grids = {k: np.asarray(pack["prediction_" + k], dtype=np.float64) for k in raw_keys()}
    if (target.shape != (72, 20) or mask.shape != target.shape or mask.dtype != np.bool_
            or not np.isfinite(target[mask]).all() or (target[mask] <= 0).any()
            or any(v.shape != target.shape or not np.isfinite(v).all() for v in grids.values())):
        raise ValueError("INDEPENDENT_SAVED_SHAPE_OR_SUPPORTED_VALUES")
    return grids, target, mask


def verify(private_root, public_root, *, scoring_done_sha256):
    p, u = Path(private_root).resolve(), Path(public_root).resolve()
    directory = p / "independent_recomputation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(single_attempt=True, verifier_sha256=sha(__file__), scoring_done_sha256=scoring_done_sha256), stream)
    try:
        actual, cases, counts = provenance(p, u, scoring_done_sha256)
        grids, target, mask = saved_arrays(p)
        expected, risks = calculate_expected(grids, target, mask, cases)
        if set(actual.get("models", {})) != set(expected["models"]):
            raise ValueError("INDEPENDENT_26_MODEL_SET_REQUIRED")
        for section in ("information_chain", "same_information_direct", "ho_vs_gru_seed", "history_function_context"):
            if set(actual.get("secondary", {}).get(section, {})) != set(expected["secondary"][section]):
                raise ValueError("INDEPENDENT_REGISTERED_SECONDARY_SET_REQUIRED")
        expected.update(schema="KIM_TABPFN_RESULTS_V1", status="SCORED_EXPOSED_SOURCE_OOF_EXTERNAL_BASELINE",
                        formal_context_accounting=counts, reused_reference_prediction_grids=17,
                        new_fits_during_scoring=0, new_model_forwards_during_scoring=0,
                        new_optimizer_updates_during_scoring=0, new_analytic_estimations=0,
                        original_TARGETS_file_decodes_during_scoring=0, sealed_or_outer_evaluations=0)
        audit = independent.ComparisonAudit(ATOL, RTOL)
        audit.compare(expected, actual)
        shape_errors = [float(np.max(np.abs(v["mse"][good] - v["level_mse"][good]
                                        - v["residual_mse"][good] - v["cross_term"][good])))
                        for windows in risks.values() for v in windows.values()
                        if (good := v["shape_support"] > 0).any()]
        result = dict(schema="KIM_TABPFN_INDEPENDENT_RECOMPUTATION_V1",
            status="PASS" if not audit.failures else "FAIL_RECOMPUTATION", atol=ATOL, rtol=RTOL,
            comparisons=audit.compared, failure_count=len(audit.failures), failures=audit.failures,
            maximum_absolute_numeric_difference=audit.max_absolute_numeric_difference,
            maximum_shape_identity_difference=max(shape_errors, default=0.),
            registered_cells=72, original_groups=24, raw_grids=21, evaluated_models=26, windows=list(WINDOWS),
            formal_context_accounting=counts, new_fits=0, model_forwards=0, optimizer_updates=0,
            original_records_decoded=0, original_TARGETS_files_opened=0, weight_deserializations=0,
            saved_scored_pack_used_as_error_source=True, model_replay_performed=False,
            remote_publication_reverified=False,
            independently_recomputed=["all_models_and_unit_summaries", "primary", "all_fixed_secondary_comparisons",
                "six_windows_folds_first_categories", "original_group_equal_seed_risks", "fixed_prediction_group_bootstrap"],
            not_independently_recomputed=["source_label_provenance_reassembly", "private_per_cell_metric_tables",
                "model_forward_or_context_fit", "pretraining_or_universal_query_independence"],
            scoring_done_sha256=sha(u / "SCORING_DONE.json"), public_results_sha256=sha(u / "TABPFN_RESULTS.json"),
            scored_pack_sha256=sha(p / "scoring/SCORED_PREDICTIONS_LABELS_MASKS.npz"),
            metadata_sha256=sha(p / "scoring/CELL_METADATA.json"),
            publication_attestation_sha256=sha(u / "PUBLICATION_ATTESTATION.json"),
            prediction_freeze_sha256=sha(u / "PREDICTION_FREEZE.json"),
            verifier_sha256=sha(__file__), independent_helper_sha256=sha(independent.__file__),
            python=platform.python_version(), numpy=np.__version__,
            scope="independent_numpy_metrics_on_hash_bound_saved_arrays_not_independent_label_decoding_or_model_replay")
        output = u / "INDEPENDENT_RECOMPUTATION.json"
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        with (directory / "DONE.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(status=result["status"], public_receipt_sha256=sha(output)), stream)
        return result
    except Exception as exc:
        with (directory / "FAILURE.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(status="HALT_NO_AUTOMATIC_RETRY", error_class=type(exc).__name__, error=str(exc)), stream)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--public-root", type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument("--scoring-done-sha256", required=True)
    args = parser.parse_args(argv)
    result = verify(args.private_root, args.public_root, scoring_done_sha256=args.scoring_done_sha256)
    print(json.dumps({k: result[k] for k in ("status", "comparisons", "failure_count", "new_fits", "model_forwards")}))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(dict(status="HALT_RECOMPUTATION", error_class=type(exc).__name__)))
        raise SystemExit(1)
