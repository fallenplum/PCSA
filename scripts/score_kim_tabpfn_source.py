"""Score the twelve published TabPFN grids; no fit/model load/forward.

Reference labels are reused from two already-scored private packs, not newly
decoded from source TARGETS. No legacy gate or performance advancement rule runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import traceback

import numpy as np

import kim_operation_metrics as metrics
import run_kim_tabpfn_source as runner
import score_kim_information_controls as information_score
import score_kim_operation_source_baselines as source_score

INFOS = ("HF", "HP", "HC", "HO")
SEEDS = (42, 3407)
FUNCTIONS = source_score.FUNCTION_NAMES
WINDOWS = dict(information_score.WINDOWS)
REFERENCE_KEYS = ({f"ET_{info}" for info in INFOS}
                  | {f"MLP_{info}_SEED{seed}" for info in INFOS for seed in SEEDS}
                  | {f"GRU_H_SEED{seed}" for seed in SEEDS} | set(FUNCTIONS))
PFN_KEYS = {f"TABPFN_{info}" for info in INFOS}
EXPECTED_RAW_KEYS = REFERENCE_KEYS | PFN_KEYS
public = source_score._public


def comparison(new, base, nboot=10000):
    result = information_score.comparison(new, base, nboot)
    windows = list(result["windows"].values())
    windows += [item for strata in (result["by_fold"], result["by_first_category"])
                for row in strata.values() for item in row.values()]
    for value in windows:
        value["unchanged_cells"] = value["paired_cells"] - value["improved_cells"] - value["worsened_cells"]
    return result


def calculate_scores(grids, target, mask, cases, nboot=10000):
    """Pure saved-array metrics. nboot override exists for artificial tests only."""
    if set(grids) != EXPECTED_RAW_KEYS:
        raise ValueError("EXACT_21_REGISTERED_GRID_SET_REQUIRED")
    if (np.shape(target) != (72, 20) or np.shape(mask) != (72, 20)
            or np.asarray(mask).dtype != np.dtype(bool) or len(cases) != 72):
        raise ValueError("SAME_72_CELL_20_SLOT_BOOLEAN_SUPPORT_REQUIRED")
    if len({case["group"] for case in cases}) != 24:
        raise ValueError("REGISTERED_24_ORIGINAL_GROUPS_REQUIRED")
    if any(np.shape(pred) != (72, 20) or not np.isfinite(pred).all() for pred in grids.values()):
        raise ValueError("ALL_GRID_SHAPES_AND_FINITE_VALUES_REQUIRED")
    metadata = [{key: case[key] for key in metrics.META_KEYS} for case in cases]
    records = {name: {window: information_score.records_for_window(pred, target, mask, metadata, window)
                      for window in WINDOWS} for name, pred in grids.items()}
    for info in INFOS:
        records[f"MLP_{info}"] = {window: metrics.combine_seed_metrics(
            {seed: records[f"MLP_{info}_SEED{seed}"][window] for seed in SEEDS}) for window in WINDOWS}
    records["GRU_H"] = {window: metrics.combine_seed_metrics(
        {seed: records[f"GRU_H_SEED{seed}"][window] for seed in SEEDS}) for window in WINDOWS}
    pair = lambda new, base: comparison(records[new], records[base], nboot)
    main = pair("TABPFN_HO", "GRU_H")
    result = dict(metric_unit="Ah", MAPE_unit="percent", bootstrap_resamples=nboot, bootstrap_seed=2024,
        source_development_labels_previously_exposed=True,
        pfn_reduction="score_fixed_8_member_mean_residual_prediction",
        neural_reference_reduction="mean_cell_seed_risk_not_prediction_ensemble",
        models={name: information_score.summary(windows) for name, windows in records.items()},
        primary=dict(name="TABPFN_HO_vs_GRU_H", metric="group_equal_full_MAE_Ah", primary_window="full",
            gain_sign="GRU_H_minus_TABPFN_HO", fixed_reference="old_project_GRU_H_seed_risk_mean",
            primary_result=main["windows"]["full"], comparison=main),
        secondary=dict(
            information_chain={f"TABPFN_{new}_vs_{base}": pair(f"TABPFN_{new}", f"TABPFN_{base}")
                               for new, base in (("HP", "HF"), ("HC", "HP"), ("HO", "HC"))},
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
    return public(result), records


def verify_publication(public_root, expected_remote_head):
    """Read-only remote/Git proof; no fetch, push, origin lookup or mutation."""
    if not isinstance(expected_remote_head, str) or re.fullmatch("[0-9a-f]{40}", expected_remote_head) is None:
        raise ValueError("FULL_EXPECTED_REMOTE_COMMIT_REQUIRED")
    public_root = Path(public_root)
    freeze = runner.read_json(public_root / "PREDICTION_FREEZE.json")
    lock = runner.read_json(public_root / "EXECUTION_LOCK.json")
    attest = runner.read_json(public_root / "PUBLICATION_ATTESTATION.json")
    barrier = attest.get("barrier_commit")
    if (attest.get("schema") != "KIM_TABPFN_PREDICTION_PUBLICATION_V1"
            or attest.get("status") != "VERIFIED_BARRIER_PUBLICATION"
            or attest.get("remote_url") != source_score.PCSA_URL or attest.get("branch") != source_score.BRANCH
            or not isinstance(barrier, str) or re.fullmatch("[0-9a-f]{40}", barrier) is None
            or attest.get("verified_remote_head_at_barrier") != barrier
            or attest.get("prediction_freeze_sha256") != runner.sha(public_root / "PREDICTION_FREEZE.json")
            or attest.get("execution_lock_sha256") != runner.sha(public_root / "EXECUTION_LOCK.json")):
        raise ValueError("PUBLICATION_ATTESTATION_BINDING_MISMATCH")
    expected_line = expected_remote_head + "\trefs/heads/" + source_score.BRANCH
    if source_score._git(["ls-remote", source_score.PCSA_URL, "refs/heads/" + source_score.BRANCH]).decode("ascii").splitlines() != [expected_line]:
        raise ValueError("EXPECTED_REMOTE_HEAD_MISMATCH")
    source_score._git(["merge-base", "--is-ancestor", barrier, expected_remote_head])
    for commit, name, value in ((barrier, "PREDICTION_FREEZE.json", freeze),
                                (barrier, "EXECUTION_LOCK.json", lock),
                                (expected_remote_head, "PUBLICATION_ATTESTATION.json", attest)):
        relative = (public_root / name).resolve().relative_to(runner.REPO.resolve()).as_posix()
        if json.loads(source_score._git(["show", f"{commit}:{relative}"]).decode("utf-8")) != value:
            raise ValueError("PUBLISHED_JSON_CONTENT_MISMATCH")
    for relative in runner.identity():
        published = source_score._git(["show", f"{expected_remote_head}:{relative}"]).decode("utf-8").replace("\r\n", "\n")
        if published != (runner.REPO / relative).read_text(encoding="utf-8").replace("\r\n", "\n"):
            raise ValueError("EXECUTION_CODE_NOT_PUBLISHED")
    return dict(verified_remote_head=expected_remote_head, barrier_commit=barrier,
                prediction_freeze_sha256=runner.sha(public_root / "PREDICTION_FREEZE.json"))


def context_accounting(lock, private_root, public_root):
    if lock["units"] != runner.make_units():
        raise ValueError("EXACT_REGISTERED_12_UNITS_REQUIRED")
    registered = {unit["unit"] for unit in lock["units"]}
    if {path.name for path in (Path(private_root) / "units").iterdir() if path.is_dir()} != registered:
        raise ValueError("UNREGISTERED_OR_MISSING_CONTEXT_DIRECTORY")
    totals = dict(context_fit_attempts=0, completed_context_fits=0, prediction_attempts=0,
                  completed_predictions=0, optimizer_updates=0, source_TARGETS_files_opened=0,
                  heldout_target_decodes=0, scaler_fits=0)
    for unit in lock["units"]:
        receipt = runner.verify_completed(unit, private_root, public_root)
        counters = receipt["counters"]
        expected = dict(context_fit_attempts=1, completed_context_fits=1, prediction_attempts=2,
                        completed_predictions=2, optimizer_updates=0, source_TARGETS_files_opened=0,
                        heldout_target_decodes=0)
        if counters != expected or receipt.get("scaler_fits") != 0 or receipt.get("no_heldout_target_decoding") is not True:
            raise ValueError("CONTEXT_RECEIPT_ACCOUNTING_DRIFT")
        for key, value in counters.items():
            totals[key] += value
    if totals != dict(context_fit_attempts=12, completed_context_fits=12, prediction_attempts=24,
                      completed_predictions=24, optimizer_updates=0, source_TARGETS_files_opened=0,
                      heldout_target_decodes=0, scaler_fits=0):
        raise ValueError("FORMAL_12_CONTEXT_24_PREDICTION_BUDGET_MISMATCH")
    return totals


def load_pfn_grids(lock, private_root):
    cases = lock["cases"]
    grids = {name: np.full((72, 20), np.nan) for name in PFN_KEYS}
    fields = ("uid", "group", "first_category", "fold", "rep", "order")
    for unit in lock["units"]:
        held = [case for case in cases if case["fold"] == unit["fold"]]
        directory = Path(private_root) / "units" / unit["unit"]
        if len(held) != 24 or runner.read_json(directory / "HELDOUT_CASES.json") != [{key: case[key] for key in fields} for case in held]:
            raise ValueError("PFN_GRID_ROW_IDENTITY_MISMATCH")
        with np.load(directory / "PREDICTIONS.npz", allow_pickle=False) as pack:
            if set(pack.files) != {"prediction_Ah"}:
                raise ValueError("PFN_PREDICTION_GRID_KEYS")
            prediction = np.asarray(pack["prediction_Ah"], dtype=np.float64)
        if prediction.shape != (24, 20) or not np.isfinite(prediction).all():
            raise ValueError("PFN_GRID_SHAPE_OR_NONFINITE")
        indices = [i for i, case in enumerate(cases) if case["fold"] == unit["fold"]]
        grid = grids[f"TABPFN_{unit['information']}"]
        if np.isfinite(grid[indices]).any():
            raise ValueError("DUPLICATE_PFN_GRID_ASSIGNMENT")
        grid[indices] = prediction
    if any(not np.isfinite(grid).all() for grid in grids.values()):
        raise ValueError("ALL_FOUR_COMPLETE_PFN_GRIDS_REQUIRED")
    return grids


def _bound_reference_sources(lock):
    sources = lock.get("scored_sources")
    roles = {"public_results", "public_scoring_done", "private_scoring_done", "scored_pack", "cell_metadata"}
    if not isinstance(sources, dict) or set(sources) != {"baseline", "information"}:
        raise ValueError("TWO_FROZEN_SCORED_REFERENCE_SOURCES_REQUIRED")
    answer = {}
    for name, source in sources.items():
        if set(source) != roles:
            raise ValueError("EXACT_SCORED_SOURCE_BINDING_ROLES_REQUIRED")
        for binding in source.values():
            if runner.sha(binding["path"]) != binding["sha256"]:
                raise ValueError("SAVED_REFERENCE_ARTIFACT_SHA_DRIFT")
        result = runner.read_json(source["public_results"]["path"])
        done = runner.read_json(source["public_scoring_done"]["path"])
        private_done = runner.read_json(source["private_scoring_done"]["path"])
        status = "COMPLETE_SOURCE_OOF_SCORING" if name == "baseline" else "COMPLETE_INFORMATION_CONTROL_SCORING"
        schema = "KIM_SOURCE_BASELINE_RESULTS_V1" if name == "baseline" else "KIM_INFORMATION_RESULTS_V1"
        if (done.get("status") != status or private_done.get("status") != status
                or result.get("schema") != schema or done.get("public_results_sha256") != source["public_results"]["sha256"]
                or result.get("private_scored_pack_sha256") != source["scored_pack"]["sha256"]):
            raise ValueError("SAVED_SCORING_DONE_OR_PACK_BINDING_MISMATCH")
        if name == "baseline":
            if ({key: value for key, value in private_done.items() if key != "private_outputs"} != done
                    or private_done.get("private_outputs", {}).get("SCORED_PREDICTIONS_LABELS_MASKS.npz") != source["scored_pack"]["sha256"]
                    or private_done.get("private_outputs", {}).get("CELL_METADATA.json") != source["cell_metadata"]["sha256"]):
                raise ValueError("BASELINE_PRIVATE_OUTPUT_BINDING_MISMATCH")
        elif private_done != done:
            raise ValueError("INFORMATION_PRIVATE_PUBLIC_SCORING_DONE_MISMATCH")
        answer[name] = source
    return answer


def load_saved_references(lock):
    """Call only after publication verification; these packs contain saved labels."""
    sources = _bound_reference_sources(lock)
    expected_metadata = [{key: case[key] for key in metrics.META_KEYS} for case in lock["cases"]]
    labels, masks, selected = {}, {}, {}
    for name, source in sources.items():
        if runner.read_json(source["cell_metadata"]["path"]) != expected_metadata:
            raise ValueError("SAVED_REFERENCE_CELL_METADATA_ORDER_MISMATCH")
        if name == "information":
            expected_keys = {f"ET_{info}" for info in INFOS} | {f"MLP_{info}_SEED{seed}" for info in INFOS for seed in SEEDS} | set(FUNCTIONS)
            chosen = expected_keys
        else:
            expected_keys = {f"{family}_{info}" for family in ("RIDGE", "ET") for info in ("H", "HDI")} | {
                f"{family}_{info}_SEED{seed}" for family in ("MLP", "GRU") for info in ("H", "HDI") for seed in SEEDS} | set(FUNCTIONS)
            chosen = {"ET_H", *(f"MLP_H_SEED{seed}" for seed in SEEDS), *(f"GRU_H_SEED{seed}" for seed in SEEDS), *FUNCTIONS}
        with np.load(source["scored_pack"]["path"], allow_pickle=False) as pack:
            if set(pack.files) != {"target_Ah", "mask"} | {"prediction_" + key for key in expected_keys}:
                raise ValueError("EXACT_SAVED_REFERENCE_PACK_KEYS_REQUIRED")
            labels[name] = np.asarray(pack["target_Ah"], dtype=np.float64)
            masks[name] = np.asarray(pack["mask"])
            selected[name] = {key: np.asarray(pack["prediction_" + key], dtype=np.float64) for key in chosen}
        if labels[name].shape != (72, 20) or masks[name].shape != (72, 20) or masks[name].dtype != np.dtype(bool):
            raise ValueError("REFERENCE_LABEL_SHAPE_OR_BOOLEAN_MASK")
    if (not np.array_equal(labels["baseline"], labels["information"], equal_nan=True)
            or not np.array_equal(masks["baseline"], masks["information"])):
        raise ValueError("SAVED_REFERENCE_TARGET_OR_MASK_DISAGREEMENT")
    base, info = selected["baseline"], selected["information"]
    for old_key, info_key in (("ET_H", "ET_HO"), *((f"MLP_H_SEED{seed}", f"MLP_HO_SEED{seed}") for seed in SEEDS), *((name, name) for name in FUNCTIONS)):
        if not np.array_equal(base[old_key], info[info_key], equal_nan=True):
            raise ValueError("REUSED_HO_OR_FUNCTION_PREDICTION_DISAGREEMENT")
    grids = {**info, **{f"GRU_H_SEED{seed}": base[f"GRU_H_SEED{seed}"] for seed in SEEDS}}
    if set(grids) != REFERENCE_KEYS or any(value.shape != (72, 20) or not np.isfinite(value).all() for value in grids.values()):
        raise ValueError("ALL_REGISTERED_REFERENCE_GRIDS_REQUIRED")
    provenance = dict(label_source="saved_scored_labels_reused_not_independently_redecoded",
        original_TARGETS_file_decodes=0,
        source_pack_sha256={name: source["scored_pack"]["sha256"] for name, source in sources.items()},
        source_scoring_done_sha256={name: source["public_scoring_done"]["sha256"] for name, source in sources.items()},
        both_saved_targets_masks_and_metadata_identical=True)
    return grids, labels["baseline"], masks["baseline"], provenance


def score(private_root, public_root, expected_remote_head):
    private_root, public_root = Path(private_root).resolve(), Path(public_root).resolve()
    directory = private_root / "scoring"
    directory.mkdir(parents=True, exist_ok=True)
    runner.new_json(directory / "CLAIM.json", dict(single_attempt=True, identity=runner.identity(), new_fits=0))
    stage = "AUDIT_METADATA_AND_EXISTING_TWELVE_GRID_BARRIER"
    try:
        lock = runner.audit_lock(private_root, public_root, require_runtime_environment=False)
        if not (public_root / "PREDICTION_FREEZE.json").is_file():
            raise ValueError("EXISTING_PUBLISHED_TWELVE_GRID_BARRIER_REQUIRED")
        freeze = runner.verify_complete(private_root, public_root)
        if runner.read_json(public_root / "PREDICTION_FREEZE.json") != freeze:
            raise ValueError("PREDICTION_BARRIER_MISMATCH")
        expected_counts = dict(completed_final_units=12, completed_context_fits=12, prediction_calls=24,
                               optimizer_updates=0, scaler_fits=0, heldout_target_decodes=0)
        names = {unit["unit"] for unit in runner.make_units()}
        if (freeze.get("schema") != "KIM_TABPFN_PREDICTION_FREEZE_V1"
                or freeze.get("status") != "ALL_12_CONTEXT_GRIDS_FROZEN_NOT_SCORED"
                or any(type(freeze.get(key)) is not int or freeze[key] != value for key, value in expected_counts.items())
                or set(freeze.get("unit_receipt_sha256", {})) != names
                or set(freeze.get("grid_sha256", {})) != names):
            raise ValueError("EXACT_TWELVE_CONTEXT_PUBLICATION_BARRIER_REQUIRED")
        stage = "VERIFY_REMOTE_PUBLICATION_BEFORE_PACK_DECODE"
        publication = verify_publication(public_root, expected_remote_head)
        counts = context_accounting(lock, private_root, public_root)
        stage = "LOAD_ALREADY_PUBLISHED_PFN_PREDICTIONS"
        grids = load_pfn_grids(lock, private_root)
        stage = "REUSE_TWO_HASH_BOUND_PREVIOUSLY_SCORED_LABEL_PACKS"
        references, target, mask, provenance = load_saved_references(lock)
        grids.update(references)
        with (directory / "SCORED_PREDICTIONS_LABELS_MASKS.npz").open("xb") as stream:
            np.savez_compressed(stream, target_Ah=target, mask=mask,
                                **{"prediction_" + name: values for name, values in grids.items()})
        runner.new_json(directory / "CELL_METADATA.json", [{key: case[key] for key in metrics.META_KEYS} for case in lock["cases"]])
        stage = "FIXED_PRIMARY_AND_SECONDARY_METRICS_NO_LEGACY_GATES"
        results, records = calculate_scores(grids, target, mask, lock["cases"])
        runner.new_json(directory / "ALL_CELL_METRICS.json", records)
        unit_metrics = {unit["unit"]: dict(unit_spec=unit, windows={window: information_score.label_window(
            metrics.aggregate_cells([row for row in records[f"TABPFN_{unit['information']}"][window] if row["fold"] == unit["fold"]]), window)
            for window in WINDOWS}) for unit in lock["units"]}
        results.update(schema="KIM_TABPFN_RESULTS_V1", status="SCORED_EXPOSED_SOURCE_OOF_EXTERNAL_BASELINE",
            publication=publication, formal_context_accounting=counts, saved_label_provenance=provenance,
            unit_metrics=unit_metrics, reused_reference_prediction_grids=17,
            new_fits_during_scoring=0, new_model_forwards_during_scoring=0,
            new_optimizer_updates_during_scoring=0, new_analytic_estimations=0,
            original_TARGETS_file_decodes_during_scoring=0, sealed_or_outer_evaluations=0,
            private_scored_pack_sha256=runner.sha(directory / "SCORED_PREDICTIONS_LABELS_MASKS.npz"),
            private_cell_metrics_sha256=runner.sha(directory / "ALL_CELL_METRICS.json"))
        runner.new_json(public_root / "TABPFN_RESULTS.json", public(results))
        done = dict(status="COMPLETE_TABPFN_EXTERNAL_BASELINE_SCORING", formal_context_fits=12,
            new_fits=0, new_model_forwards=0, new_optimizer_updates=0, new_analytic_estimations=0,
            original_TARGETS_file_decodes=0, saved_label_source=provenance["label_source"],
            public_results_sha256=runner.sha(public_root / "TABPFN_RESULTS.json"), publication=publication)
        runner.new_json(directory / "DONE.json", {**done, "private_outputs": {
            path.name: runner.sha(path) for path in directory.iterdir() if path.is_file()}})
        runner.new_json(public_root / "SCORING_DONE.json", done)
        return done
    except Exception as exc:
        failure = dict(status="HALT_NO_AUTOMATIC_RESCORING", stage=stage, error_class=type(exc).__name__,
            error=str(exc), traceback=traceback.format_exc(), new_fits=0, new_model_forwards=0,
            new_optimizer_updates=0, original_TARGETS_file_decodes=0)
        runner.new_json(directory / "FAILURE.json", failure)
        runner.new_json(public_root / "SCORING_FAILURE.json", {key: value for key, value in failure.items()
                        if key not in {"error", "traceback"}})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, default=runner.DEFAULT_PRIVATE)
    parser.add_argument("--public-root", type=Path, default=runner.DEFAULT_PUBLIC)
    parser.add_argument("--expected-remote-head", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(score(args.private_root, args.public_root, args.expected_remote_head),
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"status": "HALT_NO_AUTOMATIC_RESCORING", "error_class": type(exc).__name__}))
        raise SystemExit(1)
