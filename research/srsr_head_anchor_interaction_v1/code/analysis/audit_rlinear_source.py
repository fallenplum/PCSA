"""Read-only RLinear source fit identity/selection/gradient metadata audit."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


STAGE = "viq_only_10lodo_srsr_head_anchor_v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(project, review_path, output):
    project, output = Path(project), Path(output)
    public, private = project / "results" / STAGE, project / ".cache" / STAGE
    seal = read(public / "SOURCE_SELECTIONS_SEALED.json")
    initializers = read(public / "INITIALIZER_AUTHENTICATION.json")["initializations"]
    compatibility = read(public / "RLINEAR_TRAINER_COMPATIBILITY.json")
    review = read(review_path)
    details = {row["unit"]["name"]: row for row in review["unit_details"]}
    rows, gradient_rows, checkpoint_hashes = [], 0, []
    for path in sorted((public / "fits").glob("RLinear-VIQ__*.json")):
        fit = read(path)
        unit, cfg = fit["unit"], fit["configuration"]
        name = unit["name"]
        replay_path = public / "source_replay_receipts" / (name + ".json")
        replay = read(replay_path)
        assert fit["status"] == "COMPLETE" and replay["status"] == "COMPLETE_SOURCE_ONLY"
        assert seal["fit_receipt_sha256"][name] == sha(path) == replay["fit_receipt_sha256"]
        assert seal["source_replay_sha256"][name] == sha(replay_path)
        assert replay["target_scored"] is False and replay["target_used_for_selection"] is False
        assert replay["new_optimizer_updates"] == 0
        assert cfg["optimizer"] == "AdamW" and cfg["learning_rate"] == 0.0003
        assert cfg["weight_decay"] == 0.01 and cfg["batch_size"] == 32 and cfg["microbatch"] == 8
        assert cfg["precision"] == "FP32" and cfg["max_successful_updates"] == 4000
        assert cfg["auxiliary_cutoffs"] == [40, 60, 80] and cfg["auxiliary_cutoff_weight"] == 0.25
        assert cfg["full_effective_batch_denominators"] and not cfg["initial_state_eligible_for_selection"]
        build = fit["build"]
        assert build["parameters"] == build["active_parameters"] == 16630
        assert build["native_output"] is False and build["output_space"] == "encoded"
        assert build["configuration"]["seq_len"] == 100 and build["configuration"]["pred_len"] == 129
        assert build["configuration"]["channel"] == 1200 and not build["configuration"]["individual"]
        assert build["configuration"]["rev"] is True
        assert build["official_source_identity"]["commit"] == "0fec00104f754f4fbf795b9b4da5fa2459b32e76"
        expected_initial = initializers["RLinear-VIQ/" + str(unit["seed"])]
        assert build["initial_state_sha256"] == expected_initial["initial_state_sha256"]
        history_path = private / "fits" / name / "history.json"
        assert sha(history_path) == fit["history_sha256"]
        history = read(history_path)
        assert len(history) == fit["validation_count"] == replay["validation_candidates_replayed"]
        assert len(history) * 100 == fit["successful_updates"] == fit["attempts"]
        assert 2500 <= fit["successful_updates"] <= 4000 and fit["amp_skips"] == 0
        assert fit["cap_reached"] or fit["patience_reached"]
        best, best_update, stale = math.inf, None, 0
        for index, row in enumerate(history):
            update = (index + 1) * 100
            assert row["update"] == update
            value = row["source_validation"]["full"]["point_MAPE"]
            assert math.isfinite(value)
            improved = value < best - cfg["checkpoint_tie_tolerance"]
            if improved:
                best, best_update = value, update
            stale = 0 if update <= cfg["minimum_successful_updates"] or improved else stale + 1
            assert row["selected"] == improved and row["stale"] == stale
        assert best_update == fit["selected_update"] == replay["selected_update"]
        assert best == fit["source_validation"]["full"]["point_MAPE"]
        selected_path = private / "fits" / name / "selected.pt"
        digest = sha(selected_path)
        assert digest == fit["selected_checkpoint_sha256"] == replay["selected_checkpoint_sha256"]
        checkpoint_hashes.append(digest)
        detail = details[name]
        assert detail["sampling"]["mismatched_fields"] == 0
        assert detail["gradients"]["all_gradients_finite"]
        assert detail["gradients"]["first_two_and_every100_covered"]
        assert detail["selected_shapes"]["parameters_from_selected_tensors"] == 16630
        assert detail["selected_shapes"]["initial_and_selected_shapes_and_dtypes_equal"]
        for diagnostic in fit["selection_gradient_diagnostics"]:
            assert diagnostic["all_recorded_gradients_finite"]
            assert diagnostic["parameter_tensors_with_gradient"] == 6
            assert diagnostic["parameter_tensors_with_nonzero_gradient"] == 6
            assert all(math.isfinite(diagnostic["norms"][key]) and diagnostic["norms"][key] > 0
                       for key in ("RLinear_temporal", "RevIN_affine", "SOH_readout"))
            gradient_rows += 1
        first, last = history[0]["source_validation"]["full"], history[-1]["source_validation"]["full"]
        selected = fit["source_validation"]["full"]
        rows.append(dict(unit=name, arm=unit["arm"], outer_fold=unit["fold"], seed=unit["seed"],
            successful_updates=fit["successful_updates"], selected_update=best_update,
            source_first_point_MAPE=first["point_MAPE"], source_selected_point_MAPE=best,
            source_last_point_MAPE=last["point_MAPE"], last_minus_selected_point_MAPE=last["point_MAPE"] - best,
            first_minus_selected_point_MAPE=first["point_MAPE"] - best,
            source_selected_cell_MAPE=selected["MAPE"], source_selected_native_MAE=selected["MAE"],
            source_selected_native_RMSE=selected["RMSE"], source_validation_cells=selected["cells"],
            source_validation_points=selected["points"], cap_reached=fit["cap_reached"],
            patience_reached=fit["patience_reached"], amp_skips=fit["amp_skips"],
            gradient_diagnostics=len(fit["selection_gradient_diagnostics"]),
            checkpoint_sha256=digest))
    assert len(rows) == len({(row["outer_fold"], row["seed"]) for row in rows}) == 30
    assert compatibility["status"] == "PASS" and compatibility["initial_state_unchanged"]
    assert compatibility["main_and_auxiliary_original_BOTH_loss_preserved"]
    assert compatibility["operator_or_precision_changed"] is False
    output.mkdir(parents=True, exist_ok=True)
    with (output / "RLINEAR_SOURCE_UNITS.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["outer_fold"]].append(row)
    fold_rows = [dict(outer_fold=fold, seeds=3,
        source_selected_point_MAPE=sum(row["source_selected_point_MAPE"] for row in group) / 3,
        mean_last_minus_selected_point_MAPE=sum(row["last_minus_selected_point_MAPE"] for row in group) / 3,
        source_selected_cell_MAPE=sum(row["source_selected_cell_MAPE"] for row in group) / 3)
        for fold, group in sorted(grouped.items())]
    summary = dict(status="PASS_READ_ONLY_RLINEAR30_SOURCE_AUDIT", units=30,
        successful_updates=sum(row["successful_updates"] for row in rows), amp_skips=0,
        cap_reached=sum(row["cap_reached"] for row in rows), patience_reached=sum(row["patience_reached"] for row in rows),
        selected_update_range=[min(row["selected_update"] for row in rows), max(row["selected_update"] for row in rows)],
        independently_reselected_candidates=sum(row["successful_updates"] // 100 for row in rows),
        nonzero_finite_gradient_diagnostics=gradient_rows,
        source_first_minus_selected_point_MAPE_range=[min(row["first_minus_selected_point_MAPE"] for row in rows),
                                                     max(row["first_minus_selected_point_MAPE"] for row in rows)],
        source_last_minus_selected_point_MAPE_range=[min(row["last_minus_selected_point_MAPE"] for row in rows),
                                                    max(row["last_minus_selected_point_MAPE"] for row in rows)],
        source_last_minus_selected_point_MAPE_mean=sum(row["last_minus_selected_point_MAPE"] for row in rows) / 30,
        source_validation_contexts_overlap=True, fold_rows=fold_rows,
        initial_historical_engineering_incidents=3,
        incident_type="missing_nonparameter_FAIR_FP32_marker_before_registered_compatibility_wrapper",
        compatibility_identity_sha256=sha(public / "RLINEAR_TRAINER_COMPATIBILITY.json"),
        source_seal_sha256=sha(public / "SOURCE_SELECTIONS_SEALED.json"),
        reused_full_execution_review_sha256=sha(review_path), audit_code_sha256=sha(__file__),
        selected_checkpoint_tensor_deserializations=0, new_optimizer_updates=0,
        source_prediction_array_decodes=0, target_prediction_array_decodes=0,
        limitations=["gradient_tensor_values_checked_at_registered_diagnostic_steps",
            "full_per_update_sampler_and_denominator_checks_reused_from_certified_execution_review",
            "source_validation_trajectory_alone_does_not_establish_classic_overfitting",
            "task_adaptation_and_shared_training_budget_are_explicitly_disclosed",
            "performance_gap_does_not_isolate_RevIN_linear_map_capacity_scale_or_Flow_mechanism"])
    (output / "RLINEAR_SOURCE_AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--execution-review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.project, arguments.execution_review, arguments.output), indent=2))
