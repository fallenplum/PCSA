"""Prespecified seven-gate resource decision, independently for each contrast."""
from __future__ import annotations

from .readout import CONTRASTS, SEEDS


def _find(rows, *, candidate, baseline, window="full"):
    selected = [row for row in rows if row.get("scope") == "G"
        and row.get("population") == "all" and row.get("window") == window
        and row.get("candidate") == candidate and row.get("baseline") == baseline]
    if len(selected) != 1:
        return None
    return selected[0]


def _contrast_decision(candidate, baseline, contrasts, bootstrap, *, expected_splits,
                       expected_sources):
    full = _find(contrasts, candidate=candidate, baseline=baseline)
    near = _find(contrasts, candidate=candidate, baseline=baseline, window="near")
    interval = _find(bootstrap, candidate=candidate, baseline=baseline)
    identity = dict(candidate=candidate, baseline=baseline, contrast=candidate+" - "+baseline)
    problems = []
    if full is None or full.get("status") != "COMPLETE":
        problems.extend(full.get("missing", []) if full else ["full_contrast_missing"])
    if near is None or near.get("status") != "COMPLETE":
        problems.extend(near.get("missing", []) if near else ["near_contrast_missing"])
    if interval is None:
        problems.append("paired_protocol_bootstrap_missing")
    if full is not None and full.get("status") == "COMPLETE":
        if set(full.get("by_split", {})) != set(expected_splits):
            problems.append("prespecified_G_unit_missing")
        if set(full.get("by_seed", {})) != set(map(str, SEEDS)):
            problems.append("prespecified_seed_unit_missing")
        if set(full.get("by_source", {})) != set(expected_sources):
            problems.append("prespecified_source_unit_missing")
    if problems:
        return dict(identity, status="EXECUTION_LIMITED", stable_gain_pass=False,
            reasons=sorted(set(problems)), gates={}, full=full, near=near, bootstrap=interval)
    gain_abs, gain_rel = full["gain_abs"], full["gain_rel"]
    near_abs = near["candidate_mae"]-near["baseline_mae"]
    near_rel = near_abs/near["baseline_mae"] if near["baseline_mae"] > 0 else None
    split_values = {key: row["gain_abs"] for key, row in full["by_split"].items()}
    seed_values = {key: row["gain_abs"] for key, row in full["by_seed"].items()}
    source_values = {key: row["gain_abs"] for key, row in full["by_source"].items()}
    gates = {
        "1_full_gain_thresholds": dict(pass_gate=gain_rel is not None and gain_rel >= .02 and gain_abs >= .0005,
            gain_abs=gain_abs, gain_rel=gain_rel, minimum_gain_abs=.0005, minimum_gain_rel=.02,
            baseline_positive=full["baseline_mae"] > 0),
        "2_two_G_directions": dict(pass_gate=len(expected_splits) == 2 and all(value > 0 for value in split_values.values()),
            gain_abs_by_G=split_values, required_G_count=2),
        "3_two_seed_directions": dict(pass_gate=len(seed_values) == 2 and all(value > 0 for value in seed_values.values()),
            gain_abs_by_seed=seed_values),
        "4_protocol_group_majority": dict(pass_gate=full["improved_group_fraction"] >= .60,
            improvement_fraction=full["improved_group_fraction"], improved_groups=full["improved_groups"],
            tested_groups=full["tested_groups"], minimum_fraction=.60),
        "5_every_source_direction": dict(pass_gate=all(value > 0 for value in source_values.values()),
            gain_abs_by_source=source_values),
        "6_near_degradation": dict(pass_gate=near_rel is not None and near_rel <= .05,
            candidate_mae=near["candidate_mae"], baseline_mae=near["baseline_mae"],
            candidate_minus_baseline_abs=near_abs, candidate_minus_baseline_rel=near_rel,
            maximum_relative_degradation=.05, comparison_baseline=baseline),
        "7_paired_gain_CI": dict(pass_gate=interval["gain_abs_ci95"][0] > 0,
            gain_abs_ci95=interval["gain_abs_ci95"], gain_rel_ci95=interval["gain_rel_ci95"],
            interval_unstable=interval["interval_unstable"]),
    }
    passed = all(row["pass_gate"] for row in gates.values())
    reverse = len(split_values) == 2 and min(split_values.values()) < 0 < max(split_values.values())
    if len(expected_splits) < 2:
        status = "PILOT_ONLY"
    elif passed:
        status = "PASS"
    elif reverse:
        status = "SPLIT_SENSITIVE"
    else:
        status = "NO_STABLE_GAIN"
    return dict(identity, status=status, stable_gain_pass=passed,
        reasons=[name for name, row in gates.items() if not row["pass_gate"]], gates=gates,
        split_direction_reversal=reverse, full=full, near=near, bootstrap=interval,
        auxiliary_intervals_multiplicity_corrected=False)


def _ridge_check(candidate, overall):
    ridge = "Ridge-A+M" if candidate == "A+M" else "Ridge-A"
    def get(model):
        rows = [row for row in overall if row.get("scope") == "G" and row.get("model") == model
            and row.get("population") == "all" and row.get("window") == "full"
            and row.get("seed") == "mean" and row.get("status") == "COMPLETE"]
        return rows[0] if len(rows) == 1 else None
    neural, linear = get(candidate), get(ridge)
    if neural is None or linear is None or neural.get("mae") is None or linear.get("mae") is None:
        return dict(status="EXECUTION_LIMITED", candidate=candidate, ridge=ridge,
            reason="matching_information_budget_complete_Ridge_or_neural_risk_missing")
    competitive = linear["mae"] <= neural["mae"]
    return dict(status="SIMPLE_BASELINE_COMPETITIVE" if competitive else "NEURAL_LOWER_TEST_MAE",
        candidate=candidate, ridge=ridge, candidate_mae=neural["mae"], ridge_mae=linear["mae"],
        ridge_minus_candidate=linear["mae"]-neural["mae"],
        supports_complex_network_necessity=False if competitive else None)


def decide(contrasts, bootstrap, *, expected_splits=("G1", "G2"), expected_sources,
           metadata_available=True, overall=(), scope=None, execution_flags=None):
    """Never promote by dropping a missing G, seed, source, cell or model arm."""
    registered = CONTRASTS if metadata_available else CONTRASTS[:1]
    decisions = {}
    for candidate, baseline in registered:
        key = candidate+" - "+baseline
        decisions[key] = _contrast_decision(candidate, baseline, contrasts, bootstrap,
            expected_splits=tuple(expected_splits), expected_sources=tuple(expected_sources))
    primary = "A+M - N+M" if metadata_available else "A - N"
    raw0 = decisions["A - N"]
    raw1 = decisions.get("A+M - N+M")
    raw0_pass = raw0["stable_gain_pass"]
    raw1_pass = raw1 is not None and raw1["stable_gain_pass"]
    if len(expected_splits) < 2:
        finding = "PILOT_ONLY"
    elif raw0_pass and raw1_pass:
        finding = "BOTH_RAW_CONTRASTS_PASS"
    elif raw1_pass:
        finding = "RAW_TRANSFER_WITH_METADATA"
    elif raw0_pass:
        finding = "RAW_TRANSFER_WITHOUT_METADATA"
    elif decisions.get("N+M - N", {}).get("stable_gain_pass") and all(
            row["status"] != "EXECUTION_LIMITED" for row in (raw0, raw1) if row is not None):
        finding = "METADATA_ONLY_GAIN"
    elif decisions.get("A+M - A", {}).get("stable_gain_pass"):
        # The contract explicitly requires preserving this secondary result,
        # but gives this combination no name. It never promotes the primary.
        finding = "SECONDARY_METADATA_GAIN_ON_RAW_ONLY"
    elif any(row["status"] == "SPLIT_SENSITIVE" for row in decisions.values()):
        finding = "SPLIT_SENSITIVE"
    elif decisions[primary]["status"] == "EXECUTION_LIMITED":
        finding = "EXECUTION_LIMITED"
    else:
        finding = "NO_STABLE_GAIN"
    ridge = [_ridge_check(candidate, overall) for candidate, passed in (("A", raw0_pass), ("A+M", raw1_pass)) if passed]
    tags = [finding]
    if len(expected_sources) < 2:
        tags.append("SCOPE_RESTRICTED")
    if any(row["status"] == "EXECUTION_LIMITED" for row in decisions.values()):
        tags.append("EXECUTION_LIMITED")
    if any(row["status"] == "SPLIT_SENSITIVE" for row in decisions.values()):
        tags.append("SPLIT_SENSITIVE")
    if any(row["status"] == "SIMPLE_BASELINE_COMPETITIVE" for row in ridge):
        tags.append("SIMPLE_BASELINE_COMPETITIVE")
    primary_candidate = primary.split(" - ")[0]
    primary_ridge = next((row for row in ridge if row["candidate"] == primary_candidate), None)
    return dict(status="COMPLETE", primary_contrast=primary,
        primary_contrast_status=decisions[primary]["status"],
        primary_stable_gain_pass=decisions[primary]["stable_gain_pass"],
        research_exit=finding, conclusion_tags=list(dict.fromkeys(tags)), contrasts=decisions,
        secondary_only_exit_not_named_in_original_contract=finding == "SECONDARY_METADATA_GAIN_ON_RAW_ONLY",
        any_information_gain_pass=any(row["stable_gain_pass"] for row in decisions.values()),
        secondary_findings=[dict(contrast=key, status=row["status"], stable_gain_pass=row["stable_gain_pass"])
            for key, row in decisions.items() if key != primary], ridge_information_controls=ridge,
        primary_ridge_information_control=primary_ridge,
        scope=dict(splits=list(expected_splits), sources=list(expected_sources),
            metadata_available=metadata_available, retrospective_development=True,
            unseen_source_claim=False, dual_split_stability_possible=len(expected_splits) == 2,
            source_scope_restricted=len(expected_sources) < 2, details=scope or {}),
        execution_flags=execution_flags or {},
        gates_are_resource_rules_not_success_probabilities=True,
        auxiliary_intervals_multiplicity_corrected=False,
        next_stage=dict(primary_confirmed=decisions[primary]["stable_gain_pass"],
            simple_baseline_competitive=primary_ridge is not None and primary_ridge["status"] == "SIMPLE_BASELINE_COMPETITIVE",
            same_information_Ridge_comparison_complete=primary_ridge is not None and primary_ridge["status"] != "EXECUTION_LIMITED",
            extra_reference_H_epoch_or_random_split_authorized=False),
        limitations=["source_material_confounding", "DoD_temperature_rest_not_fully_input",
            "nearby_protocols_allowed_and_marginal_range_is_not_joint_support",
            "historically_exposed_retrospective_development", "only_two_training_seeds",
            "bootstrap_conditions_on_frozen_trained_selected_models_and_overlapping_training_sets",
            "supported_capacity_trajectory_is_not_complete_certified_EOL"])
