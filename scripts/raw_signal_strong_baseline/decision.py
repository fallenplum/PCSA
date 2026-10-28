"""Preregistered resource rule for Summary-MLP-AM against same-feature Ridge."""
from __future__ import annotations
from .readout import PRIMARY,MODEL_CONTRASTS,SPLITS,SEEDS


def find(rows,candidate,baseline,window="full"):
    selected=[r for r in rows if r["candidate"]==candidate and r["baseline"]==baseline
        and r["window"]==window and r["population"]=="all"]
    return selected[0] if len(selected)==1 else None


def contrast_decision(candidate,baseline,contrasts,bootstrap,*,resource_rule=False):
    full=find(contrasts,candidate,baseline)
    near=find(contrasts,candidate,baseline,"near")
    ci=find(bootstrap,candidate,baseline)
    meta=dict(candidate=candidate,baseline=baseline,contrast=candidate+" - "+baseline,
        primary=(candidate,baseline)==PRIMARY,resource_rule_applied=resource_rule,
        confidence_interval_is_gate=False,group_majority_is_gate=False,bootstrap=ci)
    if not full or not near or full.get("status")!="COMPLETE" or near.get("status")!="COMPLETE":
        return dict(meta,status="EXECUTION_LIMITED",resource_pass=False,full=full,near=near,
            reasons=["prespecified_paired_units_or_support_missing"],gates={})
    if not resource_rule:
        directions=[r["gain_abs"] for r in full["by_split"].values()]
        seeds=[r["gain_abs"] for r in full["by_seed"].values()]
        flip=min(directions)<0<max(directions) or min(seeds)<0<max(seeds)
        return dict(meta,status="DIRECTION_SENSITIVE" if flip else "DESCRIPTIVE",resource_pass=None,
            full=full,near=near,reasons=[],gates={})
    b=near["baseline_mae"];near_delta=near["candidate_mae"]-b
    near_rel=near_delta/b if b>0 else None
    gates={
        "relative_full_gain_at_least_2_percent":dict(pass_gate=full["gain_rel"] is not None and full["gain_rel"]>=.02,
            gain_rel=full["gain_rel"],threshold=.02),
        "absolute_full_gain_at_least_0_0005":dict(pass_gate=full["gain_abs"]>=.0005,gain_abs=full["gain_abs"],threshold=.0005),
        "both_G_directions_positive":dict(pass_gate=set(full["by_split"])==set(SPLITS)
            and all(r["gain_abs"]>0 for r in full["by_split"].values()),gain_abs_by_G={k:r["gain_abs"] for k,r in full["by_split"].items()}),
        "both_seed_overall_directions_positive":dict(pass_gate=set(full["by_seed"])==set(map(str,SEEDS))
            and all(r["gain_abs"]>0 for r in full["by_seed"].values()),gain_abs_by_seed={k:r["gain_abs"] for k,r in full["by_seed"].items()}),
        "near_overall_degradation_at_most_5_percent":dict(pass_gate=near_rel is not None and near_rel<=.05,
            baseline_mae=b,candidate_mae=near["candidate_mae"],candidate_minus_baseline_abs=near_delta,
            candidate_minus_baseline_rel=near_rel,maximum_degradation=.05),
    }
    passed=all(g["pass_gate"] for g in gates.values())
    return dict(meta,status="PASS" if passed else "DOES_NOT_EXCEED_SAME_FEATURE_RIDGE",
        resource_pass=passed,full=full,near=near,gates=gates,
        reasons=[k for k,g in gates.items() if not g["pass_gate"]])


def decide(contrasts,bootstrap,*,execution_flags=None,scope=None):
    primary=contrast_decision(*PRIMARY,contrasts,bootstrap,resource_rule=True)
    auxiliary={a+" - "+b:contrast_decision(a,b,contrasts,bootstrap) for a,b in MODEL_CONTRASTS[1:]}
    finding="SMALL_NONLINEAR_BASELINE_GAIN" if primary["resource_pass"] else (
        "EXECUTION_LIMITED" if primary["status"]=="EXECUTION_LIMITED" else "RIDGE_REMAINS_STRONG_BASELINE")
    return dict(status="COMPLETE",primary_contrast=PRIMARY[0]+" - "+PRIMARY[1],
        primary_contrast_status=primary["status"],primary_resource_pass=primary["resource_pass"],
        research_exit=finding,primary=primary,auxiliary_findings=auxiliary,
        main_followup_decision=("Fixed-summary nonlinearity is a useful ordinary baseline; next identify its remaining concrete error before mechanism design."
            if primary["resource_pass"] else "Keep same-information Ridge as minimum baseline; do not widen/deepen MLP automatically; use the complete channel/time evidence to specify a representation problem."),
        scope=dict(sources=["ISU_ILCC"],splits=list(SPLITS),historically_exposed_development=True,
            unseen_source_claim=False,strict_compositional_generalization_claim=False,details=scope or {}),
        execution_flags=execution_flags or {},confidence_intervals_are_descriptive=True,
        bootstrap_CI_is_resource_gate=False,group_improvement_fraction_is_resource_gate=False,
        ordinary_MLP_is_paper_innovation=False,additional_training_authorized=False,
        limitations=["two_seeds","overlapping_G_training_sets","historical_test_exposure",
            "marginal_factor_ranges_not_joint_support","missing_DoD_temperature_rest_conditions",
            "N_and_S_keep_common_observation_support","feature_and_capacity_changes_do_not_identify_cause",
            "MEAN_changes_representation_and_regularization","error_decomposition_is_algebra_not_physical_causality"])
