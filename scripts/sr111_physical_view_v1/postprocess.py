"""Postprocessing-only tables and figures for the completed locked experiment.

This module reads saved predictions. It performs no forward call, optimizer
update, probe fit, model selection or threshold search. Per-battery plots stay
private. Public outputs contain aggregate statistics and their support counts.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from . import common as c
from . import evaluate as e


DISPLAY_ARMS = ("O", "O_D", "F", "F_D", "R", "R_D")
COLORS = dict(O="#484878", O_D="#7884B4", F="#606060", F_D="#A8A8A8",
              R="#B47787", R_D="#267D8A")
METRICS = ("MAPE", "MAE", "RMSE")
SPEC = dict(
    scope="postprocessing_only_after_72_source_selections_and_72_evaluations",
    comparisons=list(map(list, e.COMPARISONS)), windows=e.WINDOWS,
    seed_spread="sample_standard_deviation_ddof1_not_confidence_interval",
    paired_improvement="mean_same_cell_risk_difference_over_all_three_fitted_seeds",
    source_contexts_overlap=True, public_data="aggregate_statistics_and_support_only",
    examples="first_three_SHA256_IDs_in_each_fixed_target_domain_for_each_seed",
    private_examples_only=True, new_training_updates=0, additional_probe_fits=0,
    model_forward_calls=0, coordinate="provided_record100",
    frozen_interventions=["original", "all_physical_zero", "numeric_zero_keep_mask"],
    diagnostic_head=dict(
        allocated_outputs=200, allocated_requires_grad_parameters=13000,
        source_active_outputs_per_fold={fold: 62 for fold in c.FOLDS},
        directly_supervised_coefficients_per_fold={fold: 4030 for fold in c.FOLDS},
        masked_output_rows="retained_in_registered_layer;excluded_from_diagnostic_scoring",
        active_parameters_metadata="requires_grad_counter_including_retained_masked_output_rows",
        weight_decay_can_act_on_masked_rows=True),
    local_kernel="signed_SSD_coefficients_excluding_D_skip_gate_norm_and_residual",
    figure_contract=dict(
        backend="Python_matplotlib_Agg",
        scientific_question="show_domain_and_window_risk_tradeoffs_and_source_common_support_diagnostic_error",
        evidence="saved_frozen_predictions_and_registered_evaluation_outputs",
        uncertainty="three_fitted_seed_spread_without_independent_domain_claim",
        public_exports=["PNG", "SVG"], private_exports=["PNG"],
        missing_support="NA_or_grey_unsupported_panel;no_interpolation_of_missing_evidence"))


def _mean(values):
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _spread(values):
    return (float(np.std(values, ddof=1))
            if len(values) == len(c.SEEDS) and all(value is not None for value in values) else None)


def _rows(path):
    identifiers = {"battery_id", "arm", "domain", "fold", "role", "window", "candidate", "control"}
    result = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            parsed = {}
            for key, value in row.items():
                if key in identifiers:
                    parsed[key] = value
                elif value == "":
                    parsed[key] = None
                elif value in ("True", "False"):
                    parsed[key] = value == "True"
                elif key in ("seed", "points", "near_points", "far_points", "later_supported_records"):
                    parsed[key] = int(value)
                else:
                    try:
                        parsed[key] = float(value)
                    except ValueError:
                        parsed[key] = value
            result.append(parsed)
    return result


def _require_complete():
    seal = c.verify_source_seal()
    summary = c.read(c.REPORT / "UNIFIED_RESEARCH_RESULTS.json")
    if summary["registered_main_units"] != 72 or summary["probe_fits_completed"] != 36:
        raise RuntimeError("ALL_72_EVALUATIONS_AND_36_REGISTERED_PROBES_REQUIRED")
    fits, evaluations = [], []
    for unit in c.units():
        fit = c.read(c.PUBLIC / "fits" / (unit["name"] + ".json"))
        receipt = c.read(c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json"))
        if fit["status"] != "COMPLETE" or receipt["status"] != "COMPLETE" or receipt["unit"] != unit:
            raise RuntimeError("COMPLETE_MATCHED_EVALUATION_RECEIPTS_REQUIRED")
        if receipt["source_seal_sha256"] != c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"):
            raise RuntimeError("EVALUATION_SOURCE_SEAL_IDENTITY_MISMATCH")
        if receipt["selected_checkpoint_sha256"] != fit["selected_checkpoint_sha256"]:
            raise RuntimeError("EVALUATED_SELECTION_IDENTITY_MISMATCH")
        folder = c.PRIVATE / "evaluations" / unit["name"]
        for role in ("source", "target"):
            if c.sha(folder / (role + ".npz")) != receipt["roles"][role]["archive_sha256"]:
                raise RuntimeError("POSTPROCESSING_PREDICTION_ARCHIVE_IDENTITY_MISMATCH")
        fits.append(fit)
        evaluations.append(receipt)
    return seal, summary, fits, evaluations


def _cost_rows(fits, evaluations):
    result = []
    for fit, evaluation in zip(fits, evaluations):
        unit, runtime = fit["unit"], fit["runtime"]
        folder = c.PRIVATE / "fits" / unit["name"]
        failures = []
        if (folder / "FAILURES.jsonl").exists():
            failures = [json.loads(line) for line in (folder / "FAILURES.jsonl").read_text(
                encoding="utf-8").splitlines() if line]
        environment = fit["environment"]
        result.append(dict(
            **{key: unit[key] for key in ("name", "arm", "fold", "seed")},
            successful_updates=fit["successful_updates"], selected_update=fit["selected_update"],
            sample_presentations=fit["sample_presentations"],
            parameters=fit["build"]["parameters"],
            deployment_parameters=fit["build"]["deployment_parameters"],
            platform=environment.get("system"), GPU=environment.get("GPU"),
            training_seconds=runtime["training_seconds"],
            validation_seconds=runtime["validation_seconds"],
            checkpoint_seconds=runtime["checkpoint_seconds"],
            cuda_event_seconds=runtime["cuda_event_seconds"],
            peak_gpu_allocated_bytes=fit["peak_gpu_allocated_bytes"],
            peak_gpu_reserved_bytes=fit["peak_gpu_reserved_bytes"],
            failure_records=len(failures),
            recoveries=runtime.get("recoveries", 0),
            recovered_pending_updates=runtime.get("recovered_pending_updates", 0),
            physical_pending_optimizer_status=runtime.get("physical_pending_optimizer_status", "NONE"),
            complete_tmp_restored_update=fit.get("engineering_recovery", {}).get("restored_update"),
            main_future_label_visits=runtime.get("main_future_label_visits"),
            main_anchor_label_visits=runtime.get("main_anchor_label_visits"),
            auxiliary_future_label_visits=runtime.get("auxiliary_future_label_visits"),
            auxiliary_anchor_label_visits=runtime.get("auxiliary_anchor_label_visits"),
            diagnostic_target_visits=runtime.get("diagnostic_target_visits"),
            evaluation_wall_seconds=evaluation["wall_seconds"],
            source_eval_seconds=evaluation["roles"]["source"]["inference_cost"]["wall_seconds"],
            target_eval_seconds=evaluation["roles"]["target"]["inference_cost"]["wall_seconds"],
            evaluation_inference_scope="deterministic_full_context_with_diagnostic_head",
            probe_wall_seconds=sum(probe["wall_seconds"] for probe in evaluation["linear_probes"].values()),
            failure_types="|".join(sorted({row["exception_type"] for row in failures}))))
    return result


def _aggregate_cells(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for values, part in sorted(groups.items(), key=lambda item: str(item[0])):
        supported = [row for row in part if row["points"] > 0]
        result.append(dict(
            **dict(zip(keys, values)), registered_cells=len(part), cells=len(supported),
            points=sum(row["points"] for row in supported),
            **{metric: _mean(row.get(metric) for row in supported) for metric in metrics}))
    return result


def _paired_seed_average(paired):
    groups = defaultdict(list)
    for row in paired:
        key = tuple(row[field] for field in ("candidate", "control", "domain", "battery_id", "window"))
        groups[key].append(row)
    private, public_groups = [], defaultdict(list)
    for key, rows in groups.items():
        if {row["seed"] for row in rows} != set(c.SEEDS) or len(rows) != len(c.SEEDS):
            raise RuntimeError("ALL_THREE_FITTED_SEEDS_REQUIRED_FOR_CELL_IMPROVEMENT")
        if len({row["points"] for row in rows}) != 1:
            raise RuntimeError("PAIRED_CELL_SUPPORT_MUST_BE_IDENTICAL_ACROSS_SEEDS")
        row = dict(zip(("candidate", "control", "domain", "battery_id", "window"), key))
        row["points"] = rows[0]["points"]
        for metric in METRICS:
            values = [part[metric + "_improvement"] for part in rows]
            row[metric + "_improvement"] = (_mean(values) if all(value is not None for value in values) else None)
        private.append(row)
        public_groups[(key[0], key[1], key[2], key[4])].append(row)
    public = []
    for key, rows in public_groups.items():
        for metric in METRICS:
            values = [row[metric + "_improvement"] for row in rows
                      if row["points"] > 0 and row[metric + "_improvement"] is not None]
            public.append(dict(
                **dict(zip(("candidate", "control", "domain", "window"), key)),
                metric=metric, registered_cells=len(rows), cells=len(values),
                points=sum(row["points"] for row in rows if row["points"] > 0),
                mean_risk_improvement=_mean(values),
                improved_fraction=_mean(value > 0 for value in values),
                worsened_fraction=_mean(value < 0 for value in values),
                tied_fraction=_mean(value == 0 for value in values),
                seed_aggregation="same_cell_risk_difference_mean_over_three_seeds"))
    return public, private


def _domain_seed_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["arm"], row["domain"], row["window"])].append(row)
    result = []
    for key, part in groups.items():
        if len(part) != 3 or {row["seed"] for row in part} != set(c.SEEDS):
            raise RuntimeError("THREE_SEED_DOMAIN_WINDOW_ROWS_REQUIRED")
        if len({(row["cells"], row["points"]) for row in part}) != 1:
            raise RuntimeError("DOMAIN_WINDOW_SUPPORT_CHANGED_ACROSS_SEEDS")
        row = dict(zip(("arm", "domain", "window"), key))
        row.update(seed_count=3, cells=part[0]["cells"], points=part[0]["points"])
        for metric in METRICS:
            values = [item[metric] for item in part]
            row[metric + "_mean"] = _mean(values) if all(value is not None for value in values) else None
            row[metric + "_seed_std"] = _spread(values)
        result.append(row)
    return result


def _near_far_seed_average(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["domain"], row["battery_id"])].append(row)
    private = []
    for (domain, name), part in groups.items():
        if len(part) != 3 or {row["seed"] for row in part} != set(c.SEEDS):
            raise RuntimeError("THREE_SEED_SAME_BATTERY_NEAR_FAR_SUPPORT_REQUIRED")
        if len({(row["near_points"], row["far_points"]) for row in part}) != 1:
            raise RuntimeError("SAME_BATTERY_NEAR_FAR_POINT_SUPPORT_CHANGED")
        near = _mean(row["near_MAE_improvement"] for row in part)
        far = _mean(row["far_MAE_improvement"] for row in part)
        private.append(dict(domain=domain, battery_id=name,
            near_MAE_improvement=near, far_MAE_improvement=far,
            near_points=part[0]["near_points"], far_points=part[0]["far_points"],
            both_improved=near > 0 and far > 0, conflicting_directions=near * far < 0))
    public = []
    for domain in c.FOLDS:
        part = [row for row in private if row["domain"] == domain]
        public.append(dict(domain=domain, candidate="R_D", control="O", cells=len(part),
            near_MAE_improvement=_mean(row["near_MAE_improvement"] for row in part),
            far_MAE_improvement=_mean(row["far_MAE_improvement"] for row in part),
            both_improved_fraction=_mean(row["both_improved"] for row in part),
            conflicting_directions_fraction=_mean(row["conflicting_directions"] for row in part),
            near_points=sum(row["near_points"] for row in part),
            far_points=sum(row["far_points"] for row in part),
            seed_aggregation="same_cell_risk_difference_mean_over_three_seeds"))
    return public, private


def _diagnostic_rows(receipts):
    heads, probes, channels, costs = [], [], [], []

    def flatten(block, metadata, destination, is_probe=False):
        for support, methods in block["comparisons"].items():
            for method, spaces in methods.items():
                for space, values in spaces.items():
                    destination.append(dict(
                        **metadata, support=support,
                        method="ridge" if is_probe and method == "learned" else method,
                        space=space, cells=values["cells"], pairs=values["pairs"],
                        MAE=values["MAE"], RMSE=values["RMSE"],
                        value_units=("source_sigma_standardized_change" if space == "standardized"
                                     else "dimensionless_window_transfer_change"),
                        source_contexts_overlap=metadata["role"] == "source"))
    for receipt in receipts:
        unit = receipt["unit"]
        common = {key: unit[key] for key in ("arm", "fold", "seed")}
        for role in ("source", "target"):
            block = receipt["roles"][role].get("diagnostic")
            if block is not None:
                flatten(block, dict(common, role=role), heads)
                channels.extend(dict(common, role=role, **row) for row in block["channel_support"])
        for representation, probe in receipt["linear_probes"].items():
            costs.append(dict(common, representation=representation,
                wall_seconds=probe["wall_seconds"], fitted_outputs=probe["fitted_outputs"],
                train_target_pairs=probe["train_target_pairs"],
                train_feature_records=probe["train_feature_records"],
                alpha=probe["alpha"], additional_deep_model_trainings=0))
            for role, block in probe["evaluations"].items():
                flatten(block, dict(common, role=role, representation=representation), probes, True)
    if len(costs) != 36:
        raise RuntimeError("EXACTLY_36_FROZEN_PROBE_COST_ROWS_REQUIRED")
    return heads, probes, channels, costs


def _coverage_rows():
    p0 = c.read(c.REPORT / "P0_SOURCE_SUPPORT.json")
    rows = []
    blocks = [("unique_domain", domain, block) for domain, block in p0["per_domain"].items()]
    for fold, values in p0["folds"].items():
        blocks.extend((role, fold, values[role]) for role in ("source_train", "source_validation"))
    for role, context, block in blocks:
        row = dict(role=role, context=context,
            **{name: block[name] for name in ("cells", "qualifying_cells", "qualifying_fraction",
                "reference_valid_cells", "valid_reference_phases", "phase_fallbacks")})
        for field in ("reference_window_bins", "q_star_Ah", "I_ref_A", "later_record_support"):
            summary = block[field]
            for statistic in ("count", "minimum", "q25", "median", "q75", "maximum"):
                row[field + "_" + statistic] = summary[statistic] if summary is not None else None
        rows.append(row)
    return rows


def _head_supervision_rows():
    rows = []
    for fold in c.FOLDS:
        scaler = c.read(c.PRIVATE / "scalers" / fold / "diagnostic_scaler.json")
        active = int(np.asarray(scaler["active"], dtype=bool).sum())
        if active != SPEC["diagnostic_head"]["source_active_outputs_per_fold"][fold]:
            raise RuntimeError("REGISTERED_SOURCE_DIAGNOSTIC_OUTPUT_ACCOUNTING_MISMATCH")
        rows.append(dict(
            fold=fold, allocated_outputs=200, source_active_outputs=active,
            source_masked_outputs=200 - active, allocated_requires_grad_parameters=13000,
            directly_supervised_weight_and_bias_coefficients=active * 65,
            masked_output_weight_and_bias_coefficients=(200 - active) * 65,
            diagnostic_scoring="source_active_outputs_only",
            weight_decay_can_act_on_masked_rows=True))
    return rows


def _frozen_intervention_rows(receipts):
    rows = []
    positions = np.arange(1, 5001)
    for receipt in receipts:
        unit = receipt["unit"]
        if unit["arm"] != "R_D":
            continue
        directory = c.PRIVATE / "evaluations" / unit["name"]
        for role in ("source", "target"):
            with np.load(directory / (role + ".npz"), allow_pickle=False) as archive:
                original_prediction = e.native_soh(archive["prediction"])
                original_mask = archive["score_mask"]
                truth = e.native_soh(archive["target_encoded"])
            baseline = receipt["roles"][role]
            for intervention in SPEC["frozen_interventions"]:
                if intervention == "original":
                    result = baseline
                    difference = np.zeros_like(original_prediction)
                else:
                    result = receipt["interventions"][intervention][role]
                    path = directory / (role + "_" + intervention + ".npz")
                    if c.sha(path) != result["archive_sha256"]:
                        raise RuntimeError("FROZEN_INTERVENTION_ARCHIVE_IDENTITY_MISMATCH")
                    with np.load(path, allow_pickle=False) as archive:
                        np.testing.assert_array_equal(archive["score_mask"], original_mask)
                        prediction = e.native_soh(archive["prediction"])
                    difference = np.abs(prediction - original_prediction)
                for window, (first, last) in e.WINDOWS.items():
                    original = baseline["metrics"][window]
                    metrics = result["metrics"][window]
                    for support_key in ("registered_cells", "cells", "points"):
                        if original[support_key] != metrics[support_key]:
                            raise RuntimeError("FROZEN_INTERVENTION_SOH_SUPPORT_CHANGED")
                    legal = (original_mask & (truth > .01)
                             & (positions[None] >= first) & (positions[None] <= last))
                    per_cell = [difference[index, mask].mean()
                                for index, mask in enumerate(legal) if mask.any()]
                    if int(legal.sum()) != original["points"] or len(per_cell) != original["cells"]:
                        raise RuntimeError("FROZEN_INTERVENTION_ORIGINAL_SUPPORT_REPLAY_MISMATCH")
                    row = dict(
                        fold=unit["fold"], seed=unit["seed"], role=role,
                        intervention=intervention, window=window,
                        registered_cells=original["registered_cells"], cells=original["cells"],
                        points=original["points"], sources=original["source_count"],
                        primary_metric_aggregation="domain_equal_of_cell_equal_risks",
                        mean_absolute_native_prediction_change_cell_equal=_mean(per_cell),
                        maximum_absolute_native_prediction_change=(float(difference[legal].max())
                                                                   if legal.any() else None),
                        prediction_change_cells=len(per_cell), prediction_change_points=int(legal.sum()),
                        signed_metric_change="intervention_minus_original_R_D",
                        diagnostic_coordinate="observed_prefix_anchors20to90_lags5and10;shared_across_forecast_windows")
                    for metric in METRICS:
                        value = metrics["domain_equal"][metric]
                        reference = original["domain_equal"][metric]
                        row[metric] = value
                        row[metric + "_cell_equal"] = metrics["cell_equal"][metric]
                        row[metric + "_signed_change"] = (value - reference
                                                           if value is not None and reference is not None else None)
                    row["point_MAPE"] = metrics["point_MAPE"]
                    if window == "full" and intervention != "original":
                        if not np.isclose(row["mean_absolute_native_prediction_change_cell_equal"],
                                          result["mean_absolute_native_prediction_change"],
                                          atol=1e-12, rtol=1e-10):
                            raise RuntimeError("FROZEN_INTERVENTION_PREDICTION_CHANGE_REPLAY_MISMATCH")
                    for support in ("all_valid", "OLS_common"):
                        methods = result["diagnostic"]["comparisons"][support]
                        original_methods = baseline["diagnostic"]["comparisons"][support]
                        for space in ("raw", "standardized"):
                            value = methods["learned"][space]
                            reference = original_methods["learned"][space]
                            if (value["cells"], value["pairs"]) != (reference["cells"], reference["pairs"]):
                                raise RuntimeError("FROZEN_INTERVENTION_DIAGNOSTIC_SUPPORT_CHANGED")
                            prefix = f"diagnostic_{support}_{space}"
                            row[prefix + "_MAE"] = value["MAE"]
                            row[prefix + "_RMSE"] = value["RMSE"]
                            row[prefix + "_MAE_signed_change"] = (
                                value["MAE"] - reference["MAE"]
                                if value["MAE"] is not None and reference["MAE"] is not None else None)
                            row[prefix + "_cells"] = value["cells"]
                            row[prefix + "_pairs"] = value["pairs"]
                    rows.append(row)
    if len(rows) != 12 * 2 * 3 * 6:
        raise RuntimeError("EXACT_432_REGISTERED_FROZEN_INTERVENTION_ROWS_REQUIRED")
    return rows


def _plot_backend():
    os.environ.setdefault("MPLCONFIGDIR", str(c.PRIVATE / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
        "savefig.facecolor": "white", "axes.linewidth": .7})
    return plt


def _save_public(fig, stem, plt):
    folder = c.PUBLIC / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(folder / (stem + suffix), dpi=240, bbox_inches="tight")
    plt.close(fig)


def _aggregate_figures(summary, domain_rows, diagnostics, plt):
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.2), constrained_layout=True)
    for ax, domain in zip(axes, c.FOLDS):
        for index, arm in enumerate(DISPLAY_ARMS):
            values = [row["MAPE"] for row in domain_rows
                      if row["domain"] == domain and row["arm"] == arm and row["window"] == "full"]
            if len(values) == 3 and all(value is not None for value in values):
                ax.errorbar(np.mean(values), index, xerr=np.std(values, ddof=1),
                            fmt="o", color=COLORS[arm], capsize=2, markersize=4)
            else:
                ax.text(.04, index, "NA", transform=ax.get_yaxis_transform())
        ax.set(title=domain, xlabel="Native SOH MAPE (%)", yticks=range(6), yticklabels=DISPLAY_ARMS)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Fixed target domains\nBars show fitted-seed standard deviation (n=3, ddof=1)")
    _save_public(fig, "TARGET_DOMAIN_MAPE", plt)

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.2), constrained_layout=True)
    windows = tuple(e.WINDOWS)
    for ax, metric in zip(axes, ("MAPE", "MAE")):
        for control in ("O", "O_D", "F_D", "R"):
            means, spreads = [], []
            for window in windows:
                values = []
                for seed in c.SEEDS:
                    baseline = summary["arms"][control][window]["seeds"][str(seed)]["domain_equal"][metric]
                    candidate = summary["arms"]["R_D"][window]["seeds"][str(seed)]["domain_equal"][metric]
                    values.append(None if baseline is None or candidate is None else baseline - candidate)
                means.append(_mean(values) if all(value is not None for value in values) else np.nan)
                spreads.append(_spread(values))
            ax.errorbar(range(6), means, yerr=[np.nan if value is None else value for value in spreads],
                marker="o", markersize=3, capsize=2, label=f"{control} minus R_D", color=COLORS[control])
        ax.axhline(0, color="#202020", linewidth=.7)
        ax.set(xticks=range(6), xticklabels=windows,
            ylabel="MAPE improvement (percentage points)" if metric == "MAPE" else "Native SOH MAE improvement")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=.2)
        for index, window in enumerate(windows):
            if summary["arms"]["R_D"][window]["domain_equal_metrics"][metric]["mean"] is None:
                ax.text(index, .04, "NA", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8, color="#606060")
    axes[0].legend(fontsize=7)
    fig.suptitle("Registered comparisons across six windows, positive values favour R_D\n"
                 "Bars show fitted-seed SD (n=3, ddof=1), NA marks incomplete four-domain support", fontsize=10)
    _save_public(fig, "SIX_WINDOW_TRADEOFFS", plt)

    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    methods = ("learned", "zero", "local_OLS")
    for offset, arm in enumerate(("O_D", "F_D", "R_D")):
        means, spreads = [], []
        for method in methods:
            seed_values = []
            for seed in c.SEEDS:
                values = [row["MAE"] for row in diagnostics if row["arm"] == arm
                          and row["role"] == "source" and row["seed"] == seed
                          and row["support"] == "OLS_common" and row["space"] == "standardized"
                          and row["method"] == method]
                seed_values.append(_mean(values) if len(values) == 4 and all(v is not None for v in values) else None)
            means.append(_mean(seed_values) if all(v is not None for v in seed_values) else np.nan)
            spreads.append(_spread(seed_values))
        positions = np.arange(3) + (offset - 1) * .24
        present = np.isfinite(means)
        if present.any():
            ax.bar(positions[present], np.asarray(means)[present], width=.23,
                   yerr=np.asarray([np.nan if v is None else v for v in spreads])[present],
                   capsize=2, color=COLORS[arm], label=arm)
        for position in positions[~present]:
            ax.text(position, .02, "NA", transform=ax.get_xaxis_transform(), ha="center", fontsize=6)
    ax.set(xticks=range(3), xticklabels=("Diagnostic head", "Zero change", "Local OLS"),
           ylabel="Source-standardized diagnostic MAE", ylim=(0, None))
    ax.legend()
    fig.suptitle("Source validation with OLS-common support and overlapping contexts\n"
                 "Bars show fitted-seed standard deviation (n=3, ddof=1)", fontsize=10)
    _save_public(fig, "SOURCE_COMMON_DIAGNOSTIC_MAE", plt)


def _masked_image(ax, values, mask, *, extent, title, plt, signed=False, limit=None):
    values = np.where(mask, values, np.nan)
    if not np.any(mask):
        ax.text(.5, .5, "Unsupported", transform=ax.transAxes, ha="center", va="center")
        ax.set_title(title)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        return None
    cmap = plt.get_cmap("RdBu_r" if signed else "viridis").copy()
    cmap.set_bad("#E4E4E4")
    options = {}
    if signed:
        maximum = max(float(np.nanmax(np.abs(values))), np.finfo(float).eps) if limit is None else limit
        options.update(vmin=-maximum, vmax=maximum)
    image = ax.imshow(values, origin="lower", aspect="auto", interpolation="nearest",
                      extent=extent, cmap=cmap, **options)
    ax.set_title(title)
    return image


def _private_examples(receipts, plt):
    from . import io
    from .views import diagnostic_targets
    registered = c.bindings()
    manifest = []
    for domain in c.FOLDS:
        for seed in c.SEEDS:
            units = {arm: next(unit for unit in c.units() if unit["fold"] == domain
                              and unit["seed"] == seed and unit["arm"] == arm) for arm in c.ARMS}
            with ExitStack() as stack:
                archives = {arm: stack.enter_context(np.load(c.PRIVATE / "evaluations" / unit["name"] /
                    "target.npz", allow_pickle=False)) for arm, unit in units.items()}
                main = archives["R_D"]
                names = main["ids"].astype(str)
                chosen = sorted(range(len(names)), key=lambda index: hashlib.sha256(
                    names[index].encode()).hexdigest())[:3]
                for archive in archives.values():
                    np.testing.assert_array_equal(archive["ids"].astype(str), names)
                predictions = {arm: e.native_soh(archive["prediction"]) for arm, archive in archives.items()}
                truth, score_mask = e.native_soh(main["target_encoded"]), main["score_mask"]
                diagnostic, sigma = main["diagnostic"], main["diagnostic_sigma"]
                kernel_path = c.PRIVATE / "evaluations" / units["R_D"]["name"] / "target_fixed_kernel_examples.npz"
                matched_receipt = next(row for row in receipts if row["unit"] == units["R_D"])
                if c.sha(kernel_path) != matched_receipt["roles"]["target"]["fixed_kernel_examples"]["archive_sha256"]:
                    raise RuntimeError("FIXED_KERNEL_EXAMPLE_IDENTITY_MISMATCH")
                kernel_archive = stack.enter_context(np.load(kernel_path, allow_pickle=False))
                np.testing.assert_array_equal(kernel_archive["records"], [1, 5, 10, 20, 40, 60, 80, 100])
                kernel_names = kernel_archive["ids"].astype(str)
                kernels = kernel_archive["kernel"].reshape(len(kernel_names), 8, 2, 4, 15, 15)
                token_valid = kernel_archive["valid"].reshape(len(kernel_names), 8, 2, 15)
                for index in chosen:
                    name = names[index]
                    identity = hashlib.sha256(name.encode()).hexdigest()
                    folder = c.PRIVATE / "examples" / domain / identity
                    folder.mkdir(parents=True, exist_ok=True)
                    view, _ = io.load_observable(name, registered, construct=False)
                    prefix = f"seed{seed}"
                    files = []
                    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.), constrained_layout=True)
                    for phase in range(2):
                        im = _masked_image(axes[phase, 0], view["bin_values"][:, phase].T,
                            view["bin_valid"][:, phase].T, extent=(.5, 100.5, 0, 5),
                            title=f"Phase {phase} supported transfer (Ah)", plt=plt)
                        if im is not None:
                            fig.colorbar(im, ax=axes[phase, 0])
                        reference = view["reference"]
                        visible = reference["window"][phase]
                        axes[phase, 1].plot(np.arange(50) * .1 + .05,
                            np.where(visible, reference["c_ref"][phase], np.nan), color=COLORS["R_D"])
                        axes[phase, 1].set(title=f"Phase {phase} early reference",
                            xlabel="Voltage-bin centre (V)", ylabel="Transfer (Ah)", xlim=(0, 5))
                        if not visible.any():
                            axes[phase, 1].text(.5, .5, "Unsupported", transform=axes[phase, 1].transAxes, ha="center")
                        im = _masked_image(axes[phase, 2], view["bin_features"][:, phase, :, 1].T,
                            view["bin_valid"][:, phase].T, extent=(.5, 100.5, 0, 5),
                            title=f"Phase {phase} self-reference change u2", plt=plt, signed=True)
                        if im is not None:
                            fig.colorbar(im, ax=axes[phase, 2])
                        for column in (0, 2):
                            axes[phase, column].set(xlabel="Provided record", ylabel="Voltage bin (V)")
                    path = folder / (prefix + "_observable.png")
                    fig.savefig(path, dpi=180, bbox_inches="tight")
                    plt.close(fig)
                    files.append(path)

                    raw_target, raw_mask = diagnostic_targets(view)
                    raw_mask &= main["diagnostic_active_mask"][None]
                    raw_prediction = diagnostic[index] * sigma[None]
                    fig, axes = plt.subplots(4, 2, figsize=(8.4, 10.), constrained_layout=True)
                    for lag_index, lag in enumerate((5, 10)):
                        for phase in range(2):
                            row = lag_index * 2 + phase
                            supported = raw_mask[:, lag_index, phase].T
                            arrays = (raw_target[:, lag_index, phase].T, raw_prediction[:, lag_index, phase].T)
                            values = np.concatenate([value[supported] for value in arrays])
                            maximum = max(float(np.max(np.abs(values))), np.finfo(float).eps) if len(values) else 1.
                            for column, (label, value) in enumerate(zip(("Observed", "Predicted"), arrays)):
                                im = _masked_image(axes[row, column], value, supported,
                                    extent=(19.5, 90.5, 0, 5), title=f"{label}, lag {lag}, phase {phase}",
                                    plt=plt, signed=True, limit=maximum)
                                axes[row, column].set(xlabel="Provided anchor record", ylabel="Voltage bin (V)")
                                if im is not None:
                                    fig.colorbar(im, ax=axes[row, column])
                    path = folder / (prefix + "_diagnostic.png")
                    fig.savefig(path, dpi=180, bbox_inches="tight")
                    plt.close(fig)
                    files.append(path)

                    fig, ax = plt.subplots(figsize=(7.3, 3.6), constrained_layout=True)
                    legal = score_mask[index] & (np.arange(5000) >= 100) & (truth[index] > .01)
                    records = np.arange(1, 5001)
                    for arm in DISPLAY_ARMS:
                        ax.plot(records, np.where(legal, predictions[arm][index], np.nan),
                                color=COLORS[arm], label=arm, linewidth=1.)
                    ax.plot(records, np.where(legal, truth[index], np.nan), color="black", label="Observed SOH", linewidth=1.4)
                    ax.set(xlabel="Provided record", ylabel="Native SOH", title="Identical legal future support")
                    ax.legend(ncol=4, fontsize=7)
                    path = folder / (prefix + "_SOH.png")
                    fig.savefig(path, dpi=180, bbox_inches="tight")
                    plt.close(fig)
                    files.append(path)

                    kernel_index = int(np.flatnonzero(kernel_names == name)[0])
                    current_kernel = kernels[kernel_index, -1]
                    maximum = max(float(np.max(np.abs(current_kernel))), np.finfo(float).eps)
                    fig, axes = plt.subplots(2, 4, figsize=(10.2, 5.4), constrained_layout=True)
                    for phase in range(2):
                        valid = token_valid[kernel_index, -1, phase]
                        supported = valid[:, None] & valid[None, :] & np.tril(np.ones((15, 15), bool))
                        for head in range(4):
                            im = _masked_image(axes[phase, head], current_kernel[phase, head], supported,
                                extent=(.5, 15.5, .5, 15.5), title=f"Phase {phase}, head {head}",
                                plt=plt, signed=True, limit=maximum)
                            axes[phase, head].set(xlabel="Write patch", ylabel="Read patch")
                            if im is not None:
                                fig.colorbar(im, ax=axes[phase, head], shrink=.7)
                    fig.suptitle("Record 100 signed local SSD coefficients\nGrey indicates unsupported causal pairs")
                    path = folder / (prefix + "_local_kernel.png")
                    fig.savefig(path, dpi=180, bbox_inches="tight")
                    plt.close(fig)
                    files.append(path)
                    manifest.append(dict(domain=domain, seed=seed, battery_id=name,
                        ID_sha256=identity, selection="first_three_SHA256_IDs_per_domain",
                        files={path.relative_to(c.PRIVATE).as_posix(): c.sha(path) for path in files},
                        kernel_record=100, unsupported_phases_preserved=True))
    c.write(c.PRIVATE / "examples/MANIFEST.json", manifest)
    return manifest


def run():
    began = time.perf_counter()
    seal, summary, fits, evaluations = _require_complete()
    destination = c.PUBLIC / "postprocessing"
    destination.mkdir(parents=True, exist_ok=True)
    normalized_spec = json.loads(json.dumps(SPEC))
    spec_path = c.REPORT / "POSTPROCESSING_SPEC.json"
    if spec_path.exists() and c.read(spec_path) != normalized_spec:
        raise RuntimeError("POSTPROCESSING_SPECIFICATION_CHANGED_REQUIRE_DISCLOSED_REVISION")
    c.write(spec_path, normalized_spec)
    cell_rows = _rows(c.PRIVATE / "ALL_TARGET_CELL_METRICS.csv")
    paired = _rows(c.PRIVATE / "ALL_TARGET_PAIRED_COMPARISONS.csv")
    domain_rows = _rows(c.PUBLIC / "DOMAIN_SEED_WINDOW_METRICS.csv")
    costs = _cost_rows(fits, evaluations)
    e.write_csv(destination / "RUN_COST_AND_RECOVERY.csv", costs)
    e.write_csv(destination / "DOMAIN_SEED_SIX_WINDOW_METRICS.csv", domain_rows)
    e.write_csv(destination / "DOMAIN_SIX_WINDOW_SEED_MEAN_STD.csv", _domain_seed_summary(domain_rows))
    strata = _aggregate_cells(cell_rows, ("arm", "domain", "seed", "window", "physical_support_any"), METRICS)
    present = {(row["arm"], row["domain"], row["seed"], row["window"], row["physical_support_any"])
               for row in strata}
    for arm, domain, seed, window, supported in product(c.ARMS, c.FOLDS, c.SEEDS, e.WINDOWS, (True, False)):
        if (arm, domain, seed, window, supported) not in present:
            strata.append(dict(arm=arm, domain=domain, seed=seed, window=window,
                physical_support_any=supported, registered_cells=0, cells=0, points=0,
                MAPE=None, MAE=None, RMSE=None))
    e.write_csv(destination / "PHYSICAL_SUPPORT_STRATA.csv", strata)
    improvement, private_improvement = _paired_seed_average(paired)
    e.write_csv(destination / "SEED_AVERAGED_CELL_IMPROVEMENT_FRACTIONS.csv", improvement)
    e.write_csv(c.PRIVATE / "ALL_SEED_AVERAGED_CELL_IMPROVEMENTS.csv", private_improvement)
    near_far, private_near_far = _near_far_seed_average(_rows(c.PRIVATE / "ALL_SAME_BATTERY_NEAR_FAR.csv"))
    e.write_csv(destination / "SEED_AVERAGED_SAME_BATTERY_NEAR_FAR.csv", near_far)
    e.write_csv(c.PRIVATE / "ALL_SEED_AVERAGED_SAME_BATTERY_NEAR_FAR.csv", private_near_far)
    decomposition = []
    for unit in c.units():
        rows = _rows(c.PRIVATE / "evaluations" / unit["name"] / "target_anchor_change.csv")
        decomposition.extend(dict(row, arm=unit["arm"], seed=unit["seed"]) for row in rows)
    anchor_metrics = ("anchor_error", "anchor_MAE", "anchor_MSE", "change_MAE", "change_RMSE",
                      "change_signed_bias", "change_MSE", "MSE_cross_term", "trajectory_MSE")
    e.write_csv(destination / "ANCHOR_CHANGE_CROSS_COMPONENTS.csv",
                _aggregate_cells(decomposition, ("arm", "domain", "seed", "window"), anchor_metrics))
    diagnostic, probes, channels, probe_costs = _diagnostic_rows(evaluations)
    for name, rows in (("DIAGNOSTIC_HEAD_ZERO_OLS.csv", diagnostic),
                       ("FROZEN_PROBE_ZERO_OLS.csv", probes),
                       ("DIAGNOSTIC_CHANNEL_SUPPORT.csv", channels),
                       ("FROZEN_PROBE_COST.csv", probe_costs),
                       ("P0_COVERAGE_REFERENCE_CURRENT_WINDOW.csv", _coverage_rows()),
                       ("DIAGNOSTIC_HEAD_SUPERVISION_ACCOUNTING.csv", _head_supervision_rows()),
                       ("FROZEN_R_D_INTERVENTIONS.csv", _frozen_intervention_rows(evaluations))):
        e.write_csv(destination / name, rows)
    plt = _plot_backend()
    _aggregate_figures(summary, domain_rows, diagnostic, plt)
    examples = _private_examples(evaluations, plt)
    if len(examples) != 36:
        raise RuntimeError("EXACT_36_FIXED_PRIVATE_EXAMPLE_CASES_REQUIRED")
    public_paths = list(destination.glob("*.csv")) + list((c.PUBLIC / "figures").glob("*.png")) + list((c.PUBLIC / "figures").glob("*.svg"))
    result = dict(
        status="COMPLETE", stage="postprocessing_only",
        code_sha256=c.sha(Path(__file__)), scientific_training_lock_sha256=c.sha(c.REPORT / "EXPERIMENT_LOCK.json"),
        source_seal_sha256=c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
        evaluations=72, frozen_probe_fits_reused=36,
        successful_source_updates=sum(row["successful_updates"] for row in fits),
        registered_update_cap=288000, failure_records=sum(row["failure_records"] for row in costs),
        additional_model_updates=0, additional_probe_fits=0, model_forward_calls=0,
        public_artifact_sha256={path.relative_to(c.ROOT).as_posix(): c.sha(path) for path in public_paths},
        private_example_cases=len(examples), private_plot_files=sum(len(row["files"]) for row in examples),
        private_example_manifest_sha256=c.sha(c.PRIVATE / "examples/MANIFEST.json"),
        confidence_intervals_computed=False, seed_std_ddof=1,
        diagnostic_head_supervision=SPEC["diagnostic_head"],
        public_artifacts_contain_per_cell_IDs_or_predictions=False,
        visual_QA="PENDING_ROOT_REVIEW", wall_seconds=time.perf_counter() - began,
        limitations=["Historical target-domain exposure remains.",
            "Seed spread covers three fitted seeds only.",
            "Source-validation contexts overlap.",
            "Wall times include shared-device and host contention.",
            "Unsupported diagnostic and phase observations remain missing.",
            "Local SSD coefficients are signed weights, not probabilities."])
    c.write(c.REPORT / "POSTPROCESSING_RECEIPT.json", result)
    print(json.dumps(dict(status=result["status"], private_examples=len(examples), new_updates=0)))
    return result


if __name__ == "__main__":
    run()
