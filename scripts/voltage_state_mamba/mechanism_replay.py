"""Post-seal no-gradient replay of the three low-dimensional model arms.

This supplement never changes source selections or the main prediction table.
Only a complete authenticated main summary opens the target-forward entry.
Private per-cell states are exported separately from public aggregate rows.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import read, sha, write
from .model import VoltageStateMamba
from .source_data import load_role, verify_source_seal
from . import train


LOW_DIMENSIONAL_ARMS = ("FreeVoltage", "Shared", "Unlinked")
REPLAY_ATOL = 1e-6
REPLAY_RTOL = 1e-5
HEALTH_TOLERANCE = 1e-7
DEVIATION_BOUND = .04
NEAR_BOUND = .99 * DEVIATION_BOUND
QUERY_WINDOWS = dict(near=(101, 200), mid=(201, 500), far=(501, 1000), tail=(1001, 5000))
STATE_KEYS = ("future_health", "deviation", "future_hazard", "future_state", "historical_health",
              "state", "forecast_state", "forecast_trend", "queries", "anchor")
PRIVATE = train.PRIVATE / "mechanism"
RECEIPT = train.PUBLIC / "MECHANISM_REPLAY_RECEIPT.json"


def csv_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def preflight():
    """Verify every sealed source and main evaluation artifact before target IO."""
    lock = read(train.LOCK)
    lock_sha = verify_source_seal(train.SEAL, train.LOCK, train.FITS)
    expected = train.unit_list()
    if lock["units"] != expected or len(expected) != 16:
        raise PermissionError("The registered complete 16-unit source run is required")
    summary_path = train.PUBLIC / "SUMMARY_RECEIPT.json"
    if not summary_path.is_file():
        raise PermissionError("Main target summary has not completed")
    summary = read(summary_path)
    if (summary.get("status") != "COMPLETE" or summary.get("units") != 16
            or summary.get("lock_sha256") != lock_sha
            or summary.get("source_seal_sha256") != sha(train.SEAL)
            or len(summary.get("predictions", [])) != 16):
        raise PermissionError("Main summary is incomplete or belongs to another source seal")
    for filename, identity in summary["public_files"].items():
        if sha(train.PUBLIC / filename) != identity["sha256"]:
            raise PermissionError("The completed main metric table changed")
    for filename, identity in summary["private_files"].items():
        if sha(train.PRIVATE / "summary" / filename) != identity["sha256"]:
            raise PermissionError("The saved main per-cell metric table changed")
    registered = {row["unit"]: row for row in summary["predictions"]}
    if set(registered) != {unit["name"] for unit in expected}:
        raise PermissionError("Main predictions do not cover all registered units")
    seal = read(train.SEAL)
    for unit in expected:
        name = unit["name"]
        prediction = train.PRIVATE / "predictions" / f"{name}.npz"
        sidecar = prediction.with_suffix(".json")
        identity = read(sidecar)
        selected = seal["selected"][name]["checkpoint_sha256"]
        if (sha(prediction) != registered[name]["archive_sha256"]
                or sha(sidecar) != registered[name]["sidecar_sha256"]
                or identity["archive_sha256"] != registered[name]["archive_sha256"]
                or identity["lock_sha256"] != lock_sha
                or identity["selected_checkpoint_sha256"] != selected):
            raise PermissionError("A main prediction identity changed")
    build, external = train.dependencies()
    train.checked_lock(external)
    return lock, build, dict(lock_sha256=lock_sha, source_seal_sha256=sha(train.SEAL),
                            main_summary_sha256=sha(summary_path))


def confirm_predictions(arrays, path, source):
    with np.load(path, allow_pickle=False) as stored:
        query_key, anchor_key = ("queries", "anchor") if source else ("prediction_encoded", "anchor_encoded")
        expected_query, expected_anchor = stored[query_key], stored[anchor_key]
        if not np.array_equal(arrays["ids"], stored["ids"]):
            raise ValueError("Replay battery order differs from the saved main prediction")
    differences = dict(query_max_abs=float(np.max(np.abs(arrays["queries"] - expected_query))),
                       anchor_max_abs=float(np.max(np.abs(arrays["anchor"] - expected_anchor))),
                       query_bitwise_equal=bool(np.array_equal(arrays["queries"], expected_query)),
                       anchor_bitwise_equal=bool(np.array_equal(arrays["anchor"], expected_anchor)))
    if (not np.allclose(arrays["queries"], expected_query, atol=REPLAY_ATOL, rtol=REPLAY_RTOL)
            or not np.allclose(arrays["anchor"], expected_anchor, atol=REPLAY_ATOL, rtol=REPLAY_RTOL)):
        raise ValueError(f"Selected-model prediction replay failed: {differences}")
    return dict(status="PASS", saved_prediction_sha256=sha(path), **differences)


@torch.no_grad()
def collect(model, local, geometry, device, query_records, *, voltage=False):
    model.eval()
    chunks = {key: [] for key in STATE_KEYS}
    anchors, causal_errors = [], []
    voltage_error_squared, voltage_error_absolute, voltage_count = 0., 0., 0
    calls = 0
    for start in range(0, len(local["local"]), train.MICRO):
        selected = slice(start, start + train.MICRO)
        inputs = train.data_view(local, selected, device)
        observations = train.geometry_view(geometry, selected, device, voltage)
        output = model(**inputs, geometry=observations, cutoff=100, voltage=voltage)
        calls += 1
        for key in STATE_KEYS:
            if not torch.isfinite(output[key]).all():
                raise ValueError(f"Nonfinite replayed state: {key}")
            chunks[key].append(output[key].cpu().numpy())
        cutoff_anchors = []
        for cutoff in train.CUTOFFS:
            current = output if cutoff == 100 else model(**inputs, geometry=observations, cutoff=cutoff, voltage=False)
            calls += int(cutoff != 100)
            native_anchor = current["historical_health"][:, -1]
            cutoff_anchors.append(native_anchor.cpu().numpy())
            # A causal K100 state at K must agree with an independently truncated
            # K forward under the same first-20 reference and frozen frontend.
            causal_errors.append(float((native_anchor-output["historical_health"][:, cutoff-1]).abs().max()))
        anchors.append(np.stack(cutoff_anchors, axis=-1))
        if voltage:
            mask = geometry["voltage_loss_mask"][selected].to(device)
            target = geometry["voltage_target"][selected].to(device)
            error = output["voltage"][mask] - target[mask]
            voltage_error_squared += float(error.double().square().sum())
            voltage_error_absolute += float(error.double().abs().sum())
            voltage_count += error.numel()
    arrays = {key: np.concatenate(values) for key, values in chunks.items()}
    arrays["anchor_cutoff_native"] = np.concatenate(anchors)
    arrays["cutoffs"] = np.asarray(train.CUTOFFS, dtype=np.int64)
    arrays["query_records"] = np.asarray(query_records, dtype=np.int64)
    causal_error = max(causal_errors)
    if causal_error > REPLAY_ATOL:
        raise ValueError(f"Cutoff anchor causality failed: {causal_error:g}")
    diagnostic = dict(cutoff_anchor_causality_max_abs=causal_error, model_forward_calls=calls,
        voltage_valid_points=voltage_count,
        voltage_MAE_mV=1000*voltage_error_absolute/voltage_count if voltage_count else None,
        voltage_RMSE_mV=1000*np.sqrt(voltage_error_squared/voltage_count) if voltage_count else None)
    return arrays, diagnostic


def aggregate(arrays, unit, role, diagnostic, comparison):
    health = arrays["future_health"].astype(np.float64)
    deviation = arrays["deviation"].astype(np.float64)
    hazard = arrays["future_hazard"].astype(np.float64)
    historical = arrays["historical_health"].astype(np.float64)
    difference = np.diff(health, axis=1)
    future_increases = difference > HEALTH_TOLERANCE
    if np.any(deviation.__abs__() > DEVIATION_BOUND + HEALTH_TOLERANCE) or np.any(hazard < 0):
        raise ValueError("Replayed health/deviation violates its registered mathematical range")
    native_queries = .8 + .2 * arrays["queries"].astype(np.float64)
    decomposition_error = float(np.max(np.abs(native_queries - health - deviation)))
    if decomposition_error > 2e-7:
        raise ValueError("Native prediction does not equal health plus deviation")
    row = dict(unit=unit["name"], fold=unit["fold"], seed=unit["seed"], arm=unit["arm"], role=role,
        cells=len(health), query_points=int(health.size), query_nodes=health.shape[1],
        prediction_support="all_fixed_128_queries_per_cell_no_future_label_length_filter",
        maximum_absolute_epsilon=float(np.max(np.abs(deviation))), registered_epsilon_bound=DEVIATION_BOUND,
        near_bound_threshold=NEAR_BOUND,
        epsilon_near_bound_fraction=float(np.mean(np.abs(deviation) >= NEAR_BOUND)),
        cells_with_near_bound_epsilon_fraction=float(np.mean((np.abs(deviation) >= NEAR_BOUND).any(1))),
        epsilon_RMS=float(np.sqrt(np.mean(deviation**2))), epsilon_signed_mean=float(np.mean(deviation)),
        future_health_increasing_edges=int(future_increases.sum()), future_health_edges=int(difference.size),
        future_health_nonincreasing_cell_fraction=float(np.mean(~future_increases.any(1))),
        maximum_positive_future_health_increment=float(max(0., difference.max())),
        future_health_first_mean=float(health[:, 0].mean()), future_health_last_mean=float(health[:, -1].mean()),
        historical_health_increasing_edges=int((np.diff(historical, axis=1) > HEALTH_TOLERANCE).sum()),
        initial_forecast_health_mean=float(historical[:, -1].mean()),
        native_health_plus_epsilon_max_abs=decomposition_error,
        mean_shape_trend_L2=float(np.linalg.norm(arrays["forecast_trend"][:, :4], axis=1).mean()),
        mean_response_trend_L2=float(np.linalg.norm(arrays["forecast_trend"][:, 4:], axis=1).mean()),
        **diagnostic)
    for index in range(6):
        row[f"forecast_trend_{index}_mean"] = float(arrays["forecast_trend"][:, index].mean())
        row[f"forecast_initial_state_{index}_mean"] = float(arrays["forecast_state"][:, index].mean())
        row[f"future_state_{index}_last_mean"] = float(arrays["future_state"][:, -1, index].mean())
    for label, (lower, upper) in QUERY_WINDOWS.items():
        supported = (arrays["query_records"] >= lower) & (arrays["query_records"] <= upper)
        row[f"{label}_query_nodes"] = int(supported.sum())
        row[f"{label}_hazard_mean"] = float(hazard[:, supported].mean()) if supported.any() else None
    if comparison:
        row.update({key: value for key, value in comparison.items()
                    if key in ("query_max_abs", "anchor_max_abs", "query_bitwise_equal", "anchor_bitwise_equal")})
    return row


def persist(arrays, unit, role, diagnostic, comparison, identities):
    folder = PRIVATE / unit["name"]
    path = folder / f"{role}.npz"
    train.atomic_archive(path, **arrays)
    write(path.with_suffix(".json"), dict(status="COMPLETE", unit=unit, role=role,
        code_sha256=sha(__file__), artifact_sha256=sha(path), forward_diagnostics=diagnostic,
        prediction_replay=comparison, **identities))
    return dict(unit=unit["name"], role=role, artifact_sha256=sha(path),
                sidecar_sha256=sha(path.with_suffix(".json")), cells=len(arrays["ids"]))


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def correlation(first, second):
    if len(first) < 3 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def describe_outcomes():
    """Retrospective associations with authenticated main risks, without fitting."""
    risks = {}
    for row in read_csv(train.PRIVATE / "summary" / "PER_CELL_METRICS.csv"):
        if row["window"] == "full":
            key = (row["fold"], int(row["seed"]), row["arm"], row["cell"])
            risks[key] = float(row["MAPE"])
    groups, associations = [], []
    for unit in train.unit_list():
        if unit["arm"] not in LOW_DIMENSIONAL_ARMS:
            continue
        path = PRIVATE / unit["name"] / "target_clean.npz"
        with np.load(path, allow_pickle=False) as stored:
            identities = stored["ids"].astype(str)
            epsilon = stored["deviation"].astype(np.float64)
            health = stored["future_health"].astype(np.float64)
            trend = stored["forecast_trend"].astype(np.float64)
            hazard = stored["future_hazard"].astype(np.float64)
            queries = stored["query_records"]
        observed = np.asarray([risks[(unit["fold"], unit["seed"], unit["arm"], identity)] for identity in identities])
        control = np.asarray([risks[(unit["fold"], unit["seed"], "Direct", identity)] for identity in identities])
        gain = control - observed
        features = dict(epsilon_RMS=np.sqrt(np.mean(epsilon**2, axis=1)),
                        epsilon_max_abs=np.max(np.abs(epsilon), axis=1),
                        shape_trend_L2=np.linalg.norm(trend[:, :4], axis=1),
                        response_trend_L2=np.linalg.norm(trend[:, 4:], axis=1),
                        future_health_drop=health[:, 0]-health[:, -1])
        for label, (lower, upper) in QUERY_WINDOWS.items():
            selected = (queries >= lower) & (queries <= upper)
            features[f"{label}_hazard"] = hazard[:, selected].mean(1)
        for label, selected in (("improved_vs_Direct", gain > 0), ("not_improved_vs_Direct", gain <= 0)):
            groups.append(dict(unit=unit["name"], fold=unit["fold"], seed=unit["seed"], arm=unit["arm"],
                retrospective_group=label, cells=int(selected.sum()),
                main_MAPE=float(observed[selected].mean()) if selected.any() else None,
                Direct_MAPE=float(control[selected].mean()) if selected.any() else None,
                mean_MAPE_gain_percentage_points=float(gain[selected].mean()) if selected.any() else None,
                **{feature:float(values[selected].mean()) if selected.any() else None for feature,values in features.items()}))
        for feature, values in features.items():
            for label, outcome in (("main_MAPE", observed), ("MAPE_gain_over_Direct", gain)):
                associations.append(dict(unit=unit["name"], fold=unit["fold"], seed=unit["seed"], arm=unit["arm"],
                    cells=len(observed), feature=feature, outcome=label, Pearson=correlation(values, outcome),
                    scope="within_fold_fitted_seed_descriptive_no_causal_or_independent_confirmation"))
    return groups, associations


@torch.no_grad()
def replay(device, memory_fraction):
    lock, build, identities = preflight()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    began = time.time()
    specification = dict(status="POSTPROCESSING_ONLY", code_sha256=sha(__file__),
        source_selection_and_main_tables_complete_before_target_forward=True,
        roles=["source_clean", "source_masked", "target_clean"], arms=list(LOW_DIMENSIONAL_ARMS),
        query_windows={key:list(value) for key,value in QUERY_WINDOWS.items()},
        near_epsilon_bound=NEAR_BOUND, epsilon_bound=DEVIATION_BOUND,
        health_increase_tolerance=HEALTH_TOLERANCE, replay_atol=REPLAY_ATOL, replay_rtol=REPLAY_RTOL,
        microbatch=train.MICRO, device_type=device.type, cuda_memory_fraction=memory_fraction,
        target_true_label_values_used_in_forward=0,
        target_role_loader_authenticates_existing_labels_but_they_are_not_passed_to_model=True,
        input_boundary="frozen VIQ local tokens and first20 visible reference summary only",
        private_outputs="per-cell model state trajectories, predictions, identifiers; no true target values copied",
        outcome_analysis="retrospective within-fold/seed Pearson and gain-over-Direct sign groups; no fitted thresholds or routing",
        **identities)
    write(train.RESEARCH / "MECHANISM_REPLAY_SPEC.json", specification)
    rows, artifacts, all_replays, intervention_rows = [], [], [], []
    main_risks = {(row["fold"], int(row["seed"]), row["arm"]): row
                  for row in read_csv(train.PUBLIC / "DOMAIN_SEED_METRICS.csv") if row["window"] == "full"}
    total_forwards = 0
    for fold in train.FOLDS:
        roles = {role: load_role(fold, role, include_physical=(role == "val")) for role in ("train", "val")}
        target = load_role(fold, "test", source_seal=train.SEAL, lock_path=train.LOCK, fits_dir=train.FITS)
        val_geometry, _ = train.cache_geometry(roles["val"], device, "full")
        val_masked_geometry, _ = train.cache_geometry(roles["val"], device, "evaluation_blocks")
        target_geometry, _ = train.cache_geometry(target, device, "full")
        for seed in train.SEEDS:
            token_path = train.PRIVATE / "tokens" / f"{fold}__{seed}.npz"
            token_receipt = read(token_path.with_suffix(".json"))
            if (token_receipt["sha256"] != sha(token_path)
                    or token_receipt["lock_sha256"] != identities["lock_sha256"]
                    or token_receipt["frontend"] != lock["frontends"][f"{fold}/{seed}"]):
                raise ValueError("Saved source local-token identity changed")
            with np.load(token_path, allow_pickle=False) as stored:
                val_local = dict(local=torch.from_numpy(stored["val"]), valid=torch.from_numpy(stored["val_mask"]))
                val_masked = dict(local=torch.from_numpy(stored["val_masked"]), valid=torch.from_numpy(stored["val_masked_mask"]))
            base, frontend_identity = train.authenticated_base(fold, seed, roles, build)
            if frontend_identity != lock["frontends"][f"{fold}/{seed}"]:
                raise ValueError("Frozen local encoder certification differs")
            target_local = train.cache_local(target, base, device)
            unit_identities = dict(**identities, frontend_checkpoint_sha256=frontend_identity["checkpoint_sha256"],
                                   saved_source_tokens_sha256=sha(token_path))
            for unit in (unit for unit in lock["units"] if unit["fold"] == fold and unit["seed"] == seed
                         and unit["arm"] in LOW_DIMENSIONAL_ARMS):
                selected = train.FITS / unit["name"] / "selected.pt"
                fit = read(selected.with_name("fit.json"))
                checkpoint_sha = sha(selected)
                model = VoltageStateMamba(base, unit["arm"], seed).to(device).eval()
                model.load_state_dict(torch.load(selected, map_location=device, weights_only=True)["model"], strict=True)
                for intervention in ("shape", "response"):
                    original = fit["diagnostics"][intervention]
                    intervention_rows.append(dict(unit=unit["name"], fold=fold, seed=seed, arm=unit["arm"],
                        source_only_intervention=intervention,
                        original_source_point_MAPE=fit["source_native_point_MAPE"],
                        intervened_source_point_MAPE=original["source_native_point_MAPE"],
                        MAPE_change_percentage_points=original["source_native_point_MAPE"]-fit["source_native_point_MAPE"],
                        mean_abs_query_change_native=original["mean_abs_query_change_native"],
                        new_intervention_forwards=0))
                for role, pack, local, geometry, need_voltage in (
                    ("source_clean", roles["val"], val_local, val_geometry, False),
                    ("source_masked", roles["val"], val_masked, val_masked_geometry, True),
                    ("target_clean", target, target_local, target_geometry, False)):
                    arrays, diagnostic = collect(model, local, geometry, device, pack["query_records"], voltage=need_voltage)
                    arrays["ids"] = pack["ids"]
                    comparison = {}
                    if role != "source_masked":
                        expected = (train.FITS / unit["name"] / "source_predictions.npz" if role == "source_clean"
                                    else train.PRIVATE / "predictions" / f"{unit['name']}.npz")
                        comparison = confirm_predictions(arrays, expected, role == "source_clean")
                        all_replays.append(dict(unit=unit["name"], role=role, **comparison))
                    else:
                        original = fit["diagnostics"]["voltage"]
                        if diagnostic["voltage_valid_points"] != original["valid_points"]:
                            raise ValueError("Masked source voltage scoring support changed")
                        for metric in ("MAE_mV", "RMSE_mV"):
                            new_value, old_value = diagnostic["voltage_" + metric], original[metric]
                            if (new_value is None) != (old_value is None) or (
                                new_value is not None and abs(new_value-old_value) > .001):
                                raise ValueError("Selected source voltage diagnostic did not replay")
                    total_forwards += diagnostic["model_forward_calls"]
                    row = aggregate(arrays, unit, role, diagnostic, comparison)
                    if role == "target_clean":
                        outcome = main_risks[(fold, seed, unit["arm"])]
                        row.update(main_full_MAPE=float(outcome["MAPE"]), main_full_MAE=float(outcome["MAE"]),
                                   main_full_RMSE=float(outcome["RMSE"]), main_scored_cells=int(outcome["cells"]),
                                   main_scored_dense_points=int(outcome["points"]))
                    rows.append(row)
                    artifacts.append(persist(arrays, unit, role, diagnostic, comparison,
                                             dict(**unit_identities, selected_checkpoint_sha256=checkpoint_sha)))
                    del arrays
                if sha(selected) != checkpoint_sha:
                    raise ValueError("A selected checkpoint changed during mechanism replay")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print("MECHANISM_REPLAY", unit["name"], "COMPLETE", flush=True)
            del base, target_local, val_local, val_masked
        del roles, target, val_geometry, val_masked_geometry, target_geometry
        gc.collect()
    output = train.PUBLIC / "MECHANISM_REPLAY.csv"
    csv_table(output, rows)
    csv_table(train.PUBLIC / "MECHANISM_SOURCE_INTERVENTIONS.csv", intervention_rows)
    groups, associations = describe_outcomes()
    csv_table(train.PUBLIC / "MECHANISM_OUTCOME_GROUPS.csv", groups)
    csv_table(train.PUBLIC / "MECHANISM_WITHIN_DOMAIN_ASSOCIATIONS.csv", associations)
    result = dict(status="COMPLETE", code_sha256=sha(__file__), specification_sha256=sha(train.RESEARCH/"MECHANISM_REPLAY_SPEC.json"),
        **identities, source_units=12, target_units=12, private_state_archives=len(artifacts), aggregate_rows=len(rows),
        private_artifacts=artifacts, prediction_replays=all_replays, model_forward_calls=total_forwards,
        new_optimizer_constructions=0, new_optimizer_updates=0, new_probe_fits=0,
        target_labels_used_in_forward_or_selection=0, checkpoint_or_main_prediction_changes=0,
        public_table_sha256=sha(output),
        source_intervention_rows=len(intervention_rows), retrospective_outcome_groups=len(groups),
        within_domain_association_rows=len(associations),
        other_public_tables={filename:sha(train.PUBLIC/filename) for filename in (
            "MECHANISM_SOURCE_INTERVENTIONS.csv", "MECHANISM_OUTCOME_GROUPS.csv", "MECHANISM_WITHIN_DOMAIN_ASSOCIATIONS.csv")},
        wall_seconds=time.time()-began,
        environment=dict(torch=str(torch.__version__), numpy=np.__version__, device=str(device),
                         GPU=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        interpretation="model state replay and structural range checks; no state identification or new accuracy ranking")
    write(RECEIPT, result)
    return result


@torch.no_grad()
def dry_test():
    from .checks import ToyBase, data
    torch.manual_seed(9441)
    physical, mask, local, valid = data()
    geometry = train.prepare_voltage_view(physical, mask, mode="evaluation_blocks")
    model = VoltageStateMamba(ToyBase(), "Shared", seed=2024).eval()
    arrays, diagnostic = collect(model, dict(local=local, valid=valid), geometry, torch.device("cpu"),
                                 model.query_records.cpu().numpy().astype(np.int64), voltage=True)
    arrays["ids"] = np.asarray(["synthetic_0", "synthetic_1"])
    row = aggregate(arrays, dict(name="synthetic", fold="synthetic", seed=2024, arm="Shared"),
                    "synthetic_only", diagnostic, {})
    passed = (row["future_health_increasing_edges"] == 0 and row["maximum_absolute_epsilon"] <= DEVIATION_BOUND
              and row["native_health_plus_epsilon_max_abs"] <= 2e-7 and row["cells"] == 2
              and arrays["future_state"].shape == (2, 128, 6)
              and arrays["anchor_cutoff_native"].shape == (2, 4))
    return dict(status="PASS" if passed else "FAIL", code_sha256=sha(__file__), optimizer_updates=0,
        source_reads=0, target_reads=0, summary=row, private_array_shapes={key:list(value.shape) for key,value in arrays.items()},
        actual_backbone="controlled causal toy", target_forward_gate_bypassed=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-memory-fraction", type=float, default=.2)
    parser.add_argument("--dry-test", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not 0 < arguments.cuda_memory_fraction <= 1:
        raise ValueError("CUDA memory fraction must be in (0,1]")
    if arguments.dry_test:
        result = dry_test()
        write(train.RESEARCH / "MECHANISM_REPLAY_DRY_ACCEPTANCE.json", result)
    else:
        attempts = PRIVATE / "execution_attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        path = attempts / f"attempt_{len(list(attempts.glob('attempt_*.json'))) + 1:03}.json"
        attempt = dict(status="STARTED", start_unix=time.time(), code_sha256=sha(__file__),
                       device=arguments.device, new_training_updates=0)
        write(path, attempt)
        try:
            result = replay(torch.device(arguments.device), arguments.cuda_memory_fraction)
        except Exception as error:
            attempt.update(status="FAILED", end_unix=time.time(), exception_type=type(error).__name__,
                           message=str(error), private_traceback=traceback.format_exc())
            write(path, attempt)
            raise
        attempt.update(status="COMPLETE", end_unix=time.time(), public_receipt_sha256=sha(RECEIPT))
        write(path, attempt)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    if result["status"] not in ("PASS", "COMPLETE"):
        raise AssertionError("Mechanism replay failed")


if __name__ == "__main__":
    main()
