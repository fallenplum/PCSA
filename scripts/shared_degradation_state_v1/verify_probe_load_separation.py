"""Independent saved-array replay of common-charge and third-current analyses.

Only NumPy arithmetic and authenticated existing files are used. No analysis
runner, optimizer, simulator or learned model is imported or executed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/electrode_load_separation_v1"
REPORT = ROOT / "research/electrode_load_separation_v1"
PRIVATE = ROOT / ".cache/shared_degradation_state_v1"
ASSET = PRIVATE / "electrode_observability_v1/ELECTRODE_REFERENCE.npz"
COMPONENTS = {"bulk_OCV": "OCV_bulk_V", "particle": "eta_particle_V",
    "reaction": "eta_reaction_V", "electrolyte": "eta_electrolyte_V",
    "solid_ohmic": "eta_solid_ohmic_V", "SEI_film": "eta_SEI_V",
    "negative_contact": "eta_contact_V", "solver_closure": "voltage_decomposition_residual_V"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def statistics(value):
    return dict(points=value.size, MAE_mV=float(np.abs(value).mean() * 1000),
        RMSE_mV=float(np.sqrt(np.square(value).mean()) * 1000),
        bias_mV=float(value.mean() * 1000), max_abs_mV=float(np.abs(value).max() * 1000))


def hand_estimate(value, currents, sources):
    first, second = sources
    denominator = currents[second] - currents[first]
    if denominator <= 0:
        raise ValueError("ORDERED_DISTINCT_TWO_SOURCE_CURRENTS_REQUIRED")
    beta = (value[first] - value[second]) / denominator
    alpha = value[first] + currents[first] * beta
    return alpha, beta


def compare(reported, expected, identity, maxima):
    for name, value in expected.items():
        if name not in reported:
            raise ValueError("MISSING_REPORTED_FIELD " + identity + "/" + name)
        actual = reported[name]
        if value is None:
            if actual != "":
                raise ValueError("MISSING_SUPPORT_WAS_NOT_NA " + identity + "/" + name)
        elif isinstance(value, str):
            if actual != value:
                raise ValueError("TEXT_IDENTITY_MISMATCH " + identity + "/" + name)
        else:
            difference = abs(float(actual) - float(value))
            maxima[name] = max(maxima.get(name, 0.), difference)
            if not np.isclose(float(actual), float(value), atol=1e-9, rtol=1e-9):
                raise ValueError("NUMERICAL_REPLAY_MISMATCH " + identity + "/" + name
                                 + " abs=" + str(difference))


def interpolate(archive, grid, key, dense=True):
    output = []
    offsets = archive["probe_dense_offsets"]
    for index in range(9):
        selector = slice(offsets[index], offsets[index + 1]) if dense else index
        prefix = "probe_dense_" if dense else "probe_"
        q, value = archive[prefix + "Q_Ah"][selector], archive[prefix + key][selector]
        if np.any(np.diff(q) <= 0) or grid[0] < q[0] or grid[-1] > q[-1]:
            raise ValueError("SCORED_INTERPOLATION_REQUIRES_OBSERVED_COMMON_SUPPORT")
        output.append(np.interp(grid, q, value))
    return np.asarray(output).reshape(3, 3, len(grid))


def response(values, definition):
    if definition == "young_same_load":
        return values - values[0][None]
    return values - values[0, 1][None, None]


def correlation(left, right):
    if np.std(left) <= 1e-14 or np.std(right) <= 1e-14:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def verify_charge(archive):
    receipt = read(REPORT / "CHARGE_RECEIPT.json")
    protocol = read(REPORT / "CHARGE_PROTOCOL.json")
    if receipt["protocol_sha256"] != sha(REPORT / "CHARGE_PROTOCOL.json"):
        raise ValueError("CHARGE_PROTOCOL_IDENTITY_MISMATCH")
    for filename, digest in receipt["tables_sha256"].items():
        if sha(OUTPUT / filename) != digest:
            raise ValueError("CHARGE_TABLE_HASH_MISMATCH")
    points = rows(OUTPUT / "CHARGE_POINTWISE.csv")
    aggregate = rows(OUTPUT / "CHARGE_AGGREGATE.csv")
    aggregate_index = {(r["method"], r["window"], int(r["age_cycles"]), float(r["C_rate"]), r["quantity"]): r
                       for r in aggregate}
    point_index = {(r["method"], r["window"], int(r["age_cycles"]), float(r["C_rate"]), float(r["charge_Ah"])): r
                   for r in points}
    if len(point_index) != len(points) or len(points) != 7236:
        raise ValueError("CHARGE_POINTWISE_COUNT_OR_IDENTITY_MISMATCH")
    maxima, count, deltas = {}, 0, {}
    for window, block in protocol["grids"].items():
        grid = np.linspace(*block["actual_Ah"], block["points"])
        for method in ("solver_dense_primary", "historical_150_sensitivity"):
            arrays = {name: interpolate(archive, grid, key, method == "solver_dense_primary") for name, key in
                      (("V", "V_V"), ("Ubulk", "OCV_bulk_V"), ("terminal_minus_bulk", "voltage_nonbulk_V"))}
            for name, value in arrays.items():
                deltas[(method, window, name)] = value - value[0][None]
            for stage, age in enumerate(archive["ages"]):
                for load, rate in enumerate(archive["rates"]):
                    for position, q in enumerate(grid):
                        expected = {}
                        for name, value in arrays.items():
                            expected[name + "_V"] = value[stage, load, position]
                            expected["delta_" + name + "_mV"] = deltas[(method, window, name)][stage, load, position] * 1000
                        compare(point_index[(method, window, int(age), float(rate), float(q))], expected, "charge_point", maxima)
                        count += 1
                    for name in arrays:
                        delta = deltas[(method, window, name)][stage, load]
                        expected = dict(points=len(grid), mean_signed_mV=float(delta.mean() * 1000),
                            mean_absolute_mV=float(np.abs(delta).mean() * 1000),
                            RMS_mV=float(np.sqrt(np.square(delta).mean()) * 1000),
                            maximum_absolute_mV=float(np.abs(delta).max() * 1000),
                            minimum_signed_mV=float(delta.min() * 1000), maximum_signed_mV=float(delta.max() * 1000))
                        compare(aggregate_index[(method, window, int(age), float(rate), name)], expected, "charge_aggregate", maxima)
    return dict(point_rows=count, aggregate_rows=len(aggregate), maximum_absolute_differences=maxima,
                all_arrays_share_the_registered_Ah_grids=True, same_load_young_reference_verified=True)


def verify_load(archive):
    receipt, protocol = read(REPORT / "LOAD_EXECUTION_RECEIPT.json"), read(REPORT / "LOAD_PROTOCOL.json")
    if receipt["protocol_sha256"] != sha(REPORT / "LOAD_PROTOCOL.json"):
        raise ValueError("LOAD_PROTOCOL_IDENTITY_MISMATCH")
    for name, digest in receipt["output_sha256"].items():
        if sha(OUTPUT / name) != digest:
            raise ValueError("LOAD_TABLE_HASH_MISMATCH " + name)
    scores = rows(OUTPUT / "LOAD_HELD_CURRENT_METRICS.csv")
    score_index = {(r["definition"], r["window"], int(r["age_cycles"]), float(r["held_C_rate"]), r["model"]): r
                   for r in scores}
    coefficients = rows(OUTPUT / "LOAD_ALPHA_BETA_BY_CHARGE.csv")
    coefficient_index = {(r["definition"], r["window"], int(r["age_cycles"]), float(r["held_C_rate"]), float(r["q_Ah"])): r
                         for r in coefficients}
    absorption = {(r["definition"], r["window"], int(r["age_cycles"]), float(r["held_C_rate"])): r
                  for r in rows(OUTPUT / "LOAD_ALPHA_BETA_ABSORPTION.csv")}
    component_rows = rows(OUTPUT / "LOAD_INTERNAL_COMPONENT_ATTRIBUTION.csv")
    component_index = {(r["definition"], r["window"], int(r["age_cycles"]), float(r["held_C_rate"]), r["component"]): r
                       for r in component_rows}
    maxima, checked, coefficient_count, component_count, denominator_values = {}, [], 0, 0, set()
    closure = 0.
    with np.load(PRIVATE / "PYBAMM_FROZEN_PROBES.npz", allow_pickle=False) as old:
        original75 = old["traces"][1, :, 2].astype(np.float64)
    for window, spec in protocol["grids"].items():
        if window.endswith("original75"):
            grid = original75[(original75 >= spec["min_Ah"]) & (original75 <= spec["max_Ah"])]
        else:
            grid = np.linspace(spec["min_Ah"], spec["max_Ah"], spec["points"])
        if len(grid) != spec["points"]:
            raise ValueError("LOAD_GRID_SUPPORT_COUNT_MISMATCH")
        fields = {name: interpolate(archive, grid, name) for name in ("V_V", "I_A", *COMPONENTS.values())}
        fields["eta_contact_V"] = -fields["eta_contact_V"]
        closure = max(closure, float(np.max(np.abs(sum(fields[name] for name in COMPONENTS.values()) - fields["V_V"]))))
        currents = fields["I_A"][0, :, 0]
        np.testing.assert_allclose(fields["I_A"], np.broadcast_to(currents[None, :, None], fields["I_A"].shape), atol=1e-12, rtol=0)
        for definition in protocol["definitions"]:
            voltage = response(fields["V_V"], definition)
            components = {name: response(fields[field], definition) for name, field in COMPONENTS.items()}
            for held, rate in enumerate(archive["rates"]):
                sources = [index for index in range(3) if index != held]
                denominator_values.add(float(currents[sources[1]] - currents[sources[0]]))
                for stage, age in enumerate(archive["ages"]):
                    values = voltage[stage]
                    alpha, beta = hand_estimate(values, currents, sources)
                    altered = values.copy()
                    altered[held] += 123.456
                    alpha_check, beta_check = hand_estimate(altered, currents, sources)
                    np.testing.assert_array_equal(alpha, alpha_check)
                    np.testing.assert_array_equal(beta, beta_check)
                    predictions = dict(zero=np.zeros(len(grid)), alpha_only=values[sources].mean(0),
                                       alpha_beta=alpha - currents[held] * beta)
                    for model, prediction in predictions.items():
                        source_prediction = (np.zeros_like(values[sources]) if model == "zero" else
                            np.broadcast_to(values[sources].mean(0), values[sources].shape) if model == "alpha_only" else
                            alpha[None] - currents[sources, None] * beta[None])
                        expected = dict(**statistics(prediction - values[held]),
                            held_current_A=currents[held], source_C_rates="|".join(f"{archive['rates'][index]:g}" for index in sources),
                            q_min_Ah=grid[0], q_max_Ah=grid[-1],
                            source_RMSE_mV=float(np.sqrt(np.square(source_prediction - values[sources]).mean()) * 1000),
                            fitted_scalar_coefficients=len(grid) * (0 if model == "zero" else 1 if model == "alpha_only" else 2))
                        row = score_index[(definition, window, int(age), float(rate), model)]
                        compare(row, expected, "third_current_metric", maxima)
                        checked.append(dict(definition=definition, window=window, age_cycles=int(age), model=model,
                                            **{k: expected[k] for k in ("MAE_mV", "RMSE_mV", "bias_mV", "source_RMSE_mV")}))
                    for position, q in enumerate(grid):
                        compare(coefficient_index[(definition, window, int(age), float(rate), float(q))],
                            dict(alpha_V=alpha[position], beta_Ohm=beta[position],
                                 true_held_deltaV_V=values[held, position],
                                 predicted_held_deltaV_V=predictions["alpha_beta"][position]), "two_source_coefficients", maxima)
                        coefficient_count += 1
                    alpha_parts, beta_parts = {}, {}
                    total_error = predictions["alpha_beta"] - values[held]
                    for label, part in components.items():
                        ai, bi = hand_estimate(part[stage], currents, sources)
                        alpha_parts[label], beta_parts[label] = ai, bi
                        residual = ai - currents[held] * bi - part[stage, held]
                        denominator = float(np.square(total_error).mean())
                        expected = dict(alpha_mean_mV=float(ai.mean() * 1000), alpha_RMS_mV=float(np.sqrt(np.square(ai).mean()) * 1000),
                            beta_mean_mOhm=float(bi.mean() * 1000), beta_RMS_mOhm=float(np.sqrt(np.square(bi).mean()) * 1000),
                            held_residual_MAE_mV=float(np.abs(residual).mean() * 1000),
                            held_residual_RMSE_mV=float(np.sqrt(np.square(residual).mean()) * 1000),
                            held_residual_bias_mV=float(residual.mean() * 1000),
                            signed_total_MSE_covariance_fraction=float(np.mean(residual * total_error)) / denominator if denominator > 1e-24 else None)
                        compare(component_index[(definition, window, int(age), float(rate), label)], expected, "component", maxima)
                        component_count += 1
                    bulk = components["bulk_OCV"][stage, held]
                    film = -components["SEI_film"][stage, held] / currents[held]
                    expected = dict(alpha_vs_held_bulk_RMSE_mV=float(np.sqrt(np.square(alpha - bulk).mean()) * 1000),
                        alpha_vs_held_bulk_correlation=correlation(alpha, bulk),
                        alpha_nonbulk_RMS_mV=float(np.sqrt(np.square(alpha - alpha_parts["bulk_OCV"]).mean()) * 1000),
                        beta_vs_held_film_RMSE_mOhm=float(np.sqrt(np.square(beta - film).mean()) * 1000),
                        beta_nonfilm_RMS_mOhm=float(np.sqrt(np.square(beta - beta_parts["SEI_film"]).mean()) * 1000),
                        alpha_RMS_mV=float(np.sqrt(np.square(alpha).mean()) * 1000),
                        beta_RMS_mOhm=float(np.sqrt(np.square(beta).mean()) * 1000),
                        film_resistance_mean_mOhm=float(film.mean() * 1000))
                    compare(absorption[(definition, window, int(age), float(rate))], expected, "alpha_beta_absorption", maxima)
    if len(checked) != len(scores) or len(scores) != 162 or coefficient_count != len(coefficients) or component_count != len(component_rows):
        raise ValueError("COMPLETE_THIRD_CURRENT_TABLE_SUPPORT_REQUIRED")
    summary = []
    for definition in protocol["definitions"]:
        for window in protocol["grids"]:
            for model in ("zero", "alpha_only", "alpha_beta"):
                group = [r for r in checked if r["definition"] == definition and r["window"] == window and r["model"] == model and r["age_cycles"] > 0]
                summary.append(dict(definition=definition, window=window, model=model, conditions=len(group),
                    **{metric: float(np.mean([r[metric] for r in group])) for metric in
                       ("MAE_mV", "RMSE_mV", "bias_mV", "source_RMSE_mV")}))
    return dict(metric_rows=len(checked), coefficient_rows=coefficient_count, component_rows=component_count,
        maximum_absolute_differences=maxima, current_denominators_A=sorted(denominator_values),
        source_current_order="ascending;held excluded;deltaV=alpha-I*beta", all_three_holdouts_verified=True,
        perturb_held_values_does_not_change_two_source_coefficients=True,
        additive_voltage_closure_max_abs_V=closure, reconstructed_aged_summary=summary)


def verify_fixed_rc(archive, required):
    path = OUTPUT / "LOAD_FIXED_RC_LOAD_SWAPS.csv"
    if not path.is_file():
        if required:
            raise ValueError("REGISTERED_FIXED_RC_RESULTS_NOT_YET_AVAILABLE")
        return dict(status="PENDING_OWNER_RESULT")
    records = rows(path)
    reference_records = rows(OUTPUT / "LOAD_FIXED_RC_REFERENCE_DIFFERENCES.csv")
    index = {(r["window"], int(r["age_cycles"]), float(r["from_C_rate"]), float(r["to_C_rate"]), r["calibration"]): r
             for r in records}
    reference_index = {(r["window"], int(r["age_cycles"]), float(r["C_rate"])): r for r in reference_records}
    historical = ROOT / "results/shared_degradation_state_v1/VOLTAGE_OBSERVATION_FITS.csv"
    calibration = next(row for row in rows(historical) if row["model"] == "A1" and float(row["held_C_rate"]) == .35)
    parameters = {name: float(calibration[name]) for name in ("r0_Ohm", "rp_Ohm", "tau_s")}
    protocol = read(REPORT / "LOAD_PROTOCOL.json")
    registered = protocol["fixed_RC_calibration"]
    if sha(historical) != registered["original_fits_sha256"] or any(registered[name] != value for name, value in parameters.items()):
        raise ValueError("HISTORICAL_FIXED_RC_CALIBRATION_IDENTITY_MISMATCH")
    with np.load(PRIVATE / "PYBAMM_FROZEN_PROBES.npz", allow_pickle=False) as old:
        original = old["traces"][1, :, 2].astype(np.float64)
    maxima, checks, reference_checks = {}, 0, 0
    mean_rows = []
    for window, block in protocol["grids"].items():
        grid = (original[(original >= block["min_Ah"]) & (original <= block["max_Ah"])]
                if window.endswith("original75") else np.linspace(block["min_Ah"], block["max_Ah"], block["points"]))
        fields = {name: interpolate(archive, grid, name) for name in ("V_V", "I_A", "OCV_bulk_V", "time_s")}
        rc = parameters["rp_Ohm"] * fields["I_A"] * (1 - np.exp(-fields["time_s"] / parameters["tau_s"]))
        corrected = fields["V_V"] + parameters["r0_Ohm"] * fields["I_A"] + rc
        delta_corrected = corrected - corrected[0, 1][None, None]
        delta_raw = fields["V_V"] - fields["V_V"][0, 1][None, None]
        delta_bulk = fields["OCV_bulk_V"] - fields["OCV_bulk_V"][0, 1][None, None]
        for stage, age in enumerate(archive["ages"]):
            for load, rate in enumerate(archive["rates"]):
                expected = dict(points=len(grid), q_min_Ah=grid[0], q_max_Ah=grid[-1],
                    raw_reference_difference_RMSE_mV=float(np.sqrt(np.square(delta_raw[stage, load]).mean()) * 1000),
                    corrected_reference_difference_RMSE_mV=float(np.sqrt(np.square(delta_corrected[stage, load]).mean()) * 1000),
                    bulk_reference_difference_RMSE_mV=float(np.sqrt(np.square(delta_bulk[stage, load]).mean()) * 1000),
                    corrected_minus_bulk_reference_RMSE_mV=float(np.sqrt(np.square(delta_corrected[stage, load] - delta_bulk[stage, load]).mean()) * 1000))
                compare(reference_index[(window, int(age), float(rate))], expected, "fixed_RC_reference", maxima)
                reference_checks += 1
            for first, second in ((0, 1), (0, 2), (1, 2)):
                raw_change = fields["V_V"][stage, second] - fields["V_V"][stage, first]
                bulk_change = fields["OCV_bulk_V"][stage, second] - fields["OCV_bulk_V"][stage, first]
                corrected_change = corrected[stage, second] - corrected[stage, first]
                cancellation = float(np.abs(corrected_change - (delta_corrected[stage, second] - delta_corrected[stage, first])).max())
                if cancellation > 1e-12:
                    raise ValueError("CORRECTED_COMMON_REFERENCE_FAILED_TO_CANCEL")
                for method, change in (("none", raw_change), ("fixed_RC", corrected_change), ("bulk_OCV_reference", bulk_change)):
                    expected = dict(**statistics(change),
                        excess_to_bulk_RMSE_mV=float(np.sqrt(np.square(change - bulk_change).mean()) * 1000),
                        excess_to_bulk_bias_mV=float((change - bulk_change).mean() * 1000),
                        common_corrected_reference_cancel_max_abs_V=cancellation, **parameters)
                    compare(index[(window, int(age), float(archive["rates"][first]), float(archive["rates"][second]), method)],
                            expected, "fixed_RC_load_swap", maxima)
                    checks += 1
                    mean_rows.append(dict(window=window, age_cycles=int(age), calibration=method, **statistics(change)))
    if checks != len(records) or checks != 81 or reference_checks != len(reference_records) or reference_checks != 27:
        raise ValueError("COMPLETE_FIXED_RC_SWAPS_AND_REFERENCE_CURVES_REQUIRED")
    return dict(status="PASS", load_swap_rows=checks, corrected_reference_curve_rows=reference_checks,
        maximum_absolute_differences=maxima, historical_calibration_parameters=parameters,
        original_calibration_table_sha256=sha(historical), recalibration_fits=0,
        common_corrected_reference_cancels=True, rows=mean_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-fixed-rc", action="store_true")
    options = parser.parse_args()
    started = time.perf_counter()
    parent = read(ASSET.with_name("ELECTRODE_REFERENCE_REPLAY.json"))
    if parent["status"] != "COMPLETE" or sha(ASSET) != parent["artifact_sha256"]:
        raise ValueError("CERTIFIED_ELECTRODE_REFERENCE_REQUIRED")
    with np.load(ASSET, allow_pickle=False) as archive:
        charge = verify_charge(archive)
        load = verify_load(archive)
        rc = verify_fixed_rc(archive, options.require_fixed_rc)
    result = dict(status="PASS" if rc["status"] == "PASS" else "PASS_CHARGE_AND_MAIN_LOAD_FIXED_RC_PENDING",
        code_sha256=sha(__file__), electrode_reference_sha256=sha(ASSET),
        CHARGE=charge, LOAD=load, fixed_RC=rc,
        no_held_current_fitting=True, source_only_analytic_coefficients_verified=True,
        optimizer_invocations=0, simulator_invocations=0, learned_model_forwards=0,
        limitations=["Arithmetic reconstruction does not establish physical uniqueness of alpha or beta.",
                     "All three current-pair comparisons reuse the same simulator stages and currents."],
        wall_seconds=time.perf_counter() - started)
    REPORT.mkdir(parents=True, exist_ok=True)
    destination = REPORT / "INDEPENDENT_REPLAY.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(destination)
    print(json.dumps(dict(status=result["status"], charge_points=charge["point_rows"], load_metrics=load["metric_rows"],
                          fixed_RC=rc), ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    main()
