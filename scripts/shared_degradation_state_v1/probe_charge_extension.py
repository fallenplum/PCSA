"""Frozen-health voltage changes on shared absolute-charge probe intervals.

Only authenticated saved simulator outputs are read. Original solver points
provide the primary interpolation, with the historical 150-point export as a
sensitivity check. No simulator solve, parameter fit or model forward runs.
"""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / ".cache/shared_degradation_state_v1"
REFERENCE = PRIVATE / "electrode_observability_v1/ELECTRODE_REFERENCE.npz"
REFERENCE_RECEIPT = REFERENCE.with_name("ELECTRODE_REFERENCE_REPLAY.json")
OUTPUT = ROOT / "results/electrode_load_separation_v1"
REPORT = ROOT / "research/electrode_load_separation_v1"
WINDOWS = {"old_charge_range": (.067, 1.0604), "extended_charge_range": (1.06, 2.)}
GRID_POINTS = 201
QUANTITIES = ("V", "Ubulk", "terminal_minus_bulk")
FIELDS = {"V": "V_V", "Ubulk": "OCV_bulk_V", "terminal_minus_bulk": "voltage_nonbulk_V"}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    temporary.replace(path)


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(mean_signed_mV=float(1000 * values.mean()),
                mean_absolute_mV=float(1000 * np.abs(values).mean()),
                RMS_mV=float(1000 * np.sqrt(np.square(values).mean())),
                maximum_absolute_mV=float(1000 * np.abs(values).max()),
                minimum_signed_mV=float(1000 * values.min()),
                maximum_signed_mV=float(1000 * values.max()))


def interpolate(q, values, grid):
    if (q.ndim != 1 or np.any(np.diff(q) <= 0) or not np.isfinite(q).all()
            or not np.isfinite(values).all() or values.shape != q.shape
            or grid[0] < q[0] or grid[-1] > q[-1]):
        raise ValueError("COMMON_CHARGE_GRID_OUTSIDE_STRICTLY_ORDERED_OBSERVED_SUPPORT")
    return np.interp(grid, q, values)


def run():
    started = time.perf_counter()
    simulation = read(REFERENCE_RECEIPT)
    original_simulation_path = ROOT / "research/shared_degradation_state_v1/FROZEN_PROBE_SIMULATION.json"
    original_simulation = read(original_simulation_path)
    historical = PRIVATE / "PYBAMM_FROZEN_PROBES.npz"
    if (simulation["status"] != "COMPLETE" or sha(REFERENCE) != simulation["artifact_sha256"]
            or sha(historical) != original_simulation["probe_artifact_sha256"]
            or simulation["historical_probe_sha256"] != sha(historical)
            or simulation["rpt_and_probe_kinetic_rate_m_per_s"] != 0):
        raise ValueError("AUTHENTICATED_COMMON_FROZEN_HEALTH_REFERENCE_REQUIRED")
    parent_hashes = {"ELECTRODE_REFERENCE.npz": sha(REFERENCE),
                     "ELECTRODE_REFERENCE_REPLAY.json": sha(REFERENCE_RECEIPT),
                     "PYBAMM_FROZEN_PROBES.npz": sha(historical),
                     "FROZEN_PROBE_SIMULATION.json": sha(original_simulation_path)}
    with np.load(REFERENCE, allow_pickle=False) as archive:
        ages, rates = archive["ages"].copy(), archive["rates"].copy()
        age_indices, rate_indices = archive["probe_age_index"], archive["probe_rate_index"]
        if (tuple(ages) != (0, 4, 12) or tuple(rates) != (.35, .55, .8)
                or not np.array_equal(age_indices, np.repeat(np.arange(3), 3))
                or not np.array_equal(rate_indices, np.tile(np.arange(3), 3))):
            raise ValueError("ORIGINAL_NINE_PROBE_IDENTITY_ORDER_REQUIRED")
        offsets = archive["probe_dense_offsets"]
        datasets = {}
        for method in ("solver_dense_primary", "historical_150_sensitivity"):
            probes = []
            for index in range(9):
                if method == "solver_dense_primary":
                    selector = slice(offsets[index], offsets[index + 1])
                    prefix = "probe_dense_"
                else:
                    selector = index
                    prefix = "probe_"
                values = {key: np.asarray(archive[prefix + field][selector], dtype=np.float64)
                          for key, field in {"Q": "Q_Ah", **FIELDS}.items()}
                if any(not np.isfinite(value).all() for value in values.values()):
                    raise ValueError("NONFINITE_REFERENCE_PROBE_ARRAY")
                if np.any(np.diff(values["Q"]) <= 0):
                    raise ValueError("REFERENCE_PROBE_CHARGE_MUST_BE_STRICTLY_INCREASING")
                np.testing.assert_allclose(values["V"] - values["Ubulk"], values["terminal_minus_bulk"],
                                           atol=1e-12, rtol=0)
                probes.append(values)
            datasets[method] = probes
        raw_closure = {method: float(max(np.max(np.abs(probe["V"] - probe["Ubulk"]
                      - probe["terminal_minus_bulk"])) for probe in probes))
                       for method, probes in datasets.items()}
        decomposition = float(max(np.max(np.abs(archive[prefix + "voltage_decomposition_residual_V"]))
                                  for prefix in ("probe_", "probe_dense_")))
        capacities, damage = archive["capacity_Ah"].copy(), archive["d_rpt"].copy()
        young = archive["probe_Q_Ah"][0].copy()
    np.testing.assert_allclose(damage, 1 - capacities / capacities[0], atol=0, rtol=0)
    if decomposition > 1e-6:
        raise ValueError("PARENT_SIMULATOR_VOLTAGE_DECOMPOSITION_FAILED")
    common_low = max(float(probe["Q"][0]) for probes in datasets.values() for probe in probes)
    common_high = min(float(probe["Q"][-1]) for probes in datasets.values() for probe in probes)
    grids, grid_receipt = {}, {}
    for name, requested in WINDOWS.items():
        left, right = max(requested[0], common_low), min(requested[1], common_high)
        if left >= right:
            raise ValueError("NO_COMMON_CHARGE_SUPPORT_FOR_REGISTERED_INTERVAL")
        grids[name] = np.linspace(left, right, GRID_POINTS)
        grid_receipt[name] = dict(requested_Ah=list(requested), actual_Ah=[left, right],
            common_to_all_ages_loads_and_export_methods=True, points=GRID_POINTS,
            clipped_to_observed_support=left != requested[0] or right != requested[1],
            grid_definition="uniform_absolute_Ah;201_including_endpoints;interpolation_no_extrapolation")
    protocol = dict(scope="saved_simulator_observables_only", parent_sha256=parent_hashes,
        code_sha256=sha(__file__), ages=ages.tolist(), C_rates=rates.tolist(),
        grids=grid_receipt, primary_method="solver_dense_primary",
        sensitivity_method="historical_150_sensitivity", delta_reference="age0_at_the_same_load_and_absolute_Ah",
        aggregation="arithmetic_mean_of_same_grid_point_functions;load_aggregates_equal_weight_each_load",
        inference="descriptive_signal_response;no_noise_model_or_detection_threshold",
        current_or_load_not_used_to_fit_any_parameter=True,
        boundary_overlap_Ah=[1.06, 1.0604], window_overlap_is_intentional=True,
        simulator_invocations=0, optimizer_invocations=0, neural_forwards=0)
    lock_path = REPORT / "CHARGE_PROTOCOL.json"
    if lock_path.exists() and read(lock_path) != protocol:
        raise ValueError("CHARGE_PROTOCOL_CHANGED_REQUIRES_NEW_REGISTERED_OUTPUT")
    write(lock_path, protocol)
    point_rows, aggregate_rows, sensitivity_rows, interpolated = [], [], [], {}
    maximum_closure, maximum_delta_closure, maximum_mse_closure = 0., 0., 0.
    for method, probes in datasets.items():
        for window, grid in grids.items():
            for rate_index, rate in enumerate(rates):
                reference = {quantity: interpolate(probes[rate_index]["Q"], probes[rate_index][quantity], grid)
                             for quantity in QUANTITIES}
                for stage_index, age in enumerate(ages):
                    probe = probes[stage_index * 3 + rate_index]
                    value = {quantity: interpolate(probe["Q"], probe[quantity], grid) for quantity in QUANTITIES}
                    delta = {quantity: value[quantity] - reference[quantity] for quantity in QUANTITIES}
                    closure = value["V"] - value["Ubulk"] - value["terminal_minus_bulk"]
                    delta_closure = delta["V"] - delta["Ubulk"] - delta["terminal_minus_bulk"]
                    maximum_closure = max(maximum_closure, float(np.abs(closure).max()))
                    maximum_delta_closure = max(maximum_delta_closure, float(np.abs(delta_closure).max()))
                    mse_bulk = float(np.square(delta["Ubulk"]).mean())
                    mse_nonbulk = float(np.square(delta["terminal_minus_bulk"]).mean())
                    mse_cross = float(2 * np.mean(delta["Ubulk"] * delta["terminal_minus_bulk"]))
                    mse_total = float(np.square(delta["V"]).mean())
                    difference = abs(mse_total - mse_bulk - mse_nonbulk - mse_cross)
                    maximum_mse_closure = max(maximum_mse_closure, difference)
                    interpolated[(method, window, int(age), float(rate))] = value
                    identity = dict(method=method, window=window, age_cycles=int(age), C_rate=float(rate),
                                    RPT_capacity_loss_percent=float(100 * damage[stage_index]))
                    for index, q in enumerate(grid):
                        row = dict(**identity, charge_Ah=float(q),
                                   closure_V=float(closure[index]), delta_closure_V=float(delta_closure[index]))
                        for quantity in QUANTITIES:
                            row[quantity + "_V"] = float(value[quantity][index])
                            row["delta_" + quantity + "_mV"] = float(1000 * delta[quantity][index])
                        point_rows.append(row)
                    for quantity in QUANTITIES:
                        aggregate_rows.append(dict(**identity, quantity=quantity, points=GRID_POINTS,
                            q_low_Ah=float(grid[0]), q_high_Ah=float(grid[-1]),
                            **summary(delta[quantity]),
                            delta_V_MSE_mV2=mse_total * 1e6,
                            delta_Ubulk_MSE_mV2=mse_bulk * 1e6,
                            delta_nonbulk_MSE_mV2=mse_nonbulk * 1e6,
                            MSE_cross_term_mV2=mse_cross * 1e6))
    for window in grids:
        for age in ages:
            for rate in rates:
                dense = interpolated[("solver_dense_primary", window, int(age), float(rate))]
                exported = interpolated[("historical_150_sensitivity", window, int(age), float(rate))]
                for quantity in QUANTITIES:
                    sensitivity_rows.append(dict(window=window, age_cycles=int(age), C_rate=float(rate), quantity=quantity,
                        points=GRID_POINTS, comparison="historical150_minus_solver_dense_on_identical_absolute_Ah_grid",
                        **summary(exported[quantity] - dense[quantity])))
    if maximum_closure > 1e-12 or maximum_delta_closure > 1e-12 or maximum_mse_closure > 1e-14:
        raise ValueError("CHARGE_VOLTAGE_OR_MSE_CLOSURE_FAILED")
    load_equal = []
    for method in datasets:
        for window in grids:
            for age in ages:
                for quantity in QUANTITIES:
                    selected = [row for row in aggregate_rows if row["method"] == method and row["window"] == window
                                and row["age_cycles"] == int(age) and row["quantity"] == quantity]
                    load_equal.append(dict(method=method, window=window, age_cycles=int(age), quantity=quantity,
                        loads=3, grid_points_per_load=GRID_POINTS,
                        **{metric: float(np.mean([row[metric] for row in selected])) for metric in
                           ("mean_signed_mV", "mean_absolute_mV", "RMS_mV", "maximum_absolute_mV")}))
    with np.load(historical, allow_pickle=False) as old:
        max_legacy = max(float(np.max(np.abs(datasets["historical_150_sensitivity"][index][quantity].astype(np.float32)
                     - old["traces"][index, :, channel])))
                     for index in range(9) for quantity, channel in (("V", 0),))
    if max_legacy != 0:
        raise ValueError("OLD_150_POINT_TERMINAL_VOLTAGE_IDENTITY_CHANGED")
    legacy_mask = (young - .03 * (young[-1] - young[0]) >= young[0]) & (
        young / (1 - .45) + .03 * (young[-1] - young[0]) <= young[-1])
    old_grid = young[legacy_mask]
    old_window_sensitivity = []
    for age_index, age in enumerate(ages):
        for rate_index, rate in enumerate(rates):
            index = age_index * 3 + rate_index
            for quantity in QUANTITIES:
                values = {method: interpolate(probes[index]["Q"], probes[index][quantity], old_grid)
                          for method, probes in datasets.items()}
                old_window_sensitivity.append(dict(age_cycles=int(age), C_rate=float(rate), quantity=quantity,
                    points=len(old_grid), q_low_Ah=float(old_grid[0]), q_high_Ah=float(old_grid[-1]),
                    **summary(values["historical_150_sensitivity"] - values["solver_dense_primary"])))
    outputs = {"CHARGE_POINTWISE.csv": point_rows, "CHARGE_AGGREGATE.csv": aggregate_rows,
               "CHARGE_LOAD_EQUAL.csv": load_equal, "CHARGE_150_SENSITIVITY.csv": sensitivity_rows,
               "CHARGE_OLD_75_POINT_SENSITIVITY.csv": old_window_sensitivity}
    for name, value in outputs.items():
        table(OUTPUT / name, value)
    old_rows = [row for row in load_equal if row["method"] == "solver_dense_primary"
                and row["age_cycles"] == 4 and row["quantity"] == "Ubulk"]
    early = {row["window"]: row for row in old_rows}
    response = dict(stage="first_aged_stage_4_cycles", RPT_loss_percent=float(100 * damage[1]),
        old_window_Ubulk_RMS_mV=early["old_charge_range"]["RMS_mV"],
        extended_window_Ubulk_RMS_mV=early["extended_charge_range"]["RMS_mV"],
        extended_window_larger_bulk_response=(early["extended_charge_range"]["RMS_mV"]
                                            > early["old_charge_range"]["RMS_mV"]),
        interpretation="response_is_present_or_absent_at_the_first_available_aged_snapshot;onset_time_is_not_observed",
        earlier_than_four_aging_cycles_tested=False, detection_threshold_or_statistical_significance_claim=False)
    result = dict(status="PASS", protocol_sha256=sha(lock_path), code_sha256=sha(__file__),
        input_sha256=parent_hashes, ages=ages.tolist(), loads_C=rates.tolist(),
        common_absolute_Ah_support=[common_low, common_high], windows=grid_receipt,
        primary_raw_solver_points=[len(probe["Q"]) for probe in datasets["solver_dense_primary"]],
        pointwise_rows=len(point_rows), aggregate_rows=len(aggregate_rows),
        old_150_terminal_voltage_same_FP32_max_abs_diff_V=max_legacy,
        original_75_mask_points=len(old_grid), original_75_actual_charge_Ah=[float(old_grid[0]), float(old_grid[-1])],
        closure_max_abs_V=maximum_closure, delta_closure_max_abs_V=maximum_delta_closure,
        delta_MSE_identity_max_abs_V2=maximum_mse_closure, parent_voltage_decomposition_max_abs_V=decomposition,
        raw_V_bulk_nonbulk_closure=raw_closure, load_equal_aggregates=load_equal,
        first_aged_response=response, tables_sha256={name: sha(OUTPUT / name) for name in outputs},
        simulator_invocations=0, optimizer_invocations=0, neural_forwards=0, future_SOH_labels_used=False,
        limitations=["Only one SPMe/Mohtat2020 parameterization and three frozen aging stages are available.",
            "Bulk voltage is a simulator internal reference; it is unavailable to the deployed VIQ-only predictor.",
            "Terminal-minus-bulk is the aggregate voltage contribution outside bulk OCV; it does not isolate film resistance.",
            "Both methods interpolate saved observations in absolute Ah; grid points are not independent measurements.",
            "The two registered intervals overlap by 0.0004 Ah and do not represent disjoint partitions.",
            "A response at stage four cannot locate its onset at an earlier stage."],
        wall_seconds=time.perf_counter() - started)
    for name, path in (("ELECTRODE_REFERENCE.npz", REFERENCE), ("ELECTRODE_REFERENCE_REPLAY.json", REFERENCE_RECEIPT),
                       ("PYBAMM_FROZEN_PROBES.npz", historical), ("FROZEN_PROBE_SIMULATION.json", original_simulation_path)):
        if sha(path) != parent_hashes[name]:
            raise ValueError("READ_ONLY_PARENT_CHANGED_DURING_CHARGE_DIAGNOSTIC")
    write(REPORT / "CHARGE_RECEIPT.json", result)
    print(json.dumps(dict(status="PASS", pointwise_rows=len(point_rows), first_aged_response=response,
                          closure_max_abs_V=maximum_closure, outputs=list(outputs)), ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    run()
