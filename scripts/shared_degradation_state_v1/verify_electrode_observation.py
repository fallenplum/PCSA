"""Independently replay saved voltage-observation fits without optimization.

Reconstruction uses NumPy and the authenticated frozen arrays plus published
parameter tables. It does not import either observation fitter or simulator.
"""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/electrode_observability_v1"
REPORT = ROOT / "research/electrode_observability_v1"
OLD_OUTPUT = ROOT / "results/shared_degradation_state_v1"
OLD_REPORT = ROOT / "research/shared_degradation_state_v1"
ASSET = ROOT / ".cache/shared_degradation_state_v1/PYBAMM_FROZEN_PROBES.npz"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(piece)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(error):
    return dict(points=int(error.size), MAE_mV=float(1000 * np.mean(np.abs(error))),
                RMSE_mV=float(1000 * np.sqrt(np.mean(np.square(error)))),
                bias_mV=float(1000 * np.mean(error)))


def key(row):
    return row["protocol"], float(row["held_C_rate"]), row["arm"], int(row["age_cycles"])


def verify():
    began = time.perf_counter()
    lock_path, receipt_path = REPORT / "OBSERVATION_LOCK.json", REPORT / "OBSERVATION_RECEIPT.json"
    specification, receipt = read(lock_path), read(receipt_path)
    simulation = read(OLD_REPORT / "FROZEN_PROBE_SIMULATION.json")
    old_receipt = read(OLD_REPORT / "OBSERVATION_FIT_RECEIPT.json")
    if receipt["status"] != "COMPLETE" or receipt["lock_sha256"] != sha(lock_path):
        raise ValueError("COMPLETE_LOCK_MATCHED_OBSERVATION_RECEIPT_REQUIRED")
    if sha(ASSET) != simulation["probe_artifact_sha256"] or sha(ASSET) != specification["probe_sha256"]:
        raise ValueError("FROZEN_PROBE_ARRAY_IDENTITY_MISMATCH")
    if (sha(OLD_REPORT / "FROZEN_PROBE_SIMULATION.json") != specification["simulation_receipt_sha256"]
            or sha(OLD_REPORT / "OBSERVATION_FIT_RECEIPT.json") != specification["historical_fit_receipt_sha256"]
            or sha(ROOT / "scripts/shared_degradation_state_v1/electrode_observation_fit.py")
                != specification["runner_sha256"]):
        raise ValueError("OBSERVATION_CODE_OR_PARENT_RECEIPT_IDENTITY_MISMATCH")
    for directory, expected in ((OUTPUT, receipt["tables"]), (OLD_OUTPUT, old_receipt["tables"])):
        for filename, digest in expected.items():
            if sha(directory / filename) != digest:
                raise ValueError("RESULT_TABLE_HASH_MISMATCH " + filename)
    with np.load(ASSET, allow_pickle=False) as archive:
        ages = archive["ages"].astype(int)
        rates = archive["rates"]
        observations = archive["traces"].astype(np.float64).reshape(3, 3, 150, 3)
        times = archive["times_s"].astype(np.float64).reshape(3, 3, 150)
        rpt = archive["d_rpt"].astype(np.float64)
        capacity = archive["capacity_Ah"].astype(np.float64)
    if tuple(ages) != (0, 4, 12) or tuple(rates) != (.35, .55, .8):
        raise ValueError("EXACT_REGISTERED_THREE_HEALTHS_AND_THREE_LOADS_REQUIRED")
    np.testing.assert_allclose(rpt, 1 - capacity / capacity[0], atol=0, rtol=0)
    voltage, current, charge = np.moveaxis(observations, -1, 0)
    historical_parameters = rows(OLD_OUTPUT / "VOLTAGE_OBSERVATION_FITS.csv")
    historical_metrics = rows(OLD_OUTPUT / "VOLTAGE_OBSERVATION_LOADS.csv")
    new_parameters = rows(OUTPUT / "FIT_PARAMETERS.csv")
    reported = rows(OUTPUT / "HELD_OBSERVATION.csv")
    parameter_index = {key(row): row for row in new_parameters}
    reported_index = {key(row): row for row in reported}
    if (len(reported) != 162 or len(reported_index) != 162
            or len(new_parameters) != 126 or len(parameter_index) != 126):
        raise ValueError("EXACT_162_COMPARISONS_AND_42_THREE_STAGE_FITS_REQUIRED")
    maximum = {metric: 0. for metric in ("MAE_mV", "RMSE_mV", "bias_mV")}
    source_maximum, support_errors, count_old, count_new = 0., 0, 0, 0
    reconstruction = []
    source_support_rows = []
    fitted_groups = []
    for held, rate in enumerate(rates):
        source_loads = [index for index in range(3) if index != held]
        reference = min(source_loads, key=lambda index: abs(rates[index] - .55))
        old = {row["model"]: row for row in historical_parameters
               if float(row["held_C_rate"]) == float(rate)}
        calibration = old["A1"]
        r0, rp, tau = (float(calibration[name]) for name in ("r0_Ohm", "rp_Ohm", "tau_s"))
        polarization = rp * current * (-np.expm1(-times / tau))
        reference_charge = charge[0, reference]
        reference_span = float(reference_charge[-1] - reference_charge[0])
        offset_bound = .03 * reference_span
        knots = np.linspace(reference_charge[0], reference_charge[-1], 12)
        reference_voltage = voltage[0, reference] + current[0, reference] * r0 + polarization[0, reference]
        potential = np.minimum.accumulate(np.interp(knots, reference_charge, reference_voltage))
        common = ((charge - offset_bound >= reference_charge[0])
                  & (charge / (1 - .45) + offset_bound <= reference_charge[-1]))
        fraction = charge / reference_span
        basis = 4 * fraction * (1 - fraction)
        interval = ((fraction >= specification["holdout_charge_fraction"][0])
                    & (fraction < specification["holdout_charge_fraction"][1]))
        for protocol in ("load", "load_plus_charge"):
            training = common[1:, source_loads].copy()
            testing = common[:, held].copy()
            if protocol == "load_plus_charge":
                training &= ~interval[1:, source_loads]
                testing &= interval[:, held]
                if np.any(training & interval[1:, source_loads]):
                    raise ValueError("AGED_SOURCE_CHARGE_HOLDOUT_OVERLAP")
            source_support_rows.append(dict(protocol=protocol, held_C_rate=float(rate),
                aged_source_points=int(training.sum()), held_points_per_stage=testing.sum(-1).tolist(),
                reference_C_rate=float(rates[reference]), young_reference_unchanged=True))
            for arm in ("A1", "A2", "A3", "A4", "U1", "U2", "U3", "U4", "U5"):
                reuse = protocol == "load" and arm.startswith("A")
                if reuse:
                    saved = old[arm]
                    damage = np.asarray([float(saved["d_age_" + str(age)]) for age in ages])
                    stretch = np.zeros(3) if arm == "A4" else damage
                    film = float(saved["gamma_Ohm"]) * damage
                    offset = np.asarray([float(saved["offset_Ah_age_" + str(age)]) for age in ages])
                    shape = np.zeros(3)
                else:
                    saved = [parameter_index[(protocol, float(rate), arm, int(age))] for age in ages]
                    coordinates = [np.asarray([float(row[name]) for row in saved])
                                   for name in ("stretch_d", "film_Ohm", "offset_Ah", "shape_Ah")]
                    stretch, film, offset, shape = coordinates
                    if any(int(row["parameters"]) != int(saved[0]["parameters"]) for row in saved):
                        raise ValueError("INCONSISTENT_GROUP_PARAMETER_COUNT")
                    if np.any(stretch < -1e-12) or np.any(stretch > .45 + 1e-12):
                        raise ValueError("SAVED_STRETCH_BOUND_VIOLATION")
                    if np.any(np.abs(offset) > offset_bound + 1e-12):
                        raise ValueError("SAVED_OFFSET_BOUND_VIOLATION")
                    if np.any(film < -1e-12) or np.any(film > .081 + 1e-12):
                        raise ValueError("SAVED_FILM_BOUND_VIOLATION")
                    if np.any(np.abs(shape) > .02 * reference_span + 1e-12):
                        raise ValueError("SAVED_SINGLE_SHAPE_BASIS_BOUND_VIOLATION")
                    derivative = 1 / (1 - stretch[:, None, None]) + shape[:, None, None] * 4 * (1 - 2 * fraction) / reference_span
                    if derivative.min() < .92 - 1e-12:
                        raise ValueError("SAVED_WARP_MONOTONICITY_VIOLATION")
                transformed = (charge / (1 - stretch[:, None, None])
                               + offset[:, None, None] + shape[:, None, None] * basis)
                if (transformed[common].min() < knots[0] - 1e-12
                        or transformed[common].max() > knots[-1] + 1e-12):
                    raise ValueError("REFERENCE_EXTRAPOLATION_ON_ORIGINAL_SUPPORT")
                prediction = np.interp(transformed, knots, potential) - current * (r0 + film[:, None, None]) - polarization
                residual = prediction - voltage
                if not reuse:
                    source_rmse = float(1000 * np.sqrt(np.mean(np.square(residual[1:, source_loads][training]))))
                    for row in saved:
                        difference = abs(source_rmse - float(row["source_RMSE_mV"]))
                        source_maximum = max(source_maximum, difference)
                        if difference > 1e-8:
                            raise ValueError("SAVED_SOURCE_OBJECTIVE_RECONSTRUCTION_MISMATCH")
                    fitted_groups.append(dict(protocol=protocol, held_C_rate=float(rate), arm=arm,
                        source_RMSE_mV=source_rmse, parameters=int(saved[0]["parameters"])))
                    count_new += 1
                for stage, age in enumerate(ages):
                    row_id = (protocol, float(rate), arm, int(age))
                    row = reported_index[row_id]
                    actual = metrics(residual[stage, held][testing[stage]])
                    if (actual["points"] != int(row["points"])
                            or int(training.sum()) != int(row["aged_source_points"])
                            or (row["historical_replay"] == "True") != reuse
                            or float(row["reference_C_rate"]) != float(rates[reference])):
                        support_errors += 1
                        raise ValueError("REPORTED_HELD_SUPPORT_OR_REFERENCE_IDENTITY_MISMATCH")
                    errors = {}
                    for metric in maximum:
                        errors[metric] = abs(actual[metric] - float(row[metric]))
                        maximum[metric] = max(maximum[metric], errors[metric])
                        if errors[metric] > 1e-8:
                            raise ValueError("HELD_OBSERVATION_METRIC_RECONSTRUCTION_MISMATCH")
                    if reuse:
                        old_row = next(previous for previous in historical_metrics
                            if float(previous["held_C_rate"]) == float(rate) and previous["role"] == "held"
                            and previous["model"] == arm and int(previous["age_cycles"]) == int(age))
                        if any(abs(actual[metric] - float(old_row[metric])) > 1e-8 for metric in maximum):
                            raise ValueError("ORIGINAL_A1_A4_HELD_REPLAY_MISMATCH")
                        count_old += 1
                    reconstruction.append(dict(protocol=protocol, held_C_rate=float(rate), arm=arm,
                                               age_cycles=int(age), **actual))
    if count_old != 36 or count_new != 42:
        raise ValueError("EXACT_OLD_REPLAYS_AND_NEW_FITS_COUNT_MISMATCH")
    aggregates = []
    for protocol in ("load", "load_plus_charge"):
        for arm in ("A1", "A2", "A3", "A4", "U1", "U2", "U3", "U4", "U5"):
            for age in ages:
                selected = [row for row in reconstruction if row["protocol"] == protocol
                            and row["arm"] == arm and row["age_cycles"] == int(age)]
                aggregates.append(dict(protocol=protocol, arm=arm, age_cycles=int(age),
                    held_loads=len(selected), points=sum(row["points"] for row in selected),
                    **{metric: float(np.mean([row[metric] for row in selected])) for metric in maximum}))
    result = dict(status="PASS", verifier_code_sha256=sha(__file__),
        independent_reconstruction="NumPy-only from certified frozen probe arrays and saved calibrated/fitted parameters",
        imported_observation_fitter=False, optimizer_invocations=0, simulator_invocations=0,
        neural_updates=0, observation_lock_sha256=sha(lock_path),
        observation_receipt_sha256=sha(receipt_path), frozen_probe_sha256=sha(ASSET),
        rows_reconstructed=len(reconstruction), historical_rows_replayed=count_old,
        newly_fitted_parameter_groups_replayed=count_new, source_objectives_replayed=count_new,
        held_support_mismatches=support_errors, held_metric_max_abs_error_mV=maximum,
        source_RMSE_max_abs_error_mV=source_maximum,
        age_cycles=ages.tolist(), probe_C_rates=rates.tolist(), RPT_capacity_Ah=capacity.tolist(),
        RPT_capacity_loss_percent=(100 * rpt).tolist(), source_and_held_support=source_support_rows,
        common_support_and_no_extrapolation_verified=True, saved_bound_and_monotonicity_checks_passed=True,
        aggregates=aggregates, parameter_table_sha256=sha(OUTPUT / "FIT_PARAMETERS.csv"),
        held_table_sha256=sha(OUTPUT / "HELD_OBSERVATION.csv"),
        limits=["Validation reconstructs saved predictions and objectives; it does not establish global optimizer optimality.",
                "Charge-band holdout excludes aged source residuals while the young-source reference and calibration remain known.",
                "The fitted observation variables are proxies under one simulator parameter set; physical identifiability is not established."],
        wall_seconds=time.perf_counter() - began)
    path = REPORT / "INDEPENDENT_OBSERVATION_REPLAY.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)
    print(json.dumps({key: result[key] for key in ("status", "rows_reconstructed", "historical_rows_replayed",
        "newly_fitted_parameter_groups_replayed", "held_metric_max_abs_error_mV", "source_RMSE_max_abs_error_mV")}), flush=True)
    return result


if __name__ == "__main__":
    verify()
