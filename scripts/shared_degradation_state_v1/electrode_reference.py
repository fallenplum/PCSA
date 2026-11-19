"""Replay frozen-health probes and export simulator-only electrode references.

All internal states are diagnostic references, never VIQ-only deployment inputs.
The historical simulation files remain read-only.  Outputs use a new directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .data import PRIVATE, RESEARCH, sha, write
from .frozen_probe import AGE_CYCLES, CHARGE, PROBE_RATES, SEI_KINETIC_RATE, verify_frozen


OUTPUT = PRIVATE / "electrode_observability_v1"
VARIABLES = {
    "V_V": "Voltage [V]",
    "I_A": "Current [A]",
    "Q_Ah": "Discharge capacity [A.h]",
    "U_n_bulk_V": "Negative electrode bulk open-circuit potential [V]",
    "U_p_bulk_V": "Positive electrode bulk open-circuit potential [V]",
    "U_n_surface_V": "X-averaged negative electrode open-circuit potential [V]",
    "U_p_surface_V": "X-averaged positive electrode open-circuit potential [V]",
    "OCV_bulk_V": "Bulk open-circuit voltage [V]",
    "OCV_surface_V": "Surface open-circuit voltage [V]",
    "theta_n_bulk": "Negative electrode stoichiometry",
    "theta_p_bulk": "Positive electrode stoichiometry",
    "theta_n_surface": "X-averaged negative particle surface stoichiometry",
    "theta_p_surface": "X-averaged positive particle surface stoichiometry",
    "c_n_bulk_mol_m3": "Average negative particle concentration [mol.m-3]",
    "c_p_bulk_mol_m3": "Average positive particle concentration [mol.m-3]",
    "c_n_surface_mol_m3": "X-averaged negative particle surface concentration [mol.m-3]",
    "c_p_surface_mol_m3": "X-averaged positive particle surface concentration [mol.m-3]",
    "Q_n_Ah": "Negative electrode capacity [A.h]",
    "Q_p_Ah": "Positive electrode capacity [A.h]",
    "n_Li_n_mol": "Total lithium in negative electrode [mol]",
    "n_Li_p_mol": "Total lithium in positive electrode [mol]",
    "n_Li_total_mol": "Total lithium [mol]",
    "n_Li_particles_mol": "Total lithium in particles [mol]",
    "n_Li_lost_SEI_mol": "Loss of lithium to negative SEI [mol]",
    "eta_particle_V": "Particle concentration overpotential [V]",
    "eta_reaction_V": "X-averaged reaction overpotential [V]",
    "eta_electrolyte_V": "X-averaged electrolyte overpotential [V]",
    "eta_concentration_V": "X-averaged concentration overpotential [V]",
    "eta_electrolyte_ohmic_V": "X-averaged electrolyte ohmic losses [V]",
    "eta_solid_ohmic_V": "X-averaged solid phase ohmic losses [V]",
    "eta_SEI_V": "X-averaged SEI film overpotential [V]",
    "eta_contact_V": "Contact overpotential [V]",
    "eta_n_reaction_V": "X-averaged negative electrode reaction overpotential [V]",
    "eta_p_reaction_V": "X-averaged positive electrode reaction overpotential [V]",
    "eta_n_SEI_V": "X-averaged negative electrode SEI film overpotential [V]",
    "eta_p_SEI_V": "X-averaged positive electrode SEI film overpotential [V]",
    "sei_thickness_m": "X-averaged negative SEI thickness [m]",
    "film_resistance_Ohm_m2": "X-averaged negative electrode resistance [Ohm.m2]",
}


def scalar_series(step, variable, count):
    values = np.asarray(step[variable].entries, dtype=np.float64).reshape(-1)
    if values.size == 1:
        values = np.full(count, values.item(), dtype=np.float64)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid scalar time-series {variable}: {values.shape}")
    return values


def export_step(step):
    absolute_time = np.asarray(step["Time [s]"].entries, dtype=np.float64).reshape(-1)
    if np.any(np.diff(absolute_time) <= 0):
        raise ValueError("Solver times must be strictly increasing")
    dense = {key: scalar_series(step, variable, absolute_time.size)
             for key, variable in VARIABLES.items()}
    dense["Q_Ah"] = dense["Q_Ah"] - dense["Q_Ah"][0]
    dense["time_s"] = absolute_time - absolute_time[0]
    absolute_grid = np.linspace(absolute_time[0], absolute_time[-1], 150)
    grid = {key: np.interp(absolute_grid, absolute_time, values)
            for key, values in dense.items() if key != "time_s"}
    grid["time_s"] = absolute_grid - absolute_time[0]
    for values in (dense, grid):
        values["voltage_nonbulk_V"] = values["V_V"] - values["OCV_bulk_V"]
        values["voltage_nonsurface_V"] = values["V_V"] - values["OCV_surface_V"]
        values["voltage_decomposition_V"] = (
            values["OCV_bulk_V"] + values["eta_particle_V"]
            + values["eta_reaction_V"] + values["eta_electrolyte_V"]
            + values["eta_solid_ohmic_V"] + values["eta_SEI_V"]
            - values["eta_contact_V"]
        )
        values["voltage_decomposition_residual_V"] = values["V_V"] - values["voltage_decomposition_V"]
        values["ocp_bulk_difference_residual_V"] = (
            values["OCV_bulk_V"] - values["U_p_bulk_V"] + values["U_n_bulk_V"])
        values["ocp_surface_difference_residual_V"] = (
            values["OCV_surface_V"] - values["U_p_surface_V"] + values["U_n_surface_V"])
    return grid, dense


def save_archive(path, arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def merge_records(prefix, records, arrays):
    for key in records[0][0]:
        arrays[f"{prefix}_{key}"] = np.stack([item[0][key] for item in records])
    lengths = [item[1]["time_s"].size for item in records]
    arrays[f"{prefix}_dense_offsets"] = np.asarray([0, *np.cumsum(lengths)], dtype=np.int64)
    for key in records[0][1]:
        arrays[f"{prefix}_dense_{key}"] = np.concatenate([item[1][key] for item in records])


def closure_summary(records):
    names = ("voltage_decomposition_residual_V", "ocp_bulk_difference_residual_V",
             "ocp_surface_difference_residual_V")
    return {name: float(max(np.max(np.abs(values[name])) for _, values in records))
            for name in names}


def main():
    began = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid
    import pybamm

    legacy_path = PRIVATE / "PYBAMM_FROZEN_PROBES.npz"
    legacy_receipt = RESEARCH / "FROZEN_PROBE_SIMULATION.json"
    legacy_metadata = json.loads(legacy_receipt.read_text(encoding="utf-8"))
    if sha(legacy_path) != legacy_metadata["probe_artifact_sha256"]:
        raise ValueError("Historical frozen-probe archive SHA differs")
    options = {"SEI": "ec reaction limited", "SEI film resistance": "distributed"}
    model = pybamm.lithium_ion.SPMe(options)
    missing = sorted(set(VARIABLES.values()) - set(model.variables))
    if missing:
        raise ValueError(f"Missing registered simulator fields: {missing}")
    parameters = pybamm.ParameterValues("Mohtat2020")
    parameters.update({SEI_KINETIC_RATE: "[input]"})
    nominal = float(parameters["Nominal cell capacity [A.h]"])

    def execute(steps, *, start=None, kinetic_rate):
        simulation = pybamm.Simulation(
            model, parameter_values=parameters,
            experiment=pybamm.Experiment(steps, period="20 seconds"))
        return simulation.solve(starting_solution=start, initial_soc=.7 if start is None else None,
                                inputs={SEI_KINETIC_RATE: kinetic_rate})

    age = execute([CHARGE], kinetic_rate=1e-13)
    previous_age = 0
    probes, rpts, snapshots, snapshot_y, rows, stages = [], [], [], [], [], []
    for stage in AGE_CYCLES:
        if stage > previous_age:
            steps = [("Discharge at 1C until 3.0 V", *CHARGE)] * (stage - previous_age)
            age = execute(steps, start=age, kinetic_rate=1e-13)
        previous_age = stage
        snapshot = age.last_state
        saved_y = np.asarray(snapshot.y, dtype=np.float64).copy()
        snapshot_y.append(saved_y.reshape(-1))
        snapshot_values = {key: float(np.asarray(snapshot[value].entries).item())
                           for key, value in VARIABLES.items()}
        snapshot_values["time_s"] = float(snapshot.t.item())
        snapshots.append(snapshot_values)
        rpt = execute([("Discharge at C/10 until 3.0 V",)], start=age, kinetic_rate=0.)
        rpt_step = rpt.cycles[-1].steps[-1]
        frozen_rpt = verify_frozen(rpt_step, snapshot)
        rpt_values = export_step(rpt_step)
        rpts.append(rpt_values)
        capacity = float(rpt_values[0]["Q_Ah"][-1])
        if abs(rpt_values[0]["V_V"][-1] - 3.) > 1e-4:
            raise ValueError("RPT missed the common 3V endpoint")
        stages.append(dict(aging_cycles=stage, capacity_Ah=capacity, frozen_checks=frozen_rpt))
        for rate in PROBE_RATES:
            probe = execute([(f"Discharge at {rate}C for {1440 / rate} seconds or until 3.0 V",)],
                            start=age, kinetic_rate=0.)
            step = probe.cycles[-1].steps[-1]
            frozen = verify_frozen(step, snapshot)
            values = export_step(step)
            probes.append(values)
            span = float(values[0]["Q_Ah"][-1])
            if abs(span - .4 * nominal) > .005 * nominal:
                raise ValueError("Voltage cutoff displaced the fixed-throughput probe")
            rows.append(dict(aging_cycles=stage, probe_C_rate=rate, frozen_checks=frozen))
        np.testing.assert_array_equal(np.asarray(snapshot.y, dtype=np.float64), saved_y)
        print("ELECTRODE_REFERENCE_STAGE", stage, "RPT_Ah", capacity, flush=True)

    capacities = np.asarray([row["capacity_Ah"] for row in stages], dtype=np.float64)
    arrays = dict(ages=np.asarray(AGE_CYCLES), rates=np.asarray(PROBE_RATES),
                  probe_age_index=np.repeat(np.arange(3), 3), probe_rate_index=np.tile(np.arange(3), 3),
                  capacity_Ah=capacities, d_rpt=1 - capacities / capacities[0],
                  snapshot_y=np.stack(snapshot_y))
    for key in snapshots[0]:
        arrays[f"snapshot_{key}"] = np.asarray([row[key] for row in snapshots], dtype=np.float64)
    merge_records("probe", probes, arrays)
    merge_records("rpt", rpts, arrays)
    theta_grid = np.linspace(1e-6, 1 - 1e-6, 2001)
    arrays["ocp_theta_grid"] = theta_grid
    for electrode, symbol in (("Negative", "n"), ("Positive", "p")):
        function = parameters[f"{electrode} electrode OCP [V]"]
        arrays[f"ocp_{symbol}_V"] = np.asarray(function(pybamm.Array(theta_grid)).evaluate()).reshape(-1)
        arrays[f"c_{symbol}_max_mol_m3"] = np.asarray(parameters[f"Maximum concentration in {electrode.lower()} electrode [mol.m-3]"])
    legacy_differences = {}
    with np.load(legacy_path, allow_pickle=False) as legacy:
        new_viq = np.stack([arrays[f"probe_{key}"] for key in ("V_V", "I_A", "Q_Ah")], axis=-1)
        for index, channel in enumerate(("V_V", "I_A", "Q_Ah")):
            legacy_differences[f"probe_{channel}_FP64_vs_old_FP32"] = float(np.max(np.abs(new_viq[..., index] - legacy["traces"][..., index])))
            legacy_differences[f"probe_{channel}_after_same_FP32_cast"] = float(np.max(np.abs(new_viq[..., index].astype(np.float32) - legacy["traces"][..., index])))
        new_rpt = np.stack([arrays[f"rpt_{key}"] for key in ("V_V", "I_A", "Q_Ah")], axis=-1)
        for key, new in (("times_s", arrays["probe_time_s"]), ("capacity_Ah", capacities),
                         ("d_rpt", arrays["d_rpt"]), ("rpt_traces", new_rpt),
                         ("rpt_times_s", arrays["rpt_time_s"])):
            legacy_differences[key] = float(np.max(np.abs(new - legacy[key])))
    path = OUTPUT / "ELECTRODE_REFERENCE.npz"
    save_archive(path, arrays)
    closures = {"probe": closure_summary(probes), "rpt": closure_summary(rpts)}
    if max(x for item in closures.values() for x in item.values()) > 1e-6:
        raise ValueError(f"Electrode/voltage decomposition failed: {closures}")
    receipt = dict(status="COMPLETE", neural_optimizer_updates=0,
        code_sha256=sha(Path(__file__)), historical_code_sha256=sha(Path(__file__).with_name("frozen_probe.py")),
        historical_probe_sha256=sha(legacy_path), historical_receipt_sha256=sha(legacy_receipt),
        artifact_sha256=sha(path), pybamm=pybamm.__version__, numpy=np.__version__, python=sys.version.split()[0],
        model="SPMe", parameters="Mohtat2020", options=options, nominal_capacity_Ah=nominal,
        aging_kinetic_rate_m_per_s=1e-13, rpt_and_probe_kinetic_rate_m_per_s=0.,
        stage_rpt=stages, stress_probe_truth=rows, voltage_closure_max_abs_V=closures,
        historical_replay_max_abs_differences=legacy_differences,
        fields={key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in arrays.items()},
        pybamm_variable_mapping=VARIABLES,
        scope=dict(internal_states="offline_simulator_diagnostic_only", dense="original solver output times, ragged offsets",
                   aligned_grid="same 150 uniformly spaced absolute-time interpolation as historical frozen_probe.trace",
                   electrode_capacity="full-stoichiometry active-material capacity, distinct from voltage-cutoff RPT capacity",
                   degradation_options="SEI active during aging; plating/LAM/particle mechanics/SEI porosity disabled",
                   snapshot="complete differential/algebraic state vector plus electrode observables; no opaque solution pickle"),
        wall_seconds=time.time()-began)
    write(OUTPUT / "ELECTRODE_REFERENCE_REPLAY.json", receipt)
    print("ELECTRODE_REFERENCE_COMPLETE", json.dumps(dict(sha256=receipt["artifact_sha256"],
          wall_seconds=receipt["wall_seconds"], replay=legacy_differences, closure=closures)), flush=True)


if __name__ == "__main__":
    main()
