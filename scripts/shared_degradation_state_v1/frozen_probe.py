"""Generate fixed-health voltage probes without resetting accumulated SEI."""
import os

import numpy as np

from .data import PRIVATE, RESEARCH, sha, write


AGE_CYCLES = (0, 4, 12)
PROBE_RATES = (.35, .55, .8)
SEI_KINETIC_RATE = "SEI kinetic rate constant [m.s-1]"
CHARGE = ("Charge at C/2 until 4.2 V", "Hold at 4.2 V until C/50", "Rest for 20 minutes")
FIXED_STATE = {
    "sei_thickness_m": ("X-averaged negative SEI thickness [m]", 1e-14),
    "cyclable_li_inventory_mol": ("Total lithium [mol]", 1e-8),
    "lithium_lost_to_sei_mol": ("Loss of lithium to negative SEI [mol]", 1e-8),
    "area_specific_film_resistance_Ohm_m2": ("X-averaged negative electrode resistance [Ohm.m2]", 2e-9),
}


def trace(step):
    t = step["Time [s]"].entries
    grid = np.linspace(t[0], t[-1], 150)
    q = step["Discharge capacity [A.h]"].entries
    return grid - t[0], np.stack([
        np.interp(grid, t, values) for values in (
            step["Voltage [V]"].entries, step["Current [A]"].entries, q - q[0])
    ], axis=-1)


def verify_frozen(step, snapshot):
    """Certify retained values at each solver output, including branch start."""
    summary = {}
    for name, (variable, tolerance) in FIXED_STATE.items():
        aged_value = float(snapshot[variable].entries.item())
        values = step[variable].entries
        maximum = float(np.max(np.abs(values - aged_value)))
        if not np.isfinite(maximum) or maximum > tolerance:
            raise ValueError(f"{name} did not remain at its aged snapshot, maximum error {maximum:g}")
        summary[name] = dict(aged_snapshot=aged_value, branch_start=float(values[0]),
                             branch_end=float(values[-1]), max_abs_from_snapshot=maximum)
    j_sei = float(np.max(np.abs(
        step["X-averaged negative electrode SEI interfacial current density [A.m-2]"].entries
    )))
    if j_sei != 0 or any(np.asarray(inp[SEI_KINETIC_RATE]).item() != 0 for inp in step.all_inputs):
        raise ValueError("Frozen branch has an active SEI source")
    summary["max_abs_sei_reaction_current_density_A_m2"] = j_sei
    return summary


def main():
    os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    trapezoid_alias = not hasattr(np, "trapz")
    if trapezoid_alias:
        np.trapz = np.trapezoid
    import pybamm

    # Different input values select the aged or frozen solve while preserving
    # all differential state coordinates and the distribution of existing film.
    options = {"SEI": "ec reaction limited", "SEI film resistance": "distributed"}
    model = pybamm.lithium_ion.SPMe(options)
    parameters = pybamm.ParameterValues("Mohtat2020")
    parameters.update({SEI_KINETIC_RATE: "[input]"})
    nominal = float(parameters["Nominal cell capacity [A.h]"])

    def execute(steps, *, start=None, kinetic_rate):
        simulation = pybamm.Simulation(
            model, parameter_values=parameters, experiment=pybamm.Experiment(steps, period="20 seconds")
        )
        return simulation.solve(starting_solution=start, initial_soc=.7 if start is None else None,
                                inputs={SEI_KINETIC_RATE: kinetic_rate})

    aging_rate = 1e-13
    age = execute([CHARGE], kinetic_rate=aging_rate)
    previous_age = 0
    stages, rows = [], []
    probe_traces, probe_times, rpt_traces, rpt_times = [], [], [], []
    capacities, rest_voltage = [], []
    for stage in AGE_CYCLES:
        if stage > previous_age:
            steps = [("Discharge at 1C until 3.0 V", *CHARGE)] * (stage - previous_age)
            age = execute(steps, start=age, kinetic_rate=aging_rate)
        previous_age = stage
        snapshot = age.last_state
        v_rest = float(snapshot["Voltage [V]"].entries.item())
        snapshot_y_before = snapshot.y.copy()
        rest_voltage.append(v_rest)
        rpt = execute([("Discharge at C/10 until 3.0 V",)], start=age, kinetic_rate=0)
        rpt_step = rpt.cycles[-1].steps[-1]
        rpt_state = verify_frozen(rpt_step, snapshot)
        if abs(float(rpt_step["Voltage [V]"].entries[-1]) - 3.) > 1e-4:
            raise ValueError("Reference performance test did not reach the common 3.0 V endpoint")
        q_rpt = rpt_step["Discharge capacity [A.h]"].entries
        capacity = float(q_rpt[-1] - q_rpt[0])
        capacities.append(capacity)
        time_grid, values = trace(rpt_step)
        rpt_times.append(time_grid)
        rpt_traces.append(values)
        stages.append(dict(aging_cycles=stage, snapshot_time_s=float(snapshot.t.item()),
                           rested_terminal_voltage_V=v_rest, rpt_C_rate=.1,
                           rpt_runtime_s=float(time_grid[-1]), capacity_Ah=capacity, frozen_checks=rpt_state))
        for rate in PROBE_RATES:
            duration = 1440 / rate  # equal 0.4 × nominal Ah
            probe = execute([(f"Discharge at {rate}C for {duration} seconds or until 3.0 V",)],
                            start=age, kinetic_rate=0)
            step = probe.cycles[-1].steps[-1]
            frozen = verify_frozen(step, snapshot)
            time_grid, values = trace(step)
            span = float(values[-1, 2])
            if abs(span - .4 * nominal) > .005 * nominal:
                raise ValueError("Voltage cutoff displaced a fixed-throughput probe")
            film_voltage = step["X-averaged negative electrode SEI film overpotential [V]"].entries
            current = step["Current [A]"].entries
            rows.append(dict(aging_cycles=stage, probe_C_rate=rate, rpt_capacity_Ah=capacity,
                             Q_span_Ah=span, elapsed_s=float(time_grid[-1]),
                             voltage_start_V=float(values[0, 0]), voltage_end_V=float(values[-1, 0]),
                             effective_SEI_overpotential_over_I_Ohm=float(np.median(-film_voltage / current)),
                             frozen_checks=frozen))
            probe_times.append(time_grid)
            probe_traces.append(values)
        np.testing.assert_array_equal(snapshot.y, snapshot_y_before)
        print("FROZEN_RPT", stage, capacity, "Ah", flush=True)
    capacities = np.asarray(capacities)
    loss = 1 - capacities / capacities[0]
    if np.any(np.diff(loss) <= 0):
        raise ValueError("Frozen RPTs did not span distinct ordered capacities")
    for row in rows:
        row["effective_RPT_capacity_loss"] = float(loss[AGE_CYCLES.index(row["aging_cycles"])])
    PRIVATE.mkdir(parents=True, exist_ok=True)
    path = PRIVATE / "PYBAMM_FROZEN_PROBES.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, traces=np.asarray(probe_traces, dtype=np.float32), ages=AGE_CYCLES,
                            rates=PROBE_RATES, times_s=probe_times, capacity_Ah=capacities, d_rpt=loss,
                            rest_voltage_V=rest_voltage, rpt_traces=rpt_traces, rpt_times_s=rpt_times)
    path.with_suffix(".tmp").replace(path)
    write(RESEARCH / "FROZEN_PROBE_SIMULATION.json", dict(
        status="COMPLETE", pybamm=pybamm.__version__, numpy=np.__version__,
        numpy_trapezoid_alias=trapezoid_alias, model="SPMe", parameters="Mohtat2020", options=options,
        nominal_capacity_Ah=nominal, aging_kinetic_rate_m_per_s=aging_rate,
        rpt_and_probe_kinetic_rate_m_per_s=0., disabled_other_aging={
            name: model.options[name] for name in (
                "lithium plating", "loss of active material", "particle mechanics", "SEI porosity change"
            )
        }, max_frozen_deviation_tolerance={name: item[1] for name, item in FIXED_STATE.items()},
        common_aged_snapshot_per_rpt_and_all_loads=True,
        frozen_film_scope="area-specific resistance; film voltage still changes with current",
        stage_rpt=stages, stress_probe_truth=rows, units=["V", "A_discharge_positive", "Ah_from_probe_start"],
        probe_artifact_sha256=sha(path), neural_optimizer_updates=0
    ))


if __name__ == "__main__":
    main()
