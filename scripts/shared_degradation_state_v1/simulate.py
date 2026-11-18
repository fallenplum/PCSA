"""Independent PyBaMM SPMe known-state branch interventions (no fitting)."""
import os

import numpy as np

from .data import PRIVATE, RESEARCH, sha, write


def run():
    os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    # On NumPy releases that removed the old name, expose the identical
    # trapezoidal rule to PyBaMM's eSOH initialization.
    trapezoid_compat = not hasattr(np, "trapz")
    if trapezoid_compat:
        np.trapz = np.trapezoid
    import pybamm

    options = {"SEI":"ec reaction limited","SEI film resistance":"distributed"}
    parameters = pybamm.ParameterValues("Mohtat2020")
    parameters.update({"SEI kinetic rate constant [m.s-1]":1e-13})
    nominal = float(parameters["Nominal cell capacity [A.h]"])
    model = pybamm.lithium_ion.SPMe(options)
    charge = ("Charge at C/2 until 4.2 V","Hold at 4.2 V until C/50","Rest for 20 minutes")

    def execute(steps, starting=None):
        experiment = pybamm.Experiment(steps, period="20 seconds")
        simulation = pybamm.Simulation(model, parameter_values=parameters, experiment=experiment)
        if starting is None:
            return simulation.solve(initial_soc=.7)
        return simulation.solve(starting_solution=starting)

    initial = execute([charge])
    age = initial
    ages, rates = [0,4,12], [.35,.55,.8]
    traces, truth = [], []
    past = 0
    for stage in ages:
        if stage > past:
            tasks = [("Discharge at 1C until 3.0 V", *charge)] * (stage-past)
            age = execute(tasks, age)
        past = stage
        rpt = execute([("Discharge at C/10 until 3.0 V",)], age)
        rpt_q = rpt.cycles[-1].steps[-1]["Discharge capacity [A.h]"].entries
        cap = float(rpt_q[-1]-rpt_q[0])
        for rate in rates:
            # Equal 0.4*nominal Ah throughput and the same starting solution.
            probe = execute([(f"Discharge at {rate}C for {1440/rate} seconds or until 3.0 V",)], age)
            sol = probe.cycles[-1].steps[-1]
            ts = sol["Time [s]"].entries
            fine_t = np.linspace(ts[0],ts[-1],150)
            current = sol["Current [A]"].entries
            q = sol["Discharge capacity [A.h]"].entries
            voltage = sol["Voltage [V]"].entries
            eta = sol["X-averaged negative electrode SEI film overpotential [V]"].entries
            elapsed = float(ts[-1]-ts[0])
            span = float(q[-1]-q[0])
            if abs(span - .4*nominal) > .005*nominal:
                raise ValueError("Voltage cutoff changed the intended fixed-charge probe")
            raw = np.stack([np.interp(fine_t,ts,x) for x in (voltage,current,q-q[0])],-1)
            traces.append(raw.astype(np.float32))
            truth.append(dict(aging_cycles=stage,probe_C_rate=rate,rpt_capacity_Ah=cap,
                Q_span_Ah=span,elapsed_s=elapsed,voltage_start_V=float(voltage[0]),
                voltage_end_V=float(voltage[-1]),
                effective_SEI_overpotential_over_I_Ohm=float(np.median(-eta/current))))
        print("PYBAMM_STAGE",stage,"RPT_Ah",cap,flush=True)
    for row in truth:
        row["effective_RPT_capacity_loss"] = 1-row["rpt_capacity_Ah"]/truth[0]["rpt_capacity_Ah"]
    PRIVATE.mkdir(parents=True, exist_ok=True)
    path = PRIVATE/"PYBAMM_PROBES.npz"
    np.savez_compressed(path,traces=np.stack(traces),ages=ages,rates=rates)
    write(RESEARCH/"INDEPENDENT_SIMULATION.json",dict(status="COMPLETE",pybamm=pybamm.__version__,
        model="Single Particle Model with Electrolyte (SPMe)",options=options,parameters="Mohtat2020",
        numpy=np.__version__, numpy_trapz_uses_trapezoid_alias=trapezoid_compat,
        sei_kinetic_rate_m_per_s=1e-13,nominal_capacity_Ah=nominal,stress_probe_truth=truth,
        structure="each load branched from the same charged rested solver state at each age",
        dataset="independently simulated probe cases; training uses no simulator labels",
        probe_artifact_sha256=sha(path)))


if __name__ == "__main__":
    run()
