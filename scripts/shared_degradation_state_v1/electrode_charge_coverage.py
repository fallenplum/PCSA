"""Decompose simulated aging differences over fixed absolute-Ah windows."""
import numpy as np

from .data import PRIVATE, read, sha, write
from .electrode_identifiability import REPLAY_RECEIPT
from .electrode_observation_fit import OUTPUT, REPORT, load_probes, summarize, table
from .observation_fit import Fold


RPT_BOUNDS_AH = (0., 1.06, 2., 3., 3.5)
GRID_POINTS = 256


def run():
    ages, rates, traces, time, _, _ = load_probes()
    private = PRIVATE / "electrode_observability_v1"
    asset = private / "ELECTRODE_REFERENCE.npz"
    receipt = private / REPLAY_RECEIPT
    if sha(asset) != read(receipt)["artifact_sha256"]:
        raise ValueError("Electrode archive hash differs")
    lock = REPORT / "CHARGE_COVERAGE_LOCK.json"
    protocol = dict(electrode_sha256=sha(asset), source_sha256=sha(__file__),
                    grid_points=GRID_POINTS, rpt_bounds_Ah=list(RPT_BOUNDS_AH),
                    probe_bounds="intersection of historical common masks",
                    comparison="same load and absolute Ah, aged minus young",
                    target_battery_inputs_used=False, neural_updates=0)
    if lock.exists() and read(lock) != protocol:
        raise ValueError("Charge coverage lock differs")
    if not lock.exists():
        write(lock, protocol)
    fold = Fold(traces, time, rates, 0)
    bounds = (float(np.max(np.min(np.where(fold.mask, fold.q, np.inf), axis=-1))),
              float(np.min(np.max(np.where(fold.mask, fold.q, -np.inf), axis=-1))))
    rows = []
    with np.load(asset, allow_pickle=False) as pack:
        for kind, windows, loads in (
            ("probe", (bounds,), rates),
            ("rpt", tuple(zip(RPT_BOUNDS_AH[:-1], RPT_BOUNDS_AH[1:])), [.1]),
        ):
            q = pack[kind+"_Q_Ah"].reshape(len(ages), len(loads), -1)
            u_n = pack[kind+"_U_n_bulk_V"].reshape(q.shape)
            u_p = pack[kind+"_U_p_bulk_V"].reshape(q.shape)
            terminal = pack[kind+"_V_V"].reshape(q.shape)
            for start, stop in windows:
                if not np.isfinite(q).all() or start < q[...,0].max() or stop > q[...,-1].min():
                    raise ValueError("Window outside matched absolute charge support")
                grid = np.linspace(start, stop, GRID_POINTS)
                for j, current in enumerate(loads):
                    for k, age in enumerate(ages[1:], 1):
                        def shift(values):
                            return np.interp(grid, q[k,j], values[k,j])-np.interp(grid, q[0,j], values[0,j])

                        p, negative_n = shift(u_p), -shift(u_n)
                        for field, delta in (("positive_OCP", p), ("negative_OCP_signed", negative_n),
                                             ("bulk_OCV", p+negative_n), ("terminal_voltage", shift(terminal))):
                            rows.append(dict(probe_type=kind, C_rate=float(current), age_cycles=int(age),
                                             Q_low_Ah=start, Q_high_Ah=stop, quantity=field, **summarize(delta)))
    table(OUTPUT/"VOLTAGE_BY_ABSOLUTE_CHARGE.csv", rows)
    write(REPORT/"CHARGE_COVERAGE_RECEIPT.json",
          dict(status="COMPLETE", lock_sha256=sha(lock), rows=len(rows),
               table_sha256=sha(OUTPUT/"VOLTAGE_BY_ABSOLUTE_CHARGE.csv")))
    print("CHARGE_COVERAGE_COMPLETE", len(rows), bounds, flush=True)


if __name__ == "__main__":
    run()
