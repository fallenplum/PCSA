"""Measure within-snapshot load sensitivity and compare to aging on unseen observations."""
import numpy as np

from .data import PRIVATE, PUBLIC, sha, write, read
from .electrode_observation_fit import (
    DMAX, FILM_MAX, OUTPUT, PROFILE_STEP, REPORT, WINDOW, UntiedFold, load_probes,
    optimizer, records, rmse, summarize, table,
)

REPLAY_RECEIPT = "ELECTRODE_REFERENCE_REPLAY.json"


def independent_extraction(ages, rates, traces, time, damage):
    history = records(PUBLIC / "VOLTAGE_OBSERVATION_FITS.csv")
    rows, profiles = [], []
    for held, rate in enumerate(rates):
        baseline = next(r for r in history if r["model"] == "A1" and float(r["held_C_rate"]) == rate)
        fold = UntiedFold(traces, time, rates, held, baseline, damage, test_window=True)
        b = fold.base
        for j, age in enumerate(ages):
            q, v, i = b.q[j, held], b.v[j, held], b.i[j, held]
            p = b.p[j, held]
            held_mask = fold.held_mask[j]
            train_mask = b.mask[j, held] & ~held_mask
            limit = b.offset_bound
            lower = (0., -limit, 0.)
            upper = (DMAX, limit, FILM_MAX)

            def residual(d, offset, film):
                mapped = q/(1-d)+offset
                return np.interp(mapped, b.knots, b.u) - i*(b.r0+film) - p - v

            fit = optimizer(lambda x: residual(*x)[train_mask],
                            [(d, 0., f) for d in (.005,.13,.27,.4) for f in (.01,.04)],
                            lower, upper)
            r = residual(*fit.x)
            # Dimensionless ratio of the damage direction left after projecting
            # away linearized offset and voltage drop. This is local geometry.
            direction = fit.jac[:, 0]
            nuisance = fit.jac[:, 1:]
            contribution = nuisance@np.linalg.lstsq(nuisance, direction, rcond=None)[0]
            abs_norm = np.linalg.norm(direction)
            fraction = np.linalg.norm(direction-contribution)/abs_norm if abs_norm else 0.
            grid = sorted(set(np.round(np.arange(0, DMAX+PROFILE_STEP/2, PROFILE_STEP), 9).tolist()
                              + [float(damage[j])]))
            profile = []
            for d in grid:
                other = optimizer(lambda x: residual(d, *x)[train_mask], [(0., .01)], lower[1:], upper[1:])
                x = dict(C_rate=float(rate), age_cycles=int(age), fixed_d=d,
                         source_RMSE_mV=1000*rmse(other.fun),
                         held_charge_RMSE_mV=1000*rmse(residual(d, *other.x)[held_mask]))
                profile.append(x)
            profiles.extend(profile)
            best = min(r["source_RMSE_mV"] for r in profile)
            near = [r["fixed_d"] for r in profile if r["source_RMSE_mV"] <= best + 1.]
            truth = next(r for r in profile if r["fixed_d"] == damage[j])
            rows.append(dict(C_rate=float(rate), age_cycles=int(age), d_rpt=float(damage[j]),
                             d_est=float(fit.x[0]), offset_Ah=float(fit.x[1]), film_Ohm=float(fit.x[2]),
                             jacobian_damage_retained_fraction=float(fraction),
                             source_points=int(train_mask.sum()), source_RMSE_mV=1000*rmse(r[train_mask]),
                             profile_1mV_lower_d=min(near), profile_1mV_upper_d=max(near),
                             rpt_gap_to_profile_min_mV=float(truth["source_RMSE_mV"]-best),
                             **{f"held_charge_{key}": val for key, val in summarize(r[held_mask]).items()}))
    return rows, profiles


def compare_electrodes(ages, rates, traces, time, damage, replay_path):
    receipt = read(replay_path.with_name(REPLAY_RECEIPT))
    if receipt["status"] != "COMPLETE" or receipt["artifact_sha256"] != sha(replay_path):
        raise ValueError("Simulator replay must be complete")
    with np.load(replay_path, allow_pickle=False) as pack:
        def probe(name):
            return pack["probe_"+name].reshape(traces.shape[:-1])

        np.testing.assert_array_equal(pack["ages"], ages)
        np.testing.assert_array_equal(pack["rates"], rates)
        np.testing.assert_allclose(pack["d_rpt"], damage, rtol=0., atol=5e-8)
        np.testing.assert_allclose(probe("Q_Ah"), traces[...,2], rtol=0, atol=5e-7)
        np.testing.assert_allclose(probe("V_V"), traces[...,0], rtol=0, atol=2e-6)
        np.testing.assert_allclose(probe("time_s"), time, rtol=0, atol=1e-3)
        bulk = probe("OCV_bulk_V")
        surface = probe("OCV_surface_V")
        terminal = probe("V_V")
        q = probe("Q_Ah")
        so = np.searchsorted(rates, .55)
        young_q = q[0, so]
        old_history = records(PUBLIC / "VOLTAGE_OBSERVATION_FITS.csv")
        rms, snapshots = [], []

        for held, rate in enumerate(rates):
            baseline = next(r for r in old_history if r["model"] == "A1" and float(r["held_C_rate"]) == rate)
            f = UntiedFold(traces, time, rates, held, baseline, damage, False)
            b = f.base
            # Compare interpolant to exact bulk on the same charge coordinate.
            # Young bulk uses the same reference load as the calibrated loaded curve.
            q_ref = q[0, b.ref]
            for j, age in enumerate(ages):
                legal = f.held_mask[j]
                actual_q = q[j, held, legal]
                q_warp = actual_q/(1-damage[j])
                bulk_held = bulk[j, held, legal]
                u_no_warp = np.interp(actual_q, q_ref, bulk[0,b.ref])
                u_warp = np.interp(q_warp, q_ref, bulk[0,b.ref])
                u_loaded_knots = np.interp(actual_q, b.knots, b.u)
                young_bulk_same_q = np.interp(actual_q, young_q, bulk[0,so])
                delta = dict(young_loaded_reference_vs_young_bulk=u_loaded_knots-u_no_warp,
                             bulk_change_at_matched_Q=bulk_held-young_bulk_same_q,
                             no_warp_young_bulk_vs_aged_bulk=u_no_warp-bulk_held,
                             rpt_warp_young_bulk_vs_aged_bulk=u_warp-bulk_held,
                             surface_vs_bulk=surface[j,held,legal]-bulk_held,
                             terminal_vs_surface=terminal[j,held,legal]-surface[j,held,legal])
                for kind, values in delta.items():
                    rms.append(dict(C_rate=float(rate), age_cycles=int(age), contrast=kind, **summarize(values)))
                for other in range(held+1, len(rates)):
                    for name, values in (("terminal", terminal), ("bulk", bulk), ("surface", surface)):
                        difference = values[j, held, legal]-np.interp(actual_q, q[j,other], values[j,other])
                        rms.append(dict(C_rate=float(rate), comparator_C_rate=float(rates[other]),
                                        age_cycles=int(age), contrast=f"same_age_load_{name}", **summarize(difference)))
        for j, age in enumerate(ages):
            ix = j*len(rates)+so
            snapshots.append(dict(age_cycles=int(age), capacity_Ah=float(pack["capacity_Ah"][j]), d_rpt=float(damage[j]),
                **{field: float(pack["probe_"+field][ix,0]) for field in (
                    "theta_n_bulk","theta_p_bulk","Q_n_Ah","Q_p_Ah","n_Li_total_mol")}))
    return rms, snapshots


def run():
    ages, rates, traces, time, damage, ids = load_probes()
    replay = PRIVATE / "electrode_observability_v1" / "ELECTRODE_REFERENCE.npz"
    lock = REPORT / "IDENTIFIABILITY_LOCK.json"
    identity = dict(
        **ids, runner_sha256=sha(__file__), observation_lock_sha256=sha(REPORT / "OBSERVATION_LOCK.json"),
        electrode_npz_sha256=sha(replay), electrode_replay_sha256=sha(replay.with_name(REPLAY_RECEIPT)),
        held_charge_fraction=list(WINDOW), profile_step=PROFILE_STEP,
        reference="Source-young other-load fit",
        per_probe_estimator="Estimate stretch, offset and excess drop from this probe outside fixed held Q band",
        rpts_used_for_evaluation_only=True, neural_updates=0,
    )
    if lock.exists() and read(lock) != identity:
        raise ValueError("Identifiability protocol identity differs")
    if not lock.exists():
        write(lock, identity)
    rms, snapshots = compare_electrodes(ages, rates, traces, time, damage, replay)
    rows, profiles = independent_extraction(ages, rates, traces, time, damage)
    assert len(rows) == 9 and len(snapshots) == 3
    tables = dict(BULK_VOLTAGE_DIAGNOSTIC=rms, ELECTRODE_STAGES=snapshots,
                  INDEPENDENT_PROBE_STATE=rows, INDEPENDENT_PROBE_PROFILE=profiles)
    for name, data in tables.items():
        table(OUTPUT/f"{name}.csv", data)
    summary = dict(
        status="COMPLETE", lock_sha256=sha(lock),
        per_probe_fits=len(rows), profile_fits=len(profiles),
        all_rates_order_health=all(np.all(np.diff([r["d_est"] for r in rows if r["C_rate"]==rate])>0) for rate in rates),
        mean_abs_d_bias=float(np.mean([abs(r["d_est"]-r["d_rpt"]) for r in rows])),
        within_age_d_ranges={str(age): float(np.ptp([r["d_est"] for r in rows if r["age_cycles"]==age])) for age in ages},
        observed_healthy_to_oldest_d_deltas={
            str(rate): float(next(r["d_est"] for r in rows if r["C_rate"]==rate and r["age_cycles"]==ages[-1])
                             - next(r["d_est"] for r in rows if r["C_rate"]==rate and r["age_cycles"]==ages[0]))
            for rate in rates},
        median_jacobian_damage_retained_fraction=float(np.median([r["jacobian_damage_retained_fraction"] for r in rows])),
        neural_updates=0, tables={f"{name}.csv":sha(OUTPUT/f"{name}.csv") for name in tables})
    write(REPORT/"IDENTIFIABILITY_RECEIPT.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    run()
