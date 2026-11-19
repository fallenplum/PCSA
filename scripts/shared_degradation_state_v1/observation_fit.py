"""Profile the existing voltage closure on branch-frozen SPMe load probes."""
from itertools import product

import numpy as np
from scipy.optimize import least_squares

from .data import PRIVATE, PUBLIC, RESEARCH, read, sha, write
from .evaluate import table
from .observations import DMAX, KNOTS, OFFSET


ARMS = {"A1": "RPT damage for both coordinate and film",
        "A2": "free damage for both coordinate and film",
        "A3": "zero damage for both coordinate and film",
        "A4": "RPT damage for film, unscaled charge coordinate"}
RTOL = 1e-9
PTOL = 1e-10
PROFILE_STEP = .005
PROFILE_NEAR_MV = (1., 2.)


def polarization(t, i, rp, tau):
    """Original ZOH one-mode recurrence with the same p(0)=0 in all probes."""
    # These fixed-current probes admit the equivalent analytic formula.
    return rp * i * (-np.expm1(-t / tau))


def optimizer(residual, starts, lower, upper):
    fits = [least_squares(residual, start, bounds=(lower, upper), x_scale="jac",
                          xtol=PTOL, ftol=PTOL, gtol=PTOL, max_nfev=500)
            for start in starts]
    best = min(fits, key=lambda fit: fit.cost)
    if not best.success or not np.isfinite(best.cost):
        raise RuntimeError(f"Bounded voltage optimization did not converge: {best.message}")
    return best


def rmse(x):
    return float(np.sqrt(np.mean(x**2)))


def summarize(residual):
    return dict(points=len(residual), MAE_mV=1000*float(np.mean(np.abs(residual))),
                RMSE_mV=1000*rmse(residual), bias_mV=1000*float(np.mean(residual)))


class Fold:
    def __init__(self, traces, t, rates, held):
        # traces axes: aging stage, current rate, point, V/I/Q.
        self.v, self.i, self.q = np.moveaxis(traces, -1, 0)
        self.t = t
        self.source = [j for j in range(len(rates)) if j != held]
        self.held = held
        # Prefer the existing 0.55C young reference when it is a source load.
        self.ref = min(self.source, key=lambda j: abs(rates[j] - .55))
        self.ref_q = self.q[0, self.ref]
        self.ref_span = self.ref_q[-1] - self.ref_q[0]
        self.knots = np.linspace(*self.ref_q[[0, -1]], KNOTS)
        self.offset_bound = OFFSET * self.ref_span
        self.mask = self.common_mask()
        if np.any(self.mask.sum(-1) < 20):
            raise ValueError("Too few points in shared reference support")

    def common_mask(self):
        # For Q>=0 all arms and all profiled damage values fit inside this envelope.
        lower = self.q - self.offset_bound
        upper = self.q/(1-DMAX) + self.offset_bound
        return (lower >= self.ref_q[0]) & (upper <= self.ref_q[-1])

    def curves(self, rp, tau):
        return polarization(self.t, self.i, rp, tau)

    def common_reference(self, r0, p):
        ref_u = self.v[0, self.ref] + self.i[0, self.ref] * r0 + p[0, self.ref]
        return np.minimum.accumulate(np.interp(self.knots, self.ref_q, ref_u))

    def calibration(self):
        def residual(params):
            r0, rp, tau = params
            p = self.curves(rp, tau)
            u = self.common_reference(r0, p)
            v = np.interp(self.q[0], self.knots, u) - self.i[0]*r0 - p[0]
            return (v-self.v[0])[self.source][self.mask[0, self.source]]

        starts = [(r0, rp, tau) for r0, rp, tau in product((.015, .06), (.01, .06), (20, 90))]
        fit = optimizer(residual, starts, (0., 0., 3.), (.12, .12, 183.))
        self.r0, self.rp, self.tau = fit.x
        self.p = self.curves(self.rp, self.tau)
        self.u = self.common_reference(self.r0, self.p)
        return dict(r0_Ohm=self.r0, rp_Ohm=self.rp, tau_s=self.tau, fits=len(starts),
                    source_calibration_RMSE_mV=1000*rmse(fit.fun))

    def predict(self, stretch_damage, film_damage, gamma, offset):
        x = self.q / (1-stretch_damage[:,None,None]) + offset[:,None,None]
        assert np.all(x[self.mask] >= self.knots[0] - 1e-12)
        assert np.all(x[self.mask] <= self.knots[-1] + 1e-12)
        return (np.interp(x, self.knots, self.u)
                - self.i*(self.r0+gamma*film_damage[:,None,None]) - self.p)

    def fit(self, d_rpt, arm, profile=None):
        if arm not in ARMS:
            raise ValueError(arm)
        offsets = len(d_rpt) - 1
        offset_bounds = [self.offset_bound]*offsets
        lower = [-bound for bound in offset_bounds]
        upper = offset_bounds.copy()
        uses_gamma = arm != "A3"
        if uses_gamma:
            lower.append(0.)
            upper.append(.18)
        free_damage = arm == "A2"
        if free_damage:
            lower.extend([0.]*offsets)
            upper.extend([DMAX]*offsets)
        seeded = [[start]*offsets for start in (.005,.13,.27,.4)] if free_damage else [[]]
        starts = [[0.]*offsets + ([g] if uses_gamma else []) + damage_start
                  for g in ((.01,.08,.16) if uses_gamma else (0.,))
                  for damage_start in seeded]
        known = d_rpt.copy()
        if profile is not None:
            age, value = profile
            known[age] = value

        def unpack(x):
            off = np.insert(x[:offsets], 0, 0.)
            gamma = x[offsets] if uses_gamma else 0.
            if free_damage:
                fitted = np.insert(x[-offsets:], 0, 0.)
            elif arm == "A3":
                fitted = np.zeros_like(known)
            else:
                fitted = known
            stretch = np.zeros_like(fitted) if arm == "A4" else fitted
            return stretch, fitted, gamma, off

        def residual(x):
            pred = self.predict(*unpack(x))
            return (pred-self.v)[1:, self.source][self.mask[1:,self.source]]

        fit = optimizer(residual, starts, lower, upper)
        stretch, d, gamma, off = unpack(fit.x)
        prediction = self.predict(stretch, d, gamma, off)
        return dict(d=d.tolist(), gamma=float(gamma), offset=off.tolist(),
                    fit_parameters=len(fit.x), residual=prediction-self.v)


def describe_profile(grid):
    objective = "total_source_RMSE_mV"
    optimum = min(grid, key=lambda row: row[objective])
    truth = next(row for row in grid if row["is_exact_rpt"])
    bands = {}
    for tolerance in PROFILE_NEAR_MV:
        cutoff = optimum[objective]+tolerance
        near = [row for row in grid if row[objective] <= cutoff]
        label = f"{int(tolerance)}mV"
        bands.update({f"near_{label}_min_d":near[0]["fixed_d"], f"near_{label}_max_d":near[-1]["fixed_d"],
                      f"near_{label}_points":len(near), f"rpt_inside_near_{label}":truth[objective]<=cutoff})
    return dict(held_C_rate=truth["held_C_rate"], age_cycles=truth["age_cycles"], d_rpt=truth["d_rpt"],
                minimum_source_d=optimum["fixed_d"],
                joint_source_min_RMSE_mV=optimum[objective],
                source_min_RMSE_mV=optimum["specific_age_source_RMSE_mV"],
                grid_points=len(grid), **bands,
                exact_rpt_joint_source_RMSE_mV=truth[objective],
                exact_rpt_source_RMSE_mV=truth["specific_age_source_RMSE_mV"],
                exact_rpt_held_RMSE_mV=truth["specific_age_held_RMSE_mV"],
                joint_rms_gap_exact_rpt_mV=truth[objective]-optimum[objective],
                held_RMSE_at_source_min_mV=optimum["specific_age_held_RMSE_mV"])


def plot_profiles(profiles, intervals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ages = sorted({row["age_cycles"] for row in profiles})
    rates = sorted({row["held_C_rate"] for row in profiles})
    fig, axes = plt.subplots(2, len(ages), figsize=(8.5, 6.2), sharex=True, layout="constrained")
    for j, age in enumerate(ages):
        fitted, held = axes[:, j]
        for color, rate in zip(("#185c83","#168267","#a95320"), rates):
            values = [row for row in profiles if row["age_cycles"] == age and row["held_C_rate"] == rate]
            result = next(r for r in intervals if r["age_cycles"] == age and r["held_C_rate"] == rate)
            x = 100*np.array([row["fixed_d"] for row in values])
            baseline = result["joint_source_min_RMSE_mV"]
            fitted.plot(x, [row["total_source_RMSE_mV"]-baseline for row in values],
                        color=color, linewidth=1.5, label=f"{rate:g} C")
            held.plot(x, [row["specific_age_held_RMSE_mV"] for row in values], color=color, linewidth=1.5)
        for ax in (fitted, held):
            ax.axvline(100*result["d_rpt"], color="#343434", linestyle="--", linewidth=1, label="RPT")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y", color="#d8d8d8", linewidth=.5)
            ax.set_xlim(0, 100*DMAX)
        fitted.axhspan(0, 1, color="#777777", alpha=.15)
        fitted.axhspan(1, 2, color="#777777", alpha=.07)
        fitted.set_title(f"{age} aging cycles")
        held.set_xlabel("Fixed capacity loss d (%)")
    axes[0,0].set_ylabel("Source RMSE above minimum (mV)")
    axes[1,0].set_ylabel("Held-load RMSE (mV)")
    axes[0,0].legend(title="Held load", fontsize=8, frameon=False)
    with matplotlib.rc_context({"svg.hashsalt":"pcsa_voltage_damage_profile"}):
        fig.savefig(path, metadata={"Date":None})
    plt.close(fig)
    svg = path.read_text(encoding="utf-8")
    path.write_bytes(("\n".join(line.rstrip() for line in svg.splitlines()) + "\n").encode("utf-8"))


def run():
    metadata_path = RESEARCH/"FROZEN_PROBE_SIMULATION.json"
    data_path = PRIVATE/"PYBAMM_FROZEN_PROBES.npz"
    metadata = read(metadata_path)
    asset = sha(data_path)
    if (metadata["status"] != "COMPLETE" or metadata["probe_artifact_sha256"] != asset
            or metadata["rpt_and_probe_kinetic_rate_m_per_s"] != 0
            or not metadata["common_aged_snapshot_per_rpt_and_all_loads"]):
        raise ValueError("Certified frozen probe identity required")
    with np.load(data_path, allow_pickle=False) as data:
        traces, times, ages, rates, d_rpt = (data[k].astype(np.float64)
            for k in ("traces","times_s","ages","rates","d_rpt"))
    traces = traces.reshape(len(ages),len(rates),-1,3)
    times = times.reshape(traces.shape[:-1])
    if not (np.all(np.isfinite(traces)) and np.all(np.isfinite(times)) and
            np.all(traces[...,1]>0) and np.allclose(traces[...,1],traces[...,1][:,:,:1],rtol=RTOL) and
            np.all(np.diff(times, axis=-1)>0) and np.allclose(times[...,0],0) and
            np.all(np.diff(traces[...,2],axis=-1)>0) and np.allclose(traces[...,0,2],0) and
            np.all((d_rpt>=0)&(d_rpt<=DMAX)) and d_rpt[0]==0):
        raise ValueError("Expected finite aligned constant discharges and supported relative capacity")
    protocol = dict(arms=ARMS, file_sha256=asset,
        reference="12 fixed charge knots with cumulative-min projection; 0.55C when in source else closest source to 0.55C",
        r0_rp_tau_calibration="young source loads only; locked across arms within fold",
        nuisance="gamma shared across aged snapshots, one offset per snapshot shared across all loads",
        p0_rule="same zero initial RC state after fixed 20 minute rest, without held-voltage observations",
        losses="least-squares on source points only; counts and signed residuals preserved",
        support="same age/load mask in all arms and profile for entire damage and offset ranges",
        profile="other aged stage fixed to its RPT damage, common nuisances refitted on source",
        profile_range=[0.,DMAX],profile_step=PROFILE_STEP,profile_near_RMSE_mV=list(PROFILE_NEAR_MV),
        bounds=dict(r0_Ohm=[0.,.12],rp_Ohm=[0.,.12],tau_s=[3.,183.],gamma_Ohm=[0.,.18],
                    offset_fraction=[-OFFSET,OFFSET],d=[0.,DMAX]),
        simulator_receipt_sha256=sha(metadata_path))
    lock = RESEARCH/"OBSERVATION_FIT_PROTOCOL.json"
    if lock.exists() and read(lock) != protocol:
        raise ValueError("Observation experiment protocol identity changed")
    if not lock.exists():
        write(lock, protocol)
    results, bins, profiles, intervals, fits = [], [], [], [], []
    for held, rate in enumerate(rates):
        fold = Fold(traces,times,rates,held)
        base = fold.calibration()
        common = dict(held_C_rate=float(rate), reference_C_rate=float(rates[fold.ref]))
        for arm in ARMS:
            fit = fold.fit(d_rpt,arm)
            fits.append(dict(**common, model=arm, gamma_Ohm=fit["gamma"],
                             parameters_fit_on_aged_source=fit["fit_parameters"],
                             **{f"d_age_{int(age)}":d for age,d in zip(ages,fit["d"])},
                             **{f"offset_Ah_age_{int(age)}":offset for age,offset in zip(ages,fit["offset"])},**base))
            for stage, age in enumerate(ages):
                for j, test_rate in enumerate(rates):
                    residual = fit["residual"][stage,j]
                    legal = fold.mask[stage,j]
                    row = dict(**common,model=arm,age_cycles=int(age),d_rpt=float(d_rpt[stage]),
                               d_fit=fit["d"][stage],probe_C_rate=float(test_rate),
                               role="held" if j==held else "source")
                    results.append(dict(**row, **summarize(residual[legal])))
                    for bin_start in np.arange(5)*.2:
                        fraction = fold.q[stage,j]/fold.ref_span
                        keep = legal & (fraction >= bin_start) & (fraction < bin_start+.2)
                        if keep.any():
                            bins.append(dict(**row, q_ref_fraction_lower=float(bin_start),
                                             q_ref_fraction_upper=float(bin_start+.2), **summarize(residual[keep])))
        for stage in range(1,len(ages)):
            scan = sorted(set(np.round(np.arange(0,DMAX+PROFILE_STEP/2,PROFILE_STEP),9).tolist()
                              + [float(d_rpt[stage])]))
            grid = []
            for value in scan:
                fit = fold.fit(d_rpt, "A1", profile=(stage,value))
                residual = fit["residual"]
                row = dict(**common, age_cycles=int(ages[stage]), d_rpt=float(d_rpt[stage]), fixed_d=value,
                           is_exact_rpt=bool(value==d_rpt[stage]), gamma_Ohm=fit["gamma"],
                           offset_Ah=fit["offset"][stage],
                           total_source_RMSE_mV=1000*rmse(residual[1:,fold.source][fold.mask[1:,fold.source]]),
                           specific_age_source_RMSE_mV=1000*rmse(residual[stage,fold.source][fold.mask[stage,fold.source]]),
                           specific_age_held_RMSE_mV=1000*rmse(residual[stage,held][fold.mask[stage,held]]))
                grid.append(row)
            profiles.extend(grid)
            intervals.append(describe_profile(grid))
        print("OBSERVATION_FIT_FOLD",float(rate), "held_points",int(fold.mask[:,held].sum()),flush=True)
    names = dict(VOLTAGE_OBSERVATION_FITS=fits,VOLTAGE_OBSERVATION_LOADS=results,
                 VOLTAGE_OBSERVATION_Q_BINS=bins,VOLTAGE_DAMAGE_PROFILE=profiles,
                 VOLTAGE_DAMAGE_PROFILE_SUMMARY=intervals)
    for stem, rows in names.items():
        table(PUBLIC/(stem+".csv"), rows)
    figure = PUBLIC/"VOLTAGE_DAMAGE_PROFILE.svg"
    plot_profiles(profiles, intervals, figure)
    acceptance = dict(status="COMPLETE",formal_neural_updates=0,folds=len(rates),
                      main_fit_count=len(fits),profile_fit_count=len(profiles),
                      held_load_entirely_excluded_from_optimization_and_reference=True,
                      raw_residual_sign="prediction minus simulator observation",
                      profile_figure_sha256=sha(figure),
                      tables={stem+".csv":sha(PUBLIC/(stem+".csv")) for stem in names})
    write(RESEARCH/"OBSERVATION_FIT_RECEIPT.json", acceptance)
    print("VOLTAGE_OBSERVATION_COMPLETE", len(fits),len(profiles),flush=True)


if __name__ == "__main__":
    run()
