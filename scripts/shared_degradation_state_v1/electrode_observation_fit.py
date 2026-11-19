"""Isolate charge stretch and film binding on the authenticated frozen probes."""
import csv
from dataclasses import dataclass
from itertools import product

import numpy as np

from .data import PRIVATE, PUBLIC, RESEARCH, ROOT, read, sha, write
from .observation_fit import ARMS, DMAX, Fold, describe_profile, optimizer, rmse, summarize, table


TAG = "electrode_observability_v1"
OUTPUT = ROOT / "results" / TAG
REPORT = ROOT / "research" / TAG
SHAPE_FRACTION = .02
WINDOW = (.20, .35)
PROFILE_STEP = .005
FILM_MAX = .18 * DMAX


@dataclass(frozen=True)
class Arm:
    stretch: str
    film: str
    shape: bool = False


ADDED = {
    "U1": Arm("rpt", "independent"),
    "U2": Arm("free", "tied_to_rpt"),
    "U3": Arm("free", "independent"),
    "U4": Arm("none", "independent"),
    "U5": Arm("rpt", "independent", True),
}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_probes():
    asset = PRIVATE / "PYBAMM_FROZEN_PROBES.npz"
    simulation = RESEARCH / "FROZEN_PROBE_SIMULATION.json"
    historical = RESEARCH / "OBSERVATION_FIT_RECEIPT.json"
    if sha(asset) != read(simulation)["probe_artifact_sha256"]:
        raise ValueError("Historical frozen probe hash differs")
    for name, digest in read(historical)["tables"].items():
        if sha(PUBLIC / name) != digest:
            raise ValueError(f"Historical table hash differs: {name}")
    with np.load(asset, allow_pickle=False) as pack:
        ages, rates = pack["ages"], pack["rates"]
        shape = (len(ages), len(rates), -1)
        traces = pack["traces"].astype(np.float64).reshape(*shape, 3)
        time = pack["times_s"].reshape(shape)
        damage = pack["d_rpt"]
        np.testing.assert_allclose(damage, 1-pack["capacity_Ah"]/pack["capacity_Ah"][0], atol=1e-14, rtol=0)
    if (tuple(ages) != (0, 4, 12) or tuple(rates) != (.35, .55, .8)
            or not np.isfinite(traces).all() or (np.diff(traces[..., 2], axis=-1) <= 0).any()):
        raise ValueError("Expected exactly three ordered frozen snapshots and fixed positive loads")
    return ages, rates, traces, time, damage, {
        "probe_sha256": sha(asset), "simulation_receipt_sha256": sha(simulation),
        "historical_fit_receipt_sha256": sha(historical),
    }


class UntiedFold:
    def __init__(self, traces, time, rates, held, baseline, damage, test_window):
        self.base = Fold(traces, time, rates, held)
        self.damage = damage
        self.test_window = test_window
        base = self.base
        base.r0, base.rp, base.tau = (float(baseline[key]) for key in ("r0_Ohm", "rp_Ohm", "tau_s"))
        base.p = base.curves(base.rp, base.tau)
        base.u = base.common_reference(base.r0, base.p)
        fraction = base.q/base.ref_span
        interval = (fraction >= WINDOW[0]) & (fraction < WINDOW[1])
        self.source_mask = base.mask[1:, base.source].copy()
        self.held_mask = base.mask[:, held].copy()
        if test_window:
            self.source_mask &= ~interval[1:, base.source]
            self.held_mask &= interval[:, held]
        if min(self.source_mask.sum(-1).min(), self.held_mask.sum(-1).min()) < 20:
            raise ValueError("Insufficient prespecified common charge support")
        # One fixed low-order basis with zero endpoint deformation. The derivative
        # bound follows from |d(4s(1-s))/ds| <= 4 on the probe range.
        self.basis = 4*fraction*(1-fraction)
        self.shape_bound = SHAPE_FRACTION*base.ref_span
        lower_slope = 1-4*SHAPE_FRACTION
        if lower_slope <= 0 or np.any(fraction < -1e-12) or np.any(fraction > 1+1e-6):
            raise ValueError("Probe is outside the basis domain")
        transformed = base.q / (1-damage[:, None, None])
        perturb = self.shape_bound*np.abs(self.basis)
        perturb[0] = 0
        offs = np.array([0., base.offset_bound, base.offset_bound])[:, None, None]
        if (np.any((transformed-perturb-offs)[base.mask] < base.knots[0]-1e-12)
                or np.any((transformed+perturb+offs)[base.mask] > base.knots[-1]+1e-12)):
            raise ValueError("Shape bounds exceed the frozen common support")

    def predict(self, stretch, film, offsets, shape):
        b = self.base
        charge = b.q/(1-stretch[:, None, None]) + offsets[:, None, None] + shape[:, None, None]*self.basis
        if np.any(charge[b.mask] < b.knots[0]-1e-12) or np.any(charge[b.mask] > b.knots[-1]+1e-12):
            raise ValueError("Reference extrapolation on a scored point")
        return np.interp(charge, b.knots, b.u) - b.i*(b.r0 + film[:, None, None]) - b.p

    def residual(self, coordinates):
        return self.predict(*coordinates)-self.base.v

    def historical(self, fit, ages):
        b = self.base
        damage = np.array([float(fit[f"d_age_{age}"]) for age in ages])
        offsets = np.array([float(fit[f"offset_Ah_age_{age}"]) for age in ages])
        stretch = np.zeros(3) if fit["model"] == "A4" else damage
        film = float(fit["gamma_Ohm"])*damage
        return self.residual((stretch, film, offsets, np.zeros(3)))

    def fit(self, name, profile=None):
        b = self.base
        if name in ARMS:
            arm = {"A1": Arm("rpt", "tied_to_rpt"), "A2": Arm("free", "tied_to_stretch"),
                   "A3": Arm("none", "none"), "A4": Arm("none", "tied_to_rpt")}[name]
        else:
            arm = ADDED[name]
        lower = [-b.offset_bound]*2
        upper = [b.offset_bound]*2
        tied = arm.film.startswith("tied")
        film_count = 1 if tied else 2 if arm.film == "independent" else 0
        film_limit = .18 if tied else FILM_MAX
        lower.extend([0.]*film_count)
        upper.extend([film_limit]*film_count)
        shape_count = 2 if arm.shape else 0
        lower.extend([-self.shape_bound]*shape_count)
        upper.extend([self.shape_bound]*shape_count)
        known = np.zeros(3) if arm.stretch == "none" else self.damage.copy()
        free = list(range(1, len(known))) if arm.stretch == "free" else []
        if profile is not None:
            j, fixed = profile
            if j not in free:
                raise ValueError("Profile requires a registered free stretch")
            free.remove(j)
            known[j] = fixed
        lower.extend([0.]*len(free))
        upper.extend([DMAX]*len(free))
        starts = [
            [0., 0.] + [g]*film_count + [0.]*shape_count + [d]*len(free)
            for g, d in product((.055*film_limit, .444*film_limit, .889*film_limit) if film_count else (0.,),
                                (.005, .13, .27, .4) if free else (0.,))
        ]

        def coordinates(x):
            offsets = np.r_[0., x[:2]]
            film_parameters = x[2:2+film_count]
            shape_values = np.r_[0., x[2+film_count:2+film_count+shape_count]] if shape_count else np.zeros(3)
            stretch = known.copy()
            stretch[free] = x[2+film_count+shape_count:]
            film = np.zeros(3)
            if tied:
                reference = stretch if arm.film == "tied_to_stretch" else self.damage
                film = film_parameters[0]*reference
            elif film_count:
                film = np.r_[0., film_parameters]
            return stretch, film, offsets, shape_values

        def source_residual(x):
            return self.residual(coordinates(x))[1:, b.source][self.source_mask]

        solution = optimizer(source_residual, starts, lower, upper)
        actual = coordinates(solution.x)
        spans = np.asarray(upper)-np.asarray(lower)
        position = (solution.x-lower)/spans
        singular = np.linalg.svd(solution.jac*spans, compute_uv=False)
        return self.residual(actual), actual, dict(
            parameters=len(solution.x), starts=len(starts), bound_parameters=int(np.sum((position<.001)|(position>.999))),
            relative_min_J_singular=float(singular[-1]/singular[0]) if singular[0] else 0.,
            source_RMSE_mV=1000*rmse(solution.fun),
        )


def run():
    ages, rates, traces, time, damage, identities = load_probes()
    histories = records(PUBLIC / "VOLTAGE_OBSERVATION_FITS.csv")
    old_metrics = records(PUBLIC / "VOLTAGE_OBSERVATION_LOADS.csv")
    lock = REPORT / "OBSERVATION_LOCK.json"
    spec = dict(
        **identities, runner_sha256=sha(__file__), historical_arms=ARMS,
        new_arms={name: vars(arm) for name, arm in ADDED.items()}, held_rates=rates.tolist(),
        holdout_charge_fraction=WINDOW,
        charge_holdout="aged source loads exclude the fixed Q band; evaluate that band on the held load",
        known_young_reference="Historical young-source calibration and independent young reference remain fixed",
        support="Original common mask, unchanged across each fold and test",
        independent_film_Ohm_bounds=[0., FILM_MAX],
        shape="4*s*(1-s), s=Q/young reference span, coefficient bounded symmetrically",
        shape_coefficient_fraction=SHAPE_FRACTION,
        minimum_warp_derivative=1-4*SHAPE_FRACTION,
        profile_arm="U3", profile_step=PROFILE_STEP,
        profile_nuisance="Refit other age, independent film and offsets; held voltage excluded",
        exploratory_previously_seen_frozen_probes=True, neural_updates=0,
    )
    # JSON normalizes tuples as lists. Use the same representation on replays.
    spec["holdout_charge_fraction"] = list(WINDOW)
    if lock.exists() and read(lock) != spec:
        raise ValueError("Observation lock differs")
    if not lock.exists():
        write(lock, spec)
    rows, parameters, profiles, bands, replay_errors = [], [], [], [], []
    for held, rate in enumerate(rates):
        history = {row["model"]: row for row in histories if float(row["held_C_rate"]) == rate}
        if set(history) != set(ARMS):
            raise ValueError("Incomplete historical arms")
        for test_window in (False, True):
            fold = UntiedFold(traces, time, rates, held, history["A1"], damage, test_window)
            base = fold.base
            common = dict(protocol="load_plus_charge" if test_window else "load",
                          held_C_rate=float(rate), reference_C_rate=float(rates[base.ref]))
            for name in (*ARMS, *ADDED):
                reused = not test_window and name in ARMS
                if reused:
                    residual = fold.historical(history[name], ages)
                else:
                    residual, coordinates, stats = fold.fit(name)
                    for j, age in enumerate(ages):
                        parameters.append(dict(**common, arm=name, age_cycles=int(age), **stats,
                            stretch_d=coordinates[0][j], film_Ohm=coordinates[1][j],
                            offset_Ah=coordinates[2][j], shape_Ah=coordinates[3][j]))
                for j, age in enumerate(ages):
                    masked = residual[j, held][fold.held_mask[j]]
                    metrics = summarize(masked)
                    if reused:
                        old = next(row for row in old_metrics if (
                            row["role"] == "held" and float(row["held_C_rate"]) == rate
                            and int(row["age_cycles"]) == age and row["model"] == name))
                        if metrics["points"] != int(old["points"]):
                            raise ValueError("Historical support differs")
                        replay_errors.extend(abs(metrics[key]-float(old[key])) for key in ("MAE_mV", "RMSE_mV", "bias_mV"))
                    rows.append(dict(**common, arm=name, age_cycles=int(age), historical_replay=reused,
                                     aged_source_points=int(fold.source_mask.sum()), **metrics))
            if not test_window:
                for j in range(1, len(ages)):
                    values = sorted(set(np.round(np.arange(0, DMAX+PROFILE_STEP/2, PROFILE_STEP), 9).tolist()
                                        + [float(damage[j])]))
                    grid = []
                    for value in values:
                        residual, coords, details = fold.fit("U3", profile=(j, value))
                        value_row = dict(
                            **common, arm="U3", age_cycles=int(ages[j]), d_rpt=float(damage[j]), fixed_d=value,
                            is_exact_rpt=value==damage[j], film_Ohm=coords[1][j], offset_Ah=coords[2][j],
                            total_source_RMSE_mV=details["source_RMSE_mV"],
                            specific_age_source_RMSE_mV=1000*rmse(residual[j, base.source][fold.source_mask[j-1]]),
                            specific_age_held_RMSE_mV=1000*rmse(residual[j, held][fold.held_mask[j]]))
                        grid.append(value_row)
                    profiles.extend(grid)
                    bands.append(describe_profile(grid))
            print(common["protocol"], rate, fold.held_mask.sum(-1).tolist(), flush=True)
    if max(replay_errors) > 1e-8:
        raise ValueError("Historical frozen-array replay differs")
    tables = dict(HELD_OBSERVATION=rows, FIT_PARAMETERS=parameters,
                  FREE_STRETCH_PROFILE=profiles, FREE_STRETCH_PROFILE_SUMMARY=bands)
    for name, data in tables.items():
        table(OUTPUT / f"{name}.csv", data)
    for path in (OUTPUT / f"{name}.csv" for name in tables):
        matching = tables[path.stem]
        if len(records(path)) != len(matching):
            raise ValueError("CSV readback count mismatch")
    receipt = dict(status="COMPLETE", lock_sha256=sha(lock), comparison_rows=len(rows),
                   historical_replay_rows=36, historical_max_abs_metric_error_mV=max(replay_errors),
                   new_low_dimensional_fits=len(parameters)//len(ages), profile_fits=len(profiles),
                   neural_updates=0, tables={f"{name}.csv":sha(OUTPUT/f"{name}.csv") for name in tables})
    write(REPORT / "OBSERVATION_RECEIPT.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    run()
