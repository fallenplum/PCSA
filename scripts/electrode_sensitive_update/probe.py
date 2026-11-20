"""Finite non-neural electrode-balance and sensitivity-write simulation probe.

Only certified simulator arrays are read. No real future SOH labels, neural
training, alternate OCP search or retrospective window selection is permitted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[2]
TAG = "electrode_sensitive_update_v1"
REPORT, PUBLIC, PRIVATE = ROOT/"research"/TAG, ROOT/"results"/TAG, ROOT/".cache"/TAG
SOURCE = ROOT/".cache/shared_degradation_state_v1/electrode_observability_v1/ELECTRODE_REFERENCE.npz"
SOURCE_SHA = "e8e3c7b7a3bfa5089c0a595764c8b77dfe0cf75f87625d680cd91467f7a49be6"
SIGMA = .010
STATE_LOG_SCALE = .1
TAU = 21.275848605129585
SCENARIOS = ("LLI", "LAMn", "LAMp", "mixed")
REGIMES = ("narrow", "alternating")
METHODS = ("Direct", "FullF", "DiagF", "RotatedF", "GlobalShrink")
ALPHAS = (0., .05, .1, .25, .5, .75, 1.)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


class ElectrodeModel:
    def __init__(self, source):
        self.source = source
        theta = source["ocp_theta_grid"]
        self.low, self.high = float(theta[0]), float(theta[-1])
        self.up = PchipInterpolator(theta, source["ocp_p_V"], extrapolate=False)
        self.un = PchipInterpolator(theta, source["ocp_n_V"], extrapolate=False)
        self.base = np.asarray([source["snapshot_Q_p_Ah"][0], source["snapshot_Q_n_Ah"][0],
                               source["snapshot_Q_p_Ah"][0]*source["snapshot_theta_p_bulk"][0]
                               +source["snapshot_Q_n_Ah"][0]*source["snapshot_theta_n_bulk"][0]])
        self.a0 = float(source["snapshot_theta_n_bulk"][0])

    def parameters(self, z):
        return self.base*np.exp(STATE_LOG_SCALE*np.asarray(z))

    def theta(self, z, a, q):
        cp, cn, lithium = self.parameters(z)
        negative = a-q/cn
        positive = (lithium-cn*a+q)/cp
        return positive, negative

    def predict(self, params, q, current, seconds, loaded=True):
        positive, negative = self.theta(params[:3], params[3], q)
        legal = (positive >= self.low) & (positive <= self.high) & (negative >= self.low) & (negative <= self.high)
        # Clipping is only a numerical safeguard inside optimization. Every
        # final fit and filtered prediction separately reports domain validity.
        p, n = np.clip(positive, self.low, self.high), np.clip(negative, self.low, self.high)
        voltage = self.up(p)-self.un(n)+params[4]
        if loaded:
            voltage = voltage-current*(params[5]+params[6]*(-np.expm1(-seconds/TAU)))
        return voltage, legal

    def jacobian(self, params, q, current, seconds, loaded=True):
        cp, cn, lithium = self.parameters(params[:3])
        positive, negative = self.theta(params[:3], params[3], q)
        if not ((positive >= self.low).all() and (positive <= self.high).all()
                and (negative >= self.low).all() and (negative <= self.high).all()):
            raise ValueError("Sensitivity requested outside the certified OCP support")
        up, un = self.up.derivative()(positive), self.un.derivative()(negative)
        health = STATE_LOG_SCALE*np.column_stack((-up*positive,
                                                  -up*cn*params[3]/cp-un*q/cn,
                                                  up*lithium/cp))
        nuisance = np.column_stack((-up*cn/cp-un, np.ones(len(q))))
        if loaded:
            nuisance = np.column_stack((nuisance, -current, -current*(-np.expm1(-seconds/TAU))))
        return health, nuisance


def information(model, params, q, current, seconds, loaded=True):
    health, nuisance = model.jacobian(params, q, current, seconds, loaded)
    norms = np.linalg.norm(nuisance, axis=0)
    useful = norms > 1e-14
    standardized = nuisance[:, useful]/norms[useful]
    u, singular, _ = np.linalg.svd(standardized, full_matrices=False)
    rank = int((singular > (singular[0]*1e-10 if len(singular) else 0.)).sum())
    projected = health-u[:, :rank]@(u[:, :rank].T@health)
    fisher = projected.T@projected/(len(q)*SIGMA**2)
    fisher = .5*(fisher+fisher.T)
    eig, vec = np.linalg.eigh(fisher)
    eig = eig.clip(0.)
    fisher = (vec*eig)@vec.T
    gate = (vec*(eig/(1+eig)))@vec.T
    return fisher, gate, dict(nuisance_rank=rank, F_rank=int((eig > max(1e-12, eig[-1]*1e-8)).sum()),
                              F_eigen_min=float(eig[0]), F_eigen_mid=float(eig[1]), F_eigen_max=float(eig[2]),
                              G_eigen_min=float(eig[0]/(1+eig[0])), G_eigen_max=float(eig[-1]/(1+eig[-1])),
                              health_retained_fraction=float(np.linalg.norm(projected)/max(np.linalg.norm(health), 1e-30)),
                              **{f"F_{a}{b}": float(fisher[a,b]) for a in range(3) for b in range(3)})


def fit(model, q, current, seconds, observed, loaded, max_nfev):
    initial = np.asarray([0., 0., 0., model.a0, 0., .01, .006])
    lower = np.asarray([np.log(.55)/.1, np.log(.55)/.1, np.log(.55)/.1, .15, -.15, 0., 0.])
    upper = np.asarray([np.log(1.5)/.1, np.log(1.5)/.1, np.log(1.1)/.1, .98, .15, .1, .1])
    count = 7 if loaded else 5

    def residual(values):
        params = initial.copy()
        params[:count] = values
        pred, _ = model.predict(params, q, current, seconds, loaded)
        p, n = model.theta(params[:3], params[3], q)
        violations = [max(0., model.low-p.min()), max(0., p.max()-model.high),
                      max(0., model.low-n.min()), max(0., n.max()-model.high)]
        return np.r_[(pred-observed)/SIGMA, 1e3*np.asarray(violations)/SIGMA]

    result = least_squares(residual, initial[:count], bounds=(lower[:count], upper[:count]),
                           max_nfev=max_nfev, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    params = initial.copy()
    params[:count] = result.x
    before, before_legal = model.predict(params, q, current, seconds, loaded)
    p, n = model.theta(params[:3], params[3], q)
    violation = max(0.,model.low-p.min(),p.max()-model.high,model.low-n.min(),n.max()-model.high)
    projection = False
    if 0. < violation <= 1e-7:
        # A numerical repair of penalty-solver boundary tolerance, not an OCP
        # extrapolation or a new fitted candidate. Larger failures stay invalid.
        cp, cn, lithium = model.parameters(params[:3])
        params[3] = np.clip(params[3],np.nextafter(model.low+q.max()/cn,np.inf),
                             np.nextafter(model.high+q.min()/cn,-np.inf))
        lower_li = cp*model.low+cn*params[3]-q.min()
        upper_li = cp*model.high+cn*params[3]-q.max()
        lithium = np.clip(lithium,np.nextafter(lower_li,np.inf),np.nextafter(upper_li,-np.inf))
        params[2] = np.log(lithium/model.base[2])/STATE_LOG_SCALE
        projection = True
    prediction, legal = model.predict(params, q, current, seconds, loaded)
    return params, dict(fit_success=bool(result.success), fit_status=int(result.status), nfev=int(result.nfev),
                        all_theta_within_OCP_support=bool(legal.all()),
                        numerical_feasibility_projection=projection,
                        pre_projection_violation=float(violation),
                        projection_prediction_max_mV=float(1000*np.max(np.abs(prediction-before))),
                        source_RMSE_mV=float(1000*np.sqrt(np.mean((prediction-observed)**2))))


def dense_curve(source, index, q, key):
    offsets = source["probe_dense_offsets"]
    region = slice(offsets[index], offsets[index+1])
    coordinate = source["probe_dense_Q_Ah"][region]
    if q.min() < coordinate.min()-1e-12 or q.max() > coordinate.max()+1e-12:
        raise ValueError("Probe interpolation would extrapolate")
    return np.interp(q, coordinate, source["probe_dense_"+key][region])


def probe_fits(model, source, windows):
    fits, fisher_rows = [], []
    for window, endpoints in windows.items():
        q = np.linspace(*endpoints, 201)
        for age_index, age in enumerate(source["ages"]):
            truth = np.asarray([source["snapshot_Q_p_Ah"][age_index], source["snapshot_Q_n_Ah"][age_index],
                                source["snapshot_Q_p_Ah"][age_index]*source["snapshot_theta_p_bulk"][age_index]
                                +source["snapshot_Q_n_Ah"][age_index]*source["snapshot_theta_n_bulk"][age_index]])
            truth_z = np.log(truth/model.base)/STATE_LOG_SCALE
            for condition, held in [("bulk", 1), *(("terminal", i) for i in range(3))]:
                train_rates = [held] if condition == "bulk" else [i for i in range(3) if i != held]
                indices = [int(age_index)*3+i for i in train_rates]
                train_q = np.tile(q, len(indices))
                currents = np.concatenate([dense_curve(source, i, q, "I_A") for i in indices])
                seconds = np.concatenate([dense_curve(source, i, q, "time_s") for i in indices])
                observed = np.concatenate([dense_curve(source, i, q, "OCV_bulk_V" if condition == "bulk" else "V_V") for i in indices])
                params, status = fit(model, train_q, currents, seconds, observed, condition == "terminal", 600)
                held_i = int(age_index)*3+held
                held_y = dense_curve(source, held_i, q, "OCV_bulk_V" if condition == "bulk" else "V_V")
                pred, legal = model.predict(params, q, dense_curve(source, held_i, q, "I_A"),
                                             dense_curve(source, held_i, q, "time_s"), condition == "terminal")
                physical = model.parameters(params[:3])
                row = dict(window=window, condition=condition, age_cycles=int(age),
                           held_C_rate=float(source["rates"][held]), source_points=len(observed), held_points=len(q),
                           **status, held_theta_valid=bool(legal.all()),
                           held_RMSE_mV=float(1000*np.sqrt(np.mean((pred-held_y)**2))),
                           initial_negative_stoichiometry=float(params[3]), voltage_bias_mV=float(1000*params[4]),
                           R0_Ohm=float(params[5]) if condition == "terminal" else None,
                           Rp_Ohm=float(params[6]) if condition == "terminal" else None)
                for j, name in enumerate(("Cp", "Cn", "Li")):
                    row.update({name+"_true_Ah": float(truth[j]), name+"_fit_Ah": float(physical[j]),
                                name+"_relative_error_pct": float(100*(physical[j]/truth[j]-1))})
                fits.append(row)
                if status["all_theta_within_OCP_support"]:
                    _, _, info = information(model, params, train_q, currents, seconds, condition == "terminal")
                    fisher_rows.append(dict(window=window, condition=condition, age_cycles=int(age),
                                            held_C_rate=row["held_C_rate"], evaluation_point="fitted", **info))
                truth_params = params.copy()
                truth_params[:3] = truth_z
                truth_params[3] = source["snapshot_theta_n_bulk"][age_index]
                _, _, info = information(model, truth_params, train_q, currents, seconds, condition == "terminal")
                fisher_rows.append(dict(window=window, condition=condition, age_cycles=int(age),
                                        held_C_rate=row["held_C_rate"], evaluation_point="known_simulator_health", **info))
    return fits, fisher_rows


def scenario_truth(model, scenario, records):
    damage = np.linspace(0., .12, records)
    fractions = np.zeros((records, 3))
    # Cp, Cn, Li order; this synthetic control actively varies both LAM types.
    if scenario == "LLI": fractions[:, 2] = damage
    elif scenario == "LAMn": fractions[:, 1] = damage
    elif scenario == "LAMp": fractions[:, 0] = damage
    else: fractions[:] = damage[:, None]/2
    return np.log1p(-fractions)/STATE_LOG_SCALE


def synth_candidates(model, windows, split, seed):
    rng = np.random.default_rng(seed)
    runs, candidate_rows = [], []
    for scenario in SCENARIOS:
        truth = scenario_truth(model, scenario, 24)
        for regime in REGIMES:
            proposals, gates, fishers, fits = [], [], [], []
            for k, z in enumerate(truth):
                window = "wide" if regime == "alternating" and k % 3 == 2 else "narrow"
                q = np.tile(np.linspace(*windows[window], 61), 2)
                current = np.repeat(np.asarray([1.75, 4.]), 61)
                seconds = 3600*q/current
                cp, cn, lithium = model.parameters(z)
                positive_start = .035+.003*np.sin(k/3.)
                negative_start = (lithium-cp*positive_start)/cn
                params = np.r_[z, negative_start, .008*np.sin(k/4.), .01+.003*k/23., .006+.002*np.cos(k/5.)]
                noiseless, legal = model.predict(params, q, current, seconds, True)
                if not legal.all():
                    raise ValueError("Synthetic teacher leaves certified OCP support")
                observed = noiseless+rng.normal(0., SIGMA, len(q))
                proposal, status = fit(model, q, current, seconds, observed, True, 200)
                if not status["all_theta_within_OCP_support"]:
                    raise ValueError("Synthetic inverse observation leaves OCP support; do not force a state interpretation")
                fisher, gate, info = information(model, proposal, q, current, seconds, True)
                proposals.append(proposal[:3]); gates.append(gate); fishers.append(fisher); fits.append(status)
                candidate_rows.append(dict(split=split, scenario=scenario, regime=regime, record=k+1,
                                           window=window, **status, **info,
                                           **{f"true_z{j}": float(z[j]) for j in range(3)},
                                           **{f"observed_z{j}": float(proposal[j]) for j in range(3)}))
            runs.append(dict(split=split, scenario=scenario, regime=regime, truth=truth,
                             observations=np.asarray(proposals), gates=np.asarray(gates), fishers=np.asarray(fishers), fits=fits))
    return runs, candidate_rows


def rollout(run, method, alpha, rotation):
    state = np.zeros(3)
    history = []
    for observed, full, fisher in zip(run["observations"], run["gates"], run["fishers"]):
        if method == "Direct": gate = np.eye(3)
        elif method == "GlobalShrink": gate = alpha*np.eye(3)
        elif method == "FullF": gate = full
        elif method == "DiagF":
            diagonal = np.diag(fisher)
            gate = np.diag(diagonal/(1+diagonal))
        elif method == "RotatedF": gate = rotation@full@rotation.T
        else: raise ValueError(method)
        state = state+gate@(observed-state)
        history.append(state.copy())
    return np.asarray(history)


def synth_updates(model, windows):
    train, train_rows = synth_candidates(model, windows, "calibration", 2026112101)
    # Fixed Q rotates the full operator without changing eigenvalues, trace,
    # spectral/Frobenius norm or capacity. It is not a learned-gate baseline.
    rotation, _ = np.linalg.qr(np.random.default_rng(20261121).normal(size=(3,3)))
    choices = []
    for alpha in ALPHAS:
        error = [np.mean((rollout(run, "GlobalShrink", alpha, rotation)-run["truth"])**2) for run in train]
        choices.append(dict(alpha=alpha, calibration_normalized_state_MSE=float(np.mean(error))))
    alpha = min(choices, key=lambda row: (row["calibration_normalized_state_MSE"], row["alpha"]))["alpha"]
    # Test noise is generated only after the single alpha has been selected.
    test, test_rows = synth_candidates(model, windows, "evaluation", 2026112102)
    rows, histories = [], []
    spectrum_error = max(float(np.max(np.abs(np.linalg.eigvalsh(g)-np.linalg.eigvalsh(rotation@g@rotation.T))))
                         for run in [*train,*test] for g in run["gates"])
    for run in [*train,*test]:
        for method in METHODS:
            estimate = rollout(run, method, alpha, rotation)
            physical_error = np.exp(STATE_LOG_SCALE*(estimate-run["truth"]))-1
            rows.append(dict(split=run["split"], scenario=run["scenario"], regime=run["regime"], method=method,
                             records=len(estimate), successful_updates=len(estimate),
                             normalized_state_RMSE=float(np.sqrt(np.mean((estimate-run["truth"])**2))),
                             physical_parameter_relative_RMSE_pct=float(100*np.sqrt(np.mean(physical_error**2))),
                             **{name+"_relative_RMSE_pct": float(100*np.sqrt(np.mean(physical_error[:,j]**2)))
                                for j,name in enumerate(("Cp","Cn","Li"))},
                             candidate_nonconverged_fits=sum(not item["fit_success"] for item in run["fits"]),
                             global_alpha=alpha if method == "GlobalShrink" else None))
            for k, value in enumerate(estimate):
                histories.append(dict(split=run["split"], scenario=run["scenario"], regime=run["regime"],
                                      method=method, record=k+1,
                                      **{f"true_z{j}": float(run["truth"][k,j]) for j in range(3)},
                                      **{f"estimated_z{j}": float(value[j]) for j in range(3)}))
    return rows, histories, [*train_rows,*test_rows], choices, alpha, spectrum_error


def acceptance(model, source):
    q = np.linspace(.06711409240961075, 1.9, 101)
    current = np.full(len(q), 2.75)
    seconds = 3600*q/current
    params = np.asarray([0.,0.,0.,model.a0,0.,.01,.006])
    jac, _ = model.jacobian(params, q, current, seconds)
    finite = []
    for j in range(3):
        left, right = params.copy(), params.copy()
        left[j] -= 1e-4; right[j] += 1e-4
        finite.append((model.predict(right,q,current,seconds)[0]-model.predict(left,q,current,seconds)[0])/2e-4)
    derivative_error = float(np.max(np.abs(jac-np.asarray(finite).T)))
    _, gate, _ = information(model, params, q, current, seconds)
    gate_eig = np.linalg.eigvalsh(gate)
    # Charge conservation and the known definition of lithium in particles.
    cp, cn = source["snapshot_Q_p_Ah"], source["snapshot_Q_n_Ah"]
    lithium = cp*source["snapshot_theta_p_bulk"]+cn*source["snapshot_theta_n_bulk"]
    converted = source["snapshot_n_Li_particles_mol"]*96485.33212/3600
    inventory_error = float(np.max(np.abs(lithium-converted)))
    theta_error = 0.
    for i in range(9):
        age = int(source["probe_age_index"][i])
        cp_i, cn_i = cp[age], cn[age]
        q_i = source["probe_Q_Ah"][i]
        a = source["snapshot_theta_n_bulk"][age]
        n = a-q_i/cn_i
        p = (lithium[age]-cn_i*a+q_i)/cp_i
        theta_error = max(theta_error, float(np.max(np.abs(n-source["probe_theta_n_bulk"][i]))),
                          float(np.max(np.abs(p-source["probe_theta_p_bulk"][i]))))
    passed = derivative_error < 1e-5 and inventory_error < 1e-7 and theta_error < 1e-6
    if not passed: raise AssertionError((derivative_error,inventory_error,theta_error))
    return dict(status="PASS", analytic_vs_finite_J_max_V=derivative_error,
                particle_Li_conversion_max_Ah=inventory_error, known_balance_theta_max=theta_error,
                G_min_eigenvalue=float(gate_eig[0]), G_max_eigenvalue=float(gate_eig[-1]),
                old_probe_Cp_constant=True, old_probe_Cn_constant=True,
                real_future_target_label_reads=0, neural_optimizer_updates=0)


def run():
    began = time.time()
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Certified electrode simulator archive changed")
    with np.load(SOURCE, allow_pickle=False) as archive:
        source = {key: archive[key] for key in archive.files}
    model = ElectrodeModel(source)
    common_hi = min(float(source["probe_dense_Q_Ah"][a:b].max())
                    for a,b in zip(source["probe_dense_offsets"][:-1],source["probe_dense_offsets"][1:]))
    windows = dict(narrow=[.06711409240961075,1.0604026317596436],
                   wide=[.06711409240961075,min(2.,common_hi)])
    protocol = dict(code_sha256=sha(__file__), source_npz_sha256=SOURCE_SHA,
                    observation="certified Mohtat2020 SPMe frozen-health probes; fixed OCP table PCHIP; no extrapolation",
                    windows_Ah=windows, primary_grid_points=201, noise_sigma_floor_V=SIGMA,
                    physical_state_order=["Cp","Cn","Li_particles_equivalent_Ah"],
                    state_scale="log(state/young_state)/0.1", nuisance=["negative_start_theta","voltage_bias","R0","Rp"],
                    charge_polarity="probe discharge-positive: V=Up-Un-I*R0-I*Rp*(1-exp(-t/tau))",
                    fixed_response_tau_seconds=TAU, fit_single_start="young reference, never true aged state",
                    old_probe_bulk_fits=6, old_probe_two_source_held_load_fits=18,
                    probe_max_nfev=600, synthetic_max_nfev=200,
                    G="F@(F+I)^-1 with nuisance-projected J, mean per observed point, 10mV floor",
                    synthetic_records=24, synthetic_grid_points_per_current=61,
                    synthetic_scenarios=list(SCENARIOS), synthetic_regimes=list(REGIMES),
                    synthetic_source_currents_A=[1.75,4.], synthetic_noise_sigma_V=SIGMA,
                    calibration_seed=2026112101, evaluation_seed=2026112102, rotation_seed=20261121,
                    alpha_candidates=list(ALPHAS), methods=list(METHODS),
                    no_new_neural_training=True, real_future_target_label_reads=0,
                    limitations=["OCP and calibration are known simulator priors",
                                 "Old frozen probes vary Li but do not vary active-material capacities",
                                 "Synthetic candidates use the same observation model; not independent physical validation",
                                 "Same-spectrum rotation is a direction control, not a trained universal neural gate",
                                 "Synthetic state filtering does not establish downstream SOH forecasting gains"])
    protocol["engineering_revision"] = dict(
        previous_code_sha256="4a3403f3071bb3abc5b660cf78b3923643e5ddffcf915473bdaf928e6168b6d7",
        previous_protocol_sha256="6f366d961e5cef10ccabc2e47f35d4ba9fe30cf0863b422d50f17181225040a7",
        cause="strict OCP guard stopped at 8.99e-9 stoichiometry boundary violation",
        rule="only final violation<=1e-7 projected in parameter space onto same OCP support; larger violations fail",
        scientific_windows_noise_state_gate_and_controls_unchanged=True)
    lock = REPORT/"PROTOCOL.json"
    if lock.exists() and read(lock) != protocol:
        previous = REPORT/"ATTEMPT1_PROTOCOL.json"
        if (not previous.exists() or sha(previous) != protocol["engineering_revision"]["previous_protocol_sha256"]
                or read(lock) != read(previous) or not (REPORT/"ATTEMPT1_FAILURE.json").exists()):
            raise ValueError("Finite probe protocol already frozen with different identity")
    write(lock, protocol)
    checked = acceptance(model,source)
    write(REPORT/"ACCEPTANCE.json", checked)
    fits, fisher_rows = probe_fits(model,source,windows)
    table(PUBLIC/"SIMULATOR_FITS.csv",fits)
    table(PUBLIC/"PROJECTED_FISHER.csv",fisher_rows)
    print("FROZEN_PROBE_FITS_COMPLETE",len(fits),flush=True)
    updates, history, candidates, calibration, alpha, spectrum_error = synth_updates(model,windows)
    table(PUBLIC/"SYNTHETIC_UPDATE_METRICS.csv",updates)
    table(PUBLIC/"SYNTHETIC_CANDIDATES.csv",candidates)
    table(PUBLIC/"SYNTHETIC_ALPHA_CALIBRATION.csv",calibration)
    table(PRIVATE/"SYNTHETIC_STATE_HISTORY.csv",history)
    heldout = [row for row in updates if row["split"] == "evaluation"]
    aggregate = [dict(method=method, conditions=sum(row["method"] == method for row in heldout),
                      physical_parameter_relative_RMSE_pct=float(np.mean([row["physical_parameter_relative_RMSE_pct"]
                                                                         for row in heldout if row["method"] == method])))
                 for method in METHODS]
    table(PUBLIC/"SYNTHETIC_EVALUATION_MEAN.csv",aggregate)
    files = ["SIMULATOR_FITS.csv","PROJECTED_FISHER.csv","SYNTHETIC_UPDATE_METRICS.csv",
             "SYNTHETIC_CANDIDATES.csv","SYNTHETIC_ALPHA_CALIBRATION.csv","SYNTHETIC_EVALUATION_MEAN.csv"]
    result = dict(status="COMPLETE", protocol_sha256=sha(lock),code_sha256=sha(__file__),source_sha256=SOURCE_SHA,
                  acceptance=checked, simulator_fits=len(fits), synthetic_candidate_fits=len(candidates),
                  fit_nonconverged=sum(not row["fit_success"] for row in fits),
                  synthetic_nonconverged=sum(not row["fit_success"] for row in candidates),
                  selected_global_alpha=alpha, rotated_gate_spectrum_max_difference=spectrum_error,
                  synthetic_equal_update_conditions=aggregate, neural_optimizer_updates=0,
                  real_future_target_label_reads=0, original_artifacts_modified=False,
                  elapsed_seconds=time.time()-began, files={name:sha(PUBLIC/name) for name in files})
    write(REPORT/"EXECUTION_RECEIPT.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
