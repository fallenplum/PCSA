"""Independent exact source replay and source-only electrode-write diagnostics.

Only completed source fits are opened. Main target arrays are never read.
The historical exact benchmark scorer is reused without the new fitter's score
function. Gate replays are no-gradient CPU evaluation on certified val caches.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from ..shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import replay_benchmark_scoring as legacy
from ..voltage_state_mamba import train as pilot
from ..voltage_state_mamba.source_data import verify_source_seal
from ..voltage_state_mamba_followup import audit_source as parent
from ..voltage_state_mamba_flex_ablation.audit_source import (
    add_compute_and_voltage, batch_order_digest, parent_identity, summarize,
)
from .model import ARMS, ElectrodeMamba, STATE_NAMES
from .prepare import FEATURES, PRIVATE, REPORT, load_cached


LOCK = REPORT / "SOURCE_EXECUTION_LOCK.json"
SEAL = PRIVATE / "SOURCE_SELECTIONS_SEALED.json"
FITS = PRIVATE / "fits"
PUBLIC = ROOT / "results" / "electrode_sensitive_update_v1"
FOLDS, SEEDS = ("ISU_ILCC", "MATR"), (2024, 3407)
PARAMETERS = dict(ElectrodeOrdinary=58856, ElectrodeSensitive=58973, ElectrodeFree=58973)


def protocol():
    lock, digest = read(LOCK), sha(LOCK)
    prior, scorer, chain, reused, parent_units = parent_identity()
    expected = {(fold, seed, arm) for fold in FOLDS for seed in SEEDS for arm in ARMS}
    observed = {(unit["fold"], unit["seed"], unit["arm"]) for unit in lock["units"]}
    inherited = ("frontends", "data", "external_code_sha256", "source_token_caches", "max_steps", "cutoffs",
                 "effective_batch", "microbatch", "optimizer", "source_selection", "aux_weight",
                 "voltage_scale", "regularity_weight")
    legacy.require(observed == expected and len(lock["units"]) == 12
                   and lock["reused_source_units"] == reused and lock["parameters_trainable"] == PARAMETERS
                   and lock["voltage_weight_by_arm"] == {arm:.1 for arm in ARMS}
                   and lock["reused_FlexibleQuery_parameters_trainable"] == 58664
                   and lock["max_steps"] == 300
                   and all(lock[key] == prior[key] for key in inherited)
                   and all(lock[key] == value for key,value in chain.items()),
                   "The registered electrode-update source comparison changed")
    for relative, digest_value in lock["code"].items():
        legacy.require(sha(ROOT / relative) == digest_value, "A locked source implementation changed")
    for filename, digest_value in lock["evidence_sha256"].items():
        legacy.require(sha(REPORT / filename) == digest_value, "A locked source acceptance document changed")
    caches = read(REPORT / "SOURCE_OBSERVATION_CACHES.json")
    legacy.require(caches["status"] == "COMPLETE" and caches["source_roles"] == lock["source_observation_caches"],
                   "Source observation-cache registry changed")
    for key, receipt in lock["source_observation_caches"].items():
        fold, role, mode = key.split("/")
        folder = FEATURES / fold / role / mode
        legacy.require(read(folder / "receipt.json") == receipt
                       and sha(folder / "features.npz") == receipt["archive_sha256"],
                       "A fitted source observation cache changed")
    return lock, digest, prior, scorer, chain, parent_units


def audit_fit(unit, reference, lock, digest, scorer, validation, original):
    name, arm, fold, seed = (unit[key] for key in ("name", "arm", "fold", "seed"))
    directory = FITS / name
    fit = read(directory / "fit.json")
    history = read(directory / "history.json")
    previous = parent.FITS / reference["name"]
    old_fit, old_history = read(previous / "fit.json"), read(previous / "history.json")
    prediction = directory / "source_predictions.npz"
    selected_path, resume_path = directory / "selected.pt", directory / "resume.pt"
    legacy.require(fit["status"] == "COMPLETE" and fit["unit"] == unit and fit["lock_sha256"] == digest
                   and sha(prediction) == fit["source_predictions_sha256"]
                   and sha(selected_path) == fit["selected_checkpoint_sha256"], "A complete source fit identity changed")
    legacy.require(fit["steps"] == old_fit["steps"] == lock["max_steps"] == 300
                   and fit["parameters_trainable"] == PARAMETERS[arm]
                   and [row["update"] for row in history] == [100,200,300]
                   and [(row["update"],row["samples"]) for row in history]
                   == [(row["update"],row["samples"]) for row in old_history]
                   and fit["samples"] == old_fit["samples"] == history[-1]["samples"]
                   and fit["voltage_targets_seen"] == old_fit["voltage_targets_seen"] > 0
                   and fit["diagnostics"]["voltage"]["valid_points"] == old_fit["diagnostics"]["voltage"]["valid_points"],
                   "The matched update/sample/voltage budgets differ")
    best, earliest = float("inf"), None
    for row in history:
        if row["source_native_point_MAPE"] < best - 1e-12:
            best, earliest = row["source_native_point_MAPE"], row["update"]
    resume = torch.load(resume_path, map_location="cpu", weights_only=True)
    selected = torch.load(selected_path, map_location="cpu", weights_only=True)
    steps = {int(state["step"]) for state in resume["optimizer"]["state"].values()}
    legacy.require(resume["lock_sha256"] == digest and resume["update"] == 300 and steps == {300}
                   and resume["samples"] == fit["samples"] and resume["voltage_points"] == fit["voltage_targets_seen"]
                   and resume["best_update"] == fit["best_update"] == selected["update"] == earliest,
                   "The final optimizer or selected-source update identity differs")
    state = selected["model"]
    gate_keys = [key for key in state if key.startswith("electrode_gate.")]
    expected_gate = [] if arm == "ElectrodeOrdinary" else ["electrode_gate.weight", "electrode_gate.bias"]
    legacy.require(set(gate_keys) == set(expected_gate) and state["electrode_projection.weight"].shape == (64,3),
                   "The declared electrode-update architecture differs")
    if gate_keys:
        legacy.require(state["electrode_gate.weight"].shape == (9,12)
                       and state["electrode_gate.bias"].shape == (9,), "The full-matrix gate shape changed")
    forecasts = legacy.archives(prediction, ("ids", "queries", "anchor"))
    legacy.require(np.array_equal(forecasts["ids"], validation["ids"])
                   and forecasts["anchor"].shape == (len(validation["ids"]),)
                   and np.isfinite(forecasts["anchor"]).all(), "Source prediction order or anchor support changed")
    actual = legacy.score(scorer, forecasts["queries"], validation)[0]["full"]
    difference = abs(actual["point_MAPE"] - fit["source_native_point_MAPE"])
    legacy.require(actual["cells"] == original["cells"] and actual["points"] == original["points"]
                   and difference < 1e-12 and abs(actual["point_MAPE"]-best) < 1e-10,
                   "The historical native source scoring formula did not replay")
    result = dict(fold=fold, seed=seed, arm=arm, updates=fit["steps"], best_update=earliest,
        cells=actual["cells"], points=actual["points"], native_point_weighted_MAPE=actual["point_MAPE"],
        abs_delta_from_fit=difference, parent_flexible_query_point_MAPE=original["native_point_weighted_MAPE"],
        main_sample_presentations=fit["samples"], auxiliary_sample_presentations=fit["samples"],
        computed_masked_voltage_points=fit["voltage_targets_seen"], voltage_objective_weight=.1,
        voltage_points_with_nonzero_objective_weight=fit["voltage_targets_seen"],
        source_validation_masked_voltage_points=fit["diagnostics"]["voltage"]["valid_points"],
        parameters_trainable=fit["parameters_trainable"], full_matrix_gate_parameters=117 if gate_keys else 0,
        selected_checkpoint_sha256=sha(selected_path), checkpoint_sha256=sha(selected_path),
        resume_checkpoint_sha256=sha(resume_path), fit_receipt_sha256=sha(directory/"fit.json"),
        source_forecast_sha256=sha(prediction),
        batch_order_sha256=batch_order_digest(seed, lock["data"][fold]["train"]["cells"],
                                             lock["effective_batch"], lock["max_steps"]))
    result = add_compute_and_voltage(result, directory / "fit.json", lock)
    legacy.require(result["batch_order_sha256"] == original["batch_order_sha256"],
                   "The registered source batch sequence differs from the parent")
    return result


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def selected_values(values, mask):
    return values[mask] if mask.any() else None


@torch.no_grad()
def gate_diagnostics(lock, build):
    """Replay only the selected 3-state update on all fixed source-val cells."""
    rows, artifacts, replay_calls = [], [], 0
    for fold in FOLDS:
        caches = {}
        for mode in ("full", "evaluation_blocks"):
            registered = lock["source_observation_caches"][f"{fold}/val/{mode}"]
            values, receipt = load_cached(FEATURES / fold / "val" / mode, registered["identity"])
            legacy.require(receipt == registered, "Source-val electrode diagnostic cache differs")
            caches[mode] = values, receipt
        for seed in SEEDS:
            token = legacy.PRIVATE / "tokens" / f"{fold}__{seed}.npz"
            legacy.require(sha(token) == lock["source_token_caches"][f"{fold}/{seed}"]["sha256"],
                           "The original source-token support changed")
            with np.load(token, allow_pickle=False) as stream:
                valid = dict(full=torch.from_numpy(stream["val_mask"]),
                             evaluation_blocks=torch.from_numpy(stream["val_masked_mask"]))
            # The update uses no frontend activations. The registered builder is
            # needed only to instantiate the exact selected checkpoint schema.
            base = build("PM16", seed, require_canonical=False)[0].eval()
            for arm in ARMS:
                name = f"{fold}__{arm}__{seed}"
                selected = FITS / name / "selected.pt"
                model = ElectrodeMamba(base, arm, seed).eval()
                model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True)["model"], strict=True)
                legacy.require(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
                               == PARAMETERS[arm], "The instantiated selected model parameter count differs")
                for mode, (values, receipt) in caches.items():
                    states, kernels, writes = model.observe_electrodes(values, valid[mode],100,
                                                                    dtype=torch.float32,device=torch.device("cpu"))
                    replay_calls += 1
                    previous = torch.cat((torch.zeros_like(states[:, :1]), states[:, :-1]), dim=1)
                    increments = states-previous
                    innovations = values["electrode_state"]-previous
                    expected_write = (kernels @ innovations[..., None]).squeeze(-1)
                    actual_write = selected_values(increments.norm(dim=-1), writes)
                    eigenvalues = selected_values(torch.linalg.eigvalsh(kernels.double()), writes)
                    legacy.require(eigenvalues is not None and actual_write is not None,
                                   "The fixed source-validation cohort has no electrode update support")
                    error = float((increments-expected_write).abs().max())
                    no_write_error = float(increments[~writes].abs().max()) if (~writes).any() else 0.
                    legacy.require(error < 1e-5 and no_write_error == 0., "The selected update failed its source recurrence")
                    injection = model.electrode_projection(states).norm(dim=-1)
                    off_diagonal = kernels-torch.diag_embed(kernels.diagonal(dim1=-2, dim2=-1))
                    active_kernel = kernels[writes]
                    observed_eigenvalues = torch.linalg.eigvalsh(values["electrode_gain"][writes].double())
                    rows.append(dict(unit=name, fold=fold, seed=seed, arm=arm, source_view=mode,
                        cells=len(states), records=states.shape[1], writes=int(writes.sum()),
                        cells_with_writes=int(writes.any(1).sum()), first20_max_abs=float(states[:,:20].abs().max()),
                        no_write_state_change_max_abs=no_write_error, recurrence_max_abs=error,
                        gain_eigenvalue_min=float(eigenvalues.min()), gain_eigenvalue_max=float(eigenvalues.max()),
                        gain_eigenvalue_mean=float(eigenvalues.mean()),
                        observation_gain_eigenvalue_min=float(observed_eigenvalues.min()),
                        observation_gain_eigenvalue_max=float(observed_eigenvalues.max()),
                        observation_gain_eigenvalue_mean=float(observed_eigenvalues.mean()),
                        gain_Frobenius_mean=float(active_kernel.norm(dim=(-2,-1)).mean()),
                        gain_off_diagonal_Frobenius_mean=float(off_diagonal[writes].norm(dim=(-2,-1)).mean()),
                        innovation_L2_mean=float(innovations[writes].norm(dim=-1).mean()),
                        actual_write_L2_mean=float(actual_write.mean()), actual_write_L2_max=float(actual_write.max()),
                        observed_state_L2_mean=float(values["electrode_state"][writes].norm(dim=-1).mean()),
                        model_state_L2_mean=float(states[writes].norm(dim=-1).mean()),
                        local_injection_L2_mean=float(injection[valid[mode]].mean()),
                        projection_weight_norm=float(model.electrode_projection.weight.norm()),
                        selected_checkpoint_sha256=sha(selected), observation_cache_sha256=receipt["archive_sha256"]))
                    for coordinate, label in enumerate(STATE_NAMES):
                        rows[-1].update({
                            label+"_observed_mean":float(values["electrode_state"][...,coordinate][writes].mean()),
                            label+"_model_state_mean":float(states[...,coordinate][writes].mean()),
                            label+"_actual_write_mean_abs":float(increments[...,coordinate][writes].abs().mean()),
                            label+"_gain_diagonal_mean":float(kernels[...,coordinate,coordinate][writes].mean()),
                        })
                    path = PRIVATE / "source_gate_diagnostics" / f"{name}__{mode}.npz"
                    pilot.atomic_archive(path, electrode_history=states.numpy(), update_gain=kernels.numpy(),
                                         write_mask=writes.numpy(), record_valid=valid[mode].numpy())
                    artifacts.append(dict(unit=name, source_view=mode, cells=len(states),sha256=sha(path)))
    return rows, artifacts, replay_calls


def run(*, snapshot=False, gates=True):
    began = time.time()
    torch.set_num_threads(2)
    lock,digest,prior,scorer,chain,parent_units = protocol()
    if not snapshot:
        legacy.require(verify_source_seal(SEAL,LOCK,FITS)==digest,"All 12 source selections must be sealed")
    supports,validation,reused,rows = {},{},{},[]
    for unit in lock["units"]:
        name,fold,seed = (unit[key] for key in ("name","fold","seed"))
        if snapshot and not (FITS/name/"fit.json").is_file():
            continue
        if fold not in supports:
            supports[fold],validation[fold]=parent.source_packs(lock,fold)
        key=fold,seed
        if key not in reused:
            reference=parent_units[key]
            row=parent.audit_unit(prior,chain["parent_followup_lock_sha256"],scorer,reference,supports[fold],validation[fold])
            reused[key]=add_compute_and_voltage(row,parent.FITS/reference["name"]/"fit.json",prior)
        rows.append(audit_fit(unit,parent_units[key],lock,digest,scorer,validation[fold],reused[key]))
    print(f"Exact source replay passed for {len(rows)}/12 new units and {len(reused)}/4 reused units",flush=True)
    if snapshot:
        return dict(status="PARTIAL_SOURCE_REPLAY",audited_unit_count=len(rows),expected_unit_count=12)
    legacy.require(len(rows)==12 and len(reused)==4,"The source audit is incomplete")
    diagnostics,artifacts,calls = [],[],0
    if gates:
        build,external=pilot.dependencies()
        legacy.require(external==lock["external_code_sha256"],"The original builder identity differs")
        diagnostics,artifacts,calls=gate_diagnostics(lock,build)
        table(PUBLIC/"SOURCE_GATE_DIAGNOSTICS.csv",diagnostics)
    result=dict(status="ALL_SOURCE_REPLAY_VERIFIED",audited_unit_count=len(rows),audited_reused_units=len(reused),
        lock_sha256=digest,source_seal_sha256=sha(SEAL),**chain,audit_code_sha256=sha(__file__),
        scoring_code_sha256=sha(scorer.__file__),source_support=supports,rows=rows,reused_rows=list(reused.values()),
        source_summary_by_arm_fold=summarize(rows,list(reused.values())),
        verified_new_updates=sum(row["updates"] for row in rows),verified_reused_updates=sum(row["updates"] for row in reused.values()),
        max_abs_source_MAPE_difference=max(row["abs_delta_from_fit"] for row in rows),
        state_names=list(STATE_NAMES),matched_identification_arms=dict(
            arms=["ElectrodeSensitive","ElectrodeFree"],parameters=58973,gate_parameters=117,
            common_information="observed relative log Cp/Cn/L and every element of G",
            difference="Free uses K; Sensitive uses G_root K G_root.T; all coordinate names retained"),
        source_gate_diagnostic_rows=len(diagnostics),source_gate_private_arrays=artifacts,observation_update_replays=calls,
        source_gate_public_sha256=sha(PUBLIC/"SOURCE_GATE_DIAGNOSTICS.csv") if gates else None,
        any_target_arrays_read=False,full_prediction_model_forwards=0,optimizer_updates=0,
        budget_scope="Selected/last AdamW states and all scheduled source validations; no independent per-step crash ledger is available",
        recorded_training_time_scope="Per-fit train/validation timer excludes observation extraction and final diagnostics",
        interpretation="source prediction identity, parameter-sharing controls and model-update diagnostics, not physical-state truth",
        wall_seconds=time.time()-began)
    write(REPORT/"INDEPENDENT_SOURCE_REPLAY.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",action="store_true")
    parser.add_argument("--no-gates",action="store_true")
    arguments=parser.parse_args()
    result=run(snapshot=arguments.snapshot,gates=not arguments.no_gates)
    print(result["status"],flush=True)
