"""Register and execute the matched FlexibleQuery electrode update pilot."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
from pathlib import Path

import numpy as np
import torch

from ..shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import train as pilot
from ..voltage_state_mamba.source_data import verify_source_seal
from ..voltage_state_mamba_followup import run as followup
from ..voltage_state_mamba_flex_ablation.run import authenticate_parent, sample_replay
from .electrode import KEYS, extract, prior_bank
from .model import ARMS, ElectrodeMamba
from .prepare import BINDING, FEATURES, PRIVATE, REPORT, SOURCE_VIEWS, build_cached, identity, load_cached, source_features


LOCK, SEAL, FITS = REPORT/"SOURCE_EXECUTION_LOCK.json", PRIVATE/"SOURCE_SELECTIONS_SEALED.json", PRIVATE/"fits"
COUNT = dict(ElectrodeOrdinary=58856, ElectrodeSensitive=58973, ElectrodeFree=58973)
ORIGINAL_GEOMETRY_VIEW = pilot.geometry_view
ORIGINAL_CACHE_GEOMETRY = pilot.cache_geometry


def geometry_view(source,index,device,voltage):
    view = ORIGINAL_GEOMETRY_VIEW(source,index,device,voltage)
    view.update((key,source[key][index].to(device)) for key in KEYS)
    return view


@contextmanager
def fitter(cache_geometry=None):
    settings = dict(PRIVATE=PRIVATE,FITS=FITS,LOCK=LOCK,SEAL=SEAL,
                    VoltageStateMamba=ElectrodeMamba,VOLTAGE_WEIGHT=.1,geometry_view=geometry_view)
    if cache_geometry is not None:
        settings["cache_geometry"] = cache_geometry
    previous = {key:getattr(pilot,key) for key in settings}
    vars(pilot).update(settings)
    try:
        yield
    finally:
        vars(pilot).update(previous)


def add_cached(pack, held, destination, registered, fold, role, mode, bind, prior):
    expected = identity(pack["ids"],fold,role,mode,held,bind,prior)
    values, receipt = load_cached(FEATURES/fold/role/mode,expected)
    if receipt != registered[f"{fold}/{role}/{mode}"]:
        raise ValueError("Source electrode feature identity differs")
    destination.update(values)


def acceptance(parent, device, build, prior):
    fold,seed = pilot.FOLDS[0],pilot.SEEDS[0]
    roles = {name:pilot.load_role(fold,name,include_physical=(name=="train")) for name in ("train","val")}
    base,base_id = pilot.authenticated_base(fold,seed,roles,build)
    if base_id!=parent["frontends"][f"{fold}/{seed}"]:
        raise ValueError("Parent front end differs")
    pack = roles["train"]
    n = pilot.MICRO
    small = {key:(value[:n] if isinstance(value,np.ndarray) and value.ndim and len(value)==len(pack["ids"])
                  else value) for key,value in pack.items()}
    geo,held = ORIGINAL_CACHE_GEOMETRY(small,device,"train_blocks")
    local = pilot.cache_local(small,base,device,held)
    bank,_ = prior
    values, stats = extract(small,held,device,bank)
    if not values["electrode_valid"][:,20:].any():
        raise ValueError("The actual source acceptance batch has no legal post-reference state")
    # Every coordinate beyond K40 and every voltage hidden by the existing
    # auxiliary task can be altered without changing the K40 electrode input.
    changed = small["physical"][:1].copy()
    changed[:,:,:, :,0][held[:1].numpy()] = np.nan
    changed[:,40:] = np.nan
    altered = dict(ids=small["ids"][:1], physical=changed, point_mask=small["point_mask"][:1])
    replay,_ = extract(altered,held[:1],device,bank)
    single = {key:small[key][:1] for key in ("ids","physical","point_mask")}
    reference,_ = extract(single,held[:1],device,bank)
    for key in KEYS:
        torch.testing.assert_close(replay[key][:,:40],reference[key][:,:40],rtol=0,atol=0)
    geo.update(values)
    base_model = followup.FollowupMamba(base,"FlexibleQuery",seed).to(device).eval()
    mini = {key:t.to(device) for key,t in local.items()}
    comparison = base_model(**mini,geometry=geometry_view(geo,slice(None),device,False),cutoff=100)
    result = {}
    for arm in ARMS:
        model = ElectrodeMamba(base,arm,seed).to(device).eval()
        evaluation = model(**mini,geometry=geometry_view(geo,slice(None),device,False),cutoff=100)
        for key in ("queries","anchor","state"):
            torch.testing.assert_close(evaluation[key],comparison[key],rtol=0,atol=0)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if count!=COUNT[arm]:
            raise ValueError(f"Trainable parameter count differs for {arm}")
        # A zero adapter yields exact parent output at initialization. A
        # nonzero diagnostic adapter exercises the dynamic gate's backward path.
        with fitter():
            objective,support = pilot.objective(model.train(),local,geo,np.arange(n),small,60,device)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        result[arm] = dict(trainable=count, initial_prediction_exact=True,
                           gradient_norm=float(grad), losses=objective, denominators=support)
    write(REPORT/"LIVE_SOURCE_ACCEPTANCE.json",dict(status="PASS",frontend=base_id,source_cells=n,
          hidden_V_and_k40_causal_exact=True,source_observation_support=stats,arms=result,
          target_array_reads=0,optimizer_updates=0))
    print("LIVE_SOURCE_CHECK_PASS",flush=True)


def execution_lock(parent, auth, prior_sha):
    sources = read(REPORT/"SOURCE_OBSERVATION_CACHES.json")
    accept = read(REPORT/"LIVE_SOURCE_ACCEPTANCE.json")
    if sources["status"]!="COMPLETE" or accept["status"]!="PASS":
        raise ValueError("The actual source data and model must pass acceptance")
    files = ("__init__.py","electrode.py","prepare.py","model.py","run.py","score.py")
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__).with_name(n) for n in files)}
    docs = {n:sha(REPORT/n) for n in ("PROTOCOL_ZH.md","LIVE_SOURCE_ACCEPTANCE.json","SOURCE_OBSERVATION_CACHES.json")}
    fixed = dict(title="electrode_sensitive_update_v1", units=followup.units(ARMS), code=code,
                 evidence_sha256=docs, mohtat_artifact_sha256=prior_sha, binding_sha256=sha(BINDING),
                 source_observation_caches=sources["source_roles"], parameters_trainable=COUNT,
                 voltage_weight_by_arm={arm:.1 for arm in ARMS}, reused_FlexibleQuery_parameters_trainable=58664,
                 new_target_after_all_source_selections=True, previous_target_exposure=True,
                 **auth, **{k:parent[k] for k in ("max_steps","frontends","data","external_code_sha256","runtime",
                 "cutoffs","effective_batch","microbatch","optimizer","source_selection","aux_weight",
                 "voltage_scale","regularity_weight","source_token_caches")})
    if LOCK.exists() and read(LOCK)!=fixed:
        raise ValueError("Execution lock changed")
    if not LOCK.exists():
        write(LOCK,fixed)
    return fixed


def source(lock,device,build):
    for fold in pilot.FOLDS:
        jobs = [job for job in lock["units"] if job["fold"]==fold]
        if all((FITS/job["name"]/"fit.json").is_file() for job in jobs):
            continue
        roles,gt,ht,gv,gm,hm = pilot.fold_state(fold,device)
        if {name:pack["identity"] for name,pack in roles.items()}!=lock["data"][fold]:
            raise ValueError("Frozen source roles differ")
        for (role,mode),(geo,held) in zip(SOURCE_VIEWS,((gt,ht),(gv,None),(gm,hm))):
            add_cached(roles[role],held,geo,lock["source_observation_caches"],fold,role,mode,
                       lock["binding_sha256"],lock["mohtat_artifact_sha256"])
        for seed in pilot.SEEDS:
            base,base_id = pilot.authenticated_base(fold,seed,roles,build)
            key = f"{fold}/{seed}"
            if base_id!=lock["frontends"][key]:
                raise ValueError("Historical front end differs")
            lt,lv,lm = followup.local_views(fold,seed,roles,lock["source_token_caches"][key])
            sample_replay(roles["train"],base,device,ht,lt)
            sample_replay(roles["val"],base,device,hm,lm)
            for unit in (u for u in jobs if u["seed"]==seed):
                with fitter():
                    pilot.fit(unit,base,roles["train"],roles["val"],lt,lv,lm,gt,gv,gm,lock,device)
            del base,lt,lv,lm
        del roles,gt,ht,gv,gm,hm
        gc.collect()
    selected,audited = {},[]
    for unit in lock["units"]:
        arm,fold,seed,name = (unit[k] for k in ("arm","fold","seed","name"))
        directory = FITS/name
        fit = read(directory/"fit.json")
        ref = read(followup.FITS/f"{fold}__FlexibleQuery__{seed}"/"fit.json")
        if (any(fit[k]!=ref[k] for k in ("steps","samples","voltage_targets_seen"))
                or fit["parameters_trainable"]!=COUNT[arm]
                or sha(directory/"source_predictions.npz")!=fit["source_predictions_sha256"]):
            raise ValueError("Training exposure, source prediction or parameter count differs")
        selected[name] = dict(checkpoint_sha256=sha(directory/"selected.pt"),fit_receipt_sha256=sha(directory/"fit.json"))
        audited.append(dict(unit=unit, steps=fit["steps"], samples=fit["samples"], best_update=fit["best_update"],
                       parameters_trainable=fit["parameters_trainable"], train_seconds=fit["train_seconds"],
                       source_native_point_MAPE=fit["source_native_point_MAPE"],
                       source_masked_voltage=fit["diagnostics"]["voltage"],
                       voltage_points=fit["voltage_targets_seen"]))
    sealed = dict(status="ALL_SOURCE_SELECTED",lock_sha256=sha(LOCK),selected=selected)
    verify_source_seal(sealed,LOCK,FITS)
    if SEAL.exists() and read(SEAL)!=sealed:
        raise ValueError("Source selection seal differs")
    if not SEAL.exists():
        write(SEAL,sealed)
    write(REPORT/"SOURCE_EXECUTION_AUDIT.json",dict(status="COMPLETE",source_seal_sha256=sha(SEAL),
                                                  target_array_reads=0,formal_source_units=audited))
    print("ALL_SOURCE_SELECTED",len(selected),flush=True)


def predict_targets(lock, device, build, bank):
    verify_source_seal(SEAL,LOCK,FITS)
    target_features = {}
    def target_cache(pack, device, mode):
        fold = pack["identity"]["fold"]
        if pack["identity"]["role"]!="test" or mode!="full":
            raise ValueError("Expected the sealed target prediction view")
        values, receipt = build_cached(FEATURES/fold/"test"/mode,
            identity(pack["ids"],fold,"test",mode,None,lock["binding_sha256"],lock["mohtat_artifact_sha256"]),
            pack,None,device,bank)
        baseline, held = ORIGINAL_CACHE_GEOMETRY(pack,device,mode)
        baseline.update(values)
        target_features[fold] = receipt
        return baseline, held
    with fitter(cache_geometry=target_cache):
        pilot.targets(lock,device,build)
    write(REPORT/"TARGET_OBSERVATION_CACHES.json",dict(status="COMPLETE", source_seal_sha256=sha(SEAL),
                                                     folds=target_features, optimizer_updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","check","source","predict","all"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    if args.phase=="prepare":
        source_features(device)
        return
    build,external=pilot.dependencies()
    parent,auth=authenticate_parent(external)
    prior=prior_bank(device)
    if args.phase=="check":
        acceptance(parent,device,build,prior)
        return
    lock=execution_lock(parent,auth,prior[1])
    if args.phase in ("source","all"):
        source(lock,device,build)
    if args.phase in ("predict","all"):
        predict_targets(lock,device,build,prior[0])


if __name__=="__main__":
    main()
