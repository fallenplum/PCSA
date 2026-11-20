"""Replay the original Ordinary joint fit with the authenticated feasible cache."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..electrode_feasible_update import prepare as repaired
from ..electrode_feasible_update.model import state_sha256
from ..electrode_feasible_update import run as previous_repair
from ..electrode_sensitive_update import run as soft
from ..electrode_sensitive_update.model import ElectrodeMamba
from ..shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import train as pilot
from ..voltage_state_mamba.source_data import verify_source_seal
from ..voltage_state_mamba_flex_ablation.run import authenticate_parent, sample_replay
from ..voltage_state_mamba_followup import run as followup


TAG = "electrode_feasible_joint_v1"
PRIVATE, REPORT, PUBLIC = ROOT/".cache"/TAG, ROOT/"research"/TAG, ROOT/"results"/TAG
LOCK, SEAL, FITS = REPORT/"SOURCE_EXECUTION_LOCK.json", PRIVATE/"SOURCE_SELECTIONS_SEALED.json", PRIVATE/"fits"
ARM = "ElectrodeOrdinary"
REPAIR_SOURCE = repaired.REPORT/"SOURCE_OBSERVATION_CACHES.json"
REPAIR_TARGET = repaired.REPORT/"TARGET_OBSERVATION_CACHES.json"
SOFT_SCORE = ROOT/"results/electrode_sensitive_update_v1/SCORING_RECEIPT.json"
ORIGINAL_INIT = {
    ("ISU_ILCC",2024):"30adc2b722567b5f46e43fc8b3b644256d8979e1234659ef03553ef1ff51136b",
    ("ISU_ILCC",3407):"0657006345d22a9a60e4ac32db9703eb38a98bf1c090df8e59b453eb13e738de",
    ("MATR",2024):"ad0ddb4bb31369bf449b9f74bc30ce412ef94c3fe180028887af405b87869eaf",
    ("MATR",3407):"65306f9c5b9739c4e7032daedd257c214141c5355fd70bdb45ed5950c1a2be00",
}


@contextmanager
def fitter(cache_geometry=None):
    changes = dict(PRIVATE=PRIVATE, FITS=FITS, LOCK=LOCK, SEAL=SEAL, VoltageStateMamba=ElectrodeMamba,
                   VOLTAGE_WEIGHT=.1, geometry_view=soft.geometry_view)
    if cache_geometry is not None:
        changes["cache_geometry"] = cache_geometry
    original = {key:getattr(pilot,key) for key in changes}
    vars(pilot).update(changes)
    try:
        yield
    finally:
        vars(pilot).update(original)


def authenticate(external):
    parent,auth = authenticate_parent(external)
    old = read(soft.LOCK)
    soft_digest = verify_source_seal(soft.SEAL,soft.LOCK,soft.FITS)
    if any(sha(ROOT/relative)!=digest for relative,digest in old["code"].items()):
        raise ValueError("Historical Ordinary implementation differs")
    inherited = ("max_steps","frontends","data","external_code_sha256","runtime","cutoffs",
                 "effective_batch","microbatch","optimizer","source_selection","aux_weight",
                 "voltage_scale","regularity_weight","source_token_caches")
    if (any(old[key]!=parent[key] for key in inherited) or old["max_steps"]!=300
            or old["voltage_weight_by_arm"][ARM] != .1
            or old["parameters_trainable"][ARM]!=58856
            or any(old[key]!=value for key,value in auth.items())):
        raise ValueError("Historical Ordinary training identity differs")
    runtime = old["runtime"]
    if torch.__version__!=runtime["torch"] or torch.cuda.get_device_name()!=runtime["GPU"]:
        raise ValueError("Historical Ordinary uses the registered local FP32 runtime")
    score_id = read(SOFT_SCORE)
    if (score_id["status"]!="COMPLETE" or score_id["source_lock_sha256"]!=soft_digest
            or score_id["source_seal_sha256"]!=sha(soft.SEAL)):
        raise ValueError("Ordinary completed scoring identity differs")
    registered = read(soft.SEAL)["selected"]
    ordinary = {}
    for unit in followup.units((ARM,)):
        name = unit["name"]
        folder = soft.FITS/name
        fit = read(folder/"fit.json")
        digest = sha(folder/"source_predictions.npz")
        if digest!=fit["source_predictions_sha256"] or fit["unit"]!=unit:
            raise ValueError("Old Ordinary source forecast identity differs")
        ordinary[name] = dict(registered[name],source_predictions_sha256=digest)

    prior = read(previous_repair.LOCK)
    verify_source_seal(previous_repair.SEAL,previous_repair.LOCK,previous_repair.FITS)
    if (prior["data"]!=old["data"] or prior["frontends"]!=old["frontends"]
            or prior["old_electrode_observation_caches_sha256"]!=sha(soft.REPORT/"SOURCE_OBSERVATION_CACHES.json")
            or prior["evidence_sha256"][REPAIR_SOURCE.name]!=sha(REPAIR_SOURCE)):
        raise ValueError("Previous feasible cache was built under different identities")
    sources = read(REPAIR_SOURCE)
    if (sources["status"]!="COMPLETE" or not sources["all_six_original_soft_caches_exact"]):
        raise ValueError("Feasible source cache must replay all six old views")
    for key,receipt in sources["source_roles"].items():
        if (receipt["identity"]!=old["source_observation_caches"][key]["identity"]
                or receipt["original_soft_replay"]["status"]!="EXACT_ARRAY_REPLAY"):
            raise ValueError("A feasible source view differs from the original roster or mask")
    identity = dict(**auth,reused_soft_units=ordinary,soft_source_lock_sha256=soft_digest,
        soft_source_seal_sha256=sha(soft.SEAL),soft_score_sha256=sha(SOFT_SCORE),
        repaired_source_lock_sha256=sha(previous_repair.LOCK),
        repaired_source_observation_sha256=sha(REPAIR_SOURCE),repaired_target_observation_sha256=sha(REPAIR_TARGET))
    return old,inherited,identity,sources["source_roles"]


def source_fold(fold, lock, device, cached):
    roles,gt,ht,gv,gm,hm = pilot.fold_state(fold,device)
    if {r:p["identity"] for r,p in roles.items()}!=lock["data"][fold]:
        raise ValueError("Source data identity differs")
    for (role,mode),(geo,held) in zip(repaired.SOURCE_VIEWS,((gt,ht),(gv,None),(gm,hm))):
        values,_ = repaired.load_source_cache(fold,role,mode,roles[role],held,cached[f"{fold}/{role}/{mode}"])
        geo.update(values)
    return roles,(gt,gv,gm),(ht,hm)


def batch_digest(n, seed, steps):
    batch = pilot.batches(n,seed,0)
    state = hashlib.sha256()
    for _ in range(steps):
        indices = next(batch).astype("<i8",copy=False)
        state.update(len(indices).to_bytes(8,"little"))
        state.update(indices.tobytes())
    return state.hexdigest()


def verify_initial_state(fold, seed, base, geo, views, previous, current):
    torch.manual_seed(seed)
    network = ElectrodeMamba(base,ARM,seed)
    state = state_sha256(network)
    if state!=ORIGINAL_INIT[fold,seed]:
        raise ValueError("Joint initial state differs from the independent historical reconstruction")
    if sum(p.numel() for p in network.parameters() if p.requires_grad)!=58856:
        raise ValueError("The original Ordinary trainable parameter count changed")
    if torch.count_nonzero(network.electrode_projection.weight)!=0:
        raise ValueError("Original electrode projection must initialize to zero")
    device = torch.device("cuda")
    network = network.to(device).eval()
    n = pilot.MICRO
    idx = slice(0,n)
    common = pilot.data_view(views[0],idx,device)
    new = soft.geometry_view(geo,idx,device,True)
    old = dict(new,**{key:value[idx].to(device) for key,value in previous.items()})
    if not (new["electrode_valid"][:,20:] & common["valid"][:,20:]).any():
        raise ValueError("The actual source batch must exercise the new inputs")
    with torch.no_grad():
        for cutoff in pilot.CUTOFFS:
            a = network(**common,geometry=new,cutoff=cutoff,voltage=cutoff==100)
            b = network(**common,geometry=old,cutoff=cutoff,voltage=cutoff==100)
            keys = ("anchor","queries","state") + (("voltage",) if cutoff==100 else ())
            for key in keys:
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    g = new
    result = network(**common,geometry=g,cutoff=100,voltage=False)
    result["queries"].square().mean().backward()
    projection_grad = network.electrode_projection.weight.grad
    if projection_grad is None or not torch.isfinite(projection_grad).all() or not torch.count_nonzero(projection_grad):
        raise ValueError("Ordinary projection lacks a usable gradient on actual repaired source data")
    return dict(fold=fold,seed=seed,initial_state_sha256=state,
                all_cutoffs_forward_exact=True, repaired_frontend_geometry_unchanged=True,
                projection_gradient_norm=float(projection_grad.norm()),repair_cache_sha256=current,
                source_cells=n,optimizer_updates=0)


def initialize(lock, device, build, cached, preflight_only=False):
    jobs = lock["units"]
    checks = {}
    for fold in pilot.FOLDS:
        units = [job for job in jobs if job["fold"]==fold]
        if not preflight_only and all((FITS/job["name"]/"fit.json").exists() for job in units):
            continue
        roles,(gt,gv,gm),(ht,hm) = source_fold(fold,lock,device,cached)
        key = f"{fold}/train/train_blocks"
        old_identity = read(soft.LOCK)["source_observation_caches"][key]["identity"]
        old_geo,_ = soft.load_cached(soft.FEATURES/fold/"train"/"train_blocks",old_identity)
        for unit in units:
            seed = unit["seed"]
            base,base_id = pilot.authenticated_base(fold,seed,roles,build)
            if base_id!=lock["frontends"][f"{fold}/{seed}"]:
                raise ValueError("Source-selected PM16 initialization identity differs")
            views = followup.local_views(fold,seed,roles,lock["source_token_caches"][f"{fold}/{seed}"])
            sample_replay(roles["train"],base,device,ht,views[0])
            sample_replay(roles["val"],base,device,hm,views[2])
            if preflight_only:
                receipt = verify_initial_state(fold,seed,base,gt,views,old_geo,cached[key]["archive_sha256"])
                checks[unit["name"]] = receipt
            else:
                torch.manual_seed(seed)
                if state_sha256(ElectrodeMamba(base,ARM,seed))!=ORIGINAL_INIT[fold,seed]:
                    raise ValueError("Training initial state differs from the accepted reconstruction")
                with fitter():
                    pilot.fit(unit,base,roles["train"],roles["val"],*views,gt,gv,gm,lock,device)
            del base,views
        del roles,gt,gv,gm,ht,hm,old_geo
        gc.collect()
    if preflight_only:
        write(REPORT/"LIVE_SOURCE_ACCEPTANCE.json",dict(status="PASS",units=checks,
              source_arrays_only=True,optimizer_updates=0))
        print("LIVE_SOURCE_CHECK_PASS",len(checks),flush=True)


def form_lock(old, inherited, identity):
    members = (Path(__file__),Path(__file__).with_name("__init__.py"),Path(soft.__file__),
               Path(repaired.__file__),Path(pilot.__file__))
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in members}
    code.update(old["code"])
    evidence = {name:sha(REPORT/name) for name in ("LIVE_SOURCE_ACCEPTANCE.json","PROTOCOL_ZH.md")}
    if read(REPORT/"LIVE_SOURCE_ACCEPTANCE.json")["status"]!="PASS":
        raise ValueError("Actual source preflight required")
    spec = dict(tag=TAG,units=followup.units((ARM,)),code=code,evidence_sha256=evidence,
                parameters_trainable={ARM:58856},voltage_weight_by_arm={ARM:.1},
                same_joint_training=True,new_target_after_all_source_selections=True,
                previous_target_exposure=True,**identity,**{key:old[key] for key in inherited})
    if LOCK.exists() and read(LOCK)!=spec:
        raise ValueError("Ordinary feasible run identity differs")
    if not LOCK.exists():
        write(LOCK,spec)
    return spec


def seal_source(lock):
    selected,audits = {},[]
    for unit in lock["units"]:
        name,seed,fold = (unit[k] for k in ("name","seed","fold"))
        folder = FITS/name
        fit = read(folder/"fit.json")
        old = read(soft.FITS/name/"fit.json")
        history = read(folder/"history.json")
        old_history = read(soft.FITS/name/"history.json")
        if (fit["unit"]!=unit or fit["lock_sha256"]!=sha(LOCK)
                or any(fit[k]!=old[k] for k in ("steps","samples","parameters_trainable","voltage_targets_seen"))
                or [row["update"] for row in history]!=[100,200,300]
                or [(row["update"],row["samples"]) for row in history]
                    !=[(row["update"],row["samples"]) for row in old_history]
                or sha(folder/"source_predictions.npz")!=fit["source_predictions_sha256"]):
            raise ValueError("An Ordinary fit differs from its old matching source exposure")
        best = history[0]
        for item in history[1:]:
            if item["source_native_point_MAPE"] < best["source_native_point_MAPE"]-pilot.SOURCE_TIE:
                best = item
        reference = pilot.load_role(fold,"val",include_physical=False)
        with np.load(folder/"source_predictions.npz",allow_pickle=False) as archive:
            if not np.array_equal(archive["ids"],reference["ids"]):
                raise ValueError("Source selected prediction row order changed")
            replay = pilot.point_mape(archive["queries"],reference)
        error = abs(replay-fit["source_native_point_MAPE"])
        if error>1e-10 or best["update"]!=fit["best_update"]:
            raise ValueError("Source rule or selected native prediction mismatch")
        resume = torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
        if resume["update"]!=fit["steps"] or {int(x["step"]) for x in resume["optimizer"]["state"].values()}!={fit["steps"]}:
            raise ValueError("Saved optimizer update count differs")
        selected[name] = dict(checkpoint_sha256=sha(folder/"selected.pt"),
                              fit_receipt_sha256=sha(folder/"fit.json"))
        audits.append(dict(unit=unit, steps=fit["steps"], samples=fit["samples"],
            voltage_targets_seen=fit["voltage_targets_seen"],parameters_trainable=fit["parameters_trainable"],
            best_update=fit["best_update"], old_best_update=old["best_update"],
            source_native_point_MAPE=replay, old_source_native_point_MAPE=old["source_native_point_MAPE"],
            source_replay_error=error, train_seconds=fit["train_seconds"],
            batch_order_sha256=batch_digest(lock["data"][fold]["train"]["cells"],seed,fit["steps"])))
        del reference,resume
    seal = dict(status="ALL_SOURCE_SELECTED",lock_sha256=sha(LOCK),selected=selected)
    verify_source_seal(seal,LOCK,FITS)
    if SEAL.exists() and read(SEAL)!=seal:
        raise ValueError("Source seal differs")
    if not SEAL.exists():
        write(SEAL,seal)
    write(REPORT/"SOURCE_EXECUTION_AUDIT.json",dict(status="COMPLETE",formal_source_units=audits,
          source_seal_sha256=sha(SEAL),target_array_reads=0, same_old_batch_and_supervision_exposure=True))
    print("ALL_SOURCE_SELECTED",len(selected),flush=True)


def targets(lock,device,build):
    verify_source_seal(SEAL,LOCK,FITS)
    previous = read(REPAIR_TARGET)
    if (sha(REPAIR_TARGET)!=lock["repaired_target_observation_sha256"] or previous["status"]!="COMPLETE"
            or previous["source_seal_sha256"]!=sha(previous_repair.SEAL)):
        raise ValueError("The sealed feasible target cache receipt differs")
    checked = {}
    def target_geometry(pack,device,mode):
        fold = pack["identity"]["fold"]
        if pack["identity"]["role"]!="test" or mode!="full":
            raise ValueError("Only frozen target full geometry is registered")
        ref = previous["folds"][fold]
        before = ref["identity"]
        expected = repaired.identity(pack["ids"],fold,"test",mode,None,
                                     sha(repaired.BINDING),before["mohtat_artifact_sha256"])
        values,receipt = repaired.load_cached(repaired.FEATURES/fold/"test"/mode,expected)
        if receipt!=ref or receipt["original_soft_replay"]["status"]!="EXACT_ARRAY_REPLAY":
            raise ValueError("Cached target feasible/soft binding differs")
        g,held = soft.ORIGINAL_CACHE_GEOMETRY(pack,device,mode)
        g.update(values)
        checked[fold] = dict(feature_archive_sha256=receipt["archive_sha256"],cells=expected["cells"])
        return g,held
    with fitter(cache_geometry=target_geometry):
        pilot.targets(lock,device,build)
    write(REPORT/"TARGET_CACHE_REUSE.json",dict(status="COMPLETE", all_source_seal_sha256=sha(SEAL),
          parent_target_observation_sha256=sha(REPAIR_TARGET),folds=checked,new_observer_fits=0,updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("check","source","targets","all"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    build,external=pilot.dependencies()
    old,inherited,identity,cached=authenticate(external)
    if args.phase=="check":
        initialize(dict(old,units=followup.units((ARM,))),device,build,cached,preflight_only=True)
        return
    lock=form_lock(old,inherited,identity)
    if args.phase in ("source","all"):
        initialize(lock,device,build,cached)
        seal_source(lock)
    if args.phase in ("targets","all"):
        targets(lock,device,build)


if __name__=="__main__":
    main()
