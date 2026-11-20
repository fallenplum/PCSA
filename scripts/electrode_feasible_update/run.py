"""Execute feasible observation recovery and frozen FlexibleQuery adapter fits."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import shutil

import numpy as np
import torch

from ..electrode_sensitive_update.electrode import prior_bank
from ..electrode_sensitive_update.run import geometry_view
from ..shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import train as pilot
from ..voltage_state_mamba.source_data import verify_source_seal
from ..voltage_state_mamba_flex_ablation.run import authenticate_parent, sample_replay
from ..voltage_state_mamba_followup import run as followup
from ..voltage_state_mamba_followup.model import FollowupMamba
from . import prepare
from .model import FrozenElectrodeAdapter
from .training import feature_views, fit, require_frozen


TAG = "electrode_feasible_update_v1"
PRIVATE, REPORT, PUBLIC = ROOT/".cache"/TAG, ROOT/"research"/TAG, ROOT/"results"/TAG
LOCK, SEAL, FITS = REPORT/"SOURCE_EXECUTION_LOCK.json", PRIVATE/"SOURCE_SELECTIONS_SEALED.json", PRIVATE/"fits"
GRID = REPORT/"SCALAR_SELECTION.json"
SENSITIVE, SCALAR = "FQFeasibleSensitive", "FQFeasibleScalar"
ARMS = (SENSITIVE, SCALAR)
STRENGTHS = (("_005",.05), ("_025",.25), ("_100",1.))
GRID_ARMS = dict((SCALAR+name, value) for name,value in STRENGTHS)
OPTIMIZER_COUNTS = {SENSITIVE:309, SCALAR:192, **{name:192 for name in GRID_ARMS}}


def certified_parent(fold, seed, roles, build, parent, identity):
    base, frontend = pilot.authenticated_base(fold,seed,roles,build)
    if frontend!=parent["frontends"][f"{fold}/{seed}"]:
        raise ValueError("Original local encoder identity differs")
    name = f"{fold}__FlexibleQuery__{seed}"
    path = followup.FITS/name/"selected.pt"
    checkpoint = sha(path)
    if checkpoint!=identity["reused_source_units"][name]["checkpoint_sha256"]:
        raise ValueError("Frozen parent checkpoint differs")
    network = FollowupMamba(base,"FlexibleQuery",seed).eval()
    network.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    network.requires_grad_(False)
    return base, network, checkpoint


def source_views(parent,fold,device,cache):
    roles,gt,ht,gv,gm,hm = pilot.fold_state(fold,device)
    if {name:pack["identity"] for name,pack in roles.items()}!=parent["data"][fold]:
        raise ValueError("Original source identities changed")
    for (role,mode),(geo,held) in zip(prepare.SOURCE_VIEWS,((gt,ht),(gv,None),(gm,hm))):
        values,_ = prepare.load_source_cache(fold,role,mode,roles[role],held,cache[f"{fold}/{role}/{mode}"])
        geo.update(values)
    return roles, (gt,gv,gm), (ht,hm)


def acceptance(parent,auth,device,build,caches):
    fold,seed = pilot.FOLDS[0],pilot.SEEDS[0]
    roles, (gt,_,_), (ht,_) = source_views(parent,fold,device,caches)
    base, original, parent_checkpoint = certified_parent(fold,seed,roles,build,parent,auth)
    n = pilot.MICRO
    pack = roles["train"]
    small = {key:(value[:n] if isinstance(value,np.ndarray) and value.ndim and len(value)==len(pack["ids"])
                  else value) for key,value in pack.items()}
    gt = {key:v[:n] for key,v in gt.items()}
    ht = ht[:n]
    local = pilot.cache_local(small,base,device,ht)
    xt = {k:v.to(device) for k,v in local.items()}
    g = geometry_view(gt,slice(None),device,True)
    if not (g["electrode_valid"][:,20:] & xt["valid"][:,20:]).any():
        raise ValueError("Acceptance batch does not exercise a legal post-reference write")
    results = {}
    for arm, alpha in ((SENSITIVE,None),(SCALAR,.05)):
        model = FrozenElectrodeAdapter(original,arm,seed,scalar_strength=alpha).to(device)
        frozen = model.parent_state_sha256()
        model.train()
        require_frozen(model,frozen)
        for cutoff in pilot.CUTOFFS:
            with torch.no_grad():
                q = model(**xt,geometry=g,cutoff=cutoff)
                b = model.parent(**xt,geometry=g,cutoff=cutoff)
                for key in ("queries","anchor"):
                    torch.testing.assert_close(q[key],b[key],rtol=0,atol=0)
        with feature_views():
            losses, denominators = pilot.objective(model,local,gt,np.arange(n),small,60,device)
        adapter = list(model.adaptation_parameters())
        grad = torch.nn.utils.clip_grad_norm_(adapter,1.,error_if_nonfinite=True)
        if float(grad)==0. or sum(p.numel() for p in adapter)!=OPTIMIZER_COUNTS[arm]:
            raise ValueError("New parameters lack a legal gradient or expected capacity")
        require_frozen(model,frozen)
        results[arm] = dict(initial_all_cutoffs_exact=True, frozen_parent_exact=True,
                            parent_state_sha256=frozen, gradient_norm=float(grad),
                            loss_terms=losses, denominators=denominators)
    write(REPORT/"LIVE_SOURCE_ACCEPTANCE.json",dict(status="PASS", cells=n, arms=results,
          parent_checkpoint_sha256=parent_checkpoint, SOH_optimizer_updates=0,target_array_reads=0))
    print("LIVE_SOURCE_CHECK_PASS",flush=True)


def registered_run(parent,auth):
    assets = ("SOURCE_OBSERVATION_CACHES.json","LIVE_SOURCE_ACCEPTANCE.json",
              "PROTOCOL_ZH.md","MODEL_CHECKS.json")
    source_caches = read(REPORT/assets[0])
    if (source_caches["status"]!="COMPLETE" or not source_caches["all_six_original_soft_caches_exact"]
            or read(REPORT/assets[1])["status"]!="PASS" or read(REPORT/assets[3])["status"]!="PASS"):
        raise ValueError("The fixed observer, live batch and frozen adapter must all pass acceptance")
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.name in ("__init__.py","observer.py","prepare.py","model.py","training.py","run.py","score.py")}
    if len(code)!=7:
        raise ValueError("A registered implementation file is missing")
    inherited = (
        "scripts/electrode_sensitive_update/electrode.py",
        "scripts/electrode_sensitive_update/prepare.py",
        "scripts/electrode_sensitive_update/model.py",
        "scripts/electrode_sensitive_update/run.py",
        "scripts/voltage_state_mamba/train.py",
    )
    code.update((relative,sha(ROOT/relative)) for relative in inherited)
    units = followup.units(ARMS)
    candidates = followup.units((SENSITIVE,*GRID_ARMS))
    spec = dict(tag=TAG, units=units, fit_units=candidates, code=code, trainable_by_arm=OPTIMIZER_COUNTS,
       scalar_grid=[dict(arm=k,strength=v) for k,v in GRID_ARMS.items()],
       checkpoints=[0,100,200,300], neutral_update0=True, source_validation_tie=pilot.SOURCE_TIE,
       evidence_sha256={name:sha(REPORT/name) for name in assets},
       old_electrode_observation_caches_sha256=sha(ROOT/"research/electrode_sensitive_update_v1/SOURCE_OBSERVATION_CACHES.json"),
       new_target_after_all_source_selections=True, previous_target_exposure=True,
       **auth, **{k:parent[k] for k in ("max_steps","frontends","data","external_code_sha256","runtime","cutoffs",
                 "effective_batch","microbatch","optimizer","source_selection","aux_weight",
                 "voltage_scale","regularity_weight","source_token_caches")})
    if LOCK.exists() and read(LOCK)!=spec:
        raise ValueError("Frozen adapter run identity differs")
    if not LOCK.exists():
        write(LOCK,spec)
    return spec


def choose_and_seal(lock):
    digest = sha(LOCK)
    fits = {}
    for unit in lock["fit_units"]:
        name = unit["name"]
        directory = FITS/name
        receipt = read(directory/"fit.json")
        parent_name = f"{unit['fold']}__FlexibleQuery__{unit['seed']}"
        ref = read(followup.FITS/parent_name/"fit.json")
        if (receipt["lock_sha256"]!=digest or receipt["unit"]!=unit or not receipt["frozen_parent_exact"]
                or any(receipt[k]!=ref[k] for k in ("steps","samples","voltage_targets_seen"))
                or abs(receipt["neutral_source_native_point_MAPE"]-ref["source_native_point_MAPE"])>1e-10
                or sha(directory/"selected.pt")!=receipt["selected_checkpoint_sha256"]
                or sha(directory/"source_predictions.npz")!=receipt["source_predictions_sha256"]
                or receipt["parent_checkpoint_sha256"]!=lock["reused_source_units"][parent_name]["checkpoint_sha256"]):
            raise ValueError("A candidate fit differs from the registered budget or parent")
        fits[name] = receipt
    choices, selected = {},{}
    for unit in lock["units"]:
        name = unit["name"]
        directory = FITS/name
        if unit["arm"]==SCALAR:
            candidates = []
            for suffix,strength in STRENGTHS:
                identifier = name.replace(SCALAR,SCALAR+suffix)
                rc = fits[identifier]
                candidates.append(dict(unit=identifier,strength=strength,
                    source_native_point_MAPE=rc["source_native_point_MAPE"],best_update=rc["best_update"],
                    checkpoint_sha256=rc["selected_checkpoint_sha256"], source_predictions_sha256=rc["source_predictions_sha256"],
                    fit_receipt_sha256=sha(FITS/identifier/"fit.json")))
            winner = candidates[0]
            for row in candidates[1:]:
                if row["source_native_point_MAPE"] < winner["source_native_point_MAPE"]-pilot.SOURCE_TIE:
                    winner = row
            chosen = winner["unit"]
            choices[name] = dict(winner=chosen,strength=winner["strength"],candidates=candidates)
            directory.mkdir(parents=True,exist_ok=True)
            for filename in ("selected.pt","source_predictions.npz"):
                src,dst = FITS/chosen/filename,directory/filename
                if not dst.is_file():
                    temporary = dst.with_suffix(".tmp")
                    shutil.copyfile(src,temporary)
                    temporary.replace(dst)
                if sha(dst)!=sha(src):
                    raise ValueError("Formal scalar selected artifact differs from winning source candidate")
            result = dict(fits[chosen],unit=unit,selected_candidate=chosen,strength=winner["strength"])
            path = directory/"fit.json"
            if path.exists() and read(path)!=result:
                raise ValueError("Formal scalar fit binding differs")
            if not path.exists():
                write(path,result)
        selected[name] = dict(checkpoint_sha256=sha(directory/"selected.pt"),fit_receipt_sha256=sha(directory/"fit.json"))
    grid = dict(status="COMPLETE",lock_sha256=digest,choices=choices,tie=pilot.SOURCE_TIE,
                order=list(GRID_ARMS),source_only=True)
    if GRID.exists() and read(GRID)!=grid:
        raise ValueError("Scalar choices differ from sealed execution")
    if not GRID.exists():
        write(GRID,grid)
    seal = dict(status="ALL_SOURCE_SELECTED",lock_sha256=digest,selected=selected)
    verify_source_seal(seal,LOCK,FITS)
    if SEAL.exists() and read(SEAL)!=seal:
        raise ValueError("Existing source seal differs")
    if not SEAL.exists():
        write(SEAL,seal)
    audit = dict(status="COMPLETE",lock_sha256=digest,source_seal_sha256=sha(SEAL),
                 scalar_grid_sha256=sha(GRID),candidate_fits=fits, formal_units=len(selected),target_array_reads=0)
    write(REPORT/"SOURCE_EXECUTION_AUDIT.json",audit)
    print("ALL_SOURCE_SELECTED",len(selected),flush=True)


def source(parent,auth,lock,device,build,caches):
    for fold in pilot.FOLDS:
        jobs = [unit for unit in lock["fit_units"] if unit["fold"]==fold]
        if all((FITS/u["name"]/"fit.json").is_file() for u in jobs):
            continue
        roles,geo,(ht,hm) = source_views(parent,fold,device,caches)
        for seed in pilot.SEEDS:
            base, network, checkpoint = certified_parent(fold,seed,roles,build,parent,auth)
            views = followup.local_views(fold,seed,roles,parent["source_token_caches"][f"{fold}/{seed}"])
            sample_replay(roles["train"],base,device,ht,views[0])
            sample_replay(roles["val"],base,device,hm,views[2])
            for unit in (u for u in jobs if u["seed"]==seed):
                arm = unit["arm"]
                actual = SENSITIVE if arm==SENSITIVE else SCALAR
                torch.manual_seed(seed)
                model = FrozenElectrodeAdapter(network,actual,seed,scalar_strength=GRID_ARMS.get(arm)).to(device)
                with feature_views():
                    fit(model,unit,(roles["train"],roles["val"]),views,geo,lock,LOCK,FITS,device,checkpoint)
                del model
            del base,network,views
        del roles,geo,ht,hm
        gc.collect()
    choose_and_seal(lock)


def targets(parent,auth,lock,device,build):
    from .score import authorize_source
    authorize_source(LOCK,SEAL,GRID,PRIVATE)
    grid = read(GRID)
    if grid["status"]!="COMPLETE" or grid["lock_sha256"]!=sha(LOCK) or len(grid["choices"])!=4:
        raise ValueError("All scalar strengths must be selected from source validation")
    bank,_ = prior_bank(device)
    output = {}
    for fold in pilot.FOLDS:
        roles = {k:pilot.load_role(fold,k,include_physical=False) for k in ("train","val")}
        pack = pilot.load_role(fold,"test",source_seal=SEAL,lock_path=LOCK,fits_dir=FITS)
        values,soft,receipt = prepare.build_target_cache(pack,fold,device,bank,LOCK,SEAL)
        g,_ = pilot.cache_geometry(pack,device,"full")
        g.update(values)
        output[fold] = receipt
        for seed in pilot.SEEDS:
            base,network,checkpoint = certified_parent(fold,seed,roles,build,parent,auth)
            local = pilot.cache_local(pack,base,device)
            corrected = (local["valid"][:,20:] & values["electrode_valid"][:,20:]).any(1).numpy()
            old = (local["valid"][:,20:] & soft[:,20:]).any(1).numpy()
            raw_fields = ("ids","domains","query_records","target_encoded","score_mask",
                          "anchor_label_encoded","anchor_capacity_state")
            for unit in (u for u in lock["units"] if u["fold"]==fold and u["seed"]==seed):
                name,arm = unit["name"],unit["arm"]
                directory = FITS/name
                record = read(directory/"fit.json")
                path = directory/"selected.pt"
                if record["parent_checkpoint_sha256"]!=checkpoint or sha(path)!=record["selected_checkpoint_sha256"]:
                    raise ValueError("Selected adapter changed")
                alpha = grid["choices"][name]["strength"] if arm==SCALAR else None
                model = FrozenElectrodeAdapter(network,arm,seed,scalar_strength=alpha).to(device)
                model.load_state_dict(torch.load(path,map_location=device,weights_only=True)["model"])
                require_frozen(model,record["frozen_parent_sha256"])
                with feature_views():
                    q,a = pilot.predict(model,local,g,device)
                asset = PRIVATE/"predictions"/(name+".npz")
                pilot.atomic_archive(asset,**{k:pack[k] for k in raw_fields},prediction_encoded=q,anchor_encoded=a,
                                     write_support=corrected,old_write_support=old)
                write(asset.with_suffix(".json"),dict(archive_sha256=sha(asset),lock_sha256=sha(LOCK),
                      selected_checkpoint_sha256=sha(path),frozen_parent_sha256=record["frozen_parent_sha256"]))
                del model
            del base,network,local
        del roles,pack,g
        gc.collect()
    write(REPORT/"TARGET_OBSERVATION_CACHES.json",dict(status="COMPLETE",source_seal_sha256=sha(SEAL),folds=output,
                                                     neural_optimizer_updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","check","source","targets","all"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device = torch.device("cuda")
    if args.phase=="prepare":
        prepare.source_features(device)
        return
    build,external = pilot.dependencies()
    parent,auth = authenticate_parent(external)
    caches = read(REPORT/"SOURCE_OBSERVATION_CACHES.json")
    if args.phase=="check":
        acceptance(parent,auth,device,build,caches["source_roles"])
        return
    lock = registered_run(parent,auth)
    if args.phase in ("source","all"):
        source(parent,auth,lock,device,build,caches["source_roles"])
    if args.phase in ("targets","all"):
        targets(parent,auth,lock,device,build)


if __name__=="__main__":
    main()
