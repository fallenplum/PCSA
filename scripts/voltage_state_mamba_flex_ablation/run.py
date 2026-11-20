"""Execute the two voltage controls without editing the historical fitter."""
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
from .model import FlexAblationMamba


TAG = "voltage_state_mamba_flex_ablation_v1"
REPORT = ROOT/"research"/TAG
PRIVATE = ROOT/".cache"/TAG
LOCK = REPORT/"SOURCE_EXECUTION_LOCK.json"
SEAL = PRIVATE/"SOURCE_SELECTIONS_SEALED.json"
FITS = PRIVATE/"fits"
WEIGHTS = {"FlexNoVoltage":0., "FlexFreeVoltage":.1}
PARAMETERS = {"FlexNoVoltage":58664, "FlexFreeVoltage":58862}
PARENT_PUBLIC = ROOT/"results"/followup.TAG
PARENT_LOCK_SHA = "a399fbdc8d518c5556b655870385bccdc33eec1c4bc334e0cd874389bd12af02"


@contextmanager
def fitter(weight):
    settings = dict(PRIVATE=PRIVATE, FITS=FITS, LOCK=LOCK, SEAL=SEAL,
                    VoltageStateMamba=FlexAblationMamba, VOLTAGE_WEIGHT=weight)
    previous = {key:getattr(pilot,key) for key in settings}
    vars(pilot).update(settings)
    try:
        yield
    finally:
        vars(pilot).update(previous)


def authenticate_parent(external):
    original = pilot.checked_lock(external)
    if verify_source_seal(followup.SEAL,followup.LOCK,followup.FITS)!=PARENT_LOCK_SHA:
        raise ValueError("Parent source selection differs")
    parent = read(followup.LOCK)
    if (parent["max_steps"]!=300 or parent["voltage_weight_by_arm"]["FlexibleQuery"]!=.1
            or parent["parent_lock_sha256"]!=sha(pilot.LOCK)
            or parent["parent_source_seal_sha256"]!=sha(pilot.SEAL)
            or parent["data"]!=original["data"] or parent["frontends"]!=original["frontends"]
            or parent["external_code_sha256"]!=external):
        raise ValueError("Parent locked training or data contract differs")
    if any(sha(ROOT/name)!=identity for name,identity in parent["code"].items()):
        raise ValueError("Parent training code changed")
    score_path = PARENT_PUBLIC/"SCORING_RECEIPT.json"
    score = read(score_path)
    replay_path = followup.REPORT/"INDEPENDENT_SOURCE_REPLAY.json"
    replay = read(replay_path)
    seal_sha = sha(followup.SEAL)
    if (score["status"]!="COMPLETE" or score["source_lock_sha256"]!=PARENT_LOCK_SHA
            or score["source_seal_sha256"]!=seal_sha
            or replay["lock_sha256"]!=PARENT_LOCK_SHA or replay["source_seal_sha256"]!=seal_sha
            or sha(score_path)!="d2c1e38f8260a1f6255966610587ec0f50b8b00f09e3e16100d5e5f619437312"
            or sha(replay_path)!="0231893c11b702b5464bfd074b6efff5cf0e15b6681987c83e03fbba02af5ed4"):
        raise ValueError("Parent completed source and score identities differ")
    reuse = {}
    parent_selected = read(followup.SEAL)["selected"]
    for unit in followup.units(("FlexibleQuery",)):
        name = unit["name"]
        fit_dir = followup.FITS/name
        src = fit_dir/"source_predictions.npz"
        if sha(src)!=read(fit_dir/"fit.json")["source_predictions_sha256"]:
            raise ValueError("Parent source prediction bytes differ")
        reuse[name] = dict(**parent_selected[name],source_predictions_sha256=sha(src))
    return parent, dict(parent_followup_lock_sha256=PARENT_LOCK_SHA,
        parent_followup_seal_sha256=seal_sha, parent_followup_score_sha256=sha(score_path),
        parent_followup_source_replay_sha256=sha(replay_path),reused_source_units=reuse)


def sample_replay(pack, base, device, held, cached):
    batch = {key:pack[key][:pilot.MICRO] for key in ("raw","point_mask","ids")}
    actual = pilot.cache_local(batch,base,device,held[:pilot.MICRO])
    torch.testing.assert_close(actual["local"],cached["local"][:pilot.MICRO],rtol=0,atol=0)
    if not torch.equal(actual["valid"],cached["valid"][:pilot.MICRO]):
        raise ValueError("Parent local support failed replay")
    return actual


def check(parent,device,build):
    fold,seed = pilot.FOLDS[0],pilot.SEEDS[0]
    roles = {r:pilot.load_role(fold,r,include_physical=r=="train") for r in ("train","val")}
    base,identity = pilot.authenticated_base(fold,seed,roles,build)
    if identity!=parent["frontends"][f"{fold}/{seed}"]:
        raise ValueError("Front end differs from the parent")
    token_info=parent["source_token_caches"][f"{fold}/{seed}"]
    train,_,_=followup.local_views(fold,seed,roles,token_info)
    pack=roles["train"]
    small={k:(v[:pilot.MICRO] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(pack["ids"]) else v)
           for k,v in pack.items()}
    geo,held=pilot.cache_geometry(small,device,"train_blocks")
    local=sample_replay(small,base,device,held,train)
    arms={}
    for arm,weight in WEIGHTS.items():
        model=FlexAblationMamba(base,arm,seed).to(device).train()
        with fitter(weight):
            losses,support=pilot.objective(model,local,geo,np.arange(pilot.MICRO),small,60,device)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if sum(p.numel() for p in model.parameters() if p.requires_grad)!=PARAMETERS[arm]:
            raise ValueError("Unexpected trainable capacity")
        if not any(p.grad is not None and p.grad.abs().max()>0 for p in model.condition_blocks.parameters()):
            raise ValueError("Record Mamba received no or zero gradient")
        arms[arm]=dict(losses=losses,support=support,weight=weight,gradient_norm=float(norm))
    write(REPORT/"LIVE_SOURCE_ACCEPTANCE.json",dict(status="PASS",original_tokens_replay_exact=True,
          optimizer_updates=0,source_cells=pilot.MICRO,frontend=identity,arms=arms))
    print("LIVE_SOURCE_CHECK_PASS",flush=True)


def lock_run(parent,auth):
    receipts=[REPORT/name for name in ("MODEL_CHECKS.json","LIVE_SOURCE_ACCEPTANCE.json")]
    if any(read(p)["status"]!="PASS" for p in receipts):
        raise ValueError("Both implementation checks must pass")
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in
            [Path(__file__).with_name(n) for n in ("__init__.py","run.py","model.py","checks.py","score.py")]}
    spec=dict(title=TAG,units=followup.units(WEIGHTS),code=code, **auth,
              voltage_weight_by_arm=WEIGHTS, parameters_trainable_by_arm=PARAMETERS,
              reused_FlexibleQuery_parameters_trainable=58664,
              new_target_only_after_all_8_source_selections=True,previous_target_exposure=True,
              acceptance_sha256={p.name:sha(p) for p in receipts},
              **{k:parent[k] for k in ("max_steps","frontends","data","external_code_sha256",
                 "cutoffs","effective_batch","microbatch","optimizer","source_selection","aux_weight",
                 "voltage_scale","regularity_weight","source_token_caches","runtime")})
    if LOCK.exists() and read(LOCK)!=spec:
        raise ValueError("New execution lock differs")
    if not LOCK.exists():
        write(LOCK,spec)
    return spec


def source(lock,device,build):
    for fold in pilot.FOLDS:
        jobs=[u for u in lock["units"] if u["fold"]==fold]
        if all((FITS/u["name"]/"fit.json").is_file() for u in jobs):
            continue
        roles,gt,ht,gv,gm,hm=pilot.fold_state(fold,device)
        if {key:pack["identity"] for key,pack in roles.items()}!=lock["data"][fold]:
            raise ValueError("Frozen source roles differ")
        for seed in pilot.SEEDS:
            base,identity=pilot.authenticated_base(fold,seed,roles,build)
            key=f"{fold}/{seed}"
            if identity!=lock["frontends"][key]:
                raise ValueError("Historical front end differs")
            lt,lv,lm=followup.local_views(fold,seed,roles,lock["source_token_caches"][key])
            sample_replay(roles["train"],base,device,ht,lt)
            sample_replay(roles["val"],base,device,hm,lm)
            for unit in (u for u in jobs if u["seed"]==seed):
                with fitter(WEIGHTS[unit["arm"]]):
                    pilot.fit(unit,base,roles["train"],roles["val"],lt,lv,lm,gt,gv,gm,lock,device)
            del base,lt,lv,lm
        del roles,gt,ht,gv,gm,hm
        gc.collect()
    selected,audit={},[]
    for unit in lock["units"]:
        arm,fold,seed,name=(unit[k] for k in ("arm","fold","seed","name"))
        directory=FITS/name
        fit=read(directory/"fit.json")
        parent=read(followup.FITS/f"{fold}__FlexibleQuery__{seed}"/"fit.json")
        if (any(fit[k]!=parent[k] for k in ("steps","samples","voltage_targets_seen"))
                or fit["parameters_trainable"]!=PARAMETERS[arm]
                or sha(directory/"source_predictions.npz")!=fit["source_predictions_sha256"]):
            raise ValueError("Training exposure or new model identity differs from the contract")
        selected[name]=dict(checkpoint_sha256=sha(directory/"selected.pt"),fit_receipt_sha256=sha(directory/"fit.json"))
        audit.append(dict(unit=unit,voltage_weight=WEIGHTS[arm],steps=fit["steps"],samples=fit["samples"],
                          masked_voltage_points=fit["voltage_targets_seen"],best_update=fit["best_update"],
                          source_native_point_MAPE=fit["source_native_point_MAPE"],
                          source_masked_voltage=fit["diagnostics"]["voltage"],train_seconds=fit["train_seconds"],
                          parameters_trainable=fit["parameters_trainable"]))
    seal=dict(status="ALL_SOURCE_SELECTED",lock_sha256=sha(LOCK),selected=selected)
    verify_source_seal(seal,LOCK,FITS)
    if SEAL.exists() and read(SEAL)!=seal:
        raise ValueError("Source seal differs")
    if not SEAL.exists():
        write(SEAL,seal)
    write(REPORT/"SOURCE_EXECUTION_AUDIT.json",dict(status="COMPLETE",source_seal_sha256=sha(SEAL),
          matched_training_exposure=True,new_target_rows_opened=0,units=audit))
    print("ALL_SOURCE_SELECTED",len(selected),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("check","source","predict","all"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    build,external=pilot.dependencies()
    parent,auth=authenticate_parent(external)
    if args.phase=="check":
        check(parent,device,build)
        return
    lock=lock_run(parent,auth)
    if args.phase in ("source","all"):
        source(lock,device,build)
    if args.phase in ("predict","all"):
        with fitter(.1):
            pilot.targets(lock,device,build)


if __name__=="__main__":
    main()
