"""Run only the two registered controls, using the frozen pilot fitter."""
import argparse
from contextlib import contextmanager
import gc
from pathlib import Path

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from ..voltage_state_mamba import train as pilot
from ..voltage_state_mamba.source_data import verify_source_seal
from .model import ARMS, FollowupMamba


TAG = "voltage_state_mamba_followup_v1"
PRIVATE = ROOT/".cache"/TAG
REPORT = ROOT/"research"/TAG
LOCK = REPORT/"SOURCE_EXECUTION_LOCK.json"
SEAL = PRIVATE/"SOURCE_SELECTIONS_SEALED.json"
FITS = PRIVATE/"fits"
OLD_PRIVATE, OLD_LOCK, OLD_SEAL, OLD_FITS = pilot.PRIVATE, pilot.LOCK, pilot.SEAL, pilot.FITS
OLD_LOCK_SHA = "e54835c69f3c066eb27af8bca53d4d1e085cf901348755b9f155d3a8ff7f68a4"
OLD_REPORT = ROOT/"results"/pilot.TAG
WEIGHTS = dict(NoVoltage=0., FlexibleQuery=.1)


def units(arms):
    return [dict(fold=f, seed=s, arm=a, name=f"{f}__{a}__{s}")
            for f in pilot.FOLDS for s in pilot.SEEDS for a in arms]


@contextmanager
def fitter_paths(voltage_weight):
    # The registered fitter has process-local path and objective constants.
    # A scoped override reuses its minibatches, optimizer and checkpoint code.
    changes = dict(PRIVATE=PRIVATE, LOCK=LOCK, SEAL=SEAL, FITS=FITS,
                   VOLTAGE_WEIGHT=voltage_weight, VoltageStateMamba=FollowupMamba)
    previous = {key:getattr(pilot,key) for key in changes}
    vars(pilot).update(changes)
    try:
        yield
    finally:
        vars(pilot).update(previous)


def register(external):
    if sha(OLD_LOCK) != OLD_LOCK_SHA or verify_source_seal(OLD_SEAL,OLD_LOCK,OLD_FITS) != OLD_LOCK_SHA:
        raise ValueError("Previous pilot selection is not the registered one")
    old = pilot.checked_lock(external)
    if old["max_steps"] != 300 or pilot.VOLTAGE_WEIGHT != .1:
        raise ValueError("Previous pilot budget or voltage coefficient differs")
    old_seal = read(OLD_SEAL)
    reuse = {}
    for unit in units(("Shared","Direct")):
        name = unit["name"]
        fit = read(OLD_FITS/name/"fit.json")
        src = OLD_FITS/name/"source_predictions.npz"
        if sha(src) != fit["source_predictions_sha256"]:
            raise ValueError("Frozen baseline source predictions differ")
        reuse[name] = dict(**old_seal["selected"][name], source_predictions_sha256=sha(src))
    tokens = {}
    for fold in pilot.FOLDS:
        for seed in pilot.SEEDS:
            path = OLD_PRIVATE/"tokens"/f"{fold}__{seed}.npz"
            info = read(path.with_suffix(".json"))
            if (info["lock_sha256"] != OLD_LOCK_SHA or info["sha256"] != sha(path)
                    or info["frontend"] != old["frontends"][f"{fold}/{seed}"]):
                raise ValueError("Frozen token identity differs")
            tokens[f"{fold}/{seed}"] = info
    checked = REPORT/"MODEL_CHECKS.json"
    validation = REPORT/"LIVE_SOURCE_ACCEPTANCE.json"
    if any(read(p)["status"] != "PASS" for p in (checked,validation)):
        raise ValueError("Both implementation checks must pass")
    code = {p.relative_to(ROOT).as_posix():sha(p) for p in
            (Path(__file__).with_name(name) for name in ("__init__.py","checks.py","model.py","run.py"))}
    extra = (ROOT/"scripts/shared_degradation_state_v1/model.py",
             ROOT/"scripts/shared_degradation_state_v1/data.py")
    code.update({p.relative_to(ROOT).as_posix():sha(p) for p in extra})
    spec = dict(
        title=TAG, units=units(ARMS), reused_source_units=reuse, source_token_caches=tokens,
        parent_lock_sha256=OLD_LOCK_SHA, parent_source_seal_sha256=sha(OLD_SEAL),
        parent_exact_score_sha256=sha(OLD_REPORT/"BENCHMARK_PROTOCOL_REPLAY.json"),
        parent_full_score_sha256=sha(OLD_REPORT/"SUMMARY_RECEIPT.json"),
        new_target_only_after_all_8_source_selections=True, previous_target_exposure=True,
        code=code, model_checks_sha256=sha(checked), live_source_acceptance_sha256=sha(validation),
        voltage_weight_by_arm=WEIGHTS, state_rollout_parameters={"Shared":1591,"NoVoltage":1591,"FlexibleQuery":1584},
        **{k:old[k] for k in ("max_steps","frontends","data","external_code_sha256","cutoffs",
                              "effective_batch","microbatch","optimizer","source_selection",
                              "aux_weight","voltage_scale","regularity_weight","runtime")})
    if LOCK.exists() and read(LOCK)!=spec:
        raise ValueError("Control lock differs from the frozen execution")
    if not LOCK.exists():
        write(LOCK,spec)
    return spec


def local_views(fold,seed,roles,expected):
    path = OLD_PRIVATE/"tokens"/f"{fold}__{seed}.npz"
    if sha(path)!=expected["sha256"] or read(path.with_suffix(".json"))!=expected:
        raise ValueError("Token cache changed")
    result = []
    with np.load(path,allow_pickle=False) as cache:
        for mode, role in (("train","train"),("val","val"),("val_masked","val")):
            local, mask = cache[mode], cache[f"{mode}_mask"]
            valid = roles[role]["point_mask"].any(axis=(2,3))
            if (local.shape!=(*valid.shape,64) or local.dtype!=np.float32 or not np.isfinite(local).all()
                    or mask.dtype!=np.bool_ or not np.array_equal(mask,valid)):
                raise ValueError("Cached record support differs")
            result.append(dict(local=torch.from_numpy(local), valid=torch.from_numpy(mask)))
    return result


def initialize(device,build):
    old = read(OLD_LOCK)
    fold, seed = pilot.FOLDS[0],pilot.SEEDS[0]
    roles = {r:pilot.load_role(fold,r,include_physical=(r=="train")) for r in ("train","val")}
    if old["data"][fold] != {r:p["identity"] for r,p in roles.items()}:
        raise ValueError("Pilot source data identity differs")
    base, identity = pilot.authenticated_base(fold,seed,roles,build)
    meta = read(OLD_PRIVATE/"tokens"/f"{fold}__{seed}.json")
    cache,_,_ = local_views(fold,seed,roles,meta)
    obj = roles["train"]
    obj = {k:(v[:8] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(obj["ids"]) else v)
           for k,v in obj.items()}
    geo, actual_mask = pilot.cache_geometry(obj,device,"train_blocks")
    rebuilt = pilot.cache_local(obj,base,device,actual_mask)
    torch.testing.assert_close(rebuilt["local"],cache["local"][:8],rtol=0,atol=0)
    if not torch.equal(rebuilt["valid"],cache["valid"][:8]):
        raise ValueError("Original token support failed to replay")
    result = {}
    for arm in ARMS:
        model = FollowupMamba(base,arm,seed).to(device).train()
        with fitter_paths(WEIGHTS[arm]):
            losses, support = pilot.objective(model,rebuilt,geo,np.arange(8),obj,60,device)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not any(p.grad is not None and p.grad.abs().max()>0 for p in model.condition_blocks.parameters()):
            raise ValueError("Record Mamba gradient did not reach the historical backbone")
        result[arm] = dict(losses=losses,support=support, gradient_norm=float(norm))
    write(REPORT/"LIVE_SOURCE_ACCEPTANCE.json",dict(status="PASS",source_cells=8,updates=0,arms=result,
          frozen_token_archive_sha256=meta["sha256"],token_exact_replay=True,frontend=identity))


def run_source(lock,device,build):
    for fold in pilot.FOLDS:
        current = [u for u in lock["units"] if u["fold"]==fold]
        if all((FITS/u["name"]/"fit.json").exists() for u in current):
            continue
        roles,gtrain,htrain,gval,gv_masked,hval = pilot.fold_state(fold,device)
        if lock["data"][fold] != {r:p["identity"] for r,p in roles.items()}:
            raise ValueError("Source role differs from lock")
        for seed in pilot.SEEDS:
            base,identity = pilot.authenticated_base(fold,seed,roles,build)
            if identity!=lock["frontends"][f"{fold}/{seed}"]:
                raise ValueError("Front end identity differs")
            ltrain,lval,lmasked = local_views(fold,seed,roles,lock["source_token_caches"][f"{fold}/{seed}"])
            # Certify regenerated input masking by repeating the same encoder
            # on the first canonical microbatch in both masked modes.
            for role,held,expected in (("train",htrain,ltrain),("val",hval,lmasked)):
                pack = roles[role]
                sample = {k:pack[k][:pilot.MICRO] for k in ("raw","ids","point_mask")}
                actual = pilot.cache_local(sample,base,device,held[:pilot.MICRO])
                torch.testing.assert_close(actual["local"],expected["local"][:pilot.MICRO],rtol=0,atol=0)
                if not torch.equal(actual["valid"],expected["valid"][:pilot.MICRO]):
                    raise ValueError("Selected frozen token mask differs")
            for unit in (u for u in current if u["seed"]==seed):
                arm = unit["arm"]
                with fitter_paths(WEIGHTS[arm]):
                    record = pilot.fit(unit,base,roles["train"],roles["val"],ltrain,lval,lmasked,
                                       gtrain,gval,gv_masked,lock,device)
                if record["parameters_trainable"] != (58671 if arm=="NoVoltage" else 58664):
                    raise ValueError("Unexpected trainable capacity")
            del base,ltrain,lval,lmasked
        del roles,gtrain,htrain,gval,gv_masked,hval
        gc.collect()
    selected, audit = {}, []
    for unit in lock["units"]:
        arm,fold,seed,name = (unit[key] for key in ("arm","fold","seed","name"))
        path = FITS/name
        fit = read(path/"fit.json")
        old = read(OLD_FITS/f"{fold}__Shared__{seed}"/"fit.json")
        history = read(path/"history.json")
        scores = [r["source_native_point_MAPE"] for r in history]
        best = next(i for i,s in enumerate(scores) if s-min(scores)<pilot.SOURCE_TIE)
        if ([r["update"] for r in history] != [100,200,300] or history[best]["update"]!=fit["best_update"]
                or any(fit[k]!=old[k] for k in ("steps","samples","voltage_targets_seen"))
                or fit["source_predictions_sha256"]!=sha(path/"source_predictions.npz")):
            raise ValueError(f"Training exposure, source selection or predictions differ for {name}")
        selected[name] = dict(checkpoint_sha256=sha(path/"selected.pt"),fit_receipt_sha256=sha(path/"fit.json"))
        audit.append(dict(unit=unit, source_native_point_MAPE=fit["source_native_point_MAPE"],
                          voltage_weight=WEIGHTS[arm], best_update=fit["best_update"],
                          steps=fit["steps"], samples=fit["samples"], masked_voltage_points=fit["voltage_targets_seen"],
                          train_seconds=fit["train_seconds"], parameters_trainable=fit["parameters_trainable"],
                          source_masked_voltage=fit["diagnostics"]["voltage"]))
    seal = dict(status="ALL_SOURCE_SELECTED",lock_sha256=sha(LOCK),selected=selected)
    verify_source_seal(seal,LOCK,FITS)
    if SEAL.exists() and read(SEAL)!=seal:
        raise ValueError("New source selection changed")
    if not SEAL.exists():
        write(SEAL,seal)
    write(REPORT/"SOURCE_EXECUTION_AUDIT.json",dict(status="COMPLETE",source_seal_sha256=sha(SEAL),
          matched_training_exposure=True, target_rows_opened=0, units=audit))
    print("ALL_SOURCE_SELECTED",len(selected),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("check","source","predict","all"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    build,external=pilot.dependencies()
    if args.phase=="check":
        initialize(device,build)
        return
    lock=register(external)
    if args.phase in ("source","all"):
        run_source(lock,device,build)
    if args.phase in ("predict","all"):
        with fitter_paths(pilot.VOLTAGE_WEIGHT):
            pilot.targets(lock,device,build)


if __name__=="__main__":
    main()
