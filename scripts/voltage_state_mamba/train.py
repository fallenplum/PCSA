"""Run a bounded, source-selected paired experiment on the frozen VIQ contract."""
import argparse
import gc
import importlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from .model import ARMS, CUTOFFS, FrozenLocalEncoder, VoltageStateMamba
from .source_data import load_role, verify_source_seal
from .voltage import prepare_voltage_view, smooth_shape_basis


TAG = "voltage_state_mamba_v1"
PRIVATE = ROOT/".cache"/TAG
PUBLIC = ROOT/"results"/TAG
RESEARCH = ROOT/"research"/TAG
LOCK = RESEARCH/"SOURCE_EXECUTION_LOCK.json"
SEAL = PRIVATE/"SOURCE_SELECTIONS_SEALED.json"
FITS = PRIVATE/"fits"
FOLDS = ("ISU_ILCC", "MATR")
SEEDS = (2024, 3407)
MICRO, BATCH, VALIDATE_EVERY = 8, 32, 100
VOLTAGE_WEIGHT, REGULARITY_WEIGHT = .1, .0005
# Scaling volts by .2 makes .04 V comparable to .04 native SOH in the
# existing encoded MSE, before application of the shared voltage weight.
VOLTAGE_SCALE = .2
SOURCE_TIE = 1e-12
DEP = ROOT.parent/"_sr111_publication_10lodo_v4"
GEOMETRY = ("q","current","edge_valid","delta_q","reference_lookup","reference_support","normalized_q",
            "r0_base","rp_base","lambda_Ah","reference_summary")
SUPERVISION = ("voltage_target", "voltage_loss_mask")


def unit_list(folds=FOLDS):
    return [dict(fold=f, seed=s, arm=a, name=f"{f}__{a}__{s}") for f in folds for s in SEEDS for a in ARMS]


def dependencies():
    if not DEP.is_dir():
        raise FileNotFoundError("Registered ordinary Mamba dependency worktree required")
    if str(DEP) not in sys.path:
        sys.path.append(str(DEP))
    scripts_package = importlib.import_module("scripts")
    legacy_scripts = str(DEP/"scripts")
    if legacy_scripts not in scripts_package.__path__:
        scripts_package.__path__.append(legacy_scripts)
    paths = (
        "scripts/common_flow_state_encoder_factorial/model.py", "scripts/multiprefix_signal_confirmation/model.py",
        "scripts/state_dynamics_shared_flow/model.py", "scripts/signal_only_4lodo_epo/model.py",
        "src/models/battery_mamba_prefix_future/model.py",
    )
    hashes = {p:sha(DEP/p) for p in paths}
    builder = importlib.import_module("scripts.common_flow_state_encoder_factorial.model")
    if Path(builder.__file__).resolve() != (DEP/paths[0]).resolve():
        raise ValueError("Ordinary Mamba source imported from an unexpected worktree")
    return builder.build, hashes


def authenticated_base(fold, seed, roles, build):
    from .source_data import authenticate_frontend
    checkpoint, identity = authenticate_frontend(fold, seed, roles)
    network = build("PM16", seed, require_canonical=False)[0]
    # The authenticated local legacy checkpoint includes NumPy RNG metadata.
    obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    network.load_state_dict(obj["model"], strict=True)
    network.eval()
    return network, identity


def tensor(x, index, device):
    return torch.from_numpy(np.ascontiguousarray(x[index])).to(device)


def append_batch(storage, batch, start, length, n):
    for key, val in batch.items():
        if key not in storage:
            storage[key] = torch.empty((n,*val.shape[1:]), dtype=val.dtype, device="cpu")
        storage[key][start:start+length].copy_(val.detach().cpu())


@torch.no_grad()
def cache_geometry(pack, device, mode):
    n = len(pack["ids"])
    storage = {}
    record_mask = torch.empty(pack["point_mask"].shape, dtype=torch.bool) if mode != "full" else None
    for start in range(0, n, MICRO):
        idx = slice(start,start+MICRO)
        view = prepare_voltage_view(tensor(pack["physical"],idx,device),
                                    tensor(pack["point_mask"],idx,device), mode=mode)
        keys = ("reference_summary",) if mode == "full" else (*GEOMETRY,*SUPERVISION)
        length = len(view["reference_summary"])
        append_batch(storage, {k:view[k] for k in keys}, start, length, n)
        if record_mask is not None:
            record_mask[start:start+length].copy_(view["held_voltage_mask"].cpu())
    return storage, record_mask


@torch.no_grad()
def cache_local(pack, base, device, held=None):
    n = len(pack["ids"])
    storage = {}
    local_encoder = FrozenLocalEncoder(base).to(device)
    for start in range(0,n,MICRO):
        idx = slice(start,start+MICRO)
        local, valid = local_encoder(tensor(pack["raw"],idx,device), tensor(pack["point_mask"],idx,device),
                                    None if held is None else held[idx].to(device))
        if not torch.isfinite(local).all():
            raise ValueError("Frozen local encoder returned a nonfinite value")
        append_batch(storage, dict(local=local, valid=valid), start,len(local),n)
    base.to("cpu")
    return storage


def data_view(source, index, device):
    return {k:v[index].to(device) for k,v in source.items()}


def geometry_view(source,index,device,voltage):
    keys = GEOMETRY if voltage else ("reference_summary",)
    view = {k:source[k][index].to(device) for k in keys}
    if voltage:
        shape = smooth_shape_basis(view["normalized_q"])
        view["shape_basis"] = torch.where(view["reference_support"][..., None], shape, 0.)
    return view


def atomic_save(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj,temporary)
    temporary.replace(path)


def atomic_archive(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)


def native(y):
    return (np.float32(.8) + np.float32(.2)*np.asarray(y,dtype=np.float32)).astype(np.float64)


def dense_native(y, records):
    return native(np.stack([np.interp(np.arange(1,5001),records,row) for row in y]))


def point_mape(encoded, pack):
    prediction = dense_native(encoded, pack["query_records"])
    truth = native(pack["target_encoded"])
    mask = pack["score_mask"]
    if not np.isfinite(prediction).all() or not mask.any():
        raise ValueError("Invalid source prediction or support")
    return float(100*np.mean(np.abs(prediction[mask]-truth[mask])/truth[mask]))


@torch.no_grad()
def predict(model, locals_, geometry, device, *, change=None):
    model.eval()
    q, a = [],[]
    for start in range(0,len(locals_["local"]),MICRO):
        ix = slice(start,start+MICRO)
        out = model(**data_view(locals_,ix,device), geometry=geometry_view(geometry,ix,device,False),
                    cutoff=100, change=change)
        q.append(out["queries"].cpu().numpy())
        a.append(out["anchor"].cpu().numpy())
    return np.concatenate(q),np.concatenate(a)


def supervision_loss(output, y, mask, a, a_mask, q_den, a_den):
    q_loss = (torch.where(mask, output["queries"], 0.) - y).square().sum()/max(q_den,1)
    a_loss = (torch.where(a_mask, output["anchor"], 0.) - a).square().sum()/max(a_den,1)
    return q_loss + a_loss


def batches(n, seed, start):
    # Original FAIR order, including the shorter final batch of each epoch.
    chunks = (n+BATCH-1)//BATCH
    epoch, position = divmod(start,chunks)
    while True:
        order = np.random.default_rng(np.random.SeedSequence([seed,epoch,20261030])).permutation(n)
        for pos in range(position,chunks):
            yield order[pos*BATCH:(pos+1)*BATCH]
        epoch, position = epoch+1,0


def objective(model, local, geo, batch, data, cutoff, device):
    target = data["query_targets"][batch]
    support = data["query_loss_mask"][batch]
    anchors = data["anchor_targets"][batch]
    anchor_mask = data["anchor_mask"][batch]
    aux_ix = CUTOFFS.index(cutoff)
    qden = int(support.sum())
    aden = anchor_mask.sum(0)
    voltage = model.arm != "Direct"
    vden = int(geo["voltage_loss_mask"][batch].sum()) if voltage else 0
    parts = torch.zeros(4, device=device)
    for start in range(0,len(batch),MICRO):
        part = slice(start,start+MICRO)
        idx = batch[part]
        common = data_view(local,idx,device)
        g = geometry_view(geo,idx,device,voltage)
        main = model(**common, geometry=g, cutoff=100, voltage=voltage)
        aux = model(**common, geometry=g, cutoff=cutoff, voltage=False)
        y, m = tensor(target,part,device),tensor(support,part,device)
        a, am = tensor(anchors,part,device),tensor(anchor_mask,part,device)
        main_loss = supervision_loss(main,y,m,a[:,3],am[:,3],qden,int(aden[3]))
        aux_loss = supervision_loss(aux,y,m,a[:,aux_ix],am[:,aux_ix],qden,int(aden[aux_ix]))
        vloss, reg = main_loss.new_zeros(()),main_loss.new_zeros(())
        if voltage:
            mask = geo["voltage_loss_mask"][idx].to(device)
            expected = torch.where(mask,geo["voltage_target"][idx].to(device),0.)
            predicted = torch.where(mask,main["voltage"],0.)
            vloss = ((expected-predicted)/VOLTAGE_SCALE).square().sum()/max(vden,1)
            reg = main["regularity"].sum()/len(batch)
        loss = main_loss+.25*aux_loss+VOLTAGE_WEIGHT*vloss+REGULARITY_WEIGHT*reg
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        loss.backward()
        parts += torch.stack((main_loss,aux_loss,vloss,reg)).detach()
    return parts.cpu().tolist(), (qden, aden.tolist(), vden)


@torch.no_grad()
def source_voltage(model, locals_, geom, device):
    total, absolute, count = 0.,0.,0
    model.eval()
    for start in range(0,len(locals_["local"]),MICRO):
        ix = slice(start,start+MICRO)
        g = geometry_view(geom,ix,device,True)
        out = model(**data_view(locals_,ix,device),geometry=g,cutoff=100,voltage=True)
        mask = geom["voltage_loss_mask"][ix].to(device)
        err = out["voltage"][mask]-geom["voltage_target"][ix].to(device)[mask]
        absolute += err.double().abs().sum().item()
        total += err.double().square().sum().item()
        count += err.numel()
    return dict(valid_points=count, MAE_mV=1000*absolute/count if count else None,
                RMSE_mV=1000*math.sqrt(total/count) if count else None)


def fit(unit, base, train, val, local_train, local_val, local_val_masked, geo_train, geo_val,
        geo_val_masked, lock, device):
    path = FITS/unit["name"]
    path.mkdir(parents=True, exist_ok=True)
    receipt = path/"fit.json"
    if receipt.exists():
        previous = read(receipt)
        if previous["lock_sha256"] != sha(LOCK) or sha(path/"selected.pt") != previous["selected_checkpoint_sha256"]:
            raise ValueError(f"Recorded source fit identity differs: {unit['name']}")
        return previous
    seed, arm = unit["seed"],unit["arm"]
    torch.manual_seed(seed)
    network = VoltageStateMamba(base,arm,seed).to(device)
    count = sum(p.numel() for p in network.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(network.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    steps = lock["max_steps"]
    best_score, best_update, intervals = float("inf"), 0, []
    start, seen, v_seen, time_offset = 0,0,0,0.
    if (path/"resume.pt").exists():
        saved = torch.load(path/"resume.pt", map_location=device, weights_only=True)
        if saved["lock_sha256"] != sha(LOCK):
            raise ValueError("Resume does not belong to the source lock")
        network.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"].cpu())
        if device.type=="cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"].cpu(),device)
        start, seen, v_seen = (saved[k] for k in ("update","samples","voltage_points"))
        best_score,best_update,intervals,time_offset = (saved[k] for k in ("best_score","best_update","intervals","train_seconds"))
    order = batches(len(train["ids"]),seed,start)
    began = time.perf_counter()
    metrics = np.zeros(4)
    for update in range(start+1,steps+1):
        network.train()
        optimizer.zero_grad(set_to_none=True)
        idx = next(order)
        part, (_,_,vden) = objective(network,local_train,geo_train,idx,train,CUTOFFS[(update-1)%3],device)
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        seen += len(idx)
        v_seen += vden
        metrics += part
        if update%VALIDATE_EVERY and update != steps:
            continue
        mape = point_mape(predict(network,local_val,geo_val,device)[0],val)
        if mape < best_score-SOURCE_TIE:
            best_score,best_update = mape,update
            atomic_save(path/"selected.pt", dict(model=network.state_dict(), update=update))
        seconds = time_offset+time.perf_counter()-began
        intervals.append(dict(update=update, source_native_point_MAPE=mape, samples=seen,
                              last_gradient_norm=float(norm), mean_loss_terms=(metrics/VALIDATE_EVERY).tolist(),
                              seconds=seconds))
        metrics.fill(0)
        write(path/"history.json",intervals)
        atomic_save(path/"resume.pt",dict(lock_sha256=sha(LOCK), update=update, samples=seen,
            voltage_points=v_seen,best_score=best_score,best_update=best_update,intervals=intervals,
            model=network.state_dict(),optimizer=optimizer.state_dict(),cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,train_seconds=seconds))
        print("SOURCE",unit["name"],update,"MAPE",round(mape,6),"seconds",round(seconds,2),flush=True)
    selected = torch.load(path/"selected.pt",map_location=device,weights_only=True)
    network.load_state_dict(selected["model"])
    q, a = predict(network,local_val,geo_val,device)
    replay = point_mape(q,val)
    if (selected["update"] != best_update or abs(replay-best_score) > 1e-10):
        raise ValueError("Selected source checkpoint did not replay")
    atomic_archive(path/"source_predictions.npz",queries=q,anchor=a,ids=val["ids"])
    diagnostic = {}
    if arm != "Direct":
        diagnostic["voltage"] = source_voltage(network,local_val_masked,geo_val_masked,device)
        for name, subset in (("shape",slice(0,4)),("response",slice(4,6))):
            def remove(last, trend):
                a,b = last.clone(),trend.clone()
                a[:,subset],b[:,subset] = 0.,0.
                return a,b
            changed,_ = predict(network,local_val,geo_val,device,change=remove)
            diagnostic[name] = dict(mean_abs_query_change_native=float(.2*np.mean(np.abs(q-changed))),
                                    source_native_point_MAPE=point_mape(changed,val))
    result = dict(status="COMPLETE",unit=unit,lock_sha256=sha(LOCK),steps=steps,samples=seen,
        train_seconds=intervals[-1]["seconds"],voltage_targets_seen=v_seen,parameters_trainable=count,
        selected_checkpoint_sha256=sha(path/"selected.pt"),best_update=best_update,source_native_point_MAPE=replay,
        source_predictions_sha256=sha(path/"source_predictions.npz"), diagnostics=diagnostic)
    write(receipt,result)
    return result


def fold_state(fold,device):
    roles = {role:load_role(fold,role) for role in ("train","val")}
    geo_train, held_train = cache_geometry(roles["train"],device,"train_blocks")
    geo_val, _ = cache_geometry(roles["val"],device,"full")
    geo_val_masked, held_val = cache_geometry(roles["val"],device,"evaluation_blocks")
    return roles,geo_train,held_train,geo_val,geo_val_masked,held_val


def acceptance(device, build):
    roles = {role:load_role(FOLDS[0],role) for role in ("train","val")}
    base, identity = authenticated_base(FOLDS[0],SEEDS[0],roles,build)
    pack = roles["train"]
    pack = {k:(v[:BATCH] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(pack["ids"]) else v)
            for k,v in pack.items()}
    began = time.perf_counter()
    geo, held = cache_geometry(pack,device,"train_blocks")
    local = cache_local(pack,base,device,held)
    result = {}
    for arm in ARMS:
        model = VoltageStateMamba(base,arm,SEEDS[0]).to(device)
        model.train()
        started = time.perf_counter()
        parts, counts = objective(model,local,geo,np.arange(BATCH),pack,60,device)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not norm.isfinite() or norm <= 0:
            raise ValueError("Live source objective lacks finite gradient")
        if not any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in model.condition_blocks.parameters()):
            raise ValueError("The common record Mamba did not receive a training gradient")
        result[arm] = dict(objective_and_backward_seconds=time.perf_counter()-started,
                         losses=parts,support=counts,gradient_norm=float(norm))
    receipt = dict(status="PASS",source_cells=len(pack["ids"]),updates=0,
        masked_points=int(geo["voltage_loss_mask"].sum()),frontend=identity, arms=result,
        wall_seconds=time.perf_counter()-began,arm_notes="inference and backward only, no optimizer")
    write(RESEARCH/"ENGINEERING_ACCEPTANCE.json",receipt)
    print(receipt,flush=True)


def prepare(steps,device,build,external):
    if steps<=0 or steps%VALIDATE_EVERY:
        raise ValueError("Pilot budget must contain complete 100-step source validations")
    frontends, identities = {}, {}
    for fold in FOLDS:
        roles = {role:load_role(fold,role,include_physical=False) for role in ("train","val")}
        identities[fold] = {role:obj["identity"] for role,obj in roles.items()}
        for seed in SEEDS:
            _, identity = authenticated_base(fold,seed,roles,build)
            frontends[f"{fold}/{seed}"] = identity
    code = {p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    implementation = ROOT/"research/voltage_state_mamba/IMPLEMENTATION_ACCEPTANCE.json"
    if read(implementation)["status"] != "PASS":
        raise ValueError("Independent state path acceptance is required")
    spec=dict(title=TAG,units=unit_list(),max_steps=steps, frontends=frontends, data=identities,code=code,
              external_code_sha256=external, cutoffs=list(CUTOFFS), effective_batch=BATCH, microbatch=MICRO,
              optimizer="AdamW lr=3e-4 wd=.01 betas=(.9,.999) eps=1e-8, clip=1, FP32",
              source_selection="native point MAPE; validation every 100; first valid best; no update 0",
              aux_weight=.25, voltage_weight=VOLTAGE_WEIGHT, voltage_scale=VOLTAGE_SCALE,
              regularity_weight=REGULARITY_WEIGHT,source_only_until_all_fits_sealed=True,
              engineering_acceptance_sha256=sha(RESEARCH/"ENGINEERING_ACCEPTANCE.json"),
              mechanism_acceptance_sha256=sha(implementation),
              runtime=dict(torch=str(torch.__version__),device=str(device),
                           GPU=torch.cuda.get_device_name(device) if device.type=="cuda" else None))
    if LOCK.exists() and read(LOCK) != spec:
        raise ValueError("Source execution lock differs")
    if not LOCK.exists():
        write(LOCK,spec)
    return spec


def checked_lock(external):
    lock = read(LOCK)
    if lock["units"] != unit_list() or lock["external_code_sha256"] != external:
        raise ValueError("Source protocol identity changed")
    if any(sha(Path(__file__).parent/k) != digest for k,digest in lock["code"].items()):
        raise ValueError("Source code changed after the execution lock")
    return lock


def run_source(lock, device, build):
    for fold in FOLDS:
        if all((FITS/u["name"]/"fit.json").exists() for u in unit_list((fold,))):
            continue
        roles,gtrain,htrain,gval,gv_masked,hval = fold_state(fold,device)
        if lock["data"][fold] != {role:obj["identity"] for role,obj in roles.items()}:
            raise ValueError("Frozen training or validation roles differ from the lock")
        for seed in SEEDS:
            base, identity = authenticated_base(fold,seed,roles,build)
            if lock["frontends"][f"{fold}/{seed}"] != identity:
                raise ValueError("Historical encoder identity changed")
            ltrain = cache_local(roles["train"],base,device,htrain)
            lval = cache_local(roles["val"],base,device)
            lv_masked = cache_local(roles["val"],base,device,hval)
            token_path = PRIVATE/"tokens"/f"{fold}__{seed}.npz"
            atomic_archive(token_path,train=ltrain["local"].numpy(),train_mask=ltrain["valid"].numpy(),
                           val=lval["local"].numpy(),val_mask=lval["valid"].numpy(),
                           val_masked=lv_masked["local"].numpy(),val_masked_mask=lv_masked["valid"].numpy())
            write(token_path.with_suffix(".json"),dict(sha256=sha(token_path),lock_sha256=sha(LOCK),frontend=identity))
            for unit in (u for u in unit_list((fold,)) if u["seed"]==seed):
                fit(unit,base,roles["train"],roles["val"],ltrain,lval,lv_masked,gtrain,gval,gv_masked,lock,device)
            del base,ltrain,lval,lv_masked
            if device.type=="cuda":
                torch.cuda.empty_cache()
        del roles,gtrain,htrain,gval,gv_masked,hval
        gc.collect()
    selected={}
    for unit in lock["units"]:
        path=FITS/unit["name"]
        selected[unit["name"]]=dict(checkpoint_sha256=sha(path/"selected.pt"),fit_receipt_sha256=sha(path/"fit.json"))
    version=dict(status="ALL_SOURCE_SELECTED",lock_sha256=sha(LOCK),selected=selected)
    verify_source_seal(version,LOCK,FITS)
    if SEAL.exists() and read(SEAL)!=version:
        raise ValueError("Source seal changed")
    if not SEAL.exists():
        write(SEAL,version)
    print("ALL_SOURCE_SELECTED",len(selected),flush=True)


def targets(lock,device,build):
    verify_source_seal(SEAL,LOCK,FITS)
    for fold in FOLDS:
        roles={role:load_role(fold,role,include_physical=False) for role in ("train","val")}
        target=load_role(fold,"test",source_seal=SEAL,lock_path=LOCK,fits_dir=FITS)
        geometry,_=cache_geometry(target,device,"full")
        for seed in SEEDS:
            base,_=authenticated_base(fold,seed,roles,build)
            local=cache_local(target,base,device)
            for unit in (u for u in lock["units"] if u["seed"]==seed and u["fold"]==fold):
                checkpoint=FITS/unit["name"]/"selected.pt"
                model=VoltageStateMamba(base,unit["arm"],seed).to(device)
                model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)["model"])
                q,a=predict(model,local,geometry,device)
                path=PRIVATE/"predictions"/f"{unit['name']}.npz"
                fields=("ids","domains","query_records","target_encoded","score_mask","anchor_label_encoded","anchor_capacity_state")
                atomic_archive(path,**{k:target[k] for k in fields},prediction_encoded=q,anchor_encoded=a)
                write(path.with_suffix(".json"),dict(archive_sha256=sha(path),lock_sha256=sha(LOCK),
                                                    selected_checkpoint_sha256=sha(checkpoint)))
            del base,local
        del roles,target,geometry
        gc.collect()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("check","lock","source","target","all"))
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(args.device)
    build,external=dependencies()
    if args.phase=="check":
        acceptance(device,build)
        return
    if args.phase=="lock":
        prepare(args.steps,device,build,external)
        return
    lock=checked_lock(external)
    if args.phase in ("source","all"):
        run_source(lock,device,build)
    if args.phase in ("target","all"):
        targets(lock,device,build)
        from .summarize import summarize
        summarize(LOCK,SEAL,PRIVATE,PUBLIC)


if __name__=="__main__":
    main()
