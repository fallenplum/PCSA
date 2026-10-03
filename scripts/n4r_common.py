from __future__ import annotations

import csv, hashlib, json, math, sys, time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json, sha256, write_json
from src.models.n1_history_query import interpolate_queries
from src.models.n4_readout import build_n4_model
from src.models.n4_readout.residual_adapter import ZeroInitResidualAdapter

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEED = 2024
SIDE_MODULE_SEED = 3411
CONTEXT, HORIZON, QUERY_COUNT = 100, 5000, 128
CHECKPOINT_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper/results/n1a_input_attribution/N1A-V4_SOH_RAW"
LOCKED_C0 = {"HUST": 1.6144737415, "ISU_ILCC": 1.7581679045, "RWTH": 2.0789035043, "MATR": 1.8576988222}

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys=[]
    for row in rows:
        for k in row:
            if k not in keys: keys.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def config() -> dict[str, Any]: return read_json(ROOT / "configs/N4R_AUDIT_LOCK.json")

def make_loaders(fold: str):
    corpus, data, split_path = n1a.n1.fold_data(fold)
    split=data["split"].astype(str); tr=np.flatnonzero(split=="train"); va=np.flatnonzero(split=="val")
    stats=n1a.n1.fit_stats(data,tr)
    train_ds=n1a.AttributionDataset(data,tr,stats,"N1A-V4_SOH_RAW")
    val_ds=n1a.AttributionDataset(data,va,stats,"N1A-V4_SOH_RAW")
    g=torch.Generator().manual_seed(SEED)
    from torch.utils.data import DataLoader
    return corpus,data,split_path,tr,va,stats,DataLoader(train_ds,batch_size=32,shuffle=True,num_workers=0,generator=g),DataLoader(train_ds,batch_size=32,shuffle=False,num_workers=0),DataLoader(val_ds,batch_size=32,shuffle=False,num_workers=0)

def new_model(variant: str, cfg: dict[str, Any], device: torch.device, *, base_seed: int | None = None, core_state: dict[str, torch.Tensor] | None = None):
    if base_seed is not None: set_seed(base_seed)
    model=build_n4_model(variant,cfg).to(device)
    if core_state is not None:
        model.core.load_state_dict(core_state, strict=True)
    return model

def load_checkpoint(variant: str, fold: str, cfg: dict[str, Any], device: torch.device):
    checkpoint=CHECKPOINT_ROOT/fold/f"seed{SEED}"/"best_model.pt"
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    model=new_model(variant,cfg,device,base_seed=SIDE_MODULE_SEED)
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.core.load_state_dict(state,strict=True); model.to(device)
    return model,checkpoint,state

def core_state(model: nn.Module) -> dict[str, torch.Tensor]:
    prefixes=("cycle_encoder.","position","history_blocks.","history_norm.","direct_head.")
    return {k:v.detach().cpu().clone() for k,v in model.core.state_dict().items() if k.startswith(prefixes)}

def full_core_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k:v.detach().cpu().clone() for k,v in model.core.state_dict().items()}

def core_hash(model: nn.Module) -> str:
    h=hashlib.sha256()
    for k,v in sorted(core_state(model).items()): h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()

def state_hash(state: dict[str, torch.Tensor]) -> str:
    h=hashlib.sha256()
    for k,v in sorted(state.items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def move(batch: dict[str, Any], device: torch.device): return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}
def masked_mse(pred,target,mask):
    w=mask.to(pred.dtype); return ((pred-target).square()*w).sum()/w.sum().clamp_min(1.0)

def evaluate(model: nn.Module, loader, device: torch.device, collect: bool=False):
    model.eval(); rows=[]; batches=[]
    with torch.no_grad():
        for raw in loader:
            b=move(raw,device); o=model(b["curves"],b["physical"],b["cycle_mask"])
            full=interpolate_queries(o.trajectory_queries.float(),model.query_positions.float(),HORIZON)
            rows.extend(n1a.n1.metric_rows(full.cpu().numpy(),b["target"].cpu().numpy(),b["target_mask"].cpu().numpy(),b["battery_id"],b["dataset"]))
            if collect:
                batches.append({"history":o.history.float().cpu().numpy(),"s_global":o.s_global.float().cpu().numpy(),"residual":o.residual.float().cpu().numpy(),"readout":o.readout.float().cpu().numpy(),"target":b["target"].float().cpu().numpy(),"target_mask":b["target_mask"].bool().cpu().numpy(),"prediction":full.cpu().numpy(),"battery_id":[str(x) for x in b["battery_id"]],"dataset":[str(x) for x in b["dataset"]]})
    ds=sorted({r["dataset"] for r in rows}); dm=[np.mean([r["mape_percent"] for r in rows if r["dataset"]==d]) for d in ds]
    metric={"battery_count":len(rows),"dataset_count":len(dm),"dataset_macro_mape_percent":float(np.mean(dm)),"battery_macro_mape_percent":float(np.mean([r["mape_percent"] for r in rows])),"mae":float(np.mean([r["mae"] for r in rows])),"rmse":float(np.mean([r["rmse"] for r in rows])),"tau50_mape_percent":float(np.nanmean([r["tau50_mape_percent"] for r in rows])),"tau100_mape_percent":float(np.nanmean([r["tau100_mape_percent"] for r in rows])),"tau200_mape_percent":float(np.nanmean([r["tau200_mape_percent"] for r in rows]))}
    if not collect: return rows,metric,None
    packed={k:np.concatenate([x[k] for x in batches],axis=0) for k in ("history","s_global","residual","readout","target","target_mask","prediction")}
    packed["battery_id"]=np.asarray(sum((x["battery_id"] for x in batches),[])); packed["dataset"]=np.asarray(sum((x["dataset"] for x in batches),[]))
    return rows,metric,packed

def save_eval(root: Path, rows, metric, packed) -> None:
    root.mkdir(parents=True,exist_ok=True); write_csv(root/"validation_per_battery.csv",rows); write_json(root/"validation_metrics.json",metric)
    n1a.save_horizon_and_trajectory(root,rows,{k:packed[k] for k in ("target","prediction","target_mask","battery_id","dataset")})

def active_parameters(model):
    return int(sum(p.numel() for n,p in model.named_parameters() if n.startswith(("core.cycle_encoder","core.position","core.history_blocks","core.history_norm","core.direct_head","adapter"))))
def trainable_parameters(model): return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
def total_parameters(model): return int(sum(p.numel() for p in model.parameters()))

def drift(before: dict[str,torch.Tensor], after: dict[str,torch.Tensor]):
    out={}
    groups=(("cycle_encoder","cycle_encoder."),("position","position"),("Transformer","history_blocks."),("history_norm","history_norm."),("direct_head","direct_head."))
    for label,prefix in groups:
        num=den=0.0
        for k,v in before.items():
            if k.startswith(prefix):
                d=(after[k].float()-v.float()).norm().item(); num+=d*d; den+=v.float().norm().item()**2
        out[label]=float(math.sqrt(num)/(math.sqrt(den)+1e-12))
    return out

def adapter_stats(packed, variant, fold):
    g=packed["s_global"]; r=packed["residual"]; gn=np.linalg.norm(g,axis=1); rn=np.linalg.norm(r,axis=1)
    ratio=rn/np.maximum(gn,1e-12); cos=np.sum(g*r,axis=1)/np.maximum(gn*rn,1e-12)
    return [{"variant":variant,"fold":fold,"battery_id":str(b),"dataset":str(d),"s_global_norm":float(a),"residual_norm":float(bn),"residual_ratio":float(c),"cosine_global_residual":float(e)} for b,d,a,bn,c,e in zip(packed["battery_id"],packed["dataset"],gn,rn,ratio,cos)]

def param_account(model, optimizer_count=None):
    total=total_parameters(model); train=trainable_parameters(model); active=active_parameters(model)
    return {"total_instantiated_parameters":total,"active_forward_path_parameters":active,"trainable_parameters":train,"frozen_parameters":total-train,"optimizer_parameter_count":train if optimizer_count is None else optimizer_count}

def train_cell(model, fold, cell, out_root, loaders, device, cfg, train_only_adapter=False, *, trace_protocol=False, save_checkpoint=False):
    _,_,_,_,_,_,train_loader,_,val_loader=loaders
    # Each paired cell receives the identical epoch-1 order and dropout RNG.
    train_loader.generator.manual_seed(SEED)
    set_seed(SEED)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    if train_only_adapter:
        for n,p in model.named_parameters(): p.requires_grad=n.startswith("adapter.")
    else:
        for p in model.parameters(): p.requires_grad=True
    opt_params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(opt_params,lr=3e-4,weight_decay=1e-4)
    qidx=torch.from_numpy(np.rint(np.linspace(CONTEXT,HORIZON-1,QUERY_COUNT)).astype(np.int64)).long().to(device)
    max_epochs,patience_limit=40,10; best=math.inf; best_epoch=-1; wait=0; best_state=None; histories=[]; start=time.time()
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    protocol_trace = {"initial_full_core_state_hash": state_hash(full_core_state(model)), "new_optimizer_state_entries": len(optimizer.state), "train_rng_cpu_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(), "train_rng_cuda_sha256": hashlib.sha256(torch.cuda.get_rng_state(device).cpu().numpy().tobytes()).hexdigest() if device.type == "cuda" else None, "loader_generator_sha256": hashlib.sha256(train_loader.generator.get_state().numpy().tobytes()).hexdigest(), "epoch_orders": []} if trace_protocol else None
    for epoch in range(1,max_epochs+1):
        model.train(); loss_sum=0.0
        epoch_batteries = [] if trace_protocol else None
        for raw in train_loader:
            if trace_protocol: epoch_batteries.extend(str(value) for value in raw["battery_id"])
            b=move(raw,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                o=model(b["curves"],b["physical"],b["cycle_mask"]); loss=masked_mse(o.trajectory_queries,b["target"][:,qidx],b["target_mask"][:,qidx])
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(opt_params,1.0); scaler.step(optimizer); scaler.update(); loss_sum+=float(loss.detach())
        _,vm,_=evaluate(model,val_loader,device,collect=False); cur=vm["dataset_macro_mape_percent"]
        histories.append({"cell":cell,"fold":fold,"epoch":epoch,"train_loss":loss_sum/max(len(train_loader),1),**vm}); print(json.dumps({"cell":cell,"fold":fold,"epoch":epoch,"val_mape":cur,"best_epoch":best_epoch},ensure_ascii=False),flush=True)
        if trace_protocol: protocol_trace["epoch_orders"].append({"epoch": epoch, "battery_count": len(epoch_batteries), "battery_order_sha256": hashlib.sha256(json.dumps(epoch_batteries, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()})
        if cur<best: best=cur; best_epoch=epoch; wait=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: wait+=1
        if wait>=patience_limit: break
    if best_state is None: raise RuntimeError(f"no best state {cell}/{fold}")
    model.load_state_dict(best_state,strict=True); rows,metric,packed=evaluate(model,val_loader,device,collect=True)
    root=out_root/cell/fold/f"seed{SEED}"; save_eval(root,rows,metric,packed); write_csv(root/"training_history.csv",histories)
    account=param_account(model,sum(p.numel() for p in opt_params)); manifest={"status":"COMPLETE","cell":cell,"fold":fold,"seed":SEED,"best_epoch":best_epoch,"epochs_ran":len(histories),"best_validation_dataset_macro_mape_percent":best,"wall_time_seconds":time.time()-start,"peak_vram_mb":int(torch.cuda.max_memory_allocated(device)/(1024**2)) if device.type=="cuda" else None,"outer_test_accessed":False,**account,"core_hash_final":core_hash(model),"initial_train_rng_seed":SEED,"loader_generator_seed":SEED,"optimizer_ids_only_trainable":all(p.requires_grad for group in optimizer.param_groups for p in group["params"]),"corpus_sha256":sha256(loaders[0]),"split_sha256":sha256(loaders[2]),"config_sha256":sha256(ROOT/"configs/N4R_AUDIT_LOCK.json"),"source_train_count":len(loaders[3]),"source_val_count":len(loaders[4]),"hyperparameters":{k:cfg[k] for k in ("learning_rate","weight_decay","epochs","patience","batch_size","gradient_clip_norm")}}
    write_json(root/"run_manifest.json",manifest)
    if trace_protocol: write_json(root/"protocol_trace.json", protocol_trace)
    if save_checkpoint: torch.save(full_core_state(model), root/"best_model.pt")
    return {"cell":cell,"fold":fold,"seed":SEED,"status":"COMPLETE",**metric,"best_epoch":best_epoch,"epochs_ran":len(histories),"wall_time_seconds":manifest["wall_time_seconds"],"peak_vram_mb":manifest["peak_vram_mb"],**account,"run_root":str(root.relative_to(ROOT)).replace("\\","/")},packed,manifest,full_core_state(model)
