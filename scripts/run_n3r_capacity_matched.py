"""Single-seed N3R capacity-matched multiscale development experiment."""
from __future__ import annotations
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import run_n3_backbone_screen as base
from src.models.n3_history import build_n3_model
from src.models.n1_history_query import interpolate_queries

ROOT=Path(__file__).resolve().parents[1]
VARIANT="N3R-H2R_CAPACITY_MATCHED"; SEED=2024; FOLDS=("HUST","ISU_ILCC","RWTH","MATR")

def train_fold(fold: str, device: torch.device, epochs: int) -> dict:
    corpus,data,split_path=base.n1a.n1.fold_data(fold); split=data["split"].astype(str)
    train_idx=np.flatnonzero(split=="train"); val_idx=np.flatnonzero(split=="val"); stats=base.n1a.n1.fit_stats(data,train_idx)
    train_ds=base.dataset_for(data,train_idx,stats); val_ds=base.dataset_for(data,val_idx,stats)
    train_loader=DataLoader(train_ds,batch_size=32,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED))
    val_loader=DataLoader(val_ds,batch_size=32,shuffle=False,num_workers=0)
    train_eval=DataLoader(train_ds,batch_size=32,shuffle=False,num_workers=0)
    base.set_seed(SEED); config=base.LOCK; model=build_n3_model(VARIANT,config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    root=ROOT/"results/n3r_dev"/VARIANT/fold/f"seed{SEED}"; root.mkdir(parents=True,exist_ok=True)
    total=sum(p.numel() for p in model.parameters()); hist=sum(p.numel() for n,p in model.named_parameters() if n.startswith("multiscale") or n.startswith("position"))
    manifest={"status":"running","variant":VARIANT,"fold":fold,"seed":SEED,"corpus_sha256":base.sha256(corpus),"split_sha256":base.sha256(split_path),"config_sha256":base.sha256(ROOT/"configs/N3_BACKBONE_LOCK.json"),"outer_test_accessed":False,"total_instantiated_parameters":total,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"active_forward_path_parameters":total,"history_backbone_parameters":hist,"device":str(device),"started_at":time.time()}
    base.write_json(root/"run_manifest.json",manifest); best=math.inf; best_epoch=-1; wait=0; history=[]; best_path=root/"best_model.pt"; started=time.time()
    query_idx=torch.from_numpy(np.rint(np.linspace(base.CONTEXT,base.HORIZON-1,base.QCOUNT)).astype(np.int64)).long().to(device)
    for epoch in range(1,epochs+1):
        model.train(); loss_sum=0.0
        for raw in train_loader:
            batch=base.move(raw,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                out=model(batch["curves"],batch["physical"],batch["cycle_mask"]); loss=base.masked_mse(out.trajectory_queries,batch["target"][:,query_idx],batch["target_mask"][:,query_idx])
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(optimizer); scaler.update(); loss_sum+=float(loss.detach())
        _,metric,_=base.evaluate(model,val_loader,device,False); current=metric["dataset_macro_mape_percent"]; history.append({"epoch":epoch,"train_loss":loss_sum/max(len(train_loader),1),**metric})
        if current<best: best=current; best_epoch=epoch; wait=0; torch.save(model.state_dict(),best_path)
        else: wait+=1
        print(json.dumps({"fold":fold,"epoch":epoch,"val_mape":current,"best_epoch":best_epoch}),flush=True)
        if wait>=10: break
    base.write_csv(root/"training_history.csv",history); model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True)); val_rows,metric,val_batches=base.evaluate(model,val_loader,device,True); train_rows,_,train_batches=base.evaluate(model,train_eval,device,True)
    base.write_csv(root/"validation_per_battery.csv",val_rows); base.write_json(root/"validation_metrics.json",metric); base.n1a.save_horizon_and_trajectory(root,val_rows,base.pack_repr(val_batches))
    payload={**{("train_"+k):v for k,v in base.pack_repr(train_batches).items()},**{("val_"+k):v for k,v in base.pack_repr(val_batches).items()}}; base.save_repr(root/"latent_representation.npz",payload)
    diag=model.multiscale.last_diagnostics; base.write_json(root/"capacity_matched_diagnostics.json",{k:(v.tolist() if torch.is_tensor(v) and v.ndim else float(v)) for k,v in diag.items()})
    manifest.update({"status":"complete","best_epoch":best_epoch,"epochs_ran":len(history),"best_validation_dataset_macro_mape_percent":best,"finished_at":time.time(),"wall_time_seconds":time.time()-started,"peak_vram_mb":int(torch.cuda.max_memory_allocated(device)/(1024**2)) if device.type=="cuda" else None}); base.write_json(root/"run_manifest.json",manifest)
    return {"variant":VARIANT,"fold":fold,"seed":SEED,"status":"COMPLETE",**metric,"best_epoch":best_epoch,"epochs_ran":len(history),"wall_time_seconds":manifest["wall_time_seconds"],"peak_vram_mb":manifest["peak_vram_mb"],"total_instantiated_parameters":total,"trainable_parameters":manifest["trainable_parameters"],"active_forward_path_parameters":total,"history_backbone_parameters":hist,"outer_test_accessed":False,"run_root":str(root.relative_to(ROOT)).replace('\\','/')}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--aggregate-only',action='store_true'); args=ap.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=[]
    if args.aggregate_only:
        for fold in FOLDS:
            root=ROOT/"results/n3r_dev"/VARIANT/fold/f"seed{SEED}"; manifest=base.read_json(root/"run_manifest.json"); metric=base.read_json(root/"validation_metrics.json")
            rows.append({"variant":VARIANT,"fold":fold,"seed":SEED,"status":"COMPLETE",**metric,"best_epoch":manifest["best_epoch"],"epochs_ran":manifest["epochs_ran"],"wall_time_seconds":manifest["wall_time_seconds"],"peak_vram_mb":manifest["peak_vram_mb"],"total_instantiated_parameters":manifest["total_instantiated_parameters"],"trainable_parameters":manifest["trainable_parameters"],"active_forward_path_parameters":manifest["active_forward_path_parameters"],"history_backbone_parameters":manifest["history_backbone_parameters"],"outer_test_accessed":False,"run_root":str(root.relative_to(ROOT)).replace('\\','/')})
    else:
        for fold in FOLDS: rows.append(train_fold(fold,device,args.epochs))
    root=ROOT/"results/n3r_dev"; base.write_csv(root/"summary.csv",rows)
    pb=[]
    for r in rows:
        with (ROOT/r["run_root"]/"validation_per_battery.csv").open(encoding='utf-8-sig',newline='') as f:
            for x in csv.DictReader(f): pb.append({"variant":VARIANT,"fold":r["fold"],"seed":SEED,**x})
    base.write_csv(root/"per_battery.csv",pb)
    h0=list(csv.DictReader((ROOT/"results/n3_dev/summary.csv").open(encoding='utf-8-sig'))); h0={r["fold"]:float(r["dataset_macro_mape_percent"]) for r in h0 if r["variant"]=="N3-H0_TRANSFORMER"}
    gains={r["fold"]:h0[r["fold"]]-float(r["dataset_macro_mape_percent"]) for r in rows}; base.write_csv(root/"incremental_effects.csv",[{"contrast":"H0_to_H2R","left":"N3-H0_TRANSFORMER","right":VARIANT,"mean_gain_pp":float(np.mean(list(gains.values()))),"positive_folds":sum(v>0 for v in gains.values()),"fold_gains_pp":json.dumps(gains,sort_keys=True)}])
    base.write_csv(root/"parameter_efficiency.csv",[{"variant":"N3-H0_TRANSFORMER","mean_mape":float(np.mean(list(h0.values()))),"active_parameters":690784,"history_backbone_parameters":542976},{"variant":VARIANT,"mean_mape":float(np.mean([r["dataset_macro_mape_percent"] for r in rows])),"active_parameters":rows[0]["active_forward_path_parameters"],"history_backbone_parameters":rows[0]["history_backbone_parameters"]}])
    base.write_json(root/"N3R_COMPLETION.json",{"status":"COMPLETE","variant":VARIANT,"seed":SEED,"folds":list(FOLDS),"outer_test_accessed":False,"mean_mape":float(np.mean([r["dataset_macro_mape_percent"] for r in rows])),"mean_gain_h0_to_h2r_pp":float(np.mean(list(gains.values()))),"positive_folds":sum(v>0 for v in gains.values()),"history_parameter_target":{"h0":542976,"h2r":rows[0]["history_backbone_parameters"]}})
if __name__=='__main__': main()
