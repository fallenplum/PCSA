"""Run the locked single-seed N3 history-backbone screen."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json, sha256, write_json
from src.models.n1_history_query import interpolate_queries
from src.models.n3_history import build_n3_model
from src.models.n3_history.mamba2_backbone import audit_mamba_environment

LOCK = read_json(ROOT / "configs/N3_BACKBONE_LOCK.json")
FOLDS = tuple(LOCK["development_folds"])
SEED = int(LOCK["seed"])
CONTEXT = int(LOCK["context_cycles"])
HORIZON = int(LOCK["horizon"])
QCOUNT = int(LOCK["query_count"])
VARIANTS = tuple(LOCK["variants"])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def set_seed(seed: int) -> None:
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pred.dtype)
    return ((pred - target).square() * weights).sum() / weights.sum().clamp_min(1.0)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval(); rows = []; batches = []
    with torch.no_grad():
        for raw in loader:
            batch = move(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
            full = interpolate_queries(output.trajectory_queries.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1a.n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect:
                diag = getattr(model.multiscale, "last_diagnostics", {}) if getattr(model, "multiscale", None) is not None else {}
                batches.append({
                    "history": output.history.float().cpu().numpy(), "cycle_mask": batch["cycle_mask"].bool().cpu().numpy(),
                    "soh_prefix": batch["soh_prefix"].float().cpu().numpy(), "eol_index": batch["eol_index"].float().cpu().numpy(),
                    "target": batch["target"].float().cpu().numpy(), "target_mask": batch["target_mask"].bool().cpu().numpy(),
                    "prediction": full.cpu().numpy(), "battery_id": list(batch["battery_id"]), "dataset": list(batch["dataset"]),
                    "diagnostics": {k: float(v.cpu()) if torch.is_tensor(v) and v.ndim == 0 else (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in diag.items()},
                })
    dataset_means = [float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == d])) for d in sorted({r["dataset"] for r in rows})]
    metric = {
        "battery_count": len(rows), "dataset_count": len(dataset_means),
        "dataset_macro_mape_percent": float(np.mean(dataset_means)),
        "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])),
        "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows])),
    }
    for tau in (50, 100, 200): metric[f"tau{tau}_mape_percent"] = float(np.nanmean([r[f"tau{tau}_mape_percent"] for r in rows]))
    return rows, metric, batches


def pack_repr(batches: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    cat = lambda k: np.concatenate([b[k] for b in batches], axis=0)
    out = {k: cat(k) for k in ("history", "cycle_mask", "soh_prefix", "eol_index", "target", "target_mask", "prediction")}
    out["battery_id"] = np.asarray(sum((b["battery_id"] for b in batches), [])); out["dataset"] = np.asarray(sum((b["dataset"] for b in batches), []))
    return out


def save_repr(path: Path, rep: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **rep)


def dataset_for(data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray]):
    return n1a.AttributionDataset(data, indices, stats, "N1A-V4_SOH_RAW")


def copy_h0(seed: int) -> list[dict[str, Any]]:
    source_root = ROOT / "results/n1a_input_attribution/N1A-V4_SOH_RAW"
    target_root = ROOT / "results/n3_dev/N3-H0_TRANSFORMER"; rows = []
    for fold in FOLDS:
        source = source_root / fold / f"seed{seed}"; target = target_root / fold / f"seed{seed}"; target.mkdir(parents=True, exist_ok=True)
        for name in ("validation_metrics.json", "validation_per_battery.csv", "horizon_error.csv", "trajectory_example.csv", "training_history.csv"):
            if (source / name).is_file(): shutil.copy2(source / name, target / name)
        sm = read_json(source / "run_manifest.json")
        manifest = {"status":"reused","variant":"N3-H0_TRANSFORMER","fold":fold,"seed":seed,"source_run":str(source.relative_to(ROOT)).replace("\\","/"),"source_manifest_sha256":sha256(source/"run_manifest.json"),"outer_test_accessed":False}
        for key in ("total_instantiated_parameters","trainable_parameters","active_forward_path_parameters","best_epoch","epochs_ran","wall_time_seconds","peak_vram_mb"): manifest[key]=sm[key]
        write_json(target/"run_manifest.json",manifest); metric=read_json(target/"validation_metrics.json")
        rows.append({"variant":"N3-H0_TRANSFORMER","fold":fold,"seed":seed,"status":"COMPLETE",**metric,**{k:manifest[k] for k in ("best_epoch","epochs_ran","wall_time_seconds","peak_vram_mb","total_instantiated_parameters","trainable_parameters","active_forward_path_parameters")},"history_backbone_parameters":int(sum(p.numel() for name,p in build_n3_model("N3-H0_TRANSFORMER",LOCK).named_parameters() if name.startswith("history_blocks") or name.startswith("history_norm") or name.startswith("position"))),"outer_test_accessed":False,"run_root":str(target.relative_to(ROOT)).replace("\\","/")})
    return rows


def mark_h1(seed: int) -> list[dict[str, Any]]:
    root = ROOT / "results/n3_dev/N3-H1_MAMBA2"; env = audit_mamba_environment(); rows=[]
    for fold in FOLDS:
        target=root/fold/f"seed{seed}"; target.mkdir(parents=True, exist_ok=True)
        write_json(target/"run_manifest.json", {"status":"NOT_RUN_DEPENDENCY_FAILURE","variant":"N3-H1_MAMBA2","fold":fold,"seed":seed,"outer_test_accessed":False,"mamba_environment":env})
        rows.append({"variant":"N3-H1_MAMBA2","fold":fold,"seed":seed,"status":"NOT_RUN_DEPENDENCY_FAILURE","outer_test_accessed":False,"dataset_macro_mape_percent":float("nan"),"battery_macro_mape_percent":float("nan"),"mae":float("nan"),"rmse":float("nan"),"tau50_mape_percent":float("nan"),"tau100_mape_percent":float("nan"),"tau200_mape_percent":float("nan"),"best_epoch":"","epochs_ran":"","wall_time_seconds":"","peak_vram_mb":"","total_instantiated_parameters":"","trainable_parameters":"","active_forward_path_parameters":"","history_backbone_parameters":"","run_root":str(target.relative_to(ROOT)).replace("\\","/")})
    return rows


def train_h2(fold: str, seed: int, device: torch.device, epochs: int | None = None) -> dict[str, Any]:
    corpus, data, split_path = n1a.n1.fold_data(fold); split=data["split"].astype(str); train_idx=np.flatnonzero(split=="train"); val_idx=np.flatnonzero(split=="val"); stats=n1a.n1.fit_stats(data,train_idx)
    train_ds=dataset_for(data,train_idx,stats); val_ds=dataset_for(data,val_idx,stats); gen=torch.Generator().manual_seed(seed)
    train_loader=DataLoader(train_ds,batch_size=32,shuffle=True,num_workers=0,generator=gen); val_loader=DataLoader(val_ds,batch_size=32,shuffle=False,num_workers=0); train_eval=DataLoader(train_ds,batch_size=32,shuffle=False,num_workers=0)
    config=LOCK; set_seed(seed); model=build_n3_model("N3-H2_MULTISCALE",config).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4); scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    root=ROOT/"results/n3_dev/N3-H2_MULTISCALE"/fold/f"seed{seed}"; root.mkdir(parents=True,exist_ok=True); total=sum(p.numel() for p in model.parameters()); hist=sum(p.numel() for name,p in model.named_parameters() if name.startswith("multiscale"));
    manifest={"status":"running","variant":"N3-H2_MULTISCALE","fold":fold,"seed":seed,"corpus_sha256":sha256(corpus),"split_sha256":sha256(split_path),"config_sha256":sha256(ROOT/"configs/N3_BACKBONE_LOCK.json"),"outer_test_accessed":False,"total_instantiated_parameters":int(total),"trainable_parameters":int(sum(p.numel() for p in model.parameters() if p.requires_grad)),"active_forward_path_parameters":int(total),"history_backbone_parameters":int(hist),"device":str(device),"started_at":time.time()}; write_json(root/"run_manifest.json",manifest)
    started=time.time(); best=math.inf; best_epoch=-1; patience=0; history=[]; best_path=root/"best_model.pt"; run_epochs=int(epochs or 40)
    query_idx=torch.from_numpy(np.rint(np.linspace(CONTEXT,HORIZON-1,QCOUNT)).astype(np.int64)).long().to(device)
    for epoch in range(1,run_epochs+1):
        model.train(); loss_sum=0.0
        for raw in train_loader:
            batch=move(raw,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                out=model(batch["curves"],batch["physical"],batch["cycle_mask"]); loss=masked_mse(out.trajectory_queries,batch["target"][:,query_idx],batch["target_mask"][:,query_idx])
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(optimizer); scaler.update(); loss_sum+=float(loss.detach())
        _,metric,_=evaluate(model,val_loader,device,False); current=metric["dataset_macro_mape_percent"]; history.append({"epoch":epoch,"train_loss":loss_sum/max(len(train_loader),1),**metric})
        if current<best: best=current; best_epoch=epoch; patience=0; torch.save(model.state_dict(),best_path)
        else: patience+=1
        print(json.dumps({"fold":fold,"variant":"N3-H2_MULTISCALE","epoch":epoch,"val_dataset_macro_mape_percent":current,"best_epoch":best_epoch}),flush=True)
        if patience>=10: break
    write_csv(root/"training_history.csv",history); model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True)); val_rows,metric,vr=evaluate(model,val_loader,device,True); write_csv(root/"validation_per_battery.csv",val_rows); write_json(root/"validation_metrics.json",metric); n1a.save_horizon_and_trajectory(root,val_rows,pack_repr(vr)); _,_,tr=evaluate(model,train_eval,device,True); save_repr(root/"latent_representation.npz",{**{("train_"+k):v for k,v in pack_repr(tr).items()},**{("val_"+k):v for k,v in pack_repr(vr).items()}})
    diag=model.multiscale.last_diagnostics; write_json(root/"multiscale_diagnostics.json",{k:(v.tolist() if torch.is_tensor(v) and v.ndim else float(v)) for k,v in diag.items()}); manifest.update({"status":"complete","best_epoch":best_epoch,"epochs_ran":len(history),"best_validation_dataset_macro_mape_percent":best,"finished_at":time.time(),"wall_time_seconds":time.time()-started,"peak_vram_mb":int(torch.cuda.max_memory_allocated(device)/(1024**2)) if device.type=="cuda" else None}); write_json(root/"run_manifest.json",manifest)
    return {"variant":"N3-H2_MULTISCALE","fold":fold,"seed":seed,"status":"COMPLETE",**metric,"best_epoch":best_epoch,"epochs_ran":len(history),"wall_time_seconds":manifest["wall_time_seconds"],"peak_vram_mb":manifest["peak_vram_mb"],"total_instantiated_parameters":int(total),"trainable_parameters":manifest["trainable_parameters"],"active_forward_path_parameters":int(total),"history_backbone_parameters":int(hist),"outer_test_accessed":False,"run_root":str(root.relative_to(ROOT)).replace("\\","/")}


def aggregate(rows: list[dict[str,Any]]) -> None:
    root=ROOT/"results/n3_dev"; write_csv(root/"summary.csv",rows); valid=[r for r in rows if r["status"]=="COMPLETE"]; pb=[]
    for r in valid:
        p=ROOT/r["run_root"]/"validation_per_battery.csv"
        with p.open(encoding="utf-8-sig",newline="") as h:
            for row in csv.DictReader(h): pb.append({"variant":r["variant"],"fold":r["fold"],"seed":r["seed"],**row})
    write_csv(root/"per_battery.csv",pb)
    effects=[]; h0={r["fold"]:float(r["dataset_macro_mape_percent"]) for r in valid if r["variant"]=="N3-H0_TRANSFORMER"}; h2={r["fold"]:float(r["dataset_macro_mape_percent"]) for r in valid if r["variant"]=="N3-H2_MULTISCALE"}
    vals={f:h0[f]-h2[f] for f in FOLDS}; effects.append({"contrast":"H0_to_H2","left":"N3-H0_TRANSFORMER","right":"N3-H2_MULTISCALE","mean_gain_pp":float(np.mean(list(vals.values()))),"positive_folds":int(sum(v>0 for v in vals.values())),"fold_gains_pp":json.dumps(vals,sort_keys=True)})
    effects.append({"contrast":"H0_to_H1","left":"N3-H0_TRANSFORMER","right":"N3-H1_MAMBA2","mean_gain_pp":"","positive_folds":"","fold_gains_pp":"NOT_RUN_DEPENDENCY_FAILURE"}); write_csv(root/"incremental_effects.csv",effects)
    eff=[]
    for v in ("N3-H0_TRANSFORMER","N3-H1_MAMBA2","N3-H2_MULTISCALE"):
        rs=[r for r in rows if r["variant"]==v and r["status"]=="COMPLETE"]; eff.append({"variant":v,"mean_mape":float(np.mean([r["dataset_macro_mape_percent"] for r in rs])) if rs else "","active_parameters":rs[0]["active_forward_path_parameters"] if rs else "","history_backbone_parameters":rs[0]["history_backbone_parameters"] if rs else "","wall_time_seconds_mean":float(np.mean([r["wall_time_seconds"] for r in rs])) if rs else ""})
    write_csv(root/"parameter_efficiency.csv",eff)
    write_json(root/"N3_COMPLETION.json",{"status":"COMPLETE","rows":len(rows),"variants":list(VARIANTS),"folds":list(FOLDS),"seed":SEED,"h1_status":"NOT_RUN_DEPENDENCY_FAILURE","outer_test_accessed":False,"p0_status":read_json(ROOT/"audit/N3_P0_STRUCTURAL_AUDIT.json")["status"]})


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--audit-only",action="store_true"); parser.add_argument("--aggregate-only",action="store_true"); parser.add_argument("--epochs",type=int,default=None); args=parser.parse_args(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); config=LOCK
    if args.audit_only: print(json.dumps(run_audit(device),ensure_ascii=False,indent=2)); return 0
    if args.aggregate_only: aggregate(copy_h0(SEED)+mark_h1(SEED)+[{**r} for r in []]); return 0
    rows=copy_h0(SEED)+mark_h1(SEED)
    for fold in FOLDS: set_seed(SEED); rows.append(train_h2(fold,SEED,device,args.epochs))
    aggregate(rows); print(json.dumps({"status":"COMPLETE","rows":len(rows)},ensure_ascii=False,indent=2)); return 0


def run_audit(device: torch.device) -> dict:
    config=LOCK; set_seed(SEED); corpus,data,_=n1a.n1.fold_data(FOLDS[0]); train_idx=np.flatnonzero(data["split"].astype(str)=="train"); stats=n1a.n1.fit_stats(data,train_idx); sample=dataset_for(data,train_idx[:1],stats)[0]; curves=sample["curves"].unsqueeze(0).to(device); physical=sample["physical"].unsqueeze(0).to(device); mask=torch.ones(1,100,dtype=torch.bool,device=device); set_seed(SEED); h0=build_n3_model("N3-H0_TRANSFORMER",config).to(device).eval(); set_seed(SEED); h2=build_n3_model("N3-H2_MULTISCALE",config).to(device).eval()
    with torch.no_grad(): c0=h0.cycle_encoder(curves,physical); c2=h2.cycle_encoder(curves,physical); o0=h0(curves,physical,mask); o2=h2(curves,physical,mask)
    env=audit_mamba_environment(); checks=[{"name":"cycles_1_to_100_shape","pass":list(curves.shape)==[1,100,4,300]},{"name":"physical_ce_ee_zero","pass":bool(torch.equal(physical[...,1:],torch.zeros_like(physical[...,1:])) )},{"name":"cycle_encoder_identity","pass":float((c0-c2).abs().max())<=1e-7,"max_abs_cycle_token_diff":float((c0-c2).abs().max())},{"name":"h0_shape","pass":list(o0.history.shape)==[1,100,128]},{"name":"h2_shape","pass":list(o2.history.shape)==[1,100,128]},{"name":"h2_finite","pass":bool(torch.isfinite(o2.history).all())},{"name":"h2_scale_sum_one","pass":abs(float(torch.softmax(h2.multiscale.scale_logits,0).sum())-1)<1e-7},{"name":"mamba_dependency_audited","pass":env["status"]=="NOT_RUN_DEPENDENCY_FAILURE"}]
    result={"status":"PASS" if all(c["pass"] for c in checks) else "FAIL","seed":SEED,"folds":list(FOLDS),"outer_test_accessed":False,"mamba_environment":env,"checks":checks,"corpus_sha256":sha256(corpus)}; write_json(ROOT/"audit/N3_P0_STRUCTURAL_AUDIT.json",result); (ROOT/"audit/N3_P0_STRUCTURAL_AUDIT.md").write_text("# N3 P0 Structural Audit\n\nStatus: **"+result["status"]+"**\n\n"+"\n".join(f"- {c['name']}: {'PASS' if c['pass'] else 'FAIL'}" for c in checks)+"\n",encoding="utf-8"); return result


if __name__=="__main__": raise SystemExit(main())
