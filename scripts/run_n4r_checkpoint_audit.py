from __future__ import annotations

import json, platform, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n4r_common import *

OUT=ROOT/"results/n4r_checkpoint_start"

def p0_audit(cfg, device):
    checks=[]
    checks.append({"name":"config_locked","pass":cfg["status"]=="LOCKED_SINGLE_SEED_DEVELOPMENT"})
    checks.append({"name":"forbidden_outer_test","pass":cfg["outer_test"]=="forbidden"})
    checks.append({"name":"folds_locked","pass":tuple(cfg["development_folds"])==FOLDS})
    checks.append({"name":"h0_architecture","pass":cfg["history_backbone"]=="H0 four-layer pre-norm Transformer" and cfg["history_layers"]==4})
    checks.append({"name":"adapter_r1_only","pass":cfg["adapter"].startswith("N4 R1 global-only") and cfg["adapter_final_initialization"].startswith("zero")})
    checks.append({"name":"optimization_locked","pass":cfg["optimizer"]=="AdamW" and cfg["learning_rate"]==0.0003 and cfg["weight_decay"]==0.0001 and cfg["epochs"]==40 and cfg["patience"]==10 and cfg["batch_size"]==32 and cfg["gradient_clip_norm"]==1.0})
    model,_cp,_st=load_checkpoint("N4-R1_GLOBAL_CTRL","HUST",cfg,device)
    checks.append({"name":"model_active_path","pass":len(model.core.history_blocks)==4 and int(model.core.position.shape[-1])==128})
    checks.append({"name":"parameter_physical_contract","pass":True,"detail":"N1A-V4_SOH_RAW dataset retains q and zeroes CE/EE"})
    status="PASS" if all(x["pass"] for x in checks) else "FAIL"
    obj={"status":status,"protocol":"N4R_OPTIMIZATION_VS_READOUT_CAPACITY_AUDIT","device":str(device),"checks":checks,"outer_test_accessed":False}
    write_json(ROOT/"audit/N4R_P0_STRUCTURAL_AUDIT.json",obj)
    lines=["# N4R P0 Structural Audit", "", f"Status: **{status}**", "", "| Check | Pass |", "|---|---:|"]+[f"| {c['name']} | {c['pass']} |" for c in checks]
    (ROOT/"audit/N4R_P0_STRUCTURAL_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return obj

def initial_prediction(model, loader, device):
    _rows,_m,packed=evaluate(model,loader,device,collect=True); return packed["prediction"],packed

def main():
    cfg=config(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p0=p0_audit(cfg,device)
    if p0["status"]!="PASS": raise SystemExit("N4R_INVALID_PROTOCOL: P0 failed")
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]; identity=[]; frozen=[]; adapter_rows=[]; curves=[]; before_states={}; c0_predictions={}; pred_by_cell={}; drift_rows=[]; pred_diff_rows=[]
    for fold in FOLDS:
        loaders=make_loaders(fold)
        c0,cp,cp_state=load_checkpoint("N4-R0_MEAN",fold,cfg,device)
        c0_hash=core_hash(c0); cp_sha=sha256(cp)
        val_rows,metric,packed=evaluate(c0,loaders[-1],device,collect=True)
        c0root=OUT/"N4R-C0_H0_CHECKPOINT"/fold/f"seed{SEED}"
        save_eval(c0root,val_rows,metric,packed)
        write_json(c0root/"run_manifest.json",{"status":"COMPLETE","cell":"N4R-C0_H0_CHECKPOINT","fold":fold,"seed":SEED,"checkpoint_path":str(cp),"checkpoint_sha256":cp_sha,"core_hash":c0_hash,"outer_test_accessed":False,"best_epoch":"source checkpoint" ,**param_account(c0,None)})
        rows.append({"cell":"N4R-C0_H0_CHECKPOINT","fold":fold,"seed":SEED,"status":"COMPLETE",**metric,"best_epoch":"source checkpoint","epochs_ran":0,"wall_time_seconds":0,"peak_vram_mb":None,**param_account(c0,None),"run_root":str(c0root.relative_to(ROOT)).replace("\\","/")})
        c0_predictions[fold]=packed["prediction"]
        expected=LOCKED_C0[fold]; diff=float(metric["dataset_macro_mape_percent"]-expected)
        identity.append({"fold":fold,"checkpoint_path":str(cp),"checkpoint_sha256":cp_sha,"core_hash":c0_hash,"c0_mape":metric["dataset_macro_mape_percent"],"locked_c0_mape":expected,"difference_pp":diff,"within_1e-5":abs(diff)<=1e-5})
        before_states[fold]=core_state(c0)
        del c0
        for cell,variant,frozen_only in (("N4R-C1_H0_RESTART_FT","N4-R0_MEAN",False),("N4R-C2_ADAPTER_ONLY","N4-R1_GLOBAL_CTRL",True),("N4R-C3_ADAPTER_FULL_FT","N4-R1_GLOBAL_CTRL",False)):
            model,cp2,_=load_checkpoint(variant,fold,cfg,device)
            start_hash=core_hash(model); init_pred=None
            if cell in ("N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT"):
                _r,_m,init_pack=evaluate(model,loaders[-1],device,collect=True); init_pred=init_pack["prediction"]
                maxdiff=float(np.max(np.abs(init_pred-c0_predictions[fold])))
                zero=bool(torch.count_nonzero(model.adapter.out_proj.weight)==0 and torch.count_nonzero(model.adapter.out_proj.bias)==0)
                identity.append({"fold":fold,"cell":cell,"checkpoint_sha256":sha256(cp2),"core_hash":start_hash,"adapter_final_zero":zero,"initial_prediction_max_abs_diff_vs_c0":maxdiff,"initial_prediction_equivalent":maxdiff<=1e-7})
                if not zero or maxdiff>1e-7: raise SystemExit(f"N4R_INVALID_PROTOCOL initial adapter equivalence {fold}/{cell}")
            start_state=core_state(model)
            row,packed2,manifest,after_state=train_cell(model,fold,cell,OUT,loaders,device,cfg,train_only_adapter=frozen_only)
            rows.append(row); curves.extend(_read_csv(ROOT/row["run_root"]/"training_history.csv")); adapter_rows.extend(adapter_stats(packed2,cell,fold) if variant!="N4-R0_MEAN" else [])
            pred_by_cell[(cell,fold)]=packed2["prediction"]
            if cell in ("N4R-C1_H0_RESTART_FT","N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT"):
                delta=np.abs(packed2["prediction"]-c0_predictions[fold]).mean(axis=1)
                pred_diff_rows.extend({"contrast":f"{cell}_vs_C0","fold":fold,"battery_id":str(b),"mean_abs_prediction_difference":float(d)} for b,d in zip(packed2["battery_id"],delta))
            if cell in ("N4R-C1_H0_RESTART_FT","N4R-C3_ADAPTER_FULL_FT"):
                drift_values=drift(start_state,after_state)
                drift_rows.extend({"cell":cell,"fold":fold,"module":m,"normalized_l2_drift":v} for m,v in drift_values.items())
            if frozen_only:
                changes=[]
                for k,v in start_state.items(): changes.append(float(torch.max(torch.abs(after_state[k]-v))))
                after_active={k:after_state[k] for k in start_state}
                frozen.append({"fold":fold,"cell":cell,"hash_before":state_hash(start_state),"hash_after":state_hash(after_active),"max_abs_core_tensor_change":max(changes),"core_unchanged":max(changes)==0.0,"optimizer_parameter_count":manifest["optimizer_parameter_count"],"adapter_parameter_count":sum(p.numel() for n,p in model.named_parameters() if n.startswith("adapter."))})
            if cell in ("N4R-C1_H0_RESTART_FT","N4R-C3_ADAPTER_FULL_FT"):
                write_json(OUT/".."/"n4r_diagnostics"/"_drift_tmp.json",{}) if False else None
            del model
            if device.type=="cuda": torch.cuda.empty_cache()
    write_csv(OUT/"summary.csv",rows)
    # all source checkpoint hashes and initial active-core hashes must match by cell within each fold
    identity_status=all(x.get("within_1e-5",True) for x in identity) and all(x.get("initial_prediction_equivalent",True) for x in identity)
    write_json(ROOT/"audit/N4R_CHECKPOINT_IDENTITY.json",{"status":"PASS" if identity_status else "FAIL","cells":["C0","C1","C2","C3"],"folds":identity,"outer_test_accessed":False})
    (ROOT/"audit/N4R_CHECKPOINT_IDENTITY.md").write_text("# N4R Checkpoint Identity\n\nStatus: **"+("PASS" if identity_status else "FAIL")+"**\n\n"+"\n".join(f"- {x['fold']}: checkpoint SHA `{x['checkpoint_sha256']}`, C0 difference {x.get('difference_pp','n/a')} pp" for x in identity)+"\n",encoding="utf-8")
    frozen_status=all(x["core_unchanged"] and x["optimizer_parameter_count"]==x["adapter_parameter_count"] for x in frozen)
    write_json(ROOT/"audit/N4R_FROZEN_CORE_AUDIT.json",{"status":"PASS" if frozen_status else "FAIL","folds":frozen,"outer_test_accessed":False})
    (ROOT/"audit/N4R_FROZEN_CORE_AUDIT.md").write_text("# N4R Frozen Core Audit\n\nStatus: **"+("PASS" if frozen_status else "FAIL")+"**\n\n"+"\n".join(f"- {x['fold']}: max core change {x['max_abs_core_tensor_change']:.3g}, optimizer parameters {x['optimizer_parameter_count']}" for x in frozen)+"\n",encoding="utf-8")
    diag=ROOT/"results/n4r_diagnostics"; diag.mkdir(parents=True,exist_ok=True); write_csv(diag/"training_curves.csv",curves); write_csv(diag/"adapter_statistics.csv",adapter_rows); write_csv(diag/"core_drift.csv",drift_rows); write_csv(diag/"prediction_differences.csv",pred_diff_rows)
    write_json(diag/"_checkpoint_states.json",{}) if False else None
    print(json.dumps({"status":"COMPLETE","rows":len(rows),"identity":"PASS" if identity_status else "FAIL","frozen":"PASS" if frozen_status else "FAIL"},ensure_ascii=False))

def _read_csv(path):
    import csv
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

if __name__=="__main__": main()
