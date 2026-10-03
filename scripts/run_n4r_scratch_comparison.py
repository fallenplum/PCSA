from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n4r_common import *

OUT=ROOT/"results/n4r_scratch"

def reset_adapter_side_seed(model):
    torch.manual_seed(SIDE_MODULE_SEED)
    model.adapter.in_proj.reset_parameters(); model.adapter.out_proj.reset_parameters()
    torch.nn.init.zeros_(model.adapter.out_proj.weight); torch.nn.init.zeros_(model.adapter.out_proj.bias)

def read_rows(path):
    import csv
    if not path.is_file(): return []
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def main():
    cfg=config(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p0=read_json(ROOT/"audit/N4R_P0_STRUCTURAL_AUDIT.json") if (ROOT/"audit/N4R_P0_STRUCTURAL_AUDIT.json").is_file() else {"status":"FAIL"}
    if p0.get("status")!="PASS": raise SystemExit("N4R_INVALID_PROTOCOL: run checkpoint audit/P0 first")
    OUT.mkdir(parents=True,exist_ok=True); rows=[]; curves=[]; equivalence=[]; adapter_rows=[]; pred_diff=[]
    for fold in FOLDS:
        loaders=make_loaders(fold)
        set_seed(SEED); f0=new_model("N4-R0_MEAN",cfg,device)
        f0_core=core_state(f0); f0_hash=core_hash(f0)
        set_seed(SEED); f1=new_model("N4-R1_GLOBAL_CTRL",cfg,device)
        # The shared core is copied explicitly; the side module has its own seed.
        f1.core.load_state_dict(full_core_state(f0),strict=True); reset_adapter_side_seed(f1)
        f1_hash=core_hash(f1)
        _,_,p0pack=evaluate(f0,loaders[-1],device,collect=True); _,_,p1pack=evaluate(f1,loaders[-1],device,collect=True)
        pred_diff_initial=float(np.max(np.abs(p0pack["prediction"]-p1pack["prediction"])))
        readout_diff=float(np.max(np.abs(p0pack["readout"]-p1pack["readout"])))
        equivalence.append({"fold":fold,"f0_core_hash":f0_hash,"f1_core_hash":f1_hash,"shared_core_hash_equal":f0_hash==f1_hash,"initial_readout_max_abs_diff":readout_diff,"initial_prediction_max_abs_diff":pred_diff_initial,"adapter_final_zero":bool(torch.count_nonzero(f1.adapter.out_proj.weight)==0 and torch.count_nonzero(f1.adapter.out_proj.bias)==0),"initial_equivalent":f0_hash==f1_hash and readout_diff<=1e-7 and pred_diff_initial<=1e-7})
        if not equivalence[-1]["initial_equivalent"]: raise SystemExit(f"N4R_INVALID_PROTOCOL scratch initial equivalence {fold}")
        set_seed(SEED); row0,pack0,man0,after0=train_cell(f0,fold,"N4R-F0_H0_SCRATCH",OUT,loaders,device,cfg,False)
        set_seed(SEED); row1,pack1,man1,after1=train_cell(f1,fold,"N4R-F1_ADAPTER_SCRATCH",OUT,loaders,device,cfg,False)
        rows.extend([row0,row1]); curves.extend(read_rows(ROOT/row0["run_root"]/"training_history.csv")); curves.extend(read_rows(ROOT/row1["run_root"]/"training_history.csv")); adapter_rows.extend(adapter_stats(pack1,"N4R-F1_ADAPTER_SCRATCH",fold))
        delta=np.abs(pack1["prediction"]-pack0["prediction"]).mean(axis=1)
        pred_diff.extend({"contrast":"N4R-F1_ADAPTER_SCRATCH_vs_N4R-F0_H0_SCRATCH","fold":fold,"battery_id":str(b),"mean_abs_prediction_difference":float(d)} for b,d in zip(pack1["battery_id"],delta))
        del f0,f1
        if device.type=="cuda": torch.cuda.empty_cache()
    write_csv(OUT/"summary.csv",rows)
    status="PASS" if all(x["initial_equivalent"] for x in equivalence) else "FAIL"
    write_json(ROOT/"audit/N4R_SCRATCH_INITIAL_EQUIVALENCE.json",{"status":status,"seed":SEED,"side_module_seed":SIDE_MODULE_SEED,"folds":equivalence,"outer_test_accessed":False})
    (ROOT/"audit/N4R_SCRATCH_INITIAL_EQUIVALENCE.md").write_text("# N4R Scratch Initial Equivalence\n\nStatus: **"+status+"**\n\n"+"\n".join(f"- {x['fold']}: core equal={x['shared_core_hash_equal']}, max prediction difference={x['initial_prediction_max_abs_diff']:.3g}" for x in equivalence)+"\n",encoding="utf-8")
    diag=ROOT/"results/n4r_diagnostics"; diag.mkdir(parents=True,exist_ok=True)
    write_csv(diag/"training_curves.csv",read_rows(diag/"training_curves.csv")+curves); write_csv(diag/"adapter_statistics.csv",read_rows(diag/"adapter_statistics.csv")+adapter_rows); write_csv(diag/"prediction_differences.csv",read_rows(diag/"prediction_differences.csv")+pred_diff)
    print(json.dumps({"status":"COMPLETE","rows":len(rows),"equivalence":status},ensure_ascii=False))

if __name__=="__main__": main()
