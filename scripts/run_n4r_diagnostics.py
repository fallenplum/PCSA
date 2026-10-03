from __future__ import annotations

import csv, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n4r_common import *

TRACK_A=("N4R-C0_H0_CHECKPOINT","N4R-C1_H0_RESTART_FT","N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT")
TRACK_B=("N4R-F0_H0_SCRATCH","N4R-F1_ADAPTER_SCRATCH")

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def root_for(cell,fold):
    base="results/n4r_checkpoint_start" if cell in TRACK_A else "results/n4r_scratch"
    return ROOT/base/cell/fold/f"seed{SEED}"

def main():
    a=read_csv(ROOT/"results/n4r_checkpoint_start/summary.csv")
    b=read_csv(ROOT/"results/n4r_scratch/summary.csv")
    all_rows=a+b
    write_csv(ROOT/"results/n4r_checkpoint_start/per_battery.csv",[{"cell":r["cell"],"fold":r["fold"],"seed":SEED,**x} for r in a for x in read_csv(root_for(r["cell"],r["fold"])/"validation_per_battery.csv")])
    write_csv(ROOT/"results/n4r_scratch/per_battery.csv",[{"cell":r["cell"],"fold":r["fold"],"seed":SEED,**x} for r in b for x in read_csv(root_for(r["cell"],r["fold"])/"validation_per_battery.csv")])
    horizon=[]
    for r in all_rows:
        for x in read_csv(root_for(r["cell"],r["fold"])/"horizon_error.csv"):
            horizon.append({"cell":r["cell"],"fold":r["fold"],"seed":SEED,**x})
    write_csv(ROOT/"results/n4r_checkpoint_start/per_horizon.csv",[x for x in horizon if x["cell"] in TRACK_A])
    write_csv(ROOT/"results/n4r_scratch/per_horizon.csv",[x for x in horizon if x["cell"] in TRACK_B])
    def metric(cell,fold): return float(next(r["dataset_macro_mape_percent"] for r in all_rows if r["cell"]==cell and r["fold"]==fold))
    contrasts=[]
    def contrast(name,left,right):
        gains={f:metric(left,f)-metric(right,f) for f in FOLDS}
        contrasts.append({"contrast":name,"left":left,"right":right,"mean_gain_pp":float(np.mean(list(gains.values()))),"positive_folds":int(sum(v>0 for v in gains.values())),"fold_gains_pp":json.dumps(gains,sort_keys=True)})
    contrast("C0_to_C1","N4R-C0_H0_CHECKPOINT","N4R-C1_H0_RESTART_FT")
    contrast("C0_to_C2","N4R-C0_H0_CHECKPOINT","N4R-C2_ADAPTER_ONLY")
    contrast("C0_to_C3","N4R-C0_H0_CHECKPOINT","N4R-C3_ADAPTER_FULL_FT")
    contrast("C1_to_C3","N4R-C1_H0_RESTART_FT","N4R-C3_ADAPTER_FULL_FT")
    contrast("C2_to_C3","N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT")
    contrast("F0_to_F1","N4R-F0_H0_SCRATCH","N4R-F1_ADAPTER_SCRATCH")
    write_csv(ROOT/"results/n4r_checkpoint_start/incremental_effects.csv",[x for x in contrasts if x["contrast"].startswith("C")])
    write_csv(ROOT/"results/n4r_scratch/incremental_effects.csv",[x for x in contrasts if x["contrast"]=="F0_to_F1"])
    for r in all_rows:
        if r["cell"]=="N4R-C0_H0_CHECKPOINT": r.update({"trainable_parameters":0,"frozen_parameters":807652,"optimizer_parameter_count":0})
    write_csv(ROOT/"results/n4r_checkpoint_start/summary.csv",a)
    write_csv(ROOT/"results/n4r_scratch/summary.csv",b)
    efficiency=[]
    base=1.8273109931112302
    for cell in TRACK_A+TRACK_B:
        sub=[r for r in all_rows if r["cell"]==cell]
        mean=float(np.mean([float(r["dataset_macro_mape_percent"]) for r in sub]))
        added=0 if cell in ("N4R-C0_H0_CHECKPOINT","N4R-C1_H0_RESTART_FT","N4R-F0_H0_SCRATCH") else 41152
        efficiency.append({"cell":cell,"mean_mape_percent":mean,"active_parameters":int(sub[0]["active_forward_path_parameters"]),"trainable_parameters":int(sub[0]["trainable_parameters"]),"total_instantiated_parameters":int(sub[0]["total_instantiated_parameters"]),"added_active_parameters_over_h0":added,"mean_wall_time_seconds":float(np.mean([float(r["wall_time_seconds"]) for r in sub])),"mean_peak_vram_mb":float(np.mean([float(r["peak_vram_mb"] or 0) for r in sub])),"gain_vs_c0_pp":base-mean,"gain_per_10k_added_active_parameters":("" if added==0 else (base-mean)/added*10000)})
    write_csv(ROOT/"results/n4r_diagnostics/parameter_efficiency.csv",efficiency)
    effects={x["contrast"]:x for x in contrasts}
    gates={"O":{"mean_gain_pp":float(effects["C0_to_C1"]["mean_gain_pp"]),"positive_folds":int(effects["C0_to_C1"]["positive_folds"])},
           "AF":{"mean_gain_pp":float(effects["C0_to_C2"]["mean_gain_pp"]),"positive_folds":int(effects["C0_to_C2"]["positive_folds"])},
           "AM":{"mean_gain_pp":float(effects["C1_to_C3"]["mean_gain_pp"]),"positive_folds":int(effects["C1_to_C3"]["positive_folds"])},
           "S":{"mean_gain_pp":float(effects["F0_to_F1"]["mean_gain_pp"]),"positive_folds":int(effects["F0_to_F1"]["positive_folds"])}}
    for g in gates.values(): g["pass"]=g["mean_gain_pp"]>0 and g["positive_folds"]>=3
    if gates["O"]["pass"] and not gates["AM"]["pass"] and gates["S"]["pass"]: status="N4R_MIXED_OR_INCONCLUSIVE"
    elif gates["O"]["pass"] and not gates["AM"]["pass"] and not gates["S"]["pass"]: status="N4R_OPTIMIZATION_GAIN_ONLY"
    elif gates["AM"]["pass"] and gates["S"]["pass"] and gates["O"]["pass"]: status="N4R_OPTIMIZATION_AND_READOUT_BOTH_SUPPORTED"
    elif gates["AM"]["pass"] and gates["S"]["pass"]: status="N4R_GLOBAL_RESIDUAL_READOUT_SUPPORTED"
    elif gates["AF"]["pass"] and not gates["S"]["pass"]: status="N4R_FROZEN_ADAPTER_LOCAL_GAIN"
    elif not gates["O"]["pass"] and not gates["S"]["pass"]: status="N4R_NO_RELIABLE_GAIN"
    else: status="N4R_MIXED_OR_INCONCLUSIVE"
    write_json(ROOT/"results/n4r_diagnostics/gates.json",{"status":status,"gates":gates,"contrasts":contrasts,"outer_test_accessed":False})
    print(json.dumps({"status":status,"gates":gates,"contrasts":contrasts},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
