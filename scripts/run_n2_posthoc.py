"""Build per-horizon and source-prefix error strata summaries for N2."""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_n1a_input_attribution as n1a
ROOT=Path(__file__).resolve().parents[1]; FOLDS=("HUST","ISU_ILCC","RWTH","MATR"); SEED=2024
VARIANTS=("N2-C0_BASE","N2-C1_LEPE","N2-C2R_DUALABS","N2-C2_ADME","N2-C3_AMF")

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def rep_path(variant, fold):
    if variant == "N2-C0_BASE": return ROOT/"results/n1a_input_attribution/N1A-V4_SOH_RAW"/fold/f"seed{SEED}"/"latent_representation.npz"
    return ROOT/"results/n2_dev"/variant/fold/f"seed{SEED}"/"validation_representation.npz"

def main():
    horizon=[]; strata=[]
    for variant in VARIANTS:
        for fold in FOLDS:
            with np.load(rep_path(variant,fold),allow_pickle=False) as z:
                target=z["val_target" if variant=="N2-C0_BASE" else "target"].astype(float)
                prediction=z["val_prediction" if variant=="N2-C0_BASE" else "prediction"].astype(float)
                mask=z["val_target_mask" if variant=="N2-C0_BASE" else "target_mask"].astype(bool)
                ids=z["val_battery_id" if variant=="N2-C0_BASE" else "battery_id"].astype(str)
            real=target*0.2+0.8; error=np.abs((prediction-target)*0.2)/np.clip(real,0.01,None)*100
            for cycle in range(100,5000):
                valid=mask[:,cycle] & (real[:,cycle]>0.01)
                if valid.any(): horizon.append({"variant":variant,"fold":fold,"cycle_index":cycle,"mape_percent":float(error[valid,cycle].mean()),"valid_battery_count":int(valid.sum())})
            _,data,_=n1a.n1.fold_data(fold); split=data["split"].astype(str); train=np.flatnonzero(split=="train"); stats=n1a.n1.fit_stats(data,train)
            raw=data["cycle_curve_data"].astype(np.float32); raw=(raw-stats["curve_mean"][None,None,:,None])/stats["curve_std"][None,None,:,None]
            soh=data["soh_input"].astype(float); x=np.arange(soh.shape[1],dtype=float); xc=x-x.mean(); slope=((soh-soh.mean(1,keepdims=True))*xc).sum(1)/np.square(xc).sum()
            reference=raw[:,:5,:3].mean(1,keepdims=True); deform=np.abs(raw[:,5:,:3]-reference).mean(axis=(1,2,3))
            feature={str(data["file_name"][i]):(float(slope[i]),float(deform[i])) for i in np.flatnonzero(split=="val")}
            for candidate in ("N2-C0_BASE","N2-C3_AMF"):
                path=ROOT/"results/n2_dev"/candidate/fold/f"seed{SEED}"/"validation_per_battery.csv"
                with path.open(encoding="utf-8-sig",newline="") as f: metric_rows=list(csv.DictReader(f))
                for row in metric_rows:
                    if row["battery_id"] not in feature: continue
                    s,d=feature[row["battery_id"]]
                    for label,value in (("early_soh_slope",s),("raw_deformation",d)):
                        values=np.asarray([feature[item["battery_id"]][0 if label=="early_soh_slope" else 1] for item in metric_rows if item["battery_id"] in feature])
                        q=np.quantile(values,[1/3,2/3]); level="low" if value<=q[0] else ("medium" if value<=q[1] else "high")
                        strata.append({"variant":candidate,"fold":fold,"stratum":label,"level":level,"mape_percent":float(row["mape_percent"]),"battery_id":row["battery_id"]})
    write(ROOT/"results/n2_dev/per_horizon.csv",horizon); write(ROOT/"results/n2_dev/error_stratification.csv",strata)
    print({"per_horizon_rows":len(horizon),"stratification_rows":len(strata)})

if __name__=="__main__": main()
