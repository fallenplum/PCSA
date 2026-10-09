"""Independent audit of M6 selected-checkpoint OOF assessments."""
import csv, itertools, json
from collections import defaultdict
import numpy as np
from m6_common import *
from src.models.m6_gate_information import VARIANTS


def read_rows(path):
    with path.open(encoding="utf-8") as f: return list(csv.DictReader(f))


def aggregate():
    cfg=read_json(LOCK); splits=cv_splits(); cells=[]; raw={}; manifests={}
    for outer, seed, variant in itertools.product(range(3),cfg["seeds"],VARIANTS):
        p=run_path(variant,outer,seed); marker=read_json(p/"COMPLETE.json"); man=read_json(p/"run_manifest.json")
        if marker["status"]!="COMPLETE" or man["status"]!="COMPLETE": raise RuntimeError(f"incomplete {p}")
        if man["source_sha256"]!=code_hashes() or man["lock_sha256"]!=sha(LOCK): raise RuntimeError(f"stale source {p}")
        if man["lineage"]!=splits[outer]["lineage"]: raise RuntimeError(f"lineage drift {p}")
        rows=read_rows(p/"assessment_per_battery.csv"); met=read_json(p/"assessment_metrics.json")
        assert len(rows)==len(splits[outer]["assessment"])
        raw[(outer,seed,variant)]={r["battery_id"]:r for r in rows}; manifests[(outer,seed,variant)]=man
        cells.append({"outer":outer,"seed":seed,"variant":variant,**met,"selected_epoch":man["selected_epoch"],"epochs_ran":man["epochs_ran"],"train_wall_s":man["train_wall_s"]})
    write_csv(OUT/"OOF_CELL_METRICS.csv",cells)
    fields=("dataset_macro_mape_percent","mae","rmse","signed_bias","relative_bias_percent","h50_mape_percent","h100_mape_percent","h200_mape_percent","h400_mape_percent","long_mape_percent")
    summary=[]
    for v in VARIANTS:
        q=[r for r in cells if r["variant"]==v]; summary.append({"variant":v,**{f:float(np.mean([r[f] for r in q])) for f in fields},"active_trainable_parameters":manifests[(0,cfg["seeds"][0],v)]["active_trainable_parameters"]})
    write_csv(OUT/"MODEL_SUMMARY.csv",summary)
    contrasts=cfg["primary_contrasts"]; effects=[]; pair_rows=[]; phys_rows=[]; domains_rows=[]; gates={}
    for name,(first,second) in contrasts.items():
        pairs=[]; battery=defaultdict(list); domains=defaultdict(list)
        for outer,seed in itertools.product(range(3),cfg["seeds"]):
            a=read_json(run_path(first,outer,seed)/"assessment_metrics.json")["dataset_macro_mape_percent"]
            b=read_json(run_path(second,outer,seed)/"assessment_metrics.json")["dataset_macro_mape_percent"]
            gain=float(a-b); pairs.append((outer,seed,gain)); pair_rows.append({"contrast":name,"outer":outer,"seed":seed,"gain_pp":gain})
            left,right=raw[(outer,seed,first)],raw[(outer,seed,second)]
            assert set(left)==set(right)
            for bid in left:
                g=float(left[bid]["mape_percent"])-float(right[bid]["mape_percent"]); battery[bid].append(g); domains[left[bid]["dataset"]].append(g)
        folds={str(o):float(np.mean([g for oo,s,g in pairs if oo==o])) for o in range(3)}; seeds={str(s):float(np.mean([g for o,ss,g in pairs if ss==s])) for s in cfg["seeds"]}
        unique={b:float(np.mean(x)) for b,x in battery.items()}; dg={d:float(np.mean(x)) for d,x in domains.items()}
        for b,g in unique.items(): phys_rows.append({"contrast":name,"battery_id":b,"gain_pp":g,"improved":g>0})
        for d,g in dg.items(): domains_rows.append({"contrast":name,"source_domain":d,"gain_pp":g})
        result={"contrast":name,"first":first,"second":second,"mean_gain_pp":float(np.mean([g for o,s,g in pairs]),),"positive_pairs":sum(g>0 for o,s,g in pairs),"positive_outer_fold_means":sum(g>0 for g in folds.values()),"positive_seed_means":sum(g>0 for g in seeds.values()),"outer_fold_gain_pp":folds,"seed_gain_pp":seeds,"unique_batteries":len(unique),"unique_battery_improved_fraction":float(np.mean([g>0 for g in unique.values()])),"unique_battery_median_gain_pp":float(np.median(list(unique.values()))),"source_domain_gain_pp":dg,"maximum_outer_fold_regression_pp":max(0.,-min(folds.values())),"maximum_source_domain_regression_pp":max(0.,-min(dg.values()))}
        g=cfg["gates"]; checks={"margin":result["mean_gain_pp"]>=g["minimum_mean_gain_pp"],"outer_consistency":result["positive_outer_fold_means"]>=g["minimum_positive_outer_fold_means"],"seed_consistency":result["positive_seed_means"]>=g["minimum_positive_seed_means"],"paired_consistency":result["positive_pairs"]>=g["minimum_positive_pairs"],"battery_coverage":result["unique_battery_improved_fraction"]>=g["minimum_unique_battery_improved_fraction"],"outer_risk":result["maximum_outer_fold_regression_pp"]<=g["maximum_outer_fold_regression_pp"],"domain_risk":result["maximum_source_domain_regression_pp"]<=g["maximum_source_domain_regression_pp"]}
        result["checks"]=checks; result["status"]="PASS" if all(checks.values()) else "NO_GO"; gates[name]=result; effects.append({k:v for k,v in result.items() if not isinstance(v,(dict,list))})
    write_csv(OUT/"PAIRED_EFFECTS.csv",pair_rows); write_csv(OUT/"PHYSICAL_BATTERY_EFFECTS.csv",phys_rows); write_csv(OUT/"SOURCE_DOMAIN_EFFECTS.csv",domains_rows); write_csv(OUT/"EFFECT_SUMMARY.csv",effects); write_json(OUT/"MECHANISM_GATES.json",gates)
    completion={"status":"DONE","formal_fits":len(cells),"formal_fit_budget":cfg["formal_fit_budget"],"assessment_batteries":480,"passed_contrasts":[k for k,v in gates.items() if v["status"]=="PASS"],"outer_test":"SEALED_NOT_RUN","source_sha256":code_hashes(),"lock_sha256":sha(LOCK),"selected_assessment_only":True}
    write_json(OUT/"M6_COMPLETION.json",completion); print(completion); return completion

if __name__ == "__main__": aggregate()
