"""Independent standard-library recomputation of M6 OOF effects and integrity."""
import csv, hashlib, itertools, json, math, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/m6_gate_information"; CFG=json.loads((ROOT/"configs/M6_GATE_INFORMATION_AUDIT_LOCK.json").read_text(encoding="utf-8"))
VARIANTS=CFG["variants"]; SEEDS=CFG["seeds"]; FOLDS=CFG["cv_folds"]
def rows(path):
    with path.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def avg(xs):return statistics.mean(xs)
def main():
    # Check every cell marker, all lightweight artifact bytes, selected weights,
    # exact IDs, selected epoch, and cell metrics against per-battery rows.
    cell={}; per={}; manifests={}
    for fold,seed,variant in itertools.product(FOLDS,SEEDS,VARIANTS):
        p=OUT/"fits"/variant/f"cv{fold}"/f"seed{seed}"; m=read(p/"run_manifest.json"); mark=read(p/"COMPLETE.json")
        assert m["status"]==mark["status"]=="COMPLETE" and m["outer_test_accessed"] is False
        assert m["scope"]=="source_train_internal_3fold_oof" and m["outer"]==fold and m["seed"]==seed and m["variant"]==variant
        for name,digest in mark["artifacts"].items():
            assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,(p,name)
        assert hashlib.sha256((p/"selected_model.pt").read_bytes()).hexdigest()==mark["selected_checkpoint_sha256"]
        hist=rows(p/"training_history.csv"); chosen=min(hist,key=lambda r:(float(r["inner_selection_mape_percent"]),int(r["epoch"])))
        assert int(chosen["epoch"])==m["selected_epoch"] and len(hist)==m["epochs_ran"]
        rr=rows(p/"assessment_per_battery.csv"); ids=[r["battery_id"] for r in rr]
        assert len(ids)==len(set(ids))==m["lineage"]["assessment_count"]
        assert hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()==m["lineage"]["assessment_ids_hash"]
        ds=sorted(set(r["dataset"] for r in rr)); score=avg([avg([float(r["mape_percent"]) for r in rr if r["dataset"]==d]) for d in ds])
        met=read(p/"assessment_metrics.json"); assert abs(score-met["dataset_macro_mape_percent"])<1e-9
        cell[(fold,seed,variant)]=score; per[(fold,seed,variant)]={r["battery_id"]:r for r in rr}; manifests[(fold,seed,variant)]=m
    # Rebuild all four contrast summaries and per-domain risks independently.
    expected={"DYNAMIC_VS_STATIC":("STATIC_SILU","DYNAMIC_SILU"),"DYNAMIC_VS_NO_GATE":("NO_GATE_MLP","DYNAMIC_SILU"),
              "SIGMOID_VS_SILU":("DYNAMIC_SIGMOID","DYNAMIC_SILU"),"STATIC_VS_NO_GATE":("NO_GATE_MLP","STATIC_SILU")}
    effects=[]; batteries=[]; domain=[]; gates={}; battery_change={}
    for name,(first,second) in expected.items():
        pairs=[]; per_bat={}; per_dom={}
        for fold,seed in itertools.product(FOLDS,SEEDS):
            left,right=per[(fold,seed,first)],per[(fold,seed,second)]; assert set(left)==set(right)
            gain=cell[(fold,seed,first)]-cell[(fold,seed,second)]; pairs.append((fold,seed,gain))
            for bid in left:
                g=float(left[bid]["mape_percent"])-float(right[bid]["mape_percent"]); per_bat.setdefault(bid,[]).append(g)
                per_dom.setdefault(left[bid]["dataset"],[]).append(g)
        folds={f:avg([g for ff,s,g in pairs if ff==f]) for f in FOLDS}; seeds={s:avg([g for f,ss,g in pairs if ss==s]) for s in SEEDS}
        ub={b:avg(v) for b,v in per_bat.items()}; dg={d:avg(v) for d,v in per_dom.items()}
        for b,g in ub.items(): batteries.append({"contrast":name,"battery_id":b,"gain_pp":g,"improved":g>0})
        for d,g in dg.items(): domain.append({"contrast":name,"source_domain":d,"gain_pp":g})
        gcfg=CFG["gates"]; result={"contrast":name,"first":first,"second":second,"mean_gain_pp":avg([g for f,s,g in pairs]),
            "positive_pairs":sum(g>0 for f,s,g in pairs),"positive_outer_fold_means":sum(g>0 for g in folds.values()),
            "positive_seed_means":sum(g>0 for g in seeds.values()),"outer_fold_gain_pp":{str(k):v for k,v in folds.items()},
            "seed_gain_pp":{str(k):v for k,v in seeds.items()},"unique_batteries":len(ub),
            "unique_battery_improved_fraction":avg([g>0 for g in ub.values()]),"unique_battery_median_gain_pp":statistics.median(ub.values()),
            "source_domain_gain_pp":dg,"maximum_outer_fold_regression_pp":max(0.,-min(folds.values())),
            "maximum_source_domain_regression_pp":max(0.,-min(dg.values()))}
        checks={"margin":result["mean_gain_pp"]>=gcfg["minimum_mean_gain_pp"],"outer_consistency":result["positive_outer_fold_means"]>=gcfg["minimum_positive_outer_fold_means"],
            "seed_consistency":result["positive_seed_means"]>=gcfg["minimum_positive_seed_means"],"paired_consistency":result["positive_pairs"]>=gcfg["minimum_positive_pairs"],
            "battery_coverage":result["unique_battery_improved_fraction"]>=gcfg["minimum_unique_battery_improved_fraction"],
            "outer_risk":result["maximum_outer_fold_regression_pp"]<=gcfg["maximum_outer_fold_regression_pp"],
            "domain_risk":result["maximum_source_domain_regression_pp"]<=gcfg["maximum_source_domain_regression_pp"]}
        result["checks"]=checks; result["status"]="PASS" if all(checks.values()) else "NO_GO"; gates[name]=result
        effects.append({k:v for k,v in result.items() if not isinstance(v,(dict,list))})
    # Horizon and domain figures are source rows with one battery per OOF fold,
    # averaged over the three seeds; missing horizon values are excluded.
    horizon=[]
    for name,first,second in [("DYNAMIC_VS_STATIC","STATIC_SILU","DYNAMIC_SILU"),("DYNAMIC_VS_NO_GATE","NO_GATE_MLP","DYNAMIC_SILU")]:
        for metric in ("h50_mape_percent","h100_mape_percent","h200_mape_percent","h400_mape_percent","long_mape_percent"):
            vals=[]
            for fold in FOLDS:
                for bid in per[(fold,SEEDS[0],first)]:
                    a=[];b=[]
                    for seed in SEEDS:
                        x=per[(fold,seed,first)][bid].get(metric,""); y=per[(fold,seed,second)][bid].get(metric,"")
                        if x not in ("",None) and y not in ("",None):a.append(float(x));b.append(float(y))
                    if a:vals.append((avg(a),avg(b)))
            horizon.append({"contrast":name,"horizon":metric,"n_batteries":len(vals),"first_macro_mape":avg([x for x,y in vals]),
                "second_macro_mape":avg([y for x,y in vals]),"gain_pp":avg([x-y for x,y in vals]),
                "improved_battery_fraction":avg([x>y for x,y in vals])})
    # Preserve the original aggregate. Independently compare every field;
    # derived diagnostics go to additional files only.
    original=read(OUT/"MECHANISM_GATES.json")
    def same(a,b):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for k in a:same(a[k],b[k])
        elif isinstance(a,float): assert abs(a-float(b))<1e-9,(a,b)
        else: assert a==b,(a,b)
    same(gates,original)
    pooled=[]
    for v in VARIANTS:
        allrows={}
        for fold in FOLDS:
            for bid,r in per[(fold,SEEDS[0],v)].items():
                assert bid not in allrows
                allrows[bid]={"dataset":r["dataset"],"mape_percent":avg([float(per[(fold,s,v)][bid]["mape_percent"]) for s in SEEDS])}
        domains=sorted(set(r["dataset"] for r in allrows.values()))
        pooled.append({"variant":v,"unique_batteries":len(allrows),"domain_macro_mape_percent":avg([avg([float(r["mape_percent"]) for r in allrows.values() if r["dataset"]==d]) for d in domains])})
    assert len(batteries)==4*480 and len(domain)==4*9
    def write(path,rs):
        with path.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
    write(OUT/"VERIFIED_EFFECTS.csv",effects);write(OUT/"VERIFIED_BATTERY_EFFECTS.csv",batteries);write(OUT/"VERIFIED_DOMAIN_EFFECTS.csv",domain);write(OUT/"VERIFIED_HORIZON_EFFECTS.csv",horizon);write(OUT/"POOLED_OOF_MODEL_SUMMARY.csv",pooled)
    result={"status":"PASS","verified_cells":len(cell),"verified_epochs":sum(len(rows(OUT/"fits"/v/f"cv{f}"/f"seed{s}"/"training_history.csv")) for f,s,v in itertools.product(FOLDS,SEEDS,VARIANTS)),
        "verified_assessment_rows":sum(len(per[(f,s,v)]) for f,s,v in itertools.product(FOLDS,SEEDS,VARIANTS)),"unique_oof_batteries":480,"contrasts":gates,
        "horizon_effects":horizon,"pooled_oof_model_summary":pooled,"outer_test":"SEALED_NOT_RUN"}
    (ROOT/"audit/M6_DELIVERY_VERIFICATION.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"status":result["status"],"verified_cells":result["verified_cells"],"verified_epochs":result["verified_epochs"],"verified_assessment_rows":result["verified_assessment_rows"],"passed_contrasts":[k for k,v in gates.items() if v["status"]=="PASS"],"pooled":pooled},indent=2))
if __name__=="__main__":main()
