"""Independent metric reconstruction, provenance checks and frozen M3 decision."""
import argparse
import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from m3_diagnostics import diagnostic_row, GRID, WINDOWS, macro, quadrant, unique_batteries

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/m3_zero_training"
LOCK=ROOT/"configs/M3_ZERO_TRAINING_DIAGNOSTIC_LOCK.json"
SOURCES=("scripts/m3_diagnostics.py","scripts/run_m3_zero_training.py","scripts/audit_m3_zero_training.py","tests/test_m3_diagnostics.py")
ROLES=("source_train_held_in","source_validation_replay")
MODELS=("B0","B1","B2")
FOLDS=("HUST","ISU_ILCC","RWTH","MATR")


def read(path): return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
def csv_read(path):
    with path.open(encoding="utf-8") as f:return list(csv.DictReader(f))
def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def ids_hash(ids):return hashlib.sha256("\n".join(sorted(map(str,ids))).encode()).hexdigest()
def numerical(row):
    out={}
    for k,v in row.items():
        if v=="":out[k]=None;continue
        try:out[k]=float(v)
        except ValueError:out[k]=v
    return out


def audit():
    config=read(LOCK); all_rows=[]; lineage=read(ROOT/"audit/M2_PREFLIGHT.json")["lineage"]
    source_hash={p:sha(ROOT/p) for p in SOURCES}
    tree=ast.parse((ROOT/"scripts/run_m3_zero_training.py").read_text(encoding="utf-8"))
    forbidden={"backward","step","train","AdamW","Adam","SGD","fit","zero_grad"}
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in forbidden for n in ast.walk(tree))
    # M2 official source hashes remain identical to the sealed preflight.
    for p,h in read(ROOT/"audit/M2_PREFLIGHT.json")["source_sha256"].items():assert sha(ROOT/p)==h
    corpus=ROOT/"data/paper_canonical_data_v1/corpus.npz"
    if not corpus.exists():corpus=ROOT.parent/"battery-tsfm-bdtf-paper/data/paper_canonical_data_v1/corpus.npz"
    assert sha(corpus)==lineage["HUST"]["corpus_sha256"]
    maximum=0.; checkpoints=[]
    with np.load(corpus,allow_pickle=False) as data:
        ids=data["battery_id"].astype(str); domains=data["canonical_dataset_id"].astype(str)
        # Only source IDs for each fold are paired with future targets.
        for fold in FOLDS:
            split=read(corpus.parent/f"splits/li_lodo/{fold}.json")
            allowed=set(split["train"])|set(split["val"])
            ix=np.flatnonzero(np.isin(ids,list(allowed)))
            target=data["soh_trajectory"][ix].copy(); mask=data["trajectory_mask"][ix].astype(bool);mask[:,:100]=False
            assert not (domains[ix]==fold).any()
            source_ids=ids[ix]
            for model in MODELS:
                root=OUT/fold/model; m=read(root/"run_manifest.json"); c=read(root/"COMPLETE.json")
                assert c["status"]==m["status"]=="COMPLETE_ZERO_TRAINING"
                assert m["source_sha256"]==source_hash and m["lock_sha256"]==sha(LOCK)
                assert m["lineage"]==lineage[fold] and not m["outer_test_accessed"] and not m["true_oof_available"]
                assert m["training_steps"]==m["selection_steps"]==0
                for p,h in c["artifacts"].items():assert sha(root/p)==h
                prior=ROOT/"results/m2_trend_horizon_transfer"/("BASELINES" if model=="B0" else "M20")/model/fold/"seed2024"
                assert sha(prior/"run_manifest.json")==m["parent_run_manifest_sha256"] and sha(prior/"COMPLETE.json")==m["parent_complete_sha256"]
                assert m["selected_checkpoint_sha256"]==read(prior/"COMPLETE.json")["selected_checkpoint_sha256"]
                rows=[numerical(r) for r in csv_read(root/"per_battery.csv")]
                assert len(rows)==len(source_ids) and len({r["battery_id"] for r in rows})==len(rows)
                by_id={r["battery_id"]:r for r in rows}
                with np.load(root/"prediction_queries.npz",allow_pickle=False) as z:
                    assert set(z["battery_id"].astype(str))==allowed
                    assert z["query_positions"][0]==100 and z["query_positions"][-1]==4999 and len(z["query_positions"])==128
                    np.testing.assert_allclose(z["prediction_encoded"],z["base_prediction_encoded"]+z["correction_encoded"],rtol=0,atol=1e-7)
                    if model=="B0":assert not z["correction_encoded"].any()
                    for j,battery in enumerate(z["battery_id"].astype(str)):
                        role=str(z["role"][j]);r=by_id[battery];source_index=int(z["source_index"][j])
                        assert source_ids[source_index]==battery and str(z["dataset"][j])!=fold
                        assert battery in set(split["train"] if role==ROLES[0] else split["val"])
                        pred=np.interp(np.arange(5000),z["query_positions"],z["prediction_encoded"][j])
                        base=np.interp(np.arange(5000),z["query_positions"],z["base_prediction_encoded"][j])
                        got=diagnostic_row(pred,base,target[source_index],mask[source_index],z["soh_prefix"][j])
                        for key,value in got.items():
                            if value is None:assert r[key] is None
                            else:
                                diff=abs(value-r[key]);maximum=max(maximum,diff)
                                assert diff<2e-5,(fold,model,battery,key,diff)
                    for role,key in zip(ROLES,("train","val")):
                        actual=[r["battery_id"] for r in rows if r["role"]==role]
                        assert set(actual)==set(split[key]) and ids_hash(actual)==m["role_id_hashes"][role]
                all_rows.extend(rows)
                checkpoints.append({"fold":fold,"model":model,"selected_checkpoint_sha256":m["selected_checkpoint_sha256"],
                    "run_complete_sha256":sha(root/"COMPLETE.json"),"replay_difference":m["source_validation_maximum_absolute_replay_metric_difference"]})
    dump(ROOT/"audit/M3_ZERO_TRAINING_AUDIT.json",{"status":"PASS","training_steps":0,"selection_steps":0,
        "outer_test":"SEALED_NOT_RUN","true_oof":"UNAVAILABLE_NO_NEW_FITS","cells":len(checkpoints),
        "maximum_numpy_reconstructed_metric_difference":maximum,"source_sha256":source_hash,"lock_sha256":sha(LOCK),
        "checkpoint_provenance":checkpoints,"M2_source_unchanged":True,"numerical_row_count":len(all_rows)})
    return all_rows


def aggregate(rows):
    summary=[]; pair=[]; unique=[]; trends=[]; gate_folds=[]
    metric_keys=["mape_percent","head_zero_mape_percent","origin_correction_soh_pp","origin_prediction_jump_soh_pp","origin_actual_jump_soh_pp"]
    metric_keys += [f"{name}_{k}" for name in WINDOWS for k in ("mape_percent","head_zero_mape_percent","signed_bias_soh_pp","head_zero_signed_bias_soh_pp","correction_mean_soh_pp","correction_abs_mean_soh_pp")]
    for role in ROLES:
        for fold in FOLDS:
            for model in MODELS:
                rs=[r for r in rows if r["role"]==role and r["fold"]==fold and r["model"]==model]
                summary.append({"role":role,"fold":fold,"model":model,"battery_count":len(rs),**{k:macro(rs,k) for k in metric_keys}})
        for fold in FOLDS:
            by_model={m:{r["battery_id"]:r for r in rows if r["role"]==role and r["fold"]==fold and r["model"]==m} for m in MODELS}
            assert len({tuple(sorted(x)) for x in by_model.values()})==1
            for battery,b2 in by_model["B2"].items():
                for label,baseline in (("B2_vs_B1",by_model["B1"][battery]),("B2_vs_B0",by_model["B0"][battery]),("B2_head_vs_zero",b2)):
                    r={"role":role,"fold":fold,"comparison":label,"battery_id":battery,"dataset":b2["dataset"],
                        "trend_recent":b2["trend_recent"],"trend_group":b2["trend_group"]}
                    for window in ("startup","short","middle","long"):
                        key=f"{window}_mape_percent"
                        value=baseline[f"{window}_head_zero_mape_percent"] if label=="B2_head_vs_zero" else baseline[key]
                        r[f"{window}_gain_pp"]=value-b2[key] if value is not None and b2[key] is not None else None
                    r["total_gain_pp"]=(b2["head_zero_mape_percent"] if label=="B2_head_vs_zero" else baseline["mape_percent"])-b2["mape_percent"]
                    r["short_long_quadrant"]=quadrant(r["short_gain_pp"],r["long_gain_pp"])
                    r["startup_long_quadrant"]=quadrant(r["startup_gain_pp"],r["long_gain_pp"])
                    pair.append(r)
    for role in ROLES:
        for label in ("B2_vs_B1","B2_vs_B0","B2_head_vs_zero"):
            rs=[r for r in pair if r["role"]==role and r["comparison"]==label]
            keys=["startup_gain_pp","short_gain_pp","middle_gain_pp","long_gain_pp","total_gain_pp","trend_recent"]
            us=unique_batteries(rs,keys)
            for r in us:
                r.update(role=role,comparison=label,short_long_quadrant=quadrant(r["short_gain_pp"],r["long_gain_pp"]),startup_long_quadrant=quadrant(r["startup_gain_pp"],r["long_gain_pp"]))
                groups=[x["trend_group"] for x in rs if x["battery_id"]==r["battery_id"]]
                r["trend_group"]=max(sorted(set(groups)),key=groups.count)
                unique.append(r)
            for group in ("fast_decreasing","intermediate","slow_or_increasing"):
                gs=[r for r in us if r["trend_group"]==group]
                trends.append({"role":role,"comparison":label,"trend_group":group,"unique_batteries":len(gs),
                    **{k:float(np.mean([r[k] for r in gs if r[k] is not None])) if any(r[k] is not None for r in gs) else None for k in keys},
                    "total_improved_fraction":float(np.mean([r["total_gain_pp"]>1e-9 for r in gs])) if gs else None,
                    "short_harm_long_gain_fraction":float(np.mean([r["short_long_quadrant"]=="short_harm_long_gain" for r in gs])) if gs else None})
    config=read(LOCK); criterion=config["M31_criterion"]; role_gates=[]
    for role in ROLES:
        count=0
        for fold in FOLDS:
            b2=next(r for r in summary if r["role"]==role and r["fold"]==fold and r["model"]=="B2")
            b1=next(r for r in summary if r["role"]==role and r["fold"]==fold and r["model"]=="B1")
            removal=b2["startup_mape_percent"]-b2["startup_head_zero_mape_percent"]
            b1gain=b2["startup_mape_percent"]-b1["startup_mape_percent"]
            long_gain=b2["long_head_zero_mape_percent"]-b2["long_mape_percent"]
            passed=removal>=criterion["minimum_startup_head_zero_mape_gain_pp"] and b1gain>=criterion["minimum_B1_over_B2_startup_mape_gain_pp"] and long_gain>0
            count+=int(passed)
            gate_folds.append({"role":role,"fold":fold,"startup_head_removal_gain_pp":removal,"B1_over_B2_startup_gain_pp":b1gain,
                "long_correction_gain_pp":long_gain,"joint_pattern_pass":passed})
        us=[r for r in unique if r["role"]==role and r["comparison"]=="B2_head_vs_zero" and r["startup_long_quadrant"]!="unavailable"]
        n=sum(r["startup_long_quadrant"]=="short_harm_long_gain" for r in us)
        ratio=n/len(us)
        role_gates.append({"role":role,"matching_folds":count,"unique_battery_startup_harm_long_gain":n,"unique_battery_support":len(us),
            "fraction":ratio,"pass":count>=criterion["minimum_matching_folds_per_role"] and ratio>=criterion["minimum_unique_battery_short_harm_long_benefit_fraction"]})
    gate={"status":"PASS" if all(r["pass"] for r in role_gates) else "NO_GO","role_checks":role_gates,"fold_checks":gate_folds,
        "M31_status":"AUTHORIZED_FOR_PROTOCOL_DESIGN" if all(r["pass"] for r in role_gates) else "NOT_RUN_DIAGNOSTIC_CRITERION_FAILED",
        "true_oof":"UNAVAILABLE","scope_limit":"One-seed held-in and selection-split replay cannot establish out-of-sample mechanism/generalization."}
    csv_write(OUT/"fold_summary.csv",summary);csv_write(OUT/"paired_battery_appearances.csv",pair)
    csv_write(OUT/"unique_battery_gains.csv",unique);csv_write(OUT/"trend_group_summary.csv",trends)
    csv_write(OUT/"M31_fold_evidence.csv",gate_folds);dump(OUT/"M3_DECISION.json",gate)
    stats=[]
    for role in ROLES:
        for label in ("B2_vs_B1","B2_vs_B0","B2_head_vs_zero"):
            us=[r for r in unique if r["role"]==role and r["comparison"]==label]
            row={"role":role,"comparison":label,"unique_batteries":len(us)}
            for key in ("startup_gain_pp","short_gain_pp","long_gain_pp","total_gain_pp"):
                values=[r[key] for r in us if r[key] is not None]
                row[key+"_median"]=float(np.median(values));row[key+"_improved_fraction"]=float(np.mean(np.asarray(values)>1e-9))
            for q in ("short_gain_long_gain","short_gain_long_harm","short_harm_long_gain","short_harm_long_harm","tie","unavailable"):
                row[q+"_count"]=sum(r["short_long_quadrant"]==q for r in us)
            stats.append(row)
    dump(OUT/"M3_DIAGNOSTIC_SUMMARY.json",{"unique_battery_comparisons":stats,"M31_gate":gate,"window_definition":config["windows"]})
    print(json.dumps(gate,indent=2),flush=True)
    return gate


def main():
    p=argparse.ArgumentParser();p.add_argument("--audit-only",action="store_true");args=p.parse_args()
    rows=audit()
    if not args.audit_only:aggregate(rows)
    print("M3_AUDIT_PASS",flush=True)


if __name__=="__main__":main()
