import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import common as c
from scripts.viq10lodo import common as oldc
RISKS=("MAPE","MAE","RMSE")
WINDOWS=("full","near","mid","far800","far1000","tail")
def _rows(root, units):
    by={u["name"]:u for u in units}; rows=[]
    for name,u in by.items():
        p=root/"evaluations"/name/"target_cells.json"
        if not p.exists(): continue
        for row in json.loads(p.read_text(encoding="utf-8")):
            rows.append(dict(arm=u["arm"],fold=u["fold"],seed=int(u["seed"]),**row))
    return rows
def generate():
    c.verify_source_seal()
    rows=_rows(oldc.PRIVATE, [u for u in oldc.units() if u["arm"] in oldc.FLOW_ARMS])+_rows(c.PRIVATE,c.units())
    if len(rows)<200*2: raise RuntimeError("ALL_200_FLOW_TARGET_CELL_ARCHIVES_REQUIRED")
    # Average each battery risk over the ten fitted seeds, then average batteries in each domain.
    seed_groups=defaultdict(list)
    for row in rows: seed_groups[(row["arm"],row["fold"],row["battery_id"],row["window"])].append(row)
    averaged=[]
    for key,vals in seed_groups.items():
        if len(vals)!=10: raise RuntimeError("TEN_SEED_BATTERY_PAIR_REQUIRED")
        averaged.append(dict(arm=key[0],fold=key[1],battery_id=key[2],window=key[3],seed="mean10",
            **{risk:float(np.mean([v[risk] for v in vals])) for risk in RISKS},points=int(np.mean([v["points"] for v in vals]))))
    summary={}
    for arm in c.ARMS:
        windows={}
        for window in WINDOWS:
            domains={}
            for fold in c.FOLDS:
                vals=[r for r in averaged if r["arm"]==arm and r["fold"]==fold and r["window"]==window]
                domains[fold]={risk:float(np.mean([v[risk] for v in vals])) if vals else None for risk in RISKS}
            valid=[v for v in domains.values() if v["MAPE"] is not None]
            windows[window]=dict(domains=domains,domain_equal={risk:float(np.mean([v[risk] for v in valid])) for risk in RISKS})
        summary[arm]=windows
    candidate="SR-111"; baseline="Vanilla-Mamba2-Flow"
    improvements=[]
    for fold in c.FOLDS:
        for battery in sorted({r["battery_id"] for r in averaged if r["fold"]==fold}):
            a=[r for r in averaged if r["arm"]==candidate and r["fold"]==fold and r["battery_id"]==battery and r["window"]=="full"]
            b=[r for r in averaged if r["arm"]==baseline and r["fold"]==fold and r["battery_id"]==battery and r["window"]=="full"]
            if a and b: improvements.append(dict(fold=fold,battery_id=battery,MAPE_baseline_minus_SR111=b[0]["MAPE"]-a[0]["MAPE"],MAE_baseline_minus_SR111=b[0]["MAE"]-a[0]["MAE"]))
    out=dict(status="COMPLETE_200_UNIT_FLOW_TEN_SEED_REPORT",training_scope=dict(new_fits=160,reused_flow_units=40,total_evaluations=200,seeds=[3407,2024,*c.SEEDS],new_seeds=list(c.SEEDS),domains=10),main=summary,cell_improvement_counts=dict(cells=len(improvements),improved_MAPE=sum(x["MAPE_baseline_minus_SR111"]>0 for x in improvements),worsened_MAPE=sum(x["MAPE_baseline_minus_SR111"]<0 for x in improvements)),paired_battery_improvements=improvements)
    c.write(c.PUBLIC/"FINAL_SUMMARY.json",out)
    lines=["# SR-111 与 Vanilla Mamba2-Flow 十种子十域结果","",f"新增8个种子，复用旧3407、2024，Flow评价单元共200个，新增source fit 160个。","","| 模型 | MAPE | MAE | RMSE |","| --- | ---: | ---: | ---: |"]
    for arm in c.ARMS: lines.append(f"| {arm} | {summary[arm]['full']['domain_equal']['MAPE']:.6f} | {summary[arm]['full']['domain_equal']['MAE']:.6f} | {summary[arm]['full']['domain_equal']['RMSE']:.6f} |")
    lines += ["","逐电池十种子平均后，SR-111相对Vanilla的改善数为%d，变差数为%d。"%(out["cell_improvement_counts"]["improved_MAPE"],out["cell_improvement_counts"]["worsened_MAPE"]),"","完整逐域与时距结果写入FINAL_SUMMARY.json。"]
    c.REPORT.mkdir(parents=True,exist_ok=True); (c.REPORT/"FINAL_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    return out
if __name__=="__main__": generate()
