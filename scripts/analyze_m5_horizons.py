"""Post-completion horizon and physical-battery coverage, no new selection."""
import csv
import json
import statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/m5_local_gating"


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(p,rr):
    with p.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(rr[0]))
        w.writeheader(); w.writerows(rr)


def main():
    assert read(OUT/"M5_COMPLETION.json")["status"] == "DONE"
    cfg = read(ROOT/"configs/M5_LOCAL_GATING_LOCK.json")
    gates = read(OUT/"MECHANISM_GATES.json")
    cell = {(r["fold"],int(r["seed"]),r["variant"]):r for r in rows(OUT/"CELL_METRICS.csv")}
    fields = ["h50_mape_percent","h100_mape_percent","h200_mape_percent","h400_mape_percent","long_mape_percent"]
    result,batteries = [],[]
    for name,g in gates.items():
        for field in fields:
            paired = {(fold,seed):sum(w*float(cell[(fold,seed,v)][field]) for v,w in g["coefficients"].items()) for fold in cfg["folds"] for seed in cfg["seeds"]}
            result.append({"contrast":name,"horizon_metric":field,"mean_gain_pp":st.mean(paired.values()),"positive_pairs":sum(v>0 for v in paired.values()),
                "positive_fold_means":sum(st.mean(paired[(f,s)] for s in cfg["seeds"])>0 for f in cfg["folds"]),"interpretation":"descriptive horizon audit; no separate selection gate"})
        gains = {}
        for f in cfg["folds"]:
            for s in cfg["seeds"]:
                rr={v:{r["battery_id"]:r for r in rows(OUT/f"fits/{v}/{f}/seed{s}/validation_per_battery.csv")} for v in g["coefficients"]}
                ref=next(iter(rr.values()))
                for b,r in ref.items():
                    short=sum(w*float(rr[v][b]["h50_mape_percent"]) for v,w in g["coefficients"].items())
                    # Missing support is an empty CSV cell, not a zero error.
                    raw=[rr[v][b]["long_mape_percent"] for v in g["coefficients"]]
                    if all(x != "" for x in raw):
                        long=sum(w*float(rr[v][b]["long_mape_percent"]) for v,w in g["coefficients"].items())
                        gains.setdefault(b,[]).append((short,long))
        for b,values in gains.items():
            short=st.mean(x[0] for x in values); long=st.mean(x[1] for x in values)
            batteries.append({"contrast":name,"battery_id":b,"short_gain_pp":short,"long_gain_pp":long,
                "opposing_signs":short*long<0,"both_improved":short>0 and long>0,"paired_appearances":len(values)})
    write(OUT/"HORIZON_EFFECTS.csv",result)
    write(OUT/"SHORT_LONG_BATTERY_EFFECTS.csv",batteries)
    coverage=[]
    for f in cfg["folds"]:
        rr=rows(OUT/f"fits/A/{f}/seed{cfg['seeds'][0]}/validation_per_battery.csv")
        for field in fields:
            valid=[r for r in rr if r[field] != ""]
            coverage.append({"fold":f,"horizon_metric":field,"supported_batteries":len(valid),"total_batteries":len(rr)})
    write(OUT/"HORIZON_SUPPORT.csv",coverage)
    print("M5_HORIZON_AUDIT_DONE")


if __name__ == "__main__":
    main()
