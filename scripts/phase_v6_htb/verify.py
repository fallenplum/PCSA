"""Recheck archived evidence with Python + NumPy only, no torch or GPU."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/"reports/phase_v6_htb"
sys.path.insert(0,str(REPO))
import risk_stats


def rows(name):
    with (OUT/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eq(x,y):
    np.testing.assert_allclose(float(x),float(y),atol=1e-6,rtol=1e-10)


def main():
    risk_stats.test()
    check,decision,lock=map(read,["verification","decision","selection"])
    pre=read("preregistration")
    assert sha(REPO/"HTB-ElectroSSM_V6_Codex实验Prompt.md")==pre["prompt_sha256"]
    assert sha(OUT/"preregistration.json")==lock["prereg"]==read("progress")["prereg"]
    assert decision["frozen_config"]==pre and decision["candidates"]==lock["candidates"]
    for name,h in check["scripts"].items():
        assert sha((REPO if name.startswith("Electro") else HERE)/name)==h,name
    for name,h in check["hashes"].items():
        assert sha(OUT/name)==h,name
    receipts=json.loads((REPO/"reports/phase_v5b/summaries/receipts.json").read_text())
    by_key={(r["fold"],r["seed"],r["arm"]):r for r in receipts}
    assert len(rows("source_receipts"))==len(by_key)==75 and len(rows("forward"))==50
    for r in rows("source_receipts")+rows("forward"):
        ref=by_key[int(r["fold"]),int(r["seed"]),r["arm"]]
        assert r["e60_sha"]==ref["files"]["e60.pt"] and r["resume_sha"]==ref["files"]["resume.pt"]
        assert r.get("order",r.get("paired_order"))==ref["order"]
        assert float(r.get("delta_max",0))<=2e-6 and float(r.get("outer_max",0))<.002
    assert read("progress")["valid"]==[578,578,575,578]
    def key(r):
        return (r["encoder"],r["score"],r["rule"],r["seed"])
    soft={key(r):r for r in rows("soft")}
    assert len(soft)==144
    for r in rows("areas"):
        s=soft[key(r)]
        eq(r["random_area"],(float(s["B"])+float(s["full"]))/2)
        eq(float(r["area"])-float(r["random_area"]),s["excess_area"])
        assert float(r["lower_bound"])<=float(r["area"])+1e-7
    for r in rows("curves"):
        if float(r["coverage"]) in (0,1):
            k=key(r)
            s=soft[k if k[-1]!="mean" else (*k[:-1],"all")]
            eq(r["risk"],s["full" if float(r["coverage"]) else "B"])
    for r in rows("intervals"):
        s=soft[(*key(dict(r,seed="all")),)]
        eq(s[r["metric"]],r["estimate"])
    for r in rows("domains"):
        if r["scope"]=="Train_578":
            s=soft[key(dict(r,seed="all"))]
            for ref in risk_stats.REFS:
                eq(r[ref],s[ref])
    for c in decision["candidates"]:
        ck=("A0",c["name"],"bounded")
        s=soft[(*ck,"all")]
        wins=sum(float(soft[(*ck,str(seed))]["gate_minus_equal_S"])<0 for seed in pre["seeds"])
        assert wins==c["seed_wins"]
        passes=(float(s["excess_area"])<0 and float(s["gate_minus_full"])<0 and
                float(s["gate_minus_equal_S"])<0 and float(s["gate_minus_B"])<0 and wins>=4)
        assert passes==c["numerical_pass"]
    assert decision["verdict"]=="NO-GO" and not any(c["eligible"] for c in lock["candidates"])
    assert not decision["stage1_authorized"] and check["trained_units"]==0
    assert len(rows("leave_one_out"))==4*276
    for r in rows("physical"):
        eq(r["valid_cycles"],sum(int(r[k]) for k in ["strict_cycles","reverse","multiple","incomplete"]))
    print("PASS 75 receipts, 50 frozen forwards, hashes, soft controls, endpoints and NO-GO")


if __name__=="__main__":
    main()
