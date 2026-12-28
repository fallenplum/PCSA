"""Offline consistency checks for small V5c artifacts. No PyTorch dependency."""
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys
from aggregate_audit import compute_hard_switch_aggregate

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ElectroSSM_V5c_cache_check import manifests,epochs,SEEDS

A=ROOT/"reports/phase_v5b"
B=ROOT/"reports/phase_v5c"


def get(name):
    with (B/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def eq(x,y):
    assert isclose(float(x),float(y),abs_tol=1e-7,rel_tol=1e-10),(x,y)


def verify():
    audit=json.loads((B/"validation.json").read_text())
    pre=json.loads((B/"cache_check.json").read_text())
    assert pre["cache"]["matched_e60"]==75 and pre["cache"]["status"]=="verified_shapes"
    assert all(x=="ok" for x in pre["cache"]["data"].values())
    assert audit["pairs"]==2309 and audit["paired_draws"]==10000
    for file,h in audit["scripts"].items():
        assert hashlib.sha256((Path(__file__).parent/file).read_bytes()).hexdigest()==h
    ep=epochs(manifests(A)[3])
    for r in get("epoch_gaps"):
        key={"Train_578":"all","SNL":"SNL","non_SNL":"other_544"}.get(r["scope"])
        if key and r["seed"]=="mean":
            eq(r["A0_minus_G7"],ep[int(r["epoch"])][key])
    scores={(r["scope"],r["model"]):float(r["mse"]) for r in get("models")}
    seeds={(r["scope"],int(r["seed"])):r for r in get("seed_scores")}
    parts=defaultdict(list)
    for r in get("bands"):
        parts[r["scope"],r["model"]].append(float(r["contribution"]))
    assert len(scores)==16*21 and len(seeds)==80
    for (scope,m),value in scores.items():
        eq(value,mean(float(seeds[scope,z][m]) for z in SEEDS))
        eq(value,sum(parts[scope,m]))
    for r in compute_hard_switch_aggregate(A)[1]:
        eq(r["hard_H_mse"],seeds[r["scope"],r["seed"]][r["encoder"]+"_H"+str(r["H"])])
    for r in get("paired"):
        eq(r["difference"],scores[r["scope"],r["model"]]-scores[r["scope"],r["reference"]])
        assert float(r["lo"])<=float(r["hi"])
    for r in get("seed_decomposition"):
        eq(r["mse"],float(r["mean_prediction_error2"])+float(r["seed_variance"]))
        if r["scope"]!="remaining7":
            eq(r["mse"],scores[r["scope"],r["model"]])
    for r in get("mixture_identity"):
        s,a=r["scope"],r["encoder"]
        eq(float(r["reweight"])+float(r["disagreement"]),scores[s,a+"_w50"]-scores[s,a+"_smooth"])
    for a in ("A0","Local"):
        # Recover the global quadratic independently from G7, the midpoint and the endpoint.
        def mse(key):
            return scores["Train_578",key]
        den=2*(mse(a)+mse("G7")-2*mse(a+"_w50"))
        num=(den+mse("G7")-mse(a))/2
        w=max(0,min(1,num/den)) if den else 0
        eq(w,audit["oracle"][a]["weight"])
        eq(mse(a+"_oracle"),mse("G7")-2*num*w+den*w*w)
        for val in [25,50,75]:
            t=val/100
            eq(mse(a+"_w"+str(val)),mse("G7")-2*num*t+den*t*t)
    assert len(get("condition_gaps"))==271*3 and len(get("leave_one_out"))==276
    assert len(get("inference"))==5
    for r in get("same_prefix_signs"):
        assert int(r["pairs"])==435 and int(r["cells"])==115 and int(r["groups"])==103
    print("Verified 21 models x 16 scopes, 480 switches, oracle weights, decompositions and epoch gaps.")


if __name__=="__main__":
    verify()
