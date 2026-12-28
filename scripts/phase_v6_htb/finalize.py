"""Post-run byte audit and small deployment diagnostics. No raw cache export."""
import sys,time
from pathlib import Path
paths=set()
def guard(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes)):
        return
    name=str(args[0])
    if name.endswith((".npz",".npy",".pt",".pth",".pkl")):
        if any(k in name.lower() for k in ["bundle","val_183","test_171","notest"]):
            raise RuntimeError("forbidden data input")
        paths.add(name)

sys.addaudithook(guard)
from screen import *
from scores import calibrate,leverage,logo
from quick import distance
from diagnostics import physical
import hashlib


def checks():
    rng=np.random.default_rng(2026)
    x=rng.normal(size=(24,10))
    x[1,2]=np.nan
    g=np.repeat(np.arange(8),3)
    fit=np.arange(21)
    held=np.arange(21,24)
    def score():
        return logo(lambda a,b:distance([x],g,a,b),fit,held,g)
    s=score()
    x[22:]*=100
    x[1:3]*=100
    assert s[0]==score()[0]
    before=score()
    x[22:]*=300
    after=score()
    assert before[21]==after[21]
    np.testing.assert_array_equal(before[fit],after[fit])
    for val in [np.zeros(24),np.full(24,np.nan)]:
        assert (calibrate(val,g,fit)[1]==1).all()
    before[21]=np.nan
    rank,t,hi,ok,q=calibrate(before,g,fit)
    assert t[21]==1 and rank[21]==0 and not ok[21] and not hi[21]
    return True


def main():
    test()
    checks()
    pre=f.read(OUT/"progress.json")
    assert pre["prereg"]==f.sha(ROOT/"preregistration.json")
    assert f.sha(ROOT/"ElectroSSM_V6_risk.py")==PRE["helper_sha256"]
    prep,rec,_,_=f.manifests(OLD)
    for name,h in prep["files"].items():
        assert f.sha(OLD/name)==h
    receipts=[]
    for r in rec:
        folder=OLD/("f{fold}_s{seed}_{arm}".format(**r))
        assert r==f.read(folder/"done.json")
        for name in ["e60.pt","resume.pt"]:
            assert f.sha(folder/name)==r["files"][name]
        receipts.append(dict(arm=r["arm"],seed=r["seed"],fold=r["fold"],lock=r["lock"],
               order=r["order"],e60_sha=r["files"]["e60.pt"],resume_sha=r["files"]["resume.pt"]))
    f.emit(OUT/"source_receipts.csv",receipts)
    d=load()
    w=d["w"]/578
    check=d["check"]
    scores=d["scores"]
    timeline=[]
    for s in ["all","SNL","Stanford_2","RWTH"]:
        weights=w if s=="all" else w*(d["dom"]==s)
        weights=weights/weights.sum()
        b=d["aux"][:,1,:,0,-1]
        raw=d["mom"][:,0,0,:,:3,-1]
        for key,t in [("full",1.),("w25",.25),("w50",.5),("w75",.75)]:
            err=raw[:,:,0]-2*t*raw[:,:,1]+t*t*raw[:,:,2]
            ix=["full","w25","w50","w75"].index(key)
            np.testing.assert_allclose(err,check[:,ix],atol=1e-12)
        for ix,key in enumerate(["full","w25","w50","w75","H500","H500_w25"]):
            timeline.append(dict(scope=s,rule=key,mse=weights@check[:,ix].mean(1)*1e6,
                minus_G7=weights@(check[:,ix]-b).mean(1)*1e6))
    f.emit(OUT/"baselines.csv",timeline)
    rows=[]
    for m,name in enumerate(NAMES):
        rank,t,hi,ok=scores[:,m].transpose(2,0,1)
        for j,s in enumerate(f.PREFIX):
            msk=d["j"]==j
            rows.append(dict(score=name,S=s,n=int(msk.sum()),valid=int(ok[msk].sum()),
                mean_t=t[msk].mean(),t1=(t[msk]==1).mean(),p05=np.quantile(t[msk],.05),
                p50=np.quantile(t[msk],.5),p95=np.quantile(t[msk],.95)))
    f.emit(OUT/"trust.csv",rows)
    state=f.read(OUT/"decision.json")
    assert state["verdict"]=="NO-GO" and state["selected"] is None
    assert len(f.rows(OUT/"forward.csv"))==50
    for file in paths:
        assert Path(file).resolve().is_relative_to(OLD) or Path(file).resolve().is_relative_to(ROOT)
    scripts={p.name:f.sha(p) for p in ROOT.glob("*.py")}
    f.emit(OUT/"verification.json",dict(base=PRE["version"],scripts=scripts,
         old_files=prep["files"],original_lock=f.sha(OLD/"preflight.json"),
         risk_naive_pass=True,adversarial_group_and_held_invariance=True,missing_and_degenerate=True,
         C1_verified=0,preexisting_runs=75,forward_models=50,trained_units=0,
         postcheck_verified_resume_and_e60=75,postcheck_prohibited_file_access=0,
         observed_postcheck_cache_files=len(paths),screening="exploratory",
         input_source="phase6_v5b_3abf27c via phase6_v5c_05e0be5/frozen.py",
         hashes={p.name:f.sha(p) for p in OUT.iterdir() if p.name!="verification.json"}))
    print("PASS postcheck",len(paths))

if __name__=="__main__":
    main()
