"""V5c. Verify V5b receipts before deserializing any Train_578 tensors."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ElectroSSM_V5c_cache_check import ARMS, SEEDS, manifests, digest

BASE = "05e0be542ec0c834ab3423e8f8a8ba212afd0fc0"
CORE = {"CALCE","HUST","ISU_ILCC","MATR","SNL","Stanford_2","Tongji"}
PREFIX = [10,25,50,100]
BANDS = ["1-200","201-500","501-1000","1001+"]
PAIRS = [(0,1),(0,2),(1,2)]
EPOCHS = [10,30,60]


def sha(path):
    with path.open("rb") as f:
        return digest(f)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def emit(path, values):
    if path.suffix == ".json":
        path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                        encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(values)


def trusted(path, expected):
    with path.open("rb") as f:
        if digest(f) != expected:
            raise ValueError(f"unverified input {path}")
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=False)


def avg(x, axis=0):
    n = np.isfinite(x).sum(axis)
    return np.divide(np.nansum(x,axis), n, out=np.full(n.shape,np.nan), where=n>0)


def scopes(dom):
    full = np.ones(dom.size,bool)
    yield "Train_578",full,False
    yield "10_domains",full,True
    for label, names in [("core7",CORE),("other6",CORE-{"Stanford_2"})]:
        sel = np.isin(dom, sorted(names))
        yield label+"_cell",sel,False
        yield label+"_domain",sel,True
    for d in np.unique(dom):
        yield str(d),dom==d,False


def scope_mean(x, dom, mask, equal):
    if not equal:
        return avg(x[mask])
    return avg(np.stack([avg(x[dom==d]) for d in np.unique(dom[mask])]))


def inputs(root, archive):
    prep, receipts, _, _ = manifests(archive)
    complete = archive/"summaries/complete.json"
    assert sha(complete) == "e26f279706a9348e5de8e02aa0f18829011c766d2d0e72a906680ff2d28ac6c7"
    for file,h in read(complete)["files"].items():
        assert sha(archive/"summaries"/file)==h
    assert sha(root/"assignment.csv")==prep["files"]["assignment.csv"]
    data = trusted(root/"train.pt",prep["files"]["train.pt"])
    assignment = rows(archive/"assignment.csv")
    assert len({r["name_sha256"] for r in assignment})==578
    for i,r in enumerate(assignment):
        assert (i,data["domains"][i],data["groups"][i],data["fold"][i]) == (
            int(r["index"]),r["domain"],int(r["group"]),int(r["fold"]))
    for k in range(5):
        f = f"fold{k}.pt"
        fold = trusted(root/f,prep["files"][f])
        held,fit = np.where(data["fold"]==k)[0],np.where(data["fold"]!=k)[0]
        assert np.array_equal(fold["held"],held) and np.array_equal(fold["fit"],fit)
        assert not set(data["groups"][fit]) & set(data["groups"][held])
    assert len(set(data["groups"]))==271 and np.isfinite(data["anchor"]).all()
    assert list(prep["prefixes"])==PREFIX
    return data, receipts


def read_predictions(root, archive):
    data, receipts = inputs(root, archive)
    n=578
    # Seed, arm and horizon axes remain separate through all pointwise comparisons.
    pred=np.empty((n,4,5,3,5000),np.float32)
    outer=np.full((3,n,4,5,3),np.nan)
    for unit in receipts:
        k,seed,arm=unit["fold"],unit["seed"],unit["arm"]
        d = root/f"f{k}_s{seed}_{arm}"
        assert unit==read(d/"done.json") and unit["epochs"]==60
        held = np.where(data["fold"]==k)[0]
        z,a=SEEDS.index(seed),ARMS.index(arm)
        for e,epoch in enumerate(EPOCHS):
            f=f"e{epoch}.pt"
            obj=trusted(d/f,unit["files"][f])
            outer[e,held,:,z,a]=obj["outer"]
            if epoch==60:
                assert obj["delta"].shape == (len(held),4,5000)
                assert np.isfinite(obj["delta"]).all()
                pred[held,:,z,a]=obj["delta"]
            else:
                assert "delta" not in obj
    data.pop("wave")
    return data, pred, outer


def trajectories(data, pred):
    labels=data["labels"]
    y=labels["soh_target"].numpy().astype(float)
    valid=labels["soh_label_valid"].numpy().astype(bool)
    stop=labels["eol_cycle_number"].numpy()
    for i in range(len(y)):
        for j,s in enumerate(PREFIX):
            idx=np.flatnonzero(valid[i,s:int(stop[i])])
            if not valid[i,s-1] or not idx.size:
                continue
            assert idx[-1]<5000
            yield i,j,idx+1,y[i,s+idx]-y[i,s-1],pred[i,j][:,:,idx].astype(float)


def validate(data,pred,outer,archive):
    shape=(578,4,5,3)
    score=np.full(shape,np.nan)
    part=np.full(shape+(4,),np.nan)
    cond=np.full_like(part,np.nan)
    for i,j,h,y,x in trajectories(data,pred):
        err=(x-y)**2*1e6
        score[i,j]=err.mean(-1)
        for b,take in enumerate(np.split(err,np.searchsorted(h,[201,501,1001]),axis=-1)):
            part[i,j,:,:,b]=take.sum(-1)/len(h)
            if take.shape[-1]:
                cond[i,j,:,:,b]=take.mean(-1)
    ok=np.isfinite(score[:,:,0,0])
    assert ok.sum()==2309 and (np.isfinite(outer)==ok[None,:,:,None,None]).all()
    np.testing.assert_allclose(score,outer[-1],rtol=1e-10,atol=1e-7)
    np.testing.assert_allclose(part.sum(-1),score,rtol=1e-10,atol=1e-7)
    scores=avg(score,1)
    contributions=avg(part,1)
    conditions=avg(cond,1)
    epoch_scores=avg(outer,2)
    dom=data["domains"]
    table={}
    for name,mask,eq in scopes(dom):
        table[name]=[scope_mean(x,dom,mask,eq) for x in (scores,contributions,conditions,*epoch_scores)]
    maximum={}
    counts={}
    def compare(path,actual,expected):
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-7)
        if np.isfinite(expected):
            maximum[path]=max(maximum.get(path,0.),float(abs(actual-expected)))
    for file in ("seeds","band_seeds","epochs"):
        lines=rows(archive/"summaries"/(file+".csv"))
        counts[file]=0
        for r in lines:
            if file=="epochs" and r["split"]!="outer":
                continue
            sc,pt,cn,*ep=table[r["scope"]]
            z=SEEDS.index(int(r["seed"])) if r["seed"]!="mean" else None
            counts[file]+=1
            if file=="band_seeds":
                b=BANDS.index(r["band"])
                alt,ref=map(ARMS.index,r["comparison"].split("-"))
                vals=cn[z,:,b]
                compare(file,pt[z,alt,b]-pt[z,ref,b],float(r["contribution"]))
                compare(file,vals[alt]-vals[ref],float(r["conditional_gap"]))
            else:
                x=sc if file=="seeds" else ep[EPOCHS.index(int(r["epoch"]))]
                vals=x[z] if z is not None else x.mean(0)
                for ref,alt in PAIRS:
                    compare(file,vals[alt]-vals[ref],float(r[ARMS[alt]+"-"+ARMS[ref]]))
            for a,arm in enumerate(ARMS):
                compare(file,vals[a],float(r[arm]))
    assert counts==dict(seeds=80,band_seeds=960,epochs=288)
    return epoch_scores,dict(base=BASE,valid_prefixes=ok.sum(0).tolist(),pairs=int(ok.sum()),
        jobs=75,checked_rows=counts,max_abs_differences=maximum,
        outer_max=float(np.nanmax(abs(score-outer[-1]))),torch=str(torch.__version__),
        numpy=np.__version__,assignment_order=True,held_order=True,group_overlap=0)
