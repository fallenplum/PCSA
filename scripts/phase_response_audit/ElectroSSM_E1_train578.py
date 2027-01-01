"""Train-only raw V10 check. No training, labels or 192-point inputs.
Estimand: detectable change in the first stable current plateau (a proxy,
NOT an identified change in the commanded protocol). Trusted V10 pickles only.
Run from the PCSA checkout. See --help and the linked E1-E4 protocol.
"""
import argparse, csv, hashlib, io, json, math, pickle
from pathlib import Path
import numpy as np

ASSIGN_HASH = "2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95"
PFX=(10,25,50,100)
TH=(0.05,0.10,0.20)
def digest(b):
    return hashlib.sha256(b).hexdigest()

def load_split(a):
    # Normalize checkout line endings to the archived CRLF before checking.
    src=a.assignment.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
    if digest(src)!=ASSIGN_HASH:
        raise ValueError("assignment.csv differs from frozen V5b")
    frozen=list(csv.DictReader(io.StringIO(src.decode("utf-8"))))
    ids={x["name_sha256"]:x for x in frozen}
    if len(frozen)!=578 or len(ids)!=578 or len({x["group"] for x in frozen})!=271:
        raise ValueError("unexpected assignment")
    source={}
    with a.manifest.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["split"].strip()!="train" or row["eligible_for_phase1"].strip()!="True":
                continue
            name=row["file_name"].strip()
            h=digest(name.encode())
            if h not in ids or h in source:
                raise ValueError("unexpected or duplicate train ID")
            x=ids[h]
            if x["domain"]!=row["dataset"].strip() or int(row["aging_condition_id"])!=int(x["group"]):
                raise ValueError("group/domain mismatch")
            rel=Path(row["pkl_rel_path"].strip().replace(chr(92),"/"))
            if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower()!=".pkl":
                raise ValueError("invalid train path")
            check=row["pkl_sha256"].strip().lower()
            if len(check)!=64:
                raise ValueError("missing raw checksum")
            source[h]=(rel,check)
    if set(ids)!=set(source):
        raise ValueError("not exactly 578 eligible training cells")
    return [(x,*source[x["name_sha256"]]) for x in frozen]

def detect(t,i):
    """First stable charge/discharge run using observed current only.
    Split at nonpositive/large dt, invalid samples, sign/level changes.
    |I|<0.02C is a low-current sample. No time interpolation.
    """
    t=np.asarray(t,float).ravel()
    i=np.asarray(i,float).ravel()
    nil=(np.nan,np.nan,False,False,False,False)
    if t.size!=i.size or t.size<3: return nil
    good=np.isfinite(t)&np.isfinite(i)
    if not good.any(): return nil
    st=np.where(~good,9,np.where(i>=.02,1,np.where(i<=-.02,-1,0)))
    dt=np.diff(t)
    ok=(dt>0)&(dt<=300)&good[1:]&good[:-1]
    if not ok.any(): return (np.nan,np.nan,bool((st==0).any()),False,False,False)
    maxgap=min(300.,5.*float(np.median(dt[ok])))
    cont=ok&(dt<=maxgap)
    # A large jump wholly inside a nonzero branch can be a new plateau.
    jump=np.abs(np.diff(i))>np.maximum(.05,.05*np.abs(i[:-1]))
    edges=np.flatnonzero((~cont)|(st[:-1]!=st[1:])|(jump&(st[1:]!=0)))+1
    bounds=np.r_[0,edges,len(t)]
    out={1:np.nan,-1:np.nan}
    rest=onset=plateau_step=False
    last=None
    for u,v in zip(bounds[:-1],bounds[1:]):
        k=st[u]
        if k==0 and v-u>=3 and t[v-1]-t[u]>=30:
            rest=True
            # Strict onset proxy only if last 3 previous measurements are loaded,
            # adjacent, and of the same polarity. Boundary at cycle start excluded.
            if u>=3 and cont[u-3:u].all() and abs(st[u-1])==1 and (st[u-3:u]==st[u-1]).all():
                onset=True
        if abs(k)!=1 or v-u<3: continue
        j=u+int(np.searchsorted(t[u:v]-t[u],60.,side="left"))
        j=max(u+2,j)
        if j>=v: continue
        z=np.abs(i[u:j+1])
        med=float(np.median(z))
        if med<.05 or np.max(np.abs(z-med))>max(.02,.03*med): continue
        if np.isnan(out[k]): out[k]=med
        if last is not None and last[0]==u and cont[u-1] and abs(k*med-last[1])>=.10:
            plateau_step=True
        last=(v,k*med)
    return (out[1],out[-1],bool((st==0).any()),rest,onset,plateau_step)

def change(x,delta):
    # First 3 available cycles form an early reference, then require at least
    # four evaluable later cycles and two adjacent changes in the same direction.
    x=np.asarray(x,float)
    idx=np.flatnonzero(np.isfinite(x))
    if len(idx)<7:return None
    ref=np.median(x[idx[:3]])
    d=x[idx[2]+1:]-ref
    cut=max(delta,delta*abs(ref))
    pos=(d>=cut)
    neg=(d<=-cut)
    return bool(np.any((pos[:-1]&pos[1:])|(neg[:-1]&neg[1:])))

def joint(x,y):
    if x is True or y is True: return True
    if x is None or y is None: return None
    return False

def scan_cell(obj):
    q=float(obj.get("nominal_capacity_in_Ah") or 0.)
    if not math.isfinite(q) or q<=0: raise ValueError("missing nominal capacity, supply verified train metadata")
    obs=np.full((100,6),np.nan)
    seen=set()
    for raw in obj["cycle_data"]:
        c=int(raw.get("cycle_number",0) or 0)
        if not 1<=c<=100:continue
        if c in seen: raise ValueError("duplicate cycle_number")
        seen.add(c)
        t=raw.get("time_in_s",[])
        cur=np.asarray(raw.get("current_in_A",[]),float).ravel()
        if len(cur)<3 or np.size(t)!=len(cur):continue
        t=np.asarray(t,float).ravel()
        if (np.isfinite(cur)&np.isfinite(t)).sum()<3: continue
        obs[c-1]=detect(t,cur/q)
    return obs

def summ(arr):
    n=len(arr)
    yes=sum(z is True for z in arr)
    no=sum(z is False for z in arr)
    return [yes,no,n-yes-no,round(100*yes/n,4),round(100*yes/(yes+no),4) if yes+no else "NA"]

def aggregate(records):
    out=[]
    for group in ["ALL"]+sorted({k[0] for k in records}):
        rows=[v for k,v in records.items() if group=="ALL" or k[0]==group]
        for s in PFX:
            x=np.asarray(rows)[:,:s,:]
            base=dict(domain=group,S=s,n_cells=len(x),n_observed_cycles=int(np.isfinite(x[:,:,2]).sum()))
            for j,k in enumerate(["low_sample","low_run","after_load","loaded_steps"],2):
                base[k+"_cycles"]=int(np.nansum(x[:,:,j]))
                base[k+"_cells"]=int((np.nansum(x[:,:,j],axis=1)>0).sum())
            for th in TH:
                ch=[change(y[:,0],th) for y in x]
                ds=[change(y[:,1],th) for y in x]
                either=[joint(u,v) for u,v in zip(ch,ds)]
                for name,values in zip(["charge","discharge","either"],[ch,ds,either]):
                    y,z,m,p,r=summ(values)
                    out.append(dict(**base,delta=th,branch=name,detected=y,no_detection=z,unresolved=m,
                                    detected_pct_all=p,detected_pct_evaluable=r))
    return out

def analytic():
    # Fixed-tau derivative for q(0)=0. tau in s. Current is constant over each interval.
    rng=np.random.default_rng(11)
    dt=np.exp(rng.normal(1.65,.95,660))
    u=np.repeat(rng.normal(size=22),30)
    u[100:150]=0.; u[198:227]=0.
    def seq(tau):
        q=s=0.
        z=[]; w=[]
        for d,i in zip(dt,u):
            b=d/tau; a=np.exp(-b)
            s=a*s+a*b*(q-i)
            q=a*q+(1-a)*i
            z.append(q);w.append(s)
        return np.array(z),np.array(w)
    eps=1.e-5
    err=[]
    for tau in [10,45,180,900]:
        fd=(seq(tau*np.exp(eps))[0]-seq(tau*np.exp(-eps))[0])/(2*eps)
        err.append(float(np.max(np.abs(fd-seq(tau)[1]))))
    assert max(err)<1.e-8
    root=np.array([4.493409457909064,7.725251836937707,10.90412165942890,14.06619391283147])
    report={"max_abs_error":max(err)}
    for k,tau in [("Fick", (root[0]/root)**2),("RC",np.array([900.,180.,45.,10.]))]:
        G=2*np.sqrt(tau[:,None]*tau[None,:])/(tau[:,None]+tau[None,:])
        report[k]={"ratio":float(tau[0]/tau[-1]),"design_cond":float(np.sqrt(np.linalg.cond(G))),
                   "max_pair_cos":float(np.diag(G,1).max())}
    return report

def tests():
    assert change([1.]*10,.1) is False
    assert change([1.]*4+[2.]+[1.]*5,.1) is False
    assert change([1.]*4+[2.]*2+[1.]*4,.1) is True
    assert change([1.]*4+[2.,np.nan,2.]+[1.]*3,.1) is False
    assert change([np.nan]*10,.1) is None
    assert joint(None,False) is None and joint(True,None) is True
    t=np.arange(55)*5.
    i=np.r_[np.full(15,1.),np.full(15,1.5),np.zeros(10),np.full(15,-1.)]
    assert detect(t,i)==(1.,1.,True,True,True,True)
    partial=detect(t[:30],i[:30])
    assert partial[0]==1. and np.isnan(partial[1]) and partial[2:]==(False,False,False,True)
    assert not detect(np.r_[t[:30],t[30:]+1000.],i)[4]
    x=scan_cell({"nominal_capacity_in_Ah":2.,"cycle_data":[dict(cycle_number=c,time_in_s=t,current_in_A=i*2) for c in range(1,102)]})
    assert x.shape==(100,6) and (x[:,0]==1.).all()
    rows=aggregate({("d",0):x})
    assert len(rows)==72 and rows[0]["no_detection"]==1 and rows[-1]["after_load_cycles"]==100
    print(json.dumps(analytic(),indent=2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root",type=Path)
    ap.add_argument("--assignment",type=Path,default=Path("reports/phase_v5b/assignment.csv"))
    ap.add_argument("--manifest",type=Path,default=Path("reports/birole_pr_mamba_phase0r_audit/split_manifest.csv"))
    ap.add_argument("--out",type=Path)
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test:tests();return
    if not a.raw_root or not a.out:ap.error("set --raw-root and --out")
    if a.out.exists():raise FileExistsError(a.out)
    root=a.raw_root.resolve(strict=True)
    split=load_split(a)
    records={}
    for x,rel,expected in split:
        p=(root/rel).resolve(strict=True)
        p.relative_to(root)
        content=p.read_bytes()
        if digest(content)!=expected:raise ValueError("raw train checksum mismatch at index "+x["index"])
        # Only known, trusted, checksum-matched training files may be unpickled.
        records[(x["domain"],x["index"])]=scan_cell(pickle.loads(content))
        del content
        if len(records)%50==0:print("processed",len(records),flush=True)
    rows=aggregate(records)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"E1_train578.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    info={"train_raw_verified":len(records),"assignment_sha256":ASSIGN_HASH,"code_sha256":digest(Path(__file__).read_bytes()),
          "read_held_waveforms":False,"analytic_self_check":analytic(),
          "scope":"descriptive current proxy only, unknown schedules and missing data are not stable protocols"}
    (a.out/"receipt.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(next(r for r in rows if r["S"]==100 and r["domain"]=="ALL" and r["delta"]==.1 and r["branch"]=="either"))
if __name__=="__main__":main()
