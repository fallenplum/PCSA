"""Train-only preflight. Write progress before long inference."""
import os,time,json,hashlib,warnings
from pathlib import Path
START=time.time()
import numpy as np
import frozen as f
from scipy.spatial.distance import cdist

ROOT=Path(os.environ["V6"])
OLD=Path(os.environ["B"])
OUT=ROOT/"out"
PRE=f.read(ROOT/"preregistration.json")
groups=None
def block(x,ref):
    med=np.nanmedian(x[ref],axis=0)
    fill=np.where(np.isfinite(x),x,np.nan_to_num(med))
    q=np.percentile(fill[ref],[25,75],axis=0)
    std=fill[ref].std(0)
    scale=np.where(q[1]>q[0],q[1]-q[0],np.where(std>0,std,1))
    return np.c_[(fill-np.nan_to_num(med))/scale,~np.isfinite(x)]/np.sqrt(2*x.shape[1])

def distance(blocks,g,ref,query):
    x=np.column_stack([block(b,ref) for b in blocks])
    ix=np.argsort(g[ref])
    ids=ref[ix]
    _,start=np.unique(g[ids],return_index=True)
    nearest=np.minimum.reduceat(cdist(x[query],x[ids]),start,axis=1)
    return np.partition(nearest,4,axis=1)[:,:5].mean(1)

def rc_summary(w):
    st=w["step_id"].numpy()
    ok=w["cyc_valid"].numpy()
    v=np.abs(w["x9"].numpy()[...,[0,5,6,7,8]].astype(float))
    blocks=[]
    for state in (0,2):
        use=(st==state)&ok[...,None]
        means=np.nanmean(np.where(use[...,None],v,np.nan),axis=2)
        blocks.append(np.stack([np.nanmedian(means[:,:s],1) for s in f.PREFIX],1))
    return np.concatenate(blocks,-1)

def main():
    progress={"start":START,"prereg":f.sha(ROOT/"preregistration.json"),"times":{}}
    def log(label):
        progress["times"][label]=time.time()-START
        f.emit(OUT/"progress.json",progress)
        print(label,progress["times"][label],flush=True)
    log("locked")
    data,rec=f.inputs(OLD,OLD)
    g=data["groups"]
    log("inputs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        rc=rc_summary(data["wave"])
    np.save(ROOT/"rc.npy",rc)
    k=data["fold"]
    progress["pilot_distance"]=distance([rc[:,0]],g,np.where(k!=0)[0],np.where(k==0)[0]).mean()
    log("P_RC_initial")
    pred=np.empty((578,4,5,3,5000),np.float32)
    outer=np.full((578,4,5,3),np.nan)
    for r in rec:
        a,z=f.ARMS.index(r["arm"]),f.SEEDS.index(r["seed"])
        folder=OLD/("f{fold}_s{seed}_{arm}".format(**r))
        assert r==f.read(folder/"done.json")
        state=f.trusted(folder/"e60.pt",r["files"]["e60.pt"])
        held=k==r["fold"]
        assert state["delta"].shape==(held.sum(),4,5000) and np.isfinite(state["delta"]).all()
        pred[held,:,z,a]=state["delta"]
        outer[held,:,z,a]=state["outer"]
    log("75_predictions")
    e=np.full_like(outer,np.nan)
    reg=np.full_like(outer,np.nan)
    anchors=[]
    for i,j,h,y,x in f.trajectories(data,pred):
        anchor=float(data["labels"]["soh_target"][i,f.PREFIX[j]-1])
        anchors.append((anchor,data["anchor"][i,j]))
        e[i,j]=((x-y)**2).mean(-1)*1e6
        u=np.clip((h-200)/800,0,1)
        d=x[:,0]-x[:,2]
        for ix,w in enumerate([1-3*u*u+2*u**3,h<=500,.25*(h<=500)]):
            reg[i,j,:,ix]=((x[:,2]+w*d-y)**2).mean(-1)*1e6-e[i,j,:,2]
    np.testing.assert_allclose(e,outer,atol=1e-7,rtol=1e-10)
    ok=np.isfinite(e[:,:,0,0])
    assert ok.sum(0).tolist()==[578,578,575,578]
    base=f.avg(e,1).mean((0,1))
    snl=f.avg(reg[data["domains"]=="SNL"],1).mean((0,1))
    smooth=base[2]+f.avg(reg,1).mean((0,1))[0]
    np.testing.assert_allclose([*base,smooth,*snl],[1000.255,982.399,847.566,791.456,65.682,82.107,-1.272],atol=.001)
    a,b=np.array(anchors).T
    progress.update(base=base.tolist(),smooth=smooth,SNL=snl.tolist(),anchor_max=float(abs(a-b).max()),
                    median_soh=float(np.median(a)),valid=ok.sum(0).tolist(),outer_max=float(np.nanmax(abs(e-outer))))
    log("regression")
    assert .7<np.median(a)<1.2
    np.testing.assert_allclose(a,b,atol=1e-6)

if __name__=="__main__":
    main()
