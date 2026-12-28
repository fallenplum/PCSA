"""Optional inference-only cost measurement on a fixed held batch, never fitting."""
from pathlib import Path
import os
import sys
import time
import statistics
import torch
import numpy as np
from frozen import inputs, trusted, read, sha, emit, ARMS

root=Path(os.environ["V5_ROOT"]).resolve()
out=Path(os.environ["V5_REPORT"]).resolve()
sys.path.insert(0,str(root))
data,units=inputs(root,root)
gate=read(root/"preflight.json")
assert all(sha(root/f)==v for f,v in gate["code"].items())
from prepare_oof import lite
from v5b_models import build_v5b_model, count_v5b_params

lite.set_strict_fp32_determinism()
dev=torch.device("cuda:0")
fold=trusted(root/"fold0.pt",read(root/"prepared.json")["files"]["fold0.pt"])
ids=fold["held"][:32]
wave={k:v[ids].to(dev) for k,v in data["wave"].items()}
macro=fold["ev"][:len(ids)].to(dev)
stats={k:v.to(dev) for k,v in fold["stats"].items()}
mat=torch.from_numpy(lite.build_b3_interp_matrix_fp64().astype(np.float32)).to(dev)
models={}
params={}
for a in ARMS:
    unit=next(u for u in units if u["arm"]==a and u["fold"]==0 and u["seed"]==7)
    state=trusted(root/f"f0_s7_{a}/resume.pt",unit["files"]["resume.pt"])
    assert state["epoch"]==60 and state["lock"]==unit["lock"]==sha(root/"preflight.json")
    model=build_v5b_model(a,7,dev)
    model.load_state_dict(state["model"],strict=True)
    models[a]=model.eval()
    params[a]=count_v5b_params(model)["active_infer_params"]


@torch.no_grad()
def run(names):
    pred=[lite._eval_variant_predictions(models[a],wave,macro,stats,mat,dev)[0] for a in names]
    if len(names)==1:
        return pred[0]
    u=np.clip((np.arange(1,5001)-200)/800,0,1)
    return pred[0]+(1-3*u**2+2*u**3)*(pred[1]-pred[0])


results=[]
for names in [("G7",),("A0",),("Local",),("G7","A0"),("G7","Local")]:
    run(names)
    times=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=torch.cuda.memory_allocated()
    for _ in range(7):
        t=time.perf_counter()
        run(names)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
    results.append(dict(paths="+".join(names),cells=len(ids),prefixes=4,passes=len(names),
                        active_params=sum(params[a] for a in names),median_ms=statistics.median(times),
                        min_ms=min(times),max_ms=max(times),gpu=torch.cuda.get_device_name(0),
                        peak_extra_MiB=(torch.cuda.max_memory_allocated()-start)/2**20))
emit(out/"inference.csv",results)
print(results)
