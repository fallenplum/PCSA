"""Array adapters exposing only legal input-derived correspondence to the model."""
import numpy as np
import torch
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics


def inputs(pack,index,device,*,regional=True):
    result=fair.inputs(pack,index,device)
    if regional:
        result.update(ct_w=torch.as_tensor(np.ascontiguousarray(pack['ct_w'][index]),device=device),
            ct_features=torch.as_tensor(np.ascontiguousarray(pack['ct_features'][index]),device=device))
    return result


@torch.no_grad()
def predict(model,pack,device='cuda',microbatch=8,*,state_identity=False,zero_displacement=False):
    model.eval();queries=[];anchors=[]
    regional=hasattr(model,'ct_arm')
    for start in range(0,len(pack['raw']),microbatch):
        inp=inputs(pack,slice(start,start+microbatch),device,regional=regional)
        if regional:inp.update(state_identity=state_identity,zero_displacement=zero_displacement)
        out=model(**inp);queries.append(out['queries'].float().cpu().numpy().astype(np.float64));anchors.append(out['anchor'].float().cpu().numpy().astype(np.float64))
    q=np.concatenate(queries);a=np.concatenate(anchors)
    assert q.shape==(len(pack['raw']),128) and np.isfinite(q).all() and np.isfinite(a).all()
    return dict(queries=q,learned_anchor=a,prediction=metrics.dense_from_queries(q))
