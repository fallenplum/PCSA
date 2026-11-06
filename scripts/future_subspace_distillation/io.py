"""Deployable prediction needs no teacher artifact."""
import numpy as np
import torch
from scripts.mamba_flow_fair_confirmation.train import inputs
from scripts.signal_only_4lodo_epo import metrics

@torch.no_grad()
def predict(model,pack,device='cuda',microbatch=8,*,fusion_zero=False):
    model.eval();queries=[];anchors=[]
    for start in range(0,len(pack['raw']),microbatch):
        inp=inputs(pack,slice(start,start+microbatch),device)
        if hasattr(model,'fsd_arm'):inp['fusion_zero']=fusion_zero
        out=model(**inp)
        queries.append(out['queries'].float().cpu().numpy().astype(np.float64))
        anchors.append(out['anchor'].float().cpu().numpy().astype(np.float64))
    q=np.concatenate(queries);a=np.concatenate(anchors)
    assert q.shape==(len(pack['raw']),128) and np.isfinite(q).all() and np.isfinite(a).all()
    return dict(queries=q,learned_anchor=a,prediction=metrics.dense_from_queries(q))
