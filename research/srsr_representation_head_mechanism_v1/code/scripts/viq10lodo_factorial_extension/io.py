"""Original VIQ-only inference, with no teacher products."""
import numpy as np
import torch
import time
from scripts.mamba_flow_fair_confirmation.train import inputs as original_inputs

def inputs(pack,index,device):
    result=original_inputs(pack,index,device)
    result["reference"]=torch.as_tensor(np.ascontiguousarray(pack["reference"][index]),dtype=torch.float32,device=device)
    return result
from scripts.signal_only_4lodo_epo import metrics
@torch.no_grad()
def predict(model,pack,device='cuda',microbatch=8):
    model.eval();queries=[];anchors=[]
    began=time.perf_counter()
    gpu=str(device).startswith('cuda')
    if gpu:
        event_start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        event_start.record()
    for start in range(0,len(pack['raw']),microbatch):
        out=model(**inputs(pack,slice(start,start+microbatch),device))
        queries.append(out['queries'].float().cpu().numpy().astype(np.float64));anchors.append(out['anchor'].float().cpu().numpy().astype(np.float64))
    q=np.concatenate(queries);a=np.concatenate(anchors)
    if gpu:
        end.record();end.synchronize()
    model.last_inference_cost=dict(cells=len(a),microbatch=microbatch,
        forward_microbatches=(len(a)+microbatch-1)//microbatch,
        wall_seconds=time.perf_counter()-began,
        cuda_event_seconds=event_start.elapsed_time(end)/1000. if gpu else None,
        scope='existing_microbatch_input_transfer_and_full_forward;shared_GPU_contention;no_extra_forward')
    assert q.shape==(len(pack['raw']),128) and np.isfinite(q).all() and np.isfinite(a).all()
    return dict(queries=q,learned_anchor=a,prediction=metrics.dense_from_queries(q))
