import numpy as np
import torch
from scripts.mamba_flow_fair_confirmation.train import inputs as fair_inputs
from scripts.signal_only_4lodo_epo import metrics
def inputs(pack,index,device):
 out=fair_inputs(pack,index,device)
 out["reference"]=torch.as_tensor(np.ascontiguousarray(pack["reference"][index]),dtype=torch.float32,device=device)
 out["query_records"]=torch.as_tensor(np.ascontiguousarray(pack["query_records"]),dtype=torch.int64,device=device)
 return out
@torch.no_grad()
def predict(model,pack,device="cuda",microbatch=8):
 model.eval();qs=[];aa=[]
 for start in range(0,len(pack["raw"]),microbatch):
  out=model(**inputs(pack,slice(start,start+microbatch),device),cutoff=100)
  qs.append(out["queries"].float().cpu().numpy());aa.append(out["anchor"].float().cpu().numpy())
 q=np.concatenate(qs);a=np.concatenate(aa)
 return {"queries":q.astype(np.float64),"learned_anchor":a.astype(np.float64),"prediction":metrics.dense_from_queries(q)}

