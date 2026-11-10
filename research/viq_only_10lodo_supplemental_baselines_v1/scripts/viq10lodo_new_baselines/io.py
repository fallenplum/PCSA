import numpy as np
import torch
from scripts.viq10lodo import io as base_io
from . import common as c
from scripts.signal_only_4lodo_epo import metrics
ARCHIVE_FIELDS=base_io.ARCHIVE_FIELDS
def inputs(pack,index,device):
 out=base_io.inputs(pack,index,device)
 out["query_records"]=torch.as_tensor(np.ascontiguousarray(pack["query_records"]),dtype=torch.int64,device=device)
 return out
@torch.no_grad()
def predict(model,pack,device="cuda",microbatch=8):
 model.eval();qs=[];aa=[]
 for start in range(0,len(pack["raw"]),microbatch):
  out=model(**inputs(pack,slice(start,start+microbatch),device))
  qs.append(out["queries"].float().cpu().numpy());aa.append(out["anchor"].float().cpu().numpy())
 q=np.concatenate(qs);a=np.concatenate(aa)
 if q.shape[1]!=128: raise ValueError("SAMBAMIXER_QUERY_OUTPUT_GEOMETRY")
 return {"queries":q.astype(np.float64),"learned_anchor":a.astype(np.float64),"prediction":metrics.dense_from_queries(q)}
def archive_prediction(path,output,pack):
 c.save_npz(path,**output,**{k:pack[k] for k in ["target_encoded","score_mask","legacy_score_mask","ids","domains","loss_mask","anchor_label_encoded","anchor_capacity_state","scaler_sha256","query_records"]})

