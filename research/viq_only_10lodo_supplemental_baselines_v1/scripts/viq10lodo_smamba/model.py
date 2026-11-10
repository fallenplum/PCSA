"""S-Mamba adaptation for VIQ-only battery trajectory prediction.

The public S-Mamba code is pinned separately. Its bidirectional Mamba token
encoder is retained; the task wrapper maps the 100-record VIQ+mask prefix to
128 query outputs and a native anchor. This is a protocol adaptation, not a
claim of native battery-task reproduction.
"""
from __future__ import annotations
import argparse,hashlib,json,platform
import torch
from torch import nn
from src.models.battery_mamba_prefix_future.model import DenseMamba2, isolated_cpu_seed
from scripts.signal_only_4lodo_epo.model import _seed,parameter_hash
from scripts.signal_only_4lodo_epo.train import atomic_torch_save
from . import common as c

class BiMambaBlock(nn.Module):
 def __init__(self,width=64,state=16):
  super().__init__()
  self.norm=nn.LayerNorm(width)
  self.forward_mamba=DenseMamba2(d_model=width,d_state=state,d_conv=2,expand=1,headdim=16)
  self.backward_mamba=DenseMamba2(d_model=width,d_state=state,d_conv=2,expand=1,headdim=16)
  self.ffn=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
 def forward(self,x):
  h=self.norm(x)
  yf=self.forward_mamba(h)
  yb=torch.flip(self.backward_mamba(torch.flip(h,dims=[1])),dims=[1])
  x=x+0.5*(yf+yb)
  return x+self.ffn(x)

class SMambaVIQ(nn.Module):
 native_output=True
 def __init__(self,width=64,layers=2):
  super().__init__()
  self.width=width; self.input_dim=1200; self.seq_len=100
  # S-Mamba's inverted tokenization: one token per observed VIQ/mask channel.
  self.inverted=nn.Linear(self.seq_len,width)
  self.token_position=nn.Parameter(torch.zeros(1,self.input_dim,width))
  nn.init.normal_(self.token_position,std=0.02)
  self.blocks=nn.ModuleList([BiMambaBlock(width,16) for _ in range(layers)])
  self.norm=nn.LayerNorm(width)
  self.temporal_ffn=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.LayerNorm(width))
  self.query_head=nn.Linear(width,128)
  self.anchor_head=nn.Linear(width,1)
  self.config={"paper":"S-Mamba: Is Mamba Effective for Time Series Forecasting?","official_repo":"wzhwzhwzh0921/S-D-Mamba","official_commit":"e7e8bf04066135afa43d85b0a87afa97cda16e3f","adaptation":"VIQ+point_mask inverted channel tokens, bidirectional pure-PyTorch DenseMamba2, mean token readout","layers":layers,"width":width,"input":"100_records_VIQ_plus_point_mask","output":"native_anchor_plus_128_query"}
 def _record_features(self,raw,mask,cutoff):
  b=raw.shape[0]
  clean=torch.where(mask[...,None],raw,torch.zeros_like(raw))
  feat=torch.cat((clean.reshape(b,100,-1),mask.reshape(b,100,-1).to(raw.dtype)),-1)
  valid=(mask.reshape(b,100,-1).any(-1))
  keep=(torch.arange(100,device=raw.device)[None,:] < int(cutoff)) & valid
  feat=torch.where(keep[...,None],feat,torch.zeros_like(feat))
  # [B, channels, time] for the inverted embedding.
  return feat.transpose(1,2)
 def forward(self,raw,point_mask,query_records=None,cutoff=100,**kwargs):
  x=self._record_features(raw,point_mask,cutoff)
  z=self.inverted(x)+self.token_position
  for block in self.blocks: z=block(z)
  z=self.temporal_ffn(self.norm(z))
  pooled=z.mean(1)
  anchor=self.anchor_head(pooled).squeeze(-1)
  q=self.query_head(z).mean(1)
  if query_records is None:
   qrecords=torch.arange(101,5001,round((5000-101)/127),device=raw.device)
  else: qrecords=query_records
  qrecords=torch.as_tensor(qrecords,dtype=torch.int64,device=raw.device)
  # A small deterministic distance code follows the S-Mamba mapping head.
  tau=(qrecords.to(raw.dtype)-float(cutoff))/1000.
  q=q+0.01*tau[None,:]+0.005*torch.log1p(tau.clamp_min(0))[None,:]
  return {"queries":q,"anchor":anchor}
 def training_auxiliary(self,output,supervision): return {}

def _hash_config(v): return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def _paths(unit):
 return c.PRIVATE/"initializations"/"native"/(unit["name"]+".pt"), c.PUBLIC/"initialization_receipts"/(unit["name"]+".json")
def _constructor(unit,cfg):
 seed=_seed(unit["seed"],"pcsa_viq_only_10lodo_smamba/"+unit["fold"])
 with isolated_cpu_seed(seed): net=SMambaVIQ()
 net.arm=unit["arm"]; net.native_output=True
 meta={"arm":unit["arm"],"fold":unit["fold"],"parameters":sum(p.numel() for p in net.parameters()),"active_parameters":sum(p.numel() for p in net.parameters() if p.requires_grad),"output_space":"native_soh","query_outputs":128,"initialization_seed":seed,"initialization_key":"pcsa_viq_only_10lodo_smamba/S-Mamba-VIQ","configuration_sha256":_hash_config(cfg),"no_observed_SOH_or_metadata_input":True}
 return net,meta
def create_native_initializer(unit):
 cfg=c.configurations()[unit["arm"]]; path,receipt_path=_paths(unit)
 if path.exists() and receipt_path.exists(): return c.read(receipt_path)
 net,meta=_constructor(unit,cfg); path.parent.mkdir(parents=True,exist_ok=True)
 saved={"format":"pcsa_viq_only_10lodo_smamba_untrained_v1","unit":unit,"untrained":True,"optimizer_updates":0,"configuration":cfg,"initial_state_sha256":parameter_hash(net),"environment":{"platform":platform.system(),"python":platform.python_version(),"torch":str(torch.__version__),"device":"cpu"},"model":{n:v.detach().cpu() for n,v in net.state_dict().items()}}
 atomic_torch_save(path,saved)
 receipt={"status":"AUTHENTICATED_UNTRAINED_NATIVE_INITIALIZER","unit":unit,"archive_sha256":c.sha(path),"initial_state_sha256":saved["initial_state_sha256"],"parameters":meta["parameters"],"active_parameters":meta["active_parameters"],"initialization_seed":meta["initialization_seed"],"initialization_key":meta["initialization_key"],"configuration_sha256":meta["configuration_sha256"],"environment":saved["environment"],"optimizer_updates":0,"target_arrays_read":False}
 c.write(receipt_path,receipt); return receipt
def initialized_model(unit):
 cfg=c.configurations()[unit["arm"]]; path,receipt_path=_paths(unit); receipt=c.read(receipt_path); net,meta=_constructor(unit,cfg); saved=torch.load(path,map_location="cpu",weights_only=True); net.load_state_dict(saved["model"],strict=True); assert parameter_hash(net)==receipt["initial_state_sha256"]; meta.update(initial_state_sha256=receipt["initial_state_sha256"],initialization_archive_sha256=receipt["archive_sha256"],native_output=True); return net,meta
def build(arm,seed,require_canonical=False):
 unit=next(u for u in c.units() if u["arm"]==arm and u["seed"]==seed)
 return _constructor(unit,c.configurations()[arm])
def main():
 p=argparse.ArgumentParser(); p.add_argument("--initialize-native",action="store_true",required=True); p.add_argument("--fold"); p.add_argument("--seed",type=int); a=p.parse_args()
 selected=[u for u in c.units() if (not a.fold or u["fold"]==a.fold) and (not a.seed or u["seed"]==a.seed)]
 rows=[create_native_initializer(u) for u in selected]
 c.write(c.PUBLIC/"NATIVE_INITIALIZER_AUTHENTICATION.json",{"status":"PASS","count":len(rows),"entries":{r["unit"]["name"]:r for r in rows},"optimizer_updates":0,"target_arrays_read":False})
if __name__=="__main__": main()
