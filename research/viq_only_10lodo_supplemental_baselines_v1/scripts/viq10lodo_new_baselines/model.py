"""Initializers for pinned native baselines and the SambaMixer task adaptation."""
from __future__ import annotations
import argparse, hashlib, json, platform
from pathlib import Path
import torch
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.signal_only_4lodo_epo.train import atomic_torch_save
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed
from . import common as c
from . import cpmlp, patch_itransformer
from .sambamixer import SambaMixerVIQ
NATIVE_FORMAT="pcsa_viq_only_10lodo_new_baselines_untrained_v1"
def _hash_config(v): return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def _paths(unit):
 return c.PRIVATE/"initializations"/"native"/(unit["name"]+".pt"), c.PUBLIC/"initialization_receipts"/(unit["name"]+".json")
def _constructor(unit,cfg):
 seed=_seed(unit["seed"],"pcsa_viq_only_10lodo_new_baselines/"+unit["arm"]+"/"+unit["fold"])
 with isolated_cpu_seed(seed):
  if unit["arm"]=="iTransformer-VIQ": net=patch_itransformer.build("iTransformer")
  elif unit["arm"]=="CPMLP-VIQ": net=cpmlp.build()
  else: net=SambaMixerVIQ()
 net.arm=unit["arm"]; net.native_output=True
 meta={"arm":unit["arm"],"fold":unit["fold"],"seed":unit["seed"],"parameters":sum(p.numel() for p in net.parameters()),"active_parameters":sum(p.numel() for p in net.parameters() if p.requires_grad),"output_space":"native_soh","query_outputs":128,"initialization_seed":seed,"initialization_key":"pcsa_viq_only_10lodo_new_baselines/"+unit["arm"],"configuration_sha256":_hash_config(cfg),"no_observed_SOH_or_metadata_input":True}
 return net,meta
def create_native_initializer(unit):
 cfg=c.configurations()[unit["arm"]]; path,receipt_path=_paths(unit)
 if path.exists() and receipt_path.exists(): return c.read(receipt_path)
 net,meta=_constructor(unit,cfg); path.parent.mkdir(parents=True,exist_ok=True)
 saved={"format":NATIVE_FORMAT,"unit":unit,"untrained":True,"optimizer_updates":0,"configuration":cfg,"initial_state_sha256":parameter_hash(net),"environment":{"platform":platform.system(),"python":platform.python_version(),"torch":str(torch.__version__),"device":"cpu"},"model":{n:v.detach().cpu() for n,v in net.state_dict().items()}}
 atomic_torch_save(path,saved)
 receipt={"status":"AUTHENTICATED_UNTRAINED_NATIVE_INITIALIZER","unit":unit,"archive_sha256":c.sha(path),"initial_state_sha256":saved["initial_state_sha256"],"parameters":meta["parameters"],"active_parameters":meta["active_parameters"],"initialization_seed":meta["initialization_seed"],"initialization_key":meta["initialization_key"],"configuration_sha256":meta["configuration_sha256"],"environment":saved["environment"],"optimizer_updates":0,"target_arrays_read":False}
 c.write(receipt_path,receipt); return receipt
def initialized_model(unit):
 cfg=c.configurations()[unit["arm"]]; path,receipt_path=_paths(unit); receipt=c.read(receipt_path); net,meta=_constructor(unit,cfg); saved=torch.load(path,map_location="cpu",weights_only=True); net.load_state_dict(saved["model"],strict=True); assert parameter_hash(net)==receipt["initial_state_sha256"]; meta.update(initial_state_sha256=receipt["initial_state_sha256"],initialization_archive_sha256=receipt["archive_sha256"],native_output=True); return net,meta
def main():
 p=argparse.ArgumentParser(); p.add_argument("--initialize-native",action="store_true",required=True); p.add_argument("--fold",choices=c.FOLDS); p.add_argument("--seed",type=int,choices=c.SEEDS); p.add_argument("--arm",choices=c.NATIVE_ARMS); a=p.parse_args()
 selected=[u for u in c.units() if not a.fold or u["fold"]==a.fold if not a.seed or u["seed"]==a.seed if not a.arm or u["arm"]==a.arm]
 rows=[create_native_initializer(u) for u in selected]
 c.write(c.PUBLIC/"NATIVE_INITIALIZER_AUTHENTICATION.json",{"status":"PASS","count":len(rows),"entries":{r["unit"]["name"]:r for r in rows},"optimizer_updates":0,"target_arrays_read":False})
if __name__=="__main__": main()


def build(arm,seed,require_canonical=False):
 unit=next(u for u in c.units() if u["arm"]==arm and u["seed"]==seed)
 cfg=c.configurations()[arm]
 return _constructor(unit,cfg)
