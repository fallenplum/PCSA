"""Ten-domain VIQ-only baseline extension."""
from pathlib import Path
import os
from scripts.viq10lodo import common as base
ROOT=base.ROOT
STAGE="viq_only_10lodo_new_baselines_v1"
PRIVATE=Path(os.environ.get("PCSA_PRIVATE_ROOT", str(ROOT/".cache"/STAGE)))
PUBLIC=ROOT/"results"/STAGE
REPORT=ROOT/"report"/STAGE
CONFIG=ROOT/"configs"/STAGE
SPEC=CONFIG/"SPEC.json"
TASK=CONFIG/"TASK_SPEC.md"
FOLDS=base.FOLDS
SEEDS=(31415,2024,1234)
ARMS=("iTransformer-VIQ","CPMLP-VIQ","SambaMixer-VIQ")
NATIVE_ARMS=ARMS
QUERY=base.QUERY.copy()
read,write,sha=base.read,base.write,base.sha
save_npz,atomic_replace,process_lock=base.save_npz,base.atomic_replace,base.process_lock
def units():
 value=read(SPEC)["units"]
 expected=[dict(name="SambaMixer_VIQ__outer_"+fold+"__seed_"+str(seed),arm="SambaMixer-VIQ",fold=fold,seed=seed,action="new_train",reuse=False) for seed in SEEDS for fold in FOLDS]+[dict(name=arm.replace("-","_")+"__outer_"+fold+"__seed_31415",arm=arm,fold=fold,seed=31415,action="new_train",reuse=False) for fold in FOLDS for arm in ("iTransformer-VIQ","CPMLP-VIQ")]
 assert value==expected and len(value)==50
 return value
def configurations(): return read(SPEC)["configurations"]
def verify_lock():
 lock=read(REPORT/"EXPERIMENT_LOCK.json"); assert lock["units"]==units() and lock["new_fits"]==50; return lock
def verify_source_seal():
 verify_lock(); seal=read(PUBLIC/"SOURCE_SELECTIONS_SEALED.json")
 assert set(seal["fit_receipt_sha256"])=={u["name"] for u in units()}
 for name,digest in seal["fit_receipt_sha256"].items(): assert sha(PUBLIC/"fits"/(name+".json"))==digest
 return seal
def load_data(fold,role,**kwargs):
 if role=="test": verify_source_seal()
 allowed={k:v for k,v in kwargs.items() if k in ("include_reference","include_capacity_state","include_aux_life")}
 return base.load_data(fold,role,**allowed)
