"""Ten-domain NORM/FUSE self-reference ablation extension."""
from pathlib import Path
import os
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension
ROOT=base.ROOT
STAGE="viq_only_10lodo_norm_fuse_v1"
PRIVATE=Path(os.environ.get("PCSA_PRIVATE_ROOT", str(ROOT/".cache"/STAGE)))
PUBLIC=ROOT/"results"/STAGE
REPORT=ROOT/"report"/STAGE
CONFIG=ROOT/"configs"/STAGE
SPEC=CONFIG/"SPEC.json"
FOLDS=base.FOLDS
SEEDS=(31415,2024,1234)
NEW_ARMS=("NORM","FUSE")
ARMS=NEW_ARMS
QUERY=base.QUERY
read,write,sha=base.read,base.write,base.sha
save_npz,atomic_replace,process_lock=base.save_npz,base.atomic_replace,base.process_lock
def units():
 value=read(SPEC)["units"]
 expected=[dict(name=arm+"__outer_"+fold+"__seed_"+str(seed),arm=arm,fold=fold,seed=seed,action="new_train",reuse=False) for seed in SEEDS for fold in FOLDS for arm in ARMS]
 assert value==expected and len(value)==60
 return value
def initializer(seed): return base.initializer(seed) if seed==2024 else extension.initializer(seed)
def load_data(fold,role,include_aux_anchors=True):
 if role=="test": verify_source_seal()
 return base.load_data(fold,role,include_reference=True,include_capacity_state=role=="train" and include_aux_anchors)
def verify_lock():
 lock=read(REPORT/"EXPERIMENT_LOCK.json"); assert lock["units"]==units() and lock["new_fits"]==60; return lock
def verify_source_seal():
 verify_lock(); seal=read(PUBLIC/"SOURCE_SELECTIONS_SEALED.json")
 assert set(seal["fit_receipt_sha256"])=={u["name"] for u in units()}
 for name,digest in seal["fit_receipt_sha256"].items(): assert sha(PUBLIC/"fits"/(name+".json"))==digest
 return seal

