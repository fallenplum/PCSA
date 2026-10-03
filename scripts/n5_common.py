from __future__ import annotations

import csv, hashlib, json, sys
from pathlib import Path
from typing import Any
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
from paper_bdtf.core import read_json, sha256, write_json

FOLDS=("HUST","ISU_ILCC","RWTH","MATR")
SEED=2024; CONTEXT=100; HORIZON=5000; QUERY_COUNT=128
QUERY_INDICES=np.rint(np.linspace(CONTEXT,HORIZON-1,QUERY_COUNT)).astype(np.int64)
CHECKPOINT_BRANCH="codex/n4r-optimization-vs-readout-capacity"

def write_csv(path:Path, rows:list[dict[str,Any]], fieldnames:list[str]|None=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fieldnames is None:
        fieldnames=[]
        for row in rows:
            for key in row:
                if key not in fieldnames: fieldnames.append(key)
    if not fieldnames: fieldnames=["status"]
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def absolute_target(data:dict[str,np.ndarray], indices:np.ndarray):
    encoded=data["soh_trajectory"][indices][:,QUERY_INDICES].astype(np.float64)
    target_mask=data["trajectory_mask"][indices][:,QUERY_INDICES].astype(bool)
    return encoded*0.2+0.8,target_mask

def load_fold(fold:str):
    corpus,data,split_path=n1a.n1.fold_data(fold)
    split=data["split"].astype(str)
    train_idx=np.flatnonzero(split=="train"); val_idx=np.flatnonzero(split=="val")
    return corpus,data,split_path,split,train_idx,val_idx

def dataset_counts(data,indices):
    values=data["canonical_dataset_id"][indices].astype(str)
    return {name:int(np.sum(values==name)) for name in sorted(set(values))}

def view_transform(y:np.ndarray, view:str):
    if view=="ABS": return y.copy()
    if view=="SHAPE": return y-y[:,[0]]
    if view=="DIFF":
        return np.concatenate([np.zeros((y.shape[0],1)),np.diff(y,axis=1)],axis=1)
    raise ValueError(view)

def state_hash(values:dict[str,np.ndarray]):
    h=hashlib.sha256()
    for key in sorted(values): h.update(key.encode()); h.update(np.asarray(values[key]).tobytes())
    return h.hexdigest()
