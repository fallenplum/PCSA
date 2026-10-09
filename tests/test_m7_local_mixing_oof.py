import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from m6_common import cv_splits,module_hash
from src.models.m7_local_mixing_oof import M7Model,VARIANTS
def test_frozen_split_reused_without_overlap():
    s=cv_splits(); assert len(set.union(*[set(x["assessment"]) for x in s]))==480
    for x in s:assert not set(x["train"])&set(x["selection"]) and not set(x["train"])&set(x["assessment"])
def test_capacity_and_shared_parts():
    import torch
    ms=[]
    for v in VARIANTS:torch.manual_seed(2024);ms.append(M7Model(v))
    c=[sum(p.numel() for p in m.parameters() if p.requires_grad) for m in ms];assert max(c)-min(c)<0.001*min(c)
    assert len({module_hash(m.base.core.cycle_encoder) for m in ms})==1 and len({module_hash(m.base.core.direct_head) for m in ms})==1
def test_variant_order():assert VARIANTS==("A","B","C","D")
