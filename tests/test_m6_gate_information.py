import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from m6_common import cv_splits, module_hash
from src.models.m6_gate_information import M6Model, VARIANTS


def test_cv_is_partition_and_inner_disjoint():
    splits = cv_splits(); assessments = [set(x["assessment"].tolist()) for x in splits]
    assert len(set.union(*assessments)) == 480 and not (assessments[0] & assessments[1] | assessments[0] & assessments[2] | assessments[1] & assessments[2])
    for x in splits:
        assert not set(x["train"]) & set(x["selection"]) and not set(x["train"]) & set(x["assessment"])
        assert x["lineage"]["stats_fit"] == "inner_train_only"


def test_equal_capacity_and_shared_encoder_head():
    models=[]
    for v in VARIANTS:
        torch.manual_seed(2024); models.append(M6Model(v))
    counts=[sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models]
    assert len(set(counts)) == 1
    assert len({module_hash(m.base.core.cycle_encoder) for m in models}) == 1
    assert len({module_hash(m.base.core.direct_head) for m in models}) == 1


def test_compensation_counts():
    for v in VARIANTS:
        torch.manual_seed(2024); m=M6Model(v)
        blocks=[b.mixer for b in m.base.mamba.blocks]
        if v == "STATIC_SILU": assert all(x.active_gate_compensation()==32768 for x in blocks)
        elif v == "NO_GATE_MLP": assert all(x.active_gate_compensation()==32768 for x in blocks)
        else: assert all(x.active_gate_compensation()==0 for x in blocks)


def test_variant_specs_are_frozen():
    assert VARIANTS == ("DYNAMIC_SILU", "STATIC_SILU", "DYNAMIC_SIGMOID", "NO_GATE_MLP")
