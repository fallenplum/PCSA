import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "compat"), str(ROOT), str(ROOT / "scripts")]

from m6_common import cv_splits, module_hash
from src.models.m8_cross_architecture import M8Model, VARIANTS


def test_frozen_source_oof_split_is_disjoint_and_complete():
    splits = cv_splits()
    assessments = [set(x["assessment"]) for x in splits]
    assert len(set.union(*assessments)) == 480
    assert len(set.intersection(*assessments)) == 0
    for x in splits:
        assert not set(x["train"]) & set(x["selection"])
        assert not set(x["train"]) & set(x["assessment"])
        assert not set(x["selection"]) & set(x["assessment"])


def test_shared_initialization_and_local_capacity():
    import torch
    models = []
    for v in VARIANTS:
        torch.manual_seed(2024)
        models.append(M8Model(v))
    enc = [module_hash(m.shared_encoder()) for m in models[:-1]]
    heads = [module_hash(m.shared_head()) for m in models[:-1]]
    assert len(set(enc)) == 1
    assert len(set(heads)) == 1
    counts = [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in models]
    assert abs(counts[3] - counts[1]) / counts[1] <= 0.005


def test_variant_order_and_no_outer_test():
    assert VARIANTS == ("ANCHOR_TRANSFORMER", "ANCHOR_MAMBA2", "RESET_MAMBA2", "MATCHED_LOCAL_CONV", "BATTERYMFORMER")
