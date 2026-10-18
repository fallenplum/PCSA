"""Matched initialization for the HCLD controls, without loading any data."""
from __future__ import annotations
import torch
from hcld_common import ROOT,state_sha,read_json
from src.models.hcld import HCLD


def create_model(variant,sd=2024,dropout=.1):
    # CPU construction avoids altering unrelated device RNG state. Common
    # components receive exactly the H_FULL seed's initial tensors, including
    # tiny correction-head weights, regardless of variant module ordering.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(sd)
        if variant=='B_BMF':
            from src.models.hcld.bmf import HCLDBatteryMFormer
            return HCLDBatteryMFormer()
        reference=HCLD('H_FULL',dropout=dropout)
        actual=variant
        scope=ROOT/'configs/HCLD_IMPLEMENTATION_SCOPE.json'
        if variant=='H_FULL' and scope.exists():
            revision=read_json(scope).get('H_FULL_implementation')
            if revision=='H_ALIGN_WITH_30_EPOCH_BRANCH_WARMUP':actual='H_ALIGN'
            elif revision not in (None,'H_FULL_WITH_SOFT_QUALITY_AND_30_EPOCH_BRANCH_WARMUP'):
                raise ValueError('Unknown registered H_FULL implementation: '+str(revision))
        if actual=='H_FULL':return reference
        torch.default_generator.manual_seed(sd)
        model=HCLD(actual,dropout=dropout)
        shared=reference.state_dict();state=model.state_dict()
        for name,value in state.items():
            if name in shared and value.shape==shared[name].shape:
                state[name]=shared[name].clone()
        model.load_state_dict(state)
        return model


def initialization_identity(model):
    return dict(full_state_sha256=state_sha(model),
                components={name:state_sha(module) for name,module in model.named_children()})
