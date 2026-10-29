"""Fixed registered arm adapter; initialization lives in the core model."""
from .common import ARMS
from src.models.mamba_flow_v2.model import build as build_core


def build(arm,seed,device='cpu',metadata_dim=2):
    if arm not in ARMS:raise ValueError('UNREGISTERED_MAMBA_FLOW_V2_ARM')
    model,hashes=build_core(arm,seed,device,metadata_dim=metadata_dim)
    model.arm=arm
    return model,hashes
