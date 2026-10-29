"""Registered QSR training arms; fixed-C is an intervention, not a fit arm."""
from .common import ARMS
from src.models.mamba_query_observability.model import build as build_core


def build(arm,seed,device='cpu',metadata_dim=2):
    if arm not in ARMS:raise ValueError('UNREGISTERED_QSR_TRAINING_ARM')
    model,hashes=build_core(arm,seed,device,metadata_dim=metadata_dim)
    model.arm=arm
    return model,hashes
