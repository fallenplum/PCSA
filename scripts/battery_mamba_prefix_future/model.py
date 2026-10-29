"""Fixed-arm adapter for the durable source-only training runner."""
from src.models.battery_mamba_prefix_future.model import build as build_core

ARMS=('FlatMamba_Direct_A','HierMamba_Direct_A','HierMamba_Flow_A',
    'HierGRU_Direct_A','HierGRU_Flow_A','HierMamba_Direct_B','HierMamba_Flow_B')

def build(arm,seed,device,metadata_dim=2):
    if arm not in ARMS:raise ValueError('UNREGISTERED_MAMBA_ARM')
    architecture,head,budget=arm.split('_')
    model,hashes=build_core(architecture,head,seed,device,metadata_enabled=budget=='B',metadata_dim=metadata_dim)
    model.arm=arm
    return model,hashes
