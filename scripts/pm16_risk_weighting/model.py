"""The registered PM16 network, shared by both risk definitions."""
from scripts.common_flow_state_encoder_factorial import model as original


def build(arm,seed=3407,*,require_canonical=True):
    assert arm in ('PM16','PM16-BAL')
    network,metadata=original.build('PM16',seed,require_canonical=True)
    metadata=dict(metadata,loss_arm=arm,builder_arm='PM16',new_model_parameters=0)
    return network,metadata
