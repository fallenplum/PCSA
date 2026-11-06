"""The previous graph and all untrained tensors are reused unchanged."""
from scripts.future_subspace_distillation.model import build as original_build
def build(arm,seed=3407,*,require_canonical=False):
    if arm!='FSD-EVID':return original_build(arm,seed,require_canonical=require_canonical)
    network,meta=original_build('FSD-SUB',seed,require_canonical=require_canonical)
    network.fsd_arm='FSD-EVID'
    assert meta['parameters']==meta['active_parameters']==105941
    return network,dict(meta,arm=arm,loss_arm=arm,constructor_arm='FSD-SUB',graph_changed=False,new_trainable_parameters_over_FSD=0)
