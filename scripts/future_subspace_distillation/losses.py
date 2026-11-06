"""Teacher products are accepted only by this detached training loss."""
import torch
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.common_flow_state_encoder_factorial.losses import both_auxiliary

def per_sample_kd(predicted,code,information,mode):
    e=predicted-code.detach()
    info=information.detach()
    r=e.shape[-1]
    if mode=='FSD-ISO':return info.diagonal(dim1=-2,dim2=-1).sum(-1)/r*e.square().sum(-1)/r
    if mode=='FSD-SUB':return torch.einsum('bi,bij,bj->b',e,info,e)/r
    if mode=='FSD-CAP':return e.sum(-1)*0.
    raise ValueError('UNKNOWN_FSD_ARM')

def microbatch_objective(model,arm,inputs,future_targets,future_mask,anchor_targets,
        anchor_mask,query_denominator,anchor_denominator,auxiliary_cutoff,
        auxiliary_anchor_targets,auxiliary_anchor_mask,auxiliary_anchor_denominator,
        *,teacher_code,teacher_information,effective_batch_size):
    output=model(**inputs,return_context=True)
    main,qsum,asum=fair.batch_losses(output,future_targets,future_mask,anchor_targets,anchor_mask,query_denominator,anchor_denominator)
    extra=model(**inputs,cutoff=auxiliary_cutoff,return_context=True)
    additional,parts=both_auxiliary(extra,future_targets,future_mask,auxiliary_anchor_targets,
        auxiliary_anchor_mask,query_denominator,auxiliary_anchor_denominator)
    kd100=per_sample_kd(output['context']['predicted_code'],teacher_code,teacher_information,arm).sum()/effective_batch_size
    kdaux=per_sample_kd(extra['context']['predicted_code'],teacher_code,teacher_information,arm).sum()/effective_batch_size
    total=main+additional+.01*(kd100+.25*kdaux)
    components=dict(public=main,future_query=qsum/max(query_denominator,1),anchor=asum/max(anchor_denominator,1),
        auxiliary=additional,auxiliary_future=parts['future'],auxiliary_anchor=parts['anchor'],
        kd_main=kd100,kd_auxiliary=kdaux,kd_weighted=.01*(kd100+.25*kdaux))
    return total,components
