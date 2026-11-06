"""Natural quadratic evidence, without label-only constant; negative is legal."""
import torch
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.common_flow_state_encoder_factorial.losses import both_auxiliary
def evidence_terms(u,mu,information):
    C=information.detach();mean=mu.detach()
    quadratic=torch.einsum('bi,bij,bj->b',u,C,u)/u.shape[-1]
    linear=-2*(u*mean).sum(-1)/u.shape[-1]
    return quadratic,linear
def per_sample_evidence(u,mu,information):
    a,b=evidence_terms(u,mu,information);return a+b
def microbatch_objective(model,arm,inputs,future_targets,future_mask,anchor_targets,anchor_mask,
        query_denominator,anchor_denominator,auxiliary_cutoff,auxiliary_anchor_targets,auxiliary_anchor_mask,
        auxiliary_anchor_denominator,*,teacher_code,teacher_information,effective_batch_size):
    assert arm=='FSD-EVID'
    output=model(**inputs,return_context=True)
    main,qsum,asum=fair.batch_losses(output,future_targets,future_mask,anchor_targets,anchor_mask,query_denominator,anchor_denominator)
    extra=model(**inputs,cutoff=auxiliary_cutoff,return_context=True)
    additional,parts=both_auxiliary(extra,future_targets,future_mask,auxiliary_anchor_targets,auxiliary_anchor_mask,query_denominator,auxiliary_anchor_denominator)
    quad,linear=evidence_terms(output['context']['predicted_code'],teacher_code,teacher_information)
    aq,al=evidence_terms(extra['context']['predicted_code'],teacher_code,teacher_information)
    den=effective_batch_size
    components=dict(public=main,future_query=qsum/max(query_denominator,1),anchor=asum/max(anchor_denominator,1),
        auxiliary=additional,auxiliary_future=parts['future'],auxiliary_anchor=parts['anchor'],
        kd_main=(quad+linear).sum()/den,kd_auxiliary=(aq+al).sum()/den,
        evidence_main_quadratic=quad.sum()/den,evidence_main_linear=linear.sum()/den,
        evidence_aux_quadratic=aq.sum()/den,evidence_aux_linear=al.sum()/den)
    components['kd_weighted']=.01*(components['kd_main']+.25*components['kd_auxiliary'])
    return main+additional+components['kd_weighted'],components

def component_gradients(model,components):
    """Two read-only VJPs on existing forward graphs; no RNG or .grad mutation."""
    parameters=list(model.parameters())
    vectors=[]
    for objective in (components['public']+components['auxiliary'],components['kd_weighted']):
        grad=torch.autograd.grad(objective,parameters,retain_graph=True,allow_unused=True)
        vectors.append(torch.cat([torch.zeros_like(p).flatten() if g is None else g.detach().flatten() for p,g in zip(parameters,grad)]))
    return torch.stack(vectors)
