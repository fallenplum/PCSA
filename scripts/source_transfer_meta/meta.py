"""Head-restricted conditional meta-gradient; no optimizer or parameter mutation."""
import numpy as np
import torch
from torch.func import functional_call
from .model import head_parameters


def partitions(domains,source_domains,seed,update,fold_index,future_mask):
    domains=np.asarray(domains,dtype=str);sources=tuple(source_domains)
    assert sources==tuple(sorted(set(sources))) and set(domains)<=set(sources)
    assert len(domains)>0
    b=np.zeros(len(domains),dtype=bool);heldout=None
    for offset in range(len(sources)):
        name=sources[(update+offset)%len(sources)];candidate=domains==name
        if candidate.any() and not candidate.all():b=candidate;heldout=name;break
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),20261106,int(update),int(fold_index)]))
    mixed=np.zeros(len(domains),dtype=bool)
    if b.any():mixed[rng.choice(len(domains),int(b.sum()),replace=False)]=True
    mask=np.asarray(future_mask,dtype=bool)
    supports={key:dict(A=int(mask[~v].sum()),B=int(mask[v].sum())) for key,v in [('DOM',b),('MIX',mixed)]}
    usable=heldout is not None and all(v['A']>0 and v['B']>0 for v in supports.values())
    overlap={key:sorted(set(domains[~v])&set(domains[v])) for key,v in [('DOM',b),('MIX',mixed)]}
    return dict(DOM=b,MIX=mixed,heldout_domain=heldout,usable=bool(usable),supports=supports,
        source_overlap=overlap,skip_reason=None if usable else 'no_partition_or_no_future_support',
        rng_key=[int(seed),20261106,int(update),int(fold_index)])


def squared_sum(prediction,label,mask):
    mask=mask.bool()
    prediction=torch.where(mask,prediction,0.)
    label=torch.where(mask,label,0.)
    return (prediction-label).square().sum()


def counts(cache,index=None):
    ix=slice(None) if index is None else index
    return tuple(int(cache[k][ix].sum()) for k in ('future_mask','anchor_mask','aux_anchor_mask'))


def risk(outputs,cache,index,denominators):
    query,anchor,aux_anchor=denominators
    main,aux=outputs
    return (squared_sum(main['queries'],cache['future_targets'][index],cache['future_mask'][index])/max(query,1)
        +squared_sum(main['anchor'],cache['anchor_targets'][index],cache['anchor_mask'][index])/max(anchor,1)
        +.25*(squared_sum(aux['queries'],cache['future_targets'][index],cache['future_mask'][index])/max(query,1)
        +squared_sum(aux['anchor'],cache['aux_anchor_targets'][index],cache['aux_anchor_mask'][index])/max(aux_anchor,1)))


def head_outputs(head,parameters,cache,index,query_records,cutoff):
    return tuple(functional_call(head,parameters,(cache[key][index].detach(),query_records,k),strict=True)
        for key,k in [('main_summary',100),('aux_summary',cutoff)])


def zero_unused(gradients,parameters):
    return tuple(torch.zeros_like(p) if g is None else g for g,p in zip(gradients,parameters))


def tensor_norm(values):
    return torch.sqrt(sum(v.detach().double().square().sum() for v in values))


def meta_term(head,parameters,cache,b_mask,query_records,cutoff,*,alpha=.01,diagnostics=False):
    """Return differentiable replacement term and bounded scalar diagnostics."""
    assert 0<float(alpha) or float(alpha)==0
    device=next(iter(parameters.values())).device
    b=torch.as_tensor(b_mask,device=device,dtype=torch.bool);a=~b
    assert b.any() and a.any()
    full=counts(cache);support=counts(cache,a)
    assert support[0]>0 and counts(cache,b)[0]>0
    values=tuple(parameters.values())
    a_outputs=head_outputs(head,parameters,cache,a,query_records,cutoff)
    inner=risk(a_outputs,cache,a,support)
    a_full=risk(a_outputs,cache,a,full)
    g_a=zero_unused(torch.autograd.grad(inner,values,create_graph=True,allow_unused=True),values)
    fast={name:p-float(alpha)*g for (name,p),g in zip(parameters.items(),g_a)}
    b_old=risk(head_outputs(head,parameters,cache,b,query_records,cutoff),cache,b,full)
    b_fast=risk(head_outputs(head,fast,cache,b,query_records,cutoff),cache,b,full)
    term=b_fast-b_old
    record=dict(inner_A=float(inner.detach()),A_full=float(a_full.detach()),B_before=float(b_old.detach()),
        B_after=float(b_fast.detach()),B_change=float(term.detach()),
        virtual_step_norm=float(float(alpha)*tensor_norm(g_a)),
        original_full_denominators=list(full),support_own_denominators=list(support),
        functional_head_calls=6,virtual_inner_steps=1,
        extra_encoder_forward_calls=0,alpha=float(alpha))
    if diagnostics:
        g_b=zero_unused(torch.autograd.grad(b_old,values,retain_graph=True,allow_unused=True),values)
        norm_a=tensor_norm(g_a);norm_b=tensor_norm(g_b)
        dot=sum((x.detach().double()*y.detach().double()).sum() for x,y in zip(g_a,g_b))
        denominator=norm_a*norm_b
        record.update(g_A_norm=float(norm_a),g_B_norm=float(norm_b),g_A_dot_g_B=float(dot),
            g_A_g_B_cosine=float(dot/denominator) if float(denominator)>0 else None)
    return term,record


def accumulate_meta(network,head,cache,partition,arm,cutoff,*,diagnostics=False):
    assert arm in ('PM16-META-DOM','PM16-META-MIX')
    parameters=head_parameters(network);values=tuple(parameters.values())
    before=tensor_norm([p.grad if p.grad is not None else torch.zeros_like(p) for p in values])
    mode=arm.rsplit('-',1)[1]
    b_mask=partition[mode]
    if not partition['usable']:
        return dict(virtual_inner_steps=0,functional_head_calls=0,extra_encoder_forward_calls=0,
            B_change=0.,base_head_gradient_norm=float(before),meta_head_gradient_norm=0.,
            meta_to_base_gradient_norm=0. if float(before)>0 else None,skipped=True,
            meta_future_label_presentations=0,meta_anchor_label_presentations=0)
    term,record=meta_term(head,parameters,cache,b_mask,network.query_records,cutoff,diagnostics=diagnostics)
    assert bool(torch.isfinite(term)),'NONFINITE_META_REPLACEMENT'
    gradients=zero_unused(torch.autograd.grad(term,values,allow_unused=True),values)
    assert all(bool(torch.isfinite(g).all()) for g in gradients),'NONFINITE_SECOND_ORDER_HEAD_GRADIENT'
    norm=tensor_norm(gradients)
    for p,g in zip(values,gradients):
        if p.grad is None:p.grad=g.detach().clone()
        else:p.grad.add_(g.detach())
    index=torch.as_tensor(b_mask,device=cache['future_mask'].device,dtype=torch.bool)
    aq,aa,ak=counts(cache,~index);bq,ba,bk=counts(cache,index)
    return dict(record,base_head_gradient_norm=float(before),meta_head_gradient_norm=float(norm),
        meta_to_base_gradient_norm=float(norm/before) if float(before)>0 else None,skipped=False,
        meta_future_label_presentations=2*(aq+2*bq),meta_anchor_label_presentations=aa+ak+2*(ba+bk))
