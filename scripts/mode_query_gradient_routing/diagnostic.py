"""Sixteen source-only encoder calls, with legal-label local rate VJPs."""
import hashlib
import numpy as np
import torch
from . import common as c
from .io import inputs
from scripts.mamba_flow_fair_confirmation.train import batch_losses

def selected_ids(pack):
    pairs=sorted((hashlib.sha256(str(x).encode()).hexdigest(),i) for i,x in enumerate(pack['ids']))
    return np.asarray([i for _,i in pairs[:min(8,len(pairs))]],dtype=np.int64)

def route_vjps(network,ctx,target,mask,anchor_target,anchor_mask,arm):
    """Freeze H,c,mu; only differentiate the two local copies of rate."""
    H=ctx['history'].detach();valid=ctx['valid'].detach();condition=ctx['c'].detach()
    rate,mean=[x.detach() for x in ctx['theta_f']]
    F=rate.clone().requires_grad_();R=rate.clone().requires_grad_();shared=rate.clone().requires_grad_()
    def output(f,r):
        state,_=network.state_reader(H,valid,r.detach() if arm=='MQ-SG' else r)
        return network.readout(state,condition,(f,mean),None,100)[0]
    def losses(out):
        total,q,a=batch_losses(out,target,mask,anchor_target,anchor_mask,int(mask.sum()),int(anchor_mask.sum()))
        return dict(future=q/max(int(mask.sum()),1),anchor=a/max(int(anchor_mask.sum()),1),total=total)
    split=losses(output(F,R));together=losses(output(shared,shared));rows=[];arrays={}
    def grad(loss,leaf):
        v=torch.autograd.grad(loss,leaf,retain_graph=True,allow_unused=True)[0]
        return torch.zeros_like(leaf) if v is None else v
    for component in ('future','anchor','total'):
        gf,gr,gs=grad(split[component],F),grad(split[component],R),grad(together[component],shared)
        torch.testing.assert_close(gf+gr,gs,atol=2e-6,rtol=1e-5)
        nf,nr=float(gf.norm()),float(gr.norm());dot=float((gf*gr).sum())
        if arm=='MQ-SG':assert torch.count_nonzero(gr)==0
        rows.append(dict(component=component,loss=float(split[component].detach()),gF_norm=nf,gR_norm=nr,
            gF_dot_gR=dot,gF_gR_cosine=dot/(nf*nr) if nf>0 and nr>0 else None,
            gF_plus_gR_norm=float((gf+gr).norm()),shared_rate_norm=float(gs.norm()),
            sum_shared_max_abs_error=float((gf+gr-gs).abs().max()),reader_gradient_is_counterfactual=False,
            future_query_support=int(mask.sum()),anchor_support=int(anchor_mask.sum()),
            weights_and_history_frozen_for_VJP=True,optimizer_updates=0))
        arrays[component+'_gF']=gf.detach().cpu().numpy();arrays[component+'_gR']=gr.detach().cpu().numpy();arrays[component+'_shared']=gs.detach().cpu().numpy()
    return rows,arrays

def source_diagnostic(network,pack,unit):
    assert unit['arm'] in ('MQ-FLOW','MQ-SG')
    root=c.PRIVATE/'source_query_diagnostics'/unit['name'];root.mkdir(parents=True,exist_ok=True)
    usage_path=c.PUBLIC/'query_usage'/(unit['name']+'.json')
    if usage_path.exists():
        v=c.read(usage_path);assert v['status']=='COMPLETE' and v['unit']==unit
        assert c.sha(root/'details.npz')==v['detail_archive_sha256']
        return v
    ix=selected_ids(pack);device=next(network.parameters()).device;network.eval()
    # Exactly one extra encoder call, also across an interrupted diagnostic.
    context_path=root/'encoded_context.pt';begin=root/'ENCODER_STARTED.json'
    if context_path.exists():out=torch.load(context_path,map_location=device,weights_only=False)
    else:
        assert not begin.exists(),'ENCODER_CALL_ALREADY_SPENT_WITHOUT_SAVED_CONTEXT'
        c.write(begin,dict(unit=unit,encoder_forward_calls=1,maximum_allowed_for_unit=1))
        with torch.no_grad():out=network(**inputs(pack,ix,device),cutoff=100,return_context=True)
        torch.save(out,context_path)
    ctx=out['context'];qix=c.QUERY-1;tensor=lambda a:torch.as_tensor(a,device=device)
    mask=tensor(pack['loss_mask'][ix][:,qix]);am=tensor(pack['anchor_capacity_state'][ix]==1)
    target=tensor(np.where(pack['loss_mask'][ix][:,qix],pack['target_encoded'][ix][:,qix],0.))
    at=tensor(np.where(pack['anchor_capacity_state'][ix]==1,pack['anchor_label_encoded'][ix],0.))
    with torch.enable_grad():rows,arrays=route_vjps(network,ctx,target,mask,at,am,unit['arm'])
    interventions=[];details=dict(ids=pack['ids'][ix],queries=out['queries'].cpu().numpy(),anchor=out['anchor'].cpu().numpy())
    def difference(a,b):
        d=(a-b).detach().double();return dict(mean_abs=float(d.abs().mean()),max_abs=float(d.abs().max()),rms=float(d.square().mean().sqrt()))
    with torch.no_grad():
        for mode in ('QUERY_REF','QUERY_ROLL1'):
            rate=ctx['theta_f'][0];rr=network.state_reader.lambda_init[None].expand_as(rate) if mode=='QUERY_REF' else rate.roll(1,-1)
            state,read=network.state_reader(ctx['history'],ctx['valid'],rr)
            pred,_=network.readout(state,ctx['c'],ctx['theta_f'],None,100)
            interventions.append(dict(mode=mode,attention=difference(read['attention'],ctx['attention']),
                state=difference(state,ctx['state']),anchor=difference(pred['anchor'],out['anchor']),
                query=difference(pred['queries'],out['queries']),
                residual=difference(pred['queries']-pred['anchor'][:,None],out['queries']-out['anchor'][:,None])))
            details[mode+'_queries']=pred['queries'].cpu().numpy();details[mode+'_attention']=read['attention'].cpu().numpy()
        details['rate']=ctx['theta_f'][0].cpu().numpy();details['attention']=ctx['attention'].cpu().numpy()
    c.save_npz(root/'details.npz',**details,**arrays)
    rows=[dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],cells=len(ix),**r) for r in rows]
    v=dict(status='COMPLETE',unit=unit,source_cells=len(ix),source_batch_hash=hashlib.sha256('\n'.join(str(x) for x in pack['ids'][ix]).encode()).hexdigest(),
        encoder_forward_calls=1,optimizer_updates=0,target_arrays_read=0,gradient_checks=rows,interventions=interventions,
        detail_archive_sha256=c.sha(root/'details.npz'),local_rate_coordinate_not_full_parameter_gradient=True)
    c.write(usage_path,v);return v

def expected_units():return [u for u in c.units() if u['arm'] in ('MQ-FLOW','MQ-SG')]

def seal():
    path=c.PUBLIC/'SOURCE_QUERY_DIAGNOSTICS_SEALED.json'
    if path.exists():return verify_seal()
    receipts={};rows=[];batches={}
    for u in expected_units():
        p=c.PUBLIC/'query_usage'/(u['name']+'.json');v=c.read(p)
        assert v['status']=='COMPLETE' and v['optimizer_updates']==v['target_arrays_read']==0 and v['encoder_forward_calls']==1
        receipts[u['name']]=c.sha(p);rows+=v['gradient_checks'];batches.setdefault(u['fold'],set()).add(v['source_batch_hash'])
    assert all(len(v)==1 for v in batches.values()) and len(receipts)==16
    c.write(c.PUBLIC/'ROUTE_GRADIENT_DIAGNOSTICS.json',dict(status='PASS',checks=len(rows),models=16,encoder_forward_calls=16,rows=rows,optimizer_updates=0,source_only=True))
    c.write(path,dict(status='ALL_16_SOURCE_QUERY_DIAGNOSTICS_SEALED',receipts=receipts,route_gradient_sha256=c.sha(c.PUBLIC/'ROUTE_GRADIENT_DIAGNOSTICS.json'),target_used=False))
    return verify_seal()

def verify_seal():
    v=c.read(c.PUBLIC/'SOURCE_QUERY_DIAGNOSTICS_SEALED.json');expected={u['name'] for u in expected_units()}
    assert v['status']=='ALL_16_SOURCE_QUERY_DIAGNOSTICS_SEALED' and set(v['receipts'])==expected
    for n,h in v['receipts'].items():assert c.sha(c.PUBLIC/'query_usage'/(n+'.json'))==h
    assert c.sha(c.PUBLIC/'ROUTE_GRADIENT_DIAGNOSTICS.json')==v['route_gradient_sha256'];return v
