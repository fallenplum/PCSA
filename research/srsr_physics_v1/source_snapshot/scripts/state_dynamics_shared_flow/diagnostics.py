"""Frozen-model source diagnostics; interventions are not retrained ablations."""
import hashlib
import numpy as np
import torch
from . import common as c
from .model import flow
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics


def missing_mask(ids,kind):
    answer=np.ones((len(ids),100),bool)
    for i,name in enumerate(ids):
        if kind=='block':answer[i,39:59]=False
        elif kind=='random10':
            seed=int.from_bytes(hashlib.sha256((str(name)+'/20261103/missing').encode()).digest()[:8],'big')
            answer[i,np.random.default_rng(seed).choice(99,10,replace=False)]=False
        else:raise ValueError(kind)
    return answer


def risk(q,pack):
    scores,_=metrics.score(metrics.dense_from_queries(q),pack['target_encoded'],pack['score_mask'],pack['domains'],pack['ids'])
    return scores


@torch.no_grad()
def predict_intervention(net,pack,**kwargs):
    output=[]
    for i in range(0,len(pack['raw']),8):
        output.append(net(**fair.inputs(pack,slice(i,i+8),'cuda'),**kwargs)['queries'].float().cpu().numpy())
    return np.concatenate(output)


def run(net,pack,unit,role='source'):
    net.eval();name=unit['name'];output=[];calls=0;backwards=0
    base=fair.predict(net,pack,'cuda');calls+=(len(pack['raw'])+7)//8
    for kind in ['random10','block']:
        mm=missing_mask(pack['ids'],kind)
        changed=dict(pack,point_mask=pack['point_mask']&mm[:,:,None,None])
        changed['raw']=np.where(changed['point_mask'][...,None],pack['raw'],0.)
        q=fair.predict(net,changed,'cuda')['queries'];calls+=(len(pack['raw'])+7)//8
        c.save_npz(c.PRIVATE/'diagnostics'/name/(role+'_'+kind+'.npz'),queries=q,record_visible=mm)
        output.append(dict(unit=name,role=role,diagnostic='missing_'+kind,
            frozen_intervention_not_retrained=True,scoring=risk(q,pack)))
    if unit['arm']=='C0' or unit['arm'].endswith('-FAIR'):
        return dict(unit=name,role=role,rows=output,forward_calls=calls,backward_calls=backwards,
            optimizer_updates=0,observer_roles='NOT_APPLICABLE_TO_LEGACY_HEAD')
    for kind,kw in [('future_identity',dict(future_identity=True)),('history_identity',dict(history_identity=True))]:
        q=predict_intervention(net,pack,**kw);calls+=(len(pack['raw'])+7)//8
        output.append(dict(unit=name,role=role,diagnostic=kind,scoring=risk(q,pack),
            maximum_encoded_change=float(np.abs(q-base['queries']).max()),frozen_intervention_not_retrained=True))
        c.save_npz(c.PRIVATE/'diagnostics'/name/(role+'_'+kind+'.npz'),queries=q)
    states=[];anchors=[];thetas_h=[];thetas_f=[];numbers=[]
    with torch.no_grad():
        for i in range(0,len(pack['raw']),8):
            z=net(**fair.inputs(pack,slice(i,i+8),'cuda'),return_context=True);calls+=1
            ctx=z['context'];states.append(ctx['state']);anchors.append(z['anchor'])
            thetas_h.append(ctx['theta_h']);thetas_f.append(ctx['theta_f'])
            for k in range(len(z['anchor'])):
                numbers.append(dict(domain=str(pack['domains'][i+k]),
                    prior_step_mean=float(ctx['prior_steps'][k].mean()),
                    correction_step_mean=float(ctx['correction_steps'][k].mean()),
                    gate_mean=float(ctx['gate'][k].mean()),gate_p95=float(torch.quantile(ctx['gate'][k].flatten(),.95)),
                    lambda_mean=float(ctx['theta_h'][0][k].mean()),lambda_min=float(ctx['theta_h'][0][k].min()),
                    lambda_max=float(ctx['theta_h'][0][k].max()),kappa_mean=float(ctx['kappa'][k].mean()),
                    valid_records=int(ctx['valid'][k].sum())))
        state=torch.cat(states);anchor=torch.cat(anchors)
        th=tuple(torch.cat([t[j] for t in thetas_h]) for j in [0,1])
        tf=tuple(torch.cat([t[j] for t in thetas_f]) for j in [0,1])
    domain_rows=[]
    for d in sorted(set(pack['domains'].astype(str))):
        rows=[r for r in numbers if r['domain']==d]
        domain_rows.append(dict(domain=d,cells=len(rows),
            **{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='domain'}))
    output.append(dict(unit=name,role=role,diagnostic='numerical_action',by_source=domain_rows,
        sampling_unit='battery_summary;tokens_not_independent'))
    # Keep permutations within a source, excluding singletons from this diagnostic.
    donor=np.arange(len(state));diagnosable=np.zeros(len(state),bool)
    for d in sorted(set(pack['domains'].astype(str))):
        indices=np.where(pack['domains'].astype(str)==d)[0]
        if len(indices)<2:continue
        seed=int.from_bytes(hashlib.sha256((str(d)+'/20261103/theta').encode()).digest()[:8],'big')
        order=np.random.default_rng(seed).permutation(indices);donor[order]=np.roll(order,1);diagnosable[indices]=True
    if diagnosable.any():
        ix=np.where(diagnosable)[0];sub={k:v[ix] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(state)
            else v for k,v in pack.items()}
        with torch.no_grad():
            qs=torch.tensor(c.QUERY,device='cuda',dtype=state.dtype)
            tt=(tf[0][donor],tf[1][donor]);hh=(th[0][donor],th[1][donor])
            future=flow(state[:,None],(qs[None,:,None]-100)/1000.,(tt[0][:,None],tt[1][:,None]))
            correction=net.decoder(future).squeeze(-1)-net.decoder(state).squeeze(-1)[:,None]
            q_future=(anchor[:,None]+correction).cpu().numpy()
            q_both=[]
            for i in range(0,len(state),8):
                pred=net(**fair.inputs(pack,slice(i,i+8),'cuda'),theta_override=(
                    (hh[0][i:i+8],hh[1][i:i+8]),(tt[0][i:i+8],tt[1][i:i+8])))
                q_both.append(pred['queries'].cpu().numpy());calls+=1
            q_both=np.concatenate(q_both)
        output.append(dict(unit=name,role=role,diagnostic='theta_permutation',diagnosable_cells=int(diagnosable.sum()),
            total_cells=len(state),compatibility='same_source;singleton_excluded',
            original_same_subset=risk(base['queries'][ix],sub),future_only=risk(q_future[ix],sub),
            history_and_future=risk(q_both[ix],sub),
            interpretation='frozen_dependence;future_only_can_mismatch_state;not_physical_causation'))
        c.save_npz(c.PRIVATE/'diagnostics'/name/(role+'_theta_permutation.npz'),
            queries_future_only=q_future,queries_history_future=q_both,donor=donor,diagnosable=diagnosable)
    ranks=[]
    # Only source has the registered Jacobian sample; selection never uses errors.
    if role=='source':
        for d in sorted(set(pack['domains'].astype(str))):
            indices=np.where(pack['domains'].astype(str)==d)[0]
            chosen=sorted(indices,key=lambda i:hashlib.sha256(str(pack['ids'][i]).encode()).hexdigest())[:2]
            for i in chosen:
                supported=pack['score_mask'][i,c.QUERY-1]
                qs=torch.tensor(c.QUERY[supported],device='cuda',dtype=state.dtype)
                if not len(qs):continue
                t=(tf[0][i].detach(),tf[1][i].detach());initial=state[i].detach().requires_grad_()
                def function(s):
                    fut=flow(s[None],(qs[:,None]-100)/1000.,t)
                    return net.decoder(fut).squeeze(-1)-net.decoder(s).squeeze(-1)
                jac=torch.autograd.functional.jacobian(function,initial,vectorize=True);backwards+=1
                sigma=torch.linalg.svdvals(jac.detach()).double()
                squared=sigma.square();den=float(squared.square().sum())
                ranks.append(dict(domain=d,queries=len(qs),r=net.r,
                    participation_ratio=float(squared.sum().square()/squared.square().sum()) if den>0 else 0.,
                    singular_values=sigma.cpu().tolist()))
        output.append(dict(unit=name,role=role,diagnostic='state_readout_sensitivity_rank',cells=len(ranks),
            examples=ranks,theta_c_anchor_fixed=True,physical_order_interpretation=False))
    return dict(unit=name,role=role,rows=output,forward_calls=calls,backward_calls=backwards,optimizer_updates=0)
