"""Pre-target, source-validation-only dependency diagnostics; no updates."""
import math,csv
import numpy as np
import torch
from . import common as c
from .io import inputs
from scripts.signal_only_4lodo_epo import metrics

def distribution(v):
    a=np.asarray(v,dtype=np.float64).reshape(-1);assert np.isfinite(a).all()
    return dict(count=len(a),mean=float(a.mean()),**{'p'+str(q):float(np.quantile(a,q/100)) for q in (0,5,25,50,75,95,100)})
def csv_write(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');out.writeheader();out.writerows(rows)

def decoder_derivative(module,x):
    z=module[0](x)
    derivative=.5*(1+torch.erf(z/math.sqrt(2)))+z*torch.exp(-z.square()/2)/math.sqrt(2*math.pi)
    return torch.einsum('...h,hd->...d',derivative*module[2].weight[0],module[0].weight)

def predict_query(network,pack,unit):
    from .evaluate import archive_prediction,score_archive,load_archive,Checks
    root=c.PRIVATE/'source_query_diagnostics'/unit['name'];root.mkdir(parents=True,exist_ok=True)
    receipt=c.PUBLIC/'query_usage'/(unit['name']+'.json');assert not receipt.exists(),'COMPLETED_DIAGNOSTIC_MUST_NOT_BE_RERUN'
    network.eval();collected={};details={};intervention_rows=[];activations=[];gradient_checks=[];calls=0
    for cutoff in (100,40,60,80):
        parts={m:{k:[] for k in ('queries','learned_anchor','state','attention','rate')} for m in ('ORIGINAL','QUERY_REF','QUERY_ROLL1')}
        summaries={}
        def append(name,value):summaries.setdefault(name,[]).append(value.detach().cpu().numpy())
        for start in range(0,len(pack['raw']),8):
            inp=inputs(pack,slice(start,start+8),'cuda')
            with torch.no_grad():
                out=network(**inp,cutoff=cutoff,return_context=True);calls+=1;ctx=out['context']
                rate,mean=ctx['theta_f'];H=ctx['history'];valid=ctx['valid'];state=ctx['state'];condition=ctx['c'];attention=ctx['attention']
                nvalid=valid.sum(-1);entropy=-(attention*attention.clamp_min(1e-30).log()).sum(-1)
                effective=torch.where((nvalid>0)[:,None],entropy.exp(),0.)
                norm=attention.norm(dim=-1).clamp_min(1e-30)
                cosine=torch.einsum('bjt,bkt->bjk',attention,attention)/(norm[:,:,None]*norm[:,None,:])
                midpoint=.5*(attention[:,:,None]+attention[:,None,:])
                kl1=(attention[:,:,None]*(attention[:,:,None].clamp_min(1e-30).log()-midpoint.clamp_min(1e-30).log())).sum(-1)
                kl2=(attention[:,None,:]*(attention[:,None,:].clamp_min(1e-30).log()-midpoint.clamp_min(1e-30).log())).sum(-1)
                js=.5*(kl1+kl2)
                eye=torch.eye(16,device=H.device)[None]
                append('lambda',rate);append('log_rate_relative_to_initial',(rate/network.state_reader.lambda_init).log())
                append('query_delta_to_e_norm',ctx['rate_query_delta'].norm(dim=-1)/network.state_reader.query.norm(dim=-1).clamp_min(1e-12)[None])
                append('attention_entropy',entropy);append('effective_context_size',effective)
                append('cross_mode_cosine',(cosine*(1-eye)).sum(-1)/15);append('cross_mode_JS',(js*(1-eye)).sum(-1)/15)
                append('state',state);append('state_saturation',(state.abs()>=.95).float())
                q=network.query_records;tau=(q.to(state.dtype)-cutoff)/1000
                derivative=decoder_derivative(network.decoder,ctx['future'])*torch.exp(-rate[:,None]*tau[None,:,None])-decoder_derivative(network.decoder,state)[:,None]
                anchor_derivative=decoder_derivative(network.anchor_head,torch.cat((state,condition),-1))[:,:16]
                append('future_residual_state_RMS_derivative',derivative.square().mean(1).sqrt())
                append('full_prediction_state_RMS_derivative',(derivative+anchor_derivative[:,None]).square().mean(1).sqrt())
                append('anchor_state_abs_derivative',anchor_derivative.abs())
                for mode in parts:
                    if mode=='ORIGINAL':current=out;s=state;a=attention
                    else:
                        reader_rate=network.state_reader.lambda_init[None].expand_as(rate) if mode=='QUERY_REF' else rate.roll(1,-1)
                        s,rd=network.state_reader(H,valid,reader_rate);a=rd['attention']
                        current,_=network.readout(s,condition,(rate,mean),None,cutoff)
                    for field,value in [('queries',current['queries']),('learned_anchor',current['anchor']),('state',s),('attention',a),('rate',rate)]:parts[mode][field].append(value.cpu().numpy())
            if start==0:
                # Same source prefix, all context and real Flow parameters held fixed.
                leaf=rate.detach().clone().requires_grad_();s,_=network.state_reader(H.detach(),valid,leaf)
                prediction,_=network.readout(s,condition.detach(),(rate.detach(),mean.detach()),None,cutoff)
                g=torch.autograd.grad(prediction['queries'].square().mean(),leaf,allow_unused=True)[0]
                gradient_checks.append(dict(cutoff=cutoff,cells=len(leaf),query_path_exists=g is not None,gradient_norm=float(g.norm()) if g is not None else 0.,finite=True if g is None else bool(torch.isfinite(g).all()),direct_flow_rate_and_H_c_detached=True,causal_contribution_fraction=False))
        for metric,values in summaries.items():
            values=np.concatenate(values);details[str(cutoff)+'_'+metric]=values
            for j in range(16):activations.append(dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],cutoff=cutoff,mode_index=j,metric=metric,**distribution(values[:,j])))
        checks=Checks();saved={}
        for mode,blocks in parts.items():
            arrays={k:np.concatenate(v).astype(np.float64) for k,v in blocks.items()};saved[mode]=arrays
            output={k:arrays[k] for k in ('queries','learned_anchor')};output['prediction']=metrics.dense_from_queries(arrays['queries'])
            path=root/(mode+'_'+str(cutoff)+'.npz');archive_prediction(path,output,pack)
            scoring,_=score_archive(load_archive(path),checks,unit['name']+'/'+mode+'/'+str(cutoff))
            for field in ('state','attention','rate'):details[str(cutoff)+'_'+mode+'_'+field]=arrays[field]
            collected[(mode,cutoff)]=dict(scoring=scoring,archive_sha256=c.sha(path))
        for mode in ('QUERY_REF','QUERY_ROLL1'):
            a,b=saved['ORIGINAL'],saved[mode]
            np.testing.assert_array_equal(a['rate'],b['rate'])
            delta=b['queries']-a['queries'];da=b['learned_anchor']-a['learned_anchor'];dr=delta-da[:,None]
            details[str(cutoff)+'_'+mode+'_prediction_delta_RMS']=np.sqrt(np.mean(delta*delta,axis=1))
            sensitivity=dict(prediction_RMS=float(np.sqrt(np.mean(delta*delta))),anchor_RMS=float(np.sqrt(np.mean(da*da))),future_residual_RMS=float(np.sqrt(np.mean(dr*dr))),state_RMS=float(np.sqrt(np.mean((a['state']-b['state'])**2))),attention_RMS=float(np.sqrt(np.mean((a['attention']-b['attention'])**2))))
            for window,original in collected[('ORIGINAL',cutoff)]['scoring'].items():
                changed=collected[(mode,cutoff)]['scoring'][window]
                for domain in ['ALL']+sorted(original['sources']):
                    o=original if domain=='ALL' else original['sources'][domain];v=changed if domain=='ALL' else changed['sources'][domain]
                    intervention_rows.append(dict(unit=unit['name'],arm=unit['arm'],fold=unit['fold'],seed=unit['seed'],cutoff=cutoff,intervention=mode,window=window,source_domain=domain,cells=o['cells'],points=o['points'],**{m:o[m] for m in ('MAPE','MAE','RMSE')},**{'changed_minus_original_'+m:v[m]-o[m] if v[m] is not None else None for m in ('MAPE','MAE','RMSE')},**sensitivity,sensitivity_scope='all_source_validation_cells;errors_subgroup_as_labelled',retrained=False))
    details['ids']=pack['ids'];c.save_npz(root/'details.npz',**details)
    c.write(root/'activation.json',activations);c.write(root/'interventions.json',intervention_rows)
    # Main source replay uses the first K100 original forward without selecting another pass.
    result=dict(status='COMPLETE',unit=unit,source_cells=len(pack['ids']),forward_calls=calls,optimizer_updates=0,target_arrays_read=0,interventions={'ORIGINAL':collected[('ORIGINAL',100)]},gradient_checks=gradient_checks,detail_archive_sha256=c.sha(root/'details.npz'),activation_sha256=c.sha(root/'activation.json'),intervention_sha256=c.sha(root/'interventions.json'))
    c.write(receipt,result)
    with np.load(root/'ORIGINAL_100.npz',allow_pickle=False) as z:output={k:z[k].copy() for k in ('queries','learned_anchor','prediction')}
    return output,calls

def seal():
    path=c.PUBLIC/'SOURCE_QUERY_DIAGNOSTICS_SEALED.json'
    if path.exists():return verify_seal()
    assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
    activations=[];interventions=[];gradients=[];receipts={};ids=set();appearances=0
    for unit in c.units():
        if unit['action']!='new_train':continue
        name=unit['name'];p=c.PUBLIC/'query_usage'/(name+'.json');r=c.read(p)
        assert r['status']=='COMPLETE' and r['optimizer_updates']==r['target_arrays_read']==0
        root=c.PRIVATE/'source_query_diagnostics'/name
        for f,k in [('details.npz','detail_archive_sha256'),('activation.json','activation_sha256'),('interventions.json','intervention_sha256')]:assert c.sha(root/f)==r[k]
        activations+=c.read(root/'activation.json');interventions+=c.read(root/'interventions.json')
        gradients.append(dict(unit=unit,source_query_path_checks=r['gradient_checks'],training_gradient_groups=c.read(c.PUBLIC/'fits'/(name+'.json'))['query_gradient_diagnostics']))
        receipts[name]=c.sha(p)
        with np.load(root/'details.npz',allow_pickle=False) as z:ids.update(map(str,z['ids']));appearances+=len(z['ids'])
    csv_write('QUERY_ACTIVATION',activations);csv_write('QUERY_INTERVENTIONS',interventions)
    c.write(c.PUBLIC/'QUERY_GRADIENT_PATHS.json',dict(source_only=True,optimizer_updates=0,units=gradients,source_context_appearances=appearances,unique_provided_ids=len(ids),repeated_contexts_not_independent=True))
    tables={f:c.sha(c.PUBLIC/f) for f in ('QUERY_ACTIVATION.csv','QUERY_INTERVENTIONS.csv','QUERY_GRADIENT_PATHS.json')}
    c.write(path,dict(status='ALL_16_SOURCE_QUERY_DIAGNOSTICS_SEALED',receipts=receipts,tables=tables,target_used=False))
    return verify_seal()
def verify_seal():
    v=c.read(c.PUBLIC/'SOURCE_QUERY_DIAGNOSTICS_SEALED.json');expected={u['name'] for u in c.units() if u['action']=='new_train'}
    assert v['status']=='ALL_16_SOURCE_QUERY_DIAGNOSTICS_SEALED' and set(v['receipts'])==expected
    for name,h in v['receipts'].items():assert c.sha(c.PUBLIC/'query_usage'/(name+'.json'))==h
    for f,h in v['tables'].items():
        if (c.PUBLIC/f).exists():assert c.sha(c.PUBLIC/f)==h
    return v
