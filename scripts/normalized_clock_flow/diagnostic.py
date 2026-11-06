"""Source-only cached-state clock readouts; no repeated encoder or updates."""
from pathlib import Path
import math
import numpy as np
import torch
from . import common as c
from .clock import parameters_from_raw,normalized_clock
from .io import inputs
from .evaluate import archive_prediction,score_archive,load_archive,Checks
from .train import atomic_torch_save
from scripts.signal_only_4lodo_epo import metrics

def summarize(values):
    a=np.asarray(values,dtype=np.float64);a=a[np.isfinite(a)]
    return dict(count=int(len(a)),min=float(a.min()) if len(a) else None,q25=float(np.quantile(a,.25)) if len(a) else None,
        median=float(np.median(a)) if len(a) else None,mean=float(a.mean()) if len(a) else None,q75=float(np.quantile(a,.75)) if len(a) else None,max=float(a.max()) if len(a) else None)

def clock_geometry(T,tau):
    """Affine fit uses only the same fixed, known query coordinates for all cells."""
    T=np.asarray(T,dtype=np.float64);tau=np.asarray(tau,dtype=np.float64)
    assert T.ndim==2 and T.shape[1]==len(tau) and np.isfinite(T).all()
    k=(T*tau[None]).sum(-1)/max(float((tau*tau).sum()),1e-12)
    residual=T-k[:,None]*tau[None]
    nonaffinity=np.linalg.norm(residual,axis=1)/np.maximum(np.linalg.norm(T,axis=1),1e-12)
    return k,nonaffinity

def legal_support(pack):
    truth=(np.float32(.8)+np.float32(.2)*pack['target_encoded'].astype(np.float32)).astype(np.float64)
    return pack['score_mask'].astype(bool)&(np.arange(truth.shape[1])[None]>=100)&(truth>.01)

@torch.no_grad()
def predict_source(network,pack,unit):
    root=c.PRIVATE/'source_clock_diagnostics'/unit['name'];root.mkdir(parents=True,exist_ok=True)
    receipt=c.PUBLIC/'clock_usage'/(unit['name']+'.json')
    if receipt.exists():
        prior=c.read(receipt);assert prior['status']=='COMPLETE' and prior['unit']==unit
        path=root/'ORIGINAL.npz';assert c.sha(path)==prior['interventions']['ORIGINAL']['archive_sha256']
        saved=load_archive(path);return {k:saved[k] for k in ('queries','learned_anchor','prediction')},0
    modes=('ORIGINAL','RATE_ONE') if unit['arm']=='NC-RATE' else ('ORIGINAL','IDENTITY','AFFINE')
    outputs={m:dict(queries=[],learned_anchor=[]) for m in modes};saved={k:[] for k in ('state','condition','rate','mean','clock_raw','T','speed','rate_multipliers')}
    batches={};new_calls=0;device=next(network.parameters()).device;network.eval()
    selected=c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))['selected_checkpoint_sha256']
    for start in range(0,len(pack['raw']),8):
        end=min(start+8,len(pack['raw']));p=root/'encoded_batches'/f'{start:06d}.pt';mark=p.with_suffix('.json')
        identity=dict(unit=unit,start=start,end=end,selected_checkpoint_sha256=selected)
        if p.exists():
            batch=torch.load(p,map_location=device,weights_only=False);assert batch['identity']==identity
        else:
            assert not mark.exists(),'ENCODER_CALL_ALREADY_SPENT_WITHOUT_SAVED_CACHE'
            c.write(mark,dict(identity,encoder_calls=1))
            out=network(**inputs(pack,slice(start,end),device),cutoff=100,return_context=True);ctx=out['context'];new_calls+=1
            batch=dict(identity=identity,context={k:(tuple(v.detach().cpu() for v in ctx[k]) if k=='theta_f' else ctx[k].detach().cpu()) for k in ('state','anchor','c','theta_f','clock_raw','T','speed','rate_multiplier')},queries=out['queries'].detach().cpu())
            atomic_torch_save(p,batch)
            batch=torch.load(p,map_location=device,weights_only=False)
        ctx=batch['context'];batches[p.name]=c.sha(p)
        outputs['ORIGINAL']['queries'].append(batch['queries'].cpu().numpy().astype(np.float64));outputs['ORIGINAL']['learned_anchor'].append(ctx['anchor'].cpu().numpy().astype(np.float64))
        for mode in modes[1:]:
            alt,_=network.readout(ctx['state'],ctx['c'],ctx['theta_f'],ctx['clock_raw'],None,100,ctx['anchor'],mode)
            assert torch.equal(alt['anchor'],ctx['anchor'])
            outputs[mode]['queries'].append(alt['queries'].cpu().numpy().astype(np.float64));outputs[mode]['learned_anchor'].append(alt['anchor'].cpu().numpy().astype(np.float64))
        for key,value in [('state',ctx['state']),('condition',ctx['c']),('rate',ctx['theta_f'][0]),('mean',ctx['theta_f'][1]),('clock_raw',ctx['clock_raw']),('T',ctx['T']),('speed',ctx['speed']),('rate_multipliers',ctx['rate_multiplier'])]:saved[key].append(value.cpu().numpy())
    saved={k:np.concatenate(v) for k,v in saved.items()};support=legal_support(pack);tau=(c.QUERY-100)/1000.
    k,nonaffinity=clock_geometry(saved['T'],tau)
    gamma,onset,width=[v.numpy() for v in parameters_from_raw(torch.from_numpy(saved['clock_raw']).double())]
    dense_tau=(np.arange(101,5001)-100)/1000.
    # Evaluate geometry at known record coordinates; support is used for
    # reporting only, never to normalize or fit the clock.
    if unit['arm']=='NC-RATE':Td=np.broadcast_to(dense_tau[None],(len(gamma),len(dense_tau)));vd=np.ones_like(Td)
    else:
        td,vs=normalized_clock(torch.from_numpy(dense_tau)[None],torch.from_numpy(saved['clock_raw']).double());Td,vd=td.numpy(),vs.numpy()
    sup=support[:,100:];affine=k[:,None]*dense_tau[None];notclose=np.abs(Td-affine)>(2e-6+1e-5*np.abs(Td))
    visibility=np.full(len(sup),np.nan);band=np.full(len(sup),np.nan);center_span=np.zeros(len(sup),dtype=bool);support_counts=sup.sum(-1)
    speed_supported=[];ratio_supported=[]
    for i,m in enumerate(sup):
        if not m.any():continue
        visibility[i]=notclose[i,m].mean();speed_supported.extend(vd[i,m]);ratio_supported.extend(Td[i,m]/dense_tau[m])
        if unit['arm']!='NC-RATE':
            band[i]=(np.abs(dense_tau[m]-onset[i])<=width[i]).mean();center_span[i]=dense_tau[m].min()<=onset[i]<=dense_tau[m].max()
    details=dict(ids=pack['ids'],domains=pack['domains'],**saved,affine_k=k,nonaffinity=nonaffinity,gamma=gamma,onset=onset,width=width,
        legal_positions=support_counts,legal_nonaffine_fraction=visibility,legal_transition_band_fraction=band,onset_within_legal_span=center_span)
    c.save_npz(root/'details.npz',**details)
    c.write(root/'CACHE_MANIFEST.json',dict(selected_checkpoint_sha256=selected,batches=batches,encoder_forward_calls=len(batches),microbatch=8))
    checks=Checks();interventions={};original=None;original_native=None
    for mode in modes:
        output={key:np.concatenate(parts) for key,parts in outputs[mode].items()};output['prediction']=metrics.dense_from_queries(output['queries'])
        path=root/(mode+'.npz');archive_prediction(path,output,pack)
        scores,cells=score_archive(load_archive(path),checks,unit['name']+'/'+mode);c.write(root/(mode+'_cells.json'),cells)
        native=(np.float32(.8)+np.float32(.2)*output['prediction'].astype(np.float32)).astype(np.float64)
        if mode=='ORIGINAL':original=output;original_native=native
        delta=output['queries']-original['queries'];legal_delta=native[support]-original_native[support]
        interventions[mode]=dict(scoring=scores,archive_sha256=c.sha(path),all_fixed_query_encoded_MAE=float(np.abs(delta).mean()),all_fixed_query_encoded_max=float(np.abs(delta).max()),
            scored_positions=int(support.sum()),legal_native_output_MAE=float(np.abs(legal_delta).mean()) if len(legal_delta) else None,legal_native_output_RMSE=float(np.sqrt(np.mean(legal_delta**2))) if len(legal_delta) else None,
            legal_native_output_max=float(np.abs(legal_delta).max()) if len(legal_delta) else None)
    activation=dict(clock_active=unit['arm']!='NC-RATE',raw_coordinates=[summarize(saved['clock_raw'][:,j]) for j in range(3)],
        gamma=summarize(gamma) if unit['arm']!='NC-RATE' else None,onset=summarize(onset) if unit['arm']!='NC-RATE' else None,width=summarize(width) if unit['arm']!='NC-RATE' else None,
        fixed_grid_nonaffinity=summarize(nonaffinity),fixed_grid_affine_k=summarize(k),fixed_grid_speed=summarize(saved['speed'].ravel()),fixed_grid_T_over_tau=summarize((saved['T']/tau[None]).ravel()),
        legal_speed=summarize(speed_supported),legal_T_over_tau=summarize(ratio_supported),legal_nonaffine_fraction=summarize(visibility),
        onset_within_legal_span_cells=int(center_span.sum()) if unit['arm']!='NC-RATE' else None,legal_transition_band_fraction=summarize(band) if unit['arm']!='NC-RATE' else None,
        rate_multipliers=summarize(saved['rate_multipliers'].ravel()),source_domain_geometry=[dict(source_domain=d,cell_appearances=int((pack['domains'].astype(str)==d).sum()),nonaffinity=summarize(nonaffinity[pack['domains'].astype(str)==d])) for d in sorted(set(pack['domains'].astype(str)))])
    c.write(receipt,dict(status='COMPLETE',unit=unit,selected_checkpoint_sha256=selected,source_cells=len(pack['ids']),encoder_forward_calls=len(batches),decoder_only_intervention_modes=list(modes[1:]),
        additional_diagnostic_encoder_calls=0,encoder_forwards_this_invocation=new_calls,optimizer_updates=0,target_arrays_read=0,
        activation=activation,interventions=interventions,detail_archive_sha256=c.sha(root/'details.npz'),cache_manifest_sha256=c.sha(root/'CACHE_MANIFEST.json'),
        nonaffine_numeric_comparison_atol=2e-6,nonaffine_numeric_comparison_rtol=1e-5,affine_k_uses_labels_or_future_support=False,
        dense_clock_geometry_evaluation_dtype='float64_from_saved_fp32_raw;prediction_scores_from_original_FP32_forward_and_fixed_query_interpolation',
        global_vs_conditional_capacity_not_equal=True,frozen_interventions_not_retrained_ablation=True))
    return original,new_calls

def seal():
    path=c.PUBLIC/'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json'
    if path.exists():return verify_seal()
    receipts={};rows=[]
    for u in c.units():
        if u['action']!='new_train':continue
        p=c.PUBLIC/'clock_usage'/(u['name']+'.json');v=c.read(p)
        assert v['status']=='COMPLETE' and v['optimizer_updates']==v['target_arrays_read']==v['additional_diagnostic_encoder_calls']==0
        receipts[u['name']]=c.sha(p);rows.append(v)
    assert len(receipts)==24
    c.write(c.PUBLIC/'CLOCK_MECHANISM_DIAGNOSTICS.json',dict(status='PASS',models=24,standard_source_encoder_calls=sum(r['encoder_forward_calls'] for r in rows),additional_encoder_calls=0,optimizer_updates=0,source_only=True,rows=rows))
    c.write(path,dict(status='ALL_24_SOURCE_CLOCK_DIAGNOSTICS_SEALED',receipts=receipts,mechanism_sha256=c.sha(c.PUBLIC/'CLOCK_MECHANISM_DIAGNOSTICS.json'),target_used=False))
    return verify_seal()

def verify_seal():
    v=c.read(c.PUBLIC/'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json');expected={u['name'] for u in c.units() if u['action']=='new_train'}
    assert v['status']=='ALL_24_SOURCE_CLOCK_DIAGNOSTICS_SEALED' and set(v['receipts'])==expected
    for name,digest in v['receipts'].items():assert c.sha(c.PUBLIC/'clock_usage'/(name+'.json'))==digest
    assert c.sha(c.PUBLIC/'CLOCK_MECHANISM_DIAGNOSTICS.json')==v['mechanism_sha256'];return v
