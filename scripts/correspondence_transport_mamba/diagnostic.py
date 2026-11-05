"""One registered source-only frozen intervention pass, before target scoring."""
import numpy as np
import torch
from . import common as c
from .io import inputs
from scripts.signal_only_4lodo_epo import metrics


def distribution(values):
    v=np.asarray(values,dtype=np.float64).reshape(-1)
    assert np.isfinite(v).all()
    return dict(count=len(v),mean=float(v.mean()) if len(v) else None,mean_absolute=float(np.abs(v).mean()) if len(v) else None,
        **{f'p{q:02}':float(np.quantile(v,q/100)) if len(v) else None for q in (0,5,25,50,75,95,100)})


@torch.no_grad()
def predict_correspondence(network,pack,unit):
    from .evaluate import archive_prediction,score_archive,load_archive,Checks
    directory=c.PRIVATE/'source_correspondence_diagnostics'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
    receipt_path=c.PUBLIC/'correspondence_usage'/(unit['name']+'.json')
    assert not receipt_path.exists(),'SECOND_SOURCE_DIAGNOSTIC_PASS_FORBIDDEN'
    variants={'ORIGINAL':{k:[] for k in ('queries','learned_anchor')}}
    if unit['arm']=='CT-FULL':variants.update({mode:{k:[] for k in ('queries','learned_anchor')} for mode in ('STATE_IDENTITY','ZERO_DISPLACEMENT')})
    norms={key:[] for key in ('global_summary','regional_summary','regional_change')};calls=0
    network.eval()
    for start in range(0,len(pack['raw']),8):
        inp=inputs(pack,slice(start,start+8),'cuda')
        for mode,chunks in variants.items():
            out=network(**inp,return_context=mode=='ORIGINAL',state_identity=mode=='STATE_IDENTITY',zero_displacement=mode=='ZERO_DISPLACEMENT')
            chunks['queries'].append(out['queries'].cpu().numpy().astype(np.float64));chunks['learned_anchor'].append(out['anchor'].cpu().numpy().astype(np.float64))
            if mode=='ORIGINAL':
                for key in norms:norms[key].append(out['context'][key].norm(dim=-1).cpu().numpy())
            calls+=1
    checks=Checks();interventions={};original=None
    for mode,chunks in variants.items():
        out={k:np.concatenate(v) for k,v in chunks.items()};out['prediction']=metrics.dense_from_queries(out['queries'])
        path=directory/(mode+'.npz');archive_prediction(path,out,pack)
        scoring,_=score_archive(load_archive(path),checks,unit['name']+'/'+mode)
        interventions[mode]=dict(scoring=scoring,archive_sha256=c.sha(path),frozen_weight_intervention=True,independently_retrained=False)
        if mode=='ORIGINAL':original=out
    arrays={k:np.concatenate(v) for k,v in norms.items()}
    arrays['fusion_global_ratio']=arrays['regional_change']/np.maximum(arrays['global_summary'],1e-12)
    norm_path=directory/'summary_norms.npz';c.save_npz(norm_path,**arrays)
    prefix_stats=[]
    for cutoff in (40,60,80,100):
        f=pack['ct_features'][:,:cutoff];pairs=f[...,6]>0
        valid=f[...,5]>0
        previous=np.concatenate((np.zeros_like(valid[:,:1]),valid[:,:-1]),axis=1)
        fixed=(valid&previous)[...,None]*np.eye(15,dtype=np.float32)
        correspondence=pack['ct_w'][:,:cutoff]
        prefix_stats.append(dict(cutoff=cutoff,pairs=int(pairs.sum()),valid_patch_rows=int((f[...,5]>0).sum()),
            correspondence_rows_distribution=distribution(correspondence.sum(-1)),
            rows_differing_from_fixed_index=int(np.any(correspondence!=fixed,axis=-1).sum()),
            supported_rows_without_same_index_previous_patch=int((pairs&~previous).sum()),
            offdiagonal_weight_mass=float(correspondence.sum()-np.trace(correspondence,axis1=-2,axis2=-1).sum()),
            displacement=distribution(f[...,3][pairs]),entropy=distribution(f[...,4][pairs]),
            fallback_record_phases=int(pack['ct_fallback'][:,:cutoff].sum()),
            observed_record_phases=int((pack['point_mask'][:,:cutoff].any(-1)).sum())))
    value=dict(status='COMPLETE',unit=unit,split='source-validation',cutoff=100,source_cells=len(pack['raw']),
        forward_calls=calls,extra_intervention_forward_calls=calls-(len(pack['raw'])+7)//8,
        optimizer_updates=0,target_arrays_read=0,usage={k:distribution(v) for k,v in arrays.items()},
        prefix_correspondence=prefix_stats,interventions=interventions,private_norm_archive_sha256=c.sha(norm_path),
        independent_checks=checks.count,maximum_scoring_difference=checks.maximum_absolute_difference,
        interpretation='sensitivity_of_frozen_weights_not_retrained_ablation_or_physical_causality')
    c.write(receipt_path,value)
    assert all(p.grad is None for p in network.parameters())
    return original,calls


def unavailable(unit,reason):
    raise RuntimeError('NEW_DIAGNOSTIC_REQUIRES_SELECTED_CHECKPOINT_'+reason)


def verify_seal():
    path=c.PUBLIC/'SOURCE_CORRESPONDENCE_DIAGNOSTICS_SEALED.json';seal=c.read(path)
    expected={u['name'] for u in c.units() if u['action']=='new_train'}
    assert seal['status']=='ALL_24_SOURCE_CORRESPONDENCE_DIAGNOSTICS_SEALED' and set(seal['receipts'])==expected
    for name,h in seal['receipts'].items():
        assert c.sha(c.PUBLIC/'correspondence_usage'/(name+'.json'))==h
    return seal


def seal():
    path=c.PUBLIC/'SOURCE_CORRESPONDENCE_DIAGNOSTICS_SEALED.json'
    if path.exists():return verify_seal()
    assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
    receipts={}
    for unit in c.units():
        if unit['action']!='new_train':continue
        p=c.PUBLIC/'correspondence_usage'/(unit['name']+'.json');r=c.read(p)
        assert r['status']=='COMPLETE' and r['unit']==unit and r['target_arrays_read']==0 and r['optimizer_updates']==0
        receipts[unit['name']]=c.sha(p)
    c.write(path,dict(status='ALL_24_SOURCE_CORRESPONDENCE_DIAGNOSTICS_SEALED',receipts=receipts,
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),target_results_used=False))
    return verify_seal()
