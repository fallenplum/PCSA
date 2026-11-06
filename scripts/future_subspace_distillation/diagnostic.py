"""Preregistered source-only code predictability and frozen fusion intervention."""
import numpy as np
import torch
from . import common as c
from .io import inputs
from .teacher import MaskedFactorTeacher,pilot_mask,information_summary
from .teacher_stage import completion
from scripts.signal_only_4lodo_epo import metrics

def distribution(values):
    v=np.asarray(values,dtype=np.float64).reshape(-1);assert np.isfinite(v).all()
    return dict(count=len(v),mean=float(v.mean()) if len(v) else None,mean_absolute=float(np.abs(v).mean()) if len(v) else None,
        **{f'p{q:02}':float(np.quantile(v,q/100)) if len(v) else None for q in (0,5,25,50,75,95,100)})

def validation_teacher(fold):
    c.verify_source_seal()
    folder=c.PRIVATE/'teacher_source_validation'/fold
    with c.process_lock(folder/'PROCESS_LOCK'):
        receipt=folder/'RECEIPT.json';path=folder/'posterior.npz'
        if receipt.exists():
            value=c.read(receipt);assert c.sha(path)==value['archive_sha256']
            with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files},value
        entry=c.read(c.PUBLIC/'TEACHER_FIT_MANIFEST.json')['fits'][fold]
        tpath=c.ROOT/entry['teacher_relative_path'];assert c.sha(tpath)==entry['final_teacher_sha256']
        teacher=MaskedFactorTeacher.load(tpath)
        ids,domains,y,mask=c.load_teacher_labels(fold,'val')
        post=teacher.posterior(y,mask)
        visible,hidden=pilot_mask(ids,mask,c.QUERY)
        masked_post=teacher.posterior(y,visible)
        eig,trace,rank,anis=information_summary(post)
        meig,mtrace,mrank,manis=information_summary(masked_post)
        c.save_npz(path,ids=ids,domains=domains,**post,original_query_support=mask.sum(1),masked_information=masked_post['information'],
            masked_code=masked_post['code'],visible=visible,hidden=hidden)
        value=dict(status='COMPLETE',fold=fold,source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
            archive_sha256=c.sha(path),teacher_sha256=c.sha(tpath),new_statistical_fits=0,new_optimizer_updates=0,
            completion=completion(teacher,y,visible,hidden),C_eigenvalues=distribution(eig),C_trace=distribution(trace),
            C_effective_rank=distribution(rank),C_anisotropy=distribution(anis),masked_C_anisotropy=distribution(manis),
            original_legal_query_support=distribution(mask.sum(1)),teacher_eligible_query_support=distribution(post['support']),
            original_legal_labels_on_teacher_ineligible_queries=int((mask&~teacher.eligible[None]).sum()),
            C_trace_reduction_after_masking=distribution(trace-mtrace),
            posterior_covariance_reduction_PSD_min_eigenvalue=float(np.linalg.eigvalsh(post['information']-masked_post['information']).min()))
        assert value['posterior_covariance_reduction_PSD_min_eigenvalue']>=-1e-9
        c.write(receipt,value)
        return dict(ids=ids,domains=domains,original_query_support=mask.sum(1),**post),value

def errors(pred,code,info):
    e=pred-code;r=e.shape[-1];trace=np.trace(info,axis1=-2,axis2=-1)
    return dict(unweighted=np.square(e).mean(-1),ISO=trace/r*np.square(e).mean(-1),
        SUB=np.einsum('bi,bij,bj->b',e,info,e)/r)

@torch.no_grad()
def predict_fsd(network,pack,unit):
    from .evaluate import archive_prediction,score_archive,load_archive,Checks
    directory=c.PRIVATE/'source_fsd_diagnostics'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
    receipt_path=c.PUBLIC/'fsd_usage'/(unit['name']+'.json')
    assert not receipt_path.exists(),'SECOND_SOURCE_DIAGNOSTIC_PASS_FORBIDDEN'
    post,teacher_diagnostic=validation_teacher(unit['fold'])
    np.testing.assert_array_equal(pack['ids'],post['ids'])
    variants={mode:{k:[] for k in ('queries','learned_anchor')} for mode in ('ORIGINAL','FUSION_ZERO')}
    norms={k:[] for k in ('global_summary','fusion_change')};codes={k:[] for k in (40,60,80,100)};calls=0
    network.eval()
    assert not any('teacher' in k for k in network.state_dict())
    for start in range(0,len(pack['raw']),8):
        inp=inputs(pack,slice(start,start+8),'cuda')
        for cutoff in (100,40,60,80):
            out=network(**inp,cutoff=cutoff,return_context=True)
            codes[cutoff].append(out['context']['predicted_code'].cpu().numpy().astype(np.float64));calls+=1
            if cutoff==100:
                for k in norms:norms[k].append(out['context'][k].norm(dim=-1).cpu().numpy())
                variants['ORIGINAL']['queries'].append(out['queries'].cpu().numpy().astype(np.float64))
                variants['ORIGINAL']['learned_anchor'].append(out['anchor'].cpu().numpy().astype(np.float64))
        off=network(**inp,fusion_zero=True);calls+=1
        variants['FUSION_ZERO']['queries'].append(off['queries'].cpu().numpy().astype(np.float64))
        variants['FUSION_ZERO']['learned_anchor'].append(off['anchor'].cpu().numpy().astype(np.float64))
    checks=Checks();interventions={};original=None
    for mode,chunks in variants.items():
        output={k:np.concatenate(v) for k,v in chunks.items()};output['prediction']=metrics.dense_from_queries(output['queries'])
        path=directory/(mode+'.npz');archive_prediction(path,output,pack)
        scoring,_=score_archive(load_archive(path),checks,unit['name']+'/'+mode)
        interventions[mode]=dict(scoring=scoring,archive_sha256=c.sha(path),frozen_weight_intervention=True,independently_retrained=False)
        if mode=='ORIGINAL':original=output
    arrays={k:np.concatenate(v) for k,v in norms.items()}
    arrays['fusion_global_ratio']=arrays['fusion_change']/np.maximum(arrays['global_summary'],1e-12)
    c.save_npz(directory/'summary_norms.npz',**arrays)
    code_arrays={str(k):np.concatenate(v) for k,v in codes.items()}
    c.save_npz(directory/'predicted_codes.npz',**code_arrays)
    prior=errors(np.zeros_like(post['code']),post['code'],post['information']);code_rows=[]
    for cutoff,pred in code_arrays.items():
        err=errors(pred,post['code'],post['information'])
        for domain in ['ALL']+sorted(set(map(str,pack['domains']))):
            ix=np.ones(len(pred),bool) if domain=='ALL' else pack['domains']==domain
            code_rows.append(dict(cutoff=int(cutoff),source_domain=domain,cells=int(ix.sum()),
                supervised_cells=int((post['support'][ix]>0).sum()),
                **{name+'_student_error':float(value[ix].mean()) for name,value in err.items()},
                **{name+'_prior_zero_error':float(value[ix].mean()) for name,value in prior.items()},
                **{name+'_student_gain_over_zero':float((prior[name][ix]-err[name][ix]).mean()) for name in prior}))
    info=post['information'];eig,trace,rank,anis=information_summary(post)
    strata=[]
    for low,high in ((0,0),(1,4),(5,8),(9,16),(17,32),(33,128)):
        ix=(post['support']>=low)&(post['support']<=high)
        if not ix.any():continue
        err=errors(code_arrays['100'],post['code'],info)
        strata.append(dict(observed_queries_low=low,observed_queries_high=high,cells=int(ix.sum()),
            support_definition='teacher_eligible_legal_future_queries;original_scoring_support_unchanged',
            original_legal_query_support_mean=float(post['original_query_support'][ix].mean()),
            C_trace_mean=float(trace[ix].mean()),C_anisotropy_mean=float(anis[ix].mean()),
            **{name+'_student_error':float(value[ix].mean()) for name,value in err.items()},
            **{name+'_prior_zero_error':float(value[ix].mean()) for name,value in prior.items()}))
    value=dict(status='COMPLETE',unit=unit,split='source-validation',source_cells=len(pack['raw']),forward_calls=calls,
        extra_intervention_forward_calls=(len(pack['raw'])+7)//8,code_diagnostic_forward_calls=3*((len(pack['raw'])+7)//8),
        optimizer_updates=0,target_arrays_read=0,usage={k:distribution(v) for k,v in arrays.items()},
        student_code_predictability=code_rows,support_strata=strata,interventions=interventions,
        teacher_validation_diagnostic=teacher_diagnostic,teacher_in_exported_state=False,
        code_archive_sha256=c.sha(directory/'predicted_codes.npz'),
        private_norm_archive_sha256=c.sha(directory/'summary_norms.npz'),independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
        interpretation='code_prediction_and_frozen_sensitivity_not_physical_identification_or_retrained_ablation')
    c.write(receipt_path,value)
    assert all(p.grad is None for p in network.parameters())
    return original,calls

def unavailable(unit,reason):raise RuntimeError('NEW_FSD_DIAGNOSTIC_REQUIRES_SELECTED_'+reason)

def verify_seal():
    seal=c.read(c.PUBLIC/'SOURCE_FSD_DIAGNOSTICS_SEALED.json')
    expected={u['name'] for u in c.units() if u['action']=='new_train'}
    assert seal['status']=='ALL_24_SOURCE_FSD_DIAGNOSTICS_SEALED' and set(seal['receipts'])==expected
    for name,h in seal['receipts'].items():assert c.sha(c.PUBLIC/'fsd_usage'/(name+'.json'))==h
    return seal

def seal():
    path=c.PUBLIC/'SOURCE_FSD_DIAGNOSTICS_SEALED.json'
    if path.exists():return verify_seal()
    assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
    receipts={}
    for unit in c.units():
        if unit['action']!='new_train':continue
        p=c.PUBLIC/'fsd_usage'/(unit['name']+'.json');r=c.read(p)
        assert r['status']=='COMPLETE' and r['unit']==unit and r['target_arrays_read']==0 and r['optimizer_updates']==0
        receipts[unit['name']]=c.sha(p)
    c.write(path,dict(status='ALL_24_SOURCE_FSD_DIAGNOSTICS_SEALED',receipts=receipts,
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),target_results_used=False))
    return verify_seal()
