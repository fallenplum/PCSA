"""Frozen source-only evidence diagnostics; teacher and cached old codes are never refit."""
import csv
import numpy as np
import torch
from . import common as c
from .io import inputs
from .evidence import natural_parameters,code_scores
from .teacher_audit import load_teacher,csv_write
from scripts.signal_only_4lodo_epo import metrics

def distribution(values):
    a=np.asarray(values,dtype=np.float64).reshape(-1);assert np.isfinite(a).all()
    return dict(count=len(a),mean=float(a.mean()) if len(a) else None,**{f'p{q:02}':float(np.quantile(a,q/100)) if len(a) else None for q in (0,5,25,50,75,95,100)})

@torch.no_grad()
def predict_evidence(network,pack,unit):
    from .evaluate import archive_prediction,score_archive,load_archive,Checks
    root=c.PRIVATE/'source_evidence_diagnostics'/unit['name'];root.mkdir(parents=True,exist_ok=True)
    receipt=c.PUBLIC/'evidence_usage'/(unit['name']+'.json');assert not receipt.exists(),'REPEATING_COMPLETED_NEURAL_DIAGNOSTIC_FORBIDDEN'
    outputs={key:{k:[] for k in ('queries','learned_anchor')} for key in ('ORIGINAL','FUSION_ZERO')}
    codes={str(k):[] for k in (40,60,80,100)};norms={k:[] for k in ('global_summary','fusion_change')};calls=0
    network.eval()
    assert not any('teacher' in key for key in network.state_dict())
    for start in range(0,len(pack['raw']),8):
        inp=inputs(pack,slice(start,start+8),'cuda')
        for cutoff in (100,40,60,80):
            out=network(**inp,cutoff=cutoff,return_context=True);calls+=1
            codes[str(cutoff)].append(out['context']['predicted_code'].cpu().numpy().astype(np.float64))
            if cutoff==100:
                for key in norms:norms[key].append(out['context'][key].norm(dim=-1).cpu().numpy())
                outputs['ORIGINAL']['queries'].append(out['queries'].cpu().numpy().astype(np.float64))
                outputs['ORIGINAL']['learned_anchor'].append(out['anchor'].cpu().numpy().astype(np.float64))
        out=network(**inp,fusion_zero=True);calls+=1
        outputs['FUSION_ZERO']['queries'].append(out['queries'].cpu().numpy().astype(np.float64))
        outputs['FUSION_ZERO']['learned_anchor'].append(out['anchor'].cpu().numpy().astype(np.float64))
    checks=Checks();interventions={};original=None
    for mode,parts in outputs.items():
        data={k:np.concatenate(v) for k,v in parts.items()};data['prediction']=metrics.dense_from_queries(data['queries'])
        path=root/(mode+'.npz');archive_prediction(path,data,pack)
        scoring,_=score_archive(load_archive(path),checks,unit['name']+'/'+mode)
        interventions[mode]=dict(scoring=scoring,archive_sha256=c.sha(path),frozen_weight_intervention=True,retrained=False)
        if mode=='ORIGINAL':original=data
    arrays={k:np.concatenate(v) for k,v in norms.items()};arrays['fusion_global_ratio']=arrays['fusion_change']/np.maximum(arrays['global_summary'],1e-12)
    c.save_npz(root/'summary_norms.npz',**arrays)
    c.save_npz(root/'predicted_codes.npz',ids=pack['ids'],**{k:np.concatenate(v) for k,v in codes.items()})
    c.write(receipt,dict(status='COMPLETE',unit=unit,source_cells=len(pack['ids']),forward_calls=calls,optimizer_updates=0,target_arrays_read=0,
        usage={k:distribution(v) for k,v in arrays.items()},interventions=interventions,
        code_archive_sha256=c.sha(root/'predicted_codes.npz'),private_norm_archive_sha256=c.sha(root/'summary_norms.npz'),
        independent_checks=checks.count,maximum_scoring_difference=checks.maximum_absolute_difference,
        interpretation='frozen_source_fusion_sensitivity_not_retrained_CAP_or_PM16'))
    return original,calls

def _codes(unit,ids):
    name=unit['name']
    if unit['action']=='new_train':
        usage=c.read(c.PUBLIC/'evidence_usage'/(name+'.json'));path=c.PRIVATE/'source_evidence_diagnostics'/name/'predicted_codes.npz'
    else:
        assert unit['arm'] in ('FSD-CAP','FSD-ISO','FSD-SUB')
        usage=c.read(c.FSD_PUBLIC/'fsd_usage'/(name+'.json'));path=c.fsd_private()/'source_fsd_diagnostics'/name/'predicted_codes.npz'
    assert c.sha(path)==usage['code_archive_sha256']
    with np.load(path,allow_pickle=False) as z:
        if 'ids' in z.files:np.testing.assert_array_equal(z['ids'],ids)
        result={k:z[k].copy() for k in ('40','60','80','100')}
    assert all(v.shape==(len(ids),8) for v in result.values())
    return result,usage

def analyse_codes():
    """Executed once after source sealing, before target; no neural calls."""
    c.verify_source_seal();rows=[];fusion=[];contexts=0;unique_ids=set()
    for fold in c.FOLDS:
        ids,domains,y,mask=c.load_labels(fold,'val');contexts+=len(ids);unique_ids.update(map(str,ids))
        teacher=load_teacher(fold)
        oldcache=c.fsd_private()/'teacher_source_validation'/fold
        oldreceipt=c.read(oldcache/'RECEIPT.json');assert c.sha(oldcache/'posterior.npz')==oldreceipt['archive_sha256']
        with np.load(oldcache/'posterior.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(ids,z['ids'])
            hidden=z['hidden'].copy();visible=z['visible'].copy()
        np.testing.assert_array_equal(hidden|visible,mask)
        mask=mask&teacher.eligible[None];hidden=hidden&teacher.eligible[None]
        control_path=c.ROOT/c.read(c.PUBLIC/'TEACHER_EVIDENCE_MANIFEST.json')['folds'][fold]['controls_relative_path']
        with np.load(control_path,allow_pickle=False) as z:constant=z['training_code_mean'].copy()
        for scope,scoremask in [('ALL_LEGAL_ELIGIBLE',mask),('FIXED_HIDDEN20',hidden)]:
            parameters=[natural_parameters(teacher.basis,teacher.mean,teacher.noise,y[i],scoremask[i]) for i in range(len(ids))]
            valid=scoremask.any(1)
            controls={name:[code_scores(code,p,teacher.basis,teacher.mean,y[i],scoremask[i]) for i,p in enumerate(parameters)]
                for name,code in [('ZERO',np.zeros(8)),('TRAIN_POSTERIOR_MEAN',constant)]}
            for unit in c.units():
                if unit['fold']!=fold or unit['arm'] not in ('FSD-CAP','FSD-ISO','FSD-SUB','FSD-EVID'):continue
                predicted,usage=_codes(unit,ids)
                for cutoff,u in predicted.items():
                    values=[code_scores(u[i],p,teacher.basis,teacher.mean,y[i],scoremask[i]) for i,p in enumerate(parameters)]
                    for domain in ['ALL']+sorted(set(map(str,domains))):
                        ix=np.flatnonzero(valid & (np.ones(len(ids),bool) if domain=='ALL' else domains==domain))
                        if not len(ix):
                            rows.append(dict(unit=unit['name'],arm=unit['arm'],fold=fold,seed=unit['seed'],cutoff=int(cutoff),scope=scope,source_domain=domain,source_contexts=0,query_points=0,status='NO_DIAGNOSTIC_SUPPORT'))
                            continue
                        row=dict(unit=unit['name'],arm=unit['arm'],fold=fold,seed=unit['seed'],cutoff=int(cutoff),scope=scope,source_domain=domain,
                            source_contexts=len(ix),query_points=int(scoremask[ix].sum()),status='COMPLETE',
                            deployed_forecast=False,code_coordinate_semantics='working_conditional_mean;CAP_unidentified_gauge_descriptive_only')
                        for field in ('NLL','NLL_per_observation','query_MSE','query_MAE','observable_gradient_residual','evidence_without_constant'):
                            row[field]=float(np.mean([values[i][field] for i in ix]))
                            for name,control in controls.items():
                                baseline=float(np.mean([control[i][field] for i in ix]));row[name+'_'+field]=baseline
                                row[name+'_minus_student_'+field]=baseline-row[field]
                        rows.append(row)
                if scope=='ALL_LEGAL_ELIGIBLE':
                    for window,original in usage['interventions']['ORIGINAL']['scoring'].items():
                        off=usage['interventions']['FUSION_ZERO']['scoring'][window]
                        fusion.append(dict(unit=unit['name'],arm=unit['arm'],fold=fold,seed=unit['seed'],scope='FROZEN_FUSION_INTERVENTION',
                            window=window,source_contexts=original['cells'],fusion_ratio_median=usage['usage']['fusion_global_ratio']['p50'],
                            **{m:original[m] for m in ('MAPE','MAE','RMSE')},
                            **{'off_minus_original_'+m:off[m]-original[m] if off[m] is not None else None for m in ('MAPE','MAE','RMSE')}))
    csv_write('SOURCE_EVIDENCE_AND_FUSION_DIAGNOSTICS',rows+fusion)
    c.write(c.PUBLIC/'SOURCE_CONTEXT_SUPPORT.json',dict(source_context_appearances=contexts,unique_provided_ids=len(unique_ids),
        repeated_source_contexts_not_independent=True,new_teacher_fits=0,new_EM_iterations=0,new_neural_forwards=0,
        likelihood='marginal_at_u;does_not_condition_on_other_future_observations',
        heldout_mask='exact_previous_pilot_hash_hidden20',CAP_coordinate_scores_descriptive_not_information_absence=True))
    return dict(table_sha256=c.sha(c.PUBLIC/'SOURCE_EVIDENCE_AND_FUSION_DIAGNOSTICS.csv'),table_rows=len(rows)+len(fusion),
        context_support_sha256=c.sha(c.PUBLIC/'SOURCE_CONTEXT_SUPPORT.json'),source_contexts=contexts,distinct_provided_ids=len(unique_ids))

def verify_seal():
    v=c.read(c.PUBLIC/'SOURCE_EVIDENCE_DIAGNOSTICS_SEALED.json')
    expected={u['name'] for u in c.units() if u['action']=='new_train'}
    assert set(v['receipts'])==expected and v['status']=='ALL_8_SOURCE_EVIDENCE_DIAGNOSTICS_SEALED'
    for name,h in v['receipts'].items():assert c.sha(c.PUBLIC/'evidence_usage'/(name+'.json'))==h
    if (c.PUBLIC/'SOURCE_EVIDENCE_AND_FUSION_DIAGNOSTICS.csv').exists():
        assert c.sha(c.PUBLIC/'SOURCE_EVIDENCE_AND_FUSION_DIAGNOSTICS.csv')==v['source_code_analysis']['table_sha256']
    return v
def seal():
    path=c.PUBLIC/'SOURCE_EVIDENCE_DIAGNOSTICS_SEALED.json'
    if path.exists():return verify_seal()
    assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
    receipts={}
    for u in c.units():
        if u['action']!='new_train':continue
        p=c.PUBLIC/'evidence_usage'/(u['name']+'.json');v=c.read(p)
        assert v['status']=='COMPLETE' and v['optimizer_updates']==v['target_arrays_read']==0
        receipts[u['name']]=c.sha(p)
    analysis=analyse_codes()
    c.write(path,dict(status='ALL_8_SOURCE_EVIDENCE_DIAGNOSTICS_SEALED',receipts=receipts,source_code_analysis=analysis,
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),new_neural_calls_for_cached_code_analysis=0,target_results_used=False))
    return verify_seal()
def unavailable(unit,reason):raise RuntimeError('MISSING_NEW_SELECTED_FOR_EVIDENCE_DIAGNOSTIC_'+reason)
