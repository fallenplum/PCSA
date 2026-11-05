"""One source encoder traversal per new selected; readout interventions are frozen."""
import math
import numpy as np
import torch
from . import common as c
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics
from scripts.state_dynamics_shared_flow.model import flow

MODES=('PG-RAW','PG-ISO','PG-GEOM','BASE0')
QUANTILES=(0.,.05,.25,.5,.75,.95,1.)


def distribution(values):
    values=np.asarray(values,dtype=np.float64).reshape(-1)
    assert np.isfinite(values).all()
    return dict(count=len(values),mean=float(values.mean()) if len(values) else None,
        mean_absolute=float(np.abs(values).mean()) if len(values) else None,
        **{f'p{round(q*100):02}':float(np.quantile(values,q)) if len(values) else None for q in QUANTILES})


def readout(network,info,delta,anchor,queries):
    ds,dm,dl=delta.split(16,-1)
    state=torch.tanh(info['raw_state']+ds)
    mean=torch.tanh(info['raw_mean']+dm)
    rate=info['base_rate']*torch.exp(dl)
    tau=(queries.to(state.dtype)-100)/1000.
    future=flow(state[:,None],tau[None,:,None],(rate[:,None],mean[:,None]))
    return anchor[:,None]+(network.decoder(future).squeeze(-1)-network.decoder(state).squeeze(-1)[:,None])


def finite_checks(jacobian,proposed,actual,base_probe,changed_probe):
    """All sixteen probes, with no observed-future support used in this calculation."""
    linear=(jacobian@actual[...,None]).squeeze(-1)
    proposed_linear=(jacobian@proposed[...,None]).squeeze(-1)
    finite=(.2/math.sqrt(16))*(changed_probe-base_probe)
    norm=np.linalg.norm
    denominator=norm(proposed_linear,axis=-1)
    valid=denominator>1e-12
    ratio=np.divide(norm(linear,axis=-1),denominator,out=np.zeros_like(denominator),where=valid)
    return dict(linear=linear,finite=finite,remainder=finite-linear,
        linear_norm=norm(linear,axis=-1),finite_norm=norm(finite,axis=-1),
        remainder_norm=norm(finite-linear,axis=-1),ratio=ratio,ratio_valid=valid)


def predict_geometry(network,pack,unit):
    assert unit['action']=='new_train'
    directory=c.PRIVATE/'source_geometry_diagnostics'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
    receipt_path=c.PUBLIC/'geometry_usage'/(unit['name']+'.json')
    assert not receipt_path.exists(),'SECOND_SELECTED_SOURCE_DIAGNOSTIC_TRAVERSAL_FORBIDDEN'
    from .evaluate import archive_prediction,score_archive,load_archive,Checks
    columns={key:[] for key in ('queries','learned_anchor','proposed','geometric','isotropic','delta','rho',
        'raw_state','raw_mean','base_rate','jacobian','normalized_jacobian','singular_values')}
    variants={mode:[] for mode in MODES}
    metric_ms=[];solve_ms=[];calls=0;stored_metric_bytes=0
    network.eval()
    for start in range(0,len(pack['raw']),8):
        with torch.no_grad(),fair._autocast(network,'cuda'):
            output=network(**fair.inputs(pack,slice(start,start+8),'cuda'),cutoff=100,return_context=True)
            info=output['context']['refinement']
            choices={'PG-RAW':info['proposed'],'PG-ISO':info['isotropic'],'PG-GEOM':info['geometric'],'BASE0':torch.zeros_like(info['delta'])}
            values={mode:output['queries'] if mode==unit['arm'] else readout(network,info,delta,output['anchor'],network.query_records)
                for mode,delta in choices.items()}
            singular=torch.linalg.svdvals(info['normalized_jacobian'])
        torch.cuda.synchronize()
        timing=info['component_timing_events']
        metric_ms.append(timing[0].elapsed_time(timing[1]));solve_ms.append(timing[1].elapsed_time(timing[2]))
        stored_metric_bytes=max(stored_metric_bytes,sum(info[k].numel()*info[k].element_size() for k in ('jacobian','normalized_jacobian','metric_factor')))
        for mode,value in values.items():variants[mode].append(value.detach().cpu().numpy().astype(np.float64))
        tensors=dict(queries=output['queries'],learned_anchor=output['anchor'],singular_values=singular,
            **{key:info[key] for key in columns if key not in ('queries','learned_anchor','singular_values')})
        for key,value in tensors.items():columns[key].append(value.detach().cpu().numpy().astype(np.float64))
        assert all(p.grad is None for p in network.parameters())
        calls+=1
    arrays={key:np.concatenate(value) for key,value in columns.items()}
    arrays['prediction']=metrics.dense_from_queries(arrays['queries'])
    checks=Checks();counterfactuals={};finite={}
    probe=np.asarray(c.read(c.SPEC)['model']['probe_indices'])
    for mode,chunks in variants.items():
        value=np.concatenate(chunks);arrays['queries_'+mode.replace('-','_')]=value
        archive=directory/(mode.replace('-','_')+'.npz')
        archive_prediction(archive,dict(queries=value,learned_anchor=arrays['learned_anchor'],prediction=metrics.dense_from_queries(value)),pack)
        scores,_=score_archive(load_archive(archive),checks,unit['name']+'/'+mode)
        counterfactuals[mode]=dict(scoring=scores,archive_sha256=c.sha(archive),frozen_weight_intervention=True,
            independently_retrained=False,parameters_from_selected_arm=unit['arm'])
    base=arrays['queries_BASE0'][:,probe]
    for mode,key in (('PG-RAW','proposed'),('PG-ISO','isotropic'),('PG-GEOM','geometric')):
        result=finite_checks(arrays['jacobian'],arrays['proposed'],arrays[key],base,
            arrays['queries_'+mode.replace('-','_')][:,probe])
        for name,value in result.items():arrays[mode.replace('-','_')+'_'+name]=value
        finite[mode]=dict(linear_native_probe_RMS=distribution(result['linear_norm']),
            finite_native_probe_RMS=distribution(result['finite_norm']),Taylor_native_probe_RMS=distribution(result['remainder_norm']),
            linearized_change_ratio=distribution(result['ratio'][result['ratio_valid']]),
            undefined_ratio_cells=int((~result['ratio_valid']).sum()),normalization='native_difference_div_sqrt16_then_l2',
            future_support_or_labels_used_for_probe_changes=False)
    norms={key:np.linalg.norm(arrays[key],axis=-1) for key in ('proposed','geometric','isotropic','delta')}
    assert np.all(norms['delta']<=.250001)
    assert np.allclose(norms['geometric'],norms['isotropic'],rtol=2e-5,atol=1e-7)
    assert np.all(norms['geometric']<=norms['proposed']+1e-6)
    arrays.update(ids=pack['ids'],domains=pack['domains'],query_records=c.QUERY,probe_indices=probe)
    archive=directory/'geometry_diagnostic.npz';c.save_npz(archive,**arrays)
    usage=dict(proposal_norm=distribution(norms['proposed']),actual_correction_norm=distribution(norms['delta']),
        candidate_geometry_norm=distribution(norms['geometric']),candidate_iso_norm=distribution(norms['isotropic']),
        rho=distribution(arrays['rho']),normalized_J_spectrum=distribution(arrays['singular_values']),
        proposal_near_zero_cells=int((norms['proposed']<=1e-12).sum()),
        actual_near_zero_cells=int((norms['delta']<=1e-12).sum()),
        actual_coordinate_mean_absolute_by_block={name:distribution(np.abs(arrays['delta'][:,16*k:16*(k+1)])) for k,name in enumerate(('pre_tanh_state','pre_tanh_mean','log_rate'))})
    receipt=dict(status='COMPLETE',unit=unit,split='source-validation',cutoff=100,source_cells=len(pack['raw']),
        forward_calls=calls,full_encoder_traversals=1,optimizer_updates=0,target_arrays_read=0,
        private_archive_sha256=c.sha(archive),usage=usage,finite_change=finite,counterfactual_source_risks=counterfactuals,
        independent_scoring_checks=checks.count,maximum_scoring_difference=checks.maximum_absolute_difference,
        component_cost=dict(metric_cuda_event_ms=sum(metric_ms),factor_and_apply_cuda_event_ms=sum(solve_ms),
            microbatches=calls,scope='selected_source_forward_only; shared_GPU_stream_elapsed; no_backward',
            largest_batch_J_Jbar_factor_storage_bytes=stored_metric_bytes,
            whole_source_pass_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            whole_source_pass_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            not_exclusive_SM_time=True),probe_scope='all16_fixed_probes_no_future_support_mask',
        ratios_undefined_when_native_linear_proposal_norm_at_most=1e-12,
        same_norm_claim_only_within_instance_same_q_J_v=True,whole_model_robustness_or_physical_identification_claim=False)
    c.write(receipt_path,receipt)
    return {k:arrays[k] for k in ('queries','learned_anchor','prediction')},calls


def unavailable(unit,reason):
    raise RuntimeError('NEW_SELECTED_REQUIRED_FOR_REGISTERED_GEOMETRY_DIAGNOSTIC/'+reason)


def seal():
    expected={u['name'] for u in c.units() if u['action']=='new_train'}
    assert len(expected)==24
    rows={name:c.read(c.PUBLIC/'geometry_usage'/(name+'.json')) for name in expected}
    for name,row in rows.items():
        assert row['status']=='COMPLETE' and row['optimizer_updates']==row['target_arrays_read']==0
        assert row['full_encoder_traversals']==1
        assert c.sha(c.PRIVATE/'source_geometry_diagnostics'/name/'geometry_diagnostic.npz')==row['private_archive_sha256']
    result=dict(status='ALL_24_SOURCE_GEOMETRY_DIAGNOSTICS_SEALED',
        diagnostic_receipt_sha256={name:c.sha(c.PUBLIC/'geometry_usage'/(name+'.json')) for name in sorted(rows)},
        completed=24,unavailable=0,optimizer_updates=0,target_arrays_read=0,
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'))
    path=c.PUBLIC/'SOURCE_GEOMETRY_DIAGNOSTICS_SEALED.json'
    if path.exists():assert c.read(path)==result
    else:c.write(path,result)
    return result


def verify_seal():
    path=c.PUBLIC/'SOURCE_GEOMETRY_DIAGNOSTICS_SEALED.json'
    assert path.exists(),'SOURCE_GEOMETRY_DIAGNOSTICS_NOT_SEALED'
    value=c.read(path);assert value==seal()
    return value
