"""One source-validation traversal per fixed Flow checkpoint, without optimization."""
import hashlib
import numpy as np
import torch
from . import common as c
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics


WINDOWS={'full':(101,5000),'near':(101,200),'mid':(201,500),'far':(501,1000),'tail':(1001,5000)}
QUANTILES=(0.,.05,.25,.5,.75,.95,1.)


def distribution(values):
    values=np.asarray(values,dtype=np.float64).reshape(-1)
    assert np.isfinite(values).all()
    if not len(values):return dict(count=0,mean=None,mean_absolute=None,**{f'p{int(q*100):02d}':None for q in QUANTILES})
    return dict(count=len(values),mean=float(values.mean()),mean_absolute=float(np.abs(values).mean()),**{f'p{int(q*100):02d}':float(np.quantile(values,q)) for q in QUANTILES})


def local_sensitivities(state,rate,mean,tau,decoder_gradient):
    decay=torch.exp(-rate[:,None]*tau[None,:,None])
    displacement=(state-mean)[:,None]
    partial=-tau[None,:,None]*decay*displacement*decoder_gradient
    slope=-(rate[:,None]*decay*displacement*decoder_gradient).sum(-1)/1000.
    return decay,partial,.2*slope


def summarize(arrays,pack):
    rate=arrays['rate'];legal=arrays['legal_query'];query=c.QUERY
    qnative=(np.float32(.8)+np.float32(.2)*arrays['queries'].astype(np.float32)).astype(np.float64)
    truth=(np.float32(.8)+np.float32(.2)*pack['target_encoded'].astype(np.float32)).astype(np.float64)
    dense=(np.float32(.8)+np.float32(.2)*arrays['prediction'].astype(np.float32)).astype(np.float64)
    score=pack['score_mask']&(truth>.01)
    score[:,:100]=False
    answer=dict(lambda_distribution=distribution(rate),characteristic_record_scale_1000_over_lambda=distribution(1000./rate),windows={})
    for window,(left,right) in WINDOWS.items():
        valid=legal&(query[None]>=left)&(query[None]<=right)
        count=int(valid.sum());cellcount=int(valid.any(1).sum())
        latent=np.broadcast_to(valid[...,None],arrays['decay'].shape)
        actual_truth=truth[:,query-1]
        error=(qnative-actual_truth)[valid]
        mapevalid=valid&(actual_truth>.01)
        decay=arrays['decay'][latent]
        densevalid=score[:,left-1:right]
        pairs=score[:,:-1]&score[:,1:]
        right_record=np.arange(2,5001)
        pairs &= (right_record[None]>left)&(right_record[None]<=right)
        error_dense=(dense[:,left-1:right]-truth[:,left-1:right])[densevalid]
        dtruth=truth[:,left-1:right][densevalid]
        answer['windows'][window]=dict(query_cells=cellcount,query_points=count,latent_query_coordinates=int(latent.sum()),
            decay_distribution=distribution(decay),decay_fraction_below_001=float((decay<.01).mean()) if len(decay) else None,
            partial_lambda_sensitivity_encoded=distribution(arrays['partial_encoded'][latent]),
            partial_lambda_sensitivity_native=distribution(.2*arrays['partial_encoded'][latent]),
            native_analytic_query_derivative_per_record=distribution(arrays['native_slope'][valid]),
            query_MAE=float(np.abs(error).mean()) if count else None,query_RMSE=float(np.sqrt(np.mean(error**2))) if count else None,
            query_MAPE=float(100*np.mean(np.abs((qnative-actual_truth)[mapevalid])/actual_truth[mapevalid])) if mapevalid.any() else None,
            query_MAPE_points=int(mapevalid.sum()),
            dense_cells=int(densevalid.any(1).sum()),dense_points=int(densevalid.sum()),dense_adjacent_valid_pairs=int(pairs.sum()),
            native_dense_interpolant_change_per_record=distribution(np.diff(dense,axis=1)[pairs]),
            dense_MAE=float(np.abs(error_dense).mean()) if len(error_dense) else None,
            dense_RMSE=float(np.sqrt(np.mean(error_dense**2))) if len(error_dense) else None,
            dense_point_MAPE=float(100*np.mean(np.abs(error_dense)/dtruth)) if len(error_dense) else None)
    return answer


def predict_flow(network,pack,unit):
    assert unit['arm'] in ('PM16','PA16')
    directory=c.PRIVATE/'source_flow_diagnostics'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
    receipt_path=c.PUBLIC/'source_flow_timescales'/(unit['name']+'.json')
    assert not receipt_path.exists(),'SOURCE_FLOW_DIAGNOSTIC_CANNOT_ADD_ANOTHER_TRAVERSAL'
    columns={key:[] for key in ('queries','learned_anchor','rate','mean','state','decay','partial_encoded','native_slope','future','decoder_gradient')}
    network.eval();calls=0
    for start in range(0,len(pack['raw']),8):
        with torch.no_grad(),fair._autocast(network,'cuda'):
            output=network(**fair.inputs(pack,slice(start,start+8),'cuda'),cutoff=100,return_context=True)
        context=output['context'];state=context['state'];rate,mean=context['theta_f'];future=context['future']
        with torch.enable_grad():
            independent=future.detach().requires_grad_(True)
            decoded=network.decoder(independent).squeeze(-1)
            derivative=torch.autograd.grad(decoded.sum(),independent,create_graph=False)[0]
        tau=(network.query_records.to(state.dtype)-100)/1000.
        with torch.no_grad():decay,partial,slope=local_sensitivities(state,rate,mean,tau,derivative)
        values=dict(queries=output['queries'],learned_anchor=output['anchor'],rate=rate,mean=mean,state=state,decay=decay,partial_encoded=partial,native_slope=slope,future=future,decoder_gradient=derivative)
        for key,value in values.items():columns[key].append(value.detach().float().cpu().numpy().astype(np.float64))
        assert all(p.grad is None for p in network.parameters())
        calls+=1
    arrays={k:np.concatenate(v) for k,v in columns.items()}
    arrays['prediction']=metrics.dense_from_queries(arrays['queries'])
    arrays['legal_query']=pack['loss_mask'][:,c.QUERY-1].copy()
    assert np.isfinite(pack['target_encoded'][:,c.QUERY-1][arrays['legal_query']]).all()
    private=directory/'source_flow_diagnostic.npz'
    c.save_npz(private,**arrays,ids=pack['ids'],domains=pack['domains'],query_records=c.QUERY)
    result=dict(status='COMPLETE',unit=unit,split='source-validation',cutoff=100,forward_calls=calls,
        source_cells=len(pack['raw']),private_archive_sha256=c.sha(private),query_support='original_loss_mask_at_fixed128_queries',
        scored_query_support_difference_count=int(np.count_nonzero(arrays['legal_query']!=pack['score_mask'][:,c.QUERY-1])),
        lambda_units='inverse_tau; tau=(provided_record-100)/1000',record_scale_units='provided_records',
        partial_definition='decoder local input derivative with state,mu,anchor fixed; native sensitivity=0.2*encoded sensitivity',
        derivative_per_record_units='native_SOH_per_provided_record',
        no_parameter_total_gradient_or_physical_identification=True,optimizer_updates=0,target_arrays_read=0,
        distribution_weighting='lambda:source_cell_by_coordinate; decay_and_sensitivity:legal_query_by_coordinate; changes:valid_adjacent_score_pairs',
        aggregates=summarize(arrays,pack))
    c.write(receipt_path,result)
    return {k:arrays[k] for k in ('queries','learned_anchor','prediction')},calls


def unavailable(unit,reason):
    (c.PRIVATE/'source_flow_diagnostics'/unit['name']).mkdir(parents=True,exist_ok=True)
    c.write(c.PUBLIC/'source_flow_timescales'/(unit['name']+'.json'),dict(status='NA',unit=unit,reason=reason,aggregates=None,optimizer_updates=0,target_arrays_read=0))


def seal():
    expected={u['name'] for u in c.units() if u['arm'] in ('PM16','PA16')}
    assert len(expected)==16
    rows={name:c.read(c.PUBLIC/'source_flow_timescales'/(name+'.json')) for name in expected}
    assert all(r['status'] in ('COMPLETE','NA') and r['optimizer_updates']==r['target_arrays_read']==0 for r in rows.values())
    for name,row in rows.items():
        if row['status']=='COMPLETE':assert c.sha(c.PRIVATE/'source_flow_diagnostics'/name/'source_flow_diagnostic.npz')==row['private_archive_sha256']
    value=dict(status='ALL_16_SOURCE_FLOW_DIAGNOSTICS_SEALED',diagnostic_receipt_sha256={name:c.sha(c.PUBLIC/'source_flow_timescales'/(name+'.json')) for name in sorted(expected)},completed=sum(r['status']=='COMPLETE' for r in rows.values()),unavailable=sum(r['status']=='NA' for r in rows.values()),optimizer_updates=0,target_arrays_read=0,source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'))
    path=c.PUBLIC/'SOURCE_FLOW_DIAGNOSTICS_SEALED.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    return value


def verify_seal():
    path=c.PUBLIC/'SOURCE_FLOW_DIAGNOSTICS_SEALED.json'
    assert path.exists(),'SOURCE_FLOW_DIAGNOSTICS_NOT_SEALED'
    value=c.read(path);assert value==seal()
    return value
