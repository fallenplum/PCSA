"""Finite selected-model error coordinates; no updates or gradient surgery."""
from pathlib import Path
import gc,json,sys,time
import numpy as np
import torch
from . import common as c
from .losses import anchor_change_auxiliary
from scripts.multiprefix_signal_confirmation.model import build
from scripts.mamba_flow_fair_confirmation import train as fair

CUTOFFS=(40,60,80,100)


def decompose(queries,anchors,truth,anchor_truth,future_mask,anchor_mask):
    """FP64 diagnostic coordinates, retaining the original future denominator."""
    p=np.asarray(queries,dtype=np.float64);a=np.asarray(anchors,dtype=np.float64)
    y=np.asarray(truth,dtype=np.float64);ak=np.asarray(anchor_truth,dtype=np.float64)
    m=np.asarray(future_mask,dtype=bool);am=np.asarray(anchor_mask,dtype=bool)
    assert p.shape==y.shape==m.shape and a.shape==ak.shape==am.shape==p.shape[:1]
    for value,support in ((p,m),(y,m),(a,am),(ak,am)):
        assert np.isfinite(value[support]).all(), 'NONFINITE_LEGAL_DIAGNOSTIC_VALUE'
    pair=m & am[:,None];unpaired=m & ~am[:,None]
    ea=np.where(am,a,0.)-np.where(am,ak,0.)
    eap=np.where(pair,ea[:,None],0.)
    ed=(np.where(pair,p,0.)-np.where(pair,a[:,None],0.))-(np.where(pair,y,0.)-np.where(pair,ak[:,None],0.))
    ef=np.where(m,p,0.)-np.where(m,y,0.)
    fallback=np.where(unpaired,ef,0.)
    qn=m.sum(1);an=am.astype(np.int64);pn=pair.sum(1)
    sums=dict(future=(ef*ef).sum(1),residual=(ed*ed).sum(1),
        point_anchor=(eap*eap).sum(1),fallback=(fallback*fallback).sum(1),
        anchor=ea*ea,cross=2*(eap*ed).sum(1),paired_future=np.where(pair,ef*ef,0.).sum(1))
    rows=[]
    for level in ('query_weighted','cell_macro'):
        def mean(name):
            den=an if name=='anchor' else qn
            if level=='query_weighted':return float(sums[name].sum()/max(int(den.sum()),1))
            eligible=den>0
            return float(np.mean(sums[name][eligible]/den[eligible])) if eligible.any() else 0.
        anchor=mean('anchor');future=mean('future')
        coord=mean('residual')+mean('point_anchor')+mean('fallback')+anchor
        legacy=future+anchor;cross=mean('cross')
        error=abs((legacy-coord)-cross)
        assert error<=1e-9*max(1.,abs(legacy),abs(coord))
        rows.append(dict(level=level,anchor_MSE=anchor,residual_MSE=mean('residual'),
            point_anchor_MSE=mean('point_anchor'),fallback_future_MSE=mean('fallback'),
            paired_future_MSE=mean('paired_future'),cross_term=cross,future_MSE=future,
            legacy_auxiliary_MSE=legacy,coordinate_auxiliary_MSE=coord,identity_abs_error=error,
            full_query_points=int(qn.sum()),paired_query_points=int(pn.sum()),
            unpaired_future_points=int(unpaired.sum()),anchor_cells=int(am.sum()),
            future_supported_cells=int((qn>0).sum()),cells=len(a),
            residual_and_point_anchor_denominator='original_all_future_query_support',
            no_support_loss_contribution_zero_not_observed_error=bool(not qn.any() or not am.any())))
    return rows


def selected_identity(unit,role):
    if unit['action']=='reuse':
        binding=c.read(c.PRIVATE/'REUSE_BINDINGS.json')[unit['name']]
        auth=c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')[unit['name']]
        path=Path(binding['selected_path']) if binding.get('selected_path') else None
        return path,auth['selected_checkpoint_sha256'],Path(binding[role+'_archive'])
    root=c.PRIVATE/'fits'/unit['name']
    receipt=c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
    reference=root/'source_validation.npz' if role=='source' else c.PRIVATE/'evaluations'/unit['name']/'target.npz'
    return root/'selected.pt',receipt['selected_checkpoint_sha256'],reference


def diagnose(unit,role):
    assert role in ('source','heldout')
    c.verify_lock()
    if role=='heldout':c.verify_source_seal()
    name=unit['name']+'_'+role
    destination=c.PUBLIC/'diagnostic_receipts'/(name+'.json')
    if destination.exists():
        prior=c.read(destination)
        assert prior['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        if prior.get('archive_sha256'):
            assert c.sha(c.PRIVATE/'diagnostics'/(name+'.npz'))==prior['archive_sha256']
        return prior
    binding_role='source' if role=='source' else 'target'
    path,expected,reference=selected_identity(unit,binding_role)
    identity=dict(unit=unit,role=role,architecture=unit['arm'][0],
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),selected_checkpoint_sha256=expected,
        new_optimizer_updates=0,gradient_backward_calls=0)
    if path is None or not path.is_file():
        assert unit['action']=='reuse'
        result=dict(identity,status='NA_CHECKPOINT_UNAVAILABLE',rows=[],forward_microbatches=0)
        c.write(destination,result);return result
    assert c.sha(path)==expected
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.perf_counter()
    pack=c.load_data(unit['fold'],'val' if role=='source' else 'test',include_aux_anchors=True)
    states=pack['capacity_state'];assert states.shape[0]==len(pack['ids']) and states.shape[1]>=100
    np.testing.assert_array_equal(states[:,99],pack['anchor_capacity_state'])
    network,_=build(c.builder_arm(unit),unit['seed'])
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    network.load_state_dict(checkpoint['model'],strict=True);network=network.cuda().eval()
    del checkpoint
    target=pack['target_encoded'][:,c.QUERY-1]
    valid=pack['loss_mask'][:,c.QUERY-1].astype(bool)
    predictions=[];anchors=[];truths=[];amasks=[];rows=[];calls=0;batch_checks=0;max_batch_error=0.
    for cutoff in CUTOFFS:
        chunks=[];a_chunks=[]
        for start in range(0,len(pack['ids']),8):
            ix=slice(start,start+8)
            with torch.no_grad(),fair._autocast(network,'cuda'):
                output=network(**fair.inputs(pack,ix,'cuda'),cutoff=cutoff)
            p=output['queries'].float().cpu().numpy();a=output['anchor'].float().cpu().numpy()
            chunks.append(p);a_chunks.append(a);calls+=1
            ak=pack['target_encoded'][ix,cutoff-1];am=states[ix,cutoff-1]==1
            measures=decompose(p,a,target[ix],ak,valid[ix],am)
            # Exercise the exact candidate function on observed predictions,
            # in diagnostic FP64; it does not alter FP32 training arithmetic.
            value,_=anchor_change_auxiliary(torch.as_tensor(p,dtype=torch.float64),
                torch.as_tensor(a,dtype=torch.float64),torch.as_tensor(target[ix],dtype=torch.float64),
                torch.as_tensor(ak,dtype=torch.float64),torch.as_tensor(valid[ix]),torch.as_tensor(am),
                int(valid[ix].sum()),int(am.sum()))
            assert abs(float(value)-measures[0]['coordinate_auxiliary_MSE'])<=1e-9*max(1.,abs(float(value)))
            max_batch_error=max(max_batch_error,measures[0]['identity_abs_error']);batch_checks+=1
        p=np.concatenate(chunks);a=np.concatenate(a_chunks)
        ak=pack['target_encoded'][:,cutoff-1];am=states[:,cutoff-1]==1
        for row in decompose(p,a,target,ak,valid,am):
            row.update(unit=unit['name'],architecture=unit['arm'][0],arm=unit['arm'],seed=unit['seed'],
                       fold=unit['fold'],role=role,cutoff=cutoff,status='COMPLETE')
            rows.append(row)
        predictions.append(p);anchors.append(a);truths.append(ak);amasks.append(am)
    reference_difference=None
    if reference.is_file():
        with np.load(reference,allow_pickle=False) as old:
            np.testing.assert_array_equal(old['ids'],pack['ids'])
            reference_difference=float(np.max(np.abs(predictions[-1].astype(np.float64)-old['queries'])))
        assert reference_difference<=1e-6, 'K100_SELECTED_DIAGNOSTIC_RESTORE_MISMATCH'
    archive=c.PRIVATE/'diagnostics'/(name+'.npz')
    c.save_npz(archive,queries=np.stack(predictions),learned_anchor=np.stack(anchors),
        target_queries=target,future_mask=valid,anchor_truth=np.stack(truths),
        anchor_support=np.stack(amasks),cutoffs=np.asarray(CUTOFFS),
        ids=pack['ids'],domains=pack['domains'],scaler_sha256=pack['scaler_sha256'],query_records=c.QUERY)
    result=dict(identity,status='COMPLETE',rows=rows,archive_sha256=c.sha(archive),
        forward_microbatches=calls,real_data_batch_identity_checks=batch_checks,
        maximum_batch_identity_abs_error=max_batch_error,
        K100_reference_max_encoded_difference=reference_difference,seconds=time.perf_counter()-started,
        optional_gradient_measurement_performed=False)
    c.write(destination,result)
    print('COORDINATE_DIAGNOSTIC_COMPLETE',name,calls,flush=True)
    del network,pack;gc.collect();torch.cuda.empty_cache()
    return result


def consolidate():
    c.verify_source_seal();results=[]
    for unit in c.units():
        for role in ('source','heldout'):
            receipt=c.read(c.PUBLIC/'diagnostic_receipts'/(unit['name']+'_'+role+'.json'))
            assert receipt['unit']==unit and receipt['role']==role
            assert receipt['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
            results.append(receipt)
    na=[dict(unit=row['unit']['name'],role=row['role'],status=row['status']) for row in results if row['status']!='COMPLETE']
    result=dict(status='COMPLETE_WITH_EXPLICIT_NA' if na else 'COMPLETE',
        rows=[row for receipt in results for row in receipt['rows']],unavailable=na,
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        diagnostic_costs=dict(forward_microbatches=sum(row['forward_microbatches'] for row in results),
            real_data_batch_identity_checks=sum(row.get('real_data_batch_identity_checks',0) for row in results),
            optimizer_updates=0,gradient_backward_calls=0,selected_checkpoint_restore_checks=sum(
                row.get('K100_reference_max_encoded_difference') is not None for row in results)),
        gradient_summaries_registered_optional_not_run=True,
        error_scale='encoded;not_dense_native_MAE',
        output_coordinate_cross_term_not_parameter_gradient_cosine=True,
        original_Nq_denominator_including_unknown_anchor_future_fallback=True,
        cell_macro_anchor_support_averaged_separately_from_future_supported_cells=True)
    c.write(c.PUBLIC/'COORDINATE_DIAGNOSTICS.json',result)
    return result


if __name__=='__main__':
    if sys.argv[1:]==['--consolidate']:consolidate()
    else:
        argument=json.loads(sys.argv[1]);diagnose(argument['unit'],argument['role'])
