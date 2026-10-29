"""Registered CPU selected-weight engineering audit, with no label/fit path."""
from __future__ import annotations
import copy
import traceback
import numpy as np
import torch
from . import common as c,data,train
from src.models.mamba_query_observability import model as qsr
from src.models.causal_delta_bridge.model import state_hash


def _compare(a,b,atol,rtol):
    a=a.detach().cpu();b=b.detach().cpu();finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:return {'pass':False,'finite':False,'atol':atol,'rtol':rtol,'max_abs_error':None,'max_normalized_tolerance_error':None}
    diff=(a-b).abs();normalized=diff/(atol+rtol*b.abs());result={'pass':bool(torch.allclose(a,b,atol=atol,rtol=rtol)),
        'finite':True,'atol':atol,'rtol':rtol,'max_abs_error':float(diff.max()),'max_normalized_tolerance_error':float(normalized.max())}
    if not result['pass']:
        index=np.unravel_index(int(normalized.argmax()),tuple(normalized.shape))
        result['_private_worst_case']={'index':list(map(int,index)),'candidate':float(a[index]),'reference':float(b[index]),
            'difference':float(diff[index]),'allowed_error':float((atol+rtol*b.abs())[index])}
    return result


def _serial_observed(ctx,D):
    x=ctx['x'].detach().float();dt=ctx['delta'].detach().float();A=ctx['A'].detach().float()
    B=ctx['B'].detach().float();C=ctx['C'].detach().float()
    state=x.new_zeros(x.shape[0],x.shape[2],x.shape[3],B.shape[-1]);observed=[]
    for k in range(x.shape[1]):
        state=torch.exp(dt[:,k]*A)[...,None,None]*state+dt[:,k,:,None,None]*x[:,k,:,:,None]*B[:,k,None,None,:]
        observed.append((state*C[:,k,None,None,:]).sum(-1)+D.detach().float()[None,:,None]*x[:,k])
    return state,torch.stack(observed,1)


def _gradient(value):
    grad=value.grad
    if grad is None:return {'present':False,'finite':None,'nonzero':None,'norm':None}
    finite=bool(torch.isfinite(grad).all())
    return {'present':True,'finite':finite,'nonzero':bool(grad.abs().sum()>0),'norm':float(grad.double().norm()) if finite else None}


def _FP64_math_context(ctx,mode):
    """Recompute geometry in FP64 from the same learned prefix/context values.

    This is a mathematical future-operator check, not an FP64 observed encoder
    forward or a claim that casting FP32 U/parallel-state removes roundoff.
    """
    out={k:ctx[k].detach().double() for k in ['z100','P','Sinf','Lambda','actual_state100','C100','U_raw']}
    out['U_perp'],out['C_norm']=qsr.orthogonal_query_directions(out['U_raw'],out['C100'])
    C=out['C100'][:,None].expand(-1,8,-1)
    basis=torch.stack((C,out['U_perp'][:,0],out['U_perp'][:,1]),1)
    out['P_basis']=torch.einsum('bhpn,bkhn->bkhp',out['P'],basis)
    out['Sinf_basis']=torch.einsum('bhpn,bkhn->bkhp',out['Sinf'],basis)
    actual=torch.einsum('bhpn,bkhn->bkhp',out['actual_state100'],basis)
    if mode=='FULL':memory=out['actual_state100'];out['memory_basis']=actual
    elif mode=='PROJECTED':
        memory=qsr.parallel_state(out['actual_state100'],out['C100'])
        out['memory_basis']=torch.cat((actual[:,:1],torch.zeros_like(actual[:,1:])),1)
    else:memory=torch.zeros_like(out['actual_state100']);out['memory_basis']=torch.zeros_like(actual)
    out['S_init']=out['P']+memory
    return out


def _CFIX_pair(net,inputs):
    clones=[];values=[]
    for mode in ('FULL','PROJECTED'):
        clone=copy.deepcopy(net);clone.mode=mode;clone.carry=True;clone.eval();clone.zero_grad(set_to_none=True)
        out=clone(*inputs,fixed_C=True);out.mean().backward();clones.append(clone);values.append(out.detach())
    output_equal=bool(torch.equal(values[0],values[1]));differences=[]
    left=dict(clones[0].named_parameters());right=dict(clones[1].named_parameters())
    for name,a in left.items():
        b=right[name]
        if (a.grad is None)!=(b.grad is None):differences.append({'parameter':name,'presence_mismatch':True})
        elif a.grad is not None and not torch.equal(a.grad,b.grad):
            finite=bool(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
            differences.append({'parameter':name,'presence_mismatch':False,'finite':finite,
                'max_abs_error':float((a.grad-b.grad).abs().max()) if finite else None})
    result={'pass':output_equal and not differences,'bitwise_output_equal':output_equal,
        'bitwise_all_parameter_gradients_equal':not differences,'gradient_mismatches':differences,
        'U_inactive_gradient_zero_or_None_not_matched_effective_capacity_claim':True,'backward_calls':2}
    if not output_equal:
        finite=all(bool(torch.isfinite(x).all()) for x in values)
        result['output_finite']=finite
        result['output_max_abs_error']=float((values[0]-values[1]).abs().max()) if finite else None
        if finite:result['_private_CFIX_outputs']=[x.tolist() for x in values]
        else:result['_private_CFIX_nonfinite_masks']=[torch.isfinite(x).tolist() for x in values]
    del clones
    return result


def _Cnorm_population(net,split,role):
    pack=data.load_prefix(split,role);values=[]
    c.require(not {'target_encoded','target_mask'}.intersection(pack),'NO_TARGET_FIELDS_FOR_ENGINEERING')
    with torch.no_grad():
        for start in range(0,len(pack['ids']),32):
            features=train.to_device(pack,slice(start,start+32),'cpu',net.arm)
            _,_,_,ssm=net.encode_prefix_state(*features[:-1])
            _,norm=qsr.C_geometry(ssm['C100'])
            values.append(norm.detach().cpu().numpy().reshape(-1))
    values=np.concatenate(values).astype(np.float64);finite=np.isfinite(values);sample=values[finite]
    return {'role':'source-train' if role=='train' else 'source-validation','cells':len(values),
        'finite':int(finite.sum()),'nonfinite':int((~finite).sum()),'zero':int((sample==0).sum()),
        'positive_le_1e_6':int(((sample>0)&(sample<=1e-6)).sum()),'greater_1e_6':int((sample>1e-6).sum()),
        'quantile_probabilities':[0.,.05,.5,.95,1.],
        'quantile_values':list(map(float,np.quantile(sample,[0.,.05,.5,.95,1.]))) if len(sample) else None,
        'threshold_diagnostic_only':True,'C_projection_branch_exact_zero_only':True,'labels_loaded':False,'batch_size':32}


def _public(value):
    if isinstance(value,dict):return {k:_public(v) for k,v in value.items() if not k.startswith('_private')}
    if isinstance(value,list):return [_public(x) for x in value]
    return value


def run_selected_audit(lock,units,receipts,phase):
    """Execute once after an approved phase's complete source selection seal.

    Returns a result dict including critical_semantic_failure; the root driver
    decides the registered stopping action. Failed results are cached verbatim,
    never rerun in search of PASS. No optimizer or target-bearing loader exists.
    """
    c.require(phase in ('P1','P2','P3'),'REGISTERED_ENGINEERING_PHASE_REQUIRED')
    c.require(lock==c.read(c.LOCK),'MAIN_LOCK_IDENTITY_CHANGED')
    protocol_path=c.REPORT/'SELECTED_STATE_AUDIT_PROTOCOL.json';protocol=c.read(protocol_path)
    c.require(protocol['status']=='FROZEN_BEFORE_ANY_NEW_QSR_FIT','PRE_FIT_ENGINEERING_PROTOCOL_REQUIRED')
    seal_path=c.PUBLIC/(phase+'_SELECTION_COMPLETE.json');seal=c.read(seal_path)
    ledger=c.PRIVATE/(phase+'_TRAINING_RECEIPTS.json')
    c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK)
        and seal['training_receipts_sha256']==c.sha(ledger),'COMPLETE_SOURCE_SELECTION_SEAL_REQUIRED')
    c.require(receipts==c.read(ledger) and len(units)==len(receipts)==12
        and {u['unit_id'] for u in units}=={r['unit_id'] for r in receipts},'EXACT_TWELVE_ENGINEERING_UNITS_REQUIRED')
    identity={'phase':phase,'execution_lock_sha256':c.sha(c.LOCK),'protocol_sha256':c.sha(protocol_path),
        'source_selection_sha256':c.sha(seal_path),'engineering_source_sha256':c.sha(__file__)}
    private_out=c.PRIVATE/(phase+'_SELECTED_ENGINEERING_AUDIT.json')
    public_out=c.PUBLIC/(phase+'_SELECTED_ENGINEERING_AUDIT.json')
    if private_out.exists() or public_out.exists():
        result=c.read(private_out);c.require(all(result.get(k)==v for k,v in identity.items()),'CACHED_ENGINEERING_IDENTITY_CHANGED')
        public=_public(result);c.public_guard(public)
        if public_out.exists():
            c.require(public==c.read(public_out),'PUBLIC_ENGINEERING_RESULT_CHANGED')
        else:
            # A crash after the durable private result must not rerun any model
            # operation or change a recorded FAIL merely to rebuild its view.
            c.write(public_out,public,exclusive=True)
        return result
    train.configure_numerics();torch.set_num_threads(4)
    tol=protocol['query_and_FP32_state_tolerance'];dtol=protocol['FP64_equivalence_tolerance']
    grids={n:np.rint(np.linspace(101.,5000.,n,dtype=np.float64)).astype(np.int64) for n in (64,128,256)}
    union=np.unique(np.concatenate([np.array([100],dtype=np.int64),*grids.values()]))
    order=np.r_[np.arange(128),[0,1,64,127]]
    order=order[np.random.default_rng(20261029).permutation(len(order))]
    rows=[]
    for unit in units:
        cached=c.PRIVATE/'engineering'/phase/(unit['unit_id']+'.json')
        if cached.exists():
            row=c.read(cached);c.require(row['_private_identity']==identity,'CACHED_UNIT_AUDIT_IDENTITY_CHANGED');rows.append(row);continue
        row={'unit_id':unit['unit_id'],'split':unit['split'],'arm':unit['arm'],'seed':unit['seed'],
            '_private_identity':identity,'optimizer_updates':0,'source_index':0,'backward_calls':0,'critical_semantic_failure':False}
        try:
            receipt=next(r for r in receipts if r['unit_id']==unit['unit_id'])
            if receipt['status']!='COMPLETE':
                row.update(status='NOT_AUDITABLE_TRAINING_FAILED',training_status=receipt['status']);rows.append(row);c.write(cached,row);continue
            directory=c.PRIVATE/'runs'/unit['unit_id'];selected=directory/'selected.pt';done=c.read(directory/'DONE.json')
            c.require(done['status']=='COMPLETE' and done['lock_sha256']==c.sha(c.LOCK)
                and done['receipt_sha256']==c.sha(directory/'receipt.json'),'DONE_IDENTITY_CHANGED')
            c.require(c.sha(selected)==receipt['selected_checkpoint_sha256']==done['selected_checkpoint_sha256'],'SELECTED_CHECKPOINT_CHANGED')
            payload=torch.load(selected,map_location='cpu',weights_only=False)
            c.require(payload['unit']==unit and payload['lock_sha256']==c.sha(c.LOCK)
                and state_hash(payload['model'])==payload['model_state_sha256']==receipt['selected_state_sha256'],'SELECTED_STATE_IDENTITY_CHANGED')
            net,hashes=qsr.build(unit['arm'],unit['seed'],'cpu',metadata_dim=unit['metadata_dim'])
            c.require(hashes['initial_state_sha256']==unit['initial_state_sha256'],'INITIAL_MODEL_CHANGED')
            net.load_state_dict(payload['model'],strict=True);net.eval();net.zero_grad(set_to_none=True)
            pack=data.load_prefix(unit['split'],'train');c.require(not {'target_encoded','target_mask'}.intersection(pack),'NO_TARGET_FIELDS_FOR_ENGINEERING')
            inputs=train.to_device(pack,np.array([0]),'cpu',unit['arm']);del pack
            out,ctx=net(*inputs,return_context=True)
            for key in ('actual_state100','Lambda','C100','U_perp','U_raw'):ctx[key].retain_grad()
            checks={}
            with torch.no_grad():
                last=net.base.history[-1].mixer
                serial,observed=_serial_observed(ctx['observed_ssm'],last.D)
                checks['S100_serial']=_compare(ctx['actual_state100'],serial,**tol)
                checks['observed_C_D_serial']=_compare(ctx['observed_ssm']['pre_gate_observed_output'],observed,**tol)
                aq=net.queries_from_context(ctx,inputs[-1],[100])
                checks['anchor100']={'pass':bool(torch.equal(aq[:,0],inputs[-1])),'bitwise_required':True}
                qu=net.queries_from_context(ctx,inputs[-1],union)
                for n,grid in grids.items():
                    q=out if n==128 else net.queries_from_context(ctx,inputs[-1],grid)
                    checks['query_'+str(n)+'_union']=_compare(q,qu[:,np.searchsorted(union,grid)],**tol)
                checks['query_shuffle_duplicate']=_compare(net.queries_from_context(ctx,inputs[-1],grids[128][order]),out[:,order],**tol)
                chunk=torch.cat([net.queries_from_context(ctx,inputs[-1],grid) for grid in np.array_split(grids[128],3)],1)
                checks['query_split']=_compare(chunk,out,**tol)
                dc=_FP64_math_context(ctx,net.mode);tau=torch.tensor([0.,.001,.2,1.,4.9],dtype=torch.float64)
                state=qsr.v2.evolve_state(dc['S_init'],dc,tau)
                explicit=(state*qsr.query_C(dc,tau)[:,:,:,None,:]).sum(-1)-(dc['S_init']*dc['C100'][:,None,None]).sum(-1)[:,None]
                compact=qsr.query_state_increment(dc,tau)
                checks['FP64_full_three_basis']=_compare(explicit,compact,**dtol)
                w=last.out_proj.weight.detach().double()
                checks['FP64_full_three_basis_tied_projection']=_compare(explicit.flatten(-2)@w.T,compact.flatten(-2)@w.T,**dtol)
            out.mean().backward();row['backward_calls']=1
            gradients={k:_gradient(ctx[k]) for k in ('actual_state100','Lambda','C100','U_perp','U_raw')}
            gradients['last_A_log']=_gradient(net.base.history[-1].mixer.A_log)
            gradients['query_projection_weight']=_gradient(net.query_projection.weight)
            gradients['query_projection_bias']=_gradient(net.query_projection.bias)
            checks['actual_S100_gradient_presence']={'pass':gradients['actual_state100']['present']==(net.mode!='BYPASS'),
                'expected_present':net.mode!='BYPASS','finite_zero_permitted':True}
            checks['gradients_finite']={'pass':all(x['finite'] is not False for x in gradients.values()),'zero_permitted':True}
            checks['CFIX_FULL_PROJECTED']=_CFIX_pair(net,inputs);row['backward_calls']+=2
            Cnorm=[_Cnorm_population(net,unit['split'],role) for role in ('train','val')]
            checks['all_source_Cnorm_finite']={'pass':all(x['nonfinite']==0 for x in Cnorm)}
            critical_keys=['S100_serial','observed_C_D_serial','anchor100','FP64_full_three_basis',
                'FP64_full_three_basis_tied_projection','actual_S100_gradient_presence','gradients_finite','CFIX_FULL_PROJECTED','all_source_Cnorm_finite']
            row.update(checks=checks,gradients=gradients,Cnorm_populations=Cnorm,
                query_tolerance_failed_checks=[k for k,v in checks.items() if k.startswith('query_') and not v['pass']],
                critical_semantic_failure=any(not checks[k]['pass'] for k in critical_keys),
                status='PASS' if all(v['pass'] for v in checks.values()) else 'FAIL',
                selected_checkpoint_sha256=c.sha(selected),selected_state_sha256=payload['model_state_sha256'],
                FP64_scope='future algebra recomputed in FP64 from same learned values; U geometry and parallel state recomputed FP64, not FP64 observed encoder replay')
            c.require(state_hash(net.state_dict())==payload['model_state_sha256'],'ENGINEERING_CHANGED_SELECTED_WEIGHTS')
            del net,payload,out,ctx,inputs
        except Exception as exc:
            row.update(status='ERROR',critical_semantic_failure=True,error_type=type(exc).__name__,
                _private_error=str(exc),_private_traceback=traceback.format_exc())
        rows.append(row);c.write(cached,row)
    result={**identity,'status':'PASS' if all(x['status']=='PASS' for x in rows) else 'FAIL_OR_INCOMPLETE',
        'critical_semantic_failure':any(x['critical_semantic_failure'] for x in rows),
        'summary':{'registered':len(units),'pass':sum(x['status']=='PASS' for x in rows),'failed_or_not_auditable':sum(x['status']!='PASS' for x in rows),
            'query_tolerance_failed_checks':sum(len(x.get('query_tolerance_failed_checks',[])) for x in rows),
            'actual_backward_calls':sum(x['backward_calls'] for x in rows),'optimizer_updates':0},
        'scope':'selected source-train index0 and full source-train/validation Cnorm only; no labels/test inputs/accuracy probe',
        'numeric_policy':train.configure_numerics(),'optimizer_updates':0,'targets_decoded':False,'test_loaded':False,
        'no_gate_or_selection_changes':True,'failed_results_retained_without_retraining_or_tolerance_changes':True,'units':rows}
    c.write(private_out,result);public=_public(result);c.public_guard(public);c.write(public_out,public)
    return result
