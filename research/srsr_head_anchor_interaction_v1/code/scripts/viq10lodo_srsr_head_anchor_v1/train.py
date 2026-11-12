"""Bounded source-only training with durable optimizer transactions."""
from copy import deepcopy
from pathlib import Path
import gc
import os
import time
import numpy as np
import torch
from . import common as c
from .losses import both_auxiliary
from .model import build,training_mechanism
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, seed_training
from scripts.mamba_flow_fair_confirmation.journal import scaler_state_after,pack_gradients,restore_gradients


def configuration(arm):
    assert arm in c.NEW_ARMS
    cfg=fair.configuration('B0-FAIR')
    cfg.update(recovery_storage='full_at_validation;bounded_lossless_gradient_INTENT_until_checkpoint;per_attempt_COMMIT_retained',
        auxiliary_cutoffs=[40,60,80],auxiliary_cutoff_weight=.25,loss_arm=arm,
        auxiliary_future_enabled=True,auxiliary_anchor_enabled=True,
        auxiliary_coordinates='original_future_and_anchor_independent_encoded_MSE',
        stochastic_order='main_then_independent_auxiliary_per_microbatch;original_interleaving',
        inference='fixed128_query_interpolation;native_transform_only_in_scoring',
        full_effective_batch_denominators=True,unchanged_K100_main=True)
    return cfg


def initialized_model(unit):
    from scripts.signal_only_4lodo_epo.model import parameter_hash
    assert unit['arm'] in c.NEW_ARMS
    builder=unit['arm']
    model,meta=build(builder,unit['seed'],require_canonical=True)
    assert parameter_hash(model)==meta['initial_state_sha256']
    meta.update(loss_arm=unit['arm'],builder_arm=builder)
    lock=c.REPORT/'EXPERIMENT_LOCK.json'
    if lock.exists():
        assert meta['initial_state_sha256']==c.read(lock)['initializations'][builder+'/'+str(unit['seed'])]['initial_state_sha256']
    return model,meta


def atomic_torch_save(path, value):
    """Use the bounded Windows-safe replacement for durable private snapshots."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    torch.save(value,temporary)
    c.atomic_replace(temporary,path)


def materialize(model, optimizer, scaler, payload):
    named=list(model.named_parameters())
    assert [n for n,_ in named]==[n for n,_ in payload['gradients']]
    if any(isinstance(g,dict) for _,g in payload['gradients']):
        restore_gradients(model,payload['gradients'])
    else:
        for (_,p),(_,g) in zip(named,payload['gradients']):
            p.grad=None if g is None else g.to(device=p.device,dtype=p.dtype,copy=True)
    if payload['finite']: optimizer.step()
    scaler.load_state_dict(payload['scaler_after'])
    restore_rng(payload['rng_after_forward'])
    return deepcopy(payload['next_state'])


def archive_prediction(path, output, pack):
    c.save_npz(path,**output,**{k:pack[k] for k in ['target_encoded','score_mask',
        'legacy_score_mask','ids','domains','loss_mask','anchor_label_encoded','anchor_capacity_state',
        'scaler_sha256','query_records']})


def microbatch_objective(model,arm,inputs,future_targets,future_mask,anchor_targets,
                        anchor_mask,query_denominator,anchor_denominator,auxiliary_cutoff,
                        auxiliary_anchor_targets,auxiliary_anchor_mask,
                        auxiliary_anchor_denominator):
    """Original independent main/auxiliary forwards in microbatch order."""
    assert arm in c.NEW_ARMS and auxiliary_cutoff in (40,60,80)
    output=model(**inputs)
    main,qsum,asum=fair.batch_losses(output,future_targets,future_mask,anchor_targets,
                                    anchor_mask,query_denominator,anchor_denominator)
    extra=model(**inputs,cutoff=auxiliary_cutoff)
    additional,parts=both_auxiliary(extra,future_targets,future_mask,
        auxiliary_anchor_targets,auxiliary_anchor_mask,
        query_denominator,auxiliary_anchor_denominator)
    components=dict(public=main,future_query=qsum/max(query_denominator,1),
        anchor=asum/max(anchor_denominator,1),auxiliary=additional)
    components.update({'auxiliary_future':parts['future'],'auxiliary_anchor':parts['anchor']})
    return main+additional,components



def output_head_gradient_norms(model):
    """Log the readout and zero-initialized anchor branch before clipping."""
    modules = {name: getattr(model, name, None) for name in (
        'direct_head', 'decoder', 'anchor_head', 'anchor_residual')}
    anchor = modules['anchor_residual']
    if isinstance(anchor, torch.nn.Sequential):
        modules['anchor_residual_first'] = anchor[0]
        modules['anchor_residual_last'] = anchor[-1]
    result = {}
    for name, module in modules.items():
        if module is None:
            continue
        gradients = [parameter.grad.detach().square().sum()
                     for parameter in module.parameters() if parameter.grad is not None]
        result[name] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
    return result


def _fit(unit):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c.verify_lock()
    name=unit['name']; root=c.PRIVATE/'fits'/name;root.mkdir(parents=True,exist_ok=True)
    receipt_path=c.PUBLIC/'fits'/(name+'.json')
    lock_sha=c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    if receipt_path.exists():
        old=c.read(receipt_path)
        assert old['status']=='COMPLETE' and old['lock_sha256']==lock_sha
        assert c.sha(root/'selected.pt')==old['selected_checkpoint_sha256']
        return old
    cfg=configuration(unit['arm'])
    train=c.load_data(unit['fold'],'train',arm=unit['arm'],include_aux_anchors=True)
    val=c.load_data(unit['fold'],'val',arm=unit['arm'],include_aux_anchors=False)
    model,meta=initialized_model(unit);model=model.cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['precision']!='FP32')
    seed_training(unit['seed'])
    state=dict(update=0,attempt=0,epoch=1,cursor=0,samples=0,successful_samples=0,skips=0,
        best_score=float('inf'),best_update=None,stale=0,last_validated=0,history=[],
        training_seconds=0.,validation_seconds=0.,aux_input_presentations=0,cuda_event_seconds=0.)
    recovery=dict(materialized=0,original_pending=0,physical_pending_step_state='NOT_APPLICABLE')

    def checkpoint(path):
        atomic_torch_save(path,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),rng=rng_state(),state=deepcopy(state),unit=unit,
            lock_sha256=lock_sha,initial_state_sha256=meta['initial_state_sha256']))

    if (root/'last.pt').exists():
        ck=torch.load(root/'last.pt',map_location='cuda',weights_only=False)
        assert ck['unit']==unit and ck['lock_sha256']==lock_sha
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler']);restore_rng(ck['rng']);state=ck['state']
        for path in sorted((root/'journal').glob('*.pt')):
            payload=torch.load(path,map_location='cpu',weights_only=False)
            if payload['next_state']['attempt']<=state['attempt']: continue
            assert payload['previous_attempt']==state['attempt']
            commit=root/'steps'/(path.stem+'.json')
            if not commit.exists():
                recovery['original_pending']+=1
                recovery['physical_pending_step_state']='UNKNOWN'
            state=materialize(model,optimizer,scaler,payload)
            recovery['materialized']+=1
            if not commit.exists():
                c.write(commit,dict(payload['record'],gradient_intent_sha256=c.sha(path),
                    recovered_from_original_pending=True))
        c.write(root/'RECOVERY_ACCOUNTING.json',recovery)
    else:
        assert not (root/'BEGIN.json').exists(), 'MISSING_RESUME_AFTER_BEGIN_NO_REINITIALIZATION'
        c.write(root/'BEGIN.json',dict(unit=unit,lock_sha256=lock_sha,configuration=cfg,build=meta))
        checkpoint(root/'last.pt')

    qidx=c.QUERY-1
    target=train['target_encoded'][:,qidx];valid=train['loss_mask'][:,qidx]
    alabel=train['anchor_label_encoded'];amask=train['anchor_capacity_state']==1
    started=time.perf_counter()
    while True:
        if state['update']>state['last_validated'] and state['update']%100==0:
            tic=time.perf_counter()
            from .io import predict
            output=predict(model,val,'cuda',cfg['microbatch'])
            scores,cells=metrics.score(output['prediction'],val['target_encoded'],val['score_mask'],val['domains'],val['ids'])
            score=scores['full']['point_MAPE']
            state['best_score'],state['best_update'],state['stale'],improved=fair.update_selection(
                score,state['update'],state['best_score'],state['best_update'],state['stale'],cfg)
            state['last_validated']=state['update']
            arc=root/'validations'/f"update_{state['update']:06}.npz"
            archive_prediction(arc,output,val)
            cellpath=arc.with_name(arc.stem+'_cells.json');c.write(cellpath,cells)
            row=dict(update=state['update'],attempt=state['attempt'],sample_presentations=state['samples'],
                source_validation=scores,selected=improved,stale=state['stale'],
                validation_archive_path=arc.relative_to(root).as_posix(),validation_archive_sha256=c.sha(arc),
                cell_archive_path=cellpath.relative_to(root).as_posix(),cell_archive_sha256=c.sha(cellpath))
            state['validation_seconds']+=time.perf_counter()-tic;state['history'].append(row)
            c.write(root/'history.json',state['history'])
            if improved:
                checkpoint(root/'selected.pt')
                archive_prediction(root/'source_validation.npz',output,val)
                c.write(root/'source_cells.json',cells)
            checkpoint(root/'last.pt')
            # The durable full snapshot subsumes these exact optimizer INTENTs.
            # Retain every COMMIT/hash; compact only this unit's materialized gradients.
            boundary=dict(attempt=state['attempt'],update=state['update'],checkpoint_sha256=c.sha(root/'last.pt'))
            c.write(root/'boundaries'/f"{state['attempt']:07}.json",boundary)
            for path in (root/'journal').glob('*.pt'):
                if int(path.stem)<=state['attempt']: path.unlink()
            c.write(c.PUBLIC/'progress'/(name+'.json'),dict(status='SOURCE_TRAINING',unit=unit,
                successful_updates=state['update'],selected_update=state['best_update'],stale=state['stale']))
            print('VALIDATION',name,state['update'],state['best_update'],score,flush=True)
            del output
        if state['update']>=4000 or (state['update']>1500 and state['stale']>=10):break
        model.train();tic=time.perf_counter()
        event_start=torch.cuda.Event(enable_timing=True);event_end=torch.cuda.Event(enable_timing=True);event_start.record()
        order=fair.epoch_order(len(target),unit['seed'],state['epoch'])
        batch=order[state['cursor']:state['cursor']+32]
        qden,aden=int(valid[batch].sum()),int(amask[batch].sum())
        optimizer.zero_grad(set_to_none=True)
        losses={key:0. for key in ('public','future_query','anchor','auxiliary','auxiliary_future','auxiliary_anchor')}
        auxcut=[40,60,80][state['update']%3]
        aux_query_den=qden if cfg['auxiliary_future_enabled'] else 0
        auxmask=train['capacity_state'][:,auxcut-1]==1
        auxden=int(auxmask[batch].sum())
        for start in range(0,len(batch),cfg['microbatch']):
            ix=batch[start:start+cfg['microbatch']]
            tt=torch.as_tensor(np.where(valid[ix],target[ix],0.),device='cuda')
            mm=torch.as_tensor(valid[ix],device='cuda')
            aa=torch.as_tensor(np.where(amask[ix],alabel[ix],0.),device='cuda')
            am=torch.as_tensor(amask[ix],device='cuda')
            with fair._autocast(model,'cuda'):
                inp=c.inputs_for(train,ix,device='cuda')
                ay=torch.as_tensor(np.where(auxmask[ix],train['target_encoded'][ix,auxcut-1],0.),device='cuda')
                auxam=torch.as_tensor(auxmask[ix],device='cuda')
                loss,components=microbatch_objective(model,unit['arm'],inp,tt,mm,aa,am,
                    qden,aden,auxcut,ay,auxam,auxden)
                for component,value in components.items():
                    if value is not None:losses[component]+=float(value.detach())
            if not bool(torch.isfinite(loss)):raise RuntimeError('NONFINITE_TRAINING_LOSS')
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer);finite=fair.finite_gradients(model)
        mechanism=None
        if state['update']<2 or (state['update']+1)%100==0:
            mechanism=training_mechanism(model,state['update']+1)
            mechanism['output_head_gradient_norms']=output_head_gradient_norms(model)
        if not finite and not scaler.is_enabled():raise RuntimeError('NONFINITE_FP32_GRADIENT')
        if finite and cfg['gradient_clip'] is not None:
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']))
            assert np.isfinite(norm)
        event_end.record();event_end.synchronize()
        event_seconds=event_start.elapsed_time(event_end)/1000.
        nxt=deepcopy(state)
        nxt['attempt']+=1;nxt['update']+=int(finite);nxt['skips']+=int(not finite)
        nxt['samples']+=len(batch);nxt['successful_samples']+=len(batch)*int(finite)
        nxt['aux_input_presentations']+=len(batch) if auxcut else 0
        nxt['cursor']+=len(batch)
        if nxt['cursor']==len(target):nxt['epoch']+=1;nxt['cursor']=0
        nxt['training_seconds']+=time.perf_counter()-tic
        nxt['cuda_event_seconds']+=event_seconds
        record=dict(attempt=nxt['attempt'],update=nxt['update'],epoch=state['epoch'],
            next_epoch=nxt['epoch'],next_cursor=nxt['cursor'],samples=len(batch),cuda_event_seconds=event_seconds,
            batch_indices_sha256=__import__('hashlib').sha256(batch.astype(np.int64).tobytes()).hexdigest(),
            query_denominator=qden,anchor_denominator=aden,gradient_finite=finite,
            auxiliary_query_denominator=aux_query_den,
            auxiliary_cutoff=auxcut,auxiliary_anchor_denominator=auxden,
            auxiliary_future_supervision=cfg['auxiliary_future_enabled'],
            auxiliary_anchor_supervision=cfg['auxiliary_anchor_enabled'],
            main_forward_microbatches=(len(batch)+cfg['microbatch']-1)//cfg['microbatch'],
            auxiliary_forward_microbatches=(len(batch)+cfg['microbatch']-1)//cfg['microbatch'],losses=losses,selection_gradient_diagnostic=mechanism)
        payload=dict(previous_attempt=state['attempt'],next_state=nxt,record=record,finite=finite,
            gradients=pack_gradients(model),
            scaler_after=scaler_state_after(scaler.state_dict(),finite),rng_after_forward=rng_state())
        jp=root/'journal'/f"{nxt['attempt']:07}.pt";atomic_torch_save(jp,payload)
        if finite:optimizer.step()
        # Apply the preregistered GradScaler transition after the actual finite decision.
        scaler.update() if scaler.is_enabled() else None
        assert scaler.state_dict()==payload['scaler_after']
        state=nxt
        c.write(root/'steps'/f"{state['attempt']:07}.json",dict(record,gradient_intent_sha256=c.sha(jp)))
        del payload
    selected=torch.load(root/'selected.pt',map_location='cpu',weights_only=False)
    assert selected['state']['update']==state['best_update']
    validation=c.read(root/'history.json')
    best=next(row for row in validation if row['update']==state['best_update'])
    step_rows=[c.read(p) for p in (root/'steps').glob('*.json')]
    prefix_counts={str(k):sum(x['auxiliary_cutoff']==k for x in step_rows) for k in [40,60,80,100]}
    receipt=dict(status='COMPLETE',unit=unit,configuration=cfg,build=meta,lock_sha256=lock_sha,
        successful_updates=state['update'],attempts=state['attempt'],amp_skips=state['skips'],
        sample_presentations=state['samples'],successful_sample_presentations=state['successful_samples'],
        auxiliary_input_presentations=state['aux_input_presentations'],selected_update=state['best_update'],
        cap_reached=state['update']==4000,patience_reached=state['stale']>=10,
        source_validation=best['source_validation'],validation_count=len(validation),scaler_sha256=str(train['scaler_sha256']),
        selected_checkpoint_sha256=c.sha(root/'selected.pt'),resume_checkpoint_sha256=c.sha(root/'last.pt'),
        validation_archive_sha256=c.sha(root/'source_validation.npz'),history_sha256=c.sha(root/'history.json'),
        training_seconds=state['training_seconds'],validation_seconds=state['validation_seconds'],
        seconds_this_invocation=time.perf_counter()-started,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
        recovery=recovery,selection_gradient_diagnostics=[r['selection_gradient_diagnostic'] for r in step_rows if r.get('selection_gradient_diagnostic')],cuda_event_seconds=state['cuda_event_seconds'],cuda_event_scope='forward_backward_and_clip_interval;includes_host_queue_gaps_and_shared_GPU_contention;not_exclusive_SM_time',auxiliary_cutoff_counts=prefix_counts,
        main_future_label_presentations=sum(x['query_denominator'] for x in step_rows),
        main_anchor_label_presentations=sum(x['anchor_denominator'] for x in step_rows),
        auxiliary_future_label_presentations=sum(x['auxiliary_query_denominator'] for x in step_rows),
        auxiliary_anchor_label_presentations=sum(x['auxiliary_anchor_denominator'] for x in step_rows),
        training_main_forward_microbatches=sum(x['main_forward_microbatches'] for x in step_rows),
        training_auxiliary_forward_microbatches=sum(x['auxiliary_forward_microbatches'] for x in step_rows),
        auxiliary_anchor_support_loaded=True,
        auxiliary_future_supervision=cfg['auxiliary_future_enabled'],auxiliary_anchor_supervision=cfg['auxiliary_anchor_enabled'],
        independent_second_forward=True,
        head_parameters=meta.get('head_parameters',meta.get('direct_head_parameters',meta.get('decoder_parameters',0))),
        direct_head_parameters=meta.get('direct_head_parameters',0),
        anchor_added_parameters=sum(p.numel() for n,p in model.named_parameters() if n.startswith('anchor_residual.')),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        per_cutoff_supervision={str(k):dict(
            attempts=sum(x['auxiliary_cutoff']==k for x in step_rows),
            samples=sum(x['samples'] for x in step_rows if x['auxiliary_cutoff']==k),
            future_label_visits=sum(x['auxiliary_query_denominator'] for x in step_rows if x['auxiliary_cutoff']==k),
            anchor_label_visits=sum(x['auxiliary_anchor_denominator'] for x in step_rows if x['auxiliary_cutoff']==k)) for k in [40,60,80,100]})
    c.write(receipt_path,receipt)
    failure=c.PUBLIC/'failures'/(name+'.json')
    if failure.exists():
        digest=c.sha(failure)
        archived=c.PUBLIC/'resolved_incidents'/(name+'_'+digest[:12]+'.json')
        archived.parent.mkdir(parents=True,exist_ok=True);os.replace(failure,archived)
        c.write(c.PUBLIC/'resolved_incidents'/(name+'_resolution.json'),dict(
            status='SAME_TRAJECTORY_RECOVERY_COMPLETED',original_failure_sha256=digest,
            new_initialization=False,recovery=recovery))
    print('COMPLETE',name,state['update'],flush=True)
    del model,optimizer,scaler,train,val;gc.collect();torch.cuda.empty_cache()
    return receipt


def fit(unit):
    with c.process_lock(c.PRIVATE/'fits'/unit['name']/'PROCESS_LOCK'):
        return _fit(unit)


if __name__=='__main__':
    import json,sys,traceback
    unit=json.loads(sys.argv[1])
    try:fit(unit)
    except BaseException as e:
        c.write(c.PUBLIC/'failures'/(unit['name']+'.json'),dict(unit=unit,status='FAILED_RETAINED',
            exception_type=type(e).__name__,no_new_initialization=True))
        traceback.print_exc();raise
