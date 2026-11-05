"""Original base gradients plus exact head-restricted virtual replacement."""
from copy import deepcopy
from pathlib import Path
import gc,os,time
import numpy as np
import torch
from . import common as c
from .model import build,FunctionalHead
from .meta import partitions,accumulate_meta
from scripts.common_flow_state_encoder_factorial import train as original
from scripts.common_flow_state_encoder_factorial.losses import both_auxiliary
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import rng_state,restore_rng,seed_training
from scripts.mamba_flow_fair_confirmation.journal import scaler_state_after,pack_gradients,restore_gradients
atomic_torch_save=original.atomic_torch_save
materialize=original.materialize
archive_prediction=original.archive_prediction


def reserve_virtual(root,unit,state):
    """Count interrupted reservations conservatively against the global cap."""
    counter=c.PRIVATE/'VIRTUAL_BUDGET.json'
    # This is a short shared counter critical section, not a fail-fast process singleton.
    guard=None;deadline=time.monotonic()+30.
    while guard is None:
        attempt=c.process_lock(c.PRIVATE/'VIRTUAL_BUDGET_LOCK')
        try:
            attempt.__enter__();guard=attempt
        except BlockingIOError:
            if time.monotonic()>=deadline:raise RuntimeError('METADATA_BUDGET_LOCK_TIMEOUT')
            time.sleep(.002)
    try:
        budget=c.read(counter) if counter.exists() else dict(reserved=0,by_unit={})
        assert budget['reserved']<64000,'GLOBAL_VIRTUAL_BUDGET_EXHAUSTED_NO_RESCUE'
        budget['reserved']+=1
        number=budget['by_unit'].get(unit['name'],0)+1;budget['by_unit'][unit['name']]=number
        c.write(counter,budget)
        path=root/'virtual_dispatches'/f'{number:06}.json'
        c.write(path,dict(status='STARTED',physical_dispatch=number,global_reservation=budget['reserved'],
            optimizer_attempt=state['attempt']+1,successful_updates_before=state['update'],
            parameters_written_back=False,actual_optimizer_step=False))
    finally:guard.__exit__(None,None,None)
    return path,number


def configuration(arm):
    assert arm in ('PM16-META-DOM','PM16-META-MIX')
    cfg=original.configuration('PM16')
    cfg.update(loss_arm=arm,decoder='original_PM16_flow',inner_lr=.01,inner_steps=1,replacement_weight=1.,
        head_parameters=18953,encoder_parameters=81572,head_gradient='conditional_exact_second_order',
        encoder_gradient='original_base_only',partition=arm.rsplit('-',1)[1],
        grouping_RNG='SeedSequence([seed,20261106,successful_updates_before_step,fold_index])',risk_balancing_enabled=False)
    return cfg


def initialized_model(unit):
    assert unit['arm'] in ('PM16-META-DOM','PM16-META-MIX')
    network,metadata=build(unit['arm'],unit['seed'],require_canonical=True)
    assert metadata['initial_state_sha256']==c.verify_lock()['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256']
    assert metadata['parameters']==metadata['active_parameters']==100525
    return network,metadata


def microbatch_objective(model,arm,*args,**kwargs):
    assert arm in ('PM16-META-DOM','PM16-META-MIX')
    (inputs,tt,mm,aa,am,qden,aden,k,ay,auxam,auxden)=args
    output=model(**inputs,return_context=True)
    main,qsum,asum=fair.batch_losses(output,tt,mm,aa,am,qden,aden)
    extra=model(**inputs,cutoff=k,return_context=True)
    additional,parts=both_auxiliary(extra,tt,mm,ay,auxam,qden,auxden)
    components=dict(public=main,future_query=qsum/max(qden,1),anchor=asum/max(aden,1),auxiliary=additional,
        auxiliary_future=parts['future'],auxiliary_anchor=parts['anchor'])
    cache=dict(main_summary=output['context']['summary'].detach(),aux_summary=extra['context']['summary'].detach(),
        future_targets=tt,future_mask=mm,anchor_targets=aa,anchor_mask=am,aux_anchor_targets=ay,aux_anchor_mask=auxam)
    events=[p['context']['_cost_events'] for p in (output,extra) if '_cost_events' in p['context']]
    return main+additional,components,cache,events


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
    assert cfg['precision']=='FP32'
    train=c.load_data(unit['fold'],'train',include_aux_anchors=True)
    val=c.load_data(unit['fold'],'val',include_aux_anchors=False)
    model,meta=initialized_model(unit);model=model.cuda()
    model._record_training_cost=True
    head=FunctionalHead(model)
    sources=tuple(sorted(set(train['domains'].astype(str))))
    assert len(sources)==9 and unit['fold'] not in sources
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['precision']!='FP32')
    seed_training(unit['seed'])
    state=dict(update=0,attempt=0,epoch=1,cursor=0,samples=0,successful_samples=0,skips=0,
        best_score=float('inf'),best_update=None,stale=0,last_validated=0,history=[],
        training_seconds=0.,validation_seconds=0.,aux_input_presentations=0,cuda_event_seconds=0.,
        meta_virtual_steps=0,meta_skipped_steps=0,functional_head_calls=0,meta_diagnostics=[],
        meta_future_label_presentations=0,meta_anchor_label_presentations=0,
        encoder_forward_cuda_ms=0.,base_head_forward_cuda_ms=0.,base_backward_cuda_ms=0.,meta_head_forward_backward_cuda_ms=0.,
        DOM_source_overlap_events=0,MIX_source_overlap_events=0,
        episode_counts={d:dict(A_batch_events=0,B_batch_events=0,A_cells=0,B_cells=0,A_future_support=0,B_future_support=0,skipped_B_events=0) for d in sources})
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
    virtual_root=root/'virtual_dispatches';virtual_root.mkdir(exist_ok=True)
    physical_virtual_dispatches=len(list(virtual_root.glob('*.json')))
    while True:
        if state['update']>state['last_validated'] and state['update']%100==0:
            tic=time.perf_counter()
            output=fair.predict(model,val,'cuda',cfg['microbatch'])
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
        partition=partitions(train['domains'][batch],sources,unit['seed'],state['update'],c.FOLDS.index(unit['fold']),valid[batch])
        cached=[];forward_events=[];backward_events=[]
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
                inp=fair.inputs(train,ix,'cuda')
                ay=torch.as_tensor(np.where(auxmask[ix],train['target_encoded'][ix,auxcut-1],0.),device='cuda')
                auxam=torch.as_tensor(auxmask[ix],device='cuda')
                loss,components,one_cache,one_events=microbatch_objective(model,unit['arm'],inp,tt,mm,aa,am,
                    qden,aden,auxcut,ay,auxam,auxden)
                for component,value in components.items():
                    if value is not None:losses[component]+=float(value.detach())
            if not bool(torch.isfinite(loss)):raise RuntimeError('NONFINITE_TRAINING_LOSS')
            cached.append(one_cache);forward_events.extend(one_events)
            timing=[torch.cuda.Event(enable_timing=True) for _ in range(2)];timing[0].record()
            scaler.scale(loss).backward()
            timing[1].record();backward_events.append(timing)
        cache={key:torch.cat([chunk[key] for chunk in cached]) for key in cached[0]}
        virtual_path=None
        if partition['usable']:
            virtual_path,physical_virtual_dispatches=reserve_virtual(root,unit,state)
        meta_events=[torch.cuda.Event(enable_timing=True) for _ in range(2)];meta_events[0].record()
        meta_record=accumulate_meta(model,head,cache,partition,unit['arm'],auxcut,diagnostics=(state['update']+1)%100==0)
        meta_events[1].record()
        if virtual_path is not None:
            entry=c.read(virtual_path);entry['status']='COMPLETE';c.write(virtual_path,entry)
        scaler.unscale_(optimizer);finite=fair.finite_gradients(model)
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
        nxt['encoder_forward_cuda_ms']+=sum(e[0].elapsed_time(e[1]) for e in forward_events)
        nxt['base_head_forward_cuda_ms']+=sum(e[1].elapsed_time(e[2]) for e in forward_events)
        nxt['base_backward_cuda_ms']+=sum(e[0].elapsed_time(e[1]) for e in backward_events)
        nxt['meta_head_forward_backward_cuda_ms']+=meta_events[0].elapsed_time(meta_events[1])
        nxt['meta_virtual_steps']+=meta_record['virtual_inner_steps'];nxt['meta_skipped_steps']+=int(meta_record['skipped'])
        nxt['functional_head_calls']+=meta_record['functional_head_calls']
        for key in ('meta_future_label_presentations','meta_anchor_label_presentations'):nxt[key]+=meta_record[key]
        for mode in ('DOM','MIX'):nxt[mode+'_source_overlap_events']+=bool(partition['source_overlap'][mode])
        chosen=partition[unit['arm'].rsplit('-',1)[1]];domains=train['domains'][batch].astype(str)
        for d in sources:
            a=(domains==d)&~chosen;b=(domains==d)&chosen;entry=nxt['episode_counts'][d]
            for key,value in dict(A_batch_events=int(a.any()),B_batch_events=int(b.any()),A_cells=int(a.sum()),B_cells=int(b.sum()),
                A_future_support=int(valid[batch][a].sum()),B_future_support=int(valid[batch][b].sum()),
                skipped_B_events=int(b.any() and meta_record['skipped'])).items():entry[key]+=value
        if nxt['update']%100==0:
            nxt['meta_diagnostics'].append(dict(meta_record,update=nxt['update'],auxiliary_cutoff=auxcut,
                successful_updates_before_step=state['update'],heldout_domain=partition['heldout_domain'],
                partition_supports=partition['supports'],DOM_source_overlap=partition['source_overlap']['DOM'],
                MIX_source_overlap=partition['source_overlap']['MIX'],batch_size=len(batch),B_cells=int(chosen.sum())))
        record=dict(attempt=nxt['attempt'],update=nxt['update'],epoch=state['epoch'],
            next_epoch=nxt['epoch'],next_cursor=nxt['cursor'],samples=len(batch),cuda_event_seconds=event_seconds,
            batch_indices_sha256=__import__('hashlib').sha256(batch.tobytes()).hexdigest(),
            query_denominator=qden,anchor_denominator=aden,gradient_finite=finite,
            auxiliary_query_denominator=aux_query_den,
            auxiliary_cutoff=auxcut,auxiliary_anchor_denominator=auxden,
            auxiliary_future_supervision=cfg['auxiliary_future_enabled'],
            auxiliary_anchor_supervision=cfg['auxiliary_anchor_enabled'],
            main_forward_microbatches=(len(batch)+cfg['microbatch']-1)//cfg['microbatch'],
            auxiliary_forward_microbatches=(len(batch)+cfg['microbatch']-1)//cfg['microbatch'],losses=losses,
            meta=meta_record,heldout_domain=partition['heldout_domain'],partition_supports=partition['supports'],
            partition_B_cells=int(chosen.sum()),partition_seed=partition['rng_key'],
            selected_B_indices_sha256=__import__('hashlib').sha256(np.asarray(chosen,dtype=bool).tobytes()).hexdigest())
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
        recovery=recovery,cuda_event_seconds=state['cuda_event_seconds'],cuda_event_scope='forward_backward_and_clip_interval;includes_host_queue_gaps_and_shared_GPU_contention;not_exclusive_SM_time',auxiliary_cutoff_counts=prefix_counts,
        main_future_label_presentations=sum(x['query_denominator'] for x in step_rows),
        main_anchor_label_presentations=sum(x['anchor_denominator'] for x in step_rows),
        auxiliary_future_label_presentations=sum(x['auxiliary_query_denominator'] for x in step_rows),
        auxiliary_anchor_label_presentations=sum(x['auxiliary_anchor_denominator'] for x in step_rows),
        training_main_forward_microbatches=sum(x['main_forward_microbatches'] for x in step_rows),
        training_auxiliary_forward_microbatches=sum(x['auxiliary_forward_microbatches'] for x in step_rows),
        auxiliary_anchor_support_loaded=True,
        auxiliary_future_supervision=cfg['auxiliary_future_enabled'],auxiliary_anchor_supervision=cfg['auxiliary_anchor_enabled'],
        independent_second_forward=True,source_domains=list(sources),meta_virtual_steps=state['meta_virtual_steps'],
        meta_skipped_steps=state['meta_skipped_steps'],functional_head_calls=state['functional_head_calls'],
        physical_virtual_dispatches=physical_virtual_dispatches,
        uncertain_virtual_dispatches=sum(c.read(p)['status']!='COMPLETE' for p in virtual_root.glob('*.json')),
        meta_future_label_presentations=state['meta_future_label_presentations'],meta_anchor_label_presentations=state['meta_anchor_label_presentations'],
        meta_diagnostics=state['meta_diagnostics'],source_episode_counts=state['episode_counts'],
        DOM_source_overlap_events=state['DOM_source_overlap_events'],MIX_source_overlap_events=state['MIX_source_overlap_events'],
        encoder_forward_cuda_ms=state['encoder_forward_cuda_ms'],base_head_forward_cuda_ms=state['base_head_forward_cuda_ms'],
        base_backward_cuda_ms=state['base_backward_cuda_ms'],meta_head_forward_backward_cuda_ms=state['meta_head_forward_backward_cuda_ms'],
        timing_scope='shared_stream_events;encoder_infer_before_condition_pool;base_head_forward;combined_encoder_head_base_backward;meta_head_only_forward_backward',
        parameter_difference_from_same_backbone_observer=meta['state_estimator_parameter_difference_from_observer'],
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
