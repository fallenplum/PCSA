"""HCLD source-only P1 training, exact updates/resume and execution identity.

No inner scoring entrypoint exists here; all formal fits require the real C
contract and published execution lock. Legacy scores are never substituted.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
import torch
from hcld_common import *
from hcld_scoring import score_queries, ScoringContext


def branches(model,batch):
    return model.forward_branches(batch['S'],batch['z100'],batch.get('RAW'),batch.get('observed'))


def output_diagnostics(output):
    result=dict(output.get('diagnostics',{}))
    if 'memory_weights' in output:
        weights=output['memory_weights'].detach().float()
        result['memory_attention_entropy']=-(weights*weights.clamp_min(1e-12).log()).sum(-1).mean()
    if 'gate' in output:result['memory_gate_mean']=output['gate'].detach().float().mean()
    return result


def effective_update(model,optimizer,batch,variant,epoch,microbatch=8,clip=1.):
    """Exactly one optimizer step per effective batch with global query count.

    Warm-up retains optimizer history in both branches. Fusion is not frozen or
    detached: its output simply does not enter the first30 epochs' objective.
    """
    target,valid=query_labels(batch['target'],batch['mask'])
    count=int(valid.sum())
    if not count:
        optimizer.zero_grad(set_to_none=True)
        return dict(optimizer_steps=0,skipped_no_query_labels=True,valid_queries=0)
    if not torch.isfinite(target[valid]).all():raise ValueError('Valid target is not finite')
    model.train();optimizer.zero_grad(set_to_none=True)
    warm=variant=='H_FULL' and epoch<=30
    totals={'joint_sse':0.,'soh_sse':0.,'raw_sse':0.,'native_aux_loss':0.}
    n=len(target);before={name:p.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    started=time.perf_counter();diagnostics=[]
    for start in range(0,n,microbatch):
        end=min(start+microbatch,n)
        small={k:v[start:end] if torch.is_tensor(v) else v for k,v in batch.items()}
        output=branches(model,small);yy=target[start:end];vv=valid[start:end]
        def component(name):
            value=output.get(name)
            return masked_sse(value,yy,vv) if value is not None else None
        joint=component('joint');soh=component('soh');raw=component('raw')
        if variant=='B_S':loss=joint/count
        elif variant=='B_R':loss=joint/count
        elif variant=='B_BMF':
            loss=joint/count
            terms=model.auxiliary_loss_terms(output,yy,vv)
            # Both denominators span the whole effective batch; a microbatch
            # mean would silently overweight batteries with fewer observations.
            cells=int(valid.any(-1).sum())
            aux=(terms['recovery_weight']*terms['recovery_sum']/count
                 +terms['alignment_weight']*terms['alignment_sum']/max(1,cells))
            if not torch.isfinite(aux):raise ValueError('Nonfinite native BMF auxiliary objective')
            loss=loss+aux;totals['native_aux_loss']+=aux.detach().double()
        else:
            if soh is None or raw is None:raise ValueError('Joint model missing branch supervision')
            loss=(soh+raw)/count if warm else (joint+.1*soh+.1*raw)/count
        if not torch.isfinite(loss):raise ValueError('Nonfinite supervised objective')
        loss.backward()
        for key,item in [('joint_sse',joint),('soh_sse',soh),('raw_sse',raw)]:
            if item is not None:totals[key]+=item.detach().double()
        diagnostics.append((end-start,output_diagnostics(output)))
    group_norms={};received=[];finite_gradients=[]
    for name,p in model.named_parameters():
        if p.grad is None:continue
        finite_gradients.append(torch.isfinite(p.grad).all())
        received.append(name);group=name.split('.')[0]
        values=group_norms.setdefault(group,{'squared':0.,'elements':0})
        values['squared']+=p.grad.detach().double().square().sum();values['elements']+=p.numel()
    if finite_gradients and not torch.stack(finite_gradients).all():
        invalid=[name for name,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        raise ValueError('Nonfinite gradients '+', '.join(invalid))
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
    if not torch.isfinite(norm):raise ValueError('Nonfinite clipped gradient norm')
    optimizer.step()
    updates={}
    for name,p in model.named_parameters():
        if name not in before:continue
        group=name.split('.')[0];item=updates.setdefault(group,{'change_sq':0.,'previous_sq':0.})
        item['change_sq']+=(p.detach()-before[name]).double().square().sum()
        item['previous_sq']+=before[name].double().square().sum()
    diagnostic_summary={}
    for weight,item in diagnostics:
        for key,value in item.items():
            if torch.is_tensor(value) and value.numel()==1:
                diagnostic_summary.setdefault(key,[]).append((weight,value.detach().double()))
    # A battery-weighted mean of microbatch diagnostics, not a pooled-token
    # statistic. Raw per-token arrays are intentionally not public artifacts.
    diagnostic_summary={k:sum(w*x for w,x in v)/sum(w for w,x in v) for k,v in diagnostic_summary.items()}
    # Accumulate functional-group FP64 statistics on device, then transfer the
    # scalar report once. This changes no gradients, clipping or AdamW update.
    scalar_tensors={**totals,'preclip_gradient_norm':norm.detach().double()}
    for group,value in group_norms.items():
        scalar_tensors['gradient_norm/'+group]=value['squared'].sqrt()
        scalar_tensors['gradient_rms/'+group]=(value['squared']/max(1,value['elements'])).sqrt()
        scalar_tensors['relative_update_norm/'+group]=updates[group]['change_sq'].sqrt()/updates[group]['previous_sq'].sqrt().clamp_min(1e-30)
    scalar_tensors.update({'diagnostic/'+key:value for key,value in diagnostic_summary.items()})
    scalar_keys=list(scalar_tensors)
    report_device=target.device
    packed=torch.stack([torch.as_tensor(scalar_tensors[key],dtype=torch.float64,device=report_device) for key in scalar_keys]).cpu().numpy()
    if not np.isfinite(packed).all():
        raise ValueError('Nonfinite update diagnostic '+', '.join(key for key,value in zip(scalar_keys,packed) if not np.isfinite(value)))
    scalar_values=dict(zip(scalar_keys,packed.tolist()))
    group_report={group:{name:scalar_values[name+'/'+group] for name in ('gradient_norm','gradient_rms','relative_update_norm')} for group in group_norms}
    diagnostic_summary={key:scalar_values['diagnostic/'+key] for key in diagnostic_summary}
    return dict(optimizer_steps=1,skipped_no_query_labels=False,valid_queries=count,effective_batteries=n,
                microbatches=math.ceil(n/microbatch),warmup=warm,loss_joint=scalar_values['joint_sse']/count,
                loss_soh=scalar_values['soh_sse']/count,loss_raw=scalar_values['raw_sse']/count,
                native_aux_loss=scalar_values['native_aux_loss'],preclip_gradient_norm=scalar_values['preclip_gradient_norm'],
                gradient_groups=group_report,received_gradient_names=received,diagnostics=diagnostic_summary,
                seconds=time.perf_counter()-started)


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 300
    minimum_epochs: int = 80
    patience: int = 40
    effective_batch: int = 32
    microbatch: int = 8
    evaluation_batch: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    clip: float = 1.
    device: str = 'cuda'
    cache_on_device: bool = True


def task_key(task):
    if isinstance(task,str):return task
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def build_model(variant,dropout=.1,sd=2024):
    from hcld_factory import create_model
    return create_model(variant,sd,dropout)


class SourceArrays:
    """Explicit source split loader. There is no inner/future loader here."""
    def __init__(self,path,device='cpu',cache_on_device=True):
        path=Path(path)
        if path.name not in ('train.npz','val.npz'):
            raise ValueError('Source runner may load only train.npz or val.npz')
        with np.load(path,allow_pickle=False) as archive:
            required={'S','z100','RAW','observed','target','mask','ids','domains'}
            extras={'point_valid','coverage','soh_encoded'}
            if not required.issubset(archive.files) or not set(archive.files).issubset(required|extras):
                raise ValueError('Source cache schema mismatch: '+str(sorted(set(archive.files)^required)))
            arrays={key:archive[key] for key in required}
            if 'point_valid' in archive.files:
                point=archive['point_valid']
                expected_observed=np.broadcast_to(point[:,:,:,None,:],arrays['observed'].shape)
                if point.dtype!=bool or not np.array_equal(expected_observed,arrays['observed']):
                    raise ValueError('Point-valid/channel-observed lineage mismatch')
            if 'coverage' in archive.files:
                if 'point_valid' not in archive.files:raise ValueError('Coverage without point-valid lineage')
                coverage=point.reshape(len(point),100,2,15,10).mean(-1)
                if not np.allclose(coverage,archive['coverage'],atol=1e-7,rtol=0):
                    raise ValueError('Coverage disagrees with prefix point validity')
            if 'soh_encoded' in archive.files and not np.array_equal(archive['soh_encoded'][:,-1],arrays['z100']):
                raise ValueError('SOH100 anchor differs from encoded prefix')
        n=len(arrays['S'])
        expected={'S':(n,100),'z100':(n,),'RAW':(n,100,2,3,150),
                  'observed':(n,100,2,3,150),'target':(n,5000),'mask':(n,5000),
                  'ids':(n,),'domains':(n,)}
        if not n:raise ValueError('Empty source split')
        for key,shape in expected.items():
            if arrays[key].shape!=shape:raise ValueError('Source cache shape mismatch '+key)
        if arrays['observed'].dtype!=bool or arrays['mask'].dtype!=bool:
            raise ValueError('Boolean observation/label masks required')
        for key in ('S','z100','RAW','target'):
            if arrays[key].dtype!=np.float32:raise ValueError('FP32 source cache required '+key)
        for key in ('S','z100'):
            if not np.isfinite(arrays[key]).all():raise ValueError('Nonfinite source '+key)
        if not np.isfinite(arrays['RAW'][arrays['observed']]).all():raise ValueError('Nonfinite valid RAW')
        if not np.isfinite(arrays['target'][arrays['mask']]).all():raise ValueError('Nonfinite valid target')
        self.ids=arrays.pop('ids').astype(str);self.domains=arrays.pop('domains').astype(str)
        if len(set(self.ids.tolist()))!=n:raise ValueError('Duplicated source identities')
        self.target=arrays['target'];self.mask=arrays['mask']
        self.scoring_context=ScoringContext(self.target,self.mask)
        # Invalid NaNs are sanitized before any model arithmetic or device transfer.
        arrays['RAW']=np.where(arrays['observed'],arrays['RAW'],0.).astype(np.float32)
        arrays['target']=np.where(arrays['mask'],arrays['target'],0.).astype(np.float32)
        storage=device if cache_on_device else 'cpu'
        self.tensors={key:torch.as_tensor(value,device=storage) for key,value in arrays.items()}
        self.device=torch.device(device);self.path=path;self.identity=sha(path)

    def __len__(self):return len(self.ids)

    def batch(self,indices):
        return {key:value[indices.to(value.device)].to(self.device)
                for key,value in self.tensors.items()}


def evaluate_source(model,data,batch_size=32):
    """Full deterministic train/source-validation evaluation, never inner."""
    model.eval();predictions={};diagnostics={};native_sums={};native_weights={}
    with torch.inference_mode():
        for start in range(0,len(data),batch_size):
            stop=min(start+batch_size,len(data));batch=data.batch(torch.arange(start,stop))
            output=branches(model,batch)
            if hasattr(model,'auxiliary_loss_terms'):
                yy,vv=query_labels(batch['target'],batch['mask'])
                terms=model.auxiliary_loss_terms(output,yy,vv)
                for name in ('recovery_sum','recovery_count','alignment_sum','alignment_count'):
                    native_sums[name]=native_sums.get(name,0.)+terms[name].detach().double()
                native_weights={name:float(terms[name]) for name in ('recovery_weight','alignment_weight')}
            names=[name for name in ('joint','soh','raw') if output.get(name) is not None]
            packed_predictions=torch.stack([output[name] for name in names]).detach().cpu().numpy()
            if not np.isfinite(packed_predictions).all():raise ValueError('Nonfinite source prediction')
            for name,value in zip(names,packed_predictions):
                predictions.setdefault(name,[]).append(value)
            for name,value in output_diagnostics(output).items():
                if torch.is_tensor(value) and value.numel()==1:
                    diagnostics.setdefault(name,[]).append((stop-start,value.detach().double()))
    summaries={};private={};joined={}
    for name,chunks in predictions.items():
        joined[name]=np.concatenate(chunks)
        summaries[name],private[name]=score_queries(joined[name],data.target,data.mask,data.domains,data.ids,
                                                  context=getattr(data,'scoring_context',None))
    if 'joint' not in summaries:raise ValueError('Model did not produce a joint prediction')
    diagnostic_mean={k:sum(w*x for w,x in values)/sum(w for w,x in values)
                     for k,values in diagnostics.items()}
    scalar_tensors={**{'diagnostic/'+key:value for key,value in diagnostic_mean.items()},**native_sums}
    scalars={}
    if scalar_tensors:
        keys=list(scalar_tensors)
        packed=torch.stack([scalar_tensors[key] for key in keys]).cpu().numpy()
        if not np.isfinite(packed).all():raise ValueError('Nonfinite source-evaluation diagnostic or native auxiliary term')
        scalars=dict(zip(keys,packed.tolist()))
    diagnostic_mean={key:scalars['diagnostic/'+key] for key in diagnostic_mean}
    losses={name+'_query_mse_encoded':summary['query_mse_encoded'] for name,summary in summaries.items()}
    if native_sums:
        recovery=native_weights['recovery_weight']*scalars['recovery_sum']/max(1,scalars['recovery_count'])
        alignment=native_weights['alignment_weight']*scalars['alignment_sum']/max(1,scalars['alignment_count'])
        losses.update(native_recovery_weighted=recovery,native_alignment_weighted=alignment,native_auxiliary_total=recovery+alignment)
    return dict(metrics=summaries,diagnostics=diagnostic_mean,losses=losses),joined,private


def _mean_update_reports(reports):
    if not reports:return dict(optimizer_steps=0)
    result=dict(optimizer_steps=sum(x['optimizer_steps'] for x in reports),
                effective_batches=len(reports),valid_queries=sum(x['valid_queries'] for x in reports),
                skipped_effective_batches=sum(x['optimizer_steps']==0 for x in reports))
    real=[x for x in reports if x['optimizer_steps']]
    if not real:return result
    for key in ('loss_joint','loss_soh','loss_raw'):
        result[key]=sum(x[key]*x['valid_queries'] for x in real)/sum(x['valid_queries'] for x in real)
    result['native_aux_loss_sum']=sum(x['native_aux_loss'] for x in real)
    result['preclip_gradient_norm_mean']=sum(x['preclip_gradient_norm'] for x in real)/len(real)
    result['gradient_groups']={}
    for group in sorted({k for item in real for k in item['gradient_groups']}):
        group_values=[item['gradient_groups'][group] for item in real if group in item['gradient_groups']]
        result['gradient_groups'][group]={key:sum(x[key] for x in group_values)/len(group_values)
                                       for key in ('gradient_norm','gradient_rms','relative_update_norm')}
    result['received_gradient_groups']=sorted(result['gradient_groups'])
    result['diagnostics']={}
    for key in sorted({k for item in real for k in item['diagnostics']}):
        values=[(item['effective_batteries'],item['diagnostics'][key]) for item in real if key in item['diagnostics']]
        result['diagnostics'][key]=sum(w*x for w,x in values)/sum(w for w,x in values)
    return result


def best_epoch(history,variant):
    eligible=[row for row in history if variant!='H_FULL' or row['epoch']>=31]
    if not eligible:return None
    # Exact tie retains the earliest selected source checkpoint.
    return min(eligible,key=lambda row:row['source_validation']['metrics']['joint']['domain_macro_mape'])


def should_stop(history,variant,config):
    if not history or history[-1]['epoch']<config.minimum_epochs:return False
    selected=best_epoch(history,variant)
    return selected is not None and history[-1]['epoch']-selected['epoch']>=config.patience


def public_history(history):
    """Retain all requested epoch diagnostics without publishing repeated grids.

    Complete per-domain/horizon histories stay in the local resume and private
    history. Selected-checkpoint horizon summaries remain public in SELECTED.
    """
    public=[]
    for item in history:
        row={key:value for key,value in item.items() if key not in ('train','source_validation')}
        for role in ('train','source_validation'):
            evaluation=item[role]
            row[role]={key:value for key,value in evaluation.items() if key!='metrics'}
            row[role]['metrics']={}
            for branch,metrics in evaluation['metrics'].items():
                keep={key:value for key,value in metrics.items() if key not in ('horizons','by_domain')}
                if role=='source_validation':
                    # Domain risk is retained every epoch; point-level identities
                    # and prediction curves are always private.
                    keep['by_domain']=metrics['by_domain']
                row[role]['metrics'][branch]=keep
        public.append(row)
    return public


def _checkpoint(path,model,identity,epoch,score,updates,kind):
    atomic_torch(path,dict(model={n:p.detach().cpu().clone() for n,p in model.state_dict().items()},
                 state_sha256=state_sha(model),execution_identity=identity,epoch=epoch,
                 source_validation_mape=score,optimizer_updates=updates,kind=kind))


def load_selected(path,model,identity):
    selected=torch.load(path,map_location='cpu',weights_only=False)
    if selected['execution_identity']!=identity or state_sha(selected['model'])!=selected['state_sha256']:
        raise ValueError('Selected checkpoint identity/state mismatch')
    model.load_state_dict(selected['model']);return selected


def fit_engine(model,optimizer,train,val,config,variant,sd,identity,public_dir,private_dir,
               model_factory=None,resume=True):
    """Train one new source fit. Reusable with toy models for numerical tests."""
    public_dir=Path(public_dir);private_dir=Path(private_dir)
    public_dir.mkdir(parents=True,exist_ok=True);private_dir.mkdir(parents=True,exist_ok=True)
    generator=torch.Generator().manual_seed(sd)
    history=[];updates=0;first=1;resume_path=private_dir/'resume.pt'
    if resume and resume_path.exists():
        previous=load_resume(resume_path,model,optimizer,generator,identity)
        history=previous['history'];updates=previous['optimizer_updates'];first=previous['epoch']+1
        if history and history[-1]['epoch']!=previous['epoch']:raise ValueError('Resume history does not match epoch')
    started=time.perf_counter()
    if str(config.device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    for epoch in range(first,config.max_epochs+1):
        if should_stop(history,variant,config):break
        epoch_start=time.perf_counter();reports=[]
        order=torch.randperm(len(train),generator=generator)
        for offset in range(0,len(train),config.effective_batch):
            batch=train.batch(order[offset:offset+config.effective_batch])
            report=effective_update(model,optimizer,batch,variant,epoch,config.microbatch,config.clip)
            reports.append(report);updates+=report['optimizer_steps']
        train_metrics,_,_=evaluate_source(model,train,config.evaluation_batch)
        val_metrics,predictions,per_battery=evaluate_source(model,val,config.evaluation_batch)
        score=val_metrics['metrics']['joint']['domain_macro_mape']
        if not math.isfinite(score):raise ValueError('Nonfinite source validation selection metric')
        previous_best=best_epoch(history,variant)
        eligible=variant!='H_FULL' or epoch>=31
        improved=eligible and (previous_best is None or score<previous_best['source_validation']['metrics']['joint']['domain_macro_mape'])
        row=dict(epoch=epoch,optimizer_updates=updates,training=_mean_update_reports(reports),
                 train=train_metrics,source_validation=val_metrics,
                 learning_rates=[group['lr'] for group in optimizer.param_groups],
                 seconds=time.perf_counter()-epoch_start,eligible_for_joint_selection=eligible,
                 selected_improvement=improved,peak_vram_allocated_bytes=int(torch.cuda.max_memory_allocated()) if str(config.device).startswith('cuda') else 0,
                 peak_vram_reserved_bytes=int(torch.cuda.max_memory_reserved()) if str(config.device).startswith('cuda') else 0)
        history.append(row)
        if epoch==40:
            _checkpoint(private_dir/'budget40.pt',model,identity,epoch,score,updates,'BUDGET40_DIAGNOSTIC_ONLY')
            write_json(public_dir/'BUDGET40.json',dict(epoch=40,weight_sha256=sha(private_dir/'budget40.pt'),
                      state_sha256=state_sha(model),source_validation_mape=score,selection_use=False))
        if improved:
            _checkpoint(private_dir/'selected.pt',model,identity,epoch,score,updates,'SOURCE_VALIDATION_SELECTED')
            archive=dict(ids=val.ids,domains=val.domains,**{f'{k}_queries_encoded':v for k,v in predictions.items()})
            for branch,values in per_battery.items():
                archive.update({f'{branch}_{key}':value for key,value in values.items() if key not in ('ids','domains')})
            np.savez_compressed(private_dir/'selected_source_val_predictions.npz',**archive)
            write_json(public_dir/'SELECTED.json',dict(status='SOURCE_SELECTED_INNER_UNSCORED',epoch=epoch,
                source_validation_mape=score,source_validation=val_metrics,execution_identity=identity,
                state_sha256=state_sha(model),weight_sha256=sha(private_dir/'selected.pt'),
                private_weight_path=str((private_dir/'selected.pt').resolve()),
                predictions_sha256=sha(private_dir/'selected_source_val_predictions.npz'),optimizer_updates=updates))
        # Resume is an epoch transaction: optimizer, both RNGs and patience history
        # are saved together. No model is silently restarted after interruption.
        save_resume(resume_path,model,optimizer,generator,epoch,updates,history,identity)
        write_json(public_dir/'HISTORY.json',public_history(history))
        write_json(public_dir/'RUN_STATE.json',dict(status='SOURCE_TRAINING',pid=os.getpid(),epoch=epoch,
                   optimizer_updates=updates,selected_epoch=best_epoch(history,variant)['epoch'] if best_epoch(history,variant) else None,
                   execution_identity=identity))
        print(json.dumps(dict(event='HCLD_SOURCE_EPOCH',variant=variant,seed=sd,task=identity.get('task'),
                              epoch=epoch,source_validation_mape=score,selected=improved,
                              optimizer_updates=updates,seconds=row['seconds']),allow_nan=False),flush=True)
    # The epoch-atomic resume already stores the full history during training.
    # Export its full JSON once, avoiding quadratic repeated disk serialization.
    write_json(private_dir/'history_full.json',history)
    chosen=best_epoch(history,variant)
    if chosen is None:raise RuntimeError('No checkpoint eligible for joint source selection')
    if model_factory is None:raise ValueError('Independent selected-model source replay factory is required')
    replay=model_factory().to(config.device)
    checkpoint=load_selected(private_dir/'selected.pt',replay,identity)
    replay_metrics,replay_predictions,_=evaluate_source(replay,val,config.evaluation_batch)
    replay_score=replay_metrics['metrics']['joint']['domain_macro_mape']
    with np.load(private_dir/'selected_source_val_predictions.npz',allow_pickle=False) as saved:
        differences={name:float(np.max(np.abs(queries-saved[name+'_queries_encoded']))) for name,queries in replay_predictions.items()}
    if abs(replay_score-checkpoint['source_validation_mape'])>1e-6 or any(value>1e-6 for value in differences.values()):
        raise RuntimeError('Independent selected-weight source replay failed')
    result=dict(status='SOURCE_COMPLETE_INNER_UNSCORED',execution_identity=identity,epochs_completed=history[-1]['epoch'],
                optimizer_updates=updates,selected_epoch=checkpoint['epoch'],source_validation_mape=replay_score,
                selected_weight_sha256=sha(private_dir/'selected.pt'),selected_state_sha256=checkpoint['state_sha256'],
                replay=dict(status='PASS',max_query_absolute_differences=differences,source_validation=replay_metrics),
                history_sha256=sha(public_dir/'HISTORY.json'),resume_sha256=sha(resume_path),
                full_private_history_sha256=sha(private_dir/'history_full.json'),
                budget40_present=(private_dir/'budget40.pt').exists(),
                elapsed_seconds_this_invocation=time.perf_counter()-started,
                all_epoch_seconds_including_resumed_history=sum(row['seconds'] for row in history),
                new_neural_fits=1,debug_fits=0,inner_evaluations=0,outer_evaluations=0)
    write_json(public_dir/'SOURCE_DONE.json',result)
    write_json(public_dir/'RUN_STATE.json',dict(status=result['status'],execution_identity=identity,
               epoch=history[-1]['epoch'],optimizer_updates=updates))
    return result


def configuration(execution,variant,device):
    training=execution.get('training',{})
    allowed={name:training[name] for name in TrainingConfig.__dataclass_fields__ if name in training}
    # Literature comparison preserves its declared official recommendation.
    if variant=='B_BMF':allowed.update(lr=1.5e-4,weight_decay=0.)
    allowed['device']=device
    config=TrainingConfig(**allowed)
    if config.max_epochs!=300 or config.minimum_epochs!=80 or config.patience!=40 or config.effective_batch!=32:
        raise ValueError('Formal P1 requires max300/min80/patience40/effective32')
    if config.microbatch<1 or config.microbatch>32 or config.evaluation_batch<1:
        raise ValueError('Invalid registered physical/evaluation batch')
    return config


def fit_source(task,variant,sd,device='cuda'):
    execution=require_execution_ready()
    task=task_key(task)
    if task not in [task_key(t) for t in TASKS] or variant not in VARIANTS or sd not in SEEDS:
        raise ValueError('Outside preregistered 56-cell P1 matrix')
    config=configuration(execution,variant,device)
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Registered CUDA device unavailable')
    cache=ROOT/'dataset/hcld_causal_v1'/task
    manifest=cache/'manifest.json'
    if not manifest.exists():raise RuntimeError('Missing per-task causal data manifest '+str(manifest))
    manifest_value=read_json(manifest)
    for split in ('train','val'):
        expected=manifest_value.get('files',{}).get(split,{}).get('sha256')
        if expected is None or expected!=sha(cache/(split+'.npz')):
            raise ValueError('Per-task manifest cache hash mismatch '+split)
    scaler=cache/'scaler.json'
    if not scaler.is_file() or manifest_value.get('scaler',{}).get('sha256')!=sha(scaler):
        raise ValueError('Source-only scaler identity mismatch')
    identity=dict(study='HCLD_P1_C_V1',task=task,variant=variant,seed=sd,
                  execution_lock_sha256=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json'),
                  data_contract_sha256=sha(REPORT/'DATA_CONTRACT.json'),task_manifest_sha256=sha(manifest),
                  train_cache_sha256=sha(cache/'train.npz'),val_cache_sha256=sha(cache/'val.npz'),
                  scaler_sha256=sha(scaler),cohort_identity_sha256=manifest_value.get('cohort_identity_sha256'),training=asdict(config))
    public=RESULTS/'P1'/task/variant/f'seed_{sd}'
    private=STATE/'P1'/task/variant/f'seed_{sd}'
    if (public/'SOURCE_DONE.json').exists():
        done=read_json(public/'SOURCE_DONE.json')
        if (done.get('status')!='SOURCE_COMPLETE_INNER_UNSCORED' or done.get('replay',{}).get('status')!='PASS'
                or done.get('execution_identity')!=identity or done.get('selected_weight_sha256')!=sha(private/'selected.pt')
                or done.get('history_sha256')!=sha(public/'HISTORY.json') or done.get('resume_sha256')!=sha(private/'resume.pt')
                or done.get('full_private_history_sha256')!=sha(private/'history_full.json')):
            raise RuntimeError('Completed source fit identity mismatch')
        return done
    seed(sd)
    train=SourceArrays(cache/'train.npz',device,config.cache_on_device)
    val=SourceArrays(cache/'val.npz',device,config.cache_on_device)
    if set(train.ids)&set(val.ids):raise ValueError('Source train/validation identity overlap')
    registered_task=next(item for item in TASKS if task_key(item)==task)
    forbidden={registered_task['outer_fold'],registered_task['inner_holdout']}
    if (set(train.domains)|set(val.domains))&forbidden:
        raise ValueError('Forbidden inner/outer domain found in source loader')
    for split,data,field in (('train',train,'source_train_domains'),('val',val,'source_validation_domains')):
        if sorted(set(data.domains.tolist()))!=sorted(manifest_value.get(field,[])):
            raise ValueError('Manifest source domain role mismatch '+split)
    model=build_model(variant,sd=sd).to(device)
    optimizer=torch.optim.AdamW(parameter_groups(model,config.weight_decay),lr=config.lr)
    from hcld_factory import initialization_identity
    audit=dict(total_parameters=sum(p.numel() for p in model.parameters()),
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               parameter_groups=[{key:value for key,value in group.items() if key!='params'} for group in optimizer.param_groups],
               source_train_batteries=len(train),source_validation_batteries=len(val),
               source_train_domains=sorted(set(train.domains.tolist())),source_validation_domains=sorted(set(val.domains.tolist())),
               training=asdict(config),execution_identity=identity,initialization_identity=initialization_identity(model))
    write_json(public/'FIT_REGISTRATION.json',audit)
    try:
        return fit_engine(model,optimizer,train,val,config,variant,sd,identity,public,private,lambda:build_model(variant,sd=sd))
    except BaseException as error:
        write_json(public/'INTERRUPTION.json',dict(exception_type=type(error).__name__,message=str(error),
                   execution_identity=identity,resume_available=(private/'resume.pt').exists(),
                   fit_failed_or_interrupted=True,inner_evaluations=0,outer_evaluations=0))
        raise


def status():
    selected=list(RESULTS.glob('P1/**/SELECTED.json'));source=list(RESULTS.glob('P1/**/SOURCE_DONE.json'))
    complete=list(RESULTS.glob('P1/**/DONE.json'))
    package=REPORT/'PACKAGE_COMPLETE_RECEIPT.json'
    if not package.exists():package=REPORT/'PACKAGE_RECEIPT.json'
    return dict(expected_P1_units=56,source_selected=len(selected),source_complete=len(source),inner_complete=len(complete),
                data_contract_present=(REPORT/'DATA_CONTRACT.json').exists(),execution_lock_present=(ROOT/'configs/HCLD_EXECUTION_LOCK.json').exists(),
                package_status=read_json(package)['status'] if package.exists() else 'NO_RECEIPT')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('status','check-readiness','source-one','source-matrix'))
    parser.add_argument('--task',choices=[task_key(t) for t in TASKS]);parser.add_argument('--variant',choices=VARIANTS)
    parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.action=='status':print(json.dumps(status()));return
    execution=require_execution_ready()
    if args.action=='check-readiness':print(json.dumps({'readiness':'PASS'}));return
    if args.action=='source-one':
        if args.task is None or args.variant is None or args.seed is None:parser.error('source-one requires --task --variant --seed')
        fit_source(args.task,args.variant,args.seed,args.device)
    else:
        if any(value is not None for value in (args.task,args.variant,args.seed)):parser.error('source-matrix always uses all 56 fixed cells')
        for task in TASKS:
            for sd in SEEDS:
                for variant in VARIANTS:
                    fit_source(task,variant,sd,args.device)
        write_json(RESULTS/'ALL_SOURCE_SELECTED.json',dict(status='ALL_56_SOURCE_FITS_COMPLETE_INNER_UNSCORED',
                   units=56,execution_lock_sha256=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json'),inner_evaluations=0,outer_evaluations=0))


if __name__=='__main__':main()
