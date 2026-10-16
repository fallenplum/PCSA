"""N46 locked S screen: 32 core + 20 strong-reference neural fits, then stop."""
from __future__ import annotations
import argparse,copy,gc,hashlib,json,math,os,random,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import n46_common as c

def rng_state(generator):
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all(),'loader':generator.get_state()}

def restore_rng(state,generator):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda']);generator.set_state(state['loader'])

def atomic_torch(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');torch.save(obj,temp);temp.replace(path)

def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def parameter_groups(model,variant):
    if variant.startswith('FE_'):return list(model.mean_net.parameters()),list(model.basis_net.parameters())
    if variant=='SOH_MLP':return list(model.parameters()),[]
    return list(model.base.parameters()),list(model.head.parameters()) if model.head is not None else []

def optimize_losses(result,variant,target,mask):
    main=c.safe_masked_mse(result['mean'],target,mask)
    aux=result['prefix_loss'];base=main+(0. if variant in ('B0_SADT','SOH_MLP') else .1)*aux
    head=c.safe_masked_mse(result['queries'],target,mask)
    return base,head,main.detach(),aux.detach()

@torch.no_grad()
def measure_inference(model,variant,split):
    model.eval();timings=[]
    for batch_size in (1,32):
        b=split.batch(torch.arange(min(batch_size,len(split))))
        for _ in range(3):c.forward(model,variant,b)
        torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        samples=[]
        for _ in range(10):
            torch.cuda.synchronize();start=time.perf_counter();c.forward(model,variant,b);torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        timings.append({'batch_size':len(b['soh_prefix']),'warmup':3,'repeats':10,'precision':'FP32',
            'seconds_mean':float(np.mean(samples)),'seconds_std':float(np.std(samples)),
            'batteries_per_second':len(b['soh_prefix'])/float(np.mean(samples)),
            'prefix_forward_calls':3 if hasattr(model,'base') else 1,
            'resident_GPU_bytes_including_cached_inputs':baseline,
            'additional_peak_GPU_bytes':torch.cuda.max_memory_allocated()-baseline})
    return timings

@torch.no_grad()
def interventions(model,variant,split):
    """Fixed-weight diagnostics only; dataset labels never enter model.forward."""
    if not variant.startswith('P_'):return [],{}
    model.eval();rows=[];moved=0;total=0
    for start in range(0,len(split),32):
        ix=torch.arange(start,min(start+32,len(split)));b=split.batch(ix)
        result=c.forward(model,variant,b);out=result['output'];d=out.diagnostics
        ids=split.ids[start:start+len(ix)];domains=split.domains[start:start+len(ix)]
        phi=model.head.basis(d['pooled_100'],d['anchor_100'],100,out.query_positions)
        coeff=d['coefficients'];exchange=coeff.clone();groups={}
        for i,domain in enumerate(domains):
            group=(domain,int(math.floor(float(b['soh_prefix'][i,99]*.2+.8)/.01)))
            groups.setdefault(group,[]).append(i)
        for members in groups.values():
            members=sorted(members,key=lambda i:ids[i])
            if len(members)>1:
                exchange[members]=coeff[np.roll(members,1).tolist()];moved+=len(members)
        total+=len(ix)
        from src.models.n46_prefix_response.model import infer_coefficients
        valid=out.support_mask;v=valid.float();rho=model.head.rho.float()
        rr=rho[None]*v[:,:,None]*v[:,None,:]+torch.diag_embed(1-v)
        chol=torch.linalg.cholesky(rr);n=v.sum(1).clamp_min(1.)
        a=(chol@d['whitened_basis'])*n.sqrt()[:,None,None]
        perturb=torch.where(valid,torch.cos(torch.arange(12,device=a.device).float())[None]*.001,0.)
        cc,_=infer_coefficients(a,d['response_used']+perturb,valid,rho,.1,model.head.mode)
        qs={'gamma_zero_and_zero_response':out.mean_queries,
            'response_cosine_0.001_encoded':out.mean_queries+torch.tanh(model.head.gamma_raw)*torch.einsum('bqr,br->bq',phi,cc),
            'same_domain_SOH_bin_coeff_exchange':out.mean_queries+torch.tanh(model.head.gamma_raw)*torch.einsum('bqr,br->bq',phi,exchange)}
        for mode,q in qs.items():
            for row in c.metric_rows(q,b['target'],b['target_mask'],ids,domains):rows.append({'intervention':mode,**row})
    return rows,{'scope':'fixed selected weights, diagnostic only, not retraining or an independent replicate',
        'exchange_strata':'within evaluation batch, dataset and fixed 0.01 real-SOH100 bins',
        'response_perturbation':'0.001 encoded * cos(support_row_index), no tuning',
        'movable_batteries':moved,'total_batteries':total,'movable_fraction':moved/total if total else None,
        'dataset_identity_used_in_actual_forward':False}

def fit(task,variant,s=2024):
    lock=c.lock_check();name=c.taskname(task);run=c.OUT/'S'/variant/name/f'seed{s}'
    run.mkdir(parents=True,exist_ok=True);manifest_path=run/'run_manifest.json';locksha=c.sha(c.LOCK)
    if (run/'DONE.json').is_file():
        done=json.loads((run/'DONE.json').read_text(encoding='utf-8'))
        assert c.accepted_run_lock(lock,done['lock_sha256'],variant),'UNREGISTERED_COMPLETED_RUN_IDENTITY'
        prior_manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if done['lock_sha256']!=locksha:
            prior=lock['accepted_prior_locks'][done['lock_sha256']]
            prior_lock=json.loads((c.ROOT/prior['path']).read_text(encoding='utf-8'))
            assert prior_manifest['source_code_sha256']==prior_lock['source_sha256']
        for path,h in done['artifact_sha256'].items():assert c.sha(run/path)==h,(run,path)
        print(json.dumps({'reuse_completed':variant,'task':name}),flush=True);return
    sets,audit,corpus,stats=c.load_task(task);device=torch.device('cuda')
    c.verify_task_lock(task,sets,audit,corpus,stats,lock)
    for split in sets.values():split.to(device)
    model=c.build(variant,s,device);initial=c.thash(model.state_dict())
    base_params,head_params=parameter_groups(model,variant)
    assert not ({id(p) for p in base_params}&{id(p) for p in head_params})
    opt=torch.optim.AdamW(base_params,lr=3e-4,weight_decay=1e-4)
    head_opt=torch.optim.AdamW(head_params,lr=3e-4,weight_decay=1e-4) if head_params else None
    amp=variant not in ('SOH_MLP',) and not variant.startswith('FE_')
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    generator=torch.Generator().manual_seed(s)
    loader=DataLoader(torch.arange(len(sets['train'])),batch_size=32,shuffle=True,num_workers=0,generator=generator)
    qidx=torch.tensor(c.old.n6.QUERY_INDICES,device=device,dtype=torch.long)
    state_dir=c.STATE/'S'/variant/name/f'seed{s}';selected=state_dir/'selected.pt'
    budget40=state_dir/'budget40_selected.pt';resume=state_dir/'resume.pt'
    manifest={'status':'RUNNING','stage':'S','variant':variant,'task':task,'seed':s,'lock_sha256':locksha,
        'implementation_revision':lock['implementation_revision'],
        'parent_execution_lock_sha256':lock.get('parent_lock_sha256'),
        'source_code_sha256':lock['source_sha256'],'initial_state_sha':initial,
        'base_initial_state_sha':c.thash(model.base.state_dict()) if hasattr(model,'base') else initial,
        'total_parameters':sum(p.numel() for p in model.parameters()),
        'active_parameters':(690784+sum(p.numel() for p in head_params)) if hasattr(model,'base') else sum(p.numel() for p in model.parameters()),
        'inactive_parameters':116868 if hasattr(model,'base') else 0,
        'split_audit':audit,'corpus_sha256':c.sha(corpus),'source_stats':{k:v.tolist() for k,v in stats.items()},
        'started_at_unix':time.time(),'inner_used_for_training':False,'inner_used_for_selection':False,
        'outer_evaluation_permitted':False,'training_budget':{'maximum_epochs':300,'minimum_epochs':40,'patience':30},
        'base_amp':amp,'head_precision':'FP32','checkpoint_path':str(selected),'resume_history':[]}
    history=[];orders=[];first_epoch=1;best=math.inf;best_epoch=0;stale=0;best40=math.inf;elapsed=0.
    base_steps=0;head_steps=0;received_base=set();received_head=set()
    if resume.is_file():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        assert saved['lock_sha256']==locksha and saved['initial_state_sha']==initial
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer'])
        if head_opt:head_opt.load_state_dict(saved['head_optimizer'])
        scaler.load_state_dict(saved['scaler']);restore_rng(saved['rng'],generator)
        history=saved['history'];orders=saved['orders'];first_epoch=saved['epoch']+1
        best=saved['best'];best_epoch=saved['best_epoch'];stale=saved['stale'];best40=saved['best40'];elapsed=saved['elapsed']
        base_steps=saved['base_steps'];head_steps=saved['head_steps']
        received_base=set(saved['received_base']);received_head=set(saved['received_head'])
        manifest['resume_history']=saved.get('resume_history',[])+[{'from_epoch':saved['epoch'],'time_unix':time.time()}]
    c.jwrite(manifest_path,manifest);torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    trainable_base={id(p) for p in base_params};trainable_head={id(p) for p in head_params}
    try:
        for epoch in range(first_epoch,301):
            epoch_start=time.perf_counter();model.train();values=[];order=[];updates_before=base_steps
            for ix in loader:
                b=sets['train'].batch(ix);order.extend(b['source_index'].cpu().tolist())
                opt.zero_grad(set_to_none=True)
                if head_opt:head_opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=amp):result=c.forward(model,variant,b)
                target,mask=c.old.n1.query_targets(b['target'],b['target_mask'],qidx)
                base_loss,head_loss,main,aux=optimize_losses(result,variant,target,mask)
                assert bool(torch.isfinite(base_loss)) and bool(torch.isfinite(head_loss))
                scaler.scale(base_loss).backward();scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(base_params,1.,error_if_nonfinite=True)
                before=scaler.get_scale();scaler.step(opt);scaler.update()
                base_steps+=int(scaler.get_scale()>=before)
                if head_opt:
                    head_loss.backward();torch.nn.utils.clip_grad_norm_(head_params,1.,error_if_nonfinite=True);head_opt.step();head_steps+=1
                if epoch==1:
                    for pn,p in model.named_parameters():
                        if p.grad is not None:
                            if id(p) in trainable_base:received_base.add(pn)
                            if id(p) in trainable_head:received_head.add(pn)
                values.append(torch.stack((base_loss.detach(),head_loss.detach(),main,aux)))
            _,val,_,_,_=c.evaluate(model,variant,sets['val']);score=val['dataset_macro_mape_percent']
            assert score is not None and math.isfinite(score)
            means=torch.stack(values).mean(0).cpu().tolist()
            order_hash=hashlib.sha256(np.asarray(order,np.int64).tobytes()).hexdigest()
            base_hash=c.thash(model.base.state_dict()) if hasattr(model,'base') else c.thash(model.state_dict())
            row={'epoch':epoch,'base_loss':means[0],'head_loss':means[1],'prediction_mse':means[2],'prefix_mse':means[3],
                 'source_val_mape_percent':score,'learning_rate_base':opt.param_groups[0]['lr'],
                 'learning_rate_head':head_opt.param_groups[0]['lr'] if head_opt else 0.,'AMP_scale':scaler.get_scale(),
                 'base_updates':base_steps-updates_before,'base_updates_total':base_steps,'head_updates_total':head_steps,
                 'base_state_sha':base_hash,'epoch_seconds':time.perf_counter()-epoch_start}
            history.append(row);orders.append({'epoch':epoch,'source_order_sha256':order_hash,
                'loader_rng_sha256':hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()})
            improved=score<best
            if improved:best=score;best_epoch=epoch;stale=0
            else:stale+=1
            save40=epoch<=40 and score<best40
            if save40:best40=score
            snapshot={'epoch':epoch,'model':cpu_state(model),'optimizer':opt.state_dict(),
                      'head_optimizer':head_opt.state_dict() if head_opt else None,'scaler':scaler.state_dict(),
                      'rng':rng_state(generator),'lock_sha256':locksha,'initial_state_sha':initial,
                      'best':best,'best_epoch':best_epoch,'stale':stale,'best40':best40,
                      'history':history,'orders':orders,'elapsed':elapsed+time.perf_counter()-started,
                      'base_steps':base_steps,'head_steps':head_steps,'received_base':sorted(received_base),
                      'received_head':sorted(received_head),'resume_history':manifest['resume_history']}
            if improved:atomic_torch(selected,snapshot)
            if save40:atomic_torch(budget40,snapshot)
            atomic_torch(resume,snapshot)
            c.cwrite(run/'training_history.csv',history);c.cwrite(run/'train_order_hashes.csv',orders)
            if epoch==1 or epoch%10==0:
                print(json.dumps({'variant':variant,'task':name,'epoch':epoch,'source_val':score,'best':best,
                                  'best_epoch':best_epoch,'seconds':snapshot['elapsed']}),flush=True)
            if epoch>=40 and stale>=30:break
        training_seconds=elapsed+time.perf_counter()-started
        selected_state=torch.load(selected,map_location='cpu',weights_only=False);model.load_state_dict(selected_state['model'])
        selected_hash=c.thash(model.state_dict());file_sha=c.sha(selected)
        training_peak=torch.cuda.max_memory_allocated()
        role_summaries={}
        for role in ('train','val','inner'):
            rows,metric,diag,base_rows,queries=c.evaluate(model,variant,sets[role],collect=True)
            role_summaries[role]=metric
            prefix='source_validation' if role=='val' else role
            c.cwrite(run/f'{prefix}_per_battery.csv',rows);c.jwrite(run/f'{prefix}_summary.json',metric)
            c.cwrite(run/f'{role}_response_diagnostics.csv',diag)
            if role=='inner':c.cwrite(run/'selected_base_per_battery.csv',base_rows)
        c.cwrite(run/'inference_cost.csv',measure_inference(model,variant,sets['train']))
        intervention_rows,intervention_info=interventions(model,variant,sets['inner'])
        c.cwrite(run/'fixed_weight_interventions.csv',intervention_rows)
        c.jwrite(run/'fixed_weight_interventions.json',intervention_info)
        parameter_names=dict(model.named_parameters())
        c.jwrite(run/'PARAMETER_AUDIT.json',{'total':manifest['total_parameters'],'active':manifest['active_parameters'],
            'inactive':manifest['inactive_parameters'],'base_received_gradient_names':sorted(received_base),
            'head_received_gradient_names':sorted(received_head),
            'received_gradient_parameters':sum(parameter_names[n].numel() for n in received_base|received_head)})
        row={'variant':variant,'task':name,'seed':s,'inner_mape_percent':role_summaries['inner']['dataset_macro_mape_percent'],
             'source_val_mape_percent':best,'best_epoch':best_epoch,'epochs_completed':history[-1]['epoch'],
             'training_seconds':training_seconds,'total_parameters':manifest['total_parameters'],
             'active_parameters':manifest['active_parameters'],'initial_state_sha':initial,
             'selected_state_sha':selected_hash,'lock_sha256':locksha,'hit_maximum_epochs':history[-1]['epoch']==300,
             'budget40_source_val_best':best40,'selected_checkpoint_file_sha256':file_sha}
        manifest.update({'status':'COMPLETE','finished_at_unix':time.time(),'summary_row':row,
            'selected_state_sha':selected_hash,'selected_checkpoint_file_sha256':file_sha,
            'selected_epoch':best_epoch,'epochs_completed':history[-1]['epoch'],
            'peak_GPU_memory_bytes':training_peak,'training_seconds':training_seconds,
            'budget40_checkpoint_path':str(budget40),'budget40_checkpoint_file_sha256':c.sha(budget40),
            'inner_used_for_selection':False,'all_three_prefix_calls_in_training_cost':hasattr(model,'base')})
        c.jwrite(manifest_path,manifest)
        artifacts={p.name:c.sha(p) for p in run.iterdir() if p.is_file() and p.name not in ('DONE.json',)}
        c.jwrite(run/'DONE.json',{'status':'COMPLETE','lock_sha256':locksha,'artifact_sha256':artifacts,
            'selected_state_sha':selected_hash,'selected_checkpoint_file_sha256':file_sha,'checkpoint_path':str(selected)})
        resume.unlink();print(json.dumps({'completed':row}),flush=True)
    except BaseException as exc:
        manifest.update({'status':'FAILED','error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),
                         'last_completed_epoch':history[-1]['epoch'] if history else 0,'resume_available':resume.is_file()})
        c.jwrite(manifest_path,manifest);raise
    finally:
        del model,opt,head_opt;gc.collect();torch.cuda.empty_cache()

def ridge(task,s=2024):
    """Four deterministic alpha fits; select only on source validation."""
    lock=c.lock_check();name=c.taskname(task);run=c.OUT/'S'/'RIDGE'/name/f'seed{s}'
    if (run/'DONE.json').exists():return
    run.mkdir(parents=True,exist_ok=True);sets,audit,corpus,stats=c.load_task(task)
    c.verify_task_lock(task,sets,audit,corpus,stats,lock)
    x={k:v.tensors['physical'][:,:,0].cpu().numpy().astype(np.float64) for k,v in sets.items()}
    y=sets['train'].tensors['target'].cpu().numpy();m=sets['train'].tensors['target_mask'].cpu().numpy()
    anchor=sets['train'].tensors['soh_prefix'][:,99].cpu().numpy()
    qidx=c.old.n6.QUERY_INDICES;validation=[];models={}
    for alpha in (.1,1.,10.,100.):
        weights=np.zeros((101,128));counts=[]
        for j,t in enumerate(qidx):
            valid=m[:,t].astype(bool)&np.isfinite(y[:,t]);counts.append(int(valid.sum()))
            if valid.sum()<2:continue
            a=np.column_stack((x['train'][valid],np.ones(valid.sum())))
            penalty=np.eye(101)*alpha;penalty[-1,-1]=0.
            weights[:,j]=np.linalg.solve(a.T@a+penalty,a.T@(y[valid,t]-anchor[valid]))
        predictions={role:np.column_stack((features,np.ones(len(features))))@weights+
            sets[role].tensors['soh_prefix'][:,99,None].cpu().numpy() for role,features in x.items()}
        rows=c.metric_rows(torch.tensor(predictions['val'],dtype=torch.float32),sets['val'].tensors['target'],
            sets['val'].tensors['target_mask'],sets['val'].ids,sets['val'].domains)
        metric=c.summarize(rows);validation.append({'alpha':alpha,'source_val_mape_percent':metric['dataset_macro_mape_percent']})
        models[alpha]=(weights,predictions,counts)
    choice=min(validation,key=lambda r:r['source_val_mape_percent']);weights,predictions,counts=models[choice['alpha']]
    for role in ('val','inner'):
        rows=c.metric_rows(torch.tensor(predictions[role],dtype=torch.float32),sets[role].tensors['target'],
            sets[role].tensors['target_mask'],sets[role].ids,sets[role].domains)
        prefix='source_validation' if role=='val' else role
        c.cwrite(run/f'{prefix}_per_battery.csv',rows);c.jwrite(run/f'{prefix}_summary.json',c.summarize(rows))
    c.cwrite(run/'config_validation.csv',validation)
    c.jwrite(run/'run_manifest.json',{'status':'COMPLETE','stage':'S','variant':'RIDGE','task':task,'seed':s,
        'lock_sha256':c.sha(c.LOCK),'split_audit':audit,'selected_alpha':choice['alpha'],
        'selection':'source-validation only','fitted_coordinates_source_counts':counts,
        'unsupported_coordinate_prior':'SOH100','inner_used_for_selection':False,'deterministic_fits':4})
    c.jwrite(run/'DONE.json',{'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),
        'artifact_sha256':{p.name:c.sha(p) for p in run.iterdir() if p.name!='DONE.json' and p.is_file()}})
    print(json.dumps({'ridge_complete':name,'selected_alpha':choice['alpha']}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['screen','status','ridge'])
    parser.add_argument('--task',type=int,choices=range(4));parser.add_argument('--variant')
    a=parser.parse_args();design=c.contract()
    if a.action=='status':
        done=list((c.OUT/'S').glob('*/*/seed2024/DONE.json'));counts={}
        for p in done:counts[p.parents[2].name]=counts.get(p.parents[2].name,0)+1
        print(json.dumps({'completed':counts,'neural_fit_target':52,'core_fit_target':32,'ridge_config_fit_target':16}));return
    c.lock_check();assert torch.cuda.is_available(),'Locked run requires verified CUDA GPU'
    for ti,task in enumerate(design['screen']['tasks']):
        if a.task is not None and ti!=a.task:continue
        if a.action=='screen':
            variants=list(design['variants'])+['SOH_MLP','FE_R4_L0.001','FE_R4_L0.1','FE_R16_L0.001','FE_R16_L0.1']
            if a.variant:
                assert a.variant in variants;variants=[a.variant]
            for variant in variants:fit(task,variant)
        if not a.variant:ridge(task)
    if a.task is None and not a.variant:
        subprocess.check_call([sys.executable,str(c.ROOT/'scripts/finalize_n46.py')])

if __name__=='__main__':
    import sys
    main()
