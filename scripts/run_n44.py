"""Exact N40 optimization loop without disposable checkpoint files."""
from n44_common import *
import argparse,csv,math,time
from torch import nn

def fit(task,cell,s,stage,lock):
    device=torch.device('cuda');run=OUT/stage/cell/taskname(task)/f'seed{s}'
    mp=run/'manifest.json';expected=sha(LOCK)
    if mp.exists():
        prior_run=json.loads(mp.read_text())
        assert prior_run['lock_sha256']==expected
        if prior_run['status']=='COMPLETE':
            for f,h in prior_run['artifact_sha256'].items():assert sha(run/f)==h
            return prior_run['summary_row']
        raise RuntimeError('INCOMPLETE_RUN_REQUIRES_EXPLICIT_FAILURE_REVIEW')
    sets,audit,corpus_sha,stats=get_data(task)
    contract=lock['source_contracts'][taskname(task)]
    assert audit==contract['split_audit'] and corpus_sha==contract['corpus_sha256']
    assert metrics_prior.shash(stats)==contract['stats_sha256']
    model,initial,common=build(cell,s,device)
    generator=torch.Generator().manual_seed(s)
    loaders={k:DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,
        pin_memory=True,generator=generator if k=='train' else None) for k,v in sets.items()}
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    start=time.time();manifest={'status':'RUNNING','cell':cell,'task':task,'seed':s,
        'lock_sha256':expected,'base_initial_hash':initial,'shared_encoder_history_hash':common,
        'full_initial_hash':thash(model.state_dict()),'split_audit':audit,
        'corpus_sha256':corpus_sha,'stats_sha256':metrics_prior.shash(stats),
        'training_contract':lock['training'],'inner_assessment_count':0,
        'started_at':start,'source_code_sha256':lock['source_code_sha256'],
        'checkpoint_storage':'selected state held in RAM; no model or optimizer file saved'}
    jwrite(mp,manifest)
    qi=torch.as_tensor(prior.n6.QUERY_INDICES,dtype=torch.long,device=device)
    best=math.inf;state=None;bestep=stale=0;history=[];orders=[];active=set();nonzero=set();gradrows=[]
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for ep in range(1,41):
            if stale>=10:break
            model.train();losses=[];order=[];et=time.time()
            for raw in loaders['train']:
                b=bdev(raw,device);order.extend(raw['source_index'].tolist());opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    pred,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
                tq,mq=prior.n1a.query_targets(b['target'],b['target_mask'],qi);w=mq.float()
                loss=((pred.float()-tq.float()).square()*w).sum()/w.sum().clamp_min(1)
                if not torch.isfinite(loss):raise RuntimeError('NONFINITE_LOSS')
                scaler.scale(loss).backward();scaler.unscale_(opt)
                if ep<=3:
                    norms={}
                    for name,p in model.named_parameters():
                        if p.grad is not None:
                            active.add(name)
                            if p.grad.abs().sum()>0:nonzero.add(name)
                            group='encoder' if name.startswith('base.cycle_encoder') else 'history' if name.startswith('base.history') else 'decoder' if name.startswith('base.direct_head') else 'position_or_unused'
                            norms.setdefault(group,[]).append(float(p.grad.detach().float().square().sum()))
                    gradrows.extend({'epoch':ep,'batch':len(losses),'module':k,'gradient_l2':float(np.sqrt(sum(v)))} for k,v in norms.items())
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
            orders.append({'epoch':ep,'source_order_sha256':hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest(),'sample_count':len(order)})
            _,vm=evaluate(model,loaders['val'],device);value=vm['dataset_macro_mape_percent']
            history.append({'epoch':ep,'prediction_loss':float(np.mean(losses)),
                            'source_val_mape_percent':value,'epoch_seconds':time.time()-et})
            cwrite(run/'training_history.csv',history);cwrite(run/'training_order_hashes.csv',orders)
            if value<best:
                best,bestep,stale=value,ep,0
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            if ep==1 or ep%10==0:print(json.dumps({'cell':cell,'task':taskname(task),'seed':s,'epoch':ep,'val':value}),flush=True)
        assert state is not None
        model.load_state_dict(state)
        vr,vm=evaluate(model,loaders['val'],device,include_horizons=True)
        diagnostic=decoder_diagnostics(model,loaders['val'],device)
        manifest['inner_assessment_count']=1;jwrite(mp,manifest)
        ir,im=evaluate(model,loaders['inner'],device,include_horizons=True)
        row={'cell':cell,'task':taskname(task),'inner_domain':task['inner_holdout'],'seed':s,'status':'COMPLETE',
             'inner_holdout_mape_percent':im['dataset_macro_mape_percent'],'source_val_mape_percent':vm['dataset_macro_mape_percent'],
             'best_epoch':bestep,'epochs_ran':len(history),'total_params':sum(p.numel() for p in model.parameters()),
             'active_params':sum(p.numel() for k,p in model.named_parameters() if k in active),
             'nonzero_gradient_params':sum(p.numel() for k,p in model.named_parameters() if k in nonzero),
             'wall_time_seconds':time.time()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated(device),
             'inner_battery_count':im['battery_count'],'selected_state_hash':thash(state)}
        if cell=='C0' and stage=='reproduction':
            receipt=next(e for e in lock['reuse'] if e['cell']==cell and e['task']==taskname(task) and e['seed']==s)
            original=json.loads((ROOT/receipt['manifest']).read_text())['summary_row']
            assert row['selected_state_hash']==original['selected_state_hash'],'BASELINE_STATE_CHANGED'
            assert abs(row['inner_holdout_mape_percent']-original['inner_holdout_mape_percent'])<1e-8,'BASELINE_METRIC_CHANGED'
            manifest['reproduction']={'exact_selected_state':True,'reference':receipt['manifest'],
                'metric_difference':row['inner_holdout_mape_percent']-original['inner_holdout_mape_percent']}
        cwrite(run/'metrics_by_battery.csv',ir);cwrite(run/'source_validation_metrics_by_battery.csv',vr)
        cwrite(run/'module_gradient_norms.csv',gradrows)
        jwrite(run/'inner_metrics.json',im);jwrite(run/'source_validation_metrics.json',vm)
        jwrite(run/'selected_attention_diagnostics.json',diagnostic)
        manifest.update(status='COMPLETE',summary_row=row,finished_at=time.time(),selected_state_hash=thash(state),
                        active_parameter_names=sorted(active),nonzero_parameter_names=sorted(nonzero),
                        artifact_sha256={p.name:sha(p) for p in run.iterdir() if p.is_file() and p!=mp})
        jwrite(mp,manifest);print(json.dumps({'completed':row}),flush=True)
        return row
    except Exception as e:
        manifest.update(status='FAILED',error=repr(e),finished_at=time.time());jwrite(mp,manifest);raise
    finally:
        del model;gc.collect();torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['screen','confirmation','reproduction'],default='screen')
    args=p.parse_args();torch.set_num_threads(4)
    lock=json.loads(LOCK.read_text())
    for path,h in lock['source_code_sha256'].items():assert sha(ROOT/path)==h,('SOURCE_CHANGED',path)
    assert torch.cuda.is_available()
    if args.stage=='reproduction':fit(lock['tasks'][0],'C0',2024,args.stage,lock);return
    reproduction=json.loads((OUT/'reproduction/C0'/taskname(lock['tasks'][0])/'seed2024/manifest.json').read_text())
    assert reproduction['status']=='COMPLETE' and reproduction['reproduction']['exact_selected_state']
    assert reproduction['lock_sha256']==sha(LOCK)
    if args.stage=='confirmation':assert json.loads((OUT/'SCREEN_DECISION.json').read_text())['promote']
    tasks=lock['tasks'][:4] if args.stage=='screen' else lock['tasks']
    seeds=[2024] if args.stage=='screen' else lock['seeds']
    reuse={(e['task'],e['cell'],e['seed']):e for e in lock['reuse']};matrix=[]
    for index,task in enumerate(tasks):
        for s in seeds:
            for cell in LABELS:
                key=(taskname(task),cell,s)
                if key in reuse:
                    e=reuse[key];path=ROOT/e['manifest'];assert sha(path)==e['sha256']
                    m=json.loads(path.read_text());assert m['status']=='COMPLETE'
                    for f,h in m['artifact_sha256'].items():assert sha(path.parent/f)==h
                    row=dict(m['summary_row'],cell=cell,result_reused=True,manifest=e['manifest'])
                else:
                    stage='screen' if index<4 and s==2024 else args.stage
                    row=dict(fit(task,cell,s,stage,lock),result_reused=False,
                             manifest=(OUT/stage/cell/taskname(task)/f'seed{s}'/'manifest.json').relative_to(ROOT).as_posix())
                row.update(task_index=index,cell_label=LABELS[cell]);matrix.append(row)
                cwrite(OUT/f'{args.stage.upper()}_MATRIX.csv',matrix)
                jwrite(OUT/'STATUS.json',{'status':'RUNNING','stage':args.stage,'entries':len(matrix),'planned':len(tasks)*len(seeds)*len(LABELS),'latest':key})
    jwrite(OUT/'STATUS.json',{'status':'COMPLETE','stage':args.stage,'entries':len(matrix),'lock_sha256':sha(LOCK)})

if __name__=='__main__':main()
