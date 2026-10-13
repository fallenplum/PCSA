"""Registered N35 pipeline. Fit failures are isolated, complete groups gate P2."""
from n35_common import *
import argparse,time,math,gc,subprocess,shutil
from torch.utils.data import DataLoader
from torch import nn
DATASETS={}
def get_data(task):
    key=taskname(task)
    if key not in DATASETS:
        # Keep a single task in RAM, reused across paired cells. Raw NPZ archive
        # objects can be released once tensors have been standardized.
        DATASETS.clear();n14.DATA_CACHE.clear();gc.collect()
        data,tr,va,inner,path,audit=load_task(task);stats=n1.fit_stats(data,tr)
        sets={k:CachedDataset(data,ix,stats) for k,ix in [('train',tr),('val',va),('inner',inner)]}
        DATASETS[key]=(sets,audit,sha(path),stats)
    return DATASETS[key]

def evaluate(model,loader,device):
    model.eval();rows=[]
    with torch.no_grad():
        for raw in loader:
            b=bdev(raw,device)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=False):
                q,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,model.cell))
            if not torch.isfinite(q).all():raise RuntimeError('nonfinite inference')
            full=n1a.interpolate_queries(q.float(),model.query_positions.float(),5000)
            mask=b['target_mask'].clone();mask[:,:100]=False
            rows.extend(n32.metric_rows_with_horizons(full.cpu().numpy(),b['target'].cpu().numpy(),mask.cpu().numpy(),b['battery_id'],b['dataset']))
    return rows,n32.metric_summary(rows)

def fit(task,cell,s,device,stage,lock):
    run=OUT/stage/cell/taskname(task)/f'seed{s}';mp=run/'manifest.json';expected=sha(LOCKPATH)
    if mp.exists():
        old=json.loads(mp.read_text())
        if old.get('lock_sha256')!=expected:raise RuntimeError('STALE_LOCK_ARTIFACT')
        if old['status'] in {'COMPLETE','REUSED','BLOCKED_SINGLETON_DONOR'}:
            if not all((run/f).exists() and sha(run/f)==s for f,s in old.get('artifact_sha256',{}).items()):raise RuntimeError('STALE_OR_INCOMPLETE_ARTIFACT')
            return old.get('summary_row')
        if old.get('inner_assessment_count',0):raise RuntimeError('BLOCKED_INTERRUPTED_INNER_ASSESSMENT_NO_REEVALUATION')
    sets,audit,corpus_sha,stats=get_data(task)
    if cell=='F9_DUAL_WRONG_BATTERY_RAW' and any(ds.singleton for ds in sets.values()):
        row={'cell':cell,'task':taskname(task),'seed':s,'status':'BLOCKED_SINGLETON_DONOR','singleton_counts':{k:len(v.singleton) for k,v in sets.items()}}
        jwrite(mp,{'status':row['status'],'summary_row':row,'lock_sha256':expected,'reason':'Cannot use another battery within dataset and split for singleton groups; no fallback to itself.'});return row
    for ds in sets.values():ds.include_donor=cell=='F9_DUAL_WRONG_BATTERY_RAW'
    started=time.time();model,initial,common=build(cell,s,device)
    gen=torch.Generator().manual_seed(s)
    loaders={k:DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,pin_memory=device.type=='cuda',generator=gen if k=='train' else None) for k,v in sets.items()}
    manifest={'status':'RUNNING','cell':cell,'task':task,'seed':s,'lock_sha256':expected,'base_initial_hash':initial,'shared_history_head_hash':common,'split_audit':audit,'corpus_sha256':corpus_sha,'started_at':started,'inner_assessment_count':0,'stats_sha256':hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(stats.items()))).hexdigest()}
    jwrite(mp,manifest);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    qi=torch.as_tensor(n6.QUERY_INDICES,dtype=torch.long,device=device);best=math.inf;state=None;bestep=0;stale=0;history=[];orders=[];active=set();nonzero=set()
    resume_path=ROOT/'.cache/n35_resume'/stage/cell/taskname(task)/f'seed{s}.pt'
    first_ep=1;prior_seconds=0
    if resume_path.exists():
        saved=torch.load(resume_path,map_location='cpu',weights_only=False)
        if saved['lock_sha256']!=expected:raise RuntimeError('STALE_RESUME')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        for v in opt.state.values():
            for k,t in v.items():
                if torch.is_tensor(t):v[k]=t.to(device)
        state=saved['best_state'];best=saved['best'];bestep=saved['bestep'];stale=saved['stale'];history=saved['history'];orders=saved['orders'];active=set(saved['active']);nonzero=set(saved['nonzero']);first_ep=saved['epoch']+1;prior_seconds=saved['wall_seconds']
        gen.set_state(saved['loader_rng']);torch.set_rng_state(saved['torch_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        for ep in range(first_ep,41):
            if stale>=10:break
            model.train();losses=[];order=[];epoch_start=time.time()
            for raw in loaders['train']:
                b=bdev(raw,device);order.extend(raw['source_index'].tolist());opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    pred,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell))
                tq,mq=n1a.query_targets(b['target'],b['target_mask'],qi);w=mq.float()
                loss=((pred.float()-tq.float()).square()*w).sum()/w.sum().clamp_min(1)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(opt)
                if ep==1:
                    for name,p in model.named_parameters():
                        if p.grad is not None:
                            active.add(name)
                            if p.grad.abs().sum()>0:nonzero.add(name)
                nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
            orders.append({'epoch':ep,'source_order_sha256':hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest(),'sample_count':len(order)})
            _,vm=evaluate(model,loaders['val'],device);value=vm['dataset_macro_mape_percent']
            history.append({'epoch':ep,'prediction_loss':float(np.mean(losses)),'source_val_mape_percent':value,'epoch_seconds':time.time()-epoch_start})
            cwrite(run/'training_history.csv',history);cwrite(run/'training_order_hashes.csv',orders)
            print(json.dumps({'stage':stage,'task':taskname(task),'cell':cell,'seed':s,'epoch':ep,'val':value,'seconds':history[-1]['epoch_seconds']}),flush=True)
            if value<best:best=value;bestep=ep;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale+=1
            resume_path.parent.mkdir(parents=True,exist_ok=True)
            temp=resume_path.with_suffix('.tmp')
            torch.save({'lock_sha256':expected,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'best_state':state,'best':best,'bestep':bestep,'stale':stale,'history':history,'orders':orders,'active':sorted(active),'nonzero':sorted(nonzero),'epoch':ep,'wall_seconds':prior_seconds+time.time()-started,'loader_rng':gen.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},temp);temp.replace(resume_path)
        if state is None:raise RuntimeError('no selected checkpoint')
        model.load_state_dict(state);vr,vm=evaluate(model,loaders['val'],device)
        # Mark access before one evaluation; failed/interrupted assessment is
        # never silently repeated under the same protocol.
        manifest['inner_assessment_count']=1;jwrite(mp,manifest)
        ir,im=evaluate(model,loaders['inner'],device)
        checkpoint=ROOT/'.cache/n35_states'/stage/cell/taskname(task)/f'seed{s}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':state,'lock_sha256':expected,'selected_state_hash':thash(state),'stats':stats},checkpoint)
        b=bdev(next(iter(loaders['val'])),device);model.eval()
        with torch.no_grad():
            # FLOPs counted for the actual exercised operator path, independently
            # of total parameter matching; no inference labels supplied.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell))
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.time()
            for _ in range(5):model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,cell))
            if device.type=='cuda':torch.cuda.synchronize()
            latency=(time.time()-start)/5/len(b['battery_id'])*1000
        row={'cell':cell,'task':taskname(task),'seed':s,'status':'COMPLETE','inner_holdout_mape_percent':im['dataset_macro_mape_percent'],'source_val_mape_percent':vm['dataset_macro_mape_percent'],'best_epoch':bestep,'epochs_ran':len(history),'total_params':sum(p.numel() for p in model.parameters()),'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'active_params':sum(p.numel() for k,p in model.named_parameters() if k in active),'nonzero_gradient_params':sum(p.numel() for k,p in model.named_parameters() if k in nonzero),'wall_time_seconds':prior_seconds+time.time()-started,'latency_ms_per_battery':latency,'profile_supported_flops_per_batch':sum(e.flops for e in prof.key_averages()),'flops_scope':'profiler-supported ops only; incomplete conv FLOPs possible','peak_vram_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,'nfe':0,'inner_battery_count':im['battery_count'],'selected_state_hash':thash(state)}
        cwrite(run/'metrics_by_battery.csv',ir);cwrite(run/'source_validation_metrics_by_battery.csv',vr);jwrite(run/'inner_metrics.json',im);jwrite(run/'source_validation_metrics.json',vm)
        horizon=[{'tau':tau,'mape_percent':im[f'tau{tau}_mape_percent'],'valid_batteries':im[f'tau{tau}_valid_battery_count']} for tau in (50,100,200,400)]
        cwrite(run/'metric_by_horizon.csv',horizon)
        manifest.update(status='COMPLETE',summary_row=row,finished_at=time.time(),checkpoint_sha256=sha(checkpoint),selected_state_hash=row['selected_state_hash'],checkpoint_path=str(checkpoint.relative_to(ROOT)),artifact_sha256={p.name:sha(p) for p in run.iterdir() if p.is_file() and p!=mp})
        jwrite(mp,manifest)
        if resume_path.exists():resume_path.unlink()
        return row
    except Exception as e:
        manifest.update(status='FAILED',error=repr(e),finished_at=time.time());jwrite(mp,manifest);raise
    finally:
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()

def collect(stage):
    return [m['summary_row'] for p in (OUT/stage).glob('*/*/seed*/manifest.json') if (m:=json.loads(p.read_text())).get('summary_row')]
def compare(rows,cand,control):
    a={(r['task'],r['seed']):r for r in rows if r['cell']==cand and r['status'] in {'COMPLETE','REUSED'}};b={(r['task'],r['seed']):r for r in rows if r['cell']==control and r['status'] in {'COMPLETE','REUSED'}}
    ks=sorted(set(a)&set(b));gs=np.array([b[k]['inner_holdout_mape_percent']-a[k]['inner_holdout_mape_percent'] for k in ks]);taskgs=[np.mean([g for k,g in zip(ks,gs) if k[0]==t]) for t in sorted({k[0] for k in ks})];seedgs=[np.mean([g for k,g in zip(ks,gs) if k[1]==s]) for s in sorted({k[1] for k in ks})]
    rng=np.random.default_rng(3407);ci=np.percentile(np.mean(rng.choice(taskgs,(2000,len(taskgs))),axis=1),[2.5,97.5]).tolist() if taskgs else [None,None]
    capacities=[abs(a[k]['active_params']-b[k]['active_params'])/max(b[k]['active_params'],1) for k in ks]
    return {'candidate':cand,'control':control,'pairs':len(gs),'mean_gain_pp':float(gs.mean()) if len(gs) else None,'positive_pairs':int((gs>0).sum()),'positive_tasks':sum(g>0 for g in taskgs),'positive_seed_means':sum(g>0 for g in seedgs),'worst_gain_pp':float(gs.min()) if len(gs) else None,'ci_low_pp':ci[0],'ci_high_pp':ci[1],'max_active_capacity_difference_fraction':max(capacities) if capacities else None,'gain_unit':'percentage_points'}
def gates(rows,stage):
    comparisons=[];decisions=[]
    p2=stage=='P2';expected=24 if p2 else 4
    for cand,controls in NECESSARY.items():
        base=compare(rows,cand,'B0_EXACT_SADT');cs=[compare(rows,cand,c) for c in controls];comparisons.extend([base,*cs])
        ok=base['pairs']==expected and base['mean_gain_pp']>=.05 and base['worst_gain_pp']>=-.15 and base['positive_tasks']>=(6 if p2 else 3)
        ok=ok and all(c['pairs']==expected and c['mean_gain_pp']>=.03 and c['positive_tasks']>=(6 if p2 else 3) and c['max_active_capacity_difference_fraction']<=.05 for c in cs)
        if p2:ok=ok and base['positive_seed_means']==3 and all(c['positive_seed_means']==3 and c['worst_gain_pp']>=-.15 for c in cs)
        if cand in {'F2_DUAL_TCN_GATED','F8_DUAL_CROSS_ATTENTION','F7_CYCLEPATCH_PLUS_LOCAL_TCN','B4_CYCLEPATCH_GLOBAL'}:
            # These cells lack all same-structure input/capacity controls under
            # the 26-cell matrix. Scores are descriptive, never mechanism proof.
            ok=False
        decisions.append({'candidate':cand,'status':'GATE_PASS' if ok else 'FAIL_OR_UNATTRIBUTABLE','baseline':base,'controls':cs})
    cwrite(OUT/stage/'paired_necessary_controls.csv',comparisons);selected=[d['candidate'] for d in decisions if d['status']=='GATE_PASS']
    jwrite(OUT/stage/'gate_status.json',{'selected':selected,'decisions':decisions,'status':'GATE_PASS' if selected else 'NO_NEW_MECHANISM_PROMOTED','bootstrap_scope':'exploratory task bootstrap; four tasks is weak statistical support'})
    return selected

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['p0','p1','p2','p3','all'],default='all');ap.add_argument('--resume',action='store_true');ap.add_argument('--max-gpu-hours',type=float,default=48);ap.add_argument('--device',default='cuda');ap.add_argument('--dry-run',action='store_true');ap.add_argument('--aggregate-only',action='store_true');ap.add_argument('--max-fits',type=int,default=100000);args=ap.parse_args()
    torch.set_num_threads(4);lock=json.loads(LOCKPATH.read_text());device=torch.device(args.device)
    for p,s in (lock['code_sha256']|lock['source_dependencies_sha256']).items():
        if sha(ROOT/p)!=s:raise RuntimeError(f'CODE_LOCK_MISMATCH {p}')
    if args.dry_run:print(json.dumps(lock,indent=2));return
    if args.stage in {'p0','all'}:
        from run_n35_p0 import run;run(lock)
    if not (OUT/'P0/COMPLETE.json').exists():raise RuntimeError('P0 incomplete')
    start=time.time();fits=0;errors=[]
    previous_seconds=sum(r.get('wall_time_seconds',0) for stage in ['P1','P2'] for r in collect(stage) if r['status']=='COMPLETE')
    cells=lock['priority']+[c for c in lock['primary_cells']+lock['supplementary_controls'] if c not in lock['priority']]
    def schedule(stage,tasks,seeds,cs):
        nonlocal fits
        for task in tasks:
            for s in seeds:
                for cell in cs:
                    old=OUT/stage/cell/taskname(task)/f'seed{s}/manifest.json'
                    if old.exists() and json.loads(old.read_text()).get('status') in {'COMPLETE','REUSED','BLOCKED_SINGLETON_DONOR'}:
                        fit(task,cell,s,device,stage,lock);continue
                    if stage=='P2' and s==2024 and task in lock['tasks']:
                        src=OUT/'P1'/cell/taskname(task)/f'seed{s}';source_manifest=json.loads((src/'manifest.json').read_text())
                        if source_manifest['status']=='COMPLETE':
                            dest=old.parent;dest.mkdir(parents=True,exist_ok=True)
                            for f in src.iterdir():
                                if f.is_file() and f.name!='manifest.json':shutil.copyfile(f,dest/f.name)
                            reused=dict(source_manifest,status='REUSED',reused_from=str(src.relative_to(ROOT)))
                            reused['summary_row']=dict(source_manifest['summary_row'],status='REUSED');jwrite(old,reused);continue
                    if fits>=args.max_fits or (previous_seconds+time.time()-start)/3600>=args.max_gpu_hours:return False
                    try:fit(task,cell,s,device,stage,lock)
                    except Exception as e:
                        errors.append({'task':taskname(task),'cell':cell,'seed':s,'error':repr(e)});cwrite(OUT/'FAILURES.csv',errors);print(json.dumps(errors[-1]),flush=True)
                    fits+=1
                    cwrite(OUT/stage/'all_cell_task_seed_metrics.csv',collect(stage))
        return True
    if args.stage in {'p1','all'} and not args.aggregate_only:
        if not schedule('P1',lock['tasks'],[2024],cells):
            jwrite(OUT/'STATUS.json',{'status':'PARTIAL_RESOURCE_BUDGET','completed_rows':len(collect('P1'))});return
    rows=collect('P1');cwrite(OUT/'P1/all_cell_task_seed_metrics.csv',rows)
    if len(rows)!=len(cells)*4 or any(r['status']=='FAILED' for r in rows):
        jwrite(OUT/'STATUS.json',{'status':'PARTIAL','completed_rows':len(rows),'failures':errors});return
    selected=gates(rows,'P1');p2cells=['B0_EXACT_SADT']
    for c in sorted(selected,key=lambda x:(not x.startswith('L3'),not x.startswith('F1'),x))[:4]:
        for v in [c,*NECESSARY[c]]:
            if v not in p2cells:p2cells.append(v)
    if selected and args.stage in {'p2','all'} and not args.aggregate_only:
        if not schedule('P2',lock['tasks']+lock['extra_p2_tasks'],[2024,42,3407],p2cells):
            jwrite(OUT/'STATUS.json',{'status':'PARTIAL_RESOURCE_BUDGET','p1_rows':len(rows),'p2_rows':len(collect('P2'))});return
        p2=collect('P2');cwrite(OUT/'P2/all_cell_task_seed_metrics.csv',p2);gates(p2,'P2')
    elif not selected:jwrite(OUT/'P2/gate_status.json',{'status':'NOT_OPEN_P1_GATE_FAIL','selected':[]})
    if args.stage in {'p3','all'}:
        from run_n35_p3 import run;run(lock,device)
    p2decision=json.loads((OUT/'P2/gate_status.json').read_text()) if (OUT/'P2/gate_status.json').exists() else {}
    status={'status':'COMPLETE' if (OUT/'P3/COMPLETE.json').exists() else 'P1_COMPLETE','p1_rows':len(rows),'primary_slots':104,'supplementary_slots':len(lock['supplementary_controls'])*4,'actual_new_fits':sum(r['status']=='COMPLETE' for r in rows+collect('P2')),'blocked_fits':sum(r['status'].startswith('BLOCKED') for r in rows),'p2_rows':len(collect('P2')),'decision':'NO_NEW_MECHANISM_PROMOTED' if not selected or not p2decision.get('selected') else 'P2_GATE_PASS','gpu_hours':sum(r.get('wall_time_seconds',0) for r in rows+collect('P2') if r['status']=='COMPLETE')/3600,'outer_test_evaluated':False}
    jwrite(OUT/'STATUS.json',status)
    from audit_n35 import run;run()
if __name__=='__main__':main()
