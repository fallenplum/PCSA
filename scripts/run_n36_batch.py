"""Serial, resumable N36 forecaster training with complete control gates."""
from n36_common import *
import argparse,time,math,subprocess
from torch.utils.data import DataLoader
from torch import nn

def evaluate(model,loader,device,mean):
    model.eval();rows=[]
    with torch.no_grad():
        for raw in loader:
            b=bdev(raw,device)
            q,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,model.cell,mean))
            if not torch.isfinite(q).all():raise RuntimeError('NONFINITE_INFERENCE')
            full=n1a.interpolate_queries(q.float(),model.query_positions.float(),5000)
            mask=b['target_mask'].clone();mask[:,:100]=False
            r,_=metrics(full.cpu().numpy(),b['target'].cpu().numpy(),mask.cpu().numpy(),b['battery_id'],b['dataset']);rows.extend(r)
    return rows,n32.metric_summary(rows)

def pooled(reps,key,mask):
    z=reps[key];w=mask[:,:,None].to(z.dtype)
    return (z*w).sum(1)/w.sum(1).clamp_min(1) if z.ndim==3 else z

def regularizer(reps,b,kind):
    if kind=='NONE':return b['curves'].new_zeros(())
    zd=pooled(reps,'z_delta',b['cycle_mask']).float();zc=pooled(reps,'z_context',b['cycle_mask']).float()
    def norm(z):return (z-z.mean(0,keepdim=True))/z.std(0,unbiased=False,keepdim=True).clamp_min(.01)
    cross=(norm(zd).T@norm(zc)/max(len(zd),1)).square().mean()
    if kind=='R1':return .01*cross
    # Fixed parameter-free observable reconstruction, identical model forward.
    ref,delta=reference_change(b['curves'],b['cycle_mask'])
    w=b['cycle_mask'][:,:,None,None].float()
    target_delta=(delta*w).sum((1,3))/(w.sum((1,3)).clamp_min(1)*300)
    target_context=ref[:,0].mean(-1)
    reconstruction=(zd[:,:3]-target_delta).square().mean()+(zc[:,:3]-target_context).square().mean()
    return .01*cross+.01*reconstruction

def fit(task,cell,s,device,stage,lock,reg='NONE'):
    run=OUT/stage/cell/taskname(task)/f'seed{s}';mp=run/'manifest.json';expected=sha(LOCKPATH)
    if mp.exists():
        old=json.loads(mp.read_text())
        if old['lock_sha256']!=expected:raise RuntimeError('STALE_LOCK')
        if old['status'] in {'COMPLETE','REUSED','BLOCKED_SINGLETON_DONOR'}:
            for p,h in old.get('artifact_sha256',{}).items():assert sha(run/p)==h
            return old['summary_row']
        if old.get('inner_assessment_count',0):raise RuntimeError('INTERRUPTED_INNER_ASSESSMENT_NOT_REPEATABLE')
    sets,audit,corpus_sha,stats,mean=get_data(task)
    modelcell='A4' if stage=='P3b' else cell
    if modelcell in {'A5','A6','A15'} and any(ds.singleton for ds in sets.values()):
        row={'cell':cell,'task':taskname(task),'seed':s,'status':'BLOCKED_SINGLETON_DONOR',
             'singleton_counts':{k:len(v.singleton) for k,v in sets.items()}}
        jwrite(mp,{'status':row['status'],'summary_row':row,'lock_sha256':expected});return row
    for ds in sets.values():ds.include_donor=modelcell in {'A5','A6','A15'}
    start=time.time();model,initial,common=build(modelcell,s,device)
    generator=torch.Generator().manual_seed(s)
    loaders={k:DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,pin_memory=device.type=='cuda',generator=generator if k=='train' else None) for k,v in sets.items()}
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    optcontract={'lr':3e-4,'weight_decay':1e-4,'batch':32,'epochs':40,'patience':10,'clip':1.,'optimizer':'AdamW'}
    opthash=hashlib.sha256(json.dumps(optcontract,sort_keys=True).encode()).hexdigest()
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    manifest={'status':'RUNNING','cell':cell,'modelcell':modelcell,'regularizer':reg,'task':task,'seed':s,'lock_sha256':expected,
              'base_initial_hash':initial,'shared_history_head_hash':common,'full_initial_hash':thash(model.state_dict()),
              'optimizer_contract_sha256':opthash,'split_audit':audit,'corpus_sha256':corpus_sha,'stats_sha256':shash(stats),
              'inner_assessment_count':0,'started_at':start,'source_code_sha256':lock['source_code_sha256']}
    jwrite(mp,manifest)
    qi=torch.as_tensor(n6.QUERY_INDICES,dtype=torch.long,device=device)
    best=math.inf;state=None;bestep=0;stale=0;history=[];orders=[];active=set();nonzero=set();gradrows=[]
    resume=ROOT/'.cache/n36_resume'/stage/cell/taskname(task)/f'seed{s}.pt'
    first=1;priorseconds=0
    if resume.exists():
        save=torch.load(resume,map_location='cpu',weights_only=False);assert save['lock_sha256']==expected
        model.load_state_dict(save['model']);opt.load_state_dict(save['optimizer']);scaler.load_state_dict(save['scaler'])
        for v in opt.state.values():
            for k,t in v.items():
                if torch.is_tensor(t):v[k]=t.to(device)
        state=save['best_state'];best=save['best'];bestep=save['bestep'];stale=save['stale'];history=save['history'];orders=save['orders']
        active=set(save['active']);nonzero=set(save['nonzero']);gradrows=save['gradrows'];first=save['epoch']+1;priorseconds=save['wall_seconds']
        generator.set_state(save['loader_rng']);torch.set_rng_state(save['torch_rng']);np.random.set_state(save['numpy_rng']);random.setstate(save['python_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(save['cuda_rng'])
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        for ep in range(first,41):
            if stale>=10:break
            if priorseconds+time.time()-start>48*3600:raise RuntimeError('GPU_WALL_BUDGET_LIMIT')
            model.train();losses=[];rlosses=[];order=[];et=time.time()
            for raw in loaders['train']:
                b=bdev(raw,device);order.extend(raw['source_index'].tolist());opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    pred,reps=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,modelcell,mean))
                tq,mq=n1a.query_targets(b['target'],b['target_mask'],qi);w=mq.float()
                ploss=((pred.float()-tq.float()).square()*w).sum()/w.sum().clamp_min(1)
                rloss=regularizer(reps,b,reg);loss=ploss+rloss
                if not torch.isfinite(loss):raise RuntimeError('NONFINITE_LOSS')
                scaler.scale(loss).backward();scaler.unscale_(opt)
                if ep==1:
                    for name,p in model.named_parameters():
                        if p.grad is not None:
                            active.add(name)
                            if p.grad.abs().sum()>0:nonzero.add(name)
                    norms={}
                    for name,p in model.named_parameters():
                        if p.grad is not None:norms.setdefault(name.split('.')[0],[]).append(float(p.grad.detach().float().square().sum()))
                    gradrows.extend({'epoch':ep,'batch':len(losses),'module':k,'gradient_l2':float(np.sqrt(sum(v)))} for k,v in norms.items())
                nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();losses.append(float(ploss.detach()));rlosses.append(float(rloss.detach()))
            orders.append({'epoch':ep,'source_order_sha256':hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest(),'sample_count':len(order)})
            _,vm=evaluate(model,loaders['val'],device,mean);value=vm['dataset_macro_mape_percent']
            history.append({'epoch':ep,'prediction_loss':float(np.mean(losses)),'regularizer_loss':float(np.mean(rlosses)),
                            'source_val_mape_percent':value,'epoch_seconds':time.time()-et})
            cwrite(run/'training_history.csv',history);cwrite(run/'training_order_hashes.csv',orders)
            if value<best:best=value;bestep=ep;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            resume.parent.mkdir(parents=True,exist_ok=True);temp=resume.with_suffix('.tmp')
            torch.save({'lock_sha256':expected,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
                        'best_state':state,'best':best,'bestep':bestep,'stale':stale,'history':history,'orders':orders,'active':sorted(active),'nonzero':sorted(nonzero),'gradrows':gradrows,
                        'epoch':ep,'wall_seconds':priorseconds+time.time()-start,'loader_rng':generator.get_state(),'torch_rng':torch.get_rng_state(),
                        'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},temp);temp.replace(resume)
            if ep==1 or ep%10==0:print(json.dumps({'stage':stage,'cell':cell,'task':taskname(task),'seed':s,'epoch':ep,'val':value}),flush=True)
        if state is None:raise RuntimeError('NO_SELECTED_STATE')
        model.load_state_dict(state);vr,vm=evaluate(model,loaders['val'],device,mean)
        # Selected model file exists before the single final assessment.
        checkpoint=ROOT/'.cache/n36_states'/stage/cell/taskname(task)/f'seed{s}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':state,'lock_sha256':expected,'selected_state_hash':thash(state),'stats':stats,'mean_context':mean},checkpoint)
        manifest.update(inner_assessment_count=1,checkpoint_path=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint));jwrite(mp,manifest)
        ir,im=evaluate(model,loaders['inner'],device,mean)
        b=bdev(next(iter(loaders['val'])),device);model.eval()
        with torch.no_grad():
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,modelcell,mean))
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.time()
            for _ in range(5):model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,modelcell,mean))
            if device.type=='cuda':torch.cuda.synchronize()
            latency=(time.time()-t)/5/len(b['battery_id'])*1000
        row={'cell':cell,'task':taskname(task),'inner_domain':task['inner_holdout'],'seed':s,'status':'COMPLETE',
             'inner_holdout_mape_percent':im['dataset_macro_mape_percent'],'source_val_mape_percent':vm['dataset_macro_mape_percent'],
             'source_val_inner_gap_pp':im['dataset_macro_mape_percent']-vm['dataset_macro_mape_percent'],'best_epoch':bestep,'epochs_ran':len(history),
             'total_params':sum(p.numel() for p in model.parameters()),'active_params':sum(p.numel() for k,p in model.named_parameters() if k in active),
             'nonzero_gradient_params':sum(p.numel() for k,p in model.named_parameters() if k in nonzero),
             'wall_time_seconds':priorseconds+time.time()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
             'latency_ms_per_battery':latency,'profile_supported_flops_per_batch':sum(e.flops for e in prof.key_averages()),'flops_scope':'supported ops only, Conv/native attention possibly omitted',
             'inner_battery_count':im['battery_count'],'selected_state_hash':thash(state)}
        cwrite(run/'metrics_by_battery.csv',ir);cwrite(run/'source_validation_metrics_by_battery.csv',vr)
        cwrite(run/'module_gradient_norms.csv',gradrows);jwrite(run/'inner_metrics.json',im);jwrite(run/'source_validation_metrics.json',vm)
        cwrite(run/'metric_by_horizon.csv',[{'tau':tau,'target_index':99+tau,'mape_percent':im[f'tau{tau}_mape_percent'],'valid_batteries':im[f'tau{tau}_valid_battery_count'],'status':'LOW_SUPPORT' if im[f'tau{tau}_valid_battery_count']<5 else 'SUPPORTED'} for tau in (50,100,200,400)])
        manifest.update(status='COMPLETE',summary_row=row,finished_at=time.time(),selected_state_hash=thash(state),
                        artifact_sha256={p.name:sha(p) for p in run.iterdir() if p.is_file() and p!=mp})
        jwrite(mp,manifest)
        if resume.exists():resume.unlink()
        print(json.dumps({'completed':row}),flush=True);return row
    except Exception as e:
        manifest.update(status='FAILED',error=repr(e),finished_at=time.time());jwrite(mp,manifest);raise
    finally:
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()

def collect(stage):
    return [m['summary_row'] for p in (OUT/stage).glob('*/*/seed*/manifest.json') if (m:=json.loads(p.read_text())).get('summary_row')]

def compare(rows,cand,control):
    a={(r['task'],r['seed']):r for r in rows if r['cell']==cand and r['status'] in {'COMPLETE','REUSED'}}
    b={(r['task'],r['seed']):r for r in rows if r['cell']==control and r['status'] in {'COMPLETE','REUSED'}}
    pairs=sorted(set(a)&set(b));g=np.asarray([b[k]['inner_holdout_mape_percent']-a[k]['inner_holdout_mape_percent'] for k in pairs])
    domains=sorted({a[k]['inner_domain'] for k in pairs});dg=np.array([np.mean([v for k,v in zip(pairs,g) if a[k]['inner_domain']==d]) for d in domains])
    sg=[np.mean([v for k,v in zip(pairs,g) if k[1]==s]) for s in sorted({k[1] for k in pairs})]
    ci=np.percentile(np.random.default_rng(3407).choice(dg,(2000,len(dg))).mean(1),[2.5,97.5]).tolist() if len(dg) else [None,None]
    return {'candidate':cand,'control':control,'pairs':len(pairs),'mean_gain_pp':float(g.mean()) if len(g) else None,
            'positive_pairs':int((g>0).sum()),'positive_domains':int((dg>0).sum()),'positive_seed_means':sum(v>0 for v in sg),
            'worst_gain_pp':float(g.min()) if len(g) else None,'worst_domain_mean_pp':float(dg.min()) if len(dg) else None,
            'domain_bootstrap_ci_low_pp':ci[0],'domain_bootstrap_ci_high_pp':ci[1],
            'max_active_capacity_difference_fraction':max([abs(a[k]['active_params']-b[k]['active_params'])/max(b[k]['active_params'],1) for k in pairs],default=None)}

def gates(rows,stage,lock,complete_family):
    expected=4 if stage=='P2' else 18;positive=3 if stage=='P2' else 5
    comparisons=[compare(rows,ca,co) for ca in sorted({r['cell'] for r in rows}) for co in sorted({r['cell'] for r in rows}) if ca!=co]
    output=[]
    for h,definition in lock['necessity'].items():
        candidate=definition['candidate'];base=compare(rows,candidate,'A0');soh=compare(rows,candidate,'A1')
        controls=[compare(rows,a,b) for a,b in definition['paired']]
        structure=all(r['pairs']==expected for r in [base,soh,*controls])
        screen=base['pairs']==expected and base['mean_gain_pp']>=.05 and base['positive_domains']>=positive
        screen=screen and (base['worst_gain_pp'] if stage=='P2' else base['worst_domain_mean_pp'])>=-.15
        screen=screen and soh['pairs']==expected and (soh['worst_gain_pp'] if stage=='P2' else soh['worst_domain_mean_pp'])>=-.15
        if stage=='P3':screen=screen and base['positive_seed_means']==3
        ok=screen and structure and all(r['mean_gain_pp']>=.03 and r['positive_domains']>=(3 if stage=='P2' else 4) and r['max_active_capacity_difference_fraction']<=.05 for r in controls)
        if not complete_family:ok=False
        output.append({'hypothesis':h,'candidate':candidate,'screen_gain':screen,'all_controls_complete':structure,
                       'status':'MECHANISM_NECESSITY_PASS' if ok else 'NOT_ATTRIBUTABLE' if screen and not structure else 'FAIL',
                       'comparisons':controls,'baseline':base,'soh_only':soh,'gate_pass':ok})
    return {'stage':stage,'hypotheses':output,'selected':[r['candidate'] for r in output if r['gate_pass']][:2],
            'complete_registered_family':complete_family,'exposure':'previously exposed source-internal development'},comparisons

def verify_lock(lock):
    for p,h in lock['source_code_sha256'].items():assert sha(ROOT/p)==h,f'SOURCE_CHANGED {p}'
    evidence=json.loads((OUT/'P0/LOCK_COMMIT.json').read_text());assert evidence['lock_sha256']==sha(LOCKPATH)
    return evidence

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='all',choices=['all','p1','p2']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    lock=json.loads(LOCKPATH.read_text());verify_lock(lock);torch.set_num_threads(4)
    from run_n36_probes import run as probes
    probe=probes();full=probe['status']=='SUPPORTED_PROBE_SIGNAL'
    if args.stage=='p1':return
    cells=lock['p1_positive_cells'] if full else lock['p1_negative_minimum_cells']
    if not torch.cuda.is_available():jwrite(OUT/'STATUS.json',{'status':'BLOCKED_NO_GPU'});return
    device=torch.device('cuda');gpu_seconds=0
    jwrite(OUT/'EXECUTION_PLAN.json',{'probe_status':probe['status'],'p2_cells':cells,'p2_slots':len(cells)*4,'lock_sha256':sha(LOCKPATH),
                                    'skipped_cells':[c for c in CELLS if c not in cells],'stage':'P2_RUNNING'})
    for task in TASKS:
        # Complete all controls serially, no score-based early expansion.
        for cell in cells:
            result=fit(task,cell,2024,device,'P2',lock);gpu_seconds+=result.get('wall_time_seconds',0)
            if gpu_seconds/3600>48:raise RuntimeError('TOTAL_GPU_WALL_BUDGET_EXHAUSTED')
    rows=collect('P2');decision,paired=gates(rows,'P2',lock,full)
    cwrite(OUT/'P2/ALL_CELL_TASK_METRICS.csv',rows);cwrite(OUT/'P2/P2_PAIRED_COMPARISONS.csv',paired);jwrite(OUT/'P2/P2_GATE_STATUS.json',decision)
    repro=[]
    for task in TASKS:
        new=next(r for r in rows if r['cell']=='A0' and r['task']==taskname(task))
        old=json.loads((ROOT/'results/n35/P1/B0_EXACT_SADT'/taskname(task)/'seed2024/manifest.json').read_text())['summary_row']
        diff=abs(new['inner_holdout_mape_percent']-old['inner_holdout_mape_percent'])
        repro.append({'task':taskname(task),'historical_mape_percent':old['inner_holdout_mape_percent'],'new_mape_percent':new['inner_holdout_mape_percent'],
                      'absolute_difference_pp':diff,'gate_pass':diff<=lock['baseline_reproduction_tolerance_pp']})
    cwrite(OUT/'P2/BASELINE_REPRODUCTION.csv',repro)
    if not all(r['gate_pass'] for r in repro):raise RuntimeError('EXACT_BASELINE_REPRODUCTION_FAILED')
    if decision['selected'] and args.stage=='all':
        required=set(lock['p3_common_cells'])|set(decision['selected'])
        for item in decision['hypotheses']:
            if item['gate_pass']:
                required|={c for pair in lock['necessity'][item['hypothesis']]['paired'] for c in pair}
        jwrite(OUT/'P3/EXECUTION_PLAN.json',{'cells':sorted(required),'total_slots':18*len(required),'max_new_slots':14*len(required)})
        for task in P3TASKS:
            for s in lock['seeds']:
                for cell in sorted(required):
                    oldmp=OUT/'P2'/cell/taskname(task)/f'seed{s}/manifest.json';newmp=OUT/'P3'/cell/taskname(task)/f'seed{s}/manifest.json'
                    if oldmp.exists():
                        old=json.loads(oldmp.read_text());assert old['status']=='COMPLETE'
                        row={**old['summary_row'],'status':'REUSED'}
                        jwrite(newmp,{**old,'status':'REUSED','summary_row':row,'reused_from':str(oldmp.relative_to(ROOT)),
                                      'artifact_sha256':{},'reused_source_manifest_sha256':sha(oldmp)})
                    else:
                        r=fit(task,cell,s,device,'P3',lock);gpu_seconds+=r.get('wall_time_seconds',0)
                    if gpu_seconds/3600>48:raise RuntimeError('TOTAL_GPU_WALL_BUDGET_EXHAUSTED')
        p3rows=collect('P3');p3decision,p3paired=gates(p3rows,'P3',lock,True)
        cwrite(OUT/'P3/PAIRED_6DOMAIN_3SEED.csv',p3rows);cwrite(OUT/'P3/P3_PAIRED_COMPARISONS.csv',p3paired);jwrite(OUT/'P3/P3_GATE_STATUS.json',p3decision)
        h3=next(r for r in p3decision['hypotheses'] if r['hypothesis']=='H3')['gate_pass']
        if h3 and full:
            for task in P3TASKS:
                for s in lock['seeds']:
                    for reg in ['R1','R2']:
                        r=fit(task,reg,s,device,'P3b',lock,reg);gpu_seconds+=r.get('wall_time_seconds',0)
            jwrite(OUT/'P3b/STATUS.json',{'status':'COMPLETE','new_fits':36,'R0':'REUSED_A4_P3','MI':'BLOCKED_ESTIMATOR_UNRELIABLE'})
        else:jwrite(OUT/'P3b/STATUS.json',{'status':'NOT_OPEN_NO_COMPLEMENTARITY','new_fits':0})
    else:
        jwrite(OUT/'P3/P3_GATE_STATUS.json',{'status':'NOT_OPEN_NO_NECESSITY_PASS','new_fits':0,'selected':[]})
        jwrite(OUT/'P3b/STATUS.json',{'status':'NOT_OPEN_NO_COMPLEMENTARITY','new_fits':0})
    status={'status':'FORECAST_STAGES_COMPLETE_P4_PENDING','p0':'PASS','p1_fits':probe['fit_count'],'p2_slots':len(cells)*4,
            'p2_new_fits':sum(r['status']=='COMPLETE' for r in rows),'p2_blocked':sum(r['status'].startswith('BLOCKED') for r in rows),
            'p2_skipped_cells':[c for c in CELLS if c not in cells],'p3_new_fits':sum(r['status']=='COMPLETE' for r in collect('P3')),
            'p3_reused':sum(r['status']=='REUSED' for r in collect('P3')),'p3b_new_fits':sum(r['status']=='COMPLETE' for r in collect('P3b')),
            'gpu_run_wall_hours':gpu_seconds/3600,'outer_test_evaluated':False}
    jwrite(OUT/'STATUS.json',status);print(json.dumps(status),flush=True)
    if args.stage=='all':
        from run_n36_mechanism_audit import run as diagnostics
        diagnostics()
        from finalize_n36 import run as finalize
        finalize()
        from audit_n36_delivery import run as audit
        audit()
if __name__=='__main__':main()
