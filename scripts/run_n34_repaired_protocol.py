"""Fail-closed, paired N34 P1/P2 runner; v4 supersedes invalid v1-v3.

CLI only changes resources/stage, never locked model/loss hyperparameters.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import _bootstrap
import run_n14_source_holdout_coordinates as n14
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n32_local_cycle_attribution as n32
from src.models.n34_info_dynamics import N34Model
from src.paper_bdtf.core import materialize_fold_corpus
OUT=ROOT/'results/n34_batch/V4_REPAIRED_PROTOCOL'
LOCKPATH=ROOT/'configs/N34_INFO_DYNAMICS_REPAIR_LOCK.json'
LOCK=json.loads(LOCKPATH.read_text(encoding='utf-8-sig')) if LOCKPATH.exists() else {}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jwrite(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=True)+'\n',encoding='utf-8')
def cwrite(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
def thash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def taskname(t): return f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}"
def bdev(b,d): return {k:v.to(d) if torch.is_tensor(v) else v for k,v in b.items()}
def corehash(base): return thash({k:v for k,v in base.state_dict().items() if k.startswith(('cycle_encoder.','position','history_blocks.','history_norm.'))})
def eval_once(model,loader,device,with_shuffle=False):
    model.eval(); rows=[]; pooled=[]; saved=[]; diags=[]
    with torch.no_grad():
        for raw in loader:
            b=bdev(raw,device); q,diag=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            if not torch.isfinite(q).all(): raise RuntimeError('nonfinite inference')
            full=n1a.interpolate_queries(q.float(),model.query_positions.float(),5000)
            rows.extend(n32.metric_rows_with_horizons(full.cpu().numpy(),b['target'].cpu().numpy(),b['target_mask'].cpu().numpy(),b['battery_id'],b['dataset']))
            diags.append(diag)
            if with_shuffle:
                pooled.append(model.encode(b['curves'],b['physical'],b['cycle_mask']).float().cpu()); saved.append(raw)
    result={'rows':rows,'metric':n32.metric_summary(rows),'diagnostics':diags}
    if with_shuffle:
        # One assessment: deterministic same-domain derangement of observable
        # representations; singleton domains are explicitly blocked.
        h=torch.cat(pooled); datasets=[str(x) for b in saved for x in b['dataset']]; donor=np.arange(len(datasets)); single=[]
        for name in sorted(set(datasets)):
            ids=np.flatnonzero(np.asarray(datasets)==name)
            if len(ids)<2: single.extend(ids.tolist())
            else: donor[ids]=np.roll(ids,1)
        sr=[]; offset=0
        for raw in saved:
            b=bdev(raw,device); n=len(raw['dataset'])
            with torch.no_grad():
                q=model.dynamics(h[donor[offset:offset+n]].to(device),model.gaps.to(device))+b['anchor_soh'].float()[:,None]
                full=n1a.interpolate_queries(q,model.query_positions,5000)
                rr=n32.metric_rows_with_horizons(full.cpu().numpy(),b['target'].cpu().numpy(),b['target_mask'].cpu().numpy(),b['battery_id'],b['dataset'])
            sr.extend(rr); offset+=n
        result['shuffle']={'status':'BLOCKED_SINGLETON' if single else 'COMPLETE','singleton_indices':single,'donor_sha256':hashlib.sha256(donor.tobytes()).hexdigest(),'rows':sr,'metric':None if single else n32.metric_summary(sr)}
    return result

def fit(task,cell,s,device,stage,epochs=None):
    run=OUT/stage/cell/taskname(task)/f'seed{s}'; man=run/'run_manifest.json'; expected=sha(LOCKPATH)
    if man.exists():
        old=json.loads(man.read_text(encoding='utf-8'))
        if old.get('status')=='COMPLETE' and old.get('lock_sha256')==expected: return old['summary_row']
        if old.get('status')=='COMPLETE': raise RuntimeError('stale completed manifest')
    start=time.time(); seed(s)
    materialize_fold_corpus(task['outer_fold'],ROOT/'cache/fold_corpora')
    data,tr,va,inner,corpus=n14.load_task(task); audit=n32.split_audit(task,data,tr,va,inner); stats=n1.fit_stats(data,tr)
    ds={k:n32.N32Dataset(data,v,stats,'N1A-V4_SOH_RAW') for k,v in [('train',tr),('val',va),('inner',inner)]}
    gen=torch.Generator().manual_seed(s)
    loaders={k:DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,generator=gen if k=='train' else None) for k,v in ds.items()}
    base=n7.build_base(device); initial=thash(base.state_dict()); common=corehash(base)
    rng=torch.get_rng_state(); crng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None
    model=N34Model(cell,base).to(device)
    # Branch construction must not alter shared dropout's random sequence.
    torch.set_rng_state(rng)
    if crng is not None: torch.cuda.set_rng_state_all(crng)
    total=sum(p.numel() for p in model.parameters()); manifest={'status':'RUNNING','cell':cell,'task':task,'seed':s,'lock_sha256':expected,'model_sha256':sha(ROOT/'src/models/n34_info_dynamics/model.py'),'runner_sha256':sha(__file__),'base_initial_hash':initial,'encoder_initial_hash':common,'split_audit':audit,'corpus_sha256':sha(corpus),'parameter_count_total':total,'started_at':start}
    jwrite(man,manifest)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); qi=torch.as_tensor(n6.QUERY_INDICES,dtype=torch.long,device=device)
    best=math.inf; state=None; bestep=-1; stale=0; hist=[]; orders=[]; active=set(); maxep=epochs or 40
    try:
        for ep in range(1,maxep+1):
            model.train(); losses=[]; auxes=[]; order=[]
            for raw in loaders['train']:
                b=bdev(raw,device); order.extend(raw['source_index'].tolist()); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    pred,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
                tq,mq=n1a.query_targets(b['target'],b['target_mask'],qi); weights=mq.float()
                main=((pred.float()-tq.float()).square()*weights).sum()/weights.sum().clamp_min(1)
                aux=main*0
                if cell in {'S5_SMOOTH_PLUS_RATE_LOSS','H3_DIRECT_PLUS_ODE_RATE'}:
                    full=n1a.interpolate_queries(pred.float(),model.query_positions.float(),5000)
                    mask=b['target_mask'].bool().clone(); mask[:,:100]=False
                    aux=model.auxiliary_loss(full,b['target'].float(),mask)
                elif cell=='D5_SIGNED_RECOVERY_NODE': aux=model.auxiliary_loss(pred,tq,mq)
                loss=main+aux
                if not torch.isfinite(loss): raise RuntimeError('nonfinite train loss')
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                if ep==1:
                    active.update(k for k,p in model.named_parameters() if p.grad is not None and bool(torch.isfinite(p.grad).all()))
                nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(opt); scaler.update(); losses.append(float(main.detach())); auxes.append(float(aux.detach()))
            orders.append({'epoch':ep,'source_order_sha256':hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest(),'sample_count':len(order)})
            vr=eval_once(model,loaders['val'],device); value=vr['metric']['dataset_macro_mape_percent']; hist.append({'epoch':ep,'prediction_loss':float(np.mean(losses)),'auxiliary_loss':float(np.mean(auxes)),'source_val_mape_percent':value})
            print(json.dumps({'stage':stage,'cell':cell,'task':taskname(task),'seed':s,'epoch':ep,'source_val_mape_percent':value}),flush=True)
            if value<best: best=value;bestep=ep;stale=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale+=1
                if stale>=10: break
        if state is None: raise RuntimeError('no selected state')
        model.load_state_dict(state); selected=thash(state); vr=eval_once(model,loaders['val'],device); ir=eval_once(model,loaders['inner'],device,cell=='D3_NONAUTONOMOUS_NODE')
        row={'cell':cell,'task':taskname(task),'seed':s,'status':'COMPLETE','source_val_mape_percent':vr['metric']['dataset_macro_mape_percent'],'inner_holdout_mape_percent':ir['metric']['dataset_macro_mape_percent'],'best_epoch':bestep,'epochs_ran':len(hist),'parameter_count_total':total,'parameter_count_active':sum(p.numel() for k,p in model.named_parameters() if k in active),'wall_time_seconds':time.time()-start,'nfe':getattr(getattr(model,'dynamics',None),'nfe',0),'base_initial_hash':initial,'encoder_initial_hash':common,'selected_state_hash':selected}
        cwrite(run/'training_history.csv',hist); cwrite(run/'training_order_hashes.csv',orders); cwrite(run/'source_validation_battery_metrics.csv',vr['rows']); cwrite(run/'inner_holdout_battery_metrics.csv',ir['rows']); jwrite(run/'source_validation_metrics.json',vr['metric']); jwrite(run/'inner_holdout_metrics.json',ir['metric'])
        manifest.update(status='COMPLETE',summary_row=row,selected_state_hash=selected,checkpoint_artifact_retained=False,finished_at=time.time(),active_parameter_names=sorted(active)); jwrite(man,manifest)
        if 'shuffle' in ir:
            sh=ir['shuffle']; dest=OUT/stage/'D7_SHUFFLED_STATE_NODE'/taskname(task)/f'seed{s}'
            sr=dict(row,cell='D7_SHUFFLED_STATE_NODE',status=sh['status'],inner_holdout_mape_percent=None if sh['metric'] is None else sh['metric']['dataset_macro_mape_percent'])
            jwrite(dest/'run_manifest.json',{'status':sh['status'],'summary_row':sr,'lock_sha256':expected,'selected_state_hash':selected,'donor_sha256':sh['donor_sha256'],'singleton_indices':sh['singleton_indices'],'protocol_role':'same_assessment_D3_selected_weights_no_refit'})
            cwrite(dest/'inner_holdout_battery_metrics.csv',sh['rows'])
        return row
    except Exception as e:
        manifest.update(status='FAILED',error=repr(e),finished_at=time.time()); jwrite(man,manifest); raise

def collect(stage):
    return [json.loads(p.read_text(encoding='utf-8'))['summary_row'] for p in (OUT/stage).glob('*/*/seed*/run_manifest.json') if json.loads(p.read_text(encoding='utf-8')).get('status')=='COMPLETE']
def compare(rows,cand,control):
    a={(r['task'],r['seed']):r for r in rows if r['cell']==cand}; b={(r['task'],r['seed']):r for r in rows if r['cell']==control}; keys=sorted(set(a)&set(b)); gs=[b[k]['inner_holdout_mape_percent']-a[k]['inner_holdout_mape_percent'] for k in keys]
    seedmeans=[np.mean([g for k,g in zip(keys,gs) if k[1]==s]) for s in sorted({k[1] for k in keys})]
    taskmeans=[np.mean([g for k,g in zip(keys,gs) if k[0]==t]) for t in sorted({k[0] for k in keys})]
    return {'candidate':cand,'control':control,'pairs':len(gs),'mean_gain_pp':float(np.mean(gs)) if gs else None,'positive_pairs':sum(g>0 for g in gs),'worst_gain_pp':float(min(gs)) if gs else None,'positive_seed_means':sum(g>0 for g in seedmeans),'positive_task_means':sum(g>0 for g in taskmeans)}
NECESSARY={'H1_DIRECT_PLUS_ODE':['H0_DIRECT_PLUS_SPLINE','H2_DIRECT_PLUS_TIME_INTEGRAL','S3_SPLINE17_CAPACITY_MATCHED'],'D3_NONAUTONOMOUS_NODE':['D1_TIME_ONLY_INTEGRAL','D6_DISCRETE_TRANSITION','D7_SHUFFLED_STATE_NODE','D2_AUTONOMOUS_NODE','S3_SPLINE17_CAPACITY_MATCHED'],'S2_SPLINE17':['S1_PARAM_MATCHED_DIRECT'],'S3_SPLINE17_CAPACITY_MATCHED':['S1_PARAM_MATCHED_DIRECT'],'D4_MONOTONE_LOSS_NODE':['D3_NONAUTONOMOUS_NODE'],'D5_SIGNED_RECOVERY_NODE':['D4_MONOTONE_LOSS_NODE'],'F2_FULL_RAW_SADT':['F0_SOH_ONLY','F1_EARLY_STATS','F3_CURVE_SHUFFLE','F5_RICH_FEATURES_MATCHED']}
def audit_and_select(rows):
    comparisons=[]; selected=[]
    for cand,ctrls in NECESSARY.items():
        base=compare(rows,cand,'S0_SADT_DIRECT'); controls=[compare(rows,cand,c) for c in ctrls]; comparisons.extend([base,*controls])
        if base['pairs']==4 and base['mean_gain_pp']>=.05 and base['positive_pairs']>=3 and base['worst_gain_pp']>=-.15 and all(c['pairs']==4 and c['mean_gain_pp']>=.03 and c['positive_pairs']>=3 for c in controls): selected.append(cand)
    cwrite(OUT/'P1_NECESSITY_COMPARISONS.csv',comparisons); jwrite(OUT/'P1_GATE_STATUS.json',{'selected_candidates':selected,'status':'GATE_PASS' if selected else 'NO_MECHANISM_PROMOTED'})
    return selected
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['p1','p2','all'],default='all'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--device',default='cuda'); ap.add_argument('--workers',type=int,default=0); ap.add_argument('--max-gpu-hours',type=float,default=24); args=ap.parse_args()
    if args.workers!=0: raise ValueError('locked num_workers=0')
    if sha(ROOT/'src/models/n34_info_dynamics/model.py')!=LOCK['model_sha256'] or sha(__file__)!=LOCK['runner_sha256']: raise RuntimeError('lock/code hash mismatch')
    torch.set_num_threads(4); device=torch.device(args.device); start=time.time(); budget=args.max_gpu_hours*3600
    if args.stage in {'p1','all'}:
        cells=['S0_SADT_DIRECT']+[c for c in LOCK['execution']['priority'] if c not in {'S0_SADT_DIRECT','F2_FULL_RAW_SADT','D7_SHUFFLED_STATE_NODE'}]
        for cell in cells:
            for task in LOCK['tasks']:
                if time.time()-start>budget: jwrite(OUT/'STATUS.json',{'status':'PARTIAL_BUDGET'}); return
                fit(task,cell,2024,device,'P1')
        for p in (OUT/'P1/S0_SADT_DIRECT').glob('*/seed*/run_manifest.json'):
            m=json.loads(p.read_text()); m['summary_row']=dict(m['summary_row'],cell='F2_FULL_RAW_SADT'); m['reuse']='EXACT_S0'; jwrite(OUT/'P1/F2_FULL_RAW_SADT'/p.parent.parent.name/p.parent.name/'run_manifest.json',m)
    rows=collect('P1'); cwrite(OUT/'ALL_P1_CELLS_4TASKS.csv',rows)
    if len(rows)!=96: jwrite(OUT/'STATUS.json',{'status':'PARTIAL','p1_rows':len(rows)}); return
    selected=audit_and_select(rows)
    if not selected: cwrite(OUT/'P2_MULTI_SEED_MATCHED.csv',[{'status':'NOT_OPEN_P1_GATE_FAIL'}]); jwrite(OUT/'STATUS.json',{'status':'COMPLETE','decision':'NO_MECHANISM_PROMOTED','p1_rows':96,'p2_rows':0}); return
    p2cells=['S0_SADT_DIRECT']
    for cand in selected[:6]:
        for c in [cand,*NECESSARY[cand]]:
            if c not in p2cells and c!='D7_SHUFFLED_STATE_NODE': p2cells.append(c)
    if len(p2cells)*8>64: raise RuntimeError('complete control groups exceed P2 budget; explicit priority decision needed')
    jwrite(OUT/'P2_LOCK.json',{'selected_candidates':selected,'cells':p2cells,'seeds':[42,3407],'planned_new_fits':len(p2cells)*8})
    if args.stage in {'p2','all'}:
        for s in [42,3407]:
            for cell in p2cells:
                for task in LOCK['tasks']:
                    if time.time()-start>budget: jwrite(OUT/'STATUS.json',{'status':'PARTIAL_BUDGET'}); return
                    fit(task,cell,s,device,'P2')
    allrows=rows+collect('P2'); cwrite(OUT/'P2_MULTI_SEED_MATCHED.csv',allrows)
    decisions=[]
    for cand in selected:
        b=compare(allrows,cand,'S0_SADT_DIRECT'); ctrl=[compare(allrows,cand,c) for c in NECESSARY[cand]]
        ok=b['pairs']==12 and b['mean_gain_pp']>=.05 and b['positive_pairs']>=9 and b['positive_seed_means']==3 and b['positive_task_means']==4 and b['worst_gain_pp']>=-.15 and all(c['pairs']==12 and c['mean_gain_pp']>=.03 and c['positive_pairs']>=9 for c in ctrl)
        decisions.append({'candidate':cand,'status':'CONFIRMED_SOURCE_INTERNAL' if ok else 'FAIL_CONFIRMATION','baseline':b,'controls':ctrl})
    jwrite(OUT/'P2_GATE_STATUS.json',decisions); jwrite(OUT/'STATUS.json',{'status':'COMPLETE','decision':'MECHANISM_SOURCE_INTERNAL_ONLY' if any(d['status']=='CONFIRMED_SOURCE_INTERNAL' for d in decisions) else 'NO_MECHANISM_PROMOTED','p1_rows':96,'p2_rows':len(collect('P2'))})
if __name__=='__main__': main()
