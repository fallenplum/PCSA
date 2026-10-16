"""Run the preregistered Gate A. All neural optimization restores an existing M4 state."""
import argparse,csv,gc,hashlib,json,time
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
import n44b_common as c
from n45_retrieval import Bank,pack,groups,digest,ridge,blend

OUT=c.ROOT/'results/n45';LOCK=c.ROOT/'configs/N45_RETRIEVAL_LOCK.json'
SEGMENTS=[('full',100,5000),('101_200',100,200),('201_500',200,500),('501_1000',500,1000),('1001_plus',1000,5000)]

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def check_lock():
    lock=json.loads(LOCK.read_text());assert c.sha(c.ROOT/'report/n45/PROTOCOL.md')==lock['protocol_sha256']
    for p,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/p)==h,('SOURCE_CHANGED',p)
    return lock

def intervals(mask):
    mm=np.r_[False,np.asarray(mask,bool),False];edges=np.flatnonzero(mm[1:]!=mm[:-1])
    return json.dumps([[int(a+1),int(b)] for a,b in edges.reshape(-1,2)],separators=(',',':'))

def prepare(task):
    lock=check_lock();run=OUT/c.taskname(task);run.mkdir(parents=True,exist_ok=True)
    assert not (run/'SOURCE_BANK_RECEIPT.json').exists(),'SOURCE_PREP_ALREADY_EXISTS'
    sets,audit,corpus,stats=c.get_data(task)
    # Only source-train target/mask is handed to Bank; other packs are prefix-only here.
    packs={k:pack(ds,stats,labels=k=='train') for k,ds in sets.items()};gg=groups(packs)
    source=packs['train'];bank=Bank(source,gg['train']);loo=bank.query(source,gg['train'])
    coverage=(loo['valid']&source['mask']).sum(1)/source['mask'].sum(1)
    threshold=max(.8,float(np.quantile(coverage,.1)))
    bankrows=[]
    for j,i in enumerate(bank.keep):
        bankrows.append({'bank_index':j,'battery_id':str(bank.ids[j]),'domain_for_reporting':str(bank.domains[j]),
            'equivalence_group':str(bank.group[j]),'prefix_sha256':source['fingerprint'][i],
            'key_sha256':digest(bank.soh[j]),'value_valid_only_sha256':digest(bank.value[j,bank.mask[j]]),
            'mask_sha256':digest(bank.mask[j]),'valid_future_points':int(bank.mask[j].sum()),
            'valid_future_intervals_cycles':intervals(bank.mask[j]),'permuted_value_battery':str(bank.ids[bank.permutation[j]])})
    c.cwrite(run/'SOURCE_BANK_IDS_MASK_AUDIT.csv',bankrows)
    c.cwrite(run/'PREFIX_EQUIVALENCE_GROUPS.csv',[{'split':k,'battery_id':p['ids'][i],'canonical_id':p['canonical_id'][i],
        'prefix_sha256':p['fingerprint'][i],'group':gg[k][i]} for k,p in packs.items() for i in range(len(p['ids']))])
    c.cwrite(run/'SOURCE_LOO_COVERAGE.csv',[{'battery_id':bid,'coverage':float(v),'eligible_count':int((bank.group!=g).sum()),
        'same_group_candidates_selected':int(np.sum(bank.group[loo['ix'][i]]==g))} for i,(bid,v,g) in enumerate(zip(source['ids'],coverage,gg['train']))])
    assert not np.any(bank.group[loo['ix']]==np.asarray(gg['train'])[:,None])
    source_h=[]
    for h in range(100,5000):source_h.append({'cycle':h+1,'source_label_count':int(bank.mask[:,h].sum()),
        'source_query_label_count':int(source['mask'][:,h].sum()),'source_LOO_supported_queries':int((loo['valid'][:,h]&source['mask'][:,h]).sum())})
    c.cwrite(run/'SOURCE_HORIZON_SUPPORT.csv',source_h)
    receipt={'status':'SOURCE_PREPARED','task':task,'lock_sha256':c.sha(LOCK),'split_audit':audit,
        'corpus_sha256':corpus,'stats_sha256':c.metrics_prior.shash(stats),'bank_source_count':len(bank.ids),
        'original_source_count':len(source['ids']),'source_domains':dict(Counter(source['domains'])),
        'support_coverage_threshold':threshold,'source_LOO_coverage_q10':float(np.quantile(coverage,.1)),
        'source_LOO_coverage_mean':float(coverage.mean()),'key_feature_mean':bank.mean.tolist(),'key_feature_std':bank.std.tolist(),
        'future_or_mask_from_val_inner_used_for_bank_or_threshold':False,'OS_level_unread_claim':False,
        'identity_limit':'Normalized filename aliases and exact full-prefix equivalence; hidden physical aliases without serial metadata cannot be certified.',
        'prepared_before_N45_internal_metrics':True,
        'artifact_sha256':{p.name:c.sha(p) for p in run.glob('*.csv')}}
    c.jwrite(run/'SOURCE_BANK_RECEIPT.json',receipt)
    print(json.dumps({'prepared':c.taskname(task),'bank':len(bank.ids),'coverage_threshold':threshold}),flush=True)

def replay_m4(task,sets,run):
    origin=c.OUT/'diagnostic/M4'/c.taskname(task)/'seed2024';original=json.loads((origin/'manifest.json').read_text());row=original['summary_row']
    device=c.torch.device('cuda');model,initial=c.build('M4',2024,device)
    assert initial==original['native_initial_hash'] and c.thash(model.state_dict())==original['full_initial_hash']
    generator=c.torch.Generator().manual_seed(2024)
    loaders={k:c.DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,pin_memory=True,
        generator=generator if k=='train' else None) for k,v in sets.items()}
    optimizer=c.torch.optim.AdamW(model.parameters(),lr=1.5e-4,weight_decay=0.)
    scaler=c.torch.amp.GradScaler('cuda');expected=read(origin/'training_history.csv');orders=read(origin/'training_order_hashes.csv')
    history=[];start=time.time()
    for epoch in range(1,int(row['best_epoch'])+1):
        model.train();order=[];losses=[];seconds=time.time()
        for raw in loaders['train']:
            b=c.bdev(raw,device);order.extend(raw['source_index'].tolist());optimizer.zero_grad(set_to_none=True)
            mask=b['target_mask'].clone();mask[:,:100]=0
            with c.torch.autocast('cuda',dtype=c.torch.float16):
                pred,aux=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],target=b['target'],target_mask=mask)
            w=mask.float();prediction=((pred.float()-b['target'].float()).square()*w).sum()/w.sum().clamp_min(1)
            loss=prediction+100*aux['recovery']+10*aux['alignment'];assert c.torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(optimizer);c.torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer);scaler.update();losses.append(float(prediction.detach()))
        _,vm=c.evaluate_dense(model,loaders['val'],device)
        order_hash=hashlib.sha256(np.asarray(order,np.int64).tobytes()).hexdigest()
        assert order_hash==orders[epoch-1]['source_order_sha256']
        delta=vm['dataset_macro_mape_percent']-float(expected[epoch-1]['source_val_mape_percent']);assert abs(delta)<1e-9
        history.append({'epoch':epoch,'prediction_mse':float(np.mean(losses)),'source_val_mape_percent':vm['dataset_macro_mape_percent'],
            'original_val_delta_pp':delta,'training_order_sha256':order_hash,'epoch_seconds':time.time()-seconds})
        c.cwrite(run/'M4_REPLAY_HISTORY.csv',history)
        if epoch==1 or epoch%25==0:print(json.dumps({'replay':'M4','task':c.taskname(task),'epoch':epoch,'selected':row['best_epoch'],'seconds':time.time()-start}),flush=True)
    selected=c.thash(model.state_dict());assert selected==original['selected_state_hash'],'REPLAY_MISMATCH_STOP'
    receipt={'status':'MATCH','original_manifest_sha256':c.sha(origin/'manifest.json'),'selected_hash':selected,
        'selected_epoch':row['best_epoch'],'source_val_max_abs_delta_pp':max(abs(r['original_val_delta_pp']) for r in history),
        'total_parameters':sum(p.numel() for p in model.parameters()),'replay_seconds':time.time()-start,'new_model_selection':False}
    c.jwrite(run/'M4_REPLAY_VERIFICATION.json',receipt)
    del optimizer,scaler;model.eval();output={}
    for split in ('val','inner'):
        predictions=[]
        with c.torch.no_grad():
            for raw in loaders[split]:
                b=c.bdev(raw,device);p,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh']);predictions.append(p.cpu().numpy())
        encoded=np.concatenate(predictions);encoded_target=np.stack([r['target'].numpy() for r in sets[split].rows]);mask=np.stack([r['target_mask'].numpy() for r in sets[split].rows]);mask[:,:100]=False
        rr,_=c.metrics_prior.metrics(encoded,encoded_target,mask,[r['battery_id'] for r in sets[split].rows],[r['dataset'] for r in sets[split].rows])
        prior=read(origin/('metrics_by_battery.csv' if split=='inner' else 'source_validation_metrics_by_battery.csv'))
        lookup={r['battery_id']:float(r['mape_percent']) for r in prior}
        assert max(abs(r['mape_percent']-lookup[r['battery_id']]) for r in rr)<1e-7
        c.cwrite(run/(split.upper()+'_M4_FORMAL_METRICS.csv'),rr)
        output[split]=encoded.astype(np.float64)*.2+.8
    assert c.thash(model.state_dict())==selected
    del model;gc.collect();c.torch.cuda.empty_cache()
    return output

def metrics(p,pred,valid=None):
    mask=p['mask']&(p['target']>.01)
    if valid is not None:mask=mask&valid
    rows=[]
    for i,bid in enumerate(p['ids']):
        for name,a,b in SEGMENTS:
            m=mask[i,a:b];n=int(m.sum());error=pred[i,a:b][m]-p['target'][i,a:b][m]
            rows.append({'battery_id':bid,'dataset':p['domains'][i],'segment':name,'n_points':n,
                'mape_percent':float(np.mean(abs(error)/p['target'][i,a:b][m])*100) if n else None,
                'mae_soh':float(np.mean(abs(error))) if n else None,'bias_soh_pp':float(error.mean()*100) if n else None,
                'coverage':n/max(1,int(p['mask'][i,a:b].sum()))})
    return rows

def evaluate(task):
    lock=check_lock();run=OUT/c.taskname(task)
    if (run/'DONE.json').exists():
        done=json.loads((run/'DONE.json').read_text())
        for p,h in done['artifact_sha256'].items():assert c.sha(run/p)==h
        return
    source_receipt=json.loads((run/'SOURCE_BANK_RECEIPT.json').read_text())
    assert source_receipt['lock_sha256'] in (c.sha(LOCK),lock.get('source_preparation_lock_sha256'))
    for p,h in source_receipt['artifact_sha256'].items():assert c.sha(run/p)==h
    sets,audit,corpus,stats=c.get_data(task)
    assert corpus==source_receipt['corpus_sha256'] and audit==source_receipt['split_audit'] and c.metrics_prior.shash(stats)==source_receipt['stats_sha256']
    prefix={k:pack(ds,stats,labels=k=='train') for k,ds in sets.items()};gg=groups(prefix)
    source=prefix['train'];bank=Bank(source,gg['train']);start=time.time()
    assert digest(bank.mask)==digest(Bank(source,gg['train']).mask)
    base=replay_m4(task,sets,run)
    allmetrics=[];horizons=[];candidates=[];supports=[];summaries=[];paired=[];correlations=[];usage=[];ridge_receipts=[]
    for split in ('val','inner'):
        p=pack(sets[split],stats,labels=True);ret=bank.query(prefix[split],gg[split]);wrong=bank.query(prefix[split],gg[split],permuted=True)
        pearson=bank.query(prefix[split],gg[split],pearson=True);mean,meanvalid,meancount=bank.mean_prediction(p)
        rp,rc=ridge(source,p);ridge_receipts.append(dict(split=split,**rc))
        for kind,rt in [('combined',ret),('pearson',pearson)]:
            assert not np.any(bank.group[rt['ix']]==np.asarray(gg[split])[:,None])
            mass=np.bincount(rt['ix'].ravel(),weights=rt['weights'].ravel(),minlength=len(bank.ids))
            usage.append({'split':split,'key':kind,'top1_unique':len(np.unique(rt['ix'][:,0])),'top5_unique':len(np.unique(rt['ix'])),
                'bank_count':len(bank.ids),'effective_mass_count':float(np.exp(-np.sum((mass/mass.sum())*np.log(np.maximum(mass/mass.sum(),1e-30))))),
                'source_dataset_weight_mass':json.dumps({d:float(mass[bank.domains==d].sum()/mass.sum()) for d in sorted(set(bank.domains))})})
            for i,bid in enumerate(p['ids']):
                for rank,j in enumerate(rt['ix'][i]):
                    valid=p['mask'][i]&bank.mask[j];e=np.abs(p['anchor'][i]+bank.value[j]-p['target'][i])
                    candidates.append({'split':split,'key':kind,'query_id':bid,'query_group':gg[split][i],'rank':rank+1,
                        'candidate_id':str(bank.ids[j]),'candidate_group':str(bank.group[j]),'candidate_domain_for_reporting':str(bank.domains[j]),
                        'similarity':float(rt['similarity'][i,rank]),'weight':float(rt['weights'][i,rank]),
                        'same_group':bool(bank.group[j]==gg[split][i]),'shared_target_points_for_diagnostic':int(valid.sum()),
                        'candidate_future_mape_percent':float(np.mean(e[valid]/p['target'][i,valid])*100) if valid.any() else None})
        variants={'M4':(base[split],None),'Ridge':(rp,None),'A1_ret_only':(ret['pred'],ret['valid']),
            'A2_true_mix':(blend(base[split],ret['pred'],ret['valid']),None),
            'A3_wrong_mix':(blend(base[split],wrong['pred'],wrong['valid']),None),
            'A4_mean_mix':(blend(base[split],mean,ret['valid']&meanvalid),None),
            'A5_pearson_mix':(blend(base[split],pearson['pred'],pearson['valid']),None),
            'A3_wrong_only':(wrong['pred'],wrong['valid']),'A4_mean_only':(mean,meanvalid),
            'A5_pearson_only':(pearson['pred'],pearson['valid'])}
        common=ret['valid']&wrong['valid']&meanvalid
        for name,pr in [('A2_true_mix',variants['A2_true_mix'][0]),('A3_wrong_mix',variants['A3_wrong_mix'][0]),('A4_mean_mix',variants['A4_mean_mix'][0])]:
            variants[name+'_common_support']=(pr,common)
        baseline_metrics={r['battery_id']:r for r in metrics(p,base[split]) if r['segment']=='full'}
        query_stats=[]
        for name,(pr,valid) in variants.items():
            rr=metrics(p,pr,valid)
            for r in rr:r.update(split=split,cell=name)
            allmetrics.extend(rr)
            for segment,_,_ in SEGMENTS:
                rows=[r for r in rr if r['segment']==segment and r['n_points']>0]
                summaries.append({'split':split,'cell':name,'segment':segment,'batteries':len(rows),'n_points':sum(r['n_points'] for r in rows),
                    'mape_percent':float(np.mean([r['mape_percent'] for r in rows])) if rows else None,
                    'mae_soh':float(np.mean([r['mae_soh'] for r in rows])) if rows else None,
                    'bias_soh_pp':float(np.mean([r['bias_soh_pp'] for r in rows])) if rows else None})
            full={r['battery_id']:r for r in rr if r['segment']=='full' and r['n_points']>0}
            if valid is None:
                for bid,r in full.items():paired.append({'split':split,'cell':name,'battery_id':bid,'M4_mape':baseline_metrics[bid]['mape_percent'],
                    'cell_mape':r['mape_percent'],'gain_pp':baseline_metrics[bid]['mape_percent']-r['mape_percent']})
            mm=p['mask']&(p['target']>.01)
            if valid is not None:mm=mm&valid
            for h in range(100,5000):
                m=mm[:,h];n=int(m.sum());e=pr[m,h]-p['target'][m,h]
                horizons.append({'split':split,'cell':name,'cycle':h+1,'target_support':int(p['mask'][:,h].sum()),'evaluated_batteries':n,
                    'retrieval_supported_targets':int((ret['valid'][:,h]&p['mask'][:,h]).sum()),
                    'mape_percent':float(np.mean(abs(e)/p['target'][m,h])*100) if n else None,
                    'mae_soh':float(np.mean(abs(e))) if n else None,'bias_soh_pp':float(np.mean(e)*100) if n else None})
        for i,bid in enumerate(p['ids']):
            for kind,rt in [('combined',ret),('wrong_value',wrong),('pearson',pearson)]:
                for segment,a,b in SEGMENTS:
                    target=p['mask'][i,a:b];valid=rt['valid'][i,a:b]&target
                    supports.append({'split':split,'battery_id':bid,'key':kind,'segment':segment,'target_points':int(target.sum()),
                        'supported_points':int(valid.sum()),'coverage':float(valid.sum()/max(1,target.sum())),
                        'valid_reference_count_mean':float(rt['count'][i,a:b][target].mean()) if target.any() else None,
                        'valid_weight_mass_mean':float(rt['mass'][i,a:b][target].mean()) if target.any() else None})
            mask=p['mask'][i]&ret['valid'][i]
            err=ret['pred'][i]-p['target'][i]
            query_stats.append({'battery_id':bid,'similarity_mean':float(ret['similarity'][i].mean()),
                'retrieval_future_mape_percent':float(np.mean(abs(err[mask])/p['target'][i,mask])*100) if mask.any() else None,
                'A2_gain_pp':baseline_metrics[bid]['mape_percent']-next(r['cell_mape'] for r in paired if r['split']==split and r['cell']=='A2_true_mix' and r['battery_id']==bid)})
        for outcome in ('retrieval_future_mape_percent','A2_gain_pp'):
            rr=[r for r in query_stats if r[outcome] is not None];x=[r['similarity_mean'] for r in rr];y=[r[outcome] for r in rr]
            value=float(spearmanr(x,y).statistic) if len(rr)>=4 and np.std(x)>0 and np.std(y)>0 else None
            correlations.append({'split':split,'outcome':outcome,'n':len(rr),'spearman_r':value,'used_for_selection':False})
        c.cwrite(run/(split.upper()+'_QUERY_SIMILARITY_ERROR.csv'),query_stats)
        # RLE audit covers every query's eligibility using only source candidate masks.
        c.cwrite(run/(split.upper()+'_RETRIEVAL_VALID_INTERVALS.csv'),[{'query_id':bid,
            'true_support_intervals':intervals(ret['valid'][i]),'wrong_support_intervals':intervals(wrong['valid'][i]),
            'pearson_support_intervals':intervals(pearson['valid'][i]),'anchor_real_soh':float(p['anchor'][i])} for i,bid in enumerate(p['ids'])])
    for filename,rows in [('METRICS_BY_BATTERY_SEGMENT.csv',allmetrics),('HORIZON_METRICS.csv',horizons),
        ('CANDIDATE_ID_AND_FUTURE_DIAGNOSTICS.csv',candidates),('SUPPORT_BY_BATTERY_SEGMENT.csv',supports),('SUMMARY.csv',summaries),
        ('PAIRED_GAIN.csv',paired),('SIMILARITY_ERROR_CORRELATIONS.csv',correlations),('BANK_USAGE.csv',usage)]:c.cwrite(run/filename,rows)
    c.jwrite(run/'RIDGE_RECEIPT.json',ridge_receipts)
    done={'status':'COMPLETE','task':task,'lock_sha256':c.sha(LOCK),'new_architecture_trained':False,
        'seconds_including_replay':time.time()-start,'artifact_sha256':{p.name:c.sha(p) for p in run.iterdir() if p.is_file() and p.name!='DONE.json'}}
    c.jwrite(run/'DONE.json',done)
    print(json.dumps({'complete':c.taskname(task),'inner':{r['cell']:r['mape_percent'] for r in summaries if r['split']=='inner' and r['segment']=='full'}}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','evaluate']);parser.add_argument('--task-index',type=int);args=parser.parse_args()
    c.torch.set_num_threads(4);lock=check_lock();tasks=lock['tasks'] if args.task_index is None else [lock['tasks'][args.task_index]]
    for task in tasks:
        if args.stage=='prepare':prepare(task)
        else:evaluate(task)
    c.jwrite(OUT/('SOURCE_PREPARATION_DONE.json' if args.stage=='prepare' else 'GATE_A_RUNS_DONE.json'),
        {'status':'COMPLETE','tasks':len(tasks),'stage':args.stage,'lock_sha256':c.sha(LOCK)})

if __name__=='__main__':main()
