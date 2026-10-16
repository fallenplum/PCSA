"""Correct diagnostic MAPE domain filtering only; never change predictions or Gate A."""
import csv,json
import numpy as np
from scipy.stats import spearmanr
import n44b_common as c
from n45_retrieval import Bank,pack,groups

OUT=c.ROOT/'results/n45'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    lock=json.loads((c.ROOT/'configs/N45_RETRIEVAL_LOCK.json').read_text());allcorr=[];support=[];receipts=[]
    c.torch.set_num_threads(4)
    for task in lock['tasks']:
        name=c.taskname(task);run=OUT/name;done=json.loads((run/'DONE.json').read_text())
        for path,h in done['artifact_sha256'].items():assert c.sha(run/path)==h
        sets,_,_,stats=c.get_data(task);prefix={k:pack(ds,stats,labels=k=='train') for k,ds in sets.items()};gg=groups(prefix)
        bank=Bank(prefix['train'],gg['train']);lookup={bid:i for i,bid in enumerate(bank.ids)}
        dest=OUT/'diagnostics_corrected'/name;dest.mkdir(parents=True,exist_ok=True)
        source_ids=[]
        for mode,wrong in [('true_value',False),('wrong_value',True)]:
            loo=bank.query(prefix['train'],gg['train'],permuted=wrong)
            for i,bid in enumerate(prefix['train']['ids']):
                for rank,(j,v) in enumerate(zip(loo['ix'][i],loo['donors'][i])):
                    assert bank.group[j]!=gg['train'][i] and bank.group[v]!=gg['train'][i]
                    source_ids.append({'mode':mode,'query_id':bid,'query_group':gg['train'][i],'rank':rank+1,
                        'candidate_id':str(bank.ids[j]),'candidate_group':str(bank.group[j]),
                        'value_donor_id':str(bank.ids[v]),'value_donor_group':str(bank.group[v]),
                        'weight':float(loo['weights'][i,rank]),'same_query_group':False})
        c.cwrite(dest/'SOURCE_LOO_CANDIDATE_IDS.csv',source_ids)
        original=read(run/'CANDIDATE_ID_AND_FUTURE_DIAGNOSTICS.csv');corrected=[];queries=[]
        paired=read(run/'PAIRED_GAIN.csv')
        for split in ('val','inner'):
            p=pack(sets[split],stats,labels=True);qlookup={bid:i for i,bid in enumerate(p['ids'])}
            valid_metric=p['mask']&(p['target']>.01)&np.isfinite(p['target'])
            for r in original:
                if r['split']!=split:continue
                rr=dict(r);i=qlookup[r['query_id']];j=lookup[r['candidate_id']];m=valid_metric[i]&bank.mask[j]
                e=np.abs(p['anchor'][i]+bank.value[j]-p['target'][i])
                rr['shared_target_points_for_diagnostic']=int(m.sum())
                rr['candidate_future_mape_percent']=float(np.mean(e[m]/p['target'][i,m])*100) if m.any() else None
                corrected.append(rr)
            ret=bank.query(prefix[split],gg[split]);qq=[]
            for i,bid in enumerate(p['ids']):
                m=valid_metric[i]&ret['valid'][i];e=abs(ret['pred'][i]-p['target'][i])
                row={'split':split,'battery_id':bid,'similarity_mean':float(ret['similarity'][i].mean()),
                    'retrieval_future_mape_percent':float(np.mean(e[m]/p['target'][i,m])*100) if m.any() else None,
                    'A2_gain_pp':float(next(r['gain_pp'] for r in paired if r['split']==split and r['cell']=='A2_true_mix' and r['battery_id']==bid))}
                qq.append(row);queries.append(row)
                support.append({'task':name,'split':split,'battery_id':bid,'original_mask_points':int(p['mask'][i].sum()),
                    'MAPE_valid_target_points':int(valid_metric[i].sum()),'MAPE_supported_target_points':int(m.sum()),
                    'MAPE_support_coverage':float(m.sum()/max(1,valid_metric[i].sum()))})
            for outcome in ('retrieval_future_mape_percent','A2_gain_pp'):
                rows=[r for r in qq if r[outcome] is not None and np.isfinite(r[outcome])]
                x=[r['similarity_mean'] for r in rows];y=[r[outcome] for r in rows]
                rho=float(spearmanr(x,y).statistic) if len(rows)>=4 and np.std(x)>0 and np.std(y)>0 else None
                allcorr.append({'task':name,'domain':task['inner_holdout'],'split':split,'outcome':outcome,'n':len(rows),
                    'spearman_r':rho,'used_for_selection':False,'numerical_validity_filter':'Original metric real_target>0.01 and finite'})
        c.cwrite(dest/'CANDIDATE_DIAGNOSTICS.csv',corrected);c.cwrite(dest/'QUERY_SIMILARITY_ERROR.csv',queries)
        receipts.append({'task':name,'raw_candidate_sha256':c.sha(run/'CANDIDATE_ID_AND_FUTURE_DIAGNOSTICS.csv'),
            'corrected_candidate_sha256':c.sha(dest/'CANDIDATE_DIAGNOSTICS.csv'),
            'source_LOO_candidate_sha256':c.sha(dest/'SOURCE_LOO_CANDIDATE_IDS.csv'),
            'source_bank_original_mask_count':int(bank.mask.sum()),
            'source_bank_masked_labels_outside_MAPE_domain':int((bank.mask&((bank.value+bank.anchor[:,None])<=.01)).sum())})
    c.cwrite(OUT/'VALID_SIMILARITY_CORRELATIONS.csv',allcorr);c.cwrite(OUT/'MAPE_DOMAIN_SUPPORT.csv',support)
    c.jwrite(OUT/'DIAGNOSTIC_NUMERICAL_REPAIR.json',{'status':'COMPLETE','reason':'Relative error diagnostic omitted original real-SOH>0.01 numerical domain filter.',
        'primary_MAPE_was_already_filtered':True,'predictions_bank_support_or_gate_changed':False,
        'raw_tables_retained':True,'official_diagnostic_tables':'diagnostics_corrected plus VALID_SIMILARITY_CORRELATIONS.csv',
        'receipts':receipts})
    print(json.dumps({'corrected_tasks':len(receipts),'primary_metrics_changed':False}))

if __name__=='__main__':main()
