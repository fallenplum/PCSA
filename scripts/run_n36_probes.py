"""Locked Q0-Q7 probes. Labels only supervise source-train grouped folds."""
from n36_common import *
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
import time

def make_features(x,mask,soh):
    with torch.no_grad():
        d,c,r=descriptors(torch.from_numpy(x.astype(np.float32)),torch.from_numpy(mask))
        s=public_soh(torch.from_numpy(soh),torch.from_numpy(mask))
    return s.numpy(),d.numpy(),c.numpy(),r.numpy()

def feature_matrix(name,s,d,c,r,donor,noise):
    args={'Q0':[s],'Q1':[s,d],'Q2':[s,c],'Q3':[s,d,c],
          'Q4':[s,d[donor],c],'Q5':[s,d,c[donor]],'Q6':[s,r],'Q7':[s,noise,c]}
    return np.concatenate(args[name],1)

def run():
    torch.set_num_threads(4);start=time.time();rows=[];reliability=[];fit_count=0;lock=json.loads(LOCKPATH.read_text())
    dest=OUT/'P1';complete=dest/'COMPLETE.json'
    if complete.exists():
        old=json.loads(complete.read_text());assert old['lock_sha256']==sha(LOCKPATH)
        for p,h in old['artifacts'].items():assert sha(dest/p)==h
        return json.loads((dest/'P1_PROBE_STATUS.json').read_text())
    for task in TASKS:
        data,tr,_,_,_,audit=prior.load_task(task);key=taskname(task)
        s,d,c,r=make_features(data['cycle_curve_data'][tr],data['cycle_attn_mask'][tr],data['soh_input'][tr])
        ids=data['file_name'][tr].astype(str);groups=data['canonical_dataset_id'][tr].astype(str)
        for label,x in [('SOH',s),('delta',d),('context',c),('raw',r)]:
            reliability.append({'task':key,'feature':label,'shape':str(x.shape),'finite_fraction':float(np.isfinite(x).mean()),
                                'constant_columns':int((x.std(0)==0).sum()),'feature_columns':x.shape[1],
                                'std_median':float(np.median(x.std(0))),'input_standardization':'none before grouped CV; StandardScaler per training fold'})
        for fold,(a,b) in enumerate(GroupKFold(3).split(s,groups=groups)):
            split_features=[];donors=[];blocked=[]
            for ix in [a,b]:
                donor,one=derangement(ids[ix].tolist(),groups[ix].tolist());donors.append(np.array(donor));blocked.append(one)
                # Noise randomization independent of global RNG and battery row order.
                noise=np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(('N36noise|'+str(v)).encode()).digest()[:8],'little')).normal(size=d.shape[1]) for v in ids[ix]])
                # Scale estimated ONLY from training fold; same number of input columns as Q3.
                noise=noise*d[a].std(0)+d[a].mean(0)
                split_features.append((s[ix],d[ix],c[ix],r[ix],np.array(donor),noise))
            for tau in lock['tau']:
                pos=99+tau;valid=data['trajectory_mask'][tr,pos].astype(bool)
                y=.2*(data['soh_trajectory'][tr,pos]-data['soh_input'][tr,99])
                am=valid[a];bm=valid[b]
                if am.sum()<5 or bm.sum()<2:
                    rows.append({'task':key,'fold':fold,'tau':tau,'status':'LOW_SUPPORT','train_count':int(am.sum()),'test_count':int(bm.sum())});continue
                for probe in ['Ridge','HistGradientBoosting']:
                    for q in ['Q0','Q1','Q2','Q3','Q4','Q5','Q6','Q7']:
                        if q in {'Q4','Q5'} and any(blocked):
                            rows.append({'task':key,'fold':fold,'tau':tau,'probe':probe,'cell':q,'status':'BLOCKED_SINGLETON_DONOR','train_count':int(am.sum()),'test_count':int(bm.sum())});continue
                        xa=feature_matrix(q,*split_features[0])[am];xb=feature_matrix(q,*split_features[1])[bm]
                        scaler=StandardScaler().fit(xa);xa=scaler.transform(xa);xb=scaler.transform(xb)
                        model=Ridge(alpha=1.) if probe=='Ridge' else HistGradientBoostingRegressor(max_iter=25,max_leaf_nodes=7,learning_rate=.05,random_state=2024)
                        model.fit(xa,y[a][am]);pred=model.predict(xb);fit_count+=1
                        held=groups[b][bm]
                        for domain in sorted(set(held)):
                            v=held==domain;yy=y[b][bm][v];pp=pred[v];err=np.abs(pp-yy)
                            # Label range is a diagnostic, not a filtering/clipping rule.
                            extrap=((yy<y[a][am].min())|(yy>y[a][am].max())).mean()
                            rows.append({'task':key,'fold':fold,'tau':tau,'probe':probe,'cell':q,'domain':domain,'status':'COMPLETE',
                                         'mae_real_soh':float(err.mean()),'median_absolute_error_real_soh':float(np.median(err)),
                                         'r2':float(r2_score(yy,pp)) if len(yy)>1 and yy.var()>0 else float('nan'),
                                         'battery_count':len(yy),'label_variance':float(yy.var()),'label_extrapolation_fraction':float(extrap),
                                         'failure_fraction_abs_error_gt_0_02':float((err>.02).mean()),
                                         'train_count':int(am.sum()),'prediction_finite':bool(np.isfinite(pp).all())})
            print(json.dumps({'stage':'P1','task':key,'fold':fold,'fits':fit_count}),flush=True)
        n14.DATA_CACHE.clear();gc.collect()
    cwrite(dest/'PROBE_PER_DOMAIN_TAU.csv',rows);cwrite(dest/'P1_FEATURE_RELIABILITY.csv',reliability)
    complete_rows=[r for r in rows if r['status']=='COMPLETE'];index={(r['task'],r['fold'],r['tau'],r['probe'],r['domain'],r['cell']):r for r in complete_rows}
    paired=[]
    for row in complete_rows:
        if row['cell']!='Q3':continue
        k=tuple(row[n] for n in ['task','fold','tau','probe','domain'])
        for candidate,control in [('Q1','Q0'),('Q2','Q0'),('Q3','BEST_Q1_Q2'),('Q3','Q4'),('Q3','Q5'),('Q3','Q6'),('Q3','Q7')]:
            ca=index.get((*k,candidate))
            co=index.get((*k,control))
            if control=='BEST_Q1_Q2':
                entries=[index.get((*k,q)) for q in ['Q1','Q2']]
                co=min(entries,key=lambda v:v['mae_real_soh']) if all(entries) else None
            if ca and co:
                gain=co['mae_real_soh']-ca['mae_real_soh']
                paired.append({**{n:row[n] for n in ['task','fold','tau','probe','domain','battery_count']},'candidate':candidate,'control':control,
                               'mae_gain_real_soh':gain,'relative_mae_gain':gain/max(co['mae_real_soh'],1e-12)})
    cwrite(dest/'P1_PAIRED_GAINS.csv',paired)
    hypotheses={};gate_details=[]
    for h,comparisons in {'H1':[('Q1','Q0'),('Q3','Q4')],'H2':[('Q2','Q0'),('Q3','Q5')],
                          'H3':[('Q3','BEST_Q1_Q2'),('Q3','Q4'),('Q3','Q5')]}.items():
        supported=[]
        for estimator in ['Ridge','HistGradientBoosting']:
            taus=[]
            for tau in (50,100,200,400):
                allfolds=[]
                for task in TASKS:
                    for fold in range(3):
                        checks=[]
                        for cand,cont in comparisons:
                            sub=[r for r in paired if r['task']==taskname(task) and r['fold']==fold and r['tau']==tau and r['probe']==estimator and r['candidate']==cand and r['control']==cont]
                            value=float(np.mean([r['relative_mae_gain'] for r in sub])) if sub else None
                            ok=value is not None and value>=.02
                            checks.append(ok);gate_details.append({'hypothesis':h,'probe':estimator,'tau':tau,'task':taskname(task),'fold':fold,
                                                                   'candidate':cand,'control':cont,'domain_equal_relative_mae_gain':value,'passed':ok,'domain_count':len(sub)})
                        allfolds.append(all(checks))
                if all(allfolds):taus.append(tau)
            if len(taus)>=2 and any(t>=100 for t in taus):supported.append({'probe':estimator,'tau':taus})
        hypotheses[h]={'status':'SUPPORTED_PROBE_SIGNAL' if supported else 'NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE','support':supported}
    status={'status':'SUPPORTED_PROBE_SIGNAL' if any(v['support'] for v in hypotheses.values()) else 'NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE',
            'hypotheses':hypotheses,'fit_count':fit_count,'wall_seconds':time.time()-start,'gate_note':'All four task CVs must pass; within each, the three test-fold domain sets are disjoint. Tasks repeat domains, not 12 independent environments.',
            'interpretation':'Failure is not absence of mutual information; ridge extrapolation/tree capacity are limited; negative R2 retained.'}
    cwrite(dest/'P1_GATE_DETAILS.csv',gate_details);jwrite(dest/'P1_PROBE_STATUS.json',status)
    jwrite(complete,{'lock_sha256':sha(LOCKPATH),'fit_count':fit_count,'artifacts':{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p!=complete}})
    print(json.dumps(status),flush=True);return status
if __name__=='__main__':run()
