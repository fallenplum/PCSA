"""Source-only conditioned Ridge probes; no SADT model or head is trained."""
from n37_common import *
import time
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


def rotate(values,domains,bids):
    out=values.copy();single=[]
    for d in sorted(set(domains)):
        ix=sorted(np.flatnonzero(domains==d),key=lambda i:bids[i])
        if len(ix)>1:out[ix]=values[np.roll(ix,1)]
        else:single.extend(ix)
    return out,single


def inputs(soh,features,domains,bids):
    static=np.array([f['static'] for f in features],dtype=float);delta=np.array([f['delta'] for f in features],dtype=float);avail=np.array([f['availability'] for f in features],dtype=float)
    op=np.array([f['operating'] for f in features]);base=np.concatenate([soh,op,static,avail],axis=1)
    wrong,single=rotate(delta,domains,bids)
    noise=np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(('N37_NOISE_2024|'+b).encode()).digest()[:8],'little')).normal(size=7) for b in bids])
    return {'Q0':soh[:,-1:],'Q1':soh,'Q2':base,'Q3':np.c_[base,delta],'Q4':np.c_[base,wrong],'Q5':np.c_[base,noise]},single


def fit_predict(x,train,test,y,mask,anchor,alpha,min_labels):
    # All imputation and scaling fitted on this source-CV training partition.
    a=x[train];counts=np.isfinite(a).sum(0)
    mean=np.divide(np.where(np.isfinite(a),a,0).sum(0),counts,out=np.zeros(a.shape[1]),where=counts>0)
    filled=np.where(np.isfinite(x),x,mean)
    scaler=StandardScaler().fit(filled[train]);xt=scaler.transform(filled[train]);xe=scaler.transform(filled[test])
    queries=np.linspace(100.,4999.,128);indices=np.rint(queries).astype(int)
    valid=mask[train][:,indices];targets=y[train][:,indices]-anchor[train,None]
    groups={}
    for j in range(128):groups.setdefault(np.packbits(valid[:,j]).tobytes(),[]).append(j)
    prediction=np.full((len(test),128),np.nan);supported=np.zeros(128,bool);models=0
    for js in groups.values():
        ix=valid[:,js[0]]
        if ix.sum()<min_labels:continue
        model=Ridge(alpha=alpha,solver='cholesky').fit(xt[ix],targets[ix][:,js]);models+=1
        prediction[:,js]=model.predict(xe).reshape(len(test),len(js));supported[js]=True
    assert supported[0],'First post100 query lacks source labels'
    last=0
    for j in range(128):
        if supported[j]:last=j
        else:prediction[:,j]=prediction[:,last]
    full=np.stack([np.interp(np.arange(5000),queries,row+anchor[i]) for row,i in zip(prediction,test)])
    return full,{'actual_ridge_solver_fits':models,'supported_query_count':int(supported.sum()),'max_supported_cycle_index':float(queries[np.flatnonzero(supported)[-1]]),
                 'source_scaler_sha256':hashlib.sha256(scaler.mean_.tobytes()+scaler.scale_.tobytes()+mean.tobytes()).hexdigest(),
                 'feature_columns':x.shape[1]}


def run():
    start=time.time();lock=read(LOCK);trace=read(OUT/'TRACE_COMPLETE.json');assert trace['status']=='COMPLETE'
    expected=dict(lock['source_code_sha256'])
    recovery=ROOT/'configs/N37_IMPLEMENTATION_RECOVERY.json'
    if recovery.exists():
        recovered=read(recovery);assert recovered['lock_sha256_unchanged']==sha(LOCK)
        expected.update(recovered['current_code_sha256'])
    for filename,h in expected.items():assert sha(ROOT/'scripts'/filename)==h
    features=read(OUT/'ALIGNED_PREFIX_FEATURES.json');tasks,c=contracts();results=[];battery=[];manifests=[];actual=0
    for task in tasks:
        key=name(task);allowed=set(lock['source_train_ids'][key]);path=PARENT/'cache/fold_corpora'/(task['outer_fold']+'.npz')
        assert sha(path)==c[key]['corpus_sha256']
        with np.load(path,allow_pickle=False) as z:
            names=z['file_name'].astype(str);domains=z['canonical_dataset_id'].astype(str);roles=z['split'].astype(str)
            selected=np.array([i for i,b in enumerate(names) if b in allowed and b in features],int)
            single_domains={d for d in domains[selected] if np.sum(domains[selected]==d)==1}
            for d in sorted(single_domains):
                results.append({'task':key,'CV':'PAIRED_SUPPORT','heldout_domain':d,'status':'BLOCKED_SINGLETON_WRONG_CONTROL','test_batteries':1})
            selected=selected[~np.isin(domains[selected],list(single_domains))]
            assert all(roles[i]=='train' and domains[i] not in [task['outer_fold'],task['inner_holdout']] for i in selected)
            bids=names[selected];dom=domains[selected];soh=.8+.2*z['soh_input'][selected].astype(np.float64)
            y=.8+.2*z['soh_trajectory'][selected].astype(np.float64);mask=z['trajectory_mask'][selected].astype(bool)
        if len(selected)<10:
            results.append({'task':key,'CV':'ALL','status':'BLOCKED_LOW_ALIGNED_SUPPORT','test_batteries':len(selected)});continue
        soh=soh.reshape(len(selected),100);anchor=soh[:,-1]
        rows=[features[b] for b in bids]
        # Wrong correspondences are built separately within each CV partition.
        folds=[]
        for domain in sorted(set(dom)):
            folds.append(('SOURCE_DOMAIN_LODO',domain,np.flatnonzero(dom!=domain),np.flatnonzero(dom==domain)))
        train=[];test=[]
        for domain in sorted(set(dom)):
            ix=np.flatnonzero(dom==domain);rng=np.random.default_rng(2024+int.from_bytes(hashlib.sha256(domain.encode()).digest()[:4],'little'))
            ix=ix[rng.permutation(len(ix))]
            if len(ix)>=10:
                count=max(2,len(ix)//5);test.extend(ix[:count]);train.extend(ix[count:])
        folds.append(('WITHIN_DATASET_FIXED_EFFECT','ALL',np.array(train,int),np.array(test,int)))
        for cv,domain,tr,te in folds:
            if len(te)<5 or len(tr)<10 or len(set(dom[tr]))<2:
                results.append({'task':key,'CV':cv,'heldout_domain':domain,'status':'BLOCKED_LOW_ALIGNED_SUPPORT','test_batteries':len(te),'train_batteries':len(tr)});continue
            values,_=inputs(soh,rows,dom,bids)
            for partition in [tr,te]:
                delta=np.array([rows[i]['delta'] for i in partition],dtype=float);wrong,single=rotate(delta,dom[partition],bids[partition])
                assert not single,'Singleton wrong-control cannot be a genuine correspondence break'
                values['Q4'][partition,-7:]=wrong
            if cv=='WITHIN_DATASET_FIXED_EFFECT':
                # Dataset identity is only a common nuisance in this separate
                # battery-split diagnostic, never a feature in unseen-domain CV.
                identity=np.stack([(dom==d).astype(float) for d in sorted(set(dom))],1)
                values={cell:np.c_[x,identity] for cell,x in values.items()}
            for alpha in [lock['primary_ridge_alpha'],lock['sensitivity_ridge_alpha']]:
                for cell,x in values.items():
                    full,diag=fit_predict(x,tr,te,y,mask,anchor,alpha,lock['min_training_query_labels']);actual+=diag['actual_ridge_solver_fits']
                    metric=[]
                    for local,i in enumerate(te):
                        valid=mask[i].copy();valid[:100]=False;valid&=np.isfinite(y[i])&(y[i]>.01)
                        err=np.abs(full[local]-y[i]);mape=float(np.mean(err[valid]/y[i,valid])*100);mae=float(err[valid].mean())
                        row={'task':key,'CV':cv,'heldout_domain':domain,'domain':dom[i],'battery_id':bids[i],'alpha':alpha,'cell':cell,'mape_percent':mape,'mae_real_soh':mae,
                             'valid_future_points':int(valid.sum()),'late_unsupported_points':int(np.sum(valid&(np.arange(5000)>diag['max_supported_cycle_index'])))}
                        for tau in [50,100,200,400]:
                            ix=99+tau;row[f'tau{tau}_mape_percent']=float(err[ix]/y[i,ix]*100) if valid[ix] else None
                        battery.append(row);metric.append(row)
                    risk=float(np.mean([np.mean([r['mape_percent'] for r in metric if r['domain']==d]) for d in set(r['domain'] for r in metric)]))
                    results.append({'task':key,'CV':cv,'heldout_domain':domain,'alpha':alpha,'cell':cell,'status':'COMPLETE','domain_equal_mape_percent':risk,
                                    'train_batteries':len(tr),'test_batteries':len(te),**diag})
                    manifests.append({'task':key,'CV':cv,'heldout_domain':domain,'alpha':alpha,'cell':cell,'train_ids':bids[tr].tolist(),'test_ids':bids[te].tolist(),
                        'source_train_only':True,'outer_inner_source_validation_used':False,'feature_transform_sha256':diag['source_scaler_sha256']})
            print(json.dumps({'stage':'probe','task':key,'CV':cv,'domain':domain,'train':len(tr),'test':len(te),'completed_cells':sum(r.get('status')=='COMPLETE' for r in results),'wall_seconds':time.time()-start}),flush=True)
            csvwrite(OUT/'PROBE_METRICS.csv',results);csvwrite(OUT/'PROBE_BY_BATTERY.csv',battery);write(OUT/'PROBE_SPLIT_MANIFESTS.json',manifests)
    write(OUT/'PROBE_COMPLETE.json',{'status':'COMPLETE','ridge_solver_fits':actual,'complete_cell_CV_alpha_fits':sum(r.get('status')=='COMPLETE' for r in results),
        'blocked_CV_splits':sum(r.get('status')=='BLOCKED_LOW_ALIGNED_SUPPORT' for r in results),'wall_seconds':time.time()-start,
        'forecast_architecture_fits':0,'SADT_prediction_head_modified':False,'full_future_trajectory_evaluated':True,
        'lock_sha256':sha(LOCK),'artifacts':{p:sha(OUT/p) for p in ['PROBE_METRICS.csv','PROBE_BY_BATTERY.csv','PROBE_SPLIT_MANIFESTS.json']}})

if __name__=='__main__':run()
