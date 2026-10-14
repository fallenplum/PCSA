"""Within-source-dataset condition tests, selected without future labels."""
from n43_common import *
from run_n43_simple_models import mlp_predict
import time


def stratified_parts(ids,groups,seed):
    rng=np.random.default_rng(seed);train=[];val=[];test=[]
    for g in sorted(set(groups.values())):
        ix=np.asarray([i for i,b in enumerate(ids) if groups[b]==g]);ix=ix[rng.permutation(len(ix))]
        nt=max(1,int(np.floor(.2*len(ix))));nv=max(1,int(np.floor(.2*(len(ix)-nt))))
        test.extend(ix[:nt]);val.extend(ix[nt:nt+nv]);train.extend(ix[nt+nv:])
    return np.array(train),np.array(val),np.array(test)


def main():
    lock=json.loads(LOCK.read_text());torch.set_num_threads(4);start=time.time()
    subsets=json.loads((OUT/'ELIGIBLE_SOURCE_CONDITION_SUBSETS.json').read_text())
    results=[];battery=[];cache={};splitlog=[]
    for entry in subsets:
        task=next(t for t in lock['tasks'] if taskname(t)==entry['task'])
        data,source_tr,source_va,inner,_=load_task(task)
        allnames=data['file_name'].astype(str);lookup={b:i for i,b in enumerate(allnames)}
        ids=sorted(entry['ids']);allowed=set(allnames[source_tr]);assert set(ids)<=allowed
        selected=np.array([lookup[b] for b in ids]);k=entry['K'];y,mask,pos,qi,anchor=target_arrays(data,k)
        for seed in lock['seeds']:
            tr0,va0,te0=stratified_parts(ids,entry['bins'],seed);tr,va,te=[selected[v.astype(int)] for v in [tr0,va0,te0]]
            label={'task':entry['task'],'K':k,'domain':entry['domain'],'condition':entry['condition'],'seed':seed}
            if min(len(tr),len(va),len(te))<4 or len(tr)<10:
                results.append(dict(label,status='BLOCKED_INSUFFICIENT_PARTITION',train=len(tr),val=len(va),test=len(te)));continue
            signature=hashlib.sha256(json.dumps([ids,k,entry['condition'],seed],sort_keys=True).encode()).hexdigest()
            if signature in cache:
                rr,bb=cache[signature];results.extend(dict(r,task=entry['task'],reused=True) for r in rr)
                battery.extend(dict(r,task=entry['task'],reused=True) for r in bb);continue
            values,_,diag=inputs(data,k,tr,[tr,va,te])
            cats=sorted(set(entry['bins'][allnames[i]] for i in tr))
            condition=np.array([[float(entry['bins'].get(b)==cat) for cat in cats] for b in allnames])
            # Test the verified conditioning stratum itself, not a dataset-name embedding.
            # Protocol strings only define a diagnostic group; they are not inference inputs.
            if entry['condition']=='protocol_bin':
                conditional=values['P7'][:,values['P4'].shape[1]:]
            else:conditional=condition
            wrong,_=wrong_within_partition(conditional,np.full(len(allnames),entry['domain']),allnames,[tr,va,te])
            xx={'Q0':values['P1'],'Q1':values['P4'],
                'Q2':np.c_[values['P4'],conditional],'Q3':np.c_[values['P4'],wrong]}
            cachedrows=[];cachedbattery=[]
            for cell,raw in xx.items():
                x,sh=transform(raw,tr)
                for algo in ['Ridge','MLP']:
                    begin=time.time()
                    if algo=='Ridge':
                        best=float('inf')
                        for alpha in lock['ridge_alphas']:
                            q,d=ridge_queries(x,tr,y,mask,qi,anchor,alpha);full=full_prediction(q,pos,anchor)
                            _,score=metrics(full,y,mask,va,allnames,data['canonical_dataset_id'].astype(str),k)
                            if score<best:best=score;pred=full;chosen=alpha
                        fitdiag={'selected_alpha':chosen,'source_val_mape_percent':best}
                    else:
                        pred,fitdiag=mlp_predict(x,tr,va,y,mask,pos,qi,anchor,allnames,data['canonical_dataset_id'].astype(str),k,seed)
                    br,score=metrics(pred,y,mask,te,allnames,data['canonical_dataset_id'].astype(str),k)
                    prefix=dict(label,cell=cell,algorithm=algo,status='COMPLETE',reused=False)
                    row=dict(prefix,mape_percent=score,train=len(tr),val=len(va),test=len(te),feature_columns=x.shape[1],
                        scaler_sha256=sh,fit_seconds=time.time()-begin,signature=signature)
                    results.append(row);cachedrows.append(row)
                    bb=[dict(prefix,**r) for r in br];battery.extend(bb);cachedbattery.extend(bb)
                    jwrite(OUT/'condition_fits'/f'{signature}_{cell}_{algo}.json',dict(row=row,diagnostic=fitdiag,
                        train_ids=allnames[tr].tolist(),val_ids=allnames[va].tolist(),test_ids=allnames[te].tolist(),
                        dataset_id_in_forward=False,source_train_only=True,checkpoint_saved=False,lock_sha256=sha(LOCK)))
            cache[signature]=(cachedrows,cachedbattery)
            splitlog.append(dict(label,signature=signature,train_ids=allnames[tr].tolist(),val_ids=allnames[va].tolist(),test_ids=allnames[te].tolist()))
        cwrite(OUT/'CONDITION_SUBSET_RESULTS.csv',results);cwrite(OUT/'CONDITION_SUBSET_BY_BATTERY.csv',battery)
        jwrite(OUT/'CONDITION_SUBSET_SPLITS.json',splitlog)
        print(json.dumps({'condition_subsets_processed':len(cache),'entry':entry['task'],'K':k,
                          'domain':entry['domain'],'condition':entry['condition'],'seconds':time.time()-start}),flush=True)
    if not results:cwrite(OUT/'CONDITION_SUBSET_RESULTS.csv',[]);cwrite(OUT/'CONDITION_SUBSET_BY_BATTERY.csv',[])
    jwrite(OUT/'CONDITION_SUBSETS_COMPLETE.json',{'status':'COMPLETE','eligible_subsets':len(subsets),
        'unique_source_splits':len(cache),'complete_entries':sum(r['status']=='COMPLETE' for r in results),
        'seconds':time.time()-start,'neural_checkpoints_saved':False,'lock_sha256':sha(LOCK),
        'artifacts':{f:sha(OUT/f) for f in ['CONDITION_SUBSET_RESULTS.csv','CONDITION_SUBSET_BY_BATTERY.csv']}})


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
