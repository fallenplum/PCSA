"""Separate fixed-K simple models; held-out decisions never select features."""
from n43_common import *
import time, argparse, copy
from scipy.stats import spearmanr


def mlp_predict(x,tr,va,y,mask,positions,indices,anchor,names,domains,k,seed):
    inherited.prior.seed(seed);device=torch.device('cuda')
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.GELU(),torch.nn.Dropout(.1),
        torch.nn.Linear(64,64),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(64,128)).to(device)
    torch.nn.init.zeros_(model[-1].weight);torch.nn.init.zeros_(model[-1].bias)
    initial=thash(model.state_dict());opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    xx=torch.from_numpy(x).to(device);yy=torch.from_numpy((y[:,indices]-anchor[:,None]).astype(np.float32)).to(device)
    mm=torch.from_numpy(mask[:,indices].astype(np.float32)).to(device)
    generator=torch.Generator().manual_seed(seed);history=[];best=float('inf');state=None;stale=0;orders=[]
    for ep in range(1,41):
        model.train();order=torch.randperm(len(tr),generator=generator).numpy();losses=[]
        orders.append(hashlib.sha256(np.asarray(tr[order],np.int64).tobytes()).hexdigest())
        for batch in np.array_split(tr[order],int(np.ceil(len(tr)/32))):
            opt.zero_grad(set_to_none=True);pred=model(xx[batch]);w=mm[batch]
            loss=((pred-yy[batch]).square()*w).sum()/w.sum().clamp_min(1)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():q=model(xx).cpu().numpy()
        full=full_prediction(q,positions,anchor)
        _,score=metrics(full,y,mask,va,names,domains,k)
        history.append({'epoch':ep,'train_masked_mse':float(np.mean(losses)),'source_val_mape_percent':score})
        if score<best:best=score;state=copy.deepcopy(model.state_dict());stale=0;selected=ep
        else:stale+=1
        if stale>=10:break
    model.load_state_dict(state);model.eval()
    with torch.no_grad():q=model(xx).cpu().numpy()
    diagnostic={'total_params':sum(p.numel() for p in model.parameters()),'selected_epoch':selected,
        'epochs_ran':len(history),'source_val_mape_percent':best,'initial_state_sha256':initial,
        'selected_state_sha256':thash(state),'train_order_sha256':orders,
        'state_saved':False,'history':history}
    return full_prediction(q,positions,anchor),diagnostic


def prefix_pairs(soh,ix,names,domains):
    real=.8+.2*soh;pairs=set()
    for i in ix:
        candidates=[j for j in ix if i!=j and domains[i]==domains[j] and abs(real[i,-1]-real[j,-1])<=.01]
        if not candidates:continue
        distances=[(float(np.sqrt(np.mean((real[i]-real[j])**2))),j) for j in candidates]
        for dist,j in sorted(distances)[:3]:
            if dist<=.005:pairs.add(tuple(sorted((int(i),int(j)))))
    return sorted(pairs)


def pair_scores(full,y,mask,pairs,names,features):
    real_y=.8+.2*y;real_p=.8+.2*full;rows=[]
    for i,j in pairs:
        valid=mask[i]&mask[j]&(np.arange(5000)>=100)
        if valid.sum()<50:continue
        truth=real_y[i,valid]-real_y[j,valid];pred=real_p[i,valid]-real_p[j,valid]
        rows.append({'battery_a':names[i],'battery_b':names[j],
            'future_trajectory_divergence_soh_pp':float(100*np.abs(truth).mean()),
            'predicted_pair_gap_mae_soh_pp':float(100*np.abs(pred-truth).mean()),
            'prefix_curve_feature_distance':float(np.sqrt(np.nanmean((features[i]-features[j])**2))),
            'common_future_points':int(valid.sum())})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--tasks',nargs='+',type=int,default=[0,1,2,3]);args=p.parse_args()
    lock=json.loads(LOCK.read_text());torch.set_num_threads(4)
    for f,h in lock['source_code_sha256'].items():assert sha(ROOT/f)==h
    assert sha(FEATURES)==lock['features_sha256']
    rows=[];battery=[];pairsout=[];start=time.time();done=OUT/'SIMPLE_MODELS_COMPLETE.json'
    if done.exists():assert json.loads(done.read_text())['lock_sha256']==sha(LOCK);print('ALREADY_COMPLETE');return
    for task_i in args.tasks:
        task=lock['tasks'][task_i];tid=taskname(task)
        data,tr,va,te,audit=load_task(task);names=data['file_name'].astype(str);domains=data['canonical_dataset_id'].astype(str)
        for k in lock['cutoffs']:
            values,soh,featurediag=inputs(data,k,tr,[tr,va,te])
            y,mask,positions,indices,anchor=target_arrays(data,k)
            pairs=prefix_pairs(soh,te,names,domains)
            jwrite(OUT/'features'/tid/f'K{k}.json',dict(featurediag,input_feature_columns={key:v.shape[1] for key,v in values.items()},
                prefix_pairs=len(pairs),observed_K=k,prefix_only=True,
                feature_sha256={key:hashlib.sha256(v.tobytes()).hexdigest() for key,v in values.items()}))
            for cell,rawx in values.items():
                x,scalerhash=transform(rawx,tr)
                run=OUT/'fits'/tid/f'K{k}'/cell;run.mkdir(parents=True,exist_ok=True)
                for algorithm,seeds in [('Ridge',[2024]),('MLP',lock['seeds'])]:
                    for seed in seeds:
                        rp=run/f'{algorithm}_seed{seed}.json'
                        begin=time.time()
                        if algorithm=='Ridge':
                            candidates=[];best=None;bestscore=float('inf')
                            for alpha in lock['ridge_alphas']:
                                q,diag=ridge_queries(x,tr,y,mask,indices,anchor,alpha)
                                full=full_prediction(q,positions,anchor)
                                _,score=metrics(full,y,mask,va,names,domains,k)
                                candidates.append({'alpha':alpha,'source_val_mape_percent':score})
                                if score<bestscore:bestscore=score;best=(full,diag,alpha)
                            full,diagnostic,chosen=best;diagnostic.update(selected_alpha=chosen,
                                source_val_mape_percent=bestscore,alpha_candidates=candidates,deterministic=True)
                        else:
                            full,diagnostic=mlp_predict(x,tr,va,y,mask,positions,indices,anchor,names,domains,k,seed)
                        br,score=metrics(full,y,mask,te,names,domains,k)
                        pairrows=pair_scores(full,y,mask,pairs,names,x[:,k+90:] if cell in ['P3','P4','P5','P6','P7'] else x)
                        prefix={'task':tid,'task_index':task_i,'K':k,'cell':cell,'algorithm':algorithm,'seed':seed}
                        battery.extend(dict(prefix,**r) for r in br);pairsout.extend(dict(prefix,**r) for r in pairrows)
                        matchedids={r['battery_a'] for r in pairrows}|{r['battery_b'] for r in pairrows}
                        matched=[r for r in br if r['battery_id'] in matchedids]
                        row=dict(prefix,mape_percent=score,common_post100_mape_percent=float(np.mean([r['common_post100_mape_percent'] for r in br])),
                            inner_batteries=len(br),feature_columns=x.shape[1],total_params=diagnostic['total_params'],
                            fit_seconds=time.time()-begin,matched_pairs=len(pairrows),matched_batteries=len(matched),
                            matched_mape_percent=float(np.mean([r['mape_percent'] for r in matched])) if matched else None,
                            pair_gap_mae_soh_pp=float(np.mean([r['predicted_pair_gap_mae_soh_pp'] for r in pairrows])) if pairrows else None,
                            scaler_sha256=scalerhash,source_val_mape_percent=diagnostic['source_val_mape_percent'])
                        jwrite(rp,dict(status='COMPLETE',row=row,diagnostic=diagnostic,split_audit=audit,
                            train_ids=names[tr].tolist(),val_ids=names[va].tolist(),inner_ids=names[te].tolist(),
                            lock_sha256=sha(LOCK),future_raw_inputs=False,checkpoint_saved=False))
                        rows.append(row)
            cwrite(OUT/'SIMPLE_RESULTS.csv',rows);cwrite(OUT/'SIMPLE_BY_BATTERY.csv',battery);cwrite(OUT/'SIMILAR_SOH_PAIRS.csv',pairsout)
            jwrite(OUT/'SIMPLE_STATUS.json',{'status':'RUNNING','fits':len(rows),'task':tid,'K':k,'seconds':time.time()-start})
            print(json.dumps({'task':tid,'K':k,'fits':len(rows),'seconds':time.time()-start}),flush=True)
    jwrite(done,{'status':'COMPLETE','fits':len(rows),'seconds':time.time()-start,
        'lock_sha256':sha(LOCK),'neural_checkpoints_saved':False,
        'artifacts':{f:sha(OUT/f) for f in ['SIMPLE_RESULTS.csv','SIMPLE_BY_BATTERY.csv','SIMILAR_SOH_PAIRS.csv']}})


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
