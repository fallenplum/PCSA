"""Postfit P4: selected-state extraction, source-only probes and diagnostics."""
from n36_common import *
from run_n36_batch import collect,pooled
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
import time

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def extract(model,sets,device,mean):
    values={};meta=[];queries=[];labels=[];label_masks=[];sohs=[]
    model.eval()
    with torch.no_grad():
        for name,ds in sets.items():
            for raw in DataLoader(ds,batch_size=32,num_workers=0,shuffle=False):
                b=bdev(raw,device);q,reps=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,model.cell,mean))
                for key in ['z_delta','z_context','shared_soh','pre_fusion','fused','history_pooled']:
                    if key in reps:values.setdefault(key,[]).append(pooled(reps,key,b['cycle_mask']).float().cpu().numpy())
                queries.append(q.cpu().numpy());meta.extend({'split':name,'battery_id':bid,'domain':d} for bid,d in zip(raw['battery_id'],raw['dataset']))
                positions=[99+t for t in (50,100,200,400)]
                labels.append(.2*(raw['target'][:,positions]-raw['anchor_soh'][:,None]).numpy())
                label_masks.append(raw['target_mask'][:,positions].numpy());sohs.append(public_soh(raw['soh_prefix'],raw['cycle_mask']).numpy())
    return {k:np.concatenate(v) for k,v in values.items()},np.concatenate(queries),meta,np.concatenate(labels),np.concatenate(label_masks),np.concatenate(sohs)

def frozen_probe(features,y,ym,metadata,task,cell,representation,variant,rows):
    idx=np.array([i for i,r in enumerate(metadata) if r['split']=='train'])
    x=features[idx];labels=y[idx];m=ym[idx]
    domains=np.array([metadata[i]['domain'] for i in idx]);ids=np.array([metadata[i]['battery_id'] for i in idx]);count=0
    for fold,(a,b) in enumerate(GroupKFold(3).split(x,groups=domains)):
        xa=x[a];xb=x[b]
        if variant=='within_domain_wrong':
            da,sa=derangement(ids[a].tolist(),domains[a].tolist());db,sb=derangement(ids[b].tolist(),domains[b].tolist())
            if sa or sb:
                rows.append({'task':task,'cell':cell,'representation':representation,'variant':variant,'fold':fold,'status':'BLOCKED_SINGLETON_DONOR'});continue
            # First eight public SOH features stay on the original battery.
            xa=np.concatenate([xa[:,:8],xa[da,8:]],1);xb=np.concatenate([xb[:,:8],xb[db,8:]],1)
        for it,tau in enumerate((50,100,200,400)):
            am=m[a,it];bm=m[b,it]
            if am.sum()<5 or bm.sum()<2:continue
            scaler=StandardScaler().fit(xa[am]);reg=Ridge(alpha=1.).fit(scaler.transform(xa[am]),labels[a,it][am]);pred=reg.predict(scaler.transform(xb[bm]));count+=1
            g=domains[b][bm];yy=labels[b,it][bm]
            for d in sorted(set(g)):
                v=g==d;err=np.abs(pred[v]-yy[v]);truth=yy[v]
                rows.append({'task':task,'cell':cell,'representation':representation,'variant':variant,'fold':fold,'tau':tau,'domain':d,
                             'battery_count':int(v.sum()),'mae_real_soh':float(err.mean()),'r2':float(r2_score(truth,pred[v])) if len(truth)>1 and truth.var()>0 else float('nan'),
                             'status':'COMPLETE','scope':'source-train domain-heldout diagnostic; encoder already trained on all source domains'})
    return count

def numpy_forecast(q,positions):
    grid=np.arange(5000,dtype=float);right=np.clip(np.searchsorted(positions,grid),1,len(positions)-1);left=right-1
    w=(grid-positions[left])/(positions[right]-positions[left])
    return q[:,left]+w[None]*(q[:,right]-q[:,left])

def run():
    torch.set_num_threads(4);dest=OUT/'P4';start=time.time();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    done=dest/'COMPLETE.json'
    if done.exists():
        old=json.loads(done.read_text());assert old['lock_sha256']==sha(LOCKPATH)
        for p,h in old['artifacts'].items():assert sha(dest/p)==h
        return old
    manifests=sorted((OUT/'P2').glob('*/*/seed*/manifest.json'))+sorted((OUT/'P3').glob('*/*/seed*/manifest.json'))
    latentrows=[];proberows=[];sensitivity=[];state_index=[];independent=[];inputshift=[];probe_fits=0
    source_tasks={}
    for mp in manifests:
        manifest=json.loads(mp.read_text())
        if manifest['status']!='COMPLETE':continue
        cell=manifest['cell'];task=manifest['task'];taskkey=taskname(task);s=manifest['seed'];stage=mp.relative_to(OUT).parts[0]
        # Random-weight probes are a control, never substituted for trained weights.
        checkpoint=ROOT/manifest['checkpoint_path'];assert sha(checkpoint)==manifest['checkpoint_sha256']
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert thash(saved['state_dict'])==manifest['selected_state_hash']
        sets,audit,corpus_sha,stats,mean=get_data(task);assert shash(stats)==manifest['stats_sha256']
        for ds in sets.values():ds.include_donor=cell in {'A5','A6','A15'}
        model,_,_=build(cell,s,device);model.load_state_dict(saved['state_dict']);model.eval()
        values,q,meta,y,ym,soh=extract(model,sets,device,mean)
        randommodel,_,_=build(cell,s,device)
        randomvalues,_,_,_,_,_=extract(randommodel,sets,device,mean)
        cache=ROOT/'.cache/n36_embeddings'/stage/cell/taskkey/f'seed{s}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,**values,queries=q,soh=soh,labels=y,label_mask=ym,
                            battery_id=np.array([r['battery_id'] for r in meta]),domain=np.array([r['domain'] for r in meta]),split=np.array([r['split'] for r in meta]))
        state_index.append({'stage':stage,'cell':cell,'task':taskkey,'seed':s,'checkpoint_path':manifest['checkpoint_path'],
                            'checkpoint_sha256':sha(checkpoint),'selected_state_hash':manifest['selected_state_hash'],
                            'embedding_path':str(cache.relative_to(ROOT)),'embedding_sha256':sha(cache),'random_control_initial_hash':thash(randommodel.state_dict())})
        for key,z in values.items():
            ix=np.array([i for i,r in enumerate(meta) if r['split']=='train']);v=z[ix].astype(float);center=v-v.mean(0)
            cov=center.T@center/max(len(v),1);singular=np.linalg.svd(center,compute_uv=False);energy=singular**2
            p=energy/max(energy.sum(),1e-30);rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0]))))
            latentrows.append({'stage':stage,'cell':cell,'task':taskkey,'seed':s,'representation':key,'source_batteries':len(v),
                               'feature_dimension':v.shape[1],'mean_variance':float(v.var(0).mean()),'collapse_fraction_std_lt1e_4':float((v.std(0)<1e-4).mean()),
                               'effective_entropy_rank':rank,'covariance_frobenius':float(np.linalg.norm(cov))})
            if key not in {'z_delta','z_context','fused','history_pooled'}:continue
            # Pretraining exposure is disclosed: heldout probe domains were seen
            # during encoder forecasting training, unlike P1 raw grouped CV.
            for variant,features in [('trained',z),('random',randomvalues[key]),('within_domain_wrong',z)]:
                probe_fits+=frozen_probe(np.concatenate([soh,features],1),y,ym,meta,taskkey,cell,key,variant,proberows)
        probe_fits+=frozen_probe(soh,y,ym,meta,taskkey,cell,'SOH_public','SOH_only',proberows)
        # Separate probe label availability from full forecasting metric masks.
        inneridx=np.array([i for i,r in enumerate(meta) if r['split']=='inner']);pred=numpy_forecast(q[inneridx].astype(float),model.query_positions.cpu().numpy().astype(float))
        official={r['battery_id']:float(r['mape_percent']) for r in read_csv(mp.parent/'metrics_by_battery.csv')}
        for j,row in enumerate(sets['inner'].rows):
            target=row['target'].numpy().astype(float);mask=row['target_mask'].numpy().astype(bool);mask[:100]=False
            real=.8+.2*target;mask &= real>.01
            manual=float((np.abs(.2*(pred[j]-target))[mask]/real[mask]).mean()*100)
            independent.append({'stage':stage,'cell':cell,'task':taskkey,'seed':s,'battery_id':row['battery_id'],
                                'independent_mape_percent':manual,'official_mape_percent':official[row['battery_id']],
                                'absolute_difference_pp':abs(manual-official[row['battery_id']]),'pass':abs(manual-official[row['battery_id']])<3e-5})
        # Fixed SOH conditional intervention; deterministic lawful same split donors.
        for name,ds in sets.items():
            ds.include_donor=True
            if ds.singleton:
                sensitivity.append({'stage':stage,'cell':cell,'task':taskkey,'seed':s,'split':name,'status':'BLOCKED_SINGLETON_DONOR'});continue
            ds.include_donor=cell in {'A5','A6','A15'}
            original_cell=model.cell
            if hasattr(model,'delta_encoder'):
                for raw in DataLoader(ds,batch_size=32,shuffle=False):
                    # Construct donors in deterministic full-split identity map,
                    # independent of whether a donor is in this minibatch.
                    ix=raw['source_index'].tolist();local={int(r['source_index']):i for i,r in enumerate(ds.rows)}
                    donor=[ds.rows[ds.donor[local[v]]] for v in ix]
                    raw['donor_delta']=torch.stack([r['delta'] for r in donor]);raw['donor_context']=torch.stack([r['reference'] for r in donor])
                    b=bdev(raw,device)
                    with torch.no_grad():
                        model.cell='A4';true,reps=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
                        for intervention in ['A5','A6','A7','A8']:
                            model.cell=intervention;altered,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],**kwargs(b,intervention,mean))
                            change=(altered-true).abs().float().mean(1).cpu().numpy()*.2
                            sensitivity.extend({'stage':stage,'cell':cell,'task':taskkey,'seed':s,'split':name,'battery_id':bid,'domain':d,
                                                'intervention':intervention,'mean_abs_forecast_change_real_soh':float(v),'status':'COMPLETE',
                                                'reference_forward':'A4 mode with this cell selected weights; diagnostic only, not reranked MAPE'} for bid,d,v in zip(raw['battery_id'],raw['dataset'],change))
                model.cell=original_cell
            ds.include_donor=False
        # Distribution evidence equally shown for all legal inner domains.
        if taskkey not in source_tasks:
            source_tasks[taskkey]=True
            for name,ds in sets.items():
                for r in ds.rows:
                    inputshift.append({'task':taskkey,'split':name,'domain':r['dataset'],'battery_id':r['battery_id'],
                                       'normalized_curve_abs_mean':float(r['curves'][:,:3].abs().mean()),
                                       'operational_delta_abs_mean':float(r['delta'].abs().mean()),'reference_abs_mean':float(r['reference'].abs().mean()),
                                       'soh100_real':float(.8+.2*r['anchor_soh']),
                                       **{f'tau{tau}_valid':bool(r['target_mask'][99+tau]) for tau in (50,100,200,400)}})
        print(json.dumps({'stage':'P4','cell':cell,'task':taskkey,'seed':s,'probe_fits':probe_fits}),flush=True)
        del model,randommodel;gc.collect();torch.cuda.empty_cache()
    cwrite(dest/'SELECTED_STATE_AND_EMBEDDING_INDEX.csv',state_index);cwrite(dest/'FROZEN_SOURCE_GROUPED_PROBES.csv',proberows)
    cwrite(dest/'LATENT_COLLAPSE_AND_COVARIANCE.csv',latentrows);cwrite(dest/'CONDITIONAL_SENSITIVITY.csv',sensitivity)
    cwrite(dest/'INDEPENDENT_METRIC_RECOMPUTATION.csv',independent);cwrite(dest/'SOURCE_INNER_INPUT_DISTRIBUTION.csv',inputshift)
    extra=[{'inner_domain':t['inner_holdout'],'outer_exclusion':t['outer_fold'],
            'forecast_status':'AVAILABLE' if taskname(t) in source_tasks else 'NOT_TRAINED_P3_GATE_CLOSED',
            'probe_status':'source-train grouped-domain P1 records, descriptive only; not the six-domain forecasting confirmation'} for t in P3TASKS]
    cwrite(dest/'SIX_DOMAIN_EVIDENCE_COVERAGE.csv',extra)
    assert all(r['pass'] for r in independent),'INDEPENDENT_METRIC_MISMATCH'
    result={'status':'COMPLETE','lock_sha256':sha(LOCKPATH),'selected_models_extracted':len(state_index),
            'frozen_probe_fits':probe_fits,'wall_seconds':time.time()-start,'forecast_new_fits':0,
            'probe_exposure_limit':'Frozen forecasting encoder saw all source train domains; source-heldout probe is conditional readout diagnosis, not encoder-unseen-domain validation.',
            'inner_predictions_for_audit':'postfit frozen checkpoint diagnostic forwards; no reselection or reranking',
            'artifacts':{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p!=done}}
    jwrite(done,result);return result
if __name__=='__main__':run()
