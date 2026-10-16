"""Read-only canonical-prefix shift and paired error descriptions, source-fit transforms."""
import csv,json,re
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr
import n44b_common as c

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def summaries(dataset):
    features=[];soh=[];items=[]
    for row in dataset.rows:
        curves=row['curves'].numpy().astype(np.float64);mask=row['cycle_mask'].numpy().astype(bool)
        early=curves[:5,:3][mask[:5]].mean(0) if mask[:5].any() else np.full((3,300),np.nan)
        late=curves[95:100,:3][mask[95:100]].mean(0) if mask[95:100].any() else np.full((3,300),np.nan)
        e=early.reshape(3,30,10).mean(2);l=late.reshape(3,30,10).mean(2)
        features.append(np.concatenate([e.ravel(),l.ravel(),(l-e).ravel()]))
        s=row['soh_prefix'].numpy().astype(np.float64);soh.append(s)
        entry={'battery_id':row['battery_id'],'dataset':row['dataset'],
            'filename_family':re.sub(r'[_-]?\d+\.pkl$','',row['battery_id']),
            'valid_cycle_count':int(mask.sum()),'SOH100_real':float(.8+.2*s[99]),
            'SOH10_to100_change_real':float(.2*(s[99]-s[9]))}
        for channel,name in enumerate(('V','I','Q','coordinate')):
            values=curves[mask,channel].ravel();q=np.quantile(values,[.01,.5,.99])
            entry.update({f'{name}_zmean':float(values.mean()),f'{name}_zstd':float(values.std()),
                f'{name}_zq01':float(q[0]),f'{name}_zmedian':float(q[1]),f'{name}_zq99':float(q[2]),
                f'{name}_absz_gt3_fraction':float(np.mean(abs(values)>3)),f'{name}_absz_gt5_fraction':float(np.mean(abs(values)>5))})
        items.append(entry)
    return np.asarray(features),np.asarray(soh),items

def correlation(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid]
    if len(x)<5 or np.std(x)<1e-12 or np.std(y)<1e-12:return {'n':len(x),'spearman_r':float('nan')}
    return {'n':len(x),'spearman_r':float(spearmanr(x,y).statistic)}

def input_shift(sets,stats,task,run):
    root=c.ROOT/'results/n44_bmf_core/diagnostic';name=c.taskname(task)
    all_features={};items={};summary=[];correlations=[]
    for split,ds in sets.items():
        x,s,rr=summaries(ds);all_features[split]={'RAW':x,'SOH':s};items[split]=rr
        if split!='train':
            filename='metrics_by_battery.csv' if split=='inner' else 'source_validation_metrics_by_battery.csv'
            base={r['battery_id']:r for r in read(root/'M0'/name/'seed2024'/filename)}
            simple={r['battery_id']:r for r in read(root/'S1'/name/'seed2024'/filename)}
            for r in rr:
                b=base[r['battery_id']];s=simple[r['battery_id']]
                for key in ('mape_percent','tau50_mape_percent','tau100_mape_percent','tau200_mape_percent','window_500_5000_mape_percent','bias_encoded'):
                    r['M0_'+key]=float(b[key]);r['S1_'+key]=float(s[key])
                r['M0_minus_S1_mape_pp']=float(b['mape_percent'])-float(s['mape_percent'])
                r['M0_bias_real_soh']=.2*float(b['bias_encoded'])
    references={}
    # Quantile reference is derived from source-train standardized input only.
    for channel,label in enumerate(('V','I','Q','coordinate')):
        sampled=np.concatenate([row['curves'].numpy()[row['cycle_mask'].numpy().astype(bool),channel].ravel()[::17] for row in sets['train'].rows])
        lo,hi=np.quantile(sampled,[.01,.99]);references[label]={'source_z_q01':float(lo),'source_z_q99':float(hi),'deterministic_stride':17}
        for split,ds in sets.items():
            for row,item in zip(ds.rows,items[split]):
                values=row['curves'].numpy()[row['cycle_mask'].numpy().astype(bool),channel].ravel()
                item[label+'_outside_source_q01_q99_fraction']=float(np.mean((values<lo)|(values>hi)))
                # Source z-score was channel-wise across batteries/cycles/curve points.
                item[label+'_canonical_mean']=item[label+'_zmean']*float(stats['curve_std'][channel])+float(stats['curve_mean'][channel])
    for block in ('RAW','SOH'):
        imputer=SimpleImputer(strategy='median');scaler=StandardScaler()
        train=scaler.fit_transform(imputer.fit_transform(all_features['train'][block]))
        cov=LedoitWolf().fit(train);nn=NearestNeighbors(n_neighbors=2).fit(train)
        source_loo=nn.kneighbors(train)[0][:,1]/np.sqrt(train.shape[1]);reference=max(float(np.median(source_loo)),1e-12)
        for split,features in all_features.items():
            x=scaler.transform(imputer.transform(features[block]));distance=nn.kneighbors(x,n_neighbors=2 if split=='train' else 1)[0][:,-1]/np.sqrt(x.shape[1])
            mahal=np.sqrt(np.maximum(cov.mahalanobis(x),0)/x.shape[1])
            for item,d,m in zip(items[split],distance,mahal):
                item[block+'_source_nn_distance']=float(d);item[block+'_nn_over_source_LOO_median']=float(d/reference);item[block+'_source_shrunk_mahalanobis']=float(m)
        references[block+'_features']={'dimensions':train.shape[1],'source_LOO_median_distance':reference,
            'imputation_scaling_covariance_fit':'source-train only','coordinate_semantics':'fixed canonical curve index, not measured SOC'}
    for split,rr in items.items():
        c.cwrite(run/f'{split.upper()}_INPUT_SHIFT_BY_BATTERY.csv',rr)
        for domain in sorted({r['dataset'] for r in rr}):
            subset=[r for r in rr if r['dataset']==domain]
            item={'split':split,'domain':domain,'batteries':len(subset)}
            for key in subset[0]:
                if key in ('battery_id','dataset','filename_family'):continue
                values=np.asarray([r[key] for r in subset],float);good=np.isfinite(values)
                item[key+'_mean']=float(values[good].mean()) if good.any() else float('nan')
            summary.append(item)
            if split!='train':
                for feature in ('RAW_source_nn_distance','RAW_source_shrunk_mahalanobis','SOH_source_nn_distance','SOH100_real','SOH10_to100_change_real','V_outside_source_q01_q99_fraction','I_outside_source_q01_q99_fraction','Q_outside_source_q01_q99_fraction'):
                    for outcome in ('M0_mape_percent','M0_minus_S1_mape_pp'):
                        correlations.append(dict(split=split,domain=domain,feature=feature,outcome=outcome,
                            **correlation([r[feature] for r in subset],[r[outcome] for r in subset])))
    family=[]
    for label in sorted({r['filename_family'] for r in items['inner']}):
        rr=[r for r in items['inner'] if r['filename_family']==label]
        family.append({'filename_family':label,'not_verified_protocol_label':True,'n':len(rr),
            'M0_mape':float(np.mean([r['M0_mape_percent'] for r in rr])),
            'S1_mape':float(np.mean([r['S1_mape_percent'] for r in rr])),
            'M0_bias_real_soh':float(np.mean([r['M0_bias_real_soh'] for r in rr]))})
    c.cwrite(run/'INPUT_SHIFT_BY_DOMAIN.csv',summary);c.cwrite(run/'INPUT_ERROR_CORRELATIONS.csv',correlations);c.cwrite(run/'INNER_FILENAME_FAMILY_ERRORS.csv',family)
    c.jwrite(run/'SOURCE_SHIFT_REFERENCES.json',{'reference':references,'normalization_stats':{k:np.asarray(v).tolist() for k,v in stats.items()},
        'stats_sha256':c.metrics_prior.shash(stats),'future_labels_used_to_fit_transforms':False,
        'raw_source_files_reread':False,'normalization_mask_note':'Original N1 fit_stats includes all100 stored cycle slots; diagnostics report actual valid cycle counts.',
        'units_scope':'Canonical values reconstructed from the unchanged source-only z-score, not a new physical reprocessing.'})
