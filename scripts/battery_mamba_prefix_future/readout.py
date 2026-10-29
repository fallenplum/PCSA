"""Sealed fixed-prefix readout; matched seeds and protocol groups are paired."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import csv,hashlib,json
import numpy as np
from . import common as c
from scripts.condition_generalization import metrics as m
from scripts.condition_generalization import readout as old
SEEDS=(42,3407)
ARMS=('FlatMamba_Direct_A','HierMamba_Direct_A','HierMamba_Flow_A','HierGRU_Direct_A','HierGRU_Flow_A','HierMamba_Direct_B','HierMamba_Flow_B')
BASELINES=('Ridge_RAW_A','Ridge_S_A','Ridge_RAW_B','Ridge_S_B','KRR_RAW_B')
CONTRASTS=(('HierMamba_Flow_A','Ridge_RAW_A'),('HierMamba_Direct_A','Ridge_RAW_A'),
 ('HierMamba_Flow_B','Ridge_RAW_B'),('HierMamba_Direct_B','Ridge_RAW_B'),
 ('HierMamba_Flow_A','HierMamba_Direct_A'),('HierGRU_Flow_A','HierGRU_Direct_A'),
 ('HierMamba_Flow_A','HierGRU_Flow_A'),('HierMamba_Direct_A','HierGRU_Direct_A'),
 ('HierMamba_Direct_A','FlatMamba_Direct_A'),('HierMamba_Flow_B','HierMamba_Direct_B'),
 ('HierMamba_Flow_B','HierMamba_Flow_A'),('HierMamba_Direct_B','HierMamba_Direct_A'),
 ('HierMamba_Flow_B','KRR_RAW_B'))
POPULATIONS=('all','B_joint')
COUNTS=('registered_batteries','population_batteries','batteries','unsupported_batteries','points','groups')
RANGES=('prediction_min_scored','prediction_max_scored','prediction_min_future','prediction_max_future')
require,mean,sha=m.require,m.mean,c.sha
read,write=c.read,c.write

def anonymous(value):
    if isinstance(value,list):return [anonymous(v) for v in value]
    if isinstance(value,dict):
        require(not {"battery_id","battery_ids","ids"}.intersection(value),"CELL_ROWS_MUST_REMAIN_PRIVATE")
        return {("anonymous_"+k if k in ("split_group_id","original_experiment_group") else k):
            hashlib.sha256(str(v).encode()).hexdigest()[:16] if k in ("split_group_id","original_experiment_group") else anonymous(v)
            for k,v in value.items()}
    return value

def csv_write(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);rows=[anonymous(r) for r in rows]
    c.public_guard(rows)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator="\n");w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def _range(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return (min(values) if "min" in key else max(values)) if values else None

def _range_fields(rows):return {k:_range(rows,k) for k in RANGES}

def aggregate_rows(rows):
    buckets=defaultdict(list)
    for r in rows:buckets[(r['split'],r['model'],r['seed'],r['subset'],r['population'])].append(r)
    units=[];sources=[];groups=[]
    names=(*m.METRICS,*("cell_macro_"+k for k in m.METRICS))
    for (split,model,seed,subset,population),at in sorted(buckets.items(),key=lambda x:tuple(map(str,x[0]))):
        risk=m.aggregate(at)
        for window,value in risk.items():
            meta=dict(split=split,model=model,seed=seed,subset=subset,population=population,window=window)
            window_rows=[r for r in at if r['window']==window]
            units.append(dict(meta,**{k:value.get(k) for k in (*COUNTS,*names)},**_range_fields(window_rows)))
            for source,v in value['by_source'].items():
                sr=[r for r in window_rows if r['source_dataset']==source]
                sources.append(dict(meta,source_dataset=source,**{k:v.get(k) for k in (*COUNTS,*names)},**_range_fields(sr)))
            for v in value['by_group'].values():
                gr=[r for r in window_rows if r['source_dataset']==v['source_dataset'] and r['split_group_id']==v['split_group_id']]
                groups.append(dict(meta,**v,groups=int(v['batteries']>0),**_range_fields(gr)))
    return sources,groups,units

def overall_rows(units,contract):
    MLPS=contract["arms"];SPLITS=contract["splits"]
    buckets=defaultdict(list)
    for r in units:buckets[(r['model'],r['subset'],r['population'],r['window'])].append(r)
    result=[];metrics=(*m.METRICS,*("cell_macro_"+k for k in m.METRICS))
    for (model,subset,population,window),values in sorted(buckets.items()):
        expected=SEEDS if model in MLPS else (None,);byseed=[];missing=[]
        for seed in expected:
            at=[r for r in values if r['seed']==seed]
            if len(at)!=2 or {r['split'] for r in at}!=set(SPLITS):
                missing.extend(s+'/'+model+'/'+str(seed) for s in SPLITS if s not in {r['split'] for r in at});continue
            byseed.append(dict(scope='G',model=model,seed=seed,subset=subset,population=population,window=window,
                aggregation='equal_G_risks',**{n:sum(r[n] for r in at) for n in COUNTS},
                **{n:mean(r[n] for r in at) if all(r[n] is not None for r in at) else None for n in metrics},**_range_fields(at)))
        result.extend(byseed);ok=len(byseed)==len(expected) and not missing
        same=ok and all(len({r[n] for r in byseed})==1 for n in COUNTS)
        result.append(dict(scope='G',model=model,seed='mean',subset=subset,population=population,window=window,
            aggregation='equal_G_then_seed_risks_no_prediction_ensemble',status='COMPLETE' if same else 'EXECUTION_LIMITED',
            missing_units=missing,seed_count=len(byseed),**{n:byseed[0][n] if same else None for n in COUNTS},
            **{n:mean(r[n] for r in byseed) if ok and all(r[n] is not None for r in byseed) else None for n in metrics},**_range_fields(byseed)))
    return result

def one_contrast(rows,candidate,baseline,*,subset="all",population,window,contract):
    MLPS=contract["arms"];SPLITS=contract["splits"];SOURCES=(contract["source"],)
    seeds=SEEDS if candidate in MLPS or baseline in MLPS else (None,)
    at=[r for r in rows if r['subset']==subset and r['population']==population and r['window']==window and r['model'] in (candidate,baseline)]
    units=defaultdict(dict)
    for r in at:units[(r['split'],r['model'],r['seed'])][r['battery_id']]=r
    missing=[];pairs=[]
    for split in SPLITS:
        for seed in seeds:
            a=units.get((split,candidate,seed if candidate in MLPS else None))
            b=units.get((split,baseline,seed if baseline in MLPS else None))
            if a is None or b is None:
                missing.append(split+'/'+candidate+'/'+baseline+'/'+str(seed));continue
            require(set(a)==set(b),'PAIRED_CELL_IDENTITIES_DIFFER')
            for bid in sorted(a):
                ca,ba=a[bid],b[bid]
                require(all(ca[k]==ba[k] for k in ('source_dataset','split_group_id','points','in_population')),'PAIRED_SUPPORT_CHANGED')
                if not ca['in_population'] or not ca['points']:continue
                pairs.append(dict(split=split,seed=seed,source_dataset=ca['source_dataset'],split_group_id=ca['split_group_id'],
                    battery_id=bid,points=ca['points'],candidate_mae=ca['mae'],baseline_mae=ba['mae']))
    meta=dict(scope='G',candidate=candidate,baseline=baseline,contrast=candidate+' - '+baseline,subset=subset,population=population,window=window,
        deterministic_baseline_reused_across_seeds=baseline not in MLPS and seeds!=(None,))
    if missing:return dict(meta,status='EXECUTION_LIMITED',missing=missing),[]
    if not pairs:return dict(meta,status='NOT_ESTIMABLE',missing=[],paired_batteries=0,tested_groups=0,points=0),[]
    groups=defaultdict(list)
    for r in pairs:groups[(r['split'],r['source_dataset'],r['split_group_id'],r['seed'])].append(r)
    groupseed=[]
    for (split,source,group,seed),cells in sorted(groups.items(),key=lambda x:tuple(map(str,x[0]))):
        groupseed.append(dict(split=split,source_dataset=source,split_group_id=group,seed=seed,
            candidate_mae=mean(r['candidate_mae'] for r in cells),baseline_mae=mean(r['baseline_mae'] for r in cells),
            batteries=len(cells),points=sum(r['points'] for r in cells)))
    def hierarchy(values):
        source=defaultdict(list)
        for r in values:source[(r['split'],r['source_dataset'],r['seed'])].append(r)
        layer=[dict(split=s,source_dataset=d,seed=k,candidate_mae=mean(r['candidate_mae'] for r in v),baseline_mae=mean(r['baseline_mae'] for r in v)) for (s,d,k),v in source.items()]
        if not layer:return None
        byseed=defaultdict(list)
        for r in layer:byseed[r['seed']].append(r)
        values=[]
        for v in byseed.values():
            byg=defaultdict(list)
            for r in v:byg[r['split']].append(r)
            values.append({n:mean(mean(r[n] for r in z) for z in byg.values()) for n in ('candidate_mae','baseline_mae')})
        value={n:mean(r[n] for r in values) for n in ('candidate_mae','baseline_mae')}
        gain=value['baseline_mae']-value['candidate_mae']
        return dict(value,gain_abs=gain,gain_rel=gain/value['baseline_mae'] if value['baseline_mae']>0 else None)
    value=hierarchy(groupseed)
    combined=defaultdict(list)
    for r in groupseed:combined[(r['split'],r['source_dataset'],r['split_group_id'])].append(r)
    grouprows=[]
    for (split,source,group),items in sorted(combined.items()):
        require(len(items)==len(seeds) and {r['seed'] for r in items}==set(seeds),'GROUP_MISSING_PAIRED_SEED')
        g=hierarchy(items)
        grouprows.append(dict(meta,split=split,source_dataset=source,split_group_id=group,**g,
            batteries=items[0]['batteries'],points=items[0]['points'],seed_count=len(seeds)))
    bysplit={s:hierarchy([r for r in groupseed if r['split']==s]) for s in SPLITS}
    byseed={str(s):hierarchy([r for r in groupseed if r['seed']==s]) for s in seeds}
    bysource={s:hierarchy([r for r in groupseed if r['source_dataset']==s]) for s in SOURCES}
    cell_buckets=defaultdict(list)
    for r in pairs:cell_buckets[(r['split'],r['battery_id'])].append(r)
    cell_improved={key:mean(r['candidate_mae'] for r in v)<mean(r['baseline_mae'] for r in v) for key,v in cell_buckets.items()}
    cell_by_split={s:mean(v for (g,_),v in cell_improved.items() if g==s) for s in SPLITS}
    cell_by_seed={str(k):mean(r['candidate_mae']<r['baseline_mae'] for r in pairs if r['seed']==k) for k in seeds}
    return dict(meta,status='COMPLETE',missing=[],**value,candidate_minus_baseline=-value['gain_abs'],
        improved_batteries=sum(cell_improved.values()),improved_battery_fraction=mean(cell_improved.values()),
        improved_battery_fraction_by_split=cell_by_split,improved_battery_fraction_by_seed=cell_by_seed,
        by_split=bysplit,by_seed=byseed,by_source=bysource,
        paired_batteries=sum(r['batteries'] for r in grouprows),points=sum(r['points'] for r in grouprows),
        tested_groups=len(grouprows),improved_groups=sum(r['gain_abs']>0 for r in grouprows),
        improved_group_fraction=mean(r['gain_abs']>0 for r in grouprows)),grouprows

def bootstrap_pairs(rows):
    """Seed risks are averaged before resampling the same paired protocol group."""
    buckets=defaultdict(list)
    for r in rows:buckets[(r['candidate'],r['baseline'],r['subset'],r['population'],r['window'])].append(r)
    rng=np.random.default_rng(20261029);result=[]
    for (candidate,baseline,subset,population,window),values in sorted(buckets.items()):
        strata=defaultdict(list)
        for r in values:strata[(r['split'],r['source_dataset'])].append(r)
        sampled=[];support=[]
        for (split,source),v in sorted(strata.items()):
            v=sorted(v,key=lambda r:r['split_group_id']);xy=np.asarray([[r['candidate_mae'],r['baseline_mae']] for r in v],np.float64)
            selected=rng.integers(0,len(v),size=(2000,len(v)));sampled.append(xy[selected].mean(1))
            support.append(dict(split=split,source_dataset=source,groups=len(v),interval_unstable=len(v)<6))
        # One source currently; preserve source-then-G equal risk hierarchy.
        bysplit=defaultdict(list)
        for ((split,_),_),values2 in zip(sorted(strata.items()),sampled):bysplit[split].append(values2)
        risks=np.stack([np.stack(v).mean(0) for v in bysplit.values()]).mean(0)
        gain=risks[:,1]-risks[:,0];relative=np.divide(gain,risks[:,1],out=np.full_like(gain,np.nan),where=risks[:,1]>0)
        require(np.isfinite(gain).all(),'NONFINITE_BOOTSTRAP_RISK')
        rel=np.quantile(relative,(.025,.975)).tolist() if np.isfinite(relative).all() else None
        ci=np.quantile(gain,(.025,.975)).tolist()
        result.append(dict(scope='G',candidate=candidate,baseline=baseline,subset=subset,population=population,window=window,
            resamples=2000,seed=20261029,sampling_unit='protocol_pair_within_source_G',support=support,
            gain_abs_ci95=ci,gain_rel_ci95=rel,candidate_minus_baseline_ci95=[-ci[1],-ci[0]],
            interval_unstable=any(r['interval_unstable'] for r in support),seed_risks_averaged_before_resampling=True,
            all_arms_paired=True,training_selection_uncertainty_included=False,new_blind_test=False))
    return result


def contract_for(source,splits,arms,baselines):
    require(source in ('ISU_ILCC','MATR') and len(splits)>0 and len(set(splits))==len(splits),'REGISTERED_SOURCE_SPLITS_REQUIRED')
    require(set(arms)<=set(ARMS) and len(set(arms))==len(arms) and len(arms)>0,'REGISTERED_NEURAL_ARMS_REQUIRED')
    require(set(baselines)<=set(BASELINES) and len(set(baselines))==len(baselines),'REGISTERED_BASELINES_REQUIRED')
    models=set(arms)|set(baselines)
    comparisons=[p for p in CONTRASTS if set(p)<=models]
    # P3 requires the stronger predeclared S baseline as well as RAW.
    for budget in ('A','B') if source=='MATR' else ():
        pair=('HierMamba_Flow_'+budget,'Ridge_S_'+budget)
        if set(pair)<=models:comparisons.append(pair)
    return {'source':source,'splits':tuple(splits),'arms':tuple(arms),'baselines':tuple(baselines),'contrasts':tuple(comparisons)}


def identity(u):
    model=u.get('model',u.get('arm'));seed=u.get('seed')
    require(model in (*ARMS,*BASELINES),'UNKNOWN_MAMBA_READOUT_IDENTITY')
    require(seed in SEEDS if model in ARMS else seed is None,'DETERMINISTIC_BASELINE_SEED_IDENTITY_CHANGED')
    require(u.get('budget',model.rsplit('_',1)[-1])==model.rsplit('_',1)[-1],'INFORMATION_BUDGET_IDENTITY_CHANGED')
    return u.get('source'),u['split'],model,seed


def validate_selection(path,digest,specs,contract):
    require(sha(path)==digest,'SELECTION_BYTES_CHANGED')
    seal=read(path);require(seal.get('status')=='COMPLETE','ALL_PHASE_SELECTIONS_MUST_BE_SEALED')
    units=seal.get('readout_units',[])
    expected={(contract['source'],s,a,k) for s in contract['splits'] for a in contract['arms'] for k in SEEDS}
    expected|={(contract['source'],s,a,None) for s in contract['splits'] for a in contract['baselines']}
    declared=[identity(u) for u in units];actual=[identity(s) for s in specs]
    require(len(declared)==len(set(declared)) and set(declared)==expected,'EXACT_SEALED_READOUT_ROSTER_REQUIRED')
    require(len(actual)==len(set(actual)) and set(actual)==expected,'ALL_REGISTERED_IDENTITIES_OR_FAILURE_PLACEHOLDERS_REQUIRED')
    mapping={identity(u):u for u in units}
    for s in specs:
        u=mapping[identity(s)]
        require(u.get('status') in ('COMPLETE','SELECTED','REUSED','FAILED','EXECUTION_LIMITED','NO_QUERY_SUPERVISION'),'NONTERMINAL_SELECTION')
        if s.get('status')=='READOUT_FAILED':require(bool(s.get('failure_reason')),'FAILED_READOUT_REASON_REQUIRED')
        else:require(u['status'] in ('COMPLETE','SELECTED','REUSED'),'FAILED_SELECTION_CANNOT_HAVE_SUCCESSFUL_ARCHIVE')
    return seal


def score_archive(z,spec,source):
    require('queries' in z and 'query_cycles' in z and np.array_equal(z['query_cycles'],c.query_cycles()),'FROZEN_128_QUERY_GRID_REQUIRED')
    prediction,target,mask,ids,sources,groups=old.archive_fields(z)
    mask=m.valid_mask(mask)
    require(np.array_equal(mask,m.valid_mask(mask,z.get('capacity_state'))),'PRECERTIFIED_V1_1_CAPACITY_SUPPORT_REQUIRED')
    require(set(map(str,sources))=={source},'SOURCE_ARCHIVE_IDENTITY_CHANGED')
    require(np.isfinite(prediction[:,100:]).all(),'NONFINITE_FUTURE_PREDICTION_NO_CLIPPING_ALLOWED')
    rows=[]
    for population in POPULATIONS:
        members=np.ones(len(ids),bool) if population=='all' else m.joint_population(mask)
        _,risk=m.score(prediction,target,mask,ids,sources,groups,members=members)
        for i in range(len(ids)):
            for j,(window,(start,stop)) in enumerate(m.WINDOWS.items()):
                row=risk[i*len(m.WINDOWS)+j]
                native=.8+.2*np.asarray(prediction[i,start:stop],np.float64)
                scored=native[mask[i,start:stop]] if members[i] else np.empty(0)
                row.update(split=spec['split'],model=spec['model'],seed=spec.get('seed'),subset='all',population=population,
                    prediction_min_scored=float(scored.min()) if len(scored) else None,
                    prediction_max_scored=float(scored.max()) if len(scored) else None,
                    prediction_min_future=float(native.min()) if members[i] else None,
                    prediction_max_future=float(native.max()) if members[i] else None)
                rows.append(row)
    return rows


def paired_contrasts(rows,contract):
    summaries=[];groups=[]
    for candidate,baseline in contract['contrasts']:
        for population in POPULATIONS:
            for window in m.WINDOWS:
                a,b=one_contrast(rows,candidate,baseline,population=population,window=window,contract=contract)
                if a.get('status')=='COMPLETE' and any(a['by_split'].get(s) is None for s in contract['splits']):
                    a.update(status='INSUFFICIENT_WINDOW_SUPPORT',unsupported_splits=[s for s in contract['splits'] if a['by_split'].get(s) is None]);b=[]
                summaries.append(a);groups.extend(b)
    return summaries,groups


def head_interaction(rows,contract):
    needed={'HierMamba_Flow_A','HierMamba_Direct_A','HierGRU_Flow_A','HierGRU_Direct_A'}
    if not needed<=set(contract['arms']):return [],[]
    results=[];group_rows=[];rng=np.random.default_rng(20261029)
    for population in POPULATIONS:
        for window in m.WINDOWS:
            a,ga=one_contrast(rows,'HierMamba_Flow_A','HierMamba_Direct_A',population=population,window=window,contract=contract)
            b,gb=one_contrast(rows,'HierGRU_Flow_A','HierGRU_Direct_A',population=population,window=window,contract=contract)
            base={'population':population,'window':window,'definition':'(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)',
                'causal_or_pure_capacity_claim':False,'source':contract['source']}
            if a['status']!='COMPLETE' or b['status']!='COMPLETE' or any(
                x['by_split'].get(s) is None for x in (a,b) for s in contract['splits']):
                results.append(dict(base,status='EXECUTION_LIMITED'));continue
            bm={(g['split'],g['source_dataset'],g['split_group_id']):g for g in gb}
            grouped=defaultdict(list)
            for g in ga:
                key=(g['split'],g['source_dataset'],g['split_group_id']);h=bm[key]
                require(g['batteries']==h['batteries'] and g['points']==h['points'],'INTERACTION_GROUP_SUPPORT_CHANGED')
                value=g['gain_abs']-h['gain_abs'];grouped[g['split']].append(value)
                group_rows.append(dict(base,split=g['split'],split_group_id=g['split_group_id'],source_dataset=g['source_dataset'],
                    mamba_head_gain=g['gain_abs'],gru_head_gain=h['gain_abs'],interaction=value,batteries=g['batteries'],points=g['points']))
            values=[]
            for split in contract['splits']:
                x=np.asarray(grouped[split],np.float64)
                ix=rng.integers(0,len(x),size=(2000,len(x)));values.append(x[ix].mean(1))
            bs=np.stack(values).mean(0)
            results.append(dict(base,status='COMPLETE',interaction=a['gain_abs']-b['gain_abs'],
                by_split={s:a['by_split'][s]['gain_abs']-b['by_split'][s]['gain_abs'] for s in contract['splits']},
                by_seed={str(k):a['by_seed'][str(k)]['gain_abs']-b['by_seed'][str(k)]['gain_abs'] for k in SEEDS},
                bootstrap_ci95=np.quantile(bs,(.025,.975)).tolist(),resamples=2000,seed=20261029,
                paired_batteries=a['paired_batteries'],tested_groups=a['tested_groups'],points=a['points'],
                seeds_paired_and_averaged_before_resampling=True))
    return results,group_rows


def run_readout(specs,*,selection_path,selection_sha256,output_dir,private_dir,source='ISU_ILCC',
                splits=('G1','G2'),arms=ARMS,baseline_models=BASELINES,execution_flags=None,scope=None):
    contract=contract_for(source,splits,arms,baseline_models)
    validate_selection(selection_path,selection_sha256,specs,contract)
    output_dir,private_dir=Path(output_dir),Path(private_dir)
    identity_hash=c.canonical_sha({'source':source,'splits':list(splits),'arms':list(arms),'baselines':list(baseline_models),
        'specs':[{k:s.get(k) for k in ('source','split','model','seed','budget','sha256','status','failure_reason')} for s in specs]})
    marker=output_dir/'READOUT_COMPLETE.json'
    if marker.exists():
        done=read(marker);require(done['selection_sha256']==selection_sha256 and done['readout_identity_sha256']==identity_hash,'READOUT_IDENTITY_CHANGED')
        for s in specs:
            if s.get('status')!='READOUT_FAILED':require(sha(s['path'])==s['sha256'],'PREDICTION_ARCHIVE_CHANGED')
        require(all(sha(output_dir/n)==h for n,h in done['public_sha256'].items()),'READOUT_ARTIFACT_CHANGED')
        require(all(sha(private_dir/n)==h for n,h in done['private_sha256'].items()),'PRIVATE_READOUT_ARTIFACT_CHANGED');return done
    rows=[];failures=[];supports={}
    for spec in specs:
        if spec.get('status')=='READOUT_FAILED':
            failures.append({k:spec.get(k) for k in ('source','split','model','seed','status','failure_reason')});continue
        require(sha(spec['path'])==spec['sha256'],'PREDICTION_ARCHIVE_CHANGED')
        with np.load(spec['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files}
        require(spec.get('target_support','V1.1')=='V1.1','FROZEN_V1_1_SUPPORT_REQUIRED')
        require('anchor' in archive and np.asarray(archive['anchor']).shape==(len(archive['ids']),)
            and np.isfinite(archive['anchor']).all(),'EXPLICIT_OWN_ANCHOR_ARCHIVE_REQUIRED')
        support=c.canonical_sha({'target_support':old.support_identity(archive),
            'anchor':c.array_sha({'anchor':np.asarray(archive['anchor'],np.float64)})})
        require(supports.setdefault(spec['split'],support)==support,'SAME_SPLIT_TARGET_MASK_IDS_OR_ORDER_CHANGED')
        rows.extend(score_archive(archive,spec,source))
    sources,groups,units=aggregate_rows(rows);overall=overall_rows(units,contract)
    paired,group_pairs=paired_contrasts(rows,contract);bootstrap=bootstrap_pairs(group_pairs)
    interaction,interaction_groups=head_interaction(rows,contract)
    flags=dict(execution_flags or {},readout_failures=failures)
    from .decision import decide
    decision=decide(paired,bootstrap,source=source,splits=tuple(splits),arms=tuple(arms),
        baseline_models=tuple(baseline_models),interaction=interaction,execution_flags=flags,scope=scope)
    c.public_guard(decision)
    private_dir.mkdir(parents=True,exist_ok=True);cellpath=private_dir/'TEST_CELL_RISKS.jsonl'
    with cellpath.open('w',encoding='utf8',newline='\n') as f:
        for row in rows:f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
    tables={'TEST_BY_SOURCE_SPLIT_SEED.csv':sources,'TEST_BY_GROUP.csv':groups,'TEST_BY_SPLIT_SEED.csv':units,
        'TEST_OVERALL.csv':overall,'PAIRED_CONTRASTS.csv':paired,'PAIRED_PROTOCOL_GROUPS.csv':group_pairs,
        'HEAD_GAIN_INTERACTION.csv':interaction,'HEAD_GAIN_INTERACTION_BY_GROUP.csv':interaction_groups}
    for name,table in tables.items():csv_write(output_dir/name,table)
    write(output_dir/'BOOTSTRAP.json',{'status':'COMPLETE','intervals':bootstrap,'resamples':2000,'seed':20261029,
        'seeds_paired_not_independent_batteries':True,'confidence_interval_is_resource_gate':False,'auxiliary_multiplicity_corrected':False})
    write(output_dir/'RESEARCH_DECISION.json',decision)
    names=[*tables,'BOOTSTRAP.json','RESEARCH_DECISION.json']
    done={'status':'COMPLETE','readout_status':'PARTIAL' if failures else 'COMPLETE','source':source,
        'selection_sha256':selection_sha256,'readout_identity_sha256':identity_hash,'registered_units':len(specs),
        'scored_archives':len(specs)-len(failures),'readout_failures':failures,'cell_risk_rows':len(rows),
        'support_identity_by_split':supports,'public_sha256':{n:sha(output_dir/n) for n in names},
        'private_sha256':{cellpath.name:sha(cellpath)},'deterministic_baselines_not_independent_seeds':True,
        'new_candidates_or_thresholds_selected_from_test':False,'private_arrays_published':False}
    write(marker,done);return done

