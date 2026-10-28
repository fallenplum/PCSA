"""Sealed three-layer readout for the train-zero numerical repair.

The original native-error scorer and interpolator are unchanged. Subsets are
defined by prefix inputs, never by labels, errors, or the guard's benefit.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.condition_generalization import metrics as m
from scripts.condition_generalization import readout as old

SEEDS=(42,3407)
SPLITS=("G1","G2")
SOURCES=("ISU_ILCC",)
MLPS=tuple(layer+"-Summary-MLP-"+arm for layer in ("Old","Intervention","Guard") for arm in ("NM","AM"))
RIDGES=tuple(layer+"-Ridge-"+arm for layer in ("Old","Guard") for arm in ("S+M","A+M"))
PRIMARY=("Guard-Summary-MLP-AM","Guard-Ridge-A+M")
CONTRASTS=(PRIMARY,
    ("Guard-Summary-MLP-AM","Guard-Summary-MLP-NM"),
    ("Guard-Summary-MLP-AM","Old-Summary-MLP-AM"),
    ("Guard-Summary-MLP-NM","Old-Summary-MLP-NM"),
    ("Intervention-Summary-MLP-AM","Old-Summary-MLP-AM"),
    ("Intervention-Summary-MLP-NM","Old-Summary-MLP-NM"),
    ("Guard-Summary-MLP-AM","Intervention-Summary-MLP-AM"),
    ("Guard-Summary-MLP-NM","Intervention-Summary-MLP-NM"),
    ("Guard-Ridge-A+M","Old-Ridge-A+M"),
    ("Guard-Ridge-S+M","Old-Ridge-S+M"))
SUBSETS=("all","affected","unaffected")
POPULATIONS=("all","B_joint")
RANGES=("prediction_min_scored","prediction_max_scored","prediction_min_future","prediction_max_future")
COUNTS=("registered_batteries","population_batteries","batteries","unsupported_batteries","points","groups")
require,mean,sha=m.require,m.mean,old.sha

def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    tmp.replace(p)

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
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator="\n");w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def registered_units():
    return {(s,a,k) for s in SPLITS for a in MLPS for k in SEEDS}|{(s,a,None) for s in SPLITS for a in RIDGES}

def identity(unit):
    s,a,k=unit.get("split"),unit.get("model",unit.get("arm")),unit.get("seed")
    require(s in SPLITS and a in (*MLPS,*RIDGES),"UNKNOWN_REPAIR_READOUT_IDENTITY")
    require(k in SEEDS if a in MLPS else k is None,"MODEL_SEED_IDENTITY_CHANGED")
    return s,a,k

def validate_selection(path,digest,specs):
    require(sha(path)==digest,"SELECTION_BYTES_CHANGED")
    seal=read(path);require(seal.get("status") in ("COMPLETE","SELECTION_COMPLETE"),"SELECTION_NOT_COMPLETE")
    units=seal.get("units",[])
    require(len(units)==32 and {identity(u) for u in units}==registered_units(),"EXACT_32_LAYERED_SELECTION_UNITS_REQUIRED")
    terminal=("COMPLETE","SELECTED","REUSED","FAILED","EXECUTION_LIMITED","NO_QUERY_SUPERVISION","SKIPPED")
    require(all(u.get("status") in terminal for u in units),"UNFINISHED_SELECTION_UNIT")
    success={identity(u) for u in units if u["status"] in ("COMPLETE","SELECTED","REUSED")}
    actual=[identity(s) for s in specs]
    require(len(actual)==len(set(actual)) and success<=set(actual)<=registered_units(),"SPECS_MUST_INCLUDE_ALL_SEALED_SUCCESSFUL_UNITS")
    require(all(s.get('status')=='READOUT_FAILED' or identity(s) in success for s in specs),
        'FAILED_SELECTION_CAN_ONLY_HAVE_EXPLICIT_FAILED_READOUT_PLACEHOLDER')
    return seal

def _range(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return (min(values) if "min" in key else max(values)) if values else None

def _range_fields(rows):return {k:_range(rows,k) for k in RANGES}

def affected_array(entry,ids):
    require(isinstance(entry,dict) and "ids" in entry and "affected" in entry,"INPUT_DEFINED_AFFECTED_MAPPING_REQUIRED")
    given=np.asarray(entry["ids"]).astype(str);values=np.asarray(entry["affected"])
    require(np.array_equal(given,np.asarray(ids).astype(str)) and len(set(given))==len(given),"AFFECTED_MAPPING_COHORT_OR_ORDER_CHANGED")
    require(values.dtype==np.bool_ and values.shape==(len(ids),),"AFFECTED_MAPPING_REQUIRES_BOOL_B")
    return values

def score_archive(archive,*,split,model,seed,affected):
    pred,target,mask,ids,sources,groups=old.archive_fields(archive)
    mask=m.valid_mask(mask)
    is_affected=affected_array(affected,ids);joint=m.joint_population(mask)
    rows=[]
    for subset in SUBSETS:
        members=np.ones(len(ids),bool) if subset=="all" else is_affected if subset=="affected" else ~is_affected
        for population in POPULATIONS:
            chosen=members & (joint if population=="B_joint" else True)
            _,risk=m.score(pred,target,mask,ids,sources,groups,members=chosen)
            for i,cell in enumerate(ids):
                for w,(start,stop) in m.WINDOWS.items():
                    r=risk[i*len(m.WINDOWS)+list(m.WINDOWS).index(w)]
                    valid=mask[i,start:stop] if chosen[i] else np.zeros(stop-start,bool)
                    native=.8+.2*np.asarray(pred[i,start:stop],np.float64)
                    observed=native[valid]
                    r.update(split=split,model=model,seed=seed,subset=subset,population=population,
                        input_affected=bool(is_affected[i]),prediction_min_scored=float(observed.min()) if len(observed) else None,
                        prediction_max_scored=float(observed.max()) if len(observed) else None,
                        prediction_min_future=float(native.min()) if chosen[i] else None,
                        prediction_max_future=float(native.max()) if chosen[i] else None)
                    rows.append(r)
    return rows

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

def overall_rows(units):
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

def one_contrast(rows,candidate,baseline,*,subset,population,window):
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
    return dict(meta,status='COMPLETE',missing=[],**value,candidate_minus_baseline=-value['gain_abs'],
        by_split=bysplit,by_seed=byseed,by_source=bysource,
        paired_batteries=sum(r['batteries'] for r in grouprows),points=sum(r['points'] for r in grouprows),
        tested_groups=len(grouprows),improved_groups=sum(r['gain_abs']>0 for r in grouprows),
        improved_group_fraction=mean(r['gain_abs']>0 for r in grouprows)),grouprows

def paired_contrasts(rows):
    summaries=[];groups=[]
    for candidate,baseline in CONTRASTS:
        for subset in SUBSETS:
            for population in POPULATIONS:
                for window in m.WINDOWS:
                    a,b=one_contrast(rows,candidate,baseline,subset=subset,population=population,window=window)
                    summaries.append(a);groups.extend(b)
    return summaries,groups

def bootstrap_pairs(rows):
    """Seed risks are averaged before resampling the same paired protocol group."""
    buckets=defaultdict(list)
    for r in rows:buckets[(r['candidate'],r['baseline'],r['subset'],r['population'],r['window'])].append(r)
    rng=np.random.default_rng(20261028);result=[]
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
            resamples=2000,seed=20261028,sampling_unit='protocol_pair_within_source_G',support=support,
            gain_abs_ci95=ci,gain_rel_ci95=rel,candidate_minus_baseline_ci95=[-ci[1],-ci[0]],
            interval_unstable=any(r['interval_unstable'] for r in support),seed_risks_averaged_before_resampling=True,
            all_arms_paired=True,training_selection_uncertainty_included=False,new_blind_test=False))
    return result

def unaffected_invariance(archives,affected,*,atol,rtol):
    rows=[]
    for split in SPLITS:
        for arm in ('NM','AM'):
            for seed in SEEDS:
                key=(split,'Old-Summary-MLP-'+arm,seed);newkey=(split,'Intervention-Summary-MLP-'+arm,seed)
                if key not in archives or newkey not in archives:
                    rows.append(dict(split=split,arm=arm,seed=seed,status='EXECUTION_LIMITED'));continue
                a,b=archives[key],archives[newkey];ids=a['ids'];keep=~affected_array(affected[split],ids)
                require(np.array_equal(ids,b['ids']),'INTERVENTION_COHORT_CHANGED')
                item=dict(split=split,arm=arm,seed=seed,unaffected_batteries=int(keep.sum()),atol=atol,rtol=rtol,
                    absolute_bound_required=True)
                passes=[]
                for field in ('queries','prediction'):
                    require(field in a and field in b,'INTERVENTION_QUERY_AND_DENSE_ARCHIVES_REQUIRED')
                    x,y=np.asarray(a[field])[keep],np.asarray(b[field])[keep]
                    difference=float(np.max(np.abs(x-y),initial=0.))
                    close=bool(np.allclose(x,y,atol=atol,rtol=rtol));absolute=difference<=atol
                    item[field+'_bitwise_equal']=bool(np.array_equal(x,y));item[field+'_max_absolute_difference']=difference
                    item[field+'_allclose']=close;item[field+'_absolute_bound_pass']=absolute;passes.append(close and absolute)
                rows.append(dict(item,status='PASS' if all(passes) else 'FAIL'))
    return rows

def run_readout(specs,*,selection_path,selection_sha256,output_dir,private_dir,affected,
                scope=None,execution_flags=None,fixed_tolerance=1e-6,rtol=1e-6):
    seal=validate_selection(selection_path,selection_sha256,specs)
    output_dir,private_dir=Path(output_dir),Path(private_dir);marker=output_dir/'READOUT_COMPLETE.json'
    affected_digest=hashlib.sha256(json.dumps({s:{'ids':list(map(str,v['ids'])),'affected':np.asarray(v['affected']).astype(bool).tolist()} for s,v in affected.items()},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if marker.exists():
        done=read(marker);require(done['selection_sha256']==selection_sha256 and done['affected_definition_sha256']==affected_digest,'READOUT_IDENTITY_CHANGED')
        require(all(sha(output_dir/n)==h for n,h in done['public_sha256'].items()),'READOUT_ARTIFACT_CHANGED');return done
    rows=[];failures=[];supports={};archives={}
    for spec in specs:
        key=identity(spec)
        if spec.get('status')=='READOUT_FAILED':
            require(bool(spec.get('failure_reason')),'FAILED_READOUT_REASON_REQUIRED');failures.append({k:spec.get(k) for k in ('split','model','seed','status','failure_reason')});continue
        require(sha(spec['path'])==spec['sha256'],'PREDICTION_ARCHIVE_CHANGED')
        with np.load(spec['path'],allow_pickle=False) as z:archive={k:z[k] for k in z.files}
        require(spec.get('target_support','V1.1')=='V1.1','V1_1_REQUIRED')
        support=old.support_identity(archive);require(supports.setdefault(key[0],support)==support,'SAME_SPLIT_TARGET_COHORT_OR_MASK_CHANGED')
        archives[key]=archive
        rows.extend(score_archive(archive,split=key[0],model=key[1],seed=key[2],affected=affected[key[0]]))
    sources,groups,units=aggregate_rows(rows);overall=overall_rows(units)
    contrasts,group_pairs=paired_contrasts(rows);bootstrap=bootstrap_pairs(group_pairs)
    invariance=unaffected_invariance(archives,affected,atol=float(fixed_tolerance),rtol=float(rtol))
    flags=dict(execution_flags or {},readout_failures=failures,unaffected_forward_checks=invariance)
    from .decision import decide
    decision=decide(contrasts,bootstrap,execution_flags=flags,scope=scope)
    private_dir.mkdir(parents=True,exist_ok=True);riskpath=private_dir/'TEST_CELL_RISKS.jsonl'
    with riskpath.open('w',encoding='utf-8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
    tables={'TEST_BY_SOURCE_SPLIT_SEED.csv':sources,'TEST_BY_GROUP.csv':groups,'TEST_BY_SPLIT_SEED.csv':units,
        'TEST_OVERALL.csv':overall,'PAIRED_CONTRASTS.csv':contrasts,'PAIRED_PROTOCOL_GROUPS.csv':group_pairs,
        'UNAFFECTED_OUTPUT_INVARIANCE.csv':invariance}
    for name,table in tables.items():csv_write(output_dir/name,table)
    write(output_dir/'BOOTSTRAP.json',dict(status='COMPLETE',intervals=bootstrap,resamples=2000,seed=20261028,
        confidence_interval_is_resource_gate=False,auxiliary_multiplicity_corrected=False))
    write(output_dir/'RESEARCH_DECISION.json',decision)
    names=[*tables,'BOOTSTRAP.json','RESEARCH_DECISION.json']
    done=dict(status='COMPLETE',readout_status='PARTIAL' if failures or len(specs)!=32 else 'COMPLETE',
        selection_sha256=selection_sha256,affected_definition_sha256=affected_digest,registered_units=32,
        prediction_archives=len(specs),scored_archives=len(archives),readout_failures=failures,
        cell_risk_rows=len(rows),support_identity_by_split=supports,
        public_sha256={n:sha(output_dir/n) for n in names},private_sha256={riskpath.name:sha(riskpath)},
        subset_definition='FULL_old_FP64_prefix_any_J0_not_equal_zero_no_labels',
        new_model_or_threshold_selection_from_test=False,private_arrays_published=False)
    write(marker,done);return done
