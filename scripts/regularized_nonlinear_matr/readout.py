"""Selected deterministic predictors only; independent source-wise group readout."""
from __future__ import annotations
from collections import defaultdict
import csv,hashlib,json
from pathlib import Path
import numpy as np
from . import common as c
from scripts.condition_generalization import metrics as m
from scripts.condition_generalization.readout import archive_fields,support_identity

MODELS=('L-SM','K-SM','L-FULL','K-FULL')
CONTRASTS=(('K-FULL','L-FULL'),('L-FULL','L-SM'),('K-FULL','K-SM'))
POPULATIONS=('all','B_joint')
BOOTSTRAP_SEED=20261029
COUNTS=('registered_batteries','population_batteries','batteries','unsupported_batteries','points','groups')
RANGES=('prediction_min_scored','prediction_max_scored','prediction_min_future','prediction_max_future')

def anonymous(value):
    if isinstance(value,list):return [anonymous(v) for v in value]
    if isinstance(value,dict):
        c.require(not {'battery_id','battery_ids','ids'}.intersection(value),'CELL_ROWS_REMAIN_PRIVATE')
        return {('anonymous_protocol_group' if k=='split_group_id' else k):
            hashlib.sha256(str(v).encode()).hexdigest()[:16] if k=='split_group_id' else anonymous(v) for k,v in value.items()}
    return value

def csv_write(path,rows,*,private=False):
    rows=list(rows) if private else anonymous(list(rows));p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def identity(s):
    c.require(s.get('source') in ('ISU_ILCC','MATR') and s.get('model') in MODELS and s.get('seed') is None,'REGISTERED_DETERMINISTIC_IDENTITY_REQUIRED')
    return s['source'],s['split'],s['model']

def validate_selection(path,digest,specs,source_splits):
    c.require(c.sha(path)==digest,'SELECTION_BYTES_CHANGED')
    seal=c.read(path);c.require(seal.get('status')=='COMPLETE','ALL_SOURCE_SELECTIONS_MUST_BE_SEALED')
    units=seal.get('readout_units',seal.get('units',[]))
    expected={(source,s,model) for source,splits in source_splits.items() for s in splits for model in MODELS}
    got=[identity(u) for u in units];actual=[identity(s) for s in specs]
    c.require(len(got)==len(set(got)) and set(got)==expected,'EXACT_PREDECLARED_SELECTION_IDENTITIES_REQUIRED')
    c.require(len(actual)==len(set(actual)) and set(actual)==expected,'ALL_EXPECTED_TEST_IDENTITIES_OR_FAILURE_PLACEHOLDERS_REQUIRED')
    c.require(all(u.get('status') in ('COMPLETE','SELECTED','REUSED','FAILED','EXECUTION_LIMITED') for u in units),'NONTERMINAL_SELECTION')
    mapping={identity(u):u for u in units}
    for s in specs:
        u=mapping[identity(s)]
        if s.get('status')=='READOUT_FAILED':c.require(s.get('failure_reason'),'FAILED_READOUT_REASON_REQUIRED')
        else:
            c.require(u['status'] in ('COMPLETE','SELECTED','REUSED'),'FAILED_SELECTION_CANNOT_HAVE_SUCCESSFUL_ARCHIVE')
            for k in ('selected_eta','selected_alpha'):
                if k in u:c.require(s.get(k)==u[k],'SELECTED_PARAMETERS_CHANGED_'+k)
    return seal

def _ranges(rows):
    result={}
    for key in RANGES:
        at=[r[key] for r in rows if r.get(key) is not None]
        result[key]=(min(at) if 'min' in key else max(at)) if at else None
    return result

def score_archive(z,spec):
    prediction,target,mask,ids,sources,groups=archive_fields(z)
    valid=m.valid_mask(mask)
    c.require(set(map(str,sources))=={spec['source']},'ARCHIVE_SOURCE_MUST_MATCH_DECLARED_SOURCE')
    c.require(bool(np.isfinite(prediction[:,100:]).all()),'FINITE_FUTURE_PREDICTIONS_REQUIRED_NO_CLIPPING')
    rows=[]
    for population in POPULATIONS:
        members=np.ones(len(ids),bool) if population=='all' else m.joint_population(valid)
        _,risk=m.score(prediction,target,valid,ids,sources,groups,members=members)
        for i in range(len(ids)):
            for j,(window,(start,stop)) in enumerate(m.WINDOWS.items()):
                row=risk[i*len(m.WINDOWS)+j];native=.8+.2*np.asarray(prediction[i,start:stop],np.float64)
                at=native[valid[i,start:stop]] if members[i] else np.empty(0)
                row.update(source=spec['source'],split=spec['split'],model=spec['model'],seed=None,population=population,
                    prediction_min_scored=float(at.min()) if len(at) else None,
                    prediction_max_scored=float(at.max()) if len(at) else None,
                    prediction_min_future=float(native.min()) if members[i] else None,
                    prediction_max_future=float(native.max()) if members[i] else None)
                rows.append(row)
    return rows

def aggregate_rows(rows,source_splits):
    buckets=defaultdict(list)
    for r in rows:buckets[(r['source'],r['split'],r['model'],r['population'])].append(r)
    units=[];groups=[]
    metrics=(*m.METRICS,*('cell_macro_'+k for k in m.METRICS))
    for (source,split,model,population),values in sorted(buckets.items()):
        summary=m.aggregate(values)
        for window,risk in summary.items():
            at=[r for r in values if r['window']==window]
            meta=dict(source=source,split=split,model=model,seed=None,population=population,window=window)
            units.append(dict(meta,status='COMPLETE',**{k:risk[k] for k in (*COUNTS,*metrics)},**_ranges(at)))
            for group in risk['by_group'].values():
                gr=[r for r in at if r['split_group_id']==group['split_group_id']]
                groups.append(dict(meta,**group,**_ranges(gr)))
    overall=[]
    for source,splits in sorted(source_splits.items()):
        for model in MODELS:
            for population in POPULATIONS:
                for window in m.WINDOWS:
                    at=[r for r in units if (r['source'],r['model'],r['population'],r['window'])==(source,model,population,window)]
                    complete=len(at)==len(splits) and {r['split'] for r in at}==set(splits)
                    supported=complete and all(r['mae'] is not None for r in at)
                    overall.append(dict(source=source,split='mean',model=model,seed=None,population=population,window=window,
                        status='COMPLETE' if supported else 'EXECUTION_LIMITED' if not complete else 'NOT_ESTIMABLE',
                        aggregation='cell_then_protocol_group_then_equal_split_within_source',
                        **{k:sum(r[k] for r in at) if complete else None for k in COUNTS},
                        **{k:m.mean(r[k] for r in at) if supported else None for k in metrics},**_ranges(at)))
    return units,groups,overall

def paired_results(rows,source_splits):
    comparisons=[];group_rows=[]
    lookup=defaultdict(dict)
    for r in rows:lookup[(r['source'],r['split'],r['model'],r['population'],r['window'])][r['battery_id']]=r
    for source,splits in sorted(source_splits.items()):
        for candidate,baseline in CONTRASTS:
            for population in POPULATIONS:
                for window in m.WINDOWS:
                    meta=dict(source=source,candidate=candidate,baseline=baseline,population=population,window=window)
                    per_split={};current=[];missing=[]
                    for split in splits:
                        a=lookup.get((source,split,candidate,population,window));b=lookup.get((source,split,baseline,population,window))
                        if a is None or b is None:missing.append(split);continue
                        c.require(set(a)==set(b),'PAIRED_POPULATION_IDENTITIES_CHANGED')
                        bygroup=defaultdict(list)
                        for bid,ar in a.items():
                            br=b[bid]
                            c.require(all(ar[k]==br[k] for k in ('source_dataset','split_group_id','in_population','points')),'PAIRED_SUPPORT_CHANGED')
                            if ar['in_population'] and ar['points']:
                                bygroup[ar['split_group_id']].append((ar,br))
                        if not bygroup:missing.append(split);continue
                        these=[]
                        for group,cells in sorted(bygroup.items()):
                            ca=m.mean(a['mae'] for a,b in cells);ba=m.mean(b['mae'] for a,b in cells)
                            r=dict(meta,split=split,split_group_id=group,candidate_mae=ca,baseline_mae=ba,
                                gain_abs=ba-ca,gain_rel=(ba-ca)/ba if ba>0 else None,batteries=len(cells),points=sum(a['points'] for a,b in cells))
                            current.append(r);these.append(r)
                        ca=m.mean(r['candidate_mae'] for r in these);ba=m.mean(r['baseline_mae'] for r in these)
                        per_split[split]=dict(candidate_mae=ca,baseline_mae=ba,gain_abs=ba-ca,gain_rel=(ba-ca)/ba if ba>0 else None,
                            groups=len(these),batteries=sum(r['batteries'] for r in these),points=sum(r['points'] for r in these))
                    group_rows.extend(current)
                    complete=not missing and set(per_split)==set(splits)
                    ca=m.mean(r['candidate_mae'] for r in per_split.values()) if complete else None
                    ba=m.mean(r['baseline_mae'] for r in per_split.values()) if complete else None
                    comparisons.append(dict(meta,status='COMPLETE' if complete else 'NOT_ESTIMABLE_OR_EXECUTION_LIMITED',
                        missing_or_unsupported_splits=missing,by_split=per_split,
                        candidate_mae=ca,baseline_mae=ba,gain_abs=ba-ca if complete else None,
                        gain_rel=(ba-ca)/ba if complete and ba>0 else None,
                        paired_batteries=sum(r['batteries'] for r in current),tested_groups=len(current),points=sum(r['points'] for r in current),
                        improved_groups=sum(r['gain_abs']>0 for r in current),
                        improved_group_fraction=m.mean(r['gain_abs']>0 for r in current) if current else None,
                        group_improvement_fraction_is_gate=False))
    return comparisons,group_rows

def bootstrap_pairs(groups,source_splits):
    rng=np.random.default_rng(BOOTSTRAP_SEED);buckets=defaultdict(list);result=[]
    for r in groups:buckets[(r['source'],r['candidate'],r['baseline'],r['population'],r['window'])].append(r)
    for (source,candidate,baseline,population,window),values in sorted(buckets.items()):
        per_split=defaultdict(list)
        for r in values:per_split[r['split']].append(r)
        meta=dict(source=source,candidate=candidate,baseline=baseline,population=population,window=window,
            resamples=2000,seed=BOOTSTRAP_SEED,sampling_unit='paired_protocol_group_within_source_split',
            confidence_interval_is_gate=False,new_blind_test=False,training_selection_uncertainty_included=False)
        if set(per_split)!=set(source_splits[source]):
            result.append(dict(meta,status='NOT_ESTIMABLE_MISSING_SPLIT_SUPPORT',gain_abs_ci95=None,gain_rel_ci95=None));continue
        ca=[];ba=[];support=[]
        for split,at in sorted(per_split.items()):
            x=np.asarray([[r['candidate_mae'],r['baseline_mae']] for r in at],np.float64)
            take=rng.integers(0,len(x),size=(2000,len(x)));v=x[take].mean(axis=1);ca.append(v[:,0]);ba.append(v[:,1])
            support.append(dict(split=split,groups=len(x),interval_unstable=len(x)<5))
        ca=np.mean(ca,axis=0);ba=np.mean(ba,axis=0);gain=ba-ca
        relative=np.divide(gain,ba,out=np.full_like(gain,np.nan),where=ba>0)
        result.append(dict(meta,status='COMPLETE',gain_abs_ci95=np.quantile(gain,[.025,.975]).tolist(),
            gain_rel_ci95=np.quantile(relative,[.025,.975]).tolist() if bool(np.isfinite(relative).all()) else None,
            support=support,interval_unstable=any(s['interval_unstable'] for s in support)))
    return result

def run_readout(specs,*,selection_path,selection_sha256,output_dir,private_dir,source_splits,scope=None,execution_flags=None):
    validate_selection(selection_path,selection_sha256,specs,source_splits)
    rows=[];supports={};failures=[];saved={}
    for spec in sorted(specs,key=identity):
        if spec.get('status')=='READOUT_FAILED':failures.append({k:spec.get(k) for k in ('source','split','model','status','failure_reason')});continue
        c.require(c.sha(spec['path'])==spec['sha256'],'SELECTED_TEST_ARCHIVE_CHANGED')
        z=c.load_npz(spec['path']);key=(spec['source'],spec['split']);support=support_identity(z)
        c.require(key not in supports or supports[key]==support,'SAME_SPLIT_MODELS_MUST_HAVE_IDENTICAL_TARGETS_MASKS_POPULATION')
        supports[key]=support;saved[identity(spec)]=(spec,z);rows.extend(score_archive(z,spec))
    fallback=[]
    for source,splits in source_splits.items():
        for split in splits:
            for information in ('SM','FULL'):
                l=saved.get((source,split,'L-'+information));k=saved.get((source,split,'K-'+information))
                if l is None or k is None or k[0]['selected_eta']!=0:continue
                c.require(l[0]['selected_eta']==0 and l[0]['selected_alpha']==k[0]['selected_alpha'],'LINEAR_FALLBACK_SELECTION_MUST_MATCH_L')
                a,b=l[1]['queries'],k[1]['queries'];same=bool(np.array_equal(a,b));close=bool(np.allclose(a,b,atol=1e-7,rtol=1e-6))
                c.require(close,'SELECTED_LINEAR_FALLBACK_PREDICTIONS_MUST_MATCH_L')
                fallback.append(dict(source=source,split=split,information=information,eta=0.,alpha=k[0]['selected_alpha'],
                    queries_bitwise_equal=same,max_query_absolute_difference=float(np.max(np.abs(a-b))),
                    within_linear_equivalence_tolerance=close,is_positive_nonlinear_result=False))
    units,groups,overall=aggregate_rows(rows,source_splits)
    paired,paired_groups=paired_results(rows,source_splits);intervals=bootstrap_pairs(paired_groups,source_splits)
    output_dir,private_dir=Path(output_dir),Path(private_dir)
    csv_write(private_dir/'CELL_METRICS.csv',rows,private=True)
    csv_write(output_dir/'MAIN_RESULTS.csv',units+overall)
    csv_write(output_dir/'TEST_BY_GROUP.csv',groups)
    csv_write(output_dir/'PAIRED_RESULTS.csv',paired)
    csv_write(output_dir/'PAIRED_BY_GROUP.csv',paired_groups)
    c.write(output_dir/'BOOTSTRAP.json',dict(status='COMPLETE',intervals=intervals,resamples=2000,seed=BOOTSTRAP_SEED,
        different_sources_never_averaged=True,confidence_interval_is_gate=False))
    from .decision import decide
    decision=decide(paired,intervals,specs=specs,source_splits=source_splits,scope=scope,execution_flags=execution_flags)
    c.write(output_dir/'RESEARCH_DECISION.json',decision)
    result=dict(status='COMPLETE',readout_status='PARTIAL' if failures else 'COMPLETE',archive_count=len(specs)-len(failures),
        registered_archive_count=len(specs),selection_sha256=selection_sha256,source_splits=source_splits,
        metric_rows=len(units),paired_comparisons=len(paired),bootstrap_intervals=len(intervals),readout_failures=failures,
        scientific_sources_averaged_together=False,new_neural_training=0,linear_fallback_checks=fallback,
        support_identity_sha256={source+'__'+split:h for (source,split),h in supports.items()},
        files={f:c.sha(output_dir/f) for f in ('MAIN_RESULTS.csv','TEST_BY_GROUP.csv','PAIRED_RESULTS.csv','PAIRED_BY_GROUP.csv','BOOTSTRAP.json','RESEARCH_DECISION.json')})
    c.write(output_dir/'READOUT_COMPLETE.json',result);return result
