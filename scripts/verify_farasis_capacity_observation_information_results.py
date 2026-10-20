"""Independent fixed-grid score replay: stdlib/NumPy, no model imports or fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/provided_capacity_observation_information_v2'
SOURCE_PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/provided_capacity_prefixes'
PUBLIC=ROOT/'results/autonomous_research_20261020/farasis_capacity_observation_information_v2'
PREFIX_PUBLIC=ROOT/'report/autonomous_research_20261020/farasis_contract'
OUTPUT_PRIVATE=ROOT/'.cache/autonomous_research_20261020/farasis_contract/observation_information_recomputation_v2'
PROTOCOL=PREFIX_PUBLIC/'observation_product_v2/INFORMATION_RECOMPUTATION_PROTOCOL.md'
TESTS=ROOT/'tests/test_farasis_capacity_observation_information_recomputation.py'
ACCEPTANCE=PREFIX_PUBLIC/'observation_product_v2/INFORMATION_RECOMPUTATION_ACCEPTANCE.json'
ABS_TOL=1e-10
REL_TOL=1e-9
FOLD_SALT='PCSA_FARASIS_PROVIDED_CAPACITY_GROUP_OOF_V1_20261021|'
ARMS=('HOLD','OLS','H','IT','ITV')
WINDOWS=('full','near','middle','far')
GRID=np.arange(366,dtype=np.float64)


class ReplayBlocked(RuntimeError):pass


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def read_json(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def execution_identity():
    return dict(verifier_sha=sha(__file__),protocol_sha=sha(PROTOCOL),tests_sha=sha(TESTS),acceptance_sha=sha(ACCEPTANCE))


def group_order(groups):
    return sorted(set(groups),key=lambda g:hashlib.sha256((FOLD_SALT+g).encode()).hexdigest())


def bindings(private,public,source_private,prefix_public):
    """Verify all source/result identities before loading arrays or TARGETS JSON."""
    private,public,source_private,prefix_public=map(Path,(private,public,source_private,prefix_public))
    names=[f'{a}_F{f}' for f in range(4) for a in ('H','IT','ITV')]
    required=[private/'LOCK.json',private/'DIRECT_GRIDS.npz',private/'SCORE_DONE.json',private/'OOF_CELL_METRICS.json',
              public/'INFORMATION_LOCK.json',public/'PREDICTION_BARRIER.json',public/'PUBLICATION_ATTESTATION.json',public/'INFORMATION_RESULTS.json']
    for name in names:required.extend((private/name/'FINAL_GRIDS.npz',private/name/'DONE.json',public/'units'/f'{name}.json'))
    for i in range(1,33):required.append(source_private/f'F{i:02}'/'TARGETS.json')
    if not all(p.is_file() for p in required):raise ReplayBlocked('ALL_12_PUBLISHED_AND_SCORED_BARRIER_REQUIRED')
    lock=read_json(private/'LOCK.json');pub=read_json(public/'INFORMATION_LOCK.json')
    barrier=read_json(public/'PREDICTION_BARRIER.json');attestation=read_json(public/'PUBLICATION_ATTESTATION.json')
    results=read_json(public/'INFORMATION_RESULTS.json');score=read_json(private/'SCORE_DONE.json')
    private_sha=sha(private/'LOCK.json');public_sha=sha(public/'INFORMATION_LOCK.json')
    if pub['private_lock_sha256']!=private_sha or pub['identity']!=lock['identity']:
        raise ReplayBlocked('INFORMATION_EXECUTION_LOCK_CHANGED')
    if len(lock['tasks'])!=12 or [t['unit'] for t in lock['tasks']]!=names:
        raise ReplayBlocked('EXACT_12_TASKS_REQUIRED')
    if lock['grid']!=GRID.tolist():raise ReplayBlocked('REGISTERED_DAILY_GRID_CHANGED')
    if len(set(lock['predictable']))!=len(lock['predictable']) or not set(lock['predictable']).issubset(lock['metadata']):
        raise ReplayBlocked('PREDICTABLE_COHORT_INVALID')
    if barrier.get('units')!=12 or barrier.get('completed_fits')!=192 or barrier.get('public_lock_sha256')!=public_sha or barrier.get('private_lock_sha256')!=private_sha or barrier.get('all_grids_frozen_before_global_scoring') is not True:
        raise ReplayBlocked('PREDICTION_BARRIER_IDENTITY_CHANGED')
    if attestation.get('status')!='PUBLISHED' or not re.fullmatch('[0-9a-f]{40}',attestation.get('published_commit','')) or attestation.get('prediction_barrier_sha256')!=sha(public/'PREDICTION_BARRIER.json') or attestation.get('public_lock_sha256')!=public_sha:
        raise ReplayBlocked('ROOT_PUBLICATION_ATTESTATION_CHANGED')
    publication={k:attestation[k] for k in ('status','published_commit','prediction_barrier_sha256','public_lock_sha256')}
    if results.get('publication_attestation')!=publication or results.get('prediction_barrier_sha256')!=sha(public/'PREDICTION_BARRIER.json'):
        raise ReplayBlocked('RESULTS_PUBLICATION_BINDING_CHANGED')
    if results.get('status')!='COMPLETE_SOURCE_OOF_NOT_INDEPENDENT_OUTER' or score.get('result_sha256')!=sha(public/'INFORMATION_RESULTS.json'):
        raise ReplayBlocked('SCORE_DONE_RESULT_BINDING_CHANGED')
    if score.get('cell_metrics_sha256')!=sha(private/'OOF_CELL_METRICS.json') or results.get('private_cell_metrics_sha256')!=score['cell_metrics_sha256'] or score.get('scoring_fits')!=0 or score.get('model_forward_calls')!=0:
        raise ReplayBlocked('SCORE_DONE_CELL_METRICS_OR_NOFIT_IDENTITY_CHANGED')
    direct_sha=sha(private/'DIRECT_GRIDS.npz')
    if any(v!=direct_sha for v in (lock['direct_grids_sha256'],pub['direct_grids_sha256'],barrier['direct_grids_sha256'])):
        raise ReplayBlocked('DIRECT_GRIDS_CHANGED')
    prefix=lock['prefix_binding']
    for path,expected in ((source_private/'LOCK.json',prefix['private_lock_sha256']),
        (prefix_public/'PROVIDED_CAPACITY_PREFIX_LOCK.json',prefix['public_lock_sha256']),
        (prefix_public/'PROVIDED_CAPACITY_PREFIX_COMPLETION.json',prefix['completion_sha256'])):
        if sha(path)!=expected:raise ReplayBlocked('SOURCE_PREFIX_IDENTITY_CHANGED')
    if set(prefix['units'])!={f'F{i:02}' for i in range(1,33)}:raise ReplayBlocked('ALL_32_SOURCE_HASH_BINDINGS_REQUIRED')
    hashes=dict(information_private_lock_sha=private_sha,information_public_lock_sha=public_sha,
        prediction_barrier_sha=sha(public/'PREDICTION_BARRIER.json'),publication_attestation_sha=sha(public/'PUBLICATION_ATTESTATION.json'),
        score_done_sha=sha(private/'SCORE_DONE.json'),public_results_sha=sha(public/'INFORMATION_RESULTS.json'),
        original_private_cell_metrics_sha=score['cell_metrics_sha256'],direct_grids_sha=direct_sha,
        source_prefix_private_lock_sha=prefix['private_lock_sha256'],source_prefix_public_lock_sha=prefix['public_lock_sha256'],
        unit_targets_sha256={},unit_final_grids_sha256={},unit_done_sha256={},unit_public_receipt_sha256={},unit_artifact_sha256={})
    for key,value in prefix['units'].items():
        actual=sha(source_private/key/'TARGETS.json')
        if actual!=value['artifacts']['TARGETS.json']:raise ReplayBlocked('SOURCE_TARGETS_CHANGED')
        hashes['unit_targets_sha256'][key]=actual
    for task in lock['tasks']:
        name=task['unit'];directory=private/name;done=read_json(directory/'DONE.json');rpath=public/'units'/f'{name}.json';receipt=read_json(rpath)
        actual=sha(directory/'FINAL_GRIDS.npz')
        if any(done.get(k)!=task[k] for k in ('unit','arm','fold')) or done.get('private_lock_sha256')!=private_sha or done.get('identity')!=lock['identity']:
            raise ReplayBlocked('FINAL_UNIT_EXECUTION_IDENTITY_CHANGED')
        if actual!=done['artifacts']['FINAL_GRIDS.npz'] or receipt.get('artifact_sha256')!=done['artifacts'] or receipt.get('private_done_sha256')!=sha(directory/'DONE.json') or barrier['public_receipt_sha256'].get(name)!=sha(rpath):
            raise ReplayBlocked('FINAL_GRID_RECEIPT_OR_BARRIER_CHANGED')
        hashes['unit_final_grids_sha256'][name]=actual;hashes['unit_done_sha256'][name]=sha(directory/'DONE.json')
        hashes['unit_public_receipt_sha256'][name]=sha(rpath);hashes['unit_artifact_sha256'][name]=done['artifacts']
    return lock,results,hashes


def interpolate_daily(grid,h):
    values=np.asarray(grid,dtype=np.float64)
    if values.shape!=(366,) or not np.isfinite(values).all():raise ReplayBlocked('FROZEN_GRID_NOT_FINITE_366')
    output=[]
    for x in h:
        if not math.isfinite(x) or not 0<=x<=365:raise ReplayBlocked('INTERPOLATION_OUTSIDE_FIXED_DAYS')
        lower=int(math.floor(x));upper=int(math.ceil(x));weight=x-lower
        output.append(float(values[lower]*(1-weight)+values[upper]*weight))
    return np.array(output,dtype=np.float64)


def selected_targets(record,window):
    coordinates=[];values=[]
    for row in record['provided_records']:
        h=row['relative_calendar_day'];q=row['capacity_over_nominal']
        finite_h=isinstance(h,(int,float)) and not isinstance(h,bool) and math.isfinite(h)
        finite_q=isinstance(q,(int,float)) and not isinstance(q,bool) and math.isfinite(q) and q>0
        expected=finite_h and 0<=h<=365 and finite_q and row.get('capacity_valid') is True and row.get('unique_ID') is True
        if row.get('query_support') is not expected:raise ReplayBlocked('ORIGINAL_QUERY_SUPPORT_RULE_MISMATCH')
        if not expected or h<=0:continue
        if window=='near' and h>30:continue
        if window=='middle' and not 30<h<=90:continue
        if window=='far' and not h>90:continue
        if window not in WINDOWS:raise ReplayBlocked('UNKNOWN_WINDOW')
        coordinates.append(float(h));values.append(float(q))
    return coordinates,np.array(values,dtype=np.float64)


def cell_score(grid,record,group,unit,window):
    h,q=selected_targets(record,window);result=dict(group=group,unit=unit,support=len(h))
    if not h:return result
    e=interpolate_daily(grid,h)-q
    bias=float(np.mean(e));centered=e-bias
    result.update(mae=float(np.mean(np.abs(e))),mape=float(np.mean(np.abs(e)/q)*100),mse=float(np.mean(e*e)),bias=bias,
        level_mse=bias*bias,residual_mse=float(np.mean(centered*centered)),distinct_measurement_times=len(set(h)),shape_support=len(set(h))>=2)
    return result


def group_average(rows,key):
    groups=defaultdict(list)
    for row in rows:
        if row['support']:groups[row['group']].append(row[key])
    if not groups:return None
    return float(np.mean([np.mean(values) for values in groups.values()]))


def aggregate(rows):
    mse=group_average(rows,'mse')
    return dict(cells=sum(r['support']>0 for r in rows),groups=len({r['group'] for r in rows if r['support']}),
        target_points=sum(r['support'] for r in rows),mae=group_average(rows,'mae'),mape=group_average(rows,'mape'),
        rmse=math.sqrt(mse) if mse is not None else None,bias=group_average(rows,'bias'))


def paired_interval(control,proposal):
    a={r['unit']:r for r in control if r['support']};b={r['unit']:r for r in proposal if r['support']}
    if set(a)!=set(b):raise ReplayBlocked('PAIRED_CELL_SUPPORT_CHANGED')
    groups=defaultdict(list);improved=0
    for key,ra in a.items():
        rb=b[key]
        if ra['support']!=rb['support'] or ra['group']!=rb['group']:raise ReplayBlocked('PAIRED_POINT_OR_GROUP_SUPPORT_CHANGED')
        groups[ra['group']].append(ra['mae']-rb['mae']);improved+=int(rb['mae']<ra['mae'])
    if not groups:return dict(groups=0,cells=0)
    values=np.array([np.mean(groups[k]) for k in sorted(groups)])
    draws=np.random.default_rng(2024).integers(0,len(values),size=(10000,len(values)))
    samples=np.sort(values[draws].mean(axis=1))
    def percentile(p):
        index=p*(len(samples)-1);a=math.floor(index);b=math.ceil(index);w=index-a
        return float(samples[a]*(1-w)+samples[b]*w)
    return dict(groups=len(values),cells=len(a),improved_cells=improved,improved_fraction=improved/len(a),
        mean_gain=float(values.mean()),ci95=[percentile(.025),percentile(.975)],
        resampling_unit='original_group_with_cells_paired_fixed_predictions_no_refit')


def load_predictions(lock,private):
    private=Path(private);predictions={name:{} for name in ARMS}
    with np.load(private/'DIRECT_GRIDS.npz',allow_pickle=False) as pack:
        if not np.array_equal(pack['grid'],GRID) or pack['units'].tolist()!=lock['predictable']:raise ReplayBlocked('DIRECT_GRID_COHORT_CHANGED')
        for name in ('HOLD','OLS'):
            if pack[name].shape!=(len(lock['predictable']),366):raise ReplayBlocked('DIRECT_GRID_SHAPE_CHANGED')
            for key,values in zip(pack['units'].tolist(),pack[name]):predictions[name][key]=values.copy()
    for task in lock['tasks']:
        with np.load(private/task['unit']/'FINAL_GRIDS.npz',allow_pickle=False) as pack:
            if pack['units'].tolist()!=task['heldout'] or not np.array_equal(pack['grid'],GRID) or pack['predictions'].shape!=(len(task['heldout']),366):raise ReplayBlocked('FINAL_GRID_COHORT_OR_SHAPE_CHANGED')
            for key,values in zip(pack['units'].tolist(),pack['predictions']):
                if key in predictions[task['arm']]:raise ReplayBlocked('DUPLICATE_OOF_GRID')
                predictions[task['arm']][key]=values.copy()
    for values in predictions.values():
        if set(values)!=set(lock['predictable']) or any(not np.isfinite(v).all() for v in values.values()):raise ReplayBlocked('OOF_GRID_SUPPORT_OR_FINITE_MISMATCH')
    return predictions


def recompute(lock,predictions,targets):
    summary={};rows={}
    group_alias={g:f'GROUP_{i+1:02}' for i,g in enumerate(group_order(m['group'] for m in lock['metadata'].values()))}
    for arm in ARMS:
        summary[arm]={};rows[arm]={}
        for window in WINDOWS:
            scored=[]
            for key in lock['predictable']:
                meta=lock['metadata'][key]
                row=cell_score(predictions[arm][key],targets[key],meta['group'],key,window)
                row.update(fold=meta['fold'],cell_type=meta['cell_type']);scored.append(row)
            rows[arm][window]=scored;shape=[r for r in scored if r.get('shape_support')]
            level=group_average(shape,'level_mse');residual=group_average(shape,'residual_mse')
            errors=[abs(r['mse']-r['level_mse']-r['residual_mse']) for r in shape]
            summary[arm][window]=dict(overall=aggregate(scored),
                by_fold={str(f):aggregate([r for r in scored if r['fold']==f]) for f in range(4)},
                by_type={t:aggregate([r for r in scored if r['cell_type']==t]) for t in sorted({r['cell_type'] for r in scored})},
                by_group={group_alias[g]:aggregate([r for r in scored if r['group']==g]) for g in group_alias},
                shape_support_cells=len(shape),shape_decomposition=dict(cells=len(shape),groups=len({r['group'] for r in shape}),
                    level_mse=level,residual_mse=residual,total_mse=level+residual if shape else None,
                    maximum_identity_error=max(errors) if errors else None,centering_scope='each_cell_within_this_window',
                    full_curve_bias_not_reused=True,window_decompositions_are_not_additive=True,
                    restricted_to_two_distinct_future_measurement_times=True))
    comparisons=(('HOLD','H'),('OLS','H'),('H','IT'),('H','ITV'),('IT','ITV'))
    paired={f'{proposal}_VS_{control}':{w:paired_interval(rows[control][w],rows[proposal][w]) for w in WINDOWS} for control,proposal in comparisons}
    return dict(summary=summary,paired_comparisons=paired),rows


def compare(expected,actual):
    report=dict(compared_fields=0,numeric_fields=0,maximum_absolute_difference=0.,maximum_relative_difference=0.,mismatches=[])
    def walk(a,b,path):
        report['compared_fields']+=1
        if isinstance(a,dict) and isinstance(b,dict):
            if set(a)!=set(b):report['mismatches'].append(dict(path=path,reason='DICTIONARY_KEYS'));return
            for key in a:walk(a[key],b[key],path+'.'+key)
        elif isinstance(a,list) and isinstance(b,list):
            if len(a)!=len(b):report['mismatches'].append(dict(path=path,reason='LIST_LENGTH'));return
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,f'{path}[{i}]')
        elif isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
            report['numeric_fields']+=1
            difference=abs(a-b);relative=difference/max(abs(a),abs(b),1e-300)
            report['maximum_absolute_difference']=max(report['maximum_absolute_difference'],difference)
            report['maximum_relative_difference']=max(report['maximum_relative_difference'],relative)
            counts=isinstance(a,int) or isinstance(b,int)
            if not math.isfinite(a) or not math.isfinite(b) or ((type(a) is not type(b) or difference!=0) if counts else difference>ABS_TOL+REL_TOL*max(abs(a),abs(b))):
                report['mismatches'].append(dict(path=path,reason='EXACT_COUNT_OR_NUMERIC_TOLERANCE',absolute_difference=difference))
        elif type(a) is not type(b) or a!=b:report['mismatches'].append(dict(path=path,reason='EXACT_NONE_OR_VALUE'))
    walk(expected,actual,'results')
    report['pass']=not report['mismatches']
    return report


def verify(*,private=PRIVATE,public=PUBLIC,source_private=SOURCE_PRIVATE,prefix_public=PREFIX_PUBLIC,output_private=OUTPUT_PRIVATE):
    output_private,public=Path(output_private),Path(public)
    if (output_private/'CLAIM.json').exists():raise ReplayBlocked('INDEPENDENT_RECOMPUTATION_ALREADY_ATTEMPTED_NO_RETRY')
    acceptance=read_json(ACCEPTANCE)
    expected={str(Path(p).relative_to(ROOT)).replace('\\','/'):sha(p) for p in (Path(__file__),TESTS,PROTOCOL)}
    if acceptance.get('acceptance_pass') is not True or acceptance.get('source_sha256')!=expected:raise ReplayBlocked('RECOMPUTATION_PREFLIGHT_NOT_CURRENT')
    lock,published,hashes=bindings(private,public,source_private,prefix_public)
    output_private.mkdir(parents=True,exist_ok=True)
    with (output_private/'CLAIM.json').open('x',encoding='utf8') as claim:json.dump(dict(identity=execution_identity(),inputs=hashes),claim)
    stage='LOAD_FROZEN_PREDICTION_ARRAYS'
    try:
        predictions=load_predictions(lock,private);stage='SCORING_ONLY_SAVED_TARGETS_JSON_DECODE'
        targets={key:read_json(Path(source_private)/key/'TARGETS.json') for key in lock['predictable']}
        regenerated,rows=recompute(lock,predictions,targets)
        comparison=compare({k:published[k] for k in ('summary','paired_comparisons')},regenerated)
        write_json(output_private/'RECOMPUTED_CELL_METRICS.json',rows)
        result=dict(status='PASS' if comparison['pass'] else 'FAIL_MISMATCH',identity=execution_identity(),inputs=hashes,
            tolerance=dict(absolute=ABS_TOL,relative=REL_TOL,exact_integer_None_structure=True),comparison=comparison,
            private_recomputed_cell_metrics_sha=sha(output_private/'RECOMPUTED_CELL_METRICS.json'),
            all_12_predictions_published_and_original_score_complete_before_replay=True,
            target_decode_scope='SAVED_SOURCE_PRODUCTS_SCORING_ONLY_AFTER_FULL_HASH_BARRIER',
            bootstrap_scope='10000_original_group_resamples_seed2024_fixed_predictions_no_refit',
            new_raw_or_Arrow_values_read=0,joblib_models_loaded=0,model_forward_calls=0,fits=0,optimizer_updates=0,
            original_scores_or_predictions_modified=False,independent_outer=False)
        write_json(public/'INFORMATION_RECOMPUTATION.json',result)
        write_json(output_private/'DONE.json',dict(status=result['status'],public_result_sha=sha(public/'INFORMATION_RECOMPUTATION.json')))
        return result
    except BaseException as error:
        write_json(output_private/'FAILURE.json',dict(stage=stage,error_class=type(error).__name__,automatic_retry=False))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify',action='store_true',required=True);parser.parse_args()
    try:
        result=verify();print(json.dumps(dict(status=result['status'],fits=0)))
    except BaseException as error:
        print(json.dumps(dict(status='RECOMPUTATION_STOPPED',error_class=type(error).__name__)));raise SystemExit(2)


if __name__=='__main__':main()
