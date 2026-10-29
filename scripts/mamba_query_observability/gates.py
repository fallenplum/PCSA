"""Source-validation protocol-group gates; no fitting, test routing or CI gate.

Input MAE values are already cell-to-protocol-group risks. They cannot recover
individual-cell errors or individual-cell improvement fractions.
"""
from __future__ import annotations
from collections import defaultdict
import math
from . import common as c

SEEDS=(42,3407)
WINDOWS=('full','near')
VALID_STATUS={'COMPLETE','REUSED','SELECTED','PASS'}
A_REFERENCES=('QSR_PROJECTED_A','QSR_BYPASS_A','HierMamba_Flow_A',
              'HierGRU_Flow_A','Ridge_RAW_A','Ridge_S_A','Mamba_SSMCarry_A')
B_REFERENCES=('QSR_PROJECTED_B','QSR_BYPASS_B','HierMamba_Flow_B',
              'HierGRU_Flow_B','Ridge_RAW_B','Ridge_S_B')


def _mean(values):
    values=list(values)
    return math.fsum(float(x) for x in values)/len(values) if values else None


def _seed(value):
    if value is None:return None
    if isinstance(value,bool):return 'INVALID'
    try:
        f=float(value)
        return int(f) if math.isfinite(f) and int(f)==f and int(f) in SEEDS else 'INVALID'
    except (TypeError,ValueError,OverflowError):return 'INVALID'


def _seeds_for(model,rows):
    observed={_seed(r.get('seed')) for r in rows if r.get('model')==model}
    if model.startswith('Ridge'):return (None,)
    if model.startswith(('QSR_','Hier','Mamba_')):return SEEDS
    return (None,) if observed=={None} else SEEDS


def _finite_nonnegative(value):
    return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(float(value)) and value>=0


def _count(value):
    if not _finite_nonnegative(value):return None
    return int(value) if int(value)==value else None


def _gain(candidate,baseline):
    value=baseline-candidate
    return {'candidate_mae':candidate,'baseline_mae':baseline,'gain_abs':value,
            'gain_rel':value/baseline if baseline>0 else None}


def _window(rows,candidate,baseline,splits,window,cseeds,bseeds,scope):
    models=(candidate,baseline)
    selected=[r for r in rows if r.get('model') in models
              and r.get('population')=='all' and r.get('window')==window]
    issues=[];units=defaultdict(dict)
    for row in selected:
        model,split,seed=row.get('model'),row.get('split'),_seed(row.get('seed'))
        allowed=cseeds if model==candidate else bseeds
        if split not in splits or seed not in allowed:
            issues.append('UNREGISTERED_SPLIT_OR_SEED:'+str((split,model,seed)));continue
        source,group=row.get('source_dataset'),row.get('split_group_id')
        if not isinstance(source,str) or not source or not isinstance(group,str) or not group:
            issues.append('EXPLICIT_SOURCE_GROUP_REQUIRED');continue
        key=(source,group)
        if key in units[(model,split,seed)]:
            issues.append('DUPLICATE_GROUP_ROW:'+str((split,model,seed,source,group)));continue
        units[(model,split,seed)][key]=row
        status=row.get('status')
        if status is not None and status not in VALID_STATUS:
            issues.append('NONCOMPLETE_GROUP_RISK:'+str((split,model,seed,status)))
        role=row.get('role',row.get('data_role'))
        allowed_roles=(('val','validation','source_validation') if scope=='source_validation'
                       else ('test','development_test_benchmark'))
        if role is not None and role not in allowed_roles:
            issues.append(('SOURCE_VALIDATION_ONLY:' if scope=='source_validation'
                           else 'DEVELOPMENT_BENCHMARK_ROLE_MISMATCH:')+str(role))
        n,p=_count(row.get('batteries')),_count(row.get('points'))
        if n is None or p is None or n<=0 or p<=0 or p<n:
            issues.append('MISSING_OR_INVALID_GROUP_SUPPORT:'+str((split,source,group)))
        if not _finite_nonnegative(row.get('mae')):
            issues.append('NONFINITE_OR_INVALID_GROUP_MAE:'+str((split,model,seed,source,group)))
    for model,seeds in ((candidate,cseeds),(baseline,bseeds)):
        for split in splits:
            for seed in seeds:
                if not units.get((model,split,seed)):
                    issues.append('MISSING_MODEL_SPLIT_SEED:'+str((split,model,seed)))
    cohort={}
    for split in splits:
        keys=set().union(*(set(units.get((model,split,seed),{}))
                           for model,seeds in ((candidate,cseeds),(baseline,bseeds)) for seed in seeds))
        cohort[split]=keys
        for model,seeds in ((candidate,cseeds),(baseline,bseeds)):
            for seed in seeds:
                at=units.get((model,split,seed),{})
                if set(at)!=keys:issues.append('GROUP_COHORT_CHANGED:'+str((split,model,seed)))
        for key in keys:
            support={(r.get('batteries'),r.get('points'))
                     for model,seeds in ((candidate,cseeds),(baseline,bseeds)) for seed in seeds
                     for r in [units.get((model,split,seed),{}).get(key)] if r is not None}
            if len(support)!=1:issues.append('GROUP_SUPPORT_CHANGED:'+str((split,*key)))
    meta={'window':window,'candidate':candidate,'baseline':baseline,'population':'all'}
    if issues:
        return dict(meta,status='EXECUTION_LIMITED',issues=sorted(set(issues)),
                    by_split={},by_seed={},by_split_seed={},group_pairs=[],group_seed_pairs=[],
                    improved_group_fraction=None,tested_groups=0)
    pairing_seeds=SEEDS if cseeds!= (None,) or bseeds!=(None,) else (None,)
    group_seed_pairs=[];split_seed={}
    for split in splits:
        for seed in pairing_seeds:
            at=[]
            for source,group in sorted(cohort[split]):
                ca=units[(candidate,split,seed if cseeds!=(None,) else None)][(source,group)]
                ba=units[(baseline,split,seed if bseeds!=(None,) else None)][(source,group)]
                pair=dict(split=split,seed=seed,source_dataset=source,split_group_id=group,
                    batteries=int(ca['batteries']),points=int(ca['points']),
                    **_gain(float(ca['mae']),float(ba['mae'])))
                group_seed_pairs.append(pair);at.append(pair)
            split_seed[(split,seed)]=_gain(_mean(r['candidate_mae'] for r in at),
                                         _mean(r['baseline_mae'] for r in at))
    by_split={split:_gain(_mean(split_seed[(split,s)]['candidate_mae'] for s in pairing_seeds),
                         _mean(split_seed[(split,s)]['baseline_mae'] for s in pairing_seeds)) for split in splits}
    by_seed={str(seed):_gain(_mean(split_seed[(s,seed)]['candidate_mae'] for s in splits),
                            _mean(split_seed[(s,seed)]['baseline_mae'] for s in splits)) for seed in pairing_seeds}
    # Equal seeds within G, then equal G. This is risk averaging, not ensembling.
    overall=_gain(_mean(v['candidate_mae'] for v in by_split.values()),
                  _mean(v['baseline_mae'] for v in by_split.values()))
    grouped=defaultdict(list)
    for row in group_seed_pairs:grouped[(row['split'],row['source_dataset'],row['split_group_id'])].append(row)
    group_pairs=[]
    for (split,source,group),at in sorted(grouped.items()):
        group_pairs.append(dict(split=split,source_dataset=source,split_group_id=group,
            batteries=at[0]['batteries'],points=at[0]['points'],seed_count=len(pairing_seeds),
            **_gain(_mean(r['candidate_mae'] for r in at),_mean(r['baseline_mae'] for r in at))))
    return dict(meta,status='COMPLETE',issues=[],**overall,by_split=by_split,by_seed=by_seed,
        by_split_seed={split+'/'+str(seed):v for (split,seed),v in split_seed.items()},
        group_pairs=group_pairs,group_seed_pairs=group_seed_pairs,
        improved_groups=sum(r['gain_abs']>0 for r in group_pairs),tested_groups=len(group_pairs),
        improved_group_fraction=_mean(r['gain_abs']>0 for r in group_pairs),
        batteries=sum(r['batteries'] for r in group_pairs),points=sum(r['points'] for r in group_pairs),
        positive_split_seed_count=sum(v['gain_abs']>0 for v in split_seed.values()),
        split_seed_count=len(split_seed),paired_training_seed_count=len(pairing_seeds),
        candidate_model_seed_count=len(cseeds),baseline_model_seed_count=len(bseeds),
        deterministic_candidate_reused_across_paired_seeds=cseeds==(None,) and len(pairing_seeds)>1,
        deterministic_baseline_reused_across_paired_seeds=bseeds==(None,) and len(pairing_seeds)>1,
        aggregation='equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G',
        battery_level_improvement_not_estimated_from_group_means=True)


def compare(rows,candidate,baseline,splits=c.SPLITS,*,scope='source_validation'):
    """Compare group risks; explicit test scope is descriptive and cannot route stages."""
    if scope not in ('source_validation','development_test_benchmark'):
        raise ValueError('SOURCE_VALIDATION_OR_DEVELOPMENT_TEST_BENCHMARK_SCOPE_REQUIRED')
    flags={'scope':scope,'source_validation_only':scope=='source_validation',
           'test_results_used':scope=='development_test_benchmark',
           'no_stage_route':scope=='development_test_benchmark'}
    rows=list(rows);splits=tuple(splits)
    if len(splits)!=2 or len(set(splits))!=2 or candidate==baseline:
        return {'status':'EXECUTION_LIMITED','candidate':candidate,'baseline':baseline,'population':'all',
                'full':{'status':'EXECUTION_LIMITED'},'near':{'status':'EXECUTION_LIMITED'},
                'issues':['TWO_FIXED_SPLITS_AND_DIFFERENT_MODELS_REQUIRED'],**flags}
    cseeds,bseeds=_seeds_for(candidate,rows),_seeds_for(baseline,rows)
    windows={w:_window(rows,candidate,baseline,splits,w,cseeds,bseeds,scope) for w in WINDOWS}
    complete=all(v['status']=='COMPLETE' for v in windows.values())
    # Registered protocol groups must persist even when window support is absent.
    if complete:
        key=lambda x:(x['split'],x['source_dataset'],x['split_group_id'])
        if {key(x) for x in windows['full']['group_pairs']}!={key(x) for x in windows['near']['group_pairs']}:
            complete=False
            windows['near'].update(status='EXECUTION_LIMITED',issues=['CROSS_WINDOW_GROUP_COHORT_CHANGED'])
    issues=[w+':'+i for w,r in windows.items() for i in r.get('issues',[])]
    return {'status':'COMPLETE' if complete else 'EXECUTION_LIMITED','candidate':candidate,'baseline':baseline,
            'population':'all','full':windows['full'],'near':windows['near'],'issues':issues,
            **flags,
            'individual_cell_errors_reconstructed':False,'CI_is_gate':False}


def _near_ok(value):
    if not value:return False
    b,a=value['baseline_mae'],value['candidate_mae']
    return a==0 if b==0 else (a-b)/b<=.05


def _checks(comparison,splits,*,magnitude=False,groups=False):
    full,near=comparison['full'],comparison['near']
    complete=comparison['status']=='COMPLETE'
    out={'complete_matched_support':complete,
         'full_positive_each_G':bool(complete and all(full['by_split'][s]['gain_abs']>0 for s in splits)),
         'full_positive_at_least_3_of_4_split_seed':bool(complete and full['split_seed_count']==4 and full['positive_split_seed_count']>=3),
         'near_worsening_at_most_5_percent_each_G':bool(complete and all(_near_ok(near['by_split'][s]) for s in splits))}
    if magnitude:
        out.update(full_relative_gain_at_least_2_percent=bool(complete and full['gain_rel'] is not None and full['gain_rel']>=.02),
                   full_absolute_gain_at_least_0_0005=bool(complete and full['gain_abs']>=.0005))
    if groups:out['protocol_group_improvement_at_least_0_60']=bool(complete and full['improved_group_fraction']>=.60)
    return out


def budget_B_gate(rows):
    """A evidence controls conditional B training; no CI or 60% group gate."""
    rows=list(rows);comparisons={};gates={}
    for baseline in ('QSR_PROJECTED_A','QSR_BYPASS_A'):
        value=compare(rows,'QSR_FULL_A',baseline)
        comparisons[baseline]=value
        gates[baseline]=_checks(value,c.SPLITS,magnitude=baseline=='QSR_PROJECTED_A')
    approved=all(v for tests in gates.values() for v in tests.values())
    return {'status':'APPROVED' if approved else 'NOT_APPROVED','budget':'B' if approved else None,
        'input_budget':'A','comparisons':comparisons,'gates':gates,'population':'all',
        'source_validation_only':True,'test_results_used':False,'CI_is_gate':False,
        'protocol_group_fraction_is_P2_gate':False,'unit_roster_added_by_driver':True}


def matr_gate(rows_by_budget):
    """Require every registered strong reference, A first then B; source val only."""
    comparisons={};gates={};decisions={}
    for budget,references in (('A',A_REFERENCES),('B',B_REFERENCES)):
        rows=list(rows_by_budget.get(budget) or []);comparisons[budget]={};gates[budget]={}
        for baseline in references:
            value=compare(rows,'QSR_FULL_'+budget,baseline)
            comparisons[budget][baseline]=value
            gates[budget][baseline]=_checks(value,c.SPLITS,magnitude=True,groups=True)
        passed=all(v for tests in gates[budget].values() for v in tests.values())
        decisions[budget]={'status':'APPROVED' if passed else 'NOT_APPROVED',
                           'pass':passed,'source_rows_available':bool(rows)}
    chosen=next((b for b in ('A','B') if decisions[b]['pass']),None)
    return {'status':'APPROVED' if chosen else 'NOT_APPROVED','budget':chosen,
        'comparisons':comparisons,'gates':gates,'budget_decisions':decisions,'population':'all',
        'source_validation_only':True,'test_results_used':False,'CI_is_gate':False,
        'budget_priority':'A_then_B','missing_reference_fails_closed':True,
        'conditional_B_training_authorization_checked_by_driver':True,
        'unit_roster_added_by_driver':True}

