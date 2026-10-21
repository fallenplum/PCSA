"""Pure source-OOF scoring and preregistered information gates; no file/model IO.

Caller must verify the published ALL_PHASE_PREDICTIONS_FROZEN barrier and each
cell's unique heldout-fold receipt before loading targets or invoking this module.
A UID->array dictionary cannot prove that upstream duplicate receipts were absent.
The second implementation below uses Python/math.fsum and never calls the
production metric, summary, pair or gate helpers.
"""
from __future__ import annotations

from collections import defaultdict
import math
from types import SimpleNamespace

import numpy as np

from scripts.autonomous_research_20261020 import calendar_baseline_metrics as metrics

WINDOWS = dict(metrics.WINDOWS)
RISK_FIELDS = tuple(metrics.RISK_FIELDS)
P0_MODELS = ('POOLED_TREND', 'BLOCK_GP', 'RIDGE_H', 'RIDGE_HR', 'MLP_H__seed42', 'MLP_HR__seed42')
P1_MODELS = P0_MODELS + ('MLP_H__seed3407', 'MLP_HR__seed3407')
GATE_THRESHOLDS = dict(relative_mae_gain_percent=3., absolute_mae_gain_ratio=.0003,
                       improved_cell_fraction=.60, improved_condition_fraction=.60,
                       improved_type_fraction=.60, maximum_full_rmse_ratio=1., maximum_near_mae_ratio=1.05)


class ScoringContractError(ValueError): pass


def model_keys(phase):
    if phase not in ('P0', 'P1'): raise ScoringContractError('EXACT_P0_OR_P1_REQUIRED')
    return P0_MODELS if phase == 'P0' else P1_MODELS


def _check_inputs(predictions, targets, prefixes, aliases, phase):
    required = model_keys(phase); uids = [p.uid for p in prefixes]
    if not uids or len(uids) != len(set(uids)) or any(p.role != 'train' for p in prefixes):
        raise ScoringContractError('UNIQUE_SOURCE_TRAIN_PREFIXES_ONLY')
    if set(predictions) != set(required) or set(targets) != set(uids):
        raise ScoringContractError('EXACT_PHASE_MODELS_AND_COMMON_TARGET_COHORT')
    conditions = {tuple(p.condition) for p in prefixes}
    if not conditions.issubset(aliases) or len(set(aliases.values())) != len(aliases):
        raise ScoringContractError('CANONICAL_CONDITION_ALIAS_MAPPING_REQUIRED')
    for p in prefixes:
        t = targets[p.uid]; h, y, mask = np.asarray(t.indices), np.asarray(t.ratio), np.asarray(t.mask)
        if t.uid != p.uid or h.ndim != 1 or h.shape != y.shape or h.shape != mask.shape or mask.dtype != np.bool_:
            raise ScoringContractError('ORIGINAL_TARGET_ROW_SHAPE_MASK_OR_UID_CHANGED')
        if (not np.isfinite(h[mask]).all() or np.any(h[mask] != np.rint(h[mask])) or
                np.any(h[mask] <= 0) or np.any(h[mask] > 7305) or
                not np.isfinite(y[mask]).all() or np.any(y[mask] <= 0)):
            raise ScoringContractError('SUPPORTED_POSITIVE_CAPACITY_AND_FIXED_DAY_GRID_REQUIRED')
    for name in required:
        if set(predictions[name]) != set(uids): raise ScoringContractError('EACH_MODEL_EXACT_COMMON_PREFIX_COHORT')
        for uid in uids:
            x = np.asarray(predictions[name][uid], np.float64)
            if x.shape != (7306,) or not np.isfinite(x).all():
                raise ScoringContractError('FINITE_FULL_7306_PREDICTIONS_REQUIRED')


def _model_summary(records, prefixes, aliases):
    out = dict(windows=metrics.summaries(records, condition_aliases=aliases))
    for field, attribute in [('cell_type', 'cell_type'), ('nominal_soc', 'soc'), ('nominal_temperature', 'temperature')]:
        groups = defaultdict(set)
        for p in prefixes: groups[str(getattr(p, attribute))].add(p.uid)
        out[field] = {label: metrics.summaries({w: [r for r in rows if r['uid'] in ids]
                                              for w, rows in records.items()}, condition_aliases=aliases)
                      for label, ids in sorted(groups.items())}
    return out


def pair_records(new_records, baseline_records, prefixes, aliases):
    metadata = {p.uid: p for p in prefixes}; result = {}
    for window in WINDOWS:
        newer = {r['uid']: r for r in new_records[window]}; older = {r['uid']: r for r in baseline_records[window]}
        if set(newer) != set(older) or set(newer) != set(metadata): raise ScoringContractError('PAIRED_CELL_SET_CHANGED')
        cells = []; by_condition = defaultdict(list); by_type = defaultdict(list)
        for uid, row in newer.items():
            base = older[uid]
            if any(row[k] != base[k] for k in ('condition','support','mape_support','distinct_h','full_support')):
                raise ScoringContractError('PAIR_SUPPORT_OR_CONDITION_CHANGED')
            if row['support']:
                gain = base['mae'] - row['mae']; cells.append(gain)
                by_condition[tuple(row['condition'])].append(gain)
                by_type[metadata[uid].cell_type].append((tuple(row['condition']), gain))
        condition_rows = {aliases[c]: dict(paired_cells=len(values), mean_mae_gain=float(np.mean(values)))
                          for c, values in sorted(by_condition.items())}
        type_rows = {}
        for label, values in sorted(by_type.items()):
            grouped = defaultdict(list)
            for condition, value in values: grouped[condition].append(value)
            type_rows[label] = dict(paired_cells=len(values), paired_conditions=len(grouped),
                                   condition_equal_mae_gain=float(np.mean([np.mean(v) for v in grouped.values()])))
        new_mae = metrics.aggregate_condition_equal(list(newer.values()), aliases)['overall']['mae']
        base_mae = metrics.aggregate_condition_equal(list(older.values()), aliases)['overall']['mae']
        condition_gains = [v['mean_mae_gain'] for v in condition_rows.values()]
        type_gains = [v['condition_equal_mae_gain'] for v in type_rows.values()]
        out = dict(paired_registered_cells=len(newer), paired_supported_cells=len(cells), paired_conditions=len(condition_rows),
                   paired_types=len(type_rows), observation_points=sum(r['support'] for r in newer.values()),
                   absolute_mae_gain=None if new_mae is None else base_mae-new_mae,
                   relative_mae_gain_percent=100*(base_mae-new_mae)/base_mae if base_mae is not None and base_mae > 0 else None,
                   by_anonymous_condition=condition_rows, by_cell_type=type_rows)
        for name, values in [('cells', cells), ('conditions', condition_gains), ('types', type_gains)]:
            improved = sum(v > 0 for v in values); worsened = sum(v < 0 for v in values)
            out.update({f'improved_{name}': improved, f'worsened_{name}': worsened,
                        f'unchanged_{name}': len(values)-improved-worsened,
                        f'improved_{name[:-1]}_fraction': improved/len(values) if values else None})
        result[window] = out
    return result


def comparison_pairs(phase):
    model_keys(phase)
    result = [('RIDGE_HR', 'RIDGE_H')]
    for suffix in (['__seed42'] if phase == 'P0' else ['__seed42', '__seed3407', '']):
        candidate, control = 'MLP_HR'+suffix, 'MLP_H'+suffix
        result.extend((candidate, name) for name in (control, 'POOLED_TREND', 'BLOCK_GP', 'RIDGE_H'))
    return result


def _valid_nonnegative(value):
    return (isinstance(value, (int, float, np.integer, np.floating)) and
            not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value)) and value >= 0)


def _valid_fraction(value):
    return _valid_nonnegative(value) and value <= 1


def _pair_gate(models, comparisons, candidate, control):
    pair = comparisons[candidate+'_VS_'+control]['full']
    new = models[candidate]['windows']; base = models[control]['windows']
    nm, bm = new['full']['overall']['mae'], base['full']['overall']['mae']
    nr, br = new['full']['overall']['rmse'], base['full']['overall']['rmse']
    nn, bn = new['near']['overall']['mae'], base['near']['overall']['mae']
    mae_valid = _valid_nonnegative(nm) and _valid_nonnegative(bm) and bm > 0
    rmse_valid = _valid_nonnegative(nr) and _valid_nonnegative(br)
    near_valid = _valid_nonnegative(nn) and _valid_nonnegative(bn)
    checks = dict(full_mae_risk_available=mae_valid,
                  full_relative_mae_gain_at_least_3pct=mae_valid and nm <= .97*bm,
                  full_absolute_mae_gain_at_least_0_0003=mae_valid and nm <= bm-.0003,
                  improved_cell_fraction_at_least_0_60=_valid_fraction(pair['improved_cell_fraction']) and pair['improved_cell_fraction'] >= .60,
                  improved_condition_fraction_at_least_0_60=_valid_fraction(pair['improved_condition_fraction']) and pair['improved_condition_fraction'] >= .60,
                  improved_type_fraction_at_least_0_60=_valid_fraction(pair['improved_type_fraction']) and pair['improved_type_fraction'] >= .60,
                  full_rmse_risk_available=rmse_valid,
                  full_rmse_no_worse=rmse_valid and nr <= br,
                  near_mae_available=near_valid,
                  near_mae_no_more_than_5pct_worse=near_valid and nn <= 1.05*bn)
    checks = {name: bool(value) for name, value in checks.items()}
    return dict(candidate=candidate, control=control, passed=all(checks.values()), checks=checks,
                failed_checks=[k for k,v in checks.items() if not v],
                observed=dict(new_full_mae=nm,control_full_mae=bm,absolute_mae_gain=pair['absolute_mae_gain'],
                              relative_mae_gain_percent=pair['relative_mae_gain_percent'],
                              improved_cell_fraction=pair['improved_cell_fraction'],
                              improved_condition_fraction=pair['improved_condition_fraction'],
                              improved_type_fraction=pair['improved_type_fraction'],
                              new_full_rmse=nr,control_full_rmse=br,new_near_mae=nn,control_near_mae=bn))


def _strong_gate(models, candidate, matched_control):
    value = models[candidate]['windows']['full']['overall']['mae']
    references = ('POOLED_TREND', 'BLOCK_GP', 'RIDGE_H', matched_control)
    checks = {name: bool(_valid_nonnegative(value) and
                         _valid_nonnegative(models[name]['windows']['full']['overall']['mae']) and
                         value < models[name]['windows']['full']['overall']['mae']) for name in references}
    return dict(candidate=candidate, passed=all(checks.values()), strictly_better_than=checks,
                failed_controls=[name for name,v in checks.items() if not v])


def evaluate_gate(model_summaries, pair_summaries, phase):
    """No CI/winner selection; every frozen criterion/reason is retained."""
    model_keys(phase)
    pairs = {'RIDGE_HR_VS_RIDGE_H': _pair_gate(model_summaries,pair_summaries,'RIDGE_HR','RIDGE_H')}
    strongest = {}
    suffixes = ['__seed42'] if phase == 'P0' else ['__seed42','__seed3407','']
    for suffix in suffixes:
        candidate, control = 'MLP_HR'+suffix,'MLP_H'+suffix
        pairs[candidate+'_VS_'+control] = _pair_gate(model_summaries,pair_summaries,candidate,control)
        if suffix != '__seed3407':
            strongest[candidate] = _strong_gate(model_summaries,candidate,control)
    passed = all(x['passed'] for x in [*pairs.values(),*strongest.values()])
    failures = [name+':'+reason for name,row in pairs.items() for reason in row['failed_checks']]
    failures += [name+':not_strictly_better_than:'+control for name,row in strongest.items() for control in row['failed_controls']]
    return dict(phase=phase, passed=passed,
                decision=('P0_INFORMATION_CANDIDATE_ELIGIBLE_FOR_PREREGISTERED_P1' if phase=='P0' else 'P1_INFORMATION_CONFIRMATION_ELIGIBLE_NOT_NETWORK_INNOVATION') if passed else 'STOP_INFORMATION_CANDIDATE_NO_ADDITIONAL_FITS',
                pair_gates=pairs,strong_control_gates=strongest,all_failed_reasons=failures,
                frozen_thresholds=dict(GATE_THRESHOLDS),confidence_interval_used=False,network_innovation_claim=False,
                conditional_fits_authorized_by_this_pure_function=False)


def _pack(predictions, targets, prefixes, aliases, phase, records):
    names = model_keys(phase); n = len(prefixes); lengths = [len(targets[p.uid].indices) for p in prefixes]
    width = max(lengths,default=0)
    h = np.full((n,width),-1,np.int64); y = np.full((n,width),np.nan); mask = np.zeros((n,width),bool)
    pred = np.full((len(names),n,width),np.nan)
    for i,p in enumerate(prefixes):
        t=targets[p.uid]; size=lengths[i]; h[i,:size]=t.indices; y[i,:size]=t.ratio; mask[i,:size]=t.mask
        for k,name in enumerate(names): pred[k,i,:size][t.mask]=np.asarray(predictions[name][p.uid])[np.asarray(t.indices)[t.mask].astype(np.int64)]
    return dict(arrays=dict(model_keys=np.asarray(names),uids=np.asarray([p.uid for p in prefixes]),record_lengths=np.asarray(lengths,np.int64),
                            h_days=h,target_ratio=y,mask=mask,prediction_ratio=pred),
                cell_metadata=[dict(uid=p.uid,condition_alias=aliases[tuple(p.condition)],condition=list(p.condition),role=p.role,
                                    cell_type=p.cell_type,nominal_soc=str(p.soc),nominal_temperature=str(p.temperature)) for p in prefixes],
                cell_records=records, original_target_row_order_retained=True, seed_means_are_not_prediction_grids=True)


def _pure_python_recompute(predictions, targets, prefixes, aliases, phase):
    """Independent formulas; no metrics, production summary/pair/gate calls."""
    windows={'full':(0,7305),'near':(0,90),'middle':(90,365),'long':(365,1095),'extended':(1095,7305)}
    risks=('mae','rmse','mse','mape','bias','level_mse','residual_mse','cross_mse','negative_prediction_fraction')
    names=list(P0_MODELS if phase=='P0' else P1_MODELS)
    average=lambda values: math.fsum(values)/len(values) if values else None
    records={}
    for name in names:
        records[name]={w:[] for w in windows}
        for p in prefixes:
            target=targets[p.uid]; valid=[j for j,keep in enumerate(target.mask) if bool(keep)]
            errors={j:float(predictions[name][p.uid][int(target.indices[j])])-float(target.ratio[j]) for j in valid}
            bias=average(list(errors.values()))
            for window,(lo,hi) in windows.items():
                ids=[j for j in valid if lo<int(target.indices[j])<=hi]
                row=dict(uid=p.uid,condition=tuple(p.condition),support=len(ids),mape_support=len(ids),
                         distinct_h=len({int(target.indices[j]) for j in ids}),full_support=len(valid),**{k:None for k in risks})
                if ids:
                    e=[errors[j] for j in ids]; residual=[v-bias for v in e]; mse=average([v*v for v in e])
                    row.update(mae=average([abs(v) for v in e]),rmse=math.sqrt(mse),mse=mse,
                        mape=100*average([abs(errors[j])/float(target.ratio[j]) for j in ids]),bias=average(e),
                        level_mse=bias*bias,residual_mse=average([v*v for v in residual]),
                        cross_mse=2*bias*average(residual),negative_prediction_fraction=average([float(predictions[name][p.uid][int(target.indices[j])]<0) for j in ids]))
                records[name][window].append(row)
    if phase=='P1':
        for family in ('MLP_H','MLP_HR'):
            combined={w:[] for w in windows}
            for window in windows:
                for a,b in zip(records[family+'__seed42'][window],records[family+'__seed3407'][window]):
                    row=dict(a)
                    for risk in risks:row[risk]=None if a[risk] is None else average([a[risk],b[risk]])
                    combined[window].append(row)
            records[family]=combined
    def cell_average(rows):
        out=dict(registered_cells=len(rows),supported_cells=sum(r['support']>0 for r in rows),
                 observation_points=sum(r['support'] for r in rows),positive_target_points=sum(r['mape_support'] for r in rows))
        for risk in risks:out[risk]=average([r[risk] for r in rows if r[risk] is not None])
        return out
    def condition_average(rows):
        groups={}
        for row in rows:groups.setdefault(row['condition'],[]).append(row)
        by={aliases[c]:cell_average(values) for c,values in sorted(groups.items())}
        overall=dict(registered_cells=len(rows),supported_cells=sum(r['support']>0 for r in rows),
            registered_conditions=len(groups),supported_conditions=sum(v['supported_cells']>0 for v in by.values()),
            observation_points=sum(r['support'] for r in rows),positive_target_points=sum(r['mape_support'] for r in rows))
        counts={}
        for risk in risks:
            values=[g[risk] for g in by.values() if g[risk] is not None];overall[risk]=average(values);counts[risk]=len(values)
        return dict(overall=overall,by_anonymous_condition=by,metric_supported_conditions=counts,
            weighting='mean_within_cell_then_equal_cells_within_condition_then_equal_supported_conditions',
            rmse_definition='mean_cell_RMSE_through_same_condition_weights_not_sqrt_macro_MSE',
            decomposition='full_cell_bias_reused_in_windows_MSE_equals_level_plus_residual_plus_cross',
            no_label_cells_retained=True,estimand='provided_discrete_diagnostic_points_not_uniform_daily_truth')
    summaries={}
    for name,rr in records.items():
        result={'windows':{w:condition_average(rows) for w,rows in rr.items()}}
        for field,attr in [('cell_type','cell_type'),('nominal_soc','soc'),('nominal_temperature','temperature')]:
            labels=sorted({str(getattr(p,attr)) for p in prefixes});out={}
            for label in labels:
                selected={p.uid for p in prefixes if str(getattr(p,attr))==label}
                out[label]={w:condition_average([r for r in rows if r['uid'] in selected]) for w,rows in rr.items()}
            result[field]=out
        summaries[name]=result
    combos=[('RIDGE_HR','RIDGE_H')]
    for suffix in (['__seed42'] if phase=='P0' else ['__seed42','__seed3407','']):
        combos.extend(('MLP_HR'+suffix,ref) for ref in ('MLP_H'+suffix,'POOLED_TREND','BLOCK_GP','RIDGE_H'))
    pairs={};types={p.uid:p.cell_type for p in prefixes}
    for candidate,control in combos:
        bywindow={}
        for window in windows:
            aa=records[candidate][window];bb=records[control][window];gains=[];groups={};type_groups={}
            for new,base in zip(aa,bb):
                if new['support']:
                    gain=base['mae']-new['mae'];gains.append(gain);groups.setdefault(new['condition'],[]).append(gain)
                    type_groups.setdefault(types[new['uid']],{}).setdefault(new['condition'],[]).append(gain)
            cond={aliases[c]:dict(paired_cells=len(v),mean_mae_gain=average(v)) for c,v in sorted(groups.items())}
            typed={k:dict(paired_cells=sum(len(x) for x in v.values()),paired_conditions=len(v),
                         condition_equal_mae_gain=average([average(x) for x in v.values()])) for k,v in sorted(type_groups.items())}
            a=summaries[candidate]['windows'][window]['overall']['mae'];b=summaries[control]['windows'][window]['overall']['mae']
            out=dict(paired_registered_cells=len(aa),paired_supported_cells=len(gains),paired_conditions=len(cond),paired_types=len(typed),
                observation_points=sum(r['support'] for r in aa),absolute_mae_gain=None if a is None else b-a,
                relative_mae_gain_percent=100*(b-a)/b if b is not None and b>0 else None,
                by_anonymous_condition=cond,by_cell_type=typed)
            for label,values in [('cells',gains),('conditions',[v['mean_mae_gain'] for v in cond.values()]),('types',[v['condition_equal_mae_gain'] for v in typed.values()])]:
                positive=sum(v>0 for v in values);negative=sum(v<0 for v in values)
                out.update({f'improved_{label}':positive,f'worsened_{label}':negative,f'unchanged_{label}':len(values)-positive-negative,
                            f'improved_{label[:-1]}_fraction':positive/len(values) if values else None})
            bywindow[window]=out
        pairs[candidate+'_VS_'+control]=bywindow
    return summaries,pairs,records


def _independent_gate(models,pairs,phase):
    """Duplicate the registered inequalities independently of evaluate_gate."""
    def risk(value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int,float,np.integer,np.floating)):
            return False
        return math.isfinite(float(value)) and float(value) >= 0
    def fraction(value):
        return risk(value) and float(value) <= 1
    pair_gates={};strong={};specs=[('RIDGE_HR','RIDGE_H')]
    for suffix in (['__seed42'] if phase=='P0' else ['__seed42','__seed3407','']):specs.append(('MLP_HR'+suffix,'MLP_H'+suffix))
    for candidate,control in specs:
        c=models[candidate]['windows'];b=models[control]['windows'];p=pairs[candidate+'_VS_'+control]['full']
        cm,bm=c['full']['overall']['mae'],b['full']['overall']['mae'];cr,br=c['full']['overall']['rmse'],b['full']['overall']['rmse']
        cn,bn=c['near']['overall']['mae'],b['near']['overall']['mae']
        mae_ok=risk(cm) and risk(bm) and bm>0;rmse_ok=risk(cr) and risk(br);near_ok=risk(cn) and risk(bn)
        checks={
            'full_mae_risk_available':mae_ok,
            'full_relative_mae_gain_at_least_3pct':mae_ok and cm<=bm*.97,
            'full_absolute_mae_gain_at_least_0_0003':mae_ok and cm<=bm-.0003,
            'improved_cell_fraction_at_least_0_60':fraction(p['improved_cell_fraction']) and p['improved_cell_fraction']>=.6,
            'improved_condition_fraction_at_least_0_60':fraction(p['improved_condition_fraction']) and p['improved_condition_fraction']>=.6,
            'improved_type_fraction_at_least_0_60':fraction(p['improved_type_fraction']) and p['improved_type_fraction']>=.6,
            'full_rmse_risk_available':rmse_ok,
            'full_rmse_no_worse':rmse_ok and cr<=br,
            'near_mae_available':near_ok,
            'near_mae_no_more_than_5pct_worse':near_ok and cn<=bn*1.05}
        checks={name:bool(value) for name,value in checks.items()}
        pair_gates[candidate+'_VS_'+control]=dict(candidate=candidate,control=control,passed=all(checks.values()),checks=checks,
            failed_checks=[k for k,v in checks.items() if not v],observed=dict(new_full_mae=cm,control_full_mae=bm,
                absolute_mae_gain=p['absolute_mae_gain'],relative_mae_gain_percent=p['relative_mae_gain_percent'],
                improved_cell_fraction=p['improved_cell_fraction'],improved_condition_fraction=p['improved_condition_fraction'],
                improved_type_fraction=p['improved_type_fraction'],new_full_rmse=cr,control_full_rmse=br,new_near_mae=cn,control_near_mae=bn))
        if candidate in ('MLP_HR__seed42','MLP_HR'):
            checks2={ref:bool(risk(cm) and risk(models[ref]['windows']['full']['overall']['mae']) and
                         cm<models[ref]['windows']['full']['overall']['mae']) for ref in ('POOLED_TREND','BLOCK_GP','RIDGE_H',control)}
            strong[candidate]=dict(candidate=candidate,passed=all(checks2.values()),strictly_better_than=checks2,
                                   failed_controls=[k for k,v in checks2.items() if not v])
    passed=all(x['passed'] for x in [*pair_gates.values(),*strong.values()])
    failure=[k+':'+reason for k,row in pair_gates.items() for reason in row['failed_checks']]
    failure.extend(k+':not_strictly_better_than:'+reason for k,row in strong.items() for reason in row['failed_controls'])
    return dict(phase=phase,passed=passed,
        decision=('P0_INFORMATION_CANDIDATE_ELIGIBLE_FOR_PREREGISTERED_P1' if phase=='P0' else 'P1_INFORMATION_CONFIRMATION_ELIGIBLE_NOT_NETWORK_INNOVATION') if passed else 'STOP_INFORMATION_CANDIDATE_NO_ADDITIONAL_FITS',
        pair_gates=pair_gates,strong_control_gates=strong,all_failed_reasons=failure,
        frozen_thresholds=dict(relative_mae_gain_percent=3.,absolute_mae_gain_ratio=.0003,improved_cell_fraction=.6,
            improved_condition_fraction=.6,improved_type_fraction=.6,maximum_full_rmse_ratio=1.,maximum_near_mae_ratio=1.05),
        confidence_interval_used=False,network_innovation_claim=False,conditional_fits_authorized_by_this_pure_function=False)


def _independent_compare(first,second,path='',receipt=None):
    if receipt is None:receipt=dict(compared_values=0,failed_comparisons=0,max_absolute_difference=0.,failures=[])
    receipt['compared_values']+=1
    failed=False
    if isinstance(first,dict):
        failed=not isinstance(second,dict) or set(first)!=set(second)
        if not failed:
            for key in first:_independent_compare(first[key],second[key],path+'/'+str(key),receipt)
    elif isinstance(first,(list,tuple)):
        failed=not isinstance(second,(list,tuple)) or len(first)!=len(second)
        if not failed:
            for i,(a,b) in enumerate(zip(first,second)):_independent_compare(a,b,path+'/'+str(i),receipt)
    elif first is None or isinstance(first,(str,bool,int)):
        failed=type(first) is not type(second) or first!=second
    else:
        if not isinstance(second,(float,int,np.floating)) or not math.isfinite(float(first)) or not math.isfinite(float(second)):failed=True
        else:
            difference=abs(float(first)-float(second));receipt['max_absolute_difference']=max(receipt['max_absolute_difference'],difference)
            failed=not math.isclose(float(first),float(second),rel_tol=1e-10,abs_tol=1e-12)
    if failed:
        receipt['failed_comparisons']+=1
        if len(receipt['failures'])<10:receipt['failures'].append(path)
    return receipt


def independent_recompute(scored_pack, aggregate, condition_aliases, phase):
    """Recompute from caller-reloaded NPZ arrays + JSON metadata/records.

    This does not read files itself. Passing evaluate_models' in-memory pack is
    an in-memory check, not proof of a persisted-array replay; the runner records
    disk hashes and that it actually reopened its saved artifacts before calling.
    """
    if phase not in ('P0','P1') or aggregate.get('phase')!=phase:raise ScoringContractError('SAVED_PHASE_MISMATCH')
    a=scored_pack['arrays'];meta=scored_pack['cell_metadata']
    names=[str(v) for v in a['model_keys']];uids=[str(v) for v in a['uids']]
    expected=['POOLED_TREND','BLOCK_GP','RIDGE_H','RIDGE_HR','MLP_H__seed42','MLP_HR__seed42']
    if phase=='P1':expected+=['MLP_H__seed3407','MLP_HR__seed3407']
    if names!=expected or len(uids)!=len(set(uids)) or [v['uid'] for v in meta]!=uids:
        raise ScoringContractError('SAVED_MODEL_OR_CELL_METADATA_ORDER_CHANGED')
    h=np.asarray(a['h_days']);y=np.asarray(a['target_ratio']);mask=np.asarray(a['mask']);pred=np.asarray(a['prediction_ratio'])
    lengths=np.asarray(a['record_lengths'])
    if (h.ndim!=2 or h.shape!=y.shape or h.shape!=mask.shape or mask.dtype!=np.bool_ or
            h.shape[0]!=len(uids) or pred.shape!=(len(names),*h.shape) or lengths.shape!=(len(uids),)):
        raise ScoringContractError('SAVED_SCORING_ARRAY_SHAPES_CHANGED')
    prefixes=[];targets={};grids={name:{} for name in names}
    for i,row in enumerate(meta):
        size=int(lengths[i])
        if size!=lengths[i] or not 0<=size<=h.shape[1] or np.any(mask[i,size:]) or row['role']!='train':
            raise ScoringContractError('SAVED_ORIGINAL_LENGTH_PADDING_OR_ROLE_CHANGED')
        condition=tuple(row['condition'])
        if condition_aliases.get(condition)!=row['condition_alias']:raise ScoringContractError('SAVED_CANONICAL_CONDITION_CHANGED')
        prefix=SimpleNamespace(uid=uids[i],condition=condition,role='train',cell_type=row['cell_type'],
                               soc=row['nominal_soc'],temperature=row['nominal_temperature'])
        prefixes.append(prefix)
        targets[prefix.uid]=SimpleNamespace(indices=h[i,:size],ratio=y[i,:size],mask=mask[i,:size],uid=prefix.uid)
        valid=[j for j in range(size) if bool(mask[i,j])]
        for j in valid:
            if (not math.isfinite(float(h[i,j])) or float(h[i,j])!=int(h[i,j]) or not 0<int(h[i,j])<=7305 or
                    not math.isfinite(float(y[i,j])) or float(y[i,j])<=0):raise ScoringContractError('SAVED_SUPPORTED_TARGET_INVALID')
        for k,name in enumerate(names):
            grid=np.full(7306,np.nan)
            for j in valid:
                pos=int(h[i,j]);value=float(pred[k,i,j])
                if not math.isfinite(value) or (math.isfinite(grid[pos]) and grid[pos]!=value):
                    raise ScoringContractError('SAVED_PREDICTION_INVALID_OR_DUPLICATE_DAY_INCONSISTENT')
                grid[pos]=value
            grids[name][prefix.uid]=grid
    models,pairs,records=_pure_python_recompute(grids,targets,prefixes,condition_aliases,phase)
    gate=_independent_gate(models,pairs,phase)
    receipt=_independent_compare(dict(models=aggregate['models'],comparisons=aggregate['comparisons'],gate=aggregate['gate'],
                                      cell_records=scored_pack['cell_records']),
                                 dict(models=models,comparisons=pairs,gate=gate,cell_records=records))
    receipt.update(status='PASS' if receipt['failed_comparisons']==0 else 'FAIL',
        implementation='independent_Python_math_fsum_saved_arrays_no_production_metric_summary_pair_or_gate_helpers',
        atol=1e-12,rtol=1e-10,model_forwards=0,fit_calls=0,optimizer_updates=0,original_labels_regenerated=False,
        caller_must_attest_disk_reload_and_bound_hashes=True)
    if receipt['failed_comparisons']:raise ScoringContractError('SAVED_INDEPENDENT_RECOMPUTATION_MISMATCH:'+str(receipt['failures']))
    return receipt


def evaluate_models(predictions, targets, prefixes, condition_aliases, phase):
    """Return (public aggregate, private scored pack, independent formula receipt).

    No filesystem reads. Real 120/119/5165 support and five-fold unique coverage
    are caller's locked cohort checks; pure fixtures may use a smaller cohort.
    """
    prefixes=list(prefixes);_check_inputs(predictions,targets,prefixes,condition_aliases,phase)
    records={key:metrics.score_grids(prefixes,targets,predictions[key]) for key in model_keys(phase)}
    if phase=='P1':
        for family in ('MLP_H','MLP_HR'):
            records[family]=metrics.mean_seed_risks([records[family+'__seed42'],records[family+'__seed3407']])
    summaries={key:_model_summary(value,prefixes,condition_aliases) for key,value in records.items()}
    pairs={a+'_VS_'+b:pair_records(records[a],records[b],prefixes,condition_aliases) for a,b in comparison_pairs(phase)}
    gate=evaluate_gate(summaries,pairs,phase)
    independent_models,independent_pairs,independent_records=_pure_python_recompute(predictions,targets,prefixes,condition_aliases,phase)
    independent_gate=_independent_gate(independent_models,independent_pairs,phase)
    receipt=_independent_compare(dict(models=summaries,comparisons=pairs,gate=gate,cell_records=records),
                                 dict(models=independent_models,comparisons=independent_pairs,gate=independent_gate,cell_records=independent_records))
    receipt.update(status='PASS' if receipt['failed_comparisons']==0 else 'FAIL',
        implementation='independent_Python_math_fsum_no_production_metric_summary_pair_or_gate_helpers',
        atol=1e-12,rtol=1e-10,model_forwards=0,fit_calls=0,optimizer_updates=0,original_labels_regenerated=False,
        boundary='in_memory_check_not_persisted_array_replay')
    if receipt['failed_comparisons']:raise ScoringContractError('INDEPENDENT_RECOMPUTATION_MISMATCH:'+str(receipt['failures']))
    public=dict(phase=phase,models=summaries,comparisons=pairs,gate=gate,
        scope_flags=dict(source_internal_OOF=True,validation_or_sealed_target_decodes=0,no_prediction_ensemble=True,
            averaged_seed_risks=phase=='P1',no_confidence_intervals=True,information_qualification_not_network_innovation=True,
            caller_must_verify_published_all_phase_barrier_before_targets=True,upstream_unique_five_fold_coverage_not_provable_from_dict=True),
        fit_calls=0,optimizer_updates=0,model_forwards=0)
    return public,_pack(predictions,targets,prefixes,condition_aliases,phase,records),receipt
