"""Unified saved-grid scoring after the 99-fit publication barrier. No fits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

import kim_operation_metrics as metrics
import score_kim_operation_source_baselines as oldscore
import run_kim_information_controls as runner

WINDOWS = {**metrics.WINDOWS, 'prefix_identifiable_1_14': (0,14), 'order_ambiguous_15_20': (14,20)}
INFOS = ('HF','HP','HC','HO')
SEEDS = (42,3407)
FAMILIES = ('ET','MLP')
FUNCTIONS = oldscore.FUNCTION_NAMES
public = oldscore._public


def records_for_window(prediction, target, mask, metadata, window):
    """Extra windows use explicit supervision masks in the unchanged full validator.

    Private records keep validator window='full' for the two additional masks;
    public summaries carry their actual registered name and record bounds.
    This never mutates the frozen metrics module or its WINDOWS.
    """
    if window in metrics.WINDOWS:
        return metrics.cell_metrics(prediction,target,mask,metadata,window)
    lo,hi = WINDOWS[window]
    support = np.zeros_like(mask, dtype=bool)
    support[:,lo:hi] = mask[:,lo:hi]
    return metrics.cell_metrics(prediction,target,support,metadata,'full')


def label_window(value, window):
    result = public(value)
    result['window'] = window
    result['record_slot_bounds_inclusive'] = [WINDOWS[window][0]+1,WINDOWS[window][1]]
    return result


def summary(windows):
    result = {'windows': {w: label_window(metrics.aggregate_cells(r),w) for w,r in windows.items()}}
    for field,label in (('fold','by_fold'),('first_category','by_first_category')):
        result[label] = {str(v): {w: label_window(metrics.aggregate_cells([r for r in rows if r[field]==v]),w)
                          for w,rows in windows.items()} for v in sorted({r[field] for r in windows['full']})}
    return result


def comparison(new, base, nboot=10000):
    out = {'windows': {w: label_window(metrics.paired_comparison(new[w],base[w],nboot=nboot),w) for w in WINDOWS}}
    for field,label in (('fold','by_fold'),('first_category','by_first_category')):
        out[label] = {str(v): {w: label_window(metrics.paired_comparison(
            [r for r in new[w] if r[field]==v],[r for r in base[w] if r[field]==v],nboot=nboot),w)
            for w in WINDOWS} for v in sorted({r[field] for r in new['full']})}
    return out


def qualification(records, nboot=10000):
    answer = {}
    for name,newinfo,baseinfo,main_window in (
            ('future_exposure','HC','HP','full'),
            ('ordered_information','HO','HC','order_ambiguous_15_20')):
        conditions, details = {}, {}
        for family in FAMILIES:
            pair = comparison(records[f'{family}_{newinfo}'],records[f'{family}_{baseinfo}'],nboot)
            details[family] = pair
            pp = pair['windows'][main_window]
            conditions[f'{family}_gain_at_least_5_percent'] = pp['relative_gain_percent'] is not None and pp['relative_gain_percent']>=5
            conditions[f'{family}_favorable_folds_at_least_two'] = sum(
                d[main_window]['absolute_gain'] is not None and d[main_window]['absolute_gain']>0
                for d in pair['by_fold'].values())>=2
            conditions[f'{family}_improved_cells_at_least_55_percent'] = pp['improved_cell_fraction'] is not None and pp['improved_cell_fraction']>=.55
            conditions[f'{family}_group_ci95_lower_positive'] = pp['absolute_gain_ci95'] is not None and pp['absolute_gain_ci95'][0]>0
            if name=='ordered_information':
                for window,tolerance in (('full',1.02),('near',1.05)):
                    p = pair['windows'][window]
                    conditions[f'{family}_{window}_nonworsening'] = (p['baseline_mae'] is not None
                        and p['baseline_mae']>0 and p['new_mae']<=tolerance*p['baseline_mae'])
        details['MLP_same_seed'] = {}
        for seed in SEEDS:
            pair = comparison(records[f'MLP_{newinfo}_SEED{seed}'],records[f'MLP_{baseinfo}_SEED{seed}'],nboot)
            details['MLP_same_seed'][str(seed)] = pair
            p = pair['windows'][main_window]
            conditions[f'MLP_seed{seed}_gain_positive'] = p['absolute_gain'] is not None and p['absolute_gain']>0
            if name=='ordered_information':
                for window,tolerance in (('full',1.02),('near',1.05)):
                    p = pair['windows'][window]
                    conditions[f'MLP_seed{seed}_{window}_nonworsening'] = (p['baseline_mae'] is not None
                        and p['baseline_mae']>0 and p['new_mae']<=tolerance*p['baseline_mae'])
        answer[name] = dict(decision='RETAIN_INFORMATION_QUESTION_ONLY' if all(conditions.values()) else 'STOP_CURRENT_INFORMATION_CLAIM',
                            conditions=conditions,comparison=details,
                            scope='exposed_development_information_qualification_not_new_network_or_causality')
    return answer


def calculate_scores(grids,target,mask,cases,nboot=10000):
    expected = {f'ET_{i}' for i in INFOS}|{f'MLP_{i}_SEED{s}' for i in INFOS for s in SEEDS}|set(FUNCTIONS)
    if set(grids)!=expected:
        raise ValueError('REGISTERED_15_GRID_SET_REQUIRED')
    metadata = [{k:c[k] for k in metrics.META_KEYS} for c in cases]
    records = {name: {w:records_for_window(p,target,mask,metadata,w) for w in WINDOWS} for name,p in grids.items()}
    for information in INFOS:
        records[f'MLP_{information}'] = {w:metrics.combine_seed_metrics({s:records[f'MLP_{information}_SEED{s}'][w] for s in SEEDS}) for w in WINDOWS}
    result = dict(metric_unit='Ah', MAPE_unit='percent', bootstrap_resamples=nboot, bootstrap_seed=2024,
                  seed_reduction='mean_cell_risk_not_prediction_ensemble',
                  source_development_labels_previously_exposed=True,
                  models={name:summary(w) for name,w in records.items()},
                  information_chain={f'{family}_{ni}_vs_{bi}':comparison(records[f'{family}_{ni}'],records[f'{family}_{bi}'],nboot)
                       for family in FAMILIES for ni,bi in (('HP','HF'),('HC','HP'),('HO','HC'))},
                  shared_history_vs_functions={f'{family}_HF_vs_{fn}':comparison(records[f'{family}_HF'],records[fn],nboot)
                       for family in FAMILIES for fn in FUNCTIONS},
                  gates=qualification(records,nboot),
                  limitations=['record_order_only_not_physical_chronology_or_online',
                      'same_total_parameters_not_same_effective_capacity','known_plan_scenario_not_unknown_future',
                      'h1_to14_summary_identifies_prefix_order','h15_to20_different_cells_not_same_state_branch',
                      'fixed_prediction_group_CI_not_retraining_selection_or_independent_test'])
    return result,records


def verify_publication(public_root,expected_head):
    if not isinstance(expected_head,str) or not re.fullmatch('[0-9a-f]{40}',expected_head):
        raise ValueError('FULL_EXPECTED_REMOTE_COMMIT_REQUIRED')
    freeze=runner.read_json(public_root/'PREDICTION_FREEZE.json')
    lock=runner.read_json(public_root/'EXECUTION_LOCK.json')
    attest=runner.read_json(public_root/'PUBLICATION_ATTESTATION.json')
    barrier=attest.get('barrier_commit')
    if (attest.get('schema')!='KIM_INFORMATION_PREDICTION_PUBLICATION_V1' or
        attest.get('status')!='VERIFIED_BARRIER_PUBLICATION' or attest.get('remote_url')!=oldscore.PCSA_URL or
        attest.get('branch')!=oldscore.BRANCH or not isinstance(barrier,str) or not re.fullmatch('[0-9a-f]{40}',barrier) or
        attest.get('verified_remote_head_at_barrier')!=barrier or
        attest.get('prediction_freeze_sha256')!=runner.sha(public_root/'PREDICTION_FREEZE.json') or
        attest.get('execution_lock_sha256')!=runner.sha(public_root/'EXECUTION_LOCK.json')):
        raise ValueError('PUBLICATION_ATTESTATION_BINDING_MISMATCH')
    if oldscore._git(['ls-remote',oldscore.PCSA_URL,'refs/heads/'+oldscore.BRANCH]).decode('ascii').splitlines()!=[expected_head+'\trefs/heads/'+oldscore.BRANCH]:
        raise ValueError('EXPECTED_REMOTE_HEAD_MISMATCH')
    oldscore._git(['merge-base','--is-ancestor',barrier,expected_head])
    for commit,name,local in ((barrier,'PREDICTION_FREEZE.json',freeze),(barrier,'EXECUTION_LOCK.json',lock),
                               (expected_head,'PUBLICATION_ATTESTATION.json',attest)):
        relative=(public_root/name).relative_to(runner.REPO).as_posix()
        if json.loads(oldscore._git(['show',f'{commit}:{relative}']).decode('utf-8'))!=local:
            raise ValueError('PUBLISHED_JSON_CONTENT_MISMATCH')
    for relative in runner.identity():
        if oldscore._git(['show',f'{expected_head}:{relative}']).decode('utf-8').replace('\r\n','\n')!=(runner.REPO/relative).read_text(encoding='utf-8').replace('\r\n','\n'):
            raise ValueError('EXECUTION_CODE_NOT_PUBLISHED')
    return dict(verified_remote_head=expected_head,barrier_commit=barrier,
                prediction_freeze_sha256=runner.sha(public_root/'PREDICTION_FREEZE.json'))


def accounting(lock,private_root,public_root):
    totals=dict(shared_fit_attempts=0,completed_shared_fits=0,scaler_fits=0,sklearn_fits=0,
                neural_trainings=0,optimizer_updates=0,completed_epochs=0)
    for unit in lock['units']:
        runner.verify_completed(unit,private_root,public_root)
        directory=private_root/'units'/unit['unit']
        if {p.name for p in (directory/'fits').iterdir() if p.is_dir()}!=set(runner.expected_job_tags(unit['family'])):
            raise ValueError('UNREGISTERED_FIT_DIRECTORY')
        for job in runner.read_json(directory/'FIT_LEDGER.json'):
            fit=job['result']
            if fit.get('family')!=unit['family'] or fit.get('information')!=unit['information'] or fit.get('seed')!=unit['seed']:
                raise ValueError('FIT_IDENTITY_MISMATCH')
            for key in ('shared_predictor_fit_attempts','completed_shared_predictor_fits','scaler_fits'):
                if type(fit.get(key)) is not int or fit[key]!=1:
                    raise ValueError('ONE_ATTEMPT_REQUIRED')
            totals['shared_fit_attempts']+=1; totals['completed_shared_fits']+=1; totals['scaler_fits']+=1
            totals['sklearn_fits' if unit['family']=='ET' else 'neural_trainings']+=1
            totals['optimizer_updates']+=fit['optimizer_updates']; totals['completed_epochs']+=fit['completed_epochs']
    if (totals['shared_fit_attempts'],totals['completed_shared_fits'],totals['scaler_fits'],totals['sklearn_fits'],totals['neural_trainings'])!=(99,99,99,45,54):
        raise ValueError('REGISTERED_99_FIT_ACCOUNTING_MISMATCH')
    return totals


def load_grid(unit,root,cases,information,grids):
    directory=root/'units'/unit['unit']
    held=[c for c in cases if c['fold']==unit['fold']]
    fields=('uid','group','first_category','fold','rep','order')
    if runner.read_json(directory/'HELDOUT_CASES.json')!=[{k:c[k] for k in fields} for c in held]:
        raise ValueError('GRID_ROW_IDENTITY_MISMATCH')
    with np.load(directory/'PREDICTIONS.npz',allow_pickle=False) as pack:
        if set(pack.files)!={'prediction_Ah'}:
            raise ValueError('GRID_KEYS')
        p=np.asarray(pack['prediction_Ah'],dtype=np.float64)
    if p.shape!=(24,20) or not np.isfinite(p).all():
        raise ValueError('GRID_SHAPE_OR_FINITE')
    name=f"{unit['family']}_{information}"+(f"_SEED{unit['seed']}" if unit['family']=='MLP' else '')
    grid=grids.setdefault(name,np.full((len(cases),20),np.nan))
    indices=[i for i,c in enumerate(cases) if c['fold']==unit['fold']]
    if np.isfinite(grid[indices]).any():
        raise ValueError('DUPLICATE_GRID_ASSIGNMENT')
    grid[indices]=p


def score(private_root,public_root,expected_remote_head):
    private_root,public_root=Path(private_root).resolve(),Path(public_root).resolve()
    directory=private_root/'scoring'; directory.mkdir(parents=True,exist_ok=True)
    runner.new_json(directory/'CLAIM.json',dict(single_attempt=True,identity=runner.identity(),new_fits=0))
    try:
        lock=runner.verified_lock(private_root,public_root)
        freeze=runner.verify_complete(private_root,public_root)
        if runner.read_json(public_root/'PREDICTION_FREEZE.json')!=freeze:
            raise ValueError('PREDICTION_BARRIER_MISMATCH')
        publication=verify_publication(public_root,expected_remote_head)
        counts=accounting(lock,private_root,public_root)
        grids={}
        for unit in lock['units']:
            load_grid(unit,private_root,lock['cases'],unit['information'],grids)
        for reused in lock['reused_ho']:
            load_grid(reused['unit_spec'],runner.OLD_PRIVATE,lock['cases'],'HO',grids)
        function_freeze=runner.read_json(runner.OLD_PUBLIC/'FUNCTION_PREDICTION_FREEZE.json')
        path=runner.OLD_PRIVATE/'scoring/FUNCTION_GRIDS.npz'
        if runner.sha(path)!=function_freeze['function_grid_sha256']:
            raise ValueError('OLD_FUNCTION_GRID_SHA_DRIFT')
        with np.load(path,allow_pickle=False) as pack:
            if set(pack.files)!=set(FUNCTIONS):
                raise ValueError('OLD_FUNCTION_KEYS')
            grids.update({k:np.asarray(pack[k],dtype=np.float64) for k in pack.files})
        if len(grids)!=15 or any(p.shape!=(72,20) or not np.isfinite(p).all() for p in grids.values()):
            raise ValueError('ALL_GRIDS_REQUIRED_BEFORE_TARGET_DECODE')
        y,mask=runner.load_targets(lock['cases'],Path(lock['product_root']),allowed_ids={c['uid'] for c in lock['cases']})
        np.savez_compressed(directory/'SCORED_PREDICTIONS_LABELS_MASKS.npz',target_Ah=y,mask=mask,
                            **{'prediction_'+k:v for k,v in grids.items()})
        runner.new_json(directory/'CELL_METADATA.json',[{k:c[k] for k in metrics.META_KEYS} for c in lock['cases']])
        result,records=calculate_scores(grids,y,mask,lock['cases'])
        runner.new_json(directory/'ALL_CELL_METRICS.json',records)
        result.update(schema='KIM_INFORMATION_RESULTS_V1',status='SCORED_EXPOSED_SOURCE_OOF',
                      formal_fit_accounting=counts,publication=publication,reused_HO_final_models=9,
                      new_analytic_estimations=0,new_fits_during_scoring=0,new_model_forwards_during_scoring=0,
                      new_optimizer_updates_during_scoring=0,sealed_or_outer_evaluations=0,
                      private_scored_pack_sha256=runner.sha(directory/'SCORED_PREDICTIONS_LABELS_MASKS.npz'),
                      private_cell_metrics_sha256=runner.sha(directory/'ALL_CELL_METRICS.json'))
        runner.new_json(public_root/'INFORMATION_RESULTS.json',public(result))
        done=dict(status='COMPLETE_INFORMATION_CONTROL_SCORING',formal_shared_fits=99,
                  new_fits=0,new_model_forwards=0,new_optimizer_updates=0,new_analytic_estimations=0,
                  public_results_sha256=runner.sha(public_root/'INFORMATION_RESULTS.json'),publication=publication)
        runner.new_json(directory/'DONE.json',done); runner.new_json(public_root/'SCORING_DONE.json',done)
        return done
    except Exception as exc:
        failure=dict(status='HALT_NO_AUTOMATIC_RESCORING',error_class=type(exc).__name__,error=str(exc))
        runner.new_json(directory/'FAILURE.json',failure)
        runner.new_json(public_root/'SCORING_FAILURE.json',{k:v for k,v in failure.items() if k!='error'})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-root',type=Path,default=runner.DEFAULT_PRIVATE)
    parser.add_argument('--public-root',type=Path,default=runner.DEFAULT_PUBLIC)
    parser.add_argument('--expected-remote-head',required=True)
    a=parser.parse_args()
    print(json.dumps(score(a.private_root,a.public_root,a.expected_remote_head),ensure_ascii=False))
