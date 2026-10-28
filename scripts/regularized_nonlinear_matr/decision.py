"""Source-specific resource decisions; ordinary mixed kernels are baselines."""
from __future__ import annotations

def find(rows,source,candidate,baseline,window='full',population='all'):
    at=[r for r in rows if all(r.get(k)==v for k,v in dict(source=source,candidate=candidate,baseline=baseline,window=window,population=population).items())]
    return at[0] if len(at)==1 else None

def source_decision(source,paired,intervals,specs,splits):
    full=find(paired,source,'K-FULL','L-FULL');near=find(paired,source,'K-FULL','L-FULL','near')
    selected={s:next((x.get('selected_eta') for x in specs if x['source']==source and x['split']==s and x['model']=='K-FULL'),None) for s in splits}
    base=dict(source=source,scope='SINGLE_SPLIT_EXTERNAL_SCOPE' if source=='MATR' and len(splits)==1 else 'TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT',
        full=full,near=near,bootstrap=find(intervals,source,'K-FULL','L-FULL'),selected_FULL_K_eta_by_split=selected,
        confidence_interval_is_gate=False,group_majority_is_gate=False,neural_seed_repetitions=0)
    if not full or not near or full['status']!='COMPLETE' or near['status']!='COMPLETE':
        return dict(base,status='EXECUTION_LIMITED',resource_pass=False,gates={},reasons=['missing_registered_comparison_or_window_support'])
    near_delta=(near['candidate_mae']-near['baseline_mae'])/near['baseline_mae'] if near['baseline_mae']>0 else None
    gates={
        'relative_full_gain_at_least_2_percent':dict(pass_gate=full['gain_rel'] is not None and full['gain_rel']>=.02,value=full['gain_rel'],threshold=.02),
        'absolute_full_gain_at_least_0_0005':dict(pass_gate=full['gain_abs']>=.0005,value=full['gain_abs'],threshold=.0005),
        'every_prespecified_split_improves':dict(pass_gate=set(full['by_split'])==set(splits) and all(x['gain_abs']>0 for x in full['by_split'].values()),gain_by_split={s:x['gain_abs'] for s,x in full['by_split'].items()}),
        'near_overall_degradation_at_most_5_percent':dict(pass_gate=near_delta is not None and near_delta<=.05,value=near_delta,maximum=.05),
        'FULL_K_selects_positive_eta_each_split':dict(pass_gate=all(v is not None and v>0 for v in selected.values()),eta_by_split=selected)}
    passed=all(r['pass_gate'] for r in gates.values())
    raw=find(paired,source,'L-FULL','L-SM')
    raw_direction=bool(raw and raw['status']=='COMPLETE' and raw['gain_abs']>0 and all(x['gain_abs']>0 for x in raw['by_split'].values()))
    return dict(base,status='PASS' if passed else 'NO_ADDITIONAL_NONLINEAR_RESOURCE_GAIN',resource_pass=passed,gates=gates,
        reasons=[k for k,v in gates.items() if not v['pass_gate']],linear_RAW_increment=raw,
        linear_RAW_positive_overall_and_each_split=raw_direction,
        selected_linear_fallback_splits=[s for s,v in selected.items() if v==0])

def decide(paired,intervals,*,specs,source_splits,scope=None,execution_flags=None):
    sources={s:source_decision(s,paired,intervals,specs,splits) for s,splits in source_splits.items()}
    isu=sources['ISU_ILCC'];matr=sources.get('MATR')
    if matr is None:
        exit='ISU_COMPLETE_MATR_INFEASIBLE'
        next_step='完成 ISU 核比较，保留 MATR 资格或协议划分的精确缺口；本轮不放宽条件或追加模型。'
    elif isu['resource_pass'] and matr['resource_pass']:
        exit='REGULARIZED_NONLINEAR_BASELINE_WITH_SECOND_SOURCE_INTERNAL_SUPPORT'
        next_step='将受正则非线性保留为强基线；后续只针对同信息强基线仍存在的具体误差另行登记机制问题，混合核本身不称创新。'
    elif isu['resource_pass']:
        exit='ISU_GAIN_SOURCE_SCOPE_DEPENDENT'
        next_step='保留 ISU 范围的非线性结果及 MATR 反例；不得改分组、补元数据或借跨来源平均挽救本轮。'
    elif matr.get('linear_RAW_positive_overall_and_each_split'):
        exit='RIDGE_RETAINED_WITH_SECOND_SOURCE_RAW_INFORMATION_SUPPORT'
        next_step='接受当前固定表示下 ISU 的线性强基线地位，保留 MATR 内部协议留出上的 RAW 信息证据；不自动切换树、其它核或更大网络。'
    else:
        exit='NO_CONSISTENT_EXTRA_MODEL_GAIN_IN_CURRENT_KERNEL_SCOPE'
        next_step='保留全部来源与信息预算的结果，关闭本轮核扩展；不能据此宣称 VIQ 无信息、任务不可做或所有非线性无效。'
    if any(x['status']=='EXECUTION_LIMITED' for x in sources.values()):exit='EXECUTION_LIMITED_RESULTS_RETAINED'
    return dict(status='COMPLETE',research_exit=exit,main_followup_decision=next_step,sources=sources,
        scope=scope or {},execution_flags=execution_flags or {},sources_never_averaged_together=True,
        ordinary_kernel_or_guard_is_innovation=False,cross_source_zero_shot_transfer_tested=False,
        historically_exposed_development=True,confidence_intervals_are_descriptive=True,
        further_training_started=False,additional_training_authorized=False,
        limitations=['fixed_summary_representation','finite_protocol_groups','source_specific_training','historical_development_exposure',
            'bootstrap_conditions_on_frozen_models_and_selection','no_physical_causality','no_unseen_chemistry_claim'])
