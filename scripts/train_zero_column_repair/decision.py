"""Keep numerical repair, fixed-weight intervention and learned gains distinct."""
from __future__ import annotations
from .readout import PRIMARY,CONTRASTS,SPLITS,SEEDS


def find(rows,candidate,baseline,window='full',subset='all',population='all'):
    at=[r for r in rows if all(r.get(k)==v for k,v in dict(candidate=candidate,baseline=baseline,
        window=window,subset=subset,population=population).items())]
    return at[0] if len(at)==1 else None


def contrast_decision(candidate,baseline,contrasts,bootstrap,*,resource_rule=False):
    full=find(contrasts,candidate,baseline);near=find(contrasts,candidate,baseline,'near')
    meta=dict(candidate=candidate,baseline=baseline,primary=(candidate,baseline)==PRIMARY,
        resource_rule_applied=resource_rule,subset='all',population='all',
        confidence_interval_is_gate=False,group_majority_is_gate=False,
        full=full,near=near,bootstrap=find(bootstrap,candidate,baseline))
    if not full or not near or full.get('status')!='COMPLETE' or near.get('status')!='COMPLETE':
        return dict(meta,status='EXECUTION_LIMITED',resource_pass=False if resource_rule else None,
            reasons=['prespecified_units_or_support_not_complete'],gates={})
    if not resource_rule:
        gain=[r['gain_abs'] for bucket in ('by_split','by_seed') for r in full[bucket].values() if r is not None]
        sensitive=bool(gain and min(gain)<0<max(gain))
        return dict(meta,status='DIRECTION_SENSITIVE' if sensitive else 'DESCRIPTIVE',resource_pass=None,reasons=[],gates={})
    near_b=near['baseline_mae'];near_delta=near['candidate_mae']-near_b
    near_rel=near_delta/near_b if near_b>0 else None
    bysplit=full.get('by_split',{});byseed=full.get('by_seed',{})
    gates={
        'relative_full_gain_at_least_2_percent':dict(pass_gate=full['gain_rel'] is not None and full['gain_rel']>=.02,
            gain_rel=full['gain_rel'],threshold=.02),
        'absolute_full_gain_at_least_0_0005':dict(pass_gate=full['gain_abs']>=.0005,gain_abs=full['gain_abs'],threshold=.0005),
        'both_G_directions_positive':dict(pass_gate=set(bysplit)==set(SPLITS) and all(r and r['gain_abs']>0 for r in bysplit.values()),
            gain_abs_by_G={k:r['gain_abs'] if r else None for k,r in bysplit.items()}),
        'both_seed_overall_directions_positive':dict(pass_gate=set(byseed)==set(map(str,SEEDS)) and all(r and r['gain_abs']>0 for r in byseed.values()),
            gain_abs_by_seed={k:r['gain_abs'] if r else None for k,r in byseed.items()}),
        'near_overall_degradation_at_most_5_percent':dict(pass_gate=near_rel is not None and near_rel<=.05,
            baseline_mae=near_b,candidate_mae=near['candidate_mae'],candidate_minus_baseline_abs=near_delta,
            candidate_minus_baseline_rel=near_rel,maximum_degradation=.05)}
    passed=all(r['pass_gate'] for r in gates.values())
    return dict(meta,status='PASS' if passed else 'DOES_NOT_EXCEED_SAME_FEATURE_RIDGE',resource_pass=passed,
        gates=gates,reasons=[k for k,r in gates.items() if not r['pass_gate']])


def decide(contrasts,bootstrap,*,execution_flags=None,scope=None):
    flags=execution_flags or {};primary=contrast_decision(*PRIMARY,contrasts,bootstrap,resource_rule=True)
    auxiliary={a+' - '+b:contrast_decision(a,b,contrasts,bootstrap) for a,b in CONTRASTS[1:]}
    checks=flags.get('unaffected_forward_checks',[])
    invariance='PASS' if len(checks)==8 and all(r.get('status')=='PASS' for r in checks) else (
        'FAIL' if any(r.get('status')=='FAIL' for r in checks) else 'EXECUTION_LIMITED')
    finding='NONLINEAR_BASELINE_RESOURCE_GATE_PASSED' if primary['resource_pass'] else (
        'EXECUTION_LIMITED' if primary['status']=='EXECUTION_LIMITED' else 'RIDGE_REMAINS_STRONG_BASELINE')
    return dict(status='COMPLETE',primary_contrast=PRIMARY[0]+' - '+PRIMARY[1],
        primary_contrast_status=primary['status'],primary_resource_pass=primary['resource_pass'],
        research_exit=finding,primary=primary,auxiliary_findings=auxiliary,
        three_layers=dict(engineering=dict(question='训练恒零列的部署输入路径是否已受控',
            status='SEE_FROZEN_GUARD_AND_EQUIVALENCE_RECEIPTS',
            definition='各G旧FULL FP64训练值严格全零列；只赋零，不修改其它列或标签',
            test_benefit_used_to_choose_guard=False),
            fixed_weights=dict(question='保持旧参数时输入防护修复多少错误',unaffected_output_invariance=invariance,
                contrast_names=['Intervention-Summary-MLP-'+a+' - Old-Summary-MLP-'+a for a in ('NM','AM')],
                intervention_is_newly_selected_pipeline=False,remaining_error_must_be_reported=True),
            learned_pipeline=dict(question='正确防护选模流程下的同信息MLP是否超过Ridge',
                research_exit=finding,primary_resource_pass=primary['resource_pass'])),
        main_followup_decision=('保留修复后小型非线性为强基线；仅在其剩余具体误差上登记机制问题，不把普通MLP或数值防护命名为论文创新。'
            if primary['resource_pass'] else '保留修复后的同信息Ridge为最低强基线；不自动加宽、加深MLP或恢复旧复杂支路；下一阶段须先提出当前基线仍未解决的可检验误差。'),
        scope=dict(sources=['ISU_ILCC'],splits=list(SPLITS),historically_exposed_development=True,
            unseen_source_claim=False,strict_compositional_generalization_claim=False,details=scope or {}),
        execution_flags=flags,confidence_intervals_are_descriptive=True,bootstrap_CI_is_resource_gate=False,
        group_improvement_fraction_is_resource_gate=False,ordinary_MLP_is_paper_innovation=False,
        additional_training_authorized=False,
        limitations=['two_seeds','overlapping_G_training_sets','historical_test_exposure',
            'fixed_training_CI_excludes_training_and_selection_uncertainty',
            'prefix_information_does_not_identify_latent_electrochemical_state',
            'input_guard_does_not_establish_physical_causality','no_external_source_replication'])
