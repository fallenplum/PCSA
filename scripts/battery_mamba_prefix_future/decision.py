"""Resource gates are prespecified; descriptive intervals never add a gate."""
from __future__ import annotations
SEEDS=(42,3407)

def find(rows,candidate,baseline,window='full',population='all'):
    out=[r for r in rows if all(r.get(k)==v for k,v in dict(candidate=candidate,baseline=baseline,window=window,population=population).items())]
    return out[0] if len(out)==1 else None

def directions(full,splits):
    if not full or full.get('status')!='COMPLETE':return False
    bg=full.get('by_split',{});bs=full.get('by_seed',{})
    return set(bg)==set(splits) and set(bs)==set(map(str,SEEDS)) and all(v and v['gain_abs']>0 for v in [*bg.values(),*bs.values()])

def resource(candidate,baseline,paired,bootstrap,splits):
    full=find(paired,candidate,baseline);near=find(paired,candidate,baseline,'near')
    result={'candidate':candidate,'baseline':baseline,'full':full,'near':near,
        'bootstrap':find(bootstrap,candidate,baseline),'CI_is_gate':False,'group_majority_is_gate':False}
    if not full or not near or full.get('status')!='COMPLETE' or near.get('status')!='COMPLETE':
        return dict(result,status='EXECUTION_LIMITED',resource_pass=False,gates={},reasons=['missing_registered_model_or_window_support'])
    nbase=near['baseline_mae'];ndelta=(near['candidate_mae']-nbase)/nbase if nbase>0 else None
    bg=full.get('by_split',{});bs=full.get('by_seed',{})
    gates={
        'full_relative_gain_at_least_2_percent':{'pass_gate':full['gain_rel'] is not None and full['gain_rel']>=.02,'value':full['gain_rel'],'threshold':.02},
        'full_absolute_gain_at_least_0_0005':{'pass_gate':full['gain_abs']>=.0005,'value':full['gain_abs'],'threshold':.0005},
        'each_split_direction_positive':{'pass_gate':set(bg)==set(splits) and all(v and v['gain_abs']>0 for v in bg.values()),'by_split':bg},
        'each_seed_overall_direction_positive':{'pass_gate':set(bs)==set(map(str,SEEDS)) and all(v and v['gain_abs']>0 for v in bs.values()),'by_seed':bs},
        'near_degradation_at_most_5_percent':{'pass_gate':ndelta is not None and ndelta<=.05,'value':ndelta,'maximum':.05}}
    passed=all(v['pass_gate'] for v in gates.values())
    return dict(result,status='PASS' if passed else 'NO_GO',resource_pass=passed,gates=gates,
        reasons=[k for k,v in gates.items() if not v['pass_gate']])

def decide(paired,bootstrap,*,source,splits,arms,baseline_models,interaction=None,execution_flags=None,scope=None):
    budgets={}
    for budget in ('A','B'):
        candidate='HierMamba_Flow_'+budget;direct='HierMamba_Direct_'+budget;baseline='Ridge_RAW_'+budget
        if candidate not in arms:continue
        rr=resource(candidate,baseline,paired,bootstrap,splits)
        head=find(paired,candidate,direct)
        mechanism=directions(head,splits)
        strong=resource(candidate,'Ridge_S_'+budget,paired,bootstrap,splits) if source=='MATR' and 'Ridge_S_'+budget in baseline_models else None
        floor_pass=rr['resource_pass'] and (strong is None or strong['resource_pass'])
        budgets[budget]={'budget':budget,'resource':rr,'resource_pass':rr['resource_pass'],
            'stronger_S_baseline':strong,'all_prespecified_strong_baselines_pass':floor_pass,
            'direct_resource_description_not_P3_gate':resource(direct,baseline,paired,bootstrap,splits),
            'matched_direct_comparison':head,'mechanism_pass':mechanism,
            'mechanism_rule':'full head gain strictly positive in each split and each seed; no CI gate',
            'qualifies_for_P3':bool(floor_pass and mechanism),
            'Mamba_specific_causality_established':False,'GRU_B_control_trained':False if budget=='B' else None}
    approved=next((b for b in ('A','B') if budgets.get(b,{}).get('qualifies_for_P3')),None)
    if source=='ISU_ILCC':
        gate={'status':'APPROVED' if approved else 'NOT_APPROVED','budget':approved,
            'rule':'A first, else B; resource strong-baseline and matched-direct consistency',
            'data_feasible_but_not_sufficient':True,'maximum_external_units':8 if approved else 0}
        exit='P3_ELIGIBLE_CONTROLLED_BASELINE' if approved else 'LATENT_FLOW_MECHANISM_RESOURCE_NO_GO'
        next_step=('仅执行已冻结的 MATR 双划分 Direct/Flow 复验，不追加架构或把普通状态流称创新。' if approved else
            '本轮 latent-flow 机制不晋级，不启动 MATR 神经训练；保留 Direct 与强基线的正负证据，不能将 Flow 门槛失败解释为全部 Mamba 无效。')
    else:
        gate={'status':'EXTERNAL_REVALIDATION_TERMINAL','budget':None,'maximum_external_units':0}
        exit='EXTERNAL_CONTROLLED_BASELINE_SUPPORTED' if approved else 'EXTERNAL_SUPPORT_NOT_ESTABLISHED'
        next_step='按预登记外部范围报告所有正负结果；必须同时对照 RAW 与较强 S 基线，不继续追加模型。'
    return {'status':'COMPLETE','source':source,'research_exit':exit,'budget_decisions':budgets,'p3_gate':gate,
        'main_followup_decision':next_step,'head_gain_interaction':interaction or [],'scope':scope or {},
        'execution_flags':execution_flags or {},'bootstrap_CI_is_gate':False,'group_or_battery_improvement_fraction_is_gate':False,
        'deterministic_baselines_are_not_independent_seeds':True,'latent_stability_implies_SOH_stability':False,
        'query_grid_consistency_is_unique_to_flow':False,'Mamba_specific_mechanism_established':False,
        'additional_unregistered_training_authorized':False,'historical_development_exposure_retained':True,
        'cross_source_zero_shot_transfer_tested':False,'ordinary_stable_flow_or_Mamba_backbone_is_innovation':False}
