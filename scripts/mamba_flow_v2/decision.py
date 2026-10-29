"""Preregistered resource/effect descriptions; P3 entry uses source validation."""
from . import common as c


def find(rows, candidate, baseline, window='full', population='all'):
    return next((r for r in rows if r['candidate'] == candidate and r['baseline'] == baseline
                 and r['window'] == window and r['population'] == population and r.get('subset', 'all') == 'all'), None)


def directions(value, splits):
    return bool(value and value.get('status') == 'COMPLETE'
                and all(value['by_split'].get(s) and value['by_split'][s]['gain_abs'] > 0 for s in splits)
                and all(value['by_seed'].get(str(k)) and value['by_seed'][str(k)]['gain_abs'] > 0 for k in c.SEEDS))


def resource(pairs, bootstraps, candidate, baseline, splits):
    full, near = find(pairs, candidate, baseline), find(pairs, candidate, baseline, 'near')
    ci = find(bootstraps, candidate, baseline)
    if not full or not near or full.get('status') != 'COMPLETE' or near.get('status') != 'COMPLETE':
        return {'status': 'EXECUTION_LIMITED', 'candidate': candidate, 'baseline': baseline,
                'pass': False, 'full': full, 'near': near, 'gates': {}, 'bootstrap': ci}
    degradation = -near['gain_rel'] if near['gain_rel'] is not None else None
    gates = {
        'full_relative_gain_at_least_2_percent': full['gain_rel'] is not None and full['gain_rel'] >= .02,
        'full_absolute_gain_at_least_0_0005': full['gain_abs'] >= .0005,
        'positive_each_split_and_seed_overall': directions(full, splits),
        'protocol_group_improvement_at_least_0_60': full['improved_group_fraction'] >= .60,
        'near_worsening_at_most_5_percent': degradation is not None and degradation <= .05}
    passed = all(gates.values())
    return {'status': 'PASS' if passed else 'NO_GO', 'candidate': candidate, 'baseline': baseline,
            'pass': passed, 'full': full, 'near': near, 'gates': gates,
            'bootstrap': ci, 'CI_is_gate': False, 'reference_family_registered_before_training': True}


def source_val_entry(pairs, splits):
    """Section5 entry only; no new test result can enter this function."""
    comparisons, gates = {}, {}
    for baseline in ('Mamba_SSMBypass_A', 'HierMamba_Flow_A'):
        full = find(pairs, 'Mamba_SSMCarry_A', baseline)
        near = find(pairs, 'Mamba_SSMCarry_A', baseline, 'near')
        comparisons[baseline] = {'full': full, 'near': near}
        for split in splits:
            f = full.get('by_split', {}).get(split) if full else None
            n = near.get('by_split', {}).get(split) if near else None
            gates[baseline + '/' + split + '/full_direction'] = bool(full and full.get('status') == 'COMPLETE' and f and f['gain_abs'] > 0)
            gates[baseline + '/' + split + '/near_at_most_5_percent'] = bool(near and near.get('status') == 'COMPLETE' and n and n['gain_rel'] is not None and -n['gain_rel'] <= .05)
    return {'status': 'APPROVED' if all(gates.values()) else 'NOT_APPROVED',
            'comparisons': comparisons, 'gates': gates,
            'population': 'source_validation_only', 'test_results_used': False,
            'seed_rule': 'paired seed risks averaged within each G; per-seed values reported',
            'entry_rule': 'Section5: full positive vs bypass AND old pooled Flow in both G; each near degradation <=5%',
            'section6_development_resource_gate_reported_separately_not_test_routed': True}


def decide(pairs, bootstrap, *, phase, source, splits, interaction, execution_flags=None, scope=None):
    result = {'status': 'COMPLETE', 'phase': phase, 'source': source, 'scope': scope or {},
              'execution_flags': execution_flags or {}, 'bootstrap_CI_is_gate': False,
              'historical_development_exposure': True, 'novelty': 'NOVELTY_NOT_YET_ESTABLISHED',
              'physical_state_identification': False, 'additional_training_authorized': False,
              'P3_entry_depends_on_new_test': False}
    if phase == 'P1':
        mf = find(pairs, 'HierMamba_Flow_B', 'HierMamba_Direct_B')
        gf = find(pairs, 'HierGRU_Flow_B', 'HierGRU_Direct_B')
        versus = find(pairs, 'HierMamba_Flow_B', 'HierGRU_Flow_B')
        result.update(mamba_head_gain=mf, gru_head_gain=gf, mamba_vs_gru_flow=versus, head_gain_interaction=interaction,
                      mamba_flow_direction=directions(mf, splits), gru_flow_direction=directions(gf, splits),
                      Mamba_B_predictive_advantage=directions(versus, splits),
                      resource={kind: resource(pairs, bootstrap, kind, 'Ridge_RAW_B', splits)
                                for kind in ('HierMamba_Flow_B', 'HierGRU_Flow_B')})
        result['finding'] = 'GENERIC_HEAD_GAIN' if directions(gf, splits) else ('VALID_ISU_HEAD_GAIN' if directions(mf, splits) else 'HEAD_GAIN_NOT_STABLE')
        result['main_followup_decision'] = '完成已冻结P2，不因P1正负结果改架构/预算；B不能弥补A的外部反例。'
        return result
    effect = find(pairs, 'Mamba_SSMCarry_A', 'Mamba_SSMBypass_A')
    pooled = find(pairs, 'Mamba_SSMCarry_A', 'HierMamba_Flow_A')
    family = (('Mamba_SSMBypass_A', 'HierMamba_Flow_A', 'HierGRU_Flow_A', 'Ridge_RAW_A', 'Ridge_S_A')
              if source == 'ISU_ILCC' else ('Mamba_SSMBypass_A', 'HierMamba_Flow_A', 'Ridge_RAW_A', 'Ridge_S_A'))
    resources = {name: resource(pairs, bootstrap, 'Mamba_SSMCarry_A', name, splits) for name in family}
    complete = {name: value for name, value in resources.items() if value['full'] and value['full'].get('status') == 'COMPLETE'}
    strong = min(complete, key=lambda name: (complete[name]['full']['baseline_mae'], name)) if complete else family[0]
    rr = resources[strong]
    raw = resource(pairs, bootstrap, 'Mamba_SSMCarry_A', 'Ridge_RAW_A', splits)
    result.update(internal_carry_effect=effect, old_pooled_flow_comparison=pooled,
                  internal_carry_direction_supported=directions(effect, splits),
                  internal_carry_effect_CI=find(bootstrap, 'Mamba_SSMCarry_A', 'Mamba_SSMBypass_A'),
                  strongest_matching_reference=strong, strongest_reference_resource=rr,
                  strongest_reference_rule='minimum full risk among preregistered matching comparator family; benchmark only, never model routing',
                  registered_reference_resources=resources,
                  Ridge_RAW_resource=raw,
                  carry_finding='SSM_INTERNAL_CARRY_SUPPORTED' if directions(effect, splits) else 'SSM_INTERNAL_CARRY_NOT_SUPPORTED')
    s_floor = resources.get('Ridge_S_A', {})
    result['development_resource_pass'] = bool(len(complete) == len(family) and rr['pass'] and directions(raw['full'], splits)
                                                and (source != 'MATR' or directions(s_floor.get('full'), splits)) and directions(effect, splits)
                                                and (source == 'MATR' or directions(pooled, splits)))
    result['finding'] = ('EXTERNAL_SUPPORTED' if result['development_resource_pass'] else 'EXTERNAL_NOT_SUPPORTED') if phase == 'P3' else result['carry_finding']
    result['main_followup_decision'] = '按源验证预登记门槛决定P3并完成全部报告；本轮不追加变体或种子。' if phase == 'P2' else '第二来源范围终止，保留全部负例，不追加救援训练。'
    return result
