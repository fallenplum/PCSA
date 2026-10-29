import pytest
from scripts.mamba_flow_v2 import decision as d


def pair(candidate, baseline, *, gain=.001, risk=.02, window='full', groups=.7):
    return {'candidate': candidate, 'baseline': baseline, 'window': window, 'population': 'all', 'subset': 'all',
            'status': 'COMPLETE', 'baseline_mae': risk, 'candidate_mae': risk-gain,
            'gain_abs': gain, 'gain_rel': gain/risk, 'improved_group_fraction': groups,
            'by_split': {g: {'gain_abs': gain, 'gain_rel': gain/risk} for g in ('G1','G2')},
            'by_seed': {str(k): {'gain_abs': gain, 'gain_rel': gain/risk} for k in (42,3407)}}


def entry_pairs():
    return [pair('Mamba_SSMCarry_A', b, window=w) for b in ('Mamba_SSMBypass_A','HierMamba_Flow_A')
            for w in ('full','near')]


def test_source_validation_entry_requires_both_comparators_each_G():
    rows=entry_pairs()
    assert d.source_val_entry(rows,('G1','G2'))['status']=='APPROVED'
    rows[0]['by_split']['G2']['gain_abs']=-1e-8
    assert d.source_val_entry(rows,('G1','G2'))['status']=='NOT_APPROVED'


def test_entry_near_threshold_and_missing_comparator_fail_closed():
    rows=entry_pairs();rows[1]['by_split']['G1']['gain_rel']=-.05000001
    assert d.source_val_entry(rows,('G1','G2'))['status']=='NOT_APPROVED'
    assert d.source_val_entry(rows[:2],('G1','G2'))['status']=='NOT_APPROVED'
    rows=entry_pairs();rows[0]['status']='EXECUTION_LIMITED'
    assert d.source_val_entry(rows,('G1','G2'))['status']=='NOT_APPROVED'


def test_source_entry_does_not_add_test_or_CI_resource_routing():
    rows=entry_pairs()
    for r in rows:
        r['gain_abs']=1e-6;r['gain_rel']=1e-4
        for g in r['by_split'].values():g['gain_abs']=1e-6;g['gain_rel']=1e-4
    result=d.source_val_entry(rows,('G1','G2'))
    assert result['status']=='APPROVED' and result['test_results_used'] is False
    assert result['section6_development_resource_gate_reported_separately_not_test_routed']


def test_resource_keeps_group_threshold_but_not_CI_gate():
    p=[pair('x','y'),pair('x','y',window='near')]
    ci=pair('x','y');ci['gain_abs_ci95']=[-.2,.3]
    assert d.resource(p,[ci],'x','y',('G1','G2'))['pass']
    p[0]['improved_group_fraction']=.599
    assert not d.resource(p,[ci],'x','y',('G1','G2'))['pass']


def test_best_same_budget_comparator_cannot_be_hidden_by_weak_baseline():
    rows=[]
    baselines=('Mamba_SSMBypass_A','HierMamba_Flow_A','HierGRU_Flow_A','Ridge_RAW_A','Ridge_S_A')
    for baseline in baselines:
        risk=.009 if baseline=='Mamba_SSMBypass_A' else .02
        for window in ('full','near'):rows.append(pair('Mamba_SSMCarry_A',baseline,risk=risk,gain=risk-.0088,window=window))
    result=d.decide(rows,[],phase='P2',source='ISU_ILCC',splits=('G1','G2'),interaction=[])
    assert result['strongest_matching_reference']=='Mamba_SSMBypass_A'
    assert not result['development_resource_pass']  # absolute gain only .0002
    assert result['carry_finding']=='SSM_INTERNAL_CARRY_SUPPORTED'


def test_generic_GRU_B_gain_does_not_become_mamba_specificity():
    rows=[pair('HierMamba_Flow_B','HierMamba_Direct_B'),pair('HierGRU_Flow_B','HierGRU_Direct_B'),
          pair('HierMamba_Flow_B','HierGRU_Flow_B',gain=-.001)]
    result=d.decide(rows,[],phase='P1',source='ISU_ILCC',splits=('G1','G2'),interaction=[])
    assert result['finding']=='GENERIC_HEAD_GAIN'
    assert result['Mamba_B_predictive_advantage'] is False
    assert result['novelty']=='NOVELTY_NOT_YET_ESTABLISHED'
