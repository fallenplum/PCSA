"""Pure group-risk gates: no predictor, optimizer, data cache or test labels."""
import copy
import json
import math
import pytest
from scripts.mamba_query_observability import gates as g

SPLITS=('G1','G2')
SEEDS=(42,3407)


def rows_for(values,*,groups=('a','b'),full_override=None,near_override=None):
    rows=[]
    for split in SPLITS:
        for model,default in values.items():
            for seed in (None,) if model.startswith('Ridge') else SEEDS:
                for group in groups:
                    n=100 if group=='b' else 1
                    for window in ('full','near'):
                        value=default if window=='full' else .01
                        override=full_override if window=='full' else near_override
                        if override is not None:value=override(split,model,seed,group,value)
                        rows.append(dict(split=split,model=model,seed=seed,source_dataset='synthetic_source',
                            split_group_id=group,window=window,population='all',mae=value,batteries=n,
                            points=n*(100 if window=='full' else 10),role='val',status='COMPLETE'))
    return rows


def A_values(full=.01,reference=.02):
    return {'QSR_FULL_A':full,**{m:reference for m in g.A_REFERENCES}}


def B_values(full=.009,reference=.02):
    return {'QSR_FULL_B':full,**{m:reference for m in g.B_REFERENCES}}


def test_group_macro_hierarchy_and_deterministic_Ridge_are_not_cell_or_seed_replicates():
    def varied(split,model,seed,group,default):
        if model=='Ridge_RAW_A':return .05
        return (.01 if group=='a' else .03)+(.01 if split=='G2' else 0)
    rows=rows_for({'QSR_FULL_A':.0,'Ridge_RAW_A':.05},full_override=varied)
    value=g.compare(rows,'QSR_FULL_A','Ridge_RAW_A')
    full=value['full']
    assert value['status']=='COMPLETE' and full['candidate_mae']==pytest.approx(.025)
    assert full['by_split']['G1']['candidate_mae']==pytest.approx(.02)
    assert full['by_split']['G2']['candidate_mae']==pytest.approx(.03)
    assert set(full['by_split_seed'])=={'G1/42','G1/3407','G2/42','G2/3407'}
    assert full['tested_groups']==4 and len(full['group_seed_pairs'])==8
    assert full['baseline_model_seed_count']==1 and full['paired_training_seed_count']==2
    assert full['deterministic_baseline_reused_across_paired_seeds']
    assert full['batteries']==202 and full['points']==20200
    assert full['battery_level_improvement_not_estimated_from_group_means']
    assert 'improved_batteries' not in full


@pytest.mark.parametrize('change',['missing_seed','point_mismatch','failed_residual','duplicate','nonfinite','test_role'])
def test_invalid_or_missing_support_fails_closed_despite_positive_stale_values(change):
    rows=rows_for({'QSR_FULL_A':.01,'QSR_PROJECTED_A':.02})
    if change=='missing_seed':
        rows=[r for r in rows if not(r['model']=='QSR_FULL_A' and r['split']=='G2' and r['seed']==3407)]
    elif change=='point_mismatch':rows[0]['points']+=1
    elif change=='failed_residual':rows[0]['status']='FAILED'
    elif change=='duplicate':rows.append(copy.deepcopy(rows[0]))
    elif change=='nonfinite':rows[0]['mae']=float('nan')
    else:rows[0]['role']='test'
    value=g.compare(rows,'QSR_FULL_A','QSR_PROJECTED_A')
    assert value['status']=='EXECUTION_LIMITED' and value['issues']
    assert not g._checks(value,SPLITS,magnitude=True,groups=True)['complete_matched_support']
    json.dumps(value,allow_nan=False)


def test_three_of_four_and_G_directions_exact_without_extra_seed_overall_gate():
    values={'QSR_FULL_A':.01,'QSR_PROJECTED_A':.02,'QSR_BYPASS_A':.021}
    pattern={('G1',42):.039,('G1',3407):0.,('G2',42):.019,('G2',3407):.019}
    rows=rows_for(values,full_override=lambda s,m,k,grp,d:pattern[(s,k)] if m=='QSR_FULL_A' else d)
    gate=g.budget_B_gate(rows)
    assert gate['status']=='APPROVED' and gate['budget']=='B'
    full=gate['comparisons']['QSR_PROJECTED_A']['full']
    assert full['positive_split_seed_count']==3 and full['by_seed']['42']['gain_abs']<0
    # Two positive split-seed units can still make both G means positive.
    pattern.update({('G2',42):.03,('G2',3407):.005})
    rows=rows_for(values,full_override=lambda s,m,k,grp,d:pattern[(s,k)] if m=='QSR_FULL_A' else d)
    gate=g.budget_B_gate(rows)
    assert gate['status']=='NOT_APPROVED'
    assert gate['gates']['QSR_PROJECTED_A']['full_positive_each_G']
    assert not gate['gates']['QSR_PROJECTED_A']['full_positive_at_least_3_of_4_split_seed']


def test_budget_B_entry_does_not_add_60_percent_group_or_CI_gate():
    values={'QSR_FULL_A':.01,'QSR_PROJECTED_A':.02,'QSR_BYPASS_A':.025}
    rows=rows_for(values,groups=('0','1','2','3','4'),
        full_override=lambda s,m,k,grp,d:(.005 if grp=='0' else .021) if m=='QSR_FULL_A' else d)
    gate=g.budget_B_gate(rows)
    assert gate['status']=='APPROVED'
    assert gate['comparisons']['QSR_PROJECTED_A']['full']['improved_group_fraction']==.2
    assert not gate['protocol_group_fraction_is_P2_gate'] and not gate['CI_is_gate']


def test_near_limit_is_checked_per_G_even_when_global_mean_is_unchanged():
    values={'QSR_FULL_A':.01,'QSR_PROJECTED_A':.02,'QSR_BYPASS_A':.021}
    rows=rows_for(values,near_override=lambda s,m,k,grp,d:(.0106 if s=='G1' else .0094) if m=='QSR_FULL_A' else d)
    gate=g.budget_B_gate(rows)
    assert gate['status']=='NOT_APPROVED'
    assert gate['comparisons']['QSR_PROJECTED_A']['near']['gain_abs']==pytest.approx(0)
    assert not gate['gates']['QSR_PROJECTED_A']['near_worsening_at_most_5_percent_each_G']


def test_magnitude_thresholds_apply_only_to_projected_for_B_entry():
    # Bypass has a positive but <.0005 improvement; it is still a valid control.
    rows=rows_for({'QSR_FULL_A':.01,'QSR_PROJECTED_A':.02,'QSR_BYPASS_A':.010001})
    value=g.budget_B_gate(rows)
    assert value['status']=='APPROVED'
    assert 'full_absolute_gain_at_least_0_0005' not in value['gates']['QSR_BYPASS_A']


def test_MATR_requires_every_strong_reference_and_A_has_priority():
    a=rows_for(A_values());b=rows_for(B_values())
    value=g.matr_gate({'A':a,'B':b})
    assert value['status']=='APPROVED' and value['budget']=='A'
    assert set(value['comparisons']['A'])==set(g.A_REFERENCES)
    assert 'Mamba_SSMCarry_A' in value['comparisons']['A']
    # A weak RAW baseline cannot conceal the stronger S model.
    for row in a:
        if row['model']=='Ridge_S_A' and row['window']=='full':row['mae']=.008
    value=g.matr_gate({'A':a,'B':b})
    assert value['status']=='APPROVED' and value['budget']=='B'
    assert not value['budget_decisions']['A']['pass']
    for row in b:
        if row['model']=='HierGRU_Flow_B' and row['window']=='full':row['mae']=.007
    assert g.matr_gate({'A':a,'B':b})['status']=='NOT_APPROVED'


def test_MATR_group_threshold_and_missing_reference_fail_closed():
    values=A_values(full=.0178)
    override=lambda s,m,k,grp,d:(.005 if grp=='0' else .021) if m=='QSR_FULL_A' else d
    rows=rows_for(values,groups=('0','1','2','3','4'),full_override=override)
    value=g.matr_gate({'A':rows})
    assert value['status']=='NOT_APPROVED'
    assert not value['gates']['A']['QSR_PROJECTED_A']['protocol_group_improvement_at_least_0_60']
    rows=rows_for(A_values())
    rows=[r for r in rows if r['model']!='Mamba_SSMCarry_A']
    assert g.matr_gate({'A':rows})['status']=='NOT_APPROVED'


def test_budget_separation_and_unsupported_population_cannot_rescue_A():
    a=rows_for({'QSR_FULL_A':.03,'QSR_PROJECTED_A':.02,'QSR_BYPASS_A':.02})
    b=rows_for(B_values(full=.001))
    assert g.budget_B_gate(a+b)['status']=='NOT_APPROVED'
    for row in a:row['population']='B_joint'
    assert g.budget_B_gate(a+b)['status']=='NOT_APPROVED'


def test_near_both_zero_has_no_degradation_and_has_no_divide_by_zero():
    rows=rows_for({'QSR_FULL_A':.01,'QSR_PROJECTED_A':.02,'QSR_BYPASS_A':.021},
        near_override=lambda s,m,k,grp,d:0.)
    gate=g.budget_B_gate(rows)
    assert gate['status']=='APPROVED'
    json.dumps(gate,allow_nan=False)


def test_explicit_development_test_scope_only_describes_and_never_authorizes_stage():
    rows=rows_for(A_values())
    for row in rows:row['role']='test'
    default=g.compare(rows,'QSR_FULL_A','QSR_PROJECTED_A')
    assert default['status']=='EXECUTION_LIMITED' and default['source_validation_only']
    benchmark=g.compare(rows,'QSR_FULL_A','QSR_PROJECTED_A',scope='development_test_benchmark')
    assert benchmark['status']=='COMPLETE' and benchmark['full']['gain_abs']>0
    assert benchmark['test_results_used'] and benchmark['no_stage_route']
    assert not benchmark['source_validation_only'] and 'budget' not in benchmark
    assert g.budget_B_gate(rows)['status']=='NOT_APPROVED'
    assert g.matr_gate({'A':rows})['status']=='NOT_APPROVED'
    with pytest.raises(TypeError):g.budget_B_gate(rows,scope='development_test_benchmark')
    with pytest.raises(TypeError):g.matr_gate({'A':rows},scope='development_test_benchmark')


def test_unknown_scope_is_rejected_instead_of_silently_relabeling_data():
    with pytest.raises(ValueError,match='SCOPE_REQUIRED'):
        g.compare(rows_for(A_values()),'QSR_FULL_A','QSR_PROJECTED_A',scope='test')

