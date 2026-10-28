"""Scientific hierarchy, mixed-seed pairing, fixed-G decomposition and seal tests."""
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.raw_signal_strong_baseline import readout as r
from scripts.raw_signal_strong_baseline.decision import contrast_decision
from scripts.raw_signal_strong_baseline.error_decomposition import one_archive


def risks(model,seed,a,b,*,omit=None):
    rows=[]
    for split in r.SPLITS:
        for i,g in enumerate(('p1','p1','p1','p2')):
            if omit==(split,i):continue
            rows.append(dict(split=split,model=model,seed=seed,source_dataset='ISU_ILCC',
                split_group_id=g,battery_id=split+'_cell'+str(i),population='all',window='full',
                points=10,in_population=True,mae=a if g=='p1' else b))
    return rows


def test_same_fixed_ridge_not_independent_twice_and_group_not_cell_macro():
    rows=risks('Ridge-A+M',None,.02,.04)
    rows+=risks('Summary-MLP-AM',42,.01,.03)+risks('Summary-MLP-AM',3407,.02,.02)
    summary,pairs=r.one_contrast(rows,*r.PRIMARY,population='all',window='full')
    assert summary['status']=='COMPLETE'
    assert summary['baseline_mae']==pytest.approx(.03)
    assert summary['candidate_mae']==pytest.approx(.02)
    assert summary['gain_abs']==pytest.approx(.01)
    assert summary['paired_batteries']==8 and summary['tested_groups']==4 and summary['points']==80
    assert all(p['baseline_mae']==pytest.approx(.02 if p['split_group_id']=='p1' else .04) for p in pairs)
    assert len(pairs)==4


def test_missing_seed_or_cell_does_not_shrink_population_to_pass():
    rows=risks('Ridge-A+M',None,.02,.04)+risks('Summary-MLP-AM',42,.01,.03)
    rows+=risks('Summary-MLP-AM',3407,.02,.02,omit=('G2',0))
    summary,pairs=r.one_contrast(rows,*r.PRIMARY,population='all',window='full')
    assert summary['status']=='EXECUTION_LIMITED' and not pairs


def primary_rows():
    base=dict(candidate=r.PRIMARY[0],baseline=r.PRIMARY[1],population='all',status='COMPLETE',
        by_split={g:dict(gain_abs=.001) for g in r.SPLITS},
        by_seed={str(s):dict(gain_abs=.001) for s in r.SEEDS},improved_group_fraction=.1)
    full=dict(base,window='full',baseline_mae=.02,candidate_mae=.019,gain_abs=.001,gain_rel=.05)
    near=dict(base,window='near',baseline_mae=.01,candidate_mae=.0104,gain_abs=-.0004,gain_rel=-.04)
    return [full,near]


def test_primary_rule_does_not_add_ci_or_group_majority_gate():
    rows=primary_rows()
    ci=[dict(candidate=r.PRIMARY[0],baseline=r.PRIMARY[1],population='all',window='full',gain_abs_ci95=[-.005,.008])]
    out=contrast_decision(*r.PRIMARY,rows,ci,resource_rule=True)
    assert out['resource_pass'] and out['status']=='PASS'
    assert len(out['gates'])==5 and not out['confidence_interval_is_gate'] and not out['group_majority_is_gate']


def test_direction_and_near_gates_use_prespecified_ridge_baseline():
    rows=primary_rows();rows[0]['by_split']['G2']['gain_abs']=-.0001
    rows[1]['candidate_mae']=.0106
    out=contrast_decision(*r.PRIMARY,rows,[],resource_rule=True)
    assert not out['resource_pass']
    assert set(out['reasons'])=={'both_G_directions_positive','near_overall_degradation_at_most_5_percent'}


def archive_for_decomposition():
    target=np.zeros((3,5000),np.float32);mask=np.zeros_like(target,dtype=bool);mask[:,100:102]=True
    pred=np.zeros_like(target,dtype=np.float64);pred[:,100:102]=np.asarray([[1.,2.],[3.,4.],[5.,6.]])/.2
    return dict(prediction=pred,target_encoded=target,target_mask=mask,ids=np.asarray(['a','b','c']),
        sources=np.asarray(['ISU_ILCC']*3),split_groups=np.asarray(['same_pair']*3),target_support=np.asarray('V1.1'))


def test_original_G_variance_identity_and_coverage_not_pair_or_physical_claim():
    archive=archive_for_decomposition()
    rows,detail=one_archive(dict(split='G1',model='A',seed=42),archive,{'a':'G1','b':'G1','c':'G2'})
    row=next(v for v in rows if v['window']=='full')
    assert row['total_mse']==pytest.approx(7.5)
    assert row['common_signed_error_squared']==pytest.approx(6.5)
    assert row['centered_error_component']==pytest.approx(1.)
    assert row['cellpoint_coverage_all']==pytest.approx(4/6)
    assert row['participating_cells']==2 and row['participating_original_groups']==1
    assert not row['truth_based_prediction_correction'] and not row['second_component_is_identified_individual_aging']
    assert next(v for v in rows if v['window']=='far')['status']=='NOT_ESTIMABLE'


def test_original_G_uses_all_member_intersection_with_fixed_members():
    archive=archive_for_decomposition();archive['target_mask'][1,101]=False
    rows,_=one_archive(dict(split='G1',model='A',seed=42),archive,{'a':'G1','b':'G1','c':'G2'})
    row=next(v for v in rows if v['window']=='full')
    assert row['common_group_positions']==1 and row['used_cell_points']==2
    assert row['total_mse']==pytest.approx(5.) and row['centered_error_component']==pytest.approx(1.)
    assert row['cellpoint_coverage_all']==pytest.approx(2/5)


def synthetic_suite(tmp_path):
    new,reused=r.registered_units();selected=dict(status='COMPLETE',units=[dict(split=g,model=m,seed=s,status='COMPLETE') for g,m,s in sorted(new,key=str)],
        reused_units=[dict(split=g,model=m,seed=s,status='COMPLETE') for g,m,s in sorted(reused,key=str)])
    path=tmp_path/'selection.json';r.write(path,selected)
    specs=[];mapping={}
    for i,(split,model,seed) in enumerate(sorted(new|reused,key=str)):
        # Only artificial constant errors; no model or real data is touched.
        native=.021 if model=='Ridge-A+M' else .02 if model=='Summary-MLP-AM' else .035
        q=np.full((3,128),native/.2,dtype=np.float64);mask=np.zeros((3,5000),bool);mask[:,[100,200,500]]=True
        ids=np.asarray([split+'_a',split+'_b',split+'_c']);mapping.update({str(v):'authorG1' if j<2 else 'authorG2' for j,v in enumerate(ids)})
        item=dict(queries=q,prediction=r.m.dense_from_queries(q),target_encoded=np.zeros((3,5000),np.float32),
            target_mask=mask,ids=ids,sources=np.asarray(['ISU_ILCC']*3),split_groups=np.asarray(['p1','p1','p2']),target_support=np.asarray('V1.1'))
        p=tmp_path/(str(i)+'.npz');np.savez_compressed(p,**item)
        specs.append(dict(split=split,model=model,seed=seed,path=str(p),sha256=r.sha(p),target_support='V1.1'))
    return path,specs,mapping


def test_exact_roster_and_selection_before_any_archive_access(tmp_path):
    path,specs,mapping=synthetic_suite(tmp_path)
    for spec in specs:spec['path']=str(tmp_path/'DOES_NOT_EXIST.npz')
    with pytest.raises(RuntimeError,match='SELECTION_BYTES_CHANGED'):
        r.run_readout(specs,selection_path=path,selection_sha256='wrong',output_dir=tmp_path/'out',private_dir=tmp_path/'private',original_groups=mapping)
    assert tuple(map(len,r.registered_units()))==(24,26)
    with pytest.raises(RuntimeError,match='ARCHIVES_MUST_MATCH_ALL'):
        r.validate_selection(path,r.sha(path),specs[:-1])


def test_full_50_archive_readout_report_and_idempotent_replay(tmp_path):
    path,specs,mapping=synthetic_suite(tmp_path)
    done=r.run_readout(specs,selection_path=path,selection_sha256=r.sha(path),output_dir=tmp_path/'out',private_dir=tmp_path/'private',original_groups=mapping)
    assert done['readout_status']=='COMPLETE' and done['scored_readout_units']==50
    decision=r.read(tmp_path/'out/RESEARCH_DECISION.json')
    assert decision['primary_resource_pass']
    assert len(r.read(tmp_path/'out/BOOTSTRAP.json')['intervals'])==152
    for name in ('TEST_BY_GROUP.csv','PAIRED_PROTOCOL_GROUPS.csv','ORIGINAL_G_ERROR_DECOMPOSITION.csv','ORIGINAL_G_ERROR_BY_GROUP.csv'):
        text=(tmp_path/'out'/name).read_text(encoding='utf-8')
        assert 'G1_a' not in text and 'G2_a' not in text and 'battery_id' not in text
    from scripts.raw_signal_strong_baseline.report import generate
    neural=[dict(split=g,arm=m,seed=s,status='COMPLETE',effective_successful_updates=200,physical_successful_updates=200,
        physical_step_attempts=200,physical_amp_skips=0,physical_charged_updates=200,physical_uncertain_or_abandoned_updates=0,
        best_step=25,completed_epochs=50,stop_reason='EARLY_STOPPING') for g,m,s in r.registered_units()[0] if m in r.MLPS]
    ridges=[dict(split=g,model=m,variant=m.replace('Ridge-',''),status='COMPLETE',selected_alpha=1.,alpha_grid=[{}]*9) for g,m,s in r.registered_units()[0] if m.startswith('Ridge-')]
    receipt=generate({},done,decision,neural,ridges,public_dir=tmp_path/'out',report_dir=tmp_path/'report')
    assert receipt['new_ridge_grids']==16 and receipt['training_cost_totals']['physical_charged_updates']==1600
    assert '普通强基线' in (tmp_path/'report/MAIN_REPORT.md').read_text(encoding='utf-8')
    again=r.run_readout(specs,selection_path=path,selection_sha256=r.sha(path),output_dir=tmp_path/'out',private_dir=tmp_path/'private',original_groups=mapping)
    assert again==done


def test_inference_failure_preserves_unit_and_independent_signal_comparisons(tmp_path):
    path,specs,mapping=synthetic_suite(tmp_path)
    failed=next(s for s in specs if s['split']=='G2' and s['model']=='Summary-MLP-AM' and s['seed']==42)
    failed.update(status='READOUT_FAILED',failure_reason='synthetic_readout_error');failed.pop('path');failed.pop('sha256')
    done=r.run_readout(specs,selection_path=path,selection_sha256=r.sha(path),output_dir=tmp_path/'out',private_dir=tmp_path/'private',original_groups=mapping)
    decision=r.read(tmp_path/'out/RESEARCH_DECISION.json')
    assert done['readout_status']=='PARTIAL' and decision['primary_contrast_status']=='EXECUTION_LIMITED'
    with (tmp_path/'out/PAIRED_CONTRASTS.csv').open(encoding='utf-8') as f:
        import csv
        rows=list(csv.DictReader(f))
    assert any(v['candidate']=='Ridge-I' and v['status']=='COMPLETE' for v in rows)
