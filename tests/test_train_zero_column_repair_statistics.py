"""Synthetic tests only: no historical test packs or selected weights are read."""
from pathlib import Path
import json
import numpy as np
import pytest
from scripts.train_zero_column_repair import readout as r,decision,report


def archive(queries,ids=None):
    queries=np.asarray(queries,np.float64)
    if queries.ndim==1:queries=np.repeat(queries[:,None],128,axis=1)
    n=len(queries);mask=np.zeros((n,5000),bool);mask[:,100:]=True
    if n>3:mask[-1,500:]=False
    return dict(queries=queries,prediction=r.m.dense_from_queries(queries),
        target_encoded=np.zeros((n,5000)),target_mask=mask,
        ids=np.asarray(ids or ['synthetic_'+str(i) for i in range(n)]),
        sources=np.full(n,'ISU_ILCC'),split_groups=np.asarray(['group_a' if i<2 else 'group_'+str(i) for i in range(n)]))


def synthetic_run(tmp_path):
    specs=[];sealunits=[];affected={}
    for split in r.SPLITS:
        ids=[split+'_private_synthetic_'+str(i) for i in range(4)]
        affected[split]=dict(ids=ids,affected=[split=='G1',False,False,False])
    for split,model,seed in sorted(r.registered_units(),key=str):
        value=.01 if model.startswith('Guard-Summary') else .02
        if model.endswith('-NM'):value+=.005
        queries=np.full((4,128),value)
        if model=='Old-Summary-MLP-AM' and split=='G1':queries[0]=100.
        if seed==3407:queries+=.001
        a=archive(queries,affected[split]['ids'])
        path=tmp_path/(split+'__'+model+'__'+str(seed)+'.npz');np.savez_compressed(path,**a)
        unit=dict(split=split,model=model,seed=seed,status='REUSED')
        sealunits.append(unit);specs.append(dict(unit,path=str(path),sha256=r.sha(path),target_support='V1.1'))
    seal=tmp_path/'SELECTION_COMPLETE.json';r.write(seal,dict(status='COMPLETE',units=sealunits))
    done=r.run_readout(specs,selection_path=seal,selection_sha256=r.sha(seal),
        output_dir=tmp_path/'public',private_dir=tmp_path/'private',affected=affected)
    return done,affected,specs


def test_fixed_roster_and_seal_before_archive_reads(tmp_path,monkeypatch):
    assert len(r.registered_units())==32
    seal=tmp_path/'seal.json';r.write(seal,dict(status='COMPLETE',units=[]))
    def forbidden(*args,**kwargs):raise AssertionError('Archive must not open before selection seal is valid')
    monkeypatch.setattr(np,'load',forbidden)
    with pytest.raises(RuntimeError,match='EXACT_32'):
        r.run_readout([],selection_path=seal,selection_sha256=r.sha(seal),output_dir=tmp_path/'o',private_dir=tmp_path/'p',affected={})


def test_original_scorer_and_fixed_population_ranges():
    a=archive([1.,3.,5.,7.]);entry=dict(ids=a['ids'],affected=np.array([True,False,False,False]))
    cells=r.score_archive(a,split='G1',model=r.PRIMARY[0],seed=42,affected=entry)
    sources,groups,units=r.aggregate_rows(cells)
    full=next(x for x in units if x['subset']=='all' and x['population']=='all' and x['window']=='full')
    # First pair has two cells; its .4 risk has the same group weight as 1 and 1.4.
    assert full['mae']==pytest.approx((.4+1.+1.4)/3.)
    assert full['cell_macro_mae']==pytest.approx(.8)
    assert full['prediction_min_scored']==pytest.approx(1.)
    assert full['prediction_max_scored']==pytest.approx(2.2)
    near=next(x for x in units if x['subset']=='all' and x['population']=='B_joint' and x['window']=='near')
    assert near['batteries']==3 and near['groups']==2
    assert len(cells)==4*4*3*2
    affected=next(x for x in units if x['subset']=='affected' and x['population']=='all' and x['window']=='full')
    assert affected['batteries']==1 and affected['mae']==pytest.approx(.2)


def test_unaffected_absolute_bound_is_not_hidden_by_relative_tolerance():
    data={};maps={}
    for split in r.SPLITS:
        maps[split]=dict(ids=['synthetic'],affected=[False])
        for arm in ('NM','AM'):
            for seed in r.SEEDS:
                data[(split,'Old-Summary-MLP-'+arm,seed)]=archive([1e10],['synthetic'])
                data[(split,'Intervention-Summary-MLP-'+arm,seed)]=archive([1e10+.1],['synthetic'])
    checks=r.unaffected_invariance(data,maps,atol=1e-6,rtol=1e-6)
    assert all(x['queries_allclose'] for x in checks)
    assert all(x['status']=='FAIL' and not x['queries_absolute_bound_pass'] for x in checks)


def test_all_layers_subsets_support_seal_anonymity_and_report(tmp_path):
    done,affected,specs=synthetic_run(tmp_path)
    assert done['scored_archives']==32 and done['readout_status']=='COMPLETE'
    public=tmp_path/'public';dec=r.read(public/'RESEARCH_DECISION.json')
    assert dec['primary_resource_pass'] is True
    assert dec['three_layers']['fixed_weights']['unaffected_output_invariance']=='PASS'
    risks=report.csv_read(public/'PAIRED_CONTRASTS.csv')
    assert len(risks)==10*3*2*4
    both=next(x for x in risks if x['candidate']==r.PRIMARY[0] and x['baseline']==r.PRIMARY[1] and
        x['subset']=='all' and x['population']=='all' and x['window']=='full')
    assert both['paired_batteries']==8 and both['tested_groups']==6
    assert set(both['by_seed'])=={'42','3407'} and both['deterministic_baseline_reused_across_seeds'] is True
    boot=r.read(public/'BOOTSTRAP.json')['intervals']
    assert all(x['resamples']==2000 and x['seed_risks_averaged_before_resampling'] for x in boot)
    for path in public.iterdir():
        text=path.read_text(encoding='utf-8')
        assert 'private_synthetic' not in text and 'group_a' not in text
    # Empty G2 affected remains visible as None; main cohort is unchanged.
    subset=next(x for x in risks if x['candidate']==r.PRIMARY[0] and x['baseline']==r.PRIMARY[1] and
        x['subset']=='affected' and x['population']=='all' and x['window']=='full')
    assert subset['by_split']['G2'] is None and subset['paired_batteries']==1
    training=[dict(status='COMPLETE',split='G1',arm='Summary-MLP-AM',seed=42,action='REBUILD',
        effective_successful_updates=200,physical_charged_updates=200,debug_optimizer_updates=0),
        dict(status='COMPLETE',split='G2',arm='Summary-MLP-AM',seed=42,action='REUSE',effective_successful_updates=0)]
    equivalence=[dict(split=s,arm=a,seed=k,train_fp32_equal=True,val_fp32_equal=s=='G2',
        action='REUSE' if s=='G2' else 'REBUILD') for s in r.SPLITS for a in ('Summary-MLP-NM','Summary-MLP-AM') for k in r.SEEDS]
    receipt=report.generate({'training':{'effective_total':3200,'physical_total_including_recovery':3400}},
        done,dec,training,[],public_dir=public,report_dir=tmp_path/'reports',
        equivalence={'status':'FROZEN','units':equivalence})
    assert receipt['execution_counts']['actual_new_training_units']==1
    assert receipt['execution_counts']['planned_reused_neural_units']==4
    assert receipt['execution_counts']['actual_reused_neural_units']==1
    assert receipt['report_generation_opened_private_targets_predictions_or_weights'] is False
    text=(tmp_path/'reports'/'FINAL_RESEARCH_DECISION.md').read_text(encoding='utf-8')
    assert '固定权重干预' in text and '同信息' in text


def test_five_resource_gates_only_full_main_no_CI_or_group_majority():
    def contrast(window,subset='all'):
        return dict(candidate=r.PRIMARY[0],baseline=r.PRIMARY[1],subset=subset,population='all',window=window,
            status='COMPLETE',baseline_mae=.1,candidate_mae=.099 if window=='near' else .097,
            gain_abs=.003,gain_rel=.03,improved_group_fraction=.1,
            by_split={s:dict(gain_abs=.003) for s in r.SPLITS},by_seed={str(k):dict(gain_abs=.003) for k in r.SEEDS})
    rows=[contrast('full'),contrast('near'),dict(contrast('full','affected'),gain_abs=-100)]
    ci=[dict(candidate=r.PRIMARY[0],baseline=r.PRIMARY[1],subset='all',population='all',window='full',gain_abs_ci95=[-.1,.1])]
    result=decision.contrast_decision(*r.PRIMARY,rows,ci,resource_rule=True)
    assert result['resource_pass'] is True and len(result['gates'])==5
    assert result['confidence_interval_is_gate'] is False and result['group_majority_is_gate'] is False
    rows[0]['by_split']['G2']['gain_abs']=-.001
    assert decision.contrast_decision(*r.PRIMARY,rows,ci,resource_rule=True)['resource_pass'] is False


def test_bootstrap_seed_average_before_group_resampling():
    rows=[dict(candidate=r.PRIMARY[0],baseline=r.PRIMARY[1],subset='all',population='all',window='full',
        split=s,source_dataset='ISU_ILCC',split_group_id='one',candidate_mae=.1,baseline_mae=.12)
        for s in r.SPLITS]
    result=r.bootstrap_pairs(rows)[0]
    assert result['gain_abs_ci95']==pytest.approx([.02,.02])
    assert all(s['groups']==1 for s in result['support']) and result['interval_unstable'] is True


def test_failed_guard_identity_remains_explicit_partial_readout(tmp_path):
    done,affected,specs=synthetic_run(tmp_path)
    sealpath=tmp_path/'SELECTION_COMPLETE.json';seal=r.read(sealpath)
    failed=('G1',r.PRIMARY[0],42)
    for unit in seal['units']:
        if r.identity(unit)==failed:unit['status']='FAILED'
    r.write(sealpath,seal)
    specs=[dict(split=s['split'],model=s['model'],seed=s['seed'],status='READOUT_FAILED',
        failure_reason='SYNTHETIC_TRAIN_FAILURE') if r.identity(s)==failed else s for s in specs]
    result=r.run_readout(specs,selection_path=sealpath,selection_sha256=r.sha(sealpath),
        output_dir=tmp_path/'partial_public',private_dir=tmp_path/'partial_private',affected=affected)
    assert result['readout_status']=='PARTIAL' and result['prediction_archives']==32 and result['scored_archives']==31
    decision=r.read(tmp_path/'partial_public'/'RESEARCH_DECISION.json')
    assert decision['primary_contrast_status']=='EXECUTION_LIMITED' and decision['primary_resource_pass'] is False
    assert decision['execution_flags']['readout_failures'][0]['failure_reason']=='SYNTHETIC_TRAIN_FAILURE'
    with pytest.raises(RuntimeError,match='FAILED_SELECTION_CAN_ONLY'):
        r.validate_selection(sealpath,r.sha(sealpath),[dict(s,status='COMPLETE') if r.identity(s)==failed else s for s in specs])
