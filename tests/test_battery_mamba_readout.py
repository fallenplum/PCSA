"""Sealed aggregate/research gates on synthetic archives; no real data access."""
from pathlib import Path
import numpy as np
import pytest
from scripts.battery_mamba_prefix_future import common as c,readout as r,decision as d,report
from scripts.condition_generalization import metrics as m


def fake_specs(root,*,source='ISU_ILCC',splits=('G1','G2'),arms=r.ARMS,baselines=r.BASELINES):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);specs=[]
    scale={'FlatMamba_Direct_A':1.1,'HierMamba_Direct_A':.8,'HierMamba_Flow_A':.5,
        'HierGRU_Direct_A':.9,'HierGRU_Flow_A':.7,'HierMamba_Direct_B':.7,'HierMamba_Flow_B':.4,
        'Ridge_RAW_A':1.,'Ridge_S_A':1.2,'Ridge_RAW_B':.9,'Ridge_S_B':1.1,'KRR_RAW_B':.85}
    for split in splits:
        for model in (*arms,*baselines):
            for seed in r.SEEDS if model in arms else (None,):
                queries=np.repeat((np.array([.1,.2,.4])*scale[model]*(1. if seed!=3407 else 1.02))[:,None],128,axis=1)
                target=np.zeros((3,5000),np.float32);mask=np.ones((3,5000),bool);mask[:,:100]=False
                path=root/(split+'_'+model+'_'+str(seed)+'.npz')
                c.save_npz(path,queries=queries,prediction=m.dense_from_queries(queries),target_encoded=target,target_mask=mask,
                    ids=np.array(['synthetic_cell_a','synthetic_cell_b','synthetic_cell_c']),sources=np.repeat(source,3),
                    split_groups=np.array(['synthetic_group_0','synthetic_group_0','synthetic_group_1']),
                    anchor=np.zeros(3),query_cycles=c.query_cycles())
                specs.append(dict(source=source,split=split,model=model,seed=seed,budget=model[-1],path=str(path),sha256=c.sha(path)))
    seal=root/'SELECTION_COMPLETE.json'
    c.write(seal,dict(status='COMPLETE',readout_units=[{**{k:s[k] for k in ('source','split','model','seed','budget')},
        'status':'SELECTED' if s['model'] in arms else 'REUSED'} for s in specs]))
    return specs,seal


@pytest.fixture
def main_readout(tmp_path):
    specs,seal=fake_specs(tmp_path/'archives');out=tmp_path/'public';private=tmp_path/'private'
    done=r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=out,private_dir=private)
    return specs,seal,out,private,done


def test_seal_exact_identity_is_checked_before_archive_open(tmp_path,monkeypatch):
    specs,seal=fake_specs(tmp_path/'archives');specs=specs[:-1]
    monkeypatch.setattr(r.np,'load',lambda *a,**k:(_ for _ in ()).throw(AssertionError('must_not_open')))
    with pytest.raises(RuntimeError,match='ALL_REGISTERED_IDENTITIES'):
        r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'pub',private_dir=tmp_path/'private')
    saved=c.read(seal);saved['status']='RUNNING';c.write(seal,saved)
    with pytest.raises(RuntimeError,match='SELECTIONS_MUST_BE_SEALED'):
        r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'pub',private_dir=tmp_path/'private')


def test_full_readout_hierarchy_seed_accounting_interaction_and_privacy(main_readout):
    specs,seal,out,private,done=main_readout
    assert done['registered_units']==done['scored_archives']==38
    assert done['readout_status']=='COMPLETE'
    overall=report.csv_read(out/'TEST_OVERALL.csv')
    row=next(x for x in overall if x['model']=='Ridge_RAW_A' and x['seed']=='mean' and x['population']=='all' and x['window']=='full')
    # Cell mean is .0466667; correct group mean=(.03+.08)/2=.055.
    assert row['mae']==pytest.approx(.055)
    assert row['cell_macro_mae']==pytest.approx(.2*(.1+.2+.4)/3)
    assert row['seed_count']==1 and row['batteries']==6
    paired=report.csv_read(out/'PAIRED_CONTRASTS.csv');assert len(paired)==13*2*4
    main=d.find(paired,'HierMamba_Flow_A','Ridge_RAW_A')
    assert main['paired_batteries']==6 and main['tested_groups']==4
    assert main['improved_battery_fraction']==1 and main['deterministic_baseline_reused_across_seeds']
    intervals=c.read(out/'BOOTSTRAP.json')['intervals'];assert len(intervals)==len(paired)
    assert all(x['resamples']==2000 and x['seed_risks_averaged_before_resampling'] for x in intervals)
    interaction=report.csv_read(out/'HEAD_GAIN_INTERACTION.csv')
    assert len(interaction)==8
    assert interaction[0]['interaction']==pytest.approx(.055*1.01*(.3-.2))
    assert c.read(out/'RESEARCH_DECISION.json')['p3_gate']==dict(status='APPROVED',budget='A',
        rule='A first, else B; resource strong-baseline and matched-direct consistency',data_feasible_but_not_sufficient=True,maximum_external_units=8)
    for path in out.iterdir():
        assert 'synthetic_cell_' not in path.read_text(encoding='utf8')
        assert 'synthetic_group_' not in path.read_text(encoding='utf8')
    assert 'synthetic_cell_' in (private/'TEST_CELL_RISKS.jsonl').read_text(encoding='utf8')
    replay=r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=out,private_dir=private)
    assert replay==done


def test_archive_replay_and_same_population_are_fail_closed(tmp_path):
    specs,seal=fake_specs(tmp_path/'archives');s=specs[-1]
    z=c.load_npz(s['path']);z['target_mask'][0,150]=False;c.save_npz(s['path'],**z);s['sha256']=c.sha(s['path'])
    with pytest.raises(RuntimeError,match='SAME_SPLIT_TARGET'):
        r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'pub',private_dir=tmp_path/'private')
    z['target_mask'][0,150]=True;z['prediction'][0,200]+=1;c.save_npz(s['path'],**z);s['sha256']=c.sha(s['path'])
    with pytest.raises(RuntimeError,match='FP64_QUERY_INTERPOLATION'):
        r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'pub',private_dir=tmp_path/'private')


def test_failed_unit_is_retained_and_blocks_affected_contrast_not_other_budget(tmp_path):
    specs,seal=fake_specs(tmp_path/'archives')
    lost=next(s for s in specs if s['model']=='HierMamba_Flow_A' and s['seed']==3407 and s['split']=='G2')
    lost.update(status='READOUT_FAILED',failure_reason='synthetic_interruption')
    done=r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'pub',private_dir=tmp_path/'private')
    assert done['registered_units']==38 and done['scored_archives']==37 and done['readout_status']=='PARTIAL'
    decision=c.read(tmp_path/'pub/RESEARCH_DECISION.json')
    assert not decision['budget_decisions']['A']['resource_pass']
    assert decision['p3_gate']['budget']=='B'
    affected=d.find(report.csv_read(tmp_path/'pub/PAIRED_CONTRASTS.csv'),'HierMamba_Flow_A','Ridge_RAW_A')
    assert affected['status']=='EXECUTION_LIMITED'


def test_missing_far_support_is_explicit_and_does_not_invent_bootstrap(tmp_path):
    specs,seal=fake_specs(tmp_path/'archives')
    for s in specs:
        if s['split']!='G2':continue
        z=c.load_npz(s['path']);z['target_mask'][:,500:]=False;c.save_npz(s['path'],**z);s['sha256']=c.sha(s['path'])
    r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'pub',private_dir=tmp_path/'private')
    rows=report.csv_read(tmp_path/'pub/PAIRED_CONTRASTS.csv')
    row=d.find(rows,'HierMamba_Flow_A','Ridge_RAW_A',window='far')
    assert row['status']=='INSUFFICIENT_WINDOW_SUPPORT' and row['unsupported_splits']==['G2']
    cis=c.read(tmp_path/'pub/BOOTSTRAP.json')['intervals']
    assert d.find(cis,'HierMamba_Flow_A','Ridge_RAW_A',window='far') is None


def paired_summary(candidate,baseline,gain=.005,*,splits=('G1','G2'),window='full'):
    return dict(candidate=candidate,baseline=baseline,window=window,population='all',status='COMPLETE',
        baseline_mae=.02,candidate_mae=.02-gain,gain_abs=gain,gain_rel=gain/.02,
        by_split={s:dict(gain_abs=gain) for s in splits},by_seed={str(s):dict(gain_abs=gain) for s in r.SEEDS})


def test_flow_gate_is_fixed_direct_positive_is_preserved_and_A_priority():
    rows=[]
    for b in ('A','B'):
        f='HierMamba_Flow_'+b;direct='HierMamba_Direct_'+b;raw='Ridge_RAW_'+b
        rows.extend([paired_summary(f,raw),paired_summary(f,raw,window='near'),paired_summary(f,direct),
            paired_summary(direct,raw),paired_summary(direct,raw,window='near')])
    out=d.decide(rows,[],source='ISU_ILCC',splits=('G1','G2'),arms=r.ARMS,baseline_models=r.BASELINES)
    assert out['p3_gate']['budget']=='A'
    d.find(rows,'HierMamba_Flow_A','HierMamba_Direct_A')['by_seed']['42']['gain_abs']=0
    out=d.decide(rows,[],source='ISU_ILCC',splits=('G1','G2'),arms=r.ARMS,baseline_models=r.BASELINES)
    assert out['p3_gate']['budget']=='B'
    d.find(rows,'HierMamba_Flow_B','HierMamba_Direct_B')['by_split']['G2']['gain_abs']=-.001
    out=d.decide(rows,[],source='ISU_ILCC',splits=('G1','G2'),arms=r.ARMS,baseline_models=r.BASELINES)
    assert out['p3_gate']['status']=='NOT_APPROVED' and out['research_exit']=='LATENT_FLOW_MECHANISM_RESOURCE_NO_GO'
    assert out['budget_decisions']['A']['direct_resource_description_not_P3_gate']['resource_pass']


def test_MATR_requires_RAW_and_S_full_five_gates_without_cross_source_average():
    arms=('HierMamba_Direct_B','HierMamba_Flow_B');baselines=('Ridge_RAW_B','Ridge_S_B')
    contract=r.contract_for('MATR',('MG1','MG2'),arms,baselines)
    assert ('HierMamba_Flow_B','Ridge_S_B') in contract['contrasts']
    rows=[paired_summary('HierMamba_Flow_B',base,splits=('MG1','MG2'),window=w)
        for base in baselines for w in ('full','near')]
    rows.append(paired_summary('HierMamba_Flow_B','HierMamba_Direct_B',splits=('MG1','MG2')))
    bad=d.find(rows,'HierMamba_Flow_B','Ridge_S_B',window='near');bad['candidate_mae']=.0211
    out=d.decide(rows,[],source='MATR',splits=('MG1','MG2'),arms=arms,baseline_models=baselines)
    assert out['budget_decisions']['B']['resource_pass']
    assert not out['budget_decisions']['B']['all_prespecified_strong_baselines_pass']
    assert out['research_exit']=='EXTERNAL_SUPPORT_NOT_ESTABLISHED'
    bad['candidate_mae']=.02
    assert d.decide(rows,[],source='MATR',splits=('MG1','MG2'),arms=arms,baseline_models=baselines)['research_exit']=='EXTERNAL_CONTROLLED_BASELINE_SUPPORTED'


def test_report_counts_only_actual_training_no_private_array_reads_or_paths(main_readout,tmp_path,monkeypatch):
    specs,seal,out,private,done=main_readout;decision=c.read(out/'RESEARCH_DECISION.json')
    private_marker=str(tmp_path/'NEVER_PUBLIC')
    receipts=[dict(unit_id='G1_HierMamba_Flow_A_seed42',source='ISU_ILCC',split='G1',arm='HierMamba_Flow_A',seed=42,
        status='COMPLETE',effective_successful_updates=225,physical_step_attempts=225,physical_successful_updates=225,
        physical_charged_updates=225,debug_optimizer_updates=0,registered_parameters=100,
        replay={'status':'PASS'},private_path=private_marker)]
    monkeypatch.setattr(np,'load',lambda *a,**k:(_ for _ in ()).throw(AssertionError('report_must_not_open_arrays')))
    result=report.generate({'units':[dict(unit_id=str(i)) for i in range(28)]},done,decision,receipts,[],
        public_dir=out,report_dir=tmp_path/'report',p3_status={'status':'APPROVED','budget':'A','selected_units':[{'path':private_marker}]})
    assert result['counts']['actual_started_neural_units']==1 and result['counts']['not_started_neural_units']==27
    assert result['costs']['physical_charged_updates']==225 and not result['private_arrays_read_by_report']
    text=(tmp_path/'report/MAIN_REPORT.md').read_text(encoding='utf8')
    assert 'NEVER_PUBLIC' not in text and 'latent-flow' in text and 'O(L²)' in text
    assert 'Direct 对同信息 Ridge 的正证据单独保留' in text

