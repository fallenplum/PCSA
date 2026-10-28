from __future__ import annotations
import json
import numpy as np
import pytest
from scripts.regularized_nonlinear_matr import common as c,readout as r
from scripts.regularized_nonlinear_matr.report import generate
from scripts.regularized_nonlinear_matr.decision import source_decision

def synthetic_matrix(tmp_path):
    source_splits={'ISU_ILCC':['G1','G2'],'MATR':['MG1']};specs=[];units=[]
    for source,splits in source_splits.items():
        for split in splits:
            for model in r.MODELS:
                q=np.full((6,128),{'L-SM':.2,'K-SM':.15,'L-FULL':.1,'K-FULL':.05}[model],np.float64)
                mask=np.zeros((6,5000),bool);mask[:,100:200]=True;mask[:,500:600]=True
                target=np.zeros((6,5000),np.float64)
                path=tmp_path/(source+'__'+split+'__'+model+'.npz')
                c.save_npz(path,queries=q,prediction=r.m.dense_from_queries(q),target_encoded=target,target_mask=mask,
                    ids=np.array([source+split+'-private-cell-'+str(i) for i in range(6)]),
                    sources=np.array([source]*6),split_groups=np.array([source+'__policy_'+str(i//2) for i in range(6)]),
                    anchor=np.zeros(6,np.float32),target_support=np.asarray('V1.1'))
                spec=dict(source=source,split=split,model=model,seed=None,path=str(path),sha256=c.sha(path),
                    selected_eta=0. if model.startswith('L-') else .1,selected_alpha=100.,status='COMPLETE')
                specs.append(spec);units.append({k:v for k,v in spec.items() if k not in ('path','sha256')})
    seal=tmp_path/'selection.json';c.write(seal,dict(status='COMPLETE',readout_units=units));return source_splits,specs,seal

def test_source_independent_group_scoring_and_report(tmp_path):
    source_splits,specs,seal=synthetic_matrix(tmp_path)
    out=tmp_path/'public';private=tmp_path/'private'
    done=r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=out,private_dir=private,source_splits=source_splits)
    d=c.read(out/'RESEARCH_DECISION.json')
    assert done['archive_count']==12 and done['metric_rows']==96
    for source in source_splits:
        x=d['sources'][source]
        assert x['full']['candidate_mae']==pytest.approx(.01)
        assert x['full']['baseline_mae']==pytest.approx(.02)
        assert x['resource_pass']
        assert len(x['gates'])==5
    assert d['sources']['MATR']['scope']=='SINGLE_SPLIT_EXTERNAL_SCOPE'
    assert done['scientific_sources_averaged_together'] is False
    for p in out.iterdir():
        text=p.read_text(encoding='utf8')
        assert 'private-cell-' not in text and '__policy_' not in text
    receipt=generate({'training':{}},done,d,[],public_dir=out,report_dir=tmp_path/'report')
    assert receipt['counts']['new_neural_training']==0
    text=(tmp_path/'report/FINAL_RESEARCH_DECISION.md').read_text(encoding='utf8')
    assert 'ISU_ILCC' in text and 'MATR' in text and 'SINGLE_SPLIT_EXTERNAL_SCOPE' in text

def test_seal_is_verified_before_opening_archives(tmp_path,monkeypatch):
    sources,specs,seal=synthetic_matrix(tmp_path)
    monkeypatch.setattr(c,'load_npz',lambda *args:pytest.fail('archive decoded before seal check'))
    with pytest.raises(RuntimeError,match='SELECTION_BYTES_CHANGED'):
        r.run_readout(specs,selection_path=seal,selection_sha256='0'*64,output_dir=tmp_path/'p',private_dir=tmp_path/'q',source_splits=sources)

def test_failed_unit_keeps_whole_comparison_execution_limited(tmp_path):
    sources,specs,seal=synthetic_matrix(tmp_path)
    s=next(x for x in specs if x['source']=='ISU_ILCC' and x['split']=='G2' and x['model']=='K-FULL')
    s.update(status='READOUT_FAILED',failure_reason='synthetic_failure');s.pop('path');s.pop('sha256')
    z=c.read(seal)
    next(x for x in z['readout_units'] if x['source']=='ISU_ILCC' and x['split']=='G2' and x['model']=='K-FULL')['status']='FAILED'
    c.write(seal,z)
    done=r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'p',private_dir=tmp_path/'q',source_splits=sources)
    assert done['readout_status']=='PARTIAL' and done['registered_archive_count']==12 and done['archive_count']==11
    d=c.read(tmp_path/'p/RESEARCH_DECISION.json')
    assert not d['sources']['ISU_ILCC']['resource_pass']
    assert d['sources']['ISU_ILCC']['status']=='EXECUTION_LIMITED'

def test_bootstrap_pair_stratification_and_linear_fallback_gate(tmp_path):
    sources,specs,seal=synthetic_matrix(tmp_path)
    done=r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'p',private_dir=tmp_path/'q',source_splits=sources)
    d=c.read(tmp_path/'p/RESEARCH_DECISION.json');p=d['sources']['ISU_ILCC']
    assert p['bootstrap']['resamples']==2000 and p['bootstrap']['seed']==20261029
    assert p['bootstrap']['gain_abs_ci95']==pytest.approx([.01,.01])
    paired=list(c.read(tmp_path/'p/RESEARCH_DECISION.json')['sources']['ISU_ILCC'].values())
    comparisons=[]
    for candidate,baseline in r.CONTRASTS:
        comparisons.extend([dict(p['full'],candidate=candidate,baseline=baseline),dict(p['near'],candidate=candidate,baseline=baseline)])
    changed=[dict(s,selected_eta=0.) if s['source']=='ISU_ILCC' and s['split']=='G2' and s['model']=='K-FULL' else s for s in specs]
    result=source_decision('ISU_ILCC',comparisons,[],changed,sources['ISU_ILCC'])
    assert result['selected_linear_fallback_splits']==['G2']
    assert not result['gates']['FULL_K_selects_positive_eta_each_split']['pass_gate']

def test_original_native_scorer_preserves_unequal_group_weight():
    # Two cells in one group, one in another: group macro .03, cell macro .02.
    z=dict(queries=np.array([[0.]*128,[0.]*128,[.3]*128]),target_encoded=np.zeros((3,5000)),
        target_mask=np.zeros((3,5000),bool),ids=np.array(['x','y','z']),sources=np.array(['MATR']*3),split_groups=np.array(['g','g','h']))
    z['target_mask'][:,100:200]=True;z['target_mask'][:,500:600]=True
    rows=r.score_archive(z,dict(source='MATR',split='MG1',model='K-FULL'))
    units,_,_=r.aggregate_rows(rows,{'MATR':['MG1']})
    full=next(x for x in units if x['window']=='full' and x['population']=='all')
    assert full['mae']==pytest.approx(.03) and full['cell_macro_mae']==pytest.approx(.02)

def test_support_or_actual_source_change_is_rejected(tmp_path):
    sources,specs,seal=synthetic_matrix(tmp_path)
    s=specs[0];z=c.load_npz(s['path']);z['sources']=np.array(['MATR']*6);c.save_npz(s['path'],**z);s['sha256']=c.sha(s['path'])
    with pytest.raises(RuntimeError,match='ARCHIVE_SOURCE_MUST_MATCH_DECLARED_SOURCE|SAME_SPLIT_MODELS_MUST_HAVE_IDENTICAL_TARGETS_MASKS_POPULATION'):
        r.run_readout(specs,selection_path=seal,selection_sha256=c.sha(seal),output_dir=tmp_path/'p',private_dir=tmp_path/'q',source_splits=sources)
