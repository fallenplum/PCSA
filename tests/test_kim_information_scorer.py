"""Artificial arrays only: window support, paired risk, gates, privacy, grid rows."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import score_kim_information_controls as score
import kim_operation_metrics as metrics


def fixture():
    cases=[dict(uid=f'artificial_{i}',group=f'artificial_group_{i//3}',fold=(i//3)%3,
                first_category='LMFH'[(i//3)%4],rep=i%3+1,order='LMFH') for i in range(72)]
    y=np.broadcast_to(3.1-np.arange(20)[None,:]*.01,(72,20)).copy()
    mask=np.ones_like(y,dtype=bool)
    grids={}
    for info,err in zip(score.INFOS,(.04,.03,.02,.01)):
        grids[f'ET_{info}']=y+err
        for seed in score.SEEDS:
            grids[f'MLP_{info}_SEED{seed}']=y+err+(0 if seed==42 else .001)
    for fn in score.FUNCTIONS:
        grids[fn]=y+.1
    return grids,y,mask,cases


def test_masked_additional_windows_and_immutable_old_registry():
    grids,y,mask,cases=fixture()
    original=metrics.WINDOWS.copy()
    r=score.records_for_window(grids['ET_HF'],y,mask,cases,'order_ambiguous_15_20')
    assert {tuple(x['support_slots']) for x in r}=={tuple(range(15,21))}
    assert {x['support'] for x in r}=={6}
    assert metrics.WINDOWS==original
    summary=score.summary({'full':score.records_for_window(grids['ET_HF'],y,mask,cases,'full'),
                           'order_ambiguous_15_20':r})
    late=summary['windows']['order_ambiguous_15_20']
    assert late['window']=='order_ambiguous_15_20'
    assert late['record_slot_bounds_inclusive']==[15,20]
    assert late['scored_points']==432


def test_complete_information_chain_gates_and_public_anonymization():
    grids,y,mask,cases=fixture()
    result,records=score.calculate_scores(grids,y,mask,cases,nboot=20)
    assert len(records)==19
    assert len(result['information_chain'])==6
    assert len(result['shared_history_vs_functions'])==6
    assert all(v['decision']=='RETAIN_INFORMATION_QUESTION_ONLY' for v in result['gates'].values())
    assert all(all(v['conditions'].values()) for v in result['gates'].values())
    text=json.dumps(result)
    assert 'artificial_' not in text
    assert 'target_sha256' not in text
    assert 'by_group' not in text
    assert result['models']['ET_HF']['windows']['full']['supported_cells']==72


def test_seed_reduction_is_risk_mean_not_prediction_ensemble():
    grids,y,mask,cases=fixture()
    grids['MLP_HF_SEED42']=y+.04
    grids['MLP_HF_SEED3407']=y-.02
    result,_=score.calculate_scores(grids,y,mask,cases,nboot=20)
    measured=result['models']['MLP_HF']['windows']['full']['mae']
    assert measured==pytest.approx(.03)
    assert measured!=pytest.approx(.01)


def test_order_gate_does_not_rescue_adverse_or_narrow_support():
    grids,y,mask,cases=fixture()
    for family in ('ET','MLP'):
        names=[f'{family}_HO'] if family=='ET' else [f'MLP_HO_SEED{s}' for s in score.SEEDS]
        for name in names:
            grids[name]=y+.025
            grids[name][0]=y[0]+.001
    result,_=score.calculate_scores(grids,y,mask,cases,nboot=20)
    gate=result['gates']['ordered_information']
    assert gate['decision']=='STOP_CURRENT_INFORMATION_CLAIM'
    assert not gate['conditions']['ET_improved_cells_at_least_55_percent']
    assert not gate['conditions']['MLP_seed42_gain_positive']
    assert result['gates']['future_exposure']['decision']=='RETAIN_INFORMATION_QUESTION_ONLY'


def test_unregistered_grids_rejected_before_metrics():
    grids,y,mask,cases=fixture()
    grids.pop('MLP_HO_SEED42')
    with pytest.raises(ValueError,match='REGISTERED_15'):
        score.calculate_scores(grids,y,mask,cases,nboot=20)


def test_grid_case_order_and_duplicate_assignment(tmp_path):
    _,y,_,cases=fixture()
    unit=dict(unit='U001',fold=0,family='ET',seed=2024)
    directory=tmp_path/'units/U001'; directory.mkdir(parents=True)
    held=[c for c in cases if c['fold']==0]
    fields=('uid','group','first_category','fold','rep','order')
    metadata=[{k:c[k] for k in fields} for c in held]
    score.runner.new_json(directory/'HELDOUT_CASES.json',metadata)
    np.savez_compressed(directory/'PREDICTIONS.npz',prediction_Ah=y[:24])
    grids={}
    score.load_grid(unit,tmp_path,cases,'HF',grids)
    assert np.isfinite(grids['ET_HF']).sum()==24*20
    with pytest.raises(ValueError,match='DUPLICATE'):
        score.load_grid(unit,tmp_path,cases,'HF',grids)
    metadata.reverse()
    (directory/'HELDOUT_CASES.json').write_text(json.dumps(metadata),encoding='utf-8')
    with patch.object(score.np,'load') as load:
        with pytest.raises(ValueError,match='ROW_IDENTITY'):
            score.load_grid(unit,tmp_path,cases,'HF',{})
    load.assert_not_called()


def test_publication_guard_rejects_short_or_absent_commit_before_git(tmp_path):
    with patch.object(score.oldscore,'_git') as git:
        with pytest.raises(ValueError,match='FULL_EXPECTED'):
            score.verify_publication(tmp_path,'abc')
    git.assert_not_called()
