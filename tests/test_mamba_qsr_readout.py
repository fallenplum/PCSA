import pytest
from scripts.mamba_query_observability import common as c,readout as r,gates,decision


def test_CFIX_cannot_be_an_independently_selected_model(tmp_path,monkeypatch):
    lock=tmp_path/'lock.json';c.write(lock,{'identity':'fixed'});monkeypatch.setattr(c,'LOCK',lock)
    rows=[]
    for split in ('G1','G2'):
        for seed in (42,3407):
            for model in ('QSR_FULL_A','QSR_FULL_CFIX_A'):
                row={'source':'ISU_ILCC','split':split,'model':model,'seed':seed,'budget':'A','status':'COMPLETE',
                     'selected_checkpoint_sha256':split+str(seed)}
                if '_CFIX_' in model:row.update(kind='FROZEN_INTERVENTION',parent_model='QSR_FULL_A')
                rows.append(row)
    seal=tmp_path/'seal.json';c.write(seal,{'status':'COMPLETE','lock_sha256':c.sha(lock),'readout_units':rows})
    contract=r.contract_for('ISU_ILCC',('G1','G2'),('QSR_FULL_A','QSR_FULL_CFIX_A'),())
    specs=[dict(x) for x in rows]
    r.validate_selection(seal,c.sha(seal),specs,contract)
    for values in (rows,specs):
        next(x for x in values if x['model']=='QSR_FULL_CFIX_A')['selected_checkpoint_sha256']='OTHER_WEIGHTS'
    c.write(seal,{'status':'COMPLETE','lock_sha256':c.sha(lock),'readout_units':rows})
    with pytest.raises(RuntimeError,match='CFIX_MUST_SHARE'):
        r.validate_selection(seal,c.sha(seal),specs,contract)


def test_cross_budget_context_is_not_a_matching_resource_floor():
    contract=r.contract_for('MATR',('MG1','MG2'),('QSR_FULL_B','QSR_PROJECTED_B','QSR_BYPASS_B','QSR_FULL_CFIX_B','HierMamba_Flow_A'),('Ridge_RAW_B','Ridge_S_B'))
    assert ('QSR_FULL_B','HierMamba_Flow_A') in contract['contrasts']
    assert ('QSR_FULL_B','QSR_PROJECTED_B') in contract['contrasts']
    assert ('QSR_FULL_B','Ridge_S_B') in contract['contrasts']


def group_fixture():
    values={'QSR_FULL_A':.018,'QSR_PROJECTED_A':.021,'QSR_BYPASS_A':.022,'HierGRU_Flow_A':.019}
    return [dict(split=split,model=model,seed=seed,source_dataset='ISU_ILCC',split_group_id=group,
                 window=window,population='all',mae=risk,batteries=2,points=20,role='test')
            for model,risk in values.items() for split in ('G1','G2') for seed in (42,3407)
            for group in ('a','b') for window in ('full','near')]


def test_test_benchmark_math_cannot_authorize_new_training():
    rows=group_fixture()
    assert gates.budget_B_gate(rows)['status']=='NOT_APPROVED'
    pairs=[]
    for baseline in ('QSR_PROJECTED_A','QSR_BYPASS_A','HierGRU_Flow_A'):
        comparison=gates.compare(rows,'QSR_FULL_A',baseline,scope='development_test_benchmark')
        for window in ('full','near'):
            pairs.append(dict(candidate='QSR_FULL_A',baseline=baseline,window=window,population='all',
                              status='COMPLETE',gain_abs=comparison[window]['gain_abs']))
    outcome=decision.decide(pairs,[],phase='P1',source='ISU_ILCC',splits=('G1','G2'),group_rows=rows)
    assert outcome['development_resource_pass']
    assert not outcome['test_results_used_for_stage_authorization']
    assert not outcome['additional_training_authorized']
    assert outcome['orthogonal_increment']['comparison']['source_validation_only'] is False
