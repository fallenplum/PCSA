"""Synthetic risk-statistic and evaluation-barrier tests without model calls."""
from pathlib import Path
import numpy as np
import pytest
from scripts.pm16_flow_vs_query import common as c
from scripts.pm16_flow_vs_query import evaluate,report


def test_single_primary_interval_uses_frozen_seed_and_95_percent():
    groups={fold:[float(i),float(i+2),float(i+3)] for i,fold in enumerate(c.FOLDS)}
    actual=report.paired_bootstrap(groups)
    rng=np.random.default_rng(20261105)
    values=[]
    for fold in c.FOLDS:
        rows=np.array(groups[fold])
        index=rng.integers(0,3,(10000,3))
        values.append(rows[index].mean(1))
    distribution=np.array(values).mean(0)
    assert actual['bootstrap_seed']==20261105 and actual['coverage']==.95
    assert actual['replicates']==10000
    np.testing.assert_allclose([actual['lower'],actual['upper']],np.quantile(distribution,[.025,.975]),rtol=0,atol=1e-14)
    assert actual['estimate']==np.mean([np.mean(v) for v in groups.values()])


def test_registry_has_only_eight_balanced_fits_and_eight_fixed_controls():
    units=c.units()
    assert len(units)==16 and sum(u['action']=='new_train' for u in units)==8
    assert {u['arm'] for u in units}=={'PM16','PM16-QUERY'}
    assert all(u['arm']=='PM16-QUERY' for u in units if u['action']=='new_train')


def test_source_seal_blocks_target_before_data_read(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError,match='EIGHT_SOURCE_SELECTIONS'):
        c.load_data('HUST','test')


def test_all_sixteen_source_replays_are_required_before_target(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError):
        evaluate.verify_source_replay_seal()


def test_analysis_code_must_be_frozen_before_replay(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'REPORT',tmp_path)
    with pytest.raises(RuntimeError,match='NOT_FROZEN'):
        evaluate.verify_analysis_lock()


def test_seed_risks_are_averaged_without_prediction_ensembling(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PRIVATE',tmp_path)
    units=c.units()
    for u in units:
        path=tmp_path/'evaluations'/u['name']/'target_cells.json'
        cells=[dict(battery_id='synthetic_'+u['fold'],domain=u['fold'],window='full',points=9,
            **{metric:(1. if u['seed']==3407 else 3.) for metric in report.METRICS})]
        c.write(path,cells)
    table=report.Tables(units)
    cells=table.cells('PM16',report.SEEDS)
    assert all(list(values.values())[0]['MAPE']==2. for values in cells.values())


def test_original_point_weighted_training_is_used_without_balancing():
    source=(c.ROOT/'scripts/pm16_flow_vs_query/train.py').read_text(encoding='utf-8')
    assert "original.microbatch_objective(model,'PM16',*args,**kwargs)" in source
    assert 'future_query_coefficient' not in source and 'load_weights' not in source
    assert 'domain_ids=' not in source and 'domains=' not in source


def test_full_report_metadata_contract_on_synthetic_cohorts(tmp_path,monkeypatch):
    units=c.units()
    private=tmp_path/'private';public=tmp_path/'public';reports=tmp_path/'reports'
    for path in (private,public,reports):path.mkdir()
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'REPORT',reports)
    statistics=c.statistics()
    inits={arm+'/'+str(seed):dict(initial_state_sha256='synthetic_init') for arm in report.ARMS for seed in report.SEEDS}
    monkeypatch.setattr(c,'verify_lock',lambda:dict(statistics=statistics,initializations=inits))
    monkeypatch.setattr(c,'verify_source_seal',lambda:{})
    monkeypatch.setattr(report,'verify_analysis_lock',lambda:{})
    monkeypatch.setattr(report,'verify_source_replay_seal',lambda:{})
    c.write(reports/'EXPERIMENT_LOCK.json',{'synthetic':True})
    c.write(public/'SOURCE_SELECTIONS_SEALED.json',{'synthetic':True})
    c.write(public/'SOURCE_REPLAYS_SEALED.json',{'synthetic':True})
    references={}
    target_counts=dict(zip(c.FOLDS,(44,48,142,103)))
    source_indices=[range(52),range(10,56),range(49),range(44)]
    for unit in units:
        value=2. if unit['arm']=='PM16-QUERY' else 1.
        metrics={name:value for name in report.METRICS}
        fit=dict(build=dict(initial_state_sha256='synthetic_init',parameters=100517 if unit['arm']=='PM16-QUERY' else 100525,active_parameters=100517 if unit['arm']=='PM16-QUERY' else 100525),
            successful_updates=2500,selected_update=1500,attempts=2500,
            recovery=dict(materialized=0),source_validation=dict(full=dict(point_MAPE=value)),
            training_seconds=1.,validation_seconds=1.,peak_gpu_allocated_bytes=1048576,peak_gpu_reserved_bytes=2097152,main_future_label_presentations=100,
            main_anchor_label_presentations=10,auxiliary_future_label_presentations=100,
            auxiliary_anchor_label_presentations=10)
        fit_path=public/'fits'/(unit['name']+'.json')
        c.write(fit_path,fit)
        if unit['action']=='reuse':references[unit['name']]=dict(fit_receipt_path=str(fit_path))
        outputs={}
        for role in ('source','target'):
            names=([f'S_{i}' for i in source_indices[c.FOLDS.index(unit['fold'])]]
                if role=='source' else [f"T_{unit['fold']}_{i}" for i in range(target_counts[unit['fold']])])
            rows=[dict(battery_id=name,domain=unit['fold'],window=window,points=9,**metrics)
                for name in names for window in report.WINDOWS]
            directory=private/'evaluations'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
            c.write(directory/(role+'_cells.json'),rows)
            (directory/(role+'.npz')).write_bytes(b'synthetic_metadata_fixture_no_arrays')
            score=dict(cells=len(names),points=9*len(names),point_MAPE=value,**metrics)
            score['sources']={'synthetic_source':dict(cells=len(names),points=9*len(names),**metrics)}
            outputs[role]=dict(archive_sha256=c.sha(directory/(role+'.npz')),scoring={w:score for w in report.WINDOWS})
        c.write(public/'evaluation_receipts'/(unit['name']+'.json'),dict(status='COMPLETE',unit=unit,
            target_used_for_selection=False,lock_sha256=c.sha(reports/'EXPERIMENT_LOCK.json'),outputs=outputs,
            independent_checks=0,maximum_scoring_difference=0))
        c.write(public/'source_replay_receipts'/(unit['name']+'.json'),dict(independent_checks=0,
            maximum_scoring_difference=0,source_prediction_difference=dict(maximum_encoded_difference=0),
            validation_snapshots_replayed=25))
    c.write(private/'REUSE_BINDINGS.json',references)
    result=report.generate()
    assert result['MAPE_gain']==1.
    assert c.read(public/'COMPLETE.json')['successful_updates']==20000
    assert (reports/'FINAL_RESEARCH_ANSWER.md').exists()
