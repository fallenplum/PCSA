"""Toy-only regression tests for source sealing, privacy and paired inference.

No real dataset loader, model fit, GPU or inner future is opened by this file.
"""
from __future__ import annotations
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import sys
import types
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
import finalize_hcld as final
from hcld_common import write_json,sha,state_sha
from run_hcld import configuration


@pytest.fixture
def toy_sources(tmp_path,monkeypatch):
    """56 tiny identity-complete artifacts, with no actual training or labels."""
    root=tmp_path/'toy';p=final.paths(root)
    write_json(p['lock'],{'toy_only':True})
    write_json(p['report']/'DATA_CONTRACT.json',{'toy_only':True})
    monkeypatch.setattr(final,'require_execution_ready',lambda:{})
    for task in final.TASKS:
        key=final.task_key(task);data=p['data']/key;data.mkdir(parents=True,exist_ok=True)
        ids=np.array(['private_cell_A','private_cell_B']);domains=np.array(['ToySource','ToySource'])
        target=np.zeros((2,5000),dtype=np.float32);mask=np.zeros_like(target,dtype=bool);mask[:,100:112]=True
        final.save_npz(data/'val.npz',ids=ids,domains=domains,target=target,mask=mask)
        final.save_npz(data/'train.npz',toy=np.array([1]))
        write_json(data/'scaler.json',{'fit_role':'train','toy_only':True})
        inner_ids=np.array(['secret_'+key+'_A','secret_'+key+'_B'])
        inner_domains=np.array([task['inner_holdout']]*2)
        raw=np.zeros((2,100,2,3,150),dtype=np.float32);point=np.ones((2,100,2,150),dtype=bool)
        final.save_npz(data/'inner_prefix.npz',ids=inner_ids,domains=inner_domains,S=np.zeros((2,100),dtype=np.float32),
            z100=np.zeros(2,dtype=np.float32),RAW=raw,observed=np.broadcast_to(point[:,:,:,None,:],raw.shape),point_valid=point)
        inner_mask=mask.copy();inner_mask[1]=False
        final.save_npz(data/'inner_future_after_barrier.npz',ids=inner_ids,domains=inner_domains,target=target,mask=inner_mask)
        write_json(data/'manifest.json',{'cohort_identity_sha256':'toy-cohort','files':{'inner_prefix':{'sha256':sha(data/'inner_prefix.npz')}}})
        for variant,sd in itertools.product(final.VARIANTS,final.SEEDS):
            public,private=final.cell_paths(root,key,variant,sd);public.mkdir(parents=True);private.mkdir(parents=True)
            q=np.zeros((2,128),dtype=np.float32)
            metric,_=final.score_complete(q,target,mask,domains,ids);score=metric['domain_macro_mape']
            identity=dict(study='HCLD_P1_C_V1',task=key,variant=variant,seed=sd,execution_lock_sha256=sha(p['lock']),
                data_contract_sha256=sha(p['report']/'DATA_CONTRACT.json'),task_manifest_sha256=sha(data/'manifest.json'),
                train_cache_sha256=sha(data/'train.npz'),val_cache_sha256=sha(data/'val.npz'),scaler_sha256=sha(data/'scaler.json'),
                cohort_identity_sha256='toy-cohort',training=asdict(configuration({},variant,'cpu')))
            model={'toy_weight':torch.tensor([float(sd)])};digest=state_sha(model)
            checkpoint=dict(model=model,state_sha256=digest,execution_identity=identity,epoch=80,source_validation_mape=score)
            torch.save(checkpoint,private/'selected.pt');torch.save({'toy_resume':True},private/'resume.pt')
            torch.save({'toy_budget':True},private/'budget40.pt')
            write_json(public/'BUDGET40.json',dict(epoch=40,selection_use=False,weight_sha256=sha(private/'budget40.pt')))
            history=[dict(epoch=e,source_validation={'metrics':{'joint':{'domain_macro_mape':score+(80-e)*.01}}}) for e in range(1,81)]
            write_json(public/'HISTORY.json',history)
            final.save_npz(private/'selected_source_val_predictions.npz',ids=ids,domains=domains,joint_queries_encoded=q)
            selected=dict(status='SOURCE_SELECTED_INNER_UNSCORED',epoch=80,source_validation_mape=score,execution_identity=identity,
                state_sha256=digest,weight_sha256=sha(private/'selected.pt'),private_weight_path=str((private/'selected.pt').resolve()),
                predictions_sha256=sha(private/'selected_source_val_predictions.npz'))
            write_json(public/'SELECTED.json',selected)
            done=dict(status='SOURCE_COMPLETE_INNER_UNSCORED',execution_identity=identity,epochs_completed=80,selected_epoch=80,
                source_validation_mape=score,selected_weight_sha256=sha(private/'selected.pt'),selected_state_sha256=digest,
                replay={'status':'PASS','max_query_absolute_differences':{'joint':0.},'source_validation':{'metrics':{'joint':metric}}},
                history_sha256=sha(public/'HISTORY.json'),resume_sha256=sha(private/'resume.pt'),budget40_present=True,
                new_neural_fits=1,inner_evaluations=0,outer_evaluations=0)
            write_json(public/'SOURCE_DONE.json',done)
    return root


def test_complete_source_barrier_seals_actual_content_and_source_ensemble(toy_sources):
    root=toy_sources;receipt=final.build_barrier(root);p=final.paths(root)
    assert receipt['selected_count']==receipt['source_independent_replays']==56
    ensemble=json.loads((p['report']/'ENSEMBLE_SELECTION.json').read_text())
    assert len(ensemble['tasks'])==4 and all(t['selected_a']==0 for t in ensemble['tasks'])
    assert all(len(t['choices'])==5 and t['inference_models']==2 and t['neural_fits']==0 for t in ensemble['tasks'])
    assert final.verify_barrier(root)==receipt
    assert not list(p['results'].glob('P1/**/DONE.json'))


def test_source_marker_without_independent_replay_is_rejected(toy_sources):
    cell=final.expected_cells()[0];public,_=final.cell_paths(toy_sources,*cell)
    path=public/'SOURCE_DONE.json';value=json.loads(path.read_text());value['replay']['status']='NOT_RUN';write_json(path,value)
    with pytest.raises(RuntimeError,match='replay'):
        final.build_barrier(toy_sources)


def test_changed_selected_weight_cannot_pass_a_previously_sealed_barrier(toy_sources):
    final.build_barrier(toy_sources);_,private=final.cell_paths(toy_sources,*final.expected_cells()[0])
    with (private/'selected.pt').open('ab') as stream:stream.write(b'changed')
    with pytest.raises(PermissionError,match='weight changed'):
        final.verify_barrier(toy_sources)


def test_changing_ensemble_after_seal_is_rejected(toy_sources):
    final.build_barrier(toy_sources);path=final.paths(toy_sources)['report']/'ENSEMBLE_SELECTION.json'
    value=json.loads(path.read_text());value['tasks'][0]['selected_a']=1.;write_json(path,value)
    with pytest.raises(PermissionError,match='ensemble choice changed'):
        final.verify_barrier(toy_sources)


def test_source_ensemble_uses_prediction_mixture_not_average_errors(toy_sources):
    key=final.expected_cells()[0][0]
    for variant,sd in itertools.product(('B_S','B_R'),final.SEEDS):
        _,private=final.cell_paths(toy_sources,key,variant,sd);path=private/'selected_source_val_predictions.npz'
        value=final.load_npz(path,('ids','domains','joint_queries_encoded'))
        value['joint_queries_encoded'][:]=1. if variant=='B_S' else -1.
        final.save_npz(path,**value)
    choice=final.choose_ensemble(toy_sources,key)
    assert choice['selected_a']==.5 and choice['selected_source_validation_mape']==0.
    assert choice['searched_weights']==5 and choice['selection_uses_inner'] is False


def test_inner_loader_is_not_called_before_complete_source_barrier(tmp_path,monkeypatch):
    accessed=[]
    def forbidden(*args,**kwargs):
        accessed.append(True);raise AssertionError('Inner labels were accessed')
    monkeypatch.setattr(final,'require_execution_ready',lambda:{})
    monkeypatch.setitem(sys.modules,'prepare_hcld',types.SimpleNamespace(materialize_inner_future=forbidden))
    with pytest.raises(FileNotFoundError):final.evaluate_inner(tmp_path,device='cpu')
    assert not accessed


def test_zero_future_support_is_retained_and_not_assigned_zero_error():
    q=np.zeros((2,128),dtype=np.float32);target=np.zeros((2,5000),dtype=np.float32);mask=np.zeros_like(target,dtype=bool)
    summary,private=final.score_complete(q,target,mask,np.array(['D0','D1']),np.array(['a','b']))
    assert summary['domain_macro_mape'] is None and summary['unsupported_batteries']==2
    assert set(summary['unsupported_domains'])=={'D0','D1'}
    rows=final.public_battery_rows(private,'task','H_FULL',42)
    assert len(rows)==10 and all(r['support']==0 and r['mape'] is None for r in rows)
    assert np.isnan(private['mape']).all()
    q[0,0]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):final.score_complete(q,target,mask,np.array(['D0','D1']),np.array(['a','b']))


def test_full_horizon_support_and_public_ids_are_exact():
    q=np.zeros((1,128),dtype=np.float32);target=np.zeros((1,5000),dtype=np.float32);mask=np.ones_like(target,dtype=bool)
    summary,private=final.score_complete(q,target,mask,np.array(['D']),np.array(['secret_identity']))
    assert summary['supported_points']==4900
    support={h:summary['horizons'][h]['supported_points'] for h,_,_ in final.HORIZONS}
    assert support=={'101_200':100,'201_500':300,'501_1000':500,'1001_plus':4000}
    a=final.public_battery_rows(private,'task','B_S',42);b=final.public_battery_rows(private,'task','B_S',2024)
    assert a[0]['battery']==b[0]['battery']==final.pseudonym('secret_identity') and len(a[0]['battery'])==12
    assert 'secret_identity' not in json.dumps(a)


def comparison_rows():
    rows=[];variants=tuple(final.VARIANTS)+('B_ENS',)
    for d,(count,gain) in enumerate(zip((1,2,3,4),(1.,2.,4.,8.))):
        for i,variant,sd in itertools.product(range(count),variants,final.SEEDS):
            error=50.+i+(5. if sd==42 else -5.)-(gain if variant=='H_FULL' else 0.)
            rows.append(dict(domain=f'D{d}',battery=f'd{d}b{i}',variant=variant,seed=sd,horizon='full',support=4900,mape=error))
    return rows


def test_paired_bootstrap_averages_seed_then_equal_domains_and_is_deterministic():
    rows=comparison_rows();first=final.paired_bootstrap(rows);second=final.paired_bootstrap(rows)
    assert first==second
    comparison=next(r for r in first if r['candidate']=='H_FULL' and r['control']=='B_S')
    assert comparison['gain_pp']==pytest.approx(3.75)
    assert comparison['improved_battery_fraction']==1.
    assert comparison['total_batteries']==10 and comparison['seed_count']==2
    assert comparison['bootstrap_replicates']==2000 and comparison['domain_count']==4
    assert comparison['bootstrap_ci95_low_pp']<=comparison['gain_pp']<=comparison['bootstrap_ci95_high_pp']


def test_missing_or_duplicate_case_is_not_silently_excluded_from_comparisons():
    rows=comparison_rows()
    with pytest.raises(ValueError,match='complete matched'):final.paired_bootstrap(rows[1:])
    with pytest.raises(ValueError,match='Duplicated'):final.paired_bootstrap(rows+[rows[0]])


def test_unsupported_domain_blocks_primary_gain_and_ci_but_is_disclosed():
    rows=comparison_rows()
    for row in rows:
        if row['domain']=='D3':row['support']=0;row['mape']=None
    result=final.paired_bootstrap(rows)
    assert all(r['gain_pp'] is None and r['bootstrap_replicates']==0 for r in result)
    assert all(r['unsupported_domains']==['D3'] and r['unsupported_batteries']==4 for r in result)


def test_toy_complete_inner_summary_and_idempotent_reentry(toy_sources,monkeypatch):
    """Real finalizer flow; the loader/model are explicitly toy and source-only."""
    root=toy_sources;final.build_barrier(root);p=final.paths(root);accesses=[];forwards=[]
    def delayed(task,barrier_path):
        assert final.verify_barrier(root)['selected_count']==56
        accesses.append(task)
        return p['data']/task/'inner_future_after_barrier.npz'
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.toy_weight=torch.nn.Parameter(torch.zeros(1))
        def forward(self,S,z100,RAW,observed):
            forwards.append(len(S))
            return (S[:,:1]*0.+self.toy_weight*0.).expand(-1,128)
    monkeypatch.setitem(sys.modules,'prepare_hcld',types.SimpleNamespace(materialize_inner_future=delayed))
    monkeypatch.setattr(final,'build_model',lambda *args,**kwargs:Toy())
    result=final.evaluate_inner(root,device='cpu',batch_size=1)
    assert result['verified_inner_neural_completions']==56 and result['verified_inner_ensemble_completions']==8
    assert result['status']=='REPORT_READY_NEEDS_INTERPRETATION' and len(accesses)==4
    assert len(forwards)==56*2
    public=(p['results']/'PER_BATTERY_SEED.csv').read_text()
    assert 'secret_' not in public
    with (p['results']/'PER_BATTERY_SEED.csv').open(newline='') as stream:
        import csv
        rows=list(csv.DictReader(stream))
    assert len(rows)==4*8*2*2*5
    assert sum(row['support']=='0' and row['horizon']=='full' for row in rows)==64
    summary=json.loads((p['results']/'SUMMARY.json').read_text())
    assert len(summary['models'])==8 and all(row['domain_macro_mape']==0 for row in summary['models'])
    count=len(forwards)
    again=final.evaluate_inner(root,device='cpu',batch_size=1)
    assert again['public_artifacts']==result['public_artifacts'] and len(forwards)==count
    # Copying a complete, self-consistent donor result into another model's
    # directory must fail even though every copied artifact hash matches DONE.
    task=final.task_key(final.TASKS[0]);seal_sha=sha(p['report']/'ALL_SOURCE_SELECTIONS_COMPLETE.json')
    donor_public,donor_private=final.cell_paths(root,task,'B_S',42)
    public,private=final.cell_paths(root,task,'H_FULL',42)
    affected=[public/'DONE.json',public/'INNER_METRICS.json',public/'PER_BATTERY.csv',private/'inner_predictions.npz']
    original={path:path.read_bytes() for path in affected}
    for destination,source in zip(affected,[donor_public/'DONE.json',donor_public/'INNER_METRICS.json',donor_public/'PER_BATTERY.csv',donor_private/'inner_predictions.npz']):
        destination.write_bytes(source.read_bytes())
    with pytest.raises(RuntimeError,match='task/model/seed'):final.verify_inner_done(root,public,private,seal_sha)
    for path,data in original.items():path.write_bytes(data)
    # An ensemble result is also bound to its source-selected a and both weights.
    public,private=final.cell_paths(root,task,'B_ENS',42);done_path=public/'DONE.json';before=done_path.read_bytes();done=json.loads(before)
    done['ensemble_a']=1.;write_json(done_path,done)
    with pytest.raises(RuntimeError,match='ensemble weight'):final.verify_inner_done(root,public,private,seal_sha)
    done_path.write_bytes(before)
    (p['data']/task/'inner_future_after_barrier.npz').write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='weight/data'):final.verify_inner_done(root,public,private,seal_sha)

