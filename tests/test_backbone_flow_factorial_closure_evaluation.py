"""Synthetic covariance, source partial-derivative and phase-barrier tests."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from scripts.backbone_flow_factorial_closure import common as c
from scripts.backbone_flow_factorial_closure import report,evaluate,diagnostic
from scripts.state_dynamics_shared_flow.model import flow


def test_primary_intervals_use_common_four_arm_draws_and_975_coverage():
    class Toy:
        def cells(self,arm,seeds):
            j=c.ARMS.index(arm)
            return {fold:{str(i):dict(points=3,domain=fold,MAPE=(j+1)*i+j*j,MAE=(j+1)*i+j*j,RMSE=(j+1)*i+j*j) for i in range(3)} for fold in c.FOLDS}
    result=report.matched_intervals(Toy());rng=np.random.default_rng(20261105);gm=[];ga=[]
    for fold in c.FOLDS:
        sample=rng.integers(3,size=(10000,3));i=np.arange(3)
        gm.append((i+1)[sample].mean(1));ga.append((i+5)[sample].mean(1))
    ga=np.mean(ga,axis=0);difference=np.mean(gm,axis=0)-ga
    for name,values in [('G_A',ga),('I',difference)]:
        assert result[name]['MAPE']['coverage']==.975
        np.testing.assert_allclose([result[name]['MAPE']['lower'],result[name]['MAPE']['upper']],np.quantile(values,[.0125,.9875]),rtol=0,atol=1e-12)
    assert result['G_M']['MAPE']['coverage']==.95 and result['I']['MAPE']['estimate']==-4


def test_local_lambda_and_record_derivatives_equal_fixed_state_autograd():
    torch.manual_seed(17)
    state=torch.randn(2,3,dtype=torch.float64);mean=torch.randn(2,3,dtype=torch.float64)
    rate=torch.tensor([[.2,1.,20.],[.5,3.,30.]],dtype=torch.float64,requires_grad=True)
    tau=torch.tensor([.001,.2,.9,4.9],dtype=torch.float64,requires_grad=True)
    decoder=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.GELU(),torch.nn.Linear(5,1,bias=False)).double()
    future=flow(state[:,None],tau[None,:,None],(rate[:,None],mean[:,None]))
    local=future.detach().requires_grad_(True)
    grad=torch.autograd.grad(decoder(local).sum(),local)[0]
    decay,partial,slope=diagnostic.local_sensitivities(state,rate,mean,tau,grad)
    y=decoder(future).squeeze(-1)-decoder(state).squeeze(-1)[:,None]
    for query in range(4):
        expected=torch.autograd.grad(y[:,query].sum(),rate,retain_graph=True)[0]
        torch.testing.assert_close(partial[:,query],expected,rtol=1e-11,atol=1e-12)
    expected=torch.autograd.grad(.2*y.sum(),tau)[0]/1000.
    torch.testing.assert_close(slope.sum(0),expected,rtol=1e-11,atol=1e-12)
    assert all(p.grad is None for p in decoder.parameters())


def test_empty_distributions_and_windows_are_na_with_explicit_support():
    assert diagnostic.distribution([])['mean'] is None
    arrays=dict(rate=np.ones((2,16)),decay=np.ones((2,128,16)),partial_encoded=np.zeros((2,128,16)),native_slope=np.zeros((2,128)),queries=np.zeros((2,128)),prediction=np.zeros((2,5000)),legal_query=np.zeros((2,128),bool))
    arrays['legal_query'][0,0]=True
    pack=dict(target_encoded=np.zeros((2,5000)),score_mask=np.zeros((2,5000),bool))
    pack['score_mask'][0,100:102]=True
    result=diagnostic.summarize(arrays,pack)
    assert result['windows']['near']['query_points']==1
    assert result['windows']['near']['latent_query_coordinates']==16
    assert result['windows']['near']['dense_adjacent_valid_pairs']==1
    assert result['windows']['tail']['query_MAE'] is None
    assert result['windows']['tail']['decay_fraction_below_001'] is None


def test_registry_and_target_barriers(tmp_path,monkeypatch):
    assert len(c.units())==32 and sum(u['action']=='new_train' for u in c.units())==8
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError):c.load_data('HUST','test')


def test_all_thirty_two_replays_and_flow_diagnostics_precede_target(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    monkeypatch.setattr(c,'verify_source_seal',lambda:{})
    monkeypatch.setattr(evaluate,'verify_analysis_lock',lambda:{})
    with pytest.raises(RuntimeError):evaluate.verify_source_replay_seal()


def test_full_report_four_arm_metadata_contract(tmp_path,monkeypatch):
    real=c.verify_lock()
    private=tmp_path/'private';public=tmp_path/'public';reports=tmp_path/'reports';history=tmp_path/'history'
    for path in (private,public,reports,history):path.mkdir()
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'REPORT',reports);monkeypatch.setattr(c,'HISTORY_PUBLIC',history)
    initial={a+'/'+str(s):dict(initial_state_sha256='synthetic_init',parameters=real['initializations'][a+'/'+str(s)]['parameters']) for a in c.ARMS for s in report.SEEDS}
    monkeypatch.setattr(c,'verify_lock',lambda:dict(initializations=initial,statistics=c.statistics()))
    monkeypatch.setattr(report,'verify_analysis_lock',lambda:{})
    monkeypatch.setattr(report,'verify_source_replay_seal',lambda:{})
    monkeypatch.setattr(diagnostic,'verify_seal',lambda:{})
    for filename in ('SOURCE_SELECTIONS_SEALED.json','SOURCE_REPLAYS_SEALED.json','SOURCE_FLOW_DIAGNOSTICS_SEALED.json'):c.write(public/filename,{'synthetic':True})
    c.write(reports/'EXPERIMENT_LOCK.json',{'synthetic':True})
    c.write(history/'HEAD_EFFECT.json',dict(intervals=dict(MAPE=dict(estimate=1.,lower=1.,upper=1.))))
    units=c.units();references={};target_counts=dict(zip(c.FOLDS,(44,48,142,103)));source_indices=[range(52),range(10,56),range(49),range(44)]
    risks=dict(zip(c.ARMS,(1.,2.,3.,5.)))
    for unit in units:
        value=risks[unit['arm']];metrics={name:value for name in report.METRICS};parameter_count=initial[unit['arm']+'/'+str(unit['seed'])]['parameters']
        fit=dict(build=dict(initial_state_sha256='synthetic_init',parameters=parameter_count,active_parameters=parameter_count),successful_updates=2500,selected_update=1500,attempts=2500,recovery=dict(materialized=0),source_validation=dict(full=dict(point_MAPE=value)),training_seconds=1.,validation_seconds=1.,peak_gpu_allocated_bytes=1048576,peak_gpu_reserved_bytes=2097152)
        fitpath=public/'fits'/(unit['name']+'.json');c.write(fitpath,fit)
        if unit['action']=='reuse':references[unit['name']]=dict(fit_receipt_path=str(fitpath))
        outputs={}
        for role in ('source','target'):
            names=([f'S_{i}' for i in source_indices[c.FOLDS.index(unit['fold'])]] if role=='source' else [f"T_{unit['fold']}_{i}" for i in range(target_counts[unit['fold']])])
            cells=[dict(battery_id=name,domain=unit['fold'],window=w,points=9,**metrics) for name in names for w in report.WINDOWS]
            directory=private/'evaluations'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
            c.write(directory/(role+'_cells.json'),cells);(directory/(role+'.npz')).write_bytes(b'synthetic_metadata')
            score=dict(cells=len(names),points=9*len(names),point_MAPE=value,**metrics)
            score['sources']={'synthetic_source':dict(cells=len(names),points=9*len(names),**metrics)}
            outputs[role]=dict(archive_sha256=c.sha(directory/(role+'.npz')),scoring={w:score for w in report.WINDOWS})
        c.write(public/'evaluation_receipts'/(unit['name']+'.json'),dict(status='COMPLETE',unit=unit,target_used_for_selection=False,lock_sha256=c.sha(reports/'EXPERIMENT_LOCK.json'),outputs=outputs,independent_checks=0,maximum_scoring_difference=0))
        c.write(public/'source_replay_receipts'/(unit['name']+'.json'),dict(independent_checks=0,maximum_scoring_difference=0,source_prediction_difference=dict(maximum_encoded_difference=0),validation_snapshots_replayed=25))
        if unit['arm'] in ('PM16','PA16'):c.write(public/'source_flow_timescales'/(unit['name']+'.json'),dict(status='NA',unit=unit,reason='synthetic_fixture'))
    c.write(private/'REUSE_BINDINGS.json',references)
    result=report.generate()
    assert result['G_A']['MAPE']['estimate']==2 and result['I']['MAPE']['estimate']==-1
    assert c.read(public/'EXECUTION_STATUS.json')['new_successful_updates']==20000
    assert (public/'SOURCE_FLOW_TIMESCALES.csv').exists()
    assert (reports/'FINAL_RESEARCH_ANSWER.md').exists()


def test_source_flow_replay_collects_diagnostic_in_one_forward_traversal(tmp_path,monkeypatch):
    private=tmp_path/'private';public=tmp_path/'public';reports=tmp_path/'reports'
    for p in (private,public,reports):p.mkdir()
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'REPORT',reports)
    monkeypatch.setattr(c,'verify_lock',lambda:{})
    monkeypatch.setattr(c,'verify_source_seal',lambda:{})
    monkeypatch.setattr(evaluate,'verify_analysis_lock',lambda:{})
    c.write(reports/'EXPERIMENT_LOCK.json',{'synthetic':True});c.write(public/'SOURCE_SELECTIONS_SEALED.json',{'synthetic':True})
    unit=next(u for u in c.units() if u['arm']=='PM16')
    pack=dict(raw=np.zeros((1,1)),target_encoded=np.zeros((1,5000)),score_mask=np.ones((1,5000),bool),legacy_score_mask=np.ones((1,5000),bool),loss_mask=np.ones((1,5000),bool),ids=np.array(['synthetic_one']),domains=np.array(['CALCE']),anchor_label_encoded=np.zeros(1),anchor_capacity_state=np.ones(1,int),scaler_sha256=np.array('synthetic_scaler'),query_records=c.QUERY)
    output=dict(queries=np.zeros((1,128)),learned_anchor=np.zeros(1),prediction=np.zeros((1,5000)))
    reference=tmp_path/'reference.npz';evaluate.archive_prediction(reference,output,pack)
    auth=dict(selected_available=True,selected_checkpoint_sha256='a'*64,source_archive_sha256=c.sha(reference))
    fit=dict(selected_update=100,validation_archive_sha256=c.sha(reference))
    monkeypatch.setattr(c,'load_data',lambda *args,**kwargs:pack)
    monkeypatch.setattr(evaluate,'_identity',lambda u:(dict(source_archive=reference),auth,fit))
    monkeypatch.setattr(evaluate,'_network',lambda *args:object())
    monkeypatch.setattr(evaluate,'score_archive',lambda *args:({'full':{}},[]))
    monkeypatch.setattr(evaluate,'_output_receipt',lambda path,*args:(dict(scoring={'full':{}},archive_sha256=c.sha(path)),[]))
    calls=[]
    def once(network,data,selected):
        calls.append(selected['name']);return output,1
    monkeypatch.setattr(diagnostic,'predict_flow',once)
    result=evaluate.source_replay(unit)
    assert calls==[unit['name']] and result['status']=='COMPLETE'
    assert result['source_prediction_difference']['maximum_encoded_difference']==0
    assert result['target_arrays_read']==result['new_optimizer_updates']==0
