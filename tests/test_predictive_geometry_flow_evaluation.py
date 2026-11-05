"""Statistics, phase barriers and saved-evidence contracts; zero optimization."""
import numpy as np
import pytest
from scripts.predictive_geometry_flow import common as c,report,evaluate,diagnostic


def test_primary_bootstrap_pairs_seeds_and_uses_common_five_arm_draws():
    class Toy:
        def cells(self,arm,seeds):
            a=c.ARMS.index(arm)
            return {f:{str(i):dict(points=3,domain=f,MAPE=2*a+(a+1)*i,MAE=2*a+(a+1)*i,RMSE=2*a+(a+1)*i) for i in range(3)} for f in c.FOLDS}
    actual=report.matched_intervals(Toy());rng=np.random.default_rng(20261105);draw=[]
    for fold in c.FOLDS:
        index=rng.integers(3,size=(10000,3));draw.append((-2-np.arange(3))[index].mean(1))
    expected=np.mean(draw,axis=0)
    np.testing.assert_allclose([actual['GEOM_VS_ISO']['MAPE']['lower'],actual['GEOM_VS_ISO']['MAPE']['upper']],np.quantile(expected,[.025,.975]),atol=1e-12,rtol=0)
    assert actual['GEOM_VS_ISO']['MAPE']['estimate']==-3.
    assert sum(r['primary'] for block in actual.values() for r in block.values())==1
    assert all(r['coverage']==.95 and r['all_five_arms_share_draws'] for block in actual.values() for r in block.values())


def test_finite_change_uses_native_rms_scaling_and_explicit_undefined_ratios():
    j=np.zeros((2,16,48));j[:,0,0]=.5
    v=np.zeros((2,48));v[0,0]=.2
    delta=v/2;base=np.ones((2,16));linear=(j@delta[...,None]).squeeze(-1)
    remainder=np.ones((2,16))*.001
    changed=base+(linear+remainder)*4/.2
    result=diagnostic.finite_checks(j,v,delta,base,changed)
    np.testing.assert_allclose(result['finite'],linear+remainder,atol=1e-15,rtol=0)
    np.testing.assert_allclose(result['remainder'],remainder,atol=1e-15,rtol=0)
    assert result['ratio_valid'].tolist()==[True,False]
    assert result['ratio'][0]==.5
    assert diagnostic.distribution([])['mean'] is None


def test_exact_registry_and_all_24_source_selection_barrier(tmp_path,monkeypatch):
    units=c.units();assert len(units)==40 and sum(u['action']=='new_train' for u in units)==24
    assert {u['arm'] for u in units if u['action']=='new_train'}=={'PG-RAW','PG-ISO','PG-GEOM'}
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError):c.load_data('HUST','test')


def test_all_40_replays_and_24_diagnostics_are_required_before_target(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    monkeypatch.setattr(c,'verify_source_seal',lambda:{})
    monkeypatch.setattr(evaluate,'verify_analysis_lock',lambda:{})
    with pytest.raises(RuntimeError):evaluate.verify_source_replay_seal()
    with pytest.raises(AssertionError):diagnostic.verify_seal()


def test_all_16_legacy_identities_use_authenticated_schema():
    bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json');auth=c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')
    reused=[u for u in c.units() if u['action']=='reuse'];assert len(reused)==16
    for unit in reused:
        a=auth[unit['name']];b=bindings[unit['name']]
        assert c.sha(b['evaluation_receipt_path'])==a['old_evaluation_receipt_sha256']
        receipt=c.read(b['evaluation_receipt_path'])
        evaluate.verify_reused_reference_identity(unit,a,receipt)


def test_full_report_40_unit_24_fit_ledger_and_source_usage_contract(tmp_path,monkeypatch):
    private=tmp_path/'private';public=tmp_path/'public';reports=tmp_path/'reports'
    for p in (private,public,reports):p.mkdir()
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'REPORT',reports)
    parameters={a:106237 if a.startswith('PG-') else (100525 if a=='PM16' else 100709) for a in c.ARMS}
    initial={a+'/'+str(s):dict(initial_state_sha256='synthetic_init',parameters=parameters[a]) for a in c.ARMS for s in report.SEEDS}
    monkeypatch.setattr(c,'verify_lock',lambda:dict(initializations=initial))
    monkeypatch.setattr(report,'verify_analysis_lock',lambda:{})
    monkeypatch.setattr(report,'verify_source_replay_seal',lambda:{})
    monkeypatch.setattr(diagnostic,'verify_seal',lambda:{})
    for filename in ('SOURCE_SELECTIONS_SEALED.json','SOURCE_REPLAYS_SEALED.json','SOURCE_GEOMETRY_DIAGNOSTICS_SEALED.json'):c.write(public/filename,{'synthetic':True})
    c.write(reports/'EXPERIMENT_LOCK.json',{'synthetic':True})
    refs={};target_counts=dict(zip(c.FOLDS,(44,48,142,103)));source_indices=[range(52),range(10,56),range(49),range(44)]
    risks=dict(zip(c.ARMS,(10.,9.,8.,7.,6.)))
    for unit in c.units():
        value=risks[unit['arm']];metrics={name:value for name in report.METRICS}
        fit=dict(build=dict(initial_state_sha256='synthetic_init',parameters=parameters[unit['arm']]),successful_updates=2500,selected_update=1500,attempts=2500,amp_skips=0,recovery=dict(materialized=0),source_validation=dict(full=dict(point_MAPE=value)),training_seconds=1.,validation_seconds=1.,peak_gpu_allocated_bytes=1,peak_gpu_reserved_bytes=2)
        fitpath=public/'fits'/(unit['name']+'.json');c.write(fitpath,fit)
        if unit['action']=='reuse':refs[unit['name']]=dict(fit_receipt_path=str(fitpath))
        outputs={}
        for role in ('source','target'):
            names=([f'S_{i}' for i in source_indices[c.FOLDS.index(unit['fold'])]] if role=='source' else [f"T_{unit['fold']}_{i}" for i in range(target_counts[unit['fold']])])
            cells=[dict(battery_id=name,domain=unit['fold'],window=w,points=9,**metrics) for name in names for w in report.WINDOWS]
            directory=private/'evaluations'/unit['name'];directory.mkdir(parents=True,exist_ok=True)
            c.write(directory/(role+'_cells.json'),cells);(directory/(role+'.npz')).write_bytes(b'synthetic')
            score=dict(cells=len(names),points=9*len(names),point_MAPE=value,**metrics)
            score['sources']={'synthetic_source':dict(cells=len(names),points=9*len(names),**metrics)}
            outputs[role]=dict(archive_sha256=c.sha(directory/(role+'.npz')),scoring={w:score for w in report.WINDOWS})
        c.write(public/'evaluation_receipts'/(unit['name']+'.json'),dict(status='COMPLETE',unit=unit,target_used_for_selection=False,outputs=outputs,independent_checks=0,maximum_scoring_difference=0))
        c.write(public/'source_replay_receipts'/(unit['name']+'.json'),dict(independent_checks=0,maximum_scoring_difference=0,source_prediction_difference=dict(maximum_encoded_difference=0),validation_snapshots_replayed=25))
        if unit['action']=='new_train':
            stats=diagnostic.distribution([.1,.2])
            usage={name:stats for name in ('proposal_norm','actual_correction_norm','rho')}
            finite={name:dict(linear_native_probe_RMS=stats,finite_native_probe_RMS=stats,Taylor_native_probe_RMS=stats,linearized_change_ratio=stats,undefined_ratio_cells=0) for name in ('PG-RAW','PG-ISO','PG-GEOM')}
            modes={mode:dict(scoring={'full':metrics}) for mode in diagnostic.MODES}
            c.write(public/'geometry_usage'/(unit['name']+'.json'),dict(unit=unit,source_cells=52,usage=usage,finite_change=finite,counterfactual_source_risks=modes,component_cost=dict(metric_cuda_event_ms=1.,factor_and_apply_cuda_event_ms=2.,microbatches=7)))
    c.write(private/'REUSE_BINDINGS.json',refs)
    result=report.generate()
    assert result['GEOM_VS_ISO']['MAPE']['estimate']==1.
    assert c.read(public/'EXECUTION_STATUS.json')['new_successful_updates']==60000
    assert (public/'GEOMETRY_USAGE.csv').exists() and (public/'FINITE_CHANGE_CHECK.csv').exists()
    assert c.read(public/'PRIMARY_COMPARISON.json')['resource_references']['all_references_met']


def test_new_selected_source_replay_shares_one_encoder_traversal(tmp_path,monkeypatch):
    private=tmp_path/'private';public=tmp_path/'public';reports=tmp_path/'reports'
    for p in (private,public,reports):p.mkdir()
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'REPORT',reports)
    monkeypatch.setattr(c,'verify_lock',lambda:{})
    monkeypatch.setattr(c,'verify_source_seal',lambda:{})
    monkeypatch.setattr(evaluate,'verify_analysis_lock',lambda:{})
    c.write(reports/'EXPERIMENT_LOCK.json',{'synthetic':True});c.write(public/'SOURCE_SELECTIONS_SEALED.json',{'synthetic':True})
    unit=next(u for u in c.units() if u['action']=='new_train')
    pack=dict(raw=np.zeros((1,1)),target_encoded=np.zeros((1,5000)),score_mask=np.ones((1,5000),bool),legacy_score_mask=np.ones((1,5000),bool),loss_mask=np.ones((1,5000),bool),ids=np.array(['synthetic_one']),domains=np.array(['CALCE']),anchor_label_encoded=np.zeros(1),anchor_capacity_state=np.ones(1,int),scaler_sha256=np.array('synthetic'),query_records=c.QUERY)
    output=dict(queries=np.zeros((1,128)),learned_anchor=np.zeros(1),prediction=np.zeros((1,5000)))
    reference=tmp_path/'reference.npz';evaluate.archive_prediction(reference,output,pack)
    auth=dict(selected_available=True,selected_checkpoint_sha256='a'*64,source_archive_sha256=c.sha(reference))
    fit=dict(selected_update=100,validation_archive_sha256=c.sha(reference),source_validation={'full':{}})
    monkeypatch.setattr(c,'load_data',lambda *args,**kwargs:pack)
    monkeypatch.setattr(evaluate,'_identity',lambda u:(dict(source_archive=reference),auth,fit))
    monkeypatch.setattr(evaluate,'_network',lambda *args:object())
    monkeypatch.setattr(evaluate.original,'replay_history',lambda *args:0)
    monkeypatch.setattr(evaluate,'score_archive',lambda *args:({'full':{}},[]))
    monkeypatch.setattr(evaluate,'_output_receipt',lambda path,*args:(dict(scoring={'full':{}},archive_sha256=c.sha(path)),[]))
    calls=[]
    def once(network,data,selected):calls.append(selected['name']);return output,1
    monkeypatch.setattr(diagnostic,'predict_geometry',once)
    result=evaluate.source_replay(unit)
    assert calls==[unit['name']] and result['status']=='COMPLETE'
    assert result['source_prediction_difference']['maximum_encoded_difference']==0
    assert result['target_arrays_read']==result['new_optimizer_updates']==0


def test_source_diagnostic_real_refiner_io_and_all_frozen_readouts(tmp_path,monkeypatch):
    import torch
    import contextlib
    from torch import nn
    from scripts.predictive_geometry_flow.geometry import PredictiveGeometryRefiner
    monkeypatch.setattr(c,'PRIVATE',tmp_path/'private');monkeypatch.setattr(c,'PUBLIC',tmp_path/'public')
    monkeypatch.setattr(diagnostic.fair,'inputs',lambda pack,index,device:dict(raw=torch.as_tensor(pack['raw'][index]),point_mask=torch.as_tensor(pack['point_mask'][index])))
    monkeypatch.setattr(diagnostic.fair,'_autocast',lambda *args:contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:0)
    class Event:
        def elapsed_time(self,other):return 0.
    class Toy(nn.Module):
        def __init__(self):
            super().__init__();self.calls=0
            self.decoder=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,1,bias=False))
            self.refiner=PredictiveGeometryRefiner('PG-GEOM')
            self.register_buffer('query_records',torch.tensor(c.QUERY))
            with torch.no_grad():self.refiner.proposal[-1].weight.fill_(.01)
        def forward(self,raw,point_mask,cutoff,return_context):
            self.calls+=1;n=len(raw)
            (_,_,_),info=self.refiner(torch.ones(n,128)*.1,torch.ones(n,16)*.2,torch.zeros(n,16),torch.ones(n,16),self.decoder,self.query_records,100,details=True)
            info['component_timing_events']=[Event(),Event(),Event()]
            anchor=torch.zeros(n)
            value=diagnostic.readout(self,info,info['delta'],anchor,self.query_records)
            return dict(queries=value,anchor=anchor,context=dict(refinement=info))
    pack=dict(raw=np.zeros((2,1)),point_mask=np.ones((2,1),bool),target_encoded=np.zeros((2,5000)),score_mask=np.ones((2,5000),bool),legacy_score_mask=np.ones((2,5000),bool),loss_mask=np.ones((2,5000),bool),ids=np.array(['synthetic_one','synthetic_two']),domains=np.array(['SYNTHETIC','SYNTHETIC']),anchor_label_encoded=np.zeros(2),anchor_capacity_state=np.ones(2,int),scaler_sha256=np.array('synthetic'),query_records=c.QUERY)
    network=Toy().eval();unit=next(u for u in c.units() if u['arm']=='PG-GEOM')
    output,calls=diagnostic.predict_geometry(network,pack,unit)
    receipt=c.read(c.PUBLIC/'geometry_usage'/(unit['name']+'.json'))
    assert calls==network.calls==receipt['full_encoder_traversals']==1
    assert set(receipt['counterfactual_source_risks'])=={'PG-RAW','PG-ISO','PG-GEOM','BASE0'}
    assert receipt['usage']['actual_correction_norm']['mean']>0
    assert receipt['maximum_scoring_difference']<1e-10
    assert output['queries'].shape==(2,128) and output['prediction'].shape==(2,5000)
