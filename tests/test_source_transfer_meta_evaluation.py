"""Statistics, phase barriers and saved-evidence contracts; zero optimization."""
import numpy as np
import pytest
from scripts.source_transfer_meta import common as c,report,evaluate


def test_primary_bootstrap_pairs_seeds_and_uses_common_four_arm_draws():
    class Toy:
        def cells(self,arm,seeds):
            a=c.ARMS.index(arm)
            return {f:{str(i):dict(points=3,domain=f,MAPE=2*a+(a+1)*i,MAE=2*a+(a+1)*i,RMSE=2*a+(a+1)*i) for i in range(3)} for f in c.FOLDS}
    actual=report.matched_intervals(Toy());rng=np.random.default_rng(20261106);draw=[]
    for fold in c.FOLDS:
        index=rng.integers(3,size=(10000,3));draw.append((2+np.arange(3))[index].mean(1))
    expected=np.mean(draw,axis=0)
    np.testing.assert_allclose([actual['DOM_VS_MIX']['MAPE']['lower'],actual['DOM_VS_MIX']['MAPE']['upper']],np.quantile(expected,[.025,.975]),atol=1e-12,rtol=0)
    assert actual['DOM_VS_MIX']['MAPE']['estimate']==3.
    assert sum(r['primary'] for block in actual.values() for r in block.values())==1
    assert all(r['coverage']==.95 and r['all_four_arms_share_draws'] for block in actual.values() for r in block.values())


def test_exact_registry_and_all_16_source_selection_barrier(tmp_path,monkeypatch):
    units=c.units();assert len(units)==32 and sum(u['action']=='new_train' for u in units)==16
    assert {u['arm'] for u in units if u['action']=='new_train'}=={'PM16-META-DOM','PM16-META-MIX'}
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError):c.load_data('HUST','test')


def test_all_32_replays_are_required_before_target(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    monkeypatch.setattr(c,'verify_source_seal',lambda:{})
    monkeypatch.setattr(evaluate,'verify_analysis_lock',lambda:{})
    with pytest.raises(RuntimeError):evaluate.verify_source_replay_seal()


def test_all_16_legacy_identities_use_authenticated_schema():
    bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json');auth=c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')
    reused=[u for u in c.units() if u['action']=='reuse'];assert len(reused)==16
    for unit in reused:
        a=auth[unit['name']];b=bindings[unit['name']]
        assert c.sha(b['evaluation_receipt_path'])==a['old_evaluation_receipt_sha256']
        receipt=c.read(b['evaluation_receipt_path'])
        evaluate.verify_reused_reference_identity(unit,a,receipt)


def test_full_report_32_unit_16_fit_ledger_and_source_episode_contract(tmp_path,monkeypatch):
    registered=c.units();monkeypatch.setattr(c,'units',lambda:registered)
    private=tmp_path/'private';public=tmp_path/'public';reports=tmp_path/'reports'
    for p in (private,public,reports):p.mkdir()
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'REPORT',reports)
    parameters={a:100709 if a=='PA16-QUERY' else 100525 for a in c.ARMS}
    initial={a+'/'+str(s):dict(initial_state_sha256='synthetic_init',parameters=parameters[a]) for a in c.ARMS for s in report.SEEDS}
    monkeypatch.setattr(c,'verify_lock',lambda:dict(initializations=initial))
    monkeypatch.setattr(report,'verify_analysis_lock',lambda:{})
    monkeypatch.setattr(report,'verify_source_replay_seal',lambda:{})
    for filename in ('SOURCE_SELECTIONS_SEALED.json','SOURCE_REPLAYS_SEALED.json'):c.write(public/filename,{'synthetic':True})
    c.write(reports/'EXPERIMENT_LOCK.json',{'synthetic':True})
    c.write(reports/'METADATA_REPAIR_RESUME_PREFLIGHT.json',{'failed_original_dispatches':15})
    c.write(reports/'EXECUTION_METADATA_LOCK_REPAIR.json',{'synthetic':True})
    monkeypatch.setattr(report,'label_cost_from_saved_steps',lambda *args:{'all_meta_risk_future_label_presentations':0})
    events=[]
    for i,u in enumerate(x for x in c.units() if x['action']=='new_train'):
        if i<15:
            events.extend([dict(event='START',unit=u['name'],pid=i+1,unix=1.),dict(event='EXIT',unit=u['name'],pid=i+1,unix=2.,receipt_COMPLETE=False)])
        events.extend([dict(event='START',unit=u['name'],pid=i+101,unix=3.),dict(event='EXIT',unit=u['name'],pid=i+101,unix=4.,receipt_COMPLETE=True)])
    c.write(private/'WORKER_EVENTS_source.json',events)
    refs={};target_counts=dict(zip(c.FOLDS,(44,48,142,103)));source_indices=[range(52),range(10,56),range(49),range(44)]
    risks=dict(zip(c.ARMS,(10.,9.,6.,7.)))
    for unit in c.units():
        value=risks[unit['arm']];metrics={name:value for name in report.METRICS}
        fit=dict(build=dict(initial_state_sha256='synthetic_init',parameters=parameters[unit['arm']]),successful_updates=2500,selected_update=1500,attempts=2500,amp_skips=0,recovery=dict(materialized=0),source_validation=dict(full=dict(point_MAPE=value)),training_seconds=1.,validation_seconds=1.,peak_gpu_allocated_bytes=1,peak_gpu_reserved_bytes=2)
        if unit['action']=='new_train':
            names=('meta_virtual_steps','physical_virtual_dispatches','uncertain_virtual_dispatches','meta_skipped_steps','functional_head_calls','encoder_forward_cuda_ms','base_head_forward_cuda_ms','base_backward_cuda_ms','meta_head_forward_backward_cuda_ms','training_main_forward_microbatches','training_auxiliary_forward_microbatches','main_future_label_presentations','main_anchor_label_presentations','auxiliary_future_label_presentations','auxiliary_anchor_label_presentations','meta_future_label_presentations','meta_anchor_label_presentations')
            fit.update({key:0 for key in names});fit.update(meta_virtual_steps=2490,physical_virtual_dispatches=2490,meta_skipped_steps=10,
                DOM_source_overlap_events=0,MIX_source_overlap_events=2000,timing_scope='synthetic_metadata',
                source_episode_counts={str(i):dict(A_batch_events=2000,B_batch_events=500,A_cells=500,B_cells=100,A_future_support=400,B_future_support=100,skipped_B_events=0) for i in range(9)},
                meta_diagnostics=[dict(update=100,auxiliary_cutoff=40,virtual_inner_steps=1,skipped=False,B_before=.2,B_after=.19,B_change=-.01,
                    g_A_norm=1.,g_B_norm=2.,g_A_dot_g_B=.5,g_A_g_B_cosine=.25,virtual_step_norm=.01,meta_to_base_gradient_norm=.2,
                    partition_supports={'DOM':{'A':100,'B':20},'MIX':{'A':100,'B':20}},DOM_source_overlap=[],MIX_source_overlap=['SYNTHETIC'])])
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
    c.write(private/'REUSE_BINDINGS.json',refs)
    result=report.generate()
    assert result['DOM_VS_MIX']['MAPE']['estimate']==1.
    assert c.read(public/'EXECUTION_STATUS.json')['new_successful_updates']==40000
    assert (public/'SOURCE_EPISODE_COUNTS.csv').exists() and (public/'META_EFFECT_DIAGNOSTICS.csv').exists()
    assert c.read(public/'EXECUTION_STATUS.json')['physical_virtual_dispatches']==39840
    assert c.read(public/'PRIMARY_COMPARISON.json')['resource_references']['all_references_met']


def test_meta_label_cost_includes_A_full_diagnostic_and_excludes_skips(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PRIVATE',tmp_path)
    unit={'name':'synthetic_cost'}
    c.write(tmp_path/'fits/synthetic_cost/steps/000001.json',dict(query_denominator=10,anchor_denominator=4,auxiliary_anchor_denominator=3,meta={'skipped':False}))
    c.write(tmp_path/'fits/synthetic_cost/steps/000002.json',dict(query_denominator=20,anchor_denominator=6,auxiliary_anchor_denominator=5,meta={'skipped':True}))
    fit=dict(attempts=2,successful_updates=2,meta_virtual_steps=1,meta_future_label_presentations=30,meta_anchor_label_presentations=10)
    result=report.label_cost_from_saved_steps(unit,fit)
    assert result['all_meta_risk_future_label_presentations']==40
    assert result['all_meta_risk_anchor_label_presentations']==14
    assert result['diagnostic_A_full_future_label_presentations']==10
    assert result['diagnostic_A_full_anchor_label_presentations']==4


def test_new_selected_source_replay_uses_only_one_predict_call(tmp_path,monkeypatch):
    registered=c.units();monkeypatch.setattr(c,'units',lambda:registered)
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
    def once(network,data):calls.append(unit['name']);return output,1
    monkeypatch.setattr(evaluate,'predict',once)
    result=evaluate.source_replay(unit)
    assert calls==[unit['name']] and result['status']=='COMPLETE'
    assert result['source_prediction_difference']['maximum_encoded_difference']==0
    assert result['target_arrays_read']==result['new_optimizer_updates']==0


