"""Synthetic metadata/grids and mock predictors only; never existing research data."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import replay_kim_operation_final_checkpoints as replay


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def grid(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,prediction_Ah=np.full((24,20),2.345))


def synthetic_matrix(tmp_path,monkeypatch):
    repo,private,public,products=[tmp_path/x for x in ('repo','private','public','products')]
    monkeypatch.setattr(replay,'REPO',repo)
    identity={}
    for relative in ('scripts/kim_operation_baseline_core.py','scripts/kim_operation_training.py'):
        path=repo/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('# synthetic frozen identity only\n',encoding='utf-8')
        identity[relative]=replay.sha(path)
    cases=[]
    for i in range(72):
        uid=f'ARTIFICIAL{i:03d}'
        path=products/uid/'INPUTS.npz'
        path.parent.mkdir(parents=True)
        np.savez_compressed(path,q_history=np.full((1,5),3.2),q_mask=np.ones((1,5),bool),
            di=np.ones((1,10)),di_mask=np.ones((1,10),bool),
            past_plan=np.zeros((1,4),int),future_plan=np.zeros((1,20),int))
        cases.append(dict(uid=uid,group=f'G{i//3:02d}',first_category='L',order='LMFH',rep=i%3+1,
            fold=i//24,prefix_input_path=f'{uid}/INPUTS.npz',input_sha256=replay.sha(path),
            target_path=f'{uid}/TARGETS.npz',target_sha256='0'*64))
        # Deliberately no TARGETS file exists: a replay may not request one.
    dump(products/'CASES.json',cases)
    dump(products/'PRODUCTS_COMPLETION.json',{'status':'PASS'})
    units=replay.registered_units()
    lock=dict(identity=identity,cases=cases,product_root=str(products),units=units,
        cases_sha256=replay.sha(products/'CASES.json'),completion_sha256=replay.sha(products/'PRODUCTS_COMPLETION.json'))
    dump(private/'LOCK.json',lock)
    dump(public/'EXECUTION_LOCK.json',{'private_lock_sha256':replay.sha(private/'LOCK.json'),'units':units})
    receipt_hashes,grid_hashes={},{}
    for unit in units:
        name=unit['unit']
        directory=private/'units'/name
        final=directory/'fits/FINAL'
        final.mkdir(parents=True)
        held=[{k:c[k] for k in ('uid','group','first_category','fold','rep','order')}
              for c in cases if c['fold']==unit['fold']]
        dump(directory/'HELDOUT_CASES.json',held)
        grid(directory/'PREDICTIONS.npz')
        grid(final/'PREDICTIONS.npz')
        dump(final/'SCALER.json',{'synthetic':'not fitted'})
        model='MODEL.pt' if unit['family'] in ('MLP','GRU') else 'MODEL.joblib'
        (final/model).write_bytes(b'SYNTHETIC NEVER DESERIALIZE')
        fit=dict(family=unit['family'],information=unit['information'],seed=unit['seed'],
            fitting_cells=48,scaler_fits=1,shared_predictor_fit_attempts=1,
            completed_shared_predictor_fits=1,best_epoch=3,
            artifacts={f:replay.sha(final/f) for f in (model,'SCALER.json','PREDICTIONS.npz')})
        dump(final/'FIT_DONE.json',fit)
        artifacts={p.relative_to(directory).as_posix():replay.sha(p)
                   for p in directory.rglob('*') if p.is_file()}
        dump(directory/'DONE.json',dict(status='COMPLETE',unit_spec=unit,
            private_lock_sha256=replay.sha(private/'LOCK.json'),completed_shared_fits=unit['expected_fits'],
            heldout_target_decodes=0,artifacts=artifacts))
        receipt=dict(status='COMPLETE',unit_spec=unit,private_done_sha256=replay.sha(directory/'DONE.json'),
            predictions_sha256=replay.sha(directory/'PREDICTIONS.npz'))
        dump(public/'units'/(name+'.json'),receipt)
        receipt_hashes[name]=replay.sha(public/'units'/(name+'.json'))
        grid_hashes[name]=replay.sha(directory/'PREDICTIONS.npz')
    freeze=dict(status='ALL_36_GRIDS_FROZEN_NOT_SCORED',completed_final_units=36,completed_shared_fits=144,
        private_lock_sha256=replay.sha(private/'LOCK.json'),
        public_execution_lock_sha256=replay.sha(public/'EXECUTION_LOCK.json'),
        unit_receipt_sha256=receipt_hashes,grid_sha256=grid_hashes)
    dump(public/'PREDICTION_FREEZE.json',freeze)
    dump(public/'PUBLICATION_ATTESTATION.json',dict(schema='KIM_SOURCE_PREDICTION_PUBLICATION_V1',
        status='VERIFIED_BARRIER_PUBLICATION',remote_url=replay.REMOTE,branch=replay.BRANCH,
        barrier_commit='a'*40,verified_remote_head_at_barrier='a'*40,
        prediction_freeze_sha256=replay.sha(public/'PREDICTION_FREEZE.json'),
        execution_lock_sha256=replay.sha(public/'EXECUTION_LOCK.json')))
    return private,public,products


def forbid_targets(monkeypatch):
    original=Path.open
    def guarded(path,*args,**kwargs):
        if path.name.upper().startswith('TARGET'):
            pytest.fail('TARGETS must never be opened')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)


def test_all36_persisted_replay_control_flow_zero_targets_and_no_retry(tmp_path,monkeypatch):
    private,public,_=synthetic_matrix(tmp_path,monkeypatch)
    forbid_targets(monkeypatch)
    calls=[]
    monkeypatch.setattr(replay,'load_cached_inputs',lambda cases,root: ('synthetic cached inputs',len(cases)))
    def predictor(context,inputs):
        assert inputs[1]==24
        calls.append(context['unit']['family'])
        return np.full((24,20),2.345)
    monkeypatch.setattr(replay,'restore_predict',predictor)
    output=tmp_path/'anonymous_report.json'
    result=replay.run_replay(private,public,tmp_path/'replay_private',output)
    assert len(calls)==36 and sum(f in ('MLP','GRU') for f in calls)==24
    assert result['sklearn_predict_calls']==12 and result['exact_equal_units']==36
    assert result['maximum_absolute_difference']==0 and result['target_files_opened']==0
    assert result['scaler_fits']==result['shared_fits']==result['optimizer_updates']==0
    text=output.read_text(encoding='utf-8')
    assert 'ARTIFICIAL' not in text and str(tmp_path) not in text and 'prediction_Ah' not in text
    with pytest.raises(FileExistsError):
        replay.run_replay(private,public,tmp_path/'replay_private',output)
    assert len(calls)==36


def test_missing_barrier_blocks_before_inputs_or_models(tmp_path,monkeypatch):
    private,public,_=synthetic_matrix(tmp_path,monkeypatch)
    (public/'PUBLICATION_ATTESTATION.json').unlink()
    monkeypatch.setattr(replay,'restore_predict',lambda *args:pytest.fail('no model call before barrier'))
    monkeypatch.setattr(replay,'load_cached_inputs',lambda *args:pytest.fail('no input decoding before barrier'))
    with pytest.raises(FileNotFoundError):
        replay.run_replay(private,public,tmp_path/'replay',tmp_path/'public.json')
    assert not (tmp_path/'replay/CLAIM.json').exists()


def test_final_artifact_drift_blocks_all_model_calls(tmp_path,monkeypatch):
    private,public,_=synthetic_matrix(tmp_path,monkeypatch)
    (private/'units/U036/fits/FINAL/SCALER.json').write_text('{}',encoding='utf-8')
    monkeypatch.setattr(replay,'restore_predict',lambda *args:pytest.fail('must audit all36 before model calls'))
    with pytest.raises(ValueError,match='FINAL_ARTIFACT_HASH'):
        replay.run_replay(private,public,tmp_path/'replay',tmp_path/'public.json')


def test_load_cached_inputs_reads_only_held_INPUTS(tmp_path,monkeypatch):
    private,public,products=synthetic_matrix(tmp_path,monkeypatch)
    _,contexts,_=replay.audit_barrier(private,public)
    forbid_targets(monkeypatch)
    result=replay.load_cached_inputs(contexts[0]['held'],products)
    assert result.n_cells==24 and result.q_history.shape==(24,5)


def mock_scaler_and_inputs(tmp_path,monkeypatch,family):
    import kim_operation_baseline_core as core
    fitting_ids=[f'SYNTHETIC_TRAIN_{i}' for i in range(48)]
    membership=hashlib.sha256(json.dumps(sorted(fitting_ids),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    calls=[]
    scaler=SimpleNamespace(n_fit_cells_=48,fit_cell_ids_sha256_=membership,
        transform_static=lambda inputs,information:np.zeros((24,46),np.float32))
    def from_dict(cls,value):
        calls.append(value)
        return scaler
    monkeypatch.setattr(core.PrefixScaler,'from_dict',classmethod(from_dict))
    monkeypatch.setattr(core.PrefixScaler,'fit',classmethod(lambda *a,**k:pytest.fail('no scaler fit')))
    final=tmp_path/'unit/fits/FINAL'
    final.mkdir(parents=True)
    dump(final/'SCALER.json',{'PERSISTED_SCALER_ONLY':True})
    context=dict(unit=dict(family=family,information='HDI',seed=42),directory=tmp_path/'unit',
        fitting_ids=fitting_ids,selected_epoch=3)
    inputs=SimpleNamespace(q_history=np.full((24,5),3.2),future_plan=np.zeros((24,20),int))
    return core,context,inputs,calls


def test_neural_restores_saved_scaler_CPU_weights_only_and_double_unit_conversion(tmp_path,monkeypatch):
    import torch
    core,context,inputs,scaler_calls=mock_scaler_and_inputs(tmp_path,monkeypatch,'MLP')
    load_calls=[]
    def load(path,**kwargs):
        load_calls.append(kwargs)
        return dict(family='MLP',seed=42,epoch=3,state_dict={'SYNTHETIC':1})
    monkeypatch.setattr(torch,'load',load)
    class FakeModel:
        def cpu(self):return self
        def eval(self):return self
        def load_state_dict(self,state,strict):assert strict and state=={'SYNTHETIC':1}
        def __call__(self,static,plan,anchor):
            assert static.dtype==torch.float32 and plan.dtype==torch.long and anchor.dtype==torch.float32
            return torch.full((24,20),.12345678,dtype=torch.float32)
    monkeypatch.setattr(core,'build_model',lambda *a,**k:FakeModel())
    result=replay.restore_predict(context,inputs)
    expected=np.full((24,20),np.float32(.12345678),dtype=np.float64)*3.2
    assert np.array_equal(result,expected) and scaler_calls==[{'PERSISTED_SCALER_ONLY':True}]
    assert load_calls==[{'map_location':'cpu','weights_only':True}]


@pytest.mark.parametrize('family',['RIDGE','ET'])
def test_sklearn_restores_saved_scaler_and_adds_anchor_once(tmp_path,monkeypatch,family):
    import joblib
    _,context,inputs,scaler_calls=mock_scaler_and_inputs(tmp_path,monkeypatch,family)
    class FakeEstimator:
        def predict(self,features):
            assert features.shape[0]==24*20
            return np.zeros(24*20)
        def fit(self,*args,**kwargs):pytest.fail('no estimator fit')
    monkeypatch.setattr(joblib,'load',lambda path:FakeEstimator())
    result=replay.restore_predict(context,inputs)
    assert np.array_equal(result,np.full((24,20),3.2)) and len(scaler_calls)==1


def test_tolerance_is_fixed_and_target_paths_are_refused(tmp_path):
    reference=np.zeros((24,20))
    assert replay.compare(reference+1e-11,reference)['passed'] is True
    assert replay.compare(reference+1e-6,reference)['passed'] is False
    with pytest.raises(ValueError,match='TARGET_FILE_ACCESS'):
        replay.safe(tmp_path,'ANY/TARGETS.npz')


def test_failed_comparison_records_actual_successful_predictor_call_without_retry(tmp_path,monkeypatch):
    context=dict(unit=dict(unit='U001',family='RIDGE'),directory=tmp_path/'synthetic_unit',
        held=[],artifacts={},done_sha256='0'*64,receipt_sha256='0'*64)
    monkeypatch.setattr(replay,'audit_barrier',lambda *a:(tmp_path,[context],{}))
    monkeypatch.setattr(replay,'load_cached_inputs',lambda *a:None)
    monkeypatch.setattr(replay,'restore_predict',lambda *a:np.full((24,20),3.0))
    monkeypatch.setattr(replay,'load_grid',lambda *a:np.full((24,20),2.0))
    root=tmp_path/'private_replay'
    with pytest.raises(ValueError,match='TOLERANCE_MISMATCH'):
        replay.run_replay(tmp_path,tmp_path,root,tmp_path/'public.json')
    failure=replay.read(root/'FAILURE.json')
    assert failure['successful_predictor_calls']==1 and failure['persisted_restore_function_attempts']==1
    assert failure['unit']=='U001' and failure['stage']=='COMPARE_BOTH_FROZEN_GRIDS'
    assert failure['saved_replay_receipts']==1 and not (tmp_path/'public.json').exists()
