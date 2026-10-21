"""Artificial runner guards and file workflows. No real data/model/optimizer calls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('calendar_info_execution_test',ROOT/'scripts/autonomous_research_20261020/run_calendar_within_information_oof.py')
r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)


def fake_source():
    prefixes=tuple(r.data.old.PrefixRecord(f'U{i:03d}',('T','50','24'),'train',np.array([1.,.99,.98,.97]),np.array([0.,30.,60.,90.]),'T',50.,24.) for i in range(120))
    access=[];outer=r.data.old.BoundSource(Path('NO_REAL_DATA'),{},set(),{}, {},access)
    return r.data.BoundInformationSource(outer,prefixes,{p.uid:np.arange(20,dtype=float)+i for i,p in enumerate(prefixes)},
        {p.uid:np.ones(20,bool) for p in prefixes},{p.uid:'G000' for p in prefixes},
        {p.uid:i%5 for i,p in enumerate(prefixes)},{'synthetic':True},access)


def signature(kind,arm,seed,fold,scaler):
    base=dict(kind=kind,initial_state_sha256='c'*64,parameter_count=3,static_dimension=scaler.static_dimension,input_dimension=scaler.static_dimension+3)
    if kind=='MLP':base.update(actual_initialization_seed=r.data.initialization_seed(seed,fold),actual_shuffle_seed=r.data.shuffle_seed(seed,fold))
    return base


def setup(tmp_path,monkeypatch):
    source=fake_source();private=tmp_path/'private';public=tmp_path/'public'
    monkeypatch.setattr(r,'locations',lambda *a:None)
    monkeypatch.setattr(r,'reviewed_commit',lambda:'a'*40)
    monkeypatch.setattr(r,'runtime',lambda:r.ENVIRONMENT.copy())
    monkeypatch.setattr(r,'threads',lambda:[dict(internal_api='fake_cpu',prefix='fake',num_threads=1)])
    monkeypatch.setattr(r,'identity',lambda:{'artificial_code':'b'*64})
    monkeypatch.setattr(r.data,'build_source_features',lambda:source)
    monkeypatch.setattr(r.models,'initialization_signature',signature)
    calls=dict(fake_fit=0,fake_predict=0,fake_restore=0,targets=[],publication=0,checkpoint_writes=0)
    def publication(commit,paths):
        calls['publication']+=1
        return dict(status='PASS_ARTIFICIAL_PUBLICATION',published_commit=commit)
    monkeypatch.setattr(r,'verify_publication',publication)
    def no_optimizer(*a,**kw):raise AssertionError('real optimizer construction forbidden')
    monkeypatch.setattr(r.torch.optim,'AdamW',no_optimizer)
    def saved(payload,path):
        calls['checkpoint_writes']+=1;Path(path).write_bytes(b'ARTIFICIAL_CHECKPOINT_NO_TENSORS')
    monkeypatch.setattr(r.torch,'save',saved)
    def targets(source,fold,uids):
        required=r.data.fold_training_prefixes(source,fold)
        assert list(uids)==[p.uid for p in required]
        calls['targets'].append((fold,tuple(uids)))
        source.access_log.extend(dict(uid=uid,role='train',decoded_artifact='TARGETS.json') for uid in uids)
        return {p.uid:r.data.old.TargetRecord(p.uid,np.array([1]),np.array([.96]),np.array([True]),'source_supervised_fitting') for p in required}
    monkeypatch.setattr(r.data,'target_loader_for_training',targets)
    def fit(kind,arm,seed,fold,train,targets,scaler,source,mean_state=None,callback=None):
        calls['fake_fit']+=1
        assert set(targets)=={p.uid for p in train}
        counts=dict(fit_attempts=1,fits_completed=1,completed_updates=0,optimizer_step_attempts=0)
        history=[];initial=signature(kind,arm,seed,fold,scaler)
        if kind=='MLP':
            counts.update(completed_epochs=100,validation_evaluations=0,heldout_label_accesses=0)
            history=[dict(epoch=i+1,shuffle_order_sha256=f'{i:064x}') for i in range(100)]
            callback(dict(event='epoch_checkpoint',consumption=counts,last_checkpoint={'artificial':True}))
        return SimpleNamespace(consumption=counts,history=history,config={'initialization_signature':initial},state={'initialization':dict(initial)})
    monkeypatch.setattr(r.models,'fit_model',fit)
    def save(model,path,scaler_sha256=None):
        path.mkdir(parents=True);(path/'MODEL.mock').write_bytes(b'NO_REAL_WEIGHTS')
    monkeypatch.setattr(r.models,'save_model',save)
    def restore(path):calls['fake_restore']+=1;return SimpleNamespace(restored_artificial=True)
    monkeypatch.setattr(r.models,'load_model',restore)
    def predict(model,prefixes,scaler,source):
        calls['fake_predict']+=1
        return np.repeat(np.array([p.q_ratio[-1] for p in prefixes])[:,None],7306,axis=1)
    monkeypatch.setattr(r.models,'predict_grid',predict)
    return source,private,public,calls


def prepared(tmp_path,monkeypatch):
    values=setup(tmp_path,monkeypatch);source,private,public,calls=values
    r.prepare(private,public)
    return (*values,r.sha(public/'EXECUTION_LOCK.json'))


def test_exact_forty_unit_matrix_and_phase_order_match_data_barrier_contract():
    assert len(r.units())==40 and len(r.units('P0'))==30 and len(r.units('P1'))==10
    assert {u['unit_id'] for u in r.units('P0')}==r.data.expected_phase_units('P0')
    assert {u['unit_id'] for u in r.units('P1')}==r.data.expected_phase_units('P1')
    for fold in range(5):
        assert len([u for u in r.units() if u['fold']==fold])==8
    with pytest.raises(RuntimeError):r.spec('UNREGISTERED')


def test_prepare_uses_no_targets_or_fit_and_keeps_all_source_prefixes(tmp_path,monkeypatch):
    source,private,public,calls=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(r.data,'target_loader_for_training',lambda *a:pytest.fail('prepare target access'))
    result=r.prepare(private,public);lock=r.read(public/'EXECUTION_LOCK.json')
    assert result['source_prefixes']==120 and result['target_decodes']==result['parameter_fits']==0
    assert calls['fake_fit']==calls['fake_predict']==calls['fake_restore']==calls['publication']==0
    assert lock['budget']['P0_fits']==30 and lock['budget']['conditional_P1_fits']==10
    for fold in range(5):
        scaler=r.read(private/f'fold{fold}_scaler.json')
        assert len(scaler['fitted_uids'])==96 and r.data.FoldScaler.from_dict(scaler).heldout_fold==fold
        assert lock['initialization_signatures'][f'fold{fold}__MLP_H__seed42']==lock['initialization_signatures'][f'fold{fold}__MLP_HR__seed42']
    assert 'U000' not in (public/'EXECUTION_LOCK.json').read_text()
    assert b'\r\n' not in (public/'EXECUTION_LOCK.json').read_bytes()
    with pytest.raises(RuntimeError,match='FRESH'):r.prepare(private,public)


def test_publication_checks_raw_lf_and_explicit_repository_ref_without_network(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'ROOT',tmp_path);path=tmp_path/'published.json';path.write_bytes(b'{"x":1}\n')
    calls=[]
    def git(*args):
        calls.append(args)
        if args[0]=='show':return b'{"x":1}\n'
        if args[0]=='ls-remote':return ('b'*40+'\t'+r.REF+'\n').encode()
        if args[0]=='merge-base':return b''
        raise AssertionError(args)
    monkeypatch.setattr(r,'git',git)
    result=r.verify_publication('a'*40,[path])
    assert result['repository']=='https://github.com/fallenplum/PCSA.git' and result['remote_head']=='b'*40
    assert ('ls-remote',r.REMOTE,r.REF) in calls
    assert ('merge-base','--is-ancestor','a'*40,'b'*40) in calls
    path.write_bytes(b'{"x":1}\r\n')
    with pytest.raises(RuntimeError,match='RAW_BYTES_CHANGED'):r.verify_publication('a'*40,[path])


def test_fake_final_unit_only_nonheld_targets_checkpoint_restore_and_no_retry(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch)
    uid='fold2__MLP_HR__seed42'
    out=r.train_one(uid,locksha,'a'*40,private_root=private,public_root=public)
    assert out['status']=='COMPLETE' and out['held_prefix_cells']==24 and out['train_prefix_cells']==96
    assert calls['fake_fit']==calls['fake_restore']==calls['checkpoint_writes']==1 and calls['fake_predict']==2
    assert (private/uid/'training_checkpoint.pt').is_file()
    assert all(source.uidfold[x]!=2 for x in calls['targets'][0][1])
    r.train_one(uid,locksha,'a'*40,private_root=private,public_root=public)
    assert calls['fake_fit']==1  # complete state is verified, never fitted again.
    (private/uid/'model/MODEL.mock').write_bytes(b'MUTATED')
    with pytest.raises(RuntimeError,match='ARTIFACT_CHANGED'):r.checked_receipt(uid,locksha,private,public)


def test_fit_failure_and_interrupted_directory_cannot_restart_or_leak_error_text(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch)
    def failed(*a,**kw):calls['fake_fit']+=1;raise RuntimeError('PRIVATE_ERROR_LOCATOR_DO_NOT_PUBLISH')
    monkeypatch.setattr(r.models,'fit_model',failed);uid='fold0__RIDGE_H'
    with pytest.raises(RuntimeError,match='PRIVATE_ERROR_LOCATOR'):r.train_one(uid,locksha,'a'*40,private_root=private,public_root=public)
    assert 'PRIVATE_ERROR_LOCATOR' in (private/uid/'FAILURE.json').read_text()
    assert 'PRIVATE_ERROR_LOCATOR' not in (public/uid/'receipt.json').read_text()
    assert r.read(public/uid/'receipt.json')['status']=='FAILED_NO_RETRY'
    with pytest.raises(RuntimeError,match='NO_RETRY'):r.train_one(uid,locksha,'a'*40,private_root=private,public_root=public)
    other='fold1__RIDGE_H';(private/other).mkdir()
    with pytest.raises(RuntimeError,match='INTERRUPTED'):r.train_one(other,locksha,'a'*40,private_root=private,public_root=public)
    assert calls['fake_fit']==1


def test_p1_gate_failure_stops_before_directory_target_or_fit(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch)
    monkeypatch.setattr(r,'checked_barrier',lambda *a: {'status':'ARTIFICIAL'})
    monkeypatch.setattr(r,'checked_scoring',lambda *a:{'evaluation':{'gate':{'passed':False}}})
    uid='fold0__MLP_HR__seed3407'
    with pytest.raises(RuntimeError,match='P0_GATE_FAILED'):r.train_one(uid,locksha,'a'*40,'b'*40,private,public)
    assert calls['fake_fit']==0 and not calls['targets'] and not(private/uid).exists()


def test_training_held_label_leak_guard_and_postfit_initialization_identity(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch)
    def leak(source,fold,uids):
        source.access_log.append(dict(decoded_artifact='TARGETS.json',uid=next(p.uid for p in source.prefixes if source.uidfold[p.uid]==fold)))
        return {}
    monkeypatch.setattr(r.data,'target_loader_for_training',leak)
    with pytest.raises(RuntimeError,match='HELD_LABEL_ACCESS'):r.train_one('fold0__RIDGE_H',locksha,'a'*40,private_root=private,public_root=public)
    assert calls['fake_fit']==0


def test_wrong_actual_initialization_is_rejected_before_serializing_model(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch);normal=r.models.fit_model
    def changed(*a,**kw):
        value=normal(*a,**kw);value.state['initialization']['initial_state_sha256']='f'*64;return value
    monkeypatch.setattr(r.models,'fit_model',changed);uid='fold0__MLP_H__seed42'
    with pytest.raises(RuntimeError,match='ACTUAL_NEURAL_INITIAL'):r.train_one(uid,locksha,'a'*40,private_root=private,public_root=public)
    assert calls['fake_fit']==1 and not(private/uid/'model').exists() and calls['fake_predict']==0


def test_receipt_cannot_relax_restore_tolerance_even_if_hashes_rebound(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch);uid='fold0__RIDGE_H'
    r.train_one(uid,locksha,'a'*40,private_root=private,public_root=public)
    restore=r.read(private/uid/'RESTORATION.json');restore['tolerance']=100.;r.write(private/uid/'RESTORATION.json',restore)
    r.write(private/uid/'ARTIFACTS.json',r.manifest(private/uid))
    receipt=r.read(public/uid/'receipt.json');receipt['private_manifest_sha256']=r.sha(private/uid/'ARTIFACTS.json');receipt['checkpoint_restoration_tolerance']=100.
    r.write(public/uid/'receipt.json',receipt)
    with pytest.raises(RuntimeError,match='RESTORATION_FAILED'):r.checked_receipt(uid,locksha,private,public)


def make_phase_grids(source,private,public,phase='P0'):
    receipts={}
    for unit in r.units(phase):
        name=unit['unit_id'];fold=unit['fold'];held=[p for p in source.prefixes if source.uidfold[p.uid]==fold]
        directory=private/name;directory.mkdir(parents=True)
        anchors=np.array([p.q_ratio[-1] for p in held])
        np.savez_compressed(directory/'prefix_grid_predictions.npz',prediction=np.repeat(anchors[:,None],7306,axis=1),
            uids=np.array([p.uid for p in held]),grid_days=np.arange(7306),anchors=anchors,fold=np.full(len(held),fold))
        if unit['kind']=='MLP':r.write(directory/'HISTORY.json',[dict(shuffle_order_sha256=f'{i:064x}') for i in range(100)])
        receipts[name]=dict(unit=unit,prediction_pack_sha256=r.sha(directory/'prefix_grid_predictions.npz'))
        r.write(public/name/'receipt.json',receipts[name])
    return receipts


def test_phase_complete_requires_all_held_grids_unique_and_pair_shuffle_hashes(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch);receipts=make_phase_grids(source,private,public)
    monkeypatch.setattr(r,'checked_receipt',lambda uid,*a:receipts[uid])
    barrier=r.complete('P0',locksha,private_root=private,public_root=public)
    assert barrier['completed_parameter_fits']==30 and set(barrier['receipt_sha256'])==r.data.expected_phase_units('P0')
    assert barrier['completed_folds']==[0,1,2,3,4] and not calls['targets'] and calls['fake_fit']==calls['fake_predict']==0
    hist=private/'fold0__MLP_HR__seed42/HISTORY.json';value=r.read(hist);value[-1]['shuffle_order_sha256']='f'*64;r.write(hist,value)
    with pytest.raises(RuntimeError,match='TRAIN_ORDER_MISMATCH'):r.complete('P0',locksha,private_root=private,public_root=public)


def test_phase_grids_wrong_held_uid_cannot_pass_as_unique_oof_coverage(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch);make_phase_grids(source,private,public)
    path=private/'fold0__RIDGE_H/prefix_grid_predictions.npz'
    with np.load(path,allow_pickle=False) as pack:values={k:pack[k].copy() for k in pack.files}
    values['uids'][0]='U001';np.savez_compressed(path,**values)
    with pytest.raises(RuntimeError,match='COHORT_FOLD_GRID_CHANGED'):r.load_phase_grids('P0',source,private)
    assert not calls['targets'] and calls['fake_fit']==0


def test_score_cannot_open_targets_before_barrier_or_published_bytes(tmp_path,monkeypatch):
    source,private,public,calls,locksha=prepared(tmp_path,monkeypatch)
    monkeypatch.setattr(r.data,'load_scoring_targets',lambda *a:pytest.fail('targets before barrier/publication'))
    with pytest.raises(FileNotFoundError):r.score('P0',locksha,'a'*40,private_root=private,public_root=public)
    monkeypatch.setattr(r,'checked_barrier',lambda *a: {'status':'ARTIFICIAL'})
    def fail_publication(*a):raise RuntimeError('PUBLICATION_NOT_VERIFIED')
    monkeypatch.setattr(r,'verify_publication',fail_publication)
    with pytest.raises(RuntimeError,match='PUBLICATION_NOT'):r.score('P0',locksha,'a'*40,private_root=private,public_root=public)
    assert not(private/'P0/scoring').exists() and calls['fake_fit']==0
