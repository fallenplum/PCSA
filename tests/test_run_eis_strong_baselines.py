"""Controller guards with mocked fits; never consume a real or synthetic fit."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/autonomous_research_20261020/run_eis_strong_baselines.py'
spec=importlib.util.spec_from_file_location('eis_controller_test',path)
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)


def test_locked_budget_is_108_fits_24_units_not_hidden_search():
    units,manifest=c.plans()
    assert len(units)==24 and len(manifest)==108
    assert sum(x['role']=='inner' for x in manifest)==84
    for family,expected in [('RIDGE',42),('ET',30),('MLP',36)]:
        assert sum(u['expected_fits'] for u in units if u['family']==family)==expected
    assert len({u['uid'] for u in units})==24


def test_early_evaluation_is_stopped_before_claim_or_prediction(tmp_path,monkeypatch):
    private=tmp_path/'private';private.mkdir();public=tmp_path/'public';public.mkdir()
    units,_=c.plans()
    monkeypatch.setattr(c,'check_locations',lambda *args:None)
    monkeypatch.setattr(c,'bound_inputs',lambda *args:({},None,None,None,units))
    monkeypatch.setattr(c.t,'predict_model',lambda *args:pytest.fail('early OOF model call'))
    with pytest.raises(FileNotFoundError):
        c.evaluate(private,public)
    assert not (private/'EVALUATION_CLAIM.json').exists()
    assert not list(public.iterdir())


def test_out_of_order_unit_does_not_create_claim(tmp_path,monkeypatch):
    private=tmp_path/'private';private.mkdir();public=tmp_path/'public';public.mkdir()
    units,_=c.plans()
    monkeypatch.setattr(c,'check_locations',lambda *args:None)
    monkeypatch.setattr(c,'bound_inputs',lambda *args:({},None,None,None,units))
    with pytest.raises(ValueError,match='PREDECESSOR'):
        c.run_unit(private,public,1)
    assert not (private/units[1]['uid']).exists()


def test_one_unit_uses_only_nested_source_roles_and_does_not_predict_oof(tmp_path,monkeypatch):
    private=tmp_path/'private';private.mkdir();public=tmp_path/'public';public.mkdir()
    (private/'LOCK.json').write_text('{}')
    units,_=c.plans();folds=np.tile(np.arange(3),8);seen=[]
    monkeypatch.setattr(c,'check_locations',lambda *args:None)
    monkeypatch.setattr(c,'bound_inputs',lambda *args:({},None,None,folds,units))
    def fake_fit(unit,tag,param,fit_cells,val_cells,product,unit_root,fixed_epochs=None):
        assert set(fit_cells).isdisjoint(np.flatnonzero(folds==unit['fold']))
        if val_cells is not None:
            assert set(fit_cells).isdisjoint(val_cells)
            assert len(fit_cells)==len(val_cells)==8
        else:
            assert len(fit_cells)==16
        seen.append(tag)
        return dict(metadata=dict(validation_mae_mAh=param['alpha'] if val_cells else None,
                                  optimizer_updates=0),restoration_max_abs_mAh=0,scaler_sha256='ARTIFICIAL')
    monkeypatch.setattr(c,'one_fit',fake_fit)
    monkeypatch.setattr(c.t,'predict_model',lambda *args:pytest.fail('OOF before matrix complete'))
    result=c.run_unit(private,public,0)
    assert len(seen)==7 and seen[-1]=='FINAL' and result['OOF_predictions']==0
    assert result['selected_parameter']=={'alpha':.1}
    text=(public/'UNIT_00.json').read_text()
    assert str(private) not in text and 'fit_cells' not in text
    with pytest.raises(FileExistsError):
        c.run_unit(private,public,0)


def test_all_saved_scalers_and_checkpoints_bound_before_oof(tmp_path):
    private=tmp_path/'private';private.mkdir();public=tmp_path/'public';public.mkdir()
    (private/'LOCK.json').write_text('{}')
    units,_=c.plans();completed=[]
    for unit in units:
        directory=private/unit['uid'];directory.mkdir()
        tags=[f'C{i}_I{j}' for i in range(len(unit['parameters'])) for j in range(2)]+['FINAL']
        fits=[]
        for tag in tags:
            d=directory/tag;d.mkdir();(d/'MODEL').mkdir()
            (d/'SCALER.npz').write_bytes(b'ARTIFICIAL_SCALER')
            (d/'MODEL/MODEL.joblib').write_bytes(b'ARTIFICIAL_NOT_A_MODEL')
            c.dump(d/'MODEL/MODEL_METADATA.json',{})
            manifest=dict(model_file='MODEL.joblib',model_sha256=c.sha(d/'MODEL/MODEL.joblib'),
                          metadata_sha256=c.sha(d/'MODEL/MODEL_METADATA.json'))
            c.dump(d/'MODEL/MODEL_MANIFEST.json',manifest)
            fit=dict(tag=tag,status='COMPLETE',scaler_sha256=c.sha(d/'SCALER.npz'),checkpoint=manifest,metadata={})
            c.dump(d/'DONE.json',fit);fits.append(fit)
        receipt=dict(unit=unit,completed_fits=len(tags),fits=fits)
        c.dump(directory/'DONE.json',receipt);completed.append(receipt)
        c.dump(public/f"UNIT_{unit['index']:02d}.json",dict(private_unit_receipt_sha256=c.sha(directory/'DONE.json'),
                                                        private_lock_sha256=c.sha(private/'LOCK.json')))
    assert c.verify_artifacts(private,public,units,completed)['fits']==108
    (private/units[-1]['uid']/'FINAL/SCALER.npz').write_bytes(b'CHANGED')
    with pytest.raises(ValueError,match='SCALER'):
        c.verify_artifacts(private,public,units,completed)


def test_runtime_and_initialization_drift_stop_before_a_fit():
    initial={str(seed):c.t.state_dict_sha256(c.t.make_mlp(683,seed)) for seed in (42,3407)}
    lock=dict(environment=c.environment(),initial_MLP_sha256=initial)
    c.verify_runtime(lock)
    lock['environment']=dict(lock['environment'],torch='OTHER_VERSION')
    with pytest.raises(ValueError,match='RUNTIME'):
        c.verify_runtime(lock)
    lock['environment']=c.environment();lock['initial_MLP_sha256']={'42':'CHANGED'}
    with pytest.raises(ValueError,match='INITIAL_STATE'):
        c.verify_runtime(lock)
