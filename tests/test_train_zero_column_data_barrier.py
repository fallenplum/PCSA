"""Synthetic-only identity and no-target barriers; no real test entrypoint call."""
import numpy as np
import pytest

from scripts.train_zero_column_repair import data,guard


def _locations(tmp_path,monkeypatch):
    for key,relative in (('PRIVATE','private'),('PUBLIC','public'),('OLD_PRIVATE','old-private'),
                         ('COND_PRIVATE','cond-private'),('OLD_REPORT','old-report'),('OLD_PUBLIC','old-public')):
        monkeypatch.setattr(data.c,key,tmp_path/relative)
    monkeypatch.setattr(data.c,'LOCK',tmp_path/'report'/'EXECUTION_LOCK.json')


def _frozen_plan():
    data.c.write(data.c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json',{
        'status':'FROZEN_BEFORE_INTERVENTION_AND_TRAINING','future_test_inputs_or_outcomes_used':False})
    data.c.write(data.c.LOCK,{'input_equivalence_sha256':data.c.sha(data.c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json')})


def test_test_input_refuses_unfrozen_or_changed_plan_before_any_decode(tmp_path,monkeypatch):
    _locations(tmp_path,monkeypatch)
    def forbidden(*args,**kwargs):pytest.fail('NPZ or test path reached before frozen reuse barrier')
    monkeypatch.setattr(data,'_test_path',forbidden)
    monkeypatch.setattr(data.c,'load_npz',forbidden)
    with pytest.raises(RuntimeError,match='FROZEN_REUSE_PLAN'):
        data.load_test_input('G1')
    _frozen_plan()
    data.c.write(data.c.PUBLIC/'OLD_NEW_INPUT_EQUIVALENCE.json',{'status':'changed'})
    with pytest.raises(RuntimeError,match='REUSE_PLAN_CHANGED'):
        data.load_test_input('G1')


def test_test_prefix_selects_only_five_observed_fields_and_frozen_guard(tmp_path,monkeypatch):
    _locations(tmp_path,monkeypatch);_frozen_plan()
    features=np.ones((2,882),dtype=np.float64);features[:,9]=0.
    artifact=guard.fit_guard(features,'G1')
    data.c.write(data.c.PRIVATE/'guards/G1.json',artifact)
    fakepath=tmp_path/'synthetic-existing-test.npz'
    monkeypatch.setattr(data,'_test_path',lambda split:fakepath)
    fields=('features','anchor','ids','sources','split_groups')
    archive=dict(features=features,anchor=np.asarray([.1,.2]),ids=np.asarray(['a','b']),
                 sources=np.asarray(['s','s']),split_groups=np.asarray(['g1','g2']))
    calls=[]
    def read_prefix(path,keys=None):
        assert path==fakepath and keys==fields
        calls.append(keys)
        # A target/mask decoder would fail rather than expose a future value.
        return {key:archive[key].copy() for key in keys}
    monkeypatch.setattr(data.c,'load_npz',read_prefix)
    pack=data.load_test_input('G1')
    assert calls==[fields]
    assert set(pack)==set(fields)|{'guard_zero_columns'}
    assert pack['guard_zero_columns'].tolist()==[9]
    assert np.array_equal(pack['features'],features)
    assert not {'target_encoded','target_mask','capacity_state','provenance'}&set(pack)
    with pytest.raises(RuntimeError,match='ALL_SELECTIONS_SEALED'):
        data.load_pack('G1','test')


def test_condition_test_identity_must_match_frozen_raw_manifest(tmp_path,monkeypatch):
    _locations(tmp_path,monkeypatch)
    cond=data.c.COND_PRIVATE/'splits/G1/manifest.json'
    data.c.write(cond,{'roles':{'test':{'sha256':'certified-condition-role'}}})
    data.c.write(data.c.COND_PRIVATE/'DATA_MANIFEST.json',{'splits':{'G1':{
        'path':'splits/G1/manifest.json','sha256':data.c.sha(cond)}}})
    # The sidecar is metadata, with synthetic bytes instead of any target array.
    oldtest=data.c.OLD_PRIVATE/'features/G1/test.npz';oldtest.parent.mkdir(parents=True)
    oldtest.write_bytes(b'no-array-decoding-in-identity-test')
    data.c.write(data.c.OLD_REPORT/'EXECUTION_LOCK.json',{})
    data.c.write(data.c.OLD_PUBLIC/'SELECTION_COMPLETE.json',{})
    data.c.write(oldtest.with_suffix('.identity.json'),{'identity':{
        'lock_sha256':data.c.sha(data.c.OLD_REPORT/'EXECUTION_LOCK.json'),
        'selection_sha256':data.c.sha(data.c.OLD_PUBLIC/'SELECTION_COMPLETE.json'),
        'old_role_sha256':'certified-condition-role'},'sha256':data.c.sha(oldtest)})
    monkeypatch.setattr(data,'old_manifest',lambda split:{'old_manifest_sha256':data.c.sha(cond)})
    assert data._test_path('G1')==oldtest
    monkeypatch.setattr(data,'old_manifest',lambda split:{'old_manifest_sha256':'different-historical-manifest'})
    with pytest.raises(RuntimeError,match='FROZEN_RAW_FEATURE_LINEAGE'):
        data._test_path('G1')
    with pytest.raises(RuntimeError,match='NEW_SPLIT_FORBIDDEN'):
        data._test_path('G3')
