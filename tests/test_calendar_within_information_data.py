"""Artificial-only OOF feature/label boundaries. No real cache, fit or models."""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('calendar_info_data_test',ROOT/'scripts/autonomous_research_20261020/calendar_within_information_data.py')
d=importlib.util.module_from_spec(spec);sys.modules[spec.name]=d;spec.loader.exec_module(d)


def prefix(uid,condition=('T','50','24')):
    return d.old.PrefixRecord(uid,condition,'train',np.array([1.,.99,.98,.97]),np.array([0.,30.,60.,90.]),condition[0],float(condition[1]),float(condition[2]))


def source(n=10):
    prefixes=tuple(prefix(f'U{i:02d}') for i in range(n));aliases={p.uid:'G000' for p in prefixes}
    values={p.uid:np.arange(20,dtype=float)+i for i,p in enumerate(prefixes)}
    masks={p.uid:np.ones(20,bool) for p in prefixes}
    access=[];outer=d.old.BoundSource(Path('ARTIFICIAL_UNUSED'),{},set(values),{}, {},access)
    return d.BoundInformationSource(outer,prefixes,values,masks,aliases,d.make_folds(prefixes,aliases),{},access)


def test_folds_equal_preregistered_hash_recipe_and_not_input_order_or_future_support():
    s=source();members=[p.uid for p in s.prefixes]
    ordered=sorted(members,key=lambda uid:hashlib.sha256(('PCSA_CAL_WITHIN_INFO_20261021|'+uid).encode()).hexdigest())
    offset=int(hashlib.sha256(b'PCSA_CAL_WITHIN_INFO_20261021|COND|G000').hexdigest(),16)%5
    assert [s.uidfold[uid] for uid in ordered]==[(offset+i)%5 for i in range(10)]
    assert list(s.uidfold)==members and set(s.uidfold.values())==set(range(5))
    shuffled=tuple(reversed(s.prefixes));again=d.make_folds(shuffled,s.condition_alias_by_uid)
    assert again==s.uidfold and list(again)==list(reversed(members))
    # No target argument exists: the no-future prefix is assigned as a normal member.
    with pytest.raises(d.InformationDataError):d.make_folds((replace(s.prefixes[0],role='val'),),{members[0]:'G000'})


def test_fold_scaler_complete_complement_includes_no_future_prefix_and_ignores_held_poison():
    s=source();no_future=s.prefixes[0];fold=(s.uidfold[no_future.uid]+1)%5
    train=d.fold_training_prefixes(s,fold);a=d.fit_fold_scaler(train,s,fold=fold)
    assert no_future.uid in a.fitted_uids and a.base.fitted_prefixes==8
    before=a.to_dict()
    for p in s.prefixes:
        if s.uidfold[p.uid]==fold:
            s.feature_response_by_uid[p.uid][:]=1e100
            p.q_ratio[1:]=[1e80,1e80,1e80]
    assert d.fit_fold_scaler(train,s,fold=fold).to_dict()==before
    with pytest.raises(d.InformationDataError):d.fit_fold_scaler(train[:-1],s,fold=fold)
    with pytest.raises(d.InformationDataError):d.fit_fold_scaler(s.prefixes,s,fold=fold)
    with pytest.raises(d.InformationDataError):d.fit_fold_scaler(tuple(reversed(train)),s,fold=fold)


def test_response_masks_valid_zero_and_fold_missing_fill_scales_are_preserved():
    s=source();fold=0;train=d.fold_training_prefixes(s,fold)
    for p in s.prefixes:
        s.feature_mask_by_uid[p.uid][3]=False;s.feature_response_by_uid[p.uid][3]=np.nan
    p=train[0];s.feature_response_by_uid[p.uid][0]=0.  # true zero is an observed signed response.
    scaler=d.fit_fold_scaler(train,s,fold=fold)
    assert scaler.response_support[3]==0 and scaler.response_mean[3]==0 and scaler.response_std[3]==1
    h=d.context(p,scaler,'H',s);hr=d.context(p,scaler,'HR',s);start=scaler.base.dimension+len(scaler.condition_vocab)
    assert h.shape==hr.shape==(scaler.static_dimension,)
    assert np.array_equal(h[-20:],hr[-20:]) and hr[-20]==1 and hr[-17]==0
    assert np.array_equal(h[:start],hr[:start]) and np.array_equal(h[start:start+20],np.zeros(20))
    assert hr[start+3]==0 and hr[start]!=0  # zero observation has a nonzero standardized value.
    assert np.any(hr[start:start+20]!=h[start:start+20])


def test_unknown_type_and_condition_are_fold_train_only_and_saved_scaler_roundtrips():
    s=source();p=prefix('NEW',('UNSEEN','70','50'))
    s.prefixes=s.prefixes+(p,);s.condition_alias_by_uid[p.uid]='G001'
    s.feature_response_by_uid[p.uid]=np.zeros(20);s.feature_mask_by_uid[p.uid]=np.ones(20,bool)
    s.uidfold=d.make_folds(s.prefixes,s.condition_alias_by_uid);fold=s.uidfold[p.uid]
    scaler=d.fit_fold_scaler(d.fold_training_prefixes(s,fold),s,fold=fold)
    assert 'UNSEEN' not in scaler.base.cell_types and p.condition not in scaler.condition_vocab
    value=d.context(p,scaler,'HR',s)
    assert value[10]==1 and not value[scaler.base.dimension:scaler.base.dimension+len(scaler.condition_vocab)].any()
    restored=d.FoldScaler.from_dict(scaler.to_dict())
    assert np.array_equal(value,d.context(p,restored,'HR',s))
    bad=scaler.to_dict();bad['response_order'].reverse()
    with pytest.raises(d.InformationDataError):d.FoldScaler.from_dict(bad)


def test_query_is_pointwise_same_fixed_age_basis_not_a_query_set_statistic():
    s=source();p=s.prefixes[0];scaler=d.fit_fold_scaler(d.fold_training_prefixes(s,0),s,fold=0)
    one=d.query(p,[90],scaler,'HR',s);batch=d.query(p,[7305,90,0],scaler,'HR',s)
    grid=d.query(p,np.arange(7306),scaler,'HR',s)
    assert np.array_equal(one[0],batch[1]) and np.array_equal(one[0],grid[90])
    absolute_weeks=(90+90)/7;value=absolute_weeks/52
    assert one[0,-3:]==pytest.approx([value,np.sqrt(value),np.log1p(value)])
    for bad in ([1.5],[-1],[7306]):
        with pytest.raises(d.old.DataContractError):d.query(p,bad,scaler,'H',s)
    with pytest.raises(d.InformationDataError):d.context(replace(p,role='val'),scaler,'H',s)
    with pytest.raises(d.InformationDataError):d.context(replace(p,uid='UNREGISTERED'),scaler,'HR',s)
    with pytest.raises(d.InformationDataError):d.context(p,scaler,'UNKNOWN',s)


def test_response_object_only_decodes_twenty_prefix_values_not_raw_ah_or_identity(monkeypatch):
    raw=json.dumps(dict(uid='NOT_TO_DECODE',selection={'RAW_AH_POISON':[987654321]},responses={k:[0.,1.,None,-1.] for k in d.RESPONSE_ORDER})).encode()
    real=json.loads
    def guarded(data,*a,**kw):
        b=data.encode() if isinstance(data,str) else data
        if b==b'"NOT_TO_DECODE"' or b'987654321' in b:raise AssertionError('non-response decoded')
        return real(data,*a,**kw)
    monkeypatch.setattr(d.json,'loads',guarded)
    value,mask=d.parse_response_only(raw)
    assert value.tolist()==[0,1,0,-1]*5 and mask.tolist()==[True,True,False,True]*5


@pytest.mark.parametrize('bad',[{'d02':[1,2,3,4]}, {k:[1,2,3,True] for k in d.RESPONSE_ORDER}, {k:[1,2,3,float('nan')] for k in d.RESPONSE_ORDER}])
def test_response_schema_does_not_silently_expand_or_fabricate_masks(bad):
    with pytest.raises(d.InformationDataError):d.parse_response_only(json.dumps({'responses':bad}).encode())


def mock_targets(monkeypatch):
    calls=[]
    def loader(outer,prefixes):
        calls.append(tuple(p.uid for p in prefixes))
        outer.access_log.extend(dict(uid=p.uid,role='train',decoded_artifact='TARGETS.json') for p in prefixes)
        return {p.uid:d.old.TargetRecord(p.uid,np.array([1]),np.array([.96]),np.array([True]),'source_supervised_fitting') for p in prefixes}
    monkeypatch.setattr(d.old,'load_train_targets',loader)
    return calls


def test_training_labels_refuse_held_or_partial_cohort_before_loading(monkeypatch):
    s=source();calls=mock_targets(monkeypatch);train=d.fold_training_prefixes(s,2);uids=[p.uid for p in train]
    out=d.target_loader_for_training(s,2,list(reversed(uids)))
    assert calls==[tuple(uids)] and set(out)==set(uids)  # caller set order cannot reorder targets.
    for bad in (uids[:-1],[p.uid for p in s.prefixes],uids+[uids[0]]):
        with pytest.raises(d.InformationDataError):d.target_loader_for_training(s,2,bad)
    assert len(calls)==1 and not set(calls[0]) & {p.uid for p in s.prefixes if s.uidfold[p.uid]==2}


def token(s,phase='P0'):
    units=d.expected_phase_units(phase)
    return dict(status='ALL_PHASE_PREDICTIONS_FROZEN',phase=phase,completed_folds=list(range(5)),cohort_sha256=s.cohort_sha256,
                receipt_sha256={k:'a'*64 for k in units},prediction_pack_sha256={k:'b'*64 for k in units})


def test_scoring_labels_wait_for_exact_phase_barrier_and_have_explicit_new_purpose(monkeypatch):
    s=source();calls=mock_targets(monkeypatch)
    for invalid in (None,{},dict(token(s),status='PARTIAL'),dict(token(s),completed_folds=[0,1]),dict(token(s),cohort_sha256='0'*64)):
        with pytest.raises(d.InformationDataError):d.load_scoring_targets(s,invalid)
    assert not calls
    bad=token(s);bad['receipt_sha256'].pop(next(iter(bad['receipt_sha256'])))
    with pytest.raises(d.InformationDataError):d.load_scoring_targets(s,bad)
    out=d.load_scoring_targets(s,token(s));assert len(calls)==1 and len(calls[0])==10
    assert all(v.purpose=='source_internal_OOF_scoring_after_phase_prediction_barrier' for v in out.values())
    assert len(d.expected_phase_units('P0'))==30 and len(d.expected_phase_units('P1'))==10
    d.load_scoring_targets(s,token(s,'P1'));assert len(calls)==2
    assert s.access_log[-1]['runner_publication_not_verified_by_this_helper']


def test_shared_arm_init_and_shuffle_seeds_use_the_fixed_fold_offsets():
    assert d.initialization_seed(42,3)==42+100003*4
    assert d.shuffle_seed(3407,4)==3407+200003*5
    with pytest.raises(d.InformationDataError):d.initialization_seed(2024,0)
    with pytest.raises(d.InformationDataError):d.shuffle_seed(42,5)


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((json.dumps(value)+'\n').encode())


def fake_bound_files(tmp_path,monkeypatch):
    # Metadata fixture includes exactly 245 opaque artifacts; none is real research data.
    private=tmp_path/'qualified';public=tmp_path/'public';oldroot=tmp_path/'old';private.mkdir();public.mkdir();oldroot.mkdir()
    registry={};artifacts={};prefixes=[]
    for i in range(5):
        uid=f'A{i}';prefixes.append(prefix(uid));registry[uid]=dict(role='train',condition_index=0,metadata=dict(Cell_type='T',SOC='50',Temperature='24'))
        dump(oldroot/uid/'INPUT.json',dict(prefix_eligible=True,fixed_prefix_rows=4,history_capacity_mask=[True]*4,capacity_history_ratio=[1.,.99,.98,.97],history_elapsed_days=[0,30,60,90],anchor_ratio=.97))
        (oldroot/uid/'TARGETS.json').write_bytes(b'FUTURE_LABEL_POISON_DO_NOT_DECODE')
        artifacts[uid]={'INPUT.json':d.old.sha(oldroot/uid/'INPUT.json')}
        dump(private/uid/'SELECTED_SLOTS.json',dict(selection={'RAW_AH_POISON':[99999999]},responses={k:[0.,1.,2.,3.] for k in d.RESPONSE_ORDER}))
    registry['VAL']=dict(role='val');registry['SEALED']=dict(role='test');registry['PENDING']=dict(role='pending')
    source=d.old.BoundSource(oldroot,registry,set(artifacts),artifacts,dict(synthetic_source_binding=True),[])
    dump(private/'LOCK.json',dict(source_binding=source.source_binding))
    for i in range(239): (private/f'opaque_{i}.bin').write_bytes(b'not_json_never_decode')
    manifest={p.relative_to(private).as_posix():d.old.sha(p) for p in private.rglob('*') if p.is_file()}
    assert len(manifest)==245
    dump(private/'ARTIFACTS.json',manifest)
    dump(public/'EXECUTION_LOCK.json',dict(private_lock_sha256=d.old.sha(private/'LOCK.json'),source_binding=source.source_binding))
    locksha=d.old.sha(public/'EXECUTION_LOCK.json')
    dump(public/'QUALIFICATION.json',dict(status='COMPLETE_TRAIN_FIXED_PREFIX_PROVIDED_RPT_INTERFACE_NO_TRAINING',lock_sha256=locksha,cells_completed=5,
          private_artifacts_sha256=d.old.sha(private/'ARTIFACTS.json'),source_binding=source.source_binding))
    resultsha=d.old.sha(public/'QUALIFICATION.json')
    dump(private/'DONE.json',dict(status='COMPLETE_TRAIN_FIXED_PREFIX_PROVIDED_RPT_INTERFACE_NO_TRAINING',qualification_sha256=resultsha,artifact_manifest_sha256=d.old.sha(private/'ARTIFACTS.json')))
    dump(public/'DELIVERY_VERIFICATION.json',dict(status='PASS_METADATA_AND_OPAQUE_HASH_ONLY',checks_passed=73,checks={str(i):True for i in range(73)},
        expected_public_lock_sha256=locksha,qualification_sha256=resultsha,artifact_manifest_sha256=d.old.sha(private/'ARTIFACTS.json'),private_done_sha256=d.old.sha(private/'DONE.json'),new_manifest_artifacts=245))
    monkeypatch.setattr(d,'EXPECTED_CELLS',5);monkeypatch.setattr(d,'EXPECTED_LOCK_SHA',locksha)
    monkeypatch.setattr(d,'EXPECTED_QUALIFICATION_SHA',resultsha);monkeypatch.setattr(d,'EXPECTED_VERIFICATION_SHA',d.old.sha(public/'DELIVERY_VERIFICATION.json'))
    monkeypatch.setattr(d.old,'bind_source',lambda:source)
    return source,private,public


def test_feature_prepare_only_inputs_and_responses_no_future_targets_and_future_poison_is_irrelevant(tmp_path,monkeypatch):
    outer,private,public=fake_bound_files(tmp_path,monkeypatch)
    real=json.loads
    def guard(raw,*a,**kw):
        b=raw.encode() if isinstance(raw,str) else raw
        if b'RAW_AH_POISON' in b or b'FUTURE_LABEL_POISON' in b:raise AssertionError('non-whitelisted payload decoded')
        return real(raw,*a,**kw)
    monkeypatch.setattr(d.json,'loads',guard)
    s=d.build_source_features(private,public)
    assert [p.uid for p in s.prefixes]==list(outer.artifacts)
    assert s.qualification_binding['response_object_decodes']==5 and s.qualification_binding['response_scalar_slots_materialized']==100
    assert s.qualification_binding['selected_slot_raw_Ah_numeric_decodes']==s.qualification_binding['TARGETS_decodes_in_feature_preparation']==0
    assert not any(x['decoded_artifact']=='TARGETS.json' for x in s.access_log)
    before={p.uid:s.feature_response_by_uid[p.uid].copy() for p in s.prefixes}
    for uid in outer.artifacts:(outer.private_root/uid/'TARGETS.json').write_bytes(b'ANOTHER_POISON_FUTURE_COORDINATE_OR_CAPACITY')
    after=d.build_source_features(private,public)
    assert all(np.array_equal(before[uid],after.feature_response_by_uid[uid]) for uid in before)
    assert 'VAL' not in before and 'SEALED' not in before and 'PENDING' not in before


def test_qualified_response_bytes_changed_fail_closed_before_prefix_or_response_value_decode(tmp_path,monkeypatch):
    outer,private,public=fake_bound_files(tmp_path,monkeypatch)
    (private/'A0/SELECTED_SLOTS.json').write_bytes(b'CHANGED')
    monkeypatch.setattr(d.old,'load_prefixes',lambda *a:pytest.fail('prefix decoded before metadata binding passed'))
    with pytest.raises(d.InformationDataError,match='ARTIFACT_CHANGED'):d.build_source_features(private,public)
