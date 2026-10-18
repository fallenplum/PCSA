"""Meaningful C-v1 observation, mask, role and source-statistic contracts."""
from __future__ import annotations
import copy
import json
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hcld_data import (DataContractBlocked, apply_source_scaler, fit_source_scaler,
    prefix_digest, prefix_features, record_soh, resample_record, source_targets,
    verify_inner_barrier, require_c_contract, file_sha256)
from test_hcld_data import raw_fixture, registry_fixture
from hcld_data import RoleRegistry, EXPECTED_TASKS


def record(n=20):
    return {'time_in_s':np.arange(n,dtype=float),'voltage_in_V':np.linspace(3.,4.,n),
        'current_in_A':np.r_[np.ones(n//2),-np.ones(n-n//2)],
        'charge_capacity_in_Ah':np.linspace(0.,1.,n),
        'discharge_capacity_in_Ah':np.linspace(0.,1.,n)}


def test_time_resampling_preserves_A_V_Ah_and_exact_trace():
    source=record();out=resample_record(source,2.)
    assert out['point_valid'].all()
    for phase,capacity in enumerate(('charge_capacity_in_Ah','discharge_capacity_in_Ah')):
        for j in range(150):
            lo,hi=out['left'][phase,j],out['right'][phase,j];a=out['weight'][phase,j]
            expected=np.array([source[k][lo]*(1-a)+source[k][hi]*a for k in ('voltage_in_V','current_in_A',capacity)])
            np.testing.assert_allclose(out['RAW'][phase,:,j],expected,rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(out['RAW'][0,1],1.)
    np.testing.assert_allclose(out['RAW'][1,1],-1.)


def test_internal_nan_causes_common_VIQ_gap_not_zero_observation():
    source=record();source['voltage_in_V'][5]=np.nan
    out=resample_record(source,1.)
    assert not out['point_valid'][0].all()
    missing=~out['point_valid'][0]
    assert missing.any() and np.all(out['RAW'][0,:,missing]==0)
    assert np.all(out['left'][0,missing]==-1)
    assert np.isfinite(out['RAW']).all()


def test_rest_or_opposite_phase_is_not_bridged():
    source=record();source['current_in_A'][4:6]=0.
    out=resample_record(source,1.)
    between=(out['grid_time'][0]>3)&(out['grid_time'][0]<6)
    assert between.any() and not out['point_valid'][0,between].any()
    assert out['point_valid'][1].all()


def test_large_time_gap_is_not_interpolated():
    source=record();source['time_in_s'][5:]+=1000.
    out=resample_record(source,1.)
    middle=(out['grid_time'][0]>4)&(out['grid_time'][0]<1005)
    assert middle.any() and not out['point_valid'][0,middle].any()


def test_duplicate_time_has_no_nonfinite_division_or_sorting():
    source=record();source['time_in_s'][5]=source['time_in_s'][4]
    out=resample_record(source,1.)
    assert np.isfinite(out['RAW']).all()
    okay=out['point_valid'][0]
    left,right=out['left'][0,okay],out['right'][0,okay]
    assert not np.any((left==4)&(right==5))


def test_empty_phase_and_all_RAW_missing_do_not_delete_valid_SOH():
    raw=raw_fixture(100)
    for r in raw['cycle_data']:r['current_in_A']=[0.]*4
    out=prefix_features(raw)
    assert not out['point_valid'].any() and not out['RAW'].any()
    assert out['soh_real'].shape==(100,) and np.isfinite(out['soh_real']).all()


@pytest.mark.parametrize('bad',[np.nan,np.inf,-.1])
def test_invalid_Qd_is_not_silently_repaired(bad):
    raw=raw_fixture(100);raw['cycle_data'][99]['discharge_capacity_in_Ah'][2]=bad
    with pytest.raises(DataContractBlocked,match='INCOMPLETE_SOH100'):prefix_features(raw)


def test_no_upper_SOH_or_end_of_life_cohort_filter_and_legal_anchor():
    raw=raw_fixture(101)
    for r in raw['cycle_data'][:100]:r['discharge_capacity_in_Ah'][-1]=2.4
    raw['cycle_data'][100]['discharge_capacity_in_Ah'][-1]=1e8
    out=prefix_features(raw)
    np.testing.assert_allclose(out['soh_real'],2.)
    assert out['soh_encoded'][-1]==pytest.approx(6.)


def test_full_C_prefix_ignores_future_and_reacts_to_prefix():
    raw=raw_fixture(105);before=prefix_features(raw)
    deleted=copy.deepcopy(raw);deleted['cycle_data']=deleted['cycle_data'][:100]
    changed=copy.deepcopy(raw);changed['cycle_data'][100:]=[{'invalid':object()}]
    assert prefix_digest(before)==prefix_digest(prefix_features(deleted))==prefix_digest(prefix_features(changed))
    changed['cycle_data'][2]['voltage_in_V'][0]+=.1
    assert prefix_digest(before)!=prefix_digest(prefix_features(changed))


def test_source_only_scaler_is_frozen_for_val_and_uses_common_point_mask():
    a=prefix_features(raw_fixture(100));b=copy.deepcopy(a)
    b['soh_real']+=1.;b['soh_encoded']+=5.;b['RAW']*=10.
    scaler=fit_source_scaler([a],['train.pkl']);identity=json.dumps(scaler,sort_keys=True)
    transformed=apply_source_scaler(b,scaler)
    assert json.dumps(scaler,sort_keys=True)==identity
    np.testing.assert_array_equal(transformed['observed'],np.broadcast_to(transformed['point_valid'][:,:,None,:],(100,2,3,150)))
    assert transformed['z100']==b['soh_encoded'][-1]
    assert transformed['S'].mean()>1e5


def test_invalid_RAW_nan_is_masked_before_scaling():
    a=prefix_features(raw_fixture(100));scaler=fit_source_scaler([a],['train.pkl'])
    a['point_valid'][0,0,:]=False;a['RAW'][0,0,:,:]=np.nan
    out=apply_source_scaler(a,scaler)
    assert np.isfinite(out['RAW']).all() and not out['RAW'][0,0].any()


def test_source_targets_have_only_actual_records_and_no_tail():
    raw=raw_fixture(103);registry=RoleRegistry(registry_fixture())
    raw['cycle_data'][102]['discharge_capacity_in_Ah'][-1]=np.nan
    target=source_targets(raw,task=EXPECTED_TASKS[0],role='train',battery_id='train.pkl',registry=registry)
    assert target['mask'][:102].all() and not target['mask'][102:].any()
    assert not target['target'][103:].any()
    assert target['supplied_cycle_number'][2]=='11'
    assert target['retained_record_index'][2]==2
    assert target['supplied_record_start_seconds'][2]==10.
    assert not target['supplied_record'][103:].any()
    with pytest.raises(PermissionError,match='sealed'):
        source_targets(raw,task=EXPECTED_TASKS[0],role='inner',battery_id='inner.pkl',registry=registry)


def test_inner_barrier_missing_lock_fails_before_any_raw_loader(tmp_path):
    with pytest.raises(PermissionError,match='execution lock'):
        verify_inner_barrier(tmp_path,'a'*64)


def test_actual_package_01_binds_intended_C_v1():
    path=Path(__file__).resolve().parents[1]/'experiment_packages/hcld_v1'
    proposal=require_c_contract(path)
    assert proposal['data']['source_only_normalization'] is True


def toy_selection_barrier(path):
    (path/'configs').mkdir();(path/'report/hcld_v1').mkdir(parents=True)
    lock=path/'configs/HCLD_EXECUTION_LOCK.json';lock.write_text('{}')
    variants=('B_S','B_R','B_CAT','H_FIXED','H_ALIGN','H_FULL','B_BMF')
    entries=[]
    for task in EXPECTED_TASKS:
        for variant in variants:
            for seed in (42,2024):
                checkpoint=path/f'{task}_{variant}_{seed}.pt';checkpoint.write_bytes(b'fixed synthetic selected weight')
                entries.append(dict(task=task,variant=variant,seed=seed,selected_path=checkpoint.name,selected_sha256=file_sha256(checkpoint)))
    receipt=dict(status='PASS',selected_count=56,execution_lock_sha256=file_sha256(lock),cells=entries)
    barrier=path/'report/hcld_v1/ALL_SOURCE_SELECTIONS_COMPLETE.json'
    barrier.write_text(json.dumps(receipt))
    return lock,barrier,receipt


def test_inner_barrier_checks_every_selected_checkpoint_hash(tmp_path):
    lock,barrier,receipt=toy_selection_barrier(tmp_path)
    assert len(verify_inner_barrier(tmp_path,file_sha256(lock))['cells'])==56
    (tmp_path/receipt['cells'][27]['selected_path']).write_bytes(b'changed after sealing')
    with pytest.raises(PermissionError,match='checkpoint hash'):
        verify_inner_barrier(tmp_path,file_sha256(lock))


def test_inner_barrier_rejects_duplicate_entries_even_if_claimed_count56(tmp_path):
    lock,barrier,receipt=toy_selection_barrier(tmp_path)
    receipt['cells'].append(receipt['cells'][0]);barrier.write_text(json.dumps(receipt))
    with pytest.raises(PermissionError,match='duplicate'):
        verify_inner_barrier(tmp_path,file_sha256(lock))


def test_support_summary_preserves_zero_support_rows_and_distinguishes_sparse_queries():
    from prepare_hcld import source_support_summary
    y=np.zeros((4,5000),dtype=np.float32);mask=np.zeros_like(y,dtype=bool)
    mask[1,101]=True;mask[2,100]=True
    result=source_support_summary(dict(target=y,mask=mask,domains=np.array(['A','A','B','B'])))
    assert result['A']['batteries']==2 and result['A']['zero_future_support_batteries']==1
    assert result['A']['future_support_points']==1 and result['A']['sparse_query_labels']==0
    assert result['B']['batteries']==2 and result['B']['zero_future_support_batteries']==1
    assert result['B']['sparse_query_labels']==1
