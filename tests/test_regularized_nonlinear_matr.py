import copy
import numpy as np
import pytest
from scripts.regularized_nonlinear_matr import matr
from scripts.causal_delta_bridge import ridge as old

def test_strict_original_planned_metadata_preserved():
    parsed,m=matr._planned('3.6C(80%)-3.6C')
    assert parsed['protocol_family']=='single_stage_fast_charge'
    assert m==[3.6,3.6,.8]
    parsed,m=matr._planned('5.4C(60%)-3C')
    assert m==[5.4,3.,.6]
    with pytest.raises(ValueError):matr._planned('5.4C(60%)-3C-newstructure')

def _rows():
    rows=[]
    for i in range(38):
        for j in range(1+int(i<17)):
            rows.append({'battery_id':f'cell{i}_{j}','physical_cell_id':f'p{i}_{j}',
                'split_group_id':f'g{i:02d}','protocol_family':'two_stage_fast_charge',
                'metadata':[float(i%7),float((i*3)%11),float(i%9)/10.]})
    return rows

def test_candidate_generator_is_deterministic_metadata_only_and_group_bound():
    rows=_rows();a,pool,selection=matr.generate_splits(rows)
    changed=copy.deepcopy(rows)
    for r in changed:r.update(future_target=[1e8],lifetime=-1,error=-1)
    b,pool2,selection2=matr.generate_splits(changed)
    assert a==b and pool==pool2 and selection==selection2
    assert len(pool)==4096 and len(a)==2
    byid={r['battery_id']:r for r in rows}
    tests=[]
    for roles in a.values():
        groups=[]
        for k,role in enumerate(matr.ROLES):
            g={byid[i]['split_group_id'] for i in roles[role]};groups.append(g)
            assert len(g)>=matr.MIN_GROUPS[k] and len(roles[role])>=matr.MIN_CELLS[k]
        assert groups[0].isdisjoint(groups[1]) and groups[0].isdisjoint(groups[2]) and groups[1].isdisjoint(groups[2])
        tests.append(groups[2])
    assert tests[0].isdisjoint(tests[1])

def test_generic_883_extraction_matches_original_S_and_ABS_feature_rules():
    rng=np.random.default_rng(20)
    pack={'RAW':rng.normal(size=(3,100,2,3,150)).astype(np.float32),
        'point_mask':rng.random((3,100,2,150))>.1,
        'S':rng.normal(size=(3,100)).astype(np.float32),
        'soh_mask':np.ones((3,100),bool),'anchor':np.ones(3,np.float32)}
    pack['RAW']=np.where(pack['point_mask'][:,:,:,None,:],pack['RAW'],0.)
    a=matr._extract(pack);b=old.extract_features(pack)
    for k in ('common','absolute','summary_supported','soh_mask'):assert np.array_equal(a[k],b[k])
    scale=matr._fit_features(a);oldscale=old.fit_shared_scaler(b)
    for k in ('common_mean','common_scale','raw_mean','raw_scale'):assert np.array_equal(np.asarray(scale[k]),oldscale[k])
    assert np.array_equal(matr._transform(a,scale),old.transform_features(b,oldscale,'A'))

def test_test_target_access_requires_global_seal_before_manifest(monkeypatch,tmp_path):
    monkeypatch.setattr(matr.c,'PUBLIC',tmp_path)
    monkeypatch.setattr(matr,'load_manifest',lambda *_:pytest.fail('test manifest opened without seal'))
    with pytest.raises(FileNotFoundError):matr.load_pack('MG1','test')
