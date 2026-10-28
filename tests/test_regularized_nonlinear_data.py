import numpy as np
import pytest
from scripts.regularized_nonlinear_matr import data

@pytest.mark.parametrize('m',[2,3])
def test_dynamic_full_guard_keeps_schema_and_train(m):
    rng=np.random.default_rng(3);a=rng.normal(size=(4,880+m)).astype(np.float64)
    a[:,[0,521,880]]=0.;g=data.fit_guard(a,'ISU_ILCC' if m==2 else 'MATR','synthetic')
    assert g['j0_indices']==[0,521,880]
    assert np.array_equal(data.apply_guard(a,g),a)
    v=a.copy();v[:,[0,521,880]]=1e6;before=v.copy();v[:,g['j0_indices']]=0
    assert np.array_equal(data.apply_guard(before,g),v)
    assert data.matrix({'features':a},'SM',g).shape==(4,520+m)
    assert data.matrix({'features':a},'FULL',g).shape==a.shape

def test_nonfinite_cannot_be_hidden_by_zero_assignment():
    a=np.zeros((3,882));g=data.fit_guard(a,'ISU_ILCC','synthetic')
    a[0,0]=np.nan
    with pytest.raises(RuntimeError,match='FINITE'):data.apply_guard(a,g)

def test_test_labels_require_all_source_selection_seal(tmp_path,monkeypatch):
    from scripts.regularized_nonlinear_matr import common as c
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(FileNotFoundError):data.load_pack('ISU_ILCC','G1','test')
