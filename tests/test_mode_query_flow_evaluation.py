import numpy as np
import pytest
import torch
from scripts.mode_query_flow import common as c
from scripts.mode_query_flow.report import matched_intervals,ARMS,CONTRASTS
from scripts.mode_query_flow.diagnostic import decoder_derivative

class ToyTable:
    def cells(self,arm,seeds):
        a=ARMS.index(arm)
        return {d:{str(i):dict(domain=d,points=20,MAPE=10.+i+a,MAE=.1+i*.01+a*.02,RMSE=.15+i*.01+a*.02) for i in range(3)} for d in c.FOLDS}

def test_paired_four_arm_intervals():
    r=matched_intervals(ToyTable());assert set(r)==set(CONTRASTS)
    assert r['FLOW_VS_STATIC']['MAPE']['primary']
    for name,(a,b) in CONTRASTS.items():
        effect=ARMS.index(b)-ARMS.index(a)
        for key in ('estimate','lower','upper'):np.testing.assert_allclose(r[name]['MAPE'][key],effect,atol=1e-12)
        assert r[name]['MAPE']['all_four_arms_share_draws']

def test_no_test_read_before_current_seal(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(FileNotFoundError):c.data_path('HUST','test')

@pytest.mark.parametrize('width',[16,32])
def test_registered_local_derivative(width):
    torch.manual_seed(19)
    m=torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.GELU(),torch.nn.Linear(64,1))
    x=torch.randn(2,3,width,requires_grad=True)
    g=torch.autograd.grad(m(x).sum(),x)[0]
    torch.testing.assert_close(decoder_derivative(m,x),g,atol=1e-6,rtol=1e-5)
