import numpy as np
import pytest
from scripts.fsd_conditional_evidence import common as c,report
from scripts.fsd_conditional_evidence.evidence import natural_parameters,code_scores
def test_six_arm_paired_bootstrap():
    class Table:
        def cells(self,arm,seeds):
            assert seeds==(3407,2024);v=report.ARMS.index(arm)+1.
            return {d:{'a':dict(domain=d,points=2,MAPE=v,MAE=v/100,RMSE=v/50),
                'b':dict(domain=d,points=4,MAPE=v+.5,MAE=(v+.5)/100,RMSE=(v+.5)/50)} for d in c.FOLDS}
    x=report.matched_intervals(Table());p=x['EVID_VS_SUB']['MAPE']
    assert p['estimate']==p['lower']==p['upper']==-1 and p['primary']
    assert not x['EVID_VS_CAP']['MAPE']['primary']
def test_source_barriers(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError):c.verify_source_seal()
    with pytest.raises(AssertionError):c.load_labels('HUST','test')
def test_likelihood_controls_not_old_posterior_mse():
    B=np.ones((1,1));y=np.ones(1);m=np.zeros(1);mask=np.ones(1,bool)
    p=natural_parameters(B,m,1.,y,mask)
    old=code_scores(np.array([.5]),p,B,m,y,mask);new=code_scores(np.array([1.]),p,B,m,y,mask)
    assert new['NLL']<old['NLL'] and new['query_MSE']<old['query_MSE'] and new['observable_gradient_residual']==0
def test_masked_query_reconstruction_no_missing_zero_labels():
    B=np.array([[1.,0],[0,1],[1,1]]);y=np.array([1,np.nan,2.]);m=np.zeros(3);mask=np.array([1,0,1],bool)
    p=natural_parameters(B,m,.1,y,mask);s=code_scores(np.array([1.,1.]),p,B,m,y,mask)
    assert s['query_MSE']==s['query_MAE']==0 and s['support']==2 and np.isfinite(s['NLL'])
def test_no_support_diagnostic_is_NA():
    B=np.ones((2,3));y=np.zeros(2);mask=np.zeros(2,bool);p=natural_parameters(B,np.zeros(2),1.,y,mask)
    s=code_scores(np.ones(3),p,B,np.zeros(2),y,mask)
    assert s['NLL']==0 and s['query_MSE'] is None and s['NLL_per_observation'] is None
