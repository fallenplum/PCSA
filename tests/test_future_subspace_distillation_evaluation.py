"""Analysis acceptance uses synthetic predictors and tables; no real target labels."""
import numpy as np
import pytest
import torch
from scripts.future_subspace_distillation import common as c
from scripts.future_subspace_distillation import evaluate as ev
from scripts.future_subspace_distillation import report as r
from scripts.future_subspace_distillation.diagnostic import errors
from scripts.future_subspace_distillation.teacher_stage import completion
from scripts.future_subspace_distillation.teacher import MaskedFactorTeacher
from scripts.future_subspace_distillation.losses import microbatch_objective
from scripts.common_flow_state_encoder_factorial.train import microbatch_objective as old_objective

class SyntheticStudent(torch.nn.Module):
    def __init__(self):
        super().__init__();self.parameter=torch.nn.Parameter(torch.tensor(.2))
    def forward(self,raw,point_mask,cutoff=100,return_context=False):
        n=len(raw);q=self.parameter.expand(n,128);a=self.parameter.expand(n)
        return dict(queries=q,anchor=a,context=dict(predicted_code=self.parameter.expand(n,8)))

@pytest.mark.parametrize('arm',['FSD-CAP','FSD-ISO','FSD-SUB'])
def test_total_objective_and_effective_batch(arm):
    m=SyntheticStudent();n=3
    inp=dict(raw=torch.zeros(n,1),point_mask=torch.ones(n,1,dtype=torch.bool))
    y=torch.ones(n,128)*.4;mask=torch.ones(n,128,dtype=torch.bool);am=torch.ones(n,dtype=torch.bool);a=torch.ones(n)*.3
    code=torch.ones(n,8)*.5;C=torch.diag(torch.linspace(.1,.9,8)).repeat(n,1,1)
    C[0]=0;den=7
    args=(inp,y,mask,a,am,int(mask.sum()),3,40,a,am,3)
    loss,parts=microbatch_objective(m,arm,*args,teacher_code=code,teacher_information=C,effective_batch_size=den)
    base,_=old_objective(m,'PM16',*args)
    e=.2-.5
    if arm=='FSD-CAP':expected=base
    else:expected=base+.01*1.25*(C.diagonal(dim1=-2,dim2=-1).sum()/8*e*e)/den
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(loss,parts['public']+parts['auxiliary']+parts['kd_weighted'])

def test_directional_diagnostic_reference_formula():
    p=np.array([[1.,3.],[4.,2.]]);t=np.array([[0.,1.],[1.,1.]]);C=np.array([np.diag([1.,0.]),np.diag([0.,.5])])
    v=errors(p,t,C)
    np.testing.assert_allclose(v['SUB'],[.5,.25])
    np.testing.assert_allclose(v['ISO'],[1.25,1.25])

def test_bootstrap_pairs_batteries_and_fixed_seeds():
    class Table:
        def cells(self,arm,seeds):
            assert seeds==(3407,2024)
            value={a:float(i+1) for i,a in enumerate(r.ARMS)}[arm]
            return {d:{'synthetic_a':dict(points=2,domain=d,MAPE=value,MAE=value*.01,RMSE=value*.02),
                'synthetic_b':dict(points=5,domain=d,MAPE=value+.5,MAE=value*.01+.005,RMSE=value*.02+.01)} for d in c.FOLDS}
    intervals=r.matched_intervals(Table())
    assert set(intervals)==set(r.CONTRASTS)
    main=intervals['SUB_VS_ISO']['MAPE']
    assert main['estimate']==main['lower']==main['upper']==-1
    assert main['primary'] and not intervals['SUB_VS_CAP']['MAPE']['primary']

def test_new_source_seal_and_target_barriers(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError,match='TARGET_BEFORE'):c.verify_source_seal()
    with pytest.raises(AssertionError,match='NO_TARGET'):c.load_teacher_labels('HUST','test')

def test_masked_completion_compares_same_supported_points():
    t=MaskedFactorTeacher(rank=2);t.mean=np.zeros(128);t.basis=np.zeros((128,2));t.noise=1.;t.eligible=np.ones(128,bool)
    y=np.zeros((1,128));y[0]=np.linspace(0,1,128)
    visible=np.zeros_like(y,bool);visible[:,[0,127]]=True
    hidden=np.zeros_like(visible);hidden[:,[20,50,100]]=True
    rows=completion(t,y,visible,hidden)
    assert all(x['points']==3 for x in rows)
    interpolation=next(x for x in rows if x['comparator']=='within_support_linear_interpolation')
    assert interpolation['MAE']<1e-4 # Query is a rounded uniform record grid, not query-index space.

def test_replay_keeps_fp32_tolerance_distinct_from_bitwise():
    assert ev.TOLERANCE==1e-10 and ev.NEW_FP32_RESTORE_TOLERANCE==2e-6
    a=dict(target_encoded=np.zeros((1,5000)),score_mask=np.ones((1,5000),bool),ids=np.array(['synthetic']),domains=np.array(['HUST']),
        queries=np.zeros((1,128)),learned_anchor=np.zeros(1),prediction=np.zeros((1,5000)))
    b={k:v.copy() for k,v in a.items()};b['queries']+=5e-7;b['prediction']+=5e-7
    d=ev.prediction_difference(a,b)
    assert ev.TOLERANCE<d['maximum_encoded_difference']<ev.NEW_FP32_RESTORE_TOLERANCE
