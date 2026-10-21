"""Artificial structure/gradient/serialization only. No fit or optimizer.step."""
import copy

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import calendar_within_information_models as m


def environment():
    old = m.data.old
    ps = tuple(old.PrefixRecord(uid, ('T', '50', '24'), 'train',
                 np.array([1., .995, .99, .985]), np.array([0., 10., 20., 30.]), 'T', 50., 24.)
                 for uid in ('A', 'B', 'C'))
    base = old.PrefixScaler(np.zeros(10), np.array([1.]*4+[30.]*4+[100.,60.]), ('T',), 2)
    scaler = m.data.FoldScaler(base, (ps[0].condition,), np.zeros(20), np.ones(20),
                              np.array([2]*20), ('A','B'), 0)
    source = m.data.BoundInformationSource(None, ps,
        {p.uid: np.linspace(-.7,.8,20)+i*.05 for i,p in enumerate(ps)},
        {p.uid: np.ones(20,dtype=bool) for p in ps},
        {p.uid:'G000' for p in ps}, {'A':1,'B':2,'C':0}, {'artificial':True}, [])
    targets = {p.uid: old.TargetRecord(p.uid,np.array([30,365]),np.array([.97,.93]),
                np.ones(2,dtype=bool),'source_supervised_fitting') for p in ps[:2]}
    return ps,scaler,source,targets


def fitted(kind, arm, scaler, state, seed=None):
    return m.FittedModel(kind,arm,seed,0,state,config={'fold_scaler_sha256':m.scaler_sha256(scaler)})


def test_complete_H_HR_initializations_shapes_counts_and_seed_folds_match():
    _,scaler,_,_=environment()
    h=m.initialization_signature('MLP','H',42,0,scaler)
    hr=m.initialization_signature('MLP','HR',42,0,scaler)
    assert h==hr and h['parameter_count']==128*scaler.static_dimension+8832
    assert h['actual_initialization_seed']==100045 and h['actual_shuffle_seed']==200045
    assert h['parameter_shapes']['layers.4.weight']==[1,64]
    assert h['initial_state_sha256']!=m.initialization_signature('MLP','H',3407,0,scaler)['initial_state_sha256']
    a=m.initialization_signature('RIDGE','H',None,0,scaler)
    b=m.initialization_signature('RIDGE','HR',None,0,scaler)
    assert a==b and a['parameter_count']==3*(scaler.static_dimension+1)
    assert a['ridge_lambda']==1e-3


def test_ridge_design_outer_product_h0_exact_query_suffix_independent():
    ps,scaler,source,_=environment();p=ps[2]
    hs=np.array([0,30,365]);actual=m.ridge_design(p,hs,scaler,'HR',source)
    ctx=np.r_[1.,m.data.context(p,scaler,'HR',source)]
    age=p.elapsed_days[-1]/7
    delta=m.native.age_basis(age+hs/7)-m.native.age_basis(age)
    expected=np.stack([np.outer(ctx,d).reshape(-1) for d in delta])
    assert np.array_equal(actual,expected) and np.array_equal(actual[0],np.zeros(actual.shape[1]))
    assert np.array_equal(actual[:2],m.ridge_design(p,hs[:2],scaler,'HR',source))


def test_H_only_response_values_zero_same_mask_and_R_inputs_affect_predictions():
    ps,scaler,source,_=environment();p=ps[2]
    n=3*(scaler.static_dimension+1);coef=np.linspace(-.01,.02,n)
    h=fitted('RIDGE','H',scaler,{'coefficients':coef})
    hr=fitted('RIDGE','HR',scaler,{'coefficients':coef})
    before_h=m.predict_grid(h,[p],scaler,source,[0,30,365])
    before_hr=m.predict_grid(hr,[p],scaler,source,[0,30,365])
    source.feature_response_by_uid[p.uid]+=2
    assert np.array_equal(before_h,m.predict_grid(h,[p],scaler,source,[0,30,365]))
    assert not np.allclose(before_hr,m.predict_grid(hr,[p],scaler,source,[0,30,365]))
    a=m.data.context(p,scaler,'H',source);b=m.data.context(p,scaler,'HR',source)
    assert np.array_equal(a[-20:],b[-20:]) and np.array_equal(a[-40:-20],np.zeros(20))


def test_neural_zero_head_and_unlocked_conditional_gradient_path_without_optimizer():
    ps,scaler,source,_=environment();p=ps[2];h=[30,365]
    net=m.build_mlp(scaler.static_dimension,42,0)
    x=torch.tensor(m.data.query(p,h,scaler,'HR',source),dtype=torch.float32)
    x0=torch.tensor(m.data.query(p,[0,0],scaler,'HR',source),dtype=torch.float32)
    anchor=torch.full((2,),float(p.q_ratio[-1]))
    assert torch.equal(net(x,x0,anchor),anchor)
    net(x,x0,anchor).sum().backward()
    assert torch.linalg.vector_norm(net.layers[-1].weight.grad)>0
    assert torch.count_nonzero(net.layers[0].weight.grad)==0
    # Manual nonzero parameter assignment is a structure test, not an update step.
    with torch.no_grad():net.layers[-1].weight.fill_(.1)
    net.zero_grad(set_to_none=True)
    net(x,x0,anchor).sum().backward()
    snap=m._gradient_snapshot(net,scaler.static_dimension,1)
    assert snap['response_value_weight_gradient_l2']>0
    before=net.residual(x,x0).detach().clone()
    changed=x.clone();changed[:,scaler.static_dimension-40:scaler.static_dimension-20]+=.5
    changed0=x0.clone();changed0[:,scaler.static_dimension-40:scaler.static_dimension-20]+=.5
    assert not torch.allclose(before,net.residual(changed,changed0))


def test_manual_neural_state_fixed_grid_and_torch_restore_exact(tmp_path):
    ps,scaler,source,_=environment();net=m.build_mlp(scaler.static_dimension,42,0)
    with torch.no_grad():net.layers[-1].weight.fill_(.03)
    state={'last':{'model_state':m.native._cpu_state(net),'model_state_sha256':m.state_sha256(net),
                   'epoch':100,'optimizer_state':{'artificial_not_an_optimizer':True},
                   'torch_rng_state':torch.get_rng_state().clone(),'shuffle_rng_state':{'artificial':True}}}
    model=fitted('MLP','HR',scaler,state,42)
    first=m.predict_grid(model,ps[1:],scaler,source,[0,1,30,365])
    assert first.shape==(2,4) and np.array_equal(first[:,0],[p.q_ratio[-1] for p in ps[1:]])
    m.save_model(model,tmp_path/'neural','scalerbytes')
    restored=m.load_model(tmp_path/'neural')
    assert restored.state['last']['epoch']==100
    assert np.array_equal(first,m.predict_grid(restored,ps[1:],scaler,source,[0,1,30,365]))
    with pytest.raises(m.ModelContractError,match='NO_OVERWRITE'):m.save_model(model,tmp_path/'neural')
    model.state['last']['model_state_sha256']='bad'
    with pytest.raises(m.ModelContractError,match='PARAMETER_HASH'):m.predict_grid(model,ps[1:],scaler,source,[0,1])


def test_manual_ridge_joblib_restore_and_bytes_drift(tmp_path):
    ps,scaler,source,_=environment();coef=np.full(3*(scaler.static_dimension+1),.01)
    model=fitted('RIDGE','HR',scaler,{'coefficients':coef})
    before=m.predict_grid(model,[ps[2]],scaler,source,[0,30])
    m.save_model(model,tmp_path/'ridge')
    assert np.array_equal(before,m.predict_grid(m.load_model(tmp_path/'ridge'),[ps[2]],scaler,source,[0,30]))
    with (tmp_path/'ridge/MODEL.joblib').open('ab') as stream:stream.write(b'artificial_drift')
    with pytest.raises(m.ModelContractError,match='BYTES'):m.load_model(tmp_path/'ridge')


def test_manual_native_mean_and_gp_fallback_equal_old_algorithm_no_fit():
    ps,scaler,source,_=environment()
    mean=m.native.FittedModel('POOLED_TREND',None,{'conditions':(ps[0].condition,),
                                'coefficients':np.array([.01,-.001,.002,-.0001])})
    gp=m.native.FittedModel('BLOCK_GP',None,{'mean_state':mean,'blocks':{},
                         'log_parameters':np.log(m.native.GP_CONFIG['initial']),'residual_scale':1.})
    wrapped=fitted('BLOCK_GP','H',scaler,{'native':gp})
    result=m.predict_grid(wrapped,[ps[2]],scaler,source,[0,30,365])
    assert np.array_equal(result,m.native.predict_grid(gp,[ps[2]],scaler.base,[0,30,365]))
    assert m.initialization_signature('BLOCK_GP','H',None,0,scaler)['native_config']==m.native.GP_CONFIG


def test_training_role_fold_target_and_same_fold_mean_guards_before_any_fit(monkeypatch):
    ps,scaler,source,targets=environment()
    def no_fit(*a,**kw):raise AssertionError('artificial test must never fit')
    monkeypatch.setattr(m.native,'fit_shared',no_fit)
    with pytest.raises(m.ModelContractError,match='NONHELD_FOLD_COMPLEMENT'):
        m.fit_model('POOLED_TREND','H',None,0,[ps[0],ps[2]],targets,scaler,source)
    bad=dict(targets);bad['C']=bad['A']
    with pytest.raises(m.ModelContractError,match='TARGETS_ONLY'):
        m.fit_model('RIDGE','HR',None,0,ps[:2],bad,scaler,source)
    wrong_mean=fitted('POOLED_TREND','H',scaler,{'native':None});wrong_mean.fold=1
    with pytest.raises(m.ModelContractError,match='SAME_FOLD_ALREADY_FITTED'):
        m.fit_model('BLOCK_GP','H',None,0,ps[:2],targets,scaler,source,mean_state=wrong_mean)
    with pytest.raises(m.ModelContractError,match='NO_RESPONSE_ARM'):
        m.initialization_signature('POOLED_TREND','HR',None,0,scaler)


def test_fixed_training_configuration_and_parameter_identity_without_optimizer():
    _,scaler,_,_=environment()
    assert m.MLP_CONFIG['epochs']==100 and m.MLP_CONFIG['validation_evaluations']==0
    assert m.MLP_CONFIG['selection']=='fixed_epoch100_last_weights_no_early_stopping'
    assert m.MLP_CONFIG['learning_rate']==1e-3 and m.MLP_CONFIG['weight_decay']==1e-4
    assert m.MLP_CONFIG['batch_size']==256 and m.MLP_CONFIG['gradient_clip']==1.
    a=m.build_mlp(scaler.static_dimension,42,0)
    b=m.build_mlp(scaler.static_dimension,42,0)
    assert m.state_sha256(a)==m.state_sha256(b)
    with torch.no_grad():b.layers[0].weight[0,0]+=1
    assert m.state_sha256(a)!=m.state_sha256(b)
