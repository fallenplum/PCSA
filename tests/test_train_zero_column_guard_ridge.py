"""Synthetic-only checks for the frozen train-zero repair and Ridge reuse.

No data-backed optimization, old model loading, or test cache access occurs.
"""
from copy import deepcopy
import numpy as np
import pytest

from scripts.train_zero_column_repair import guard, ridge


def _train():
    x=np.ones((4,882),dtype=np.float64)
    x[:,[2,521,880]]=0.
    x[1,2]=-0.
    x[:,3]=1e-300  # Small/nonzero and constant is deliberately retained.
    x[:,4]=7.
    return x


def test_j0_is_strict_full_train_only_and_guard_preserves_other_bits():
    train=_train();original=train.copy()
    artifact=guard.fit_guard(train,'G1')
    assert artifact['j0_indices']==[2,521,880]
    assert artifact['j0_by_component']=={'S':1,'F':1,'M':1}
    assert np.array_equal(guard.apply_guard(train,artifact),train)
    assert np.array_equal(train.view(np.uint64),original.view(np.uint64))
    holdout=train[:2].copy();holdout[:,artifact['j0_indices']]=1e6
    untouched=np.setdiff1d(np.arange(882),artifact['j0_indices'])
    repaired=guard.apply_guard(holdout,artifact)
    assert np.all(repaired[:,artifact['j0_indices']]==0.)
    assert np.array_equal(repaired[:,untouched].view(np.uint64),holdout[:,untouched].view(np.uint64))
    assert np.all(guard.affected_rows(holdout,artifact))
    holdout[:]=-1e20
    label=np.full((2,5000),np.nan)
    assert label.shape==(2,5000)  # Neither value can enter fit_guard's API.
    assert guard.fit_guard(train,'G1')==artifact


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_guard_cannot_hide_nonfinite_input(bad):
    train=_train();artifact=guard.fit_guard(train,'G1')
    holdout=train.copy();holdout[0,2]=bad
    with pytest.raises(ValueError,match='NONFINITE_ORIGINAL'):
        guard.apply_guard(holdout,artifact)


def test_finite_fp64_fit_and_authenticated_j0_are_required():
    with pytest.raises(ValueError,match='FULL_FP64_TRAIN'):
        guard.fit_guard(_train().astype(np.float32),'G1')
    artifact=guard.fit_guard(_train(),'G1');changed=deepcopy(artifact)
    changed['j0_indices']=[2,522,880]
    with pytest.raises(ValueError,match='J0_HASH_CHANGED'):
        guard.apply_guard(_train(),changed)
    with pytest.raises(ValueError,match='J0_SORTED_UNIQUE'):
        guard.apply_guard(_train(),[2,2])


def test_actual_fp32_equivalence_preserves_nm_order_and_full_population():
    train=_train();artifact=guard.fit_guard(train,'G2')
    val=train[:2].copy();val[:,521]=1e6
    pack={'features':train,'anchor':np.arange(4.),'point_mask':np.ones((4,2),dtype=bool),
          'target_mask':np.ones((4,3),dtype=bool),'target_encoded':np.arange(12.).reshape(4,3)}
    val_pack={'features':val,'target_encoded':object()}
    before={key:value.copy() for key,value in pack.items() if isinstance(value,np.ndarray)}
    rows=guard.input_equivalence('G2',pack,val_pack,artifact)
    assert len(rows)==4
    assert {row['action'] for row in rows if row['arm']=='Summary-MLP-NM'}=={'REUSE'}
    assert {row['action'] for row in rows if row['arm']=='Summary-MLP-AM'}=={'REBUILD'}
    assert all(row['FULL_val_affected_cells']==2 for row in rows)
    assert all(row['train_fp32_equal'] for row in rows)
    assert np.all(guard.model_input(val,'Summary-MLP-NM')[:,520:880]==0.)
    am=guard.model_input(val,'Summary-MLP-AM',artifact)
    assert am.dtype==np.float32 and am.shape==(2,882)
    keep=np.setdiff1d(np.arange(882),artifact['j0_indices'])
    assert np.array_equal(am[:,keep],val.astype(np.float32)[:,keep])
    assert not guard.actual_model_changed_rows(val,'Summary-MLP-NM',artifact).any()
    assert guard.actual_model_changed_rows(val,'Summary-MLP-AM',artifact).all()
    for key,value in before.items():assert np.array_equal(pack[key],value)


def test_any_deterministic_eval_network_has_equal_train_outputs():
    # Fixed arbitrary parameters, no initialization search or optimizer update.
    x=_train();artifact=guard.fit_guard(x,'G1')
    rng=np.random.default_rng(912)
    w1=rng.normal(size=(882,13));b1=rng.normal(size=(13,))
    w2=rng.normal(size=(13,128));b2=rng.normal(size=(128,))
    def evaluate(a):return np.tanh(a@w1+b1)@w2+b2
    assert np.array_equal(evaluate(x),evaluate(guard.apply_guard(x,artifact)))


def test_ridge_full_to_s_m_mapping_and_exact_zero_coefficient_predictions():
    train=_train();artifact=guard.fit_guard(train,'G1')
    assert ridge.mapped_guard_columns('S+M',artifact).tolist()==[2,520]
    assert ridge.mapped_guard_columns('Ridge-A+M',artifact).tolist()==[2,521,880]
    columns=ridge.family_columns('S+M')
    assert columns.shape==(522,) and columns[:520].tolist()==list(range(520))
    assert columns[-2:].tolist()==[880,881]
    val=train[:2].copy();val[:,artifact['j0_indices']]=1e6
    rng=np.random.default_rng(72)
    for family in ridge.FAMILIES:
        coefficient=rng.normal(size=(128,len(ridge.family_columns(family))))
        coefficient[:,ridge.mapped_guard_columns(family,artifact)]=0.
        intercept=rng.normal(size=128);anchor=np.asarray([.2,.7])
        original=ridge.query_predictions(ridge.family_matrix(val,family),anchor,coefficient,intercept)
        repaired=ridge.query_predictions(ridge.family_matrix(val,family,artifact),anchor,coefficient,intercept)
        assert np.array_equal(original,repaired)
        assert np.array_equal(ridge.family_matrix(train,family),ridge.family_matrix(train,family,artifact))


def test_ridge_reselection_uses_only_old_nine_alphas_and_original_tie_rule():
    rows=[{'mae':1.} for _ in ridge.ALPHAS]
    assert ridge.select_alpha(rows)==8
    rows[0]['mae']=1.-2e-12
    assert ridge.select_alpha(rows)==0
    with pytest.raises(RuntimeError,match='EXISTING_NINE_ALPHA'):
        ridge.select_alpha(rows+[{'mae':0.}])


def test_all_nine_ridge_replay_is_zero_fit_and_does_not_inspect_test(tmp_path,monkeypatch):
    train=_train();artifact=guard.fit_guard(train,'G1')
    val=train[:2].copy();val[:,[2,521,880]]=1e6
    mask=np.zeros((2,5000),dtype=bool);mask[:,100:750]=True
    pack=dict(features=val,anchor=np.asarray([.1,.2]),target_encoded=np.zeros((2,5000)),
              target_mask=mask,ids=np.asarray(['synthetic-a','synthetic-b']),
              sources=np.asarray(['synthetic-source']*2),split_groups=np.asarray(['p1','p2']))
    trainpack=dict(features=train,anchor=np.arange(4.,dtype=np.float64))
    coefficient=np.zeros((9,128,522),dtype=np.float64)
    coefficient[:,:,5]=np.arange(9)[:,None]*.01
    z=dict(coefficients=coefficient,intercepts=np.zeros((9,128)),selected_index=np.asarray(0))
    queries=ridge.query_predictions(ridge.family_matrix(val,'S+M'),pack['anchor'],coefficient[0],z['intercepts'][0])
    entry={'validation':ridge._summary(queries,pack)}
    olddir=tmp_path/'old';olddir.mkdir();oldpath=olddir/'S_M.npz';oldpath.write_bytes(b'synthetic-existing-coefficients')
    monkeypatch.setattr(ridge,'load_existing',lambda split,family:(z,entry,oldpath))
    monkeypatch.setattr(ridge,'_cond_private',lambda:olddir)
    monkeypatch.setattr(ridge.c,'PRIVATE',tmp_path/'private')
    receipt=ridge._audit_family('G1','S+M',trainpack,pack,artifact)
    assert receipt['new_Ridge_fits']==0 and receipt['new_alpha_candidates']==0
    assert receipt['selection_action']=='REUSE' and receipt['selected_index']==0
    assert not receipt['test_values_read']
    assert receipt['max_val_query_difference_by_alpha']==[0.]*9
    assert receipt['max_train_query_difference_by_alpha']==[0.]*9
    assert len(receipt['guard_alpha_grid'])==9
    old,new,audit=ridge.predict_pair('G1','S+M',pack,artifact,receipt)
    assert np.array_equal(old,new) and audit['max_query_difference']==0.
